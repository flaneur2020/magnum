use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::backend::{RdmaBackend, RdmaWr, WcStatus};
use crate::control::ControlPlane;
use crate::error::{Result, MagnumError};
use crate::protocol::itf::{ItfTrace, TraceRecorder};
use crate::protocol::{
    EndpointStatus, EngineAction, EngineEffect, ProtocolConfig, ProtocolMachine, SliceState,
};
use crate::quota::DeviceQuota;
use crate::segment::{BootstrapDesc, BufferDesc, SegmentDesc, SegmentManager};
use crate::topology::Topology;
use crate::types::{
    BatchId, Clock, EndpointId, MemoryOptions, MrHandle, NicId, Notification, PostPath, RdmaParams,
    SegmentId, SliceId, SystemClock, TaskStatus, TimestampNs, TransferRequest, TransportType,
    LOCAL_SEGMENT_ID,
};

struct RegisteredBufferMeta {
    handle: MrHandle,
    addr: u64,
    length: u64,
}

/// High-level RDMA Transfer Engine inspired by Mooncake's TENT engine.
///
/// Orchestrates:
/// - [`ProtocolMachine`] (pure Sans-I/O state machine mirrored in Quint)
/// - [`DeviceQuota`] (adaptive NIC load balancing)
/// - [`SegmentManager`] (local/remote memory descriptors & caching)
/// - [`RdmaBackend`] (simulated or `libibverbs` RDMA data plane)
/// - [`ControlPlane`] (segment discovery & QP bootstrap handshakes)
pub struct TransferEngine {
    segment_name: String,
    rpc_addr: String,
    params: RdmaParams,
    topology: Topology,
    clock: Arc<dyn Clock>,
    backend: Arc<dyn RdmaBackend>,
    control: Arc<dyn ControlPlane>,
    segments: Arc<SegmentManager>,
    inner: Mutex<EngineInner>,
    /// Tracks local registered buffers (`base_addr -> RegisteredBufferMeta`).
    registered_mrs: Mutex<BTreeMap<u64, RegisteredBufferMeta>>,
    /// Inbound notification queue (from control plane or RDMA notify QP).
    inbound_notifications: Arc<Mutex<Vec<Notification>>>,
}

struct EngineInner {
    machine: ProtocolMachine,
    quota: DeviceQuota,
    qp_rr: usize,
    recorder: Option<TraceRecorder>,
}

impl TransferEngine {
    /// Create a new `TransferEngine` wired to a backend, control plane, and clock.
    pub fn new(
        segment_name: impl Into<String>,
        machine_id: impl Into<String>,
        rpc_addr: impl Into<String>,
        topology: Topology,
        params: RdmaParams,
        backend: Arc<dyn RdmaBackend>,
        control: Arc<dyn ControlPlane>,
        clock: Arc<dyn Clock>,
    ) -> Result<Arc<Self>> {
        let segment_name = segment_name.into();
        let rpc_addr = rpc_addr.into();

        let mut local_desc = SegmentDesc::new(
            segment_name.clone(),
            machine_id,
            topology.clone(),
            rpc_addr.clone(),
        );
        local_desc.memory.devices = backend.devices();

        let segments = Arc::new(SegmentManager::new(local_desc.clone()));

        let proto_cfg = ProtocolConfig {
            num_qps_per_endpoint: params.endpoint.qp_mul_factor.max(1),
            max_qp_wr: params.endpoint.max_qp_wr.max(1),
            max_endpoints: params.endpoint.endpoint_store_cap.max(1),
            max_retry_count: params.workers.max_retry_count.max(1),
            block_size: params.workers.block_size.max(1),
            slice_timeout_ns: params.workers.slice_timeout_ns,
            rail_error_threshold: params.workers.rail_error_threshold,
            rail_error_window_ns: params.workers.rail_error_window_ns,
            rail_cooldown_ns: params.workers.rail_cooldown_ns,
            rail_max_cooldown_ns: params.workers.rail_max_cooldown_ns,
        };

        let mut machine = ProtocolMachine::new(proto_cfg);
        // Load default self-rails so loopback works immediately
        machine.state_mut().rails.load_default(&topology, &topology);

        let quota = DeviceQuota::from_topology(&topology, params.allow_cross_numa);
        let inbound_notifications = Arc::new(Mutex::new(Vec::new()));

        let engine = Arc::new(Self {
            segment_name: segment_name.clone(),
            rpc_addr: rpc_addr.clone(),
            params,
            topology,
            clock,
            backend: Arc::clone(&backend),
            control: Arc::clone(&control),
            segments,
            inner: Mutex::new(EngineInner {
                machine,
                quota,
                qp_rr: 0,
                recorder: None,
            }),
            registered_mrs: Mutex::new(BTreeMap::new()),
            inbound_notifications: Arc::clone(&inbound_notifications),
        });

        // Register control-plane bootstrap handler (passive side of QP handshake)
        let backend_for_bs = Arc::clone(&backend);
        let seg_name_for_bs = segment_name.clone();
        let num_qps = engine.params.endpoint.qp_mul_factor.max(1);
        let topo_for_bs = engine.topology.clone();
        let next_passive_ep = Arc::new(std::sync::atomic::AtomicU64::new(1 << 48));
        control.register_bootstrap_handler(
            &rpc_addr,
            Arc::new(move |req: BootstrapDesc| {
                let local_nic = topo_for_bs
                    .get_nic_id(&req.peer_nic_name)
                    .ok_or_else(|| MagnumError::DeviceNotFound(req.peer_nic_name.clone()))?;
                let passive_ep_id = EndpointId(
                    next_passive_ep.fetch_add(1, std::sync::atomic::Ordering::SeqCst),
                );
                let (qp_nums, notify_qp_num) =
                    backend_for_bs.create_endpoint_qps(passive_ep_id, local_nic, num_qps)?;
                backend_for_bs.connect_endpoint_qps(
                    passive_ep_id,
                    &req.local_segment_name,
                    &req.local_nic_name,
                    &req.qp_nums,
                    req.notify_qp_num,
                )?;
                Ok(BootstrapDesc {
                    local_segment_name: seg_name_for_bs.clone(),
                    local_nic_name: req.peer_nic_name,
                    peer_segment_name: req.local_segment_name,
                    peer_nic_name: req.local_nic_name,
                    qp_nums,
                    notify_qp_num,
                    reply_msg: String::new(),
                })
            }),
        );

        // Register control-plane notification handler
        let notif_queue = Arc::clone(&inbound_notifications);
        control.register_notify_handler(
            &rpc_addr,
            Arc::new(move |notif: Notification| {
                notif_queue.lock().unwrap().push(notif);
                Ok(())
            }),
        );

        // Publish initial local segment descriptor
        control.publish_segment(local_desc)?;

        Ok(engine)
    }

    /// Convenience constructor using [`SystemClock`].
    pub fn with_system_clock(
        segment_name: impl Into<String>,
        machine_id: impl Into<String>,
        rpc_addr: impl Into<String>,
        topology: Topology,
        params: RdmaParams,
        backend: Arc<dyn RdmaBackend>,
        control: Arc<dyn ControlPlane>,
    ) -> Result<Arc<Self>> {
        Self::new(
            segment_name,
            machine_id,
            rpc_addr,
            topology,
            params,
            backend,
            control,
            Arc::new(SystemClock::new()),
        )
    }

    pub fn segment_name(&self) -> &str {
        &self.segment_name
    }

    pub fn rpc_addr(&self) -> &str {
        &self.rpc_addr
    }

    /// Enable ITF trace recording for offline Quint analysis.
    pub fn enable_trace_recording(&self) {
        let mut inner = self.inner.lock().unwrap();
        let mut rec = TraceRecorder::new();
        rec.record_initial(inner.machine.state());
        inner.recorder = Some(rec);
    }

    /// Export recorded ITF trace (if recording was enabled).
    pub fn take_itf_trace(&self) -> Option<ItfTrace> {
        let mut inner = self.inner.lock().unwrap();
        inner.recorder.take().map(TraceRecorder::into_itf)
    }

    /// Verify all formal protocol safety invariants on the live engine state.
    pub fn check_invariants(&self) -> Result<()> {
        let inner = self.inner.lock().unwrap();
        inner.machine.check_invariants()
    }

    // =========================================================================
    // Memory management (mirrors TENT allocateLocalMemory / registerLocalMemory)
    // =========================================================================

    pub fn allocate_local_memory(&self, size: usize, options: MemoryOptions) -> Result<u64> {
        let addr = self.backend.allocate_buffer(size)?;
        self.register_local_memory(addr, size as u64, options)?;
        Ok(addr)
    }

    pub fn free_local_memory(&self, addr: u64) -> Result<()> {
        let _ = self.unregister_local_memory(addr);
        self.backend.free_buffer(addr)
    }

    pub fn register_local_memory(
        &self,
        addr: u64,
        length: u64,
        options: MemoryOptions,
    ) -> Result<()> {
        let mr = self.backend.register_memory(addr, length, options.perm)?;
        self.registered_mrs.lock().unwrap().insert(
            addr,
            RegisteredBufferMeta {
                handle: mr.handle,
                addr,
                length,
            },
        );
        self.segments.update_local(|desc| {
            desc.memory.buffers.push(BufferDesc {
                addr,
                length,
                location: options.location.clone(),
                transports: vec![TransportType::Rdma],
                rkeys: mr.rkeys.clone(),
                lkeys: mr.lkeys.clone(),
                internal: options.internal,
            });
        });
        self.control.publish_segment((*self.segments.local()).clone())?;
        Ok(())
    }

    pub fn unregister_local_memory(&self, addr: u64) -> Result<()> {
        let meta = self
            .registered_mrs
            .lock()
            .unwrap()
            .remove(&addr)
            .ok_or(MagnumError::BufferOutOfBounds { addr, length: 0 })?;
        self.backend.unregister_memory(meta.handle)?;
        self.segments.update_local(|desc| {
            desc.memory
                .buffers
                .retain(|b| !(b.addr == meta.addr && b.length == meta.length));
        });
        self.control.publish_segment((*self.segments.local()).clone())?;
        Ok(())
    }

    pub fn write_local_buffer(&self, addr: u64, offset: usize, data: &[u8]) -> Result<()> {
        self.backend.write_buffer(addr, offset, data)
    }

    pub fn read_local_buffer(&self, addr: u64, offset: usize, len: usize) -> Result<Vec<u8>> {
        self.backend.read_buffer(addr, offset, len)
    }

    // =========================================================================
    // Segment management (mirrors TENT openSegment / closeSegment)
    // =========================================================================

    pub fn open_segment(&self, segment_name: &str) -> Result<SegmentId> {
        if segment_name == self.segment_name {
            return Ok(LOCAL_SEGMENT_ID);
        }
        let desc = self.control.fetch_segment(segment_name)?;
        let remote_topo = desc.memory.topology.clone();
        let seg_id = self.segments.open_remote(desc);
        {
            let mut inner = self.inner.lock().unwrap();
            inner
                .machine
                .state_mut()
                .rails
                .load_default(&self.topology, &remote_topo);
        }
        Ok(seg_id)
    }

    pub fn close_segment(&self, id: SegmentId) -> Result<()> {
        self.segments.close_remote(id)
    }

    pub fn get_segment_desc(&self, id: SegmentId) -> Result<Arc<SegmentDesc>> {
        self.segments.get(id)
    }

    // =========================================================================
    // Batch & Transfer API (mirrors TENT allocateBatch / submitTransfer / status)
    // =========================================================================

    pub fn allocate_batch(&self, max_size: usize) -> Result<BatchId> {
        let mut inner = self.inner.lock().unwrap();
        let next_id = BatchId(inner.machine.state().next_batch_id);
        let _ = Self::apply_action(&mut inner, EngineAction::AllocateBatch { max_size })?;
        Ok(next_id)
    }

    pub fn free_batch(&self, batch_id: BatchId) -> Result<()> {
        let mut inner = self.inner.lock().unwrap();
        let _ = Self::apply_action(&mut inner, EngineAction::FreeBatch { batch_id })?;
        Ok(())
    }

    pub fn submit_transfer(
        &self,
        batch_id: BatchId,
        requests: Vec<TransferRequest>,
    ) -> Result<()> {
        self.submit_transfer_inner(batch_id, requests, None)
    }

    pub fn submit_transfer_with_notify(
        &self,
        batch_id: BatchId,
        requests: Vec<TransferRequest>,
        target_id: SegmentId,
        notification: Notification,
    ) -> Result<()> {
        self.submit_transfer_inner(batch_id, requests, Some((target_id, notification)))
    }

    fn submit_transfer_inner(
        &self,
        batch_id: BatchId,
        requests: Vec<TransferRequest>,
        notification: Option<(SegmentId, Notification)>,
    ) -> Result<()> {
        // Validate local & remote buffer bounds upfront
        let local_seg = self.segments.local();
        for req in &requests {
            if req.length > 0 && local_seg.find_buffer(req.source_addr, req.length).is_none() {
                return Err(MagnumError::BufferOutOfBounds {
                    addr: req.source_addr,
                    length: req.length,
                });
            }
            let target_seg = self.segments.get(req.target_id)?;
            if req.length > 0 && target_seg.find_buffer(req.target_addr, req.length).is_none() {
                return Err(MagnumError::BufferOutOfBounds {
                    addr: req.target_addr,
                    length: req.length,
                });
            }
        }

        let now_ns = self.clock.now_ns();
        let effects = {
            let mut inner = self.inner.lock().unwrap();
            Self::apply_action(
                &mut inner,
                EngineAction::SubmitTransfer {
                    batch_id,
                    requests,
                    notification,
                    now_ns,
                },
            )?
        };
        self.execute_effects(effects)?;
        Ok(())
    }

    pub fn get_task_status(&self, batch_id: BatchId, task_idx: usize) -> Result<TaskStatus> {
        let inner = self.inner.lock().unwrap();
        inner.machine.task_status(batch_id, task_idx)
    }

    pub fn get_overall_status(&self, batch_id: BatchId) -> Result<TaskStatus> {
        let inner = self.inner.lock().unwrap();
        inner.machine.overall_status(batch_id)
    }

    pub fn send_notification(&self, target_id: SegmentId, notif: Notification) -> Result<()> {
        let seg = self.segments.get(target_id)?;
        self.backend.send_notification(&seg.name, notif)
    }

    pub fn receive_notifications(&self) -> Result<Vec<Notification>> {
        let mut out = self.backend.poll_notifications()?;
        let mut cp_notifs = self.inbound_notifications.lock().unwrap();
        out.append(&mut *cp_notifs);
        Ok(out)
    }

    // =========================================================================
    // Driving loop: poll CQ, handle timeouts, schedule slices, reclaim endpoints
    // =========================================================================

    /// Execute one non-blocking progress iteration of the transfer engine.
    pub fn poll_once(&self) -> Result<()> {
        let now_ns = self.clock.now_ns();

        // 1. Check software timeouts for inflight slices
        let timed_out: Vec<SliceId> = {
            let inner = self.inner.lock().unwrap();
            let timeout_ns = inner.machine.state().config.slice_timeout_ns;
            inner
                .machine
                .state()
                .slices
                .values()
                .filter(|s| {
                    matches!(s.state, SliceState::Inflight { .. })
                        && now_ns.saturating_sub(s.enqueue_ts) >= timeout_ns
                })
                .map(|s| s.id)
                .collect()
        };
        for slice_id in timed_out {
            let effects = {
                let mut inner = self.inner.lock().unwrap();
                Self::apply_action(&mut inner, EngineAction::TimeoutSlice { slice_id, now_ns })?
            };
            self.execute_effects(effects)?;
        }

        // 2. Poll RDMA CQ completions
        let completions = self.backend.poll_cq(64)?;
        for wc in completions {
            let action = match wc.status {
                WcStatus::Success => EngineAction::CompleteSliceOk {
                    slice_id: wc.slice_id,
                    now_ns,
                },
                WcStatus::FlushErr => EngineAction::CompleteSliceErr {
                    slice_id: wc.slice_id,
                    is_flush: true,
                    now_ns,
                },
                WcStatus::RetryExceeded | WcStatus::TransportErr(_) => {
                    EngineAction::CompleteSliceErr {
                        slice_id: wc.slice_id,
                        is_flush: false,
                        now_ns,
                    }
                }
            };
            let effects = {
                let mut inner = self.inner.lock().unwrap();
                Self::apply_action(&mut inner, action)?
            };
            self.execute_effects(effects)?;
        }

        // 3. Schedule Queued slices onto Ready endpoints (creating/handshaking endpoints as needed)
        let queued_slices: Vec<(SliceId, u64, SegmentId, u64, u64)> = {
            let inner = self.inner.lock().unwrap();
            inner
                .machine
                .state()
                .slices
                .values()
                .filter(|s| s.state == SliceState::Queued)
                .map(|s| (s.id, s.source_addr, s.target_segment, s.target_addr, s.length))
                .collect()
        };

        for (slice_id, src_addr, target_seg_id, dst_addr, length) in queued_slices {
            let path = self.select_route(src_addr, target_seg_id, dst_addr, length, now_ns)?;
            let ep_id = self.ensure_ready_endpoint(path, now_ns)?;
            if let Some(ep_id) = ep_id {
                let effects = {
                    let mut inner = self.inner.lock().unwrap();
                    let num_qps = inner.machine.state().config.num_qps_per_endpoint;
                    let max_wr = inner.machine.state().config.max_qp_wr;
                    let start_qp = inner.qp_rr % num_qps;
                    inner.qp_rr = inner.qp_rr.wrapping_add(1);

                    // Pick first QP with free WR slot
                    let chosen_qp = (0..num_qps)
                        .map(|i| (start_qp + i) % num_qps)
                        .find(|&q| {
                            inner
                                .machine
                                .state()
                                .endpoints
                                .get(&ep_id)
                                .map(|ep| {
                                    ep.status == EndpointStatus::Ready && ep.qp_wr_depth[q] < max_wr
                                })
                                .unwrap_or(false)
                        });

                    if let Some(qp_index) = chosen_qp {
                        Self::apply_action(
                            &mut inner,
                            EngineAction::ScheduleSlice {
                                slice_id,
                                ep_id,
                                qp_index,
                                now_ns,
                            },
                        )?
                    } else {
                        Vec::new()
                    }
                };
                self.execute_effects(effects)?;
            }
        }

        // 4. Reclaim drained waiting endpoints (SIEVE deferred reclamation)
        let reclaimable: Vec<EndpointId> = {
            let inner = self.inner.lock().unwrap();
            let st = inner.machine.state();
            st.sieve
                .waiting_ids()
                .iter()
                .copied()
                .filter(|id| {
                    st.endpoints
                        .get(id)
                        .map(|ep| ep.inflight_count == 0)
                        .unwrap_or(false)
                })
                .collect()
        };
        for ep_id in reclaimable {
            let effects = {
                let mut inner = self.inner.lock().unwrap();
                Self::apply_action(&mut inner, EngineAction::ReclaimEndpoint { ep_id })?
            };
            self.execute_effects(effects)?;
        }

        Ok(())
    }

    /// Poll until `batch_id` reaches a terminal status or `timeout` elapses.
    pub fn wait_batch(&self, batch_id: BatchId, timeout: Duration) -> Result<TaskStatus> {
        let deadline = Instant::now() + timeout;
        loop {
            self.poll_once()?;
            let status = self.get_overall_status(batch_id)?;
            if status.status.is_terminal() {
                return Ok(status);
            }
            if Instant::now() >= deadline {
                return Ok(status);
            }
            std::thread::yield_now();
        }
    }

    fn select_route(
        &self,
        src_addr: u64,
        target_seg_id: SegmentId,
        dst_addr: u64,
        length: u64,
        now_ns: TimestampNs,
    ) -> Result<PostPath> {
        let local_seg = self.segments.local();
        let target_seg = self.segments.get(target_seg_id)?;

        let src_loc = local_seg
            .find_buffer(src_addr, length)
            .map(|b| b.location.as_str())
            .unwrap_or("*");
        let dst_loc = target_seg
            .find_buffer(dst_addr, length)
            .map(|b| b.location.as_str())
            .unwrap_or("*");

        let local_cands = self
            .topology
            .preferred_nics(src_loc, self.params.allow_cross_numa);
        let remote_cands = target_seg
            .memory
            .topology
            .preferred_nics(dst_loc, self.params.allow_cross_numa);

        let mut inner = self.inner.lock().unwrap();
        // Filter local candidates that have at least one healthy rail to a remote candidate
        let healthy_locals: Vec<NicId> = local_cands
            .iter()
            .copied()
            .filter(|&l| {
                remote_cands
                    .iter()
                    .any(|&r| inner.machine.state().rails.is_available_at(l, r, now_ns))
            })
            .collect();

        let pick_from = if !healthy_locals.is_empty() {
            healthy_locals
        } else {
            local_cands
        };

        let local_nic = inner.quota.allocate_from(length, &pick_from)?;
        let remote_nic = inner
            .machine
            .state_mut()
            .rails
            .find_best_remote_nic(local_nic, &remote_cands, now_ns)
            .or_else(|| remote_cands.first().copied())
            .ok_or_else(|| MagnumError::DeviceNotFound("no remote RDMA NIC available".into()))?;

        Ok(PostPath {
            local_nic,
            remote_segment: target_seg_id,
            remote_nic,
        })
    }

    fn ensure_ready_endpoint(
        &self,
        path: PostPath,
        now_ns: TimestampNs,
    ) -> Result<Option<EndpointId>> {
        let existing = {
            let mut inner = self.inner.lock().unwrap();
            let ep_id = inner.machine.state_mut().sieve.get(&path);
            ep_id.map(|id| {
                let st = inner
                    .machine
                    .state()
                    .endpoints
                    .get(&id)
                    .map(|e| e.status)
                    .unwrap_or(EndpointStatus::Reset);
                (id, st)
            })
        };

        if let Some((ep_id, EndpointStatus::Ready)) = existing {
            return Ok(Some(ep_id));
        }

        if let Some((ep_id, EndpointStatus::Handshaking)) = existing {
            return Ok(Some(ep_id).filter(|_| false));
        }

        // Create a new endpoint and execute its handshake effect synchronously
        let (ep_id, effects) = {
            let mut inner = self.inner.lock().unwrap();
            let ep_id = EndpointId(inner.machine.state().next_endpoint_id);
            let effects =
                Self::apply_action(&mut inner, EngineAction::CreateEndpoint { path })?;
            (ep_id, effects)
        };
        self.execute_effects(effects)?;

        // Check if handshake succeeded
        let is_ready = {
            let inner = self.inner.lock().unwrap();
            inner
                .machine
                .state()
                .endpoints
                .get(&ep_id)
                .map(|e| e.status == EndpointStatus::Ready)
                .unwrap_or(false)
        };
        if is_ready {
            Ok(Some(ep_id))
        } else {
            let _ = now_ns;
            Ok(None)
        }
    }

    fn apply_action(inner: &mut EngineInner, action: EngineAction) -> Result<Vec<EngineEffect>> {
        let effects = inner.machine.step(action.clone())?;
        if let Some(rec) = inner.recorder.as_mut() {
            rec.record_step(&action, inner.machine.state());
        }
        Ok(effects)
    }

    fn execute_effects(&self, effects: Vec<EngineEffect>) -> Result<()> {
        for effect in effects {
            match effect {
                EngineEffect::InitiateHandshake { ep_id, path } => {
                    let res = self.perform_handshake(ep_id, path);
                    let now_ns = self.clock.now_ns();
                    let next_effects = {
                        let mut inner = self.inner.lock().unwrap();
                        match res {
                            Ok(()) => Self::apply_action(
                                &mut inner,
                                EngineAction::EndpointConnected { ep_id },
                            )?,
                            Err(_) => Self::apply_action(
                                &mut inner,
                                EngineAction::EndpointConnectFailed { ep_id, now_ns },
                            )?,
                        }
                    };
                    self.execute_effects(next_effects)?;
                }

                EngineEffect::PostRdmaWr {
                    slice_id,
                    ep_id,
                    qp_index,
                    opcode,
                    source_addr,
                    target_segment,
                    target_addr,
                    length,
                } => {
                    let path = {
                        let inner = self.inner.lock().unwrap();
                        inner
                            .machine
                            .state()
                            .endpoints
                            .get(&ep_id)
                            .ok_or(MagnumError::EndpointNotFound(ep_id))?
                            .path
                    };
                    let local_seg = self.segments.local();
                    let remote_seg = self.segments.get(target_segment)?;
                    let lkey = local_seg
                        .find_buffer(source_addr, length)
                        .and_then(|b| b.lkey_for(path.local_nic))
                        .ok_or(MagnumError::BufferOutOfBounds {
                            addr: source_addr,
                            length,
                        })?;
                    let rkey = remote_seg
                        .find_buffer(target_addr, length)
                        .and_then(|b| b.rkey_for(path.remote_nic))
                        .ok_or(MagnumError::BufferOutOfBounds {
                            addr: target_addr,
                            length,
                        })?;

                    self.backend.post_rdma(RdmaWr {
                        slice_id,
                        ep_id,
                        qp_index,
                        opcode,
                        local_nic: path.local_nic,
                        source_addr,
                        lkey,
                        peer_segment_name: remote_seg.name.clone(),
                        remote_nic: path.remote_nic,
                        target_addr,
                        rkey,
                        length,
                    })?;
                }

                EngineEffect::ResetEndpointQps { ep_id } => {
                    self.backend.reset_endpoint_qps(ep_id)?;
                }

                EngineEffect::DestroyEndpoint { ep_id } => {
                    self.backend.destroy_endpoint_qps(ep_id)?;
                }

                EngineEffect::ReleaseQuota {
                    local_nic,
                    length,
                    latency_ns,
                } => {
                    let mut inner = self.inner.lock().unwrap();
                    let lat_sec = latency_ns.map(|ns| (ns as f64) / 1e9);
                    inner.quota.release(local_nic, length, lat_sec);
                }

                EngineEffect::SendNotification {
                    target_segment,
                    notification,
                    ..
                } => {
                    let seg = self.segments.get(target_segment)?;
                    self.backend.send_notification(&seg.name, notification)?;
                }
            }
        }
        Ok(())
    }

    fn perform_handshake(&self, ep_id: EndpointId, path: PostPath) -> Result<()> {
        let num_qps = self.params.endpoint.qp_mul_factor.max(1);
        let (local_qp_nums, local_notify_qp) =
            self.backend
                .create_endpoint_qps(ep_id, path.local_nic, num_qps)?;

        let local_nic_name = self
            .topology
            .get_nic(path.local_nic)
            .ok_or(MagnumError::NicNotFound(path.local_nic))?
            .name
            .clone();

        let target_seg = self.segments.get(path.remote_segment)?;
        let peer_nic_name = target_seg
            .memory
            .topology
            .get_nic(path.remote_nic)
            .ok_or(MagnumError::NicNotFound(path.remote_nic))?
            .name
            .clone();

        let (peer_qp_nums, peer_notify_qp) = if path.remote_segment == LOCAL_SEGMENT_ID {
            (local_qp_nums, local_notify_qp)
        } else {
            let req = BootstrapDesc {
                local_segment_name: self.segment_name.clone(),
                local_nic_name,
                peer_segment_name: target_seg.name.clone(),
                peer_nic_name: peer_nic_name.clone(),
                qp_nums: local_qp_nums,
                notify_qp_num: local_notify_qp,
                reply_msg: String::new(),
            };
            let reply = self
                .control
                .bootstrap_rdma(&target_seg.memory.rpc_server_addr, req)?;
            if !reply.reply_msg.is_empty() {
                return Err(MagnumError::ControlPlane(reply.reply_msg));
            }
            (reply.qp_nums, reply.notify_qp_num)
        };

        self.backend.connect_endpoint_qps(
            ep_id,
            &target_seg.name,
            &peer_nic_name,
            &peer_qp_nums,
            peer_notify_qp,
        )?;
        Ok(())
    }
}
