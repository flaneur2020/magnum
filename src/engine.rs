use std::collections::{BTreeMap, VecDeque};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Pluggable execution strategy for asynchronous endpoint handshakes.
///
/// Production engines use [`ThreadedHandshakeDriver`]; deterministic simulation
/// tests (DST) use [`QueuedHandshakeDriver`] so zero OS threads are spawned and
/// handshake ordering is 100% controlled by a seeded PRNG.
pub trait HandshakeDriver: Send + Sync {
    fn drive(&self, task: Box<dyn FnOnce() + Send + 'static>);
}

/// Default production driver: executes each handshake on a background thread.
#[derive(Default)]
pub struct ThreadedHandshakeDriver;

impl HandshakeDriver for ThreadedHandshakeDriver {
    fn drive(&self, task: Box<dyn FnOnce() + Send + 'static>) {
        std::thread::spawn(task);
    }
}

/// Deterministic simulation driver: queues handshake tasks for single-threaded,
/// seed-controlled execution (reordering, delaying, or draining on demand).
#[derive(Default)]
pub struct QueuedHandshakeDriver {
    pending: Mutex<VecDeque<Box<dyn FnOnce() + Send + 'static>>>,
}

impl QueuedHandshakeDriver {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn pending_count(&self) -> usize {
        self.pending.lock().unwrap().len()
    }

    /// Execute the queued handshake at `index` (allowing deterministic reordering).
    pub fn run_at(&self, index: usize) -> bool {
        let task = {
            let mut q = self.pending.lock().unwrap();
            if index >= q.len() {
                return false;
            }
            q.remove(index)
        };
        if let Some(f) = task {
            f();
            true
        } else {
            false
        }
    }

    /// Execute all currently queued handshakes in FIFO order.
    pub fn drain_all(&self) -> usize {
        let mut count = 0;
        while self.run_at(0) {
            count += 1;
        }
        count
    }
}

impl HandshakeDriver for QueuedHandshakeDriver {
    fn drive(&self, task: Box<dyn FnOnce() + Send + 'static>) {
        self.pending.lock().unwrap().push_back(task);
    }
}

use crate::backend::{RdmaBackend, RdmaWr, WcStatus};
use crate::control::ControlPlane;
use crate::error::{InvariantViolation, MagnumError, Result};
use crate::memory::MemorySpace;
use crate::protocol::itf::{ItfTrace, TraceRecorder};
use crate::protocol::{
    EndpointStatus, EngineAction, EngineEffect, ProtocolConfig, ProtocolMachine, StepOutcome,
};
use crate::segment::{BootstrapDesc, BufferDesc, SegmentDesc, SegmentManager};
use crate::topology::Topology;
use crate::types::{
    BatchId, Clock, EndpointId, MemoryOptions, MrHandle, Notification, PostPath, RdmaParams,
    SegmentId, SystemClock, TaskStatus, TimestampNs, TransferRequest, TransportType,
    LOCAL_SEGMENT_ID,
};

struct RegisteredBufferMeta {
    handle: MrHandle,
    addr: u64,
    length: u64,
}

type HandshakeResult = (EndpointId, Result<()>);

/// High-level RDMA Transfer Engine orchestrating the pure Sans-I/O
/// [`ProtocolMachine`], [`MemorySpace`], [`RdmaBackend`], and [`ControlPlane`].
pub struct TransferEngine {
    segment_name: String,
    rpc_addr: String,
    params: RdmaParams,
    topology: Topology,
    clock: Arc<dyn Clock>,
    memory: Arc<dyn MemorySpace>,
    backend: Arc<dyn RdmaBackend>,
    control: Arc<dyn ControlPlane>,
    segments: Arc<SegmentManager>,
    inner: Mutex<EngineInner>,
    /// Tracks local registered buffers (`base_addr -> RegisteredBufferMeta`).
    registered_mrs: Mutex<BTreeMap<u64, RegisteredBufferMeta>>,
    /// Inbound notification queue (from control plane or RDMA notify QP).
    inbound_notifications: Arc<Mutex<Vec<Notification>>>,
    /// Non-blocking handshake completion channel (eliminates recursive `execute_effects`).
    handshake_tx: Sender<HandshakeResult>,
    handshake_rx: Mutex<Receiver<HandshakeResult>>,
    handshake_driver: Arc<dyn HandshakeDriver>,
}

struct EngineInner {
    machine: ProtocolMachine,
    qp_rr: usize,
    recorder: Option<TraceRecorder>,
}

impl TransferEngine {
    /// Create a new `TransferEngine` wired to a memory space, RDMA backend,
    /// control plane, and clock (using [`ThreadedHandshakeDriver`]).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        segment_name: impl Into<String>,
        machine_id: impl Into<String>,
        rpc_addr: impl Into<String>,
        topology: Topology,
        params: RdmaParams,
        memory: Arc<dyn MemorySpace>,
        backend: Arc<dyn RdmaBackend>,
        control: Arc<dyn ControlPlane>,
        clock: Arc<dyn Clock>,
    ) -> Result<Arc<Self>> {
        Self::with_handshake_driver(
            segment_name,
            machine_id,
            rpc_addr,
            topology,
            params,
            memory,
            backend,
            control,
            clock,
            Arc::new(ThreadedHandshakeDriver),
        )
    }

    /// Create a `TransferEngine` with a custom [`HandshakeDriver`] (e.g.
    /// [`QueuedHandshakeDriver`] for single-threaded DST).
    #[allow(clippy::too_many_arguments)]
    pub fn with_handshake_driver(
        segment_name: impl Into<String>,
        machine_id: impl Into<String>,
        rpc_addr: impl Into<String>,
        topology: Topology,
        params: RdmaParams,
        memory: Arc<dyn MemorySpace>,
        backend: Arc<dyn RdmaBackend>,
        control: Arc<dyn ControlPlane>,
        clock: Arc<dyn Clock>,
        handshake_driver: Arc<dyn HandshakeDriver>,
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
        machine.load_topology(&topology, &topology);

        let inbound_notifications = Arc::new(Mutex::new(Vec::new()));
        let (handshake_tx, handshake_rx) = mpsc::channel();

        let engine = Arc::new(Self {
            segment_name: segment_name.clone(),
            rpc_addr: rpc_addr.clone(),
            params,
            topology,
            clock,
            memory,
            backend: Arc::clone(&backend),
            control: Arc::clone(&control),
            segments,
            inner: Mutex::new(EngineInner {
                machine,
                qp_rr: 0,
                recorder: None,
            }),
            registered_mrs: Mutex::new(BTreeMap::new()),
            inbound_notifications: Arc::clone(&inbound_notifications),
            handshake_tx,
            handshake_rx: Mutex::new(handshake_rx),
            handshake_driver,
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
                    .ok_or_else(|| MagnumError::NotFound(format!("device {}", req.peer_nic_name)))?;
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

        control.publish_segment(local_desc)?;

        Ok(engine)
    }

    /// Convenience constructor using [`SystemClock`].
    #[allow(clippy::too_many_arguments)]
    pub fn with_system_clock(
        segment_name: impl Into<String>,
        machine_id: impl Into<String>,
        rpc_addr: impl Into<String>,
        topology: Topology,
        params: RdmaParams,
        memory: Arc<dyn MemorySpace>,
        backend: Arc<dyn RdmaBackend>,
        control: Arc<dyn ControlPlane>,
    ) -> Result<Arc<Self>> {
        Self::new(
            segment_name,
            machine_id,
            rpc_addr,
            topology,
            params,
            memory,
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
    pub fn check_invariants(&self) -> std::result::Result<(), InvariantViolation> {
        let inner = self.inner.lock().unwrap();
        inner.machine.check_invariants()
    }

    /// Snapshot of active counts `(queued_slices, inflight_slices, sieve_waiting, total_active_quota_bytes)`
    /// for quiescence and liveness assertions in DST.
    pub fn active_resource_counts(&self) -> (usize, usize, usize, u64) {
        let inner = self.inner.lock().unwrap();
        let st = inner.machine.state();
        let quota_sum: u64 = st.quota.devices.values().map(|d| d.active_bytes).sum();
        (
            st.queued_slices.len(),
            st.inflight_slices.len(),
            st.sieve.waiting_len(),
            quota_sum,
        )
    }

    // =========================================================================
    // Memory management (delegated to `MemorySpace` + `RdmaBackend::register_memory`)
    // =========================================================================

    pub fn allocate_local_memory(&self, size: usize, options: MemoryOptions) -> Result<u64> {
        let addr = self.memory.allocate(size)?;
        self.register_local_memory(addr, size as u64, options)?;
        Ok(addr)
    }

    pub fn free_local_memory(&self, addr: u64) -> Result<()> {
        let _ = self.unregister_local_memory(addr);
        self.memory.free(addr)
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
        self.control
            .publish_segment((*self.segments.local()).clone())?;
        Ok(())
    }

    pub fn unregister_local_memory(&self, addr: u64) -> Result<()> {
        let meta = self
            .registered_mrs
            .lock()
            .unwrap()
            .remove(&addr)
            .ok_or_else(|| MagnumError::NotFound(format!("registered buffer at {addr:#x}")))?;
        self.backend.unregister_memory(meta.handle)?;
        self.segments.update_local(|desc| {
            desc.memory
                .buffers
                .retain(|b| !(b.addr == meta.addr && b.length == meta.length));
        });
        self.control
            .publish_segment((*self.segments.local()).clone())?;
        Ok(())
    }

    pub fn write_local_buffer(&self, addr: u64, offset: usize, data: &[u8]) -> Result<()> {
        self.memory.write(addr, offset, data)
    }

    pub fn read_local_buffer(&self, addr: u64, offset: usize, len: usize) -> Result<Vec<u8>> {
        self.memory.read(addr, offset, len)
    }

    // =========================================================================
    // Segment management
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
            inner.machine.load_topology(&self.topology, &remote_topo);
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
    // Batch & Transfer API
    // =========================================================================

    pub fn allocate_batch(&self, max_size: usize) -> Result<BatchId> {
        let mut inner = self.inner.lock().unwrap();
        let outcome = Self::apply_action(&mut inner, EngineAction::AllocateBatch { max_size })?;
        outcome
            .created_batch
            .ok_or_else(|| MagnumError::InvalidState("AllocateBatch did not return BatchId".into()))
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
        let local_seg = self.segments.local();
        for req in &requests {
            if req.length > 0 && local_seg.find_buffer(req.source_addr, req.length).is_none() {
                return Err(MagnumError::NotFound(format!(
                    "local buffer out of bounds: addr={:#x}, length={}",
                    req.source_addr, req.length
                )));
            }
            let target_seg = self.segments.get(req.target_id)?;
            if req.length > 0 && target_seg.find_buffer(req.target_addr, req.length).is_none() {
                return Err(MagnumError::NotFound(format!(
                    "remote buffer out of bounds: addr={:#x}, length={}",
                    req.target_addr, req.length
                )));
            }
        }

        let now_ns = self.clock.now_ns();
        let outcome = {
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
        self.execute_effects(outcome.effects)?;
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
    // Non-blocking progress loop: handshakes -> timeouts -> CQs -> schedule -> reclaim
    // =========================================================================

    /// Execute one non-blocking progress iteration of the transfer engine.
    pub fn poll_once(&self) -> Result<()> {
        let now_ns = self.clock.now_ns();

        // 1. Drain completed async handshakes (no recursive execute_effects)
        let finished_handshakes: Vec<HandshakeResult> = {
            let rx = self.handshake_rx.lock().unwrap();
            let mut list = Vec::new();
            while let Ok(res) = rx.try_recv() {
                list.push(res);
            }
            list
        };
        for (ep_id, res) in finished_handshakes {
            let action = match res {
                Ok(()) => EngineAction::EndpointConnected { ep_id },
                Err(_) => EngineAction::EndpointConnectFailed { ep_id, now_ns },
            };
            let outcome = {
                let mut inner = self.inner.lock().unwrap();
                Self::apply_action(&mut inner, action)?
            };
            self.execute_effects(outcome.effects)?;
        }

        // 2. Check software timeouts (O(inflight))
        let timed_out = {
            let inner = self.inner.lock().unwrap();
            inner.machine.timed_out_slice_ids(now_ns)
        };
        for slice_id in timed_out {
            let outcome = {
                let mut inner = self.inner.lock().unwrap();
                Self::apply_action(&mut inner, EngineAction::TimeoutSlice { slice_id, now_ns })?
            };
            self.execute_effects(outcome.effects)?;
        }

        // 3. Poll RDMA CQ completions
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
            let outcome = {
                let mut inner = self.inner.lock().unwrap();
                Self::apply_action(&mut inner, action)?
            };
            self.execute_effects(outcome.effects)?;
        }

        // 4. Schedule Queued slices (O(queued))
        let queued = {
            let inner = self.inner.lock().unwrap();
            inner
                .machine
                .queued_slice_ids()
                .into_iter()
                .filter_map(|sid| {
                    let s = inner.machine.state().slices.get(&sid)?;
                    Some((sid, s.source_addr, s.target_segment, s.target_addr, s.length))
                })
                .collect::<Vec<_>>()
        };

        for (slice_id, src_addr, target_seg_id, dst_addr, length) in queued {
            let path = self.select_route(src_addr, target_seg_id, dst_addr, length, now_ns)?;
            let effects = {
                let mut inner = self.inner.lock().unwrap();
                match inner.machine.active_endpoint_for(&path) {
                    Some((ep_id, EndpointStatus::Ready)) => {
                        let start_qp = inner.qp_rr;
                        inner.qp_rr = inner.qp_rr.wrapping_add(1);
                        if let Some(qp_index) = inner.machine.find_ready_qp(ep_id, start_qp) {
                            Self::apply_action(
                                &mut inner,
                                EngineAction::ScheduleSlice {
                                    slice_id,
                                    ep_id,
                                    qp_index,
                                    now_ns,
                                },
                            )?
                            .effects
                        } else {
                            Vec::new()
                        }
                    }
                    Some((_, EndpointStatus::Handshaking)) => {
                        // Handshake already in flight; slice stays queued until it completes.
                        Vec::new()
                    }
                    None | Some((_, EndpointStatus::Reset)) => {
                        Self::apply_action(&mut inner, EngineAction::CreateEndpoint { path })?
                            .effects
                    }
                }
            };
            self.execute_effects(effects)?;
        }

        // 5. Reclaim & GC drained waiting endpoints (O(waiting))
        let reclaimable = {
            let inner = self.inner.lock().unwrap();
            inner.machine.reclaimable_endpoint_ids()
        };
        for ep_id in reclaimable {
            let outcome = {
                let mut inner = self.inner.lock().unwrap();
                Self::apply_action(&mut inner, EngineAction::ReclaimEndpoint { ep_id })?
            };
            self.execute_effects(outcome.effects)?;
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
            std::thread::sleep(Duration::from_micros(200));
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

        let inner = self.inner.lock().unwrap();
        inner
            .machine
            .select_route(&local_cands, target_seg_id, &remote_cands, length, now_ns)
            .ok_or_else(|| MagnumError::NotFound("no RDMA route available".into()))
    }

    fn apply_action(inner: &mut EngineInner, action: EngineAction) -> Result<StepOutcome> {
        let outcome = inner.machine.step(action.clone())?;
        if let Some(rec) = inner.recorder.as_mut() {
            rec.record_step(&action, inner.machine.state());
        }
        Ok(outcome)
    }

    /// Flat, non-recursive effect executor.
    fn execute_effects(&self, effects: Vec<EngineEffect>) -> Result<()> {
        for effect in effects {
            match effect {
                EngineEffect::InitiateHandshake { ep_id, path } => {
                    self.spawn_handshake(ep_id, path);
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
                            .ok_or_else(|| MagnumError::NotFound(format!("endpoint {ep_id:?}")))?
                            .path
                    };
                    let local_seg = self.segments.local();
                    let remote_seg = self.segments.get(target_segment)?;
                    let lkey = local_seg
                        .find_buffer(source_addr, length)
                        .and_then(|b| b.lkey_for(path.local_nic))
                        .ok_or_else(|| {
                            MagnumError::NotFound(format!(
                                "lkey for {source_addr:#x} len={length}"
                            ))
                        })?;
                    let rkey = remote_seg
                        .find_buffer(target_addr, length)
                        .and_then(|b| b.rkey_for(path.remote_nic))
                        .ok_or_else(|| {
                            MagnumError::NotFound(format!(
                                "rkey for {target_addr:#x} len={length}"
                            ))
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

    fn spawn_handshake(&self, ep_id: EndpointId, path: PostPath) {
        let tx = self.handshake_tx.clone();
        let backend = Arc::clone(&self.backend);
        let control = Arc::clone(&self.control);
        let segments = Arc::clone(&self.segments);
        let topology = self.topology.clone();
        let segment_name = self.segment_name.clone();
        let num_qps = self.params.endpoint.qp_mul_factor.max(1);

        self.handshake_driver.drive(Box::new(move || {
            let res = (|| -> Result<()> {
                let (local_qp_nums, local_notify_qp) =
                    backend.create_endpoint_qps(ep_id, path.local_nic, num_qps)?;

                let local_nic_name = topology
                    .get_nic(path.local_nic)
                    .ok_or_else(|| MagnumError::NotFound(format!("nic {:?}", path.local_nic)))?
                    .name
                    .clone();

                let target_seg = segments.get(path.remote_segment)?;
                let peer_nic_name = target_seg
                    .memory
                    .topology
                    .get_nic(path.remote_nic)
                    .ok_or_else(|| MagnumError::NotFound(format!("nic {:?}", path.remote_nic)))?
                    .name
                    .clone();

                let (peer_qp_nums, peer_notify_qp) = if path.remote_segment == LOCAL_SEGMENT_ID {
                    (local_qp_nums, local_notify_qp)
                } else {
                    let req = BootstrapDesc {
                        local_segment_name: segment_name,
                        local_nic_name,
                        peer_segment_name: target_seg.name.clone(),
                        peer_nic_name: peer_nic_name.clone(),
                        qp_nums: local_qp_nums,
                        notify_qp_num: local_notify_qp,
                        reply_msg: String::new(),
                    };
                    let reply =
                        control.bootstrap_rdma(&target_seg.memory.rpc_server_addr, req)?;
                    if !reply.reply_msg.is_empty() {
                        return Err(MagnumError::ControlPlane(reply.reply_msg));
                    }
                    (reply.qp_nums, reply.notify_qp_num)
                };

                backend.connect_endpoint_qps(
                    ep_id,
                    &target_seg.name,
                    &peer_nic_name,
                    &peer_qp_nums,
                    peer_notify_qp,
                )?;
                Ok(())
            })();
            let _ = tx.send((ep_id, res));
        }));
    }
}
