mod memory_registry;
mod shard;
mod worker;

pub use worker::{
    HandshakeDriver, QueuedHandshakeDriver, ShardedWorkerGuard, ThreadedHandshakeDriver,
    WorkerErrorHandler,
};

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::backend::{GdrRegistrationKind, RdmaBackend, RdmaWorkCompletion, RdmaWr, WcStatus};
use crate::control::ControlPlane;
use crate::engine::memory_registry::MemoryRegistry;
use crate::engine::shard::{
    decode_sharded_id, encode_sharded_id, EngineShard, HandshakeResult, StagedReadCopy, MAX_SHARDS,
    PASSIVE_EP_BASE,
};
use crate::error::{InvariantViolation, MagnumError, Result};
use crate::memory::MemorySpace;
use crate::protocol::itf::{ItfTrace, TraceRecorder};
use crate::protocol::{EndpointStatus, EngineAction, EngineEffect, ProtocolConfig, SliceState};
use crate::segment::{BootstrapDesc, SegmentDesc, SegmentManager};
use crate::topology::Topology;
use crate::types::{
    BatchId, Clock, EndpointId, MemoryOptions, Notification, OpCode, PostPath, RdmaParams,
    SegmentId, SliceId, SystemClock, TaskStatus, TimestampNs, TransferRequest, LOCAL_SEGMENT_ID,
};

/// Fluent builder for [`TransferEngine`], eliminating positional constructor bloat.
pub struct EngineBuilder {
    segment_name: String,
    machine_id: Option<String>,
    topology: Topology,
    params: RdmaParams,
    memory: Arc<dyn MemorySpace>,
    backend: Arc<dyn RdmaBackend>,
    control: Arc<dyn ControlPlane>,
    clock: Option<Arc<dyn Clock>>,
    handshake_driver: Option<Arc<dyn HandshakeDriver>>,
}

impl EngineBuilder {
    pub fn new(
        segment_name: impl Into<String>,
        topology: Topology,
        memory: Arc<dyn MemorySpace>,
        backend: Arc<dyn RdmaBackend>,
        control: Arc<dyn ControlPlane>,
    ) -> Self {
        Self {
            segment_name: segment_name.into(),
            machine_id: None,
            topology,
            params: RdmaParams::default(),
            memory,
            backend,
            control,
            clock: None,
            handshake_driver: None,
        }
    }

    pub fn machine_id(mut self, machine_id: impl Into<String>) -> Self {
        self.machine_id = Some(machine_id.into());
        self
    }

    pub fn params(mut self, params: RdmaParams) -> Self {
        self.params = params;
        self
    }

    pub fn clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = Some(clock);
        self
    }

    pub fn handshake_driver(mut self, driver: Arc<dyn HandshakeDriver>) -> Self {
        self.handshake_driver = Some(driver);
        self
    }

    pub fn build(self) -> Result<Arc<TransferEngine>> {
        let num_shards = self.params.workers.num_workers.max(1);
        if num_shards > MAX_SHARDS {
            return Err(MagnumError::InvalidArgument(format!(
                "num_workers ({num_shards}) exceeds MAX_SHARDS ({MAX_SHARDS})"
            )));
        }

        let rpc_addr = self.control.local_addr().to_string();
        let machine_id = self
            .machine_id
            .unwrap_or_else(|| format!("machine-{}", self.segment_name));
        let clock = self.clock.unwrap_or_else(|| Arc::new(SystemClock::new()));
        let handshake_driver = self
            .handshake_driver
            .unwrap_or_else(|| Arc::new(ThreadedHandshakeDriver));

        let mut local_desc = SegmentDesc::new(
            self.segment_name.clone(),
            machine_id,
            self.topology.clone(),
            rpc_addr.clone(),
        );
        local_desc.memory.devices = self.backend.devices();

        let segments = Arc::new(SegmentManager::new(local_desc.clone()));
        let registry = MemoryRegistry::new(
            self.params.gdr_mode,
            Arc::clone(&self.memory),
            Arc::clone(&self.backend),
            Arc::clone(&self.control),
            Arc::clone(&segments),
        );

        let proto_cfg = ProtocolConfig {
            num_qps_per_endpoint: self.params.endpoint.qp_mul_factor.max(1),
            max_qp_wr: self.params.endpoint.max_qp_wr.max(1),
            max_endpoints: self.params.endpoint.endpoint_store_cap.max(1),
            max_retry_count: self.params.workers.max_retry_count.max(1),
            block_size: self.params.workers.block_size.max(1),
            slice_timeout_ns: self.params.workers.slice_timeout_ns,
            rail_error_threshold: self.params.workers.rail_error_threshold,
            rail_error_window_ns: self.params.workers.rail_error_window_ns,
            rail_cooldown_ns: self.params.workers.rail_cooldown_ns,
            rail_max_cooldown_ns: self.params.workers.rail_max_cooldown_ns,
        };

        let shards: Vec<Arc<EngineShard>> = (0..num_shards)
            .map(|shard_id| {
                Arc::new(EngineShard::new(
                    shard_id,
                    proto_cfg.clone(),
                    &self.topology,
                ))
            })
            .collect();

        let inbound_notifications = Arc::new(Mutex::new(Vec::new()));

        let engine = Arc::new(TransferEngine {
            segment_name: self.segment_name.clone(),
            rpc_addr,
            params: self.params,
            topology: self.topology.clone(),
            clock,
            memory: self.memory,
            backend: Arc::clone(&self.backend),
            control: Arc::clone(&self.control),
            segments,
            registry,
            shards,
            next_batch_shard: AtomicUsize::new(0),
            active_workers: AtomicUsize::new(0),
            inbound_notifications: Arc::clone(&inbound_notifications),
            handshake_driver,
        });

        engine.install_control_handlers(inbound_notifications);
        self.control.publish_segment(local_desc)?;

        Ok(engine)
    }
}

/// High-level sharded, shared-nothing RDMA Transfer Engine orchestrating per-shard
/// pure Sans-I/O [`crate::protocol::ProtocolMachine`] instances alongside
/// [`MemorySpace`], [`RdmaBackend`], and [`ControlPlane`].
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
    registry: MemoryRegistry,
    shards: Vec<Arc<EngineShard>>,
    next_batch_shard: AtomicUsize,
    pub(crate) active_workers: AtomicUsize,
    inbound_notifications: Arc<Mutex<Vec<Notification>>>,
    handshake_driver: Arc<dyn HandshakeDriver>,
}

impl TransferEngine {
    /// Start configuring a new [`TransferEngine`] via [`EngineBuilder`].
    pub fn builder(
        segment_name: impl Into<String>,
        topology: Topology,
        memory: Arc<dyn MemorySpace>,
        backend: Arc<dyn RdmaBackend>,
        control: Arc<dyn ControlPlane>,
    ) -> EngineBuilder {
        EngineBuilder::new(segment_name, topology, memory, backend, control)
    }

    fn install_control_handlers(&self, inbound_notifications: Arc<Mutex<Vec<Notification>>>) {
        let backend_for_bs = Arc::clone(&self.backend);
        let seg_name_for_bs = self.segment_name.clone();
        let num_qps = self.params.endpoint.qp_mul_factor.max(1);
        let topo_for_bs = self.topology.clone();
        let next_passive_ep = Arc::new(AtomicU64::new(PASSIVE_EP_BASE));

        self.control.register_bootstrap_handler(Arc::new(move |req: BootstrapDesc| {
            let local_nic = topo_for_bs
                .get_nic_id(&req.peer_nic_name)
                .ok_or_else(|| MagnumError::NotFound(format!("device {}", req.peer_nic_name)))?;
            let passive_ep_id = EndpointId(next_passive_ep.fetch_add(1, Ordering::SeqCst));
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
        }));

        self.control
            .register_notify_handler(Arc::new(move |notif: Notification| {
                inbound_notifications.lock().unwrap().push(notif);
                Ok(())
            }));
    }

    pub fn segment_name(&self) -> &str {
        &self.segment_name
    }

    pub fn rpc_addr(&self) -> &str {
        &self.rpc_addr
    }

    /// Number of independent shared-nothing engine shards.
    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    /// Return the owning shard index for a [`BatchId`].
    pub fn shard_of_batch(&self, batch_id: BatchId) -> Result<usize> {
        let (shard_id, _) = decode_sharded_id(batch_id.0);
        if shard_id >= self.shards.len() {
            return Err(MagnumError::NotFound(format!("batch {batch_id:?}")));
        }
        Ok(shard_id)
    }

    fn resolve_batch(&self, batch_id: BatchId) -> Result<(&Arc<EngineShard>, BatchId)> {
        let (shard_id, local_id) = decode_sharded_id(batch_id.0);
        let shard = self
            .shards
            .get(shard_id)
            .ok_or_else(|| MagnumError::NotFound(format!("batch {batch_id:?}")))?;
        Ok((shard, BatchId(local_id)))
    }

    /// Spawn one dedicated background worker thread per shard for parallel progress.
    pub fn start_workers(self: &Arc<Self>) -> ShardedWorkerGuard {
        ShardedWorkerGuard::spawn(Arc::clone(self), None)
    }

    /// Spawn background per-shard workers with an error callback invoked whenever
    /// any shard poll returns `Err`.
    pub fn start_workers_with_error_handler(
        self: &Arc<Self>,
        on_error: WorkerErrorHandler,
    ) -> ShardedWorkerGuard {
        ShardedWorkerGuard::spawn(Arc::clone(self), Some(on_error))
    }

    /// Enable ITF trace recording on all shards for offline Quint analysis.
    pub fn enable_trace_recording(&self) {
        for shard in &self.shards {
            let mut st = shard.state.lock().unwrap();
            let mut rec = TraceRecorder::new();
            rec.record_initial(st.machine.state());
            st.recorder = Some(rec);
        }
    }

    /// Export recorded ITF trace from shard 0 (if recording was enabled).
    pub fn take_itf_trace(&self) -> Option<ItfTrace> {
        self.take_shard_itf_trace(0)
    }

    /// Export recorded ITF trace from a specific shard.
    pub fn take_shard_itf_trace(&self, shard_id: usize) -> Option<ItfTrace> {
        let shard = self.shards.get(shard_id)?;
        let mut st = shard.state.lock().unwrap();
        st.recorder.take().map(TraceRecorder::into_itf)
    }

    /// Verify all formal protocol safety invariants across every shard.
    pub fn check_invariants(&self) -> std::result::Result<(), InvariantViolation> {
        for shard in &self.shards {
            let st = shard.state.lock().unwrap();
            st.machine.check_invariants()?;
        }
        Ok(())
    }

    /// Aggregate active counts `(queued_slices, inflight_slices, sieve_waiting, total_active_quota_bytes)`
    /// across all shards for quiescence and liveness assertions in DST.
    pub fn active_resource_counts(&self) -> (usize, usize, usize, u64) {
        let mut queued = 0usize;
        let mut inflight = 0usize;
        let mut waiting = 0usize;
        let mut quota_sum = 0u64;
        for shard in &self.shards {
            let st = shard.state.lock().unwrap();
            let m = st.machine.state();
            queued += m.queued_slices.len();
            inflight += m.inflight_slices.len();
            waiting += m.sieve.waiting_len();
            quota_sum += m.quota.devices.values().map(|d| d.active_bytes).sum::<u64>();
        }
        (queued, inflight, waiting, quota_sum)
    }

    // =========================================================================
    // Memory management (delegated to `MemoryRegistry`)
    // =========================================================================

    pub fn allocate_local_memory(&self, size: usize, options: MemoryOptions) -> Result<u64> {
        self.registry.allocate(size, options)
    }

    pub fn free_local_memory(&self, addr: u64) -> Result<()> {
        self.registry.free(addr)
    }

    pub fn register_local_memory(
        &self,
        addr: u64,
        length: u64,
        options: MemoryOptions,
    ) -> Result<()> {
        self.registry.register(addr, length, options)
    }

    pub fn unregister_local_memory(&self, addr: u64) -> Result<()> {
        self.registry.unregister(addr)
    }

    /// Inspect how a registered local buffer at `addr` was registered with the RDMA HCA.
    pub fn buffer_gdr_kind(&self, addr: u64) -> Option<GdrRegistrationKind> {
        self.registry.gdr_kind(addr)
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
        for shard in &self.shards {
            let mut st = shard.state.lock().unwrap();
            st.machine
                .load_peer_topology(seg_id, &self.topology, &remote_topo);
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
    // Sharded Batch & Transfer API (zero global protocol lock)
    // =========================================================================

    pub fn allocate_batch(&self, max_size: usize) -> Result<BatchId> {
        let shard_id = self.next_batch_shard.fetch_add(1, Ordering::Relaxed) % self.shards.len();
        self.allocate_batch_on_shard(shard_id, max_size)
    }

    pub fn allocate_batch_on_shard(&self, shard_id: usize, max_size: usize) -> Result<BatchId> {
        let shard = self
            .shards
            .get(shard_id)
            .ok_or_else(|| MagnumError::InvalidArgument(format!("invalid shard_id {shard_id}")))?;
        let mut st = shard.state.lock().unwrap();
        let outcome =
            EngineShard::apply_action(&mut st, EngineAction::AllocateBatch { max_size })?;
        let local_batch = outcome.created_batch.ok_or_else(|| {
            MagnumError::InvalidState("AllocateBatch did not return BatchId".into())
        })?;
        Ok(BatchId(encode_sharded_id(shard_id, local_batch.0)))
    }

    pub fn free_batch(&self, batch_id: BatchId) -> Result<()> {
        let (shard, local_batch) = self.resolve_batch(batch_id)?;
        let mut st = shard.state.lock().unwrap();
        let _ = EngineShard::apply_action(
            &mut st,
            EngineAction::FreeBatch {
                batch_id: local_batch,
            },
        )?;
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
        let (shard, local_batch) = self.resolve_batch(batch_id)?;

        let local_seg = self.segments.local();
        let mut effective_requests = Vec::with_capacity(requests.len());
        let mut staged_read_ranges: Vec<(u64, u64, u64)> = Vec::new();

        for mut req in requests {
            if req.length > 0 && local_seg.find_buffer(req.source_addr, req.length).is_none() {
                return Err(MagnumError::NotFound(format!(
                    "local buffer out of bounds: addr={:#x}, length={}",
                    req.source_addr, req.length
                )));
            }
            let target_seg = self.segments.get(req.target_id)?;
            if req.length > 0 {
                let Some(remote_buf) = target_seg.find_buffer(req.target_addr, req.length) else {
                    return Err(MagnumError::NotFound(format!(
                        "remote buffer out of bounds: addr={:#x}, length={}",
                        req.target_addr, req.length
                    )));
                };
                if remote_buf.mem_type.is_device() && !remote_buf.gdr_registered {
                    return Err(MagnumError::Transport(format!(
                        "remote GPU buffer at {:#x} ({}) is not GDR-registered",
                        req.target_addr, remote_buf.location
                    )));
                }
            }

            if req.length > 0 {
                if let Some(staged_src) = self.registry.staging_addr_for(req.source_addr, req.length)
                {
                    let gpu_addr = req.source_addr;
                    match req.opcode {
                        OpCode::Write => {
                            self.memory
                                .copy_between(gpu_addr, staged_src, req.length as usize)?;
                        }
                        OpCode::Read => {
                            staged_read_ranges.push((staged_src, gpu_addr, req.length));
                        }
                    }
                    req.source_addr = staged_src;
                }
            }
            effective_requests.push(req);
        }

        let now_ns = self.clock.now_ns();
        let outcome = {
            let mut st = shard.state.lock().unwrap();
            let outcome = EngineShard::apply_action(
                &mut st,
                EngineAction::SubmitTransfer {
                    batch_id: local_batch,
                    requests: effective_requests,
                    notification,
                    now_ns,
                },
            )?;

            if !staged_read_ranges.is_empty() {
                let mut new_staged = Vec::new();
                for &sid in &outcome.created_slices {
                    if let Some(slice) = st.machine.state().slices.get(&sid) {
                        for &(stage_base, gpu_base, range_len) in &staged_read_ranges {
                            if slice.source_addr >= stage_base
                                && slice.source_addr + slice.length <= stage_base + range_len
                            {
                                let off = slice.source_addr - stage_base;
                                new_staged.push((
                                    sid,
                                    StagedReadCopy {
                                        staging_addr: slice.source_addr,
                                        gpu_addr: gpu_base + off,
                                        length: slice.length,
                                    },
                                ));
                                break;
                            }
                        }
                    }
                }
                for (sid, copy) in new_staged {
                    st.staged_reads.insert(sid, copy);
                }
            }

            outcome
        };
        self.execute_effects(shard, outcome.effects)?;
        Ok(())
    }

    pub fn get_task_status(&self, batch_id: BatchId, task_idx: usize) -> Result<TaskStatus> {
        let (shard, local_batch) = self.resolve_batch(batch_id)?;
        let st = shard.state.lock().unwrap();
        st.machine.task_status(local_batch, task_idx)
    }

    pub fn get_overall_status(&self, batch_id: BatchId) -> Result<TaskStatus> {
        let (shard, local_batch) = self.resolve_batch(batch_id)?;
        let st = shard.state.lock().unwrap();
        st.machine.overall_status(local_batch)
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
    // Per-shard non-blocking progress loop
    // =========================================================================

    pub fn poll_once(&self) -> Result<()> {
        for shard_id in 0..self.shards.len() {
            self.poll_shard(shard_id)?;
        }
        Ok(())
    }

    pub fn poll_shard(&self, shard_id: usize) -> Result<()> {
        let _ = self.poll_shard_work(shard_id)?;
        Ok(())
    }

    pub(crate) fn poll_shard_work(&self, shard_id: usize) -> Result<bool> {
        let shard = self
            .shards
            .get(shard_id)
            .ok_or_else(|| MagnumError::InvalidArgument(format!("invalid shard_id {shard_id}")))?;
        let _poll_guard = shard.poll_lock.lock().unwrap();
        let now_ns = self.clock.now_ns();
        let mut did_work = false;

        // 1. Drain completed async handshakes for this shard
        let finished_handshakes: Vec<HandshakeResult> = {
            let rx = shard.handshake_rx.lock().unwrap();
            let mut list = Vec::new();
            while let Ok(res) = rx.try_recv() {
                list.push(res);
            }
            list
        };
        for (local_ep_id, res) in finished_handshakes {
            did_work = true;
            let action = match res {
                Ok(()) => EngineAction::EndpointConnected { ep_id: local_ep_id },
                Err(_) => EngineAction::EndpointConnectFailed {
                    ep_id: local_ep_id,
                    now_ns,
                },
            };
            let outcome = {
                let mut st = shard.state.lock().unwrap();
                EngineShard::apply_action(&mut st, action)?
            };
            self.execute_effects(shard, outcome.effects)?;
        }

        // 2. Check software timeouts on this shard (O(inflight))
        let timed_out = {
            let st = shard.state.lock().unwrap();
            st.machine.timed_out_slice_ids(now_ns)
        };
        for slice_id in timed_out {
            did_work = true;
            let outcome = {
                let mut st = shard.state.lock().unwrap();
                let outcome = EngineShard::apply_action(
                    &mut st,
                    EngineAction::TimeoutSlice { slice_id, now_ns },
                )?;
                if matches!(
                    st.machine.state().slices.get(&slice_id).map(|s| s.state),
                    Some(SliceState::Failed | SliceState::Timeout | SliceState::Canceled)
                ) {
                    st.staged_reads.remove(&slice_id);
                }
                outcome
            };
            self.execute_effects(shard, outcome.effects)?;
        }

        // 3. Poll RDMA CQ completions for this shard
        let completions = self.poll_completions_for_shard(shard)?;
        for wc in completions {
            did_work = true;
            let (_, local_slice_raw) = decode_sharded_id(wc.slice_id.0);
            let local_slice_id = SliceId(local_slice_raw);

            if wc.status == WcStatus::Success {
                let copy_opt = {
                    let mut st = shard.state.lock().unwrap();
                    st.staged_reads.remove(&local_slice_id)
                };
                if let Some(copy) = copy_opt {
                    self.memory
                        .copy_between(copy.staging_addr, copy.gpu_addr, copy.length as usize)?;
                }
            }

            let action = match wc.status {
                WcStatus::Success => EngineAction::CompleteSliceOk {
                    slice_id: local_slice_id,
                    now_ns,
                },
                WcStatus::FlushErr => EngineAction::CompleteSliceErr {
                    slice_id: local_slice_id,
                    is_flush: true,
                    now_ns,
                },
                WcStatus::RetryExceeded | WcStatus::TransportErr(_) => {
                    EngineAction::CompleteSliceErr {
                        slice_id: local_slice_id,
                        is_flush: false,
                        now_ns,
                    }
                }
            };
            let outcome = {
                let mut st = shard.state.lock().unwrap();
                let outcome = EngineShard::apply_action(&mut st, action)?;
                if matches!(
                    st.machine
                        .state()
                        .slices
                        .get(&local_slice_id)
                        .map(|s| s.state),
                    Some(SliceState::Failed | SliceState::Timeout | SliceState::Canceled)
                ) {
                    st.staged_reads.remove(&local_slice_id);
                }
                outcome
            };
            self.execute_effects(shard, outcome.effects)?;
        }

        // 4. Schedule Queued slices on this shard (O(queued))
        let queued = {
            let st = shard.state.lock().unwrap();
            st.machine
                .queued_slice_ids()
                .into_iter()
                .filter_map(|sid| {
                    let s = st.machine.state().slices.get(&sid)?;
                    Some((sid, s.source_addr, s.target_segment, s.target_addr, s.length))
                })
                .collect::<Vec<_>>()
        };

        for (slice_id, src_addr, target_seg_id, dst_addr, length) in queued {
            let path =
                self.select_route(shard, src_addr, target_seg_id, dst_addr, length, now_ns)?;
            let effects = {
                let mut st = shard.state.lock().unwrap();
                match st.machine.active_endpoint_for(&path) {
                    Some((ep_id, EndpointStatus::Ready)) => {
                        let start_qp = st.qp_rr;
                        st.qp_rr = st.qp_rr.wrapping_add(1);
                        if let Some(qp_index) = st.machine.find_ready_qp(ep_id, start_qp) {
                            did_work = true;
                            EngineShard::apply_action(
                                &mut st,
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
                    Some((_, EndpointStatus::Handshaking)) => Vec::new(),
                    None | Some((_, EndpointStatus::Reset)) => {
                        did_work = true;
                        EngineShard::apply_action(&mut st, EngineAction::CreateEndpoint { path })?
                            .effects
                    }
                }
            };
            self.execute_effects(shard, effects)?;
        }

        // 5. Reclaim & GC drained waiting endpoints on this shard (O(waiting))
        let reclaimable = {
            let st = shard.state.lock().unwrap();
            st.machine.reclaimable_endpoint_ids()
        };
        for ep_id in reclaimable {
            did_work = true;
            let outcome = {
                let mut st = shard.state.lock().unwrap();
                EngineShard::apply_action(&mut st, EngineAction::ReclaimEndpoint { ep_id })?
            };
            self.execute_effects(shard, outcome.effects)?;
        }

        Ok(did_work)
    }

    fn poll_completions_for_shard(&self, shard: &EngineShard) -> Result<Vec<RdmaWorkCompletion>> {
        if self.backend.capabilities().sharded_cq {
            return self.backend.poll_cq(Some(shard.shard_id), 64);
        }

        let mut own = Vec::new();
        {
            let rx = shard.cq_rx.lock().unwrap();
            while let Ok(wc) = rx.try_recv() {
                own.push(wc);
            }
        }
        let polled = self.backend.poll_cq(None, 64)?;
        for wc in polled {
            let (owner_shard, _) = decode_sharded_id(wc.slice_id.0);
            if owner_shard == shard.shard_id {
                own.push(wc);
            } else if let Some(target) = self.shards.get(owner_shard) {
                let _ = target.cq_tx.send(wc);
            }
        }
        Ok(own)
    }

    pub fn wait_batch(&self, batch_id: BatchId, timeout: Duration) -> Result<TaskStatus> {
        let shard_id = self.shard_of_batch(batch_id)?;
        let deadline = Instant::now() + timeout;
        loop {
            if self.active_workers.load(Ordering::Acquire) == 0 {
                self.poll_shard(shard_id)?;
            }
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
        shard: &EngineShard,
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

        let st = shard.state.lock().unwrap();
        st.machine
            .select_route(&local_cands, target_seg_id, &remote_cands, length, now_ns)
            .ok_or_else(|| MagnumError::NotFound("no RDMA route available".into()))
    }

    fn execute_effects(&self, shard: &EngineShard, effects: Vec<EngineEffect>) -> Result<()> {
        let shard_id = shard.shard_id;
        for effect in effects {
            match effect {
                EngineEffect::InitiateHandshake { ep_id, path } => {
                    self.spawn_handshake(shard, ep_id, path);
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
                        let st = shard.state.lock().unwrap();
                        st.machine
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

                    let backend_slice_id = SliceId(encode_sharded_id(shard_id, slice_id.0));
                    let backend_ep_id = EndpointId(encode_sharded_id(shard_id, ep_id.0));

                    self.backend.post_rdma(RdmaWr {
                        shard_id,
                        slice_id: backend_slice_id,
                        ep_id: backend_ep_id,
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
                    let backend_ep_id = EndpointId(encode_sharded_id(shard_id, ep_id.0));
                    self.backend.reset_endpoint_qps(backend_ep_id)?;
                }

                EngineEffect::DestroyEndpoint { ep_id } => {
                    let backend_ep_id = EndpointId(encode_sharded_id(shard_id, ep_id.0));
                    self.backend.destroy_endpoint_qps(backend_ep_id)?;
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

    fn spawn_handshake(&self, shard: &EngineShard, local_ep_id: EndpointId, path: PostPath) {
        let shard_id = shard.shard_id;
        let backend_ep_id = EndpointId(encode_sharded_id(shard_id, local_ep_id.0));
        let tx = shard.handshake_tx.clone();
        let backend = Arc::clone(&self.backend);
        let control = Arc::clone(&self.control);
        let segments = Arc::clone(&self.segments);
        let topology = self.topology.clone();
        let segment_name = self.segment_name.clone();
        let num_qps = self.params.endpoint.qp_mul_factor.max(1);

        self.handshake_driver.drive(Box::new(move || {
            let res = (|| -> Result<()> {
                let (local_qp_nums, local_notify_qp) =
                    backend.create_endpoint_qps(backend_ep_id, path.local_nic, num_qps)?;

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
                    backend_ep_id,
                    &target_seg.name,
                    &peer_nic_name,
                    &peer_qp_nums,
                    peer_notify_qp,
                )?;
                Ok(())
            })();
            let _ = tx.send((local_ep_id, res));
        }));
    }
}
