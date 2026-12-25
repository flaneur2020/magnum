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

use crate::backend::{GdrRegistrationKind, RdmaBackend};
use crate::control::ControlPlane;
use crate::engine::memory_registry::MemoryRegistry;
use crate::engine::shard::{
    decode_sharded_id, EngineShard, ShardContext, StagedReadRange, MAX_SHARDS, PASSIVE_EP_BASE,
};
use crate::error::{InvariantViolation, MagnumError, Result};
use crate::memory::MemorySpace;
use crate::protocol::itf::ItfTrace;
use crate::protocol::ProtocolConfig;
use crate::segment::{BootstrapDesc, SegmentDesc, SegmentManager};
use crate::topology::Topology;
use crate::types::{
    BatchId, Clock, EndpointId, MemoryOptions, Notification, OpCode, RdmaParams, ResourceCounts,
    SegmentId, SystemClock, TaskStatus, TransferRequest, LOCAL_SEGMENT_ID,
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
            self.topology.clone(),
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

        let ctx = Arc::new(ShardContext {
            segment_name: self.segment_name,
            params: self.params,
            topology: self.topology,
            clock,
            memory: self.memory,
            backend: self.backend,
            control: Arc::clone(&self.control),
            segments,
            handshake_driver,
        });

        let inbound_notifications = Arc::new(Mutex::new(Vec::new()));

        let engine = Arc::new(TransferEngine {
            rpc_addr,
            ctx,
            registry,
            shards,
            next_batch_shard: AtomicUsize::new(0),
            active_workers: AtomicUsize::new(0),
            inbound_notifications: Arc::clone(&inbound_notifications),
        });

        engine.install_control_handlers(inbound_notifications);
        self.control.publish_segment(local_desc)?;

        Ok(engine)
    }
}

/// High-level sharded, shared-nothing RDMA Transfer Engine facade.
///
/// Orchestrates independent [`EngineShard`] workers, [`MemoryRegistry`] (host + GPU/GDR),
/// and [`ControlPlane`] without any global protocol lock.
pub struct TransferEngine {
    rpc_addr: String,
    ctx: Arc<ShardContext>,
    registry: MemoryRegistry,
    shards: Vec<Arc<EngineShard>>,
    next_batch_shard: AtomicUsize,
    pub(crate) active_workers: AtomicUsize,
    inbound_notifications: Arc<Mutex<Vec<Notification>>>,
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
        let backend_for_bs = Arc::clone(&self.ctx.backend);
        let seg_name_for_bs = self.ctx.segment_name.clone();
        let num_qps = self.ctx.params.endpoint.qp_mul_factor.max(1);
        let topo_for_bs = self.ctx.topology.clone();
        let next_passive_ep = Arc::new(AtomicU64::new(PASSIVE_EP_BASE));

        self.ctx
            .control
            .register_bootstrap_handler(Arc::new(move |req: BootstrapDesc| {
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

        self.ctx
            .control
            .register_notify_handler(Arc::new(move |notif: Notification| {
                inbound_notifications.lock().unwrap().push(notif);
                Ok(())
            }));
    }

    pub fn segment_name(&self) -> &str {
        &self.ctx.segment_name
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
            shard.enable_trace_recording();
        }
    }

    /// Export recorded ITF trace from shard 0 (if recording was enabled).
    pub fn take_itf_trace(&self) -> Option<ItfTrace> {
        self.take_shard_itf_trace(0)
    }

    /// Export recorded ITF trace from a specific shard.
    pub fn take_shard_itf_trace(&self, shard_id: usize) -> Option<ItfTrace> {
        self.shards.get(shard_id)?.take_itf_trace()
    }

    /// Verify all formal protocol safety invariants across every shard.
    pub fn check_invariants(&self) -> std::result::Result<(), InvariantViolation> {
        for shard in &self.shards {
            shard.check_invariants()?;
        }
        Ok(())
    }

    /// Aggregate active protocol resources across all shards.
    pub fn active_resource_counts(&self) -> ResourceCounts {
        let mut total = ResourceCounts::default();
        for shard in &self.shards {
            let c = shard.resource_counts();
            total.queued_slices += c.queued_slices;
            total.inflight_slices += c.inflight_slices;
            total.sieve_waiting += c.sieve_waiting;
            total.active_quota_bytes += c.active_quota_bytes;
        }
        total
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

    /// Inspect the NUMA-local host location of a staged GPU buffer's companion bounce buffer.
    pub fn buffer_staging_location(&self, addr: u64) -> Option<String> {
        self.registry.staging_location(addr)
    }

    pub fn write_local_buffer(&self, addr: u64, offset: usize, data: &[u8]) -> Result<()> {
        self.ctx.memory.write(addr, offset, data)
    }

    pub fn read_local_buffer(&self, addr: u64, offset: usize, len: usize) -> Result<Vec<u8>> {
        self.ctx.memory.read(addr, offset, len)
    }

    // =========================================================================
    // Segment management
    // =========================================================================

    pub fn open_segment(&self, segment_name: &str) -> Result<SegmentId> {
        if segment_name == self.ctx.segment_name {
            return Ok(LOCAL_SEGMENT_ID);
        }
        let desc = self.ctx.control.fetch_segment(segment_name)?;
        let remote_topo = desc.memory.topology.clone();
        let seg_id = self.ctx.segments.open_remote(desc);
        for shard in &self.shards {
            shard.load_peer_topology(seg_id, &self.ctx.topology, &remote_topo);
        }
        Ok(seg_id)
    }

    pub fn close_segment(&self, id: SegmentId) -> Result<()> {
        self.ctx.segments.close_remote(id)
    }

    pub fn get_segment_desc(&self, id: SegmentId) -> Result<Arc<SegmentDesc>> {
        self.ctx.segments.get(id)
    }

    // =========================================================================
    // Sharded Batch & Transfer API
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
        shard.allocate_batch(max_size)
    }

    pub fn free_batch(&self, batch_id: BatchId) -> Result<()> {
        let (shard, local_batch) = self.resolve_batch(batch_id)?;
        shard.free_batch(local_batch)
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

        let local_seg = self.ctx.segments.local();
        let mut effective_requests = Vec::with_capacity(requests.len());
        let mut staged_read_ranges = Vec::new();

        for mut req in requests {
            if req.length > 0 && local_seg.find_buffer(req.source_addr, req.length).is_none() {
                return Err(MagnumError::NotFound(format!(
                    "local buffer out of bounds: addr={:#x}, length={}",
                    req.source_addr, req.length
                )));
            }
            let target_seg = self.ctx.segments.get(req.target_id)?;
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
                            self.ctx
                                .memory
                                .copy_between(gpu_addr, staged_src, req.length as usize)?;
                        }
                        OpCode::Read => {
                            staged_read_ranges.push(StagedReadRange {
                                staging_base: staged_src,
                                gpu_base: gpu_addr,
                                length: req.length,
                            });
                        }
                    }
                    req.source_addr = staged_src;
                }
            }
            effective_requests.push(req);
        }

        shard.submit_transfer(
            &self.ctx,
            local_batch,
            effective_requests,
            notification,
            &staged_read_ranges,
        )
    }

    pub fn get_task_status(&self, batch_id: BatchId, task_idx: usize) -> Result<TaskStatus> {
        let (shard, local_batch) = self.resolve_batch(batch_id)?;
        shard.task_status(local_batch, task_idx)
    }

    pub fn get_overall_status(&self, batch_id: BatchId) -> Result<TaskStatus> {
        let (shard, local_batch) = self.resolve_batch(batch_id)?;
        shard.overall_status(local_batch)
    }

    pub fn send_notification(&self, target_id: SegmentId, notif: Notification) -> Result<()> {
        let seg = self.ctx.segments.get(target_id)?;
        self.ctx.backend.send_notification(&seg.name, notif)
    }

    pub fn receive_notifications(&self) -> Result<Vec<Notification>> {
        let mut out = self.ctx.backend.poll_notifications()?;
        let mut cp_notifs = self.inbound_notifications.lock().unwrap();
        out.append(&mut *cp_notifs);
        Ok(out)
    }

    // =========================================================================
    // Progress driving & adaptive waiting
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
        shard.poll_work(&self.ctx, &self.shards)
    }

    /// Wait until `batch_id` reaches a terminal status or `timeout` elapses,
    /// using adaptive spin-then-sleep backoff to minimize tail latency.
    pub fn wait_batch(&self, batch_id: BatchId, timeout: Duration) -> Result<TaskStatus> {
        let shard_id = self.shard_of_batch(batch_id)?;
        let deadline = Instant::now() + timeout;
        let mut spins: u32 = 0;
        loop {
            if self.active_workers.load(Ordering::Acquire) == 0 {
                self.poll_shard(shard_id)?;
            }
            let status = self.get_overall_status(batch_id)?;
            if status.status.is_terminal() || Instant::now() >= deadline {
                return Ok(status);
            }
            spins = spins.saturating_add(1);
            if spins < 16 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_micros(100));
            }
        }
    }
}
