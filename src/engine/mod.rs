pub(crate) mod ids;
mod memory_registry;
mod shard;
mod worker;

#[cfg(feature = "dst")]
pub(crate) use ids::encode_shard_slice_id;
pub(crate) use ids::PASSIVE_EP_BASE;
pub use memory_registry::LocalBufferInfo;
pub use worker::{
    HandshakeDriver, QueuedHandshakeDriver, ShardedWorkerGuard, ThreadedHandshakeDriver,
    WorkerErrorHandler,
};

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Upper bound on queued unread control-plane notifications per engine.
const MAX_INBOUND_NOTIFICATIONS: usize = 1024;

use crate::backend::sharded_cq::adapt_backend_for_shards;
use crate::backend::RdmaBackend;
use crate::control::ControlPlane;
use crate::engine::ids::{LocalBatchId, MAX_SHARDS};
use crate::engine::memory_registry::MemoryRegistry;
use crate::engine::shard::{EngineShard, ShardContext};
use crate::error::{InvariantViolation, MagnumError, Result};
use crate::memory::MemorySpace;
#[cfg(feature = "dst")]
use crate::protocol::itf::ItfTrace;
use crate::protocol::ProtocolConfig;
use crate::segment::{BootstrapDesc, SegmentDesc, SegmentManager};
use crate::topology::Topology;
use crate::types::{
    BatchId, Clock, EndpointId, MemoryOptions, Notification, RdmaParams, ResourceCounts, SegmentId,
    SystemClock, TaskStatus, TransferRequest, LOCAL_SEGMENT_ID,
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
        let handshake_driver = match self.handshake_driver {
            Some(driver) => driver,
            None => Arc::new(ThreadedHandshakeDriver::try_new()?),
        };

        let backend = adapt_backend_for_shards(self.backend, num_shards);

        let mut local_desc = SegmentDesc::new(
            self.segment_name.clone(),
            machine_id,
            self.topology.clone(),
            rpc_addr.clone(),
        );
        local_desc.memory.devices = backend.devices();

        let segments = Arc::new(SegmentManager::new(local_desc.clone()));
        let registry = Arc::new(MemoryRegistry::new(
            self.params.gdr_mode,
            self.topology.clone(),
            Arc::clone(&self.memory),
            Arc::clone(&backend),
            Arc::clone(&self.control),
            Arc::clone(&segments),
        ));

        let proto_cfg = ProtocolConfig::from_params(&self.params);

        let ctx = Arc::new(ShardContext {
            segment_name: self.segment_name,
            params: self.params,
            topology: self.topology,
            clock,
            memory: self.memory,
            backend,
            control: Arc::clone(&self.control),
            segments,
            registry,
            handshake_driver,
        });

        let shards: Vec<Arc<EngineShard>> = (0..num_shards)
            .map(|shard_id| {
                Arc::new(EngineShard::new(
                    shard_id,
                    proto_cfg.clone(),
                    Arc::clone(&ctx),
                ))
            })
            .collect();

        let (notify_tx, notify_rx) = mpsc::sync_channel::<Notification>(MAX_INBOUND_NOTIFICATIONS);

        let engine = Arc::new(TransferEngine {
            rpc_addr,
            ctx,
            shards,
            next_batch_shard: AtomicUsize::new(0),
            workers_running: AtomicBool::new(false),
            notify_rx: Mutex::new(notify_rx),
            passive_eps: Arc::new(Mutex::new(VecDeque::new())),
        });

        engine.install_control_handlers(notify_tx);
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
    shards: Vec<Arc<EngineShard>>,
    next_batch_shard: AtomicUsize,
    pub(crate) workers_running: AtomicBool,
    notify_rx: Mutex<Receiver<Notification>>,
    passive_eps: Arc<Mutex<VecDeque<EndpointId>>>,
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

    fn install_control_handlers(&self, notify_tx: SyncSender<Notification>) {
        let backend_for_bs = Arc::clone(&self.ctx.backend);
        let seg_name_for_bs = self.ctx.segment_name.clone();
        let num_qps = self.ctx.params.endpoint.qp_mul_factor.max(1);
        let max_passive_eps = self
            .ctx
            .params
            .endpoint
            .endpoint_store_cap
            .max(1)
            .saturating_mul(self.shards.len().max(1));
        let topo_for_bs = self.ctx.topology.clone();
        let next_passive_ep = Arc::new(AtomicU64::new(PASSIVE_EP_BASE));
        let passive_eps = Arc::clone(&self.passive_eps);

        self.ctx
            .control
            .register_bootstrap_handler(Arc::new(move |req: BootstrapDesc| {
                let local_nic = topo_for_bs
                    .get_nic_id(&req.peer_nic_name)
                    .ok_or_else(|| MagnumError::NotFound(format!("device {}", req.peer_nic_name)))?;
                let passive_ep_id = EndpointId(next_passive_ep.fetch_add(1, Ordering::SeqCst));
                let (qp_nums, notify_qp_num) =
                    backend_for_bs.create_endpoint_qps(passive_ep_id, local_nic, num_qps)?;
                if let Err(err) = backend_for_bs.connect_endpoint_qps(
                    passive_ep_id,
                    &req.local_segment_name,
                    &req.local_nic_name,
                    &req.qp_nums,
                    req.notify_qp_num,
                ) {
                    // Roll back created QPs immediately so failed handshakes never leak backend QPs.
                    let _ = backend_for_bs.destroy_endpoint_qps(passive_ep_id);
                    return Err(err);
                }

                // Bound passive responder QPs via strict FIFO queue so multiple initiator
                // shards on the same peer path coexist without clobbering each other.
                let mut to_destroy = Vec::new();
                {
                    let mut queue = passive_eps.lock().unwrap();
                    queue.push_back(passive_ep_id);
                    while queue.len() > max_passive_eps {
                        if let Some(oldest_ep) = queue.pop_front() {
                            to_destroy.push(oldest_ep);
                        }
                    }
                }
                for old_ep in to_destroy {
                    let _ = backend_for_bs.destroy_endpoint_qps(old_ep);
                }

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
                match notify_tx.try_send(notif) {
                    Ok(()) => Ok(()),
                    Err(TrySendError::Full(_)) => Err(MagnumError::Busy(
                        "inbound notification queue full".into(),
                    )),
                    Err(TrySendError::Disconnected(_)) => Err(MagnumError::InvalidState(
                        "engine notification receiver closed".into(),
                    )),
                }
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
        let (shard_id, _) = LocalBatchId::decode(batch_id);
        if shard_id >= self.shards.len() {
            return Err(MagnumError::NotFound(format!("batch {batch_id:?}")));
        }
        Ok(shard_id)
    }

    fn resolve_batch(&self, batch_id: BatchId) -> Result<(&Arc<EngineShard>, LocalBatchId)> {
        let (shard_id, local_batch) = LocalBatchId::decode(batch_id);
        let shard = self
            .shards
            .get(shard_id)
            .ok_or_else(|| MagnumError::NotFound(format!("batch {batch_id:?}")))?;
        Ok((shard, local_batch))
    }

    /// Spawn one dedicated background worker thread per shard for parallel progress.
    ///
    /// Returns [`MagnumError::Busy`] if background workers are already running for this engine.
    pub fn start_workers(self: &Arc<Self>) -> Result<ShardedWorkerGuard> {
        ShardedWorkerGuard::try_spawn(Arc::clone(self), None)
    }

    /// Spawn background per-shard workers with an error callback invoked whenever
    /// any shard poll returns `Err`.
    ///
    /// Returns [`MagnumError::Busy`] if background workers are already running for this engine.
    pub fn start_workers_with_error_handler(
        self: &Arc<Self>,
        on_error: WorkerErrorHandler,
    ) -> Result<ShardedWorkerGuard> {
        ShardedWorkerGuard::try_spawn(Arc::clone(self), Some(on_error))
    }

    /// Enable ITF trace recording on all shards for offline Quint analysis.
    #[cfg(feature = "dst")]
    pub fn enable_trace_recording(&self) {
        for shard in &self.shards {
            shard.enable_trace_recording();
        }
    }

    /// Export recorded ITF trace from shard 0 (if recording was enabled).
    #[cfg(feature = "dst")]
    pub fn take_itf_trace(&self) -> Option<ItfTrace> {
        self.take_shard_itf_trace(0)
    }

    /// Export recorded ITF trace from a specific shard.
    #[cfg(feature = "dst")]
    pub fn take_shard_itf_trace(&self, shard_id: usize) -> Option<ItfTrace> {
        self.shards.get(shard_id)?.take_itf_trace()
    }

    /// Verify all formal protocol safety invariants across every shard,
    /// plus global buffer-pin conservation (`total_active_pins == non-terminal slices`).
    pub fn check_invariants(&self) -> std::result::Result<(), InvariantViolation> {
        let mut expected_pins = 0usize;
        for shard in &self.shards {
            shard.check_invariants()?;
            expected_pins += shard.active_nonzero_slice_count();
        }
        let actual_pins = self.ctx.registry.total_active_pins();
        if actual_pins != expected_pins {
            return Err(InvariantViolation(format!(
                "buffer pin conservation violated: registry.total_active_pins={actual_pins} != non-terminal nonzero slices={expected_pins}"
            )));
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

    /// Total number of live (non-reclaimed) initiator endpoints across all shards.
    pub fn active_endpoint_count(&self) -> usize {
        self.shards.iter().map(|s| s.active_endpoint_count()).sum()
    }

    // =========================================================================
    // Memory management (delegated to `MemoryRegistry`)
    // =========================================================================

    pub fn allocate_local_memory(&self, size: usize, options: MemoryOptions) -> Result<u64> {
        self.ctx.registry.allocate(size, options)
    }

    pub fn free_local_memory(&self, addr: u64) -> Result<()> {
        self.ctx.registry.free(addr)
    }

    pub fn register_local_memory(
        &self,
        addr: u64,
        length: u64,
        options: MemoryOptions,
    ) -> Result<()> {
        self.ctx.registry.register(addr, length, options)
    }

    pub fn unregister_local_memory(&self, addr: u64) -> Result<()> {
        self.ctx.registry.unregister(addr)
    }

    /// Inspect registration details (GDR mode and optional bounce-buffer staging) for a local buffer.
    pub fn local_buffer_info(&self, addr: u64) -> Option<LocalBufferInfo> {
        self.ctx.registry.buffer_info(addr)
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
        if self
            .shards
            .iter()
            .any(|s| s.has_active_slices_for(id) || s.has_handshaking_endpoints_for(id))
        {
            return Err(MagnumError::Busy(format!(
                "cannot close segment {id:?} while transfer slices or handshakes are still active"
            )));
        }
        self.ctx.segments.close_remote(id)?;
        for shard in &self.shards {
            shard.close_peer_segment(id);
        }
        Ok(())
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
        let (requests, _pin_guard) = self.ctx.registry.prepare_transfer_requests(requests)?;
        shard.submit_transfer(local_batch, requests, notification)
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
        self.ctx
            .control
            .send_notify(&seg.memory.rpc_server_addr, notif)
    }

    pub fn receive_notifications(&self) -> Result<Vec<Notification>> {
        let rx = self.notify_rx.lock().unwrap();
        let mut out = Vec::new();
        while let Ok(notif) = rx.try_recv() {
            out.push(notif);
        }
        Ok(out)
    }

    // =========================================================================
    // Progress driving & adaptive waiting
    // =========================================================================

    pub fn poll_once(&self) -> Result<()> {
        let mut first_err: Option<MagnumError> = None;
        for shard_id in 0..self.shards.len() {
            if let Err(err) = self.poll_shard(shard_id) {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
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
        shard.poll_work()
    }

    /// Wait until `batch_id` reaches a terminal status or `timeout` elapses,
    /// using adaptive spin-then-sleep backoff to minimize tail latency.
    pub fn wait_batch(&self, batch_id: BatchId, timeout: Duration) -> Result<TaskStatus> {
        let shard_id = self.shard_of_batch(batch_id)?;
        let deadline = Instant::now().checked_add(timeout);
        let mut spins: u32 = 0;
        loop {
            if !self.workers_running.load(Ordering::Acquire) {
                self.poll_shard(shard_id)?;
            }
            let status = self.get_overall_status(batch_id)?;
            if status.status.is_terminal() || deadline.is_some_and(|d| Instant::now() >= d) {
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

impl Drop for TransferEngine {
    fn drop(&mut self) {
        // Release bootstrap/notify closures from ControlPlane so shared control-plane
        // instances don't retain this engine's backend or passive QPs after Drop.
        self.ctx.control.clear_handlers();
        // Close shard handshake receivers FIRST so any queued or in-flight handshake task
        // drained during `ThreadedHandshakeDriver::drop` sees `tx.send().is_err()` and
        // destroys its own QPs instead of leaking them into an unread channel.
        for shard in &self.shards {
            shard.close_handshake_channel();
        }
        // Destroy all passive responder QPs and live initiator QPs so none leak in the backend.
        let passive: Vec<EndpointId> = self
            .passive_eps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
            .collect();
        for ep_id in passive {
            let _ = self.ctx.backend.destroy_endpoint_qps(ep_id);
        }
        for shard in &self.shards {
            shard.destroy_all_endpoints();
        }
    }
}
