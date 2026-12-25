use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::backend::{
    GdrRegistrationKind, MemoryRegSpec, RdmaBackend, RdmaWorkCompletion, RdmaWr, WcStatus,
};
use crate::control::ControlPlane;
use crate::error::{InvariantViolation, MagnumError, Result};
use crate::memory::MemorySpace;
use crate::protocol::itf::{ItfTrace, TraceRecorder};
use crate::protocol::{
    EndpointStatus, EngineAction, EngineEffect, ProtocolConfig, ProtocolMachine, SliceState,
    StepOutcome,
};
use crate::segment::{BootstrapDesc, BufferDesc, SegmentDesc, SegmentManager};
use crate::topology::{location_mem_type, MemType, Topology};
use crate::types::{
    BatchId, Clock, EndpointId, GdrMode, MemoryOptions, MrHandle, Notification, OpCode, PostPath,
    RdmaParams, SegmentId, SliceId, SystemClock, TaskStatus, TimestampNs, TransferRequest,
    TransportType, LOCAL_SEGMENT_ID,
};

/// Bit layout for globally unique shard-tagged IDs (`BatchId`, backend `SliceId`, backend `EndpointId`).
///
/// - Bits `[0..48)`: shard-local monotonic ID (matching `ProtocolMachine` 1-to-1)
/// - Bits `[48..60)`: owning `shard_id` (up to 4096 shards)
/// - Bit `62`: reserved for passive responder endpoints created by the control-plane bootstrap handler
const SHARD_SHIFT: u32 = 48;
const LOCAL_ID_MASK: u64 = (1u64 << SHARD_SHIFT) - 1;
const MAX_SHARDS: usize = 4096;
const PASSIVE_EP_BASE: u64 = 1u64 << 62;

#[inline]
fn encode_sharded_id(shard_id: usize, local_id: u64) -> u64 {
    debug_assert!(shard_id < MAX_SHARDS);
    debug_assert!(local_id <= LOCAL_ID_MASK);
    ((shard_id as u64) << SHARD_SHIFT) | (local_id & LOCAL_ID_MASK)
}

#[inline]
fn decode_sharded_id(global_id: u64) -> (usize, u64) {
    let shard_id = ((global_id >> SHARD_SHIFT) & 0x0fff) as usize;
    let local_id = global_id & LOCAL_ID_MASK;
    (shard_id, local_id)
}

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

struct RegisteredBufferMeta {
    handle: MrHandle,
    addr: u64,
    length: u64,
    gdr_kind: GdrRegistrationKind,
    /// Companion host bounce buffer allocated when a GPU buffer falls back from GDR to host staging.
    staging_addr: Option<u64>,
}

/// Pending H2D copy for a staged RDMA Read slice into local GPU memory.
#[derive(Debug, Clone, Copy)]
struct StagedReadCopy {
    staging_addr: u64,
    gpu_addr: u64,
    length: u64,
}

type HandshakeResult = (EndpointId, Result<()>);

/// Self-contained, shared-nothing shard owning an independent [`ProtocolMachine`],
/// handshake completion channel, and CQ inbox.
///
/// Operations on different shards never contend on any shared protocol mutex.
struct EngineShard {
    shard_id: usize,
    /// Serializes progress polling on this shard only (different shards poll in parallel).
    poll_lock: Mutex<()>,
    /// Protects this shard's pure Sans-I/O protocol state (held only during in-memory transitions).
    state: Mutex<ShardState>,
    /// Per-shard non-blocking handshake completion channel.
    handshake_tx: Sender<HandshakeResult>,
    handshake_rx: Mutex<Receiver<HandshakeResult>>,
    /// Per-shard CQ inbox used only when the backend does not implement sharded CQs.
    cq_tx: Sender<RdmaWorkCompletion>,
    cq_rx: Mutex<Receiver<RdmaWorkCompletion>>,
}

struct ShardState {
    machine: ProtocolMachine,
    qp_rr: usize,
    recorder: Option<TraceRecorder>,
    /// Per-shard pending H2D copies for staged GPU Read slices (drained strictly before `CompleteSliceOk`).
    staged_reads: BTreeMap<SliceId, StagedReadCopy>,
}

impl EngineShard {
    fn new(shard_id: usize, proto_cfg: ProtocolConfig, topology: &Topology) -> Self {
        let mut machine = ProtocolMachine::new(proto_cfg);
        machine.load_topology(topology, topology);
        let (handshake_tx, handshake_rx) = mpsc::channel();
        let (cq_tx, cq_rx) = mpsc::channel();
        Self {
            shard_id,
            poll_lock: Mutex::new(()),
            state: Mutex::new(ShardState {
                machine,
                qp_rr: 0,
                recorder: None,
                staged_reads: BTreeMap::new(),
            }),
            handshake_tx,
            handshake_rx: Mutex::new(handshake_rx),
            cq_tx,
            cq_rx: Mutex::new(cq_rx),
        }
    }

    fn apply_action(st: &mut ShardState, action: EngineAction) -> Result<StepOutcome> {
        let outcome = st.machine.step(action.clone())?;
        if let Some(rec) = st.recorder.as_mut() {
            rec.record_step(&action, st.machine.state());
        }
        Ok(outcome)
    }
}

/// RAII handle for background per-shard worker threads started by [`TransferEngine::start_workers`].
///
/// Stopping or dropping this guard cleanly shuts down and joins all shard worker threads.
pub struct ShardedWorkerGuard {
    engine: Arc<TransferEngine>,
    stop: Arc<AtomicBool>,
    handles: Vec<JoinHandle<()>>,
}

impl ShardedWorkerGuard {
    /// Stop all shard worker threads and wait for them to exit.
    pub fn stop(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        if !self.stop.swap(true, Ordering::SeqCst) {
            for h in self.handles.drain(..) {
                let _ = h.join();
            }
            self.engine.active_workers.store(0, Ordering::SeqCst);
        }
    }
}

impl Drop for ShardedWorkerGuard {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

/// High-level sharded, shared-nothing RDMA Transfer Engine orchestrating per-shard
/// pure Sans-I/O [`ProtocolMachine`] instances alongside [`MemorySpace`],
/// [`RdmaBackend`], and [`ControlPlane`].
///
/// Each shard (`0..num_shards()`) owns its own [`ProtocolMachine`] (including its
/// own SIEVE cache, `RailMonitor`, `DeviceQuota`, batches, tasks, slices, and
/// endpoints), its own handshake completion channel, and its own CQ path—eliminating
/// any global protocol mutex.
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
    /// Independent per-worker shards (immutable `Vec`; zero global protocol lock).
    shards: Vec<Arc<EngineShard>>,
    /// Lock-free round-robin cursor for distributing `allocate_batch` across shards.
    next_batch_shard: AtomicUsize,
    /// Number of running background worker threads started via `start_workers()`.
    active_workers: AtomicUsize,
    /// Tracks local registered buffers (`base_addr -> RegisteredBufferMeta`).
    registered_mrs: Mutex<BTreeMap<u64, RegisteredBufferMeta>>,
    /// Inbound notification queue (from control plane or RDMA notify QP).
    inbound_notifications: Arc<Mutex<Vec<Notification>>>,
    handshake_driver: Arc<dyn HandshakeDriver>,
}

impl TransferEngine {
    /// Create a new sharded `TransferEngine` wired to a memory space, RDMA backend,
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

    /// Create a sharded `TransferEngine` with a custom [`HandshakeDriver`] (e.g.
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

        let num_shards = params.workers.num_workers.max(1);
        if num_shards > MAX_SHARDS {
            return Err(MagnumError::InvalidArgument(format!(
                "num_workers ({num_shards}) exceeds MAX_SHARDS ({MAX_SHARDS})"
            )));
        }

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

        let shards: Vec<Arc<EngineShard>> = (0..num_shards)
            .map(|shard_id| Arc::new(EngineShard::new(shard_id, proto_cfg.clone(), &topology)))
            .collect();

        let inbound_notifications = Arc::new(Mutex::new(Vec::new()));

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
            shards,
            next_batch_shard: AtomicUsize::new(0),
            active_workers: AtomicUsize::new(0),
            registered_mrs: Mutex::new(BTreeMap::new()),
            inbound_notifications: Arc::clone(&inbound_notifications),
            handshake_driver,
        });

        // Register control-plane bootstrap handler (passive side of QP handshake)
        let backend_for_bs = Arc::clone(&backend);
        let seg_name_for_bs = segment_name.clone();
        let num_qps = engine.params.endpoint.qp_mul_factor.max(1);
        let topo_for_bs = engine.topology.clone();
        let next_passive_ep = Arc::new(AtomicU64::new(PASSIVE_EP_BASE));
        control.register_bootstrap_handler(
            &rpc_addr,
            Arc::new(move |req: BootstrapDesc| {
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
    ///
    /// Each worker thread exclusively drives `poll_shard(shard_id)` with zero
    /// cross-shard protocol locking.
    pub fn start_workers(self: &Arc<Self>) -> ShardedWorkerGuard {
        let stop = Arc::new(AtomicBool::new(false));
        let num_shards = self.shards.len();
        self.active_workers.store(num_shards, Ordering::SeqCst);

        let mut handles = Vec::with_capacity(num_shards);
        for shard_id in 0..num_shards {
            let engine = Arc::clone(self);
            let stop_flag = Arc::clone(&stop);
            let handle = std::thread::Builder::new()
                .name(format!("magnum-shard-{shard_id}"))
                .spawn(move || {
                    let mut idle_spins: u32 = 0;
                    while !stop_flag.load(Ordering::Relaxed) {
                        match engine.poll_shard_work(shard_id) {
                            Ok(true) => {
                                idle_spins = 0;
                            }
                            Ok(false) => {
                                idle_spins = idle_spins.saturating_add(1);
                                if idle_spins < 16 {
                                    std::thread::yield_now();
                                } else {
                                    std::thread::sleep(Duration::from_micros(100));
                                }
                            }
                            Err(_) => {
                                std::thread::sleep(Duration::from_micros(100));
                            }
                        }
                    }
                })
                .expect("failed to spawn magnum shard worker thread");
            handles.push(handle);
        }

        ShardedWorkerGuard {
            engine: Arc::clone(self),
            stop,
            handles,
        }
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
    // Memory management (host + GPU VRAM, zero-copy GDR, and host-staging fallback)
    // =========================================================================

    /// Allocate local host or GPU memory according to `options.location` (e.g. `"cpu:0"`, `"cuda:0"`)
    /// and register it for RDMA / GPUDirect RDMA.
    pub fn allocate_local_memory(&self, size: usize, options: MemoryOptions) -> Result<u64> {
        let addr = self.memory.allocate_at(size, &options.location)?;
        if let Err(err) = self.register_local_memory(addr, size as u64, options) {
            let _ = self.memory.free(addr);
            return Err(err);
        }
        Ok(addr)
    }

    pub fn free_local_memory(&self, addr: u64) -> Result<()> {
        let _ = self.unregister_local_memory(addr);
        self.memory.free(addr)
    }

    /// Inspect how a registered local buffer at `addr` was registered with the RDMA HCA
    /// (`Host`, `DmaBuf`, or `PeerMem`).
    pub fn buffer_gdr_kind(&self, addr: u64) -> Option<GdrRegistrationKind> {
        self.registered_mrs
            .lock()
            .unwrap()
            .get(&addr)
            .map(|m| m.gdr_kind)
    }

    pub fn register_local_memory(
        &self,
        addr: u64,
        length: u64,
        options: MemoryOptions,
    ) -> Result<()> {
        let (loc_mem_type, loc_dev_id) = location_mem_type(&options.location);
        let mem_type = self
            .memory
            .mem_type_of(addr, length)
            .unwrap_or(if loc_mem_type == MemType::Unknown {
                MemType::Host
            } else {
                loc_mem_type
            });
        let device_id = self
            .memory
            .device_id_of(addr, length)
            .unwrap_or(loc_dev_id);

        if !mem_type.is_device() {
            let mr = self.backend.register_memory_with_spec(&MemoryRegSpec {
                addr,
                length,
                perm: options.perm,
                mem_type: MemType::Host,
                device_id,
                dmabuf: None,
            })?;
            self.registered_mrs.lock().unwrap().insert(
                addr,
                RegisteredBufferMeta {
                    handle: mr.handle,
                    addr,
                    length,
                    gdr_kind: mr.gdr_kind,
                    staging_addr: None,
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
                    mem_type: MemType::Host,
                    gdr_registered: false,
                });
            });
            self.control
                .publish_segment((*self.segments.local()).clone())?;
            return Ok(());
        }

        // Device (GPU/NPU) buffer: attempt zero-copy GPUDirect RDMA according to `gdr_mode`
        if self.params.gdr_mode != GdrMode::Disabled {
            let direct_attempt = if self.backend.supports_gdr() {
                let dmabuf = if self.backend.supports_dmabuf() {
                    self.memory.export_dmabuf(addr, length)?
                } else {
                    None
                };
                let reg_res = self.backend.register_memory_with_spec(&MemoryRegSpec {
                    addr,
                    length,
                    perm: options.perm,
                    mem_type,
                    device_id,
                    dmabuf,
                });
                if let Some(db) = dmabuf {
                    self.memory.close_dmabuf(db);
                }
                reg_res
            } else {
                Err(MagnumError::Transport(
                    "GPUDirect RDMA not supported by RDMA backend".into(),
                ))
            };

            match direct_attempt {
                Ok(mr) => {
                    self.registered_mrs.lock().unwrap().insert(
                        addr,
                        RegisteredBufferMeta {
                            handle: mr.handle,
                            addr,
                            length,
                            gdr_kind: mr.gdr_kind,
                            staging_addr: None,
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
                            mem_type,
                            gdr_registered: true,
                        });
                    });
                    self.control
                        .publish_segment((*self.segments.local()).clone())?;
                    return Ok(());
                }
                Err(err) if self.params.gdr_mode == GdrMode::ForceDirect => {
                    return Err(err);
                }
                Err(_) => {
                    // GdrMode::Auto: fall back transparently to host bounce-buffer staging
                }
            }
        }

        // Host bounce-buffer staging path (GdrMode::Disabled or GdrMode::Auto fallback)
        let staging_addr = self.memory.allocate_at(length as usize, "cpu:0")?;
        let mr = match self.backend.register_memory_with_spec(&MemoryRegSpec {
            addr: staging_addr,
            length,
            perm: options.perm,
            mem_type: MemType::Host,
            device_id: 0,
            dmabuf: None,
        }) {
            Ok(mr) => mr,
            Err(err) => {
                let _ = self.memory.free(staging_addr);
                return Err(err);
            }
        };

        self.registered_mrs.lock().unwrap().insert(
            addr,
            RegisteredBufferMeta {
                handle: mr.handle,
                addr,
                length,
                gdr_kind: GdrRegistrationKind::Host,
                staging_addr: Some(staging_addr),
            },
        );
        self.segments.update_local(|desc| {
            // Public GPU descriptor (marked non-GDR so remote peers know direct RDMA is unsupported)
            desc.memory.buffers.push(BufferDesc {
                addr,
                length,
                location: options.location.clone(),
                transports: vec![TransportType::Rdma],
                rkeys: Vec::new(),
                lkeys: Vec::new(),
                internal: options.internal,
                mem_type,
                gdr_registered: false,
            });
            // Internal host staging descriptor carrying the registered RDMA lkeys
            desc.memory.buffers.push(BufferDesc {
                addr: staging_addr,
                length,
                location: "cpu:0".to_string(),
                transports: vec![TransportType::Rdma],
                rkeys: Vec::new(),
                lkeys: mr.lkeys.clone(),
                internal: true,
                mem_type: MemType::Host,
                gdr_registered: false,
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
            if let Some(staging) = meta.staging_addr {
                desc.memory
                    .buffers
                    .retain(|b| !(b.addr == staging && b.length == meta.length));
            }
        });
        if let Some(staging) = meta.staging_addr {
            let _ = self.memory.free(staging);
        }
        self.control
            .publish_segment((*self.segments.local()).clone())?;
        Ok(())
    }

    fn lookup_staging_mapping(&self, addr: u64, length: u64) -> Option<u64> {
        let mrs = self.registered_mrs.lock().unwrap();
        for meta in mrs.values() {
            if let Some(staging_base) = meta.staging_addr {
                if addr >= meta.addr
                    && addr
                        .checked_add(length)
                        .map(|e| e <= meta.addr + meta.length)
                        .unwrap_or(false)
                {
                    let offset = addr - meta.addr;
                    return Some(staging_base + offset);
                }
            }
        }
        None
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
            st.machine.load_topology(&self.topology, &remote_topo);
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

    /// Allocate a batch on the next shard (lock-free round-robin across shards).
    pub fn allocate_batch(&self, max_size: usize) -> Result<BatchId> {
        let shard_id = self.next_batch_shard.fetch_add(1, Ordering::Relaxed) % self.shards.len();
        self.allocate_batch_on_shard(shard_id, max_size)
    }

    /// Allocate a batch pinned to a specific shard (`0..num_shards()`).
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
        // Tracks `(staging_base, gpu_base, length)` for staged Read requests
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
                if let Some(staged_src) = self.lookup_staging_mapping(req.source_addr, req.length) {
                    let gpu_addr = req.source_addr;
                    match req.opcode {
                        OpCode::Write => {
                            // D2H copy into host bounce buffer before posting RDMA Write
                            let bytes = self.memory.read(gpu_addr, 0, req.length as usize)?;
                            self.memory.write(staged_src, 0, &bytes)?;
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
            let before_next_slice = st.machine.state().next_slice_id;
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
                let after_next_slice = st.machine.state().next_slice_id;
                let mut new_staged = Vec::new();
                for sid_raw in before_next_slice..after_next_slice {
                    let sid = SliceId(sid_raw);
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
    // Per-shard non-blocking progress loop:
    // handshakes -> timeouts -> CQs -> schedule -> reclaim
    // =========================================================================

    /// Execute one non-blocking progress iteration across all shards (ideal for
    /// single-threaded callers and deterministic simulation).
    pub fn poll_once(&self) -> Result<()> {
        for shard_id in 0..self.shards.len() {
            self.poll_shard(shard_id)?;
        }
        Ok(())
    }

    /// Execute one non-blocking progress iteration on a single shard without
    /// acquiring any lock on any other shard.
    pub fn poll_shard(&self, shard_id: usize) -> Result<()> {
        let _ = self.poll_shard_work(shard_id)?;
        Ok(())
    }

    fn poll_shard_work(&self, shard_id: usize) -> Result<bool> {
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

            // For staged GPU Reads, perform the H2D copy strictly BEFORE marking the
            // slice Completed so callers observing Completed immediately see the bytes in VRAM.
            if wc.status == WcStatus::Success {
                let copy_opt = {
                    let mut st = shard.state.lock().unwrap();
                    st.staged_reads.remove(&local_slice_id)
                };
                if let Some(copy) = copy_opt {
                    let bytes = self.memory.read(copy.staging_addr, 0, copy.length as usize)?;
                    self.memory.write(copy.gpu_addr, 0, &bytes)?;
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
                    Some((_, EndpointStatus::Handshaking)) => {
                        // Handshake already in flight; slice stays queued until it completes.
                        Vec::new()
                    }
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
        if self.backend.supports_sharded_cq() {
            return self.backend.poll_cq_shard(shard.shard_id, 64);
        }

        let mut own = Vec::new();
        {
            let rx = shard.cq_rx.lock().unwrap();
            while let Ok(wc) = rx.try_recv() {
                own.push(wc);
            }
        }
        let polled = self.backend.poll_cq(64)?;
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

    /// Poll until `batch_id` reaches a terminal status or `timeout` elapses.
    ///
    /// When background shard workers are not running, polls only the batch's
    /// owning shard; when background workers are running, observes status
    /// directly without competing with the worker thread.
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

    /// Flat, non-recursive effect executor scoped to a single shard.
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
