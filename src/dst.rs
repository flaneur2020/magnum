//! Deterministic Simulation Testing (DST) framework for `magnum`.
//!
//! Runs a multi-node RDMA cluster completely single-threaded with:
//! - A seeded `SplitMix64` PRNG (100% reproducible from a single `u64` seed)
//! - [`crate::VirtualClock`] logical time
//! - [`QueuedHandshakeDriver`] (reordered/delayed handshakes, zero OS threads)
//! - Heterogeneous Host + GDR (DMA-BUF & PeerMem) + Host-Staged GPU memory domains
//! - Multi-shard engines and toggled `sharded_cq` (exercising `ShardedCqAdapter`)
//! - Full-stack fault injection: reordered CQs, transient WQE errors, rail flaps,
//!   software timeouts, HCA `register_memory`/`unregister_memory`/`post_rdma` errors,
//!   staged H2D/D2H copy errors, and control-plane `publish`/`bootstrap` errors
//! - Continuous per-step safety invariants + DMA Use-After-Free oracle, strict
//!   staged-read byte-integrity oracle, notification exactness oracle, and post-heal
//!   quiescence / zero-MR-leak / zero-buffer-leak conservation oracles.

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::backend::sim::{SimRdmaBackend, SimRdmaFabric};
use crate::backend::{RdmaWorkCompletion, WcStatus};
use crate::control::{InMemoryControlFabric, InMemoryControlNode};
use crate::engine::{QueuedHandshakeDriver, TransferEngine};
use crate::error::{MagnumError, Result};
use crate::memory::{MemorySpace, SimMemorySpace};
use crate::protocol::itf::ItfTrace;
use crate::topology::Topology;
use crate::types::{
    BatchId, GdrMode, MemoryOptions, NicId, Notification, OpCode, RdmaParams, SegmentId,
    TransferRequest, TransferStatus, VirtualClock,
};

/// Zero-dependency deterministic `SplitMix64` PRNG.
#[derive(Debug, Clone)]
pub struct SeededRng {
    state: u64,
}

impl SeededRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    pub fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }

    pub fn gen_percent(&mut self, pct: u64) -> bool {
        (self.next_u64() % 100) < pct
    }
}

/// Configuration for a deterministic simulation run.
#[derive(Debug, Clone)]
pub struct DstConfig {
    pub seed: u64,
    pub num_nodes: usize,
    pub nics_per_node: usize,
    pub num_shards: usize,
    pub sharded_cq: bool,
    pub max_endpoints: usize,
    pub max_qp_wr: usize,
    pub max_retry_count: u32,
    pub block_size: u64,
    pub slice_timeout_ns: u64,
    pub fault_prob_pct: u64,
    pub steps: usize,
}

impl DstConfig {
    pub fn for_seed(seed: u64) -> Self {
        let shard_choices = [1usize, 2, 4];
        Self {
            seed,
            num_nodes: 3,
            nics_per_node: 2,
            num_shards: shard_choices[(seed as usize) % shard_choices.len()],
            sharded_cq: (seed & 1) == 0,
            max_endpoints: 2,
            max_qp_wr: 2,
            max_retry_count: 4,
            block_size: 4096,
            slice_timeout_ns: 50_000,
            fault_prob_pct: 18,
            steps: 250,
        }
    }
}

/// Summary statistics from a completed [`SimWorld`] run.
#[derive(Debug, Clone, Default)]
pub struct DstSummary {
    pub seed: u64,
    pub batches_submitted: usize,
    pub batches_completed: usize,
    pub batches_failed_or_timed_out: usize,
    pub notifications_verified: usize,
    pub staged_gpu_reads_verified: usize,
    pub sharded_cq_adapter_batches: usize,
    pub inflight_free_rejections: usize,
    pub spurious_wcs_injected: usize,
    pub wqes_delivered: usize,
    pub faults_injected: usize,
    pub handshakes_driven: usize,
    pub dynamic_mem_ops: usize,
}

struct DstNode {
    name: String,
    engine: Arc<TransferEngine>,
    backend: Arc<SimRdmaBackend>,
    memory: Arc<SimMemorySpace>,
    control: Arc<InMemoryControlNode>,
    handshakes: Arc<QueuedHandshakeDriver>,
    peer_segments: Vec<Option<SegmentId>>,
    /// Disjoint local slots (mix of host, GDR GPU, and host-staged GPU).
    local_slots: Vec<u64>,
    /// Disjoint remote-RDMA-accessible target slots (host or GDR-registered GPU).
    remote_slots: Vec<u64>,
    /// Idle dynamically allocated/freed buffers exercised during chaos memory churn.
    dynamic_bufs: Vec<u64>,
    /// Recently delivered real `(shard_id, slice_id)` pairs eligible for duplicate-WC replay.
    delivered_slices: Vec<(usize, crate::types::SliceId)>,
}

struct TrackedBatch {
    src_node: usize,
    dst_node: usize,
    batch_id: BatchId,
    opcode: OpCode,
    src_addr: u64,
    is_staged_gpu_read: bool,
    check_node: usize,
    check_addr: u64,
    expected_bytes: Vec<u8>,
    notif_name: Option<String>,
    verified: bool,
}

/// Single-threaded discrete-event simulator for multi-node `magnum` clusters.
pub struct SimWorld {
    cfg: DstConfig,
    rng: SeededRng,
    clock: Arc<VirtualClock>,
    nodes: Vec<DstNode>,
    tracked: Vec<TrackedBatch>,
    expected_notifs: BTreeSet<(usize, String)>,
    forbidden_notifs: BTreeSet<(usize, String)>,
    received_notifs: BTreeSet<(usize, String)>,
    next_slot_cursor: usize,
    next_notif_seq: usize,
}

impl SimWorld {
    pub fn new(cfg: DstConfig) -> Result<Self> {
        if cfg.num_nodes < 2 {
            return Err(MagnumError::InvalidArgument(format!(
                "DstConfig::num_nodes must be >= 2, got {}",
                cfg.num_nodes
            )));
        }
        if cfg.nics_per_node == 0 {
            return Err(MagnumError::InvalidArgument(
                "DstConfig::nics_per_node must be >= 1".into(),
            ));
        }
        if cfg.block_size == 0 {
            return Err(MagnumError::InvalidArgument(
                "DstConfig::block_size must be >= 1".into(),
            ));
        }
        let slot_size = cfg
            .block_size
            .checked_mul(2)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| {
                MagnumError::InvalidArgument(format!(
                    "DstConfig::block_size overflow: {}",
                    cfg.block_size
                ))
            })?;

        let fabric = SimRdmaFabric::new();
        let control_fabric = InMemoryControlFabric::new();
        let clock = Arc::new(VirtualClock::new(1_000));

        let mut params = RdmaParams::default();
        params.endpoint.endpoint_store_cap = cfg.max_endpoints;
        params.endpoint.qp_mul_factor = 2;
        params.endpoint.max_qp_wr = cfg.max_qp_wr;
        params.workers.num_workers = cfg.num_shards.max(1);
        params.workers.max_retry_count = cfg.max_retry_count;
        params.workers.block_size = cfg.block_size;
        params.workers.slice_timeout_ns = cfg.slice_timeout_ns;
        params.workers.rail_error_threshold = 2;
        params.workers.rail_error_window_ns = 100_000;
        params.workers.rail_cooldown_ns = 10_000;
        params.workers.rail_max_cooldown_ns = 40_000;
        params.gdr_mode = GdrMode::Auto;

        let num_slots = 16;
        let mut nodes = Vec::with_capacity(cfg.num_nodes);

        for i in 0..cfg.num_nodes {
            let name = format!("dst-node-{i}");
            let topo = Topology::synthetic_gpu(cfg.nics_per_node, 1, 2, 100);
            let backend = fabric.attach_node(name.clone(), &topo);
            backend.set_sharded_cq(cfg.sharded_cq);
            // Heterogeneous GDR capabilities across nodes:
            // - node 0: DMA-BUF GDR
            // - node 1: PeerMem GDR
            // - node 2+: GDR disabled -> automatic NUMA-local host bounce-buffer staging
            let (gdr_ok, dmabuf_ok) = match i % 3 {
                0 => (true, true),
                1 => (true, false),
                _ => (false, false),
            };
            backend.set_gdr_capabilities(gdr_ok, dmabuf_ok);
            backend.configure_faults(|f| {
                f.defer_completions = true;
            });

            let memory = backend.memory_space();
            let handshakes = QueuedHandshakeDriver::new();
            let control = control_fabric.attach_node(format!("sim://{name}:9000"));

            let engine = TransferEngine::builder(
                name.clone(),
                topo,
                memory.clone(),
                backend.clone(),
                control.clone(),
            )
            .machine_id(format!("machine-{i}"))
            .params(params.clone())
            .clock(clock.clone())
            .handshake_driver(handshakes.clone())
            .build()?;

            let mut local_slots = Vec::with_capacity(num_slots);
            let mut remote_slots = Vec::with_capacity(num_slots);
            for s in 0..num_slots {
                let local_loc = match s % 3 {
                    0 => "cpu:0",
                    1 => "cuda:0",
                    _ => "cuda:1",
                };
                let local_addr = engine.allocate_local_memory(
                    slot_size,
                    MemoryOptions {
                        location: local_loc.into(),
                        ..Default::default()
                    },
                )?;
                local_slots.push(local_addr);

                let remote_loc = if gdr_ok && (s % 2 == 1) {
                    "cuda:0"
                } else {
                    "cpu:0"
                };
                let remote_addr = engine.allocate_local_memory(
                    slot_size,
                    MemoryOptions {
                        location: remote_loc.into(),
                        ..Default::default()
                    },
                )?;
                remote_slots.push(remote_addr);
            }

            nodes.push(DstNode {
                name,
                engine,
                backend,
                memory,
                control,
                handshakes,
                peer_segments: vec![None; cfg.num_nodes],
                local_slots,
                remote_slots,
                dynamic_bufs: Vec::new(),
                delivered_slices: Vec::new(),
            });
        }

        // Open full mesh of segments across all nodes
        for i in 0..cfg.num_nodes {
            for j in 0..cfg.num_nodes {
                if i != j {
                    let peer_name = nodes[j].name.clone();
                    let seg_id = nodes[i].engine.open_segment(&peer_name)?;
                    nodes[i].peer_segments[j] = Some(seg_id);
                }
            }
        }

        let rng = SeededRng::new(cfg.seed);
        Ok(Self {
            cfg,
            rng,
            clock,
            nodes,
            tracked: Vec::new(),
            expected_notifs: BTreeSet::new(),
            forbidden_notifs: BTreeSet::new(),
            received_notifs: BTreeSet::new(),
            next_slot_cursor: 0,
            next_notif_seq: 0,
        })
    }

    /// Enable ITF trace recording on every node and shard for reverse-direction validation.
    pub fn enable_trace_recording(&self) {
        for node in &self.nodes {
            node.engine.enable_trace_recording();
        }
    }

    /// Export all recorded `(node_name, shard_id, ItfTrace)` tuples.
    pub fn take_all_itf_traces(&self) -> Vec<(String, usize, ItfTrace)> {
        let mut out = Vec::new();
        for node in &self.nodes {
            for shard_id in 0..node.engine.num_shards() {
                if let Some(trace) = node.engine.take_shard_itf_trace(shard_id) {
                    out.push((node.name.clone(), shard_id, trace));
                }
            }
        }
        out
    }

    /// Run the full deterministic simulation (chaos phase + healing/quiescence + teardown leak check).
    pub fn run(&mut self) -> Result<DstSummary> {
        let mut summary = DstSummary {
            seed: self.cfg.seed,
            ..Default::default()
        };

        // Phase 1: Randomized workload + full-stack fault injection + out-of-order delivery
        for step in 0..self.cfg.steps {
            let dt = 100 + (self.rng.next_u64() % 2_000);
            self.clock.advance(dt);

            // Periodically submit new multi-slice Write or Read batches on fresh disjoint slots
            if self.tracked.len() < 12 && self.rng.gen_percent(30) {
                self.submit_random_batch(&mut summary)?;
            }

            // Dynamic memory registration/unregistration/free churn + overlap & fault tests
            if self.rng.gen_percent(25) {
                self.exercise_dynamic_memory_churn(&mut summary)?;
            }

            // Adversarial check: attempting to unregister/free a local buffer with an active
            // non-terminal transfer MUST be rejected with `MagnumError::Busy`.
            if self.rng.gen_percent(20) {
                self.exercise_adversarial_inflight_free(&mut summary)?;
            }

            // Randomly flap a rail down/up
            if self.rng.gen_percent(self.cfg.fault_prob_pct / 2) {
                let n = self.rng.gen_range(self.nodes.len());
                let peer = (n + 1 + self.rng.gen_range(self.nodes.len() - 1)) % self.nodes.len();
                let peer_name = self.nodes[peer].name.clone();
                let l_nic = NicId(self.rng.gen_range(self.cfg.nics_per_node));
                let r_nic = NicId(self.rng.gen_range(self.cfg.nics_per_node));
                let key = (l_nic, peer_name, r_nic);
                self.nodes[n].backend.configure_faults(|f| {
                    if f.down_rails.contains(&key) {
                        f.down_rails.remove(&key);
                    } else {
                        f.down_rails.insert(key);
                    }
                });
            }

            // Occasionally inject transient bootstrap, post_rdma, or H2D copy errors
            if self.rng.gen_percent(self.cfg.fault_prob_pct / 3) {
                let n = self.rng.gen_range(self.nodes.len());
                match self.rng.gen_range(3) {
                    0 => {
                        self.nodes[n].control.set_fail_next_bootstrap(1);
                        summary.faults_injected += 1;
                    }
                    1 => {
                        self.nodes[n]
                            .backend
                            .configure_faults(|f| f.fail_next_post_rdma = 1);
                        summary.faults_injected += 1;
                    }
                    _ => {
                        self.nodes[n].memory.set_fail_next_copies(1);
                        summary.faults_injected += 1;
                    }
                }
            }

            // Drive a random pending handshake (out-of-order!)
            for i in 0..self.nodes.len() {
                let pending_hs = self.nodes[i].handshakes.pending_count();
                if pending_hs > 0 && self.rng.gen_percent(70) {
                    let pick = self.rng.gen_range(pending_hs);
                    if self.nodes[i].handshakes.run_at(pick) {
                        summary.handshakes_driven += 1;
                    }
                }
            }

            // Deliver a random deferred WQE (out-of-order, with optional fault injection!)
            for i in 0..self.nodes.len() {
                let pending_wrs = self.nodes[i].backend.pending_wr_count();
                if pending_wrs > 0 && self.rng.gen_percent(75) {
                    let pick = self.rng.gen_range(pending_wrs);
                    let inject = if self.rng.gen_percent(self.cfg.fault_prob_pct) {
                        summary.faults_injected += 1;
                        Some(WcStatus::RetryExceeded)
                    } else {
                        None
                    };
                    if let Some((shard_id, slice_id, succeeded)) =
                        self.nodes[i].backend.deliver_deferred_wr_info(pick, inject)?
                    {
                        summary.wqes_delivered += 1;
                        // Only record genuine `WcStatus::Success` deliveries for duplicate-WC replay
                        // so we never forge a `Success` for a slice that was retried and is still Inflight.
                        if succeeded {
                            self.nodes[i].delivered_slices.push((shard_id, slice_id));
                        }
                    }
                }
            }

            // Adversarial check: replay either a real already-delivered `(shard_id, slice_id)`
            // or a nonexistent slice ID to verify EngineShard never double-unpins or corrupts state.
            if self.rng.gen_percent(15) && summary.wqes_delivered > 0 {
                let n = self.rng.gen_range(self.nodes.len());
                let (shard_id, dup_slice) = if !self.nodes[n].delivered_slices.is_empty()
                    && self.rng.gen_percent(60)
                {
                    let idx = self.rng.gen_range(self.nodes[n].delivered_slices.len());
                    self.nodes[n].delivered_slices[idx]
                } else {
                    let s = self.rng.gen_range(self.nodes[n].engine.num_shards());
                    (s, crate::engine::encode_shard_slice_id(s, 0x00FF_FFFF))
                };
                let status = if self.rng.gen_percent(50) {
                    WcStatus::Success
                } else {
                    WcStatus::FlushErr
                };
                self.nodes[n].backend.inject_spurious_wc(
                    shard_id,
                    RdmaWorkCompletion {
                        slice_id: dup_slice,
                        status,
                    },
                );
                summary.spurious_wcs_injected += 1;
            }

            // Poll all engines (injected post_rdma, stale WC, or H2D copy errors may return Err;
            // fault-resilient draining guarantees sibling events still make progress)
            for node in &self.nodes {
                let _ = node.engine.poll_once();
            }
            self.collect_notifications()?;

            // Continuous per-step safety invariant, DMA UAF, & strict byte-integrity oracles
            self.verify_all_invariants(step)?;
            self.verify_completed_batches(&mut summary)?;
        }

        // Phase 2: Heal all faults and drain until quiescence
        for node in &self.nodes {
            node.backend.configure_faults(|f| {
                f.down_rails.clear();
                f.fail_next_wqes = 0;
                f.fail_next_reg_mr = 0;
                f.fail_next_dereg_mr = 0;
                f.fail_next_post_rdma = 0;
                f.stall_completions = false;
            });
            node.memory.set_fail_next_copies(0);
            node.control.set_fail_next_publish(0);
            node.control.set_fail_next_bootstrap(0);
        }

        for drain_step in 0..250 {
            self.clock.advance(5_000);
            for node in &self.nodes {
                summary.handshakes_driven += node.handshakes.drain_all();
                while node.backend.pending_wr_count() > 0 {
                    if node.backend.deliver_deferred_wr(0, None)? {
                        summary.wqes_delivered += 1;
                    }
                }
                node.engine.poll_once()?;
            }
            self.collect_notifications()?;
            self.verify_all_invariants(self.cfg.steps + drain_step)?;
            self.verify_completed_batches(&mut summary)?;

            let all_quiescent = self.nodes.iter().all(|n| {
                n.engine.active_resource_counts().is_quiescent()
                    && n.handshakes.pending_count() == 0
            });
            if all_quiescent && self.tracked.iter().all(|t| t.verified) {
                break;
            }
        }

        // Phase 3: Final quiescence, endpoint-leak, notification exactness, & zero-leak assertions
        for node in &self.nodes {
            let counts = node.engine.active_resource_counts();
            if !counts.is_quiescent() {
                return Err(MagnumError::InvalidState(format!(
                    "DST seed {} failed to quiesce on {}: {:?}",
                    self.cfg.seed, node.name, counts
                )));
            }
            let backend_eps = node.backend.live_initiator_endpoint_count();
            let engine_eps = node.engine.active_endpoint_count();
            if backend_eps != engine_eps {
                return Err(MagnumError::InvalidState(format!(
                    "DST seed {} endpoint leak on {}: backend_initiator_eps={backend_eps}, engine_active_eps={engine_eps}",
                    self.cfg.seed, node.name
                )));
            }
        }

        // Notification exactness oracle
        if self.received_notifs != self.expected_notifs {
            return Err(MagnumError::InvalidState(format!(
                "DST seed {} notification mismatch: expected {:?}, got {:?}",
                self.cfg.seed, self.expected_notifs, self.received_notifs
            )));
        }
        if !self.received_notifs.is_disjoint(&self.forbidden_notifs) {
            return Err(MagnumError::InvalidState(format!(
                "DST seed {} received notification for failed/timed-out batch",
                self.cfg.seed
            )));
        }
        summary.notifications_verified = self.received_notifs.len();

        // Free all slots and dynamic buffers, then assert ZERO leaked MRs and ZERO leaked buffers!
        for node in &mut self.nodes {
            for addr in node.local_slots.drain(..) {
                node.engine.free_local_memory(addr)?;
            }
            for addr in node.remote_slots.drain(..) {
                node.engine.free_local_memory(addr)?;
            }
            for addr in node.dynamic_bufs.drain(..) {
                node.engine.free_local_memory(addr)?;
            }
            let live_mrs = node.backend.live_mr_count();
            let live_bufs = node.memory.live_buffer_count();
            if live_mrs != 0 || live_bufs != 0 {
                return Err(MagnumError::InvalidState(format!(
                    "DST seed {} resource leak on {}: live_mrs={live_mrs}, live_buffers={live_bufs}",
                    self.cfg.seed, node.name
                )));
            }
        }

        Ok(summary)
    }

    fn exercise_dynamic_memory_churn(&mut self, summary: &mut DstSummary) -> Result<()> {
        let n = self.rng.gen_range(self.nodes.len());
        let action = self.rng.gen_range(3);
        let size = self.cfg.block_size as usize;

        match action {
            // Allocate + register (with optional HCA reg or publish_segment fault to test RAII rollback)
            0 if self.nodes[n].dynamic_bufs.len() < 4 => {
                let inject_fault = self.rng.gen_percent(35);
                if inject_fault {
                    summary.faults_injected += 1;
                    if self.rng.gen_percent(50) {
                        self.nodes[n]
                            .backend
                            .configure_faults(|f| f.fail_next_reg_mr = 1);
                    } else {
                        self.nodes[n].control.set_fail_next_publish(1);
                    }
                }
                let loc = match self.rng.gen_range(3) {
                    0 => "cpu:0",
                    1 => "cuda:0",
                    _ => "cuda:1",
                };
                if let Ok(addr) = self.nodes[n].engine.allocate_local_memory(
                    size,
                    MemoryOptions {
                        location: loc.into(),
                        ..Default::default()
                    },
                ) {
                    self.nodes[n].dynamic_bufs.push(addr);
                }
                // Clear any unconsumed fault so normal ops aren't surprised
                self.nodes[n]
                    .backend
                    .configure_faults(|f| f.fail_next_reg_mr = 0);
                self.nodes[n].control.set_fail_next_publish(0);
                summary.dynamic_mem_ops += 1;
            }
            // Attempt duplicate / overlapping registration (must be rejected cleanly without leaks)
            1 if !self.nodes[n].dynamic_bufs.is_empty() => {
                let idx = self.rng.gen_range(self.nodes[n].dynamic_bufs.len());
                let addr = self.nodes[n].dynamic_bufs[idx];
                let res = self.nodes[n].engine.register_local_memory(
                    addr,
                    size as u64,
                    MemoryOptions::default(),
                );
                if !matches!(res, Err(MagnumError::InvalidState(_))) {
                    return Err(MagnumError::InvalidState(format!(
                        "DST seed {}: expected overlap rejection for {addr:#x}, got {res:?}",
                        self.cfg.seed
                    )));
                }
                summary.dynamic_mem_ops += 1;
            }
            // Free an idle dynamic buffer (with optional HCA deregister or publish fault)
            _ if !self.nodes[n].dynamic_bufs.is_empty() => {
                let idx = self.rng.gen_range(self.nodes[n].dynamic_bufs.len());
                let addr = self.nodes[n].dynamic_bufs[idx];
                let inject_dereg_err = self.rng.gen_percent(30);
                let inject_pub_err = !inject_dereg_err && self.rng.gen_percent(25);
                if inject_dereg_err {
                    self.nodes[n]
                        .backend
                        .configure_faults(|f| f.fail_next_dereg_mr = 1);
                    summary.faults_injected += 1;
                } else if inject_pub_err {
                    self.nodes[n].control.set_fail_next_publish(1);
                    summary.faults_injected += 1;
                }

                let res = self.nodes[n].engine.free_local_memory(addr);
                self.nodes[n]
                    .backend
                    .configure_faults(|f| f.fail_next_dereg_mr = 0);
                self.nodes[n].control.set_fail_next_publish(0);

                if inject_dereg_err {
                    // HCA deregister failed: backing memory MUST remain live (checked by DMA UAF oracle!)
                    if res.is_ok() {
                        return Err(MagnumError::InvalidState(format!(
                            "DST seed {}: expected free_local_memory to fail on HCA dereg error",
                            self.cfg.seed
                        )));
                    }
                } else {
                    // Either succeeded cleanly OR publish failed after HCA deregister & backing free
                    self.nodes[n].dynamic_bufs.swap_remove(idx);
                }
                summary.dynamic_mem_ops += 1;
            }
            _ => {}
        }
        Ok(())
    }

    fn submit_random_batch(&mut self, summary: &mut DstSummary) -> Result<()> {
        let slot_idx = self.next_slot_cursor;
        if slot_idx >= self.nodes[0].local_slots.len() {
            return Ok(());
        }
        self.next_slot_cursor += 1;

        let src_node = self.rng.gen_range(self.nodes.len());
        let dst_node = (src_node + 1 + self.rng.gen_range(self.nodes.len() - 1)) % self.nodes.len();
        let seg_id = self.nodes[src_node].peer_segments[dst_node].unwrap();

        let n_slices = 1 + self.rng.gen_range(2);
        let len = (n_slices as u64) * self.cfg.block_size;
        let opcode = if self.rng.gen_percent(50) {
            OpCode::Write
        } else {
            OpCode::Read
        };

        let src_addr = self.nodes[src_node].local_slots[slot_idx];
        let dst_addr = self.nodes[dst_node].remote_slots[slot_idx];

        let mut payload = vec![0u8; len as usize];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((self.cfg.seed as usize).wrapping_add(slot_idx * 17 + i * 13) & 0xff) as u8;
        }

        let (check_node, check_addr) = match opcode {
            OpCode::Write => {
                self.nodes[src_node]
                    .engine
                    .write_local_buffer(src_addr, 0, &payload)?;
                (dst_node, dst_addr)
            }
            OpCode::Read => {
                self.nodes[dst_node]
                    .engine
                    .write_local_buffer(dst_addr, 0, &payload)?;
                (src_node, src_addr)
            }
        };

        let batch_id = self.nodes[src_node].engine.allocate_batch(2)?;
        let req = vec![TransferRequest {
            opcode,
            source_addr: src_addr,
            target_id: seg_id,
            target_addr: dst_addr,
            length: len,
        }];

        let notif_name = if self.rng.gen_percent(50) {
            self.next_notif_seq += 1;
            let name = format!("dst-s{}-n{}", self.cfg.seed, self.next_notif_seq);
            let res = self.nodes[src_node].engine.submit_transfer_with_notify(
                batch_id,
                req,
                seg_id,
                Notification {
                    name: name.clone(),
                    msg: "ok".into(),
                },
            );
            if res.is_err() {
                // Injected D2H copy failure during submit_transfer: clean up empty batch
                self.nodes[src_node].engine.free_batch(batch_id)?;
                return Ok(());
            }
            Some(name)
        } else {
            let res = self.nodes[src_node].engine.submit_transfer(batch_id, req);
            if res.is_err() {
                self.nodes[src_node].engine.free_batch(batch_id)?;
                return Ok(());
            }
            None
        };

        summary.batches_submitted += 1;
        let is_staged_gpu_read = opcode == OpCode::Read
            && self.nodes[src_node]
                .engine
                .local_buffer_info(src_addr)
                .and_then(|b| b.staging_addr)
                .is_some();
        self.tracked.push(TrackedBatch {
            src_node,
            dst_node,
            batch_id,
            opcode,
            src_addr,
            is_staged_gpu_read,
            check_node,
            check_addr,
            expected_bytes: payload,
            notif_name,
            verified: false,
        });
        Ok(())
    }

    fn exercise_adversarial_inflight_free(&mut self, summary: &mut DstSummary) -> Result<()> {
        let active: Vec<(usize, u64)> = self
            .tracked
            .iter()
            .filter(|t| !t.verified)
            .map(|t| (t.src_node, t.src_addr))
            .collect();
        if active.is_empty() {
            return Ok(());
        }
        let (node_idx, addr) = active[self.rng.gen_range(active.len())];
        let res = if self.rng.gen_percent(50) {
            self.nodes[node_idx].engine.free_local_memory(addr)
        } else {
            self.nodes[node_idx].engine.unregister_local_memory(addr)
        };
        if !matches!(res, Err(MagnumError::Busy(_))) {
            return Err(MagnumError::InvalidState(format!(
                "DST seed {}: expected Busy when freeing/unregistering active transfer buffer {addr:#x}, got {res:?}",
                self.cfg.seed
            )));
        }
        summary.inflight_free_rejections += 1;
        Ok(())
    }

    fn collect_notifications(&mut self) -> Result<()> {
        for (node_idx, node) in self.nodes.iter().enumerate() {
            for notif in node.engine.receive_notifications()? {
                if !self.received_notifs.insert((node_idx, notif.name.clone())) {
                    return Err(MagnumError::InvalidState(format!(
                        "DST seed {}: duplicate notification '{}' received on node {}",
                        self.cfg.seed, notif.name, node.name
                    )));
                }
            }
        }
        Ok(())
    }

    fn verify_all_invariants(&self, step: usize) -> Result<()> {
        for node in &self.nodes {
            node.engine.check_invariants().map_err(|e| {
                MagnumError::InvalidState(format!(
                    "DST seed {} step {} node {}: {e}",
                    self.cfg.seed, step, node.name
                ))
            })?;

            // DMA Use-After-Free Oracle: every live HCA MR must point to live backing memory!
            for (mr_addr, mr_len) in node.backend.live_mr_entries() {
                if !node.memory.contains(mr_addr, mr_len) {
                    return Err(MagnumError::InvalidState(format!(
                        "DST seed {} step {} node {}: DMA UAF detected! live MR [{mr_addr:#x}, len={mr_len}) has no backing memory",
                        self.cfg.seed, step, node.name
                    )));
                }
            }
        }
        Ok(())
    }

    fn verify_completed_batches(&mut self, summary: &mut DstSummary) -> Result<()> {
        for t in &mut self.tracked {
            if t.verified {
                continue;
            }
            let st = self.nodes[t.src_node]
                .engine
                .get_overall_status(t.batch_id)?;
            if !st.status.is_terminal() {
                continue;
            }
            t.verified = true;
            if st.status == TransferStatus::Completed {
                // Strict staged-read visibility oracle: read immediately on Completed
                let actual = self.nodes[t.check_node].engine.read_local_buffer(
                    t.check_addr,
                    0,
                    t.expected_bytes.len(),
                )?;
                if actual != t.expected_bytes {
                    return Err(MagnumError::InvalidState(format!(
                        "DST seed {}: data corruption on {:?} batch {:?} ({} -> {})",
                        self.cfg.seed, t.opcode, t.batch_id, t.src_node, t.dst_node
                    )));
                }
                if let Some(ref name) = t.notif_name {
                    self.expected_notifs.insert((t.dst_node, name.clone()));
                }
                if t.is_staged_gpu_read {
                    summary.staged_gpu_reads_verified += 1;
                }
                if !self.cfg.sharded_cq {
                    summary.sharded_cq_adapter_batches += 1;
                }
                summary.batches_completed += 1;
            } else {
                if let Some(ref name) = t.notif_name {
                    self.forbidden_notifs.insert((t.dst_node, name.clone()));
                }
                summary.batches_failed_or_timed_out += 1;
            }
            self.nodes[t.src_node].engine.free_batch(t.batch_id)?;
        }
        Ok(())
    }
}
