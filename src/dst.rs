//! Deterministic Simulation Testing (DST) framework for `magnum`.
//!
//! Runs a multi-node RDMA cluster completely single-threaded with:
//! - A seeded `SplitMix64` PRNG (100% reproducible from a single `u64` seed)
//! - [`crate::VirtualClock`] logical time
//! - [`QueuedHandshakeDriver`] (reordered/delayed handshakes, zero OS threads)
//! - Deferred WQE completion delivery in [`SimRdmaBackend`] (reordered CQs,
//!   transient WQE errors, rail flaps, and software timeouts)
//! - Continuous per-step safety invariant checks, a shadow byte-integrity oracle,
//!   and a post-heal quiescence / zero-leak oracle.

use std::sync::Arc;

use crate::backend::sim::{SimRdmaBackend, SimRdmaFabric};
use crate::backend::WcStatus;
use crate::control::InMemoryControlFabric;
use crate::engine::{QueuedHandshakeDriver, TransferEngine};
use crate::error::{MagnumError, Result};
use crate::topology::Topology;
use crate::types::{
    BatchId, MemoryOptions, NicId, OpCode, RdmaParams, SegmentId, TransferRequest, TransferStatus,
    VirtualClock,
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
        Self {
            seed,
            num_nodes: 3,
            nics_per_node: 2,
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
    pub wqes_delivered: usize,
    pub faults_injected: usize,
    pub handshakes_driven: usize,
}

struct DstNode {
    name: String,
    engine: Arc<TransferEngine>,
    backend: Arc<SimRdmaBackend>,
    handshakes: Arc<QueuedHandshakeDriver>,
    peer_segments: Vec<Option<SegmentId>>,
    /// Dedicated buffer slots so concurrent transfers operate on disjoint regions.
    slots: Vec<u64>,
}

struct TrackedBatch {
    src_node: usize,
    dst_node: usize,
    batch_id: BatchId,
    opcode: OpCode,
    check_node: usize,
    check_addr: u64,
    expected_bytes: Vec<u8>,
    verified: bool,
}

/// Single-threaded discrete-event simulator for multi-node `magnum` clusters.
pub struct SimWorld {
    cfg: DstConfig,
    rng: SeededRng,
    clock: Arc<VirtualClock>,
    nodes: Vec<DstNode>,
    tracked: Vec<TrackedBatch>,
    next_slot_cursor: usize,
}

impl SimWorld {
    pub fn new(cfg: DstConfig) -> Result<Self> {
        let fabric = SimRdmaFabric::new();
        let control_fabric = InMemoryControlFabric::new();
        let clock = Arc::new(VirtualClock::new(1_000));

        let mut params = RdmaParams::default();
        params.endpoint.endpoint_store_cap = cfg.max_endpoints;
        params.endpoint.qp_mul_factor = 2;
        params.endpoint.max_qp_wr = cfg.max_qp_wr;
        params.workers.max_retry_count = cfg.max_retry_count;
        params.workers.block_size = cfg.block_size;
        params.workers.slice_timeout_ns = cfg.slice_timeout_ns;
        params.workers.rail_error_threshold = 2;
        params.workers.rail_error_window_ns = 100_000;
        params.workers.rail_cooldown_ns = 10_000;
        params.workers.rail_max_cooldown_ns = 40_000;

        let num_slots = 16;
        let slot_size = (cfg.block_size * 2) as usize;
        let mut nodes = Vec::with_capacity(cfg.num_nodes);

        for i in 0..cfg.num_nodes {
            let name = format!("dst-node-{i}");
            let topo = Topology::synthetic(cfg.nics_per_node, cfg.nics_per_node.min(2), 100);
            let backend = fabric.attach_node(name.clone(), &topo);
            backend.configure_faults(|f| {
                f.defer_completions = true;
            });
            let handshakes = QueuedHandshakeDriver::new();

            let control = control_fabric.attach_node(format!("sim://{name}:9000"));
            let engine = TransferEngine::builder(
                name.clone(),
                topo,
                backend.memory_space(),
                backend.clone(),
                control,
            )
            .machine_id(format!("machine-{i}"))
            .params(params.clone())
            .clock(clock.clone())
            .handshake_driver(handshakes.clone())
            .build()?;

            let mut slots = Vec::with_capacity(num_slots);
            for _ in 0..num_slots {
                let addr = engine.allocate_local_memory(slot_size, MemoryOptions::default())?;
                slots.push(addr);
            }

            nodes.push(DstNode {
                name,
                engine,
                backend,
                handshakes,
                peer_segments: vec![None; cfg.num_nodes],
                slots,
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
            next_slot_cursor: 0,
        })
    }

    /// Run the full deterministic simulation (chaos phase + healing/quiescence phase).
    pub fn run(&mut self) -> Result<DstSummary> {
        let mut summary = DstSummary {
            seed: self.cfg.seed,
            ..Default::default()
        };

        // Phase 1: Randomized workload + fault injection + out-of-order delivery
        for step in 0..self.cfg.steps {
            // Advance virtual clock deterministically
            let dt = 100 + (self.rng.next_u64() % 2_000);
            self.clock.advance(dt);

            // Periodically submit new multi-slice Write or Read batches on fresh disjoint slots
            if self.tracked.len() < 12 && self.rng.gen_percent(30) {
                self.submit_random_batch(&mut summary)?;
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
                    if self.nodes[i].backend.deliver_deferred_wr(pick, inject)? {
                        summary.wqes_delivered += 1;
                    }
                }
            }

            // Poll all engines
            for node in &self.nodes {
                node.engine.poll_once()?;
            }

            // Continuous per-step safety invariant & byte-integrity oracle
            self.verify_all_invariants(step)?;
            self.verify_completed_batches(&mut summary)?;
        }

        // Phase 2: Heal all faults and drain until quiescence
        for node in &self.nodes {
            node.backend.configure_faults(|f| {
                f.down_rails.clear();
                f.fail_next_wqes = 0;
                f.stall_completions = false;
            });
        }

        for drain_step in 0..200 {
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
            self.verify_all_invariants(self.cfg.steps + drain_step)?;
            self.verify_completed_batches(&mut summary)?;

            let all_quiescent = self.nodes.iter().all(|n| {
                let (q, inf, w, bytes) = n.engine.active_resource_counts();
                q == 0 && inf == 0 && w == 0 && bytes == 0 && n.handshakes.pending_count() == 0
            });
            if all_quiescent && self.tracked.iter().all(|t| t.verified) {
                break;
            }
        }

        // Phase 3: Final quiescence & zero-leak assertions
        for node in &self.nodes {
            let (q, inf, w, bytes) = node.engine.active_resource_counts();
            if q != 0 || inf != 0 || w != 0 || bytes != 0 {
                return Err(MagnumError::InvalidState(format!(
                    "DST seed {} failed to quiesce on {}: queued={q}, inflight={inf}, waiting={w}, quota_bytes={bytes}",
                    self.cfg.seed, node.name
                )));
            }
        }

        Ok(summary)
    }

    fn submit_random_batch(&mut self, summary: &mut DstSummary) -> Result<()> {
        let slot_idx = self.next_slot_cursor;
        if slot_idx >= self.nodes[0].slots.len() {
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

        let src_addr = self.nodes[src_node].slots[slot_idx];
        let dst_addr = self.nodes[dst_node].slots[slot_idx];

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
        self.nodes[src_node].engine.submit_transfer(
            batch_id,
            vec![TransferRequest {
                opcode,
                source_addr: src_addr,
                target_id: seg_id,
                target_addr: dst_addr,
                length: len,
            }],
        )?;

        summary.batches_submitted += 1;
        self.tracked.push(TrackedBatch {
            src_node,
            dst_node,
            batch_id,
            opcode,
            check_node,
            check_addr,
            expected_bytes: payload,
            verified: false,
        });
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
                summary.batches_completed += 1;
            } else {
                summary.batches_failed_or_timed_out += 1;
            }
            self.nodes[t.src_node].engine.free_batch(t.batch_id)?;
        }
        Ok(())
    }
}
