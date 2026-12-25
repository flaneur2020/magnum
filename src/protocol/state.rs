use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::quota::DeviceQuota;
use crate::rail::RailMonitor;
use crate::sieve::SieveEndpointStore;
use crate::types::{
    BatchId, EndpointId, Notification, OpCode, PostPath, RdmaParams, SegmentId, SliceId, TaskId,
    TaskStatus, TimestampNs, TransferRequest, TransferStatus,
};

/// Protocol-level configuration shared between Rust and the Quint specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProtocolConfig {
    pub num_qps_per_endpoint: usize,
    pub max_qp_wr: usize,
    pub max_endpoints: usize,
    pub max_retry_count: u32,
    pub block_size: u64,
    pub slice_timeout_ns: TimestampNs,
    pub rail_error_threshold: u32,
    pub rail_error_window_ns: TimestampNs,
    pub rail_cooldown_ns: TimestampNs,
    pub rail_max_cooldown_ns: TimestampNs,
}

impl ProtocolConfig {
    /// Construct a sanitized [`ProtocolConfig`] from top-level [`RdmaParams`].
    pub fn from_params(params: &RdmaParams) -> Self {
        Self {
            num_qps_per_endpoint: params.endpoint.qp_mul_factor,
            max_qp_wr: params.endpoint.max_qp_wr,
            max_endpoints: params.endpoint.endpoint_store_cap,
            max_retry_count: params.workers.max_retry_count,
            block_size: params.workers.block_size,
            slice_timeout_ns: params.workers.slice_timeout_ns,
            rail_error_threshold: params.workers.rail_error_threshold,
            rail_error_window_ns: params.workers.rail_error_window_ns,
            rail_cooldown_ns: params.workers.rail_cooldown_ns,
            rail_max_cooldown_ns: params.workers.rail_max_cooldown_ns,
        }
        .sanitized()
    }

    /// Enforce non-zero lower bounds required by protocol invariants.
    pub fn sanitized(mut self) -> Self {
        self.num_qps_per_endpoint = self.num_qps_per_endpoint.max(1);
        self.max_qp_wr = self.max_qp_wr.max(1);
        self.max_endpoints = self.max_endpoints.max(1);
        self.max_retry_count = self.max_retry_count.max(1);
        self.block_size = self.block_size.max(1);
        self.slice_timeout_ns = self.slice_timeout_ns.max(1);
        self
    }
}

impl Default for ProtocolConfig {
    fn default() -> Self {
        Self {
            num_qps_per_endpoint: 4,
            max_qp_wr: 256,
            max_endpoints: 1024,
            max_retry_count: 8,
            block_size: 65536,
            slice_timeout_ns: 10_000_000_000,
            rail_error_threshold: 3,
            rail_error_window_ns: 10_000_000_000,
            rail_cooldown_ns: 30_000_000_000,
            rail_max_cooldown_ns: 300_000_000_000,
        }
    }
}

/// Lifecycle state of a live RDMA endpoint.
/// Once reclaimed, the endpoint is garbage-collected from [`EngineState::endpoints`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EndpointStatus {
    Handshaking,
    Ready,
    Reset,
}

/// Protocol state of a single live RDMA endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EndpointRecord {
    pub id: EndpointId,
    pub path: PostPath,
    pub status: EndpointStatus,
    /// Number of inflight work requests per QP (`0..=max_qp_wr`).
    pub qp_wr_depth: Vec<usize>,
    /// Total inflight slices across all QPs on this endpoint.
    pub inflight_count: usize,
}

impl EndpointRecord {
    pub fn new(id: EndpointId, path: PostPath, num_qps: usize) -> Self {
        Self {
            id,
            path,
            status: EndpointStatus::Handshaking,
            qp_wr_depth: vec![0; num_qps],
            inflight_count: 0,
        }
    }
}

/// Explicit state of an RDMA slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SliceState {
    Queued,
    Inflight { ep_id: EndpointId, qp_index: usize },
    Completed,
    Failed,
    Timeout,
    Canceled,
}

impl SliceState {
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            SliceState::Completed
                | SliceState::Failed
                | SliceState::Timeout
                | SliceState::Canceled
        )
    }
}

/// Protocol state of a single slice belonging to a task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SliceRecord {
    pub id: SliceId,
    pub task_id: TaskId,
    pub opcode: OpCode,
    pub source_addr: u64,
    pub target_segment: SegmentId,
    pub target_addr: u64,
    pub length: u64,
    pub state: SliceState,
    pub retry_count: u32,
    pub enqueue_ts: TimestampNs,
    pub submit_ts: TimestampNs,
}

/// Protocol state of a single transfer task (1 `TransferRequest` split into `num_slices` slices).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskRecord {
    pub id: TaskId,
    pub batch_id: BatchId,
    pub request: TransferRequest,
    pub slice_ids: Vec<SliceId>,
    pub num_slices: usize,
    pub success_slices: usize,
    pub failed_slices: usize,
    pub resolved_slices: usize,
    pub transferred_bytes: u64,
    pub first_error: Option<TransferStatus>,
    pub status: TransferStatus,
}

impl TaskRecord {
    pub fn task_status(&self) -> TaskStatus {
        TaskStatus {
            status: self.status,
            transferred_bytes: self.transferred_bytes,
        }
    }
}

/// Protocol state of a transfer batch containing multiple tasks and an optional notification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchRecord {
    pub id: BatchId,
    pub max_size: usize,
    pub task_ids: Vec<TaskId>,
    pub notification: Option<(SegmentId, Notification)>,
    pub notification_sent: bool,
}

/// Complete, deterministic, serializable protocol state of the transfer engine.
/// Directly corresponds to the state variables of `quint/rdma_transfer_engine.qnt`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineState {
    pub config: ProtocolConfig,
    pub now_ns: TimestampNs,
    pub next_batch_id: u64,
    pub next_task_id: u64,
    pub next_slice_id: u64,
    pub next_endpoint_id: u64,
    pub batches: BTreeMap<BatchId, BatchRecord>,
    pub tasks: BTreeMap<TaskId, TaskRecord>,
    pub slices: BTreeMap<SliceId, SliceRecord>,
    /// O(active) index of all slices currently in [`SliceState::Queued`].
    pub queued_slices: BTreeSet<SliceId>,
    /// O(active) index of all slices currently in [`SliceState::Inflight`].
    pub inflight_slices: BTreeSet<SliceId>,
    /// Live (non-reclaimed) endpoints. Reclaimed endpoints are garbage-collected.
    pub endpoints: BTreeMap<EndpointId, EndpointRecord>,
    pub sieve: SieveEndpointStore,
    /// Per-remote-segment rail circuit-breaker monitors (isolated per peer so
    /// opening/failing one peer never clears or affects another peer's rails).
    pub peer_rails: BTreeMap<SegmentId, RailMonitor>,
    pub quota: DeviceQuota,
}

impl EngineState {
    pub fn new(config: ProtocolConfig) -> Self {
        let config = config.sanitized();
        let sieve = SieveEndpointStore::new(config.max_endpoints);
        Self {
            config,
            now_ns: 0,
            next_batch_id: 1,
            next_task_id: 1,
            next_slice_id: 1,
            next_endpoint_id: 1,
            batches: BTreeMap::new(),
            tasks: BTreeMap::new(),
            slices: BTreeMap::new(),
            queued_slices: BTreeSet::new(),
            inflight_slices: BTreeSet::new(),
            endpoints: BTreeMap::new(),
            sieve,
            peer_rails: BTreeMap::new(),
            quota: DeviceQuota::default(),
        }
    }

    /// Read-only access to the [`RailMonitor`] for a specific peer segment.
    pub fn rails_for(&self, remote_segment: SegmentId) -> Option<&RailMonitor> {
        self.peer_rails.get(&remote_segment)
    }

    /// Mutable access to the [`RailMonitor`] for a specific peer segment,
    /// initializing it lazily with protocol cooldown parameters if absent.
    pub fn rails_for_mut(&mut self, remote_segment: SegmentId) -> &mut RailMonitor {
        let cfg = &self.config;
        self.peer_rails.entry(remote_segment).or_insert_with(|| {
            RailMonitor::new(
                cfg.rail_error_threshold,
                cfg.rail_error_window_ns,
                cfg.rail_cooldown_ns,
                cfg.rail_max_cooldown_ns,
            )
        })
    }
}
