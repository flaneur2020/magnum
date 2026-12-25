use serde::{Deserialize, Serialize};

use crate::types::{
    BatchId, EndpointId, NicId, Notification, OpCode, PostPath, SegmentId, SliceId, TimestampNs,
    TransferRequest,
};

/// Deterministic protocol input actions.
/// Each variant maps 1-to-1 to a Quint `action` in `quint/rdma_transfer_engine.qnt`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EngineAction {
    /// Advance logical clock.
    Tick { now_ns: TimestampNs },

    /// Allocate a new empty batch with capacity `max_size`.
    AllocateBatch { max_size: usize },

    /// Free a batch once all its tasks have reached terminal status.
    FreeBatch { batch_id: BatchId },

    /// Submit one or more transfer requests into an allocated batch,
    /// splitting each request into fixed-size slices.
    SubmitTransfer {
        batch_id: BatchId,
        requests: Vec<TransferRequest>,
        notification: Option<(SegmentId, Notification)>,
        now_ns: TimestampNs,
    },

    /// Create a new RDMA endpoint for `path` (entering `Handshaking`),
    /// inserting it into the SIEVE cache (possibly evicting a victim).
    CreateEndpoint { path: PostPath },

    /// Handshake succeeded: transition endpoint `Handshaking -> Ready`.
    EndpointConnected { ep_id: EndpointId },

    /// Handshake failed: transition endpoint `Handshaking -> Reset`, move to
    /// SIEVE waiting list, and record a rail failure.
    EndpointConnectFailed {
        ep_id: EndpointId,
        now_ns: TimestampNs,
    },

    /// Schedule a `Queued` slice onto a `Ready` endpoint and QP slot.
    /// If the QP send queue is full, returns [`StepOutcome::scheduled == false`]
    /// (backpressure) without error.
    ScheduleSlice {
        slice_id: SliceId,
        ep_id: EndpointId,
        qp_index: usize,
        now_ns: TimestampNs,
    },

    /// CQ completion succeeded for an `Inflight` slice.
    CompleteSliceOk {
        slice_id: SliceId,
        now_ns: TimestampNs,
    },

    /// CQ completion failed for an `Inflight` slice (`is_flush = true` for `IBV_WC_WR_FLUSH_ERR`).
    /// Retries if `retry_count + 1 < max_retry_count`, otherwise marks the slice `Failed`.
    CompleteSliceErr {
        slice_id: SliceId,
        is_flush: bool,
        now_ns: TimestampNs,
    },

    /// Software timeout expired for an `Inflight` slice.
    /// Marks the slice `Timeout`, resets its endpoint, and records a rail failure.
    TimeoutSlice {
        slice_id: SliceId,
        now_ns: TimestampNs,
    },

    /// Explicitly cancel a `Queued` slice.
    CancelSlice { slice_id: SliceId },

    /// Reset an endpoint (e.g., due to async link error), moving it from active
    /// SIEVE map into `waiting_list`.
    ResetEndpoint {
        ep_id: EndpointId,
        now_ns: TimestampNs,
    },

    /// Reclaim and garbage-collect a waiting endpoint once `inflight_count == 0`.
    ReclaimEndpoint { ep_id: EndpointId },

    /// Explicitly mark a rail recovered for a specific peer segment.
    RailRecover {
        remote_segment: SegmentId,
        local_nic: NicId,
        remote_nic: NicId,
    },
}

/// Structured return value from [`super::machine::ProtocolMachine::step`],
/// avoiding any need for callers to peek at private ID counters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StepOutcome {
    pub effects: Vec<EngineEffect>,
    pub created_batch: Option<BatchId>,
    pub created_endpoint: Option<EndpointId>,
    /// Slices newly created by `SubmitTransfer`, in request order.
    pub created_slices: Vec<SliceId>,
    /// `(source_addr, length)` if this transition moved a slice from non-terminal to terminal.
    /// Guarantees callers (e.g., buffer pinning) never double-unpin on idempotent stale WCs.
    pub terminated_slice: Option<(u64, u64)>,
    /// For `ScheduleSlice`: `true` if posted, `false` on QP backpressure.
    pub scheduled: bool,
}

/// Pure side-effect commands emitted by [`super::machine::ProtocolMachine::step`].
/// Executed by the outer runtime shell (`TransferEngine` + `RdmaBackend` + `ControlPlane`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EngineEffect {
    /// Initiate RDMA QP bootstrap handshake with remote peer for `ep_id`.
    InitiateHandshake { ep_id: EndpointId, path: PostPath },

    /// Post an RDMA Read/Write work request for `slice_id` on `(ep_id, qp_index)`.
    PostRdmaWr {
        slice_id: SliceId,
        ep_id: EndpointId,
        qp_index: usize,
        opcode: OpCode,
        source_addr: u64,
        target_segment: SegmentId,
        target_addr: u64,
        length: u64,
    },

    /// Reset/transition QPs of `ep_id` to ERR/RESET state so inflight WQEs flush.
    ResetEndpointQps { ep_id: EndpointId },

    /// Destroy QPs and free backend resources of a reclaimed endpoint.
    DestroyEndpoint { ep_id: EndpointId },

    /// Fire a batch completion notification once all tasks in a batch succeed.
    SendNotification {
        batch_id: BatchId,
        target_segment: SegmentId,
        notification: Notification,
    },
}
