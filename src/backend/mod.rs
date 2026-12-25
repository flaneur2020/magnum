pub mod sim;

#[cfg(feature = "ibverbs")]
pub mod ibv;

use crate::error::Result;
use crate::memory::DmaBufInfo;
use crate::segment::DeviceDesc;
use crate::topology::MemType;
use crate::types::{EndpointId, MrHandle, NicId, Notification, OpCode, Permission, SliceId};

/// RDMA Work Completion status (subset of `ibv_wc_status`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WcStatus {
    Success,
    FlushErr,
    RetryExceeded,
    TransportErr(String),
}

/// A single polled RDMA work completion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RdmaWorkCompletion {
    pub slice_id: SliceId,
    pub status: WcStatus,
}

/// Capability flags advertised by an [`RdmaBackend`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BackendCapabilities {
    /// Backend maintains independent per-shard CQs (`poll_cq(Some(shard_id), ...)`).
    pub sharded_cq: bool,
    /// Backend supports zero-copy GPUDirect RDMA (DMA-BUF or peer-memory).
    pub gdr: bool,
    /// Backend supports Linux DMA-BUF registration (`ibv_reg_dmabuf_mr`).
    pub dmabuf: bool,
}

/// Mechanism used to register a memory region with the RDMA HCA.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum GdrRegistrationKind {
    #[default]
    Host,
    /// Zero-copy GPUDirect RDMA via Linux DMA-BUF (`ibv_reg_dmabuf_mr`).
    DmaBuf,
    /// Zero-copy GPUDirect RDMA via peer-memory (`nvidia-peermem` + `ibv_reg_mr`).
    PeerMem,
}

/// Parameters for registering a host or GPU memory region with an [`RdmaBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryRegSpec {
    pub addr: u64,
    pub length: u64,
    pub perm: Permission,
    pub mem_type: MemType,
    pub device_id: usize,
    pub dmabuf: Option<DmaBufInfo>,
}

impl MemoryRegSpec {
    /// Convenience constructor for standard host memory registration.
    pub fn host(addr: u64, length: u64, perm: Permission) -> Self {
        Self {
            addr,
            length,
            perm,
            mem_type: MemType::Host,
            device_id: 0,
            dmabuf: None,
        }
    }
}

/// Result of registering a local memory region across all local RDMA NICs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisteredMr {
    pub handle: MrHandle,
    pub addr: u64,
    pub length: u64,
    pub lkeys: Vec<u32>,
    pub rkeys: Vec<u32>,
    pub mem_type: MemType,
    pub gdr_kind: GdrRegistrationKind,
}

/// Concrete RDMA Work Request handed to [`RdmaBackend::post_rdma`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RdmaWr {
    /// Owning engine shard ID (routes completions to that shard's CQ).
    pub shard_id: usize,
    pub slice_id: SliceId,
    pub ep_id: EndpointId,
    pub qp_index: usize,
    pub opcode: OpCode,
    pub local_nic: NicId,
    pub source_addr: u64,
    pub lkey: u32,
    pub peer_segment_name: String,
    pub remote_nic: NicId,
    pub target_addr: u64,
    pub rkey: u32,
    pub length: u64,
}

/// Pure RDMA verbs backend trait (MR registration, QP lifecycle, WRs/CQs, notifications).
///
/// Host/GPU memory allocation and byte access are intentionally separated into
/// [`crate::memory::MemorySpace`] so backend-specific memory representations
/// do not leak into the verbs interface.
pub trait RdmaBackend: Send + Sync {
    fn devices(&self) -> Vec<DeviceDesc>;

    /// Query optional backend capabilities (sharded CQs, GPUDirect RDMA, DMA-BUF).
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities::default()
    }

    /// Register a host or GPU memory region across all local RDMA devices.
    fn register_memory(&self, spec: &MemoryRegSpec) -> Result<RegisteredMr>;

    /// Unregister a previously registered memory region.
    fn unregister_memory(&self, handle: MrHandle) -> Result<()>;

    /// Create RC QPs (and optional notification QP) for `ep_id` on `local_nic`.
    /// Returns `(data_qp_nums, notify_qp_num)`.
    fn create_endpoint_qps(
        &self,
        ep_id: EndpointId,
        local_nic: NicId,
        num_qps: usize,
    ) -> Result<(Vec<u32>, u32)>;

    /// Transition QPs of `ep_id` through INIT -> RTR -> RTS using peer QP info.
    fn connect_endpoint_qps(
        &self,
        ep_id: EndpointId,
        peer_segment: &str,
        peer_nic: &str,
        peer_qp_nums: &[u32],
        peer_notify_qp: u32,
    ) -> Result<()>;

    /// Transition QPs of `ep_id` to ERR/RESET (flushing any inflight WQEs).
    fn reset_endpoint_qps(&self, ep_id: EndpointId) -> Result<()>;

    /// Destroy QPs and free resources of a reclaimed endpoint.
    fn destroy_endpoint_qps(&self, ep_id: EndpointId) -> Result<()>;

    /// Post an RDMA Read or Write work request.
    fn post_rdma(&self, wr: RdmaWr) -> Result<()>;

    /// Poll up to `max_entries` work completions.
    ///
    /// When `shard_id` is `Some(id)` and `capabilities().sharded_cq` is true,
    /// polls only that shard's completion queue without touching other shards.
    fn poll_cq(
        &self,
        shard_id: Option<usize>,
        max_entries: usize,
    ) -> Result<Vec<RdmaWorkCompletion>>;

    /// Send an RDMA/control notification to a remote segment.
    fn send_notification(&self, peer_segment: &str, notif: Notification) -> Result<()>;

    /// Drain received notifications.
    fn poll_notifications(&self) -> Result<Vec<Notification>>;
}
