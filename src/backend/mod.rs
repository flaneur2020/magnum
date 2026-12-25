pub mod sim;

#[cfg(feature = "ibverbs")]
pub mod ibv;

use crate::error::{MagnumError, Result};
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
/// Host/simulated memory allocation and byte access are intentionally separated
/// into [`crate::memory::MemorySpace`] so backend-specific memory representations
/// do not leak into the verbs interface.
pub trait RdmaBackend: Send + Sync {
    fn devices(&self) -> Vec<DeviceDesc>;

    /// Register a host memory region across all local RDMA devices.
    fn register_memory(&self, addr: u64, length: u64, perm: Permission) -> Result<RegisteredMr>;

    /// Whether this RDMA backend supports zero-copy GPUDirect RDMA (via DMA-BUF or peer-memory).
    fn supports_gdr(&self) -> bool {
        false
    }

    /// Whether this RDMA backend supports Linux DMA-BUF registration (`ibv_reg_dmabuf_mr`).
    fn supports_dmabuf(&self) -> bool {
        false
    }

    /// Register a host or GPU memory region using [`MemoryRegSpec`] (supports GDR/DMA-BUF).
    fn register_memory_with_spec(&self, spec: &MemoryRegSpec) -> Result<RegisteredMr> {
        if spec.mem_type.is_device() {
            return Err(MagnumError::Transport(
                "GPUDirect RDMA not supported by this RDMA backend".into(),
            ));
        }
        self.register_memory(spec.addr, spec.length, spec.perm)
    }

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
    fn poll_cq(&self, max_entries: usize) -> Result<Vec<RdmaWorkCompletion>>;

    /// Whether this backend supports independent per-shard CQ polling via [`Self::poll_cq_shard`].
    fn supports_sharded_cq(&self) -> bool {
        false
    }

    /// Poll up to `max_entries` work completions belonging to `shard_id`.
    fn poll_cq_shard(
        &self,
        _shard_id: usize,
        max_entries: usize,
    ) -> Result<Vec<RdmaWorkCompletion>> {
        self.poll_cq(max_entries)
    }

    /// Send an RDMA/control notification to a remote segment.
    fn send_notification(&self, peer_segment: &str, notif: Notification) -> Result<()>;

    /// Drain received notifications.
    fn poll_notifications(&self) -> Result<Vec<Notification>>;
}
