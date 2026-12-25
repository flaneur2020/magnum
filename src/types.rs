use serde::{Deserialize, Serialize};
use std::fmt;

/// Local segment sentinel ID, matching Mooncake TENT's `LOCAL_SEGMENT_ID (0ull)`.
pub const LOCAL_SEGMENT_ID: SegmentId = SegmentId(0);

/// Wildcard memory location, matching Mooncake TENT's `kWildcardLocation`.
pub const WILDCARD_LOCATION: &str = "*";

macro_rules! define_id {
    ($name:ident, $inner:ty) => {
        #[derive(
            Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
        )]
        #[serde(transparent)]
        pub struct $name(pub $inner);

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}({})", stringify!($name), self.0)
            }
        }
    };
}

define_id!(BatchId, u64);
define_id!(TaskId, u64);
define_id!(SliceId, u64);
define_id!(SegmentId, u64);
define_id!(EndpointId, u64);
define_id!(NicId, usize);
define_id!(MemId, usize);
define_id!(QpIndex, usize);
define_id!(MrHandle, u64);

/// Logical or monotonic timestamp in nanoseconds.
/// Using a typed integer makes the protocol deterministic and directly comparable
/// with Quint's integer logical clock.
pub type TimestampNs = u64;

/// RDMA transfer operation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OpCode {
    Read,
    Write,
}

/// Transfer status matching Mooncake TENT's `TransferStatusEnum`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TransferStatus {
    Initial,
    Pending,
    Invalid,
    Canceled,
    Completed,
    Timeout,
    Failed,
}

impl TransferStatus {
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            TransferStatus::Invalid
                | TransferStatus::Canceled
                | TransferStatus::Completed
                | TransferStatus::Timeout
                | TransferStatus::Failed
        )
    }
}

/// Snapshot of a task or batch's progress.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskStatus {
    pub status: TransferStatus,
    pub transferred_bytes: u64,
}

/// Named snapshot of live protocol resources across one or all engine shards.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceCounts {
    pub queued_slices: usize,
    pub inflight_slices: usize,
    pub sieve_waiting: usize,
    pub active_quota_bytes: u64,
}

impl ResourceCounts {
    /// Returns `true` when zero slices, waiting endpoints, or quota bytes remain active.
    pub fn is_quiescent(self) -> bool {
        self.queued_slices == 0
            && self.inflight_slices == 0
            && self.sieve_waiting == 0
            && self.active_quota_bytes == 0
    }
}

/// Memory access permissions for registered buffers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Permission {
    LocalReadWrite,
    GlobalReadOnly,
    #[default]
    GlobalReadWrite,
}

/// Memory location string (e.g., `"cpu:0"`, `"cuda:0"`, or `"*"`).
pub type Location = String;

/// Transport type enum mirroring TENT's `TransportType`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TransportType {
    #[default]
    Rdma,
    Shm,
    Tcp,
    Unspec,
}

/// Options when allocating or registering local memory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryOptions {
    pub location: Location,
    pub perm: Permission,
    pub transport: TransportType,
    pub internal: bool,
}

impl Default for MemoryOptions {
    fn default() -> Self {
        Self {
            location: WILDCARD_LOCATION.to_string(),
            perm: Permission::GlobalReadWrite,
            transport: TransportType::Rdma,
            internal: false,
        }
    }
}

/// A single RDMA transfer request submitted inside a batch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferRequest {
    pub opcode: OpCode,
    /// Local virtual address (or buffer base address in simulated backend).
    pub source_addr: u64,
    /// Target remote (or local) segment handle.
    pub target_id: SegmentId,
    /// Remote virtual address / offset within the target segment.
    pub target_addr: u64,
    /// Length in bytes.
    pub length: u64,
}

/// Control-plane notification attached to a batch or sent standalone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Notification {
    pub name: String,
    pub msg: String,
}

/// RDMA device parameters (from TENT `DeviceParams`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceParams {
    pub num_cq_list: usize,
    pub port: u8,
    pub gid_index: i32,
    pub max_cqe: usize,
}

impl Default for DeviceParams {
    fn default() -> Self {
        Self {
            num_cq_list: 4,
            port: 1,
            gid_index: -1,
            max_cqe: 4096,
        }
    }
}

/// RDMA endpoint parameters (from TENT `EndPointParams`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EndpointParams {
    pub endpoint_store_cap: usize,
    pub qp_mul_factor: usize,
    pub max_sge: usize,
    pub max_qp_wr: usize,
    pub max_inline_bytes: usize,
}

impl Default for EndpointParams {
    fn default() -> Self {
        Self {
            endpoint_store_cap: 1024,
            qp_mul_factor: 4,
            max_sge: 4,
            max_qp_wr: 256,
            max_inline_bytes: 64,
        }
    }
}

/// Worker & scheduling parameters (from TENT `WorkerParams`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerParams {
    pub num_workers: usize,
    pub max_retry_count: u32,
    pub block_size: u64,
    pub slice_timeout_ns: TimestampNs,
    pub rail_error_threshold: u32,
    pub rail_error_window_ns: TimestampNs,
    pub rail_cooldown_ns: TimestampNs,
    pub rail_max_cooldown_ns: TimestampNs,
}

impl Default for WorkerParams {
    fn default() -> Self {
        Self {
            num_workers: 4,
            max_retry_count: 8,
            block_size: 65536,
            slice_timeout_ns: 10_000_000_000, // 10s
            rail_error_threshold: 3,
            rail_error_window_ns: 10_000_000_000, // 10s
            rail_cooldown_ns: 30_000_000_000,     // 30s
            rail_max_cooldown_ns: 300_000_000_000, // 300s
        }
    }
}

/// GPUDirect RDMA (GDR) operating mode for GPU memory buffers (`cuda:*`, `rocm:*`, `npu:*`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GdrMode {
    /// Prefer zero-copy GPUDirect RDMA (DMA-BUF if available, else peer-memory `ibv_reg_mr`);
    /// automatically fall back to host bounce-buffer staging when GDR is unavailable.
    #[default]
    Auto,
    /// Require zero-copy GPUDirect RDMA for GPU buffers; return an error if unavailable.
    ForceDirect,
    /// Disable GPUDirect RDMA; always stage GPU buffers through host memory.
    Disabled,
}

/// Top-level RDMA transport configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RdmaParams {
    pub device: DeviceParams,
    pub endpoint: EndpointParams,
    pub workers: WorkerParams,
    pub allow_cross_numa: bool,
    #[serde(default)]
    pub gdr_mode: GdrMode,
}

impl Default for RdmaParams {
    fn default() -> Self {
        Self {
            device: DeviceParams::default(),
            endpoint: EndpointParams::default(),
            workers: WorkerParams::default(),
            allow_cross_numa: true,
            gdr_mode: GdrMode::Auto,
        }
    }
}

/// Logical routing path key `(local_nic, remote_segment, remote_nic)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PostPath {
    pub local_nic: NicId,
    pub remote_segment: SegmentId,
    pub remote_nic: NicId,
}

/// Clock trait enabling deterministic time in tests and Quint trace replay.
pub trait Clock: Send + Sync {
    fn now_ns(&self) -> TimestampNs;
}

/// Real monotonic clock backed by `std::time::Instant`.
pub struct SystemClock {
    origin: std::time::Instant,
}

impl SystemClock {
    pub fn new() -> Self {
        Self {
            origin: std::time::Instant::now(),
        }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    fn now_ns(&self) -> TimestampNs {
        self.origin.elapsed().as_nanos() as u64
    }
}

/// Deterministic virtual clock for simulation, unit tests, and Quint conformance.
pub struct VirtualClock {
    now: std::sync::atomic::AtomicU64,
}

impl VirtualClock {
    pub fn new(initial_ns: TimestampNs) -> Self {
        Self {
            now: std::sync::atomic::AtomicU64::new(initial_ns),
        }
    }

    pub fn advance(&self, delta_ns: TimestampNs) -> TimestampNs {
        self.now
            .fetch_add(delta_ns, std::sync::atomic::Ordering::SeqCst)
            + delta_ns
    }

    pub fn set(&self, ts_ns: TimestampNs) {
        self.now.store(ts_ns, std::sync::atomic::Ordering::SeqCst);
    }
}

impl Clock for VirtualClock {
    fn now_ns(&self) -> TimestampNs {
        self.now.load(std::sync::atomic::Ordering::SeqCst)
    }
}
