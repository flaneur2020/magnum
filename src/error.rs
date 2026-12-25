use thiserror::Error;

use crate::types::{BatchId, EndpointId, NicId, SegmentId, SliceId, TaskId};

pub type Result<T> = std::result::Result<T, MagnumError>;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MagnumError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("segment not found: {0}")]
    SegmentNotFound(String),

    #[error("segment id not found: {0:?}")]
    SegmentIdNotFound(SegmentId),

    #[error("buffer out of bounds: addr={addr:#x}, length={length}")]
    BufferOutOfBounds { addr: u64, length: u64 },

    #[error("device not found: {0}")]
    DeviceNotFound(String),

    #[error("nic id not found: {0:?}")]
    NicNotFound(NicId),

    #[error("batch not found: {0:?}")]
    BatchNotFound(BatchId),

    #[error("batch full: capacity={capacity}, requested={requested}")]
    BatchFull { capacity: usize, requested: usize },

    #[error("batch still has pending tasks: {0:?}")]
    BatchBusy(BatchId),

    #[error("task not found: {0:?}")]
    TaskNotFound(TaskId),

    #[error("slice not found: {0:?}")]
    SliceNotFound(SliceId),

    #[error("endpoint not found: {0:?}")]
    EndpointNotFound(EndpointId),

    #[error("invalid state transition: {0}")]
    InvalidTransition(String),

    #[error("no available route for slice {0:?}")]
    NoAvailableRoute(SliceId),

    #[error("qp work request queue full: ep={ep_id:?}, qp={qp_index}")]
    QpFull { ep_id: EndpointId, qp_index: usize },

    #[error("transport error: {0}")]
    Transport(String),

    #[error("control plane error: {0}")]
    ControlPlane(String),

    #[error("invariant violation: {0}")]
    InvariantViolation(String),

    #[error("io error: {0}")]
    Io(String),
}

impl From<std::io::Error> for MagnumError {
    fn from(err: std::io::Error) -> Self {
        MagnumError::Io(err.to_string())
    }
}

impl From<serde_json::Error> for MagnumError {
    fn from(err: serde_json::Error) -> Self {
        MagnumError::InvalidArgument(format!("json error: {err}"))
    }
}
