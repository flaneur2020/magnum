use thiserror::Error;

pub type Result<T> = std::result::Result<T, MagnumError>;

/// Dedicated error type for formal safety invariant checks (verification/testing).
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("invariant violation: {0}")]
pub struct InvariantViolation(pub String);

/// Concise, actionable error surface for `magnum`.
///
/// Internal backpressure (such as a full QP send queue) is modeled as a normal
/// control-flow outcome rather than an error, and safety invariant failures use
/// [`InvariantViolation`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MagnumError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("resource busy: {0}")]
    Busy(String),

    #[error("invalid state transition: {0}")]
    InvalidState(String),

    #[error("transport error: {0}")]
    Transport(String),

    #[error("control plane error: {0}")]
    ControlPlane(String),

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
