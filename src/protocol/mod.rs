//! Pure Sans-I/O RDMA transfer protocol state machine.
//!
//! Every state field in [`state::EngineState`] and every transition in
//! [`action::EngineAction`] / [`machine::ProtocolMachine`] maps 1-to-1 to the
//! Quint formal specification in `quint/rdma_transfer_engine.qnt`.

pub mod action;
mod invariants;
pub mod itf;
pub mod machine;
pub mod state;

pub use action::{EngineAction, EngineEffect, StepOutcome};
pub use machine::ProtocolMachine;
pub use state::{
    BatchRecord, EndpointRecord, EndpointStatus, EngineState, ProtocolConfig, SliceRecord,
    SliceState, TaskRecord,
};
