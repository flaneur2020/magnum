//! `magnum`: An RDMA Transfer Engine in Rust inspired by Mooncake's TENT engine,
//! architected with a pure Sans-I/O protocol state machine for direct integration
//! with [Quint](https://quint-lang.org) formal verification and model-based testing.
//!
//! # Architecture
//!
//! - [`protocol`]: Pure deterministic state machine (`ProtocolMachine`), actions,
//!   effects, runtime invariant checker, and Quint ITF (Informal Trace Format)
//!   serialization/replay.
//! - [`sieve`]: Safe, indexed SIEVE endpoint cache (NSDI'24) with deferred
//!   reclamation while slices are inflight.
//! - [`rail`]: Circuit-breaker [`rail::RailMonitor`] with exponential cooldown
//!   and topology-aware fallback routing.
//! - [`quota`]: Adaptive [`quota::DeviceQuota`] NIC load balancer using
//!   exponentially smoothed service-time prediction.
//! - [`topology`] & [`segment`]: Topology representation, memory buffer descriptors,
//!   and versioned [`segment::SegmentManager`].
//! - [`backend`]: Pluggable [`backend::RdmaBackend`] trait with an in-memory
//!   fault-injectable [`backend::sim::SimRdmaBackend`] and a dynamic `libibverbs.so.1`
//!   [`backend::ibv`] loader (feature `ibverbs`).
//! - [`control`]: Pluggable [`control::ControlPlane`] with in-memory and TCP/JSON
//!   implementations for segment exchange and QP bootstrap.
//! - [`engine`]: High-level TENT-style [`engine::TransferEngine`] orchestrating the
//!   pure protocol machine, RDMA backend, and control plane.

pub mod backend;
pub mod control;
pub mod engine;
pub mod error;
pub mod protocol;
pub mod quota;
pub mod rail;
pub mod segment;
pub mod sieve;
pub mod topology;
pub mod types;

pub use engine::TransferEngine;
pub use error::{Result, MagnumError};
pub use types::*;
