//! `magnum`: A Sans-I/O RDMA transfer engine in Rust, designed from the ground up
//! for [Quint](https://quint-lang.org) formal verification and model-based testing.
//!
//! # Architecture
//!
//! - [`protocol`]: Pure deterministic state machine (`ProtocolMachine`), actions,
//!   effects, runtime invariant checker, and Quint ITF trace integration.
//! - [`sieve`]: Safe, index-based SIEVE endpoint cache with deferred reclamation.
//! - [`rail`]: Deterministic circuit-breaker [`rail::RailMonitor`] with exponential
//!   cooldown and fallback routing.
//! - [`quota`]: Adaptive [`quota::DeviceQuota`] NIC load balancer.
//! - [`topology`] & [`segment`]: Hardware topology, buffer descriptors, and
//!   versioned [`segment::SegmentManager`].
//! - [`memory`]: Local host & GPU [`memory::MemorySpace`] abstraction (including
//!   DMA-BUF export and dynamic `libcuda.so.1` support via `cuda` feature).
//! - [`backend`]: Pure RDMA verbs [`backend::RdmaBackend`] trait with a simulated
//!   fabric backend (with GDR/DMA-BUF simulation) and optional dynamic
//!   `libibverbs.so.1` loader (`ibverbs`, including `ibv_reg_dmabuf_mr`).
//! - [`control`]: Pluggable [`control::ControlPlane`] with both in-memory and
//!   Tonic gRPC (HTTP/2 + Protobuf) implementations.
//! - [`engine`]: Sharded, shared-nothing [`engine::TransferEngine`] driving
//!   per-shard protocol cores, RDMA backend, memory space, and control plane.

pub mod backend;
pub mod control;
#[cfg(feature = "dst")]
pub mod dst;
#[cfg(any(feature = "ibverbs", feature = "cuda"))]
mod dynlib;
pub mod engine;
pub mod error;
pub mod memory;
pub mod protocol;
pub mod quota;
pub mod rail;
pub mod segment;
pub mod sieve;
pub mod topology;
pub mod types;

pub use engine::{EngineBuilder, LocalBufferInfo, TransferEngine};
pub use error::{InvariantViolation, MagnumError, Result};
pub use types::*;
