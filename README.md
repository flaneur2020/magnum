# magnum

A Sans-I/O, sharded RDMA transfer engine in Rust, designed from the ground up for [Quint](https://quint-lang.org) formal verification and deterministic simulation testing (DST).

![magnum architecture](assets/architecture.svg)

## Architecture

- **Pure Sans-I/O Protocol Core (`src/protocol/`)**: All transfer scheduling, retries, timeouts, SIEVE endpoint lifecycles, per-peer rail circuit breaking, and adaptive NIC quotas live in a deterministic state machine (`Action → step() → Effects`), completely decoupled from I/O and clocks.
- **Formal Verification & DST (`quint/`, `src/dst.rs`)**: A 1-to-1 Quint specification (`quint/rdma_transfer_engine.qnt`) checks safety invariants and replays ITF traces directly against the Rust core; a single-threaded seeded DST harness exercises out-of-order handshakes, CQ reordering, rail flaps, timeouts, and post-heal zero-leak quiescence.
- **Sharded Shared-Nothing Runtime (`src/engine/`)**: Each worker shard owns an independent `ProtocolMachine`, CQ path, and handshake channel with zero cross-shard protocol locking, configured via `EngineBuilder` and managed by an exclusive RAII `ShardedWorkerGuard` lease.
- **gRPC Control Plane (`src/control/`, `proto/control.proto`)**: Tonic HTTP/2 + Protobuf control plane for segment metadata exchange, QP bootstrap handshakes, and notifications, with pluggable `PeerDirectory` service discovery and shared Tokio runtime support (plus an in-memory fabric for DST).
- **GPU VRAM & GPUDirect RDMA (`src/memory/`, `src/backend/`)**: Supports zero-copy GDR via Linux DMA-BUF (`ibv_reg_dmabuf_mr`) or peer-memory (`ibv_reg_mr`), dynamic `libcuda.so.1` / `libibverbs.so.1` loading (`cuda` / `ibverbs` features, zero build-time SDK headers), and automatic NUMA-local host bounce-buffer staging fallback (`GdrMode::{Auto, ForceDirect, Disabled}`).

## Quick Start

```bash
# Run unit, DST, integration, and Quint ITF conformance tests
cargo test --all-features

# Scale up deterministic simulation fuzzing depth
MAGNUM_DST_SEEDS=100 cargo test --test dst

# Lint strictly across all targets and features
cargo clippy --all-targets --all-features -- -D warnings

# Verify the Quint specification directly
quint test quint/rdma_transfer_engine.qnt
quint run quint/rdma_transfer_engine.qnt --invariant=all_invariants
```
