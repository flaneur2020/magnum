# `tann` — Formal-Verification-First RDMA Transfer Engine in Rust

`tann` is an RDMA Transfer Engine implemented in Rust, inspired by **Mooncake's TENT** (`mooncake-transfer-engine/tent`) architecture, redesigned with a **pure Sans-I/O protocol state machine** for direct 1-to-1 integration with **[Quint](https://quint-lang.org)** formal verification and Model-Based Testing (MBT).

## Design Intuitions from Mooncake TENT & Rust Improvements

| Subsystem | Mooncake TENT Intuition | `tann` Rust Improvement |
|---|---|---|
| **Transfer Hierarchy** | `Batch -> RdmaTask -> RdmaSlice` with atomic slice status aggregation | Explicit typed IDs (`BatchId`, `TaskId`, `SliceId`, `EndpointId`) instead of raw pointers; explicit `SliceState` enum eliminates double-ack & ABA races between CQ flush and software timeouts |
| **Protocol Core** | Interleaved threads, spinlocks, and raw verbs calls inside `Workers`/`RdmaEndPoint` | **Pure Sans-I/O `ProtocolMachine`** (`EngineState`, `EngineAction`, `EngineEffect`) with deterministic `Clock` trait — maps 1-to-1 to `quint/rdma_transfer_engine.qnt` |
| **Endpoint Cache** | `SIEVEEndpointStore` (NSDI'24) using `std::list` iterators + `waiting_list` | Safe index-based `SieveEndpointStore` with deferred reclamation (`inflight_count == 0`) and built-in invariant checks |
| **Rail Health** | `RailMonitor` circuit breaker with exponential cooldown & `best_mapping` | Deterministic timestamp-driven `RailMonitor` (`now_ns` passed explicitly), directly verifiable in Quint |
| **NIC Load Balancing** | `DeviceQuota` with exponentially smoothed service-time prediction | Pure `DeviceQuota` over `Topology` priority tiers with deterministic tie-breaking |
| **RDMA Backend** | Dynamic `dlopen("libibverbs.so.1")` loader (`ibv_loader.cpp`) | Pluggable `RdmaBackend` trait: `SimRdmaBackend` (real in-memory RDMA copy + fault injection) + feature-gated `ibverbs` dynamic `libibverbs.so.1` loader |
| **Control Plane** | RPC segment exchange, QP bootstrap, notifications | Pluggable `ControlPlane` trait with `InMemoryControlPlane` and `TcpControlServer`/`TcpControlClient` |

## Quint Formal Verification & Conformance Workflow

1. **Specification**: [`quint/rdma_transfer_engine.qnt`](quint/rdma_transfer_engine.qnt) models the full Batch/Task/Slice lifecycle, Endpoint handshake/reset/reclaim lifecycle, per-QP WR depth accounting, SIEVE eviction & deferred reclamation, and RailMonitor failures.
2. **Checked Safety Invariants** (enforced identically in Quint AND `ProtocolMachine::check_invariants()`):
   - `inv_slice_count_conservation`: `success_slices + failed_slices == resolved_slices <= num_slices` matching actual slice states.
   - `inv_task_terminal_consistency`: task status is `Completed` iff all slices succeeded, terminal error iff any slice failed/timed out once all resolved, `Pending` otherwise.
   - `inv_wr_depth_bounds`: `0 <= qp_wr_depth <= max_qp_wr` and exact equality with inflight slices on `(ep, qp)`.
   - `inv_inflight_ep_integrity`: `ep.inflight_count` equals actual inflight slices referencing `ep`.
   - `inv_no_reclaim_while_inflight`: no `Reclaimed` endpoint has any inflight slices.
   - `inv_retry_bound`: `slice.retry_count <= max_retry_count`.
   - `inv_sieve_capacity_and_disjointness`: `|sieve_active| <= max_endpoints` and `active ∩ waiting_list == ∅`.
3. **Trace Conformance Testing (MBT)**: [`tests/quint_conformance.rs`](tests/quint_conformance.rs) invokes `quint run --out-itf=...`, parses the Informal Trace Format (ITF) JSON traces, replays every action into Rust's `ProtocolMachine`, and asserts exact state equality and all invariants at every step.

## Running Tests & Verification

```bash
# Run all Rust unit, integration, and Quint ITF conformance tests
cargo test

# Also verify dynamic libibverbs.so.1 loader feature
cargo test --features ibverbs

# Run Quint typecheck, scenario tests, and randomized invariant checking directly
quint typecheck quint/rdma_transfer_engine.qnt
quint test quint/rdma_transfer_engine.qnt
quint run quint/rdma_transfer_engine.qnt --invariant=all_invariants --max-samples=3000 --max-steps=40
```
