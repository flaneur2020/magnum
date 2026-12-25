# magnum

A Sans-I/O RDMA transfer engine in Rust, designed from the ground up for [Quint](https://quint-lang.org) formal verification.

![magnum architecture](assets/architecture.svg)

## Design

- **Pure Sans-I/O Protocol Core**: All transfer scheduling, retries, timeouts, and endpoint lifecycles live in a deterministic state machine (`Action → step() → Effects`), completely decoupled from I/O.
- **Formal Verification & Conformance**: A 1-to-1 Quint specification (`quint/rdma_transfer_engine.qnt`) checks safety invariants and replays ITF traces directly against the Rust core.
- **Resilient Multi-Rail Transport**: SIEVE endpoint caching with safe deferred reclamation, circuit-breaking rail failover, adaptive NIC quota balancing, and pluggable RDMA/control backends.

## Quick Start

```bash
# Run Rust tests + Quint ITF conformance tests
cargo test

# Verify the Quint specification directly
quint test quint/rdma_transfer_engine.qnt
quint run quint/rdma_transfer_engine.qnt --invariant=all_invariants
```
