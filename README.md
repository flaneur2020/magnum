# tann

An RDMA transfer engine in Rust inspired by [Mooncake TENT](https://github.com/kvcache-ai/Mooncake), built around a pure Sans-I/O protocol core for direct [Quint](https://quint-lang.org) formal verification.

![tann architecture](assets/architecture.svg)

## Highlights

- **TENT-inspired design**: Batch/slice scheduling, SIEVE endpoint caching with deferred reclamation, rail circuit-breaking, and adaptive NIC quota balancing.
- **Quint-ready by construction**: Deterministic protocol state machine with a 1-to-1 Quint spec (`quint/rdma_transfer_engine.qnt`) and automated ITF trace conformance tests.
- **Pluggable I/O**: Fault-injectable in-memory RDMA simulator, optional dynamic `libibverbs` loader (`--features ibverbs`), and in-memory or TCP control planes.

## Quick Start

```bash
# Run Rust tests + Quint ITF conformance tests
cargo test

# Verify the Quint specification directly
quint test quint/rdma_transfer_engine.qnt
quint run quint/rdma_transfer_engine.qnt --invariant=all_invariants
```
