//! Deterministic Simulation Testing (DST) suite for `magnum`.
//!
//! Runs multi-node single-threaded simulations across deterministic seeds,
//! verifying per-step safety invariants, byte-for-byte RDMA data integrity,
//! and post-heal quiescence / zero resource leaks.
//!
//! Set `MAGNUM_DST_SEEDS=<N>` to scale up fuzzing depth (default: 20 seeds).

use magnum::dst::{DstConfig, SimWorld};

#[test]
fn dst_multi_seed_chaos_and_quiescence() {
    let num_seeds: u64 = std::env::var("MAGNUM_DST_SEEDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);

    let mut total_completed = 0usize;
    let mut total_faults = 0usize;
    let mut total_notifs = 0usize;
    let mut total_mem_ops = 0usize;
    let mut total_staged_gpu_reads = 0usize;
    let mut total_adapter_batches = 0usize;
    let mut total_inflight_free_rejections = 0usize;

    for seed in 1..=num_seeds {
        let mut world = SimWorld::new(DstConfig::for_seed(seed)).unwrap();
        let summary = world
            .run()
            .unwrap_or_else(|e| panic!("DST failed on seed {seed}: {e}"));
        total_completed += summary.batches_completed;
        total_faults += summary.faults_injected;
        total_notifs += summary.notifications_verified;
        total_mem_ops += summary.dynamic_mem_ops;
        total_staged_gpu_reads += summary.staged_gpu_reads_verified;
        total_adapter_batches += summary.sharded_cq_adapter_batches;
        total_inflight_free_rejections += summary.inflight_free_rejections;
    }

    assert!(
        total_completed > 0,
        "expected DST to complete batches across {num_seeds} seeds"
    );
    assert!(
        total_faults > 0,
        "expected DST to exercise fault injection across {num_seeds} seeds"
    );
    assert!(
        total_notifs > 0,
        "expected DST to verify notifications across {num_seeds} seeds"
    );
    assert!(
        total_mem_ops > 0,
        "expected DST to exercise dynamic memory churn across {num_seeds} seeds"
    );
    assert!(
        total_staged_gpu_reads > 0,
        "expected DST to verify staged GPU Reads across {num_seeds} seeds"
    );
    assert!(
        total_adapter_batches > 0,
        "expected DST to exercise ShardedCqAdapter across {num_seeds} seeds"
    );
    assert!(
        total_inflight_free_rejections > 0,
        "expected DST to exercise adversarial in-flight buffer free rejection across {num_seeds} seeds"
    );
}

#[test]
fn dst_same_seed_is_100_percent_reproducible() {
    let mut w1 = SimWorld::new(DstConfig::for_seed(0xDEC0DE)).unwrap();
    let s1 = w1.run().unwrap();

    let mut w2 = SimWorld::new(DstConfig::for_seed(0xDEC0DE)).unwrap();
    let s2 = w2.run().unwrap();

    assert_eq!(s1.batches_submitted, s2.batches_submitted);
    assert_eq!(s1.batches_completed, s2.batches_completed);
    assert_eq!(s1.batches_failed_or_timed_out, s2.batches_failed_or_timed_out);
    assert_eq!(s1.notifications_verified, s2.notifications_verified);
    assert_eq!(s1.staged_gpu_reads_verified, s2.staged_gpu_reads_verified);
    assert_eq!(s1.sharded_cq_adapter_batches, s2.sharded_cq_adapter_batches);
    assert_eq!(s1.inflight_free_rejections, s2.inflight_free_rejections);
    assert_eq!(s1.wqes_delivered, s2.wqes_delivered);
    assert_eq!(s1.faults_injected, s2.faults_injected);
    assert_eq!(s1.handshakes_driven, s2.handshakes_driven);
    assert_eq!(s1.dynamic_mem_ops, s2.dynamic_mem_ops);
}
