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
    let mut total_spurious_wcs = 0usize;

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
        total_spurious_wcs += summary.spurious_wcs_injected;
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
    assert!(
        total_spurious_wcs > 0,
        "expected DST to inject spurious/duplicate WCs across {num_seeds} seeds"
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
    assert_eq!(s1.spurious_wcs_injected, s2.spurious_wcs_injected);
    assert_eq!(s1.wqes_delivered, s2.wqes_delivered);
    assert_eq!(s1.faults_injected, s2.faults_injected);
    assert_eq!(s1.handshakes_driven, s2.handshakes_driven);
    assert_eq!(s1.dynamic_mem_ops, s2.dynamic_mem_ops);
}

#[test]
fn dst_extreme_contention_no_starvation() {
    // Extreme SIEVE & QP contention: 1 endpoint slot, 1 WR per QP, 4 shards
    let mut cfg = DstConfig::for_seed(0x57A8_7E01);
    cfg.max_endpoints = 1;
    cfg.max_qp_wr = 1;
    cfg.num_shards = 4;
    cfg.fault_prob_pct = 10;
    cfg.steps = 300;

    let mut world = SimWorld::new(cfg).unwrap();
    let summary = world.run().unwrap();
    assert_eq!(
        summary.batches_completed + summary.batches_failed_or_timed_out,
        summary.batches_submitted,
        "every submitted batch must terminate (no starvation)"
    );
    assert!(
        summary.batches_completed > 0,
        "expected progress under extreme SIEVE/QP contention"
    );
}

#[test]
fn dst_reverse_itf_trace_validation() {
    use magnum::protocol::itf::ItfTrace;

    let mut cfg = DstConfig::for_seed(0x17F0_CAFE);
    cfg.steps = 120;
    let mut world = SimWorld::new(cfg).unwrap();
    world.enable_trace_recording();
    let _summary = world.run().unwrap();

    let traces = world.take_all_itf_traces();
    assert!(!traces.is_empty(), "expected recorded shard ITF traces");
    let mut non_trivial = 0usize;
    for (node, shard, trace) in traces {
        let json = trace.to_json_pretty().unwrap();
        let parsed = ItfTrace::from_json_str(&json).unwrap();
        assert_eq!(parsed.states.len(), trace.states.len());
        if parsed.states.len() > 1 {
            non_trivial += 1;
            // Verify monotonic clock and zero waiting endpoints at quiescence
            let mut prev_ts = 0u64;
            for st in &parsed.states {
                assert!(
                    st.get("action").is_some(),
                    "{node} shard {shard}: missing action in ITF trace"
                );
                let ts = st["now_ns"].as_u64().unwrap();
                assert!(ts >= prev_ts, "{node} shard {shard}: clock moved backward");
                prev_ts = ts;
            }
            let last = parsed.states.last().unwrap();
            assert_eq!(
                last["sieve_waiting"].as_u64().unwrap(),
                0,
                "{node} shard {shard}: non-zero sieve_waiting at quiescence"
            );
        }
    }
    assert!(
        non_trivial > 0,
        "expected at least one shard with > 1 recorded ITF transition"
    );
}

#[test]
fn dst_remote_buffer_revocation_mid_flight() {
    use magnum::backend::sim::SimRdmaFabric;
    use magnum::control::InMemoryControlFabric;
    use magnum::engine::QueuedHandshakeDriver;
    use magnum::topology::Topology;
    use magnum::{
        MemoryOptions, OpCode, RdmaParams, TransferEngine, TransferRequest, TransferStatus,
        VirtualClock,
    };
    use std::sync::Arc;

    let fabric = SimRdmaFabric::new();
    let cp_fabric = InMemoryControlFabric::new();
    let clock = Arc::new(VirtualClock::new(1_000));
    let topo = Topology::synthetic(2, 1, 100);

    let backend_a = fabric.attach_node("rev-a", &topo);
    let backend_b = fabric.attach_node("rev-b", &topo);
    backend_a.configure_faults(|f| f.defer_completions = true);

    let hs_a = QueuedHandshakeDriver::new();
    let hs_b = QueuedHandshakeDriver::new();

    let mut params = RdmaParams::default();
    params.workers.num_workers = 1;
    params.workers.max_retry_count = 2;

    let node_a = TransferEngine::builder(
        "rev-a",
        topo.clone(),
        backend_a.memory_space(),
        backend_a.clone(),
        cp_fabric.attach_node("sim://rev-a:9000"),
    )
    .params(params.clone())
    .clock(clock.clone())
    .handshake_driver(hs_a.clone())
    .build()
    .unwrap();

    let node_b = TransferEngine::builder(
        "rev-b",
        topo,
        backend_b.memory_space(),
        backend_b.clone(),
        cp_fabric.attach_node("sim://rev-b:9000"),
    )
    .params(params)
    .clock(clock.clone())
    .handshake_driver(hs_b)
    .build()
    .unwrap();

    let src = node_a
        .allocate_local_memory(4096, MemoryOptions::default())
        .unwrap();
    let dst = node_b
        .allocate_local_memory(4096, MemoryOptions::default())
        .unwrap();
    node_a.write_local_buffer(src, 0, &[0xAB; 4096]).unwrap();

    let seg_b = node_a.open_segment("rev-b").unwrap();
    let batch = node_a.allocate_batch(1).unwrap();
    node_a
        .submit_transfer(
            batch,
            vec![TransferRequest {
                opcode: OpCode::Write,
                source_addr: src,
                target_id: seg_b,
                target_addr: dst,
                length: 4096,
            }],
        )
        .unwrap();

    // Drive handshake & post WQE so it is genuinely in-flight on the wire
    node_a.poll_once().unwrap();
    hs_a.drain_all();
    node_a.poll_once().unwrap();
    assert_eq!(backend_a.pending_wr_count(), 1);

    // Remote peer revokes its target buffer while the initiator's WQE is in-flight!
    node_b.free_local_memory(dst).unwrap();

    // Deliver the in-flight WQE (and any retries): must fail cleanly with TransportErr
    for _ in 0..10 {
        clock.advance(5_000);
        hs_a.drain_all();
        while backend_a.pending_wr_count() > 0 {
            backend_a.deliver_deferred_wr(0, None).unwrap();
        }
        node_a.poll_once().unwrap();
    }

    assert_eq!(
        node_a.get_overall_status(batch).unwrap().status,
        TransferStatus::Failed
    );
    node_a.free_batch(batch).unwrap();
    node_a.check_invariants().unwrap();
    assert!(node_a.active_resource_counts().is_quiescent());
    node_a.free_local_memory(src).unwrap();
    assert_eq!(backend_a.live_mr_count(), 0);
    assert_eq!(backend_b.live_mr_count(), 0);
}

#[test]
fn dst_asymmetric_control_partition_and_node_restart_recovery() {
    use magnum::backend::sim::SimRdmaFabric;
    use magnum::control::InMemoryControlFabric;
    use magnum::engine::QueuedHandshakeDriver;
    use magnum::topology::Topology;
    use magnum::{
        MemoryOptions, OpCode, RdmaParams, TransferEngine, TransferRequest, TransferStatus,
        VirtualClock,
    };
    use std::sync::Arc;

    let fabric = SimRdmaFabric::new();
    let cp_fabric = InMemoryControlFabric::new();
    let clock = Arc::new(VirtualClock::new(1_000));
    let topo = Topology::synthetic(2, 1, 100);

    let mut params = RdmaParams::default();
    params.workers.num_workers = 1;
    params.workers.rail_error_threshold = 2;
    params.workers.rail_cooldown_ns = 10_000;

    let backend_a = fabric.attach_node("part-a", &topo);
    let backend_b = fabric.attach_node("part-b", &topo);
    let hs_a = QueuedHandshakeDriver::new();
    let hs_b = QueuedHandshakeDriver::new();

    let node_a = TransferEngine::builder(
        "part-a",
        topo.clone(),
        backend_a.memory_space(),
        backend_a.clone(),
        cp_fabric.attach_node("sim://part-a:9000"),
    )
    .params(params.clone())
    .clock(clock.clone())
    .handshake_driver(hs_a.clone())
    .build()
    .unwrap();

    let node_b = TransferEngine::builder(
        "part-b",
        topo.clone(),
        backend_b.memory_space(),
        backend_b.clone(),
        cp_fabric.attach_node("sim://part-b:9000"),
    )
    .params(params.clone())
    .clock(clock.clone())
    .handshake_driver(hs_b.clone())
    .build()
    .unwrap();

    let buf_a = node_a
        .allocate_local_memory(4096, MemoryOptions::default())
        .unwrap();
    let buf_b = node_b
        .allocate_local_memory(4096, MemoryOptions::default())
        .unwrap();
    let seg_b_on_a = node_a.open_segment("part-b").unwrap();
    let seg_a_on_b = node_b.open_segment("part-a").unwrap();

    // 1. Asymmetric partition: part-a -> part-b blocked, part-b -> part-a open
    cp_fabric.partition_one_way("sim://part-a:9000", "sim://part-b:9000");

    // B -> A succeeds despite A -> B being partitioned
    node_b.write_local_buffer(buf_b, 0, &[0x33; 4096]).unwrap();
    let b_to_a = node_b.allocate_batch(1).unwrap();
    node_b
        .submit_transfer(
            b_to_a,
            vec![TransferRequest {
                opcode: OpCode::Write,
                source_addr: buf_b,
                target_id: seg_a_on_b,
                target_addr: buf_a,
                length: 4096,
            }],
        )
        .unwrap();
    for _ in 0..5 {
        node_b.poll_once().unwrap();
        hs_b.drain_all();
    }
    assert_eq!(
        node_b.get_overall_status(b_to_a).unwrap().status,
        TransferStatus::Completed
    );
    assert_eq!(node_a.read_local_buffer(buf_a, 0, 4096).unwrap(), vec![0x33; 4096]);
    node_b.free_batch(b_to_a).unwrap();

    // A -> B handshake fails cleanly while partitioned without leaking endpoints
    let a_to_b = node_a.allocate_batch(1).unwrap();
    node_a
        .submit_transfer(
            a_to_b,
            vec![TransferRequest {
                opcode: OpCode::Write,
                source_addr: buf_a,
                target_id: seg_b_on_a,
                target_addr: buf_b,
                length: 4096,
            }],
        )
        .unwrap();
    node_a.poll_once().unwrap();
    hs_a.drain_all();
    node_a.poll_once().unwrap();
    node_a.check_invariants().unwrap();

    // 2. Heal partition AND simulate full crash-and-restart of `part-b` with fresh state
    cp_fabric.heal_partitions();
    drop(node_b);
    let backend_b2 = fabric.attach_node("part-b", &topo);
    let hs_b2 = QueuedHandshakeDriver::new();
    let node_b2 = TransferEngine::builder(
        "part-b",
        topo,
        backend_b2.memory_space(),
        backend_b2.clone(),
        cp_fabric.attach_node("sim://part-b:9000"),
    )
    .params(params.clone())
    .clock(clock.clone())
    .handshake_driver(hs_b2)
    .build()
    .unwrap();
    let buf_b2 = node_b2
        .allocate_local_memory(4096, MemoryOptions::default())
        .unwrap();

    // Refresh `part-b` on `part-a`: old `a_to_b` targeted pre-crash `buf_b` whose rkey
    // no longer exists, so `PostRdmaWr` immediately reports `CompleteSliceErr` and
    // terminates as `Failed` once retries are exhausted (without orphaning in `Inflight`).
    node_a.open_segment("part-b").unwrap();
    clock.advance(50_000);
    for _ in 0..25 {
        let _ = node_a.poll_once();
        hs_a.drain_all();
        clock.advance(params.workers.slice_timeout_ns);
    }
    assert_eq!(
        node_a.get_overall_status(a_to_b).unwrap().status,
        TransferStatus::Timeout
    );
    node_a.free_batch(a_to_b).unwrap();

    // Fresh transfer to restarted `part-b` succeeds cleanly
    node_a.write_local_buffer(buf_a, 0, &[0x77; 4096]).unwrap();
    let b_post = node_a.allocate_batch(1).unwrap();
    node_a
        .submit_transfer(
            b_post,
            vec![TransferRequest {
                opcode: OpCode::Write,
                source_addr: buf_a,
                target_id: seg_b_on_a,
                target_addr: buf_b2,
                length: 4096,
            }],
        )
        .unwrap();
    for _ in 0..8 {
        clock.advance(5_000);
        node_a.poll_once().unwrap();
        hs_a.drain_all();
    }
    assert_eq!(
        node_a.get_overall_status(b_post).unwrap().status,
        TransferStatus::Completed
    );
    assert_eq!(
        node_b2.read_local_buffer(buf_b2, 0, 4096).unwrap(),
        vec![0x77; 4096]
    );
    node_a.free_batch(b_post).unwrap();
    node_a.check_invariants().unwrap();
    assert!(node_a.active_resource_counts().is_quiescent());
    assert_eq!(
        backend_a.live_initiator_endpoint_count(),
        node_a.active_endpoint_count()
    );
}

#[test]
fn dst_stale_duplicate_wc_never_double_unpins_active_buffer() {
    use magnum::backend::sim::SimRdmaFabric;
    use magnum::backend::{RdmaWorkCompletion, WcStatus};
    use magnum::control::InMemoryControlFabric;
    use magnum::engine::QueuedHandshakeDriver;
    use magnum::topology::Topology;
    use magnum::{
        MagnumError, MemoryOptions, OpCode, RdmaParams, SliceId, TransferEngine, TransferRequest,
        TransferStatus, VirtualClock,
    };
    use std::sync::Arc;

    let fabric = SimRdmaFabric::new();
    let cp_fabric = InMemoryControlFabric::new();
    let clock = Arc::new(VirtualClock::new(1_000));
    let topo = Topology::synthetic(2, 1, 100);

    let backend_a = fabric.attach_node("dup-a", &topo);
    let backend_b = fabric.attach_node("dup-b", &topo);
    backend_a.configure_faults(|f| f.defer_completions = true);

    let hs_a = QueuedHandshakeDriver::new();
    let hs_b = QueuedHandshakeDriver::new();

    let mut params = RdmaParams::default();
    params.workers.num_workers = 1;
    params.workers.block_size = 4096;

    let node_a = TransferEngine::builder(
        "dup-a",
        topo.clone(),
        backend_a.memory_space(),
        backend_a.clone(),
        cp_fabric.attach_node("sim://dup-a:9000"),
    )
    .params(params.clone())
    .clock(clock.clone())
    .handshake_driver(hs_a.clone())
    .build()
    .unwrap();

    let node_b = TransferEngine::builder(
        "dup-b",
        topo,
        backend_b.memory_space(),
        backend_b.clone(),
        cp_fabric.attach_node("sim://dup-b:9000"),
    )
    .params(params)
    .clock(clock)
    .handshake_driver(hs_b)
    .build()
    .unwrap();

    let src = node_a
        .allocate_local_memory(8192, MemoryOptions::default())
        .unwrap();
    let dst = node_b
        .allocate_local_memory(8192, MemoryOptions::default())
        .unwrap();
    node_a.write_local_buffer(src, 0, &[0x55; 8192]).unwrap();

    let seg_b = node_a.open_segment("dup-b").unwrap();
    let batch = node_a.allocate_batch(1).unwrap();
    // 2 slices on the same `src` buffer (`active_pins == 2`)
    node_a
        .submit_transfer(
            batch,
            vec![TransferRequest {
                opcode: OpCode::Write,
                source_addr: src,
                target_id: seg_b,
                target_addr: dst,
                length: 8192,
            }],
        )
        .unwrap();

    // Drive handshakes across both NICs & post both slices
    for _ in 0..3 {
        node_a.poll_once().unwrap();
        hs_a.drain_all();
    }
    node_a.poll_once().unwrap();
    assert_eq!(backend_a.pending_wr_count(), 2);

    // Complete slice 1 (leaves slice 2 still Inflight -> `active_pins` must be 1)
    backend_a.deliver_deferred_wr(0, None).unwrap();
    node_a.poll_once().unwrap();

    // Replay 3 stale duplicate `WcStatus::Success` completions for slice 1 (shard 0, local_id 1)
    for _ in 0..3 {
        backend_a.inject_spurious_wc(
            0,
            RdmaWorkCompletion {
                slice_id: SliceId(1),
                status: WcStatus::Success,
            },
        );
    }
    node_a.poll_once().unwrap();

    // `src` MUST still be pinned because slice 2 is still Inflight!
    let free_res = node_a.free_local_memory(src);
    assert!(
        matches!(free_res, Err(MagnumError::Busy(_))),
        "stale duplicate WC double-unpinned active buffer! got {free_res:?}"
    );

    // Complete slice 2 -> batch finishes -> `src` can now be freed cleanly
    backend_a.deliver_deferred_wr(0, None).unwrap();
    node_a.poll_once().unwrap();
    assert_eq!(
        node_a.get_overall_status(batch).unwrap().status,
        TransferStatus::Completed
    );
    node_a.free_batch(batch).unwrap();
    node_a.free_local_memory(src).unwrap();
    assert_eq!(backend_a.live_mr_count(), 0);
}
