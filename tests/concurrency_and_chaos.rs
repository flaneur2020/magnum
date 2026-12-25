//! Multi-threaded concurrency stress, ShardedCqAdapter contention, and real-gRPC
//! chaos + peer buffer-rotation recovery harnesses.

use std::sync::{Arc, Barrier};
use std::time::Duration;

use magnum::backend::sim::SimRdmaFabric;
use magnum::control::{GrpcControlPlane, InMemoryControlFabric};
use magnum::topology::Topology;
use magnum::{
    GdrMode, MagnumError, MemoryOptions, OpCode, RdmaParams, TransferEngine, TransferRequest,
    TransferStatus,
};

#[test]
fn sharded_worker_guard_exclusive_lease_under_thread_contention() {
    let fabric = SimRdmaFabric::new();
    let cp_fabric = InMemoryControlFabric::new();
    let topo = Topology::synthetic(2, 1, 100);
    let backend = fabric.attach_node("lease-node", &topo);
    let control = cp_fabric.attach_node("sim://lease-node:9000");

    let mut params = RdmaParams::default();
    params.workers.num_workers = 2;

    let engine = TransferEngine::builder(
        "lease-node",
        topo,
        backend.memory_space(),
        backend,
        control,
    )
    .params(params)
    .build()
    .unwrap();

    for _ in 0..15 {
        let barrier = Arc::new(Barrier::new(8));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let eng = Arc::clone(&engine);
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                eng.start_workers()
            }));
        }

        let mut winners = Vec::new();
        let mut busy_count = 0usize;
        for h in handles {
            match h.join().unwrap() {
                Ok(guard) => winners.push(guard),
                Err(MagnumError::Busy(_)) => busy_count += 1,
                Err(other) => panic!("unexpected start_workers error: {other:?}"),
            }
        }
        assert_eq!(winners.len(), 1, "exactly one thread must acquire worker lease");
        assert_eq!(busy_count, 7);
        // Dropping the winner's guard must cleanly release the lease for the next round
        drop(winners);
    }
}

#[test]
fn concurrent_multi_thread_transfers_memory_churn_and_sharded_cq_adapter() {
    let fabric = SimRdmaFabric::new();
    let cp_fabric = InMemoryControlFabric::new();
    let topo_a = Topology::synthetic_gpu(2, 1, 2, 100);
    let topo_b = Topology::synthetic_gpu(2, 1, 2, 100);

    let backend_a = fabric.attach_node("conc-a", &topo_a);
    let backend_b = fabric.attach_node("conc-b", &topo_b);
    // Force `ShardedCqAdapter` on node A under real 4-shard multi-threaded contention,
    // and force host-staged GPU fallback on node A so D2H/H2D runs concurrently with churn!
    backend_a.set_sharded_cq(false);
    backend_a.set_gdr_capabilities(false, false);

    let mem_a = backend_a.memory_space();
    let mem_b = backend_b.memory_space();
    let cp_a = cp_fabric.attach_node("sim://conc-a:9000");
    let cp_b = cp_fabric.attach_node("sim://conc-b:9000");

    let mut params = RdmaParams::default();
    params.workers.num_workers = 4;
    params.workers.block_size = 2048;
    params.gdr_mode = GdrMode::Auto;

    let node_a = TransferEngine::builder("conc-a", topo_a, mem_a.clone(), backend_a.clone(), cp_a)
        .params(params.clone())
        .build()
        .unwrap();
    let node_b = TransferEngine::builder("conc-b", topo_b, mem_b.clone(), backend_b.clone(), cp_b)
        .params(params)
        .build()
        .unwrap();

    // Allocate disjoint slots for 4 concurrent client threads
    let mut a_slots = Vec::new();
    let mut b_slots = Vec::new();
    for i in 0..4 {
        let loc_a = if i % 2 == 0 { "cuda:0" } else { "cpu:0" };
        a_slots.push(
            node_a
                .allocate_local_memory(
                    4096,
                    MemoryOptions {
                        location: loc_a.into(),
                        ..Default::default()
                    },
                )
                .unwrap(),
        );
        b_slots.push(
            node_b
                .allocate_local_memory(4096, MemoryOptions::default())
                .unwrap(),
        );
    }

    let seg_b = node_a.open_segment("conc-b").unwrap();
    let workers_a = node_a.start_workers().unwrap();
    let barrier = Arc::new(Barrier::new(6));

    // 4 client threads concurrently submitting Write + Read batches across 4 shards
    let mut client_handles = Vec::new();
    for tid in 0..4usize {
        let eng_a = Arc::clone(&node_a);
        let eng_b = Arc::clone(&node_b);
        let b = Arc::clone(&barrier);
        let src = a_slots[tid];
        let dst = b_slots[tid];
        client_handles.push(std::thread::spawn(move || {
            b.wait();
            for iter in 0..10u8 {
                let payload = vec![((tid as u8) << 4) ^ iter ^ 0xA5; 4096];
                eng_a.write_local_buffer(src, 0, &payload).unwrap();

                let wb = eng_a.allocate_batch(1).unwrap();
                eng_a
                    .submit_transfer(
                        wb,
                        vec![TransferRequest {
                            opcode: OpCode::Write,
                            source_addr: src,
                            target_id: seg_b,
                            target_addr: dst,
                            length: 4096,
                        }],
                    )
                    .unwrap();
                let st = eng_a.wait_batch(wb, Duration::from_secs(5)).unwrap();
                assert_eq!(st.status, TransferStatus::Completed);
                assert_eq!(eng_b.read_local_buffer(dst, 0, 4096).unwrap(), payload);
                eng_a.free_batch(wb).unwrap();

                // Now Read back different bytes into `src` (exercises staged GPU Read on even tids!)
                let reply = vec![((tid as u8) << 4) ^ iter ^ 0x5A; 4096];
                eng_b.write_local_buffer(dst, 0, &reply).unwrap();
                let rb = eng_a.allocate_batch(1).unwrap();
                eng_a
                    .submit_transfer(
                        rb,
                        vec![TransferRequest {
                            opcode: OpCode::Read,
                            source_addr: src,
                            target_id: seg_b,
                            target_addr: dst,
                            length: 4096,
                        }],
                    )
                    .unwrap();
                let st = eng_a.wait_batch(rb, Duration::from_secs(5)).unwrap();
                assert_eq!(st.status, TransferStatus::Completed);
                assert_eq!(eng_a.read_local_buffer(src, 0, 4096).unwrap(), reply);
                eng_a.free_batch(rb).unwrap();
            }
        }));
    }

    // 2 background churn threads concurrently allocating & freeing host/GPU buffers on node A
    let mut churn_handles = Vec::new();
    for cid in 0..2usize {
        let eng_a = Arc::clone(&node_a);
        let b = Arc::clone(&barrier);
        churn_handles.push(std::thread::spawn(move || {
            b.wait();
            let loc = if cid == 0 { "cpu:0" } else { "cuda:1" };
            for _ in 0..25 {
                let addr = eng_a
                    .allocate_local_memory(
                        2048,
                        MemoryOptions {
                            location: loc.into(),
                            ..Default::default()
                        },
                    )
                    .unwrap();
                eng_a.free_local_memory(addr).unwrap();
            }
        }));
    }

    for h in client_handles {
        h.join().unwrap();
    }
    for h in churn_handles {
        h.join().unwrap();
    }

    assert_eq!(workers_a.error_count(), 0);
    workers_a.stop();

    node_a.check_invariants().unwrap();
    assert!(node_a.active_resource_counts().is_quiescent());

    for addr in a_slots {
        node_a.free_local_memory(addr).unwrap();
    }
    for addr in b_slots {
        node_b.free_local_memory(addr).unwrap();
    }
    assert_eq!(backend_a.live_mr_count(), 0);
    assert_eq!(mem_a.live_buffer_count(), 0);
    assert_eq!(backend_b.live_mr_count(), 0);
    assert_eq!(mem_b.live_buffer_count(), 0);
}

#[test]
fn real_grpc_threaded_chaos_and_peer_buffer_rotation() {
    let fabric = SimRdmaFabric::new();
    let cp_a = GrpcControlPlane::start("127.0.0.1:0").unwrap();
    let cp_b = GrpcControlPlane::start("127.0.0.1:0").unwrap();
    cp_a.register_peer_addr("grpc-chaos-b", cp_b.local_addr());
    cp_b.register_peer_addr("grpc-chaos-a", cp_a.local_addr());

    let topo_a = Topology::synthetic(2, 1, 100);
    let topo_b = Topology::synthetic(2, 1, 100);
    let backend_a = fabric.attach_node("grpc-chaos-a", &topo_a);
    let backend_b = fabric.attach_node("grpc-chaos-b", &topo_b);

    let mut params = RdmaParams::default();
    params.workers.num_workers = 2;
    params.workers.block_size = 4096;
    params.workers.max_retry_count = 6;
    params.workers.rail_error_threshold = 2;
    params.workers.rail_cooldown_ns = 1_000_000;

    let node_a = TransferEngine::builder(
        "grpc-chaos-a",
        topo_a,
        backend_a.memory_space(),
        backend_a.clone(),
        cp_a,
    )
    .params(params.clone())
    .build()
    .unwrap();
    let node_b = TransferEngine::builder(
        "grpc-chaos-b",
        topo_b,
        backend_b.memory_space(),
        backend_b.clone(),
        cp_b,
    )
    .params(params)
    .build()
    .unwrap();

    let src = node_a
        .allocate_local_memory(8192, MemoryOptions::default())
        .unwrap();
    let dst_v1 = node_b
        .allocate_local_memory(8192, MemoryOptions::default())
        .unwrap();

    let seg_b = node_a.open_segment("grpc-chaos-b").unwrap();
    let workers_a = node_a.start_workers().unwrap();

    // Inject transient WQE errors on node A over real gRPC + background workers
    backend_a.configure_faults(|f| f.fail_next_wqes = 2);
    let payload_v1 = vec![0x11u8; 8192];
    node_a.write_local_buffer(src, 0, &payload_v1).unwrap();

    let b1 = node_a.allocate_batch(1).unwrap();
    node_a
        .submit_transfer(
            b1,
            vec![TransferRequest {
                opcode: OpCode::Write,
                source_addr: src,
                target_id: seg_b,
                target_addr: dst_v1,
                length: 8192,
            }],
        )
        .unwrap();
    let st1 = node_a.wait_batch(b1, Duration::from_secs(5)).unwrap();
    assert_eq!(st1.status, TransferStatus::Completed);
    assert_eq!(node_b.read_local_buffer(dst_v1, 0, 8192).unwrap(), payload_v1);
    node_a.free_batch(b1).unwrap();

    // Rotate remote peer buffer (simulating peer reallocation & segment refresh over gRPC)
    node_b.free_local_memory(dst_v1).unwrap();
    let dst_v2 = node_b
        .allocate_local_memory(8192, MemoryOptions::default())
        .unwrap();

    // Refresh remote segment descriptor via gRPC `open_segment`
    let seg_b_refreshed = node_a.open_segment("grpc-chaos-b").unwrap();
    assert_eq!(seg_b_refreshed, seg_b);

    let payload_v2 = vec![0x99u8; 8192];
    node_a.write_local_buffer(src, 0, &payload_v2).unwrap();
    let b2 = node_a.allocate_batch(1).unwrap();
    node_a
        .submit_transfer(
            b2,
            vec![TransferRequest {
                opcode: OpCode::Write,
                source_addr: src,
                target_id: seg_b,
                target_addr: dst_v2,
                length: 8192,
            }],
        )
        .unwrap();
    let st2 = node_a.wait_batch(b2, Duration::from_secs(5)).unwrap();
    assert_eq!(st2.status, TransferStatus::Completed);
    assert_eq!(node_b.read_local_buffer(dst_v2, 0, 8192).unwrap(), payload_v2);
    node_a.free_batch(b2).unwrap();

    workers_a.stop();
    node_a.check_invariants().unwrap();
    assert!(node_a.active_resource_counts().is_quiescent());
}

/// Static architecture harness: forbid fire-and-forget `std::thread::spawn` in
/// production `src/` code so every spawned OS thread is owned by a `JoinHandle`
/// (allowing only the documented Tokio runtime drop-offload in `src/control/grpc.rs`).
#[test]
fn no_fire_and_forget_thread_spawns_in_production_src() {
    fn visit_rs_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                visit_rs_files(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }

    let src_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    visit_rs_files(&src_root, &mut files);
    assert!(!files.is_empty());

    for path in files {
        let rel = path.strip_prefix(&src_root).unwrap().to_string_lossy();
        if rel == "control/grpc.rs" {
            // Documented Tokio Runtime::shutdown_timeout offload when Drop runs inside Tokio
            continue;
        }
        let content = std::fs::read_to_string(&path).unwrap();
        let has_code_spawn = content
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .any(|l| l.contains("std::thread::spawn"));
        assert!(
            !has_code_spawn,
            "disallowed fire-and-forget `std::thread::spawn` found in src/{rel}; use a bounded thread pool or tracked JoinHandle"
        );
    }
}

#[test]
fn threaded_handshake_driver_bounds_concurrency_and_joins_on_drop() {
    use magnum::engine::{HandshakeDriver, ThreadedHandshakeDriver};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let driver = ThreadedHandshakeDriver::with_capacity(2, 32);
    let active = Arc::new(AtomicUsize::new(0));
    let max_seen = Arc::new(AtomicUsize::new(0));
    let completed = Arc::new(AtomicUsize::new(0));

    for _ in 0..24 {
        let a = Arc::clone(&active);
        let m = Arc::clone(&max_seen);
        let c = Arc::clone(&completed);
        driver
            .drive(Box::new(move || {
                let cur = a.fetch_add(1, Ordering::SeqCst) + 1;
                m.fetch_max(cur, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(2));
                a.fetch_sub(1, Ordering::SeqCst);
                c.fetch_add(1, Ordering::SeqCst);
            }))
            .unwrap();
    }

    // Dropping the driver closes the bounded sync_channel and joins every worker thread
    drop(driver);

    assert_eq!(completed.load(Ordering::SeqCst), 24);
    assert!(
        max_seen.load(Ordering::SeqCst) <= 2,
        "handshake pool exceeded configured 2-thread concurrency bound: {}",
        max_seen.load(Ordering::SeqCst)
    );

    // Non-blocking backpressure: a saturated 1-thread, 1-slot pool returns `Busy` immediately
    let tight = ThreadedHandshakeDriver::try_with_capacity(1, 1).unwrap();
    let gate = Arc::new(Barrier::new(2));
    let g1 = Arc::clone(&gate);
    tight
        .drive(Box::new(move || {
            g1.wait();
        }))
        .unwrap();
    // Wait briefly until the worker pulls task 1 off the channel, then fill the 1-slot buffer
    let mut got_busy = false;
    for _ in 0..8 {
        if matches!(tight.drive(Box::new(|| {})), Err(MagnumError::Busy(_))) {
            got_busy = true;
            break;
        }
    }
    gate.wait();
    drop(tight);
    assert!(
        got_busy,
        "expected non-blocking Busy when handshake sync_channel is saturated"
    );
}

#[test]
fn inbound_notification_sync_channel_enforces_backpressure_bound() {
    use magnum::control::ControlPlane;
    use magnum::Notification;

    let fabric = SimRdmaFabric::new();
    let cp_fabric = InMemoryControlFabric::new();
    let topo = Topology::synthetic(1, 1, 100);
    let backend = fabric.attach_node("notif-cap-node", &topo);
    let control = cp_fabric.attach_node("sim://notif-cap-node:9000");

    let engine = TransferEngine::builder(
        "notif-cap-node",
        topo,
        backend.memory_space(),
        backend,
        control.clone(),
    )
    .build()
    .unwrap();

    // Fill the bounded inbound notification sync_channel to capacity (1024)
    for i in 0..1024 {
        control
            .send_notify(
                "sim://notif-cap-node:9000",
                Notification {
                    name: format!("n-{i}"),
                    msg: "ok".into(),
                },
            )
            .unwrap();
    }

    // 1025th unread notification MUST return Busy (never OOM / grow unboundedly)
    let overflow = control.send_notify(
        "sim://notif-cap-node:9000",
        Notification {
            name: "overflow".into(),
            msg: "full".into(),
        },
    );
    assert!(
        matches!(overflow, Err(MagnumError::Busy(_))),
        "expected Busy when inbound notification channel is full, got {overflow:?}"
    );

    // Draining frees capacity so new notifications succeed immediately
    let drained = engine.receive_notifications().unwrap();
    assert_eq!(drained.len(), 1024);
    control
        .send_notify(
            "sim://notif-cap-node:9000",
            Notification {
                name: "after-drain".into(),
                msg: "ok".into(),
            },
        )
        .unwrap();
    assert_eq!(engine.receive_notifications().unwrap().len(), 1);
}

#[test]
fn multi_shard_passive_qps_coexist_and_engine_drop_clears_handlers() {
    use magnum::control::ControlPlane;
    use magnum::Notification;

    let fabric = SimRdmaFabric::new();
    let cp_fabric = InMemoryControlFabric::new();
    let topo = Topology::synthetic(1, 1, 100); // 1 NIC so both shards share (mlx5_0 -> mlx5_0)

    let backend_a = fabric.attach_node("pqp-a", &topo);
    let backend_b = fabric.attach_node("pqp-b", &topo);
    let cp_a = cp_fabric.attach_node("sim://pqp-a:9000");
    let cp_b = cp_fabric.attach_node("sim://pqp-b:9000");

    let mut params = RdmaParams::default();
    params.workers.num_workers = 2;

    let node_a = TransferEngine::builder(
        "pqp-a",
        topo.clone(),
        backend_a.memory_space(),
        backend_a,
        cp_a.clone(),
    )
    .params(params.clone())
    .build()
    .unwrap();
    let node_b = TransferEngine::builder(
        "pqp-b",
        topo,
        backend_b.memory_space(),
        backend_b.clone(),
        cp_b.clone(),
    )
    .params(params)
    .build()
    .unwrap();

    let src = node_a
        .allocate_local_memory(4096, MemoryOptions::default())
        .unwrap();
    let dst = node_b
        .allocate_local_memory(4096, MemoryOptions::default())
        .unwrap();
    let seg_b = node_a.open_segment("pqp-b").unwrap();

    // Submit one batch on shard 0 and one on shard 1 over the exact same (mlx5_0 -> mlx5_0) path
    let b0 = node_a.allocate_batch_on_shard(0, 1).unwrap();
    let b1 = node_a.allocate_batch_on_shard(1, 1).unwrap();
    for b in [b0, b1] {
        node_a
            .submit_transfer(
                b,
                vec![TransferRequest {
                    opcode: OpCode::Write,
                    source_addr: src,
                    target_id: seg_b,
                    target_addr: dst,
                    length: 4096,
                }],
            )
            .unwrap();
    }
    assert_eq!(
        node_a.wait_batch(b0, Duration::from_secs(5)).unwrap().status,
        TransferStatus::Completed
    );
    assert_eq!(
        node_a.wait_batch(b1, Duration::from_secs(5)).unwrap().status,
        TransferStatus::Completed
    );

    // Both shard 0's and shard 1's passive QPs must remain alive on node B (zero clobbering!)
    assert_eq!(backend_b.live_endpoint_count(), 2);

    // Dropping `node_b` must clear its registered handlers from `cp_b`
    drop(node_b);
    let after_drop = cp_a.send_notify(
        cp_b.local_addr(),
        Notification {
            name: "post-drop".into(),
            msg: "gone".into(),
        },
    );
    assert!(
        after_drop.is_err(),
        "expected error after TransferEngine Drop cleared ControlPlane handlers"
    );
}
