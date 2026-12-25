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
