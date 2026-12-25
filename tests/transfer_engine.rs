use std::sync::Arc;
use std::time::Duration;

use magnum::backend::sim::{SimRdmaBackend, SimRdmaFabric};
use magnum::control::{ControlPlane, GrpcControlPlane, InMemoryControlPlane};
use magnum::topology::Topology;
use magnum::{
    MemoryOptions, NicId, Notification, OpCode, RdmaParams, TransferEngine, TransferRequest,
    TransferStatus, VirtualClock,
};

fn make_two_node_cluster(
    params: RdmaParams,
    clock: Arc<VirtualClock>,
) -> (
    Arc<TransferEngine>,
    Arc<TransferEngine>,
    Arc<SimRdmaBackend>,
    Arc<SimRdmaBackend>,
) {
    let fabric = SimRdmaFabric::new();
    let control = InMemoryControlPlane::new();

    let topo_a = Topology::synthetic(2, 2, 100);
    let topo_b = Topology::synthetic(2, 2, 100);

    let backend_a = fabric.attach_node("node-a", &topo_a);
    let backend_b = fabric.attach_node("node-b", &topo_b);

    let engine_a = TransferEngine::new(
        "node-a",
        "machine-a",
        "sim://node-a:9000",
        topo_a,
        params.clone(),
        backend_a.memory_space(),
        backend_a.clone(),
        control.clone(),
        clock.clone(),
    )
    .unwrap();

    let engine_b = TransferEngine::new(
        "node-b",
        "machine-b",
        "sim://node-b:9000",
        topo_b,
        params,
        backend_b.memory_space(),
        backend_b.clone(),
        control,
        clock,
    )
    .unwrap();

    (engine_a, engine_b, backend_a, backend_b)
}

#[test]
fn multi_node_write_read_and_notification() {
    let clock = Arc::new(VirtualClock::new(100));
    let mut params = RdmaParams::default();
    params.workers.block_size = 16 * 1024;
    let (node_a, node_b, _, _) = make_two_node_cluster(params, clock);
    node_a.enable_trace_recording();

    let size = 64 * 1024;
    let src_addr = node_a
        .allocate_local_memory(size, MemoryOptions::default())
        .unwrap();
    let readback_addr = node_a
        .allocate_local_memory(size, MemoryOptions::default())
        .unwrap();
    let dst_addr = node_b
        .allocate_local_memory(size, MemoryOptions::default())
        .unwrap();

    let payload: Vec<u8> = (0..size).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
    node_a.write_local_buffer(src_addr, 0, &payload).unwrap();

    let seg_b = node_a.open_segment("node-b").unwrap();

    let write_batch = node_a.allocate_batch(4).unwrap();
    let notif = Notification {
        name: "kv-cache-ready".into(),
        msg: "layer-0-block-42".into(),
    };
    node_a
        .submit_transfer_with_notify(
            write_batch,
            vec![TransferRequest {
                opcode: OpCode::Write,
                source_addr: src_addr,
                target_id: seg_b,
                target_addr: dst_addr,
                length: size as u64,
            }],
            seg_b,
            notif.clone(),
        )
        .unwrap();

    let st = node_a
        .wait_batch(write_batch, Duration::from_secs(2))
        .unwrap();
    assert_eq!(st.status, TransferStatus::Completed);
    assert_eq!(st.transferred_bytes, size as u64);
    assert_eq!(node_b.read_local_buffer(dst_addr, 0, size).unwrap(), payload);

    let received = node_b.receive_notifications().unwrap();
    assert_eq!(received, vec![notif]);
    node_a.free_batch(write_batch).unwrap();

    let read_batch = node_a.allocate_batch(4).unwrap();
    node_a
        .submit_transfer(
            read_batch,
            vec![TransferRequest {
                opcode: OpCode::Read,
                source_addr: readback_addr,
                target_id: seg_b,
                target_addr: dst_addr,
                length: size as u64,
            }],
        )
        .unwrap();
    let st = node_a
        .wait_batch(read_batch, Duration::from_secs(2))
        .unwrap();
    assert_eq!(st.status, TransferStatus::Completed);
    assert_eq!(
        node_a.read_local_buffer(readback_addr, 0, size).unwrap(),
        payload
    );
    node_a.free_batch(read_batch).unwrap();

    node_a.check_invariants().unwrap();
    node_b.check_invariants().unwrap();

    let itf = node_a.take_itf_trace().expect("ITF trace should be recorded");
    assert!(itf.states.len() > 5);
    assert!(itf.to_json_pretty().unwrap().contains("SubmitTransfer"));
}

#[test]
fn transient_wqe_error_retries_and_succeeds() {
    let clock = Arc::new(VirtualClock::new(100));
    let mut params = RdmaParams::default();
    params.workers.block_size = 8192;
    params.workers.max_retry_count = 4;
    let (node_a, node_b, backend_a, _) = make_two_node_cluster(params, clock);

    let src = node_a
        .allocate_local_memory(16384, MemoryOptions::default())
        .unwrap();
    let dst = node_b
        .allocate_local_memory(16384, MemoryOptions::default())
        .unwrap();
    let data = vec![0xABu8; 16384];
    node_a.write_local_buffer(src, 0, &data).unwrap();

    backend_a.configure_faults(|f| {
        f.fail_next_wqes = 2;
    });

    let seg_b = node_a.open_segment("node-b").unwrap();
    let batch = node_a.allocate_batch(2).unwrap();
    node_a
        .submit_transfer(
            batch,
            vec![TransferRequest {
                opcode: OpCode::Write,
                source_addr: src,
                target_id: seg_b,
                target_addr: dst,
                length: 16384,
            }],
        )
        .unwrap();

    let st = node_a.wait_batch(batch, Duration::from_secs(2)).unwrap();
    assert_eq!(st.status, TransferStatus::Completed);
    assert_eq!(node_b.read_local_buffer(dst, 0, 16384).unwrap(), data);
    node_a.check_invariants().unwrap();
}

#[test]
fn rail_down_triggers_circuit_breaker_and_failover() {
    let clock = Arc::new(VirtualClock::new(100));
    let mut params = RdmaParams::default();
    params.workers.block_size = 4096;
    params.workers.rail_error_threshold = 2;
    params.workers.max_retry_count = 6;
    let (node_a, node_b, backend_a, _) = make_two_node_cluster(params, clock);

    let src = node_a
        .allocate_local_memory(8192, MemoryOptions::default())
        .unwrap();
    let dst = node_b
        .allocate_local_memory(8192, MemoryOptions::default())
        .unwrap();
    let data = vec![0x5Au8; 8192];
    node_a.write_local_buffer(src, 0, &data).unwrap();

    backend_a.configure_faults(|f| {
        f.down_rails
            .insert((NicId(0), "node-b".to_string(), NicId(0)));
    });

    let seg_b = node_a.open_segment("node-b").unwrap();
    let batch = node_a.allocate_batch(2).unwrap();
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

    let st = node_a.wait_batch(batch, Duration::from_secs(2)).unwrap();
    assert_eq!(st.status, TransferStatus::Completed);
    assert_eq!(node_b.read_local_buffer(dst, 0, 8192).unwrap(), data);
    node_a.check_invariants().unwrap();
}

#[test]
fn software_timeout_with_virtual_clock() {
    let clock = Arc::new(VirtualClock::new(1_000));
    let mut params = RdmaParams::default();
    params.workers.slice_timeout_ns = 5_000;
    let (node_a, node_b, backend_a, _) = make_two_node_cluster(params, clock.clone());

    let src = node_a
        .allocate_local_memory(4096, MemoryOptions::default())
        .unwrap();
    let dst = node_b
        .allocate_local_memory(4096, MemoryOptions::default())
        .unwrap();

    backend_a.configure_faults(|f| {
        f.stall_completions = true;
    });

    let seg_b = node_a.open_segment("node-b").unwrap();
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

    // Drive async handshake + slice scheduling until slice is inflight
    for _ in 0..20 {
        node_a.poll_once().unwrap();
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(
        node_a.get_overall_status(batch).unwrap().status,
        TransferStatus::Pending
    );

    // Advance virtual clock past slice_timeout_ns
    clock.advance(5_000);
    node_a.poll_once().unwrap();
    node_a.poll_once().unwrap();

    assert_eq!(
        node_a.get_overall_status(batch).unwrap().status,
        TransferStatus::Timeout
    );
    node_a.check_invariants().unwrap();
}

#[test]
fn transfer_engine_over_real_grpc_control_plane() {
    let fabric = SimRdmaFabric::new();
    let cp_a = GrpcControlPlane::start("127.0.0.1:0").unwrap();
    let cp_b = GrpcControlPlane::start("127.0.0.1:0").unwrap();

    cp_a.register_peer_addr("grpc-b", cp_b.local_addr());
    cp_b.register_peer_addr("grpc-a", cp_a.local_addr());

    let topo_a = Topology::synthetic(2, 1, 100);
    let topo_b = Topology::synthetic(2, 1, 100);
    let backend_a = fabric.attach_node("grpc-a", &topo_a);
    let backend_b = fabric.attach_node("grpc-b", &topo_b);

    let addr_a = cp_a.local_addr().to_string();
    let addr_b = cp_b.local_addr().to_string();

    let node_a = TransferEngine::with_system_clock(
        "grpc-a",
        "m-a",
        addr_a,
        topo_a,
        RdmaParams::default(),
        backend_a.memory_space(),
        backend_a,
        cp_a.clone(),
    )
    .unwrap();

    let node_b = TransferEngine::with_system_clock(
        "grpc-b",
        "m-b",
        addr_b.clone(),
        topo_b,
        RdmaParams::default(),
        backend_b.memory_space(),
        backend_b,
        cp_b,
    )
    .unwrap();

    let src = node_a
        .allocate_local_memory(8192, MemoryOptions::default())
        .unwrap();
    let readback = node_a
        .allocate_local_memory(8192, MemoryOptions::default())
        .unwrap();
    let dst = node_b
        .allocate_local_memory(8192, MemoryOptions::default())
        .unwrap();
    let payload: Vec<u8> = (0..8192).map(|i| ((i * 17 + 3) & 0xff) as u8).collect();
    node_a.write_local_buffer(src, 0, &payload).unwrap();

    // Segment discovery, QP bootstrap, and out-of-band notifications all traverse real Tonic gRPC over HTTP/2
    let seg_b = node_a.open_segment("grpc-b").unwrap();
    let batch = node_a.allocate_batch(1).unwrap();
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

    let st = node_a.wait_batch(batch, Duration::from_secs(5)).unwrap();
    assert_eq!(st.status, TransferStatus::Completed);
    assert_eq!(node_b.read_local_buffer(dst, 0, 8192).unwrap(), payload);
    node_a.free_batch(batch).unwrap();

    // Verify Read back over the bootstrapped gRPC path
    let read_batch = node_a.allocate_batch(1).unwrap();
    node_a
        .submit_transfer(
            read_batch,
            vec![TransferRequest {
                opcode: OpCode::Read,
                source_addr: readback,
                target_id: seg_b,
                target_addr: dst,
                length: 8192,
            }],
        )
        .unwrap();
    let st = node_a
        .wait_batch(read_batch, Duration::from_secs(5))
        .unwrap();
    assert_eq!(st.status, TransferStatus::Completed);
    assert_eq!(node_a.read_local_buffer(readback, 0, 8192).unwrap(), payload);
    node_a.free_batch(read_batch).unwrap();

    // Verify gRPC control-plane SendNotify RPC
    let cp_notif = Notification {
        name: "grpc-ctrl".into(),
        msg: "handshake-and-transfer-ok".into(),
    };
    cp_a.send_notify(&addr_b, cp_notif.clone()).unwrap();
    assert_eq!(node_b.receive_notifications().unwrap(), vec![cp_notif]);

    node_a.check_invariants().unwrap();
    node_b.check_invariants().unwrap();
}

#[test]
fn sharded_workers_isolate_progress_and_run_concurrently_over_grpc() {
    let fabric = SimRdmaFabric::new();
    let cp_a = GrpcControlPlane::start("127.0.0.1:0").unwrap();
    let cp_b = GrpcControlPlane::start("127.0.0.1:0").unwrap();
    cp_a.register_peer_addr("shard-b", cp_b.local_addr());
    cp_b.register_peer_addr("shard-a", cp_a.local_addr());

    let topo_a = Topology::synthetic(4, 2, 100);
    let topo_b = Topology::synthetic(4, 2, 100);
    let backend_a = fabric.attach_node("shard-a", &topo_a);
    let backend_b = fabric.attach_node("shard-b", &topo_b);

    let mut params = RdmaParams::default();
    params.workers.num_workers = 4;
    params.workers.block_size = 4096;

    let node_a = TransferEngine::with_system_clock(
        "shard-a",
        "m-a",
        cp_a.local_addr().to_string(),
        topo_a,
        params.clone(),
        backend_a.memory_space(),
        backend_a,
        cp_a,
    )
    .unwrap();
    let node_b = TransferEngine::with_system_clock(
        "shard-b",
        "m-b",
        cp_b.local_addr().to_string(),
        topo_b,
        params,
        backend_b.memory_space(),
        backend_b,
        cp_b,
    )
    .unwrap();

    assert_eq!(node_a.num_shards(), 4);

    // Allocate all local & remote buffers before opening the remote segment descriptor
    // so `node_a` fetches the complete remote buffer table over gRPC.
    let s0_src = node_a
        .allocate_local_memory(4096, MemoryOptions::default())
        .unwrap();
    let s1_src = node_a
        .allocate_local_memory(4096, MemoryOptions::default())
        .unwrap();
    let s0_dst = node_b
        .allocate_local_memory(4096, MemoryOptions::default())
        .unwrap();
    let s1_dst = node_b
        .allocate_local_memory(4096, MemoryOptions::default())
        .unwrap();
    node_a.write_local_buffer(s0_src, 0, &[0x11; 4096]).unwrap();
    node_a.write_local_buffer(s1_src, 0, &[0x22; 4096]).unwrap();

    let num_threads = 8usize;
    let ops_per_thread = 6usize;
    let buf_size = 8192usize;
    let mut thread_bufs = Vec::with_capacity(num_threads);
    for _ in 0..num_threads {
        let src_buf = node_a
            .allocate_local_memory(buf_size, MemoryOptions::default())
            .unwrap();
        let dst_buf = node_b
            .allocate_local_memory(buf_size, MemoryOptions::default())
            .unwrap();
        thread_bufs.push((src_buf, dst_buf));
    }

    let seg_b = node_a.open_segment("shard-b").unwrap();

    // Verify independent per-shard manual progress before starting background workers:
    // polling shard 0 completes batch on shard 0 while batch on shard 1 stays Pending.
    let b0 = node_a.allocate_batch_on_shard(0, 1).unwrap();
    let b1 = node_a.allocate_batch_on_shard(1, 1).unwrap();
    assert_eq!(node_a.shard_of_batch(b0).unwrap(), 0);
    assert_eq!(node_a.shard_of_batch(b1).unwrap(), 1);

    node_a
        .submit_transfer(
            b0,
            vec![TransferRequest {
                opcode: OpCode::Write,
                source_addr: s0_src,
                target_id: seg_b,
                target_addr: s0_dst,
                length: 4096,
            }],
        )
        .unwrap();
    node_a
        .submit_transfer(
            b1,
            vec![TransferRequest {
                opcode: OpCode::Write,
                source_addr: s1_src,
                target_id: seg_b,
                target_addr: s1_dst,
                length: 4096,
            }],
        )
        .unwrap();

    // Only drive shard 0 until b0 completes; b1 on shard 1 must remain Pending.
    let st0 = node_a.wait_batch(b0, Duration::from_secs(5)).unwrap();
    assert_eq!(st0.status, TransferStatus::Completed);
    assert_eq!(
        node_a.get_overall_status(b1).unwrap().status,
        TransferStatus::Pending
    );

    // Now start dedicated background worker threads (1 per shard)
    let workers = node_a.start_workers();

    let st1 = node_a.wait_batch(b1, Duration::from_secs(5)).unwrap();
    assert_eq!(st1.status, TransferStatus::Completed);
    assert_eq!(node_b.read_local_buffer(s0_dst, 0, 4096).unwrap(), vec![0x11; 4096]);
    assert_eq!(node_b.read_local_buffer(s1_dst, 0, 4096).unwrap(), vec![0x22; 4096]);
    node_a.free_batch(b0).unwrap();
    node_a.free_batch(b1).unwrap();

    // Stress concurrent multi-threaded submissions across all 4 shards simultaneously
    let mut handles = Vec::with_capacity(num_threads);
    for (t, (src_buf, dst_buf)) in thread_bufs.into_iter().enumerate() {
        let engine_a = Arc::clone(&node_a);
        let engine_b = Arc::clone(&node_b);

        handles.push(std::thread::spawn(move || {
            let mut shards_used = std::collections::BTreeSet::new();
            for op in 0..ops_per_thread {
                let tag = ((t * 31 + op * 7 + 1) & 0xff) as u8;
                let payload = vec![tag; buf_size];
                engine_a.write_local_buffer(src_buf, 0, &payload).unwrap();

                let batch = engine_a.allocate_batch(2).unwrap();
                shards_used.insert(engine_a.shard_of_batch(batch).unwrap());
                engine_a
                    .submit_transfer(
                        batch,
                        vec![TransferRequest {
                            opcode: OpCode::Write,
                            source_addr: src_buf,
                            target_id: seg_b,
                            target_addr: dst_buf,
                            length: buf_size as u64,
                        }],
                    )
                    .unwrap();

                let st = engine_a.wait_batch(batch, Duration::from_secs(10)).unwrap();
                assert_eq!(st.status, TransferStatus::Completed);
                assert_eq!(st.transferred_bytes, buf_size as u64);
                assert_eq!(engine_b.read_local_buffer(dst_buf, 0, buf_size).unwrap(), payload);
                engine_a.free_batch(batch).unwrap();
            }
            shards_used
        }));
    }

    let mut all_shards = std::collections::BTreeSet::new();
    for h in handles {
        all_shards.extend(h.join().unwrap());
    }
    assert_eq!(all_shards.len(), 4, "expected batches distributed across all 4 shards");

    workers.stop();
    node_a.check_invariants().unwrap();
    node_b.check_invariants().unwrap();
    assert_eq!(node_a.active_resource_counts(), (0, 0, 0, 0));
}

#[cfg(feature = "ibverbs")]
#[test]
fn ibv_dynamic_loader_smoke() {
    if let Ok(loader) = magnum::backend::ibv::IbvLoader::load() {
        let _devices = loader.list_device_names().unwrap();
    }
}
