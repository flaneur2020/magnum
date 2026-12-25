use std::sync::Arc;
use std::time::Duration;

use magnum::backend::sim::{SimRdmaBackend, SimRdmaFabric};
use magnum::backend::GdrRegistrationKind;
use magnum::control::{
    ControlPlane, GrpcControlPlane, InMemoryControlFabric, PeerDirectory, StaticPeerDirectory,
};
use magnum::memory::MemorySpace;
use magnum::topology::{MemType, Topology};
use magnum::{
    GdrMode, MemoryOptions, NicId, Notification, OpCode, RdmaParams, TransferEngine,
    TransferRequest, TransferStatus, VirtualClock,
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
    let control = InMemoryControlFabric::new();

    let topo_a = Topology::synthetic(2, 2, 100);
    let topo_b = Topology::synthetic(2, 2, 100);

    let backend_a = fabric.attach_node("node-a", &topo_a);
    let backend_b = fabric.attach_node("node-b", &topo_b);

    let engine_a = TransferEngine::builder(
        "node-a",
        topo_a,
        backend_a.memory_space(),
        backend_a.clone(),
        control.attach_node("sim://node-a:9000"),
    )
    .machine_id("machine-a")
    .params(params.clone())
    .clock(clock.clone())
    .build()
    .unwrap();

    let engine_b = TransferEngine::builder(
        "node-b",
        topo_b,
        backend_b.memory_space(),
        backend_b.clone(),
        control.attach_node("sim://node-b:9000"),
    )
    .machine_id("machine-b")
    .params(params)
    .clock(clock)
    .build()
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

    let addr_b = cp_b.local_addr().to_string();

    let node_a = TransferEngine::builder(
        "grpc-a",
        topo_a,
        backend_a.memory_space(),
        backend_a,
        cp_a.clone(),
    )
    .machine_id("m-a")
    .build()
    .unwrap();

    let node_b = TransferEngine::builder(
        "grpc-b",
        topo_b,
        backend_b.memory_space(),
        backend_b,
        cp_b,
    )
    .machine_id("m-b")
    .build()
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

    let node_a = TransferEngine::builder(
        "shard-a",
        topo_a,
        backend_a.memory_space(),
        backend_a,
        cp_a,
    )
    .machine_id("m-a")
    .params(params.clone())
    .build()
    .unwrap();
    let node_b = TransferEngine::builder(
        "shard-b",
        topo_b,
        backend_b.memory_space(),
        backend_b,
        cp_b,
    )
    .machine_id("m-b")
    .params(params)
    .build()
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
    let workers = node_a.start_workers().unwrap();
    // Exclusive worker lease: a second concurrent start_workers() must be rejected as Busy
    assert!(matches!(
        node_a.start_workers(),
        Err(magnum::MagnumError::Busy(_))
    ));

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
    assert_eq!(workers.error_count(), 0);
    assert!(workers.last_error().is_none());

    workers.stop();
    // Once stopped, a fresh exclusive worker lease can be acquired cleanly
    let restarted = node_a.start_workers().unwrap();
    restarted.stop();
    node_a.check_invariants().unwrap();
    node_b.check_invariants().unwrap();
    assert!(node_a.active_resource_counts().is_quiescent());
}

#[test]
fn gpu_direct_rdma_dmabuf_and_peermem_gpu_to_gpu_over_grpc() {
    let fabric = SimRdmaFabric::new();
    let cp_a = GrpcControlPlane::start("127.0.0.1:0").unwrap();
    let cp_b = GrpcControlPlane::start("127.0.0.1:0").unwrap();
    cp_a.register_peer_addr("gpu-b", cp_b.local_addr());
    cp_b.register_peer_addr("gpu-a", cp_a.local_addr());

    // 2 GPUs, 1 dedicated PCIe-switch NIC per GPU, 2 NUMA nodes
    let topo_a = Topology::synthetic_gpu(2, 1, 2, 400);
    let topo_b = Topology::synthetic_gpu(2, 1, 2, 400);
    // Verify PCIe-switch affinity: cuda:0 prefers mlx5_0 first; cuda:1 prefers mlx5_1 first
    assert_eq!(topo_a.preferred_nics("cuda:0", true)[0], NicId(0));
    assert_eq!(topo_a.preferred_nics("cuda:1", true)[0], NicId(1));

    let backend_a = fabric.attach_node("gpu-a", &topo_a);
    let backend_b = fabric.attach_node("gpu-b", &topo_b);

    let mut params = RdmaParams::default();
    params.workers.block_size = 4096;
    params.gdr_mode = GdrMode::ForceDirect;

    let node_a = TransferEngine::builder(
        "gpu-a",
        topo_a,
        backend_a.memory_space(),
        backend_a.clone(),
        cp_a,
    )
    .machine_id("m-a")
    .params(params.clone())
    .build()
    .unwrap();
    let node_b = TransferEngine::builder(
        "gpu-b",
        topo_b,
        backend_b.memory_space(),
        backend_b.clone(),
        cp_b,
    )
    .machine_id("m-b")
    .params(params)
    .build()
    .unwrap();

    let gpu_opts_0 = MemoryOptions {
        location: "cuda:0".into(),
        ..Default::default()
    };
    let gpu_opts_1 = MemoryOptions {
        location: "cuda:1".into(),
        ..Default::default()
    };

    // 1. DMA-BUF GDR registration on node_a cuda:0 and node_b cuda:1
    let src_gpu = node_a.allocate_local_memory(16384, gpu_opts_0).unwrap();
    let readback_gpu = node_a
        .allocate_local_memory(16384, gpu_opts_1.clone())
        .unwrap();
    let dst_gpu = node_b.allocate_local_memory(16384, gpu_opts_1).unwrap();

    assert_eq!(
        node_a.local_buffer_info(src_gpu).map(|b| b.gdr_kind),
        Some(GdrRegistrationKind::DmaBuf)
    );
    assert_eq!(
        node_b.local_buffer_info(dst_gpu).map(|b| b.gdr_kind),
        Some(GdrRegistrationKind::DmaBuf)
    );

    // 2. PeerMem fallback when DMA-BUF is disabled on HCA but GDR is supported
    backend_a.set_gdr_capabilities(true, false);
    let peermem_gpu = node_a
        .allocate_local_memory(
            8192,
            MemoryOptions {
                location: "cuda:0".into(),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        node_a.local_buffer_info(peermem_gpu).map(|b| b.gdr_kind),
        Some(GdrRegistrationKind::PeerMem)
    );
    node_a.free_local_memory(peermem_gpu).unwrap();
    backend_a.set_gdr_capabilities(true, true);

    // Verify gRPC propagates mem_type = Cuda & gdr_registered = true
    let seg_b = node_a.open_segment("gpu-b").unwrap();
    let seg_b_desc = node_a.get_segment_desc(seg_b).unwrap();
    let remote_buf = seg_b_desc.find_buffer(dst_gpu, 16384).unwrap();
    assert_eq!(remote_buf.mem_type, MemType::Cuda);
    assert!(remote_buf.gdr_registered);

    // Zero-copy GPU-to-GPU RDMA Write + Read
    let payload: Vec<u8> = (0..16384).map(|i| ((i * 29 + 5) & 0xff) as u8).collect();
    node_a.write_local_buffer(src_gpu, 0, &payload).unwrap();

    let w_batch = node_a.allocate_batch(2).unwrap();
    node_a
        .submit_transfer(
            w_batch,
            vec![TransferRequest {
                opcode: OpCode::Write,
                source_addr: src_gpu,
                target_id: seg_b,
                target_addr: dst_gpu,
                length: 16384,
            }],
        )
        .unwrap();
    let st = node_a.wait_batch(w_batch, Duration::from_secs(5)).unwrap();
    assert_eq!(st.status, TransferStatus::Completed);
    assert_eq!(node_b.read_local_buffer(dst_gpu, 0, 16384).unwrap(), payload);
    node_a.free_batch(w_batch).unwrap();

    let r_batch = node_a.allocate_batch(2).unwrap();
    node_a
        .submit_transfer(
            r_batch,
            vec![TransferRequest {
                opcode: OpCode::Read,
                source_addr: readback_gpu,
                target_id: seg_b,
                target_addr: dst_gpu,
                length: 16384,
            }],
        )
        .unwrap();
    let st = node_a.wait_batch(r_batch, Duration::from_secs(5)).unwrap();
    assert_eq!(st.status, TransferStatus::Completed);
    assert_eq!(
        node_a.read_local_buffer(readback_gpu, 0, 16384).unwrap(),
        payload
    );
    node_a.free_batch(r_batch).unwrap();

    // Confirm zero-copy GDR bytes were transferred directly (not via host staging)
    let stats_a = backend_a.gdr_stats();
    assert!(stats_a.dmabuf_registrations >= 2);
    assert_eq!(stats_a.peermem_registrations, 1);
    assert_eq!(stats_a.gdr_rdma_bytes, 16384 * 2);
    assert_eq!(stats_a.host_rdma_bytes, 0);

    node_a.check_invariants().unwrap();
    node_b.check_invariants().unwrap();
}

#[test]
fn gpu_host_staging_fallback_and_force_direct_rejection() {
    let fabric = SimRdmaFabric::new();
    let control = InMemoryControlFabric::new();
    let clock = Arc::new(VirtualClock::new(100));

    let topo_a = Topology::synthetic_gpu(1, 2, 1, 200);
    let topo_b = Topology::synthetic_gpu(1, 2, 1, 200);
    let backend_a = fabric.attach_node("stage-a", &topo_a);
    let backend_b = fabric.attach_node("stage-b", &topo_b);

    // Disable GDR on node A to test GdrMode::Auto fallback to host bounce-buffer staging
    backend_a.set_gdr_capabilities(false, false);

    let mut params_a = RdmaParams::default();
    params_a.workers.block_size = 4096;
    params_a.gdr_mode = GdrMode::Auto;

    let mut params_b = RdmaParams::default();
    params_b.workers.block_size = 4096;
    params_b.gdr_mode = GdrMode::Auto;

    let node_a = TransferEngine::builder(
        "stage-a",
        topo_a.clone(),
        backend_a.memory_space(),
        backend_a.clone(),
        control.attach_node("sim://stage-a:9000"),
    )
    .machine_id("m-a")
    .params(params_a)
    .clock(clock.clone())
    .build()
    .unwrap();
    let node_b = TransferEngine::builder(
        "stage-b",
        topo_b,
        backend_b.memory_space(),
        backend_b.clone(),
        control.attach_node("sim://stage-b:9000"),
    )
    .machine_id("m-b")
    .params(params_b)
    .clock(clock.clone())
    .build()
    .unwrap();

    let gpu_opts = MemoryOptions {
        location: "cuda:0".into(),
        ..Default::default()
    };
    let host_opts = MemoryOptions {
        location: "cpu:0".into(),
        ..Default::default()
    };

    // Node A falls back to Host staging for GPU VRAM; Node B uses Host buffer
    let gpu_src = node_a.allocate_local_memory(12288, gpu_opts.clone()).unwrap();
    let gpu_readback = node_a.allocate_local_memory(12288, gpu_opts.clone()).unwrap();
    let remote_host = node_b.allocate_local_memory(12288, host_opts).unwrap();

    let src_info = node_a.local_buffer_info(gpu_src).unwrap();
    assert_eq!(src_info.gdr_kind, GdrRegistrationKind::Host);
    assert_eq!(src_info.staging_location.as_deref(), Some("cpu:0"));

    let payload: Vec<u8> = (0..12288).map(|i| ((i * 13 + 9) & 0xff) as u8).collect();
    node_a.write_local_buffer(gpu_src, 0, &payload).unwrap();

    let seg_b = node_a.open_segment("stage-b").unwrap();

    // Staged Write: local GPU -> D2H -> host staging -> RDMA Write -> remote host
    let w_batch = node_a.allocate_batch(1).unwrap();
    node_a
        .submit_transfer(
            w_batch,
            vec![TransferRequest {
                opcode: OpCode::Write,
                source_addr: gpu_src,
                target_id: seg_b,
                target_addr: remote_host,
                length: 12288,
            }],
        )
        .unwrap();
    let st = node_a.wait_batch(w_batch, Duration::from_secs(2)).unwrap();
    assert_eq!(st.status, TransferStatus::Completed);
    assert_eq!(
        node_b.read_local_buffer(remote_host, 0, 12288).unwrap(),
        payload
    );
    node_a.free_batch(w_batch).unwrap();

    // Staged Read: remote host -> RDMA Read -> host staging -> H2D -> local GPU
    let r_batch = node_a.allocate_batch(1).unwrap();
    node_a
        .submit_transfer(
            r_batch,
            vec![TransferRequest {
                opcode: OpCode::Read,
                source_addr: gpu_readback,
                target_id: seg_b,
                target_addr: remote_host,
                length: 12288,
            }],
        )
        .unwrap();
    let st = node_a.wait_batch(r_batch, Duration::from_secs(2)).unwrap();
    assert_eq!(st.status, TransferStatus::Completed);
    // H2D copy must be complete before Completed is observed
    assert_eq!(
        node_a.read_local_buffer(gpu_readback, 0, 12288).unwrap(),
        payload
    );
    node_a.free_batch(r_batch).unwrap();

    // Confirm transfers on node_a used host RDMA (staged), not direct GDR
    let stats_a = backend_a.gdr_stats();
    assert_eq!(stats_a.gdr_rdma_bytes, 0);
    assert_eq!(stats_a.host_rdma_bytes, 12288 * 2);

    // Cleanly frees both GPU VRAM and companion staging buffers
    node_a.free_local_memory(gpu_src).unwrap();
    node_a.free_local_memory(gpu_readback).unwrap();
    node_a.check_invariants().unwrap();

    // Verify ForceDirect rejects GPU allocation when backend does not support GDR
    let strict_params = RdmaParams {
        gdr_mode: GdrMode::ForceDirect,
        ..Default::default()
    };
    let backend_strict = fabric.attach_node("strict-no-gdr", &topo_a);
    backend_strict.set_gdr_capabilities(false, false);
    let strict_engine = TransferEngine::builder(
        "strict-no-gdr",
        topo_a,
        backend_strict.memory_space(),
        backend_strict,
        control.attach_node("sim://strict-no-gdr:9000"),
    )
    .machine_id("m-s")
    .params(strict_params)
    .clock(clock)
    .build()
    .unwrap();
    let err = strict_engine
        .allocate_local_memory(4096, gpu_opts)
        .unwrap_err();
    assert!(
        err.to_string().contains("GPUDirect RDMA"),
        "unexpected error: {err}"
    );
}

#[test]
fn numa_local_gpu_staging_and_resilient_h2d_error_cleanup() {
    let fabric = SimRdmaFabric::new();
    let control = InMemoryControlFabric::new();
    let clock = Arc::new(VirtualClock::new(100));

    // 2 GPUs on 2 NUMA nodes: cuda:0 -> NUMA 0, cuda:1 -> NUMA 1
    let topo = Topology::synthetic_gpu(2, 1, 2, 200);
    let backend_a = fabric.attach_node("numa-a", &topo);
    let backend_b = fabric.attach_node("numa-b", &topo);
    backend_a.set_gdr_capabilities(false, false);

    let mut params = RdmaParams::default();
    params.workers.num_workers = 1;
    params.workers.max_retry_count = 1;
    params.workers.block_size = 4096;
    params.gdr_mode = GdrMode::Auto;

    let node_a = TransferEngine::builder(
        "numa-a",
        topo.clone(),
        backend_a.memory_space(),
        backend_a.clone(),
        control.attach_node("sim://numa-a:9000"),
    )
    .params(params.clone())
    .clock(clock.clone())
    .build()
    .unwrap();
    let node_b = TransferEngine::builder(
        "numa-b",
        topo,
        backend_b.memory_space(),
        backend_b,
        control.attach_node("sim://numa-b:9000"),
    )
    .params(params)
    .clock(clock)
    .build()
    .unwrap();

    // Verify NUMA-local staging placement: cuda:0 -> cpu:0, cuda:1 -> cpu:1
    let gpu0 = node_a
        .allocate_local_memory(
            4096,
            MemoryOptions {
                location: "cuda:0".into(),
                ..Default::default()
            },
        )
        .unwrap();
    let gpu1 = node_a
        .allocate_local_memory(
            4096,
            MemoryOptions {
                location: "cuda:1".into(),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        node_a
            .local_buffer_info(gpu0)
            .and_then(|b| b.staging_location)
            .as_deref(),
        Some("cpu:0")
    );
    assert_eq!(
        node_a
            .local_buffer_info(gpu1)
            .and_then(|b| b.staging_location)
            .as_deref(),
        Some("cpu:1")
    );

    // Verify duplicate / overlapping memory registration is rejected without leaking MRs
    let dup_err = node_a
        .register_local_memory(gpu0, 4096, MemoryOptions::default())
        .unwrap_err();
    assert!(
        matches!(dup_err, magnum::MagnumError::InvalidState(_)),
        "expected duplicate registration error, got {dup_err:?}"
    );
    let overlap_err = node_a
        .register_local_memory(gpu0 + 1024, 2048, MemoryOptions::default())
        .unwrap_err();
    assert!(
        matches!(overlap_err, magnum::MagnumError::InvalidState(_)),
        "expected overlapping registration error, got {overlap_err:?}"
    );

    // Verify fault-resilient draining: if a staged Read's GPU buffer is freed mid-flight
    // so the H2D copy fails, poll_once must NOT wedge the slice in Inflight or leak quota.
    let remote_host = node_b
        .allocate_local_memory(
            4096,
            MemoryOptions {
                location: "cpu:0".into(),
                ..Default::default()
            },
        )
        .unwrap();
    node_b.write_local_buffer(remote_host, 0, &[0xEE; 4096]).unwrap();

    backend_a.configure_faults(|f| {
        f.defer_completions = true;
    });

    let seg_b = node_a.open_segment("numa-b").unwrap();
    let batch = node_a.allocate_batch(1).unwrap();
    node_a
        .submit_transfer(
            batch,
            vec![TransferRequest {
                opcode: OpCode::Read,
                source_addr: gpu1,
                target_id: seg_b,
                target_addr: remote_host,
                length: 4096,
            }],
        )
        .unwrap();

    // Wait until the staged RDMA Read WQE is posted and in-flight
    for _ in 0..50 {
        let _ = node_a.poll_once();
        if backend_a.pending_wr_count() > 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(backend_a.pending_wr_count(), 1);

    // Free only the destination GPU buffer in MemorySpace so H2D copy_between fails
    // while the staging buffer still completes its RDMA Read.
    backend_a.memory_space().free(gpu1).unwrap();
    assert!(backend_a.deliver_deferred_wr(0, None).unwrap());

    // poll_once surfaces the H2D error, yet transitions the slice cleanly to Failed
    // (no wedged Inflight slice, no leaked quota, invariants hold!).
    let poll_res = node_a.poll_once();
    assert!(poll_res.is_err(), "expected H2D copy error to be surfaced");
    assert_eq!(
        node_a.get_overall_status(batch).unwrap().status,
        TransferStatus::Failed
    );
    node_a.free_batch(batch).unwrap();
    // Drain endpoint reclamation after reset
    let _ = node_a.poll_once();
    node_a.check_invariants().unwrap();
    assert!(node_a.active_resource_counts().is_quiescent());
}

#[test]
fn multi_peer_rail_isolation_and_shared_grpc_runtime_directory() {
    // Share a single Tokio runtime and a single StaticPeerDirectory across all 3 nodes
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let directory = StaticPeerDirectory::new();

    let fabric = SimRdmaFabric::new();
    let cp_a = GrpcControlPlane::start_with("127.0.0.1:0", rt.handle().clone(), directory.clone())
        .unwrap();
    let cp_b = GrpcControlPlane::start_with("127.0.0.1:0", rt.handle().clone(), directory.clone())
        .unwrap();
    let cp_c = GrpcControlPlane::start_with("127.0.0.1:0", rt.handle().clone(), directory.clone())
        .unwrap();

    directory.register_peer("peer-a", cp_a.local_addr());
    directory.register_peer("peer-b", cp_b.local_addr());
    directory.register_peer("peer-c", cp_c.local_addr());

    let topo = Topology::synthetic(2, 2, 100);
    let backend_a = fabric.attach_node("peer-a", &topo);
    let backend_b = fabric.attach_node("peer-b", &topo);
    let backend_c = fabric.attach_node("peer-c", &topo);

    let mut params = RdmaParams::default();
    params.workers.num_workers = 1;
    params.workers.block_size = 4096;
    params.workers.rail_error_threshold = 2;
    params.workers.max_retry_count = 6;

    let node_a = TransferEngine::builder(
        "peer-a",
        topo.clone(),
        backend_a.memory_space(),
        backend_a.clone(),
        cp_a,
    )
    .params(params.clone())
    .build()
    .unwrap();
    let node_b = TransferEngine::builder(
        "peer-b",
        topo.clone(),
        backend_b.memory_space(),
        backend_b,
        cp_b,
    )
    .params(params.clone())
    .build()
    .unwrap();
    let node_c = TransferEngine::builder(
        "peer-c",
        topo,
        backend_c.memory_space(),
        backend_c,
        cp_c,
    )
    .params(params)
    .build()
    .unwrap();

    let src_a = node_a
        .allocate_local_memory(8192, MemoryOptions::default())
        .unwrap();
    let dst_b = node_b
        .allocate_local_memory(8192, MemoryOptions::default())
        .unwrap();
    let dst_c = node_c
        .allocate_local_memory(8192, MemoryOptions::default())
        .unwrap();
    node_a.write_local_buffer(src_a, 0, &[0x77; 8192]).unwrap();

    // Fail rail (mlx5_0 -> peer-b:mlx5_0) ONLY on peer-b, then open peer-c afterward
    backend_a.configure_faults(|f| {
        f.down_rails
            .insert((NicId(0), "peer-b".to_string(), NicId(0)));
    });

    let seg_b = node_a.open_segment("peer-b").unwrap();
    let b1 = node_a.allocate_batch(1).unwrap();
    node_a
        .submit_transfer(
            b1,
            vec![TransferRequest {
                opcode: OpCode::Write,
                source_addr: src_a,
                target_id: seg_b,
                target_addr: dst_b,
                length: 8192,
            }],
        )
        .unwrap();
    assert_eq!(
        node_a.wait_batch(b1, Duration::from_secs(5)).unwrap().status,
        TransferStatus::Completed
    );
    node_a.free_batch(b1).unwrap();

    // Opening peer-c MUST NOT wipe peer-b's paused rail state, AND peer-c's rails must be healthy
    let seg_c = node_a.open_segment("peer-c").unwrap();
    let bc = node_a.allocate_batch(1).unwrap();
    node_a
        .submit_transfer(
            bc,
            vec![TransferRequest {
                opcode: OpCode::Write,
                source_addr: src_a,
                target_id: seg_c,
                target_addr: dst_c,
                length: 8192,
            }],
        )
        .unwrap();
    assert_eq!(
        node_a.wait_batch(bc, Duration::from_secs(5)).unwrap().status,
        TransferStatus::Completed
    );
    assert_eq!(node_c.read_local_buffer(dst_c, 0, 8192).unwrap(), vec![0x77; 8192]);
    node_a.free_batch(bc).unwrap();

    // Re-run on peer-b: its down rail should still be bypassed without hitting errors
    let b2 = node_a.allocate_batch(1).unwrap();
    node_a
        .submit_transfer(
            b2,
            vec![TransferRequest {
                opcode: OpCode::Write,
                source_addr: src_a,
                target_id: seg_b,
                target_addr: dst_b,
                length: 8192,
            }],
        )
        .unwrap();
    assert_eq!(
        node_a.wait_batch(b2, Duration::from_secs(5)).unwrap().status,
        TransferStatus::Completed
    );
    node_a.free_batch(b2).unwrap();

    node_a.check_invariants().unwrap();
    drop(node_a);
    drop(node_b);
    drop(node_c);
    rt.shutdown_timeout(Duration::from_secs(2));
}

#[test]
fn grpc_control_plane_works_inside_active_tokio_runtime_without_panic() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async {
        let fabric = SimRdmaFabric::new();
        // Start, call open_segment / transfer / send_notify, and Drop GrpcControlPlane
        // directly from inside an active Tokio async task.
        let cp_a = GrpcControlPlane::start("127.0.0.1:0").unwrap();
        let cp_b = GrpcControlPlane::start("127.0.0.1:0").unwrap();
        cp_a.register_peer_addr("async-b", cp_b.local_addr());

        let topo = Topology::synthetic(1, 1, 100);
        let backend_a = fabric.attach_node("async-a", &topo);
        let backend_b = fabric.attach_node("async-b", &topo);

        let node_a = TransferEngine::builder(
            "async-a",
            topo.clone(),
            backend_a.memory_space(),
            backend_a,
            cp_a.clone(),
        )
        .build()
        .unwrap();
        let node_b = TransferEngine::builder(
            "async-b",
            topo,
            backend_b.memory_space(),
            backend_b,
            cp_b.clone(),
        )
        .build()
        .unwrap();

        let src = node_a
            .allocate_local_memory(4096, MemoryOptions::default())
            .unwrap();
        let dst = node_b
            .allocate_local_memory(4096, MemoryOptions::default())
            .unwrap();
        node_a.write_local_buffer(src, 0, &[0x42; 4096]).unwrap();

        let seg_b = node_a.open_segment("async-b").unwrap();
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
        let st = node_a.wait_batch(batch, Duration::from_secs(5)).unwrap();
        assert_eq!(st.status, TransferStatus::Completed);
        assert_eq!(node_b.read_local_buffer(dst, 0, 4096).unwrap(), vec![0x42; 4096]);

        let notif = Notification {
            name: "async-ping".into(),
            msg: "ok".into(),
        };
        cp_a.send_notify(cp_b.local_addr(), notif.clone()).unwrap();
        assert_eq!(node_b.receive_notifications().unwrap(), vec![notif]);

        drop(node_a);
        drop(node_b);
        drop(cp_a);
        drop(cp_b);
    });
}

#[test]
fn concurrent_unregister_serialized_and_free_prevents_dma_uaf() {
    use magnum::memory::MemorySpace;
    use std::sync::{Arc, Barrier};

    let fabric = SimRdmaFabric::new();
    let cp_fabric = InMemoryControlFabric::new();
    let topo = Topology::synthetic_gpu(2, 1, 2, 100);
    let backend = fabric.attach_node("mem-safety-node", &topo);
    backend.set_gdr_capabilities(false, false); // exercise host-staged GPU cleanup too
    let memory = backend.memory_space();
    let control = cp_fabric.attach_node("sim://mem-safety-node:9000");

    let engine = TransferEngine::builder(
        "mem-safety-node",
        topo,
        memory.clone(),
        backend.clone(),
        control.clone(),
    )
    .build()
    .unwrap();

    // 1. Concurrent `unregister_local_memory` race on the same address:
    //    exactly one thread succeeds; all others receive `Busy` or `NotFound`.
    for _ in 0..10 {
        let addr = engine
            .allocate_local_memory(
                4096,
                MemoryOptions {
                    location: "cuda:0".into(),
                    ..Default::default()
                },
            )
            .unwrap();
        let barrier = Arc::new(Barrier::new(8));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let eng = Arc::clone(&engine);
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                eng.unregister_local_memory(addr)
            }));
        }
        let mut ok_count = 0usize;
        for h in handles {
            match h.join().unwrap() {
                Ok(()) => ok_count += 1,
                Err(magnum::MagnumError::Busy(_)) | Err(magnum::MagnumError::NotFound(_)) => {}
                Err(other) => panic!("unexpected unregister error: {other:?}"),
            }
        }
        assert_eq!(ok_count, 1, "exactly one concurrent unregister must succeed");
        assert_eq!(backend.live_mr_count(), 0);
        // Free the now-unregistered backing GPU buffer
        engine.free_local_memory(addr).unwrap();
        assert_eq!(memory.live_buffer_count(), 0);
    }

    // 2. HCA deregister failure must NOT free backing memory (DMA UAF prevention);
    //    subsequent retry must succeed and reclaim both MR and backing/staging buffers.
    let gpu_addr = engine
        .allocate_local_memory(
            4096,
            MemoryOptions {
                location: "cuda:0".into(),
                ..Default::default()
            },
        )
        .unwrap();
    backend.configure_faults(|f| f.fail_next_dereg_mr = 1);
    let err = engine.free_local_memory(gpu_addr).unwrap_err();
    assert!(matches!(err, magnum::MagnumError::Transport(_)));
    assert_eq!(backend.live_mr_count(), 1);
    for (mr_addr, mr_len) in backend.live_mr_entries() {
        assert!(
            memory.contains(mr_addr, mr_len),
            "DMA UAF: live MR backing memory was freed!"
        );
    }
    engine.free_local_memory(gpu_addr).unwrap();
    assert_eq!(backend.live_mr_count(), 0);
    assert_eq!(memory.live_buffer_count(), 0);

    // 3. Control-plane publish failure AFTER HCA deregistration must still free
    //    backing memory (zero buffer leak) while propagating the publish error.
    let host_addr = engine
        .allocate_local_memory(4096, MemoryOptions::default())
        .unwrap();
    control.set_fail_next_publish(1);
    let pub_err = engine.free_local_memory(host_addr).unwrap_err();
    assert!(matches!(pub_err, magnum::MagnumError::ControlPlane(_)));
    assert_eq!(backend.live_mr_count(), 0);
    assert_eq!(memory.live_buffer_count(), 0);
}

#[cfg(feature = "ibverbs")]
#[test]
fn ibv_dynamic_loader_smoke() {
    if let Ok(loader) = magnum::backend::ibv::IbvLoader::load() {
        let _devices = loader.list_device_names().unwrap();
        let _dmabuf = loader.supports_dmabuf();
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_dynamic_loader_smoke() {
    if let Ok(loader) = magnum::memory::cuda::CudaLoader::load() {
        let count = loader.device_count().unwrap();
        if count > 0 {
            let _dmabuf = loader.device_supports_dmabuf(0);
        }
    }
}
