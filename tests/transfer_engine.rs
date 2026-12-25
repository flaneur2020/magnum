use std::sync::Arc;
use std::time::Duration;

use magnum::backend::sim::{SimRdmaBackend, SimRdmaFabric};
use magnum::control::{InMemoryControlPlane, TcpControlPlane};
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
fn transfer_engine_over_real_tcp_control_plane() {
    let fabric = SimRdmaFabric::new();
    let cp_a = TcpControlPlane::start("127.0.0.1:0").unwrap();
    let cp_b = TcpControlPlane::start("127.0.0.1:0").unwrap();

    cp_a.register_peer_addr("tcp-b", cp_b.local_addr());
    cp_b.register_peer_addr("tcp-a", cp_a.local_addr());

    let topo_a = Topology::synthetic(2, 1, 100);
    let topo_b = Topology::synthetic(2, 1, 100);
    let backend_a = fabric.attach_node("tcp-a", &topo_a);
    let backend_b = fabric.attach_node("tcp-b", &topo_b);

    let addr_a = cp_a.local_addr().to_string();
    let addr_b = cp_b.local_addr().to_string();

    let node_a = TransferEngine::with_system_clock(
        "tcp-a",
        "m-a",
        addr_a,
        topo_a,
        RdmaParams::default(),
        backend_a.memory_space(),
        backend_a,
        cp_a,
    )
    .unwrap();

    let node_b = TransferEngine::with_system_clock(
        "tcp-b",
        "m-b",
        addr_b,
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
    let dst = node_b
        .allocate_local_memory(8192, MemoryOptions::default())
        .unwrap();
    let payload = vec![0xCDu8; 8192];
    node_a.write_local_buffer(src, 0, &payload).unwrap();

    // Segment discovery and QP bootstrap both traverse real TCP sockets
    let seg_b = node_a.open_segment("tcp-b").unwrap();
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

    let st = node_a.wait_batch(batch, Duration::from_secs(2)).unwrap();
    assert_eq!(st.status, TransferStatus::Completed);
    assert_eq!(node_b.read_local_buffer(dst, 0, 8192).unwrap(), payload);
    node_a.check_invariants().unwrap();
}

#[cfg(feature = "ibverbs")]
#[test]
fn ibv_dynamic_loader_smoke() {
    if let Ok(loader) = magnum::backend::ibv::IbvLoader::load() {
        let _devices = loader.list_device_names().unwrap();
    }
}
