use std::sync::Arc;
use std::time::Duration;

use magnum::backend::sim::SimRdmaFabric;
use magnum::control::{InMemoryControlPlane, TcpControlClient, TcpControlServer};
use magnum::segment::{BootstrapDesc, SegmentDesc};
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
    Arc<magnum::backend::sim::SimRdmaBackend>,
    Arc<magnum::backend::sim::SimRdmaBackend>,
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
    params.workers.block_size = 16 * 1024; // 16 KB slices -> 4 slices for 64 KB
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

    // 1. RDMA Write with attached batch completion notification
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

    // 2. RDMA Read back into readback_addr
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

    // Inject 2 transient WQE failures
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

    // Bring down rail (mlx5_0 -> node-b/mlx5_0); traffic must fail over to healthy rails!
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

    // Stall completions to trigger deterministic software timeout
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

    // First poll schedules slice onto endpoint (now inflight)
    node_a.poll_once().unwrap();
    assert_eq!(
        node_a.get_overall_status(batch).unwrap().status,
        TransferStatus::Pending
    );

    // Advance virtual clock past slice_timeout_ns
    clock.advance(5_000);
    node_a.poll_once().unwrap();
    // Drain flushed CQ completion idempotently
    node_a.poll_once().unwrap();

    assert_eq!(
        node_a.get_overall_status(batch).unwrap().status,
        TransferStatus::Timeout
    );
    node_a.check_invariants().unwrap();
}

#[test]
fn tcp_control_plane_roundtrip() {
    let topo = Topology::synthetic(2, 1, 100);
    let desc = SegmentDesc::new("tcp-node", "m1", topo, "127.0.0.1:0");
    let desc_for_srv = desc.clone();
    let received_notifs = Arc::new(std::sync::Mutex::new(Vec::new()));
    let notifs_for_srv = Arc::clone(&received_notifs);

    let server = TcpControlServer::start(
        "127.0.0.1:0",
        Arc::new(move || desc_for_srv.clone()),
        Arc::new(|req: BootstrapDesc| {
            Ok(BootstrapDesc {
                local_segment_name: "tcp-node".into(),
                local_nic_name: req.peer_nic_name,
                peer_segment_name: req.local_segment_name,
                peer_nic_name: req.local_nic_name,
                qp_nums: vec![700, 701],
                notify_qp_num: 799,
                reply_msg: String::new(),
            })
        }),
        Arc::new(move |n: Notification| {
            notifs_for_srv.lock().unwrap().push(n);
            Ok(())
        }),
    )
    .unwrap();

    let fetched = TcpControlClient::get_segment_desc(server.addr()).unwrap();
    assert_eq!(fetched.name, "tcp-node");

    let reply = TcpControlClient::bootstrap_rdma(
        server.addr(),
        BootstrapDesc {
            local_segment_name: "client".into(),
            local_nic_name: "mlx5_0".into(),
            peer_segment_name: "tcp-node".into(),
            peer_nic_name: "mlx5_0".into(),
            qp_nums: vec![100, 101],
            notify_qp_num: 199,
            reply_msg: String::new(),
        },
    )
    .unwrap();
    assert_eq!(reply.qp_nums, vec![700, 701]);

    TcpControlClient::send_notify(
        server.addr(),
        Notification {
            name: "ping".into(),
            msg: "hello".into(),
        },
    )
    .unwrap();
    assert_eq!(received_notifs.lock().unwrap().len(), 1);
}

#[cfg(feature = "ibverbs")]
#[test]
fn ibv_dynamic_loader_smoke() {
    if let Ok(loader) = magnum::backend::ibv::IbvLoader::load() {
        let _devices = loader.list_device_names().unwrap();
    }
}
