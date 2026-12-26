//! Comprehensive 100-bug regression suite + Linux sysfs/GPU topology discovery tests.
//!
//! Guards every boundary condition, overflow check, rollback path, and invariant
//! uncovered across the 100-bug Quint/adversarial audit and Phase 2 sysfs discovery.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use magnum::backend::sharded_cq::ShardedCqAdapter;
use magnum::backend::sim::{SimRdmaBackend, SimRdmaFabric};
use magnum::backend::{
    BackendCapabilities, MemoryRegSpec, RdmaBackend, RdmaWorkCompletion, RdmaWr, RegisteredMr,
    WcStatus,
};
use magnum::control::{pb, ControlPlane, InMemoryControlFabric};
use magnum::error::{MagnumError, Result};
use magnum::memory::{MemorySpace, SimMemorySpace};
use magnum::protocol::action::EngineAction;
use magnum::protocol::itf::{itf_as_i64, itf_as_u64, ItfTrace};
use magnum::protocol::{ProtocolConfig, ProtocolMachine};
use magnum::quota::DeviceQuota;
use magnum::rail::RailMonitor;
use magnum::segment::{BootstrapDesc, BufferDesc, DeviceDesc, SegmentDesc, SegmentManager};
use magnum::sieve::SieveEndpointStore;
use magnum::topology::{parse_ib_port_rate_gbps, MemEntry, MemType, NicEntry, NicType, Topology};
use magnum::types::{
    Clock, EndpointId, MemoryOptions, MrHandle, NicId, Notification, OpCode, Permission, PostPath,
    RdmaParams, SegmentId, SliceId, TransferRequest, TransferStatus, TransportType, VirtualClock,
    LOCAL_SEGMENT_ID,
};
use magnum::TransferEngine;

// ---------------------------------------------------------------------------
// 1. Phase 2: Linux sysfs + GPU PCIe switch / NUMA topology discovery
// ---------------------------------------------------------------------------

#[test]
fn topology_discover_from_sysfs_multi_numa_pcie_switch_and_gpus() {
    let tmp = tempfile::tempdir().unwrap();
    let sys = tmp.path();

    // NUMA nodes 0 and 1
    std::fs::create_dir_all(sys.join("devices/system/node/node0")).unwrap();
    std::fs::create_dir_all(sys.join("devices/system/node/node1")).unwrap();

    // PCIe hierarchy:
    //   NUMA 0, switch 0000:10:00.0 -> mlx5_0 (0000:11:00.0) & gpu0 (0000:12:00.0)
    //   NUMA 0, switch 0000:20:00.0 -> mlx5_1 (0000:21:00.0)
    //   NUMA 1, switch 0000:80:00.0 -> mlx5_2 (0000:81:00.0) & gpu1 (0000:82:00.0)
    let p_nic0 = sys.join("devices/pci0000:00/0000:10:00.0/0000:11:00.0");
    let p_gpu0 = sys.join("devices/pci0000:00/0000:10:00.0/0000:12:00.0");
    let p_nic1 = sys.join("devices/pci0000:00/0000:20:00.0/0000:21:00.0");
    let p_nic2 = sys.join("devices/pci0000:80/0000:80:00.0/0000:81:00.0");
    let p_gpu1 = sys.join("devices/pci0000:80/0000:80:00.0/0000:82:00.0");
    for p in [&p_nic0, &p_gpu0, &p_nic1, &p_nic2, &p_gpu1] {
        std::fs::create_dir_all(p).unwrap();
    }

    // Write numa_node and uevent for each NIC PCI device
    std::fs::write(p_nic0.join("numa_node"), "0\n").unwrap();
    std::fs::write(p_nic0.join("uevent"), "PCI_SLOT_NAME=0000:11:00.0\n").unwrap();
    std::fs::write(p_nic1.join("numa_node"), "-1\n").unwrap(); // -1 falls back to NUMA 0
    std::fs::write(p_nic1.join("uevent"), "PCI_SLOT_NAME=0000:21:00.0\n").unwrap();
    std::fs::write(p_nic2.join("numa_node"), "1\n").unwrap();
    std::fs::write(p_nic2.join("uevent"), "PCI_SLOT_NAME=0000:81:00.0\n").unwrap();

    // Symlink /sys/bus/pci/devices/<bdf> -> canonical device paths
    let pci_bus = sys.join("bus/pci/devices");
    std::fs::create_dir_all(&pci_bus).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        symlink(&p_nic0, pci_bus.join("0000:11:00.0")).unwrap();
        symlink(&p_gpu0, pci_bus.join("0000:12:00.0")).unwrap();
        symlink(&p_nic1, pci_bus.join("0000:21:00.0")).unwrap();
        symlink(&p_nic2, pci_bus.join("0000:81:00.0")).unwrap();
        symlink(&p_gpu1, pci_bus.join("0000:82:00.0")).unwrap();

        for (ib_name, target, rate) in [
            ("mlx5_0", &p_nic0, "400 Gb/sec (4X NDR)\n"),
            ("mlx5_1", &p_nic1, "200 Gb/sec (4X HDR)\n"),
            ("mlx5_2", &p_nic2, "100 Gb/sec (4X EDR)\n"),
        ] {
            let ib = sys.join("class/infiniband").join(ib_name);
            std::fs::create_dir_all(ib.join("ports/1")).unwrap();
            std::fs::write(ib.join("ports/1/rate"), rate).unwrap();
            symlink(target, ib.join("device")).unwrap();
        }
    }

    let gpus = vec![
        (0, "0000:12:00.0".to_string(), 0),
        (1, "0000:82:00.0".to_string(), 1),
    ];
    let topo = Topology::discover_from_sysfs(sys, &gpus).unwrap();

    assert_eq!(topo.nic_list.len(), 3);
    assert_eq!(topo.nic_list[0].name, "mlx5_0");
    assert_eq!(topo.nic_list[0].bw_gbps, 400);
    assert_eq!(topo.nic_list[0].numa_node, 0);
    assert_eq!(topo.nic_list[1].name, "mlx5_1");
    assert_eq!(topo.nic_list[1].bw_gbps, 200);
    assert_eq!(topo.nic_list[1].numa_node, 0); // -1 normalized to 0
    assert_eq!(topo.nic_list[2].name, "mlx5_2");
    assert_eq!(topo.nic_list[2].bw_gbps, 100);
    assert_eq!(topo.nic_list[2].numa_node, 1);

    // GPU 0 shares PCIe switch with mlx5_0 (tier 0), same NUMA with mlx5_1 (tier 1), cross-NUMA mlx5_2 (tier 2)
    let gpu0 = topo.get_mem_by_name("cuda:0").unwrap();
    assert_eq!(gpu0.mem_type, MemType::Cuda);
    assert_eq!(gpu0.device_list[0], vec![NicId(0)]);
    assert_eq!(gpu0.device_list[1], vec![NicId(1)]);
    assert_eq!(gpu0.device_list[2], vec![NicId(2)]);

    // GPU 1 shares PCIe switch with mlx5_2 (tier 0), no other NUMA-1 NIC (tier 1 empty), NUMA-0 NICs in tier 2
    let gpu1 = topo.get_mem_by_name("cuda:1").unwrap();
    assert_eq!(gpu1.device_list[0], vec![NicId(2)]);
    assert!(gpu1.device_list[1].is_empty());
    assert_eq!(gpu1.device_list[2], vec![NicId(0), NicId(1)]);

    // CPU 0 has mlx5_0 & mlx5_1 in tier 0, mlx5_2 in tier 2
    let cpu0 = topo.get_mem_by_name("cpu:0").unwrap();
    assert_eq!(cpu0.device_list[0], vec![NicId(0), NicId(1)]);
    assert_eq!(cpu0.device_list[2], vec![NicId(2)]);

    assert_eq!(parse_ib_port_rate_gbps("200 Gb/sec (4X HDR)"), Some(200));
    assert_eq!(parse_ib_port_rate_gbps("0 Gb/sec"), None);
    assert_eq!(parse_ib_port_rate_gbps("unknown"), None);
}

#[test]
fn topology_discover_from_empty_sysfs_defaults_to_cpu0() {
    let tmp = tempfile::tempdir().unwrap();
    let topo = Topology::discover_from_sysfs(tmp.path(), &[]).unwrap();
    assert!(topo.nic_list.is_empty());
    assert_eq!(topo.mem_list.len(), 1);
    assert_eq!(topo.mem_list[0].name, "cpu:0");
}

// ---------------------------------------------------------------------------
// 2. Topology::preferred_nics untrusted-input & cross-NUMA filtering
// ---------------------------------------------------------------------------

#[test]
fn topology_preferred_nics_filters_oob_non_rdma_and_cross_numa() {
    let topo = Topology {
        nic_list: vec![
            NicEntry {
                name: "mlx5_0".into(),
                pci_bus_id: "0000:01:00.0".into(),
                nic_type: NicType::Rdma,
                numa_node: 0,
                bw_gbps: 100,
            },
            NicEntry {
                name: "eth0".into(),
                pci_bus_id: "0000:02:00.0".into(),
                nic_type: NicType::Tcp,
                numa_node: 0,
                bw_gbps: 10,
            },
            NicEntry {
                name: "mlx5_1".into(),
                pci_bus_id: "0000:81:00.0".into(),
                nic_type: NicType::Rdma,
                numa_node: 1,
                bw_gbps: 100,
            },
        ],
        mem_list: vec![MemEntry {
            name: "cpu:0".into(),
            pci_bus_id: String::new(),
            mem_type: MemType::Host,
            numa_node: 0,
            // Malicious/stale tier0 contains OOB NicId(99), Tcp NicId(1), cross-NUMA NicId(2), duplicate NicId(0)
            device_list: [
                vec![NicId(99), NicId(1), NicId(2), NicId(0), NicId(0)],
                vec![],
                vec![NicId(2)],
            ],
        }],
    };

    assert_eq!(topo.preferred_nics("cpu:0", false), vec![NicId(0)]);
    assert_eq!(topo.preferred_nics("cpu:0", true), vec![NicId(2), NicId(0)]);
}

// ---------------------------------------------------------------------------
// 3. DeviceQuota regressions (zero-bw, empty candidates, underflow safety)
// ---------------------------------------------------------------------------

#[test]
fn device_quota_boundary_and_underflow_regressions() {
    let mut topo = Topology::synthetic(2, 1, 0); // zero bw_gbps must not produce NaN/Inf
    topo.nic_list[1].bw_gbps = 200;
    let mut quota = DeviceQuota::from_topology(&topo);

    // Empty candidate list returns None cleanly
    assert!(quota.choose_best(4096, &[]).is_none());

    // Zero-bw NIC is clamped and valid
    let chosen = quota.choose_best(4096, &[NicId(0), NicId(1)]).unwrap();
    assert!(chosen == NicId(0) || chosen == NicId(1));

    // Crediting more bytes than debited saturates at 0 (no u128 underflow)
    quota.debit(NicId(0), 1024);
    quota.credit(NicId(0), 4096, Some(0.001));
    assert_eq!(quota.devices()[&NicId(0)].active_bytes(), 0);

    // Unknown NIC debit/credit does not panic
    quota.debit(NicId(99), 512);
    quota.credit(NicId(99), 512, Some(0.001));
}

// ---------------------------------------------------------------------------
// 4. RailMonitor regressions (0-threshold/cooldown clamping, overflow cap, reset)
// ---------------------------------------------------------------------------

#[test]
fn rail_monitor_clamping_backoff_cap_and_recovery() {
    // Zero error_threshold and base_cooldown_ns must be clamped to >= 1
    let mut rail = RailMonitor::new(0, 1_000, 0, 100);
    let pair = (NicId(0), NicId(0));

    // First failure trips immediately (threshold clamped to 1)
    assert!(rail.mark_failed(pair.0, pair.1, 10));
    assert!(!rail.is_available(pair.0, pair.1, 10));

    // Repeated failures must cap cooldown at max_cooldown_ns without u64 overflow
    let mut t = 200u64;
    for _ in 0..70 {
        rail.mark_failed(pair.0, pair.1, t);
        t = t.saturating_add(200);
    }
    let st = &rail.rail_states()[&pair];
    assert!(st.cooldown_ns() <= 100);

    // Cooldown elapses -> rail becomes available and resets error_count
    let after_cooldown = st.resume_at_ns().saturating_add(1);
    assert!(rail.is_available(pair.0, pair.1, after_cooldown));
    assert_eq!(rail.rail_states()[&pair].error_count(), 0);
}

// ---------------------------------------------------------------------------
// 5. SieveEndpointStore regressions (capacity 0 clamp, eviction, hand safety)
// ---------------------------------------------------------------------------

#[test]
fn sieve_endpoint_store_capacity_zero_and_eviction_regressions() {
    let mut store = SieveEndpointStore::new(0);
    assert_eq!(store.capacity(), 1);

    let p0 = PostPath {
        local_nic: NicId(0),
        remote_segment: SegmentId(1),
        remote_nic: NicId(0),
    };
    let p1 = PostPath {
        local_nic: NicId(0),
        remote_segment: SegmentId(2),
        remote_nic: NicId(0),
    };

    assert!(store.insert(p0, EndpointId(1)).is_none());
    assert_eq!(store.get(&p0), Some(EndpointId(1))); // marks visited

    // Inserting p1 into capacity-1 store evicts p0 into waiting_list even after visited bit cleared
    let evicted = store.insert(p1, EndpointId(2));
    assert_eq!(evicted, Some(EndpointId(1)));
    assert!(store.waiting_ids().contains(&EndpointId(1)));
    assert_eq!(store.len(), 1);
    assert_eq!(store.peek(&p1), Some(EndpointId(2)));

    // Explicit remove_by_id moves p1 to waiting_list and keeps hand valid
    assert!(store.remove_by_id(EndpointId(2)));
    assert!(store.is_empty());
    assert!(store.check_invariants().is_ok());
}

// ---------------------------------------------------------------------------
// 6. BufferDesc & SegmentManager regressions (overflow, zero-len, unsorted)
// ---------------------------------------------------------------------------

#[test]
fn buffer_desc_overflow_and_segment_manager_regressions() {
    let zero_buf = BufferDesc {
        addr: 0x1000,
        length: 0,
        location: "cpu:0".into(),
        transports: vec![TransportType::Rdma],
        rkeys: vec![1],
        lkeys: vec![1],
        internal: false,
        mem_type: MemType::Host,
        gdr_registered: false,
    };
    assert!(!zero_buf.contains_range(0x1000, 0));

    let hi_buf = BufferDesc {
        addr: u64::MAX - 16,
        length: 16,
        ..zero_buf.clone()
    };
    assert!(hi_buf.contains_range(u64::MAX - 16, 16));
    assert!(!hi_buf.contains_range(u64::MAX - 8, 16)); // addr + len overflow must return false

    // SegmentDesc::find_buffer works even if buffers were pushed out-of-order
    let mut desc = SegmentDesc::new("node-a", "m1", Topology::synthetic(1, 1, 100), "127.0.0.1:1");
    desc.memory.buffers.push(BufferDesc {
        addr: 0x5000,
        length: 0x1000,
        ..zero_buf.clone()
    });
    desc.memory.buffers.push(BufferDesc {
        addr: 0x1000,
        length: 0x1000,
        ..zero_buf.clone()
    });
    assert!(desc.find_buffer(0x1000, 64).is_some());
    assert!(desc.find_buffer(0x5000, 64).is_some());

    // SegmentManager protects LOCAL_SEGMENT_ID from close_remote
    let mgr = SegmentManager::new(desc);
    assert!(mgr.get(LOCAL_SEGMENT_ID).is_ok());
    assert!(mgr.close_remote(LOCAL_SEGMENT_ID).is_err());
}

// ---------------------------------------------------------------------------
// 7. SimMemorySpace regressions (OOB, overflow, overlapping copy, len==0)
// ---------------------------------------------------------------------------

#[test]
fn sim_memory_space_bounds_overflow_and_overlap_regressions() {
    let mem = SimMemorySpace::new();
    let a = mem.allocate(128).unwrap();
    let data: Vec<u8> = (0..128).map(|i| i as u8).collect();
    mem.write(a, 0, &data).unwrap();

    // Overflow in offset + len
    assert!(mem.read(a, usize::MAX, 16).is_err());
    assert!(mem.write(a, usize::MAX, &[1, 2]).is_err());

    // Zero-length OOB rejected, in-bounds succeeds
    assert!(mem.read(0xdead_beef, 0, 0).is_err());
    assert!(mem.write(0xdead_beef, 0, &[]).is_err());
    assert!(mem.read(a, 0, 0).unwrap().is_empty());
    mem.write(a, 0, &[]).unwrap();

    // Overlapping forward & backward copy_between preserves memmove semantics
    mem.copy_between(a, a + 16, 96).unwrap();
    assert_eq!(mem.read(a + 16, 0, 96).unwrap(), &data[..96]);
    mem.write(a, 0, &data).unwrap();
    mem.copy_between(a + 16, a, 96).unwrap();
    assert_eq!(mem.read(a, 0, 96).unwrap(), &data[16..112]);

    // Unknown free fails cleanly
    assert!(mem.free(0xbad_0000).is_err());
    mem.free(a).unwrap();
}

// ---------------------------------------------------------------------------
// 8. ShardedCqAdapter rollback regression on transient inner.poll_cq error
// ---------------------------------------------------------------------------

struct FailingAfterPopBackend {
    inner: Arc<SimRdmaBackend>,
    fail_poll: AtomicBool,
}

impl RdmaBackend for FailingAfterPopBackend {
    fn devices(&self) -> Vec<DeviceDesc> {
        self.inner.devices()
    }
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            sharded_cq: false,
            gdr: true,
            dmabuf: true,
        }
    }
    fn register_memory(&self, spec: &MemoryRegSpec) -> Result<RegisteredMr> {
        self.inner.register_memory(spec)
    }
    fn unregister_memory(&self, handle: MrHandle) -> Result<()> {
        self.inner.unregister_memory(handle)
    }
    fn create_endpoint_qps(
        &self,
        ep_id: EndpointId,
        local_nic: NicId,
        num_qps: usize,
    ) -> Result<(Vec<u32>, u32)> {
        self.inner.create_endpoint_qps(ep_id, local_nic, num_qps)
    }
    fn connect_endpoint_qps(
        &self,
        ep_id: EndpointId,
        peer_segment: &str,
        peer_nic: &str,
        peer_qp_nums: &[u32],
        peer_notify_qp: u32,
    ) -> Result<()> {
        self.inner
            .connect_endpoint_qps(ep_id, peer_segment, peer_nic, peer_qp_nums, peer_notify_qp)
    }
    fn reset_endpoint_qps(&self, ep_id: EndpointId) -> Result<()> {
        self.inner.reset_endpoint_qps(ep_id)
    }
    fn destroy_endpoint_qps(&self, ep_id: EndpointId) -> Result<()> {
        self.inner.destroy_endpoint_qps(ep_id)
    }
    fn post_rdma(&self, wr: RdmaWr) -> Result<()> {
        self.inner.post_rdma(wr)
    }
    fn poll_cq(
        &self,
        shard_id: Option<usize>,
        max_entries: usize,
    ) -> Result<Vec<RdmaWorkCompletion>> {
        if self.fail_poll.load(Ordering::SeqCst) {
            return Err(MagnumError::Transport("injected poll_cq failure".into()));
        }
        self.inner.poll_cq(shard_id, max_entries)
    }
}

#[test]
fn sharded_cq_adapter_preserves_inbox_on_inner_poll_error() {
    let fabric = SimRdmaFabric::new();
    let topo = Topology::synthetic(1, 1, 100);
    let sim = fabric.attach_node("n0", &topo);
    let mem = sim.memory_space();
    let wrapper = Arc::new(FailingAfterPopBackend {
        inner: Arc::clone(&sim),
        fail_poll: AtomicBool::new(false),
    });
    let adapter = ShardedCqAdapter::new(Arc::clone(&wrapper) as Arc<dyn RdmaBackend>, 2);

    let buf_a = mem.allocate(64).unwrap();
    let buf_b = mem.allocate(64).unwrap();
    let mr_a = adapter
        .register_memory(&MemoryRegSpec::host(buf_a, 64, Permission::GlobalReadWrite))
        .unwrap();
    let mr_b = adapter
        .register_memory(&MemoryRegSpec::host(buf_b, 64, Permission::GlobalReadWrite))
        .unwrap();
    let ep = EndpointId(1);
    let (qps, nqp) = adapter.create_endpoint_qps(ep, NicId(0), 1).unwrap();
    adapter
        .connect_endpoint_qps(ep, "n0", "mlx5_0", &qps, nqp)
        .unwrap();

    // Post a WR tagged for shard 1 (bit 48 = 1)
    let shard1_slice = SliceId((1u64 << 48) | 7);
    adapter
        .post_rdma(RdmaWr {
            shard_id: 1,
            slice_id: shard1_slice,
            ep_id: ep,
            qp_index: 0,
            opcode: OpCode::Write,
            local_nic: NicId(0),
            source_addr: buf_a,
            lkey: mr_a.lkeys[0],
            peer_segment_name: "n0".into(),
            remote_nic: NicId(0),
            target_addr: buf_b,
            rkey: mr_b.rkeys[0],
            length: 64,
        })
        .unwrap();

    // Shard 0 polls first -> routes shard 1's completion into inbox[1]
    assert!(adapter.poll_cq(Some(0), 4).unwrap().is_empty());

    // Now inject an inner poll_cq failure while shard 1 asks for max_entries=4 (more than inbox[1].len()=1)
    wrapper.fail_poll.store(true, Ordering::SeqCst);
    assert!(adapter.poll_cq(Some(1), 4).is_err());

    // Recover inner poll_cq -> shard 1's completion MUST still be preserved in inbox[1]!
    wrapper.fail_poll.store(false, Ordering::SeqCst);
    let wcs = adapter.poll_cq(Some(1), 4).unwrap();
    assert_eq!(wcs.len(), 1);
    assert_eq!(wcs[0].slice_id, shard1_slice);
    assert_eq!(wcs[0].status, WcStatus::Success);
}

// ---------------------------------------------------------------------------
// 9. ProtocolMachine & ITF regressions (queued timeout, cancel, ITF bigint)
// ---------------------------------------------------------------------------

#[test]
fn protocol_machine_queued_timeout_and_batch_lifecycle_regressions() {
    let config = ProtocolConfig {
        slice_timeout_ns: 100,
        ..ProtocolConfig::default()
    };
    let mut pm = ProtocolMachine::new(config);

    let batch_id = pm
        .step(EngineAction::AllocateBatch { max_size: 4 })
        .unwrap()
        .created_batch
        .unwrap();

    let out = pm
        .step(EngineAction::SubmitTransfer {
            batch_id,
            requests: vec![TransferRequest {
                opcode: OpCode::Write,
                source_addr: 0x1000,
                target_id: SegmentId(1),
                target_addr: 0x2000,
                length: 64,
            }],
            notification: None,
            now_ns: 10,
        })
        .unwrap();
    assert_eq!(out.created_slices.len(), 1);
    let slice_id = out.created_slices[0];

    // Advance past slice_timeout_ns while slice is still Queued (never scheduled)
    let _ = pm.step(EngineAction::Tick { now_ns: 500 }).unwrap();
    let _ = pm
        .step(EngineAction::TimeoutSlice {
            slice_id,
            now_ns: 500,
        })
        .unwrap();

    let status = pm.task_status(batch_id, 0).unwrap();
    assert!(
        matches!(status.status, TransferStatus::Failed | TransferStatus::Timeout),
        "expected queued slice timeout to terminate task, got {status:?}"
    );
    pm.step(EngineAction::FreeBatch { batch_id }).unwrap();
    assert!(pm.check_invariants().is_ok());
}

#[test]
fn itf_value_bigint_and_negative_integer_regressions() {
    let raw = r##"{
        "#meta": {"format": "ITF"},
        "vars": ["x", "y"],
        "states": [{
            "#meta": {"index": 0},
            "x": {"#bigint": "42"},
            "y": {"#bigint": "-7"}
        }]
    }"##;
    let trace = ItfTrace::from_json_str(raw).unwrap();
    assert_eq!(trace.states.len(), 1);
    assert_eq!(itf_as_u64(&trace.states[0]["x"]).unwrap(), 42);
    assert!(itf_as_u64(&trace.states[0]["y"]).is_err());
    assert_eq!(itf_as_i64(&trace.states[0]["y"]).unwrap(), -7);
}

// ---------------------------------------------------------------------------
// 10. Protobuf conversion & VirtualClock saturation regressions
// ---------------------------------------------------------------------------

#[test]
fn proto_conv_roundtrip_and_virtual_clock_saturation() {
    let mut seg = SegmentDesc::new(
        "node-1",
        "m-1",
        Topology::synthetic_gpu(1, 1, 1, 200),
        "127.0.0.1:9000",
    );
    seg.memory.devices.push(DeviceDesc {
        name: "mlx5_0".into(),
        lid: 12,
        gid: "fe80:0000:0000:0000:0000:0000:0000:0001".into(),
    });
    seg.add_buffer(BufferDesc {
        addr: 0x4000,
        length: 0x1000,
        location: "cuda:0".into(),
        transports: vec![TransportType::Rdma],
        rkeys: vec![0xabcd],
        lkeys: vec![0x1234],
        internal: false,
        mem_type: MemType::Cuda,
        gdr_registered: true,
    });

    let wire: pb::SegmentDescMsg = (&seg).into();
    let decoded: SegmentDesc = SegmentDesc::try_from(wire).unwrap();
    assert_eq!(decoded.name, seg.name);
    assert_eq!(decoded.memory.devices, seg.memory.devices);
    assert_eq!(decoded.memory.buffers.len(), 1);
    assert_eq!(decoded.memory.buffers[0].mem_type, MemType::Cuda);
    assert!(decoded.memory.buffers[0].gdr_registered);
    // lkeys are local-only and must not be transmitted over the wire
    assert!(decoded.memory.buffers[0].lkeys.is_empty());

    let boot = BootstrapDesc {
        local_segment_name: "node-1".into(),
        local_nic_name: "mlx5_0".into(),
        peer_segment_name: "node-2".into(),
        peer_nic_name: "mlx5_0".into(),
        qp_nums: vec![10, 11],
        notify_qp_num: 12,
        reply_msg: String::new(),
    };
    let wire_boot: pb::BootstrapDescMsg = boot.clone().into();
    let dec_boot: BootstrapDesc = wire_boot.into();
    assert_eq!(dec_boot, boot);

    // VirtualClock saturates at u64::MAX instead of wrapping around
    let clock = VirtualClock::new(u64::MAX - 10);
    clock.advance(100);
    assert_eq!(clock.now_ns(), u64::MAX);
}

// ---------------------------------------------------------------------------
// 11. TransferEngine & InMemoryControlNode bounded notification channel
// ---------------------------------------------------------------------------

#[test]
fn transfer_engine_notification_queue_is_bounded_and_errors_cleanly() {
    let rdma_fabric = SimRdmaFabric::new();
    let ctrl_fabric = InMemoryControlFabric::new();
    let clock = Arc::new(VirtualClock::new(0));
    let topo = Topology::synthetic(1, 1, 100);

    let backend = rdma_fabric.attach_node("n0", &topo);
    let ctrl_n0 = ctrl_fabric.attach_node("sim://n0:9000");
    let ctrl_sender = ctrl_fabric.attach_node("sim://sender:9001");

    let engine = TransferEngine::builder(
        "n0",
        topo,
        backend.memory_space(),
        backend,
        ctrl_n0,
    )
    .params(RdmaParams::default())
    .clock(clock)
    .build()
    .unwrap();

    // Zero-length local registration rejected cleanly
    assert!(engine
        .register_local_memory(0x1000, 0, MemoryOptions::default())
        .is_err());

    // Flooding notifications never grows unboundedly (bounded sync channel drops excess cleanly)
    for i in 0..2000 {
        let _ = ctrl_sender.send_notify(
            "sim://n0:9000",
            Notification {
                name: format!("n{i}"),
                msg: "ping".into(),
            },
        );
    }
    let drained = engine.receive_notifications().unwrap();
    assert!(!drained.is_empty());
    assert!(drained.len() <= 1024);
}
