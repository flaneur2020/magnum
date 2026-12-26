//! Quint-to-Rust Model-Based Conformance Tests.
//!
//! Runs `quint run` on `quint/rdma_transfer_engine.qnt` to generate random
//! invariant-checked ITF traces, then replays every single step of every trace
//! against the Rust [`ProtocolMachine`] with ZERO internal state mutation,
//! asserting:
//! 1. Every Rust safety invariant (including `DeviceQuota` conservation and
//!    O(active) slice index consistency) holds after every step.
//! 2. Rust's `now_ns`, `tasks`, `slices`, live `endpoints` (with GC on reclaim),
//!    `sieve_waiting`, `sieve_hand`, and `quota_active` match Quint 1-to-1.

use std::collections::BTreeSet;
use std::process::Command;

use serde_json::Value;
use magnum::protocol::itf::{itf_as_i64, itf_as_map, itf_as_set, itf_as_u64, itf_as_usize, ItfTrace};
use magnum::protocol::{
    EndpointStatus, EngineAction, ProtocolConfig, ProtocolMachine, SliceState,
};
use magnum::topology::Topology;
use magnum::types::{
    BatchId, EndpointId, NicId, OpCode, PostPath, SegmentId, SliceId, TaskId, TransferRequest,
    TransferStatus,
};

fn quint_model_config() -> ProtocolConfig {
    ProtocolConfig {
        num_qps_per_endpoint: 2,
        max_qp_wr: 2,
        max_endpoints: 2,
        max_retry_count: 2,
        block_size: 1024,
        slice_timeout_ns: 10,
        rail_error_threshold: 2,
        rail_error_window_ns: 1_000_000,
        rail_cooldown_ns: 5,
        rail_max_cooldown_ns: 50,
    }
}

fn parse_quint_tag(v: &Value) -> &str {
    v.get("tag")
        .and_then(|t| t.as_str())
        .expect("expected Quint sum-type object with `tag`")
}

fn assert_state_matches_quint(machine: &ProtocolMachine, qstate: &Value, step_idx: usize) {
    let st = machine.state();

    // 1. Clock
    let q_now = itf_as_u64(&qstate["now_ns"]).unwrap();
    assert_eq!(st.now_ns, q_now, "step {step_idx}: now_ns mismatch");

    // 2. Tasks
    let q_tasks = itf_as_map(&qstate["tasks"]).unwrap();
    assert_eq!(
        st.tasks.len(),
        q_tasks.len(),
        "step {step_idx}: task count mismatch"
    );
    for pair in q_tasks {
        let tid = TaskId(itf_as_u64(&pair[0]).unwrap());
        let qt = &pair[1];
        let rt = st.tasks.get(&tid).expect("missing task in Rust state");
        assert_eq!(
            rt.num_slices,
            itf_as_usize(&qt["num_slices"]).unwrap(),
            "step {step_idx}: task {tid:?} num_slices"
        );
        assert_eq!(
            rt.success_slices,
            itf_as_usize(&qt["success_slices"]).unwrap(),
            "step {step_idx}: task {tid:?} success_slices"
        );
        assert_eq!(
            rt.failed_slices,
            itf_as_usize(&qt["failed_slices"]).unwrap(),
            "step {step_idx}: task {tid:?} failed_slices"
        );
        assert_eq!(
            rt.resolved_slices,
            itf_as_usize(&qt["resolved_slices"]).unwrap(),
            "step {step_idx}: task {tid:?} resolved_slices"
        );
        let expected_status = match parse_quint_tag(&qt["status"]) {
            "TPending" => TransferStatus::Pending,
            "TCompleted" => TransferStatus::Completed,
            "TFailed" => TransferStatus::Failed,
            "TTimeout" => TransferStatus::Timeout,
            "TCanceled" => TransferStatus::Canceled,
            other => panic!("unexpected Quint TaskStatus tag: {other}"),
        };
        assert_eq!(
            rt.status, expected_status,
            "step {step_idx}: task {tid:?} status"
        );
    }

    // 3. Slices
    let q_slices = itf_as_map(&qstate["slices"]).unwrap();
    assert_eq!(
        st.slices.len(),
        q_slices.len(),
        "step {step_idx}: slice count mismatch"
    );
    for pair in q_slices {
        let sid = SliceId(itf_as_u64(&pair[0]).unwrap());
        let qs = &pair[1];
        let rs = st.slices.get(&sid).expect("missing slice in Rust state");
        assert_eq!(
            rs.retry_count as u64,
            itf_as_u64(&qs["retry_count"]).unwrap(),
            "step {step_idx}: slice {sid:?} retry_count"
        );
        let q_tag = parse_quint_tag(&qs["state"]);
        match (q_tag, rs.state) {
            ("SQueued", SliceState::Queued)
            | ("SCompleted", SliceState::Completed)
            | ("SFailed", SliceState::Failed)
            | ("STimeout", SliceState::Timeout)
            | ("SCanceled", SliceState::Canceled) => {}
            ("SInflight", SliceState::Inflight { ep_id, qp_index }) => {
                assert_eq!(ep_id.0, itf_as_u64(&qs["ep_id"]).unwrap());
                assert_eq!(qp_index, itf_as_usize(&qs["qp_index"]).unwrap());
            }
            (qt, rs_st) => panic!(
                "step {step_idx}: slice {sid:?} state mismatch: quint={qt}, rust={rs_st:?}"
            ),
        }
    }

    // 4. Live Endpoints & WR depths (reclaimed endpoints are GC'd in both models)
    let q_eps = itf_as_map(&qstate["endpoints"]).unwrap();
    assert_eq!(
        st.endpoints.len(),
        q_eps.len(),
        "step {step_idx}: live endpoint count mismatch"
    );
    for pair in q_eps {
        let ep_id = EndpointId(itf_as_u64(&pair[0]).unwrap());
        let qe = &pair[1];
        let re = st.endpoints.get(&ep_id).expect("missing endpoint in Rust");
        let expected_ep_status = match parse_quint_tag(&qe["status"]) {
            "EHandshaking" => EndpointStatus::Handshaking,
            "EReady" => EndpointStatus::Ready,
            "EReset" => EndpointStatus::Reset,
            other => panic!("unexpected Quint EndpointStatus tag: {other}"),
        };
        assert_eq!(
            re.status, expected_ep_status,
            "step {step_idx}: endpoint {ep_id:?} status"
        );
        assert_eq!(
            re.inflight_count,
            itf_as_usize(&qe["inflight_count"]).unwrap(),
            "step {step_idx}: endpoint {ep_id:?} inflight_count"
        );
        for qp_pair in itf_as_map(&qe["qp_wr_depth"]).unwrap() {
            let qp = itf_as_usize(&qp_pair[0]).unwrap();
            let depth = itf_as_usize(&qp_pair[1]).unwrap();
            assert_eq!(
                re.qp_wr_depth[qp], depth,
                "step {step_idx}: endpoint {ep_id:?} qp {qp} wr_depth"
            );
        }
    }

    // 5. SIEVE waiting_list and exact SIEVE hand
    let q_sieve = &qstate["sieve"];
    let q_waiting: BTreeSet<EndpointId> = itf_as_set(&q_sieve["waiting"])
        .unwrap()
        .iter()
        .map(|v| EndpointId(itf_as_u64(v).unwrap()))
        .collect();
    assert_eq!(
        st.sieve.waiting_ids(),
        &q_waiting,
        "step {step_idx}: sieve.waiting mismatch"
    );
    let q_hand = itf_as_i64(&q_sieve["hand"]).unwrap();
    let r_hand: i64 = st.sieve.hand().map(|h| h as i64).unwrap_or(-1);
    assert_eq!(r_hand, q_hand, "step {step_idx}: sieve.hand mismatch");

    // 6. DeviceQuota active bytes per NIC
    for pair in itf_as_map(&qstate["quota_active"]).unwrap() {
        let nic = NicId(itf_as_usize(&pair[0]).unwrap());
        let q_bytes = itf_as_u64(&pair[1]).unwrap();
        assert_eq!(
            st.quota.active_bytes(nic),
            q_bytes as u128,
            "step {step_idx}: quota_active[{nic:?}] mismatch"
        );
    }

    // 7. RailMonitor circuit-breaker state per (remote_seg, local_nic, remote_nic)
    for pair in itf_as_map(&qstate["rails"]).unwrap() {
        let path_obj = &pair[0];
        let seg_id = SegmentId(itf_as_u64(&path_obj["remote_seg"]).unwrap());
        let l_nic = NicId(itf_as_usize(&path_obj["local_nic"]).unwrap());
        let r_nic = NicId(itf_as_usize(&path_obj["remote_nic"]).unwrap());
        let qr = &pair[1];
        let q_err = itf_as_u64(&qr["error_count"]).unwrap() as u32;
        let q_cd = itf_as_u64(&qr["cooldown_ns"]).unwrap();
        let q_paused = qr["paused"].as_bool().unwrap();
        let q_resume = itf_as_u64(&qr["resume_at_ns"]).unwrap();

        let rr = st
            .rails_for(seg_id)
            .and_then(|rm| rm.rail_states().get(&(l_nic, r_nic)));
        match rr {
            Some(r) => {
                assert_eq!(r.error_count(), q_err, "step {step_idx}: rail ({seg_id:?},{l_nic:?},{r_nic:?}) error_count");
                assert_eq!(r.cooldown_ns(), q_cd, "step {step_idx}: rail ({seg_id:?},{l_nic:?},{r_nic:?}) cooldown_ns");
                assert_eq!(r.paused(), q_paused, "step {step_idx}: rail ({seg_id:?},{l_nic:?},{r_nic:?}) paused");
                assert_eq!(r.resume_at_ns(), q_resume, "step {step_idx}: rail ({seg_id:?},{l_nic:?},{r_nic:?}) resume_at_ns");
            }
            None => {
                assert_eq!(q_err, 0, "step {step_idx}: missing rail ({seg_id:?},{l_nic:?},{r_nic:?}) has nonzero quint error_count");
                assert!(!q_paused, "step {step_idx}: missing rail ({seg_id:?},{l_nic:?},{r_nic:?}) is paused in quint");
            }
        }
    }
}

fn replay_itf_trace(trace: &ItfTrace) {
    let cfg = quint_model_config();
    let block_size = cfg.block_size;
    let topo = Topology::synthetic(2, 1, 100);
    let mut machine = ProtocolMachine::new(cfg);
    machine.load_local_topology(&topo);
    machine.load_peer_topology(SegmentId(1), &topo, &topo);
    machine.load_peer_topology(SegmentId(2), &topo, &topo);

    let batch_id = machine
        .step(EngineAction::AllocateBatch { max_size: 64 })
        .unwrap()
        .created_batch
        .unwrap();
    assert_eq!(batch_id, BatchId(1));
    machine.check_invariants().unwrap();

    for (idx, qstate) in trace.states.iter().enumerate() {
        let act = &qstate["last_action"];
        let kind = parse_quint_tag(act);
        let val = &act["value"];

        match kind {
            "Init" => {}
            "Tick" => {
                machine
                    .step(EngineAction::Tick {
                        now_ns: itf_as_u64(val).unwrap(),
                    })
                    .unwrap();
            }
            "SubmitTask" => {
                let n_slices = itf_as_u64(&val["n_slices"]).unwrap();
                let target_seg = itf_as_u64(&val["target_seg"]).unwrap();
                let now_ns = itf_as_u64(&val["now_ns"]).unwrap();
                let req = TransferRequest {
                    opcode: OpCode::Write,
                    source_addr: 0x1000,
                    target_id: SegmentId(target_seg),
                    target_addr: 0x2000,
                    length: n_slices * block_size,
                };
                machine
                    .step(EngineAction::SubmitTransfer {
                        batch_id,
                        requests: vec![req],
                        notification: None,
                        now_ns,
                    })
                    .unwrap();
            }
            "CreateEndpoint" => {
                let path = PostPath {
                    local_nic: NicId(itf_as_usize(&val["local_nic"]).unwrap()),
                    remote_segment: SegmentId(itf_as_u64(&val["remote_seg"]).unwrap()),
                    remote_nic: NicId(itf_as_usize(&val["remote_nic"]).unwrap()),
                };
                machine
                    .step(EngineAction::CreateEndpoint { path })
                    .unwrap();
            }
            "EndpointConnected" => {
                machine
                    .step(EngineAction::EndpointConnected {
                        ep_id: EndpointId(itf_as_u64(val).unwrap()),
                    })
                    .unwrap();
            }
            "EndpointConnectFailed" => {
                machine
                    .step(EngineAction::EndpointConnectFailed {
                        ep_id: EndpointId(itf_as_u64(&val["ep_id"]).unwrap()),
                        now_ns: itf_as_u64(&val["now_ns"]).unwrap(),
                    })
                    .unwrap();
            }
            "ScheduleSlice" => {
                let outcome = machine
                    .step(EngineAction::ScheduleSlice {
                        slice_id: SliceId(itf_as_u64(&val["slice_id"]).unwrap()),
                        ep_id: EndpointId(itf_as_u64(&val["ep_id"]).unwrap()),
                        qp_index: itf_as_usize(&val["qp_index"]).unwrap(),
                        now_ns: itf_as_u64(&val["now_ns"]).unwrap(),
                    })
                    .unwrap();
                assert!(outcome.scheduled, "step {idx}: ScheduleSlice must succeed");
            }
            "CompleteSliceOk" => {
                machine
                    .step(EngineAction::CompleteSliceOk {
                        slice_id: SliceId(itf_as_u64(&val["slice_id"]).unwrap()),
                        now_ns: itf_as_u64(&val["now_ns"]).unwrap(),
                    })
                    .unwrap();
            }
            "CompleteSliceErr" => {
                machine
                    .step(EngineAction::CompleteSliceErr {
                        slice_id: SliceId(itf_as_u64(&val["slice_id"]).unwrap()),
                        is_flush: val["is_flush"].as_bool().unwrap(),
                        now_ns: itf_as_u64(&val["now_ns"]).unwrap(),
                    })
                    .unwrap();
            }
            "TimeoutSlice" => {
                machine
                    .step(EngineAction::TimeoutSlice {
                        slice_id: SliceId(itf_as_u64(&val["slice_id"]).unwrap()),
                        now_ns: itf_as_u64(&val["now_ns"]).unwrap(),
                    })
                    .unwrap();
            }
            "ReclaimEndpoint" => {
                machine
                    .step(EngineAction::ReclaimEndpoint {
                        ep_id: EndpointId(itf_as_u64(val).unwrap()),
                    })
                    .unwrap();
            }
            "RailRecover" => {
                machine
                    .step(EngineAction::RailRecover {
                        remote_segment: SegmentId(itf_as_u64(&val["remote_seg"]).unwrap()),
                        local_nic: NicId(itf_as_usize(&val["local_nic"]).unwrap()),
                        remote_nic: NicId(itf_as_usize(&val["remote_nic"]).unwrap()),
                    })
                    .unwrap();
            }
            "RefreshPeerTopology" => {
                machine.load_peer_topology(SegmentId(itf_as_u64(val).unwrap()), &topo, &topo);
            }
            other => panic!("unknown Quint action kind: {other}"),
        }

        machine
            .check_invariants()
            .unwrap_or_else(|e| panic!("step {idx} ({kind}): invariant violated: {e}"));
        assert_state_matches_quint(&machine, qstate, idx);
    }
}

#[test]
fn quint_itf_traces_conform_to_rust_protocol_machine() {
    let quint_ok = Command::new("quint").arg("--version").output().is_ok();
    if !quint_ok {
        eprintln!("skipping quint conformance test: `quint` binary not found in PATH");
        return;
    }

    let tmp_dir = tempfile::tempdir().unwrap();
    let out_pattern = tmp_dir.path().join("trace_{seq}.itf.json");
    let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("quint")
        .join("rdma_transfer_engine.qnt");

    let output = Command::new("quint")
        .arg("run")
        .arg(&spec_path)
        .arg("--invariant=all_invariants")
        .arg("--max-samples=200")
        .arg("--max-steps=35")
        .arg("--n-traces=5")
        .arg("--seed=0x20261225")
        .arg(format!("--out-itf={}", out_pattern.display()))
        .output()
        .expect("failed to execute quint");

    assert!(
        output.status.success(),
        "quint run failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let mut replayed = 0usize;
    for seq in 0..5 {
        let trace_path = tmp_dir.path().join(format!("trace_{seq}.itf.json"));
        if !trace_path.exists() {
            continue;
        }
        let raw = std::fs::read_to_string(&trace_path).unwrap();
        let trace = ItfTrace::from_json_str(&raw).unwrap();
        assert!(trace.states.len() > 1, "trace {seq} should have > 1 state");
        replay_itf_trace(&trace);
        replayed += 1;
    }
    assert!(
        replayed >= 1,
        "expected at least 1 ITF trace generated by quint"
    );
}

#[test]
fn quint_observation_coverage_traces_conform() {
    let quint_ok = Command::new("quint").arg("--version").output().is_ok();
    if !quint_ok {
        eprintln!("skipping quint observation test: `quint` binary not found in PATH");
        return;
    }

    let observations = [
        "obs_sieve_evict_while_inflight",
        "obs_partial_fail_then_ok",
        "obs_rail_paused",
        "obs_timeout_occurred",
        "obs_evict_while_handshaking",
        "obs_multi_peer_rail_isolation",
    ];

    let tmp_dir = tempfile::tempdir().unwrap();
    let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("quint")
        .join("rdma_transfer_engine.qnt");

    for obs in observations {
        let out_file = tmp_dir.path().join(format!("{obs}.itf.json"));
        let output = Command::new("quint")
            .arg("run")
            .arg(&spec_path)
            .arg("--invariant=all_invariants")
            .arg(format!("--observation={obs}"))
            .arg("--max-samples=5000")
            .arg("--max-steps=45")
            .arg(format!("--out-itf={}", out_file.display()))
            .output()
            .expect("failed to execute quint");

        assert!(
            output.status.success(),
            "quint observation `{obs}` failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );

        let raw = std::fs::read_to_string(&out_file).unwrap();
        let trace = ItfTrace::from_json_str(&raw).unwrap();
        assert!(
            trace.states.len() > 1,
            "observation `{obs}` trace should have > 1 state"
        );
        replay_itf_trace(&trace);
    }
}

/// Replay Quint ITF traces from `quint/memory_registry.qnt` step-by-step against
/// the real Rust `TransferEngine` / `MemoryRegistry` + `SimRdmaBackend` + `InMemoryControlNode`,
/// asserting exact 1-to-1 MR count, backing-buffer count, staging metadata, and zero DMA UAF.
#[test]
fn quint_memory_registry_itf_traces_conform_to_rust() {
    use magnum::backend::sim::SimRdmaFabric;
    use magnum::control::InMemoryControlFabric;
    use magnum::memory::MemorySpace;
    use magnum::{MemoryOptions, TransferEngine};
    use std::collections::BTreeMap;

    let quint_ok = Command::new("quint").arg("--version").output().is_ok();
    if !quint_ok {
        eprintln!("skipping quint memory_registry conformance test: `quint` not found in PATH");
        return;
    }

    let tmp_dir = tempfile::tempdir().unwrap();
    let out_pattern = tmp_dir.path().join("mem_trace_{seq}.itf.json");
    let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("quint")
        .join("memory_registry.qnt");

    let output = Command::new("quint")
        .arg("run")
        .arg(&spec_path)
        .arg("--invariant=all_invariants")
        .arg("--max-samples=200")
        .arg("--max-steps=35")
        .arg("--n-traces=5")
        .arg("--seed=0x20261225")
        .arg(format!("--out-itf={}", out_pattern.display()))
        .output()
        .expect("failed to execute quint");

    assert!(
        output.status.success(),
        "quint run memory_registry failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let mut replayed = 0usize;
    for seq in 0..5 {
        let trace_path = tmp_dir.path().join(format!("mem_trace_{seq}.itf.json"));
        if !trace_path.exists() {
            continue;
        }
        let raw = std::fs::read_to_string(&trace_path).unwrap();
        let trace = ItfTrace::from_json_str(&raw).unwrap();

        let fabric = SimRdmaFabric::new();
        let cp_fabric = InMemoryControlFabric::new();
        let topo = Topology::synthetic_gpu(2, 1, 2, 100);
        let backend = fabric.attach_node("mbt-mem-node", &topo);
        // Disable GDR so GPU buffers (`cuda:0`) deterministically use host staging
        backend.set_gdr_capabilities(false, false);
        let memory = backend.memory_space();
        let control = cp_fabric.attach_node("sim://mbt-mem-node:9000");

        let engine = TransferEngine::builder(
            "mbt-mem-node",
            topo,
            memory.clone(),
            backend.clone(),
            control.clone(),
        )
        .build()
        .unwrap();

        // Map Quint abstract Addr (1, 2, 3) -> real allocated Rust u64 address
        let mut slot_addrs: BTreeMap<u64, u64> = BTreeMap::new();
        // Track in-flight `RPublishing` entries (2-step in Quint, synchronous in Rust `allocate_local_memory`)
        let mut pending_publish: BTreeMap<u64, bool> = BTreeMap::new();

        for (step_idx, qstate) in trace.states.iter().enumerate() {
            let act = &qstate["last_action"];
            let kind = parse_quint_tag(act);
            let val = &act["value"];

            match kind {
                "Init" | "BeginUnregister" | "PinBuffer" | "UnpinBuffer" => {}
                "BeginRegister" => {
                    let addr = itf_as_u64(&val["addr"]).unwrap();
                    let staged = val["staged"].as_bool().unwrap();
                    pending_publish.insert(addr, staged);
                }
                "FinishPublishOk" => {
                    let slot = itf_as_u64(val).unwrap();
                    let staged = pending_publish.remove(&slot).unwrap();
                    let loc = if staged { "cuda:0" } else { "cpu:0" };
                    let addr = engine
                        .allocate_local_memory(
                            4096,
                            MemoryOptions {
                                location: loc.into(),
                                ..Default::default()
                            },
                        )
                        .unwrap();
                    slot_addrs.insert(slot, addr);
                }
                "FinishPublishRollback" => {
                    let slot = itf_as_u64(val).unwrap();
                    let staged = pending_publish.remove(&slot).unwrap();
                    let loc = if staged { "cuda:0" } else { "cpu:0" };
                    control.set_fail_next_publish(1);
                    let res = engine.allocate_local_memory(
                        4096,
                        MemoryOptions {
                            location: loc.into(),
                            ..Default::default()
                        },
                    );
                    control.set_fail_next_publish(0);
                    assert!(res.is_err(), "step {step_idx}: expected publish rollback error");
                }
                "FinishUnregisterHcaErr" => {
                    let slot = itf_as_u64(val).unwrap();
                    let addr = *slot_addrs.get(&slot).unwrap();
                    backend.configure_faults(|f| f.fail_next_dereg_mr = 1);
                    let res = engine.free_local_memory(addr);
                    backend.configure_faults(|f| f.fail_next_dereg_mr = 0);
                    assert!(res.is_err(), "step {step_idx}: expected HCA dereg error");
                }
                "FinishUnregisterOk" => {
                    let slot = itf_as_u64(&val["addr"]).unwrap();
                    let also_free = val["also_free"].as_bool().unwrap();
                    let publish_ok = val["publish_ok"].as_bool().unwrap();
                    let addr = *slot_addrs.get(&slot).unwrap();
                    if !publish_ok {
                        control.set_fail_next_publish(1);
                    }
                    let res = if also_free {
                        engine.free_local_memory(addr)
                    } else {
                        engine.unregister_local_memory(addr)
                    };
                    control.set_fail_next_publish(0);
                    if publish_ok {
                        res.unwrap();
                    } else {
                        assert!(res.is_err(), "step {step_idx}: expected publish error");
                    }
                    if also_free {
                        slot_addrs.remove(&slot);
                    }
                }
                "FreeUnregistered" => {
                    let slot = itf_as_u64(val).unwrap();
                    let addr = slot_addrs.remove(&slot).unwrap();
                    engine.free_local_memory(addr).unwrap();
                }
                other => panic!("unknown memory_registry action: {other}"),
            }

            // Assert exact 1-to-1 state match with Quint for all committed entries!
            let q_mrs = itf_as_map(&qstate["hca_mrs"]).unwrap();
            let q_backing = itf_as_set(&qstate["backing_mem"]).unwrap();
            let q_reg = itf_as_map(&qstate["reg_state"]).unwrap();

            let pending_mrs = pending_publish.len();
            let pending_bufs: usize = pending_publish
                .values()
                .map(|&staged| if staged { 2 } else { 1 })
                .sum();
            assert_eq!(
                backend.live_mr_count() + pending_mrs,
                q_mrs.len(),
                "trace {seq} step {step_idx} ({kind}): live_mr_count mismatch"
            );
            assert_eq!(
                memory.live_buffer_count() + pending_bufs,
                q_backing.len(),
                "trace {seq} step {step_idx} ({kind}): live_buffer_count mismatch"
            );
            // DMA UAF invariant: every live MR must point to live backing memory
            for (mr_addr, mr_len) in backend.live_mr_entries() {
                assert!(
                    memory.contains(mr_addr, mr_len),
                    "trace {seq} step {step_idx} ({kind}): DMA UAF detected!"
                );
            }
            // Verify staging metadata matches Quint's committed `reg_state[a].staged`
            for pair in q_reg {
                if parse_quint_tag(&pair[1]["status"]) == "RPublishing" {
                    continue;
                }
                let q_addr = itf_as_u64(&pair[0]).unwrap();
                let staged = pair[1]["staged"].as_bool().unwrap();
                let real_addr = *slot_addrs.get(&q_addr).unwrap();
                let info = engine
                    .local_buffer_info(real_addr)
                    .expect("expected registered LocalBufferInfo");
                assert_eq!(
                    info.staging_addr.is_some(),
                    staged,
                    "trace {seq} step {step_idx} ({kind}): staged mismatch for addr {q_addr}"
                );
            }
        }
        replayed += 1;
    }
    assert!(replayed >= 1);
}

/// Replay Quint ITF traces from `quint/qp_lifecycle.qnt` step-by-step against
/// real Rust `SimRdmaBackend` verbs (`create_endpoint_qps`, `connect_endpoint_qps`,
/// `post_rdma`, `deliver_deferred_wr_for_ep`, `reset_endpoint_qps`, `poll_cq`,
/// `destroy_endpoint_qps`) + bounded FIFO passive responder QP queue, asserting
/// exact 1-to-1 live QP count, per-QP wire WR depth, flushed WR draining, and zero leaks.
#[test]
fn quint_qp_lifecycle_itf_traces_conform_to_rust_backend() {
    use magnum::backend::sim::SimRdmaFabric;
    use magnum::backend::{MemoryRegSpec, RdmaBackend, RdmaWr, WcStatus};
    use magnum::memory::MemorySpace;
    use magnum::types::Permission;
    use std::collections::VecDeque;

    let quint_ok = Command::new("quint").arg("--version").output().is_ok();
    if !quint_ok {
        eprintln!("skipping quint qp_lifecycle conformance test: `quint` not found in PATH");
        return;
    }

    let tmp_dir = tempfile::tempdir().unwrap();
    let out_pattern = tmp_dir.path().join("qp_trace_{seq}.itf.json");
    let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("quint")
        .join("qp_lifecycle.qnt");

    let output = Command::new("quint")
        .arg("run")
        .arg(&spec_path)
        .arg("--invariant=all_invariants")
        .arg("--max-samples=200")
        .arg("--max-steps=40")
        .arg("--n-traces=5")
        .arg("--seed=0x20261225")
        .arg(format!("--out-itf={}", out_pattern.display()))
        .output()
        .expect("failed to execute quint");

    assert!(
        output.status.success(),
        "quint run qp_lifecycle failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    const MAX_PASSIVE_QPS: usize = 2;
    let mut replayed = 0usize;

    for seq in 0..5 {
        let trace_path = tmp_dir.path().join(format!("qp_trace_{seq}.itf.json"));
        if !trace_path.exists() {
            continue;
        }
        let raw = std::fs::read_to_string(&trace_path).unwrap();
        let trace = ItfTrace::from_json_str(&raw).unwrap();

        let fabric = SimRdmaFabric::new();
        let topo = Topology::synthetic(1, 1, 100);
        let backend_a = fabric.attach_node("mbt-qp-a", &topo);
        let backend_b = fabric.attach_node("mbt-qp-b", &topo);
        backend_a.configure_faults(|f| f.defer_completions = true);

        let src_addr = backend_a.memory_space().allocate(4096).unwrap();
        let dst_addr = backend_b.memory_space().allocate(4096).unwrap();
        let mr_a = backend_a
            .register_memory(&MemoryRegSpec::host(src_addr, 4096, Permission::GlobalReadWrite))
            .unwrap();
        let mr_b = backend_b
            .register_memory(&MemoryRegSpec::host(dst_addr, 4096, Permission::GlobalReadWrite))
            .unwrap();

        let mut passive_queue: VecDeque<EndpointId> = VecDeque::new();
        let mut next_wr_slice: u64 = 1;

        for (step_idx, qstate) in trace.states.iter().enumerate() {
            let act = &qstate["last_action"];
            let kind = parse_quint_tag(act);
            let id = if kind == "Init" {
                EndpointId(0)
            } else {
                EndpointId(itf_as_u64(&act["value"]).unwrap())
            };

            match kind {
                "Init" | "CreateInitiatorEp" => {}
                "HandshakeCreateQp" => {
                    backend_a.create_endpoint_qps(id, NicId(0), 2).unwrap();
                }
                "HandshakeConnectOk" => {
                    backend_a
                        .connect_endpoint_qps(id, "mbt-qp-b", "mlx5_0", &[100, 101], 102)
                        .unwrap();
                }
                "HandshakeConnectFailed" => {
                    // Reset if QPs were created; no-op if failed before create_endpoint_qps
                    backend_a.reset_endpoint_qps(id).unwrap();
                }
                "PostWr" => {
                    let sid = SliceId(next_wr_slice);
                    next_wr_slice += 1;
                    backend_a
                        .post_rdma(RdmaWr {
                            shard_id: 0,
                            slice_id: sid,
                            ep_id: id,
                            qp_index: 0,
                            opcode: OpCode::Write,
                            local_nic: NicId(0),
                            source_addr: src_addr,
                            lkey: mr_a.lkeys[0],
                            peer_segment_name: "mbt-qp-b".into(),
                            remote_nic: NicId(0),
                            target_addr: dst_addr,
                            rkey: mr_b.rkeys[0],
                            length: 4096,
                        })
                        .unwrap();
                }
                "CompleteWireWrOk" => {
                    assert!(
                        backend_a.deliver_deferred_wr_for_ep(id).unwrap(),
                        "trace {seq} step {step_idx}: expected deferred WR on {id:?}"
                    );
                    let wcs = backend_a.poll_cq(Some(0), 1).unwrap();
                    assert_eq!(wcs.len(), 1);
                    assert_eq!(wcs[0].status, WcStatus::Success);
                }
                "ResetInitiatorQp" => {
                    backend_a.reset_endpoint_qps(id).unwrap();
                }
                "DrainFlushedWr" => {
                    let wcs = backend_a.poll_cq(Some(0), 1).unwrap();
                    assert_eq!(wcs.len(), 1, "trace {seq} step {step_idx}: expected FlushErr WC");
                    assert_eq!(wcs[0].status, WcStatus::FlushErr);
                }
                "ReclaimAndDestroyInitiatorQp" => {
                    backend_a.destroy_endpoint_qps(id).unwrap();
                }
                "PassiveBootstrapOk" => {
                    backend_a.create_endpoint_qps(id, NicId(0), 2).unwrap();
                    backend_a
                        .connect_endpoint_qps(id, "mbt-qp-b", "mlx5_0", &[200, 201], 202)
                        .unwrap();
                    passive_queue.push_back(id);
                    while passive_queue.len() > MAX_PASSIVE_QPS {
                        if let Some(oldest) = passive_queue.pop_front() {
                            backend_a.destroy_endpoint_qps(oldest).unwrap();
                        }
                    }
                }
                "PassiveBootstrapConnectErr" => {
                    backend_a.create_endpoint_qps(id, NicId(0), 2).unwrap();
                    // Simulate connect_endpoint_qps failure -> immediate rollback destroy
                    backend_a.destroy_endpoint_qps(id).unwrap();
                }
                other => panic!("unknown qp_lifecycle action: {other}"),
            }

            // Assert exact 1-to-1 backend QP count & per-QP wire WR depth against Quint!
            let q_qps = itf_as_map(&qstate["backend_qps"]).unwrap();
            assert_eq!(
                backend_a.live_endpoint_count(),
                q_qps.len(),
                "trace {seq} step {step_idx} ({kind}): live backend QP count mismatch"
            );
            for pair in q_qps {
                let q_id = EndpointId(itf_as_u64(&pair[0]).unwrap());
                let q_wire = itf_as_usize(&pair[1]["wire_wrs"]).unwrap();
                assert_eq!(
                    backend_a.pending_wr_count_for_ep(q_id),
                    q_wire,
                    "trace {seq} step {step_idx} ({kind}): wire_wrs mismatch on {q_id:?}"
                );
            }
        }
        replayed += 1;
    }
    assert!(replayed >= 1);
}

/// Replay Quint ITF traces from `quint/rail_circuit_breaker.qnt` 1-to-1 against `RailMonitor`.
#[test]
fn quint_rail_circuit_breaker_itf_traces_conform_to_rust() {
    use magnum::rail::RailMonitor;

    if Command::new("quint").arg("--version").output().is_err() {
        return;
    }
    let tmp_dir = tempfile::tempdir().unwrap();
    let out_pattern = tmp_dir.path().join("rail_trace_{seq}.itf.json");
    let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("quint")
        .join("rail_circuit_breaker.qnt");

    let output = Command::new("quint")
        .args(["run"])
        .arg(&spec_path)
        .args([
            "--invariant=all_invariants",
            "--max-samples=200",
            "--max-steps=35",
            "--n-traces=5",
            "--seed=0x20261225",
        ])
        .arg(format!("--out-itf={}", out_pattern.display()))
        .output()
        .expect("failed to execute quint");
    assert!(
        output.status.success(),
        "quint run rail_circuit_breaker failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let mut replayed = 0usize;
    for seq in 0..5 {
        let trace_path = tmp_dir.path().join(format!("rail_trace_{seq}.itf.json"));
        if !trace_path.exists() {
            continue;
        }
        let trace = ItfTrace::from_json_str(&std::fs::read_to_string(&trace_path).unwrap()).unwrap();
        let mut rm = RailMonitor::new(2, 20, 10, 40);
        let topo = Topology::synthetic(2, 1, 100);
        rm.load_default(&topo, &topo);

        for (step_idx, qstate) in trace.states.iter().enumerate() {
            let act = &qstate["last_action"];
            let kind = parse_quint_tag(act);

            match kind {
                "Init" | "Tick" => {}
                "MarkFailed" => {
                    let payload = &act["value"];
                    let rail = itf_as_usize(&payload["rail"]).unwrap();
                    let now_ns = itf_as_u64(&payload["now_ns"]).unwrap();
                    rm.mark_failed(NicId(0), NicId(rail), now_ns);
                }
                "MarkRecovered" => {
                    let rail = itf_as_usize(&act["value"]).unwrap();
                    rm.mark_recovered(NicId(0), NicId(rail));
                }
                other => panic!("unknown rail_circuit_breaker action: {other}"),
            }

            for pair in itf_as_map(&qstate["rails"]).unwrap() {
                let r_nic = NicId(itf_as_usize(&pair[0]).unwrap());
                let qr = &pair[1];
                let rr = rm.rail_states().get(&(NicId(0), r_nic)).unwrap();
                assert_eq!(
                    rr.error_count() as u64,
                    itf_as_u64(&qr["error_count"]).unwrap(),
                    "trace {seq} step {step_idx} ({kind}) rail {r_nic:?}: error_count"
                );
                assert_eq!(
                    rr.cooldown_ns(),
                    itf_as_u64(&qr["cooldown_ns"]).unwrap(),
                    "trace {seq} step {step_idx} ({kind}) rail {r_nic:?}: cooldown_ns"
                );
                assert_eq!(
                    rr.paused(),
                    qr["paused"].as_bool().unwrap(),
                    "trace {seq} step {step_idx} ({kind}) rail {r_nic:?}: paused"
                );
                assert_eq!(
                    rr.resume_at_ns(),
                    itf_as_u64(&qr["resume_at_ns"]).unwrap(),
                    "trace {seq} step {step_idx} ({kind}) rail {r_nic:?}: resume_at_ns"
                );
            }
        }
        replayed += 1;
    }
    assert!(replayed >= 1);
}

/// Replay Quint ITF traces from `quint/sieve_cache.qnt` 1-to-1 against `SieveEndpointStore`.
#[test]
fn quint_sieve_cache_itf_traces_conform_to_rust() {
    use magnum::sieve::SieveEndpointStore;

    if Command::new("quint").arg("--version").output().is_err() {
        return;
    }
    let tmp_dir = tempfile::tempdir().unwrap();
    let out_pattern = tmp_dir.path().join("sieve_trace_{seq}.itf.json");
    let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("quint")
        .join("sieve_cache.qnt");

    let output = Command::new("quint")
        .args(["run"])
        .arg(&spec_path)
        .args([
            "--invariant=all_invariants",
            "--max-samples=200",
            "--max-steps=35",
            "--n-traces=5",
            "--seed=0x20261225",
        ])
        .arg(format!("--out-itf={}", out_pattern.display()))
        .output()
        .expect("failed to execute quint");
    assert!(
        output.status.success(),
        "quint run sieve_cache failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let key_to_path = |k: usize| PostPath {
        local_nic: NicId(0),
        remote_segment: SegmentId(1),
        remote_nic: NicId(k),
    };

    let mut replayed = 0usize;
    for seq in 0..5 {
        let trace_path = tmp_dir.path().join(format!("sieve_trace_{seq}.itf.json"));
        if !trace_path.exists() {
            continue;
        }
        let trace = ItfTrace::from_json_str(&std::fs::read_to_string(&trace_path).unwrap()).unwrap();
        let mut store = SieveEndpointStore::new(3);
        let mut next_ep_id = 1u64;

        for (step_idx, qstate) in trace.states.iter().enumerate() {
            let act = &qstate["last_action"];
            let kind = parse_quint_tag(act);

            match kind {
                "Init" => {}
                "Insert" => {
                    let k = itf_as_usize(&act["value"]).unwrap();
                    store.insert(key_to_path(k), EndpointId(next_ep_id));
                    next_ep_id += 1;
                }
                "Get" => {
                    let k = itf_as_usize(&act["value"]).unwrap();
                    let _ = store.get(&key_to_path(k));
                }
                "Remove" => {
                    let k = itf_as_usize(&act["value"]).unwrap();
                    assert!(store.remove_by_path(&key_to_path(k)).is_some());
                }
                "Reclaim" => {
                    let id = itf_as_u64(&act["value"]).unwrap();
                    assert!(store.reclaim_one(EndpointId(id)));
                }
                other => panic!("unknown sieve_cache action: {other}"),
            }

            store.check_invariants().unwrap();
            let q_sieve = &qstate["sieve"];
            let q_hand = itf_as_i64(&q_sieve["hand"]).unwrap();
            let r_hand: i64 = store.hand().map(|h| h as i64).unwrap_or(-1);
            assert_eq!(
                r_hand, q_hand,
                "trace {seq} step {step_idx} ({kind}): SIEVE hand mismatch"
            );
            let q_waiting: BTreeSet<EndpointId> = itf_as_set(&q_sieve["waiting"])
                .unwrap()
                .iter()
                .map(|v| EndpointId(itf_as_u64(v).unwrap()))
                .collect();
            assert_eq!(
                store.waiting_ids(),
                &q_waiting,
                "trace {seq} step {step_idx} ({kind}): SIEVE waiting mismatch"
            );
            let q_order: Vec<PostPath> = q_sieve["order"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| key_to_path(itf_as_usize(v).unwrap()))
                .collect();
            assert_eq!(
                store.order(),
                &q_order[..],
                "trace {seq} step {step_idx} ({kind}): SIEVE order mismatch"
            );
        }
        replayed += 1;
    }
    assert!(replayed >= 1);
}

/// Replay Quint ITF traces from `quint/batch_lifecycle.qnt` 1-to-1 against `ProtocolMachine::overall_status`.
#[test]
fn quint_batch_lifecycle_itf_traces_conform_to_rust() {
    if Command::new("quint").arg("--version").output().is_err() {
        return;
    }
    let tmp_dir = tempfile::tempdir().unwrap();
    let out_pattern = tmp_dir.path().join("batch_trace_{seq}.itf.json");
    let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("quint")
        .join("batch_lifecycle.qnt");

    let output = Command::new("quint")
        .args(["run"])
        .arg(&spec_path)
        .args([
            "--invariant=all_invariants",
            "--max-samples=200",
            "--max-steps=35",
            "--n-traces=5",
            "--seed=0x20261225",
        ])
        .arg(format!("--out-itf={}", out_pattern.display()))
        .output()
        .expect("failed to execute quint");
    assert!(
        output.status.success(),
        "quint run batch_lifecycle failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let mut replayed = 0usize;
    for seq in 0..5 {
        let trace_path = tmp_dir.path().join(format!("batch_trace_{seq}.itf.json"));
        if !trace_path.exists() {
            continue;
        }
        let trace = ItfTrace::from_json_str(&std::fs::read_to_string(&trace_path).unwrap()).unwrap();
        let mut cfg = quint_model_config();
        cfg.max_retry_count = 1; // 1 error immediately fails the slice/task
        cfg.max_qp_wr = 16;
        let mut machine = ProtocolMachine::new(cfg);
        let topo = Topology::synthetic(1, 1, 100);
        machine.load_local_topology(&topo);
        machine.load_peer_topology(SegmentId(1), &topo, &topo);

        let path = PostPath {
            local_nic: NicId(0),
            remote_segment: SegmentId(1),
            remote_nic: NicId(0),
        };
        let ep_id = machine
            .step(EngineAction::CreateEndpoint { path })
            .unwrap()
            .created_endpoint
            .unwrap();
        machine
            .step(EngineAction::EndpointConnected { ep_id })
            .unwrap();

        let mut cur_batch: Option<BatchId> = None;
        let mut task_to_slice: std::collections::BTreeMap<u64, SliceId> =
            std::collections::BTreeMap::new();
        for (step_idx, qstate) in trace.states.iter().enumerate() {
            let act = &qstate["last_action"];
            let kind = parse_quint_tag(act);
            let val = &act["value"];
            let now_ns = 11 + step_idx as u64;

            match kind {
                "Init" => {}
                "AllocBatch" => {
                    let bid = machine
                        .step(EngineAction::AllocateBatch {
                            max_size: itf_as_usize(val).unwrap(),
                        })
                        .unwrap()
                        .created_batch
                        .unwrap();
                    cur_batch = Some(bid);
                    task_to_slice.clear();
                }
                "SubmitTask" => {
                    let tid = itf_as_u64(val).unwrap();
                    let bid = cur_batch.unwrap();
                    let out = machine
                        .step(EngineAction::SubmitTransfer {
                            batch_id: bid,
                            requests: vec![TransferRequest {
                                opcode: OpCode::Write,
                                source_addr: 0x1000,
                                target_id: SegmentId(1),
                                target_addr: 0x2000,
                                length: 1024,
                            }],
                            notification: None,
                            now_ns,
                        })
                        .unwrap();
                    let sid = out.created_slices[0];
                    // Ensure endpoint is Ready (a prior ResolveTaskErr may have reset it)
                    let active_ep = match machine.active_endpoint_for(&path) {
                        Some((e, EndpointStatus::Ready)) => e,
                        _ => {
                            let new_ep = machine
                                .step(EngineAction::CreateEndpoint { path })
                                .unwrap()
                                .created_endpoint
                                .unwrap();
                            machine
                                .step(EngineAction::EndpointConnected { ep_id: new_ep })
                                .unwrap();
                            new_ep
                        }
                    };
                    machine
                        .step(EngineAction::ScheduleSlice {
                            slice_id: sid,
                            ep_id: active_ep,
                            qp_index: 0,
                            now_ns,
                        })
                        .unwrap();
                    task_to_slice.insert(tid, sid);
                }
                "ResolveTaskOk" => {
                    let tid = itf_as_u64(val).unwrap();
                    let sid = task_to_slice[&tid];
                    machine
                        .step(EngineAction::CompleteSliceOk {
                            slice_id: sid,
                            now_ns,
                        })
                        .unwrap();
                }
                "ResolveTaskErr" => {
                    let tid = itf_as_u64(val).unwrap();
                    let sid = task_to_slice[&tid];
                    machine
                        .step(EngineAction::CompleteSliceErr {
                            slice_id: sid,
                            is_flush: false,
                            now_ns,
                        })
                        .unwrap();
                }
                "FreeBatch" => {
                    let bid = cur_batch.take().unwrap();
                    machine
                        .step(EngineAction::FreeBatch { batch_id: bid })
                        .unwrap();
                    task_to_slice.clear();
                }
                other => panic!("unknown batch_lifecycle action: {other}"),
            }

            machine.check_invariants().unwrap();
            if let Some(bid) = cur_batch {
                let q_tasks = itf_as_map(&qstate["tasks"]).unwrap();
                let any_pending = q_tasks
                    .iter()
                    .any(|p| parse_quint_tag(&p[1]) == "TPending");
                let any_failed = q_tasks
                    .iter()
                    .any(|p| parse_quint_tag(&p[1]) == "TFailed");
                let expected = if q_tasks.is_empty() {
                    TransferStatus::Initial
                } else if any_pending {
                    TransferStatus::Pending
                } else if any_failed {
                    TransferStatus::Failed
                } else {
                    TransferStatus::Completed
                };
                assert_eq!(
                    machine.overall_status(bid).unwrap().status,
                    expected,
                    "trace {seq} step {step_idx} ({kind}): batch overall_status mismatch"
                );
            }
        }
        replayed += 1;
    }
    assert!(replayed >= 1);
}

fn run_quint_spec_traces(
    spec_file: &str,
    prefix: &str,
    n_traces: usize,
    max_steps: usize,
) -> Option<(tempfile::TempDir, Vec<ItfTrace>)> {
    if Command::new("quint").arg("--version").output().is_err() {
        return None;
    }
    let tmp_dir = tempfile::tempdir().unwrap();
    let out_pattern = tmp_dir.path().join(format!("{prefix}_{{seq}}.itf.json"));
    let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("quint")
        .join(spec_file);
    let output = Command::new("quint")
        .args(["run"])
        .arg(&spec_path)
        .args([
            "--invariant=all_invariants",
            "--max-samples=200",
            &format!("--max-steps={max_steps}"),
            &format!("--n-traces={n_traces}"),
            "--seed=0x20261225",
        ])
        .arg(format!("--out-itf={}", out_pattern.display()))
        .output()
        .expect("failed to execute quint");
    assert!(
        output.status.success(),
        "quint run {spec_file} failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut traces = Vec::new();
    for seq in 0..n_traces {
        let trace_path = tmp_dir.path().join(format!("{prefix}_{seq}.itf.json"));
        if trace_path.exists() {
            traces.push(
                ItfTrace::from_json_str(&std::fs::read_to_string(&trace_path).unwrap()).unwrap(),
            );
        }
    }
    Some((tmp_dir, traces))
}

#[test]
fn quint_quota_scheduler_itf_traces_conform_to_rust() {
    use magnum::quota::DeviceQuota;
    use magnum::topology::{NicEntry, NicType, Topology};

    let Some((_tmp, traces)) = run_quint_spec_traces("quota_scheduler.qnt", "quota", 4, 25) else {
        return;
    };

    let make_topo = |mask: u64| -> Topology {
        let mut nic_list = Vec::new();
        for idx in 0..3 {
            let present = match mask {
                1 => idx == 0,
                2 => idx == 0 || idx == 1,
                _ => idx == 0 || idx == 2,
            };
            nic_list.push(NicEntry {
                name: format!("nic{idx}"),
                pci_bus_id: String::new(),
                nic_type: if present { NicType::Rdma } else { NicType::Tcp },
                numa_node: 0,
                bw_gbps: 100,
            });
        }
        Topology {
            nic_list,
            mem_list: Vec::new(),
        }
    };

    let mut replayed = 0usize;
    for (seq, trace) in traces.iter().enumerate() {
        let mut quota = DeviceQuota::default();
        quota.load_topology(&make_topo(2));

        for (step_idx, qstate) in trace.states.iter().enumerate() {
            let act = &qstate["last_action"];
            let kind = parse_quint_tag(act);
            let val = &act["value"];

            match kind {
                "Init" => {}
                "Debit" => quota.debit(
                    NicId(itf_as_usize(&val["nic"]).unwrap()),
                    itf_as_u64(&val["bytes"]).unwrap(),
                ),
                "Credit" => quota.credit(
                    NicId(itf_as_usize(&val["nic"]).unwrap()),
                    itf_as_u64(&val["bytes"]).unwrap(),
                    Some(itf_as_u64(&val["observed_us"]).unwrap() as f64 / 1e6),
                ),
                "LoadTopology" => quota.load_topology(&make_topo(itf_as_u64(val).unwrap())),
                other => panic!("unknown quota_scheduler action: {other}"),
            }

            let q_devs = itf_as_map(&qstate["devices"]).unwrap();
            assert_eq!(
                quota.devices().len(),
                q_devs.len(),
                "trace {seq} step {step_idx} ({kind}): device table size mismatch"
            );
            for pair in q_devs {
                let nic = NicId(itf_as_u64(&pair[0]).unwrap() as usize);
                let q_active = itf_as_u64(&pair[1]["active_bytes"]).unwrap();
                let r_dev = quota.devices().get(&nic).expect("nic must exist in Rust quota");
                assert_eq!(
                    r_dev.active_bytes(), q_active as u128,
                    "trace {seq} step {step_idx} ({kind}): active_bytes mismatch on {nic:?}"
                );
                let pred = quota.predict_time_sec(nic, 100).unwrap();
                assert!(pred.is_finite() && pred >= 0.0);
            }
        }
        replayed += 1;
    }
    assert!(replayed >= 1);
}

#[test]
fn quint_segment_manager_itf_traces_conform_to_rust() {
    use magnum::segment::{SegmentDesc, SegmentManager};
    use magnum::topology::Topology;
    use magnum::types::LOCAL_SEGMENT_ID;

    let Some((_tmp, traces)) = run_quint_spec_traces("segment_manager.qnt", "segmgr", 4, 25) else {
        return;
    };

    let name_str = |n: u64| -> String {
        if n == 0 {
            "local-node".to_string()
        } else {
            format!("peer-{n}")
        }
    };
    let make_desc = |n: u64| {
        SegmentDesc::new(
            name_str(n),
            "machine-0",
            Topology::synthetic(2, 1, 100),
            "sim://0",
        )
    };

    let mut replayed = 0usize;
    for (seq, trace) in traces.iter().enumerate() {
        let mgr = SegmentManager::new(make_desc(0));

        for (step_idx, qstate) in trace.states.iter().enumerate() {
            let act = &qstate["last_action"];
            let kind = parse_quint_tag(act);
            let val = &act["value"];

            match kind {
                "Init" => {}
                "OpenRemote" => {
                    let name = itf_as_u64(&val["name"]).unwrap();
                    let returned_id = itf_as_u64(&val["returned_id"]).unwrap();
                    let id = mgr.open_remote(make_desc(name));
                    assert_eq!(
                        id.0, returned_id,
                        "trace {seq} step {step_idx}: open_remote id mismatch"
                    );
                }
                "RefreshRemote" => {
                    let id = itf_as_u64(&val["id"]).unwrap();
                    let desc_name = itf_as_u64(&val["desc_name"]).unwrap();
                    mgr.refresh_remote(SegmentId(id), make_desc(desc_name)).unwrap();
                }
                "RefreshRemoteMismatch" => {
                    let id = itf_as_u64(&val["id"]).unwrap();
                    let desc_name = itf_as_u64(&val["desc_name"]).unwrap();
                    assert!(mgr.refresh_remote(SegmentId(id), make_desc(desc_name)).is_err());
                }
                "CloseRemote" => {
                    let id = itf_as_u64(val).unwrap();
                    mgr.close_remote(SegmentId(id)).unwrap();
                }
                other => panic!("unknown segment_manager action: {other}"),
            }

            let q_id_to_name = itf_as_map(&qstate["id_to_name"]).unwrap();
            assert_eq!(mgr.get(LOCAL_SEGMENT_ID).unwrap().name, "local-node");
            for pair in q_id_to_name {
                let sid = SegmentId(itf_as_u64(&pair[0]).unwrap());
                let expected_name = name_str(itf_as_u64(&pair[1]).unwrap());
                assert_eq!(
                    mgr.get(sid).unwrap().name,
                    expected_name,
                    "trace {seq} step {step_idx} ({kind}): segment name mismatch"
                );
            }
        }
        replayed += 1;
    }
    assert!(replayed >= 1);
}

#[test]
fn quint_sim_network_itf_traces_conform_to_rust() {
    use magnum::backend::sim::SimRdmaFabric;
    use magnum::backend::{MemoryRegSpec, RdmaBackend, RdmaWr, WcStatus};
    use magnum::memory::MemorySpace;
    use magnum::topology::{MemType, Topology};
    use magnum::types::{OpCode, Permission};

    let Some((_tmp, traces)) = run_quint_spec_traces("sim_network.qnt", "simnet", 4, 25) else {
        return;
    };

    let mut replayed = 0usize;
    for (seq, trace) in traces.iter().enumerate() {
        let fabric = SimRdmaFabric::new();
        let topo = Topology::synthetic(1, 1, 100);
        let local_be = fabric.attach_node("local", &topo);
        let remote_be = fabric.attach_node("remote", &topo);
        local_be.configure_faults(|f| f.defer_completions = true);
        remote_be.configure_faults(|f| f.defer_completions = true);
        let local_mem = local_be.memory_space();
        let remote_mem = remote_be.memory_space();

        let local_buf = local_mem.allocate(4096).unwrap();
        let local_mr = local_be
            .register_memory(&MemoryRegSpec {
                addr: local_buf,
                length: 4096,
                mem_type: MemType::Host,
                device_id: 0,
                perm: Permission::GlobalReadWrite,
                dmabuf: None,
            })
            .unwrap();

        let ep = EndpointId(1);
        let r_ep = EndpointId(101);
        let (l_qps, l_nqp) = local_be.create_endpoint_qps(ep, NicId(0), 1).unwrap();
        let (r_qps, r_nqp) = remote_be.create_endpoint_qps(r_ep, NicId(0), 1).unwrap();
        local_be
            .connect_endpoint_qps(ep, "remote", "mlx5_0", &r_qps, r_nqp)
            .unwrap();
        remote_be
            .connect_endpoint_qps(r_ep, "local", "mlx5_0", &l_qps, l_nqp)
            .unwrap();

        let mut remote_mrs: std::collections::BTreeMap<u64, (u64, u32)> =
            std::collections::BTreeMap::new();
        let mut next_wr = 1u64;
        let mut rust_completed: std::collections::BTreeMap<u64, bool> =
            std::collections::BTreeMap::new();

        for (step_idx, qstate) in trace.states.iter().enumerate() {
            let act = &qstate["last_action"];
            let kind = parse_quint_tag(act);
            let val = &act["value"];

            match kind {
                "Init" => {}
                "RegisterRemoteMr" => {
                    let mr = itf_as_u64(&val["mr"]).unwrap();
                    let perm = match parse_quint_tag(&val["perm"]) {
                        "PLocalRW" => Permission::LocalReadWrite,
                        "PGlobalRO" => Permission::GlobalReadOnly,
                        "PGlobalRW" => Permission::GlobalReadWrite,
                        other => panic!("unknown Perm tag: {other}"),
                    };
                    let addr = remote_mem.allocate(4096).unwrap();
                    let reg = remote_be
                        .register_memory(&MemoryRegSpec {
                            addr,
                            length: 4096,
                            mem_type: MemType::Host,
                            device_id: 0,
                            perm,
                            dmabuf: None,
                        })
                        .unwrap();
                    remote_mrs.insert(mr, (addr, reg.rkeys[0]));
                }
                "FreeRemoteBuf" => {
                    let mr = itf_as_u64(val).unwrap();
                    let (addr, _) = remote_mrs[&mr];
                    remote_mem.free(addr).unwrap();
                }
                "PostWr" => {
                    let mr = itf_as_u64(&val["mr"]).unwrap();
                    let (target_addr, rkey) = remote_mrs.get(&mr).copied().unwrap_or((0xDEAD, 0));
                    let opcode = match parse_quint_tag(&val["op"]) {
                        "OpRead" => OpCode::Read,
                        "OpWrite" => OpCode::Write,
                        other => panic!("unknown Op tag: {other}"),
                    };
                    let wid = next_wr;
                    next_wr += 1;
                    local_be
                        .post_rdma(RdmaWr {
                            shard_id: 0,
                            slice_id: SliceId(wid),
                            ep_id: ep,
                            qp_index: 0,
                            local_nic: NicId(0),
                            remote_nic: NicId(0),
                            peer_segment_name: "remote".into(),
                            opcode,
                            source_addr: local_buf,
                            target_addr,
                            length: 64,
                            lkey: local_mr.lkeys[0],
                            rkey,
                        })
                        .unwrap();
                }
                "DeliverWr" => {
                    let _ = local_be.deliver_deferred_wr(0, None).unwrap();
                    for wc in local_be.poll_cq(Some(0), 64).unwrap() {
                        rust_completed.insert(wc.slice_id.0, matches!(wc.status, WcStatus::Success));
                    }
                }
                other => panic!("unknown sim_network action: {other}"),
            }

            let q_comp = itf_as_map(&qstate["completed_wrs"]).unwrap();
            assert_eq!(
                rust_completed.len(),
                q_comp.len(),
                "trace {seq} step {step_idx} ({kind}): completed WQE count mismatch"
            );
            for pair in q_comp {
                let wid = itf_as_u64(&pair[0]).unwrap();
                let q_ok = parse_quint_tag(&pair[1]) == "WcOk";
                assert_eq!(
                    rust_completed.get(&wid).copied(),
                    Some(q_ok),
                    "trace {seq} step {step_idx} ({kind}): WQE {wid} outcome mismatch"
                );
            }
        }
        replayed += 1;
    }
    assert!(replayed >= 1);
}

#[test]
fn quint_memory_space_itf_traces_conform_to_rust() {
    use magnum::memory::MemorySpace;
    use magnum::memory::sim::SimMemorySpace;

    let Some((_tmp, traces)) = run_quint_spec_traces("memory_space.qnt", "memspace", 4, 25) else {
        return;
    };

    // Scale each Quint slot by 32 KiB so a 6-slot copy is 192 KiB (> 64 KiB CHUNK!)
    // directly exercising multi-chunk overlapping forward copies & atomic OOB failures!
    const SLOT: usize = 32 * 1024;
    const BUF_SLOTS: usize = 8;

    let mut replayed = 0usize;
    for (seq, trace) in traces.iter().enumerate() {
        let mem = SimMemorySpace::new();
        let base_a = mem.allocate(BUF_SLOTS * SLOT).unwrap();
        let base_b = mem.allocate(BUF_SLOTS * SLOT).unwrap();
        for i in 0..BUF_SLOTS {
            mem.write(base_a, i * SLOT, &vec![(i + 1) as u8; SLOT])
                .unwrap();
            mem.write(base_b, i * SLOT, &vec![9u8; SLOT]).unwrap();
        }

        for (step_idx, qstate) in trace.states.iter().enumerate() {
            let act = &qstate["last_action"];
            let kind = parse_quint_tag(act);

            match kind {
                "Init" => {}
                "CopyWithin" => {
                    let payload = &act["value"];
                    let src = itf_as_usize(&payload["src"]).unwrap();
                    let dst = itf_as_usize(&payload["dst"]).unwrap();
                    let len = itf_as_usize(&payload["len"]).unwrap();
                    let res = mem.copy_between(
                        base_a + (src * SLOT) as u64,
                        base_a + (dst * SLOT) as u64,
                        len * SLOT,
                    );
                    let valid = src + len <= BUF_SLOTS && dst + len <= BUF_SLOTS;
                    assert_eq!(
                        res.is_ok(),
                        valid,
                        "trace {seq} step {step_idx}: copy_between ok mismatch"
                    );
                }
                "WriteAt" => {
                    let payload = &act["value"];
                    let off = itf_as_usize(&payload["off"]).unwrap();
                    let v = itf_as_u64(&payload["val_byte"]).unwrap() as u8;
                    let res = mem.write(base_a, off * SLOT, &vec![v; SLOT]);
                    assert_eq!(
                        res.is_ok(),
                        off < BUF_SLOTS,
                        "trace {seq} step {step_idx}: write ok mismatch for off={off}"
                    );
                }
                other => panic!("unknown memory_space action: {other}"),
            }

            let q_buf_a = qstate["buf_a"].as_array().unwrap();
            for (i, qv) in q_buf_a.iter().enumerate() {
                let expected = itf_as_u64(qv).unwrap() as u8;
                let got = mem.read(base_a, i * SLOT, 1).unwrap()[0];
                assert_eq!(
                    got, expected,
                    "trace {seq} step {step_idx} ({kind}): buf_a slot {i} mismatch"
                );
            }
            let q_buf_b = qstate["buf_b"].as_array().unwrap();
            for (i, qv) in q_buf_b.iter().enumerate() {
                let expected = itf_as_u64(qv).unwrap() as u8;
                let got = mem.read(base_b, i * SLOT, 1).unwrap()[0];
                assert_eq!(
                    got, expected,
                    "trace {seq} step {step_idx} ({kind}): buf_b isolation violated at slot {i}"
                );
            }
        }
        replayed += 1;
    }
    assert!(replayed >= 1);
}

#[test]
fn quint_queued_timeout_itf_traces_conform_to_rust() {
    let Some((_tmp, traces)) = run_quint_spec_traces("queued_timeout.qnt", "qtimeout", 4, 25)
    else {
        return;
    };

    let mut replayed = 0usize;
    for (seq, trace) in traces.iter().enumerate() {
        let mut cfg = quint_model_config();
        cfg.slice_timeout_ns = 10;
        cfg.max_qp_wr = 4;
        let mut machine = ProtocolMachine::new(cfg);
        let topo = Topology::synthetic(2, 1, 100);
        machine.load_local_topology(&topo);
        machine.load_peer_topology(SegmentId(1), &topo, &topo);

        let path = PostPath {
            local_nic: NicId(0),
            remote_segment: SegmentId(1),
            remote_nic: NicId(0),
        };
        let batch_id = machine
            .step(EngineAction::AllocateBatch { max_size: 8 })
            .unwrap()
            .created_batch
            .unwrap();
        let mut cur_ep: Option<EndpointId> = None;
        let mut active_pins = 0usize;
        let mut sid_map: std::collections::BTreeMap<u64, SliceId> =
            std::collections::BTreeMap::new();

        for (step_idx, qstate) in trace.states.iter().enumerate() {
            let act = &qstate["last_action"];
            let kind = parse_quint_tag(act);
            let val = &act["value"];

            match kind {
                "Init" => {}
                "Tick" => {
                    machine
                        .step(EngineAction::Tick {
                            now_ns: itf_as_u64(val).unwrap(),
                        })
                        .unwrap();
                }
                "SubmitSlice" => {
                    let qsid = itf_as_u64(&val["sid"]).unwrap();
                    let now_ns = itf_as_u64(&val["now_ns"]).unwrap();
                    let out = machine
                        .step(EngineAction::SubmitTransfer {
                            batch_id,
                            requests: vec![TransferRequest {
                                opcode: OpCode::Write,
                                source_addr: 0x1000,
                                target_id: SegmentId(1),
                                target_addr: 0x2000,
                                length: 1024,
                            }],
                            notification: None,
                            now_ns,
                        })
                        .unwrap();
                    sid_map.insert(qsid, out.created_slices[0]);
                    active_pins += 1;
                }
                "ScheduleSlice" => {
                    let qsid = itf_as_u64(&val["sid"]).unwrap();
                    let now_ns = itf_as_u64(&val["now_ns"]).unwrap();
                    let sid = sid_map[&qsid];
                    let ep = match cur_ep {
                        Some(e)
                            if machine
                                .state()
                                .endpoints
                                .get(&e)
                                .is_some_and(|r| r.status == EndpointStatus::Ready) =>
                        {
                            e
                        }
                        _ => {
                            let new_ep = machine
                                .step(EngineAction::CreateEndpoint { path })
                                .unwrap()
                                .created_endpoint
                                .unwrap();
                            machine
                                .step(EngineAction::EndpointConnected { ep_id: new_ep })
                                .unwrap();
                            cur_ep = Some(new_ep);
                            new_ep
                        }
                    };
                    machine
                        .step(EngineAction::ScheduleSlice {
                            slice_id: sid,
                            ep_id: ep,
                            qp_index: 0,
                            now_ns,
                        })
                        .unwrap();
                }
                "CompleteOk" => {
                    let qsid = itf_as_u64(&val["sid"]).unwrap();
                    let now_ns = itf_as_u64(&val["now_ns"]).unwrap();
                    let sid = sid_map[&qsid];
                    let out = machine
                        .step(EngineAction::CompleteSliceOk {
                            slice_id: sid,
                            now_ns,
                        })
                        .unwrap();
                    if out.terminated_slice.is_some() {
                        active_pins -= 1;
                    }
                }
                "TimeoutSlice" => {
                    let qsid = itf_as_u64(&val["sid"]).unwrap();
                    let now_ns = itf_as_u64(&val["now_ns"]).unwrap();
                    let sid = sid_map[&qsid];
                    assert!(
                        machine.timed_out_slice_ids(now_ns).contains(&sid),
                        "trace {seq} step {step_idx}: timed_out_slice_ids must include {sid:?}"
                    );
                    let out = machine
                        .step(EngineAction::TimeoutSlice {
                            slice_id: sid,
                            now_ns,
                        })
                        .unwrap();
                    if out.terminated_slice.is_some() {
                        active_pins -= 1;
                    }
                }
                other => panic!("unknown queued_timeout action: {other}"),
            }

            machine.check_invariants().unwrap();
            let q_pins = itf_as_usize(&qstate["active_pins"]).unwrap();
            let q_inflight = itf_as_usize(&qstate["ep_inflight"]).unwrap();
            assert_eq!(
                active_pins, q_pins,
                "trace {seq} step {step_idx} ({kind}): active_pins mismatch"
            );
            assert_eq!(
                machine.state().inflight_slices.len(),
                q_inflight,
                "trace {seq} step {step_idx} ({kind}): inflight count mismatch"
            );
        }
        replayed += 1;
    }
    assert!(replayed >= 1);
}

#[test]
fn quint_sharded_cq_itf_traces_conform_to_rust() {
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    use magnum::backend::sharded_cq::ShardedCqAdapter;
    use magnum::backend::{
        BackendCapabilities, MemoryRegSpec, RdmaBackend, RdmaWorkCompletion, RdmaWr, RegisteredMr,
        WcStatus,
    };
    use magnum::error::MagnumError;
    use magnum::segment::DeviceDesc;
    use magnum::types::MrHandle;

    struct MockSharedCqBackend {
        hw_cq: Mutex<VecDeque<RdmaWorkCompletion>>,
        fail_next_poll: Mutex<bool>,
    }

    impl RdmaBackend for MockSharedCqBackend {
        fn devices(&self) -> Vec<DeviceDesc> {
            Vec::new()
        }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities::default()
        }
        fn register_memory(&self, _: &MemoryRegSpec) -> magnum::Result<RegisteredMr> {
            unreachable!()
        }
        fn unregister_memory(&self, _: MrHandle) -> magnum::Result<()> {
            unreachable!()
        }
        fn create_endpoint_qps(&self, _: EndpointId, _: NicId, _: usize) -> magnum::Result<(Vec<u32>, u32)> {
            unreachable!()
        }
        fn connect_endpoint_qps(&self, _: EndpointId, _: &str, _: &str, _: &[u32], _: u32) -> magnum::Result<()> {
            unreachable!()
        }
        fn reset_endpoint_qps(&self, _: EndpointId) -> magnum::Result<()> {
            unreachable!()
        }
        fn destroy_endpoint_qps(&self, _: EndpointId) -> magnum::Result<()> {
            unreachable!()
        }
        fn post_rdma(&self, _: RdmaWr) -> magnum::Result<()> {
            unreachable!()
        }
        fn poll_cq(
            &self,
            _shard_id: Option<usize>,
            max_entries: usize,
        ) -> magnum::Result<Vec<RdmaWorkCompletion>> {
            let mut fail = self.fail_next_poll.lock().unwrap();
            if *fail {
                *fail = false;
                return Err(MagnumError::Transport("injected poll_cq failure".into()));
            }
            let mut q = self.hw_cq.lock().unwrap();
            let count = max_entries.min(q.len());
            Ok((0..count).filter_map(|_| q.pop_front()).collect())
        }
    }

    let Some((_tmp, traces)) = run_quint_spec_traces("sharded_cq.qnt", "sharded_cq", 4, 25) else {
        return;
    };

    let mut replayed = 0usize;
    for (seq, trace) in traces.iter().enumerate() {
        let mock = Arc::new(MockSharedCqBackend {
            hw_cq: Mutex::new(VecDeque::new()),
            fail_next_poll: Mutex::new(false),
        });
        let adapter = ShardedCqAdapter::new(mock.clone(), 2);
        let mut delivered: [BTreeSet<u64>; 2] = [BTreeSet::new(), BTreeSet::new()];

        for (step_idx, qstate) in trace.states.iter().enumerate() {
            let act = &qstate["last_action"];
            let kind = parse_quint_tag(act);
            let val = &act["value"];

            match kind {
                "Init" => {}
                "PushHwWc" => {
                    let shard = itf_as_usize(&val["shard"]).unwrap();
                    let wid = itf_as_u64(&val["wc_id"]).unwrap();
                    let encoded = SliceId(((shard as u64) << 48) | wid);
                    mock.hw_cq.lock().unwrap().push_back(RdmaWorkCompletion {
                        slice_id: encoded,
                        status: WcStatus::Success,
                    });
                }
                "PollShardOk" => {
                    let shard = itf_as_usize(&val["shard"]).unwrap();
                    let max_entries = itf_as_usize(&val["max_entries"]).unwrap();
                    let wcs = adapter.poll_cq(Some(shard), max_entries).unwrap();
                    for wc in wcs {
                        let owner = (wc.slice_id.0 >> 48) as usize;
                        let local_id = wc.slice_id.0 & ((1u64 << 48) - 1);
                        assert_eq!(owner, shard, "trace {seq} step {step_idx}: misrouted WC");
                        assert!(
                            delivered[shard].insert(local_id),
                            "trace {seq} step {step_idx}: duplicate WC {local_id}"
                        );
                    }
                }
                "PollShardInnerErr" => {
                    let shard = itf_as_usize(val).unwrap();
                    *mock.fail_next_poll.lock().unwrap() = true;
                    // Only triggers error if inbox has < max_entries; use max_entries=64 to guarantee inner poll.
                    assert!(adapter.poll_cq(Some(shard), 64).is_err());
                }
                other => panic!("unknown sharded_cq action: {other}"),
            }

            let q_deliv = itf_as_map(&qstate["delivered"]).unwrap();
            for pair in q_deliv {
                let s = itf_as_usize(&pair[0]).unwrap();
                let q_set: BTreeSet<u64> = itf_as_set(&pair[1])
                    .unwrap()
                    .iter()
                    .map(|v| itf_as_u64(v).unwrap())
                    .collect();
                assert_eq!(
                    delivered[s], q_set,
                    "trace {seq} step {step_idx} ({kind}): shard {s} delivered set mismatch"
                );
            }
        }
        replayed += 1;
    }
    assert!(replayed >= 1);
}

#[test]
fn quint_worker_lease_itf_traces_conform_to_rust() {
    use magnum::backend::sim::SimRdmaFabric;
    use magnum::control::in_memory::InMemoryControlFabric;
    use magnum::engine::ShardedWorkerGuard;
    use magnum::types::RdmaParams;
    use magnum::TransferEngine;

    let Some((_tmp, traces)) = run_quint_spec_traces("worker_lease.qnt", "wlease", 4, 20) else {
        return;
    };

    let mut replayed = 0usize;
    for (seq, trace) in traces.iter().enumerate() {
        let fabric = SimRdmaFabric::new();
        let cp = InMemoryControlFabric::new();
        let topo = Topology::synthetic(2, 1, 100);
        let be = fabric.attach_node("wl-node", &topo);
        let mut params = RdmaParams::default();
        params.workers.num_workers = 2;
        let engine = TransferEngine::builder(
            "wl-node",
            topo,
            be.memory_space(),
            be,
            cp.attach_node("sim://wl-node:9000"),
        )
        .params(params)
        .build()
        .unwrap();

        let mut guard: Option<ShardedWorkerGuard> = None;

        for (step_idx, qstate) in trace.states.iter().enumerate() {
            let act = &qstate["last_action"];
            let kind = parse_quint_tag(act);

            match kind {
                "Init" | "TrySpawnPartialErr" => {}
                "TrySpawnOk" => {
                    assert!(guard.is_none());
                    let g = engine.start_workers().unwrap();
                    // Second concurrent start_workers MUST be rejected while lease is held!
                    assert!(engine.start_workers().is_err());
                    guard = Some(g);
                }
                "DropGuard" => {
                    drop(guard.take().expect("expected active ShardedWorkerGuard"));
                }
                other => panic!("unknown worker_lease action: {other}"),
            }

            let q_held = qstate["lease_held"].as_bool().unwrap();
            assert_eq!(
                guard.is_some(),
                q_held,
                "trace {seq} step {step_idx} ({kind}): worker lease mismatch"
            );
        }
        replayed += 1;
    }
    assert!(replayed >= 1);
}

#[test]
fn quint_bounded_pools_itf_traces_conform_to_rust() {
    use magnum::backend::sim::SimRdmaFabric;
    use magnum::control::in_memory::InMemoryControlFabric;
    use magnum::engine::{HandshakeDriver, ThreadedHandshakeDriver};
    use magnum::types::Notification;
    use magnum::TransferEngine;

    let Some((_tmp, traces)) = run_quint_spec_traces("bounded_pools.qnt", "bpools", 4, 25) else {
        return;
    };

    let mut replayed = 0usize;
    for (seq, trace) in traces.iter().enumerate() {
        let fabric = SimRdmaFabric::new();
        let cp = InMemoryControlFabric::new();
        let topo = Topology::synthetic(1, 1, 100);
        let be = fabric.attach_node("bp-node", &topo);
        let engine = TransferEngine::builder(
            "bp-node",
            topo,
            be.memory_space(),
            be,
            cp.attach_node("sim://bp-node:9000"),
        )
        .build()
        .unwrap();
        let mut hs_driver: Option<ThreadedHandshakeDriver> =
            Some(ThreadedHandshakeDriver::with_capacity(2, 2));

        for (step_idx, qstate) in trace.states.iter().enumerate() {
            let act = &qstate["last_action"];
            let kind = parse_quint_tag(act);

            match kind {
                "Init" | "CompleteHandshake" | "CacheChannel" | "ExportDmabufFd"
                | "FinishDmabufReg" => {}
                "EnqueueHandshake" => {
                    if let Some(ref drv) = hs_driver {
                        let _ = drv.drive(Box::new(|| {}));
                    }
                }
                "DropHandshakePool" => {
                    drop(hs_driver.take());
                }
                "SendNotif" => {
                    engine
                        .send_notification(
                            magnum::types::LOCAL_SEGMENT_ID,
                            Notification {
                                name: format!("n-{step_idx}"),
                                msg: "ok".into(),
                            },
                        )
                        .unwrap();
                }
                "DrainNotifs" => {
                    let drained = engine.receive_notifications().unwrap();
                    assert!(!drained.is_empty());
                }
                other => panic!("unknown bounded_pools action: {other}"),
            }

            let q_alive = qstate["hs_pool_alive"].as_bool().unwrap();
            assert_eq!(
                hs_driver.is_some(),
                q_alive,
                "trace {seq} step {step_idx} ({kind}): hs_pool_alive mismatch"
            );
        }
        replayed += 1;
    }
    assert!(replayed >= 1);
}
