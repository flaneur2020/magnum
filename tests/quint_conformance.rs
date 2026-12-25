//! Quint-to-Rust Model-Based Conformance Tests.
//!
//! Runs `quint run` on `quint/rdma_transfer_engine.qnt` to generate random
//! invariant-checked ITF traces, then replays every single step of every trace
//! against the Rust [`ProtocolMachine`], asserting:
//! 1. Every Rust safety invariant holds after every step.
//! 2. Rust's `now_ns`, `tasks`, `slices`, `endpoints` (including `qp_wr_depth`
//!    and `inflight_count`), and `sieve_waiting` match the Quint model state
//!    1-to-1 at every step.

use std::collections::BTreeSet;
use std::process::Command;

use serde_json::Value;
use magnum::protocol::itf::{itf_as_map, itf_as_set, itf_as_u64, itf_as_usize, ItfTrace};
use magnum::protocol::{
    EndpointStatus, EngineAction, ProtocolConfig, ProtocolMachine, SliceState,
};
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

    // 4. Endpoints & WR depths
    let q_eps = itf_as_map(&qstate["endpoints"]).unwrap();
    assert_eq!(
        st.endpoints.len(),
        q_eps.len(),
        "step {step_idx}: endpoint count mismatch"
    );
    for pair in q_eps {
        let ep_id = EndpointId(itf_as_u64(&pair[0]).unwrap());
        let qe = &pair[1];
        let re = st.endpoints.get(&ep_id).expect("missing endpoint in Rust");
        let expected_ep_status = match parse_quint_tag(&qe["status"]) {
            "EHandshaking" => EndpointStatus::Handshaking,
            "EReady" => EndpointStatus::Ready,
            "EReset" => EndpointStatus::Reset,
            "EReclaimed" => EndpointStatus::Reclaimed,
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

    // 5. SIEVE waiting_list
    let q_waiting: BTreeSet<EndpointId> = itf_as_set(&qstate["sieve_waiting"])
        .unwrap()
        .iter()
        .map(|v| EndpointId(itf_as_u64(v).unwrap()))
        .collect();
    assert_eq!(
        st.sieve.waiting_ids(),
        &q_waiting,
        "step {step_idx}: sieve_waiting mismatch"
    );
}

fn replay_itf_trace(trace: &ItfTrace) {
    let cfg = quint_model_config();
    let block_size = cfg.block_size;
    let mut machine = ProtocolMachine::new(cfg);

    // Pre-allocate BatchId(1) to host tasks submitted by the Quint trace
    machine
        .step(EngineAction::AllocateBatch { max_size: 64 })
        .unwrap();
    machine.check_invariants().unwrap();

    for (idx, qstate) in trace.states.iter().enumerate() {
        let act = &qstate["last_action"];
        let kind = act["kind"].as_str().expect("missing last_action.kind");
        let a1 = itf_as_u64(&act["arg1"]).unwrap();
        let a2 = itf_as_u64(&act["arg2"]).unwrap();
        let a3 = itf_as_u64(&act["arg3"]).unwrap();
        let a4 = itf_as_u64(&act["arg4"]).unwrap();

        match kind {
            "Init" => {}
            "Tick" => {
                machine.step(EngineAction::Tick { now_ns: a1 }).unwrap();
            }
            "SubmitTask" => {
                let n_slices = a1;
                let req = TransferRequest {
                    opcode: OpCode::Write,
                    source_addr: 0x1000,
                    target_id: SegmentId(1),
                    target_addr: 0x2000,
                    length: n_slices * block_size,
                };
                machine
                    .step(EngineAction::SubmitTransfer {
                        batch_id: BatchId(1),
                        requests: vec![req],
                        notification: None,
                        now_ns: a2,
                    })
                    .unwrap();
            }
            "CreateEndpoint" => {
                let victim_id = a3;
                if victim_id != 0 {
                    // Align nondeterministic Quint eviction victim with Rust SIEVE
                    machine
                        .state_mut()
                        .sieve
                        .remove_by_id(EndpointId(victim_id));
                }
                let path = PostPath {
                    local_nic: NicId(a1 as usize),
                    remote_segment: SegmentId(1),
                    remote_nic: NicId(a2 as usize),
                };
                machine
                    .step(EngineAction::CreateEndpoint { path })
                    .unwrap();
            }
            "EndpointConnected" => {
                machine
                    .step(EngineAction::EndpointConnected {
                        ep_id: EndpointId(a1),
                    })
                    .unwrap();
            }
            "EndpointConnectFailed" => {
                machine
                    .step(EngineAction::EndpointConnectFailed {
                        ep_id: EndpointId(a1),
                        now_ns: a2,
                    })
                    .unwrap();
            }
            "ScheduleSlice" => {
                machine
                    .step(EngineAction::ScheduleSlice {
                        slice_id: SliceId(a1),
                        ep_id: EndpointId(a2),
                        qp_index: a3 as usize,
                        now_ns: a4,
                    })
                    .unwrap();
            }
            "CompleteSliceOk" => {
                machine
                    .step(EngineAction::CompleteSliceOk {
                        slice_id: SliceId(a1),
                        now_ns: a2,
                    })
                    .unwrap();
            }
            "CompleteSliceErr" => {
                machine
                    .step(EngineAction::CompleteSliceErr {
                        slice_id: SliceId(a1),
                        is_flush: a2 != 0,
                        now_ns: a3,
                    })
                    .unwrap();
            }
            "TimeoutSlice" => {
                machine
                    .step(EngineAction::TimeoutSlice {
                        slice_id: SliceId(a1),
                        now_ns: a2,
                    })
                    .unwrap();
            }
            "ReclaimEndpoint" => {
                machine
                    .step(EngineAction::ReclaimEndpoint {
                        ep_id: EndpointId(a1),
                    })
                    .unwrap();
            }
            "RailRecover" => {
                machine
                    .step(EngineAction::RailRecover {
                        local_nic: NicId(a1 as usize),
                        remote_nic: NicId(a2 as usize),
                    })
                    .unwrap();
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
    // Check if `quint` CLI is available in PATH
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
        .arg("--seed=0x20261224")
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
