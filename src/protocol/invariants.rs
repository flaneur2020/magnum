//! Runtime safety invariant checks for [`ProtocolMachine`], mirroring
//! `all_invariants` in `quint/rdma_transfer_engine.qnt`.

use std::collections::BTreeMap;

use crate::error::InvariantViolation;
use crate::protocol::machine::ProtocolMachine;
use crate::protocol::state::SliceState;
use crate::types::{EndpointId, NicId, TransferStatus};

impl ProtocolMachine {
    /// Check all formal safety invariants mirrored in `quint/rdma_transfer_engine.qnt`.
    pub fn check_invariants(&self) -> std::result::Result<(), InvariantViolation> {
        self.state().sieve.check_invariants()?;
        let (actual_qp_depth, actual_ep_inflight, actual_nic_bytes) =
            self.check_slice_invariants()?;
        self.check_endpoint_invariants(&actual_qp_depth, &actual_ep_inflight)?;
        self.check_quota_invariants(&actual_nic_bytes)?;
        self.check_task_invariants()?;
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn check_slice_invariants(
        &self,
    ) -> std::result::Result<
        (
            BTreeMap<(EndpointId, usize), usize>,
            BTreeMap<EndpointId, usize>,
            BTreeMap<NicId, u128>,
        ),
        InvariantViolation,
    > {
        let state = self.state();
        let mut actual_qp_depth: BTreeMap<(EndpointId, usize), usize> = BTreeMap::new();
        let mut actual_ep_inflight: BTreeMap<EndpointId, usize> = BTreeMap::new();
        let mut actual_nic_bytes: BTreeMap<NicId, u128> = BTreeMap::new();
        let mut expected_queued = 0usize;
        let mut expected_inflight = 0usize;

        for slice in state.slices.values() {
            if slice.retry_count > state.config.max_retry_count {
                return Err(InvariantViolation(format!(
                    "slice {:?} retry_count {} > max {}",
                    slice.id, slice.retry_count, state.config.max_retry_count
                )));
            }
            match slice.state {
                SliceState::Queued => {
                    expected_queued += 1;
                    if !state.queued_slices.contains(&slice.id) {
                        return Err(InvariantViolation(format!(
                            "queued slice {:?} missing from queued_slices index",
                            slice.id
                        )));
                    }
                }
                SliceState::Inflight { ep_id, qp_index } => {
                    expected_inflight += 1;
                    if !state.inflight_slices.contains(&slice.id) {
                        return Err(InvariantViolation(format!(
                            "inflight slice {:?} missing from inflight_slices index",
                            slice.id
                        )));
                    }
                    *actual_qp_depth.entry((ep_id, qp_index)).or_insert(0) += 1;
                    *actual_ep_inflight.entry(ep_id).or_insert(0) += 1;

                    let ep = state.endpoints.get(&ep_id).ok_or_else(|| {
                        InvariantViolation(format!(
                            "inflight slice {:?} references missing/reclaimed endpoint {:?}",
                            slice.id, ep_id
                        ))
                    })?;
                    let entry = actual_nic_bytes.entry(ep.path.local_nic).or_insert(0);
                    *entry = entry.saturating_add(slice.length as u128);
                }
                _ => {}
            }
        }

        if expected_queued != state.queued_slices.len() {
            return Err(InvariantViolation(format!(
                "queued_slices index len {} != actual {expected_queued}",
                state.queued_slices.len()
            )));
        }
        if expected_inflight != state.inflight_slices.len() {
            return Err(InvariantViolation(format!(
                "inflight_slices index len {} != actual {expected_inflight}",
                state.inflight_slices.len()
            )));
        }

        Ok((actual_qp_depth, actual_ep_inflight, actual_nic_bytes))
    }

    fn check_endpoint_invariants(
        &self,
        actual_qp_depth: &BTreeMap<(EndpointId, usize), usize>,
        actual_ep_inflight: &BTreeMap<EndpointId, usize>,
    ) -> std::result::Result<(), InvariantViolation> {
        let state = self.state();
        for ep in state.endpoints.values() {
            let expected_ep_inflight = actual_ep_inflight.get(&ep.id).copied().unwrap_or(0);
            if ep.inflight_count != expected_ep_inflight {
                return Err(InvariantViolation(format!(
                    "endpoint {:?} inflight_count {} != actual {}",
                    ep.id, ep.inflight_count, expected_ep_inflight
                )));
            }
            let mut sum_qp = 0usize;
            for (q, &depth) in ep.qp_wr_depth.iter().enumerate() {
                if depth > state.config.max_qp_wr {
                    return Err(InvariantViolation(format!(
                        "endpoint {:?} qp {q} wr_depth {depth} > max {}",
                        ep.id, state.config.max_qp_wr
                    )));
                }
                let expected_q = actual_qp_depth.get(&(ep.id, q)).copied().unwrap_or(0);
                if depth != expected_q {
                    return Err(InvariantViolation(format!(
                        "endpoint {:?} qp {q} wr_depth {depth} != actual {expected_q}",
                        ep.id
                    )));
                }
                sum_qp += depth;
            }
            if sum_qp != ep.inflight_count {
                return Err(InvariantViolation(format!(
                    "endpoint {:?} sum(qp_wr_depth) {sum_qp} != inflight_count {}",
                    ep.id, ep.inflight_count
                )));
            }
        }
        Ok(())
    }

    fn check_quota_invariants(
        &self,
        actual_nic_bytes: &BTreeMap<NicId, u128>,
    ) -> std::result::Result<(), InvariantViolation> {
        let state = self.state();
        for (&nic, entry) in state.quota.devices() {
            let expected = actual_nic_bytes.get(&nic).copied().unwrap_or(0);
            if entry.active_bytes() != expected {
                return Err(InvariantViolation(format!(
                    "quota conservation violated on {nic:?}: active_bytes={} != inflight_sum={expected}",
                    entry.active_bytes()
                )));
            }
        }
        for (&nic, &expected) in actual_nic_bytes {
            let actual = state.quota.active_bytes(nic);
            if actual != expected {
                return Err(InvariantViolation(format!(
                    "quota conservation violated on {nic:?}: active_bytes={actual} != inflight_sum={expected}"
                )));
            }
        }
        Ok(())
    }

    fn check_task_invariants(&self) -> std::result::Result<(), InvariantViolation> {
        let state = self.state();
        for task in state.tasks.values() {
            if task.success_slices + task.failed_slices != task.resolved_slices {
                return Err(InvariantViolation(format!(
                    "task {:?}: success({}) + failed({}) != resolved({})",
                    task.id, task.success_slices, task.failed_slices, task.resolved_slices
                )));
            }
            if task.resolved_slices > task.num_slices {
                return Err(InvariantViolation(format!(
                    "task {:?}: resolved({}) > num_slices({})",
                    task.id, task.resolved_slices, task.num_slices
                )));
            }
            let mut actual_ok = 0usize;
            let mut actual_err = 0usize;
            for &sid in &task.slice_ids {
                let s = state.slices.get(&sid).ok_or_else(|| {
                    InvariantViolation(format!(
                        "task {:?} references missing slice {:?}",
                        task.id, sid
                    ))
                })?;
                match s.state {
                    SliceState::Completed => actual_ok += 1,
                    SliceState::Failed | SliceState::Timeout | SliceState::Canceled => {
                        actual_err += 1
                    }
                    SliceState::Queued | SliceState::Inflight { .. } => {}
                }
            }
            if actual_ok != task.success_slices || actual_err != task.failed_slices {
                return Err(InvariantViolation(format!(
                    "task {:?}: slice states ({actual_ok} ok, {actual_err} err) != counters ({} ok, {} err)",
                    task.id, task.success_slices, task.failed_slices
                )));
            }
            if task.resolved_slices == task.num_slices {
                if task.success_slices == task.num_slices {
                    if task.status != TransferStatus::Completed {
                        return Err(InvariantViolation(format!(
                            "task {:?} all slices succeeded but status is {:?}",
                            task.id, task.status
                        )));
                    }
                } else if !task.status.is_terminal() || task.status == TransferStatus::Completed {
                    return Err(InvariantViolation(format!(
                        "task {:?} had failed slices but status is {:?}",
                        task.id, task.status
                    )));
                }
            } else if task.status != TransferStatus::Pending {
                return Err(InvariantViolation(format!(
                    "task {:?} still unresolved ({}/{}) but status is {:?}",
                    task.id, task.resolved_slices, task.num_slices, task.status
                )));
            }
        }
        Ok(())
    }
}
