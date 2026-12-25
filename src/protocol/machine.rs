use std::collections::BTreeMap;

use crate::error::{InvariantViolation, MagnumError, Result};
use crate::protocol::action::{EngineAction, EngineEffect, StepOutcome};
use crate::protocol::state::{
    BatchRecord, EndpointRecord, EndpointStatus, EngineState, ProtocolConfig, SliceRecord,
    SliceState, TaskRecord,
};
use crate::topology::Topology;
use crate::types::{
    BatchId, EndpointId, NicId, Notification, PostPath, SegmentId, SliceId, TaskId, TaskStatus,
    TimestampNs, TransferRequest, TransferStatus, LOCAL_SEGMENT_ID,
};

/// Pure, deterministic protocol state machine for the RDMA transfer engine.
///
/// Encapsulates all protocol state (`sieve`, per-peer `peer_rails`, `quota`,
/// slice indexes, and endpoints) without exposing `state_mut()`. Mirrors
/// `quint/rdma_transfer_engine.qnt` 1-to-1 and supports runtime invariant
/// verification via [`ProtocolMachine::check_invariants`].
#[derive(Debug, Clone)]
pub struct ProtocolMachine {
    state: EngineState,
}

/// Policy controlling whether releasing an inflight slice resets its endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EndpointResetPolicy {
    None,
    IfReady,
    UnlessReset,
}

impl ProtocolMachine {
    pub fn new(config: ProtocolConfig) -> Self {
        Self {
            state: EngineState::new(config),
        }
    }

    pub fn from_state(state: EngineState) -> Self {
        Self { state }
    }

    /// Read-only view of the protocol state (for observability and Quint conformance).
    pub fn state(&self) -> &EngineState {
        &self.state
    }

    /// Configure local device quota and loopback rails from the local topology.
    pub fn load_local_topology(&mut self, local: &Topology) {
        self.state.quota.load_topology(local);
        self.state
            .rails_for_mut(LOCAL_SEGMENT_ID)
            .load_default_preserving(local, local);
    }

    /// Configure rails for a specific peer segment without disturbing other
    /// peers' rail states or clearing active cooldowns.
    pub fn load_peer_topology(
        &mut self,
        remote_segment: SegmentId,
        local: &Topology,
        remote: &Topology,
    ) {
        self.state.quota.load_topology(local);
        self.state
            .rails_for_mut(remote_segment)
            .load_default_preserving(local, remote);
    }

    /// Remove per-peer rail state when a remote segment is closed.
    pub fn remove_peer_rails(&mut self, remote_segment: SegmentId) {
        self.state.peer_rails.remove(&remote_segment);
    }

    /// Pure read-only route selection combining `DeviceQuota` and per-peer `RailMonitor`.
    /// Does NOT mutate quota; quota is debited atomically in `ScheduleSlice`.
    pub fn select_route(
        &self,
        local_cands: &[NicId],
        remote_segment: SegmentId,
        remote_cands: &[NicId],
        length: u64,
        now_ns: TimestampNs,
    ) -> Option<PostPath> {
        let peer_rails = self.state.rails_for(remote_segment);
        let is_rail_up = |l: NicId, r: NicId| match peer_rails {
            Some(rm) => rm.is_available_at(l, r, now_ns),
            None => true,
        };

        let healthy_locals: Vec<NicId> = local_cands
            .iter()
            .copied()
            .filter(|&l| remote_cands.iter().any(|&r| is_rail_up(l, r)))
            .collect();

        let pick_from = if !healthy_locals.is_empty() {
            &healthy_locals[..]
        } else {
            local_cands
        };

        let local_nic = self.state.quota.choose_best(length, pick_from)?;
        let direct_remote = peer_rails
            .and_then(|rm| rm.direct_rails.get(&local_nic).copied())
            .filter(|r| remote_cands.contains(r) && is_rail_up(local_nic, *r));

        let remote_nic = direct_remote
            .or_else(|| {
                remote_cands
                    .iter()
                    .copied()
                    .find(|&r| is_rail_up(local_nic, r))
            })
            .or_else(|| remote_cands.first().copied())?;

        Some(PostPath {
            local_nic,
            remote_segment,
            remote_nic,
        })
    }

    /// Look up the active endpoint (and its status) for `path` without mutating state.
    pub fn active_endpoint_for(&self, path: &PostPath) -> Option<(EndpointId, EndpointStatus)> {
        let ep_id = self.state.sieve.peek(path)?;
        let ep = self.state.endpoints.get(&ep_id)?;
        Some((ep_id, ep.status))
    }

    /// Find the first QP index (starting at `start_qp`) on `ep_id` with available WR capacity.
    pub fn find_ready_qp(&self, ep_id: EndpointId, start_qp: usize) -> Option<usize> {
        let ep = self.state.endpoints.get(&ep_id)?;
        if ep.status != EndpointStatus::Ready {
            return None;
        }
        let num_qps = ep.qp_wr_depth.len();
        if num_qps == 0 {
            return None;
        }
        let max_wr = self.state.config.max_qp_wr;
        let start = start_qp % num_qps;
        (0..num_qps)
            .map(|i| (start + i) % num_qps)
            .find(|&q| ep.qp_wr_depth[q] < max_wr)
    }

    /// O(active): snapshot of currently queued slice IDs.
    pub fn queued_slice_ids(&self) -> Vec<SliceId> {
        self.state.queued_slices.iter().copied().collect()
    }

    /// O(active): inflight and queued slice IDs that have exceeded `slice_timeout_ns` at `now_ns`.
    pub fn timed_out_slice_ids(&self, now_ns: TimestampNs) -> Vec<SliceId> {
        let timeout_ns = self.state.config.slice_timeout_ns;
        self.state
            .inflight_slices
            .iter()
            .chain(self.state.queued_slices.iter())
            .copied()
            .filter(|sid| {
                self.state
                    .slices
                    .get(sid)
                    .map(|s| now_ns.saturating_sub(s.enqueue_ts) >= timeout_ns)
                    .unwrap_or(false)
            })
            .collect()
    }

    /// O(waiting): waiting endpoints with `inflight_count == 0` and no in-flight handshake
    /// ready for reclamation.
    pub fn reclaimable_endpoint_ids(&self) -> Vec<EndpointId> {
        self.state
            .sieve
            .waiting_ids()
            .iter()
            .copied()
            .filter(|id| {
                self.state
                    .endpoints
                    .get(id)
                    .map(|ep| ep.inflight_count == 0 && ep.status != EndpointStatus::Handshaking)
                    .unwrap_or(false)
            })
            .collect()
    }

    /// Execute one atomic protocol transition and return emitted side-effect commands.
    pub fn step(&mut self, action: EngineAction) -> Result<StepOutcome> {
        let mut out = StepOutcome::default();
        match action {
            EngineAction::Tick { now_ns } => self.handle_tick(now_ns)?,
            EngineAction::AllocateBatch { max_size } => {
                self.handle_allocate_batch(max_size, &mut out)?
            }
            EngineAction::FreeBatch { batch_id } => self.handle_free_batch(batch_id)?,
            EngineAction::SubmitTransfer {
                batch_id,
                requests,
                notification,
                now_ns,
            } => self.handle_submit_transfer(batch_id, requests, notification, now_ns, &mut out)?,
            EngineAction::CreateEndpoint { path } => self.handle_create_endpoint(path, &mut out)?,
            EngineAction::EndpointConnected { ep_id } => self.handle_endpoint_connected(ep_id)?,
            EngineAction::EndpointConnectFailed { ep_id, now_ns } => {
                self.handle_endpoint_connect_failed(ep_id, now_ns, &mut out)?
            }
            EngineAction::ScheduleSlice {
                slice_id,
                ep_id,
                qp_index,
                now_ns,
            } => self.handle_schedule_slice(slice_id, ep_id, qp_index, now_ns, &mut out)?,
            EngineAction::CompleteSliceOk { slice_id, now_ns } => {
                self.handle_complete_slice_ok(slice_id, now_ns, &mut out)?
            }
            EngineAction::CompleteSliceErr {
                slice_id,
                is_flush,
                now_ns,
            } => self.handle_complete_slice_err(slice_id, is_flush, now_ns, &mut out)?,
            EngineAction::TimeoutSlice { slice_id, now_ns } => {
                self.handle_timeout_slice(slice_id, now_ns, &mut out)?
            }
            EngineAction::CancelSlice { slice_id } => self.handle_cancel_slice(slice_id, &mut out)?,
            EngineAction::ResetEndpoint { ep_id, now_ns } => {
                self.handle_reset_endpoint(ep_id, now_ns, &mut out)?
            }
            EngineAction::ReclaimEndpoint { ep_id } => {
                self.handle_reclaim_endpoint(ep_id, &mut out)?
            }
            EngineAction::RailRecover {
                remote_segment,
                local_nic,
                remote_nic,
            } => self.handle_rail_recover(remote_segment, local_nic, remote_nic),
        }
        Ok(out)
    }

    // =========================================================================
    // Focused per-action transition handlers (mirroring Quint actions 1-to-1)
    // =========================================================================

    fn handle_tick(&mut self, now_ns: TimestampNs) -> Result<()> {
        if now_ns < self.state.now_ns {
            return Err(MagnumError::InvalidState(format!(
                "clock cannot move backward: {} < {}",
                now_ns, self.state.now_ns
            )));
        }
        self.state.now_ns = now_ns;
        Ok(())
    }

    fn handle_allocate_batch(&mut self, max_size: usize, out: &mut StepOutcome) -> Result<()> {
        if max_size == 0 {
            return Err(MagnumError::InvalidArgument(
                "batch max_size must be > 0".into(),
            ));
        }
        let id = BatchId(self.state.next_batch_id);
        self.state.next_batch_id += 1;
        self.state.batches.insert(
            id,
            BatchRecord {
                id,
                max_size,
                task_ids: Vec::new(),
                notification: None,
                notification_sent: false,
            },
        );
        out.created_batch = Some(id);
        Ok(())
    }

    fn handle_free_batch(&mut self, batch_id: BatchId) -> Result<()> {
        let batch = self
            .state
            .batches
            .get(&batch_id)
            .ok_or_else(|| MagnumError::NotFound(format!("batch {batch_id:?}")))?;

        for &tid in &batch.task_ids {
            if let Some(task) = self.state.tasks.get(&tid) {
                if !task.status.is_terminal() {
                    return Err(MagnumError::Busy(format!(
                        "batch {batch_id:?} still has pending tasks"
                    )));
                }
            }
        }

        let batch = self.state.batches.remove(&batch_id).unwrap();
        for tid in batch.task_ids {
            if let Some(task) = self.state.tasks.remove(&tid) {
                for sid in task.slice_ids {
                    self.state.queued_slices.remove(&sid);
                    self.state.inflight_slices.remove(&sid);
                    self.state.slices.remove(&sid);
                }
            }
        }
        Ok(())
    }

    fn handle_submit_transfer(
        &mut self,
        batch_id: BatchId,
        requests: Vec<TransferRequest>,
        notification: Option<(SegmentId, Notification)>,
        now_ns: TimestampNs,
        out: &mut StepOutcome,
    ) -> Result<()> {
        let (current_len, max_size, has_notif) = {
            let b = self
                .state
                .batches
                .get(&batch_id)
                .ok_or_else(|| MagnumError::NotFound(format!("batch {batch_id:?}")))?;
            (b.task_ids.len(), b.max_size, b.notification.is_some())
        };
        if current_len
            .checked_add(requests.len())
            .is_none_or(|total| total > max_size)
        {
            return Err(MagnumError::InvalidArgument(format!(
                "batch capacity {max_size} exceeded by {}",
                current_len.saturating_add(requests.len())
            )));
        }
        if notification.is_some() && has_notif {
            return Err(MagnumError::InvalidState(format!(
                "batch {batch_id:?} already has a notification attached"
            )));
        }

        // Validate address + length bounds before mutating any state.
        for req in &requests {
            if req.source_addr.checked_add(req.length).is_none()
                || req.target_addr.checked_add(req.length).is_none()
            {
                return Err(MagnumError::InvalidArgument(format!(
                    "transfer address + length overflow: src={:#x}, dst={:#x}, len={}",
                    req.source_addr, req.target_addr, req.length
                )));
            }
        }

        self.advance_clock(now_ns);

        let block_size = self.state.config.block_size.max(1);
        let mut created_task_ids = Vec::with_capacity(requests.len());

        for req in requests {
            let task_id = TaskId(self.state.next_task_id);
            self.state.next_task_id += 1;

            let mut slice_ids = Vec::new();
            if req.length == 0 {
                self.state.tasks.insert(
                    task_id,
                    TaskRecord {
                        id: task_id,
                        batch_id,
                        request: req,
                        slice_ids,
                        num_slices: 0,
                        success_slices: 0,
                        failed_slices: 0,
                        resolved_slices: 0,
                        transferred_bytes: 0,
                        first_error: None,
                        status: TransferStatus::Completed,
                    },
                );
            } else {
                let mut offset = 0u64;
                while offset < req.length {
                    let len = (req.length - offset).min(block_size);
                    let slice_id = SliceId(self.state.next_slice_id);
                    self.state.next_slice_id += 1;
                    self.state.slices.insert(
                        slice_id,
                        SliceRecord {
                            id: slice_id,
                            task_id,
                            opcode: req.opcode,
                            source_addr: req.source_addr + offset,
                            target_segment: req.target_id,
                            target_addr: req.target_addr + offset,
                            length: len,
                            state: SliceState::Queued,
                            retry_count: 0,
                            enqueue_ts: self.state.now_ns,
                            submit_ts: 0,
                        },
                    );
                    self.state.queued_slices.insert(slice_id);
                    slice_ids.push(slice_id);
                    out.created_slices.push(slice_id);
                    offset += len;
                }
                let num_slices = slice_ids.len();
                self.state.tasks.insert(
                    task_id,
                    TaskRecord {
                        id: task_id,
                        batch_id,
                        request: req,
                        slice_ids,
                        num_slices,
                        success_slices: 0,
                        failed_slices: 0,
                        resolved_slices: 0,
                        transferred_bytes: 0,
                        first_error: None,
                        status: TransferStatus::Pending,
                    },
                );
            }
            created_task_ids.push(task_id);
        }

        let batch = self.state.batches.get_mut(&batch_id).unwrap();
        batch.task_ids.extend(created_task_ids);
        if notification.is_some() {
            batch.notification = notification;
        }
        self.maybe_emit_batch_notification(batch_id, &mut out.effects);
        Ok(())
    }

    fn handle_create_endpoint(&mut self, path: PostPath, out: &mut StepOutcome) -> Result<()> {
        if self.state.sieve.peek(&path).is_some() {
            return Err(MagnumError::InvalidState(format!(
                "endpoint already active for path {path:?}"
            )));
        }
        let ep_id = EndpointId(self.state.next_endpoint_id);
        self.state.next_endpoint_id += 1;
        let record = EndpointRecord::new(ep_id, path, self.state.config.num_qps_per_endpoint);
        self.state.endpoints.insert(ep_id, record);
        self.state.sieve.insert(path, ep_id);
        out.created_endpoint = Some(ep_id);
        out.effects
            .push(EngineEffect::InitiateHandshake { ep_id, path });
        Ok(())
    }

    fn handle_endpoint_connected(&mut self, ep_id: EndpointId) -> Result<()> {
        let ep = self
            .state
            .endpoints
            .get_mut(&ep_id)
            .ok_or_else(|| MagnumError::NotFound(format!("endpoint {ep_id:?}")))?;
        if ep.status != EndpointStatus::Handshaking {
            return Err(MagnumError::InvalidState(format!(
                "EndpointConnected requires Handshaking, got {:?}",
                ep.status
            )));
        }
        ep.status = EndpointStatus::Ready;
        Ok(())
    }

    fn handle_endpoint_connect_failed(
        &mut self,
        ep_id: EndpointId,
        now_ns: TimestampNs,
        out: &mut StepOutcome,
    ) -> Result<()> {
        let path = {
            let ep = self
                .state
                .endpoints
                .get_mut(&ep_id)
                .ok_or_else(|| MagnumError::NotFound(format!("endpoint {ep_id:?}")))?;
            if ep.status != EndpointStatus::Handshaking {
                return Err(MagnumError::InvalidState(format!(
                    "EndpointConnectFailed requires Handshaking, got {:?}",
                    ep.status
                )));
            }
            ep.status = EndpointStatus::Reset;
            ep.path
        };
        self.advance_clock(now_ns);
        self.state.sieve.remove_by_id(ep_id);
        let now = self.state.now_ns;
        self.state
            .rails_for_mut(path.remote_segment)
            .mark_failed(path.local_nic, path.remote_nic, now);
        out.effects.push(EngineEffect::ResetEndpointQps { ep_id });
        Ok(())
    }

    fn handle_schedule_slice(
        &mut self,
        slice_id: SliceId,
        ep_id: EndpointId,
        qp_index: usize,
        now_ns: TimestampNs,
        out: &mut StepOutcome,
    ) -> Result<()> {
        let (slice_len, target_segment) = {
            let slice = self
                .state
                .slices
                .get(&slice_id)
                .ok_or_else(|| MagnumError::NotFound(format!("slice {slice_id:?}")))?;
            if slice.state != SliceState::Queued {
                return Err(MagnumError::InvalidState(format!(
                    "ScheduleSlice requires Queued, got {:?}",
                    slice.state
                )));
            }
            (slice.length, slice.target_segment)
        };

        let (ep_path, qp_full) = {
            let ep = self
                .state
                .endpoints
                .get(&ep_id)
                .ok_or_else(|| MagnumError::NotFound(format!("endpoint {ep_id:?}")))?;
            if ep.status != EndpointStatus::Ready {
                return Err(MagnumError::InvalidState(format!(
                    "ScheduleSlice requires Ready endpoint, got {:?}",
                    ep.status
                )));
            }
            if ep.path.remote_segment != target_segment {
                return Err(MagnumError::InvalidArgument(format!(
                    "endpoint {ep_id:?} targets {:?}, cannot schedule slice for {:?}",
                    ep.path.remote_segment, target_segment
                )));
            }
            if qp_index >= ep.qp_wr_depth.len() {
                return Err(MagnumError::InvalidArgument(format!(
                    "qp_index {qp_index} out of range {}",
                    ep.qp_wr_depth.len()
                )));
            }
            (ep.path, ep.qp_wr_depth[qp_index] >= self.state.config.max_qp_wr)
        };

        self.advance_clock(now_ns);

        // Backpressure is a normal outcome, not an error.
        if qp_full {
            out.scheduled = false;
            return Ok(());
        }

        if self.state.sieve.peek(&ep_path) == Some(ep_id) {
            let _ = self.state.sieve.get(&ep_path);
        }

        let ep_mut = self.state.endpoints.get_mut(&ep_id).unwrap();
        ep_mut.qp_wr_depth[qp_index] += 1;
        ep_mut.inflight_count += 1;

        self.state.quota.debit(ep_path.local_nic, slice_len);
        self.state.queued_slices.remove(&slice_id);
        self.state.inflight_slices.insert(slice_id);

        let slice_mut = self.state.slices.get_mut(&slice_id).unwrap();
        slice_mut.state = SliceState::Inflight { ep_id, qp_index };
        slice_mut.submit_ts = self.state.now_ns;

        out.scheduled = true;
        out.effects.push(EngineEffect::PostRdmaWr {
            slice_id,
            ep_id,
            qp_index,
            opcode: slice_mut.opcode,
            source_addr: slice_mut.source_addr,
            target_segment: slice_mut.target_segment,
            target_addr: slice_mut.target_addr,
            length: slice_mut.length,
        });
        Ok(())
    }

    /// Shared teardown for an `Inflight` slice leaving the wire (completion, error, or timeout):
    /// decrements QP depth & endpoint `inflight_count`, credits `DeviceQuota`, removes from
    /// `inflight_slices`, and optionally transitions the endpoint to `Reset` + SIEVE removal.
    ///
    /// Returns `Ok(None)` if `slice_id` is no longer `Inflight`, or `Ok(Some((task_id, length, path)))`.
    fn release_inflight_slice(
        &mut self,
        slice_id: SliceId,
        reset_policy: EndpointResetPolicy,
        record_latency: bool,
        effects: &mut Vec<EngineEffect>,
    ) -> Result<Option<(TaskId, u64, PostPath)>> {
        let slice = self
            .state
            .slices
            .get(&slice_id)
            .ok_or_else(|| MagnumError::NotFound(format!("slice {slice_id:?}")))?;
        let SliceState::Inflight { ep_id, qp_index } = slice.state else {
            return Ok(None);
        };
        let task_id = slice.task_id;
        let length = slice.length;
        let latency_sec =
            record_latency.then(|| (self.state.now_ns.saturating_sub(slice.submit_ts) as f64) / 1e9);

        let (path, should_reset_ep) = {
            let ep = self
                .state
                .endpoints
                .get_mut(&ep_id)
                .ok_or_else(|| MagnumError::NotFound(format!("endpoint {ep_id:?}")))?;
            ep.qp_wr_depth[qp_index] -= 1;
            ep.inflight_count -= 1;
            let needs_reset = match reset_policy {
                EndpointResetPolicy::None => false,
                EndpointResetPolicy::IfReady => ep.status == EndpointStatus::Ready,
                EndpointResetPolicy::UnlessReset => ep.status != EndpointStatus::Reset,
            };
            if needs_reset {
                ep.status = EndpointStatus::Reset;
            }
            (ep.path, needs_reset)
        };

        self.state.quota.credit(path.local_nic, length, latency_sec);
        self.state.inflight_slices.remove(&slice_id);

        if should_reset_ep {
            self.state.sieve.remove_by_id(ep_id);
            effects.push(EngineEffect::ResetEndpointQps { ep_id });
        }

        Ok(Some((task_id, length, path)))
    }

    fn handle_complete_slice_ok(
        &mut self,
        slice_id: SliceId,
        now_ns: TimestampNs,
        out: &mut StepOutcome,
    ) -> Result<()> {
        if !self.state.slices.contains_key(&slice_id) {
            return Err(MagnumError::NotFound(format!("slice {slice_id:?}")));
        }
        self.advance_clock(now_ns);
        let Some((task_id, length, _)) = self.release_inflight_slice(
            slice_id,
            EndpointResetPolicy::None,
            true,
            &mut out.effects,
        )?
        else {
            return Ok(());
        };
        let slice_mut = self.state.slices.get_mut(&slice_id).unwrap();
        slice_mut.state = SliceState::Completed;
        out.terminated_slice = Some((slice_mut.source_addr, slice_mut.length));
        self.resolve_slice_in_task(
            task_id,
            TransferStatus::Completed,
            length,
            &mut out.effects,
        );
        Ok(())
    }

    fn handle_complete_slice_err(
        &mut self,
        slice_id: SliceId,
        is_flush: bool,
        now_ns: TimestampNs,
        out: &mut StepOutcome,
    ) -> Result<()> {
        if !self.state.slices.contains_key(&slice_id) {
            return Err(MagnumError::NotFound(format!("slice {slice_id:?}")));
        }
        self.advance_clock(now_ns);
        let Some((task_id, _, path)) = self.release_inflight_slice(
            slice_id,
            EndpointResetPolicy::IfReady,
            false,
            &mut out.effects,
        )?
        else {
            return Ok(());
        };

        if !is_flush {
            let now = self.state.now_ns;
            self.state
                .rails_for_mut(path.remote_segment)
                .mark_failed(path.local_nic, path.remote_nic, now);
        }

        let max_retry = self.state.config.max_retry_count;
        let slice_mut = self.state.slices.get_mut(&slice_id).unwrap();
        slice_mut.retry_count += 1;
        if slice_mut.retry_count >= max_retry {
            slice_mut.state = SliceState::Failed;
            out.terminated_slice = Some((slice_mut.source_addr, slice_mut.length));
            self.resolve_slice_in_task(task_id, TransferStatus::Failed, 0, &mut out.effects);
        } else {
            slice_mut.state = SliceState::Queued;
            self.state.queued_slices.insert(slice_id);
        }
        Ok(())
    }

    fn handle_timeout_slice(
        &mut self,
        slice_id: SliceId,
        now_ns: TimestampNs,
        out: &mut StepOutcome,
    ) -> Result<()> {
        let effective_now = now_ns.max(self.state.now_ns);
        let is_queued = {
            let slice = self
                .state
                .slices
                .get(&slice_id)
                .ok_or_else(|| MagnumError::NotFound(format!("slice {slice_id:?}")))?;
            match slice.state {
                SliceState::Inflight { .. } => {
                    if effective_now.saturating_sub(slice.enqueue_ts)
                        < self.state.config.slice_timeout_ns
                    {
                        return Err(MagnumError::InvalidState(
                            "slice has not reached timeout threshold".into(),
                        ));
                    }
                    false
                }
                SliceState::Queued => {
                    if effective_now.saturating_sub(slice.enqueue_ts)
                        < self.state.config.slice_timeout_ns
                    {
                        return Err(MagnumError::InvalidState(
                            "slice has not reached timeout threshold".into(),
                        ));
                    }
                    true
                }
                _ => {
                    self.advance_clock(now_ns);
                    return Ok(());
                }
            }
        };
        self.advance_clock(now_ns);

        if is_queued {
            self.state.queued_slices.remove(&slice_id);
            let slice_mut = self.state.slices.get_mut(&slice_id).unwrap();
            let task_id = slice_mut.task_id;
            slice_mut.state = SliceState::Timeout;
            out.terminated_slice = Some((slice_mut.source_addr, slice_mut.length));
            self.resolve_slice_in_task(task_id, TransferStatus::Timeout, 0, &mut out.effects);
            return Ok(());
        }

        let Some((task_id, _, path)) = self.release_inflight_slice(
            slice_id,
            EndpointResetPolicy::UnlessReset,
            false,
            &mut out.effects,
        )?
        else {
            return Ok(());
        };

        let now = self.state.now_ns;
        self.state
            .rails_for_mut(path.remote_segment)
            .mark_failed(path.local_nic, path.remote_nic, now);

        let slice_mut = self.state.slices.get_mut(&slice_id).unwrap();
        slice_mut.state = SliceState::Timeout;
        out.terminated_slice = Some((slice_mut.source_addr, slice_mut.length));
        self.resolve_slice_in_task(task_id, TransferStatus::Timeout, 0, &mut out.effects);
        Ok(())
    }

    fn handle_cancel_slice(&mut self, slice_id: SliceId, out: &mut StepOutcome) -> Result<()> {
        let slice = self
            .state
            .slices
            .get_mut(&slice_id)
            .ok_or_else(|| MagnumError::NotFound(format!("slice {slice_id:?}")))?;
        if slice.state != SliceState::Queued {
            return Err(MagnumError::InvalidState(format!(
                "CancelSlice requires Queued, got {:?}",
                slice.state
            )));
        }
        let task_id = slice.task_id;
        slice.state = SliceState::Canceled;
        out.terminated_slice = Some((slice.source_addr, slice.length));
        self.state.queued_slices.remove(&slice_id);
        self.resolve_slice_in_task(task_id, TransferStatus::Canceled, 0, &mut out.effects);
        Ok(())
    }

    fn handle_reset_endpoint(
        &mut self,
        ep_id: EndpointId,
        now_ns: TimestampNs,
        out: &mut StepOutcome,
    ) -> Result<()> {
        let ep = self
            .state
            .endpoints
            .get_mut(&ep_id)
            .ok_or_else(|| MagnumError::NotFound(format!("endpoint {ep_id:?}")))?;
        if ep.status == EndpointStatus::Handshaking {
            return Err(MagnumError::InvalidState(format!(
                "cannot reset endpoint {:?} while handshake is in flight",
                ep_id
            )));
        }
        let path = ep.path;
        let was_reset = ep.status == EndpointStatus::Reset;
        if !was_reset {
            ep.status = EndpointStatus::Reset;
        }
        self.advance_clock(now_ns);
        if !was_reset {
            self.state.sieve.remove_by_id(ep_id);
            let now = self.state.now_ns;
            self.state
                .rails_for_mut(path.remote_segment)
                .mark_failed(path.local_nic, path.remote_nic, now);
            out.effects.push(EngineEffect::ResetEndpointQps { ep_id });
        }
        Ok(())
    }

    fn handle_reclaim_endpoint(&mut self, ep_id: EndpointId, out: &mut StepOutcome) -> Result<()> {
        let ep = self
            .state
            .endpoints
            .get(&ep_id)
            .ok_or_else(|| MagnumError::NotFound(format!("endpoint {ep_id:?}")))?;
        if ep.inflight_count > 0 {
            return Err(MagnumError::InvalidState(format!(
                "cannot reclaim endpoint {:?} with {} inflight slices",
                ep_id, ep.inflight_count
            )));
        }
        if ep.status == EndpointStatus::Handshaking {
            return Err(MagnumError::InvalidState(format!(
                "cannot reclaim endpoint {:?} while handshake is in flight",
                ep_id
            )));
        }
        if !self.state.sieve.reclaim_one(ep_id) {
            return Err(MagnumError::InvalidState(format!(
                "endpoint {:?} is not in SIEVE waiting_list",
                ep_id
            )));
        }
        self.state.endpoints.remove(&ep_id);
        out.effects.push(EngineEffect::DestroyEndpoint { ep_id });
        Ok(())
    }

    fn handle_rail_recover(
        &mut self,
        remote_segment: SegmentId,
        local_nic: NicId,
        remote_nic: NicId,
    ) {
        self.state
            .rails_for_mut(remote_segment)
            .mark_recovered(local_nic, remote_nic);
    }

    fn advance_clock(&mut self, now_ns: TimestampNs) {
        if now_ns > self.state.now_ns {
            self.state.now_ns = now_ns;
        }
    }

    fn resolve_slice_in_task(
        &mut self,
        task_id: TaskId,
        outcome: TransferStatus,
        transferred: u64,
        effects: &mut Vec<EngineEffect>,
    ) {
        let batch_id = {
            let Some(task) = self.state.tasks.get_mut(&task_id) else {
                return;
            };
            if outcome == TransferStatus::Completed {
                task.success_slices += 1;
                task.transferred_bytes = task.transferred_bytes.saturating_add(transferred);
            } else {
                task.failed_slices += 1;
                if task.first_error.is_none() {
                    task.first_error = Some(outcome);
                }
            }
            task.resolved_slices += 1;
            if task.resolved_slices >= task.num_slices {
                task.status = if task.success_slices == task.num_slices {
                    TransferStatus::Completed
                } else {
                    task.first_error.unwrap_or(TransferStatus::Failed)
                };
            }
            task.batch_id
        };
        self.maybe_emit_batch_notification(batch_id, effects);
    }

    fn maybe_emit_batch_notification(
        &mut self,
        batch_id: BatchId,
        effects: &mut Vec<EngineEffect>,
    ) {
        let Some(batch) = self.state.batches.get(&batch_id) else {
            return;
        };
        if batch.notification_sent || batch.notification.is_none() || batch.task_ids.is_empty() {
            return;
        }
        let all_completed = batch.task_ids.iter().all(|tid| {
            self.state
                .tasks
                .get(tid)
                .map(|t| t.status == TransferStatus::Completed)
                .unwrap_or(false)
        });
        if all_completed {
            let batch_mut = self.state.batches.get_mut(&batch_id).unwrap();
            batch_mut.notification_sent = true;
            if let Some((target_segment, notification)) = batch_mut.notification.clone() {
                effects.push(EngineEffect::SendNotification {
                    batch_id,
                    target_segment,
                    notification,
                });
            }
        }
    }

    /// Query status of a specific task inside a batch.
    pub fn task_status(&self, batch_id: BatchId, task_index: usize) -> Result<TaskStatus> {
        let batch = self
            .state
            .batches
            .get(&batch_id)
            .ok_or_else(|| MagnumError::NotFound(format!("batch {batch_id:?}")))?;
        let &task_id = batch
            .task_ids
            .get(task_index)
            .ok_or_else(|| MagnumError::InvalidArgument(format!("task index {task_index} OOB")))?;
        let task = self
            .state
            .tasks
            .get(&task_id)
            .ok_or_else(|| MagnumError::NotFound(format!("task {task_id:?}")))?;
        Ok(task.task_status())
    }

    /// Query aggregated status across all tasks in a batch.
    pub fn overall_status(&self, batch_id: BatchId) -> Result<TaskStatus> {
        let batch = self
            .state
            .batches
            .get(&batch_id)
            .ok_or_else(|| MagnumError::NotFound(format!("batch {batch_id:?}")))?;
        if batch.task_ids.is_empty() {
            return Ok(TaskStatus {
                status: TransferStatus::Initial,
                transferred_bytes: 0,
            });
        }
        let mut total_bytes = 0u64;
        let mut any_pending = false;
        let mut first_err: Option<TransferStatus> = None;

        for &tid in &batch.task_ids {
            let task = self
                .state
                .tasks
                .get(&tid)
                .ok_or_else(|| MagnumError::NotFound(format!("task {tid:?}")))?;
            total_bytes = total_bytes.saturating_add(task.transferred_bytes);
            match task.status {
                TransferStatus::Completed => {}
                TransferStatus::Initial | TransferStatus::Pending => any_pending = true,
                err => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }

        let status = if any_pending {
            TransferStatus::Pending
        } else if let Some(err) = first_err {
            err
        } else {
            TransferStatus::Completed
        };
        Ok(TaskStatus {
            status,
            transferred_bytes: total_bytes,
        })
    }

    /// Check all formal safety invariants mirrored in `quint/rdma_transfer_engine.qnt`.
    pub fn check_invariants(&self) -> std::result::Result<(), InvariantViolation> {
        self.state.sieve.check_invariants()?;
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
        let mut actual_qp_depth: BTreeMap<(EndpointId, usize), usize> = BTreeMap::new();
        let mut actual_ep_inflight: BTreeMap<EndpointId, usize> = BTreeMap::new();
        let mut actual_nic_bytes: BTreeMap<NicId, u128> = BTreeMap::new();
        let mut expected_queued = 0usize;
        let mut expected_inflight = 0usize;

        for slice in self.state.slices.values() {
            if slice.retry_count > self.state.config.max_retry_count {
                return Err(InvariantViolation(format!(
                    "slice {:?} retry_count {} > max {}",
                    slice.id, slice.retry_count, self.state.config.max_retry_count
                )));
            }
            match slice.state {
                SliceState::Queued => {
                    expected_queued += 1;
                    if !self.state.queued_slices.contains(&slice.id) {
                        return Err(InvariantViolation(format!(
                            "queued slice {:?} missing from queued_slices index",
                            slice.id
                        )));
                    }
                }
                SliceState::Inflight { ep_id, qp_index } => {
                    expected_inflight += 1;
                    if !self.state.inflight_slices.contains(&slice.id) {
                        return Err(InvariantViolation(format!(
                            "inflight slice {:?} missing from inflight_slices index",
                            slice.id
                        )));
                    }
                    *actual_qp_depth.entry((ep_id, qp_index)).or_insert(0) += 1;
                    *actual_ep_inflight.entry(ep_id).or_insert(0) += 1;

                    let ep = self.state.endpoints.get(&ep_id).ok_or_else(|| {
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

        if expected_queued != self.state.queued_slices.len() {
            return Err(InvariantViolation(format!(
                "queued_slices index len {} != actual {expected_queued}",
                self.state.queued_slices.len()
            )));
        }
        if expected_inflight != self.state.inflight_slices.len() {
            return Err(InvariantViolation(format!(
                "inflight_slices index len {} != actual {expected_inflight}",
                self.state.inflight_slices.len()
            )));
        }

        Ok((actual_qp_depth, actual_ep_inflight, actual_nic_bytes))
    }

    fn check_endpoint_invariants(
        &self,
        actual_qp_depth: &BTreeMap<(EndpointId, usize), usize>,
        actual_ep_inflight: &BTreeMap<EndpointId, usize>,
    ) -> std::result::Result<(), InvariantViolation> {
        for ep in self.state.endpoints.values() {
            let expected_ep_inflight = actual_ep_inflight.get(&ep.id).copied().unwrap_or(0);
            if ep.inflight_count != expected_ep_inflight {
                return Err(InvariantViolation(format!(
                    "endpoint {:?} inflight_count {} != actual {}",
                    ep.id, ep.inflight_count, expected_ep_inflight
                )));
            }
            let mut sum_qp = 0usize;
            for (q, &depth) in ep.qp_wr_depth.iter().enumerate() {
                if depth > self.state.config.max_qp_wr {
                    return Err(InvariantViolation(format!(
                        "endpoint {:?} qp {q} wr_depth {depth} > max {}",
                        ep.id, self.state.config.max_qp_wr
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
        for (&nic, entry) in &self.state.quota.devices {
            let expected = actual_nic_bytes.get(&nic).copied().unwrap_or(0);
            if entry.active_bytes != expected {
                return Err(InvariantViolation(format!(
                    "quota conservation violated on {nic:?}: active_bytes={} != inflight_sum={expected}",
                    entry.active_bytes
                )));
            }
        }
        for (&nic, &expected) in actual_nic_bytes {
            let actual = self.state.quota.active_bytes(nic);
            if actual != expected {
                return Err(InvariantViolation(format!(
                    "quota conservation violated on {nic:?}: active_bytes={actual} != inflight_sum={expected}"
                )));
            }
        }
        Ok(())
    }

    fn check_task_invariants(&self) -> std::result::Result<(), InvariantViolation> {
        for task in self.state.tasks.values() {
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
                let s = self.state.slices.get(&sid).ok_or_else(|| {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_peer_rail_isolation_and_topology_refresh_preserve_cooldown() {
        let cfg = ProtocolConfig {
            rail_error_threshold: 2,
            rail_error_window_ns: 1000,
            rail_cooldown_ns: 500,
            rail_max_cooldown_ns: 2000,
            ..Default::default()
        };
        let mut machine = ProtocolMachine::new(cfg);
        let topo = Topology::synthetic(2, 2, 100);
        let seg_b = SegmentId(1);
        let seg_c = SegmentId(2);
        machine.load_local_topology(&topo);
        machine.load_peer_topology(seg_b, &topo, &topo);

        let path_b0 = PostPath {
            local_nic: NicId(0),
            remote_segment: seg_b,
            remote_nic: NicId(0),
        };
        // Trip circuit breaker on seg_b's (0, 0) rail via 2 failed handshakes
        for t in [10, 20] {
            let ep = machine
                .step(EngineAction::CreateEndpoint { path: path_b0 })
                .unwrap()
                .created_endpoint
                .unwrap();
            machine
                .step(EngineAction::EndpointConnectFailed {
                    ep_id: ep,
                    now_ns: t,
                })
                .unwrap();
        }
        assert!(
            !machine
                .state()
                .rails_for(seg_b)
                .unwrap()
                .is_available_at(NicId(0), NicId(0), 100),
            "seg_b rail (0, 0) should be paused"
        );

        // Opening seg_c AND refreshing seg_b topology must preserve seg_b's paused rail
        // while keeping seg_c's (0, 0) rail completely healthy.
        machine.load_peer_topology(seg_c, &topo, &topo);
        machine.load_peer_topology(seg_b, &topo, &topo);

        assert!(
            !machine
                .state()
                .rails_for(seg_b)
                .unwrap()
                .is_available_at(NicId(0), NicId(0), 100),
            "seg_b rail (0, 0) must remain paused after opening seg_c"
        );
        assert!(
            machine
                .state()
                .rails_for(seg_c)
                .unwrap()
                .is_available_at(NicId(0), NicId(0), 100),
            "seg_c rail (0, 0) must stay healthy and isolated from seg_b"
        );

        // Route selection for seg_b avoids paused (0, 0), whereas seg_c still selects (0, 0)
        let route_b = machine
            .select_route(&[NicId(0)], seg_b, &[NicId(0), NicId(1)], 4096, 100)
            .unwrap();
        assert_eq!(route_b.remote_nic, NicId(1));

        let route_c = machine
            .select_route(&[NicId(0)], seg_c, &[NicId(0), NicId(1)], 4096, 100)
            .unwrap();
        assert_eq!(route_c.remote_nic, NicId(0));
    }
}
