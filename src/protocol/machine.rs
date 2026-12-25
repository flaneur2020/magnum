use std::collections::BTreeMap;

use crate::error::{Result, MagnumError};
use crate::protocol::action::{EngineAction, EngineEffect};
use crate::protocol::state::{
    BatchRecord, EndpointRecord, EndpointStatus, EngineState, ProtocolConfig, SliceRecord,
    SliceState, TaskRecord,
};
use crate::types::{
    BatchId, EndpointId, SliceId, TaskId, TaskStatus, TimestampNs, TransferStatus,
};

/// Pure, deterministic protocol state machine for the RDMA transfer engine.
///
/// Mirrors `quint/rdma_transfer_engine.qnt` 1-to-1 and supports runtime
/// invariant verification via [`ProtocolMachine::check_invariants`].
#[derive(Debug, Clone)]
pub struct ProtocolMachine {
    state: EngineState,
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

    pub fn state(&self) -> &EngineState {
        &self.state
    }

    pub fn state_mut(&mut self) -> &mut EngineState {
        &mut self.state
    }

    /// Execute one atomic protocol transition and return emitted side-effect commands.
    pub fn step(&mut self, action: EngineAction) -> Result<Vec<EngineEffect>> {
        let mut effects = Vec::new();
        match action {
            EngineAction::Tick { now_ns } => {
                if now_ns < self.state.now_ns {
                    return Err(MagnumError::InvalidTransition(format!(
                        "clock cannot move backward: {} < {}",
                        now_ns, self.state.now_ns
                    )));
                }
                self.state.now_ns = now_ns;
            }

            EngineAction::AllocateBatch { max_size } => {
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
            }

            EngineAction::FreeBatch { batch_id } => {
                let batch = self
                    .state
                    .batches
                    .get(&batch_id)
                    .ok_or(MagnumError::BatchNotFound(batch_id))?;

                for &tid in &batch.task_ids {
                    if let Some(task) = self.state.tasks.get(&tid) {
                        if !task.status.is_terminal() {
                            return Err(MagnumError::BatchBusy(batch_id));
                        }
                    }
                }

                let batch = self.state.batches.remove(&batch_id).unwrap();
                for tid in batch.task_ids {
                    if let Some(task) = self.state.tasks.remove(&tid) {
                        for sid in task.slice_ids {
                            self.state.slices.remove(&sid);
                        }
                    }
                }
            }

            EngineAction::SubmitTransfer {
                batch_id,
                requests,
                notification,
                now_ns,
            } => {
                self.advance_clock(now_ns);
                let (current_len, max_size) = {
                    let b = self
                        .state
                        .batches
                        .get(&batch_id)
                        .ok_or(MagnumError::BatchNotFound(batch_id))?;
                    (b.task_ids.len(), b.max_size)
                };
                if current_len + requests.len() > max_size {
                    return Err(MagnumError::BatchFull {
                        capacity: max_size,
                        requested: current_len + requests.len(),
                    });
                }

                let block_size = self.state.config.block_size.max(1);
                let mut created_task_ids = Vec::with_capacity(requests.len());

                for req in requests {
                    let task_id = TaskId(self.state.next_task_id);
                    self.state.next_task_id += 1;

                    let mut slice_ids = Vec::new();
                    if req.length == 0 {
                        // Zero-length transfer completes immediately with 0 slices.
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
                            slice_ids.push(slice_id);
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
                self.maybe_emit_batch_notification(batch_id, &mut effects);
            }

            EngineAction::CreateEndpoint { path } => {
                let ep_id = EndpointId(self.state.next_endpoint_id);
                self.state.next_endpoint_id += 1;
                let record = EndpointRecord::new(ep_id, path, self.state.config.num_qps_per_endpoint);
                self.state.endpoints.insert(ep_id, record);
                self.state.sieve.insert(path, ep_id);
                effects.push(EngineEffect::InitiateHandshake { ep_id, path });
            }

            EngineAction::EndpointConnected { ep_id } => {
                let ep = self
                    .state
                    .endpoints
                    .get_mut(&ep_id)
                    .ok_or(MagnumError::EndpointNotFound(ep_id))?;
                if ep.status != EndpointStatus::Handshaking {
                    return Err(MagnumError::InvalidTransition(format!(
                        "EndpointConnected requires Handshaking, got {:?}",
                        ep.status
                    )));
                }
                ep.status = EndpointStatus::Ready;
            }

            EngineAction::EndpointConnectFailed { ep_id, now_ns } => {
                self.advance_clock(now_ns);
                let path = {
                    let ep = self
                        .state
                        .endpoints
                        .get_mut(&ep_id)
                        .ok_or(MagnumError::EndpointNotFound(ep_id))?;
                    if ep.status != EndpointStatus::Handshaking {
                        return Err(MagnumError::InvalidTransition(format!(
                            "EndpointConnectFailed requires Handshaking, got {:?}",
                            ep.status
                        )));
                    }
                    ep.status = EndpointStatus::Reset;
                    ep.path
                };
                self.state.sieve.remove_by_id(ep_id);
                self.state
                    .rails
                    .mark_failed(path.local_nic, path.remote_nic, self.state.now_ns);
                effects.push(EngineEffect::ResetEndpointQps { ep_id });
            }

            EngineAction::ScheduleSlice {
                slice_id,
                ep_id,
                qp_index,
                now_ns,
            } => {
                self.advance_clock(now_ns);
                let slice = self
                    .state
                    .slices
                    .get(&slice_id)
                    .ok_or(MagnumError::SliceNotFound(slice_id))?;
                if slice.state != SliceState::Queued {
                    return Err(MagnumError::InvalidTransition(format!(
                        "ScheduleSlice requires Queued, got {:?}",
                        slice.state
                    )));
                }
                let ep = self
                    .state
                    .endpoints
                    .get_mut(&ep_id)
                    .ok_or(MagnumError::EndpointNotFound(ep_id))?;
                if ep.status != EndpointStatus::Ready {
                    return Err(MagnumError::InvalidTransition(format!(
                        "ScheduleSlice requires Ready endpoint, got {:?}",
                        ep.status
                    )));
                }
                if qp_index >= ep.qp_wr_depth.len() {
                    return Err(MagnumError::InvalidArgument(format!(
                        "qp_index {qp_index} out of range {}",
                        ep.qp_wr_depth.len()
                    )));
                }
                if ep.qp_wr_depth[qp_index] >= self.state.config.max_qp_wr {
                    return Err(MagnumError::QpFull { ep_id, qp_index });
                }

                // Mark visited in SIEVE cache if still active
                let _ = self.state.sieve.get(&ep.path);

                ep.qp_wr_depth[qp_index] += 1;
                ep.inflight_count += 1;

                let slice_mut = self.state.slices.get_mut(&slice_id).unwrap();
                slice_mut.state = SliceState::Inflight { ep_id, qp_index };
                slice_mut.submit_ts = self.state.now_ns;

                effects.push(EngineEffect::PostRdmaWr {
                    slice_id,
                    ep_id,
                    qp_index,
                    opcode: slice_mut.opcode,
                    source_addr: slice_mut.source_addr,
                    target_segment: slice_mut.target_segment,
                    target_addr: slice_mut.target_addr,
                    length: slice_mut.length,
                });
            }

            EngineAction::CompleteSliceOk { slice_id, now_ns } => {
                self.advance_clock(now_ns);
                let Some(slice) = self.state.slices.get(&slice_id) else {
                    return Err(MagnumError::SliceNotFound(slice_id));
                };
                let SliceState::Inflight { ep_id, qp_index } = slice.state else {
                    // Idempotent ignore if already resolved (e.g., raced with software timeout)
                    return Ok(effects);
                };
                let task_id = slice.task_id;
                let length = slice.length;
                let latency_ns = self.state.now_ns.saturating_sub(slice.enqueue_ts);

                let local_nic = {
                    let ep = self
                        .state
                        .endpoints
                        .get_mut(&ep_id)
                        .ok_or(MagnumError::EndpointNotFound(ep_id))?;
                    ep.qp_wr_depth[qp_index] -= 1;
                    ep.inflight_count -= 1;
                    ep.path.local_nic
                };

                self.state.slices.get_mut(&slice_id).unwrap().state = SliceState::Completed;
                self.resolve_slice_in_task(task_id, TransferStatus::Completed, length, &mut effects);
                effects.push(EngineEffect::ReleaseQuota {
                    local_nic,
                    length,
                    latency_ns: Some(latency_ns),
                });
            }

            EngineAction::CompleteSliceErr {
                slice_id,
                is_flush,
                now_ns,
            } => {
                self.advance_clock(now_ns);
                let Some(slice) = self.state.slices.get(&slice_id) else {
                    return Err(MagnumError::SliceNotFound(slice_id));
                };
                let SliceState::Inflight { ep_id, qp_index } = slice.state else {
                    // Idempotent ignore (e.g., flush completion arriving after software timeout)
                    return Ok(effects);
                };
                let task_id = slice.task_id;
                let length = slice.length;

                let (path, should_reset_ep) = {
                    let ep = self
                        .state
                        .endpoints
                        .get_mut(&ep_id)
                        .ok_or(MagnumError::EndpointNotFound(ep_id))?;
                    ep.qp_wr_depth[qp_index] -= 1;
                    ep.inflight_count -= 1;
                    let needs_reset = ep.status == EndpointStatus::Ready;
                    if needs_reset {
                        ep.status = EndpointStatus::Reset;
                    }
                    (ep.path, needs_reset)
                };

                if should_reset_ep {
                    self.state.sieve.remove_by_id(ep_id);
                    effects.push(EngineEffect::ResetEndpointQps { ep_id });
                }

                if !is_flush {
                    self.state
                        .rails
                        .mark_failed(path.local_nic, path.remote_nic, self.state.now_ns);
                }

                effects.push(EngineEffect::ReleaseQuota {
                    local_nic: path.local_nic,
                    length,
                    latency_ns: None,
                });

                let max_retry = self.state.config.max_retry_count;
                let slice_mut = self.state.slices.get_mut(&slice_id).unwrap();
                slice_mut.retry_count += 1;
                if slice_mut.retry_count >= max_retry {
                    slice_mut.state = SliceState::Failed;
                    self.resolve_slice_in_task(
                        task_id,
                        TransferStatus::Failed,
                        0,
                        &mut effects,
                    );
                } else {
                    slice_mut.state = SliceState::Queued;
                }
            }

            EngineAction::TimeoutSlice { slice_id, now_ns } => {
                self.advance_clock(now_ns);
                let Some(slice) = self.state.slices.get(&slice_id) else {
                    return Err(MagnumError::SliceNotFound(slice_id));
                };
                let SliceState::Inflight { ep_id, qp_index } = slice.state else {
                    return Ok(effects);
                };
                if self.state.now_ns.saturating_sub(slice.enqueue_ts)
                    < self.state.config.slice_timeout_ns
                {
                    return Err(MagnumError::InvalidTransition(
                        "slice has not reached timeout threshold".into(),
                    ));
                }
                let task_id = slice.task_id;
                let length = slice.length;

                let (path, should_reset_ep) = {
                    let ep = self
                        .state
                        .endpoints
                        .get_mut(&ep_id)
                        .ok_or(MagnumError::EndpointNotFound(ep_id))?;
                    ep.qp_wr_depth[qp_index] -= 1;
                    ep.inflight_count -= 1;
                    let needs_reset = ep.status != EndpointStatus::Reset
                        && ep.status != EndpointStatus::Reclaimed;
                    if needs_reset {
                        ep.status = EndpointStatus::Reset;
                    }
                    (ep.path, needs_reset)
                };

                if should_reset_ep {
                    self.state.sieve.remove_by_id(ep_id);
                    effects.push(EngineEffect::ResetEndpointQps { ep_id });
                }

                self.state
                    .rails
                    .mark_failed(path.local_nic, path.remote_nic, self.state.now_ns);

                self.state.slices.get_mut(&slice_id).unwrap().state = SliceState::Timeout;
                self.resolve_slice_in_task(task_id, TransferStatus::Timeout, 0, &mut effects);
                effects.push(EngineEffect::ReleaseQuota {
                    local_nic: path.local_nic,
                    length,
                    latency_ns: None,
                });
            }

            EngineAction::CancelSlice { slice_id } => {
                let slice = self
                    .state
                    .slices
                    .get_mut(&slice_id)
                    .ok_or(MagnumError::SliceNotFound(slice_id))?;
                if slice.state != SliceState::Queued {
                    return Err(MagnumError::InvalidTransition(format!(
                        "CancelSlice requires Queued, got {:?}",
                        slice.state
                    )));
                }
                let task_id = slice.task_id;
                slice.state = SliceState::Canceled;
                self.resolve_slice_in_task(task_id, TransferStatus::Canceled, 0, &mut effects);
            }

            EngineAction::ResetEndpoint { ep_id, now_ns } => {
                self.advance_clock(now_ns);
                let ep = self
                    .state
                    .endpoints
                    .get_mut(&ep_id)
                    .ok_or(MagnumError::EndpointNotFound(ep_id))?;
                if ep.status == EndpointStatus::Reclaimed {
                    return Err(MagnumError::InvalidTransition(
                        "cannot reset a reclaimed endpoint".into(),
                    ));
                }
                let path = ep.path;
                if ep.status != EndpointStatus::Reset {
                    ep.status = EndpointStatus::Reset;
                    self.state.sieve.remove_by_id(ep_id);
                    self.state
                        .rails
                        .mark_failed(path.local_nic, path.remote_nic, self.state.now_ns);
                    effects.push(EngineEffect::ResetEndpointQps { ep_id });
                }
            }

            EngineAction::ReclaimEndpoint { ep_id } => {
                let ep = self
                    .state
                    .endpoints
                    .get(&ep_id)
                    .ok_or(MagnumError::EndpointNotFound(ep_id))?;
                if ep.inflight_count > 0 {
                    return Err(MagnumError::InvalidTransition(format!(
                        "cannot reclaim endpoint {:?} with {} inflight slices",
                        ep_id, ep.inflight_count
                    )));
                }
                if !self.state.sieve.reclaim_one(ep_id) {
                    return Err(MagnumError::InvalidTransition(format!(
                        "endpoint {:?} is not in SIEVE waiting_list",
                        ep_id
                    )));
                }
                let ep_mut = self.state.endpoints.get_mut(&ep_id).unwrap();
                ep_mut.status = EndpointStatus::Reclaimed;
                effects.push(EngineEffect::DestroyEndpoint { ep_id });
            }

            EngineAction::RailRecover {
                local_nic,
                remote_nic,
            } => {
                self.state.rails.mark_recovered(local_nic, remote_nic);
            }
        }

        Ok(effects)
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
                task.transferred_bytes += transferred;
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

    fn maybe_emit_batch_notification(&mut self, batch_id: BatchId, effects: &mut Vec<EngineEffect>) {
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
            .ok_or(MagnumError::BatchNotFound(batch_id))?;
        let &task_id = batch
            .task_ids
            .get(task_index)
            .ok_or(MagnumError::InvalidArgument(format!(
                "task index {task_index} out of bounds"
            )))?;
        let task = self
            .state
            .tasks
            .get(&task_id)
            .ok_or(MagnumError::TaskNotFound(task_id))?;
        Ok(task.task_status())
    }

    /// Query aggregated status across all tasks in a batch (matches TENT `overall_status`).
    pub fn overall_status(&self, batch_id: BatchId) -> Result<TaskStatus> {
        let batch = self
            .state
            .batches
            .get(&batch_id)
            .ok_or(MagnumError::BatchNotFound(batch_id))?;
        if batch.task_ids.is_empty() {
            return Ok(TaskStatus {
                status: TransferStatus::Completed,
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
                .ok_or(MagnumError::TaskNotFound(tid))?;
            total_bytes += task.transferred_bytes;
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

        let status = if let Some(err) = first_err {
            err
        } else if any_pending {
            TransferStatus::Pending
        } else {
            TransferStatus::Completed
        };
        Ok(TaskStatus {
            status,
            transferred_bytes: total_bytes,
        })
    }

    /// Check all formal safety invariants mirrored in `quint/rdma_transfer_engine.qnt`.
    pub fn check_invariants(&self) -> Result<()> {
        // 1. SIEVE invariants
        self.state.sieve.check_invariants()?;

        // 2. Retry bound & collect inflight counts per (ep, qp)
        let mut actual_qp_depth: BTreeMap<(EndpointId, usize), usize> = BTreeMap::new();
        let mut actual_ep_inflight: BTreeMap<EndpointId, usize> = BTreeMap::new();

        for slice in self.state.slices.values() {
            if slice.retry_count > self.state.config.max_retry_count {
                return Err(MagnumError::InvariantViolation(format!(
                    "slice {:?} retry_count {} > max {}",
                    slice.id, slice.retry_count, self.state.config.max_retry_count
                )));
            }
            if let SliceState::Inflight { ep_id, qp_index } = slice.state {
                *actual_qp_depth.entry((ep_id, qp_index)).or_insert(0) += 1;
                *actual_ep_inflight.entry(ep_id).or_insert(0) += 1;

                let ep = self.state.endpoints.get(&ep_id).ok_or_else(|| {
                    MagnumError::InvariantViolation(format!(
                        "inflight slice {:?} references missing endpoint {:?}",
                        slice.id, ep_id
                    ))
                })?;
                if ep.status == EndpointStatus::Reclaimed {
                    return Err(MagnumError::InvariantViolation(format!(
                        "inflight slice {:?} references reclaimed endpoint {:?}",
                        slice.id, ep_id
                    )));
                }
            }
        }

        // 3. WR depth bounds & inflight endpoint integrity & no reclaim while inflight
        for ep in self.state.endpoints.values() {
            let expected_ep_inflight = actual_ep_inflight.get(&ep.id).copied().unwrap_or(0);
            if ep.inflight_count != expected_ep_inflight {
                return Err(MagnumError::InvariantViolation(format!(
                    "endpoint {:?} inflight_count {} != actual {}",
                    ep.id, ep.inflight_count, expected_ep_inflight
                )));
            }
            let mut sum_qp = 0usize;
            for (q, &depth) in ep.qp_wr_depth.iter().enumerate() {
                if depth > self.state.config.max_qp_wr {
                    return Err(MagnumError::InvariantViolation(format!(
                        "endpoint {:?} qp {q} wr_depth {depth} > max {}",
                        ep.id, self.state.config.max_qp_wr
                    )));
                }
                let expected_q = actual_qp_depth.get(&(ep.id, q)).copied().unwrap_or(0);
                if depth != expected_q {
                    return Err(MagnumError::InvariantViolation(format!(
                        "endpoint {:?} qp {q} wr_depth {depth} != actual {expected_q}",
                        ep.id
                    )));
                }
                sum_qp += depth;
            }
            if sum_qp != ep.inflight_count {
                return Err(MagnumError::InvariantViolation(format!(
                    "endpoint {:?} sum(qp_wr_depth) {sum_qp} != inflight_count {}",
                    ep.id, ep.inflight_count
                )));
            }
            if ep.status == EndpointStatus::Reclaimed && ep.inflight_count != 0 {
                return Err(MagnumError::InvariantViolation(format!(
                    "reclaimed endpoint {:?} still has {} inflight slices",
                    ep.id, ep.inflight_count
                )));
            }
        }

        // 4. Slice count conservation & task terminal consistency
        for task in self.state.tasks.values() {
            if task.success_slices + task.failed_slices != task.resolved_slices {
                return Err(MagnumError::InvariantViolation(format!(
                    "task {:?}: success({}) + failed({}) != resolved({})",
                    task.id, task.success_slices, task.failed_slices, task.resolved_slices
                )));
            }
            if task.resolved_slices > task.num_slices {
                return Err(MagnumError::InvariantViolation(format!(
                    "task {:?}: resolved({}) > num_slices({})",
                    task.id, task.resolved_slices, task.num_slices
                )));
            }
            let mut actual_ok = 0usize;
            let mut actual_err = 0usize;
            for &sid in &task.slice_ids {
                let s = self.state.slices.get(&sid).ok_or_else(|| {
                    MagnumError::InvariantViolation(format!(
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
                return Err(MagnumError::InvariantViolation(format!(
                    "task {:?}: slice states ({actual_ok} ok, {actual_err} err) != counters ({} ok, {} err)",
                    task.id, task.success_slices, task.failed_slices
                )));
            }
            if task.resolved_slices == task.num_slices {
                if task.success_slices == task.num_slices {
                    if task.status != TransferStatus::Completed {
                        return Err(MagnumError::InvariantViolation(format!(
                            "task {:?} all slices succeeded but status is {:?}",
                            task.id, task.status
                        )));
                    }
                } else if !task.status.is_terminal() || task.status == TransferStatus::Completed {
                    return Err(MagnumError::InvariantViolation(format!(
                        "task {:?} had failed slices but status is {:?}",
                        task.id, task.status
                    )));
                }
            } else if task.status != TransferStatus::Pending {
                return Err(MagnumError::InvariantViolation(format!(
                    "task {:?} still unresolved ({}/{}) but status is {:?}",
                    task.id, task.resolved_slices, task.num_slices, task.status
                )));
            }
        }

        Ok(())
    }
}
