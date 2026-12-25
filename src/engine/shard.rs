use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};

use crate::backend::{RdmaBackend, RdmaWr, WcStatus};
use crate::control::ControlPlane;
use crate::engine::ids::{LocalBatchId, LocalEndpointId, LocalSliceId};
use crate::engine::memory_registry::MemoryRegistry;
use crate::engine::worker::HandshakeDriver;
use crate::error::{InvariantViolation, MagnumError, Result};
use crate::memory::MemorySpace;
#[cfg(feature = "dst")]
use crate::protocol::itf::{ItfTrace, TraceRecorder};
use crate::protocol::{
    EndpointStatus, EngineAction, EngineEffect, ProtocolConfig, ProtocolMachine, StepOutcome,
};
use crate::segment::{BootstrapDesc, SegmentManager};
use crate::topology::Topology;
use crate::types::{
    BatchId, Clock, EndpointId, Notification, OpCode, PostPath, RdmaParams, ResourceCounts,
    SegmentId, SliceId, TaskStatus, TimestampNs, TransferRequest, LOCAL_SEGMENT_ID,
};

/// Immutable runtime dependencies shared across all shards.
pub(crate) struct ShardContext {
    pub segment_name: String,
    pub params: RdmaParams,
    pub topology: Topology,
    pub clock: Arc<dyn Clock>,
    pub memory: Arc<dyn MemorySpace>,
    pub backend: Arc<dyn RdmaBackend>,
    pub control: Arc<dyn ControlPlane>,
    pub segments: Arc<SegmentManager>,
    pub registry: Arc<MemoryRegistry>,
    pub handshake_driver: Arc<dyn HandshakeDriver>,
}

type HandshakeResult = (LocalEndpointId, Result<()>);

struct ShardState {
    machine: ProtocolMachine,
    qp_rr: usize,
    #[cfg(feature = "dst")]
    recorder: Option<TraceRecorder>,
}

/// Deep, encapsulated, shared-nothing shard owning an independent [`ProtocolMachine`]
/// and handshake completion channel.
///
/// All internal fields are private: callers interact only through high-level shard
/// methods, and operations on distinct shards never contend on any shared protocol lock
/// or reference sibling shards.
pub(crate) struct EngineShard {
    shard_id: usize,
    ctx: Arc<ShardContext>,
    poll_lock: Mutex<()>,
    state: Mutex<ShardState>,
    handshake_tx: Sender<HandshakeResult>,
    handshake_rx: Mutex<Option<Receiver<HandshakeResult>>>,
    /// Backend endpoint IDs whose `destroy_endpoint_qps` returned an error and must be retried.
    pending_destroy_eps: Mutex<VecDeque<EndpointId>>,
}

impl EngineShard {
    pub fn new(shard_id: usize, proto_cfg: ProtocolConfig, ctx: Arc<ShardContext>) -> Self {
        let mut machine = ProtocolMachine::new(proto_cfg);
        machine.load_local_topology(&ctx.topology);
        let (handshake_tx, handshake_rx) = mpsc::channel();
        Self {
            shard_id,
            ctx,
            poll_lock: Mutex::new(()),
            state: Mutex::new(ShardState {
                machine,
                qp_rr: 0,
                #[cfg(feature = "dst")]
                recorder: None,
            }),
            handshake_tx,
            handshake_rx: Mutex::new(Some(handshake_rx)),
            pending_destroy_eps: Mutex::new(VecDeque::new()),
        }
    }

    pub fn load_peer_topology(&self, seg_id: SegmentId, local: &Topology, remote: &Topology) {
        let mut st = self.state.lock().unwrap();
        st.machine.load_peer_topology(seg_id, local, remote);
    }

    #[cfg(feature = "dst")]
    pub fn enable_trace_recording(&self) {
        let mut st = self.state.lock().unwrap();
        let mut rec = TraceRecorder::new();
        rec.record_initial(st.machine.state());
        st.recorder = Some(rec);
    }

    #[cfg(feature = "dst")]
    pub fn take_itf_trace(&self) -> Option<ItfTrace> {
        let mut st = self.state.lock().unwrap();
        st.recorder.take().map(TraceRecorder::into_itf)
    }

    pub fn check_invariants(&self) -> std::result::Result<(), InvariantViolation> {
        let st = self.state.lock().unwrap();
        st.machine.check_invariants()
    }

    pub fn resource_counts(&self) -> ResourceCounts {
        let st = self.state.lock().unwrap();
        let m = st.machine.state();
        ResourceCounts {
            queued_slices: m.queued_slices.len(),
            inflight_slices: m.inflight_slices.len(),
            sieve_waiting: m.sieve.waiting_len(),
            active_quota_bytes: m
                .quota
                .devices()
                .values()
                .map(|d| d.active_bytes().min(u64::MAX as u128) as u64)
                .fold(0u64, u64::saturating_add),
        }
    }

    pub fn active_endpoint_count(&self) -> usize {
        let st = self.state.lock().unwrap();
        st.machine.state().endpoints.len()
    }

    /// Count of non-terminal (`Queued` + `Inflight`) slices with `length > 0` on this shard.
    pub fn active_nonzero_slice_count(&self) -> usize {
        let st = self.state.lock().unwrap();
        let m = st.machine.state();
        m.queued_slices
            .iter()
            .chain(m.inflight_slices.iter())
            .filter(|sid| m.slices.get(sid).map(|s| s.length > 0).unwrap_or(false))
            .count()
    }

    pub fn allocate_batch(&self, max_size: usize) -> Result<BatchId> {
        let mut st = self.state.lock().unwrap();
        let outcome = Self::apply_action(&mut st, EngineAction::AllocateBatch { max_size })?;
        let local_batch = outcome
            .created_batch
            .map(LocalBatchId)
            .ok_or_else(|| MagnumError::InvalidState("AllocateBatch did not return BatchId".into()))?;
        Ok(local_batch.encode(self.shard_id))
    }

    pub fn free_batch(&self, local_batch: LocalBatchId) -> Result<()> {
        let mut st = self.state.lock().unwrap();
        let _ = Self::apply_action(
            &mut st,
            EngineAction::FreeBatch {
                batch_id: local_batch.raw(),
            },
        )?;
        Ok(())
    }

    pub fn submit_transfer(
        &self,
        local_batch: LocalBatchId,
        requests: Vec<TransferRequest>,
        notification: Option<(SegmentId, Notification)>,
    ) -> Result<()> {
        let now_ns = self.ctx.clock.now_ns();
        let outcome = {
            let mut st = self.state.lock().unwrap();
            let outcome = Self::apply_action(
                &mut st,
                EngineAction::SubmitTransfer {
                    batch_id: local_batch.raw(),
                    requests,
                    notification,
                    now_ns,
                },
            )?;
            // Pin slices BEFORE releasing `self.state` so a background shard worker
            // cannot schedule, complete, and `unpin_slice` them before `pin_slice` runs.
            for sid in &outcome.created_slices {
                if let Some(s) = st.machine.state().slices.get(sid) {
                    self.ctx.registry.pin_slice(s.source_addr, s.length);
                }
            }
            outcome
        };
        self.execute_effects(outcome.effects)
    }

    pub fn task_status(&self, local_batch: LocalBatchId, task_idx: usize) -> Result<TaskStatus> {
        let st = self.state.lock().unwrap();
        st.machine.task_status(local_batch.raw(), task_idx)
    }

    pub fn overall_status(&self, local_batch: LocalBatchId) -> Result<TaskStatus> {
        let st = self.state.lock().unwrap();
        st.machine.overall_status(local_batch.raw())
    }

    /// Execute one non-blocking, fault-resilient progress iteration on this shard.
    ///
    /// Events drained destructively from channels or CQs are NEVER discarded on
    /// per-event errors: every drained event is processed, and the first error (if
    /// any) is returned after all phases complete.
    pub fn poll_work(&self) -> Result<bool> {
        let _poll_guard = self.poll_lock.lock().unwrap();
        let now_ns = self.ctx.clock.now_ns();
        let mut did_work = false;
        let mut first_err: Option<MagnumError> = None;

        did_work |= self.drain_handshakes(now_ns, &mut first_err);
        did_work |= self.drain_completions(now_ns, &mut first_err);
        did_work |= self.check_timeouts(now_ns, &mut first_err);
        did_work |= self.schedule_queued(now_ns, &mut first_err);
        did_work |= self.reclaim_endpoints(&mut first_err);

        match first_err {
            Some(err) => Err(err),
            None => Ok(did_work),
        }
    }

    fn record_err(slot: &mut Option<MagnumError>, err: MagnumError) {
        if slot.is_none() {
            *slot = Some(err);
        }
    }

    fn apply_action(st: &mut ShardState, action: EngineAction) -> Result<StepOutcome> {
        #[cfg(feature = "dst")]
        let outcome = {
            let outcome = st.machine.step(action.clone())?;
            if let Some(rec) = st.recorder.as_mut() {
                rec.record_step(&action, st.machine.state());
            }
            outcome
        };
        #[cfg(not(feature = "dst"))]
        let outcome = st.machine.step(action)?;
        Ok(outcome)
    }

    /// Apply a protocol action under `self.state`, record it in any active ITF trace,
    /// and automatically release the local buffer pin if the action terminated a slice.
    ///
    /// Pulling unpinning into this single chokepoint makes it structurally impossible
    /// for any terminal-slice path to forget to unpin.
    fn apply_and_commit(&self, action: EngineAction) -> Result<StepOutcome> {
        let out = {
            let mut st = self.state.lock().unwrap();
            Self::apply_action(&mut st, action)?
        };
        if let Some((src_addr, len)) = out.terminated_slice {
            self.ctx.registry.unpin_slice(src_addr, len);
        }
        Ok(out)
    }

    fn drain_handshakes(&self, now_ns: TimestampNs, first_err: &mut Option<MagnumError>) -> bool {
        let finished: Vec<HandshakeResult> = {
            let rx_guard = self.handshake_rx.lock().unwrap();
            let Some(rx) = rx_guard.as_ref() else {
                return false;
            };
            let mut list = Vec::new();
            while let Ok(res) = rx.try_recv() {
                list.push(res);
            }
            list
        };
        let did_work = !finished.is_empty();
        for (local_ep_id, res) in finished {
            let action = match res {
                Ok(()) => EngineAction::EndpointConnected {
                    ep_id: local_ep_id.raw(),
                },
                Err(_) => EngineAction::EndpointConnectFailed {
                    ep_id: local_ep_id.raw(),
                    now_ns,
                },
            };
            match self.apply_and_commit(action) {
                Ok(out) => {
                    if let Err(e) = self.execute_effects(out.effects) {
                        Self::record_err(first_err, e);
                    }
                }
                Err(e) => Self::record_err(first_err, e),
            }
        }
        did_work
    }

    fn check_timeouts(&self, now_ns: TimestampNs, first_err: &mut Option<MagnumError>) -> bool {
        let timed_out = {
            let st = self.state.lock().unwrap();
            st.machine.timed_out_slice_ids(now_ns)
        };
        let did_work = !timed_out.is_empty();
        for slice_id in timed_out {
            match self.apply_and_commit(EngineAction::TimeoutSlice { slice_id, now_ns }) {
                Ok(out) => {
                    if let Err(e) = self.execute_effects(out.effects) {
                        Self::record_err(first_err, e);
                    }
                }
                Err(e) => Self::record_err(first_err, e),
            }
        }
        did_work
    }

    fn drain_completions(&self, now_ns: TimestampNs, first_err: &mut Option<MagnumError>) -> bool {
        let completions = match self.ctx.backend.poll_cq(Some(self.shard_id), 64) {
            Ok(list) => list,
            Err(e) => {
                Self::record_err(first_err, e);
                return false;
            }
        };
        let did_work = !completions.is_empty();

        for wc in completions {
            let (_, local_slice) = LocalSliceId::from_backend(wc.slice_id);
            let local_slice_id = local_slice.raw();

            // For host-staged GPU Reads, complete the H2D copy strictly BEFORE
            // transitioning the slice to Completed (only if the slice is actually Inflight,
            // so a stale/duplicate WC can never overwrite GPU memory after completion/timeout).
            let mut h2d_failed = false;
            if wc.status == WcStatus::Success {
                let read_range = {
                    let st = self.state.lock().unwrap();
                    st.machine
                        .state()
                        .slices
                        .get(&local_slice_id)
                        .filter(|s| {
                            s.opcode == OpCode::Read
                                && matches!(s.state, crate::protocol::SliceState::Inflight { .. })
                        })
                        .map(|s| (s.source_addr, s.length))
                };
                if let Some((src_addr, len)) = read_range {
                    if let Err(e) = self.ctx.registry.finish_read_slice(src_addr, len) {
                        Self::record_err(first_err, e);
                        h2d_failed = true;
                    }
                }
            }

            let action = if h2d_failed {
                EngineAction::CompleteSliceErr {
                    slice_id: local_slice_id,
                    is_flush: false,
                    now_ns,
                }
            } else {
                match wc.status {
                    WcStatus::Success => EngineAction::CompleteSliceOk {
                        slice_id: local_slice_id,
                        now_ns,
                    },
                    WcStatus::FlushErr => EngineAction::CompleteSliceErr {
                        slice_id: local_slice_id,
                        is_flush: true,
                        now_ns,
                    },
                    WcStatus::RetryExceeded | WcStatus::TransportErr(_) => {
                        EngineAction::CompleteSliceErr {
                            slice_id: local_slice_id,
                            is_flush: false,
                            now_ns,
                        }
                    }
                }
            };

            match self.apply_and_commit(action) {
                Ok(out) => {
                    if let Err(e) = self.execute_effects(out.effects) {
                        Self::record_err(first_err, e);
                    }
                }
                Err(e) => Self::record_err(first_err, e),
            }
        }
        did_work
    }

    fn schedule_queued(&self, now_ns: TimestampNs, first_err: &mut Option<MagnumError>) -> bool {
        let queued = {
            let st = self.state.lock().unwrap();
            st.machine
                .queued_slice_ids()
                .into_iter()
                .filter_map(|sid| {
                    let s = st.machine.state().slices.get(&sid)?;
                    Some((sid, s.source_addr, s.target_segment, s.target_addr, s.length))
                })
                .collect::<Vec<_>>()
        };

        let mut did_work = false;
        for (slice_id, src_addr, target_seg_id, dst_addr, length) in queued {
            let path = match self.select_route(src_addr, target_seg_id, dst_addr, length, now_ns) {
                Ok(p) => p,
                Err(e) => {
                    Self::record_err(first_err, e);
                    continue;
                }
            };
            let effects_res = {
                let mut st = self.state.lock().unwrap();
                match st.machine.active_endpoint_for(&path) {
                    Some((ep_id, EndpointStatus::Ready)) => {
                        let start_qp = st.qp_rr;
                        st.qp_rr = st.qp_rr.wrapping_add(1);
                        if let Some(qp_index) = st.machine.find_ready_qp(ep_id, start_qp) {
                            did_work = true;
                            Self::apply_action(
                                &mut st,
                                EngineAction::ScheduleSlice {
                                    slice_id,
                                    ep_id,
                                    qp_index,
                                    now_ns,
                                },
                            )
                            .map(|o| o.effects)
                        } else {
                            Ok(Vec::new())
                        }
                    }
                    Some((_, EndpointStatus::Handshaking)) => Ok(Vec::new()),
                    None | Some((_, EndpointStatus::Reset)) => {
                        did_work = true;
                        Self::apply_action(&mut st, EngineAction::CreateEndpoint { path })
                            .map(|o| o.effects)
                    }
                }
            };
            match effects_res {
                Ok(effects) => {
                    if let Err(e) = self.execute_effects(effects) {
                        Self::record_err(first_err, e);
                    }
                }
                Err(e) => Self::record_err(first_err, e),
            }
        }
        did_work
    }

    fn reclaim_endpoints(&self, first_err: &mut Option<MagnumError>) -> bool {
        let mut did_work = false;

        // Retry any previously failed backend QP destructions so none leak permanently.
        let retry_eps: Vec<EndpointId> = {
            self.pending_destroy_eps
                .lock()
                .unwrap()
                .drain(..)
                .collect()
        };
        for backend_ep_id in retry_eps {
            did_work = true;
            if let Err(err) = self.ctx.backend.destroy_endpoint_qps(backend_ep_id) {
                self.pending_destroy_eps
                    .lock()
                    .unwrap()
                    .push_back(backend_ep_id);
                Self::record_err(first_err, err);
            }
        }

        let reclaimable = {
            let st = self.state.lock().unwrap();
            st.machine.reclaimable_endpoint_ids()
        };
        did_work |= !reclaimable.is_empty();
        for ep_id in reclaimable {
            match self.apply_and_commit(EngineAction::ReclaimEndpoint { ep_id }) {
                Ok(out) => {
                    if let Err(e) = self.execute_effects(out.effects) {
                        Self::record_err(first_err, e);
                    }
                }
                Err(e) => Self::record_err(first_err, e),
            }
        }
        did_work
    }

    fn select_route(
        &self,
        src_addr: u64,
        target_seg_id: SegmentId,
        dst_addr: u64,
        length: u64,
        now_ns: TimestampNs,
    ) -> Result<PostPath> {
        let local_seg = self.ctx.segments.local();
        let target_seg = self.ctx.segments.get(target_seg_id)?;

        let src_loc = local_seg
            .find_buffer(src_addr, length)
            .map(|b| b.location.as_str())
            .unwrap_or("*");
        let dst_loc = target_seg
            .find_buffer(dst_addr, length)
            .map(|b| b.location.as_str())
            .unwrap_or("*");

        let local_cands = self
            .ctx
            .topology
            .preferred_nics(src_loc, self.ctx.params.allow_cross_numa);
        let remote_cands = target_seg
            .memory
            .topology
            .preferred_nics(dst_loc, self.ctx.params.allow_cross_numa);

        let st = self.state.lock().unwrap();
        st.machine
            .select_route(&local_cands, target_seg_id, &remote_cands, length, now_ns)
            .ok_or_else(|| MagnumError::NotFound("no RDMA route available".into()))
    }

    pub fn has_active_slices_for(&self, seg_id: SegmentId) -> bool {
        let st = self.state.lock().unwrap();
        st.machine
            .state()
            .queued_slices
            .iter()
            .chain(st.machine.state().inflight_slices.iter())
            .any(|sid| {
                st.machine
                    .state()
                    .slices
                    .get(sid)
                    .is_some_and(|s| s.target_segment == seg_id)
            })
    }

    pub fn has_handshaking_endpoints_for(&self, seg_id: SegmentId) -> bool {
        let st = self.state.lock().unwrap();
        st.machine
            .state()
            .endpoints
            .values()
            .any(|ep| ep.path.remote_segment == seg_id && ep.status == EndpointStatus::Handshaking)
    }

    /// Close a remote segment on this shard: reset & reclaim all idle endpoints targeting
    /// `seg_id` so their backend QPs are freed immediately, and prune its `peer_rails`.
    pub fn close_peer_segment(&self, seg_id: SegmentId) {
        let _poll_guard = self.poll_lock.lock().unwrap();
        let now_ns = self.ctx.clock.now_ns();
        let ep_ids: Vec<EndpointId> = {
            let st = self.state.lock().unwrap();
            st.machine
                .state()
                .endpoints
                .values()
                .filter(|ep| ep.path.remote_segment == seg_id && ep.inflight_count == 0)
                .map(|ep| ep.id)
                .collect()
        };
        for ep_id in ep_ids {
            let reset_effs = {
                let mut st = self.state.lock().unwrap();
                Self::apply_action(&mut st, EngineAction::ResetEndpoint { ep_id, now_ns })
                    .map(|o| o.effects)
                    .unwrap_or_default()
            };
            let _ = self.execute_effects(reset_effs);
            let reclaim_effs = {
                let mut st = self.state.lock().unwrap();
                Self::apply_action(&mut st, EngineAction::ReclaimEndpoint { ep_id })
                    .map(|o| o.effects)
                    .unwrap_or_default()
            };
            let _ = self.execute_effects(reclaim_effs);
        }
        let mut st = self.state.lock().unwrap();
        st.machine.remove_peer_rails(seg_id);
    }

    /// Close `handshake_rx` before `destroy_all_endpoints()` during `TransferEngine::drop`
    /// so any queued or in-flight handshake task sees `tx.send().is_err()` and destroys its own QPs.
    pub fn close_handshake_channel(&self) {
        let _ = self
            .handshake_rx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
    }

    pub fn destroy_all_endpoints(&self) {
        let ep_ids: Vec<EndpointId> = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.machine
                .state()
                .endpoints
                .keys()
                .map(|&ep_id| LocalEndpointId(ep_id).to_backend(self.shard_id))
                .collect()
        };
        for backend_ep_id in ep_ids {
            let _ = self.ctx.backend.destroy_endpoint_qps(backend_ep_id);
        }
        let retry_eps: Vec<EndpointId> = self
            .pending_destroy_eps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
            .collect();
        for backend_ep_id in retry_eps {
            let _ = self.ctx.backend.destroy_endpoint_qps(backend_ep_id);
        }
    }

    fn fail_unposted_slice(&self, slice_id: SliceId) {
        let now_ns = self.ctx.clock.now_ns();
        let Ok(out) = self.apply_and_commit(EngineAction::CompleteSliceErr {
            slice_id,
            is_flush: false,
            now_ns,
        }) else {
            return;
        };
        for eff in out.effects {
            if let EngineEffect::ResetEndpointQps { ep_id } = eff {
                let _ = self
                    .ctx
                    .backend
                    .reset_endpoint_qps(LocalEndpointId(ep_id).to_backend(self.shard_id));
            }
        }
    }

    fn execute_effects(&self, effects: Vec<EngineEffect>) -> Result<()> {
        let shard_id = self.shard_id;
        let mut first_err: Option<MagnumError> = None;
        for effect in effects {
            match effect {
                EngineEffect::InitiateHandshake { ep_id, path } => {
                    self.spawn_handshake(LocalEndpointId(ep_id), path);
                }

                EngineEffect::PostRdmaWr {
                    slice_id,
                    ep_id,
                    qp_index,
                    opcode,
                    source_addr,
                    target_segment,
                    target_addr,
                    length,
                } => {
                    let post_res = (|| -> Result<()> {
                        let path = {
                            let st = self.state.lock().unwrap();
                            st.machine
                                .state()
                                .endpoints
                                .get(&ep_id)
                                .ok_or_else(|| {
                                    MagnumError::NotFound(format!("endpoint {ep_id:?}"))
                                })?
                                .path
                        };
                        let local_seg = self.ctx.segments.local();
                        let remote_seg = self.ctx.segments.get(target_segment)?;
                        let lkey = local_seg
                            .find_buffer(source_addr, length)
                            .and_then(|b| b.lkey_for(path.local_nic))
                            .ok_or_else(|| {
                                MagnumError::NotFound(format!(
                                    "lkey for {source_addr:#x} len={length}"
                                ))
                            })?;
                        let rkey = remote_seg
                            .find_buffer(target_addr, length)
                            .and_then(|b| b.rkey_for(path.remote_nic))
                            .ok_or_else(|| {
                                MagnumError::NotFound(format!(
                                    "rkey for {target_addr:#x} len={length}"
                                ))
                            })?;

                        self.ctx.backend.post_rdma(RdmaWr {
                            shard_id,
                            slice_id: LocalSliceId(slice_id).to_backend(shard_id),
                            ep_id: LocalEndpointId(ep_id).to_backend(shard_id),
                            qp_index,
                            opcode,
                            local_nic: path.local_nic,
                            source_addr,
                            lkey,
                            peer_segment_name: remote_seg.name.clone(),
                            remote_nic: path.remote_nic,
                            target_addr,
                            rkey,
                            length,
                        })
                    })();
                    if let Err(err) = post_res {
                        self.fail_unposted_slice(slice_id);
                        Self::record_err(&mut first_err, err);
                    }
                }

                EngineEffect::ResetEndpointQps { ep_id } => {
                    if let Err(err) = self
                        .ctx
                        .backend
                        .reset_endpoint_qps(LocalEndpointId(ep_id).to_backend(shard_id))
                    {
                        Self::record_err(&mut first_err, err);
                    }
                }

                EngineEffect::DestroyEndpoint { ep_id } => {
                    let backend_ep_id = LocalEndpointId(ep_id).to_backend(shard_id);
                    if let Err(err) = self.ctx.backend.destroy_endpoint_qps(backend_ep_id) {
                        self.pending_destroy_eps
                            .lock()
                            .unwrap()
                            .push_back(backend_ep_id);
                        Self::record_err(&mut first_err, err);
                    }
                }

                EngineEffect::SendNotification {
                    target_segment,
                    notification,
                    ..
                } => {
                    let res = self.ctx.segments.get(target_segment).and_then(|seg| {
                        self.ctx
                            .control
                            .send_notify(&seg.memory.rpc_server_addr, notification)
                    });
                    if let Err(err) = res {
                        Self::record_err(&mut first_err, err);
                    }
                }
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn spawn_handshake(&self, local_ep_id: LocalEndpointId, path: PostPath) {
        let backend_ep_id = local_ep_id.to_backend(self.shard_id);
        let tx = self.handshake_tx.clone();
        let driver = Arc::clone(&self.ctx.handshake_driver);
        // Capture individual fields (NOT `Arc<ShardContext>`) to avoid a strong
        // `HandshakeDriver -> Task -> ShardContext -> HandshakeDriver` reference cycle.
        let backend = Arc::clone(&self.ctx.backend);
        let topology = self.ctx.topology.clone();
        let segments = Arc::clone(&self.ctx.segments);
        let control = Arc::clone(&self.ctx.control);
        let segment_name = self.ctx.segment_name.clone();
        let num_qps = self.ctx.params.endpoint.qp_mul_factor.max(1);

        let tx_err = self.handshake_tx.clone();
        if let Err(err) = driver.drive(Box::new(move || {
            let mut created_qps = false;
            let res = (|| -> Result<()> {
                let (local_qp_nums, local_notify_qp) =
                    backend.create_endpoint_qps(backend_ep_id, path.local_nic, num_qps)?;
                created_qps = true;

                let local_nic_name = topology
                    .get_nic(path.local_nic)
                    .ok_or_else(|| MagnumError::NotFound(format!("nic {:?}", path.local_nic)))?
                    .name
                    .clone();

                let target_seg = segments.get(path.remote_segment)?;
                let peer_nic_name = target_seg
                    .memory
                    .topology
                    .get_nic(path.remote_nic)
                    .ok_or_else(|| MagnumError::NotFound(format!("nic {:?}", path.remote_nic)))?
                    .name
                    .clone();

                let (peer_qp_nums, peer_notify_qp) = if path.remote_segment == LOCAL_SEGMENT_ID {
                    (local_qp_nums, local_notify_qp)
                } else {
                    let req = BootstrapDesc {
                        local_segment_name: segment_name.clone(),
                        local_nic_name,
                        peer_segment_name: target_seg.name.clone(),
                        peer_nic_name: peer_nic_name.clone(),
                        qp_nums: local_qp_nums,
                        notify_qp_num: local_notify_qp,
                        reply_msg: String::new(),
                    };
                    let reply = control.bootstrap_rdma(&target_seg.memory.rpc_server_addr, req)?;
                    if !reply.reply_msg.is_empty() {
                        return Err(MagnumError::ControlPlane(reply.reply_msg));
                    }
                    (reply.qp_nums, reply.notify_qp_num)
                };

                backend.connect_endpoint_qps(
                    backend_ep_id,
                    &target_seg.name,
                    &peer_nic_name,
                    &peer_qp_nums,
                    peer_notify_qp,
                )?;
                Ok(())
            })();
            if tx.send((local_ep_id, res)).is_err() && created_qps {
                // Engine dropped while handshake was in flight: destroy QPs so they don't leak.
                let _ = backend.destroy_endpoint_qps(backend_ep_id);
            }
        })) {
            // Non-blocking backpressure: report immediate failure so EndpointConnectFailed
            // cleans up the endpoint on the next poll without stalling `poll_work`.
            let _ = tx_err.send((local_ep_id, Err(err)));
        }
    }
}
