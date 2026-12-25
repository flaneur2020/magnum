use std::collections::BTreeMap;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};

use crate::backend::{RdmaBackend, RdmaWorkCompletion, RdmaWr, WcStatus};
use crate::control::ControlPlane;
use crate::engine::worker::HandshakeDriver;
use crate::error::{InvariantViolation, MagnumError, Result};
use crate::memory::MemorySpace;
use crate::protocol::itf::{ItfTrace, TraceRecorder};
use crate::protocol::{
    EndpointStatus, EngineAction, EngineEffect, ProtocolConfig, ProtocolMachine, SliceState,
    StepOutcome,
};
use crate::segment::{BootstrapDesc, SegmentManager};
use crate::topology::Topology;
use crate::types::{
    BatchId, Clock, EndpointId, Notification, PostPath, RdmaParams, ResourceCounts, SegmentId,
    SliceId, TaskStatus, TimestampNs, TransferRequest, LOCAL_SEGMENT_ID,
};

/// Bit layout for globally unique shard-tagged IDs (`BatchId`, backend `SliceId`, backend `EndpointId`).
///
/// - Bits `[0..48)`: shard-local monotonic ID (matching `ProtocolMachine` 1-to-1)
/// - Bits `[48..60)`: owning `shard_id` (up to 4096 shards)
/// - Bit `62`: reserved for passive responder endpoints created by the control-plane bootstrap handler
pub(crate) const SHARD_SHIFT: u32 = 48;
pub(crate) const LOCAL_ID_MASK: u64 = (1u64 << SHARD_SHIFT) - 1;
pub(crate) const MAX_SHARDS: usize = 4096;
pub(crate) const PASSIVE_EP_BASE: u64 = 1u64 << 62;

#[inline]
fn encode_sharded_raw(shard_id: usize, local_id: u64) -> u64 {
    debug_assert!(shard_id < MAX_SHARDS);
    debug_assert!(local_id <= LOCAL_ID_MASK);
    ((shard_id as u64) << SHARD_SHIFT) | (local_id & LOCAL_ID_MASK)
}

#[inline]
fn decode_sharded_raw(global_id: u64) -> (usize, u64) {
    let shard_id = ((global_id >> SHARD_SHIFT) & 0x0fff) as usize;
    let local_id = global_id & LOCAL_ID_MASK;
    (shard_id, local_id)
}

/// Compile-time distinct shard-local batch ID (cannot be confused with an external sharded [`BatchId`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LocalBatchId(BatchId);

impl LocalBatchId {
    #[inline]
    pub fn decode(global: BatchId) -> (usize, Self) {
        let (shard_id, raw) = decode_sharded_raw(global.0);
        (shard_id, Self(BatchId(raw)))
    }

    #[inline]
    fn encode(self, shard_id: usize) -> BatchId {
        BatchId(encode_sharded_raw(shard_id, self.0 .0))
    }

    #[inline]
    fn raw(self) -> BatchId {
        self.0
    }
}

/// Compile-time distinct shard-local endpoint ID (must be encoded before crossing into [`RdmaBackend`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LocalEndpointId(EndpointId);

impl LocalEndpointId {
    #[inline]
    fn to_backend(self, shard_id: usize) -> EndpointId {
        EndpointId(encode_sharded_raw(shard_id, self.0 .0))
    }

    #[inline]
    fn raw(self) -> EndpointId {
        self.0
    }
}

/// Compile-time distinct shard-local slice ID (must be encoded/decoded at the [`RdmaBackend`] boundary).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LocalSliceId(SliceId);

impl LocalSliceId {
    #[inline]
    fn to_backend(self, shard_id: usize) -> SliceId {
        SliceId(encode_sharded_raw(shard_id, self.0 .0))
    }

    #[inline]
    fn from_backend(global: SliceId) -> (usize, Self) {
        let (shard_id, raw) = decode_sharded_raw(global.0);
        (shard_id, Self(SliceId(raw)))
    }

    #[inline]
    fn raw(self) -> SliceId {
        self.0
    }
}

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
    pub handshake_driver: Arc<dyn HandshakeDriver>,
}

/// Mapping from a staged host range to the user's GPU destination range for a staged Read.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StagedReadRange {
    pub staging_base: u64,
    pub gpu_base: u64,
    pub length: u64,
}

/// Pending H2D copy for a single staged RDMA Read slice into local GPU memory.
#[derive(Debug, Clone, Copy)]
struct StagedReadCopy {
    staging_addr: u64,
    gpu_addr: u64,
    length: u64,
}

type HandshakeResult = (LocalEndpointId, Result<()>);

struct ShardState {
    machine: ProtocolMachine,
    qp_rr: usize,
    recorder: Option<TraceRecorder>,
    /// Per-shard pending H2D copies for staged GPU Read slices (drained strictly before `CompleteSliceOk`).
    staged_reads: BTreeMap<SliceId, StagedReadCopy>,
}

/// Deep, encapsulated, shared-nothing shard owning an independent [`ProtocolMachine`],
/// handshake completion channel, CQ inbox, and staged-read tracker.
///
/// All internal fields are private: callers interact only through high-level shard
/// methods, and operations on distinct shards never contend on any shared protocol lock.
pub(crate) struct EngineShard {
    shard_id: usize,
    poll_lock: Mutex<()>,
    state: Mutex<ShardState>,
    handshake_tx: Sender<HandshakeResult>,
    handshake_rx: Mutex<Receiver<HandshakeResult>>,
    cq_tx: Sender<RdmaWorkCompletion>,
    cq_rx: Mutex<Receiver<RdmaWorkCompletion>>,
}

impl EngineShard {
    pub fn new(shard_id: usize, proto_cfg: ProtocolConfig, topology: &Topology) -> Self {
        let mut machine = ProtocolMachine::new(proto_cfg);
        machine.load_local_topology(topology);
        let (handshake_tx, handshake_rx) = mpsc::channel();
        let (cq_tx, cq_rx) = mpsc::channel();
        Self {
            shard_id,
            poll_lock: Mutex::new(()),
            state: Mutex::new(ShardState {
                machine,
                qp_rr: 0,
                recorder: None,
                staged_reads: BTreeMap::new(),
            }),
            handshake_tx,
            handshake_rx: Mutex::new(handshake_rx),
            cq_tx,
            cq_rx: Mutex::new(cq_rx),
        }
    }

    pub fn load_peer_topology(&self, seg_id: SegmentId, local: &Topology, remote: &Topology) {
        let mut st = self.state.lock().unwrap();
        st.machine.load_peer_topology(seg_id, local, remote);
    }

    pub fn enable_trace_recording(&self) {
        let mut st = self.state.lock().unwrap();
        let mut rec = TraceRecorder::new();
        rec.record_initial(st.machine.state());
        st.recorder = Some(rec);
    }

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
            active_quota_bytes: m.quota.devices.values().map(|d| d.active_bytes).sum(),
        }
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
        ctx: &Arc<ShardContext>,
        local_batch: LocalBatchId,
        requests: Vec<TransferRequest>,
        notification: Option<(SegmentId, Notification)>,
        staged_read_ranges: &[StagedReadRange],
    ) -> Result<()> {
        let now_ns = ctx.clock.now_ns();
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
            if !staged_read_ranges.is_empty() {
                Self::record_staged_read_slices(&mut st, &outcome.created_slices, staged_read_ranges);
            }
            outcome
        };
        self.execute_effects(ctx, outcome.effects)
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
    pub fn poll_work(
        &self,
        ctx: &Arc<ShardContext>,
        all_shards: &[Arc<EngineShard>],
    ) -> Result<bool> {
        let _poll_guard = self.poll_lock.lock().unwrap();
        let now_ns = ctx.clock.now_ns();
        let mut did_work = false;
        let mut first_err: Option<MagnumError> = None;

        did_work |= self.drain_handshakes(ctx, now_ns, &mut first_err);
        did_work |= self.check_timeouts(ctx, now_ns, &mut first_err);
        did_work |= self.drain_completions(ctx, all_shards, now_ns, &mut first_err);
        did_work |= self.schedule_queued(ctx, now_ns, &mut first_err);
        did_work |= self.reclaim_endpoints(ctx, &mut first_err);

        match first_err {
            Some(err) => Err(err),
            None => Ok(did_work),
        }
    }

    fn enqueue_routed_completion(&self, wc: RdmaWorkCompletion) {
        let _ = self.cq_tx.send(wc);
    }

    fn record_err(slot: &mut Option<MagnumError>, err: MagnumError) {
        if slot.is_none() {
            *slot = Some(err);
        }
    }

    fn apply_action(st: &mut ShardState, action: EngineAction) -> Result<StepOutcome> {
        let outcome = st.machine.step(action.clone())?;
        if let Some(rec) = st.recorder.as_mut() {
            rec.record_step(&action, st.machine.state());
        }
        Ok(outcome)
    }

    fn record_staged_read_slices(
        st: &mut ShardState,
        created_slices: &[SliceId],
        staged_read_ranges: &[StagedReadRange],
    ) {
        let mut entries = Vec::new();
        for &sid in created_slices {
            if let Some(slice) = st.machine.state().slices.get(&sid) {
                for r in staged_read_ranges {
                    if slice.source_addr >= r.staging_base
                        && slice.source_addr + slice.length <= r.staging_base + r.length
                    {
                        let off = slice.source_addr - r.staging_base;
                        entries.push((
                            sid,
                            StagedReadCopy {
                                staging_addr: slice.source_addr,
                                gpu_addr: r.gpu_base + off,
                                length: slice.length,
                            },
                        ));
                        break;
                    }
                }
            }
        }
        for (sid, copy) in entries {
            st.staged_reads.insert(sid, copy);
        }
    }

    fn prune_staged_read_if_terminal(st: &mut ShardState, slice_id: SliceId) {
        if matches!(
            st.machine.state().slices.get(&slice_id).map(|s| s.state),
            Some(SliceState::Failed | SliceState::Timeout | SliceState::Canceled)
        ) {
            st.staged_reads.remove(&slice_id);
        }
    }

    fn drain_handshakes(
        &self,
        ctx: &Arc<ShardContext>,
        now_ns: TimestampNs,
        first_err: &mut Option<MagnumError>,
    ) -> bool {
        let finished: Vec<HandshakeResult> = {
            let rx = self.handshake_rx.lock().unwrap();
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
            let outcome = {
                let mut st = self.state.lock().unwrap();
                Self::apply_action(&mut st, action)
            };
            match outcome {
                Ok(out) => {
                    if let Err(e) = self.execute_effects(ctx, out.effects) {
                        Self::record_err(first_err, e);
                    }
                }
                Err(e) => Self::record_err(first_err, e),
            }
        }
        did_work
    }

    fn check_timeouts(
        &self,
        ctx: &Arc<ShardContext>,
        now_ns: TimestampNs,
        first_err: &mut Option<MagnumError>,
    ) -> bool {
        let timed_out = {
            let st = self.state.lock().unwrap();
            st.machine.timed_out_slice_ids(now_ns)
        };
        let did_work = !timed_out.is_empty();
        for slice_id in timed_out {
            let outcome = {
                let mut st = self.state.lock().unwrap();
                let res =
                    Self::apply_action(&mut st, EngineAction::TimeoutSlice { slice_id, now_ns });
                Self::prune_staged_read_if_terminal(&mut st, slice_id);
                res
            };
            match outcome {
                Ok(out) => {
                    if let Err(e) = self.execute_effects(ctx, out.effects) {
                        Self::record_err(first_err, e);
                    }
                }
                Err(e) => Self::record_err(first_err, e),
            }
        }
        did_work
    }

    fn drain_completions(
        &self,
        ctx: &Arc<ShardContext>,
        all_shards: &[Arc<EngineShard>],
        now_ns: TimestampNs,
        first_err: &mut Option<MagnumError>,
    ) -> bool {
        let completions = match self.poll_completions(ctx, all_shards) {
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

            // For staged GPU Reads, perform the H2D copy strictly BEFORE transitioning
            // the slice to Completed. If H2D fails, convert to CompleteSliceErr so the
            // protocol machine releases QP depth and DeviceQuota cleanly instead of wedging.
            let mut h2d_failed = false;
            if wc.status == WcStatus::Success {
                let copy_opt = {
                    let mut st = self.state.lock().unwrap();
                    st.staged_reads.remove(&local_slice_id)
                };
                if let Some(copy) = copy_opt {
                    if let Err(e) = ctx.memory.copy_between(
                        copy.staging_addr,
                        copy.gpu_addr,
                        copy.length as usize,
                    ) {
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

            let outcome = {
                let mut st = self.state.lock().unwrap();
                let res = Self::apply_action(&mut st, action);
                Self::prune_staged_read_if_terminal(&mut st, local_slice_id);
                res
            };
            match outcome {
                Ok(out) => {
                    if let Err(e) = self.execute_effects(ctx, out.effects) {
                        Self::record_err(first_err, e);
                    }
                }
                Err(e) => Self::record_err(first_err, e),
            }
        }
        did_work
    }

    fn schedule_queued(
        &self,
        ctx: &Arc<ShardContext>,
        now_ns: TimestampNs,
        first_err: &mut Option<MagnumError>,
    ) -> bool {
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
            let path = match self.select_route(ctx, src_addr, target_seg_id, dst_addr, length, now_ns)
            {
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
                    if let Err(e) = self.execute_effects(ctx, effects) {
                        Self::record_err(first_err, e);
                    }
                }
                Err(e) => Self::record_err(first_err, e),
            }
        }
        did_work
    }

    fn reclaim_endpoints(
        &self,
        ctx: &Arc<ShardContext>,
        first_err: &mut Option<MagnumError>,
    ) -> bool {
        let reclaimable = {
            let st = self.state.lock().unwrap();
            st.machine.reclaimable_endpoint_ids()
        };
        let did_work = !reclaimable.is_empty();
        for ep_id in reclaimable {
            let outcome = {
                let mut st = self.state.lock().unwrap();
                Self::apply_action(&mut st, EngineAction::ReclaimEndpoint { ep_id })
            };
            match outcome {
                Ok(out) => {
                    if let Err(e) = self.execute_effects(ctx, out.effects) {
                        Self::record_err(first_err, e);
                    }
                }
                Err(e) => Self::record_err(first_err, e),
            }
        }
        did_work
    }

    fn poll_completions(
        &self,
        ctx: &ShardContext,
        all_shards: &[Arc<EngineShard>],
    ) -> Result<Vec<RdmaWorkCompletion>> {
        if ctx.backend.capabilities().sharded_cq {
            return ctx.backend.poll_cq(Some(self.shard_id), 64);
        }

        let mut own = Vec::new();
        {
            let rx = self.cq_rx.lock().unwrap();
            while let Ok(wc) = rx.try_recv() {
                own.push(wc);
            }
        }
        let polled = ctx.backend.poll_cq(None, 64)?;
        for wc in polled {
            let (owner_shard, _) = LocalSliceId::from_backend(wc.slice_id);
            if owner_shard == self.shard_id {
                own.push(wc);
            } else if let Some(target) = all_shards.get(owner_shard) {
                target.enqueue_routed_completion(wc);
            }
        }
        Ok(own)
    }

    fn select_route(
        &self,
        ctx: &ShardContext,
        src_addr: u64,
        target_seg_id: SegmentId,
        dst_addr: u64,
        length: u64,
        now_ns: TimestampNs,
    ) -> Result<PostPath> {
        let local_seg = ctx.segments.local();
        let target_seg = ctx.segments.get(target_seg_id)?;

        let src_loc = local_seg
            .find_buffer(src_addr, length)
            .map(|b| b.location.as_str())
            .unwrap_or("*");
        let dst_loc = target_seg
            .find_buffer(dst_addr, length)
            .map(|b| b.location.as_str())
            .unwrap_or("*");

        let local_cands = ctx
            .topology
            .preferred_nics(src_loc, ctx.params.allow_cross_numa);
        let remote_cands = target_seg
            .memory
            .topology
            .preferred_nics(dst_loc, ctx.params.allow_cross_numa);

        let st = self.state.lock().unwrap();
        st.machine
            .select_route(&local_cands, target_seg_id, &remote_cands, length, now_ns)
            .ok_or_else(|| MagnumError::NotFound("no RDMA route available".into()))
    }

    fn execute_effects(&self, ctx: &Arc<ShardContext>, effects: Vec<EngineEffect>) -> Result<()> {
        let shard_id = self.shard_id;
        for effect in effects {
            match effect {
                EngineEffect::InitiateHandshake { ep_id, path } => {
                    self.spawn_handshake(ctx, LocalEndpointId(ep_id), path);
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
                    let path = {
                        let st = self.state.lock().unwrap();
                        st.machine
                            .state()
                            .endpoints
                            .get(&ep_id)
                            .ok_or_else(|| MagnumError::NotFound(format!("endpoint {ep_id:?}")))?
                            .path
                    };
                    let local_seg = ctx.segments.local();
                    let remote_seg = ctx.segments.get(target_segment)?;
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

                    ctx.backend.post_rdma(RdmaWr {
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
                    })?;
                }

                EngineEffect::ResetEndpointQps { ep_id } => {
                    ctx.backend
                        .reset_endpoint_qps(LocalEndpointId(ep_id).to_backend(shard_id))?;
                }

                EngineEffect::DestroyEndpoint { ep_id } => {
                    ctx.backend
                        .destroy_endpoint_qps(LocalEndpointId(ep_id).to_backend(shard_id))?;
                }

                EngineEffect::SendNotification {
                    target_segment,
                    notification,
                    ..
                } => {
                    let seg = ctx.segments.get(target_segment)?;
                    ctx.backend.send_notification(&seg.name, notification)?;
                }
            }
        }
        Ok(())
    }

    fn spawn_handshake(
        &self,
        ctx: &Arc<ShardContext>,
        local_ep_id: LocalEndpointId,
        path: PostPath,
    ) {
        let backend_ep_id = local_ep_id.to_backend(self.shard_id);
        let tx = self.handshake_tx.clone();
        let driver = Arc::clone(&ctx.handshake_driver);
        let ctx = Arc::clone(ctx);
        let num_qps = ctx.params.endpoint.qp_mul_factor.max(1);

        driver.drive(Box::new(move || {
            let res = (|| -> Result<()> {
                let (local_qp_nums, local_notify_qp) =
                    ctx.backend
                        .create_endpoint_qps(backend_ep_id, path.local_nic, num_qps)?;

                let local_nic_name = ctx
                    .topology
                    .get_nic(path.local_nic)
                    .ok_or_else(|| MagnumError::NotFound(format!("nic {:?}", path.local_nic)))?
                    .name
                    .clone();

                let target_seg = ctx.segments.get(path.remote_segment)?;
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
                        local_segment_name: ctx.segment_name.clone(),
                        local_nic_name,
                        peer_segment_name: target_seg.name.clone(),
                        peer_nic_name: peer_nic_name.clone(),
                        qp_nums: local_qp_nums,
                        notify_qp_num: local_notify_qp,
                        reply_msg: String::new(),
                    };
                    let reply = ctx
                        .control
                        .bootstrap_rdma(&target_seg.memory.rpc_server_addr, req)?;
                    if !reply.reply_msg.is_empty() {
                        return Err(MagnumError::ControlPlane(reply.reply_msg));
                    }
                    (reply.qp_nums, reply.notify_qp_num)
                };

                ctx.backend.connect_endpoint_qps(
                    backend_ep_id,
                    &target_seg.name,
                    &peer_nic_name,
                    &peer_qp_nums,
                    peer_notify_qp,
                )?;
                Ok(())
            })();
            let _ = tx.send((local_ep_id, res));
        }));
    }
}
