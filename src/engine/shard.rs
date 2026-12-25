use std::collections::BTreeMap;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Mutex;

use crate::backend::RdmaWorkCompletion;
use crate::error::Result;
use crate::protocol::itf::TraceRecorder;
use crate::protocol::{EngineAction, ProtocolConfig, ProtocolMachine, StepOutcome};
use crate::topology::Topology;
use crate::types::{EndpointId, SliceId};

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
pub(crate) fn encode_sharded_id(shard_id: usize, local_id: u64) -> u64 {
    debug_assert!(shard_id < MAX_SHARDS);
    debug_assert!(local_id <= LOCAL_ID_MASK);
    ((shard_id as u64) << SHARD_SHIFT) | (local_id & LOCAL_ID_MASK)
}

#[inline]
pub(crate) fn decode_sharded_id(global_id: u64) -> (usize, u64) {
    let shard_id = ((global_id >> SHARD_SHIFT) & 0x0fff) as usize;
    let local_id = global_id & LOCAL_ID_MASK;
    (shard_id, local_id)
}

pub(crate) type HandshakeResult = (EndpointId, Result<()>);

/// Pending H2D copy for a staged RDMA Read slice into local GPU memory.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StagedReadCopy {
    pub staging_addr: u64,
    pub gpu_addr: u64,
    pub length: u64,
}

/// Self-contained, shared-nothing shard owning an independent [`ProtocolMachine`],
/// handshake completion channel, and CQ inbox.
///
/// Operations on different shards never contend on any shared protocol mutex.
pub(crate) struct EngineShard {
    pub shard_id: usize,
    /// Serializes progress polling on this shard only (different shards poll in parallel).
    pub poll_lock: Mutex<()>,
    /// Protects this shard's pure Sans-I/O protocol state (held only during in-memory transitions).
    pub state: Mutex<ShardState>,
    /// Per-shard non-blocking handshake completion channel.
    pub handshake_tx: Sender<HandshakeResult>,
    pub handshake_rx: Mutex<Receiver<HandshakeResult>>,
    /// Per-shard CQ inbox used only when the backend does not implement sharded CQs.
    pub cq_tx: Sender<RdmaWorkCompletion>,
    pub cq_rx: Mutex<Receiver<RdmaWorkCompletion>>,
}

pub(crate) struct ShardState {
    pub machine: ProtocolMachine,
    pub qp_rr: usize,
    pub recorder: Option<TraceRecorder>,
    /// Per-shard pending H2D copies for staged GPU Read slices (drained strictly before `CompleteSliceOk`).
    pub staged_reads: BTreeMap<SliceId, StagedReadCopy>,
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

    pub fn apply_action(st: &mut ShardState, action: EngineAction) -> Result<StepOutcome> {
        let outcome = st.machine.step(action.clone())?;
        if let Some(rec) = st.recorder.as_mut() {
            rec.record_step(&action, st.machine.state());
        }
        Ok(outcome)
    }
}
