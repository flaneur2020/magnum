//! Compile-time distinct shard-local IDs and bijective `(shard_id, local_id)` bit-packing.
//!
//! Bit layout for globally unique shard-tagged IDs (`BatchId`, backend `SliceId`, backend `EndpointId`):
//! - Bits `[0..48)`: shard-local monotonic ID (matching `ProtocolMachine` 1-to-1)
//! - Bits `[48..60)`: owning `shard_id` (up to 4096 shards)
//! - Bit `62`: reserved for passive responder endpoints created by the control-plane bootstrap handler

use crate::types::{BatchId, EndpointId, SliceId};

pub(crate) const SHARD_SHIFT: u32 = 48;
pub(crate) const LOCAL_ID_MASK: u64 = (1u64 << SHARD_SHIFT) - 1;
pub(crate) const MAX_SHARDS: usize = 4096;
pub(crate) const PASSIVE_EP_BASE: u64 = 1u64 << 62;

#[inline]
pub(crate) fn encode_sharded_raw(shard_id: usize, local_id: u64) -> u64 {
    debug_assert!(shard_id < MAX_SHARDS);
    debug_assert!(local_id <= LOCAL_ID_MASK);
    ((shard_id as u64) << SHARD_SHIFT) | (local_id & LOCAL_ID_MASK)
}

#[cfg(feature = "dst")]
#[inline]
pub(crate) fn encode_shard_slice_id(shard_id: usize, local_slice_id: u64) -> SliceId {
    SliceId(encode_sharded_raw(shard_id, local_slice_id))
}

#[inline]
pub(crate) fn decode_sharded_raw(global_id: u64) -> (usize, u64) {
    let shard_id = (global_id >> SHARD_SHIFT) as usize;
    let local_id = global_id & LOCAL_ID_MASK;
    (shard_id, local_id)
}

/// Compile-time distinct shard-local batch ID (cannot be confused with an external sharded [`BatchId`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LocalBatchId(pub(crate) BatchId);

impl LocalBatchId {
    #[inline]
    pub fn decode(global: BatchId) -> (usize, Self) {
        let (shard_id, raw) = decode_sharded_raw(global.0);
        (shard_id, Self(BatchId(raw)))
    }

    #[inline]
    pub fn encode(self, shard_id: usize) -> BatchId {
        BatchId(encode_sharded_raw(shard_id, self.0 .0))
    }

    #[inline]
    pub fn raw(self) -> BatchId {
        self.0
    }
}

/// Compile-time distinct shard-local endpoint ID (must be encoded before crossing into [`crate::backend::RdmaBackend`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LocalEndpointId(pub(crate) EndpointId);

impl LocalEndpointId {
    #[inline]
    pub fn to_backend(self, shard_id: usize) -> EndpointId {
        EndpointId(encode_sharded_raw(shard_id, self.0 .0))
    }

    #[inline]
    pub fn raw(self) -> EndpointId {
        self.0
    }
}

/// Compile-time distinct shard-local slice ID (must be encoded/decoded at the [`crate::backend::RdmaBackend`] boundary).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LocalSliceId(pub(crate) SliceId);

impl LocalSliceId {
    #[inline]
    pub fn to_backend(self, shard_id: usize) -> SliceId {
        SliceId(encode_sharded_raw(shard_id, self.0 .0))
    }

    #[inline]
    pub fn from_backend(global: SliceId) -> (usize, Self) {
        let (shard_id, raw) = decode_sharded_raw(global.0);
        (shard_id, Self(SliceId(raw)))
    }

    #[inline]
    pub fn raw(self) -> SliceId {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_id_bit_packing_is_bijective_and_disjoint_from_passive_endpoints() {
        let shard_edges = [0usize, 1, 7, 255, MAX_SHARDS - 1];
        let local_edges = [0u64, 1, 42, 0xFFFF_FFFF, LOCAL_ID_MASK];

        for &shard in &shard_edges {
            for &local in &local_edges {
                let encoded = encode_sharded_raw(shard, local);
                let (dec_shard, dec_local) = decode_sharded_raw(encoded);
                assert_eq!((dec_shard, dec_local), (shard, local));
                assert!(
                    encoded < PASSIVE_EP_BASE,
                    "encoded initiator ID {encoded:#x} must never collide with PASSIVE_EP_BASE ({PASSIVE_EP_BASE:#x})"
                );
            }
        }
    }
}
