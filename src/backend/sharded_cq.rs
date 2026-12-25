//! Backend-boundary adapter that turns any [`RdmaBackend`] without native per-shard CQs
//! (`!capabilities().sharded_cq`) into a sharded-CQ backend by demultiplexing polled
//! completions into per-shard inboxes.
//!
//! Pulling this adaptation to the backend boundary keeps [`crate::engine::TransferEngine`]
//! shards genuinely shared-nothing (no shard ever references sibling shards).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use crate::backend::{
    BackendCapabilities, MemoryRegSpec, RdmaBackend, RdmaWorkCompletion, RdmaWr, RegisteredMr,
};
use crate::engine::ids::LocalSliceId;
use crate::error::Result;
use crate::segment::DeviceDesc;
use crate::types::{EndpointId, MrHandle, NicId};

/// Adapts an [`RdmaBackend`] without native per-shard CQs into a sharded-CQ backend.
pub struct ShardedCqAdapter {
    inner: Arc<dyn RdmaBackend>,
    inboxes: Vec<Mutex<VecDeque<RdmaWorkCompletion>>>,
}

impl ShardedCqAdapter {
    pub fn new(inner: Arc<dyn RdmaBackend>, num_shards: usize) -> Self {
        let inboxes = (0..num_shards)
            .map(|_| Mutex::new(VecDeque::new()))
            .collect();
        Self { inner, inboxes }
    }
}

impl RdmaBackend for ShardedCqAdapter {
    fn devices(&self) -> Vec<DeviceDesc> {
        self.inner.devices()
    }

    fn capabilities(&self) -> BackendCapabilities {
        let mut caps = self.inner.capabilities();
        caps.sharded_cq = true;
        caps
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
        let Some(sid) = shard_id else {
            return self.inner.poll_cq(None, max_entries);
        };
        let mut out = Vec::with_capacity(max_entries);
        if let Some(inbox) = self.inboxes.get(sid) {
            let mut q = inbox.lock().unwrap();
            while out.len() < max_entries {
                match q.pop_front() {
                    Some(wc) => out.push(wc),
                    None => break,
                }
            }
        }
        if out.len() >= max_entries {
            return Ok(out);
        }

        let polled = match self.inner.poll_cq(None, max_entries) {
            Ok(p) => p,
            Err(err) => {
                // Roll back already-dequeued completions to the front of `inboxes[sid]`
                // so a transient `inner.poll_cq` error never drops valid WCs.
                if !out.is_empty() {
                    if let Some(inbox) = self.inboxes.get(sid) {
                        let mut q = inbox.lock().unwrap();
                        for wc in out.into_iter().rev() {
                            q.push_front(wc);
                        }
                    }
                }
                return Err(err);
            }
        };
        for wc in polled {
            let (owner, _) = LocalSliceId::from_backend(wc.slice_id);
            if owner == sid && out.len() < max_entries {
                out.push(wc);
            } else if let Some(inbox) = self.inboxes.get(owner) {
                inbox.lock().unwrap().push_back(wc);
            }
        }
        Ok(out)
    }
}

/// Ensure the backend supports per-shard CQ polling (`poll_cq(Some(shard_id), ...)`),
/// wrapping non-sharded backends in [`ShardedCqAdapter`].
pub fn adapt_backend_for_shards(
    backend: Arc<dyn RdmaBackend>,
    num_shards: usize,
) -> Arc<dyn RdmaBackend> {
    if backend.capabilities().sharded_cq {
        backend
    } else {
        Arc::new(ShardedCqAdapter::new(backend, num_shards))
    }
}
