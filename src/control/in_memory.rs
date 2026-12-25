use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use crate::control::{BootstrapHandler, ControlPlane, NotifyHandler};
use crate::error::{MagnumError, Result};
use crate::segment::{BootstrapDesc, SegmentDesc};
use crate::types::Notification;

/// Shared in-memory control-plane fabric for multi-node in-process simulation and DST.
#[derive(Default)]
pub struct InMemoryControlFabric {
    segments: RwLock<BTreeMap<String, SegmentDesc>>,
    bootstrap_handlers: RwLock<BTreeMap<String, BootstrapHandler>>,
    notify_handlers: RwLock<BTreeMap<String, NotifyHandler>>,
}

impl InMemoryControlFabric {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Attach a node endpoint at `local_addr` (e.g. `"sim://node-a:9000"`).
    pub fn attach_node(self: &Arc<Self>, local_addr: impl Into<String>) -> Arc<InMemoryControlNode> {
        Arc::new(InMemoryControlNode {
            local_addr: local_addr.into(),
            fabric: Arc::clone(self),
            fail_next_publish: AtomicUsize::new(0),
            fail_next_bootstrap: AtomicUsize::new(0),
        })
    }
}

/// Per-node handle into an [`InMemoryControlFabric`].
pub struct InMemoryControlNode {
    local_addr: String,
    fabric: Arc<InMemoryControlFabric>,
    fail_next_publish: AtomicUsize,
    fail_next_bootstrap: AtomicUsize,
}

impl InMemoryControlNode {
    /// Inject failures into the next `count` `publish_segment` calls.
    pub fn set_fail_next_publish(&self, count: usize) {
        self.fail_next_publish.store(count, Ordering::SeqCst);
    }

    /// Inject failures into the next `count` `bootstrap_rdma` calls.
    pub fn set_fail_next_bootstrap(&self, count: usize) {
        self.fail_next_bootstrap.store(count, Ordering::SeqCst);
    }
}

fn consume_fault(counter: &AtomicUsize) -> bool {
    let mut cur = counter.load(Ordering::SeqCst);
    while cur > 0 {
        match counter.compare_exchange_weak(cur, cur - 1, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return true,
            Err(next) => cur = next,
        }
    }
    false
}

impl ControlPlane for InMemoryControlNode {
    fn local_addr(&self) -> &str {
        &self.local_addr
    }

    fn publish_segment(&self, desc: SegmentDesc) -> Result<()> {
        if consume_fault(&self.fail_next_publish) {
            return Err(MagnumError::ControlPlane(
                "injected publish_segment failure".into(),
            ));
        }
        self.fabric
            .segments
            .write()
            .unwrap()
            .insert(desc.name.clone(), desc);
        Ok(())
    }

    fn fetch_segment(&self, segment_name: &str) -> Result<SegmentDesc> {
        self.fabric
            .segments
            .read()
            .unwrap()
            .get(segment_name)
            .cloned()
            .ok_or_else(|| MagnumError::NotFound(format!("segment {segment_name}")))
    }

    fn register_bootstrap_handler(&self, handler: BootstrapHandler) {
        self.fabric
            .bootstrap_handlers
            .write()
            .unwrap()
            .insert(self.local_addr.clone(), handler);
    }

    fn register_notify_handler(&self, handler: NotifyHandler) {
        self.fabric
            .notify_handlers
            .write()
            .unwrap()
            .insert(self.local_addr.clone(), handler);
    }

    fn bootstrap_rdma(&self, peer_rpc_addr: &str, req: BootstrapDesc) -> Result<BootstrapDesc> {
        if consume_fault(&self.fail_next_bootstrap) {
            return Err(MagnumError::ControlPlane(
                "injected bootstrap_rdma failure".into(),
            ));
        }
        let handler = self
            .fabric
            .bootstrap_handlers
            .read()
            .unwrap()
            .get(peer_rpc_addr)
            .cloned()
            .ok_or_else(|| {
                MagnumError::ControlPlane(format!("no bootstrap handler at {peer_rpc_addr}"))
            })?;
        handler(req)
    }

    fn send_notify(&self, peer_rpc_addr: &str, notif: Notification) -> Result<()> {
        let handler = self
            .fabric
            .notify_handlers
            .read()
            .unwrap()
            .get(peer_rpc_addr)
            .cloned()
            .ok_or_else(|| {
                MagnumError::ControlPlane(format!("no notify handler at {peer_rpc_addr}"))
            })?;
        handler(notif)
    }
}
