use std::collections::BTreeMap;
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
        })
    }
}

/// Per-node handle into an [`InMemoryControlFabric`].
pub struct InMemoryControlNode {
    local_addr: String,
    fabric: Arc<InMemoryControlFabric>,
}

impl ControlPlane for InMemoryControlNode {
    fn local_addr(&self) -> &str {
        &self.local_addr
    }

    fn publish_segment(&self, desc: SegmentDesc) -> Result<()> {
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
