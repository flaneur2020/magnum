pub mod grpc;
pub mod in_memory;
mod proto_conv;

#[allow(clippy::result_large_err)]
pub mod pb {
    tonic::include_proto!("magnum.control.v1");
}

pub use grpc::GrpcControlPlane;
pub use in_memory::{InMemoryControlFabric, InMemoryControlNode};

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use crate::error::{MagnumError, Result};
use crate::segment::{BootstrapDesc, SegmentDesc};
use crate::types::Notification;

/// Callback invoked on a peer node when an initiator requests QP bootstrap.
pub type BootstrapHandler = Arc<dyn Fn(BootstrapDesc) -> Result<BootstrapDesc> + Send + Sync>;

/// Callback invoked on a peer node when a control-plane notification arrives.
pub type NotifyHandler = Arc<dyn Fn(Notification) -> Result<()> + Send + Sync>;

/// Service-discovery abstraction mapping `segment_name -> peer_rpc_addr`.
///
/// Decoupled from [`ControlPlane`] RPC transport so production deployments can
/// plug in etcd, HTTP metadata servers, or DNS without touching gRPC transport code.
pub trait PeerDirectory: Send + Sync {
    fn register_peer(&self, segment_name: &str, rpc_addr: &str);
    fn resolve_peer(&self, segment_name: &str) -> Result<String>;
}

/// Thread-safe static `(segment_name -> rpc_addr)` directory.
#[derive(Default)]
pub struct StaticPeerDirectory {
    peers: RwLock<BTreeMap<String, String>>,
}

impl StaticPeerDirectory {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }
}

impl PeerDirectory for StaticPeerDirectory {
    fn register_peer(&self, segment_name: &str, rpc_addr: &str) {
        self.peers
            .write()
            .unwrap()
            .insert(segment_name.to_string(), rpc_addr.to_string());
    }

    fn resolve_peer(&self, segment_name: &str) -> Result<String> {
        self.peers
            .read()
            .unwrap()
            .get(segment_name)
            .cloned()
            .ok_or_else(|| {
                MagnumError::NotFound(format!("peer rpc addr for segment {segment_name}"))
            })
    }
}

/// Control-plane abstraction for segment metadata exchange, QP bootstrap
/// handshakes, and out-of-band notifications.
pub trait ControlPlane: Send + Sync {
    /// Local RPC endpoint address advertised in this node's [`SegmentDesc`].
    fn local_addr(&self) -> &str;
    fn publish_segment(&self, desc: SegmentDesc) -> Result<()>;
    fn fetch_segment(&self, segment_name: &str) -> Result<SegmentDesc>;
    fn register_bootstrap_handler(&self, handler: BootstrapHandler);
    fn register_notify_handler(&self, handler: NotifyHandler);
    /// Remove previously registered handlers (called on [`crate::TransferEngine`] drop).
    fn clear_handlers(&self) {}
    fn bootstrap_rdma(&self, peer_rpc_addr: &str, req: BootstrapDesc) -> Result<BootstrapDesc>;
    fn send_notify(&self, peer_rpc_addr: &str, notif: Notification) -> Result<()>;
}
