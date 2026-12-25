use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use tokio::net::TcpListener;
use tokio::runtime::{Builder, Handle, Runtime};
use tokio::sync::oneshot;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::{Channel, Endpoint, Server};
use tonic::{Code, Request, Response, Status};

use crate::error::{MagnumError, Result};
use crate::segment::{BootstrapDesc, BufferDesc, DeviceDesc, MemorySegmentDesc, SegmentDesc};
use crate::topology::{MemEntry, MemType, NicEntry, NicType, Topology, DEVICE_PRIORITY_RANKS};
use crate::types::{NicId, Notification, TransportType};

pub mod pb {
    tonic::include_proto!("magnum.control.v1");
}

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
    fn bootstrap_rdma(&self, peer_rpc_addr: &str, req: BootstrapDesc) -> Result<BootstrapDesc>;
    fn send_notify(&self, peer_rpc_addr: &str, notif: Notification) -> Result<()>;
}

// =============================================================================
// In-memory control plane fabric (mirrors SimRdmaFabric + SimRdmaBackend)
// =============================================================================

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

// =============================================================================
// Protobuf <-> Domain conversions
// =============================================================================

impl From<NicType> for pb::NicType {
    fn from(value: NicType) -> Self {
        match value {
            NicType::Rdma => pb::NicType::Rdma,
            NicType::Tcp => pb::NicType::Tcp,
            NicType::Unknown => pb::NicType::Unknown,
        }
    }
}

impl From<pb::NicType> for NicType {
    fn from(value: pb::NicType) -> Self {
        match value {
            pb::NicType::Rdma => NicType::Rdma,
            pb::NicType::Tcp => NicType::Tcp,
            pb::NicType::Unknown => NicType::Unknown,
        }
    }
}

impl From<MemType> for pb::MemType {
    fn from(value: MemType) -> Self {
        match value {
            MemType::Host => pb::MemType::Host,
            MemType::Cuda => pb::MemType::Cuda,
            MemType::Rocm => pb::MemType::Rocm,
            MemType::Ascend => pb::MemType::Ascend,
            MemType::Unknown => pb::MemType::Unknown,
        }
    }
}

impl From<pb::MemType> for MemType {
    fn from(value: pb::MemType) -> Self {
        match value {
            pb::MemType::Host => MemType::Host,
            pb::MemType::Cuda => MemType::Cuda,
            pb::MemType::Rocm => MemType::Rocm,
            pb::MemType::Ascend => MemType::Ascend,
            pb::MemType::Unknown => MemType::Unknown,
        }
    }
}

impl From<TransportType> for pb::TransportType {
    fn from(value: TransportType) -> Self {
        match value {
            TransportType::Rdma => pb::TransportType::Rdma,
            TransportType::Shm => pb::TransportType::Shm,
            TransportType::Tcp => pb::TransportType::Tcp,
            TransportType::Unspec => pb::TransportType::Unspec,
        }
    }
}

impl From<pb::TransportType> for TransportType {
    fn from(value: pb::TransportType) -> Self {
        match value {
            pb::TransportType::Rdma => TransportType::Rdma,
            pb::TransportType::Shm => TransportType::Shm,
            pb::TransportType::Tcp => TransportType::Tcp,
            pb::TransportType::Unspec => TransportType::Unspec,
        }
    }
}

impl From<&Topology> for pb::TopologyMsg {
    fn from(topo: &Topology) -> Self {
        let nic_list = topo
            .nic_list
            .iter()
            .map(|n| pb::NicEntryMsg {
                name: n.name.clone(),
                pci_bus_id: n.pci_bus_id.clone(),
                nic_type: pb::NicType::from(n.nic_type) as i32,
                numa_node: n.numa_node as u64,
                bw_gbps: n.bw_gbps,
            })
            .collect();

        let mem_list = topo
            .mem_list
            .iter()
            .map(|m| pb::MemEntryMsg {
                name: m.name.clone(),
                pci_bus_id: m.pci_bus_id.clone(),
                mem_type: pb::MemType::from(m.mem_type) as i32,
                numa_node: m.numa_node as u64,
                device_list: m
                    .device_list
                    .iter()
                    .map(|tier| pb::NicTierMsg {
                        nic_ids: tier.iter().map(|id| id.0 as u64).collect(),
                    })
                    .collect(),
            })
            .collect();

        pb::TopologyMsg { nic_list, mem_list }
    }
}

impl From<pb::TopologyMsg> for Topology {
    fn from(msg: pb::TopologyMsg) -> Self {
        let nic_list = msg
            .nic_list
            .into_iter()
            .map(|n| NicEntry {
                name: n.name,
                pci_bus_id: n.pci_bus_id,
                nic_type: pb::NicType::try_from(n.nic_type)
                    .unwrap_or(pb::NicType::Unknown)
                    .into(),
                numa_node: n.numa_node as usize,
                bw_gbps: n.bw_gbps,
            })
            .collect();

        let mem_list = msg
            .mem_list
            .into_iter()
            .map(|m| {
                let mut device_list: [Vec<NicId>; DEVICE_PRIORITY_RANKS] =
                    std::array::from_fn(|_| Vec::new());
                for (i, tier) in m
                    .device_list
                    .into_iter()
                    .take(DEVICE_PRIORITY_RANKS)
                    .enumerate()
                {
                    device_list[i] = tier.nic_ids.into_iter().map(|id| NicId(id as usize)).collect();
                }
                MemEntry {
                    name: m.name,
                    pci_bus_id: m.pci_bus_id,
                    mem_type: pb::MemType::try_from(m.mem_type)
                        .unwrap_or(pb::MemType::Unknown)
                        .into(),
                    numa_node: m.numa_node as usize,
                    device_list,
                }
            })
            .collect();

        Topology { nic_list, mem_list }
    }
}

impl From<&SegmentDesc> for pb::SegmentDescMsg {
    fn from(desc: &SegmentDesc) -> Self {
        let buffers = desc
            .memory
            .buffers
            .iter()
            .map(|b| pb::BufferDescMsg {
                addr: b.addr,
                length: b.length,
                location: b.location.clone(),
                transports: b
                    .transports
                    .iter()
                    .copied()
                    .map(|t| pb::TransportType::from(t) as i32)
                    .collect(),
                rkeys: b.rkeys.clone(),
                internal: b.internal,
                mem_type: pb::MemType::from(b.mem_type) as i32,
                gdr_registered: b.gdr_registered,
            })
            .collect();

        let devices = desc
            .memory
            .devices
            .iter()
            .map(|d| pb::DeviceDescMsg {
                name: d.name.clone(),
                lid: d.lid as u32,
                gid: d.gid.clone(),
            })
            .collect();

        pb::SegmentDescMsg {
            name: desc.name.clone(),
            machine_id: desc.machine_id.clone(),
            memory: Some(pb::MemorySegmentDescMsg {
                topology: Some(pb::TopologyMsg::from(&desc.memory.topology)),
                buffers,
                rpc_server_addr: desc.memory.rpc_server_addr.clone(),
                devices,
            }),
        }
    }
}

impl From<pb::SegmentDescMsg> for SegmentDesc {
    fn from(msg: pb::SegmentDescMsg) -> Self {
        let mem = msg.memory.unwrap_or_default();
        let topology = mem.topology.map(Topology::from).unwrap_or_default();
        let buffers = mem
            .buffers
            .into_iter()
            .map(|b| BufferDesc {
                addr: b.addr,
                length: b.length,
                location: b.location,
                transports: b
                    .transports
                    .into_iter()
                    .map(|t| {
                        pb::TransportType::try_from(t)
                            .unwrap_or(pb::TransportType::Unspec)
                            .into()
                    })
                    .collect(),
                rkeys: b.rkeys,
                lkeys: Vec::new(),
                internal: b.internal,
                mem_type: pb::MemType::try_from(b.mem_type)
                    .unwrap_or(pb::MemType::Host)
                    .into(),
                gdr_registered: b.gdr_registered,
            })
            .collect();
        let devices = mem
            .devices
            .into_iter()
            .map(|d| DeviceDesc {
                name: d.name,
                lid: d.lid as u16,
                gid: d.gid,
            })
            .collect();

        SegmentDesc {
            name: msg.name,
            machine_id: msg.machine_id,
            memory: MemorySegmentDesc {
                topology,
                buffers,
                rpc_server_addr: mem.rpc_server_addr,
                devices,
            },
        }
    }
}

impl From<BootstrapDesc> for pb::BootstrapDescMsg {
    fn from(d: BootstrapDesc) -> Self {
        pb::BootstrapDescMsg {
            local_segment_name: d.local_segment_name,
            local_nic_name: d.local_nic_name,
            peer_segment_name: d.peer_segment_name,
            peer_nic_name: d.peer_nic_name,
            qp_nums: d.qp_nums,
            notify_qp_num: d.notify_qp_num,
            reply_msg: d.reply_msg,
        }
    }
}

impl From<pb::BootstrapDescMsg> for BootstrapDesc {
    fn from(m: pb::BootstrapDescMsg) -> Self {
        BootstrapDesc {
            local_segment_name: m.local_segment_name,
            local_nic_name: m.local_nic_name,
            peer_segment_name: m.peer_segment_name,
            peer_nic_name: m.peer_nic_name,
            qp_nums: m.qp_nums,
            notify_qp_num: m.notify_qp_num,
            reply_msg: m.reply_msg,
        }
    }
}

impl From<Notification> for pb::NotificationMsg {
    fn from(n: Notification) -> Self {
        pb::NotificationMsg {
            name: n.name,
            msg: n.msg,
        }
    }
}

impl From<pb::NotificationMsg> for Notification {
    fn from(m: pb::NotificationMsg) -> Self {
        Notification {
            name: m.name,
            msg: m.msg,
        }
    }
}

fn magnum_err_to_status(err: MagnumError) -> Status {
    match err {
        MagnumError::NotFound(m) => Status::not_found(m),
        MagnumError::InvalidArgument(m) => Status::invalid_argument(m),
        MagnumError::InvalidState(m) => Status::failed_precondition(m),
        MagnumError::Busy(m) => Status::resource_exhausted(m),
        other => Status::internal(other.to_string()),
    }
}

fn status_to_magnum_err(status: Status) -> MagnumError {
    match status.code() {
        Code::NotFound => MagnumError::NotFound(status.message().to_string()),
        Code::InvalidArgument => MagnumError::InvalidArgument(status.message().to_string()),
        Code::FailedPrecondition => MagnumError::InvalidState(status.message().to_string()),
        Code::ResourceExhausted => MagnumError::Busy(status.message().to_string()),
        _ => MagnumError::ControlPlane(format!("{}: {}", status.code(), status.message())),
    }
}

fn normalize_grpc_uri(addr: &str) -> String {
    if addr.starts_with("http://") || addr.starts_with("https://") {
        addr.to_string()
    } else {
        format!("http://{addr}")
    }
}

// =============================================================================
// gRPC Server & Client (Tonic / HTTP2 / Protobuf)
// =============================================================================

struct GrpcControlServiceImpl {
    local_segment: Arc<RwLock<Option<SegmentDesc>>>,
    bootstrap_handler: Arc<RwLock<Option<BootstrapHandler>>>,
    notify_handler: Arc<RwLock<Option<NotifyHandler>>>,
}

#[tonic::async_trait]
impl pb::control_service_server::ControlService for GrpcControlServiceImpl {
    async fn get_segment_desc(
        &self,
        _request: Request<pb::GetSegmentDescRequest>,
    ) -> std::result::Result<Response<pb::SegmentDescMsg>, Status> {
        let guard = self.local_segment.read().unwrap();
        let desc = guard
            .as_ref()
            .ok_or_else(|| Status::not_found("local segment not published"))?;
        Ok(Response::new(pb::SegmentDescMsg::from(desc)))
    }

    async fn bootstrap_rdma(
        &self,
        request: Request<pb::BootstrapDescMsg>,
    ) -> std::result::Result<Response<pb::BootstrapDescMsg>, Status> {
        let handler = self
            .bootstrap_handler
            .read()
            .unwrap()
            .clone()
            .ok_or_else(|| Status::failed_precondition("bootstrap handler not registered"))?;
        let desc = BootstrapDesc::from(request.into_inner());
        let reply = tokio::task::spawn_blocking(move || handler(desc))
            .await
            .map_err(|e| Status::internal(format!("bootstrap task panicked: {e}")))?
            .map_err(magnum_err_to_status)?;
        Ok(Response::new(pb::BootstrapDescMsg::from(reply)))
    }

    async fn send_notify(
        &self,
        request: Request<pb::NotificationMsg>,
    ) -> std::result::Result<Response<pb::Empty>, Status> {
        let handler = self
            .notify_handler
            .read()
            .unwrap()
            .clone()
            .ok_or_else(|| Status::failed_precondition("notify handler not registered"))?;
        let notif = Notification::from(request.into_inner());
        tokio::task::spawn_blocking(move || handler(notif))
            .await
            .map_err(|e| Status::internal(format!("notify task panicked: {e}")))?
            .map_err(magnum_err_to_status)?;
        Ok(Response::new(pb::Empty {}))
    }
}

/// Complete gRPC-backed [`ControlPlane`] implementation powered by Tonic over HTTP/2.
///
/// Decouples peer service discovery ([`PeerDirectory`]) from HTTP/2 RPC transport,
/// supports sharing an external Tokio runtime [`Handle`], and caches multiplexed
/// client channels per peer address.
pub struct GrpcControlPlane {
    /// Owned runtime when created via [`Self::start`]; `None` when sharing an external runtime.
    owned_runtime: Option<Runtime>,
    handle: Handle,
    local_addr: String,
    local_segment: Arc<RwLock<Option<SegmentDesc>>>,
    directory: Arc<dyn PeerDirectory>,
    channels: RwLock<BTreeMap<String, Channel>>,
    bootstrap_handler: Arc<RwLock<Option<BootstrapHandler>>>,
    notify_handler: Arc<RwLock<Option<NotifyHandler>>>,
    shutdown_tx: Mutex<Option<oneshot::Sender<()>>>,
}

impl GrpcControlPlane {
    /// Start a gRPC control-plane server with a dedicated Tokio runtime and
    /// [`StaticPeerDirectory`], bound to `bind_addr` (e.g. `"127.0.0.1:0"`).
    pub fn start(bind_addr: &str) -> Result<Arc<Self>> {
        let runtime = Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("magnum-grpc-cp")
            .enable_all()
            .build()
            .map_err(|e| MagnumError::Io(format!("failed to create tokio runtime: {e}")))?;
        let handle = runtime.handle().clone();
        Self::start_inner(bind_addr, Some(runtime), handle, StaticPeerDirectory::new())
    }

    /// Start a gRPC control-plane server reusing an existing Tokio runtime [`Handle`]
    /// and a pluggable [`PeerDirectory`] (e.g. shared static table, etcd, or HTTP).
    pub fn start_with(
        bind_addr: &str,
        handle: Handle,
        directory: Arc<dyn PeerDirectory>,
    ) -> Result<Arc<Self>> {
        Self::start_inner(bind_addr, None, handle, directory)
    }

    fn start_inner(
        bind_addr: &str,
        owned_runtime: Option<Runtime>,
        handle: Handle,
        directory: Arc<dyn PeerDirectory>,
    ) -> Result<Arc<Self>> {
        let local_segment: Arc<RwLock<Option<SegmentDesc>>> = Arc::new(RwLock::new(None));
        let bootstrap_handler: Arc<RwLock<Option<BootstrapHandler>>> =
            Arc::new(RwLock::new(None));
        let notify_handler: Arc<RwLock<Option<NotifyHandler>>> = Arc::new(RwLock::new(None));

        let listener = handle
            .block_on(TcpListener::bind(bind_addr))
            .map_err(|e| MagnumError::Io(format!("failed to bind gRPC listener {bind_addr}: {e}")))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| MagnumError::Io(format!("failed to query gRPC local addr: {e}")))?
            .to_string();

        let service = GrpcControlServiceImpl {
            local_segment: Arc::clone(&local_segment),
            bootstrap_handler: Arc::clone(&bootstrap_handler),
            notify_handler: Arc::clone(&notify_handler),
        };

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let incoming = TcpListenerStream::new(listener);

        handle.spawn(async move {
            let _ = Server::builder()
                .add_service(pb::control_service_server::ControlServiceServer::new(service))
                .serve_with_incoming_shutdown(incoming, async {
                    let _ = shutdown_rx.await;
                })
                .await;
        });

        Ok(Arc::new(Self {
            owned_runtime,
            handle,
            local_addr,
            local_segment,
            directory,
            channels: RwLock::new(BTreeMap::new()),
            bootstrap_handler,
            notify_handler,
            shutdown_tx: Mutex::new(Some(shutdown_tx)),
        }))
    }

    pub fn local_addr(&self) -> &str {
        &self.local_addr
    }

    /// Register a peer's `(segment_name -> grpc_addr)` mapping in the backing [`PeerDirectory`].
    pub fn register_peer_addr(&self, segment_name: impl AsRef<str>, rpc_addr: impl AsRef<str>) {
        self.directory
            .register_peer(segment_name.as_ref(), rpc_addr.as_ref());
    }

    fn channel_for(&self, peer_addr: &str) -> Result<Channel> {
        let uri = normalize_grpc_uri(peer_addr);
        if let Some(ch) = self.channels.read().unwrap().get(&uri).cloned() {
            return Ok(ch);
        }

        let endpoint = Endpoint::from_shared(uri.clone())
            .map_err(|e| MagnumError::InvalidArgument(format!("invalid gRPC uri {uri}: {e}")))?
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(15));

        let ch = self
            .handle
            .block_on(endpoint.connect())
            .map_err(|e| MagnumError::ControlPlane(format!("gRPC connect {uri} failed: {e}")))?;

        let mut map = self.channels.write().unwrap();
        let entry = map.entry(uri).or_insert_with(|| ch.clone());
        Ok(entry.clone())
    }
}

impl Drop for GrpcControlPlane {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
        if let Some(rt) = self.owned_runtime.take() {
            rt.shutdown_timeout(Duration::from_secs(2));
        }
    }
}

impl ControlPlane for GrpcControlPlane {
    fn local_addr(&self) -> &str {
        &self.local_addr
    }

    fn publish_segment(&self, desc: SegmentDesc) -> Result<()> {
        *self.local_segment.write().unwrap() = Some(desc);
        Ok(())
    }

    fn fetch_segment(&self, segment_name: &str) -> Result<SegmentDesc> {
        let peer_addr = self.directory.resolve_peer(segment_name)?;
        let ch = self.channel_for(&peer_addr)?;
        let mut client = pb::control_service_client::ControlServiceClient::new(ch);
        let resp = self
            .handle
            .block_on(client.get_segment_desc(pb::GetSegmentDescRequest {}))
            .map_err(status_to_magnum_err)?;
        Ok(SegmentDesc::from(resp.into_inner()))
    }

    fn register_bootstrap_handler(&self, handler: BootstrapHandler) {
        *self.bootstrap_handler.write().unwrap() = Some(handler);
    }

    fn register_notify_handler(&self, handler: NotifyHandler) {
        *self.notify_handler.write().unwrap() = Some(handler);
    }

    fn bootstrap_rdma(&self, peer_rpc_addr: &str, req: BootstrapDesc) -> Result<BootstrapDesc> {
        let ch = self.channel_for(peer_rpc_addr)?;
        let mut client = pb::control_service_client::ControlServiceClient::new(ch);
        let resp = self
            .handle
            .block_on(client.bootstrap_rdma(pb::BootstrapDescMsg::from(req)))
            .map_err(status_to_magnum_err)?;
        Ok(BootstrapDesc::from(resp.into_inner()))
    }

    fn send_notify(&self, peer_rpc_addr: &str, notif: Notification) -> Result<()> {
        let ch = self.channel_for(peer_rpc_addr)?;
        let mut client = pb::control_service_client::ControlServiceClient::new(ch);
        self.handle
            .block_on(client.send_notify(pb::NotificationMsg::from(notif)))
            .map_err(status_to_magnum_err)?;
        Ok(())
    }
}
