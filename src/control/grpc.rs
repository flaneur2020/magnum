use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use tokio::net::TcpListener;
use tokio::runtime::{Builder, Handle, Runtime};
use tokio::sync::oneshot;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::{Channel, Endpoint, Server};
use tonic::{Code, Request, Response, Status};

use crate::control::{
    pb, BootstrapHandler, ControlPlane, NotifyHandler, PeerDirectory, StaticPeerDirectory,
};
use crate::error::{MagnumError, Result};
use crate::segment::{BootstrapDesc, SegmentDesc};
use crate::types::Notification;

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

/// Maximum number of cached peer HTTP/2 channels before evicting the oldest entry.
const MAX_CACHED_CHANNELS: usize = 256;

#[derive(Default)]
struct ChannelPool {
    map: BTreeMap<String, Channel>,
    order: VecDeque<String>,
}

impl ChannelPool {
    fn get(&self, uri: &str) -> Option<Channel> {
        self.map.get(uri).cloned()
    }

    fn insert(&mut self, uri: String, ch: Channel) -> Channel {
        if let Some(existing) = self.map.get(&uri) {
            return existing.clone();
        }
        while self.map.len() >= MAX_CACHED_CHANNELS {
            if let Some(evicted) = self.order.pop_front() {
                self.map.remove(&evicted);
            } else {
                break;
            }
        }
        self.order.push_back(uri.clone());
        self.map.insert(uri, ch.clone());
        ch
    }
}

/// Complete gRPC-backed [`ControlPlane`] implementation powered by Tonic over HTTP/2.
///
/// Decouples peer service discovery ([`PeerDirectory`]) from HTTP/2 RPC transport,
/// supports sharing an external Tokio runtime [`Handle`], and delegates per-peer
/// HTTP/2 connection pooling & lazy reconnect to Tonic's [`Channel`] inside a
/// bounded [`ChannelPool`].
pub struct GrpcControlPlane {
    owned_runtime: Option<Runtime>,
    handle: Handle,
    local_addr: String,
    local_segment: Arc<RwLock<Option<SegmentDesc>>>,
    directory: Arc<dyn PeerDirectory>,
    channels: RwLock<ChannelPool>,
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
    /// and a pluggable [`PeerDirectory`].
    pub fn start_with(
        bind_addr: &str,
        handle: Handle,
        directory: Arc<dyn PeerDirectory>,
    ) -> Result<Arc<Self>> {
        if handle.runtime_flavor() != tokio::runtime::RuntimeFlavor::MultiThread {
            return Err(MagnumError::InvalidArgument(
                "GrpcControlPlane::start_with requires a multi-threaded Tokio runtime handle"
                    .into(),
            ));
        }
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

        let mut owned_runtime = owned_runtime;
        let listener = match run_blocking_on(&handle, TcpListener::bind(bind_addr)) {
            Ok(l) => l,
            Err(e) => {
                if let Some(rt) = owned_runtime.take() {
                    shutdown_runtime_safely(rt);
                }
                return Err(MagnumError::Io(format!(
                    "failed to bind gRPC listener {bind_addr}: {e}"
                )));
            }
        };
        let local_addr = match listener.local_addr() {
            Ok(a) => a.to_string(),
            Err(e) => {
                if let Some(rt) = owned_runtime.take() {
                    shutdown_runtime_safely(rt);
                }
                return Err(MagnumError::Io(format!(
                    "failed to query gRPC local addr: {e}"
                )));
            }
        };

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
            channels: RwLock::new(ChannelPool::default()),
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
        if let Some(ch) = self.channels.read().unwrap().get(&uri) {
            return Ok(ch);
        }

        let endpoint = Endpoint::from_shared(uri.clone())
            .map_err(|e| MagnumError::InvalidArgument(format!("invalid gRPC uri {uri}: {e}")))?
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(15));

        // Reuse Tonic/Hyper's built-in lazy HTTP/2 connection pooling & reconnect,
        // entering `self.handle` so Tower's background Buffer task binds to our runtime.
        let _guard = self.handle.enter();
        let ch = endpoint.connect_lazy();
        Ok(self.channels.write().unwrap().insert(uri, ch))
    }

    fn run_blocking<F>(&self, fut: F) -> F::Output
    where
        F: std::future::Future + Send,
        F::Output: Send,
    {
        run_blocking_on(&self.handle, fut)
    }
}

/// Safely execute a future synchronously on `handle`:
/// - outside Tokio: direct `handle.block_on(fut)`
/// - on a multi-threaded Tokio worker: `tokio::task::block_in_place`
/// - on a `current_thread` Tokio runtime: scoped OS thread so `block_in_place` never panics
fn run_blocking_on<F>(handle: &Handle, fut: F) -> F::Output
where
    F: std::future::Future + Send,
    F::Output: Send,
{
    match Handle::try_current() {
        Err(_) => handle.block_on(fut),
        Ok(cur) if cur.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(|| handle.block_on(fut))
        }
        Ok(_) => std::thread::scope(|s| s.spawn(|| handle.block_on(fut)).join().unwrap()),
    }
}

/// Shut down an owned Tokio runtime without panicking if called from inside an active Tokio context.
fn shutdown_runtime_safely(rt: Runtime) {
    if Handle::try_current().is_ok() {
        std::thread::spawn(move || {
            rt.shutdown_timeout(Duration::from_secs(2));
        });
    } else {
        rt.shutdown_timeout(Duration::from_secs(2));
    }
}

impl Drop for GrpcControlPlane {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
        if let Some(rt) = self.owned_runtime.take() {
            shutdown_runtime_safely(rt);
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
            .run_blocking(client.get_segment_desc(pb::GetSegmentDescRequest {}))
            .map_err(status_to_magnum_err)?;
        let desc = SegmentDesc::try_from(resp.into_inner())?;
        if desc.name != segment_name {
            return Err(MagnumError::InvalidArgument(format!(
                "fetched segment name mismatch: requested '{segment_name}', got '{}'",
                desc.name
            )));
        }
        Ok(desc)
    }

    fn register_bootstrap_handler(&self, handler: BootstrapHandler) {
        *self.bootstrap_handler.write().unwrap() = Some(handler);
    }

    fn register_notify_handler(&self, handler: NotifyHandler) {
        *self.notify_handler.write().unwrap() = Some(handler);
    }

    fn clear_handlers(&self) {
        *self.bootstrap_handler.write().unwrap() = None;
        *self.notify_handler.write().unwrap() = None;
    }

    fn bootstrap_rdma(&self, peer_rpc_addr: &str, req: BootstrapDesc) -> Result<BootstrapDesc> {
        let ch = self.channel_for(peer_rpc_addr)?;
        let mut client = pb::control_service_client::ControlServiceClient::new(ch);
        let resp = self
            .run_blocking(client.bootstrap_rdma(pb::BootstrapDescMsg::from(req)))
            .map_err(status_to_magnum_err)?;
        Ok(BootstrapDesc::from(resp.into_inner()))
    }

    fn send_notify(&self, peer_rpc_addr: &str, notif: Notification) -> Result<()> {
        let ch = self.channel_for(peer_rpc_addr)?;
        let mut client = pb::control_service_client::ControlServiceClient::new(ch);
        self.run_blocking(client.send_notify(pb::NotificationMsg::from(notif)))
            .map_err(status_to_magnum_err)?;
        Ok(())
    }
}
