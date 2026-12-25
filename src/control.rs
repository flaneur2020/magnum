use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;

use serde::{Deserialize, Serialize};

use crate::error::{Result, MagnumError};
use crate::segment::{BootstrapDesc, SegmentDesc};
use crate::types::Notification;

/// Callback invoked on a peer node when an initiator requests QP bootstrap.
pub type BootstrapHandler = Arc<dyn Fn(BootstrapDesc) -> Result<BootstrapDesc> + Send + Sync>;

/// Callback invoked on a peer node when a control-plane notification arrives.
pub type NotifyHandler = Arc<dyn Fn(Notification) -> Result<()> + Send + Sync>;

/// Control-plane abstraction for segment metadata exchange, QP bootstrap
/// handshakes, and out-of-band notifications (mirrors Mooncake TENT `ControlService`/`ControlClient`).
pub trait ControlPlane: Send + Sync {
    fn publish_segment(&self, desc: SegmentDesc) -> Result<()>;
    fn fetch_segment(&self, segment_name: &str) -> Result<SegmentDesc>;
    fn register_bootstrap_handler(&self, rpc_addr: &str, handler: BootstrapHandler);
    fn register_notify_handler(&self, rpc_addr: &str, handler: NotifyHandler);
    fn bootstrap_rdma(&self, peer_rpc_addr: &str, req: BootstrapDesc) -> Result<BootstrapDesc>;
    fn send_notify(&self, peer_rpc_addr: &str, notif: Notification) -> Result<()>;
}

/// In-memory control plane for multi-node in-process simulation and testing.
#[derive(Default)]
pub struct InMemoryControlPlane {
    segments: RwLock<BTreeMap<String, SegmentDesc>>,
    bootstrap_handlers: RwLock<BTreeMap<String, BootstrapHandler>>,
    notify_handlers: RwLock<BTreeMap<String, NotifyHandler>>,
}

impl InMemoryControlPlane {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }
}

impl ControlPlane for InMemoryControlPlane {
    fn publish_segment(&self, desc: SegmentDesc) -> Result<()> {
        self.segments
            .write()
            .unwrap()
            .insert(desc.name.clone(), desc);
        Ok(())
    }

    fn fetch_segment(&self, segment_name: &str) -> Result<SegmentDesc> {
        self.segments
            .read()
            .unwrap()
            .get(segment_name)
            .cloned()
            .ok_or_else(|| MagnumError::SegmentNotFound(segment_name.to_string()))
    }

    fn register_bootstrap_handler(&self, rpc_addr: &str, handler: BootstrapHandler) {
        self.bootstrap_handlers
            .write()
            .unwrap()
            .insert(rpc_addr.to_string(), handler);
    }

    fn register_notify_handler(&self, rpc_addr: &str, handler: NotifyHandler) {
        self.notify_handlers
            .write()
            .unwrap()
            .insert(rpc_addr.to_string(), handler);
    }

    fn bootstrap_rdma(&self, peer_rpc_addr: &str, req: BootstrapDesc) -> Result<BootstrapDesc> {
        let handler = self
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

/// Wire protocol for the TCP/JSON control-plane RPC server.
#[derive(Debug, Serialize, Deserialize)]
enum RpcRequest {
    GetSegmentDesc,
    BootstrapRdma(BootstrapDesc),
    Notify(Notification),
}

#[derive(Debug, Serialize, Deserialize)]
enum RpcResponse {
    SegmentDesc(SegmentDesc),
    BootstrapRdma(BootstrapDesc),
    Ok,
    Err(String),
}

/// Real TCP/JSON control-plane server for multi-process / multi-node segment
/// discovery and QP bootstrap handshakes.
pub struct TcpControlServer {
    local_addr: String,
    running: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl TcpControlServer {
    pub fn start(
        bind_addr: &str,
        segment_provider: Arc<dyn Fn() -> SegmentDesc + Send + Sync>,
        bootstrap_handler: BootstrapHandler,
        notify_handler: NotifyHandler,
    ) -> Result<Self> {
        let listener = TcpListener::bind(bind_addr)?;
        listener.set_nonblocking(true)?;
        let local_addr = listener.local_addr()?.to_string();
        let running = Arc::new(AtomicBool::new(true));
        let running_clone = Arc::clone(&running);

        let handle = thread::spawn(move || {
            while running_clone.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = handle_tcp_client(
                            stream,
                            &segment_provider,
                            &bootstrap_handler,
                            &notify_handler,
                        );
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(std::time::Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            local_addr,
            running,
            handle: Some(handle),
        })
    }

    pub fn addr(&self) -> &str {
        &self.local_addr
    }
}

impl Drop for TcpControlServer {
    fn drop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn handle_tcp_client(
    mut stream: TcpStream,
    segment_provider: &Arc<dyn Fn() -> SegmentDesc + Send + Sync>,
    bootstrap_handler: &BootstrapHandler,
    notify_handler: &NotifyHandler,
) -> Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let req: RpcRequest = serde_json::from_str(&line)?;
    let resp = match req {
        RpcRequest::GetSegmentDesc => RpcResponse::SegmentDesc(segment_provider()),
        RpcRequest::BootstrapRdma(desc) => match bootstrap_handler(desc) {
            Ok(reply) => RpcResponse::BootstrapRdma(reply),
            Err(e) => RpcResponse::Err(e.to_string()),
        },
        RpcRequest::Notify(notif) => match notify_handler(notif) {
            Ok(()) => RpcResponse::Ok,
            Err(e) => RpcResponse::Err(e.to_string()),
        },
    };
    let payload = serde_json::to_string(&resp)? + "\n";
    stream.write_all(payload.as_bytes())?;
    stream.flush()?;
    Ok(())
}

/// TCP/JSON RPC client matching [`TcpControlServer`].
pub struct TcpControlClient;

impl TcpControlClient {
    fn call(addr: &str, req: &RpcRequest) -> Result<RpcResponse> {
        let mut stream = TcpStream::connect(addr)?;
        let payload = serde_json::to_string(req)? + "\n";
        stream.write_all(payload.as_bytes())?;
        stream.flush()?;
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader.read_line(&mut line)?;
        Ok(serde_json::from_str(&line)?)
    }

    pub fn get_segment_desc(addr: &str) -> Result<SegmentDesc> {
        match Self::call(addr, &RpcRequest::GetSegmentDesc)? {
            RpcResponse::SegmentDesc(d) => Ok(d),
            RpcResponse::Err(e) => Err(MagnumError::ControlPlane(e)),
            _ => Err(MagnumError::ControlPlane("unexpected rpc response".into())),
        }
    }

    pub fn bootstrap_rdma(addr: &str, req: BootstrapDesc) -> Result<BootstrapDesc> {
        match Self::call(addr, &RpcRequest::BootstrapRdma(req))? {
            RpcResponse::BootstrapRdma(d) => Ok(d),
            RpcResponse::Err(e) => Err(MagnumError::ControlPlane(e)),
            _ => Err(MagnumError::ControlPlane("unexpected rpc response".into())),
        }
    }

    pub fn send_notify(addr: &str, notif: Notification) -> Result<()> {
        match Self::call(addr, &RpcRequest::Notify(notif))? {
            RpcResponse::Ok => Ok(()),
            RpcResponse::Err(e) => Err(MagnumError::ControlPlane(e)),
            _ => Err(MagnumError::ControlPlane("unexpected rpc response".into())),
        }
    }
}
