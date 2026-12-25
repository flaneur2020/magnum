use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use crate::backend::{RdmaBackend, RdmaWorkCompletion, RdmaWr, RegisteredMr, WcStatus};
use crate::error::{Result, MagnumError};
use crate::segment::DeviceDesc;
use crate::topology::Topology;
use crate::types::{EndpointId, MrHandle, NicId, Notification, OpCode, Permission};

/// Shared simulated RDMA fabric connecting multiple in-process [`SimRdmaBackend`] nodes.
///
/// Performs real byte copies between registered node buffers for RDMA Read/Write
/// and supports deterministic fault injection for testing retries, timeouts, and
/// rail failover.
#[derive(Default)]
pub struct SimRdmaFabric {
    nodes: RwLock<BTreeMap<String, Arc<SimNodeState>>>,
    next_mr_key: AtomicU32,
    next_qp_num: AtomicU32,
    next_addr_page: AtomicU64,
}

impl SimRdmaFabric {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            nodes: RwLock::new(BTreeMap::new()),
            next_mr_key: AtomicU32::new(0x1000),
            next_qp_num: AtomicU32::new(100),
            next_addr_page: AtomicU64::new(1),
        })
    }

    pub fn attach_node(
        self: &Arc<Self>,
        segment_name: impl Into<String>,
        topology: &Topology,
    ) -> Arc<SimRdmaBackend> {
        let name = segment_name.into();
        let devices: Vec<DeviceDesc> = topology
            .nic_list
            .iter()
            .enumerate()
            .map(|(i, nic)| DeviceDesc {
                name: nic.name.clone(),
                lid: (i + 1) as u16,
                gid: format!("fe80::sim:{name}:{i}"),
            })
            .collect();

        let state = Arc::new(SimNodeState {
            devices,
            buffers: RwLock::new(BTreeMap::new()),
            mrs: RwLock::new(BTreeMap::new()),
            endpoints: Mutex::new(BTreeMap::new()),
            cq: Mutex::new(VecDeque::new()),
            notifications: Mutex::new(VecDeque::new()),
            faults: Mutex::new(SimFaultConfig::default()),
            next_mr_handle: AtomicU64::new(1),
        });

        self.nodes
            .write()
            .unwrap()
            .insert(name.clone(), Arc::clone(&state));

        Arc::new(SimRdmaBackend {
            segment_name: name,
            fabric: Arc::clone(self),
            state,
        })
    }

    fn alloc_addr(&self, size: usize) -> u64 {
        let pages = ((size as u64).max(1) + 4095) / 4096;
        let base_page = self.next_addr_page.fetch_add(pages + 1, Ordering::SeqCst);
        base_page * 0x10000
    }

    fn alloc_key(&self) -> u32 {
        self.next_mr_key.fetch_add(1, Ordering::SeqCst)
    }

    fn alloc_qp_num(&self) -> u32 {
        self.next_qp_num.fetch_add(1, Ordering::SeqCst)
    }

    fn get_node(&self, segment_name: &str) -> Result<Arc<SimNodeState>> {
        self.nodes
            .read()
            .unwrap()
            .get(segment_name)
            .cloned()
            .ok_or_else(|| MagnumError::SegmentNotFound(segment_name.to_string()))
    }
}

#[derive(Default)]
pub struct SimFaultConfig {
    /// Fail the next N posted WQEs with `WcStatus::RetryExceeded`.
    pub fail_next_wqes: usize,
    /// Simulated down rails `(local_nic, peer_segment_name, remote_nic)`.
    pub down_rails: BTreeSet<(NicId, String, NicId)>,
    /// If true, posted WQEs are held without completing (for testing software timeouts).
    pub stall_completions: bool,
}

struct SimEndpoint {
    connected: bool,
    reset: bool,
    inflight_wrs: Vec<RdmaWr>,
}

struct SimNodeState {
    devices: Vec<DeviceDesc>,
    /// `base_addr -> Vec<u8>`
    buffers: RwLock<BTreeMap<u64, Vec<u8>>>,
    /// `MrHandle -> RegisteredMr`
    mrs: RwLock<BTreeMap<MrHandle, RegisteredMr>>,
    endpoints: Mutex<BTreeMap<EndpointId, SimEndpoint>>,
    cq: Mutex<VecDeque<RdmaWorkCompletion>>,
    notifications: Mutex<VecDeque<Notification>>,
    faults: Mutex<SimFaultConfig>,
    next_mr_handle: AtomicU64,
}

impl SimNodeState {
    fn find_buf_mut<'a>(
        bufs: &'a mut BTreeMap<u64, Vec<u8>>,
        addr: u64,
        len: usize,
    ) -> Result<&'a mut [u8]> {
        for (&base, vec) in bufs.iter_mut() {
            let end = base + vec.len() as u64;
            if addr >= base && addr + len as u64 <= end {
                let off = (addr - base) as usize;
                return Ok(&mut vec[off..off + len]);
            }
        }
        Err(MagnumError::BufferOutOfBounds {
            addr,
            length: len as u64,
        })
    }

    fn find_buf<'a>(bufs: &'a BTreeMap<u64, Vec<u8>>, addr: u64, len: usize) -> Result<&'a [u8]> {
        for (&base, vec) in bufs.iter() {
            let end = base + vec.len() as u64;
            if addr >= base && addr + len as u64 <= end {
                let off = (addr - base) as usize;
                return Ok(&vec[off..off + len]);
            }
        }
        Err(MagnumError::BufferOutOfBounds {
            addr,
            length: len as u64,
        })
    }

    fn validate_lkey(&self, addr: u64, len: u64, nic: NicId, lkey: u32) -> bool {
        let mrs = self.mrs.read().unwrap();
        mrs.values().any(|mr| {
            addr >= mr.addr
                && addr + len <= mr.addr + mr.length
                && mr.lkeys.get(nic.0).copied() == Some(lkey)
        })
    }

    fn validate_rkey(&self, addr: u64, len: u64, nic: NicId, rkey: u32) -> bool {
        let mrs = self.mrs.read().unwrap();
        mrs.values().any(|mr| {
            addr >= mr.addr
                && addr + len <= mr.addr + mr.length
                && mr.rkeys.get(nic.0).copied() == Some(rkey)
        })
    }
}

/// In-memory simulated RDMA backend attached to a [`SimRdmaFabric`].
pub struct SimRdmaBackend {
    segment_name: String,
    fabric: Arc<SimRdmaFabric>,
    state: Arc<SimNodeState>,
}

impl SimRdmaBackend {
    pub fn segment_name(&self) -> &str {
        &self.segment_name
    }

    /// Configure fault injection on this simulated RDMA node.
    pub fn configure_faults<F: FnOnce(&mut SimFaultConfig)>(&self, f: F) {
        let mut guard = self.state.faults.lock().unwrap();
        f(&mut guard);
    }
}

impl RdmaBackend for SimRdmaBackend {
    fn devices(&self) -> Vec<DeviceDesc> {
        self.state.devices.clone()
    }

    fn allocate_buffer(&self, size: usize) -> Result<u64> {
        let addr = self.fabric.alloc_addr(size);
        self.state.buffers.write().unwrap().insert(addr, vec![0u8; size]);
        Ok(addr)
    }

    fn free_buffer(&self, addr: u64) -> Result<()> {
        self.state
            .buffers
            .write()
            .unwrap()
            .remove(&addr)
            .ok_or(MagnumError::BufferOutOfBounds { addr, length: 0 })?;
        Ok(())
    }

    fn write_buffer(&self, addr: u64, offset: usize, data: &[u8]) -> Result<()> {
        let mut bufs = self.state.buffers.write().unwrap();
        let slice = SimNodeState::find_buf_mut(&mut bufs, addr + offset as u64, data.len())?;
        slice.copy_from_slice(data);
        Ok(())
    }

    fn read_buffer(&self, addr: u64, offset: usize, len: usize) -> Result<Vec<u8>> {
        let bufs = self.state.buffers.read().unwrap();
        let slice = SimNodeState::find_buf(&bufs, addr + offset as u64, len)?;
        Ok(slice.to_vec())
    }

    fn register_memory(&self, addr: u64, length: u64, _perm: Permission) -> Result<RegisteredMr> {
        // Verify backing buffer exists
        {
            let bufs = self.state.buffers.read().unwrap();
            let _ = SimNodeState::find_buf(&bufs, addr, length as usize)?;
        }
        let num_devs = self.state.devices.len().max(1);
        let lkeys: Vec<u32> = (0..num_devs).map(|_| self.fabric.alloc_key()).collect();
        let rkeys: Vec<u32> = (0..num_devs).map(|_| self.fabric.alloc_key()).collect();
        let handle = MrHandle(self.state.next_mr_handle.fetch_add(1, Ordering::SeqCst));
        let mr = RegisteredMr {
            handle,
            addr,
            length,
            lkeys,
            rkeys,
        };
        self.state.mrs.write().unwrap().insert(handle, mr.clone());
        Ok(mr)
    }

    fn unregister_memory(&self, handle: MrHandle) -> Result<()> {
        self.state
            .mrs
            .write()
            .unwrap()
            .remove(&handle)
            .ok_or_else(|| MagnumError::InvalidArgument(format!("unknown mr handle {handle:?}")))?;
        Ok(())
    }

    fn create_endpoint_qps(
        &self,
        ep_id: EndpointId,
        _local_nic: NicId,
        num_qps: usize,
    ) -> Result<(Vec<u32>, u32)> {
        let qp_nums: Vec<u32> = (0..num_qps).map(|_| self.fabric.alloc_qp_num()).collect();
        let notify_qp = self.fabric.alloc_qp_num();
        self.state.endpoints.lock().unwrap().insert(
            ep_id,
            SimEndpoint {
                connected: false,
                reset: false,
                inflight_wrs: Vec::new(),
            },
        );
        Ok((qp_nums, notify_qp))
    }

    fn connect_endpoint_qps(
        &self,
        ep_id: EndpointId,
        _peer_segment: &str,
        _peer_nic: &str,
        _peer_qp_nums: &[u32],
        _peer_notify_qp: u32,
    ) -> Result<()> {
        let mut eps = self.state.endpoints.lock().unwrap();
        let ep = eps
            .get_mut(&ep_id)
            .ok_or(MagnumError::EndpointNotFound(ep_id))?;
        if ep.reset {
            return Err(MagnumError::InvalidTransition(
                "cannot connect a reset endpoint".into(),
            ));
        }
        ep.connected = true;
        Ok(())
    }

    fn reset_endpoint_qps(&self, ep_id: EndpointId) -> Result<()> {
        let flushed = {
            let mut eps = self.state.endpoints.lock().unwrap();
            let Some(ep) = eps.get_mut(&ep_id) else {
                return Ok(());
            };
            ep.reset = true;
            ep.connected = false;
            std::mem::take(&mut ep.inflight_wrs)
        };
        if !flushed.is_empty() {
            let mut cq = self.state.cq.lock().unwrap();
            for wr in flushed {
                cq.push_back(RdmaWorkCompletion {
                    slice_id: wr.slice_id,
                    status: WcStatus::FlushErr,
                });
            }
        }
        Ok(())
    }

    fn destroy_endpoint_qps(&self, ep_id: EndpointId) -> Result<()> {
        self.state.endpoints.lock().unwrap().remove(&ep_id);
        Ok(())
    }

    fn post_rdma(&self, wr: RdmaWr) -> Result<()> {
        // Check endpoint state
        {
            let mut eps = self.state.endpoints.lock().unwrap();
            let ep = eps
                .get_mut(&wr.ep_id)
                .ok_or(MagnumError::EndpointNotFound(wr.ep_id))?;
            if ep.reset || !ep.connected {
                self.state.cq.lock().unwrap().push_back(RdmaWorkCompletion {
                    slice_id: wr.slice_id,
                    status: WcStatus::FlushErr,
                });
                return Ok(());
            }
            let faults = self.state.faults.lock().unwrap();
            if faults.stall_completions {
                ep.inflight_wrs.push(wr);
                return Ok(());
            }
        }

        // Check fault injection
        {
            let mut faults = self.state.faults.lock().unwrap();
            if faults.fail_next_wqes > 0 {
                faults.fail_next_wqes -= 1;
                self.state.cq.lock().unwrap().push_back(RdmaWorkCompletion {
                    slice_id: wr.slice_id,
                    status: WcStatus::RetryExceeded,
                });
                return Ok(());
            }
            if faults.down_rails.contains(&(
                wr.local_nic,
                wr.peer_segment_name.clone(),
                wr.remote_nic,
            )) {
                self.state.cq.lock().unwrap().push_back(RdmaWorkCompletion {
                    slice_id: wr.slice_id,
                    status: WcStatus::RetryExceeded,
                });
                return Ok(());
            }
        }

        // Validate keys & execute real memory transfer
        if !self
            .state
            .validate_lkey(wr.source_addr, wr.length, wr.local_nic, wr.lkey)
        {
            self.state.cq.lock().unwrap().push_back(RdmaWorkCompletion {
                slice_id: wr.slice_id,
                status: WcStatus::TransportErr("invalid lkey".into()),
            });
            return Ok(());
        }

        let peer = self.fabric.get_node(&wr.peer_segment_name)?;
        if !peer.validate_rkey(wr.target_addr, wr.length, wr.remote_nic, wr.rkey) {
            self.state.cq.lock().unwrap().push_back(RdmaWorkCompletion {
                slice_id: wr.slice_id,
                status: WcStatus::TransportErr("invalid rkey".into()),
            });
            return Ok(());
        }

        let len = wr.length as usize;
        match wr.opcode {
            OpCode::Write => {
                let data = {
                    let local_bufs = self.state.buffers.read().unwrap();
                    SimNodeState::find_buf(&local_bufs, wr.source_addr, len)?.to_vec()
                };
                let mut peer_bufs = peer.buffers.write().unwrap();
                let dst = SimNodeState::find_buf_mut(&mut peer_bufs, wr.target_addr, len)?;
                dst.copy_from_slice(&data);
            }
            OpCode::Read => {
                let data = {
                    let peer_bufs = peer.buffers.read().unwrap();
                    SimNodeState::find_buf(&peer_bufs, wr.target_addr, len)?.to_vec()
                };
                let mut local_bufs = self.state.buffers.write().unwrap();
                let dst = SimNodeState::find_buf_mut(&mut local_bufs, wr.source_addr, len)?;
                dst.copy_from_slice(&data);
            }
        }

        self.state.cq.lock().unwrap().push_back(RdmaWorkCompletion {
            slice_id: wr.slice_id,
            status: WcStatus::Success,
        });
        Ok(())
    }

    fn poll_cq(&self, max_entries: usize) -> Result<Vec<RdmaWorkCompletion>> {
        let mut cq = self.state.cq.lock().unwrap();
        let count = max_entries.min(cq.len());
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            if let Some(wc) = cq.pop_front() {
                out.push(wc);
            }
        }
        Ok(out)
    }

    fn send_notification(&self, peer_segment: &str, notif: Notification) -> Result<()> {
        let peer = self.fabric.get_node(peer_segment)?;
        peer.notifications.lock().unwrap().push_back(notif);
        Ok(())
    }

    fn poll_notifications(&self) -> Result<Vec<Notification>> {
        let mut q = self.state.notifications.lock().unwrap();
        Ok(q.drain(..).collect())
    }
}
