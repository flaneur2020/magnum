use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use crate::backend::{
    BackendCapabilities, GdrRegistrationKind, MemoryRegSpec, RdmaBackend, RdmaWorkCompletion,
    RdmaWr, RegisteredMr, WcStatus,
};
use crate::error::{MagnumError, Result};
use crate::memory::{MemorySpace, SimMemorySpace};
use crate::segment::DeviceDesc;
use crate::topology::{MemType, Topology};
use crate::types::{EndpointId, MrHandle, NicId, OpCode, Permission};

/// Observability counters for GPUDirect RDMA vs host RDMA activity on [`SimRdmaBackend`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SimGdrStats {
    pub dmabuf_registrations: u64,
    pub peermem_registrations: u64,
    pub host_registrations: u64,
    pub gdr_rdma_bytes: u64,
    pub host_rdma_bytes: u64,
}

/// Shared simulated RDMA fabric connecting multiple in-process [`SimRdmaBackend`] nodes.
pub struct SimRdmaFabric {
    nodes: RwLock<BTreeMap<String, Arc<SimNodeState>>>,
    next_mr_key: AtomicU32,
    next_qp_num: AtomicU32,
    next_addr_page: Arc<AtomicU64>,
}

impl Default for SimRdmaFabric {
    fn default() -> Self {
        Self {
            nodes: RwLock::new(BTreeMap::new()),
            next_mr_key: AtomicU32::new(0x1000),
            next_qp_num: AtomicU32::new(100),
            next_addr_page: Arc::new(AtomicU64::new(1)),
        }
    }
}

impl SimRdmaFabric {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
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

        let memory = SimMemorySpace::with_page_allocator(Arc::clone(&self.next_addr_page));
        let state = Arc::new(SimNodeState {
            devices,
            memory,
            mrs: RwLock::new(BTreeMap::new()),
            endpoints: Mutex::new(BTreeMap::new()),
            shard_cqs: RwLock::new(BTreeMap::new()),
            faults: Mutex::new(SimFaultConfig::default()),
            next_mr_handle: AtomicU64::new(1),
            next_poll_shard: AtomicUsize::new(0),
            sharded_cq: AtomicBool::new(true),
            gdr_supported: AtomicBool::new(true),
            dmabuf_supported: AtomicBool::new(true),
            dmabuf_registrations: AtomicU64::new(0),
            peermem_registrations: AtomicU64::new(0),
            host_registrations: AtomicU64::new(0),
            gdr_rdma_bytes: AtomicU64::new(0),
            host_rdma_bytes: AtomicU64::new(0),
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

    fn alloc_nonzero_u32(counter: &AtomicU32) -> u32 {
        let mut cur = counter.load(Ordering::SeqCst);
        loop {
            let val = if cur == 0 { 1 } else { cur };
            let next = val.wrapping_add(1);
            let next = if next == 0 { 1 } else { next };
            match counter.compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => return val,
                Err(actual) => cur = actual,
            }
        }
    }

    fn alloc_key(&self) -> u32 {
        Self::alloc_nonzero_u32(&self.next_mr_key)
    }

    fn alloc_qp_num(&self) -> u32 {
        Self::alloc_nonzero_u32(&self.next_qp_num)
    }

    fn get_node(&self, segment_name: &str) -> Result<Arc<SimNodeState>> {
        self.nodes
            .read()
            .unwrap()
            .get(segment_name)
            .cloned()
            .ok_or_else(|| MagnumError::NotFound(format!("segment {segment_name}")))
    }
}

#[derive(Default)]
pub struct SimFaultConfig {
    /// Fail the next N posted WQEs with `WcStatus::RetryExceeded`.
    pub fail_next_wqes: usize,
    /// Fail the next N `register_memory` calls with a transport error.
    pub fail_next_reg_mr: usize,
    /// Fail the next N `unregister_memory` calls with a transport error.
    pub fail_next_dereg_mr: usize,
    /// Fail the next N `post_rdma` calls immediately with a transport error.
    pub fail_next_post_rdma: usize,
    /// Simulated down rails `(local_nic, peer_segment_name, remote_nic)`.
    pub down_rails: BTreeSet<(NicId, String, NicId)>,
    /// If true, posted WQEs are held without completing (for testing software timeouts).
    pub stall_completions: bool,
    /// If true (DST mode), posted WQEs are queued in `pending_wrs` so a discrete-event
    /// simulator can reorder, delay, or fail them deterministically.
    pub defer_completions: bool,
}

struct SimEndpoint {
    local_nic: NicId,
    num_qps: usize,
    peer_segment: Option<String>,
    remote_nic: Option<NicId>,
    connected: bool,
    reset: bool,
    inflight_wrs: Vec<RdmaWr>,
}

struct SimNodeState {
    devices: Vec<DeviceDesc>,
    memory: Arc<SimMemorySpace>,
    mrs: RwLock<BTreeMap<MrHandle, (RegisteredMr, Permission)>>,
    endpoints: Mutex<BTreeMap<EndpointId, SimEndpoint>>,
    shard_cqs: RwLock<BTreeMap<usize, Arc<Mutex<VecDeque<RdmaWorkCompletion>>>>>,
    faults: Mutex<SimFaultConfig>,
    next_mr_handle: AtomicU64,
    next_poll_shard: AtomicUsize,
    sharded_cq: AtomicBool,
    gdr_supported: AtomicBool,
    dmabuf_supported: AtomicBool,
    dmabuf_registrations: AtomicU64,
    peermem_registrations: AtomicU64,
    host_registrations: AtomicU64,
    gdr_rdma_bytes: AtomicU64,
    host_rdma_bytes: AtomicU64,
}

impl SimNodeState {
    fn cq_for_shard(&self, shard_id: usize) -> Arc<Mutex<VecDeque<RdmaWorkCompletion>>> {
        if let Some(q) = self.shard_cqs.read().unwrap().get(&shard_id) {
            return Arc::clone(q);
        }
        let mut map = self.shard_cqs.write().unwrap();
        Arc::clone(
            map.entry(shard_id)
                .or_insert_with(|| Arc::new(Mutex::new(VecDeque::new()))),
        )
    }

    fn push_cq(&self, shard_id: usize, wc: RdmaWorkCompletion) {
        let q = self.cq_for_shard(shard_id);
        q.lock().unwrap().push_back(wc);
    }
    fn validate_lkey(&self, addr: u64, len: u64, nic: NicId, lkey: u32) -> bool {
        let Some(req_end) = addr.checked_add(len) else {
            return false;
        };
        let mrs = self.mrs.read().unwrap();
        mrs.values().any(|(mr, _)| {
            let Some(mr_end) = mr.addr.checked_add(mr.length) else {
                return false;
            };
            addr >= mr.addr
                && req_end <= mr_end
                && mr.lkeys.get(nic.0).copied() == Some(lkey)
        })
    }

    fn validate_rkey(&self, addr: u64, len: u64, nic: NicId, rkey: u32, opcode: OpCode) -> bool {
        let Some(req_end) = addr.checked_add(len) else {
            return false;
        };
        let mrs = self.mrs.read().unwrap();
        mrs.values().any(|(mr, perm)| {
            let Some(mr_end) = mr.addr.checked_add(mr.length) else {
                return false;
            };
            let perm_ok = match opcode {
                OpCode::Write => *perm == Permission::GlobalReadWrite,
                OpCode::Read => {
                    *perm == Permission::GlobalReadOnly || *perm == Permission::GlobalReadWrite
                }
            };
            perm_ok
                && addr >= mr.addr
                && req_end <= mr_end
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

    /// Access the node's backing [`SimMemorySpace`] to pass to [`crate::TransferEngine`].
    pub fn memory_space(&self) -> Arc<SimMemorySpace> {
        Arc::clone(&self.state.memory)
    }

    /// Configure fault injection on this simulated RDMA node.
    pub fn configure_faults<F: FnOnce(&mut SimFaultConfig)>(&self, f: F) {
        let mut guard = self.state.faults.lock().unwrap();
        f(&mut guard);
    }

    /// Configure simulated GPUDirect RDMA & Linux DMA-BUF capabilities on this node.
    pub fn set_gdr_capabilities(&self, gdr_supported: bool, dmabuf_supported: bool) {
        self.state
            .gdr_supported
            .store(gdr_supported, Ordering::SeqCst);
        self.state
            .dmabuf_supported
            .store(dmabuf_supported, Ordering::SeqCst);
    }

    /// Enable or disable native per-shard CQs (`false` exercises `ShardedCqAdapter`).
    pub fn set_sharded_cq(&self, enabled: bool) {
        self.state.sharded_cq.store(enabled, Ordering::SeqCst);
    }

    /// Snapshot `(addr, length)` of every currently registered HCA MR (for DMA UAF oracles).
    pub fn live_mr_entries(&self) -> Vec<(u64, u64)> {
        self.state
            .mrs
            .read()
            .unwrap()
            .values()
            .map(|(mr, _)| (mr.addr, mr.length))
            .collect()
    }

    /// Number of currently registered HCA memory regions.
    pub fn live_mr_count(&self) -> usize {
        self.state.mrs.read().unwrap().len()
    }

    /// Number of currently live QP endpoint entries in this backend (initiator + passive).
    pub fn live_endpoint_count(&self) -> usize {
        self.state.endpoints.lock().unwrap().len()
    }

    /// Number of currently live initiator QP endpoints (excluding passive responder QPs).
    pub fn live_initiator_endpoint_count(&self) -> usize {
        self.state
            .endpoints
            .lock()
            .unwrap()
            .keys()
            .filter(|id| id.0 < crate::engine::PASSIVE_EP_BASE)
            .count()
    }

    /// Inject a spurious/duplicate/stale work completion directly into `shard_id`'s CQ
    /// (for adversarial DST testing of stale CQ rejection).
    pub fn inject_spurious_wc(&self, shard_id: usize, wc: RdmaWorkCompletion) {
        self.state.push_cq(shard_id, wc);
    }

    /// Snapshot GDR vs host registration and byte counters for verification.
    pub fn gdr_stats(&self) -> SimGdrStats {
        SimGdrStats {
            dmabuf_registrations: self.state.dmabuf_registrations.load(Ordering::SeqCst),
            peermem_registrations: self.state.peermem_registrations.load(Ordering::SeqCst),
            host_registrations: self.state.host_registrations.load(Ordering::SeqCst),
            gdr_rdma_bytes: self.state.gdr_rdma_bytes.load(Ordering::SeqCst),
            host_rdma_bytes: self.state.host_rdma_bytes.load(Ordering::SeqCst),
        }
    }

    /// Number of deferred in-flight WQEs waiting to be delivered (DST mode).
    pub fn pending_wr_count(&self) -> usize {
        let eps = self.state.endpoints.lock().unwrap();
        eps.values().map(|e| e.inflight_wrs.len()).sum()
    }

    /// Number of deferred in-flight WQEs currently queued on a specific `ep_id`.
    pub fn pending_wr_count_for_ep(&self, ep_id: EndpointId) -> usize {
        self.state
            .endpoints
            .lock()
            .unwrap()
            .get(&ep_id)
            .map(|e| e.inflight_wrs.len())
            .unwrap_or(0)
    }

    /// Deliver the oldest deferred WQE on a specific `ep_id` (used by QP-lifecycle MBT replay).
    pub fn deliver_deferred_wr_for_ep(&self, ep_id: EndpointId) -> Result<bool> {
        let wr_opt = {
            let mut eps = self.state.endpoints.lock().unwrap();
            let Some(ep) = eps.get_mut(&ep_id) else {
                return Ok(false);
            };
            if ep.inflight_wrs.is_empty() {
                return Ok(false);
            }
            Some((ep.reset || !ep.connected, ep.inflight_wrs.remove(0)))
        };
        let Some((is_reset, wr)) = wr_opt else {
            return Ok(false);
        };
        if is_reset {
            self.state.push_cq(
                wr.shard_id,
                RdmaWorkCompletion {
                    slice_id: wr.slice_id,
                    status: WcStatus::FlushErr,
                },
            );
            return Ok(true);
        }
        let _ = self.execute_wr_now(wr)?;
        Ok(true)
    }

    /// Deliver one deferred WQE at flat index `flat_idx` (DST mode), optionally
    /// injecting a completion error (`Some(WcStatus)`). Returns `true` if a WQE was delivered.
    pub fn deliver_deferred_wr(
        &self,
        flat_idx: usize,
        inject_err: Option<WcStatus>,
    ) -> Result<bool> {
        Ok(self.deliver_deferred_wr_info(flat_idx, inject_err)?.is_some())
    }

    /// Deliver one deferred WQE and return `(shard_id, slice_id, succeeded)` if delivered.
    pub fn deliver_deferred_wr_info(
        &self,
        flat_idx: usize,
        inject_err: Option<WcStatus>,
    ) -> Result<Option<(usize, crate::types::SliceId, bool)>> {
        if matches!(inject_err, Some(WcStatus::Success)) {
            return Err(MagnumError::InvalidArgument(
                "inject_err must be an error status, not WcStatus::Success".into(),
            ));
        }

        let wr_opt = {
            let mut eps = self.state.endpoints.lock().unwrap();
            let mut remaining = flat_idx;
            let mut found = None;
            for ep in eps.values_mut() {
                if remaining < ep.inflight_wrs.len() {
                    found = Some((ep.reset || !ep.connected, ep.inflight_wrs.remove(remaining)));
                    break;
                }
                remaining -= ep.inflight_wrs.len();
            }
            found
        };

        let Some((is_reset, wr)) = wr_opt else {
            return Ok(None);
        };
        let (shard_id, slice_id) = (wr.shard_id, wr.slice_id);

        if is_reset {
            self.state.push_cq(
                shard_id,
                RdmaWorkCompletion {
                    slice_id,
                    status: WcStatus::FlushErr,
                },
            );
            return Ok(Some((shard_id, slice_id, false)));
        }

        if let Some(err_status) = inject_err {
            self.state.push_cq(
                shard_id,
                RdmaWorkCompletion {
                    slice_id,
                    status: err_status,
                },
            );
            return Ok(Some((shard_id, slice_id, false)));
        }

        let succeeded = self.execute_wr_now(wr)?;
        Ok(Some((shard_id, slice_id, succeeded)))
    }

    fn execute_wr_now(&self, wr: RdmaWr) -> Result<bool> {
        {
            let mut faults = self.state.faults.lock().unwrap();
            if faults.fail_next_wqes > 0 {
                faults.fail_next_wqes -= 1;
                self.state.push_cq(
                    wr.shard_id,
                    RdmaWorkCompletion {
                        slice_id: wr.slice_id,
                        status: WcStatus::RetryExceeded,
                    },
                );
                return Ok(false);
            }
            if faults.down_rails.contains(&(
                wr.local_nic,
                wr.peer_segment_name.clone(),
                wr.remote_nic,
            )) {
                self.state.push_cq(
                    wr.shard_id,
                    RdmaWorkCompletion {
                        slice_id: wr.slice_id,
                        status: WcStatus::RetryExceeded,
                    },
                );
                return Ok(false);
            }
        }

        if !self
            .state
            .validate_lkey(wr.source_addr, wr.length, wr.local_nic, wr.lkey)
        {
            self.state.push_cq(
                wr.shard_id,
                RdmaWorkCompletion {
                    slice_id: wr.slice_id,
                    status: WcStatus::TransportErr("invalid lkey".into()),
                },
            );
            return Ok(false);
        }

        let peer = match self.fabric.get_node(&wr.peer_segment_name) {
            Ok(p) => p,
            Err(err) => {
                self.state.push_cq(
                    wr.shard_id,
                    RdmaWorkCompletion {
                        slice_id: wr.slice_id,
                        status: WcStatus::TransportErr(err.to_string()),
                    },
                );
                return Ok(false);
            }
        };
        if !peer.validate_rkey(wr.target_addr, wr.length, wr.remote_nic, wr.rkey, wr.opcode) {
            self.state.push_cq(
                wr.shard_id,
                RdmaWorkCompletion {
                    slice_id: wr.slice_id,
                    status: WcStatus::TransportErr("invalid rkey or permission".into()),
                },
            );
            return Ok(false);
        }

        let Ok(len) = usize::try_from(wr.length) else {
            self.state.push_cq(
                wr.shard_id,
                RdmaWorkCompletion {
                    slice_id: wr.slice_id,
                    status: WcStatus::TransportErr(format!(
                        "wr.length {} exceeds usize::MAX",
                        wr.length
                    )),
                },
            );
            return Ok(false);
        };
        let local_is_dev = self
            .state
            .memory
            .mem_type_of(wr.source_addr, wr.length)
            .map(MemType::is_device)
            .unwrap_or(false);
        let peer_is_dev = peer
            .memory
            .mem_type_of(wr.target_addr, wr.length)
            .map(MemType::is_device)
            .unwrap_or(false);

        let xfer_res = match wr.opcode {
            OpCode::Write => self
                .state
                .memory
                .copy_out(wr.source_addr, len)
                .and_then(|data| peer.memory.copy_in(wr.target_addr, &data)),
            OpCode::Read => peer
                .memory
                .copy_out(wr.target_addr, len)
                .and_then(|data| self.state.memory.copy_in(wr.source_addr, &data)),
        };
        if let Err(err) = xfer_res {
            self.state.push_cq(
                wr.shard_id,
                RdmaWorkCompletion {
                    slice_id: wr.slice_id,
                    status: WcStatus::TransportErr(err.to_string()),
                },
            );
            return Ok(false);
        }

        if local_is_dev || peer_is_dev {
            self.state
                .gdr_rdma_bytes
                .fetch_add(wr.length, Ordering::SeqCst);
        } else {
            self.state
                .host_rdma_bytes
                .fetch_add(wr.length, Ordering::SeqCst);
        }

        self.state.push_cq(
            wr.shard_id,
            RdmaWorkCompletion {
                slice_id: wr.slice_id,
                status: WcStatus::Success,
            },
        );
        Ok(true)
    }
}

impl RdmaBackend for SimRdmaBackend {
    fn devices(&self) -> Vec<DeviceDesc> {
        self.state.devices.clone()
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            sharded_cq: self.state.sharded_cq.load(Ordering::SeqCst),
            gdr: self.state.gdr_supported.load(Ordering::SeqCst),
            dmabuf: self.state.dmabuf_supported.load(Ordering::SeqCst),
        }
    }

    fn register_memory(&self, spec: &MemoryRegSpec) -> Result<RegisteredMr> {
        {
            let mut faults = self.state.faults.lock().unwrap();
            if faults.fail_next_reg_mr > 0 {
                faults.fail_next_reg_mr -= 1;
                return Err(MagnumError::Transport(
                    "injected HCA register_memory failure".into(),
                ));
            }
        }
        if spec.length == 0 {
            return Err(MagnumError::InvalidArgument(
                "cannot register zero-length memory region".into(),
            ));
        }
        if spec.addr.checked_add(spec.length).is_none() {
            return Err(MagnumError::InvalidArgument(format!(
                "MR address + length overflow: addr={:#x}, length={}",
                spec.addr, spec.length
            )));
        }
        if !self.state.memory.contains(spec.addr, spec.length) {
            return Err(MagnumError::NotFound(format!(
                "buffer out of bounds: addr={:#x}, length={}",
                spec.addr, spec.length
            )));
        }

        let caps = self.capabilities();
        let gdr_kind = if spec.mem_type.is_device() {
            if !caps.gdr {
                return Err(MagnumError::Transport(
                    "GPUDirect RDMA not supported on this simulated HCA".into(),
                ));
            }
            if caps.dmabuf {
                if let Some(info) = spec.dmabuf {
                    if info.fd < 0
                        || info.size < spec.length
                        || info.offset.checked_add(spec.length).is_none()
                    {
                        return Err(MagnumError::InvalidArgument(format!(
                            "invalid dmabuf descriptor: fd={}, offset={}, size={}, req_len={}",
                            info.fd, info.offset, info.size, spec.length
                        )));
                    }
                    self.state
                        .dmabuf_registrations
                        .fetch_add(1, Ordering::SeqCst);
                    GdrRegistrationKind::DmaBuf
                } else {
                    self.state
                        .peermem_registrations
                        .fetch_add(1, Ordering::SeqCst);
                    GdrRegistrationKind::PeerMem
                }
            } else {
                self.state
                    .peermem_registrations
                    .fetch_add(1, Ordering::SeqCst);
                GdrRegistrationKind::PeerMem
            }
        } else {
            self.state
                .host_registrations
                .fetch_add(1, Ordering::SeqCst);
            GdrRegistrationKind::Host
        };

        let num_devs = self.state.devices.len().max(1);
        let lkeys: Vec<u32> = (0..num_devs).map(|_| self.fabric.alloc_key()).collect();
        let rkeys: Vec<u32> = (0..num_devs).map(|_| self.fabric.alloc_key()).collect();
        let handle = MrHandle(self.state.next_mr_handle.fetch_add(1, Ordering::SeqCst));
        let mr = RegisteredMr {
            handle,
            addr: spec.addr,
            length: spec.length,
            lkeys,
            rkeys,
            mem_type: spec.mem_type,
            gdr_kind,
        };
        self.state
            .mrs
            .write()
            .unwrap()
            .insert(handle, (mr.clone(), spec.perm));
        Ok(mr)
    }

    fn unregister_memory(&self, handle: MrHandle) -> Result<()> {
        {
            let mut faults = self.state.faults.lock().unwrap();
            if faults.fail_next_dereg_mr > 0 {
                faults.fail_next_dereg_mr -= 1;
                return Err(MagnumError::Transport(
                    "injected HCA unregister_memory failure".into(),
                ));
            }
        }
        self.state
            .mrs
            .write()
            .unwrap()
            .remove(&handle)
            .ok_or_else(|| MagnumError::NotFound(format!("mr handle {handle:?}")))?;
        Ok(())
    }

    fn create_endpoint_qps(
        &self,
        ep_id: EndpointId,
        local_nic: NicId,
        num_qps: usize,
    ) -> Result<(Vec<u32>, u32)> {
        if num_qps == 0 {
            return Err(MagnumError::InvalidArgument(
                "create_endpoint_qps requires num_qps > 0".into(),
            ));
        }
        if local_nic.0 >= self.state.devices.len() {
            return Err(MagnumError::NotFound(format!(
                "local nic {local_nic:?} out of range (devices={})",
                self.state.devices.len()
            )));
        }
        let mut eps = self.state.endpoints.lock().unwrap();
        if eps.contains_key(&ep_id) {
            return Err(MagnumError::InvalidState(format!(
                "endpoint {ep_id:?} already exists in backend"
            )));
        }
        let qp_nums: Vec<u32> = (0..num_qps).map(|_| self.fabric.alloc_qp_num()).collect();
        let notify_qp = self.fabric.alloc_qp_num();
        eps.insert(
            ep_id,
            SimEndpoint {
                local_nic,
                num_qps,
                peer_segment: None,
                remote_nic: None,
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
        peer_segment: &str,
        peer_nic: &str,
        peer_qp_nums: &[u32],
        _peer_notify_qp: u32,
    ) -> Result<()> {
        let peer = self.fabric.get_node(peer_segment)?;
        let remote_nic_idx = peer
            .devices
            .iter()
            .position(|d| d.name == peer_nic)
            .ok_or_else(|| {
                MagnumError::NotFound(format!(
                    "peer nic '{peer_nic}' not found on segment '{peer_segment}'"
                ))
            })?;
        let mut eps = self.state.endpoints.lock().unwrap();
        let ep = eps
            .get_mut(&ep_id)
            .ok_or_else(|| MagnumError::NotFound(format!("endpoint {ep_id:?}")))?;
        if ep.reset {
            return Err(MagnumError::InvalidState(
                "cannot connect a reset endpoint".into(),
            ));
        }
        if ep.connected {
            return Err(MagnumError::InvalidState(format!(
                "endpoint {ep_id:?} is already connected"
            )));
        }
        if peer_qp_nums.len() != ep.num_qps {
            return Err(MagnumError::InvalidArgument(format!(
                "peer_qp_nums len {} != endpoint num_qps {}",
                peer_qp_nums.len(),
                ep.num_qps
            )));
        }
        ep.peer_segment = Some(peer_segment.to_string());
        ep.remote_nic = Some(NicId(remote_nic_idx));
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
            for wr in flushed {
                self.state.push_cq(
                    wr.shard_id,
                    RdmaWorkCompletion {
                        slice_id: wr.slice_id,
                        status: WcStatus::FlushErr,
                    },
                );
            }
        }
        Ok(())
    }

    fn destroy_endpoint_qps(&self, ep_id: EndpointId) -> Result<()> {
        let flushed = self
            .state
            .endpoints
            .lock()
            .unwrap()
            .remove(&ep_id)
            .map(|ep| ep.inflight_wrs)
            .unwrap_or_default();
        for wr in flushed {
            self.state.push_cq(
                wr.shard_id,
                RdmaWorkCompletion {
                    slice_id: wr.slice_id,
                    status: WcStatus::FlushErr,
                },
            );
        }
        Ok(())
    }

    fn post_rdma(&self, wr: RdmaWr) -> Result<()> {
        {
            let mut faults = self.state.faults.lock().unwrap();
            if faults.fail_next_post_rdma > 0 {
                faults.fail_next_post_rdma -= 1;
                return Err(MagnumError::Transport(
                    "injected HCA post_rdma failure".into(),
                ));
            }
        }
        {
            let mut eps = self.state.endpoints.lock().unwrap();
            let ep = eps
                .get_mut(&wr.ep_id)
                .ok_or_else(|| MagnumError::NotFound(format!("endpoint {:?}", wr.ep_id)))?;
            if ep.reset {
                self.state.push_cq(
                    wr.shard_id,
                    RdmaWorkCompletion {
                        slice_id: wr.slice_id,
                        status: WcStatus::FlushErr,
                    },
                );
                return Ok(());
            }
            if !ep.connected {
                return Err(MagnumError::InvalidState(format!(
                    "cannot post_rdma on unconnected endpoint {:?}",
                    wr.ep_id
                )));
            }
            if wr.qp_index >= ep.num_qps {
                return Err(MagnumError::InvalidArgument(format!(
                    "qp_index {} out of range (num_qps={})",
                    wr.qp_index, ep.num_qps
                )));
            }
            if wr.local_nic != ep.local_nic
                || ep.peer_segment.as_deref() != Some(wr.peer_segment_name.as_str())
                || ep.remote_nic != Some(wr.remote_nic)
            {
                return Err(MagnumError::InvalidArgument(format!(
                    "WR routing mismatch on connected endpoint {:?}",
                    wr.ep_id
                )));
            }
            let faults = self.state.faults.lock().unwrap();
            if faults.stall_completions || faults.defer_completions {
                ep.inflight_wrs.push(wr);
                return Ok(());
            }
        }

        let _ = self.execute_wr_now(wr)?;
        Ok(())
    }

    fn poll_cq(
        &self,
        shard_id: Option<usize>,
        max_entries: usize,
    ) -> Result<Vec<RdmaWorkCompletion>> {
        if let Some(sid) = shard_id {
            let Some(q) = self.state.shard_cqs.read().unwrap().get(&sid).cloned() else {
                return Ok(Vec::new());
            };
            let mut guard = q.lock().unwrap();
            let count = max_entries.min(guard.len());
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                if let Some(wc) = guard.pop_front() {
                    out.push(wc);
                }
            }
            return Ok(out);
        }

        let queues: Vec<Arc<Mutex<VecDeque<RdmaWorkCompletion>>>> = self
            .state
            .shard_cqs
            .read()
            .unwrap()
            .values()
            .cloned()
            .collect();
        if queues.is_empty() || max_entries == 0 {
            return Ok(Vec::new());
        }
        // Round-robin starting cursor prevents lower-numbered shards from starving higher ones.
        let start = self.state.next_poll_shard.fetch_add(1, Ordering::Relaxed) % queues.len();
        let mut out = Vec::new();
        for i in 0..queues.len() {
            if out.len() >= max_entries {
                break;
            }
            let mut guard = queues[(start + i) % queues.len()].lock().unwrap();
            while out.len() < max_entries {
                match guard.pop_front() {
                    Some(wc) => out.push(wc),
                    None => break,
                }
            }
        }
        Ok(out)
    }
}
