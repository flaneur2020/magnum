use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use crate::backend::{RdmaBackend, RdmaWorkCompletion, RdmaWr, RegisteredMr, WcStatus};
use crate::error::{MagnumError, Result};
use crate::memory::{MemorySpace, SimMemorySpace};
use crate::segment::DeviceDesc;
use crate::topology::Topology;
use crate::types::{EndpointId, MrHandle, NicId, Notification, OpCode, Permission};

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
            .ok_or_else(|| MagnumError::NotFound(format!("segment {segment_name}")))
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
    /// If true (DST mode), posted WQEs are queued in `pending_wrs` so a discrete-event
    /// simulator can reorder, delay, or fail them deterministically.
    pub defer_completions: bool,
}

struct SimEndpoint {
    connected: bool,
    reset: bool,
    inflight_wrs: Vec<RdmaWr>,
}

struct SimNodeState {
    devices: Vec<DeviceDesc>,
    memory: Arc<SimMemorySpace>,
    mrs: RwLock<BTreeMap<MrHandle, RegisteredMr>>,
    endpoints: Mutex<BTreeMap<EndpointId, SimEndpoint>>,
    shard_cqs: RwLock<BTreeMap<usize, Arc<Mutex<VecDeque<RdmaWorkCompletion>>>>>,
    notifications: Mutex<VecDeque<Notification>>,
    faults: Mutex<SimFaultConfig>,
    next_mr_handle: AtomicU64,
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

    /// Access the node's backing [`SimMemorySpace`] to pass to [`crate::TransferEngine`].
    pub fn memory_space(&self) -> Arc<SimMemorySpace> {
        Arc::clone(&self.state.memory)
    }

    /// Configure fault injection on this simulated RDMA node.
    pub fn configure_faults<F: FnOnce(&mut SimFaultConfig)>(&self, f: F) {
        let mut guard = self.state.faults.lock().unwrap();
        f(&mut guard);
    }

    /// Number of deferred in-flight WQEs waiting to be delivered (DST mode).
    pub fn pending_wr_count(&self) -> usize {
        let eps = self.state.endpoints.lock().unwrap();
        eps.values().map(|e| e.inflight_wrs.len()).sum()
    }

    /// Deliver one deferred WQE at flat index `flat_idx` (DST mode), optionally
    /// injecting a completion error (`Some(WcStatus)`). Returns `true` if a WQE was delivered.
    pub fn deliver_deferred_wr(
        &self,
        flat_idx: usize,
        inject_err: Option<WcStatus>,
    ) -> Result<bool> {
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

        if let Some(err_status) = inject_err {
            self.state.push_cq(
                wr.shard_id,
                RdmaWorkCompletion {
                    slice_id: wr.slice_id,
                    status: err_status,
                },
            );
            return Ok(true);
        }

        self.execute_wr_now(wr)?;
        Ok(true)
    }

    fn execute_wr_now(&self, wr: RdmaWr) -> Result<()> {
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
                return Ok(());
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
                return Ok(());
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
            return Ok(());
        }

        let peer = self.fabric.get_node(&wr.peer_segment_name)?;
        if !peer.validate_rkey(wr.target_addr, wr.length, wr.remote_nic, wr.rkey) {
            self.state.push_cq(
                wr.shard_id,
                RdmaWorkCompletion {
                    slice_id: wr.slice_id,
                    status: WcStatus::TransportErr("invalid rkey".into()),
                },
            );
            return Ok(());
        }

        let len = wr.length as usize;
        match wr.opcode {
            OpCode::Write => {
                let data = self.state.memory.copy_out(wr.source_addr, len)?;
                peer.memory.copy_in(wr.target_addr, &data)?;
            }
            OpCode::Read => {
                let data = peer.memory.copy_out(wr.target_addr, len)?;
                self.state.memory.copy_in(wr.source_addr, &data)?;
            }
        }

        self.state.push_cq(
            wr.shard_id,
            RdmaWorkCompletion {
                slice_id: wr.slice_id,
                status: WcStatus::Success,
            },
        );
        Ok(())
    }
}

impl RdmaBackend for SimRdmaBackend {
    fn devices(&self) -> Vec<DeviceDesc> {
        self.state.devices.clone()
    }

    fn register_memory(&self, addr: u64, length: u64, _perm: Permission) -> Result<RegisteredMr> {
        if !self.state.memory.contains(addr, length) {
            return Err(MagnumError::NotFound(format!(
                "buffer out of bounds: addr={addr:#x}, length={length}"
            )));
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
            .ok_or_else(|| MagnumError::NotFound(format!("mr handle {handle:?}")))?;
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
            .ok_or_else(|| MagnumError::NotFound(format!("endpoint {ep_id:?}")))?;
        if ep.reset {
            return Err(MagnumError::InvalidState(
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
        self.state.endpoints.lock().unwrap().remove(&ep_id);
        Ok(())
    }

    fn post_rdma(&self, wr: RdmaWr) -> Result<()> {
        {
            let mut eps = self.state.endpoints.lock().unwrap();
            let ep = eps
                .get_mut(&wr.ep_id)
                .ok_or_else(|| MagnumError::NotFound(format!("endpoint {:?}", wr.ep_id)))?;
            if ep.reset || !ep.connected {
                self.state.push_cq(
                    wr.shard_id,
                    RdmaWorkCompletion {
                        slice_id: wr.slice_id,
                        status: WcStatus::FlushErr,
                    },
                );
                return Ok(());
            }
            let faults = self.state.faults.lock().unwrap();
            if faults.stall_completions || faults.defer_completions {
                ep.inflight_wrs.push(wr);
                return Ok(());
            }
        }

        self.execute_wr_now(wr)
    }

    fn poll_cq(&self, max_entries: usize) -> Result<Vec<RdmaWorkCompletion>> {
        let queues: Vec<Arc<Mutex<VecDeque<RdmaWorkCompletion>>>> = self
            .state
            .shard_cqs
            .read()
            .unwrap()
            .values()
            .cloned()
            .collect();
        let mut out = Vec::new();
        for q in queues {
            if out.len() >= max_entries {
                break;
            }
            let mut guard = q.lock().unwrap();
            while out.len() < max_entries {
                match guard.pop_front() {
                    Some(wc) => out.push(wc),
                    None => break,
                }
            }
        }
        Ok(out)
    }

    fn supports_sharded_cq(&self) -> bool {
        true
    }

    fn poll_cq_shard(&self, shard_id: usize, max_entries: usize) -> Result<Vec<RdmaWorkCompletion>> {
        let Some(q) = self.state.shard_cqs.read().unwrap().get(&shard_id).cloned() else {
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
