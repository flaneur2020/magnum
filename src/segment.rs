use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use serde::{Deserialize, Serialize};

use crate::error::{MagnumError, Result};
use crate::topology::{MemType, Topology};
use crate::types::{Location, NicId, SegmentId, TransportType, LOCAL_SEGMENT_ID};

/// Describes an RDMA device exposed by a segment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceDesc {
    pub name: String,
    pub lid: u16,
    pub gid: String,
}

/// Describes a registered memory buffer within a segment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferDesc {
    pub addr: u64,
    pub length: u64,
    pub location: Location,
    pub transports: Vec<TransportType>,
    /// Per-NIC remote keys (indexed by `NicId.0`).
    pub rkeys: Vec<u32>,
    /// Per-NIC local keys (not transmitted to remote peers).
    #[serde(skip)]
    pub lkeys: Vec<u32>,
    pub internal: bool,
    /// Backing memory domain (`Host`, `Cuda`, `Rocm`, `Ascend`).
    #[serde(default = "default_host_mem_type")]
    pub mem_type: MemType,
    /// True if this device buffer is directly registered for zero-copy GPUDirect RDMA.
    #[serde(default)]
    pub gdr_registered: bool,
}

fn default_host_mem_type() -> MemType {
    MemType::Host
}

impl BufferDesc {
    pub fn contains_range(&self, addr: u64, length: u64) -> bool {
        if self.length == 0 {
            return false;
        }
        let Some(req_end) = addr.checked_add(length) else {
            return false;
        };
        let Some(buf_end) = self.addr.checked_add(self.length) else {
            return false;
        };
        addr >= self.addr && addr < buf_end && req_end <= buf_end
    }

    pub fn lkey_for(&self, nic: NicId) -> Option<u32> {
        self.lkeys.get(nic.0).copied()
    }

    pub fn rkey_for(&self, nic: NicId) -> Option<u32> {
        self.rkeys.get(nic.0).copied()
    }
}

/// Memory segment metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemorySegmentDesc {
    pub topology: Topology,
    pub buffers: Vec<BufferDesc>,
    pub rpc_server_addr: String,
    pub devices: Vec<DeviceDesc>,
}

/// Complete descriptor of a node's exported segment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentDesc {
    pub name: String,
    pub machine_id: String,
    pub memory: MemorySegmentDesc,
}

impl SegmentDesc {
    pub fn new(
        name: impl Into<String>,
        machine_id: impl Into<String>,
        topology: Topology,
        rpc_server_addr: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            machine_id: machine_id.into(),
            memory: MemorySegmentDesc {
                topology,
                buffers: Vec::new(),
                rpc_server_addr: rpc_server_addr.into(),
                devices: Vec::new(),
            },
        }
    }

    /// Insert a buffer while maintaining address-sorted order for O(log N) lookups.
    pub fn add_buffer(&mut self, buf: BufferDesc) {
        let pos = self
            .memory
            .buffers
            .partition_point(|b| b.addr < buf.addr);
        self.memory.buffers.insert(pos, buf);
    }

    /// Remove any buffer matching `(addr, length)`.
    pub fn remove_buffer(&mut self, addr: u64, length: u64) {
        self.memory
            .buffers
            .retain(|b| !(b.addr == addr && b.length == length));
    }

    /// Find the buffer containing `[addr, addr + length)` in O(log N) when sorted
    /// (with a safe linear fallback if `memory.buffers` was mutated directly).
    pub fn find_buffer(&self, addr: u64, length: u64) -> Option<&BufferDesc> {
        let bufs = &self.memory.buffers;
        let idx = bufs.partition_point(|b| b.addr <= addr);
        if idx > 0 && bufs[idx - 1].contains_range(addr, length) {
            return Some(&bufs[idx - 1]);
        }
        bufs.iter().find(|b| b.contains_range(addr, length))
    }

    pub fn find_device(&self, name: &str) -> Option<&DeviceDesc> {
        self.memory.devices.iter().find(|d| d.name == name)
    }

    pub fn find_device_by_id(&self, nic: NicId) -> Option<&DeviceDesc> {
        self.memory.devices.get(nic.0)
    }
}

/// QP bootstrap handshake descriptor exchanged over the control plane.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BootstrapDesc {
    pub local_segment_name: String,
    pub local_nic_name: String,
    pub peer_segment_name: String,
    pub peer_nic_name: String,
    pub qp_nums: Vec<u32>,
    pub notify_qp_num: u32,
    pub reply_msg: String,
}

/// Manages local segment metadata and cached remote segment descriptors with versioning.
pub struct SegmentManager {
    local_desc: RwLock<Arc<SegmentDesc>>,
    next_id: AtomicU64,
    version: AtomicU64,
    state: RwLock<RemoteSegments>,
}

#[derive(Default)]
struct RemoteSegments {
    id_to_name: BTreeMap<SegmentId, String>,
    name_to_id: BTreeMap<String, SegmentId>,
    cache: BTreeMap<SegmentId, Arc<SegmentDesc>>,
}

impl SegmentManager {
    pub fn new(local_desc: SegmentDesc) -> Self {
        Self {
            local_desc: RwLock::new(Arc::new(local_desc)),
            next_id: AtomicU64::new(1),
            version: AtomicU64::new(1),
            state: RwLock::new(RemoteSegments::default()),
        }
    }

    pub fn local(&self) -> Arc<SegmentDesc> {
        Arc::clone(&self.local_desc.read().unwrap())
    }

    pub fn update_local<F: FnOnce(&mut SegmentDesc)>(&self, f: F) {
        let mut guard = self.local_desc.write().unwrap();
        let mut next = (**guard).clone();
        f(&mut next);
        *guard = Arc::new(next);
        self.version.fetch_add(1, Ordering::SeqCst);
    }

    pub fn version(&self) -> u64 {
        self.version.load(Ordering::SeqCst)
    }

    pub fn open_remote(&self, desc: SegmentDesc) -> SegmentId {
        if desc.name == self.local().name {
            return LOCAL_SEGMENT_ID;
        }
        let mut state = self.state.write().unwrap();
        if let Some(&existing) = state.name_to_id.get(&desc.name) {
            state.cache.insert(existing, Arc::new(desc));
            self.version.fetch_add(1, Ordering::SeqCst);
            return existing;
        }
        let id = SegmentId(self.next_id.fetch_add(1, Ordering::SeqCst));
        let name = desc.name.clone();
        state.id_to_name.insert(id, name.clone());
        state.name_to_id.insert(name, id);
        state.cache.insert(id, Arc::new(desc));
        self.version.fetch_add(1, Ordering::SeqCst);
        id
    }

    pub fn close_remote(&self, id: SegmentId) -> Result<()> {
        if id == LOCAL_SEGMENT_ID {
            return Err(MagnumError::InvalidArgument(
                "cannot close local segment".into(),
            ));
        }
        let mut state = self.state.write().unwrap();
        let Some(name) = state.id_to_name.remove(&id) else {
            return Err(MagnumError::NotFound(format!("segment {id:?}")));
        };
        state.name_to_id.remove(&name);
        state.cache.remove(&id);
        self.version.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    pub fn get(&self, id: SegmentId) -> Result<Arc<SegmentDesc>> {
        if id == LOCAL_SEGMENT_ID {
            return Ok(self.local());
        }
        let state = self.state.read().unwrap();
        state
            .cache
            .get(&id)
            .cloned()
            .ok_or_else(|| MagnumError::NotFound(format!("segment {id:?}")))
    }

    pub fn get_by_name(&self, name: &str) -> Option<(SegmentId, Arc<SegmentDesc>)> {
        let local = self.local();
        if local.name == name {
            return Some((LOCAL_SEGMENT_ID, local));
        }
        let state = self.state.read().unwrap();
        let &id = state.name_to_id.get(name)?;
        let desc = state.cache.get(&id)?.clone();
        Some((id, desc))
    }

    pub fn invalidate_remote(&self, id: SegmentId) {
        let mut state = self.state.write().unwrap();
        state.cache.remove(&id);
        self.version.fetch_add(1, Ordering::SeqCst);
    }

    pub fn refresh_remote(&self, id: SegmentId, desc: SegmentDesc) -> Result<()> {
        let mut state = self.state.write().unwrap();
        let Some(existing_name) = state.id_to_name.get(&id) else {
            return Err(MagnumError::NotFound(format!("segment {id:?}")));
        };
        if existing_name != &desc.name {
            return Err(MagnumError::InvalidArgument(format!(
                "segment {id:?} name mismatch: expected '{existing_name}', got '{}'",
                desc.name
            )));
        }
        state.cache.insert(id, Arc::new(desc));
        self.version.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}
