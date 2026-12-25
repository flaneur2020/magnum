use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use crate::backend::{GdrRegistrationKind, MemoryRegSpec, RdmaBackend};
use crate::control::ControlPlane;
use crate::error::{MagnumError, Result};
use crate::memory::{find_containing_entry, MemorySpace};
use crate::segment::{BufferDesc, SegmentManager};
use crate::topology::{location_mem_type, MemType, Topology};
use crate::types::{GdrMode, MemoryOptions, MrHandle, TransportType};

struct RegisteredBufferMeta {
    handle: MrHandle,
    addr: u64,
    length: u64,
    gdr_kind: GdrRegistrationKind,
    /// Companion host bounce buffer allocated when a GPU buffer falls back from GDR to host staging.
    staging_addr: Option<u64>,
    /// NUMA-local host location string (e.g. `"cpu:1"`) of the companion staging buffer.
    staging_location: Option<String>,
}

/// Manages local host/GPU memory allocation, RDMA/GDR registration (DMA-BUF & PeerMem),
/// NUMA-local host bounce-buffer staging, and local segment publication.
///
/// Uses O(log N) `BTreeMap` range lookups for staging address translation.
pub(crate) struct MemoryRegistry {
    gdr_mode: GdrMode,
    topology: Topology,
    memory: Arc<dyn MemorySpace>,
    backend: Arc<dyn RdmaBackend>,
    control: Arc<dyn ControlPlane>,
    segments: Arc<SegmentManager>,
    /// Keyed by `base_addr` for O(log N) range queries.
    registered: Mutex<BTreeMap<u64, RegisteredBufferMeta>>,
}

impl MemoryRegistry {
    pub fn new(
        gdr_mode: GdrMode,
        topology: Topology,
        memory: Arc<dyn MemorySpace>,
        backend: Arc<dyn RdmaBackend>,
        control: Arc<dyn ControlPlane>,
        segments: Arc<SegmentManager>,
    ) -> Self {
        Self {
            gdr_mode,
            topology,
            memory,
            backend,
            control,
            segments,
            registered: Mutex::new(BTreeMap::new()),
        }
    }

    pub fn allocate(&self, size: usize, options: MemoryOptions) -> Result<u64> {
        let addr = self.memory.allocate_at(size, &options.location)?;
        if let Err(err) = self.register(addr, size as u64, options) {
            let _ = self.memory.free(addr);
            return Err(err);
        }
        Ok(addr)
    }

    pub fn free(&self, addr: u64) -> Result<()> {
        let _ = self.unregister(addr);
        self.memory.free(addr)
    }

    pub fn gdr_kind(&self, addr: u64) -> Option<GdrRegistrationKind> {
        self.registered
            .lock()
            .unwrap()
            .get(&addr)
            .map(|m| m.gdr_kind)
    }

    pub fn staging_location(&self, addr: u64) -> Option<String> {
        self.registered
            .lock()
            .unwrap()
            .get(&addr)
            .and_then(|m| m.staging_location.clone())
    }

    pub fn register(&self, addr: u64, length: u64, options: MemoryOptions) -> Result<()> {
        let (loc_mem_type, loc_dev_id) = location_mem_type(&options.location);
        let mem_type = self
            .memory
            .mem_type_of(addr, length)
            .unwrap_or(if loc_mem_type == MemType::Unknown {
                MemType::Host
            } else {
                loc_mem_type
            });
        let device_id = self
            .memory
            .device_id_of(addr, length)
            .unwrap_or(loc_dev_id);

        if !mem_type.is_device() {
            return self.register_host(addr, length, device_id, options);
        }

        if self.gdr_mode != GdrMode::Disabled {
            match self.try_register_gdr(addr, length, mem_type, device_id, &options) {
                Ok(()) => return Ok(()),
                Err(err) if self.gdr_mode == GdrMode::ForceDirect => return Err(err),
                Err(_) => {
                    // GdrMode::Auto: transparently fall back to host bounce-buffer staging
                }
            }
        }

        self.register_with_host_staging(addr, length, mem_type, options)
    }

    pub fn unregister(&self, addr: u64) -> Result<()> {
        let meta = self
            .registered
            .lock()
            .unwrap()
            .remove(&addr)
            .ok_or_else(|| MagnumError::NotFound(format!("registered buffer at {addr:#x}")))?;
        self.backend.unregister_memory(meta.handle)?;
        self.segments.update_local(|desc| {
            desc.remove_buffer(meta.addr, meta.length);
            if let Some(staging) = meta.staging_addr {
                desc.remove_buffer(staging, meta.length);
            }
        });
        if let Some(staging) = meta.staging_addr {
            let _ = self.memory.free(staging);
        }
        self.control
            .publish_segment((*self.segments.local()).clone())?;
        Ok(())
    }

    /// O(log N) lookup mapping a local GPU `[addr, addr + length)` range to its
    /// companion host staging buffer address, if the buffer is using host staging.
    pub fn staging_addr_for(&self, addr: u64, length: u64) -> Option<u64> {
        let map = self.registered.lock().unwrap();
        let (base, meta) = find_containing_entry(&map, addr, length, |m| m.length)?;
        let staging_base = meta.staging_addr?;
        Some(staging_base + (addr - base))
    }

    fn register_host(
        &self,
        addr: u64,
        length: u64,
        device_id: usize,
        options: MemoryOptions,
    ) -> Result<()> {
        let mr = self.backend.register_memory(&MemoryRegSpec {
            addr,
            length,
            perm: options.perm,
            mem_type: MemType::Host,
            device_id,
            dmabuf: None,
        })?;
        self.registered.lock().unwrap().insert(
            addr,
            RegisteredBufferMeta {
                handle: mr.handle,
                addr,
                length,
                gdr_kind: mr.gdr_kind,
                staging_addr: None,
                staging_location: None,
            },
        );
        self.segments.update_local(|desc| {
            desc.add_buffer(BufferDesc {
                addr,
                length,
                location: options.location,
                transports: vec![TransportType::Rdma],
                rkeys: mr.rkeys,
                lkeys: mr.lkeys,
                internal: options.internal,
                mem_type: MemType::Host,
                gdr_registered: false,
            });
        });
        self.control
            .publish_segment((*self.segments.local()).clone())
    }

    fn try_register_gdr(
        &self,
        addr: u64,
        length: u64,
        mem_type: MemType,
        device_id: usize,
        options: &MemoryOptions,
    ) -> Result<()> {
        let caps = self.backend.capabilities();
        if !caps.gdr {
            return Err(MagnumError::Transport(
                "GPUDirect RDMA not supported by RDMA backend".into(),
            ));
        }

        let dmabuf = if caps.dmabuf {
            self.memory.export_dmabuf(addr, length)?
        } else {
            None
        };
        let reg_res = self.backend.register_memory(&MemoryRegSpec {
            addr,
            length,
            perm: options.perm,
            mem_type,
            device_id,
            dmabuf,
        });
        if let Some(db) = dmabuf {
            self.memory.close_dmabuf(db);
        }
        let mr = reg_res?;

        self.registered.lock().unwrap().insert(
            addr,
            RegisteredBufferMeta {
                handle: mr.handle,
                addr,
                length,
                gdr_kind: mr.gdr_kind,
                staging_addr: None,
                staging_location: None,
            },
        );
        self.segments.update_local(|desc| {
            desc.add_buffer(BufferDesc {
                addr,
                length,
                location: options.location.clone(),
                transports: vec![TransportType::Rdma],
                rkeys: mr.rkeys,
                lkeys: mr.lkeys,
                internal: options.internal,
                mem_type,
                gdr_registered: true,
            });
        });
        self.control
            .publish_segment((*self.segments.local()).clone())
    }

    fn register_with_host_staging(
        &self,
        addr: u64,
        length: u64,
        mem_type: MemType,
        options: MemoryOptions,
    ) -> Result<()> {
        // Place the host bounce buffer on the GPU's local NUMA node to avoid
        // cross-NUMA PCIe copies and steer RDMA traffic to NUMA-local NICs.
        let numa = self
            .topology
            .get_mem_by_name(&options.location)
            .map(|m| m.numa_node)
            .unwrap_or(0);
        let staging_loc = format!("cpu:{numa}");

        let staging_addr = self.memory.allocate_at(length as usize, &staging_loc)?;
        let mr = match self
            .backend
            .register_memory(&MemoryRegSpec::host(staging_addr, length, options.perm))
        {
            Ok(mr) => mr,
            Err(err) => {
                let _ = self.memory.free(staging_addr);
                return Err(err);
            }
        };

        self.registered.lock().unwrap().insert(
            addr,
            RegisteredBufferMeta {
                handle: mr.handle,
                addr,
                length,
                gdr_kind: GdrRegistrationKind::Host,
                staging_addr: Some(staging_addr),
                staging_location: Some(staging_loc.clone()),
            },
        );
        self.segments.update_local(|desc| {
            desc.add_buffer(BufferDesc {
                addr,
                length,
                location: options.location,
                transports: vec![TransportType::Rdma],
                rkeys: Vec::new(),
                lkeys: Vec::new(),
                internal: options.internal,
                mem_type,
                gdr_registered: false,
            });
            desc.add_buffer(BufferDesc {
                addr: staging_addr,
                length,
                location: staging_loc,
                transports: vec![TransportType::Rdma],
                rkeys: Vec::new(),
                lkeys: mr.lkeys,
                internal: true,
                mem_type: MemType::Host,
                gdr_registered: false,
            });
        });
        self.control
            .publish_segment((*self.segments.local()).clone())
    }
}
