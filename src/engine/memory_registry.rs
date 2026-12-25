use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use crate::backend::{GdrRegistrationKind, MemoryRegSpec, RdmaBackend, RegisteredMr};
use crate::control::ControlPlane;
use crate::error::{MagnumError, Result};
use crate::memory::{find_containing_entry, find_containing_entry_mut, MemorySpace};
use crate::segment::{BufferDesc, SegmentManager};
use crate::topology::{location_mem_type, MemType, Topology};
use crate::types::{GdrMode, MemoryOptions, MrHandle, OpCode, TransferRequest, TransportType};

/// Diagnostic snapshot of how a local buffer is registered with the RDMA HCA.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalBufferInfo {
    pub addr: u64,
    pub length: u64,
    pub gdr_kind: GdrRegistrationKind,
    /// Companion host bounce-buffer address when a GPU buffer fell back to host staging.
    pub staging_addr: Option<u64>,
    /// NUMA-local host location string (e.g. `"cpu:1"`) of the companion staging buffer.
    pub staging_location: Option<String>,
}

struct RegisteredBufferMeta {
    handle: MrHandle,
    addr: u64,
    length: u64,
    gdr_kind: GdrRegistrationKind,
    /// Companion host bounce buffer allocated when a GPU buffer falls back from GDR to host staging.
    staging_addr: Option<u64>,
    /// NUMA-local host location string (e.g. `"cpu:1"`) of the companion staging buffer.
    staging_location: Option<String>,
    /// Serializes concurrent `unregister` calls on the same address across the HCA deregister call.
    unregistering: bool,
    /// True while `commit_registration` is publishing the segment to the control plane;
    /// prevents transfers or concurrent `unregister` from observing an uncommitted MR.
    publishing: bool,
    /// Number of non-terminal (`Queued` or `Inflight`) transfer slices currently referencing this buffer.
    active_pins: usize,
}

/// RAII guard holding temporary buffer pins acquired in [`MemoryRegistry::prepare_transfer_requests`]
/// until `shard.submit_transfer` installs per-slice pins (closing the TOCTOU window with `unregister`/`free`).
pub(crate) struct RequestPinGuard<'a> {
    registry: &'a MemoryRegistry,
    pins: Vec<(u64, u64)>,
}

impl Drop for RequestPinGuard<'_> {
    fn drop(&mut self) {
        for (addr, len) in self.pins.drain(..) {
            self.registry.unpin_slice(addr, len);
        }
    }
}

#[derive(Default)]
struct RegistryState {
    /// Keyed by user `base_addr` for O(log N) non-overlapping range queries.
    registered: BTreeMap<u64, RegisteredBufferMeta>,
    /// Reverse index `staging_base -> (gpu_base, length)` for O(log N) staged-read H2D copies.
    staging_to_gpu: BTreeMap<u64, (u64, u64)>,
}

/// RAII rollback guard for in-flight RDMA MR + optional host staging buffer registration.
///
/// Unless [`Self::commit`] is explicitly called once publication succeeds, dropping
/// this guard automatically deregisters the MR from the HCA and frees any companion
/// host staging buffer—making partial-failure resource leaks impossible by construction.
struct RegistrationGuard<'a> {
    backend: &'a dyn RdmaBackend,
    memory: &'a dyn MemorySpace,
    handle: Option<MrHandle>,
    staging_addr: Option<u64>,
}

impl<'a> RegistrationGuard<'a> {
    fn new(
        backend: &'a dyn RdmaBackend,
        memory: &'a dyn MemorySpace,
        handle: MrHandle,
        staging_addr: Option<u64>,
    ) -> Self {
        Self {
            backend,
            memory,
            handle: Some(handle),
            staging_addr,
        }
    }

    fn commit(mut self) {
        self.handle = None;
        self.staging_addr = None;
    }
}

impl Drop for RegistrationGuard<'_> {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = self.backend.unregister_memory(handle);
        }
        if let Some(staging) = self.staging_addr.take() {
            let _ = self.memory.free(staging);
        }
    }
}

/// Checks whether `[addr, addr + length)` overlaps any existing entry in `map` in O(log N).
fn has_overlapping_range(
    map: &BTreeMap<u64, RegisteredBufferMeta>,
    addr: u64,
    length: u64,
) -> bool {
    let end = addr.saturating_add(length.max(1));
    if let Some((&prev_base, prev)) = map.range(..=addr).next_back() {
        let prev_end = prev_base.saturating_add(prev.length.max(1));
        if prev_end > addr {
            return true;
        }
    }
    if let Some((&next_base, _)) = map.range(addr..).next() {
        if next_base < end {
            return true;
        }
    }
    false
}

/// Manages local host/GPU memory allocation, RDMA/GDR registration (DMA-BUF & PeerMem),
/// NUMA-local host bounce-buffer staging, transfer request validation/rewriting,
/// staged-read H2D completion, and local segment publication.
pub(crate) struct MemoryRegistry {
    gdr_mode: GdrMode,
    topology: Topology,
    memory: Arc<dyn MemorySpace>,
    backend: Arc<dyn RdmaBackend>,
    control: Arc<dyn ControlPlane>,
    segments: Arc<SegmentManager>,
    state: Mutex<RegistryState>,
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
            state: Mutex::new(RegistryState::default()),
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

    /// Safely free local memory:
    /// - If the buffer was never registered (`NotFound`), frees backing memory directly.
    /// - If HCA deregistration fails (or another unregister is in flight), propagates the
    ///   error WITHOUT freeing backing memory so an in-use MR cannot suffer DMA use-after-free.
    /// - Once HCA deregistration succeeds, always frees backing memory even if republishing
    ///   the updated segment descriptor to the control plane returns an error.
    pub fn free(&self, addr: u64) -> Result<()> {
        match self.unregister_hca_and_local(addr) {
            Ok(()) => {
                let free_res = self.memory.free(addr);
                let pub_res = self
                    .control
                    .publish_segment((*self.segments.local()).clone());
                free_res.and(pub_res)
            }
            Err(MagnumError::NotFound(_)) => self.memory.free(addr),
            Err(err) => Err(err),
        }
    }

    pub fn buffer_info(&self, addr: u64) -> Option<LocalBufferInfo> {
        let st = self.state.lock().unwrap();
        st.registered.get(&addr).map(|m| LocalBufferInfo {
            addr: m.addr,
            length: m.length,
            gdr_kind: m.gdr_kind,
            staging_addr: m.staging_addr,
            staging_location: m.staging_location.clone(),
        })
    }

    pub fn register(&self, addr: u64, length: u64, options: MemoryOptions) -> Result<()> {
        if length == 0 {
            return Err(MagnumError::InvalidArgument(
                "cannot register zero-length memory region".into(),
            ));
        }
        if addr.checked_add(length).is_none() {
            return Err(MagnumError::InvalidArgument(format!(
                "buffer address + length overflow: addr={addr:#x}, length={length}"
            )));
        }
        {
            let st = self.state.lock().unwrap();
            if has_overlapping_range(&st.registered, addr, length) {
                return Err(MagnumError::InvalidState(format!(
                    "buffer range [{addr:#x}, {:#x}) overlaps an already-registered buffer",
                    addr.saturating_add(length)
                )));
            }
        }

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
            let mr = self.backend.register_memory(&MemoryRegSpec {
                addr,
                length,
                perm: options.perm,
                mem_type: MemType::Host,
                device_id,
                dmabuf: None,
            })?;
            return self.commit_direct(addr, length, MemType::Host, false, mr, options);
        }

        if self.gdr_mode != GdrMode::Disabled {
            match self.try_register_gdr(addr, length, mem_type, device_id, &options) {
                Ok(mr) => return self.commit_direct(addr, length, mem_type, true, mr, options),
                Err(err) if self.gdr_mode == GdrMode::ForceDirect => return Err(err),
                Err(_) => {
                    // GdrMode::Auto: transparently fall back to host bounce-buffer staging
                }
            }
        }

        self.register_with_host_staging(addr, length, mem_type, options)
    }

    /// Safely unregister a buffer: serializes concurrent unregisters on `addr` and
    /// deregisters from the RDMA HCA *before* removing local metadata so a transient
    /// verbs error never leaks the registration record.
    pub fn unregister(&self, addr: u64) -> Result<()> {
        self.unregister_hca_and_local(addr)?;
        self.control
            .publish_segment((*self.segments.local()).clone())
    }

    fn unregister_hca_and_local(&self, addr: u64) -> Result<()> {
        let handle = {
            let mut st = self.state.lock().unwrap();
            let meta = st
                .registered
                .get_mut(&addr)
                .ok_or_else(|| MagnumError::NotFound(format!("registered buffer at {addr:#x}")))?;
            if meta.active_pins > 0 {
                return Err(MagnumError::Busy(format!(
                    "buffer at {addr:#x} has {} active transfer slice(s)",
                    meta.active_pins
                )));
            }
            if meta.publishing {
                return Err(MagnumError::Busy(format!(
                    "registration publication still in progress for buffer at {addr:#x}"
                )));
            }
            if meta.unregistering {
                return Err(MagnumError::Busy(format!(
                    "unregister already in progress for buffer at {addr:#x}"
                )));
            }
            meta.unregistering = true;
            meta.handle
        };

        if let Err(err) = self.backend.unregister_memory(handle) {
            let mut st = self.state.lock().unwrap();
            if let Some(meta) = st.registered.get_mut(&addr) {
                meta.unregistering = false;
            }
            return Err(err);
        }

        let meta = {
            let mut st = self.state.lock().unwrap();
            let meta = st
                .registered
                .remove(&addr)
                .ok_or_else(|| MagnumError::NotFound(format!("registered buffer at {addr:#x}")))?;
            if let Some(staging) = meta.staging_addr {
                st.staging_to_gpu.remove(&staging);
            }
            meta
        };

        self.segments.update_local(|desc| {
            desc.remove_buffer(meta.addr, meta.length);
            if let Some(staging) = meta.staging_addr {
                desc.remove_buffer(staging, meta.length);
            }
        });
        if let Some(staging) = meta.staging_addr {
            let _ = self.memory.free(staging);
        }
        Ok(())
    }

    /// Validate ALL local/remote buffer bounds and remote GDR capability first,
    /// acquire temporary request pins (closing the TOCTOU window with `unregister`/`free`),
    /// and only then perform D2H staging copies for Writes so a failed validation
    /// on request `i+1` never leaves request `i`'s staging buffer partially mutated.
    pub fn prepare_transfer_requests(
        &self,
        requests: Vec<TransferRequest>,
    ) -> Result<(Vec<TransferRequest>, RequestPinGuard<'_>)> {
        let local_seg = self.segments.local();
        let mut staging_targets: Vec<Option<u64>> = Vec::with_capacity(requests.len());
        let mut pin_guard = RequestPinGuard {
            registry: self,
            pins: Vec::with_capacity(requests.len()),
        };

        // Phase 1: Validate every request and pin local buffers atomically under `self.state`
        // before performing any side-effecting D2H copies.
        for req in &requests {
            if req.length > 0 && local_seg.find_buffer(req.source_addr, req.length).is_none() {
                return Err(MagnumError::NotFound(format!(
                    "local buffer out of bounds: addr={:#x}, length={}",
                    req.source_addr, req.length
                )));
            }
            let target_seg = self.segments.get(req.target_id)?;
            if req.length > 0 {
                let Some(remote_buf) = target_seg.find_buffer(req.target_addr, req.length) else {
                    return Err(MagnumError::NotFound(format!(
                        "remote buffer out of bounds: addr={:#x}, length={}",
                        req.target_addr, req.length
                    )));
                };
                if remote_buf.mem_type.is_device() && !remote_buf.gdr_registered {
                    return Err(MagnumError::Transport(format!(
                        "remote GPU buffer at {:#x} ({}) is not GDR-registered",
                        req.target_addr, remote_buf.location
                    )));
                }
                let mut st = self.state.lock().unwrap();
                let Some((base, meta)) = find_containing_entry_mut(
                    &mut st.registered,
                    req.source_addr,
                    req.length,
                    |m| m.length,
                ) else {
                    return Err(MagnumError::NotFound(format!(
                        "local buffer not registered: addr={:#x}, length={}",
                        req.source_addr, req.length
                    )));
                };
                if meta.unregistering || meta.publishing {
                    return Err(MagnumError::Busy(format!(
                        "local buffer at {base:#x} is currently unregistering or publishing"
                    )));
                }
                meta.active_pins += 1;
                let staged_opt = meta
                    .staging_addr
                    .map(|staging_base| staging_base + (req.source_addr - base));
                pin_guard.pins.push((req.source_addr, req.length));
                staging_targets.push(staged_opt);
            } else {
                staging_targets.push(None);
            }
        }

        // Phase 2: Perform D2H staging copies and rewrite source addresses.
        let mut effective = Vec::with_capacity(requests.len());
        for (mut req, staged_opt) in requests.into_iter().zip(staging_targets) {
            if let Some(staged_src) = staged_opt {
                if req.opcode == OpCode::Write {
                    self.memory
                        .copy_between(req.source_addr, staged_src, req.length as usize)?;
                }
                req.source_addr = staged_src;
            }
            effective.push(req);
        }

        Ok((effective, pin_guard))
    }

    /// Complete a host-staged RDMA Read slice by copying `[source_addr, source_addr + length)`
    /// from the companion host bounce buffer into its destination GPU buffer (H2D).
    ///
    /// No-op for direct host or zero-copy GDR reads.
    pub fn finish_read_slice(&self, source_addr: u64, length: u64) -> Result<()> {
        if length == 0 {
            return Ok(());
        }
        let gpu_dst = {
            let st = self.state.lock().unwrap();
            if st.staging_to_gpu.is_empty() {
                return Ok(());
            }
            find_containing_entry(&st.staging_to_gpu, source_addr, length, |&(_, len)| len)
                .map(|(staging_base, &(gpu_base, _))| gpu_base + (source_addr - staging_base))
        };
        if let Some(gpu_addr) = gpu_dst {
            self.memory
                .copy_between(source_addr, gpu_addr, length as usize)?;
        }
        Ok(())
    }

    /// Increment the active-transfer pin count on the local buffer backing `[source_addr, source_addr + length)`.
    /// Prevents `unregister`/`free` while any `Queued` or `Inflight` slice references the buffer.
    pub fn pin_slice(&self, source_addr: u64, length: u64) {
        if length == 0 {
            return;
        }
        let mut st = self.state.lock().unwrap();
        if let Some((_, &(gpu_base, _))) =
            find_containing_entry(&st.staging_to_gpu, source_addr, length, |&(_, len)| len)
        {
            if let Some(meta) = st.registered.get_mut(&gpu_base) {
                if !meta.unregistering && !meta.publishing {
                    meta.active_pins += 1;
                }
            }
            return;
        }
        if let Some((_, meta)) =
            find_containing_entry_mut(&mut st.registered, source_addr, length, |m| m.length)
        {
            if !meta.unregistering && !meta.publishing {
                meta.active_pins += 1;
            }
        }
    }

    /// Decrement the active-transfer pin count once a slice reaches a terminal state.
    pub fn unpin_slice(&self, source_addr: u64, length: u64) {
        if length == 0 {
            return;
        }
        let mut st = self.state.lock().unwrap();
        if let Some((_, &(gpu_base, _))) =
            find_containing_entry(&st.staging_to_gpu, source_addr, length, |&(_, len)| len)
        {
            if let Some(meta) = st.registered.get_mut(&gpu_base) {
                meta.active_pins = meta.active_pins.saturating_sub(1);
            }
            return;
        }
        if let Some((_, meta)) =
            find_containing_entry_mut(&mut st.registered, source_addr, length, |m| m.length)
        {
            meta.active_pins = meta.active_pins.saturating_sub(1);
        }
    }

    /// Total active-transfer pin count across all currently registered local buffers.
    pub fn total_active_pins(&self) -> usize {
        self.state
            .lock()
            .unwrap()
            .registered
            .values()
            .map(|m| m.active_pins)
            .sum()
    }

    /// O(log N) lookup mapping a local GPU `[addr, addr + length)` range to its
    /// companion host staging buffer address, if the buffer is using host staging.
    #[allow(dead_code)]
    fn staging_addr_for(&self, addr: u64, length: u64) -> Option<u64> {
        let st = self.state.lock().unwrap();
        let (base, meta) = find_containing_entry(&st.registered, addr, length, |m| m.length)?;
        if meta.unregistering || meta.publishing {
            return None;
        }
        let staging_base = meta.staging_addr?;
        Some(staging_base + (addr - base))
    }

    fn try_register_gdr(
        &self,
        addr: u64,
        length: u64,
        mem_type: MemType,
        device_id: usize,
        options: &MemoryOptions,
    ) -> Result<RegisteredMr> {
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
        reg_res
    }

    fn commit_direct(
        &self,
        addr: u64,
        length: u64,
        mem_type: MemType,
        gdr_registered: bool,
        mr: RegisteredMr,
        options: MemoryOptions,
    ) -> Result<()> {
        let guard = RegistrationGuard::new(
            self.backend.as_ref(),
            self.memory.as_ref(),
            mr.handle,
            None,
        );
        self.commit_registration(
            guard,
            RegisteredBufferMeta {
                handle: mr.handle,
                addr,
                length,
                gdr_kind: mr.gdr_kind,
                staging_addr: None,
                staging_location: None,
                unregistering: false,
                publishing: true,
                active_pins: 0,
            },
            vec![BufferDesc {
                addr,
                length,
                location: options.location,
                transports: vec![TransportType::Rdma],
                rkeys: mr.rkeys,
                lkeys: mr.lkeys,
                internal: options.internal,
                mem_type,
                gdr_registered,
            }],
        )
    }

    fn register_with_host_staging(
        &self,
        addr: u64,
        length: u64,
        mem_type: MemType,
        options: MemoryOptions,
    ) -> Result<()> {
        if !self.memory.contains(addr, length) {
            return Err(MagnumError::NotFound(format!(
                "device buffer out of bounds: addr={addr:#x}, length={length}"
            )));
        }
        let staging_len = usize::try_from(length).map_err(|_| {
            MagnumError::InvalidArgument(format!("staging length {length} exceeds usize::MAX"))
        })?;
        let numa = self
            .topology
            .get_mem_by_name(&options.location)
            .map(|m| m.numa_node)
            .unwrap_or(0);
        let staging_loc = format!("cpu:{numa}");

        let staging_addr = self.memory.allocate_at(staging_len, &staging_loc)?;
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

        let guard = RegistrationGuard::new(
            self.backend.as_ref(),
            self.memory.as_ref(),
            mr.handle,
            Some(staging_addr),
        );

        self.commit_registration(
            guard,
            RegisteredBufferMeta {
                handle: mr.handle,
                addr,
                length,
                gdr_kind: GdrRegistrationKind::Host,
                staging_addr: Some(staging_addr),
                staging_location: Some(staging_loc.clone()),
                unregistering: false,
                publishing: true,
                active_pins: 0,
            },
            vec![
                BufferDesc {
                    addr,
                    length,
                    location: options.location,
                    transports: vec![TransportType::Rdma],
                    rkeys: Vec::new(),
                    lkeys: Vec::new(),
                    internal: options.internal,
                    mem_type,
                    gdr_registered: false,
                },
                BufferDesc {
                    addr: staging_addr,
                    length,
                    location: staging_loc,
                    transports: vec![TransportType::Rdma],
                    rkeys: Vec::new(),
                    lkeys: mr.lkeys,
                    internal: true,
                    mem_type: MemType::Host,
                    gdr_registered: false,
                },
            ],
        )
    }

    /// Atomically insert metadata, update local segment descriptors, and publish to
    /// the control plane—rolling back cleanly (via [`RegistrationGuard`] + segment removal)
    /// if publication or duplicate-check fails.
    fn commit_registration(
        &self,
        guard: RegistrationGuard<'_>,
        meta: RegisteredBufferMeta,
        descriptors: Vec<BufferDesc>,
    ) -> Result<()> {
        let addr = meta.addr;
        let length = meta.length;
        let staging_addr = meta.staging_addr;

        {
            let mut st = self.state.lock().unwrap();
            if has_overlapping_range(&st.registered, addr, length) {
                // `guard` drops here, automatically deregistering MR & freeing staging buffer
                return Err(MagnumError::InvalidState(format!(
                    "concurrent registration conflict on [{addr:#x}, {:#x})",
                    addr.saturating_add(length)
                )));
            }
            if let Some(staging) = staging_addr {
                st.staging_to_gpu.insert(staging, (addr, length));
            }
            st.registered.insert(addr, meta);
        }

        self.segments.update_local(|desc| {
            for buf in descriptors {
                desc.add_buffer(buf);
            }
        });

        if let Err(err) = self
            .control
            .publish_segment((*self.segments.local()).clone())
        {
            // Roll back local maps; `guard` drops on return to deregister MR & free staging
            {
                let mut st = self.state.lock().unwrap();
                st.registered.remove(&addr);
                if let Some(staging) = staging_addr {
                    st.staging_to_gpu.remove(&staging);
                }
            }
            self.segments.update_local(|desc| {
                desc.remove_buffer(addr, length);
                if let Some(staging) = staging_addr {
                    desc.remove_buffer(staging, length);
                }
            });
            return Err(err);
        }

        // Publication succeeded: mark the registration usable by transfers and `unregister`.
        {
            let mut st = self.state.lock().unwrap();
            if let Some(meta) = st.registered.get_mut(&addr) {
                meta.publishing = false;
            }
        }
        guard.commit();
        Ok(())
    }
}
