use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use crate::error::{MagnumError, Result};
use crate::memory::{
    find_containing_entry, find_containing_entry_mut, DmaBufInfo, MemorySpace,
};
use crate::topology::{location_mem_type, MemType};

struct SimBuffer {
    data: Vec<u8>,
    mem_type: MemType,
    device_id: usize,
}

/// Safe in-memory host & simulated-GPU buffer pool used by [`crate::backend::sim::SimRdmaBackend`].
///
/// Uses O(log N) `BTreeMap` range lookups and tracks per-buffer [`MemType`]
/// (`Host`, `Cuda`, `Rocm`, `Ascend`), device ordinal, and optional simulated
/// DMA-BUF export so GPU/GDR and staging fallback paths can be exercised
/// deterministically on any machine.
pub struct SimMemorySpace {
    buffers: RwLock<BTreeMap<u64, SimBuffer>>,
    next_page: Arc<AtomicU64>,
    dmabuf_enabled: AtomicBool,
    next_sim_fd: AtomicI32,
    fail_next_copies: AtomicUsize,
}

impl Default for SimMemorySpace {
    fn default() -> Self {
        Self {
            buffers: RwLock::new(BTreeMap::new()),
            next_page: Arc::new(AtomicU64::new(1)),
            dmabuf_enabled: AtomicBool::new(true),
            next_sim_fd: AtomicI32::new(1000),
            fail_next_copies: AtomicUsize::new(0),
        }
    }
}

impl SimMemorySpace {
    pub fn with_page_allocator(next_page: Arc<AtomicU64>) -> Arc<Self> {
        Arc::new(Self {
            buffers: RwLock::new(BTreeMap::new()),
            next_page,
            dmabuf_enabled: AtomicBool::new(true),
            next_sim_fd: AtomicI32::new(1000),
            fail_next_copies: AtomicUsize::new(0),
        })
    }

    pub fn new() -> Arc<Self> {
        Self::with_page_allocator(Arc::new(AtomicU64::new(1)))
    }

    /// Enable or disable simulated DMA-BUF export for device buffers (default: enabled).
    pub fn set_dmabuf_enabled(&self, enabled: bool) {
        self.dmabuf_enabled.store(enabled, Ordering::SeqCst);
    }

    /// Inject failures into the next `count` `copy_between` calls (D2H/H2D staging fault testing).
    pub fn set_fail_next_copies(&self, count: usize) {
        self.fail_next_copies.store(count, Ordering::SeqCst);
    }

    /// Number of currently allocated live buffers (host + simulated GPU + staging).
    pub fn live_buffer_count(&self) -> usize {
        self.buffers.read().unwrap().len()
    }

    /// Read a byte range directly in O(log N) (used by [`crate::backend::sim::SimRdmaFabric`]).
    pub(crate) fn copy_out(&self, addr: u64, len: usize) -> Result<Vec<u8>> {
        let bufs = self.buffers.read().unwrap();
        let Some((base, buf)) = find_containing_entry(&bufs, addr, len as u64, |b| b.data.len() as u64)
        else {
            return Err(MagnumError::NotFound(format!(
                "buffer out of bounds: addr={addr:#x}, len={len}"
            )));
        };
        let off = (addr - base) as usize;
        Ok(buf.data[off..off + len].to_vec())
    }

    /// Write a byte range directly in O(log N) (used by [`crate::backend::sim::SimRdmaFabric`]).
    pub(crate) fn copy_in(&self, addr: u64, data: &[u8]) -> Result<()> {
        let len = data.len();
        let mut bufs = self.buffers.write().unwrap();
        let Some((base, buf)) =
            find_containing_entry_mut(&mut bufs, addr, len as u64, |b| b.data.len() as u64)
        else {
            return Err(MagnumError::NotFound(format!(
                "buffer out of bounds: addr={addr:#x}, len={len}"
            )));
        };
        let off = (addr - base) as usize;
        buf.data[off..off + len].copy_from_slice(data);
        Ok(())
    }

    fn alloc_with_domain(&self, size: usize, mem_type: MemType, device_id: usize) -> Result<u64> {
        let pages = (size as u64).max(1).div_ceil(4096);
        let base_page = self.next_page.fetch_add(pages + 1, Ordering::SeqCst);
        let addr = base_page * 0x10000;
        self.buffers.write().unwrap().insert(
            addr,
            SimBuffer {
                data: vec![0u8; size],
                mem_type,
                device_id,
            },
        );
        Ok(addr)
    }
}

impl MemorySpace for SimMemorySpace {
    fn allocate(&self, size: usize) -> Result<u64> {
        self.alloc_with_domain(size, MemType::Host, 0)
    }

    fn allocate_at(&self, size: usize, location: &str) -> Result<u64> {
        let (mem_type, device_id) = location_mem_type(location);
        let resolved = if mem_type == MemType::Unknown {
            MemType::Host
        } else {
            mem_type
        };
        self.alloc_with_domain(size, resolved, device_id)
    }

    fn free(&self, addr: u64) -> Result<()> {
        self.buffers
            .write()
            .unwrap()
            .remove(&addr)
            .ok_or_else(|| MagnumError::NotFound(format!("buffer at {addr:#x}")))?;
        Ok(())
    }

    fn write(&self, addr: u64, offset: usize, data: &[u8]) -> Result<()> {
        let total_len = (offset as u64)
            .checked_add(data.len() as u64)
            .ok_or_else(|| MagnumError::InvalidArgument("write offset + length overflow".into()))?;
        let mut bufs = self.buffers.write().unwrap();
        let Some((base, buf)) =
            find_containing_entry_mut(&mut bufs, addr, total_len, |b| b.data.len() as u64)
        else {
            return Err(MagnumError::NotFound(format!(
                "buffer out of bounds: addr={addr:#x}, offset={offset}, len={}",
                data.len()
            )));
        };
        let off = (addr - base) as usize + offset;
        buf.data[off..off + data.len()].copy_from_slice(data);
        Ok(())
    }

    fn read(&self, addr: u64, offset: usize, len: usize) -> Result<Vec<u8>> {
        let total_len = (offset as u64)
            .checked_add(len as u64)
            .ok_or_else(|| MagnumError::InvalidArgument("read offset + length overflow".into()))?;
        let bufs = self.buffers.read().unwrap();
        let Some((base, buf)) =
            find_containing_entry(&bufs, addr, total_len, |b| b.data.len() as u64)
        else {
            return Err(MagnumError::NotFound(format!(
                "buffer out of bounds: addr={addr:#x}, offset={offset}, len={len}"
            )));
        };
        let off = (addr - base) as usize + offset;
        Ok(buf.data[off..off + len].to_vec())
    }

    /// Zero-heap-allocation stack-chunked copy between two local buffers in O(log N).
    fn copy_between(&self, src_addr: u64, dst_addr: u64, len: usize) -> Result<()> {
        let mut cur = self.fail_next_copies.load(Ordering::SeqCst);
        while cur > 0 {
            match self.fail_next_copies.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => {
                    return Err(MagnumError::Transport(
                        "injected memory copy_between failure".into(),
                    ));
                }
                Err(next) => cur = next,
            }
        }
        const CHUNK: usize = 64 * 1024;
        let len_u64 = len as u64;
        let mut bufs = self.buffers.write().unwrap();

        // Validate full source and destination ranges upfront so out-of-bounds copies
        // fail atomically with zero partial mutation (and len == 0 still validates addresses).
        if find_containing_entry(&bufs, src_addr, len_u64, |b| b.data.len() as u64).is_none() {
            return Err(MagnumError::NotFound(format!(
                "source buffer out of bounds: addr={src_addr:#x}, len={len}"
            )));
        }
        if find_containing_entry(&bufs, dst_addr, len_u64, |b| b.data.len() as u64).is_none() {
            return Err(MagnumError::NotFound(format!(
                "destination buffer out of bounds: addr={dst_addr:#x}, len={len}"
            )));
        }
        if len == 0 || src_addr == dst_addr {
            return Ok(());
        }

        // Preserve exact `memmove` semantics: if [src, src+len) overlaps [dst, dst+len) with
        // src < dst, copy chunks backward from the end so source bytes are never overwritten
        // before being read.
        let copy_backward = src_addr < dst_addr && dst_addr < src_addr.saturating_add(len_u64);
        let mut scratch = [0u8; CHUNK];
        let mut remaining = len;
        let mut fwd_offset = 0usize;

        while remaining > 0 {
            let step = remaining.min(CHUNK);
            let offset = if copy_backward {
                remaining - step
            } else {
                fwd_offset
            };
            let s_addr = src_addr + offset as u64;
            let d_addr = dst_addr + offset as u64;
            {
                let (base, s_buf) =
                    find_containing_entry(&bufs, s_addr, step as u64, |b| b.data.len() as u64)
                        .expect("validated upfront");
                let s_off = (s_addr - base) as usize;
                scratch[..step].copy_from_slice(&s_buf.data[s_off..s_off + step]);
            }
            {
                let (base, d_buf) = find_containing_entry_mut(
                    &mut bufs,
                    d_addr,
                    step as u64,
                    |b| b.data.len() as u64,
                )
                .expect("validated upfront");
                let d_off = (d_addr - base) as usize;
                d_buf.data[d_off..d_off + step].copy_from_slice(&scratch[..step]);
            }
            remaining -= step;
            fwd_offset += step;
        }
        Ok(())
    }

    fn contains(&self, addr: u64, len: u64) -> bool {
        let bufs = self.buffers.read().unwrap();
        find_containing_entry(&bufs, addr, len, |b| b.data.len() as u64).is_some()
    }

    fn mem_type_of(&self, addr: u64, len: u64) -> Option<MemType> {
        let bufs = self.buffers.read().unwrap();
        find_containing_entry(&bufs, addr, len, |b| b.data.len() as u64).map(|(_, b)| b.mem_type)
    }

    fn device_id_of(&self, addr: u64, len: u64) -> Option<usize> {
        let bufs = self.buffers.read().unwrap();
        find_containing_entry(&bufs, addr, len, |b| b.data.len() as u64).map(|(_, b)| b.device_id)
    }

    fn export_dmabuf(&self, addr: u64, len: u64) -> Result<Option<DmaBufInfo>> {
        if !self.dmabuf_enabled.load(Ordering::SeqCst) {
            return Ok(None);
        }
        let bufs = self.buffers.read().unwrap();
        let Some((base, buf)) = find_containing_entry(&bufs, addr, len, |b| b.data.len() as u64)
        else {
            return Err(MagnumError::NotFound(format!(
                "buffer out of bounds: addr={addr:#x}, len={len}"
            )));
        };
        if !buf.mem_type.is_device() {
            return Ok(None);
        }
        let fd = self.next_sim_fd.fetch_add(1, Ordering::SeqCst);
        Ok(Some(DmaBufInfo {
            fd,
            offset: addr - base,
            size: len,
        }))
    }
}
