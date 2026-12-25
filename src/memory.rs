//! Host / simulated memory space abstraction, decoupled from [`crate::backend::RdmaBackend`].
//!
//! Keeping buffer allocation and byte access in `MemorySpace` prevents simulated
//! address-map details from leaking into the RDMA verbs trait.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use crate::error::{MagnumError, Result};

/// Abstraction over local memory buffers addressable by `u64` virtual/logical addresses.
pub trait MemorySpace: Send + Sync {
    fn allocate(&self, size: usize) -> Result<u64>;
    fn free(&self, addr: u64) -> Result<()>;
    fn write(&self, addr: u64, offset: usize, data: &[u8]) -> Result<()>;
    fn read(&self, addr: u64, offset: usize, len: usize) -> Result<Vec<u8>>;
    fn contains(&self, addr: u64, len: u64) -> bool;
}

/// Safe in-memory buffer pool used by [`crate::backend::sim::SimRdmaBackend`].
#[derive(Default)]
pub struct SimMemorySpace {
    buffers: RwLock<BTreeMap<u64, Vec<u8>>>,
    next_page: Arc<AtomicU64>,
}

impl SimMemorySpace {
    pub fn with_page_allocator(next_page: Arc<AtomicU64>) -> Arc<Self> {
        Arc::new(Self {
            buffers: RwLock::new(BTreeMap::new()),
            next_page,
        })
    }

    pub fn new() -> Arc<Self> {
        Self::with_page_allocator(Arc::new(AtomicU64::new(1)))
    }

    /// Read a byte range directly (used by [`crate::backend::sim::SimRdmaFabric`] during RDMA copy).
    pub(crate) fn copy_out(&self, addr: u64, len: usize) -> Result<Vec<u8>> {
        let bufs = self.buffers.read().unwrap();
        for (&base, vec) in bufs.iter() {
            let end = base + vec.len() as u64;
            if addr >= base && addr + len as u64 <= end {
                let off = (addr - base) as usize;
                return Ok(vec[off..off + len].to_vec());
            }
        }
        Err(MagnumError::NotFound(format!(
            "buffer out of bounds: addr={addr:#x}, len={len}"
        )))
    }

    /// Write a byte range directly (used by [`crate::backend::sim::SimRdmaFabric`] during RDMA copy).
    pub(crate) fn copy_in(&self, addr: u64, data: &[u8]) -> Result<()> {
        let len = data.len();
        let mut bufs = self.buffers.write().unwrap();
        for (&base, vec) in bufs.iter_mut() {
            let end = base + vec.len() as u64;
            if addr >= base && addr + len as u64 <= end {
                let off = (addr - base) as usize;
                vec[off..off + len].copy_from_slice(data);
                return Ok(());
            }
        }
        Err(MagnumError::NotFound(format!(
            "buffer out of bounds: addr={addr:#x}, len={len}"
        )))
    }
}

impl MemorySpace for SimMemorySpace {
    fn allocate(&self, size: usize) -> Result<u64> {
        let pages = (size as u64).max(1).div_ceil(4096);
        let base_page = self.next_page.fetch_add(pages + 1, Ordering::SeqCst);
        let addr = base_page * 0x10000;
        self.buffers.write().unwrap().insert(addr, vec![0u8; size]);
        Ok(addr)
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
        self.copy_in(addr + offset as u64, data)
    }

    fn read(&self, addr: u64, offset: usize, len: usize) -> Result<Vec<u8>> {
        self.copy_out(addr + offset as u64, len)
    }

    fn contains(&self, addr: u64, len: u64) -> bool {
        let bufs = self.buffers.read().unwrap();
        bufs.iter().any(|(&base, vec)| {
            let end = base + vec.len() as u64;
            addr >= base && addr.checked_add(len).map(|e| e <= end).unwrap_or(false)
        })
    }
}
