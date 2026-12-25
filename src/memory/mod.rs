//! Host and GPU memory space abstractions, decoupled from [`crate::backend::RdmaBackend`].
//!
//! Keeping buffer allocation, H2D/D2H transfers, and Linux DMA-BUF export in
//! `MemorySpace` allows `magnum` to support both simulated GPU/GDR fabrics and
//! real CUDA VRAM (`cuda` feature via dynamic `libcuda.so.1` loading) without
//! leaking memory-representation details into the RDMA verbs trait.

pub mod sim;

#[cfg(feature = "cuda")]
pub mod cuda;

pub use sim::SimMemorySpace;

use crate::error::Result;
use crate::topology::MemType;

/// Exported Linux DMA-BUF descriptor for zero-copy GPUDirect RDMA (`ibv_reg_dmabuf_mr`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaBufInfo {
    /// DMA-BUF file descriptor (or synthetic positive descriptor in simulation).
    pub fd: i32,
    /// Byte offset inside the exported DMA-BUF handle.
    pub offset: u64,
    /// Size of the exported region in bytes.
    pub size: u64,
}

/// Abstraction over local host and accelerator memory buffers addressable by `u64` pointers.
pub trait MemorySpace: Send + Sync {
    /// Allocate host memory of `size` bytes.
    fn allocate(&self, size: usize) -> Result<u64>;

    /// Allocate `size` bytes in the specified memory domain (e.g. `"cpu:0"`, `"cuda:0"`).
    fn allocate_at(&self, size: usize, _location: &str) -> Result<u64> {
        self.allocate(size)
    }

    fn free(&self, addr: u64) -> Result<()>;

    /// Copy host bytes into buffer `addr + offset` (H2D copy for GPU buffers).
    fn write(&self, addr: u64, offset: usize, data: &[u8]) -> Result<()>;

    /// Copy bytes from buffer `addr + offset` to host memory (D2H copy for GPU buffers).
    fn read(&self, addr: u64, offset: usize, len: usize) -> Result<Vec<u8>>;

    /// Copy `len` bytes directly between two local buffers (`src_addr -> dst_addr`).
    ///
    /// Implementations may override this to avoid intermediate heap allocations
    /// (e.g., stack-chunked copies or direct `cuMemcpyDtoH`/`cuMemcpyHtoD`).
    fn copy_between(&self, src_addr: u64, dst_addr: u64, len: usize) -> Result<()> {
        let data = self.read(src_addr, 0, len)?;
        self.write(dst_addr, 0, &data)
    }

    fn contains(&self, addr: u64, len: u64) -> bool;

    /// Query the memory domain (`Host`, `Cuda`, `Rocm`, `Ascend`) for `[addr, addr + len)`.
    fn mem_type_of(&self, _addr: u64, _len: u64) -> Option<MemType> {
        None
    }

    /// Query the local device ordinal (GPU index or NUMA node) for `[addr, addr + len)`.
    fn device_id_of(&self, _addr: u64, _len: u64) -> Option<usize> {
        None
    }

    /// Export a Linux DMA-BUF handle for `[addr, addr + len)` if supported by the
    /// underlying GPU driver (e.g. `cuMemGetHandleForAddressRange`).
    fn export_dmabuf(&self, _addr: u64, _len: u64) -> Result<Option<DmaBufInfo>> {
        Ok(None)
    }

    /// Release a DMA-BUF handle previously obtained from [`Self::export_dmabuf`].
    fn close_dmabuf(&self, _dmabuf: DmaBufInfo) {}
}

/// O(log N) range lookup over a non-overlapping `BTreeMap<base_addr, Entry>`.
pub(crate) fn find_containing_entry<T>(
    map: &std::collections::BTreeMap<u64, T>,
    addr: u64,
    len: u64,
    size_of: impl Fn(&T) -> u64,
) -> Option<(u64, &T)> {
    let (&base, entry) = map.range(..=addr).next_back()?;
    let end = base.checked_add(size_of(entry))?;
    let req_end = addr.checked_add(len)?;
    (req_end <= end).then_some((base, entry))
}

/// Mutable O(log N) range lookup over a non-overlapping `BTreeMap<base_addr, Entry>`.
pub(crate) fn find_containing_entry_mut<T>(
    map: &mut std::collections::BTreeMap<u64, T>,
    addr: u64,
    len: u64,
    size_of: impl Fn(&T) -> u64,
) -> Option<(u64, &mut T)> {
    let (&base, entry) = map.range_mut(..=addr).next_back()?;
    let end = base.checked_add(size_of(entry))?;
    let req_end = addr.checked_add(len)?;
    (req_end <= end).then_some((base, entry))
}
