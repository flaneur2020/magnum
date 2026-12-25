//! Host and GPU memory space abstractions, decoupled from [`crate::backend::RdmaBackend`].
//!
//! Keeping buffer allocation, H2D/D2H transfers, and Linux DMA-BUF export in
//! `MemorySpace` allows `magnum` to support both simulated GPU/GDR fabrics and
//! real CUDA VRAM (`cuda` feature via dynamic `libcuda.so.1` loading) without
//! leaking memory-representation details into the RDMA verbs trait.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use crate::error::{MagnumError, Result};
use crate::topology::{location_mem_type, MemType};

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

struct SimBuffer {
    data: Vec<u8>,
    mem_type: MemType,
    device_id: usize,
}

/// Safe in-memory host & simulated-GPU buffer pool used by [`crate::backend::sim::SimRdmaBackend`].
///
/// Tracks per-buffer [`MemType`] (`Host`, `Cuda`, `Rocm`, `Ascend`), device ordinal,
/// and optional simulated DMA-BUF export so GPU/GDR and staging fallback paths can be
/// exercised deterministically on any machine.
pub struct SimMemorySpace {
    buffers: RwLock<BTreeMap<u64, SimBuffer>>,
    next_page: Arc<AtomicU64>,
    dmabuf_enabled: AtomicBool,
    next_sim_fd: AtomicI32,
}

impl Default for SimMemorySpace {
    fn default() -> Self {
        Self {
            buffers: RwLock::new(BTreeMap::new()),
            next_page: Arc::new(AtomicU64::new(1)),
            dmabuf_enabled: AtomicBool::new(true),
            next_sim_fd: AtomicI32::new(1000),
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
        })
    }

    pub fn new() -> Arc<Self> {
        Self::with_page_allocator(Arc::new(AtomicU64::new(1)))
    }

    /// Enable or disable simulated DMA-BUF export for device buffers (default: enabled).
    pub fn set_dmabuf_enabled(&self, enabled: bool) {
        self.dmabuf_enabled.store(enabled, Ordering::SeqCst);
    }

    /// Read a byte range directly (used by [`crate::backend::sim::SimRdmaFabric`] during RDMA copy).
    pub(crate) fn copy_out(&self, addr: u64, len: usize) -> Result<Vec<u8>> {
        let bufs = self.buffers.read().unwrap();
        for (&base, buf) in bufs.iter() {
            let end = base + buf.data.len() as u64;
            if addr >= base && addr + len as u64 <= end {
                let off = (addr - base) as usize;
                return Ok(buf.data[off..off + len].to_vec());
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
        for (&base, buf) in bufs.iter_mut() {
            let end = base + buf.data.len() as u64;
            if addr >= base && addr + len as u64 <= end {
                let off = (addr - base) as usize;
                buf.data[off..off + len].copy_from_slice(data);
                return Ok(());
            }
        }
        Err(MagnumError::NotFound(format!(
            "buffer out of bounds: addr={addr:#x}, len={len}"
        )))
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
        self.copy_in(addr + offset as u64, data)
    }

    fn read(&self, addr: u64, offset: usize, len: usize) -> Result<Vec<u8>> {
        self.copy_out(addr + offset as u64, len)
    }

    fn contains(&self, addr: u64, len: u64) -> bool {
        let bufs = self.buffers.read().unwrap();
        bufs.iter().any(|(&base, buf)| {
            let end = base + buf.data.len() as u64;
            addr >= base && addr.checked_add(len).map(|e| e <= end).unwrap_or(false)
        })
    }

    fn mem_type_of(&self, addr: u64, len: u64) -> Option<MemType> {
        let bufs = self.buffers.read().unwrap();
        bufs.iter().find_map(|(&base, buf)| {
            let end = base + buf.data.len() as u64;
            if addr >= base && addr.checked_add(len).map(|e| e <= end).unwrap_or(false) {
                Some(buf.mem_type)
            } else {
                None
            }
        })
    }

    fn device_id_of(&self, addr: u64, len: u64) -> Option<usize> {
        let bufs = self.buffers.read().unwrap();
        bufs.iter().find_map(|(&base, buf)| {
            let end = base + buf.data.len() as u64;
            if addr >= base && addr.checked_add(len).map(|e| e <= end).unwrap_or(false) {
                Some(buf.device_id)
            } else {
                None
            }
        })
    }

    fn export_dmabuf(&self, addr: u64, len: u64) -> Result<Option<DmaBufInfo>> {
        if !self.dmabuf_enabled.load(Ordering::SeqCst) {
            return Ok(None);
        }
        let bufs = self.buffers.read().unwrap();
        for (&base, buf) in bufs.iter() {
            let end = base + buf.data.len() as u64;
            if addr >= base && addr.checked_add(len).map(|e| e <= end).unwrap_or(false) {
                if !buf.mem_type.is_device() {
                    return Ok(None);
                }
                let fd = self.next_sim_fd.fetch_add(1, Ordering::SeqCst);
                return Ok(Some(DmaBufInfo {
                    fd,
                    offset: addr - base,
                    size: len,
                }));
            }
        }
        Err(MagnumError::NotFound(format!(
            "buffer out of bounds: addr={addr:#x}, len={len}"
        )))
    }
}

/// Dynamic CUDA Driver API (`libcuda.so.1`) loader and GPU VRAM [`MemorySpace`].
///
/// Loads `libcuda.so.1` via `dlopen`/`dlsym` at runtime so `magnum` compiles
/// cleanly without requiring the CUDA Toolkit at build time. Supports:
/// - `cuMemAlloc_v2` / `cuMemFree_v2` on specific GPU ordinals (`"cuda:N"`)
/// - `CU_POINTER_ATTRIBUTE_SYNC_MEMOPS` (required for GPUDirect RDMA coherence)
/// - `cuMemcpyHtoD_v2` / `cuMemcpyDtoH_v2` for host <-> VRAM access & staging
/// - `cuMemGetHandleForAddressRange` (`CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD`) for
///   Linux DMA-BUF GPUDirect RDMA (`ibv_reg_dmabuf_mr`)
#[cfg(feature = "cuda")]
pub mod cuda {
    use std::collections::BTreeMap;
    use std::ffi::CString;
    use std::os::raw::{c_int, c_uint, c_void};
    use std::sync::{Arc, Mutex, RwLock};

    use crate::error::{MagnumError, Result};
    use crate::memory::{DmaBufInfo, MemorySpace};
    use crate::topology::{location_mem_type, MemType};

    type CuResult = c_int;
    type CuDevice = c_int;
    type CuDevicePtr = u64;

    const CUDA_SUCCESS: CuResult = 0;
    const CU_POINTER_ATTRIBUTE_SYNC_MEMOPS: c_uint = 6;
    const CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED: c_int = 124;
    const CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD: c_int = 0x1;

    type FnCuInit = unsafe extern "C" fn(c_uint) -> CuResult;
    type FnCuDeviceGetCount = unsafe extern "C" fn(*mut c_int) -> CuResult;
    type FnCuDeviceGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
    type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult;
    type FnCuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut *mut c_void, CuDevice) -> CuResult;
    type FnCuDevicePrimaryCtxRelease = unsafe extern "C" fn(CuDevice) -> CuResult;
    type FnCuCtxSetCurrent = unsafe extern "C" fn(*mut c_void) -> CuResult;
    type FnCuMemAlloc = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
    type FnCuMemFree = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
    type FnCuMemcpyHtoD = unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
    type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
    type FnCuPointerSetAttribute =
        unsafe extern "C" fn(*const c_void, c_uint, CuDevicePtr) -> CuResult;
    type FnCuMemGetHandleForAddressRange =
        unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, c_int, u64) -> CuResult;

    /// Dynamically loaded CUDA Driver API (`libcuda.so.1`) symbol table.
    pub struct CudaLoader {
        handle: *mut c_void,
        cu_init: FnCuInit,
        cu_device_get_count: FnCuDeviceGetCount,
        cu_device_get: FnCuDeviceGet,
        cu_device_get_attribute: FnCuDeviceGetAttribute,
        cu_device_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
        cu_device_primary_ctx_release: FnCuDevicePrimaryCtxRelease,
        cu_ctx_set_current: FnCuCtxSetCurrent,
        cu_mem_alloc: FnCuMemAlloc,
        cu_mem_free: FnCuMemFree,
        cu_memcpy_htod: FnCuMemcpyHtoD,
        cu_memcpy_dtoh: FnCuMemcpyDtoH,
        cu_pointer_set_attribute: FnCuPointerSetAttribute,
        cu_mem_get_handle_for_address_range: Option<FnCuMemGetHandleForAddressRange>,
    }

    unsafe impl Send for CudaLoader {}
    unsafe impl Sync for CudaLoader {}

    impl CudaLoader {
        pub fn load() -> Result<Arc<Self>> {
            let mut handle = std::ptr::null_mut();
            for lib in ["libcuda.so.1", "libcuda.so"] {
                let cname = CString::new(lib).unwrap();
                handle = unsafe { libc::dlopen(cname.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
                if !handle.is_null() {
                    break;
                }
            }
            if handle.is_null() {
                return Err(MagnumError::Transport(
                    "failed to dlopen libcuda.so.1".into(),
                ));
            }

            unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T> {
                let cname = CString::new(name).unwrap();
                let ptr = libc::dlsym(handle, cname.as_ptr());
                if ptr.is_null() {
                    return Err(MagnumError::Transport(format!(
                        "missing symbol {name} in libcuda"
                    )));
                }
                Ok(std::mem::transmute_copy(&ptr))
            }

            unsafe fn load_opt_sym<T>(handle: *mut c_void, name: &str) -> Option<T> {
                let cname = CString::new(name).unwrap();
                let ptr = libc::dlsym(handle, cname.as_ptr());
                if ptr.is_null() {
                    None
                } else {
                    Some(std::mem::transmute_copy(&ptr))
                }
            }

            let loader = unsafe {
                let cu_init: FnCuInit = load_sym(handle, "cuInit")?;
                let rc = cu_init(0);
                if rc != CUDA_SUCCESS {
                    libc::dlclose(handle);
                    return Err(MagnumError::Transport(format!("cuInit failed with {rc}")));
                }
                Self {
                    handle,
                    cu_init,
                    cu_device_get_count: load_sym(handle, "cuDeviceGetCount")?,
                    cu_device_get: load_sym(handle, "cuDeviceGet")?,
                    cu_device_get_attribute: load_sym(handle, "cuDeviceGetAttribute")?,
                    cu_device_primary_ctx_retain: load_sym(handle, "cuDevicePrimaryCtxRetain")?,
                    cu_device_primary_ctx_release: load_sym(handle, "cuDevicePrimaryCtxRelease")?,
                    cu_ctx_set_current: load_sym(handle, "cuCtxSetCurrent")?,
                    cu_mem_alloc: load_sym(handle, "cuMemAlloc_v2")?,
                    cu_mem_free: load_sym(handle, "cuMemFree_v2")?,
                    cu_memcpy_htod: load_sym(handle, "cuMemcpyHtoD_v2")?,
                    cu_memcpy_dtoh: load_sym(handle, "cuMemcpyDtoH_v2")?,
                    cu_pointer_set_attribute: load_sym(handle, "cuPointerSetAttribute")?,
                    cu_mem_get_handle_for_address_range: load_opt_sym(
                        handle,
                        "cuMemGetHandleForAddressRange",
                    ),
                }
            };
            let _ = loader.cu_init;
            Ok(Arc::new(loader))
        }

        pub fn device_count(&self) -> Result<usize> {
            let mut count: c_int = 0;
            let rc = unsafe { (self.cu_device_get_count)(&mut count) };
            if rc != CUDA_SUCCESS {
                return Err(MagnumError::Transport(format!(
                    "cuDeviceGetCount failed: {rc}"
                )));
            }
            Ok(count.max(0) as usize)
        }

        pub fn device_supports_dmabuf(&self, ordinal: usize) -> bool {
            if self.cu_mem_get_handle_for_address_range.is_none() {
                return false;
            }
            let mut dev: CuDevice = 0;
            if unsafe { (self.cu_device_get)(&mut dev, ordinal as c_int) } != CUDA_SUCCESS {
                return false;
            }
            let mut supported: c_int = 0;
            let rc = unsafe {
                (self.cu_device_get_attribute)(
                    &mut supported,
                    CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED,
                    dev,
                )
            };
            rc == CUDA_SUCCESS && supported != 0
        }
    }

    impl Drop for CudaLoader {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    libc::dlclose(self.handle);
                }
            }
        }
    }

    enum CudaOrHostAlloc {
        Host(Box<[u8]>),
        Cuda { device_id: usize, len: usize },
    }

    struct RawCtx(*mut c_void);
    unsafe impl Send for RawCtx {}
    unsafe impl Sync for RawCtx {}

    /// Real CUDA VRAM + host [`MemorySpace`] backed by [`CudaLoader`].
    pub struct CudaMemorySpace {
        loader: Arc<CudaLoader>,
        contexts: Mutex<BTreeMap<usize, (CuDevice, RawCtx)>>,
        allocs: RwLock<BTreeMap<u64, CudaOrHostAlloc>>,
    }

    impl CudaMemorySpace {
        pub fn new(loader: Arc<CudaLoader>) -> Arc<Self> {
            Arc::new(Self {
                loader,
                contexts: Mutex::new(BTreeMap::new()),
                allocs: RwLock::new(BTreeMap::new()),
            })
        }

        fn set_device_ctx(&self, device_id: usize) -> Result<()> {
            let mut ctxs = self.contexts.lock().unwrap();
            let ctx_ptr = if let Some((_, raw)) = ctxs.get(&device_id) {
                raw.0
            } else {
                let mut dev: CuDevice = 0;
                let rc = unsafe { (self.loader.cu_device_get)(&mut dev, device_id as c_int) };
                if rc != CUDA_SUCCESS {
                    return Err(MagnumError::NotFound(format!(
                        "CUDA device {device_id} not found (rc={rc})"
                    )));
                }
                let mut ctx: *mut c_void = std::ptr::null_mut();
                let rc = unsafe { (self.loader.cu_device_primary_ctx_retain)(&mut ctx, dev) };
                if rc != CUDA_SUCCESS {
                    return Err(MagnumError::Transport(format!(
                        "cuDevicePrimaryCtxRetain({device_id}) failed: {rc}"
                    )));
                }
                ctxs.insert(device_id, (dev, RawCtx(ctx)));
                ctx
            };
            let rc = unsafe { (self.loader.cu_ctx_set_current)(ctx_ptr) };
            if rc != CUDA_SUCCESS {
                return Err(MagnumError::Transport(format!(
                    "cuCtxSetCurrent({device_id}) failed: {rc}"
                )));
            }
            Ok(())
        }

        fn alloc_host(&self, size: usize) -> Result<u64> {
            let buf = vec![0u8; size.max(1)].into_boxed_slice();
            let addr = buf.as_ptr() as u64;
            self.allocs
                .write()
                .unwrap()
                .insert(addr, CudaOrHostAlloc::Host(buf));
            Ok(addr)
        }

        fn alloc_cuda(&self, size: usize, device_id: usize) -> Result<u64> {
            self.set_device_ctx(device_id)?;
            let alloc_len = size.max(1);
            let mut dptr: CuDevicePtr = 0;
            let rc = unsafe { (self.loader.cu_mem_alloc)(&mut dptr, alloc_len) };
            if rc != CUDA_SUCCESS {
                return Err(MagnumError::Transport(format!(
                    "cuMemAlloc_v2({alloc_len}) on cuda:{device_id} failed: {rc}"
                )));
            }
            // Enable SYNC_MEMOPS so GPUDirect RDMA reads/writes observe prior GPU writes
            let enable: c_uint = 1;
            let _ = unsafe {
                (self.loader.cu_pointer_set_attribute)(
                    &enable as *const c_uint as *const c_void,
                    CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
                    dptr,
                )
            };
            self.allocs
                .write()
                .unwrap()
                .insert(dptr, CudaOrHostAlloc::Cuda { device_id, len: size });
            Ok(dptr)
        }
    }

    impl Drop for CudaMemorySpace {
        fn drop(&mut self) {
            let allocs = std::mem::take(&mut *self.allocs.write().unwrap());
            for (addr, entry) in allocs {
                if let CudaOrHostAlloc::Cuda { device_id, .. } = entry {
                    if self.set_device_ctx(device_id).is_ok() {
                        unsafe {
                            (self.loader.cu_mem_free)(addr);
                        }
                    }
                }
            }
            let ctxs = std::mem::take(&mut *self.contexts.lock().unwrap());
            for (_, (dev, _)) in ctxs {
                unsafe {
                    (self.loader.cu_device_primary_ctx_release)(dev);
                }
            }
        }
    }

    impl MemorySpace for CudaMemorySpace {
        fn allocate(&self, size: usize) -> Result<u64> {
            self.alloc_host(size)
        }

        fn allocate_at(&self, size: usize, location: &str) -> Result<u64> {
            let (mem_type, device_id) = location_mem_type(location);
            match mem_type {
                MemType::Cuda => self.alloc_cuda(size, device_id),
                _ => self.alloc_host(size),
            }
        }

        fn free(&self, addr: u64) -> Result<()> {
            let entry = self
                .allocs
                .write()
                .unwrap()
                .remove(&addr)
                .ok_or_else(|| MagnumError::NotFound(format!("buffer at {addr:#x}")))?;
            if let CudaOrHostAlloc::Cuda { device_id, .. } = entry {
                self.set_device_ctx(device_id)?;
                let rc = unsafe { (self.loader.cu_mem_free)(addr) };
                if rc != CUDA_SUCCESS {
                    return Err(MagnumError::Transport(format!("cuMemFree_v2 failed: {rc}")));
                }
            }
            Ok(())
        }

        fn write(&self, addr: u64, offset: usize, data: &[u8]) -> Result<()> {
            let target = addr + offset as u64;
            let len = data.len();
            let mut allocs = self.allocs.write().unwrap();
            for (&base, entry) in allocs.iter_mut() {
                match entry {
                    CudaOrHostAlloc::Host(buf) => {
                        let end = base + buf.len() as u64;
                        if target >= base && target + len as u64 <= end {
                            let off = (target - base) as usize;
                            buf[off..off + len].copy_from_slice(data);
                            return Ok(());
                        }
                    }
                    CudaOrHostAlloc::Cuda {
                        device_id,
                        len: alloc_len,
                    } => {
                        let end = base + *alloc_len as u64;
                        if target >= base && target + len as u64 <= end {
                            let dev = *device_id;
                            drop(allocs);
                            self.set_device_ctx(dev)?;
                            let rc = unsafe {
                                (self.loader.cu_memcpy_htod)(
                                    target,
                                    data.as_ptr() as *const c_void,
                                    len,
                                )
                            };
                            if rc != CUDA_SUCCESS {
                                return Err(MagnumError::Transport(format!(
                                    "cuMemcpyHtoD_v2 failed: {rc}"
                                )));
                            }
                            return Ok(());
                        }
                    }
                }
            }
            Err(MagnumError::NotFound(format!(
                "buffer out of bounds: addr={target:#x}, len={len}"
            )))
        }

        fn read(&self, addr: u64, offset: usize, len: usize) -> Result<Vec<u8>> {
            let target = addr + offset as u64;
            let allocs = self.allocs.read().unwrap();
            for (&base, entry) in allocs.iter() {
                match entry {
                    CudaOrHostAlloc::Host(buf) => {
                        let end = base + buf.len() as u64;
                        if target >= base && target + len as u64 <= end {
                            let off = (target - base) as usize;
                            return Ok(buf[off..off + len].to_vec());
                        }
                    }
                    CudaOrHostAlloc::Cuda {
                        device_id,
                        len: alloc_len,
                    } => {
                        let end = base + *alloc_len as u64;
                        if target >= base && target + len as u64 <= end {
                            let dev = *device_id;
                            drop(allocs);
                            self.set_device_ctx(dev)?;
                            let mut out = vec![0u8; len];
                            let rc = unsafe {
                                (self.loader.cu_memcpy_dtoh)(
                                    out.as_mut_ptr() as *mut c_void,
                                    target,
                                    len,
                                )
                            };
                            if rc != CUDA_SUCCESS {
                                return Err(MagnumError::Transport(format!(
                                    "cuMemcpyDtoH_v2 failed: {rc}"
                                )));
                            }
                            return Ok(out);
                        }
                    }
                }
            }
            Err(MagnumError::NotFound(format!(
                "buffer out of bounds: addr={target:#x}, len={len}"
            )))
        }

        fn contains(&self, addr: u64, len: u64) -> bool {
            let allocs = self.allocs.read().unwrap();
            allocs.iter().any(|(&base, entry)| {
                let size = match entry {
                    CudaOrHostAlloc::Host(b) => b.len() as u64,
                    CudaOrHostAlloc::Cuda { len: l, .. } => *l as u64,
                };
                addr >= base && addr.checked_add(len).map(|e| e <= base + size).unwrap_or(false)
            })
        }

        fn mem_type_of(&self, addr: u64, len: u64) -> Option<MemType> {
            let allocs = self.allocs.read().unwrap();
            allocs.iter().find_map(|(&base, entry)| {
                let (size, mt) = match entry {
                    CudaOrHostAlloc::Host(b) => (b.len() as u64, MemType::Host),
                    CudaOrHostAlloc::Cuda { len: l, .. } => (*l as u64, MemType::Cuda),
                };
                if addr >= base && addr.checked_add(len).map(|e| e <= base + size).unwrap_or(false) {
                    Some(mt)
                } else {
                    None
                }
            })
        }

        fn device_id_of(&self, addr: u64, len: u64) -> Option<usize> {
            let allocs = self.allocs.read().unwrap();
            allocs.iter().find_map(|(&base, entry)| {
                let (size, dev) = match entry {
                    CudaOrHostAlloc::Host(b) => (b.len() as u64, 0),
                    CudaOrHostAlloc::Cuda {
                        device_id,
                        len: l,
                    } => (*l as u64, *device_id),
                };
                if addr >= base && addr.checked_add(len).map(|e| e <= base + size).unwrap_or(false) {
                    Some(dev)
                } else {
                    None
                }
            })
        }

        fn export_dmabuf(&self, addr: u64, len: u64) -> Result<Option<DmaBufInfo>> {
            let Some(export_fn) = self.loader.cu_mem_get_handle_for_address_range else {
                return Ok(None);
            };
            let dev_opt = {
                let allocs = self.allocs.read().unwrap();
                allocs.iter().find_map(|(&base, entry)| match entry {
                    CudaOrHostAlloc::Cuda {
                        device_id,
                        len: alloc_len,
                    } if addr >= base
                        && addr
                            .checked_add(len)
                            .map(|e| e <= base + *alloc_len as u64)
                            .unwrap_or(false) =>
                    {
                        Some(*device_id)
                    }
                    _ => None,
                })
            };
            let Some(device_id) = dev_opt else {
                return Ok(None);
            };
            if !self.loader.device_supports_dmabuf(device_id) {
                return Ok(None);
            }
            self.set_device_ctx(device_id)?;
            let mut fd: c_int = -1;
            let rc = unsafe {
                export_fn(
                    &mut fd as *mut c_int as *mut c_void,
                    addr,
                    len as usize,
                    CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                    0,
                )
            };
            if rc != CUDA_SUCCESS || fd < 0 {
                return Ok(None);
            }
            Ok(Some(DmaBufInfo {
                fd,
                offset: 0,
                size: len,
            }))
        }

        fn close_dmabuf(&self, dmabuf: DmaBufInfo) {
            if dmabuf.fd >= 0 {
                unsafe {
                    libc::close(dmabuf.fd);
                }
            }
        }
    }
}
