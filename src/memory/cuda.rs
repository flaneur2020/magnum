//! Dynamic CUDA Driver API (`libcuda.so.1`) loader and GPU VRAM [`MemorySpace`].
//!
//! Loads `libcuda.so.1` via [`crate::dynlib::DynLib`] at runtime so `magnum`
//! compiles cleanly without requiring the CUDA Toolkit at build time.

use std::collections::BTreeMap;
use std::os::raw::{c_int, c_uint, c_void};
use std::sync::{Arc, Mutex, RwLock};

use crate::dynlib::DynLib;
use crate::error::{MagnumError, Result};
use crate::memory::{
    find_containing_entry, find_containing_entry_mut, DmaBufInfo, MemorySpace,
};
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
type FnCuMemcpyDtoD = unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult;
type FnCuPointerSetAttribute =
    unsafe extern "C" fn(*const c_void, c_uint, CuDevicePtr) -> CuResult;
type FnCuMemGetHandleForAddressRange =
    unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, c_int, u64) -> CuResult;

/// Dynamically loaded CUDA Driver API (`libcuda.so.1`) symbol table.
pub struct CudaLoader {
    _lib: DynLib,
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
    cu_memcpy_dtod: FnCuMemcpyDtoD,
    cu_pointer_set_attribute: FnCuPointerSetAttribute,
    cu_mem_get_handle_for_address_range: Option<FnCuMemGetHandleForAddressRange>,
}

impl CudaLoader {
    pub fn load() -> Result<Arc<Self>> {
        let lib = DynLib::open(&["libcuda.so.1", "libcuda.so"])?;
        unsafe {
            let cu_init: FnCuInit = lib.symbol("cuInit")?;
            let rc = cu_init(0);
            if rc != CUDA_SUCCESS {
                return Err(MagnumError::Transport(format!("cuInit failed with {rc}")));
            }
            let cu_device_get_count = lib.symbol("cuDeviceGetCount")?;
            let cu_device_get = lib.symbol("cuDeviceGet")?;
            let cu_device_get_attribute = lib.symbol("cuDeviceGetAttribute")?;
            let cu_device_primary_ctx_retain = lib.symbol("cuDevicePrimaryCtxRetain")?;
            let cu_device_primary_ctx_release = lib.symbol("cuDevicePrimaryCtxRelease")?;
            let cu_ctx_set_current = lib.symbol("cuCtxSetCurrent")?;
            let cu_mem_alloc = lib.symbol("cuMemAlloc_v2")?;
            let cu_mem_free = lib.symbol("cuMemFree_v2")?;
            let cu_memcpy_htod = lib.symbol("cuMemcpyHtoD_v2")?;
            let cu_memcpy_dtoh = lib.symbol("cuMemcpyDtoH_v2")?;
            let cu_memcpy_dtod = lib.symbol("cuMemcpyDtoD_v2")?;
            let cu_pointer_set_attribute = lib.symbol("cuPointerSetAttribute")?;
            let cu_mem_get_handle_for_address_range =
                lib.optional_symbol("cuMemGetHandleForAddressRange");

            Ok(Arc::new(Self {
                _lib: lib,
                cu_device_get_count,
                cu_device_get,
                cu_device_get_attribute,
                cu_device_primary_ctx_retain,
                cu_device_primary_ctx_release,
                cu_ctx_set_current,
                cu_mem_alloc,
                cu_mem_free,
                cu_memcpy_htod,
                cu_memcpy_dtoh,
                cu_memcpy_dtod,
                cu_pointer_set_attribute,
                cu_mem_get_handle_for_address_range,
            }))
        }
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
        let Ok(ord) = c_int::try_from(ordinal) else {
            return false;
        };
        let mut dev: CuDevice = 0;
        if unsafe { (self.cu_device_get)(&mut dev, ord) } != CUDA_SUCCESS {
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

enum CudaOrHostAlloc {
    Host { buf: Box<[u8]>, logical_len: usize },
    Cuda { device_id: usize, len: usize },
}

impl CudaOrHostAlloc {
    fn len_u64(&self) -> u64 {
        match self {
            CudaOrHostAlloc::Host { logical_len, .. } => *logical_len as u64,
            CudaOrHostAlloc::Cuda { len, .. } => *len as u64,
        }
    }
}

/// Lifetime-bound handle proving that `allocs` is read-locked for the entire
/// duration of a raw-pointer CUDA or host memory operation, preventing concurrent
/// [`CudaMemorySpace::free`] from causing a use-after-free.
struct PinnedCopyLock<'a> {
    _guard: std::sync::RwLockReadGuard<'a, BTreeMap<u64, CudaOrHostAlloc>>,
    src_dev: Option<usize>,
    dst_dev: Option<usize>,
}

struct RawCtx(*mut c_void);
unsafe impl Send for RawCtx {}
unsafe impl Sync for RawCtx {}

/// Real CUDA VRAM + host [`MemorySpace`] backed by [`CudaLoader`] with O(log N) lookups
/// and zero-temp-allocation `copy_between` (direct H2D/D2H/D2D).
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
        let ctx_ptr = {
            let mut ctxs = self.contexts.lock().unwrap();
            if let Some((_, raw)) = ctxs.get(&device_id) {
                raw.0
            } else {
                let dev_ord = c_int::try_from(device_id).map_err(|_| {
                    MagnumError::NotFound(format!("CUDA device ordinal out of range: {device_id}"))
                })?;
                let mut dev: CuDevice = 0;
                let rc = unsafe { (self.loader.cu_device_get)(&mut dev, dev_ord) };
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
            }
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
        self.allocs.write().unwrap().insert(
            addr,
            CudaOrHostAlloc::Host {
                buf,
                logical_len: size,
            },
        );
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
    /// Validate both `[src_addr, src_addr + len)` and `[dst_addr, dst_addr + len)`
    /// while returning a lifetime-bound [`PinnedCopyLock`] that keeps `allocs` read-locked
    /// until the copy completes.
    fn pin_copy_regions(&self, src_addr: u64, dst_addr: u64, len: usize) -> Result<PinnedCopyLock<'_>> {
        let len_u64 = len as u64;
        let guard = self.allocs.read().unwrap();
        let (_, src_entry) =
            find_containing_entry(&guard, src_addr, len_u64, CudaOrHostAlloc::len_u64)
                .ok_or_else(|| {
                    MagnumError::NotFound(format!(
                        "source buffer out of bounds: addr={src_addr:#x}, len={len}"
                    ))
                })?;
        let (_, dst_entry) =
            find_containing_entry(&guard, dst_addr, len_u64, CudaOrHostAlloc::len_u64)
                .ok_or_else(|| {
                    MagnumError::NotFound(format!(
                        "destination buffer out of bounds: addr={dst_addr:#x}, len={len}"
                    ))
                })?;
        let src_dev = match src_entry {
            CudaOrHostAlloc::Cuda { device_id, .. } => Some(*device_id),
            CudaOrHostAlloc::Host { .. } => None,
        };
        let dst_dev = match dst_entry {
            CudaOrHostAlloc::Cuda { device_id, .. } => Some(*device_id),
            CudaOrHostAlloc::Host { .. } => None,
        };
        Ok(PinnedCopyLock {
            _guard: guard,
            src_dev,
            dst_dev,
        })
    }
}

impl Drop for CudaMemorySpace {
    fn drop(&mut self) {
        let allocs = std::mem::take(&mut *self.allocs.write().unwrap_or_else(|e| e.into_inner()));
        for (addr, entry) in allocs {
            if let CudaOrHostAlloc::Cuda { device_id, .. } = entry {
                if self.set_device_ctx(device_id).is_ok() {
                    unsafe {
                        (self.loader.cu_mem_free)(addr);
                    }
                }
            }
        }
        let ctxs = std::mem::take(&mut *self.contexts.lock().unwrap_or_else(|e| e.into_inner()));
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
        let mut allocs = self.allocs.write().unwrap();
        let device_id_opt = match allocs.get(&addr) {
            Some(CudaOrHostAlloc::Cuda { device_id, .. }) => Some(*device_id),
            Some(CudaOrHostAlloc::Host { .. }) => None,
            None => return Err(MagnumError::NotFound(format!("buffer at {addr:#x}"))),
        };
        if let Some(device_id) = device_id_opt {
            // Free VRAM BEFORE removing metadata so a failed `cuMemFree_v2` never leaks VRAM.
            self.set_device_ctx(device_id)?;
            let rc = unsafe { (self.loader.cu_mem_free)(addr) };
            if rc != CUDA_SUCCESS {
                return Err(MagnumError::Transport(format!("cuMemFree_v2 failed: {rc}")));
            }
        }
        allocs.remove(&addr);
        Ok(())
    }

    fn write(&self, addr: u64, offset: usize, data: &[u8]) -> Result<()> {
        let len = data.len();
        let total_len = (offset as u64)
            .checked_add(len as u64)
            .ok_or_else(|| MagnumError::InvalidArgument("write offset + length overflow".into()))?;
        let target = addr
            .checked_add(offset as u64)
            .ok_or_else(|| MagnumError::InvalidArgument("write address + offset overflow".into()))?;
        // Fast path for CUDA device writes: hold `allocs.read()` across `cuMemcpyHtoD_v2`
        // so concurrent `free()` cannot UAF the device pointer (lock order: allocs -> contexts).
        {
            let allocs = self.allocs.read().unwrap();
            let Some((_, entry)) =
                find_containing_entry(&allocs, addr, total_len, CudaOrHostAlloc::len_u64)
            else {
                return Err(MagnumError::NotFound(format!(
                    "buffer out of bounds: addr={addr:#x}, offset={offset}, len={len}"
                )));
            };
            if len == 0 {
                return Ok(());
            }
            if let CudaOrHostAlloc::Cuda { device_id, .. } = entry {
                self.set_device_ctx(*device_id)?;
                let rc = unsafe {
                    (self.loader.cu_memcpy_htod)(target, data.as_ptr() as *const c_void, len)
                };
                if rc != CUDA_SUCCESS {
                    return Err(MagnumError::Transport(format!(
                        "cuMemcpyHtoD_v2 failed: {rc}"
                    )));
                }
                return Ok(());
            }
        }

        let mut allocs = self.allocs.write().unwrap();
        let Some((base, entry)) =
            find_containing_entry_mut(&mut allocs, addr, total_len, CudaOrHostAlloc::len_u64)
        else {
            return Err(MagnumError::NotFound(format!(
                "buffer out of bounds: addr={addr:#x}, offset={offset}, len={len}"
            )));
        };
        match entry {
            CudaOrHostAlloc::Host { buf, .. } => {
                let off = (addr - base) as usize + offset;
                buf[off..off + len].copy_from_slice(data);
                Ok(())
            }
            CudaOrHostAlloc::Cuda { device_id, .. } => {
                self.set_device_ctx(*device_id)?;
                let rc = unsafe {
                    (self.loader.cu_memcpy_htod)(target, data.as_ptr() as *const c_void, len)
                };
                if rc != CUDA_SUCCESS {
                    return Err(MagnumError::Transport(format!(
                        "cuMemcpyHtoD_v2 failed: {rc}"
                    )));
                }
                Ok(())
            }
        }
    }

    fn read(&self, addr: u64, offset: usize, len: usize) -> Result<Vec<u8>> {
        let total_len = (offset as u64)
            .checked_add(len as u64)
            .ok_or_else(|| MagnumError::InvalidArgument("read offset + length overflow".into()))?;
        let target = addr
            .checked_add(offset as u64)
            .ok_or_else(|| MagnumError::InvalidArgument("read address + offset overflow".into()))?;
        let allocs = self.allocs.read().unwrap();
        let Some((base, entry)) =
            find_containing_entry(&allocs, addr, total_len, CudaOrHostAlloc::len_u64)
        else {
            return Err(MagnumError::NotFound(format!(
                "buffer out of bounds: addr={addr:#x}, offset={offset}, len={len}"
            )));
        };
        if len == 0 {
            return Ok(Vec::new());
        }
        match entry {
            CudaOrHostAlloc::Host { buf, .. } => {
                let off = (addr - base) as usize + offset;
                Ok(buf[off..off + len].to_vec())
            }
            CudaOrHostAlloc::Cuda { device_id, .. } => {
                // Keep `allocs` read-locked across `cuMemcpyDtoH_v2` to prevent concurrent `free()` UAF.
                self.set_device_ctx(*device_id)?;
                let mut out = vec![0u8; len];
                let rc = unsafe {
                    (self.loader.cu_memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, target, len)
                };
                if rc != CUDA_SUCCESS {
                    return Err(MagnumError::Transport(format!(
                        "cuMemcpyDtoH_v2 failed: {rc}"
                    )));
                }
                Ok(out)
            }
        }
    }

    /// Direct D2H / H2D / D2D / H2H copy without intermediate heap allocations.
    ///
    /// Holds [`PinnedCopyLock`] (`allocs.read()`) or exclusive `allocs.write()` (whenever
    /// mutating host memory) for the entire copy duration so concurrent `free()` or readers
    /// cannot cause UAF or data races.
    fn copy_between(&self, src_addr: u64, dst_addr: u64, len: usize) -> Result<()> {
        let len_u64 = len as u64;
        loop {
            let pinned = self.pin_copy_regions(src_addr, dst_addr, len)?;
            if len == 0 || src_addr == dst_addr {
                return Ok(());
            }

            match (pinned.src_dev, pinned.dst_dev) {
                (None, Some(dev)) => {
                    self.set_device_ctx(dev)?;
                    let rc = unsafe {
                        (self.loader.cu_memcpy_htod)(dst_addr, src_addr as *const c_void, len)
                    };
                    if rc != CUDA_SUCCESS {
                        return Err(MagnumError::Transport(format!(
                            "cuMemcpyHtoD_v2 failed: {rc}"
                        )));
                    }
                    return Ok(());
                }
                (Some(src_dev), Some(dst_dev)) => {
                    let overlaps = src_addr < dst_addr.saturating_add(len_u64)
                        && dst_addr < src_addr.saturating_add(len_u64);
                    if src_dev == dst_dev && !overlaps {
                        self.set_device_ctx(src_dev)?;
                        let rc =
                            unsafe { (self.loader.cu_memcpy_dtod)(dst_addr, src_addr, len) };
                        if rc != CUDA_SUCCESS {
                            return Err(MagnumError::Transport(format!(
                                "cuMemcpyDtoD_v2 failed: {rc}"
                            )));
                        }
                        return Ok(());
                    }
                    // Cross-device or overlapping same-device D2D copy: stage via host bounce
                    // buffer to guarantee exact `memmove` and cross-context semantics.
                    let mut bounce = vec![0u8; len];
                    self.set_device_ctx(src_dev)?;
                    let rc1 = unsafe {
                        (self.loader.cu_memcpy_dtoh)(
                            bounce.as_mut_ptr() as *mut c_void,
                            src_addr,
                            len,
                        )
                    };
                    if rc1 != CUDA_SUCCESS {
                        return Err(MagnumError::Transport(format!(
                            "D2D bounce D2H stage failed: {rc1}"
                        )));
                    }
                    self.set_device_ctx(dst_dev)?;
                    let rc2 = unsafe {
                        (self.loader.cu_memcpy_htod)(
                            dst_addr,
                            bounce.as_ptr() as *const c_void,
                            len,
                        )
                    };
                    if rc2 != CUDA_SUCCESS {
                        return Err(MagnumError::Transport(format!(
                            "D2D bounce H2D stage failed: {rc2}"
                        )));
                    }
                    return Ok(());
                }
                (Some(_), None) | (None, None) => {
                    // Upgrade from read lock to exclusive write lock before mutating host memory
                    // so concurrent readers cannot observe a data race (UB). If either buffer
                    // changed domain across the lock upgrade, retry the dispatch loop cleanly.
                    drop(pinned);
                    let mut allocs = self.allocs.write().unwrap();
                    let src_kind = match find_containing_entry(
                        &allocs,
                        src_addr,
                        len_u64,
                        CudaOrHostAlloc::len_u64,
                    ) {
                        Some((base, CudaOrHostAlloc::Host { buf, .. })) => {
                            let off = (src_addr - base) as usize;
                            Ok(Some(buf[off..off + len].to_vec()))
                        }
                        Some((_, CudaOrHostAlloc::Cuda { device_id, .. })) => Err(*device_id),
                        None => {
                            return Err(MagnumError::NotFound(format!(
                                "source buffer out of bounds: addr={src_addr:#x}, len={len}"
                            )));
                        }
                    };
                    let (dst_base, dst_entry) = find_containing_entry_mut(
                        &mut allocs,
                        dst_addr,
                        len_u64,
                        CudaOrHostAlloc::len_u64,
                    )
                    .ok_or_else(|| {
                        MagnumError::NotFound(format!(
                            "destination buffer out of bounds: addr={dst_addr:#x}, len={len}"
                        ))
                    })?;
                    let CudaOrHostAlloc::Host { buf, .. } = dst_entry else {
                        // Destination was reallocated as CUDA across lock upgrade; retry.
                        continue;
                    };
                    let dst_off = (dst_addr - dst_base) as usize;
                    match src_kind {
                        Ok(Some(src_data)) => {
                            buf[dst_off..dst_off + len].copy_from_slice(&src_data);
                            return Ok(());
                        }
                        Ok(None) => unreachable!(),
                        Err(src_dev) => {
                            self.set_device_ctx(src_dev)?;
                            let rc = unsafe {
                                (self.loader.cu_memcpy_dtoh)(
                                    buf[dst_off..dst_off + len].as_mut_ptr() as *mut c_void,
                                    src_addr,
                                    len,
                                )
                            };
                            if rc != CUDA_SUCCESS {
                                return Err(MagnumError::Transport(format!(
                                    "cuMemcpyDtoH_v2 failed: {rc}"
                                )));
                            }
                            return Ok(());
                        }
                    }
                }
            }
        }
    }

    fn contains(&self, addr: u64, len: u64) -> bool {
        let allocs = self.allocs.read().unwrap();
        find_containing_entry(&allocs, addr, len, CudaOrHostAlloc::len_u64).is_some()
    }

    fn mem_type_of(&self, addr: u64, len: u64) -> Option<MemType> {
        let allocs = self.allocs.read().unwrap();
        find_containing_entry(&allocs, addr, len, CudaOrHostAlloc::len_u64).map(|(_, e)| match e {
            CudaOrHostAlloc::Host { .. } => MemType::Host,
            CudaOrHostAlloc::Cuda { .. } => MemType::Cuda,
        })
    }

    fn device_id_of(&self, addr: u64, len: u64) -> Option<usize> {
        let allocs = self.allocs.read().unwrap();
        find_containing_entry(&allocs, addr, len, CudaOrHostAlloc::len_u64).map(|(_, e)| match e {
            CudaOrHostAlloc::Host { .. } => 0,
            CudaOrHostAlloc::Cuda { device_id, .. } => *device_id,
        })
    }

    fn export_dmabuf(&self, addr: u64, len: u64) -> Result<Option<DmaBufInfo>> {
        let Some(export_fn) = self.loader.cu_mem_get_handle_for_address_range else {
            return Ok(None);
        };
        let allocs = self.allocs.read().unwrap();
        let Some((_, CudaOrHostAlloc::Cuda { device_id, .. })) =
            find_containing_entry(&allocs, addr, len, CudaOrHostAlloc::len_u64)
        else {
            return Ok(None);
        };
        if !self.loader.device_supports_dmabuf(*device_id) {
            return Ok(None);
        }
        self.set_device_ctx(*device_id)?;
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
