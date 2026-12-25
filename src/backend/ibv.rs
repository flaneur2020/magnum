//! Dynamic `libibverbs.so.1` loader with GPUDirect RDMA (`ibv_reg_dmabuf_mr`) support.
//!
//! Loads `libibverbs.so.1` at runtime via [`crate::dynlib::DynLib`] so `magnum`
//! compiles without requiring `infiniband/verbs.h` development headers at build time.

use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_void};

use crate::dynlib::DynLib;
use crate::error::{MagnumError, Result};
use crate::types::Permission;

pub const IBV_ACCESS_LOCAL_WRITE: c_int = 1 << 0;
pub const IBV_ACCESS_REMOTE_WRITE: c_int = 1 << 1;
pub const IBV_ACCESS_REMOTE_READ: c_int = 1 << 2;
/// `IBV_ACCESS_OPTIONAL_FIRST = 1 << 20` in Linux `rdma-core` `<infiniband/verbs.h>`.
pub const IBV_ACCESS_RELAXED_ORDERING: c_int = 1 << 20;

/// Convert [`Permission`] to `libibverbs` MR access flags.
pub fn permission_to_ibv_access(perm: Permission) -> c_int {
    match perm {
        Permission::LocalReadWrite => IBV_ACCESS_LOCAL_WRITE,
        Permission::GlobalReadOnly => IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ,
        Permission::GlobalReadWrite => {
            IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE
        }
    }
}

#[repr(C)]
pub struct IbvDevice {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct IbvContext {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct IbvPd {
    _opaque: [u8; 0],
}

/// ABI-compatible layout of `struct ibv_mr` from `infiniband/verbs.h`.
#[repr(C)]
pub struct IbvMr {
    pub context: *mut IbvContext,
    pub pd: *mut IbvPd,
    pub addr: *mut c_void,
    pub length: usize,
    pub handle: u32,
    pub lkey: u32,
    pub rkey: u32,
}

type FnGetDeviceList = unsafe extern "C" fn(*mut c_int) -> *mut *mut IbvDevice;
type FnFreeDeviceList = unsafe extern "C" fn(*mut *mut IbvDevice);
type FnGetDeviceName = unsafe extern "C" fn(*mut IbvDevice) -> *const c_char;
type FnOpenDevice = unsafe extern "C" fn(*mut IbvDevice) -> *mut IbvContext;
type FnCloseDevice = unsafe extern "C" fn(*mut IbvContext) -> c_int;
type FnAllocPd = unsafe extern "C" fn(*mut IbvContext) -> *mut IbvPd;
type FnDeallocPd = unsafe extern "C" fn(*mut IbvPd) -> c_int;
type FnRegMr = unsafe extern "C" fn(*mut IbvPd, *mut c_void, usize, c_int) -> *mut IbvMr;
type FnRegDmabufMr =
    unsafe extern "C" fn(*mut IbvPd, u64, usize, u64, c_int, c_int) -> *mut IbvMr;
type FnDeregMr = unsafe extern "C" fn(*mut IbvMr) -> c_int;

/// Dynamically loaded `libibverbs.so.1` symbol table (including optional DMA-BUF GDR).
pub struct IbvLoader {
    _lib: DynLib,
    ibv_get_device_list: FnGetDeviceList,
    ibv_free_device_list: FnFreeDeviceList,
    ibv_get_device_name: FnGetDeviceName,
    ibv_open_device: FnOpenDevice,
    ibv_close_device: FnCloseDevice,
    ibv_alloc_pd: FnAllocPd,
    ibv_dealloc_pd: FnDeallocPd,
    ibv_reg_mr: FnRegMr,
    ibv_reg_dmabuf_mr: Option<FnRegDmabufMr>,
    ibv_dereg_mr: FnDeregMr,
}

impl IbvLoader {
    pub fn load() -> Result<Self> {
        let lib = DynLib::open(&["libibverbs.so.1"])?;
        unsafe {
            let ibv_get_device_list = lib.symbol("ibv_get_device_list")?;
            let ibv_free_device_list = lib.symbol("ibv_free_device_list")?;
            let ibv_get_device_name = lib.symbol("ibv_get_device_name")?;
            let ibv_open_device = lib.symbol("ibv_open_device")?;
            let ibv_close_device = lib.symbol("ibv_close_device")?;
            let ibv_alloc_pd = lib.symbol("ibv_alloc_pd")?;
            let ibv_dealloc_pd = lib.symbol("ibv_dealloc_pd")?;
            let ibv_reg_mr = lib.symbol("ibv_reg_mr")?;
            let ibv_reg_dmabuf_mr = lib.optional_symbol("ibv_reg_dmabuf_mr");
            let ibv_dereg_mr = lib.symbol("ibv_dereg_mr")?;
            Ok(Self {
                _lib: lib,
                ibv_get_device_list,
                ibv_free_device_list,
                ibv_get_device_name,
                ibv_open_device,
                ibv_close_device,
                ibv_alloc_pd,
                ibv_dealloc_pd,
                ibv_reg_mr,
                ibv_reg_dmabuf_mr,
                ibv_dereg_mr,
            })
        }
    }

    /// Returns `true` if `libibverbs.so.1` exports `ibv_reg_dmabuf_mr` (rdma-core >= 34).
    pub fn supports_dmabuf(&self) -> bool {
        self.ibv_reg_dmabuf_mr.is_some()
    }

    pub fn list_device_names(&self) -> Result<Vec<String>> {
        let mut num_devices: c_int = 0;
        let list = unsafe { (self.ibv_get_device_list)(&mut num_devices) };
        if list.is_null() {
            return Err(MagnumError::Transport(format!(
                "ibv_get_device_list failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        let mut names = Vec::with_capacity(num_devices.max(0) as usize);
        for i in 0..num_devices {
            unsafe {
                let dev = *list.offset(i as isize);
                if !dev.is_null() {
                    let cname = (self.ibv_get_device_name)(dev);
                    if !cname.is_null() {
                        names.push(CStr::from_ptr(cname).to_string_lossy().into_owned());
                    }
                }
            }
        }
        unsafe { (self.ibv_free_device_list)(list) };
        Ok(names)
    }

    pub fn probe_device(&self, name: &str) -> Result<bool> {
        let mut num_devices: c_int = 0;
        let list = unsafe { (self.ibv_get_device_list)(&mut num_devices) };
        if list.is_null() {
            return Err(MagnumError::Transport(format!(
                "ibv_get_device_list failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        let mut opened = false;
        for i in 0..num_devices {
            unsafe {
                let dev = *list.offset(i as isize);
                if !dev.is_null() {
                    let cname = (self.ibv_get_device_name)(dev);
                    if !cname.is_null() && CStr::from_ptr(cname).to_string_lossy() == name {
                        let ctx = (self.ibv_open_device)(dev);
                        if !ctx.is_null() {
                            (self.ibv_close_device)(ctx);
                            opened = true;
                        }
                        break;
                    }
                }
            }
        }
        unsafe { (self.ibv_free_device_list)(list) };
        Ok(opened)
    }

    /// Allocate a Protection Domain on `ctx`.
    ///
    /// # Safety
    /// `ctx` must be a valid non-null `IbvContext` pointer opened from this loader.
    pub unsafe fn alloc_pd(&self, ctx: *mut IbvContext) -> Result<*mut IbvPd> {
        let pd = (self.ibv_alloc_pd)(ctx);
        if pd.is_null() {
            return Err(MagnumError::Transport("ibv_alloc_pd failed".into()));
        }
        Ok(pd)
    }

    /// Deallocate a Protection Domain.
    ///
    /// # Safety
    /// `pd` must be a valid pointer returned by [`Self::alloc_pd`].
    pub unsafe fn dealloc_pd(&self, pd: *mut IbvPd) -> Result<()> {
        let rc = (self.ibv_dealloc_pd)(pd);
        if rc != 0 {
            return Err(MagnumError::Transport(format!(
                "ibv_dealloc_pd failed with {rc}"
            )));
        }
        Ok(())
    }

    /// Register host or `nvidia-peermem` GPU memory via `ibv_reg_mr`.
    ///
    /// # Safety
    /// `pd` and `[addr, addr + length)` must be valid for the lifetime of the MR.
    pub unsafe fn reg_mr(
        &self,
        pd: *mut IbvPd,
        addr: *mut c_void,
        length: usize,
        access: c_int,
    ) -> Result<*mut IbvMr> {
        let mr = (self.ibv_reg_mr)(pd, addr, length, access);
        if mr.is_null() {
            return Err(MagnumError::Transport("ibv_reg_mr failed".into()));
        }
        Ok(mr)
    }

    /// Register a GPU DMA-BUF file descriptor for zero-copy GPUDirect RDMA via `ibv_reg_dmabuf_mr`.
    ///
    /// # Safety
    /// `pd` must be a valid Protection Domain and `fd` a valid Linux DMA-BUF file descriptor.
    pub unsafe fn reg_dmabuf_mr(
        &self,
        pd: *mut IbvPd,
        offset: u64,
        length: usize,
        iova: u64,
        fd: c_int,
        access: c_int,
    ) -> Result<*mut IbvMr> {
        let Some(reg_dmabuf) = self.ibv_reg_dmabuf_mr else {
            return Err(MagnumError::Transport(
                "libibverbs.so.1 does not export ibv_reg_dmabuf_mr".into(),
            ));
        };
        let mr = reg_dmabuf(pd, offset, length, iova, fd, access);
        if mr.is_null() {
            return Err(MagnumError::Transport("ibv_reg_dmabuf_mr failed".into()));
        }
        Ok(mr)
    }

    /// Deregister a Memory Region returned by [`Self::reg_mr`] or [`Self::reg_dmabuf_mr`].
    ///
    /// # Safety
    /// `mr` must be a valid non-null `IbvMr` pointer not previously deregistered.
    pub unsafe fn dereg_mr(&self, mr: *mut IbvMr) -> Result<()> {
        let rc = (self.ibv_dereg_mr)(mr);
        if rc != 0 {
            return Err(MagnumError::Transport(format!(
                "ibv_dereg_mr failed with {rc}"
            )));
        }
        Ok(())
    }
}
