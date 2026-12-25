//! Dynamic `libibverbs.so.1` loader (inspired by Mooncake TENT's `ibv_loader.cpp`).
//!
//! Loads `libibverbs.so.1` at runtime via `dlopen`/`dlsym` so `magnum` compiles
//! without requiring `infiniband/verbs.h` development headers at build time.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};

use crate::error::{Result, MagnumError};

#[repr(C)]
pub struct IbvDevice {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct IbvContext {
    _opaque: [u8; 0],
}

type FnGetDeviceList = unsafe extern "C" fn(*mut c_int) -> *mut *mut IbvDevice;
type FnFreeDeviceList = unsafe extern "C" fn(*mut *mut IbvDevice);
type FnGetDeviceName = unsafe extern "C" fn(*mut IbvDevice) -> *const c_char;
type FnOpenDevice = unsafe extern "C" fn(*mut IbvDevice) -> *mut IbvContext;
type FnCloseDevice = unsafe extern "C" fn(*mut IbvContext) -> c_int;

/// Dynamically loaded `libibverbs.so.1` symbol table.
pub struct IbvLoader {
    handle: *mut c_void,
    ibv_get_device_list: FnGetDeviceList,
    ibv_free_device_list: FnFreeDeviceList,
    ibv_get_device_name: FnGetDeviceName,
    ibv_open_device: FnOpenDevice,
    ibv_close_device: FnCloseDevice,
}

unsafe impl Send for IbvLoader {}
unsafe impl Sync for IbvLoader {}

impl IbvLoader {
    /// Load `libibverbs.so.1` from the system library search path.
    pub fn load() -> Result<Self> {
        let lib_name = CString::new("libibverbs.so.1").unwrap();
        let handle = unsafe { libc::dlopen(lib_name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            return Err(MagnumError::Transport(
                "failed to dlopen libibverbs.so.1".into(),
            ));
        }

        unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T> {
            let cname = CString::new(name).unwrap();
            let ptr = libc::dlsym(handle, cname.as_ptr());
            if ptr.is_null() {
                return Err(MagnumError::Transport(format!(
                    "missing symbol {name} in libibverbs.so.1"
                )));
            }
            Ok(std::mem::transmute_copy(&ptr))
        }

        unsafe {
            Ok(Self {
                handle,
                ibv_get_device_list: load_sym(handle, "ibv_get_device_list")?,
                ibv_free_device_list: load_sym(handle, "ibv_free_device_list")?,
                ibv_get_device_name: load_sym(handle, "ibv_get_device_name")?,
                ibv_open_device: load_sym(handle, "ibv_open_device")?,
                ibv_close_device: load_sym(handle, "ibv_close_device")?,
            })
        }
    }

    /// Enumerate available InfiniBand/RoCE device names on this host.
    pub fn list_device_names(&self) -> Result<Vec<String>> {
        let mut num_devices: c_int = 0;
        let list = unsafe { (self.ibv_get_device_list)(&mut num_devices) };
        if list.is_null() {
            return Ok(Vec::new());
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

    /// Probe whether a named RDMA device can be opened and closed cleanly.
    pub fn probe_device(&self, name: &str) -> Result<bool> {
        let mut num_devices: c_int = 0;
        let list = unsafe { (self.ibv_get_device_list)(&mut num_devices) };
        if list.is_null() {
            return Ok(false);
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
}

impl Drop for IbvLoader {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                libc::dlclose(self.handle);
            }
        }
    }
}
