//! Safe RAII wrapper around `libc::dlopen` / `libc::dlsym` / `libc::dlclose`.
//!
//! Guarantees that shared-library handles are always closed even if a symbol
//! lookup fails partway through loader initialization.

use std::ffi::CString;
use std::os::raw::c_void;

use crate::error::{MagnumError, Result};

pub(crate) struct DynLib {
    handle: *mut c_void,
    lib_name: String,
}

unsafe impl Send for DynLib {}
unsafe impl Sync for DynLib {}

impl DynLib {
    /// Try opening the first loadable shared library from `candidates`.
    pub fn open(candidates: &[&str]) -> Result<Self> {
        for &name in candidates {
            let cname = CString::new(name).map_err(|_| {
                MagnumError::InvalidArgument(format!("library name contains NUL: {name}"))
            })?;
            let handle =
                unsafe { libc::dlopen(cname.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !handle.is_null() {
                return Ok(Self {
                    handle,
                    lib_name: name.to_string(),
                });
            }
        }
        Err(MagnumError::Transport(format!(
            "failed to dlopen any of {:?}",
            candidates
        )))
    }

    /// Resolve a required symbol as a function pointer `T`.
    ///
    /// # Safety
    /// Caller must ensure `T` matches the exact C ABI signature of `name`.
    pub unsafe fn symbol<T>(&self, name: &str) -> Result<T> {
        self.optional_symbol(name).ok_or_else(|| {
            MagnumError::Transport(format!("missing symbol {name} in {}", self.lib_name))
        })
    }

    /// Resolve an optional symbol as a function pointer `T`.
    ///
    /// # Safety
    /// Caller must ensure `T` matches the exact C ABI signature of `name`.
    pub unsafe fn optional_symbol<T>(&self, name: &str) -> Option<T> {
        let cname = CString::new(name).ok()?;
        let ptr = libc::dlsym(self.handle, cname.as_ptr());
        if ptr.is_null() {
            None
        } else {
            Some(std::mem::transmute_copy(&ptr))
        }
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                libc::dlclose(self.handle);
            }
        }
    }
}
