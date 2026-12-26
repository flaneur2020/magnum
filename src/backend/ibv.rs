//! Dynamic `libibverbs.so.1` loader and real [`RdmaBackend`] implementation
//! with GPUDirect RDMA (`ibv_reg_dmabuf_mr`) and relaxed ordering (`ibv_reg_mr_iova2`) support.
//!
//! Loads `libibverbs.so.1` at runtime via [`crate::dynlib::DynLib`] so `magnum`
//! compiles without requiring `infiniband/verbs.h` development headers at build time.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use crate::backend::{
    BackendCapabilities, GdrRegistrationKind, MemoryRegSpec, RdmaBackend, RdmaWorkCompletion,
    RdmaWr, RegisteredMr, WcStatus,
};
use crate::dynlib::DynLib;
use crate::error::{MagnumError, Result};
use crate::segment::DeviceDesc;
use crate::types::{EndpointId, MrHandle, NicId, OpCode, Permission, SliceId};

// ---------------------------------------------------------------------------
// `rdma-core` `<infiniband/verbs.h>` constants
// ---------------------------------------------------------------------------

pub const IBV_ACCESS_LOCAL_WRITE: c_int = 1 << 0;
pub const IBV_ACCESS_REMOTE_WRITE: c_int = 1 << 1;
pub const IBV_ACCESS_REMOTE_READ: c_int = 1 << 2;
/// `IBV_ACCESS_OPTIONAL_FIRST = 1 << 20` in Linux `rdma-core` `<infiniband/verbs.h>`.
pub const IBV_ACCESS_RELAXED_ORDERING: c_int = 1 << 20;

pub const IBV_QPT_RC: c_int = 2;

pub const IBV_QPS_RESET: c_int = 0;
pub const IBV_QPS_INIT: c_int = 1;
pub const IBV_QPS_RTR: c_int = 2;
pub const IBV_QPS_RTS: c_int = 3;
pub const IBV_QPS_ERR: c_int = 6;

pub const IBV_QP_STATE: c_int = 1 << 0;
pub const IBV_QP_ACCESS_FLAGS: c_int = 1 << 3;
pub const IBV_QP_PKEY_INDEX: c_int = 1 << 4;
pub const IBV_QP_PORT: c_int = 1 << 5;
pub const IBV_QP_AV: c_int = 1 << 7;
pub const IBV_QP_PATH_MTU: c_int = 1 << 8;
pub const IBV_QP_TIMEOUT: c_int = 1 << 9;
pub const IBV_QP_RETRY_CNT: c_int = 1 << 10;
pub const IBV_QP_RNR_RETRY: c_int = 1 << 11;
pub const IBV_QP_RQ_PSN: c_int = 1 << 12;
pub const IBV_QP_MAX_QP_RD_ATOMIC: c_int = 1 << 13;
pub const IBV_QP_MIN_RNR_TIMER: c_int = 1 << 15;
pub const IBV_QP_SQ_PSN: c_int = 1 << 16;
pub const IBV_QP_MAX_DEST_RD_ATOMIC: c_int = 1 << 17;
pub const IBV_QP_DEST_QPN: c_int = 1 << 20;

pub const IBV_MTU_1024: c_int = 3;
pub const IBV_MTU_4096: c_int = 5;

pub const IBV_WR_RDMA_WRITE: c_int = 0;
pub const IBV_WR_RDMA_READ: c_int = 4;

pub const IBV_SEND_SIGNALED: c_uint = 1 << 1;

pub const IBV_WC_SUCCESS: c_int = 0;
pub const IBV_WC_WR_FLUSH_ERR: c_int = 5;
pub const IBV_WC_RETRY_EXC_ERR: c_int = 12;
pub const IBV_WC_RNR_RETRY_EXC_ERR: c_int = 13;

pub const IBV_LINK_LAYER_ETHERNET: u8 = 2;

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

// ---------------------------------------------------------------------------
// `rdma-core` `<infiniband/verbs.h>` ABI-compatible structs
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct IbvDevice {
    _opaque: [u8; 0],
}

/// ABI-compatible layout of `struct ibv_context_ops` from `rdma-core` `infiniband/verbs.h`.
#[repr(C)]
pub struct IbvContextOps {
    pub _compat_query_device: *const c_void,
    pub _compat_query_port: *const c_void,
    pub _compat_alloc_pd: *const c_void,
    pub _compat_dealloc_pd: *const c_void,
    pub _compat_reg_mr: *const c_void,
    pub _compat_rereg_mr: *const c_void,
    pub _compat_dereg_mr: *const c_void,
    pub alloc_mw: *const c_void,
    pub bind_mw: *const c_void,
    pub dealloc_mw: *const c_void,
    pub _compat_create_cq: *const c_void,
    pub poll_cq: Option<unsafe extern "C" fn(*mut IbvCq, c_int, *mut IbvWc) -> c_int>,
    pub req_notify_cq: *const c_void,
    pub _compat_cq_event: *const c_void,
    pub _compat_resize_cq: *const c_void,
    pub _compat_destroy_cq: *const c_void,
    pub _compat_create_srq: *const c_void,
    pub _compat_modify_srq: *const c_void,
    pub _compat_query_srq: *const c_void,
    pub _compat_destroy_srq: *const c_void,
    pub post_srq_recv: *const c_void,
    pub _compat_create_qp: *const c_void,
    pub _compat_query_qp: *const c_void,
    pub _compat_modify_qp: *const c_void,
    pub _compat_destroy_qp: *const c_void,
    pub post_send:
        Option<unsafe extern "C" fn(*mut IbvQp, *mut IbvSendWr, *mut *mut IbvSendWr) -> c_int>,
    pub post_recv: *const c_void,
    pub _compat_create_ah: *const c_void,
    pub _compat_destroy_ah: *const c_void,
    pub _compat_attach_mcast: *const c_void,
    pub _compat_detach_mcast: *const c_void,
    pub _compat_async_event: *const c_void,
}

/// Prefix-compatible layout of `struct ibv_context` from `rdma-core` `infiniband/verbs.h`.
#[repr(C)]
pub struct IbvContext {
    pub device: *mut IbvDevice,
    pub ops: IbvContextOps,
}

#[repr(C)]
pub struct IbvPd {
    _opaque: [u8; 0],
}

/// Prefix-compatible layout of `struct ibv_cq` from `rdma-core` `infiniband/verbs.h`.
#[repr(C)]
pub struct IbvCq {
    pub context: *mut IbvContext,
}

/// Prefix-compatible layout of `struct ibv_qp` from `rdma-core` `infiniband/verbs.h`.
#[repr(C)]
pub struct IbvQp {
    pub context: *mut IbvContext,
    pub qp_context: *mut c_void,
    pub pd: *mut IbvPd,
    pub send_cq: *mut IbvCq,
    pub recv_cq: *mut IbvCq,
    pub srq: *mut c_void,
    pub handle: u32,
    pub qp_num: u32,
    pub state: c_int,
    pub qp_type: c_int,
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

/// ABI-compatible layout of `union ibv_gid` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IbvGid {
    pub raw: [u8; 16],
}

impl IbvGid {
    /// Format as standard 8-group colon-separated hex (`xxxx:xxxx:...:xxxx`).
    pub fn to_colon_hex(&self) -> String {
        let parts: [String; 8] = std::array::from_fn(|i| {
            let hi = self.raw[i * 2];
            let lo = self.raw[i * 2 + 1];
            format!("{hi:02x}{lo:02x}")
        });
        parts.join(":")
    }

    /// Parse an 8-group colon-separated hex GID (`xxxx:xxxx:...:xxxx`).
    pub fn parse_colon_hex(s: &str) -> Result<Self> {
        let groups: Vec<&str> = s.split(':').collect();
        if groups.len() != 8 {
            return Err(MagnumError::InvalidArgument(format!(
                "invalid GID format '{s}': expected 8 colon-separated hex groups"
            )));
        }
        let mut raw = [0u8; 16];
        for (i, g) in groups.iter().enumerate() {
            let val = u16::from_str_radix(g, 16).map_err(|_| {
                MagnumError::InvalidArgument(format!("invalid GID hex group '{g}' in '{s}'"))
            })?;
            raw[i * 2] = (val >> 8) as u8;
            raw[i * 2 + 1] = (val & 0xff) as u8;
        }
        Ok(Self { raw })
    }
}

/// ABI-compatible layout of `struct ibv_port_attr` from `rdma-core` `infiniband/verbs.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct IbvPortAttr {
    pub state: c_int,
    pub max_mtu: c_int,
    pub active_mtu: c_int,
    pub gid_tbl_len: c_int,
    pub port_cap_flags: u32,
    pub max_msg_sz: u32,
    pub bad_pkey_cntr: u32,
    pub qkey_viol_cntr: u32,
    pub pkey_tbl_len: u16,
    pub lid: u16,
    pub sm_lid: u16,
    pub lmc: u8,
    pub max_vl_num: u8,
    pub sm_sl: u8,
    pub subnet_timeout: u8,
    pub init_type_reply: u8,
    pub active_width: u8,
    pub active_speed: u8,
    pub phys_state: u8,
    pub link_layer: u8,
    pub flags: u8,
    pub port_cap_flags2: u16,
    pub active_speed_ex: u32,
}

/// ABI-compatible layout of `struct ibv_qp_cap`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct IbvQpCap {
    pub max_send_wr: u32,
    pub max_recv_wr: u32,
    pub max_send_sge: u32,
    pub max_recv_sge: u32,
    pub max_inline_data: u32,
}

/// ABI-compatible layout of `struct ibv_qp_init_attr`.
#[repr(C)]
pub struct IbvQpInitAttr {
    pub qp_context: *mut c_void,
    pub send_cq: *mut IbvCq,
    pub recv_cq: *mut IbvCq,
    pub srq: *mut c_void,
    pub cap: IbvQpCap,
    pub qp_type: c_int,
    pub sq_sig_all: c_int,
}

/// ABI-compatible layout of `struct ibv_global_route`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct IbvGlobalRoute {
    pub dgid: IbvGid,
    pub flow_label: u32,
    pub sgid_index: u8,
    pub hop_limit: u8,
    pub traffic_class: u8,
}

/// ABI-compatible layout of `struct ibv_ah_attr`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct IbvAhAttr {
    pub grh: IbvGlobalRoute,
    pub dlid: u16,
    pub sl: u8,
    pub src_path_bits: u8,
    pub static_rate: u8,
    pub is_global: u8,
    pub port_num: u8,
}

/// ABI-compatible layout of `struct ibv_qp_attr` from `rdma-core` `infiniband/verbs.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct IbvQpAttr {
    pub qp_state: c_int,
    pub cur_qp_state: c_int,
    pub path_mtu: c_int,
    pub path_mig_state: c_int,
    pub qkey: u32,
    pub rq_psn: u32,
    pub sq_psn: u32,
    pub dest_qp_num: u32,
    pub qp_access_flags: c_int,
    pub cap: IbvQpCap,
    pub ah_attr: IbvAhAttr,
    pub alt_ah_attr: IbvAhAttr,
    pub pkey_index: u16,
    pub alt_pkey_index: u16,
    pub en_sqd_async_notify: u8,
    pub sq_draining: u8,
    pub max_rd_atomic: u8,
    pub max_dest_rd_atomic: u8,
    pub min_rnr_timer: u8,
    pub port_num: u8,
    pub timeout: u8,
    pub retry_cnt: u8,
    pub rnr_retry: u8,
    pub alt_port_num: u8,
    pub alt_timeout: u8,
    pub rate_limit: u32,
}

/// ABI-compatible layout of `struct ibv_sge`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct IbvSge {
    pub addr: u64,
    pub length: u32,
    pub lkey: u32,
}

/// RDMA-variant union body of `struct ibv_send_wr` (padded to 32 bytes for ABI compatibility).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct IbvSendWrRdma {
    pub remote_addr: u64,
    pub rkey: u32,
    pub _pad: [u32; 5],
}

/// ABI-compatible layout of `struct ibv_send_wr` for RDMA Read / Write.
#[repr(C)]
pub struct IbvSendWr {
    pub wr_id: u64,
    pub next: *mut IbvSendWr,
    pub sg_list: *mut IbvSge,
    pub num_sge: c_int,
    pub opcode: c_int,
    pub send_flags: c_uint,
    pub imm_data: u32,
    pub rdma: IbvSendWrRdma,
    pub qp_type_xrc: u32,
    pub _tail_pad: [u64; 4],
}

/// ABI-compatible layout of `struct ibv_wc`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct IbvWc {
    pub wr_id: u64,
    pub status: c_int,
    pub opcode: c_int,
    pub vendor_err: u32,
    pub byte_len: u32,
    pub imm_data: u32,
    pub qp_num: u32,
    pub src_qp: u32,
    pub wc_flags: c_uint,
    pub pkey_index: u16,
    pub slid: u16,
    pub sl: u8,
    pub dlid_path_bits: u8,
}

// ---------------------------------------------------------------------------
// Dynamic symbol signatures
// ---------------------------------------------------------------------------

type FnGetDeviceList = unsafe extern "C" fn(*mut c_int) -> *mut *mut IbvDevice;
type FnFreeDeviceList = unsafe extern "C" fn(*mut *mut IbvDevice);
type FnGetDeviceName = unsafe extern "C" fn(*mut IbvDevice) -> *const c_char;
type FnOpenDevice = unsafe extern "C" fn(*mut IbvDevice) -> *mut IbvContext;
type FnCloseDevice = unsafe extern "C" fn(*mut IbvContext) -> c_int;
type FnAllocPd = unsafe extern "C" fn(*mut IbvContext) -> *mut IbvPd;
type FnDeallocPd = unsafe extern "C" fn(*mut IbvPd) -> c_int;
type FnRegMr = unsafe extern "C" fn(*mut IbvPd, *mut c_void, usize, c_int) -> *mut IbvMr;
type FnRegMrIova2 =
    unsafe extern "C" fn(*mut IbvPd, *mut c_void, usize, u64, c_uint) -> *mut IbvMr;
type FnRegDmabufMr =
    unsafe extern "C" fn(*mut IbvPd, u64, usize, u64, c_int, c_int) -> *mut IbvMr;
type FnDeregMr = unsafe extern "C" fn(*mut IbvMr) -> c_int;
type FnCreateCq =
    unsafe extern "C" fn(*mut IbvContext, c_int, *mut c_void, *mut c_void, c_int) -> *mut IbvCq;
type FnDestroyCq = unsafe extern "C" fn(*mut IbvCq) -> c_int;
type FnCreateQp = unsafe extern "C" fn(*mut IbvPd, *mut IbvQpInitAttr) -> *mut IbvQp;
type FnModifyQp = unsafe extern "C" fn(*mut IbvQp, *mut IbvQpAttr, c_int) -> c_int;
type FnDestroyQp = unsafe extern "C" fn(*mut IbvQp) -> c_int;
type FnQueryPort = unsafe extern "C" fn(*mut IbvContext, u8, *mut IbvPortAttr) -> c_int;
type FnQueryGid = unsafe extern "C" fn(*mut IbvContext, u8, c_int, *mut IbvGid) -> c_int;

/// Dynamically loaded `libibverbs.so.1` symbol table (including optional DMA-BUF GDR
/// and `ibv_reg_mr_iova2` relaxed ordering).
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
    ibv_reg_mr_iova2: Option<FnRegMrIova2>,
    ibv_reg_dmabuf_mr: Option<FnRegDmabufMr>,
    ibv_dereg_mr: FnDeregMr,
    ibv_create_cq: Option<FnCreateCq>,
    ibv_destroy_cq: Option<FnDestroyCq>,
    ibv_create_qp: Option<FnCreateQp>,
    ibv_modify_qp: Option<FnModifyQp>,
    ibv_destroy_qp: Option<FnDestroyQp>,
    ibv_query_port: Option<FnQueryPort>,
    ibv_query_gid: Option<FnQueryGid>,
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
            let ibv_reg_mr_iova2 = lib.optional_symbol("ibv_reg_mr_iova2");
            let ibv_reg_dmabuf_mr = lib.optional_symbol("ibv_reg_dmabuf_mr");
            let ibv_dereg_mr = lib.symbol("ibv_dereg_mr")?;
            let ibv_create_cq = lib.optional_symbol("ibv_create_cq");
            let ibv_destroy_cq = lib.optional_symbol("ibv_destroy_cq");
            let ibv_create_qp = lib.optional_symbol("ibv_create_qp");
            let ibv_modify_qp = lib.optional_symbol("ibv_modify_qp");
            let ibv_destroy_qp = lib.optional_symbol("ibv_destroy_qp");
            let ibv_query_port = lib.optional_symbol("ibv_query_port");
            let ibv_query_gid = lib.optional_symbol("ibv_query_gid");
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
                ibv_reg_mr_iova2,
                ibv_reg_dmabuf_mr,
                ibv_dereg_mr,
                ibv_create_cq,
                ibv_destroy_cq,
                ibv_create_qp,
                ibv_modify_qp,
                ibv_destroy_qp,
                ibv_query_port,
                ibv_query_gid,
            })
        }
    }

    /// Returns `true` if `libibverbs.so.1` exports `ibv_reg_dmabuf_mr` (rdma-core >= 34).
    pub fn supports_dmabuf(&self) -> bool {
        self.ibv_reg_dmabuf_mr.is_some()
    }

    /// Returns `true` if `libibverbs.so.1` exports `ibv_reg_mr_iova2` (required for optional
    /// access flags such as `IBV_ACCESS_RELAXED_ORDERING`).
    pub fn supports_reg_mr_iova2(&self) -> bool {
        self.ibv_reg_mr_iova2.is_some()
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

    /// Open a named InfiniBand / RoCE device and return its raw context pointer.
    ///
    /// # Safety
    /// Caller owns the returned `IbvContext` and must close it with [`Self::close_device`].
    pub unsafe fn open_device_by_name(&self, name: &str) -> Result<*mut IbvContext> {
        let mut num_devices: c_int = 0;
        let list = (self.ibv_get_device_list)(&mut num_devices);
        if list.is_null() {
            return Err(MagnumError::Transport(format!(
                "ibv_get_device_list failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        let mut found: *mut IbvContext = std::ptr::null_mut();
        for i in 0..num_devices {
            let dev = *list.offset(i as isize);
            if !dev.is_null() {
                let cname = (self.ibv_get_device_name)(dev);
                if !cname.is_null() && CStr::from_ptr(cname).to_string_lossy() == name {
                    found = (self.ibv_open_device)(dev);
                    break;
                }
            }
        }
        (self.ibv_free_device_list)(list);
        if found.is_null() {
            return Err(MagnumError::NotFound(format!(
                "RDMA device '{name}' could not be opened"
            )));
        }
        Ok(found)
    }

    /// Close a device context opened with [`Self::open_device_by_name`].
    ///
    /// # Safety
    /// `ctx` must be a valid non-null context pointer not previously closed.
    pub unsafe fn close_device(&self, ctx: *mut IbvContext) -> Result<()> {
        let rc = (self.ibv_close_device)(ctx);
        if rc != 0 {
            return Err(MagnumError::Transport(format!(
                "ibv_close_device failed with {rc}"
            )));
        }
        Ok(())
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

    /// Register memory with optional access flags (e.g. `IBV_ACCESS_RELAXED_ORDERING`)
    /// via `ibv_reg_mr_iova2`.
    ///
    /// # Safety
    /// `pd` and `[addr, addr + length)` must be valid for the lifetime of the MR.
    pub unsafe fn reg_mr_iova2(
        &self,
        pd: *mut IbvPd,
        addr: *mut c_void,
        length: usize,
        iova: u64,
        access: c_uint,
    ) -> Result<*mut IbvMr> {
        let Some(f) = self.ibv_reg_mr_iova2 else {
            return Err(MagnumError::Transport(
                "libibverbs.so.1 does not export ibv_reg_mr_iova2".into(),
            ));
        };
        let mr = f(pd, addr, length, iova, access);
        if mr.is_null() {
            return Err(MagnumError::Transport("ibv_reg_mr_iova2 failed".into()));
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

    /// Deregister a Memory Region returned by [`Self::reg_mr`], [`Self::reg_mr_iova2`],
    /// or [`Self::reg_dmabuf_mr`].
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

    /// Create a Completion Queue on `ctx`.
    ///
    /// # Safety
    /// `ctx` must be a valid non-null `IbvContext` pointer.
    pub unsafe fn create_cq(&self, ctx: *mut IbvContext, cqe: c_int) -> Result<*mut IbvCq> {
        let Some(f) = self.ibv_create_cq else {
            return Err(MagnumError::Transport(
                "libibverbs.so.1 does not export ibv_create_cq".into(),
            ));
        };
        let cq = f(ctx, cqe, std::ptr::null_mut(), std::ptr::null_mut(), 0);
        if cq.is_null() {
            return Err(MagnumError::Transport("ibv_create_cq failed".into()));
        }
        Ok(cq)
    }

    /// Destroy a Completion Queue.
    ///
    /// # Safety
    /// `cq` must be a valid non-null pointer returned by [`Self::create_cq`].
    pub unsafe fn destroy_cq(&self, cq: *mut IbvCq) -> Result<()> {
        let Some(f) = self.ibv_destroy_cq else {
            return Err(MagnumError::Transport(
                "libibverbs.so.1 does not export ibv_destroy_cq".into(),
            ));
        };
        let rc = f(cq);
        if rc != 0 {
            return Err(MagnumError::Transport(format!(
                "ibv_destroy_cq failed with {rc}"
            )));
        }
        Ok(())
    }

    /// Create a Queue Pair on `pd`.
    ///
    /// # Safety
    /// `pd` and `init_attr` must contain valid non-null pointers.
    pub unsafe fn create_qp(
        &self,
        pd: *mut IbvPd,
        init_attr: &mut IbvQpInitAttr,
    ) -> Result<*mut IbvQp> {
        let Some(f) = self.ibv_create_qp else {
            return Err(MagnumError::Transport(
                "libibverbs.so.1 does not export ibv_create_qp".into(),
            ));
        };
        let qp = f(pd, init_attr as *mut IbvQpInitAttr);
        if qp.is_null() {
            return Err(MagnumError::Transport("ibv_create_qp failed".into()));
        }
        Ok(qp)
    }

    /// Modify a Queue Pair's state or attributes.
    ///
    /// # Safety
    /// `qp` must be a valid non-null pointer returned by [`Self::create_qp`].
    pub unsafe fn modify_qp(
        &self,
        qp: *mut IbvQp,
        attr: &mut IbvQpAttr,
        attr_mask: c_int,
    ) -> Result<()> {
        let Some(f) = self.ibv_modify_qp else {
            return Err(MagnumError::Transport(
                "libibverbs.so.1 does not export ibv_modify_qp".into(),
            ));
        };
        let rc = f(qp, attr as *mut IbvQpAttr, attr_mask);
        if rc != 0 {
            return Err(MagnumError::Transport(format!(
                "ibv_modify_qp(mask={attr_mask:#x}) failed with {rc}"
            )));
        }
        Ok(())
    }

    /// Destroy a Queue Pair.
    ///
    /// # Safety
    /// `qp` must be a valid non-null pointer returned by [`Self::create_qp`].
    pub unsafe fn destroy_qp(&self, qp: *mut IbvQp) -> Result<()> {
        let Some(f) = self.ibv_destroy_qp else {
            return Err(MagnumError::Transport(
                "libibverbs.so.1 does not export ibv_destroy_qp".into(),
            ));
        };
        let rc = f(qp);
        if rc != 0 {
            return Err(MagnumError::Transport(format!(
                "ibv_destroy_qp failed with {rc}"
            )));
        }
        Ok(())
    }

    /// Query port attributes (LID, link layer, active MTU).
    ///
    /// # Safety
    /// `ctx` must be a valid non-null `IbvContext` pointer.
    pub unsafe fn query_port(&self, ctx: *mut IbvContext, port_num: u8) -> Result<IbvPortAttr> {
        let Some(f) = self.ibv_query_port else {
            return Err(MagnumError::Transport(
                "libibverbs.so.1 does not export ibv_query_port".into(),
            ));
        };
        let mut attr = IbvPortAttr::default();
        let rc = f(ctx, port_num, &mut attr);
        if rc != 0 {
            return Err(MagnumError::Transport(format!(
                "ibv_query_port(port={port_num}) failed with {rc}"
            )));
        }
        Ok(attr)
    }

    /// Query a GID table entry on `port_num`.
    ///
    /// # Safety
    /// `ctx` must be a valid non-null `IbvContext` pointer.
    pub unsafe fn query_gid(
        &self,
        ctx: *mut IbvContext,
        port_num: u8,
        gid_index: c_int,
    ) -> Result<IbvGid> {
        let Some(f) = self.ibv_query_gid else {
            return Err(MagnumError::Transport(
                "libibverbs.so.1 does not export ibv_query_gid".into(),
            ));
        };
        let mut gid = IbvGid::default();
        let rc = f(ctx, port_num, gid_index, &mut gid);
        if rc != 0 {
            return Err(MagnumError::Transport(format!(
                "ibv_query_gid(port={port_num}, idx={gid_index}) failed with {rc}"
            )));
        }
        Ok(gid)
    }

    /// Post a send Work Request via `qp->context->ops.post_send` (matching `static inline ibv_post_send`).
    ///
    /// # Safety
    /// `qp` and `wr` (including `wr.sg_list`) must be valid for the duration of the call.
    pub unsafe fn post_send(&self, qp: *mut IbvQp, wr: &mut IbvSendWr) -> Result<()> {
        let ctx = (*qp).context;
        if ctx.is_null() {
            return Err(MagnumError::Transport("ibv_post_send: null context".into()));
        }
        let Some(f) = (*ctx).ops.post_send else {
            return Err(MagnumError::Transport(
                "ibv_post_send: context->ops.post_send is null".into(),
            ));
        };
        let mut bad_wr: *mut IbvSendWr = std::ptr::null_mut();
        let rc = f(qp, wr as *mut IbvSendWr, &mut bad_wr);
        if rc != 0 {
            return Err(MagnumError::Transport(format!(
                "ibv_post_send failed with {rc}"
            )));
        }
        Ok(())
    }

    /// Poll work completions via `cq->context->ops.poll_cq` (matching `static inline ibv_poll_cq`).
    ///
    /// # Safety
    /// `cq` must be a valid non-null `IbvCq` pointer.
    pub unsafe fn poll_cq(&self, cq: *mut IbvCq, out: &mut [IbvWc]) -> Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        let ctx = (*cq).context;
        if ctx.is_null() {
            return Err(MagnumError::Transport("ibv_poll_cq: null context".into()));
        }
        let Some(f) = (*ctx).ops.poll_cq else {
            return Err(MagnumError::Transport(
                "ibv_poll_cq: context->ops.poll_cq is null".into(),
            ));
        };
        let n = f(cq, out.len() as c_int, out.as_mut_ptr());
        if n < 0 {
            return Err(MagnumError::Transport(format!(
                "ibv_poll_cq failed with {n}"
            )));
        }
        Ok(n as usize)
    }
}

// ---------------------------------------------------------------------------
// Real `IbvRdmaBackend` (`impl RdmaBackend`)
// ---------------------------------------------------------------------------

/// Configuration for [`IbvRdmaBackend`].
#[derive(Debug, Clone)]
pub struct IbvConfig {
    /// Explicit RDMA device names to open (e.g. `["mlx5_0", "mlx5_1"]`).
    /// If empty, all devices returned by `ibv_get_device_list` are opened.
    pub device_names: Vec<String>,
    /// Physical HCA port number (1-indexed, default `1`).
    pub port_num: u8,
    /// Local GID table index (default `0`, typically RoCEv2 GID index on Ethernet HCAs).
    pub gid_index: u8,
    /// Number of engine shards for sharded CQ routing (default `1`).
    pub num_shards: usize,
    /// Hardware CQ depth per device (default `4096`).
    pub cq_depth: c_int,
    /// Maximum outstanding send WRs per QP (default `1024`).
    pub max_send_wr: u32,
    /// Maximum outstanding recv WRs per QP (default `64`).
    pub max_recv_wr: u32,
    /// Maximum outstanding RDMA Read/Atomic ops per QP (default `16`).
    pub max_rd_atomic: u8,
    /// Path MTU enum (`IBV_MTU_1024` / `IBV_MTU_4096`, default `IBV_MTU_4096`).
    pub path_mtu: c_int,
    /// Local ACK timeout (default `14`, ~67ms).
    pub timeout: u8,
    /// RC transport retry count (default `7`).
    pub retry_cnt: u8,
    /// RNR retry count (default `7`, infinite).
    pub rnr_retry: u8,
    /// Enable `IBV_ACCESS_RELAXED_ORDERING` via `ibv_reg_mr_iova2` when exported.
    pub use_relaxed_ordering: bool,
}

impl Default for IbvConfig {
    fn default() -> Self {
        Self {
            device_names: Vec::new(),
            port_num: 1,
            gid_index: 0,
            num_shards: 1,
            cq_depth: 4096,
            max_send_wr: 1024,
            max_recv_wr: 64,
            max_rd_atomic: 16,
            path_mtu: IBV_MTU_4096,
            timeout: 14,
            retry_cnt: 7,
            rnr_retry: 7,
            use_relaxed_ordering: false,
        }
    }
}

struct RawContext(*mut IbvContext);
unsafe impl Send for RawContext {}
unsafe impl Sync for RawContext {}

struct RawPd(*mut IbvPd);
unsafe impl Send for RawPd {}
unsafe impl Sync for RawPd {}

struct RawCq(*mut IbvCq);
unsafe impl Send for RawCq {}
unsafe impl Sync for RawCq {}

struct RawQp(*mut IbvQp);
unsafe impl Send for RawQp {}
unsafe impl Sync for RawQp {}

struct RawMr(*mut IbvMr);
unsafe impl Send for RawMr {}
unsafe impl Sync for RawMr {}

struct IbvDeviceState {
    desc: DeviceDesc,
    link_layer: u8,
    ctx: RawContext,
    pd: RawPd,
    cq: RawCq,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IbvQpLifecycle {
    Reset,
    Rts,
    Err,
}

struct EndpointQps {
    local_nic: NicId,
    data_qps: Vec<RawQp>,
    notify_qp: RawQp,
    state: IbvQpLifecycle,
}

struct CompletionRouter {
    /// Maps inflight `wr_id` (`SliceId.0`) -> owning `shard_id`.
    inflight_shards: HashMap<u64, usize>,
    /// Per-shard completion queues demuxed from hardware CQs.
    shard_queues: Vec<VecDeque<RdmaWorkCompletion>>,
}

/// Real Linux `libibverbs.so.1` [`RdmaBackend`] implementation.
///
/// Manages per-HCA contexts, Protection Domains, Completion Queues, multi-NIC
/// Memory Regions (host, `ibv_reg_mr_iova2`, and DMA-BUF GPUDirect RDMA), and
/// RC Queue Pair state transitions (`RESET -> INIT -> RTR -> RTS -> ERR`).
pub struct IbvRdmaBackend {
    loader: Arc<IbvLoader>,
    config: IbvConfig,
    devices: Vec<IbvDeviceState>,
    next_mr_handle: AtomicU64,
    mrs: RwLock<BTreeMap<MrHandle, Vec<RawMr>>>,
    endpoints: RwLock<BTreeMap<EndpointId, EndpointQps>>,
    /// Remote peer device descriptors `(peer_segment, peer_nic) -> DeviceDesc`
    /// registered via [`Self::register_peer_devices`].
    peer_devices: RwLock<HashMap<(String, String), DeviceDesc>>,
    /// Serializes hardware CQ polling and demuxes completions into per-shard queues.
    cq_router: Mutex<CompletionRouter>,
}

impl IbvRdmaBackend {
    /// Open configured RDMA devices and initialize per-device PDs and CQs.
    pub fn open(loader: Arc<IbvLoader>, mut config: IbvConfig) -> Result<Arc<Self>> {
        config.num_shards = config.num_shards.max(1);
        let names = if config.device_names.is_empty() {
            loader.list_device_names()?
        } else {
            config.device_names.clone()
        };
        if names.is_empty() {
            return Err(MagnumError::NotFound(
                "no RDMA devices found via ibv_get_device_list".into(),
            ));
        }

        let mut devices: Vec<IbvDeviceState> = Vec::with_capacity(names.len());
        let init_res: Result<()> = (|| {
            for name in &names {
                let ctx = unsafe { loader.open_device_by_name(name)? };
                let pd = match unsafe { loader.alloc_pd(ctx) } {
                    Ok(pd) => pd,
                    Err(e) => {
                        let _ = unsafe { loader.close_device(ctx) };
                        return Err(e);
                    }
                };
                let cq = match unsafe { loader.create_cq(ctx, config.cq_depth) } {
                    Ok(cq) => cq,
                    Err(e) => {
                        let _ = unsafe { loader.dealloc_pd(pd) };
                        let _ = unsafe { loader.close_device(ctx) };
                        return Err(e);
                    }
                };
                let port_attr = match unsafe { loader.query_port(ctx, config.port_num) } {
                    Ok(attr) => attr,
                    Err(e) => {
                        let _ = unsafe { loader.destroy_cq(cq) };
                        let _ = unsafe { loader.dealloc_pd(pd) };
                        let _ = unsafe { loader.close_device(ctx) };
                        return Err(e);
                    }
                };
                let gid = match unsafe {
                    loader.query_gid(ctx, config.port_num, c_int::from(config.gid_index))
                } {
                    Ok(g) => g,
                    Err(e) => {
                        let _ = unsafe { loader.destroy_cq(cq) };
                        let _ = unsafe { loader.dealloc_pd(pd) };
                        let _ = unsafe { loader.close_device(ctx) };
                        return Err(e);
                    }
                };
                devices.push(IbvDeviceState {
                    desc: DeviceDesc {
                        name: name.clone(),
                        lid: port_attr.lid,
                        gid: gid.to_colon_hex(),
                    },
                    link_layer: port_attr.link_layer,
                    ctx: RawContext(ctx),
                    pd: RawPd(pd),
                    cq: RawCq(cq),
                });
            }
            Ok(())
        })();

        if let Err(e) = init_res {
            for dev in devices.drain(..) {
                unsafe {
                    let _ = loader.destroy_cq(dev.cq.0);
                    let _ = loader.dealloc_pd(dev.pd.0);
                    let _ = loader.close_device(dev.ctx.0);
                }
            }
            return Err(e);
        }

        let num_shards = config.num_shards;
        Ok(Arc::new(Self {
            loader,
            config,
            devices,
            next_mr_handle: AtomicU64::new(1),
            mrs: RwLock::new(BTreeMap::new()),
            endpoints: RwLock::new(BTreeMap::new()),
            peer_devices: RwLock::new(HashMap::new()),
            cq_router: Mutex::new(CompletionRouter {
                inflight_shards: HashMap::new(),
                shard_queues: (0..num_shards).map(|_| VecDeque::new()).collect(),
            }),
        }))
    }

    /// Register remote peer HCA descriptors (LID/GID) so [`RdmaBackend::connect_endpoint_qps`]
    /// can populate the RC address vector (`IbvAhAttr`) for InfiniBand or RoCEv2 peers.
    pub fn register_peer_devices(&self, peer_segment: &str, devices: &[DeviceDesc]) {
        let mut map = self.peer_devices.write().unwrap();
        for dev in devices {
            map.insert((peer_segment.to_string(), dev.name.clone()), dev.clone());
        }
    }

    fn resolve_peer_av(&self, dev: &IbvDeviceState, peer_segment: &str, peer_nic: &str) -> Result<IbvAhAttr> {
        let peer_desc = {
            let map = self.peer_devices.read().unwrap();
            map.get(&(peer_segment.to_string(), peer_nic.to_string()))
                .cloned()
        };
        let (dlid, dgid_str) = match peer_desc {
            Some(d) => (d.lid, Some(d.gid)),
            None => {
                // Loopback fallback if peer_nic matches one of our own local devices.
                if let Some(local) = self.devices.iter().find(|d| d.desc.name == peer_nic) {
                    (local.desc.lid, Some(local.desc.gid.clone()))
                } else {
                    (dev.desc.lid, Some(dev.desc.gid.clone()))
                }
            }
        };

        let mut ah = IbvAhAttr {
            dlid,
            port_num: self.config.port_num,
            ..IbvAhAttr::default()
        };
        let use_grh = dev.link_layer == IBV_LINK_LAYER_ETHERNET || dlid == 0;
        if use_grh {
            ah.is_global = 1;
            ah.grh.sgid_index = self.config.gid_index;
            ah.grh.hop_limit = 64;
            if let Some(gid_s) = dgid_str {
                ah.grh.dgid = IbvGid::parse_colon_hex(&gid_s)?;
            }
        }
        Ok(ah)
    }

    fn transition_qp_to_rts(
        &self,
        qp: *mut IbvQp,
        dev: &IbvDeviceState,
        dest_qp_num: u32,
        ah_attr: IbvAhAttr,
    ) -> Result<()> {
        // RESET -> INIT
        let mut init_attr = IbvQpAttr {
            qp_state: IBV_QPS_INIT,
            pkey_index: 0,
            port_num: self.config.port_num,
            qp_access_flags: IBV_ACCESS_LOCAL_WRITE
                | IBV_ACCESS_REMOTE_READ
                | IBV_ACCESS_REMOTE_WRITE,
            ..IbvQpAttr::default()
        };
        unsafe {
            self.loader.modify_qp(
                qp,
                &mut init_attr,
                IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS,
            )?;
        }

        // INIT -> RTR
        let mut rtr_attr = IbvQpAttr {
            qp_state: IBV_QPS_RTR,
            path_mtu: self.config.path_mtu,
            dest_qp_num,
            rq_psn: 0,
            max_dest_rd_atomic: self.config.max_rd_atomic,
            min_rnr_timer: 12,
            ah_attr,
            ..IbvQpAttr::default()
        };
        unsafe {
            self.loader.modify_qp(
                qp,
                &mut rtr_attr,
                IBV_QP_STATE
                    | IBV_QP_AV
                    | IBV_QP_PATH_MTU
                    | IBV_QP_DEST_QPN
                    | IBV_QP_RQ_PSN
                    | IBV_QP_MAX_DEST_RD_ATOMIC
                    | IBV_QP_MIN_RNR_TIMER,
            )?;
        }

        // RTR -> RTS
        let mut rts_attr = IbvQpAttr {
            qp_state: IBV_QPS_RTS,
            sq_psn: 0,
            timeout: self.config.timeout,
            retry_cnt: self.config.retry_cnt,
            rnr_retry: self.config.rnr_retry,
            max_rd_atomic: self.config.max_rd_atomic,
            ..IbvQpAttr::default()
        };
        unsafe {
            self.loader.modify_qp(
                qp,
                &mut rts_attr,
                IBV_QP_STATE
                    | IBV_QP_TIMEOUT
                    | IBV_QP_RETRY_CNT
                    | IBV_QP_RNR_RETRY
                    | IBV_QP_SQ_PSN
                    | IBV_QP_MAX_QP_RD_ATOMIC,
            )?;
        }
        let _ = dev;
        Ok(())
    }

    fn drain_hardware_cqs(&self, router: &mut CompletionRouter) -> Result<()> {
        let mut batch = [IbvWc::default(); 64];
        for dev in &self.devices {
            loop {
                let n = unsafe { self.loader.poll_cq(dev.cq.0, &mut batch)? };
                if n == 0 {
                    break;
                }
                for wc in &batch[..n] {
                    let shard_id = router
                        .inflight_shards
                        .remove(&wc.wr_id)
                        .unwrap_or(0)
                        .min(router.shard_queues.len().saturating_sub(1));
                    let status = match wc.status {
                        IBV_WC_SUCCESS => WcStatus::Success,
                        IBV_WC_WR_FLUSH_ERR => WcStatus::FlushErr,
                        IBV_WC_RETRY_EXC_ERR | IBV_WC_RNR_RETRY_EXC_ERR => {
                            WcStatus::RetryExceeded
                        }
                        other => WcStatus::TransportErr(format!("ibv_wc_status={other}")),
                    };
                    router.shard_queues[shard_id].push_back(RdmaWorkCompletion {
                        slice_id: SliceId(wc.wr_id),
                        status,
                    });
                }
                if n < batch.len() {
                    break;
                }
            }
        }
        Ok(())
    }
}

impl Drop for IbvRdmaBackend {
    fn drop(&mut self) {
        let endpoints = std::mem::take(
            &mut *self.endpoints.write().unwrap_or_else(|e| e.into_inner()),
        );
        for (_, ep) in endpoints {
            for qp in ep.data_qps {
                unsafe {
                    let _ = self.loader.destroy_qp(qp.0);
                }
            }
            unsafe {
                let _ = self.loader.destroy_qp(ep.notify_qp.0);
            }
        }

        let mrs = std::mem::take(&mut *self.mrs.write().unwrap_or_else(|e| e.into_inner()));
        for (_, mr_list) in mrs {
            for mr in mr_list {
                unsafe {
                    let _ = self.loader.dereg_mr(mr.0);
                }
            }
        }

        for dev in &self.devices {
            unsafe {
                let _ = self.loader.destroy_cq(dev.cq.0);
                let _ = self.loader.dealloc_pd(dev.pd.0);
                let _ = self.loader.close_device(dev.ctx.0);
            }
        }
    }
}

impl RdmaBackend for IbvRdmaBackend {
    fn devices(&self) -> Vec<DeviceDesc> {
        self.devices.iter().map(|d| d.desc.clone()).collect()
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            sharded_cq: true,
            gdr: true,
            dmabuf: self.loader.supports_dmabuf(),
        }
    }

    fn register_memory(&self, spec: &MemoryRegSpec) -> Result<RegisteredMr> {
        if spec.length == 0 {
            return Err(MagnumError::InvalidArgument(
                "cannot register zero-length memory region".into(),
            ));
        }
        if spec.addr == 0 {
            return Err(MagnumError::InvalidArgument(
                "cannot register null memory address".into(),
            ));
        }
        let length = usize::try_from(spec.length).map_err(|_| {
            MagnumError::InvalidArgument(format!("MR length {} exceeds usize", spec.length))
        })?;
        let base_access = permission_to_ibv_access(spec.perm);

        let use_dmabuf = spec.mem_type.is_device()
            && spec.dmabuf.is_some()
            && self.loader.supports_dmabuf();
        let gdr_kind = if use_dmabuf {
            GdrRegistrationKind::DmaBuf
        } else if spec.mem_type.is_device() {
            GdrRegistrationKind::PeerMem
        } else {
            GdrRegistrationKind::Host
        };

        let mut raw_mrs: Vec<RawMr> = Vec::with_capacity(self.devices.len());
        let mut lkeys = Vec::with_capacity(self.devices.len());
        let mut rkeys = Vec::with_capacity(self.devices.len());

        let reg_res: Result<()> = (|| {
            for dev in &self.devices {
                let mr = if let (true, Some(db)) = (use_dmabuf, spec.dmabuf) {
                    unsafe {
                        self.loader.reg_dmabuf_mr(
                            dev.pd.0,
                            db.offset,
                            length,
                            spec.addr,
                            db.fd,
                            base_access,
                        )?
                    }
                } else if self.config.use_relaxed_ordering && self.loader.supports_reg_mr_iova2() {
                    let access = (base_access | IBV_ACCESS_RELAXED_ORDERING) as c_uint;
                    unsafe {
                        self.loader.reg_mr_iova2(
                            dev.pd.0,
                            spec.addr as *mut c_void,
                            length,
                            spec.addr,
                            access,
                        )?
                    }
                } else {
                    unsafe {
                        self.loader
                            .reg_mr(dev.pd.0, spec.addr as *mut c_void, length, base_access)?
                    }
                };
                let (lkey, rkey) = unsafe { ((*mr).lkey, (*mr).rkey) };
                raw_mrs.push(RawMr(mr));
                lkeys.push(lkey);
                rkeys.push(rkey);
            }
            Ok(())
        })();

        if let Err(e) = reg_res {
            for mr in raw_mrs {
                unsafe {
                    let _ = self.loader.dereg_mr(mr.0);
                }
            }
            return Err(e);
        }

        let handle = MrHandle(self.next_mr_handle.fetch_add(1, Ordering::Relaxed));
        self.mrs.write().unwrap().insert(handle, raw_mrs);
        Ok(RegisteredMr {
            handle,
            addr: spec.addr,
            length: spec.length,
            lkeys,
            rkeys,
            mem_type: spec.mem_type,
            gdr_kind,
        })
    }

    fn unregister_memory(&self, handle: MrHandle) -> Result<()> {
        let mr_list = self
            .mrs
            .write()
            .unwrap()
            .remove(&handle)
            .ok_or_else(|| MagnumError::NotFound(format!("MR handle {handle:?}")))?;
        let mut first_err: Option<MagnumError> = None;
        for mr in mr_list {
            if let Err(e) = unsafe { self.loader.dereg_mr(mr.0) } {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn create_endpoint_qps(
        &self,
        ep_id: EndpointId,
        local_nic: NicId,
        num_qps: usize,
    ) -> Result<(Vec<u32>, u32)> {
        if num_qps == 0 {
            return Err(MagnumError::InvalidArgument(
                "create_endpoint_qps requires num_qps >= 1".into(),
            ));
        }
        let dev = self.devices.get(local_nic.0).ok_or_else(|| {
            MagnumError::NotFound(format!("local RDMA NIC {} out of range", local_nic.0))
        })?;

        let make_qp = || -> Result<*mut IbvQp> {
            let mut init_attr = IbvQpInitAttr {
                qp_context: std::ptr::null_mut(),
                send_cq: dev.cq.0,
                recv_cq: dev.cq.0,
                srq: std::ptr::null_mut(),
                cap: IbvQpCap {
                    max_send_wr: self.config.max_send_wr,
                    max_recv_wr: self.config.max_recv_wr,
                    max_send_sge: 1,
                    max_recv_sge: 1,
                    max_inline_data: 0,
                },
                qp_type: IBV_QPT_RC,
                sq_sig_all: 0,
            };
            unsafe { self.loader.create_qp(dev.pd.0, &mut init_attr) }
        };

        let mut data_qps: Vec<RawQp> = Vec::with_capacity(num_qps);
        let mut data_qp_nums: Vec<u32> = Vec::with_capacity(num_qps);
        for _ in 0..num_qps {
            match make_qp() {
                Ok(qp) => {
                    let qpn = unsafe { (*qp).qp_num };
                    data_qps.push(RawQp(qp));
                    data_qp_nums.push(qpn);
                }
                Err(e) => {
                    for q in data_qps {
                        unsafe {
                            let _ = self.loader.destroy_qp(q.0);
                        }
                    }
                    return Err(e);
                }
            }
        }

        let notify_qp = match make_qp() {
            Ok(qp) => RawQp(qp),
            Err(e) => {
                for q in data_qps {
                    unsafe {
                        let _ = self.loader.destroy_qp(q.0);
                    }
                }
                return Err(e);
            }
        };
        let notify_qp_num = unsafe { (*notify_qp.0).qp_num };

        let old = self.endpoints.write().unwrap().insert(
            ep_id,
            EndpointQps {
                local_nic,
                data_qps,
                notify_qp,
                state: IbvQpLifecycle::Reset,
            },
        );
        if let Some(prev) = old {
            for q in prev.data_qps {
                unsafe {
                    let _ = self.loader.destroy_qp(q.0);
                }
            }
            unsafe {
                let _ = self.loader.destroy_qp(prev.notify_qp.0);
            }
        }
        Ok((data_qp_nums, notify_qp_num))
    }

    fn connect_endpoint_qps(
        &self,
        ep_id: EndpointId,
        peer_segment: &str,
        peer_nic: &str,
        peer_qp_nums: &[u32],
        peer_notify_qp: u32,
    ) -> Result<()> {
        let mut eps = self.endpoints.write().unwrap();
        let ep = eps
            .get_mut(&ep_id)
            .ok_or_else(|| MagnumError::NotFound(format!("endpoint {ep_id:?}")))?;
        if peer_qp_nums.len() != ep.data_qps.len() {
            return Err(MagnumError::InvalidArgument(format!(
                "peer QP count {} != local QP count {}",
                peer_qp_nums.len(),
                ep.data_qps.len()
            )));
        }
        let dev = &self.devices[ep.local_nic.0];
        let ah_attr = self.resolve_peer_av(dev, peer_segment, peer_nic)?;

        for (qp, &dest_qpn) in ep.data_qps.iter().zip(peer_qp_nums.iter()) {
            self.transition_qp_to_rts(qp.0, dev, dest_qpn, ah_attr)?;
        }
        if peer_notify_qp != 0 {
            self.transition_qp_to_rts(ep.notify_qp.0, dev, peer_notify_qp, ah_attr)?;
        }
        ep.state = IbvQpLifecycle::Rts;
        Ok(())
    }

    fn reset_endpoint_qps(&self, ep_id: EndpointId) -> Result<()> {
        let mut eps = self.endpoints.write().unwrap();
        let Some(ep) = eps.get_mut(&ep_id) else {
            return Ok(());
        };
        let mut err_attr = IbvQpAttr {
            qp_state: IBV_QPS_ERR,
            ..IbvQpAttr::default()
        };
        let mut first_err: Option<MagnumError> = None;
        for qp in &ep.data_qps {
            if let Err(e) = unsafe { self.loader.modify_qp(qp.0, &mut err_attr, IBV_QP_STATE) } {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
        if let Err(e) = unsafe {
            self.loader
                .modify_qp(ep.notify_qp.0, &mut err_attr, IBV_QP_STATE)
        } {
            if first_err.is_none() {
                first_err = Some(e);
            }
        }
        ep.state = IbvQpLifecycle::Err;
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn destroy_endpoint_qps(&self, ep_id: EndpointId) -> Result<()> {
        let Some(ep) = self.endpoints.write().unwrap().remove(&ep_id) else {
            return Ok(());
        };
        let mut first_err: Option<MagnumError> = None;
        for qp in ep.data_qps {
            if let Err(e) = unsafe { self.loader.destroy_qp(qp.0) } {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
        if let Err(e) = unsafe { self.loader.destroy_qp(ep.notify_qp.0) } {
            if first_err.is_none() {
                first_err = Some(e);
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn post_rdma(&self, wr: RdmaWr) -> Result<()> {
        let length = u32::try_from(wr.length).map_err(|_| {
            MagnumError::InvalidArgument(format!(
                "RDMA WR length {} exceeds u32::MAX (ibv_sge.length)",
                wr.length
            ))
        })?;
        let eps = self.endpoints.read().unwrap();
        let ep = eps
            .get(&wr.ep_id)
            .ok_or_else(|| MagnumError::NotFound(format!("endpoint {:?}", wr.ep_id)))?;
        if ep.state != IbvQpLifecycle::Rts {
            return Err(MagnumError::Transport(format!(
                "endpoint {:?} is not in RTS state ({:?})",
                wr.ep_id, ep.state
            )));
        }
        let qp = ep.data_qps.get(wr.qp_index).ok_or_else(|| {
            MagnumError::InvalidArgument(format!(
                "qp_index {} out of range for endpoint {:?}",
                wr.qp_index, wr.ep_id
            ))
        })?;

        let mut sge = IbvSge {
            addr: wr.source_addr,
            length,
            lkey: wr.lkey,
        };
        let opcode = match wr.opcode {
            OpCode::Write => IBV_WR_RDMA_WRITE,
            OpCode::Read => IBV_WR_RDMA_READ,
        };
        let mut send_wr = IbvSendWr {
            wr_id: wr.slice_id.0,
            next: std::ptr::null_mut(),
            sg_list: &mut sge as *mut IbvSge,
            num_sge: 1,
            opcode,
            send_flags: IBV_SEND_SIGNALED,
            imm_data: 0,
            rdma: IbvSendWrRdma {
                remote_addr: wr.target_addr,
                rkey: wr.rkey,
                _pad: [0; 5],
            },
            qp_type_xrc: 0,
            _tail_pad: [0; 4],
        };

        {
            let mut router = self.cq_router.lock().unwrap();
            router.inflight_shards.insert(wr.slice_id.0, wr.shard_id);
        }
        if let Err(e) = unsafe { self.loader.post_send(qp.0, &mut send_wr) } {
            let mut router = self.cq_router.lock().unwrap();
            router.inflight_shards.remove(&wr.slice_id.0);
            return Err(e);
        }
        Ok(())
    }

    fn poll_cq(
        &self,
        shard_id: Option<usize>,
        max_entries: usize,
    ) -> Result<Vec<RdmaWorkCompletion>> {
        if max_entries == 0 {
            return Ok(Vec::new());
        }
        let mut router = self.cq_router.lock().unwrap();
        self.drain_hardware_cqs(&mut router)?;

        let mut out = Vec::with_capacity(max_entries.min(64));
        match shard_id {
            Some(sid) => {
                if let Some(q) = router.shard_queues.get_mut(sid) {
                    while out.len() < max_entries {
                        match q.pop_front() {
                            Some(wc) => out.push(wc),
                            None => break,
                        }
                    }
                }
            }
            None => {
                for q in &mut router.shard_queues {
                    while out.len() < max_entries {
                        match q.pop_front() {
                            Some(wc) => out.push(wc),
                            None => break,
                        }
                    }
                    if out.len() >= max_entries {
                        break;
                    }
                }
            }
        }
        Ok(out)
    }
}
