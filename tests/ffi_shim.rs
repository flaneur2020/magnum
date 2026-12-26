//! Fake `libcuda.so.1` and `libibverbs.so.1` C-ABI shim harness.
//!
//! Compiles tiny in-memory C shared libraries (`libcuda.so.1`, `libibverbs.so.1`)
//! into a temporary directory and spawns a child test process with `LD_LIBRARY_PATH`
//! pointing to them so CI exercises the REAL `unsafe` FFI code paths in
//! `CudaLoader`, `CudaMemorySpace` (including `PinnedCopyLock` and DMA-BUF export),
//! `IbvLoader`, and `IbvRdmaBackend` (`impl RdmaBackend`) on CPU-only Linux runners.

#![cfg(all(target_os = "linux", feature = "cuda", feature = "ibverbs"))]

use std::process::Command;

const FAKE_CUDA_C: &str = r#"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef int CUresult;
typedef int CUdevice;
typedef uint64_t CUdeviceptr;

static int fake_ctx_sentinel = 1;

CUresult cuInit(unsigned int flags) { (void)flags; return 0; }
CUresult cuDeviceGetCount(int *count) { *count = 2; return 0; }
CUresult cuDeviceGet(CUdevice *dev, int ordinal) {
    if (ordinal < 0 || ordinal >= 2) return 101;
    *dev = ordinal;
    return 0;
}
CUresult cuDeviceGetAttribute(int *pi, int attrib, CUdevice dev) {
    (void)dev;
    if (attrib == 124) { *pi = 1; return 0; } // CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED
    *pi = 0;
    return 0;
}
CUresult cuDeviceGetPCIBusId(char *pciBusId, int len, CUdevice dev) {
    if (!pciBusId || len < 16) return 1;
    if (dev == 0) snprintf(pciBusId, (size_t)len, "0000:11:00.0");
    else if (dev == 1) snprintf(pciBusId, (size_t)len, "0000:21:00.0");
    else return 101;
    return 0;
}
CUresult cuDevicePrimaryCtxRetain(void **pctx, CUdevice dev) {
    (void)dev;
    *pctx = &fake_ctx_sentinel;
    return 0;
}
CUresult cuDevicePrimaryCtxRelease(CUdevice dev) { (void)dev; return 0; }
CUresult cuCtxSetCurrent(void *ctx) { (void)ctx; return 0; }
CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize) {
    if (getenv("FAKE_CUDA_FAIL_ALLOC")) return 2;
    void *p = calloc(1, bytesize ? bytesize : 1);
    if (!p) return 2;
    *dptr = (CUdeviceptr)(uintptr_t)p;
    return 0;
}
CUresult cuMemFree_v2(CUdeviceptr dptr) {
    free((void*)(uintptr_t)dptr);
    return 0;
}
CUresult cuMemcpyHtoD_v2(CUdeviceptr dst, const void *src, size_t n) {
    if (n == 0) return 999; // Regression guard: Rust must short-circuit len==0 before FFI
    memcpy((void*)(uintptr_t)dst, src, n);
    return 0;
}
CUresult cuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t n) {
    if (n == 0) return 999; // Regression guard: Rust must short-circuit len==0 before FFI
    memcpy(dst, (const void*)(uintptr_t)src, n);
    return 0;
}
CUresult cuMemcpyDtoD_v2(CUdeviceptr dst, CUdeviceptr src, size_t n) {
    if (n == 0) return 999;
    // Deliberately use memcpy (not memmove) to prove overlapping D2D is staged by Rust
    memcpy((void*)(uintptr_t)dst, (const void*)(uintptr_t)src, n);
    return 0;
}
CUresult cuPointerSetAttribute(const void *val, unsigned int attr, CUdeviceptr ptr) {
    (void)val; (void)attr; (void)ptr;
    return 0;
}
CUresult cuMemGetHandleForAddressRange(void *handle, CUdeviceptr dptr, size_t size, int type, uint64_t flags) {
    (void)dptr; (void)size; (void)type; (void)flags;
    int fd = dup(0);
    if (fd < 0) return 1;
    *(int*)handle = fd;
    return 0;
}
"#;

const FAKE_IBV_C: &str = r#"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct ibv_device { const char *name; uint16_t lid; };
struct ibv_cq;
struct ibv_qp;
struct ibv_send_wr;
struct ibv_wc;

struct ibv_context_ops {
    void *f0, *f1, *f2, *f3, *f4, *f5, *f6, *f7, *f8, *f9, *f10;
    int (*poll_cq)(struct ibv_cq *cq, int num_entries, struct ibv_wc *wc);
    void *f12, *f13, *f14, *f15, *f16, *f17, *f18, *f19, *f20, *f21, *f22, *f23, *f24;
    int (*post_send)(struct ibv_qp *qp, struct ibv_send_wr *wr, struct ibv_send_wr **bad_wr);
    void *f26, *f27, *f28, *f29, *f30, *f31;
};

struct ibv_context {
    struct ibv_device *device;
    struct ibv_context_ops ops;
};

struct ibv_pd { struct ibv_context *ctx; };

struct ibv_mr {
    struct ibv_context *context;
    struct ibv_pd *pd;
    void *addr;
    size_t length;
    uint32_t handle;
    uint32_t lkey;
    uint32_t rkey;
};

struct ibv_gid { uint8_t raw[16]; };

struct ibv_port_attr {
    int state;
    int max_mtu;
    int active_mtu;
    int gid_tbl_len;
    uint32_t port_cap_flags;
    uint32_t max_msg_sz;
    uint32_t bad_pkey_cntr;
    uint32_t qkey_viol_cntr;
    uint16_t pkey_tbl_len;
    uint16_t lid;
    uint16_t sm_lid;
    uint8_t lmc;
    uint8_t max_vl_num;
    uint8_t sm_sl;
    uint8_t subnet_timeout;
    uint8_t init_type_reply;
    uint8_t active_width;
    uint8_t active_speed;
    uint8_t phys_state;
    uint8_t link_layer;
    uint8_t flags;
    uint16_t port_cap_flags2;
    uint32_t active_speed_ex;
};

struct ibv_qp_cap {
    uint32_t max_send_wr;
    uint32_t max_recv_wr;
    uint32_t max_send_sge;
    uint32_t max_recv_sge;
    uint32_t max_inline_data;
};

struct ibv_qp_init_attr {
    void *qp_context;
    struct ibv_cq *send_cq;
    struct ibv_cq *recv_cq;
    void *srq;
    struct ibv_qp_cap cap;
    int qp_type;
    int sq_sig_all;
};

struct ibv_global_route {
    struct ibv_gid dgid;
    uint32_t flow_label;
    uint8_t sgid_index;
    uint8_t hop_limit;
    uint8_t traffic_class;
};

struct ibv_ah_attr {
    struct ibv_global_route grh;
    uint16_t dlid;
    uint8_t sl;
    uint8_t src_path_bits;
    uint8_t static_rate;
    uint8_t is_global;
    uint8_t port_num;
};

struct ibv_qp_attr {
    int qp_state;
    int cur_qp_state;
    int path_mtu;
    int path_mig_state;
    uint32_t qkey;
    uint32_t rq_psn;
    uint32_t sq_psn;
    uint32_t dest_qp_num;
    int qp_access_flags;
    struct ibv_qp_cap cap;
    struct ibv_ah_attr ah_attr;
    struct ibv_ah_attr alt_ah_attr;
    uint16_t pkey_index;
    uint16_t alt_pkey_index;
    uint8_t en_sqd_async_notify;
    uint8_t sq_draining;
    uint8_t max_rd_atomic;
    uint8_t max_dest_rd_atomic;
    uint8_t min_rnr_timer;
    uint8_t port_num;
    uint8_t timeout;
    uint8_t retry_cnt;
    uint8_t rnr_retry;
    uint8_t alt_port_num;
    uint8_t alt_timeout;
    uint32_t rate_limit;
};

struct ibv_sge {
    uint64_t addr;
    uint32_t length;
    uint32_t lkey;
};

struct ibv_send_wr_rdma {
    uint64_t remote_addr;
    uint32_t rkey;
    uint32_t pad[5];
};

struct ibv_send_wr {
    uint64_t wr_id;
    struct ibv_send_wr *next;
    struct ibv_sge *sg_list;
    int num_sge;
    int opcode;
    unsigned int send_flags;
    uint32_t imm_data;
    struct ibv_send_wr_rdma rdma;
    uint32_t qp_type_xrc;
    uint64_t tail_pad[4];
};

struct ibv_wc {
    uint64_t wr_id;
    int status;
    int opcode;
    uint32_t vendor_err;
    uint32_t byte_len;
    uint32_t imm_data;
    uint32_t qp_num;
    uint32_t src_qp;
    unsigned int wc_flags;
    uint16_t pkey_index;
    uint16_t slid;
    uint8_t sl;
    uint8_t dlid_path_bits;
};

#define MAX_CQ_ENTRIES 128

struct ibv_cq {
    struct ibv_context *context;
    struct ibv_wc queue[MAX_CQ_ENTRIES];
    int head;
    int count;
};

struct ibv_qp {
    struct ibv_context *context;
    void *qp_context;
    struct ibv_pd *pd;
    struct ibv_cq *send_cq;
    struct ibv_cq *recv_cq;
    void *srq;
    uint32_t handle;
    uint32_t qp_num;
    int state;
    int qp_type;
    uint64_t held_wr_ids[32];
    int held_count;
};

static struct ibv_device fake_devs[2] = {
    { "mlx5_fake0", 0x10 },
    { "mlx5_fake1", 0x20 },
};
static uint32_t next_qpn = 100;
static int mr_reg_counter = 0;

static void cq_push(struct ibv_cq *cq, uint64_t wr_id, int status, uint32_t qpn) {
    if (!cq || cq->count >= MAX_CQ_ENTRIES) return;
    int idx = (cq->head + cq->count) % MAX_CQ_ENTRIES;
    memset(&cq->queue[idx], 0, sizeof(struct ibv_wc));
    cq->queue[idx].wr_id = wr_id;
    cq->queue[idx].status = status;
    cq->queue[idx].qp_num = qpn;
    cq->count++;
}

static int fake_poll_cq(struct ibv_cq *cq, int num_entries, struct ibv_wc *wc) {
    if (!cq || !wc || num_entries <= 0) return -1;
    int n = 0;
    while (n < num_entries && cq->count > 0) {
        wc[n] = cq->queue[cq->head];
        cq->head = (cq->head + 1) % MAX_CQ_ENTRIES;
        cq->count--;
        n++;
    }
    return n;
}

static int fake_post_send(struct ibv_qp *qp, struct ibv_send_wr *wr, struct ibv_send_wr **bad_wr) {
    if (!qp || !wr || qp->state != 3 /* RTS */) {
        if (bad_wr) *bad_wr = wr;
        return -1;
    }
    if (getenv("FAKE_IBV_HOLD_WR")) {
        if (qp->held_count < 32) {
            qp->held_wr_ids[qp->held_count++] = wr->wr_id;
        }
        return 0;
    }
    if (wr->num_sge > 0 && wr->sg_list && wr->sg_list[0].length > 0) {
        void *local_ptr = (void*)(uintptr_t)wr->sg_list[0].addr;
        void *remote_ptr = (void*)(uintptr_t)wr->rdma.remote_addr;
        size_t len = wr->sg_list[0].length;
        if (wr->opcode == 0 /* IBV_WR_RDMA_WRITE */) {
            memcpy(remote_ptr, local_ptr, len);
        } else if (wr->opcode == 4 /* IBV_WR_RDMA_READ */) {
            memcpy(local_ptr, remote_ptr, len);
        }
    }
    cq_push(qp->send_cq, wr->wr_id, 0 /* IBV_WC_SUCCESS */, qp->qp_num);
    return 0;
}

struct ibv_device **ibv_get_device_list(int *num_devices) {
    if (getenv("FAKE_IBV_FAIL_DEVLIST")) {
        if (num_devices) *num_devices = 0;
        return NULL;
    }
    struct ibv_device **list = calloc(3, sizeof(struct ibv_device*));
    list[0] = &fake_devs[0];
    list[1] = &fake_devs[1];
    list[2] = NULL;
    if (num_devices) *num_devices = 2;
    return list;
}
void ibv_free_device_list(struct ibv_device **list) { free(list); }
const char *ibv_get_device_name(struct ibv_device *dev) { return dev ? dev->name : NULL; }

struct ibv_context *ibv_open_device(struct ibv_device *dev) {
    struct ibv_context *ctx = calloc(1, sizeof(struct ibv_context));
    ctx->device = dev;
    ctx->ops.poll_cq = fake_poll_cq;
    ctx->ops.post_send = fake_post_send;
    return ctx;
}
int ibv_close_device(struct ibv_context *ctx) { free(ctx); return 0; }

struct ibv_pd *ibv_alloc_pd(struct ibv_context *ctx) {
    struct ibv_pd *pd = calloc(1, sizeof(struct ibv_pd));
    pd->ctx = ctx;
    return pd;
}
int ibv_dealloc_pd(struct ibv_pd *pd) { free(pd); return 0; }

struct ibv_mr *ibv_reg_mr(struct ibv_pd *pd, void *addr, size_t length, int access) {
    (void)access;
    mr_reg_counter++;
    if (getenv("FAKE_IBV_FAIL_SECOND_MR") && (mr_reg_counter % 2 == 0)) return NULL;
    struct ibv_mr *mr = calloc(1, sizeof(struct ibv_mr));
    mr->context = pd ? pd->ctx : NULL;
    mr->pd = pd;
    mr->addr = addr;
    mr->length = length;
    mr->handle = 1;
    mr->lkey = 0x1111;
    mr->rkey = 0x2222;
    return mr;
}

struct ibv_mr *ibv_reg_mr_iova2(struct ibv_pd *pd, void *addr, size_t length, uint64_t iova, unsigned int access) {
    (void)iova;
    mr_reg_counter++;
    if (getenv("FAKE_IBV_FAIL_SECOND_MR") && (mr_reg_counter % 2 == 0)) return NULL;
    if ((access & (1u << 20)) == 0) return NULL; // verify IBV_ACCESS_RELAXED_ORDERING = 1 << 20
    struct ibv_mr *mr = calloc(1, sizeof(struct ibv_mr));
    mr->context = pd ? pd->ctx : NULL;
    mr->pd = pd;
    mr->addr = addr;
    mr->length = length;
    mr->handle = 3;
    mr->lkey = 0x5555;
    mr->rkey = 0x6666;
    return mr;
}

struct ibv_mr *ibv_reg_dmabuf_mr(struct ibv_pd *pd, uint64_t offset, size_t length, uint64_t iova, int fd, int access) {
    (void)offset; (void)access;
    if (getenv("FAKE_IBV_FAIL_REG") || fd < 0) return NULL;
    struct ibv_mr *mr = calloc(1, sizeof(struct ibv_mr));
    mr->context = pd ? pd->ctx : NULL;
    mr->pd = pd;
    mr->addr = (void*)(uintptr_t)iova;
    mr->length = length;
    mr->handle = 2;
    mr->lkey = 0x3333;
    mr->rkey = 0x4444;
    return mr;
}
int ibv_dereg_mr(struct ibv_mr *mr) { free(mr); return 0; }

struct ibv_cq *ibv_create_cq(struct ibv_context *ctx, int cqe, void *cq_ctx, void *channel, int comp_vec) {
    (void)cqe; (void)cq_ctx; (void)channel; (void)comp_vec;
    struct ibv_cq *cq = calloc(1, sizeof(struct ibv_cq));
    cq->context = ctx;
    return cq;
}
int ibv_destroy_cq(struct ibv_cq *cq) { free(cq); return 0; }

struct ibv_qp *ibv_create_qp(struct ibv_pd *pd, struct ibv_qp_init_attr *init_attr) {
    if (!pd || !init_attr) return NULL;
    struct ibv_qp *qp = calloc(1, sizeof(struct ibv_qp));
    qp->context = pd->ctx;
    qp->pd = pd;
    qp->send_cq = init_attr->send_cq;
    qp->recv_cq = init_attr->recv_cq;
    qp->qp_num = next_qpn++;
    qp->state = 0; // RESET
    qp->qp_type = init_attr->qp_type;
    return qp;
}

int ibv_modify_qp(struct ibv_qp *qp, struct ibv_qp_attr *attr, int attr_mask) {
    if (!qp || !attr) return -1;
    if (attr_mask & 1) {
        int next = attr->qp_state;
        // Validate standard RC state transitions
        if (next == 1 && qp->state != 0) return -1; // RESET -> INIT
        if (next == 2 && qp->state != 1) return -1; // INIT -> RTR
        if (next == 3 && qp->state != 2) return -1; // RTR -> RTS
        if (next == 6 /* ERR */) {
            for (int i = 0; i < qp->held_count; i++) {
                cq_push(qp->send_cq, qp->held_wr_ids[i], 5 /* IBV_WC_WR_FLUSH_ERR */, qp->qp_num);
            }
            qp->held_count = 0;
        }
        qp->state = next;
    }
    return 0;
}
int ibv_destroy_qp(struct ibv_qp *qp) { free(qp); return 0; }

int ibv_query_port(struct ibv_context *ctx, uint8_t port_num, struct ibv_port_attr *attr) {
    (void)port_num;
    if (!ctx || !attr) return -1;
    memset(attr, 0, sizeof(*attr));
    attr->state = 4; // ACTIVE
    attr->active_mtu = 5; // 4096
    attr->lid = ctx->device ? ctx->device->lid : 0x10;
    attr->link_layer = 2; // Ethernet / RoCEv2
    return 0;
}

int ibv_query_gid(struct ibv_context *ctx, uint8_t port_num, int index, struct ibv_gid *gid) {
    (void)port_num; (void)index;
    if (!ctx || !gid) return -1;
    memset(gid, 0, sizeof(*gid));
    gid->raw[0] = 0xfe;
    gid->raw[1] = 0x80;
    gid->raw[15] = ctx->device ? (uint8_t)ctx->device->lid : 1;
    return 0;
}
"#;

#[test]
fn ffi_shim_exercises_cuda_memory_space_and_ibv_loader() {
    if Command::new("cc").arg("--version").output().is_err() {
        eprintln!("skipping FFI shim test: `cc` not found in PATH");
        return;
    }

    let tmp = tempfile::tempdir().unwrap();
    let cuda_c = tmp.path().join("fake_cuda.c");
    let ibv_c = tmp.path().join("fake_ibv.c");
    let cuda_so = tmp.path().join("libcuda.so.1");
    let ibv_so = tmp.path().join("libibverbs.so.1");

    std::fs::write(&cuda_c, FAKE_CUDA_C).unwrap();
    std::fs::write(&ibv_c, FAKE_IBV_C).unwrap();

    for (src, dst) in [(&cuda_c, &cuda_so), (&ibv_c, &ibv_so)] {
        let out = Command::new("cc")
            .args(["-shared", "-fPIC", "-O2"])
            .arg(src)
            .arg("-o")
            .arg(dst)
            .output()
            .expect("failed to invoke cc");
        assert!(
            out.status.success(),
            "cc failed for {}: {}",
            dst.display(),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let exe = std::env::current_exe().unwrap();
    let child = Command::new(exe)
        .env("LD_LIBRARY_PATH", tmp.path())
        .args(["--exact", "ffi_shim_child_entry", "--ignored", "--nocapture"])
        .output()
        .expect("failed to spawn FFI shim child test");

    assert!(
        child.status.success(),
        "FFI shim child failed!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&child.stdout),
        String::from_utf8_lossy(&child.stderr)
    );
}

#[test]
#[ignore]
fn ffi_shim_child_entry() {
    use magnum::backend::ibv::{
        permission_to_ibv_access, IbvConfig, IbvLoader, IbvRdmaBackend,
        IBV_ACCESS_RELAXED_ORDERING,
    };
    use magnum::backend::{GdrRegistrationKind, MemoryRegSpec, RdmaBackend, RdmaWr, WcStatus};
    use magnum::memory::cuda::{CudaLoader, CudaMemorySpace};
    use magnum::memory::MemorySpace;
    use magnum::topology::MemType;
    use magnum::types::{EndpointId, NicId, OpCode, Permission, SliceId};
    use std::sync::{Arc, Barrier};

    // -----------------------------------------------------------------------
    // 1. CudaLoader + CudaMemorySpace + FFI regression suite
    // -----------------------------------------------------------------------
    let loader = CudaLoader::load().expect("fake libcuda.so.1 should load");
    assert_eq!(loader.device_count().unwrap(), 2);
    assert!(loader.device_supports_dmabuf(0));
    assert_eq!(loader.device_pci_bus_id(0).unwrap(), "0000:11:00.0");
    assert_eq!(loader.device_pci_bus_id(1).unwrap(), "0000:21:00.0");

    // Regression: device ordinal 1 << 32 must NOT truncate to 0 as c_int
    let huge_ordinal = 1usize << 32;
    assert!(!loader.device_supports_dmabuf(huge_ordinal));
    assert!(loader.device_pci_bus_id(huge_ordinal).is_err());

    let mem = CudaMemorySpace::new(loader);
    assert!(mem
        .allocate_at(64, &format!("cuda:{huge_ordinal}"))
        .is_err());

    let host_a = mem.allocate_at(4096, "cpu:0").unwrap();
    let host_b = mem.allocate_at(4096, "cpu:0").unwrap();
    let gpu_0 = mem.allocate_at(4096, "cuda:0").unwrap();
    let gpu_1 = mem.allocate_at(4096, "cuda:1").unwrap();

    let payload: Vec<u8> = (0..4096).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
    mem.write(host_a, 0, &payload).unwrap();
    // H2D -> Multi-GPU D2D -> D2H round-trip
    mem.copy_between(host_a, gpu_0, 4096).unwrap();
    mem.copy_between(gpu_0, gpu_1, 4096).unwrap();
    assert_eq!(mem.read(gpu_1, 0, 4096).unwrap(), payload);

    // Regression: overlapping same-device D2D (forward & backward) preserves exact memmove semantics
    let overlap_data: Vec<u8> = (0..256).map(|i| i as u8).collect();
    mem.write(gpu_0, 0, &overlap_data).unwrap();
    mem.copy_between(gpu_0, gpu_0 + 64, 192).unwrap();
    assert_eq!(mem.read(gpu_0 + 64, 0, 192).unwrap(), &overlap_data[..192]);
    mem.write(gpu_0, 0, &overlap_data).unwrap();
    mem.copy_between(gpu_0 + 64, gpu_0, 192).unwrap();
    assert_eq!(mem.read(gpu_0, 0, 192).unwrap(), &overlap_data[64..256]);

    // Regression: zero-length read/write/copy validates bounds AND does not invoke FFI with len=0
    assert!(mem.read(gpu_0, 0, 0).unwrap().is_empty());
    mem.write(gpu_0, 0, &[]).unwrap();
    mem.copy_between(gpu_0, gpu_1, 0).unwrap();
    assert!(mem.read(0xdead_beef, 0, 0).is_err());
    assert!(mem.write(0xdead_beef, 0, &[]).is_err());
    assert!(mem.copy_between(0xdead_beef, gpu_1, 0).is_err());

    // Regression: cross-allocation OOB read/write rejected
    assert!(mem.read(gpu_0, 4090, 16).is_err());
    assert!(mem.write(gpu_0, 4090, &[1u8; 16]).is_err());

    // DMA-BUF export & close
    let dmabuf = mem
        .export_dmabuf(gpu_0, 4096)
        .unwrap()
        .expect("fake libcuda should export DMA-BUF fd");
    assert!(dmabuf.fd >= 0);

    // -----------------------------------------------------------------------
    // 2. IbvLoader regression checks
    // -----------------------------------------------------------------------
    assert_eq!(IBV_ACCESS_RELAXED_ORDERING, 1 << 20);

    let ibv = Arc::new(IbvLoader::load().expect("fake libibverbs.so.1 should load"));
    assert!(ibv.supports_dmabuf());
    assert!(ibv.supports_reg_mr_iova2());
    assert_eq!(
        ibv.list_device_names().unwrap(),
        vec!["mlx5_fake0", "mlx5_fake1"]
    );
    assert!(ibv.probe_device("mlx5_fake0").unwrap());

    // Regression: ibv_get_device_list returning NULL must return Err, not Ok(vec![])
    std::env::set_var("FAKE_IBV_FAIL_DEVLIST", "1");
    assert!(ibv.list_device_names().is_err());
    assert!(ibv.probe_device("mlx5_fake0").is_err());
    std::env::remove_var("FAKE_IBV_FAIL_DEVLIST");

    // FD-leak oracle: count open FDs in /proc/self/fd before & after 20 DMA-BUF cycles
    let count_open_fds = || -> usize {
        std::fs::read_dir("/proc/self/fd")
            .map(|rd| rd.count())
            .unwrap_or(0)
    };
    let fds_before = count_open_fds();

    // -----------------------------------------------------------------------
    // 3. Full `IbvRdmaBackend` (`impl RdmaBackend`) end-to-end lifecycle
    // -----------------------------------------------------------------------
    {
        let backend = IbvRdmaBackend::open(
            Arc::clone(&ibv),
            IbvConfig {
                num_shards: 2,
                use_relaxed_ordering: true,
                ..IbvConfig::default()
            },
        )
        .expect("IbvRdmaBackend::open should succeed");

        let devs = backend.devices();
        assert_eq!(devs.len(), 2);
        assert_eq!(devs[0].name, "mlx5_fake0");
        assert_eq!(devs[0].lid, 0x10);
        assert_eq!(devs[1].name, "mlx5_fake1");
        assert_eq!(devs[1].lid, 0x20);

        let caps = backend.capabilities();
        assert!(caps.sharded_cq);
        assert!(caps.gdr);
        assert!(caps.dmabuf);

        // Register host memory across both NICs via ibv_reg_mr_iova2 (relaxed ordering)
        let mr_src = backend
            .register_memory(&MemoryRegSpec::host(host_a, 4096, Permission::GlobalReadWrite))
            .unwrap();
        assert_eq!(mr_src.gdr_kind, GdrRegistrationKind::Host);
        assert_eq!(mr_src.lkeys, vec![0x5555, 0x5555]);
        assert_eq!(mr_src.rkeys, vec![0x6666, 0x6666]);

        let mr_dst = backend
            .register_memory(&MemoryRegSpec::host(host_b, 4096, Permission::GlobalReadWrite))
            .unwrap();

        // Register GPU memory via DMA-BUF GDR
        let mr_gpu = backend
            .register_memory(&MemoryRegSpec {
                addr: gpu_0,
                length: 4096,
                perm: Permission::GlobalReadWrite,
                mem_type: MemType::Cuda,
                device_id: 0,
                dmabuf: Some(dmabuf),
            })
            .unwrap();
        assert_eq!(mr_gpu.gdr_kind, GdrRegistrationKind::DmaBuf);
        assert_eq!(mr_gpu.lkeys, vec![0x3333, 0x3333]);

        // Multi-NIC MR rollback on 2nd device failure
        std::env::set_var("FAKE_IBV_FAIL_SECOND_MR", "1");
        assert!(backend
            .register_memory(&MemoryRegSpec::host(host_a, 4096, Permission::LocalReadWrite))
            .is_err());
        std::env::remove_var("FAKE_IBV_FAIL_SECOND_MR");

        // Create & connect endpoint QPs (RESET -> INIT -> RTR -> RTS)
        backend.register_peer_devices("peer-node", &devs);
        let ep_id = EndpointId(1);
        let (qps, notify_qp) = backend.create_endpoint_qps(ep_id, NicId(0), 2).unwrap();
        assert_eq!(qps.len(), 2);
        assert!(notify_qp >= 100);
        backend
            .connect_endpoint_qps(ep_id, "peer-node", "mlx5_fake0", &qps, notify_qp)
            .unwrap();

        // RDMA Write on shard 1: verify shard isolation & real memory copy
        mem.write(host_a, 0, &payload).unwrap();
        backend
            .post_rdma(RdmaWr {
                shard_id: 1,
                slice_id: SliceId(42),
                ep_id,
                qp_index: 0,
                opcode: OpCode::Write,
                local_nic: NicId(0),
                source_addr: host_a,
                lkey: mr_src.lkeys[0],
                peer_segment_name: "peer-node".into(),
                remote_nic: NicId(0),
                target_addr: host_b,
                rkey: mr_dst.rkeys[0],
                length: 4096,
            })
            .unwrap();

        // Shard 0 must NOT steal shard 1's completion
        assert!(backend.poll_cq(Some(0), 16).unwrap().is_empty());
        let wcs = backend.poll_cq(Some(1), 16).unwrap();
        assert_eq!(wcs.len(), 1);
        assert_eq!(wcs[0].slice_id, SliceId(42));
        assert_eq!(wcs[0].status, WcStatus::Success);
        assert_eq!(mem.read(host_b, 0, 4096).unwrap(), payload);

        // RDMA Read on shard 0
        mem.write(host_a, 0, &vec![0u8; 4096]).unwrap();
        backend
            .post_rdma(RdmaWr {
                shard_id: 0,
                slice_id: SliceId(43),
                ep_id,
                qp_index: 1,
                opcode: OpCode::Read,
                local_nic: NicId(0),
                source_addr: host_a,
                lkey: mr_src.lkeys[0],
                peer_segment_name: "peer-node".into(),
                remote_nic: NicId(0),
                target_addr: host_b,
                rkey: mr_dst.rkeys[0],
                length: 4096,
            })
            .unwrap();
        let wcs = backend.poll_cq(Some(0), 16).unwrap();
        assert_eq!(wcs.len(), 1);
        assert_eq!(wcs[0].slice_id, SliceId(43));
        assert_eq!(wcs[0].status, WcStatus::Success);
        assert_eq!(mem.read(host_a, 0, 4096).unwrap(), payload);

        // Hold WR + reset_endpoint_qps -> verify IBV_WC_WR_FLUSH_ERR completion
        std::env::set_var("FAKE_IBV_HOLD_WR", "1");
        backend
            .post_rdma(RdmaWr {
                shard_id: 1,
                slice_id: SliceId(99),
                ep_id,
                qp_index: 0,
                opcode: OpCode::Write,
                local_nic: NicId(0),
                source_addr: host_a,
                lkey: mr_src.lkeys[0],
                peer_segment_name: "peer-node".into(),
                remote_nic: NicId(0),
                target_addr: host_b,
                rkey: mr_dst.rkeys[0],
                length: 64,
            })
            .unwrap();
        std::env::remove_var("FAKE_IBV_HOLD_WR");

        backend.reset_endpoint_qps(ep_id).unwrap();
        let flushed = backend.poll_cq(Some(1), 16).unwrap();
        assert_eq!(flushed.len(), 1);
        assert_eq!(flushed[0].slice_id, SliceId(99));
        assert_eq!(flushed[0].status, WcStatus::FlushErr);

        // Posting to a reset/ERR endpoint must fail cleanly
        assert!(backend
            .post_rdma(RdmaWr {
                shard_id: 0,
                slice_id: SliceId(100),
                ep_id,
                qp_index: 0,
                opcode: OpCode::Write,
                local_nic: NicId(0),
                source_addr: host_a,
                lkey: mr_src.lkeys[0],
                peer_segment_name: "peer-node".into(),
                remote_nic: NicId(0),
                target_addr: host_b,
                rkey: mr_dst.rkeys[0],
                length: 64,
            })
            .is_err());

        backend.destroy_endpoint_qps(ep_id).unwrap();
        backend.unregister_memory(mr_gpu.handle).unwrap();
        backend.unregister_memory(mr_dst.handle).unwrap();
        backend.unregister_memory(mr_src.handle).unwrap();
    }

    // Repeated DMA-BUF export -> reg_dmabuf_mr -> dereg_mr -> close_dmabuf must leak 0 FDs
    unsafe {
        let access = permission_to_ibv_access(Permission::GlobalReadWrite);
        let pd = ibv.alloc_pd(std::ptr::null_mut()).unwrap();
        for _ in 0..20 {
            let db = mem.export_dmabuf(gpu_0, 4096).unwrap().unwrap();
            let mr = ibv
                .reg_dmabuf_mr(pd, db.offset, 4096, gpu_0, db.fd, access)
                .unwrap();
            ibv.dereg_mr(mr).unwrap();
            mem.close_dmabuf(db);
        }
        std::env::set_var("FAKE_IBV_FAIL_REG", "1");
        let db = mem.export_dmabuf(gpu_0, 4096).unwrap().unwrap();
        assert!(ibv
            .reg_dmabuf_mr(pd, db.offset, 4096, gpu_0, db.fd, access)
            .is_err());
        mem.close_dmabuf(db);
        std::env::remove_var("FAKE_IBV_FAIL_REG");
        ibv.dealloc_pd(pd).unwrap();
    }
    mem.close_dmabuf(dmabuf);

    let fds_after = count_open_fds();
    assert!(
        fds_after <= fds_before,
        "DMA-BUF FD leak detected: before={fds_before}, after={fds_after}"
    );

    // CUDA alloc failure path returns Transport error cleanly
    std::env::set_var("FAKE_CUDA_FAIL_ALLOC", "1");
    assert!(mem.allocate_at(4096, "cuda:0").is_err());
    std::env::remove_var("FAKE_CUDA_FAIL_ALLOC");

    // Multi-GPU concurrent context-switch stress
    {
        let barrier = Arc::new(Barrier::new(4));
        let mut ctx_handles = Vec::new();
        for tid in 0..4usize {
            let m = Arc::clone(&mem);
            let b = Arc::clone(&barrier);
            let target = if tid % 2 == 0 { gpu_0 } else { gpu_1 };
            ctx_handles.push(std::thread::spawn(move || {
                b.wait();
                for _ in 0..15 {
                    m.copy_between(host_a, target, 4096).unwrap();
                }
            }));
        }
        for h in ctx_handles {
            h.join().unwrap();
        }
    }

    // Concurrent PinnedCopyLock safety: copy_between racing with free() on the same GPU buffer
    for _ in 0..10 {
        let race_gpu = mem.allocate_at(4096, "cuda:0").unwrap();
        let barrier = Arc::new(Barrier::new(5));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let m = Arc::clone(&mem);
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                let _ = m.copy_between(host_a, race_gpu, 4096);
            }));
        }
        {
            let m = Arc::clone(&mem);
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                m.free(race_gpu).unwrap();
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    mem.free(gpu_1).unwrap();
    mem.free(gpu_0).unwrap();
    mem.free(host_b).unwrap();
    mem.free(host_a).unwrap();
}
