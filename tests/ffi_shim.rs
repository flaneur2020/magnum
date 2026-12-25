//! Fake `libcuda.so.1` and `libibverbs.so.1` C-ABI shim harness.
//!
//! Compiles tiny in-memory C shared libraries (`libcuda.so.1`, `libibverbs.so.1`)
//! into a temporary directory and spawns a child test process with `LD_LIBRARY_PATH`
//! pointing to them so CI exercises the REAL `unsafe` FFI code paths in
//! `CudaLoader`, `CudaMemorySpace` (including `PinnedCopyLock` and DMA-BUF export),
//! and `IbvLoader` (`ibv_reg_mr` + `ibv_reg_dmabuf_mr`) on CPU-only Linux runners.

#![cfg(all(target_os = "linux", feature = "cuda", feature = "ibverbs"))]

use std::process::Command;

const FAKE_CUDA_C: &str = r#"
#include <stdint.h>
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
    memcpy((void*)(uintptr_t)dst, src, n);
    return 0;
}
CUresult cuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t n) {
    memcpy(dst, (const void*)(uintptr_t)src, n);
    return 0;
}
CUresult cuMemcpyDtoD_v2(CUdeviceptr dst, CUdeviceptr src, size_t n) {
    memmove((void*)(uintptr_t)dst, (const void*)(uintptr_t)src, n);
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

struct ibv_device { const char *name; };
struct ibv_context { int dummy; };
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

static struct ibv_device fake_dev = { "mlx5_fake0" };

struct ibv_device **ibv_get_device_list(int *num_devices) {
    struct ibv_device **list = calloc(2, sizeof(struct ibv_device*));
    list[0] = &fake_dev;
    list[1] = NULL;
    if (num_devices) *num_devices = 1;
    return list;
}
void ibv_free_device_list(struct ibv_device **list) { free(list); }
const char *ibv_get_device_name(struct ibv_device *dev) { return dev ? dev->name : NULL; }
struct ibv_context *ibv_open_device(struct ibv_device *dev) {
    (void)dev;
    return calloc(1, sizeof(struct ibv_context));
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
"#;

#[test]
fn ffi_shim_exercises_cuda_memory_space_and_ibv_loader() {
    // Check that a C compiler is available on this machine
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
    use magnum::backend::ibv::{permission_to_ibv_access, IbvLoader};
    use magnum::memory::cuda::{CudaLoader, CudaMemorySpace};
    use magnum::memory::MemorySpace;
    use magnum::types::Permission;
    use std::sync::{Arc, Barrier};

    // 1. Exercise CudaLoader + CudaMemorySpace (H2D, D2H, D2D, H2H, DMA-BUF, PinnedCopyLock)
    let loader = CudaLoader::load().expect("fake libcuda.so.1 should load");
    assert_eq!(loader.device_count().unwrap(), 2);
    assert!(loader.device_supports_dmabuf(0));

    let mem = CudaMemorySpace::new(loader);
    let host_a = mem.allocate_at(4096, "cpu:0").unwrap();
    let gpu_0 = mem.allocate_at(4096, "cuda:0").unwrap();
    let gpu_1 = mem.allocate_at(4096, "cuda:1").unwrap();

    let payload: Vec<u8> = (0..4096).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
    mem.write(host_a, 0, &payload).unwrap();
    // H2D -> D2D -> D2H round-trip
    mem.copy_between(host_a, gpu_0, 4096).unwrap();
    mem.copy_between(gpu_0, gpu_1, 4096).unwrap();
    assert_eq!(mem.read(gpu_1, 0, 4096).unwrap(), payload);

    // DMA-BUF export & close
    let dmabuf = mem
        .export_dmabuf(gpu_0, 4096)
        .unwrap()
        .expect("fake libcuda should export DMA-BUF fd");
    assert!(dmabuf.fd >= 0);

    // 2. Exercise IbvLoader with fake libibverbs.so.1 (both ibv_reg_mr & ibv_reg_dmabuf_mr)
    let ibv = IbvLoader::load().expect("fake libibverbs.so.1 should load");
    assert!(ibv.supports_dmabuf());
    assert_eq!(ibv.list_device_names().unwrap(), vec!["mlx5_fake0"]);
    assert!(ibv.probe_device("mlx5_fake0").unwrap());

    // FD-leak oracle: count open FDs in /proc/self/fd before & after 20 DMA-BUF cycles
    let count_open_fds = || -> usize {
        std::fs::read_dir("/proc/self/fd")
            .map(|rd| rd.count())
            .unwrap_or(0)
    };
    let fds_before = count_open_fds();

    unsafe {
        let access = permission_to_ibv_access(Permission::GlobalReadWrite);
        let pd = ibv.alloc_pd(std::ptr::null_mut()).unwrap();
        let mr_host = ibv.reg_mr(pd, host_a as *mut _, 4096, access).unwrap();
        assert_eq!((*mr_host).lkey, 0x1111);
        assert_eq!((*mr_host).rkey, 0x2222);

        let mr_dma = ibv
            .reg_dmabuf_mr(pd, dmabuf.offset, 4096, gpu_0, dmabuf.fd, access)
            .unwrap();
        assert_eq!((*mr_dma).lkey, 0x3333);
        assert_eq!((*mr_dma).rkey, 0x4444);

        ibv.dereg_mr(mr_dma).unwrap();
        ibv.dereg_mr(mr_host).unwrap();

        // Repeated DMA-BUF export -> reg_dmabuf_mr -> dereg_mr -> close_dmabuf must leak 0 FDs
        for _ in 0..20 {
            let db = mem.export_dmabuf(gpu_0, 4096).unwrap().unwrap();
            let mr = ibv
                .reg_dmabuf_mr(pd, db.offset, 4096, gpu_0, db.fd, access)
                .unwrap();
            ibv.dereg_mr(mr).unwrap();
            mem.close_dmabuf(db);
        }

        // Error-path test: ibv_reg_dmabuf_mr failure returns Err and leaks 0 FDs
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

    // Multi-GPU concurrent context-switch stress (exercises lock-free cuCtxSetCurrent)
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

    // 3. Concurrent PinnedCopyLock safety: copy_between racing with free() on the same GPU buffer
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
    mem.free(host_a).unwrap();
}
