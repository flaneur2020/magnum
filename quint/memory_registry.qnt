// Formal specification of `magnum`'s MemoryRegistry lifecycle (`src/engine/memory_registry.rs`).
//
// Models host/GPU allocation, direct & host-staged RDMA MR registration with RAII rollback,
// serialized concurrent unregistration, transient HCA deregistration failures, control-plane
// publish failures, and safe backing-memory deallocation—proving:
//   1. Zero DMA Use-After-Free (`inv_no_dma_uaf`)
//   2. Zero HCA MR leaks (`inv_mr_registry_bijection`)
//   3. Zero companion host staging-buffer leaks (`inv_staging_conservation`)
module memory_registry {

  type Addr = int
  type MrHandle = int

  type RegStatus =
    | RActive
    | RUnregistering

  type RegEntry = {
    handle: MrHandle,
    staged: bool,
    status: RegStatus
  }

  type ActionTag = {
    kind: str,
    arg1: int,
    arg2: int,
    arg3: int
  }

  pure val USER_ADDRS: Set[Addr] = Set(1, 2, 3)
  pure val STAGING_OFFSET: int = 10

  pure def stagingAddr(a: Addr): Addr = a + STAGING_OFFSET

  pure def removeMrKey(m: MrHandle -> Addr, k: MrHandle): MrHandle -> Addr =
    m.keys().exclude(Set(k)).mapBy(x => m.get(x))

  pure def removeRegKey(m: Addr -> RegEntry, k: Addr): Addr -> RegEntry =
    m.keys().exclude(Set(k)).mapBy(x => m.get(x))

  // =========================================================================
  // State variables
  // =========================================================================
  var next_mr: int
  var backing_mem: Set[Addr]
  var hca_mrs: MrHandle -> Addr
  var reg_state: Addr -> RegEntry
  var pins: Addr -> int
  var published: Set[Addr]
  var last_action: ActionTag

  action init = all {
    next_mr' = 1,
    backing_mem' = Set(),
    hca_mrs' = Map(),
    reg_state' = Map(),
    pins' = USER_ADDRS.mapBy(_ => 0),
    published' = Set(),
    last_action' = { kind: "Init", arg1: 0, arg2: 0, arg3: 0 },
  }

  // =========================================================================
  // Actions
  // =========================================================================

  // Allocate & directly register user buffer `a` (success path).
  action allocateDirectOk(a: Addr): bool = all {
    USER_ADDRS.contains(a),
    not(backing_mem.contains(a)),
    not(reg_state.keys().contains(a)),
    val h = next_mr
    all {
      next_mr' = next_mr + 1,
      backing_mem' = backing_mem.union(Set(a)),
      hca_mrs' = hca_mrs.put(h, a),
      reg_state' = reg_state.put(a, { handle: h, staged: false, status: RActive }),
      pins' = pins,
      published' = published.union(Set(a)),
      last_action' = { kind: "AllocateDirectOk", arg1: a, arg2: 0, arg3: 0 },
    }
  }

  // Allocate & directly register `a`, but HCA register or publish_segment fails:
  // RegistrationGuard rolls back MR and `allocate` frees `a`.
  action allocateDirectRollback(a: Addr): bool = all {
    USER_ADDRS.contains(a),
    not(backing_mem.contains(a)),
    not(reg_state.keys().contains(a)),
    next_mr' = next_mr,
    backing_mem' = backing_mem,
    hca_mrs' = hca_mrs,
    reg_state' = reg_state,
    pins' = pins,
    published' = published,
    last_action' = { kind: "AllocateDirectRollback", arg1: a, arg2: 0, arg3: 0 },
  }

  // Allocate GPU buffer `a` with companion NUMA-local host staging buffer `a + 10` (success path).
  action allocateStagedOk(a: Addr): bool = all {
    USER_ADDRS.contains(a),
    not(backing_mem.contains(a)),
    not(backing_mem.contains(stagingAddr(a))),
    not(reg_state.keys().contains(a)),
    val h = next_mr
    val stg = stagingAddr(a)
    all {
      next_mr' = next_mr + 1,
      backing_mem' = backing_mem.union(Set(a, stg)),
      hca_mrs' = hca_mrs.put(h, stg),
      reg_state' = reg_state.put(a, { handle: h, staged: true, status: RActive }),
      pins' = pins,
      published' = published.union(Set(a)),
      last_action' = { kind: "AllocateStagedOk", arg1: a, arg2: 0, arg3: 0 },
    }
  }

  // Allocate staged GPU buffer `a`, but HCA register or publish_segment fails:
  // RegistrationGuard deregisters MR & frees staging buffer; `allocate` frees `a`.
  action allocateStagedRollback(a: Addr): bool = all {
    USER_ADDRS.contains(a),
    not(backing_mem.contains(a)),
    not(reg_state.keys().contains(a)),
    next_mr' = next_mr,
    backing_mem' = backing_mem,
    hca_mrs' = hca_mrs,
    reg_state' = reg_state,
    pins' = pins,
    published' = published,
    last_action' = { kind: "AllocateStagedRollback", arg1: a, arg2: 0, arg3: 0 },
  }

  // Active transfer slice pins a registered buffer (blocks unregister/free until terminal).
  action pinBuffer(a: Addr): bool = all {
    reg_state.keys().contains(a),
    reg_state.get(a).status == RActive,
    pins.get(a) < 2,
    next_mr' = next_mr,
    backing_mem' = backing_mem,
    hca_mrs' = hca_mrs,
    reg_state' = reg_state,
    pins' = pins.put(a, pins.get(a) + 1),
    published' = published,
    last_action' = { kind: "PinBuffer", arg1: a, arg2: 0, arg3: 0 },
  }

  // Terminal slice releases its pin on buffer `a`.
  action unpinBuffer(a: Addr): bool = all {
    USER_ADDRS.contains(a),
    pins.get(a) > 0,
    next_mr' = next_mr,
    backing_mem' = backing_mem,
    hca_mrs' = hca_mrs,
    reg_state' = reg_state,
    pins' = pins.put(a, pins.get(a) - 1),
    published' = published,
    last_action' = { kind: "UnpinBuffer", arg1: a, arg2: 0, arg3: 0 },
  }

  // Phase 1 of unregister: atomically claim `RUnregistering` only when `pins == 0`.
  action beginUnregister(a: Addr): bool = all {
    reg_state.keys().contains(a),
    pins.get(a) == 0,
    val entry = reg_state.get(a)
    all {
      entry.status == RActive,
      next_mr' = next_mr,
      backing_mem' = backing_mem,
      hca_mrs' = hca_mrs,
      reg_state' = reg_state.put(a, { ...entry, status: RUnregistering }),
      pins' = pins,
      published' = published,
      last_action' = { kind: "BeginUnregister", arg1: a, arg2: 0, arg3: 0 },
    }
  }

  // Phase 2a: HCA deregister fails -> clear `RUnregistering`, keep MR & backing memory intact.
  action finishUnregisterHcaErr(a: Addr): bool = all {
    reg_state.keys().contains(a),
    val entry = reg_state.get(a)
    all {
      entry.status == RUnregistering,
      next_mr' = next_mr,
      backing_mem' = backing_mem,
      hca_mrs' = hca_mrs,
      reg_state' = reg_state.put(a, { ...entry, status: RActive }),
      pins' = pins,
      published' = published,
      last_action' = { kind: "FinishUnregisterHcaErr", arg1: a, arg2: 0, arg3: 0 },
    }
  }

  // Phase 2b: HCA deregister succeeds -> remove MR & staging buffer; optionally also free `a`
  // (modeling `free()` which frees `a` even if `publish_segment` fails!).
  action finishUnregisterOk(a: Addr, alsoFree: bool, publishOk: bool): bool = all {
    reg_state.keys().contains(a),
    val entry = reg_state.get(a)
    val freedSet =
      if (alsoFree and entry.staged) Set(a, stagingAddr(a))
      else if (alsoFree) Set(a)
      else if (entry.staged) Set(stagingAddr(a))
      else Set()
    all {
      entry.status == RUnregistering,
      next_mr' = next_mr,
      backing_mem' = backing_mem.exclude(freedSet),
      hca_mrs' = removeMrKey(hca_mrs, entry.handle),
      reg_state' = removeRegKey(reg_state, a),
      pins' = pins,
      published' = if (publishOk) published.exclude(Set(a)) else published,
      last_action' = {
        kind: "FinishUnregisterOk",
        arg1: a,
        arg2: if (alsoFree) 1 else 0,
        arg3: if (publishOk) 1 else 0
      },
    }
  }

  // Free an unregistered buffer `a` directly (`unregister` returned `NotFound`).
  action freeUnregistered(a: Addr): bool = all {
    USER_ADDRS.contains(a),
    backing_mem.contains(a),
    not(reg_state.keys().contains(a)),
    next_mr' = next_mr,
    backing_mem' = backing_mem.exclude(Set(a)),
    hca_mrs' = hca_mrs,
    reg_state' = reg_state,
    pins' = pins,
    published' = published,
    last_action' = { kind: "FreeUnregistered", arg1: a, arg2: 0, arg3: 0 },
  }

  action step = any {
    nondet a = USER_ADDRS.oneOf()
    any {
      allocateDirectOk(a),
      allocateDirectRollback(a),
      allocateStagedOk(a),
      allocateStagedRollback(a),
      pinBuffer(a),
      unpinBuffer(a),
      beginUnregister(a),
      finishUnregisterHcaErr(a),
      finishUnregisterOk(a, false, true),
      finishUnregisterOk(a, false, false),
      finishUnregisterOk(a, true, true),
      finishUnregisterOk(a, true, false),
      freeUnregistered(a),
    }
  }

  // =========================================================================
  // Safety Invariants
  // =========================================================================

  // 1. DMA Use-After-Free impossibility: every live HCA MR points to live backing memory.
  val inv_no_dma_uaf: bool =
    hca_mrs.keys().forall(h => backing_mem.contains(hca_mrs.get(h)))

  // 2. Bijection between `reg_state` and `hca_mrs` (zero leaked HCA MRs).
  val inv_mr_registry_bijection: bool = all {
    reg_state.keys().forall(a => {
      val e = reg_state.get(a)
      val expectedAddr = if (e.staged) stagingAddr(a) else a
      hca_mrs.keys().contains(e.handle) and hca_mrs.get(e.handle) == expectedAddr
    }),
    hca_mrs.keys().size() == reg_state.keys().size()
  }

  // 3. Companion staging-buffer conservation (zero leaked staging buffers).
  val inv_staging_conservation: bool =
    USER_ADDRS.forall(a =>
      backing_mem.contains(stagingAddr(a))
        == (reg_state.keys().contains(a) and reg_state.get(a).staged)
    )

  // 4. Every registered user buffer has live backing memory.
  val inv_registered_backing_live: bool =
    reg_state.keys().forall(a => backing_mem.contains(a))

  // 5. Any pinned buffer is registered and active (never unregistering or freed).
  val inv_pinned_buffers_active: bool =
    USER_ADDRS.forall(a =>
      pins.get(a) >= 0 and (
        pins.get(a) > 0 implies (reg_state.keys().contains(a) and reg_state.get(a).status == RActive)
      )
    )

  val all_invariants: bool = all {
    inv_no_dma_uaf,
    inv_mr_registry_bijection,
    inv_staging_conservation,
    inv_registered_backing_live,
    inv_pinned_buffers_active,
  }

  // =========================================================================
  // Built-in Quint Scenario Tests
  // =========================================================================
  run directAllocAndFreeTest = {
    init
      .then(allocateDirectOk(1))
      .then(beginUnregister(1))
      .then(finishUnregisterOk(1, true, true))
      .expect(
        backing_mem.size() == 0
          and hca_mrs.keys().size() == 0
          and all_invariants
      )
  }

  run hcaDeregErrPreventsUafThenRetrySucceedsTest = {
    init
      .then(allocateStagedOk(2))
      .then(beginUnregister(2))
      .then(finishUnregisterHcaErr(2))
      // Backing memory and staging buffer remain live while HCA MR is still registered
      .then(beginUnregister(2))
      // Even if control-plane publish fails, `free()` cleans up both user & staging memory
      .then(finishUnregisterOk(2, true, false))
      .expect(
        backing_mem.size() == 0
          and hca_mrs.keys().size() == 0
          and all_invariants
      )
  }
}
