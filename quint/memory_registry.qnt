// Formal specification of `magnum`'s MemoryRegistry lifecycle (`src/engine/memory_registry.rs`).
//
// Models host/GPU allocation, two-step RDMA MR registration (`RPublishing` -> `RActive` or rollback),
// serialized concurrent unregistration, transient HCA deregistration failures, control-plane
// publish failures, and safe backing-memory deallocation—proving:
//   1. Zero DMA Use-After-Free (`inv_no_dma_uaf`)
//   2. Zero HCA MR leaks (`inv_mr_registry_bijection`)
//   3. Zero companion host staging-buffer leaks (`inv_staging_conservation`)
//   4. Uncommitted `RPublishing` registrations block pinning and unregistration (`inv_pinned_buffers_active`)
module memory_registry {
  import maps_lib.* from "./lib/maps"

  type Addr = int
  type MrHandle = int

  type RegStatus =
    | RPublishing
    | RActive
    | RUnregistering

  type RegEntry = {
    handle: MrHandle,
    staged: bool,
    status: RegStatus
  }

  type LastAction =
    | Init
    | BeginRegister({ addr: Addr, staged: bool })
    | FinishPublishOk(Addr)
    | FinishPublishRollback(Addr)
    | PinBuffer(Addr)
    | UnpinBuffer(Addr)
    | BeginUnregister(Addr)
    | FinishUnregisterHcaErr(Addr)
    | FinishUnregisterOk({ addr: Addr, also_free: bool, publish_ok: bool })
    | FreeUnregistered(Addr)

  pure val USER_ADDRS: Set[Addr] = Set(1, 2, 3)
  pure val STAGING_OFFSET: int = 10

  pure def stagingAddr(a: Addr): Addr = a + STAGING_OFFSET

  // =========================================================================
  // State variables
  // =========================================================================
  var next_mr: int
  var backing_mem: Set[Addr]
  var hca_mrs: MrHandle -> Addr
  var reg_state: Addr -> RegEntry
  var pins: Addr -> int
  var published: Set[Addr]
  var last_action: LastAction

  action init = all {
    next_mr' = 1,
    backing_mem' = Set(),
    hca_mrs' = Map(),
    reg_state' = Map(),
    pins' = USER_ADDRS.mapBy(_ => 0),
    published' = Set(),
    last_action' = Init,
  }

  // =========================================================================
  // Actions
  // =========================================================================

  // Phase 1 of registration: allocate backing memory (+ optional staging), register HCA MR,
  // and enter `RPublishing` (blocks concurrent `pinBuffer` and `beginUnregister` until published).
  action beginRegister(a: Addr, staged: bool): bool = all {
    USER_ADDRS.contains(a),
    not(backing_mem.contains(a)),
    not(reg_state.keys().contains(a)),
    (staged implies not(backing_mem.contains(stagingAddr(a)))),
    val h = next_mr
    val stg = stagingAddr(a)
    val mrAddr = if (staged) stg else a
    val allocSet = if (staged) Set(a, stg) else Set(a)
    all {
      next_mr' = next_mr + 1,
      backing_mem' = backing_mem.union(allocSet),
      hca_mrs' = hca_mrs.put(h, mrAddr),
      reg_state' = reg_state.put(a, { handle: h, staged: staged, status: RPublishing }),
      pins' = pins,
      published' = published,
      last_action' = BeginRegister({ addr: a, staged: staged }),
    }
  }

  // Phase 2a: `publish_segment` succeeds -> mark `RActive` and visible to transfers/unregister.
  action finishPublishOk(a: Addr): bool = all {
    reg_state.keys().contains(a),
    val entry = reg_state.get(a)
    all {
      entry.status == RPublishing,
      next_mr' = next_mr,
      backing_mem' = backing_mem,
      hca_mrs' = hca_mrs,
      reg_state' = reg_state.put(a, { ...entry, status: RActive }),
      pins' = pins,
      published' = published.union(Set(a)),
      last_action' = FinishPublishOk(a),
    }
  }

  // Phase 2b: `publish_segment` fails -> RegistrationGuard deregisters MR & frees staging + user buf.
  action finishPublishRollback(a: Addr): bool = all {
    reg_state.keys().contains(a),
    val entry = reg_state.get(a)
    val freedSet = if (entry.staged) Set(a, stagingAddr(a)) else Set(a)
    all {
      entry.status == RPublishing,
      next_mr' = next_mr,
      backing_mem' = backing_mem.exclude(freedSet),
      hca_mrs' = mapRemove(hca_mrs, entry.handle),
      reg_state' = mapRemove(reg_state, a),
      pins' = pins,
      published' = published,
      last_action' = FinishPublishRollback(a),
    }
  }

  // Active transfer slice pins a registered, committed (`RActive`) buffer.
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
    last_action' = PinBuffer(a),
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
    last_action' = UnpinBuffer(a),
  }

  // Phase 1 of unregister: atomically claim `RUnregistering` only when `RActive` and `pins == 0`.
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
      last_action' = BeginUnregister(a),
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
      last_action' = FinishUnregisterHcaErr(a),
    }
  }

  // Phase 2b: HCA deregister succeeds -> remove MR & staging buffer; optionally also free `a`.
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
      hca_mrs' = mapRemove(hca_mrs, entry.handle),
      reg_state' = mapRemove(reg_state, a),
      pins' = pins,
      published' = if (publishOk) published.exclude(Set(a)) else published,
      last_action' = FinishUnregisterOk({ addr: a, also_free: alsoFree, publish_ok: publishOk }),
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
    last_action' = FreeUnregistered(a),
  }

  action step = any {
    nondet a = USER_ADDRS.oneOf()
    any {
      beginRegister(a, false),
      beginRegister(a, true),
      finishPublishOk(a),
      finishPublishRollback(a),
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

  val inv_no_dma_uaf: bool =
    hca_mrs.keys().forall(h => backing_mem.contains(hca_mrs.get(h)))

  val inv_mr_registry_bijection: bool = all {
    reg_state.keys().forall(a => {
      val e = reg_state.get(a)
      val expectedAddr = if (e.staged) stagingAddr(a) else a
      hca_mrs.keys().contains(e.handle) and hca_mrs.get(e.handle) == expectedAddr
    }),
    hca_mrs.keys().size() == reg_state.keys().size()
  }

  val inv_staging_conservation: bool =
    USER_ADDRS.forall(a =>
      backing_mem.contains(stagingAddr(a))
        == (reg_state.keys().contains(a) and reg_state.get(a).staged)
    )

  val inv_registered_backing_live: bool =
    reg_state.keys().forall(a => backing_mem.contains(a))

  // Any pinned buffer is registered and `RActive` (never `RPublishing`, `RUnregistering`, or freed).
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
      .then(beginRegister(1, false))
      .then(finishPublishOk(1))
      .then(beginUnregister(1))
      .then(finishUnregisterOk(1, true, true))
      .expect(
        backing_mem.size() == 0
          and hca_mrs.keys().size() == 0
          and all_invariants
      )
  }

  run publishRollbackLeavesZeroLeaksTest = {
    init
      .then(beginRegister(2, true))
      .then(finishPublishRollback(2))
      .expect(
        backing_mem.size() == 0
          and hca_mrs.keys().size() == 0
          and all_invariants
      )
  }

  run hcaDeregErrPreventsUafThenRetrySucceedsTest = {
    init
      .then(beginRegister(2, true))
      .then(finishPublishOk(2))
      .then(beginUnregister(2))
      .then(finishUnregisterHcaErr(2))
      .then(beginUnregister(2))
      .then(finishUnregisterOk(2, true, false))
      .expect(
        backing_mem.size() == 0
          and hca_mrs.keys().size() == 0
          and all_invariants
      )
  }
}
