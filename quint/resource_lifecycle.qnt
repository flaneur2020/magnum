// Formal specification of `magnum`'s remaining leak-prone resource lifecycles:
//   1. Passive Responder QPs (`TransferEngine::install_control_handlers`)
//   2. Background Worker Thread Lease & Partial-Spawn Rollback (`ShardedWorkerGuard`)
//   3. Linux DMA-BUF File Descriptors (`MemoryRegistry::try_register_gdr`)
//   4. SegmentManager 3-Map Bijection (`SegmentManager::open/invalidate/refresh/close`)
//   5. Batch / Slice Metadata Garbage Collection (`ProtocolMachine::AllocateBatch/FreeBatch`)
module resource_lifecycle {

  type PeerPath = int
  type PassiveEpId = int
  type SegId = int
  type SegName = int
  type BatchId = int
  type SliceId = int

  pure val PEER_PATHS: Set[PeerPath] = Set(1, 2, 3)
  pure val MAX_PASSIVE_EPS: int = 2
  pure val NUM_SHARDS: int = 2
  pure val SEG_NAMES: Set[SegName] = Set(1, 2, 3)
  pure val MAX_BATCHES: int = 2

  pure def removeIntKey(m: int -> int, k: int): int -> int =
    m.keys().exclude(Set(k)).mapBy(x => m.get(x))

  pure def removeBatchSlicesKey(m: BatchId -> Set[SliceId], k: BatchId): BatchId -> Set[SliceId] =
    m.keys().exclude(Set(k)).mapBy(x => m.get(x))

  // =========================================================================
  // State variables
  // =========================================================================

  // 1. Passive Responder QPs
  var next_passive_ep: PassiveEpId
  var passive_eps: PeerPath -> PassiveEpId
  var backend_passive_qps: Set[PassiveEpId]

  // 2. Worker Thread Lease (`ShardedWorkerGuard`)
  var worker_lease: bool
  var spawned_threads: int
  var active_guards: int

  // 3. Linux DMA-BUF FDs (transiently opened during GDR registration, always closed before return)
  var open_dmabuf_fds: int

  // 4. SegmentManager 3-map state (`id_to_name`, `name_to_id`, `cache`)
  var next_seg_id: SegId
  var seg_id_to_name: SegId -> SegName
  var seg_name_to_id: SegName -> SegId
  var seg_cache: Set[SegId]

  // 5. Batch / Slice GC
  var next_batch_id: BatchId
  var next_slice_id: SliceId
  var batch_slices: BatchId -> Set[SliceId]
  var live_slices: Set[SliceId]
  var non_terminal_slices: Set[SliceId]

  action init = all {
    next_passive_ep' = 1,
    passive_eps' = Map(),
    backend_passive_qps' = Set(),
    worker_lease' = false,
    spawned_threads' = 0,
    active_guards' = 0,
    open_dmabuf_fds' = 0,
    next_seg_id' = 1,
    seg_id_to_name' = Map(),
    seg_name_to_id' = Map(),
    seg_cache' = Set(),
    next_batch_id' = 1,
    next_slice_id' = 1,
    batch_slices' = Map(),
    live_slices' = Set(),
    non_terminal_slices' = Set(),
  }

  // =========================================================================
  // 1. Passive Responder QP Actions
  // =========================================================================

  // Peer connects: creates QP, connects, replaces any old QP on `p`, and evicts if over cap.
  action bootstrapPassiveOk(p: PeerPath): bool = all {
    PEER_PATHS.contains(p),
    val newEp = next_passive_ep
    val replacedSet = if (passive_eps.keys().contains(p)) Set(passive_eps.get(p)) else Set()
    val withNew = passive_eps.put(p, newEp)
    val overCap = withNew.keys().size() > MAX_PASSIVE_EPS
    // Deterministic eviction of smallest key if over capacity
    val evictKey = withNew.keys().fold(999, (acc, k) => if (k < acc) k else acc)
    val evictedSet = if (overCap) Set(withNew.get(evictKey)) else Set()
    val finalMap = if (overCap) removeIntKey(withNew, evictKey) else withNew
    all {
      next_passive_ep' = next_passive_ep + 1,
      passive_eps' = finalMap,
      backend_passive_qps' = backend_passive_qps.union(Set(newEp)).exclude(replacedSet).exclude(evictedSet),
      worker_lease' = worker_lease,
      spawned_threads' = spawned_threads,
      active_guards' = active_guards,
      open_dmabuf_fds' = open_dmabuf_fds,
      next_seg_id' = next_seg_id,
      seg_id_to_name' = seg_id_to_name,
      seg_name_to_id' = seg_name_to_id,
      seg_cache' = seg_cache,
      next_batch_id' = next_batch_id,
      next_slice_id' = next_slice_id,
      batch_slices' = batch_slices,
      live_slices' = live_slices,
      non_terminal_slices' = non_terminal_slices,
    }
  }

  // Connect fails after create_endpoint_qps: rollback immediately destroys the created QP.
  action bootstrapPassiveConnectErr(p: PeerPath): bool = all {
    PEER_PATHS.contains(p),
    next_passive_ep' = next_passive_ep + 1,
    passive_eps' = passive_eps,
    backend_passive_qps' = backend_passive_qps,
    worker_lease' = worker_lease,
    spawned_threads' = spawned_threads,
    active_guards' = active_guards,
    open_dmabuf_fds' = open_dmabuf_fds,
    next_seg_id' = next_seg_id,
    seg_id_to_name' = seg_id_to_name,
    seg_name_to_id' = seg_name_to_id,
    seg_cache' = seg_cache,
    next_batch_id' = next_batch_id,
    next_slice_id' = next_slice_id,
    batch_slices' = batch_slices,
    live_slices' = live_slices,
    non_terminal_slices' = non_terminal_slices,
  }

  // =========================================================================
  // 2. Worker Thread Lease Actions (`ShardedWorkerGuard`)
  // =========================================================================

  action trySpawnWorkersOk: bool = all {
    not(worker_lease),
    next_passive_ep' = next_passive_ep,
    passive_eps' = passive_eps,
    backend_passive_qps' = backend_passive_qps,
    worker_lease' = true,
    spawned_threads' = NUM_SHARDS,
    active_guards' = active_guards + 1,
    open_dmabuf_fds' = open_dmabuf_fds,
    next_seg_id' = next_seg_id,
    seg_id_to_name' = seg_id_to_name,
    seg_name_to_id' = seg_name_to_id,
    seg_cache' = seg_cache,
    next_batch_id' = next_batch_id,
    next_slice_id' = next_slice_id,
    batch_slices' = batch_slices,
    live_slices' = live_slices,
    non_terminal_slices' = non_terminal_slices,
  }

  // Partial thread spawn fails: already-spawned threads are joined and lease is released.
  action trySpawnWorkersPartialErr: bool = all {
    not(worker_lease),
    next_passive_ep' = next_passive_ep,
    passive_eps' = passive_eps,
    backend_passive_qps' = backend_passive_qps,
    worker_lease' = false,
    spawned_threads' = 0,
    active_guards' = active_guards,
    open_dmabuf_fds' = open_dmabuf_fds,
    next_seg_id' = next_seg_id,
    seg_id_to_name' = seg_id_to_name,
    seg_name_to_id' = seg_name_to_id,
    seg_cache' = seg_cache,
    next_batch_id' = next_batch_id,
    next_slice_id' = next_slice_id,
    batch_slices' = batch_slices,
    live_slices' = live_slices,
    non_terminal_slices' = non_terminal_slices,
  }

  action dropWorkerGuard: bool = all {
    worker_lease,
    active_guards > 0,
    next_passive_ep' = next_passive_ep,
    passive_eps' = passive_eps,
    backend_passive_qps' = backend_passive_qps,
    worker_lease' = false,
    spawned_threads' = 0,
    active_guards' = active_guards - 1,
    open_dmabuf_fds' = open_dmabuf_fds,
    next_seg_id' = next_seg_id,
    seg_id_to_name' = seg_id_to_name,
    seg_name_to_id' = seg_name_to_id,
    seg_cache' = seg_cache,
    next_batch_id' = next_batch_id,
    next_slice_id' = next_slice_id,
    batch_slices' = batch_slices,
    live_slices' = live_slices,
    non_terminal_slices' = non_terminal_slices,
  }

  // =========================================================================
  // 3. DMA-BUF FD Export & Close (both Ok and HCA register Err close the FD)
  // =========================================================================

  action gdrDmabufRegisterAttempt: bool = all {
    // Export opens 1 FD (+1) and unconditionally closes it (-1) regardless of HCA reg result
    next_passive_ep' = next_passive_ep,
    passive_eps' = passive_eps,
    backend_passive_qps' = backend_passive_qps,
    worker_lease' = worker_lease,
    spawned_threads' = spawned_threads,
    active_guards' = active_guards,
    open_dmabuf_fds' = open_dmabuf_fds,
    next_seg_id' = next_seg_id,
    seg_id_to_name' = seg_id_to_name,
    seg_name_to_id' = seg_name_to_id,
    seg_cache' = seg_cache,
    next_batch_id' = next_batch_id,
    next_slice_id' = next_slice_id,
    batch_slices' = batch_slices,
    live_slices' = live_slices,
    non_terminal_slices' = non_terminal_slices,
  }

  // =========================================================================
  // 4. SegmentManager 3-Map Lifecycle
  // =========================================================================

  action openRemoteSegment(name: SegName): bool = all {
    SEG_NAMES.contains(name),
    val alreadyOpen = seg_name_to_id.keys().contains(name)
    val sid = if (alreadyOpen) seg_name_to_id.get(name) else next_seg_id
    all {
      next_passive_ep' = next_passive_ep,
      passive_eps' = passive_eps,
      backend_passive_qps' = backend_passive_qps,
      worker_lease' = worker_lease,
      spawned_threads' = spawned_threads,
      active_guards' = active_guards,
      open_dmabuf_fds' = open_dmabuf_fds,
      next_seg_id' = if (alreadyOpen) next_seg_id else next_seg_id + 1,
      seg_id_to_name' = seg_id_to_name.put(sid, name),
      seg_name_to_id' = seg_name_to_id.put(name, sid),
      seg_cache' = seg_cache.union(Set(sid)),
      next_batch_id' = next_batch_id,
      next_slice_id' = next_slice_id,
      batch_slices' = batch_slices,
      live_slices' = live_slices,
      non_terminal_slices' = non_terminal_slices,
    }
  }

  action invalidateRemoteSegment(sid: SegId): bool = all {
    seg_id_to_name.keys().contains(sid),
    next_passive_ep' = next_passive_ep,
    passive_eps' = passive_eps,
    backend_passive_qps' = backend_passive_qps,
    worker_lease' = worker_lease,
    spawned_threads' = spawned_threads,
    active_guards' = active_guards,
    open_dmabuf_fds' = open_dmabuf_fds,
    next_seg_id' = next_seg_id,
    seg_id_to_name' = seg_id_to_name,
    seg_name_to_id' = seg_name_to_id,
    seg_cache' = seg_cache.exclude(Set(sid)),
    next_batch_id' = next_batch_id,
    next_slice_id' = next_slice_id,
    batch_slices' = batch_slices,
    live_slices' = live_slices,
    non_terminal_slices' = non_terminal_slices,
  }

  action closeRemoteSegment(sid: SegId): bool = all {
    seg_id_to_name.keys().contains(sid),
    val name = seg_id_to_name.get(sid)
    all {
      next_passive_ep' = next_passive_ep,
      passive_eps' = passive_eps,
      backend_passive_qps' = backend_passive_qps,
      worker_lease' = worker_lease,
      spawned_threads' = spawned_threads,
      active_guards' = active_guards,
      open_dmabuf_fds' = open_dmabuf_fds,
      next_seg_id' = next_seg_id,
      seg_id_to_name' = removeIntKey(seg_id_to_name, sid),
      seg_name_to_id' = removeIntKey(seg_name_to_id, name),
      seg_cache' = seg_cache.exclude(Set(sid)),
      next_batch_id' = next_batch_id,
      next_slice_id' = next_slice_id,
      batch_slices' = batch_slices,
      live_slices' = live_slices,
      non_terminal_slices' = non_terminal_slices,
    }
  }

  // =========================================================================
  // 5. Batch / Slice Metadata GC
  // =========================================================================

  action allocateBatch: bool = all {
    batch_slices.keys().size() < MAX_BATCHES,
    val bid = next_batch_id
    all {
      next_passive_ep' = next_passive_ep,
      passive_eps' = passive_eps,
      backend_passive_qps' = backend_passive_qps,
      worker_lease' = worker_lease,
      spawned_threads' = spawned_threads,
      active_guards' = active_guards,
      open_dmabuf_fds' = open_dmabuf_fds,
      next_seg_id' = next_seg_id,
      seg_id_to_name' = seg_id_to_name,
      seg_name_to_id' = seg_name_to_id,
      seg_cache' = seg_cache,
      next_batch_id' = next_batch_id + 1,
      next_slice_id' = next_slice_id,
      batch_slices' = batch_slices.put(bid, Set()),
      live_slices' = live_slices,
      non_terminal_slices' = non_terminal_slices,
    }
  }

  action submitSlice(bid: BatchId): bool = all {
    batch_slices.keys().contains(bid),
    batch_slices.get(bid).size() < 2,
    val sid = next_slice_id
    all {
      next_passive_ep' = next_passive_ep,
      passive_eps' = passive_eps,
      backend_passive_qps' = backend_passive_qps,
      worker_lease' = worker_lease,
      spawned_threads' = spawned_threads,
      active_guards' = active_guards,
      open_dmabuf_fds' = open_dmabuf_fds,
      next_seg_id' = next_seg_id,
      seg_id_to_name' = seg_id_to_name,
      seg_name_to_id' = seg_name_to_id,
      seg_cache' = seg_cache,
      next_batch_id' = next_batch_id,
      next_slice_id' = next_slice_id + 1,
      batch_slices' = batch_slices.put(bid, batch_slices.get(bid).union(Set(sid))),
      live_slices' = live_slices.union(Set(sid)),
      non_terminal_slices' = non_terminal_slices.union(Set(sid)),
    }
  }

  action terminateSlice(sid: SliceId): bool = all {
    non_terminal_slices.contains(sid),
    next_passive_ep' = next_passive_ep,
    passive_eps' = passive_eps,
    backend_passive_qps' = backend_passive_qps,
    worker_lease' = worker_lease,
    spawned_threads' = spawned_threads,
    active_guards' = active_guards,
    open_dmabuf_fds' = open_dmabuf_fds,
    next_seg_id' = next_seg_id,
    seg_id_to_name' = seg_id_to_name,
    seg_name_to_id' = seg_name_to_id,
    seg_cache' = seg_cache,
    next_batch_id' = next_batch_id,
    next_slice_id' = next_slice_id,
    batch_slices' = batch_slices,
    live_slices' = live_slices,
    non_terminal_slices' = non_terminal_slices.exclude(Set(sid)),
  }

  action freeBatch(bid: BatchId): bool = all {
    batch_slices.keys().contains(bid),
    val owned = batch_slices.get(bid)
    all {
      owned.intersect(non_terminal_slices).size() == 0,
      next_passive_ep' = next_passive_ep,
      passive_eps' = passive_eps,
      backend_passive_qps' = backend_passive_qps,
      worker_lease' = worker_lease,
      spawned_threads' = spawned_threads,
      active_guards' = active_guards,
      open_dmabuf_fds' = open_dmabuf_fds,
      next_seg_id' = next_seg_id,
      seg_id_to_name' = seg_id_to_name,
      seg_name_to_id' = seg_name_to_id,
      seg_cache' = seg_cache,
      next_batch_id' = next_batch_id,
      next_slice_id' = next_slice_id,
      batch_slices' = removeBatchSlicesKey(batch_slices, bid),
      live_slices' = live_slices.exclude(owned),
      non_terminal_slices' = non_terminal_slices,
    }
  }

  action step = any {
    nondet p = PEER_PATHS.oneOf()
    any {
      bootstrapPassiveOk(p),
      bootstrapPassiveConnectErr(p),
    },
    trySpawnWorkersOk,
    trySpawnWorkersPartialErr,
    dropWorkerGuard,
    gdrDmabufRegisterAttempt,
    nondet name = SEG_NAMES.oneOf()
    openRemoteSegment(name),
    all {
      seg_id_to_name.keys().size() > 0,
      nondet sid = seg_id_to_name.keys().oneOf()
      any {
        invalidateRemoteSegment(sid),
        closeRemoteSegment(sid),
      }
    },
    allocateBatch,
    all {
      batch_slices.keys().size() > 0,
      nondet bid = batch_slices.keys().oneOf()
      any {
        submitSlice(bid),
        freeBatch(bid),
      }
    },
    all {
      non_terminal_slices.size() > 0,
      nondet sid = non_terminal_slices.oneOf()
      terminateSlice(sid)
    },
  }

  // =========================================================================
  // Zero-Leak Safety Invariants
  // =========================================================================

  // 1. Passive QPs are bounded and in exact 1-to-1 bijection with backend_passive_qps
  val inv_passive_qp_bijection_and_bound: bool = {
    val tracked = passive_eps.keys().map(p => passive_eps.get(p))
    passive_eps.keys().size() <= MAX_PASSIVE_EPS
      and tracked == backend_passive_qps
  }

  // 2. Exclusive worker lease and zero orphan OS threads
  val inv_worker_lease_no_orphan_threads: bool = all {
    active_guards >= 0 and active_guards <= 1,
    worker_lease == (active_guards == 1),
    if (worker_lease) spawned_threads == NUM_SHARDS else spawned_threads == 0,
  }

  // 3. Zero leaked DMA-BUF file descriptors
  val inv_zero_leaked_dmabuf_fds: bool = open_dmabuf_fds == 0

  // 4. SegmentManager 3-map bijection (no orphaned IDs or stale cache entries)
  val inv_segment_maps_bijection: bool = all {
    seg_id_to_name.keys().size() == seg_name_to_id.keys().size(),
    seg_id_to_name.keys().forall(sid =>
      seg_name_to_id.keys().contains(seg_id_to_name.get(sid))
        and seg_name_to_id.get(seg_id_to_name.get(sid)) == sid
    ),
    seg_cache.subseteq(seg_id_to_name.keys()),
  }

  // 5. Batch/Slice GC: zero orphaned slices after freeBatch, and all non-terminal slices are live
  val inv_batch_slice_gc_no_leaks: bool = {
    val ownedUnion = batch_slices.keys().fold(Set(), (acc, bid) => acc.union(batch_slices.get(bid)))
    live_slices == ownedUnion and non_terminal_slices.subseteq(live_slices)
  }

  val all_invariants: bool = all {
    inv_passive_qp_bijection_and_bound,
    inv_worker_lease_no_orphan_threads,
    inv_zero_leaked_dmabuf_fds,
    inv_segment_maps_bijection,
    inv_batch_slice_gc_no_leaks,
  }

  // =========================================================================
  // Scenario Tests
  // =========================================================================
  run passiveQpEvictionAndRollbackTest = {
    init
      .then(bootstrapPassiveOk(1))
      .then(bootstrapPassiveOk(2))
      .then(bootstrapPassiveConnectErr(3))
      .then(bootstrapPassiveOk(3))
      .expect(
        backend_passive_qps.size() == MAX_PASSIVE_EPS
          and all_invariants
      )
  }

  run workerLeasePartialRollbackAndDropTest = {
    init
      .then(trySpawnWorkersPartialErr)
      .then(trySpawnWorkersOk)
      .then(dropWorkerGuard)
      .expect(
        not(worker_lease)
          and spawned_threads == 0
          and all_invariants
      )
  }

  run segmentAndBatchGcLifecycleTest = {
    init
      .then(openRemoteSegment(1))
      .then(invalidateRemoteSegment(1))
      .then(closeRemoteSegment(1))
      .then(allocateBatch)
      .then(submitSlice(1))
      .then(terminateSlice(1))
      .then(freeBatch(1))
      .expect(
        seg_id_to_name.keys().size() == 0
          and seg_cache.size() == 0
          and live_slices.size() == 0
          and all_invariants
      )
  }
}
