// Formal specification of the `magnum` RDMA Transfer Engine protocol state machine.
// Mirrors `src/protocol/machine.rs`, `src/sieve.rs`, and `src/rail.rs` 1-to-1 for
// Quint invariant verification and ITF model-based conformance testing.
//
// Imports pure SIEVE and RailMonitor transitions from `quint/lib/{sieve,rail}.qnt`
// so there is a single source of truth across all specs.
module rdma_transfer_engine {
  import rail_lib.* from "./lib/rail"
  import sieve_lib.* from "./lib/sieve"

  // =========================================================================
  // Model parameters (mirrored by `tests/quint_conformance.rs`).
  // =========================================================================
  pure val NUM_NICS = 2
  pure val NUM_QPS = 2
  pure val MAX_QP_WR = 2
  pure val MAX_ENDPOINTS = 2
  pure val MAX_RETRY_COUNT = 2
  pure val SLICE_LEN = 1024
  pure val SLICE_TIMEOUT_NS = 10
  pure val RAIL_ERROR_THRESHOLD = 2
  pure val RAIL_ERROR_WINDOW_NS = 1000000
  pure val RAIL_COOLDOWN_NS = 5
  pure val RAIL_MAX_COOLDOWN_NS = 50
  pure val MAX_TASKS = 3
  pure val MAX_SLICES_PER_TASK = 2

  // =========================================================================
  // Types
  // =========================================================================
  type TaskId = int
  type SliceId = int
  type EndpointId = int
  type SegmentId = int
  type NicId = int
  type Path = { remote_seg: SegmentId, local_nic: NicId, remote_nic: NicId }

  type SliceState =
    | SQueued
    | SInflight
    | SCompleted
    | SFailed
    | STimeout
    | SCanceled

  type TaskStatus =
    | TPending
    | TCompleted
    | TFailed
    | TTimeout
    | TCanceled

  // Live endpoint statuses; reclaimed endpoints are garbage-collected from `endpoints`.
  type EndpointStatus =
    | EHandshaking
    | EReady
    | EReset

  type SliceRec = {
    id: SliceId,
    task_id: TaskId,
    target_seg: SegmentId,
    state: SliceState,
    ep_id: EndpointId,
    qp_index: int,
    retry_count: int,
    enqueue_ts: int
  }

  type TaskRec = {
    id: TaskId,
    num_slices: int,
    success_slices: int,
    failed_slices: int,
    resolved_slices: int,
    first_error: TaskStatus,
    status: TaskStatus
  }

  type EndpointRec = {
    id: EndpointId,
    path: Path,
    status: EndpointStatus,
    qp_wr_depth: int -> int,
    inflight_count: int
  }

  type IdCounters = {
    next_task_id: int,
    next_slice_id: int,
    next_endpoint_id: int
  }

  // Recorded action for Model-Based Testing (ITF trace replay into Rust).
  type ActionTag = {
    kind: str,
    arg1: int,
    arg2: int,
    arg3: int,
    arg4: int
  }

  // =========================================================================
  // Cohesive State Variables (grouped to minimize frame-condition noise)
  // =========================================================================
  var now_ns: int
  var ids: IdCounters
  var tasks: TaskId -> TaskRec
  var slices: SliceId -> SliceRec
  var endpoints: EndpointId -> EndpointRec
  var sieve: SieveState[Path]
  var rails: Path -> RailRec
  var quota_active: NicId -> int
  var pending_handshakes: Set[EndpointId]
  var inflight_wrs: Set[SliceId]
  var last_action: ActionTag

  // =========================================================================
  // Pure helpers
  // =========================================================================
  pure val REMOTE_SEGS: Set[SegmentId] = Set(1, 2)
  pure val ALL_NICS: Set[NicId] = 0.to(NUM_NICS - 1)
  pure val ALL_QPS: Set[int] = 0.to(NUM_QPS - 1)
  pure val ALL_PATHS: Set[Path] =
    tuples(REMOTE_SEGS, ALL_NICS, ALL_NICS).map(((s, l, r)) => {
      remote_seg: s,
      local_nic: l,
      remote_nic: r
    })

  pure def emptyQpDepths: int -> int = ALL_QPS.mapBy(_ => 0)
  pure def initRails: Path -> RailRec = ALL_PATHS.mapBy(_ => INIT_RAIL)
  pure def initQuota: NicId -> int = ALL_NICS.mapBy(_ => 0)

  pure def failRail(r: RailRec, ts: int): RailRec =
    railMarkFailed(
      r,
      ts,
      RAIL_ERROR_THRESHOLD,
      RAIL_ERROR_WINDOW_NS,
      RAIL_COOLDOWN_NS,
      RAIL_MAX_COOLDOWN_NS
    )

  pure def resolveTask(t: TaskRec, ok: bool, errStatus: TaskStatus): TaskRec = {
    val nextSucc = if (ok) t.success_slices + 1 else t.success_slices
    val nextFail = if (ok) t.failed_slices else t.failed_slices + 1
    val nextRes = t.resolved_slices + 1
    val nextFirstErr =
      if (not(ok) and t.first_error == TPending) errStatus
      else t.first_error
    val nextStatus =
      if (nextRes >= t.num_slices) {
        if (nextSucc == t.num_slices) TCompleted
        else if (nextFirstErr != TPending) nextFirstErr
        else TFailed
      } else {
        TPending
      }
    {
      ...t,
      success_slices: nextSucc,
      failed_slices: nextFail,
      resolved_slices: nextRes,
      first_error: nextFirstErr,
      status: nextStatus
    }
  }

  pure def countInflightOnEp(sl: SliceId -> SliceRec, epId: EndpointId): int =
    sl.keys().filter(sid => sl.get(sid).state == SInflight and sl.get(sid).ep_id == epId).size()

  pure def countInflightOnQp(sl: SliceId -> SliceRec, epId: EndpointId, qp: int): int =
    sl.keys().filter(sid =>
      sl.get(sid).state == SInflight
        and sl.get(sid).ep_id == epId
        and sl.get(sid).qp_index == qp
    ).size()

  pure def countTaskSlicesIn(sl: SliceId -> SliceRec, tid: TaskId, states: Set[SliceState]): int =
    sl.keys().filter(sid =>
      sl.get(sid).task_id == tid and states.contains(sl.get(sid).state)
    ).size()

  pure def inflightBytesOnNic(
    sl: SliceId -> SliceRec,
    eps: EndpointId -> EndpointRec,
    nic: NicId
  ): int =
    sl.keys().filter(sid =>
      sl.get(sid).state == SInflight
        and eps.keys().contains(sl.get(sid).ep_id)
        and eps.get(sl.get(sid).ep_id).path.local_nic == nic
    ).size() * SLICE_LEN

  pure def removeEpKey(m: EndpointId -> EndpointRec, k: EndpointId): EndpointId -> EndpointRec =
    m.keys().exclude(Set(k)).mapBy(id => m.get(id))

  // =========================================================================
  // Initialization
  // =========================================================================
  action init = all {
    now_ns' = 0,
    ids' = { next_task_id: 1, next_slice_id: 1, next_endpoint_id: 1 },
    tasks' = Map(),
    slices' = Map(),
    endpoints' = Map(),
    sieve' = SIEVE_EMPTY,
    rails' = initRails,
    quota_active' = initQuota,
    pending_handshakes' = Set(),
    inflight_wrs' = Set(),
    last_action' = { kind: "Init", arg1: 0, arg2: 0, arg3: 0, arg4: 0 },
  }

  // =========================================================================
  // Protocol Actions (1-to-1 with Rust `EngineAction`)
  // =========================================================================

  action tick(delta: int): bool = all {
    delta > 0,
    now_ns' = now_ns + delta,
    ids' = ids,
    tasks' = tasks,
    slices' = slices,
    endpoints' = endpoints,
    sieve' = sieve,
    rails' = rails,
    quota_active' = quota_active,
    pending_handshakes' = pending_handshakes,
    inflight_wrs' = inflight_wrs,
    last_action' = { kind: "Tick", arg1: now_ns + delta, arg2: 0, arg3: 0, arg4: 0 },
  }

  action submitTask(nSlices: int, targetSeg: SegmentId): bool = all {
    tasks.keys().size() < MAX_TASKS,
    nSlices >= 1,
    nSlices <= MAX_SLICES_PER_TASK,
    REMOTE_SEGS.contains(targetSeg),
    val tid = ids.next_task_id
    val newTask: TaskRec = {
      id: tid,
      num_slices: nSlices,
      success_slices: 0,
      failed_slices: 0,
      resolved_slices: 0,
      first_error: TPending,
      status: TPending
    }
    val newSliceIds = ids.next_slice_id.to(ids.next_slice_id + nSlices - 1)
    val newSlices = newSliceIds.fold(slices, (acc, sid) =>
      acc.put(sid, {
        id: sid,
        task_id: tid,
        target_seg: targetSeg,
        state: SQueued,
        ep_id: 0,
        qp_index: 0,
        retry_count: 0,
        enqueue_ts: now_ns
      })
    )
    all {
      now_ns' = now_ns,
      ids' = { ...ids, next_task_id: ids.next_task_id + 1, next_slice_id: ids.next_slice_id + nSlices },
      tasks' = tasks.put(tid, newTask),
      slices' = newSlices,
      endpoints' = endpoints,
      sieve' = sieve,
      rails' = rails,
      quota_active' = quota_active,
      pending_handshakes' = pending_handshakes,
      inflight_wrs' = inflight_wrs,
      last_action' = { kind: "SubmitTask", arg1: nSlices, arg2: now_ns, arg3: targetSeg, arg4: 0 },
    }
  }

  // Create a new endpoint on `path`, using exact deterministic SIEVE eviction if at capacity.
  action createEndpoint(path: Path): bool = all {
    not(sieve.active.keys().contains(path)),
    val epId = ids.next_endpoint_id
    val newEp: EndpointRec = {
      id: epId,
      path: path,
      status: EHandshaking,
      qp_wr_depth: emptyQpDepths,
      inflight_count: 0
    }
    all {
      now_ns' = now_ns,
      ids' = { ...ids, next_endpoint_id: ids.next_endpoint_id + 1 },
      tasks' = tasks,
      slices' = slices,
      endpoints' = endpoints.put(epId, newEp),
      sieve' = sieveInsert(sieve, path, epId, MAX_ENDPOINTS),
      rails' = rails,
      quota_active' = quota_active,
      pending_handshakes' = pending_handshakes.union(Set(epId)),
      inflight_wrs' = inflight_wrs,
      last_action' = {
        kind: "CreateEndpoint",
        arg1: path.local_nic,
        arg2: path.remote_nic,
        arg3: path.remote_seg,
        arg4: 0
      },
    }
  }

  action endpointConnected(epId: EndpointId): bool = all {
    pending_handshakes.contains(epId),
    endpoints.keys().contains(epId),
    val ep = endpoints.get(epId)
    all {
      ep.status == EHandshaking,
      now_ns' = now_ns,
      ids' = ids,
      tasks' = tasks,
      slices' = slices,
      endpoints' = endpoints.put(epId, { ...ep, status: EReady }),
      sieve' = sieve,
      rails' = rails,
      quota_active' = quota_active,
      pending_handshakes' = pending_handshakes.exclude(Set(epId)),
      inflight_wrs' = inflight_wrs,
      last_action' = { kind: "EndpointConnected", arg1: epId, arg2: 0, arg3: 0, arg4: 0 },
    }
  }

  action endpointConnectFailed(epId: EndpointId): bool = all {
    pending_handshakes.contains(epId),
    endpoints.keys().contains(epId),
    val ep = endpoints.get(epId)
    all {
      ep.status == EHandshaking,
      now_ns' = now_ns,
      ids' = ids,
      tasks' = tasks,
      slices' = slices,
      endpoints' = endpoints.put(epId, { ...ep, status: EReset }),
      sieve' = sieveRemoveById(sieve, epId),
      rails' = rails.put(ep.path, failRail(rails.get(ep.path), now_ns)),
      quota_active' = quota_active,
      pending_handshakes' = pending_handshakes.exclude(Set(epId)),
      inflight_wrs' = inflight_wrs,
      last_action' = { kind: "EndpointConnectFailed", arg1: epId, arg2: now_ns, arg3: 0, arg4: 0 },
    }
  }

  action scheduleSlice(sid: SliceId, epId: EndpointId, qp: int): bool = all {
    slices.keys().contains(sid),
    endpoints.keys().contains(epId),
    ALL_QPS.contains(qp),
    val sl = slices.get(sid)
    val ep = endpoints.get(epId)
    all {
      sl.state == SQueued,
      ep.status == EReady,
      ep.path.remote_seg == sl.target_seg,
      ep.qp_wr_depth.get(qp) < MAX_QP_WR,
      val nextDepth = ep.qp_wr_depth.put(qp, ep.qp_wr_depth.get(qp) + 1)
      val nextSieve =
        if (sieve.active.keys().contains(ep.path) and sieve.active.get(ep.path) == epId)
          sieveMarkVisited(sieve, ep.path)
        else sieve
      val nic = ep.path.local_nic
      all {
        now_ns' = now_ns,
        ids' = ids,
        tasks' = tasks,
        slices' = slices.put(sid, { ...sl, state: SInflight, ep_id: epId, qp_index: qp }),
        endpoints' = endpoints.put(epId, {
          ...ep,
          qp_wr_depth: nextDepth,
          inflight_count: ep.inflight_count + 1
        }),
        sieve' = nextSieve,
        rails' = rails,
        quota_active' = quota_active.put(nic, quota_active.get(nic) + SLICE_LEN),
        pending_handshakes' = pending_handshakes,
        inflight_wrs' = inflight_wrs.union(Set(sid)),
        last_action' = { kind: "ScheduleSlice", arg1: sid, arg2: epId, arg3: qp, arg4: now_ns },
      }
    }
  }

  action completeSliceOk(sid: SliceId): bool = all {
    inflight_wrs.contains(sid),
    slices.keys().contains(sid),
    val sl = slices.get(sid)
    all {
      sl.state == SInflight,
      val ep = endpoints.get(sl.ep_id)
      val t = tasks.get(sl.task_id)
      val nextDepth = ep.qp_wr_depth.put(sl.qp_index, ep.qp_wr_depth.get(sl.qp_index) - 1)
      val nic = ep.path.local_nic
      all {
        now_ns' = now_ns,
        ids' = ids,
        tasks' = tasks.put(sl.task_id, resolveTask(t, true, TCompleted)),
        slices' = slices.put(sid, { ...sl, state: SCompleted }),
        endpoints' = endpoints.put(sl.ep_id, {
          ...ep,
          qp_wr_depth: nextDepth,
          inflight_count: ep.inflight_count - 1
        }),
        sieve' = sieve,
        rails' = rails,
        quota_active' = quota_active.put(nic, quota_active.get(nic) - SLICE_LEN),
        pending_handshakes' = pending_handshakes,
        inflight_wrs' = inflight_wrs.exclude(Set(sid)),
        last_action' = { kind: "CompleteSliceOk", arg1: sid, arg2: now_ns, arg3: 0, arg4: 0 },
      }
    }
  }

  action completeSliceErr(sid: SliceId, isFlush: bool): bool = all {
    inflight_wrs.contains(sid),
    slices.keys().contains(sid),
    val sl = slices.get(sid)
    all {
      sl.state == SInflight,
      val ep = endpoints.get(sl.ep_id)
      val t = tasks.get(sl.task_id)
      val nextDepth = ep.qp_wr_depth.put(sl.qp_index, ep.qp_wr_depth.get(sl.qp_index) - 1)
      val nextEpStatus = if (ep.status == EReady) EReset else ep.status
      val nextSieve = if (ep.status == EReady) sieveRemoveById(sieve, sl.ep_id) else sieve
      val nextRails =
        if (isFlush) rails
        else rails.put(ep.path, failRail(rails.get(ep.path), now_ns))
      val nextRetry = sl.retry_count + 1
      val exhausted = nextRetry >= MAX_RETRY_COUNT
      val nextSliceState = if (exhausted) SFailed else SQueued
      val nextTasks =
        if (exhausted) tasks.put(sl.task_id, resolveTask(t, false, TFailed))
        else tasks
      val nic = ep.path.local_nic
      all {
        now_ns' = now_ns,
        ids' = ids,
        tasks' = nextTasks,
        slices' = slices.put(sid, { ...sl, state: nextSliceState, retry_count: nextRetry }),
        endpoints' = endpoints.put(sl.ep_id, {
          ...ep,
          status: nextEpStatus,
          qp_wr_depth: nextDepth,
          inflight_count: ep.inflight_count - 1
        }),
        sieve' = nextSieve,
        rails' = nextRails,
        quota_active' = quota_active.put(nic, quota_active.get(nic) - SLICE_LEN),
        pending_handshakes' = pending_handshakes,
        inflight_wrs' = inflight_wrs.exclude(Set(sid)),
        last_action' = {
          kind: "CompleteSliceErr",
          arg1: sid,
          arg2: if (isFlush) 1 else 0,
          arg3: now_ns,
          arg4: 0
        },
      }
    }
  }

  // Timeout applies to BOTH `SQueued` and `SInflight` slices (aligned with `src/protocol/machine.rs`).
  action timeoutSlice(sid: SliceId): bool = all {
    slices.keys().contains(sid),
    val sl = slices.get(sid)
    all {
      sl.state == SQueued or sl.state == SInflight,
      now_ns - sl.enqueue_ts >= SLICE_TIMEOUT_NS,
      val t = tasks.get(sl.task_id)
      if (sl.state == SQueued) all {
        now_ns' = now_ns,
        ids' = ids,
        tasks' = tasks.put(sl.task_id, resolveTask(t, false, TTimeout)),
        slices' = slices.put(sid, { ...sl, state: STimeout }),
        endpoints' = endpoints,
        sieve' = sieve,
        rails' = rails,
        quota_active' = quota_active,
        pending_handshakes' = pending_handshakes,
        inflight_wrs' = inflight_wrs,
        last_action' = { kind: "TimeoutSlice", arg1: sid, arg2: now_ns, arg3: 0, arg4: 0 },
      } else {
        val ep = endpoints.get(sl.ep_id)
        val nextDepth = ep.qp_wr_depth.put(sl.qp_index, ep.qp_wr_depth.get(sl.qp_index) - 1)
        val nextSieve = if (ep.status != EReset) sieveRemoveById(sieve, sl.ep_id) else sieve
        val nic = ep.path.local_nic
        all {
          now_ns' = now_ns,
          ids' = ids,
          tasks' = tasks.put(sl.task_id, resolveTask(t, false, TTimeout)),
          slices' = slices.put(sid, { ...sl, state: STimeout }),
          endpoints' = endpoints.put(sl.ep_id, {
            ...ep,
            status: EReset,
            qp_wr_depth: nextDepth,
            inflight_count: ep.inflight_count - 1
          }),
          sieve' = nextSieve,
          rails' = rails.put(ep.path, failRail(rails.get(ep.path), now_ns)),
          quota_active' = quota_active.put(nic, quota_active.get(nic) - SLICE_LEN),
          pending_handshakes' = pending_handshakes,
          inflight_wrs' = inflight_wrs.exclude(Set(sid)),
          last_action' = { kind: "TimeoutSlice", arg1: sid, arg2: now_ns, arg3: 0, arg4: 0 },
        }
      }
    }
  }

  // Reclaim and garbage-collect a drained waiting endpoint from `endpoints`.
  action reclaimEndpoint(epId: EndpointId): bool = all {
    sieve.waiting.contains(epId),
    endpoints.keys().contains(epId),
    val ep = endpoints.get(epId)
    all {
      ep.inflight_count == 0,
      ep.status != EHandshaking,
      now_ns' = now_ns,
      ids' = ids,
      tasks' = tasks,
      slices' = slices,
      endpoints' = removeEpKey(endpoints, epId),
      sieve' = sieveReclaim(sieve, epId),
      rails' = rails,
      quota_active' = quota_active,
      pending_handshakes' = pending_handshakes,
      inflight_wrs' = inflight_wrs,
      last_action' = { kind: "ReclaimEndpoint", arg1: epId, arg2: 0, arg3: 0, arg4: 0 },
    }
  }

  action railRecover(path: Path): bool = all {
    rails.keys().contains(path),
    rails.get(path).paused,
    now_ns' = now_ns,
    ids' = ids,
    tasks' = tasks,
    slices' = slices,
    endpoints' = endpoints,
    sieve' = sieve,
    rails' = rails.put(path, INIT_RAIL),
    quota_active' = quota_active,
    pending_handshakes' = pending_handshakes,
    inflight_wrs' = inflight_wrs,
    last_action' = {
      kind: "RailRecover",
      arg1: path.local_nic,
      arg2: path.remote_nic,
      arg3: path.remote_seg,
      arg4: 0
    },
  }

  // Refresh topology for peer `seg` without disturbing active cooldowns or other peers' rails.
  action refreshPeerTopology(seg: SegmentId): bool = all {
    REMOTE_SEGS.contains(seg),
    now_ns' = now_ns,
    ids' = ids,
    tasks' = tasks,
    slices' = slices,
    endpoints' = endpoints,
    sieve' = sieve,
    rails' = rails,
    quota_active' = quota_active,
    pending_handshakes' = pending_handshakes,
    inflight_wrs' = inflight_wrs,
    last_action' = { kind: "RefreshPeerTopology", arg1: seg, arg2: 0, arg3: 0, arg4: 0 },
  }

  // =========================================================================
  // Nondeterministic Step Relation
  // =========================================================================
  action step = any {
    nondet delta = Set(1, 5, 10).oneOf()
    tick(delta),

    nondet nSlices = 1.to(MAX_SLICES_PER_TASK).oneOf()
    nondet targetSeg = REMOTE_SEGS.oneOf()
    submitTask(nSlices, targetSeg),

    nondet path = ALL_PATHS.oneOf()
    createEndpoint(path),

    all {
      endpoints.keys().size() > 0,
      nondet epId = endpoints.keys().oneOf()
      any {
        endpointConnected(epId),
        endpointConnectFailed(epId),
        reclaimEndpoint(epId),
      }
    },

    all {
      slices.keys().size() > 0,
      endpoints.keys().size() > 0,
      nondet sid = slices.keys().oneOf()
      nondet epId = endpoints.keys().oneOf()
      nondet qp = ALL_QPS.oneOf()
      scheduleSlice(sid, epId, qp)
    },

    all {
      slices.keys().size() > 0,
      nondet sid = slices.keys().oneOf()
      any {
        completeSliceOk(sid),
        completeSliceErr(sid, false),
        completeSliceErr(sid, true),
        timeoutSlice(sid),
      }
    },

    nondet path = ALL_PATHS.oneOf()
    railRecover(path),

    nondet seg = REMOTE_SEGS.oneOf()
    refreshPeerTopology(seg),
  }

  // =========================================================================
  // Safety Invariants (1-to-1 with Rust `ProtocolMachine::check_invariants`)
  // =========================================================================

  val inv_slice_count_conservation: bool =
    tasks.keys().forall(tid => {
      val t = tasks.get(tid)
      val actualOk = countTaskSlicesIn(slices, tid, Set(SCompleted))
      val actualErr = countTaskSlicesIn(slices, tid, Set(SFailed, STimeout, SCanceled))
      t.success_slices + t.failed_slices == t.resolved_slices
        and t.resolved_slices <= t.num_slices
        and actualOk == t.success_slices
        and actualErr == t.failed_slices
    })

  val inv_task_terminal_consistency: bool =
    tasks.keys().forall(tid => {
      val t = tasks.get(tid)
      if (t.resolved_slices == t.num_slices) {
        if (t.success_slices == t.num_slices) t.status == TCompleted
        else t.status != TPending and t.status != TCompleted
      } else {
        t.status == TPending
      }
    })

  val inv_wr_depth_bounds: bool =
    endpoints.keys().forall(epId => {
      val ep = endpoints.get(epId)
      ALL_QPS.forall(qp => {
        val d = ep.qp_wr_depth.get(qp)
        d >= 0 and d <= MAX_QP_WR and d == countInflightOnQp(slices, epId, qp)
      })
    })

  val inv_inflight_ep_integrity: bool = all {
    endpoints.keys().forall(epId => {
      val ep = endpoints.get(epId)
      ep.inflight_count == countInflightOnEp(slices, epId)
    }),
    slices.keys().forall(sid => {
      val sl = slices.get(sid)
      (sl.state == SInflight) implies endpoints.keys().contains(sl.ep_id)
    })
  }

  val inv_quota_conservation: bool =
    ALL_NICS.forall(nic =>
      quota_active.get(nic) == inflightBytesOnNic(slices, endpoints, nic)
    )

  val inv_retry_bound: bool =
    slices.keys().forall(sid => slices.get(sid).retry_count <= MAX_RETRY_COUNT)

  val inv_sieve_invariants: bool = sieveInvariant(sieve, MAX_ENDPOINTS)

  val inv_pending_handshakes_integrity: bool = all {
    pending_handshakes.subseteq(endpoints.keys()),
    endpoints.keys().forall(epId =>
      pending_handshakes.contains(epId) == (endpoints.get(epId).status == EHandshaking)
    )
  }

  val inv_inflight_wrs_integrity: bool =
    inflight_wrs == slices.keys().filter(sid => slices.get(sid).state == SInflight)

  val all_invariants: bool = all {
    inv_slice_count_conservation,
    inv_task_terminal_consistency,
    inv_wr_depth_bounds,
    inv_inflight_ep_integrity,
    inv_quota_conservation,
    inv_retry_bound,
    inv_sieve_invariants,
    inv_pending_handshakes_integrity,
    inv_inflight_wrs_integrity,
  }

  // =========================================================================
  // MBT Coverage Observations (`quint run --observation=...`)
  // =========================================================================

  val obs_sieve_evict_while_inflight: bool =
    sieve.waiting.exists(epId =>
      endpoints.keys().contains(epId) and endpoints.get(epId).inflight_count > 0
    )

  val obs_partial_fail_then_ok: bool =
    tasks.keys().exists(tid => {
      val t = tasks.get(tid)
      t.failed_slices > 0 and t.success_slices > 0
        and t.status != TPending and t.status != TCompleted
    })

  val obs_rail_paused: bool =
    ALL_PATHS.exists(p => rails.get(p).paused)

  val obs_timeout_occurred: bool =
    slices.keys().exists(sid => slices.get(sid).state == STimeout)

  val obs_evict_while_handshaking: bool =
    sieve.waiting.exists(epId => pending_handshakes.contains(epId))

  val obs_multi_peer_rail_isolation: bool =
    ALL_NICS.exists(l => ALL_NICS.exists(r =>
      rails.get({ remote_seg: 1, local_nic: l, remote_nic: r }).paused
        and not(rails.get({ remote_seg: 2, local_nic: l, remote_nic: r }).paused)
    ))

  // =========================================================================
  // Built-in Quint Scenario Tests
  // =========================================================================
  run happyPathTest = {
    init
      .then(submitTask(2, 1))
      .then(createEndpoint({ remote_seg: 1, local_nic: 0, remote_nic: 0 }))
      .then(endpointConnected(1))
      .then(scheduleSlice(1, 1, 0))
      .then(scheduleSlice(2, 1, 1))
      .then(completeSliceOk(1))
      .then(completeSliceOk(2))
      .expect(
        tasks.get(1).status == TCompleted
          and quota_active.get(0) == 0
          and inflight_wrs.size() == 0
          and all_invariants
      )
  }

  run retryAndFailoverTest = {
    init
      .then(submitTask(1, 1))
      .then(createEndpoint({ remote_seg: 1, local_nic: 0, remote_nic: 0 }))
      .then(endpointConnected(1))
      .then(scheduleSlice(1, 1, 0))
      .then(completeSliceErr(1, false))
      .then(reclaimEndpoint(1))
      .then(createEndpoint({ remote_seg: 1, local_nic: 0, remote_nic: 1 }))
      .then(endpointConnected(2))
      .then(scheduleSlice(1, 2, 0))
      .then(completeSliceOk(1))
      .expect(
        tasks.get(1).status == TCompleted
          and not(endpoints.keys().contains(1))
          and quota_active.get(0) == 0
          and all_invariants
      )
  }

  run timeoutAndReclaimTest = {
    init
      .then(submitTask(1, 1))
      .then(createEndpoint({ remote_seg: 1, local_nic: 0, remote_nic: 0 }))
      .then(endpointConnected(1))
      .then(scheduleSlice(1, 1, 0))
      .then(tick(SLICE_TIMEOUT_NS))
      .then(timeoutSlice(1))
      .then(reclaimEndpoint(1))
      .expect(
        tasks.get(1).status == TTimeout
          and not(endpoints.keys().contains(1))
          and quota_active.get(0) == 0
          and all_invariants
      )
  }

  run evictWhileHandshakingTest = {
    init
      .then(createEndpoint({ remote_seg: 1, local_nic: 0, remote_nic: 0 }))
      .then(createEndpoint({ remote_seg: 1, local_nic: 0, remote_nic: 1 }))
      .then(createEndpoint({ remote_seg: 2, local_nic: 0, remote_nic: 0 }))
      .then(endpointConnected(1))
      .then(reclaimEndpoint(1))
      .expect(
        not(endpoints.keys().contains(1))
          and not(pending_handshakes.contains(1))
          and all_invariants
      )
  }
}
