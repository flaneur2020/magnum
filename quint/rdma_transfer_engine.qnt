// Formal specification of the `magnum` RDMA Transfer Engine protocol state machine.
// Mirrors `src/protocol/machine.rs` 1-to-1 for Quint verification and ITF
// model-based conformance testing.
module rdma_transfer_engine {

  // =========================================================================
  // Model parameters (kept small for fast exhaustive / randomized checking;
  // Rust conformance tests configure ProtocolConfig with these exact values).
  // =========================================================================
  pure val NUM_NICS = 2
  pure val NUM_QPS = 2
  pure val MAX_QP_WR = 2
  pure val MAX_ENDPOINTS = 2
  pure val MAX_RETRY_COUNT = 2
  pure val SLICE_TIMEOUT_NS = 10
  pure val RAIL_ERROR_THRESHOLD = 2
  pure val RAIL_COOLDOWN_NS = 5
  pure val MAX_TASKS = 3
  pure val MAX_SLICES_PER_TASK = 2

  // =========================================================================
  // Types
  // =========================================================================
  type TaskId = int
  type SliceId = int
  type EndpointId = int
  type NicId = int
  type Path = { local_nic: NicId, remote_nic: NicId }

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

  type EndpointStatus =
    | EHandshaking
    | EReady
    | EReset
    | EReclaimed

  type SliceRec = {
    id: SliceId,
    task_id: TaskId,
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

  type RailRec = {
    error_count: int,
    paused: bool,
    resume_at_ns: int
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
  // State variables
  // =========================================================================
  var now_ns: int
  var next_task_id: int
  var next_slice_id: int
  var next_endpoint_id: int
  var tasks: TaskId -> TaskRec
  var slices: SliceId -> SliceRec
  var endpoints: EndpointId -> EndpointRec
  var sieve_active: Path -> EndpointId
  var sieve_waiting: Set[EndpointId]
  var rails: Path -> RailRec
  var last_action: ActionTag

  // =========================================================================
  // Pure helpers
  // =========================================================================
  pure val ALL_NICS: Set[NicId] = 0.to(NUM_NICS - 1)
  pure val ALL_QPS: Set[int] = 0.to(NUM_QPS - 1)
  pure val ALL_PATHS: Set[Path] =
    tuples(ALL_NICS, ALL_NICS).map(((l, r)) => { local_nic: l, remote_nic: r })

  pure def emptyQpDepths: int -> int =
    ALL_QPS.mapBy(_ => 0)

  pure def initRails: Path -> RailRec =
    ALL_PATHS.mapBy(_ => { error_count: 0, paused: false, resume_at_ns: 0 })

  pure def markRailFailed(r: RailRec, ts: int): RailRec = {
    val nextErr = r.error_count + 1
    if (nextErr >= RAIL_ERROR_THRESHOLD) {
      { error_count: nextErr, paused: true, resume_at_ns: ts + RAIL_COOLDOWN_NS }
    } else {
      { ...r, error_count: nextErr }
    }
  }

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

  pure def removeEpFromActive(active: Path -> EndpointId, epId: EndpointId): Path -> EndpointId = {
    val keepKeys = active.keys().filter(p => active.get(p) != epId)
    keepKeys.mapBy(p => active.get(p))
  }

  // =========================================================================
  // Initialization
  // =========================================================================
  action init = all {
    now_ns' = 0,
    next_task_id' = 1,
    next_slice_id' = 1,
    next_endpoint_id' = 1,
    tasks' = Map(),
    slices' = Map(),
    endpoints' = Map(),
    sieve_active' = Map(),
    sieve_waiting' = Set(),
    rails' = initRails,
    last_action' = { kind: "Init", arg1: 0, arg2: 0, arg3: 0, arg4: 0 },
  }

  // =========================================================================
  // Protocol Actions (1-to-1 with Rust `EngineAction`)
  // =========================================================================

  action tick(delta: int): bool = all {
    delta > 0,
    now_ns' = now_ns + delta,
    next_task_id' = next_task_id,
    next_slice_id' = next_slice_id,
    next_endpoint_id' = next_endpoint_id,
    tasks' = tasks,
    slices' = slices,
    endpoints' = endpoints,
    sieve_active' = sieve_active,
    sieve_waiting' = sieve_waiting,
    rails' = rails,
    last_action' = { kind: "Tick", arg1: now_ns + delta, arg2: 0, arg3: 0, arg4: 0 },
  }

  // Submit a task with `nSlices` slices (1..=MAX_SLICES_PER_TASK).
  action submitTask(nSlices: int): bool = all {
    tasks.keys().size() < MAX_TASKS,
    nSlices >= 1,
    nSlices <= MAX_SLICES_PER_TASK,
    val tid = next_task_id
    val newTask: TaskRec = {
      id: tid,
      num_slices: nSlices,
      success_slices: 0,
      failed_slices: 0,
      resolved_slices: 0,
      first_error: TPending,
      status: TPending
    }
    val newSliceIds = next_slice_id.to(next_slice_id + nSlices - 1)
    val newSlices = newSliceIds.fold(slices, (acc, sid) =>
      acc.put(sid, {
        id: sid,
        task_id: tid,
        state: SQueued,
        ep_id: 0,
        qp_index: 0,
        retry_count: 0,
        enqueue_ts: now_ns
      })
    )
    all {
      now_ns' = now_ns,
      next_task_id' = next_task_id + 1,
      next_slice_id' = next_slice_id + nSlices,
      next_endpoint_id' = next_endpoint_id,
      tasks' = tasks.put(tid, newTask),
      slices' = newSlices,
      endpoints' = endpoints,
      sieve_active' = sieve_active,
      sieve_waiting' = sieve_waiting,
      rails' = rails,
      last_action' = { kind: "SubmitTask", arg1: nSlices, arg2: now_ns, arg3: 0, arg4: 0 },
    }
  }

  // Create a new endpoint on `path`, evicting a SIEVE victim if at capacity.
  action createEndpoint(path: Path): bool = all {
    not(sieve_active.keys().contains(path)),
    val epId = next_endpoint_id
    val newEp: EndpointRec = {
      id: epId,
      path: path,
      status: EHandshaking,
      qp_wr_depth: emptyQpDepths,
      inflight_count: 0
    }
    if (sieve_active.keys().size() >= MAX_ENDPOINTS) {
      nondet victimPath = sieve_active.keys().oneOf()
      val victimId = sieve_active.get(victimPath)
      val reduced = sieve_active.keys().exclude(Set(victimPath)).mapBy(p => sieve_active.get(p))
      all {
        now_ns' = now_ns,
        next_task_id' = next_task_id,
        next_slice_id' = next_slice_id,
        next_endpoint_id' = next_endpoint_id + 1,
        tasks' = tasks,
        slices' = slices,
        endpoints' = endpoints.put(epId, newEp),
        sieve_active' = reduced.put(path, epId),
        sieve_waiting' = sieve_waiting.union(Set(victimId)),
        rails' = rails,
        last_action' = {
          kind: "CreateEndpoint",
          arg1: path.local_nic,
          arg2: path.remote_nic,
          arg3: victimId,
          arg4: 0
        },
      }
    } else {
      all {
        now_ns' = now_ns,
        next_task_id' = next_task_id,
        next_slice_id' = next_slice_id,
        next_endpoint_id' = next_endpoint_id + 1,
        tasks' = tasks,
        slices' = slices,
        endpoints' = endpoints.put(epId, newEp),
        sieve_active' = sieve_active.put(path, epId),
        sieve_waiting' = sieve_waiting,
        rails' = rails,
        last_action' = {
          kind: "CreateEndpoint",
          arg1: path.local_nic,
          arg2: path.remote_nic,
          arg3: 0,
          arg4: 0
        },
      }
    }
  }

  action endpointConnected(epId: EndpointId): bool = all {
    endpoints.keys().contains(epId),
    endpoints.get(epId).status == EHandshaking,
    now_ns' = now_ns,
    next_task_id' = next_task_id,
    next_slice_id' = next_slice_id,
    next_endpoint_id' = next_endpoint_id,
    tasks' = tasks,
    slices' = slices,
    endpoints' = endpoints.put(epId, { ...endpoints.get(epId), status: EReady }),
    sieve_active' = sieve_active,
    sieve_waiting' = sieve_waiting,
    rails' = rails,
    last_action' = { kind: "EndpointConnected", arg1: epId, arg2: 0, arg3: 0, arg4: 0 },
  }

  action endpointConnectFailed(epId: EndpointId): bool = all {
    endpoints.keys().contains(epId),
    endpoints.get(epId).status == EHandshaking,
    val ep = endpoints.get(epId)
    val wasActive = sieve_active.keys().exists(p => sieve_active.get(p) == epId)
    val nextActive = removeEpFromActive(sieve_active, epId)
    val nextWaiting = if (wasActive) sieve_waiting.union(Set(epId)) else sieve_waiting
    all {
      now_ns' = now_ns,
      next_task_id' = next_task_id,
      next_slice_id' = next_slice_id,
      next_endpoint_id' = next_endpoint_id,
      tasks' = tasks,
      slices' = slices,
      endpoints' = endpoints.put(epId, { ...ep, status: EReset }),
      sieve_active' = nextActive,
      sieve_waiting' = nextWaiting,
      rails' = rails.put(ep.path, markRailFailed(rails.get(ep.path), now_ns)),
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
      ep.qp_wr_depth.get(qp) < MAX_QP_WR,
      val nextDepth = ep.qp_wr_depth.put(qp, ep.qp_wr_depth.get(qp) + 1)
      all {
        now_ns' = now_ns,
        next_task_id' = next_task_id,
        next_slice_id' = next_slice_id,
        next_endpoint_id' = next_endpoint_id,
        tasks' = tasks,
        slices' = slices.put(sid, { ...sl, state: SInflight, ep_id: epId, qp_index: qp }),
        endpoints' = endpoints.put(epId, {
          ...ep,
          qp_wr_depth: nextDepth,
          inflight_count: ep.inflight_count + 1
        }),
        sieve_active' = sieve_active,
        sieve_waiting' = sieve_waiting,
        rails' = rails,
        last_action' = { kind: "ScheduleSlice", arg1: sid, arg2: epId, arg3: qp, arg4: now_ns },
      }
    }
  }

  action completeSliceOk(sid: SliceId): bool = all {
    slices.keys().contains(sid),
    val sl = slices.get(sid)
    all {
      sl.state == SInflight,
      val ep = endpoints.get(sl.ep_id)
      val t = tasks.get(sl.task_id)
      val nextDepth = ep.qp_wr_depth.put(sl.qp_index, ep.qp_wr_depth.get(sl.qp_index) - 1)
      all {
        now_ns' = now_ns,
        next_task_id' = next_task_id,
        next_slice_id' = next_slice_id,
        next_endpoint_id' = next_endpoint_id,
        tasks' = tasks.put(sl.task_id, resolveTask(t, true, TCompleted)),
        slices' = slices.put(sid, { ...sl, state: SCompleted }),
        endpoints' = endpoints.put(sl.ep_id, {
          ...ep,
          qp_wr_depth: nextDepth,
          inflight_count: ep.inflight_count - 1
        }),
        sieve_active' = sieve_active,
        sieve_waiting' = sieve_waiting,
        rails' = rails,
        last_action' = { kind: "CompleteSliceOk", arg1: sid, arg2: now_ns, arg3: 0, arg4: 0 },
      }
    }
  }

  action completeSliceErr(sid: SliceId, isFlush: bool): bool = all {
    slices.keys().contains(sid),
    val sl = slices.get(sid)
    all {
      sl.state == SInflight,
      val ep = endpoints.get(sl.ep_id)
      val t = tasks.get(sl.task_id)
      val nextDepth = ep.qp_wr_depth.put(sl.qp_index, ep.qp_wr_depth.get(sl.qp_index) - 1)
      val nextRetry = sl.retry_count + 1
      val exhausted = nextRetry >= MAX_RETRY_COUNT
      val needsReset = ep.status == EReady
      val nextEpStatus = if (needsReset) EReset else ep.status
      val wasActive = sieve_active.keys().exists(p => sieve_active.get(p) == sl.ep_id)
      val nextActive = if (needsReset) removeEpFromActive(sieve_active, sl.ep_id) else sieve_active
      val nextWaiting =
        if (needsReset and wasActive) sieve_waiting.union(Set(sl.ep_id))
        else sieve_waiting
      val nextRails =
        if (isFlush) rails
        else rails.put(ep.path, markRailFailed(rails.get(ep.path), now_ns))
      val nextSliceState = if (exhausted) SFailed else SQueued
      val nextTasks =
        if (exhausted) tasks.put(sl.task_id, resolveTask(t, false, TFailed))
        else tasks
      all {
        now_ns' = now_ns,
        next_task_id' = next_task_id,
        next_slice_id' = next_slice_id,
        next_endpoint_id' = next_endpoint_id,
        tasks' = nextTasks,
        slices' = slices.put(sid, { ...sl, state: nextSliceState, retry_count: nextRetry }),
        endpoints' = endpoints.put(sl.ep_id, {
          ...ep,
          status: nextEpStatus,
          qp_wr_depth: nextDepth,
          inflight_count: ep.inflight_count - 1
        }),
        sieve_active' = nextActive,
        sieve_waiting' = nextWaiting,
        rails' = nextRails,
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

  action timeoutSlice(sid: SliceId): bool = all {
    slices.keys().contains(sid),
    val sl = slices.get(sid)
    all {
      sl.state == SInflight,
      now_ns - sl.enqueue_ts >= SLICE_TIMEOUT_NS,
      val ep = endpoints.get(sl.ep_id)
      val t = tasks.get(sl.task_id)
      val nextDepth = ep.qp_wr_depth.put(sl.qp_index, ep.qp_wr_depth.get(sl.qp_index) - 1)
      val needsReset = ep.status != EReset and ep.status != EReclaimed
      val nextEpStatus = if (needsReset) EReset else ep.status
      val wasActive = sieve_active.keys().exists(p => sieve_active.get(p) == sl.ep_id)
      val nextActive = if (needsReset) removeEpFromActive(sieve_active, sl.ep_id) else sieve_active
      val nextWaiting =
        if (needsReset and wasActive) sieve_waiting.union(Set(sl.ep_id))
        else sieve_waiting
      all {
        now_ns' = now_ns,
        next_task_id' = next_task_id,
        next_slice_id' = next_slice_id,
        next_endpoint_id' = next_endpoint_id,
        tasks' = tasks.put(sl.task_id, resolveTask(t, false, TTimeout)),
        slices' = slices.put(sid, { ...sl, state: STimeout }),
        endpoints' = endpoints.put(sl.ep_id, {
          ...ep,
          status: nextEpStatus,
          qp_wr_depth: nextDepth,
          inflight_count: ep.inflight_count - 1
        }),
        sieve_active' = nextActive,
        sieve_waiting' = nextWaiting,
        rails' = rails.put(ep.path, markRailFailed(rails.get(ep.path), now_ns)),
        last_action' = { kind: "TimeoutSlice", arg1: sid, arg2: now_ns, arg3: 0, arg4: 0 },
      }
    }
  }

  action reclaimEndpoint(epId: EndpointId): bool = all {
    sieve_waiting.contains(epId),
    endpoints.keys().contains(epId),
    val ep = endpoints.get(epId)
    all {
      ep.inflight_count == 0,
      now_ns' = now_ns,
      next_task_id' = next_task_id,
      next_slice_id' = next_slice_id,
      next_endpoint_id' = next_endpoint_id,
      tasks' = tasks,
      slices' = slices,
      endpoints' = endpoints.put(epId, { ...ep, status: EReclaimed }),
      sieve_active' = sieve_active,
      sieve_waiting' = sieve_waiting.exclude(Set(epId)),
      rails' = rails,
      last_action' = { kind: "ReclaimEndpoint", arg1: epId, arg2: 0, arg3: 0, arg4: 0 },
    }
  }

  action railRecover(path: Path): bool = all {
    rails.keys().contains(path),
    rails.get(path).paused,
    now_ns' = now_ns,
    next_task_id' = next_task_id,
    next_slice_id' = next_slice_id,
    next_endpoint_id' = next_endpoint_id,
    tasks' = tasks,
    slices' = slices,
    endpoints' = endpoints,
    sieve_active' = sieve_active,
    sieve_waiting' = sieve_waiting,
    rails' = rails.put(path, { error_count: 0, paused: false, resume_at_ns: 0 }),
    last_action' = { kind: "RailRecover", arg1: path.local_nic, arg2: path.remote_nic, arg3: 0, arg4: 0 },
  }

  // =========================================================================
  // Nondeterministic Step Relation
  // =========================================================================
  action step = any {
    nondet delta = Set(1, 5, 10).oneOf()
    tick(delta),

    nondet nSlices = 1.to(MAX_SLICES_PER_TASK).oneOf()
    submitTask(nSlices),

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
  }

  // =========================================================================
  // Safety Invariants (1-to-1 with Rust `ProtocolMachine::check_invariants`)
  // =========================================================================

  // 1. Slice count conservation per task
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

  // 2. Task terminal status consistency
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

  // 3. Per-QP WR depth bounds & exact accounting
  val inv_wr_depth_bounds: bool =
    endpoints.keys().forall(epId => {
      val ep = endpoints.get(epId)
      ALL_QPS.forall(qp => {
        val d = ep.qp_wr_depth.get(qp)
        d >= 0 and d <= MAX_QP_WR and d == countInflightOnQp(slices, epId, qp)
      })
    })

  // 4. Endpoint inflight count matches actual inflight slices
  val inv_inflight_ep_integrity: bool =
    endpoints.keys().forall(epId => {
      val ep = endpoints.get(epId)
      ep.inflight_count == countInflightOnEp(slices, epId)
    })

  // 5. No endpoint is reclaimed while any slice is still inflight on it
  val inv_no_reclaim_while_inflight: bool =
    endpoints.keys().forall(epId => {
      val ep = endpoints.get(epId)
      (ep.status == EReclaimed) implies (ep.inflight_count == 0)
    })

  // 6. Retry bound
  val inv_retry_bound: bool =
    slices.keys().forall(sid => slices.get(sid).retry_count <= MAX_RETRY_COUNT)

  // 7. SIEVE capacity & disjointness between active and waiting_list
  val inv_sieve_capacity_and_disjointness: bool = {
    val activeIds = sieve_active.keys().map(p => sieve_active.get(p))
    sieve_active.keys().size() <= MAX_ENDPOINTS
      and activeIds.intersect(sieve_waiting).size() == 0
  }

  val all_invariants: bool = all {
    inv_slice_count_conservation,
    inv_task_terminal_consistency,
    inv_wr_depth_bounds,
    inv_inflight_ep_integrity,
    inv_no_reclaim_while_inflight,
    inv_retry_bound,
    inv_sieve_capacity_and_disjointness,
  }

  // =========================================================================
  // Built-in Quint Scenario Tests (`quint test specs/rdma_transfer_engine.qnt`)
  // =========================================================================
  run happyPathTest = {
    init
      .then(submitTask(2))
      .then(createEndpoint({ local_nic: 0, remote_nic: 0 }))
      .then(endpointConnected(1))
      .then(scheduleSlice(1, 1, 0))
      .then(scheduleSlice(2, 1, 1))
      .then(completeSliceOk(1))
      .then(completeSliceOk(2))
      .expect(tasks.get(1).status == TCompleted and all_invariants)
  }

  run retryAndFailoverTest = {
    init
      .then(submitTask(1))
      .then(createEndpoint({ local_nic: 0, remote_nic: 0 }))
      .then(endpointConnected(1))
      .then(scheduleSlice(1, 1, 0))
      .then(completeSliceErr(1, false))
      .then(reclaimEndpoint(1))
      .then(createEndpoint({ local_nic: 0, remote_nic: 1 }))
      .then(endpointConnected(2))
      .then(scheduleSlice(1, 2, 0))
      .then(completeSliceOk(1))
      .expect(
        tasks.get(1).status == TCompleted
          and endpoints.get(1).status == EReclaimed
          and all_invariants
      )
  }

  run timeoutAndReclaimTest = {
    init
      .then(submitTask(1))
      .then(createEndpoint({ local_nic: 0, remote_nic: 0 }))
      .then(endpointConnected(1))
      .then(scheduleSlice(1, 1, 0))
      .then(tick(SLICE_TIMEOUT_NS))
      .then(timeoutSlice(1))
      .then(reclaimEndpoint(1))
      .expect(
        tasks.get(1).status == TTimeout
          and endpoints.get(1).status == EReclaimed
          and all_invariants
      )
  }
}
