// Formal specification of the `magnum` RDMA Transfer Engine protocol state machine.
// Mirrors `src/protocol/machine.rs` and `src/sieve.rs` 1-to-1 for Quint
// invariant verification and ITF model-based conformance testing.
module rdma_transfer_engine {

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

  type RailRec = {
    error_count: int,
    cooldown_ns: int,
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
  var sieve_visited: Path -> bool
  var sieve_order: List[Path]
  var sieve_hand: int
  var sieve_waiting: Set[EndpointId]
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

  pure def emptyQpDepths: int -> int =
    ALL_QPS.mapBy(_ => 0)

  pure def initRails: Path -> RailRec =
    ALL_PATHS.mapBy(_ => { error_count: 0, cooldown_ns: 0, paused: false, resume_at_ns: 0 })

  pure def initQuota: NicId -> int =
    ALL_NICS.mapBy(_ => 0)

  pure def markRailFailed(r: RailRec, ts: int): RailRec = {
    if (r.paused and ts < r.resume_at_ns) {
      r
    } else {
      val resumed = r.paused and ts >= r.resume_at_ns
      val nextErr = if (resumed) 1 else r.error_count + 1
      if (nextErr >= RAIL_ERROR_THRESHOLD) {
        val doubled = if (r.cooldown_ns == 0) RAIL_COOLDOWN_NS else r.cooldown_ns * 2
        val nextCd = if (doubled > RAIL_MAX_COOLDOWN_NS) RAIL_MAX_COOLDOWN_NS else doubled
        { error_count: nextErr, cooldown_ns: nextCd, paused: true, resume_at_ns: ts + nextCd }
      } else {
        { error_count: nextErr, cooldown_ns: r.cooldown_ns, paused: false, resume_at_ns: 0 }
      }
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

  pure def removeAt(xs: List[Path], idx: int): List[Path] =
    xs.slice(0, idx).concat(xs.slice(idx + 1, xs.length()))

  pure def removeMapKey(m: Path -> EndpointId, k: Path): Path -> EndpointId =
    m.keys().exclude(Set(k)).mapBy(p => m.get(p))

  pure def removeBoolKey(m: Path -> bool, k: Path): Path -> bool =
    m.keys().exclude(Set(k)).mapBy(p => m.get(p))

  pure def removeEpKey(m: EndpointId -> EndpointRec, k: EndpointId): EndpointId -> EndpointRec =
    m.keys().exclude(Set(k)).mapBy(id => m.get(id))

  // Exact deterministic SIEVE eviction matching `src/sieve.rs::SieveEndpointStore::evict_one`.
  pure def sieveEvictOne(
    active: Path -> EndpointId,
    visited: Path -> bool,
    order: List[Path],
    hand: int,
    waiting: Set[EndpointId]
  ): {
    active: Path -> EndpointId,
    visited: Path -> bool,
    order: List[Path],
    hand: int,
    waiting: Set[EndpointId]
  } = {
    val startIdx = if (hand < 0 or hand >= order.length()) order.length() - 1 else hand
    val scan = 0.to(MAX_ENDPOINTS).fold(
      { found: false, idx: startIdx, vis: visited },
      (acc, _) =>
        if (acc.found) acc
        else {
          val k = order[acc.idx]
          if (acc.vis.get(k)) {
            val nextIdx = if (acc.idx == 0) order.length() - 1 else acc.idx - 1
            { found: false, idx: nextIdx, vis: acc.vis.put(k, false) }
          } else {
            { ...acc, found: true }
          }
        }
    )
    val victimIdx = scan.idx
    val victimKey = order[victimIdx]
    val victimId = active.get(victimKey)
    val newOrder = removeAt(order, victimIdx)
    val newHand =
      if (newOrder.length() == 0) -1
      else if (victimIdx == 0) newOrder.length() - 1
      else victimIdx - 1
    {
      active: removeMapKey(active, victimKey),
      visited: removeBoolKey(scan.vis, victimKey),
      order: newOrder,
      hand: newHand,
      waiting: waiting.union(Set(victimId))
    }
  }

  // Exact deterministic SIEVE removal matching `src/sieve.rs::SieveEndpointStore::remove_by_id`.
  pure def sieveRemoveById(
    active: Path -> EndpointId,
    visited: Path -> bool,
    order: List[Path],
    hand: int,
    waiting: Set[EndpointId],
    epId: EndpointId
  ): {
    active: Path -> EndpointId,
    visited: Path -> bool,
    order: List[Path],
    hand: int,
    waiting: Set[EndpointId]
  } = {
    val posRes = order.indices().fold(-1, (acc, i) =>
      if (acc >= 0) acc
      else if (active.get(order[i]) == epId) i
      else -1
    )
    if (posRes < 0) {
      { active: active, visited: visited, order: order, hand: hand, waiting: waiting }
    } else {
      val key = order[posRes]
      val newOrder = removeAt(order, posRes)
      val newHand =
        if (hand < 0 or newOrder.length() == 0) -1
        else if (hand == posRes) (if (posRes == 0) newOrder.length() - 1 else posRes - 1)
        else if (hand > posRes) hand - 1
        else hand
      {
        active: removeMapKey(active, key),
        visited: removeBoolKey(visited, key),
        order: newOrder,
        hand: newHand,
        waiting: waiting.union(Set(epId))
      }
    }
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
    sieve_visited' = Map(),
    sieve_order' = List(),
    sieve_hand' = -1,
    sieve_waiting' = Set(),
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
    next_task_id' = next_task_id,
    next_slice_id' = next_slice_id,
    next_endpoint_id' = next_endpoint_id,
    tasks' = tasks,
    slices' = slices,
    endpoints' = endpoints,
    sieve_active' = sieve_active,
    sieve_visited' = sieve_visited,
    sieve_order' = sieve_order,
    sieve_hand' = sieve_hand,
    sieve_waiting' = sieve_waiting,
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
      next_task_id' = next_task_id + 1,
      next_slice_id' = next_slice_id + nSlices,
      next_endpoint_id' = next_endpoint_id,
      tasks' = tasks.put(tid, newTask),
      slices' = newSlices,
      endpoints' = endpoints,
      sieve_active' = sieve_active,
      sieve_visited' = sieve_visited,
      sieve_order' = sieve_order,
      sieve_hand' = sieve_hand,
      sieve_waiting' = sieve_waiting,
      rails' = rails,
      quota_active' = quota_active,
      pending_handshakes' = pending_handshakes,
      inflight_wrs' = inflight_wrs,
      last_action' = { kind: "SubmitTask", arg1: nSlices, arg2: now_ns, arg3: targetSeg, arg4: 0 },
    }
  }

  // Create a new endpoint on `path`, using exact deterministic SIEVE eviction if at capacity.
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
    val base =
      if (sieve_active.keys().size() >= MAX_ENDPOINTS) {
        sieveEvictOne(sieve_active, sieve_visited, sieve_order, sieve_hand, sieve_waiting)
      } else {
        {
          active: sieve_active,
          visited: sieve_visited,
          order: sieve_order,
          hand: sieve_hand,
          waiting: sieve_waiting
        }
      }
    val nextHand = if (base.hand < 0) -1 else base.hand + 1
    all {
      now_ns' = now_ns,
      next_task_id' = next_task_id,
      next_slice_id' = next_slice_id,
      next_endpoint_id' = next_endpoint_id + 1,
      tasks' = tasks,
      slices' = slices,
      endpoints' = endpoints.put(epId, newEp),
      sieve_active' = base.active.put(path, epId),
      sieve_visited' = base.visited.put(path, false),
      sieve_order' = List(path).concat(base.order),
      sieve_hand' = nextHand,
      sieve_waiting' = base.waiting,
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
    endpoints.get(epId).status == EHandshaking,
    now_ns' = now_ns,
    next_task_id' = next_task_id,
    next_slice_id' = next_slice_id,
    next_endpoint_id' = next_endpoint_id,
    tasks' = tasks,
    slices' = slices,
    endpoints' = endpoints.put(epId, { ...endpoints.get(epId), status: EReady }),
    sieve_active' = sieve_active,
    sieve_visited' = sieve_visited,
    sieve_order' = sieve_order,
    sieve_hand' = sieve_hand,
    sieve_waiting' = sieve_waiting,
    rails' = rails,
    quota_active' = quota_active,
    pending_handshakes' = pending_handshakes.exclude(Set(epId)),
    inflight_wrs' = inflight_wrs,
    last_action' = { kind: "EndpointConnected", arg1: epId, arg2: 0, arg3: 0, arg4: 0 },
  }

  action endpointConnectFailed(epId: EndpointId): bool = all {
    pending_handshakes.contains(epId),
    endpoints.keys().contains(epId),
    endpoints.get(epId).status == EHandshaking,
    val ep = endpoints.get(epId)
    val removed = sieveRemoveById(
      sieve_active, sieve_visited, sieve_order, sieve_hand, sieve_waiting, epId
    )
    all {
      now_ns' = now_ns,
      next_task_id' = next_task_id,
      next_slice_id' = next_slice_id,
      next_endpoint_id' = next_endpoint_id,
      tasks' = tasks,
      slices' = slices,
      endpoints' = endpoints.put(epId, { ...ep, status: EReset }),
      sieve_active' = removed.active,
      sieve_visited' = removed.visited,
      sieve_order' = removed.order,
      sieve_hand' = removed.hand,
      sieve_waiting' = removed.waiting,
      rails' = rails.put(ep.path, markRailFailed(rails.get(ep.path), now_ns)),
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
      val nextVisited =
        if (sieve_active.keys().contains(ep.path) and sieve_active.get(ep.path) == epId)
          sieve_visited.put(ep.path, true)
        else sieve_visited
      val nic = ep.path.local_nic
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
        sieve_visited' = nextVisited,
        sieve_order' = sieve_order,
        sieve_hand' = sieve_hand,
        sieve_waiting' = sieve_waiting,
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
        sieve_visited' = sieve_visited,
        sieve_order' = sieve_order,
        sieve_hand' = sieve_hand,
        sieve_waiting' = sieve_waiting,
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
      val nextRetry = sl.retry_count + 1
      val exhausted = nextRetry >= MAX_RETRY_COUNT
      val needsReset = ep.status == EReady
      val nextEpStatus = if (needsReset) EReset else ep.status
      val sv =
        if (needsReset) {
          sieveRemoveById(
            sieve_active, sieve_visited, sieve_order, sieve_hand, sieve_waiting, sl.ep_id
          )
        } else {
          {
            active: sieve_active,
            visited: sieve_visited,
            order: sieve_order,
            hand: sieve_hand,
            waiting: sieve_waiting
          }
        }
      val nextRails =
        if (isFlush) rails
        else rails.put(ep.path, markRailFailed(rails.get(ep.path), now_ns))
      val nextSliceState = if (exhausted) SFailed else SQueued
      val nextTasks =
        if (exhausted) tasks.put(sl.task_id, resolveTask(t, false, TFailed))
        else tasks
      val nic = ep.path.local_nic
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
        sieve_active' = sv.active,
        sieve_visited' = sv.visited,
        sieve_order' = sv.order,
        sieve_hand' = sv.hand,
        sieve_waiting' = sv.waiting,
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

  action timeoutSlice(sid: SliceId): bool = all {
    inflight_wrs.contains(sid),
    slices.keys().contains(sid),
    val sl = slices.get(sid)
    all {
      sl.state == SInflight,
      now_ns - sl.enqueue_ts >= SLICE_TIMEOUT_NS,
      val ep = endpoints.get(sl.ep_id)
      val t = tasks.get(sl.task_id)
      val nextDepth = ep.qp_wr_depth.put(sl.qp_index, ep.qp_wr_depth.get(sl.qp_index) - 1)
      val needsReset = ep.status != EReset
      val nextEpStatus = if (needsReset) EReset else ep.status
      val sv =
        if (needsReset) {
          sieveRemoveById(
            sieve_active, sieve_visited, sieve_order, sieve_hand, sieve_waiting, sl.ep_id
          )
        } else {
          {
            active: sieve_active,
            visited: sieve_visited,
            order: sieve_order,
            hand: sieve_hand,
            waiting: sieve_waiting
          }
        }
      val nic = ep.path.local_nic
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
        sieve_active' = sv.active,
        sieve_visited' = sv.visited,
        sieve_order' = sv.order,
        sieve_hand' = sv.hand,
        sieve_waiting' = sv.waiting,
        rails' = rails.put(ep.path, markRailFailed(rails.get(ep.path), now_ns)),
        quota_active' = quota_active.put(nic, quota_active.get(nic) - SLICE_LEN),
        pending_handshakes' = pending_handshakes,
        inflight_wrs' = inflight_wrs.exclude(Set(sid)),
        last_action' = { kind: "TimeoutSlice", arg1: sid, arg2: now_ns, arg3: 0, arg4: 0 },
      }
    }
  }

  // Reclaim and garbage-collect a drained waiting endpoint from `endpoints`.
  action reclaimEndpoint(epId: EndpointId): bool = all {
    sieve_waiting.contains(epId),
    endpoints.keys().contains(epId),
    val ep = endpoints.get(epId)
    all {
      ep.inflight_count == 0,
      ep.status != EHandshaking,
      now_ns' = now_ns,
      next_task_id' = next_task_id,
      next_slice_id' = next_slice_id,
      next_endpoint_id' = next_endpoint_id,
      tasks' = tasks,
      slices' = slices,
      endpoints' = removeEpKey(endpoints, epId),
      sieve_active' = sieve_active,
      sieve_visited' = sieve_visited,
      sieve_order' = sieve_order,
      sieve_hand' = sieve_hand,
      sieve_waiting' = sieve_waiting.exclude(Set(epId)),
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
    next_task_id' = next_task_id,
    next_slice_id' = next_slice_id,
    next_endpoint_id' = next_endpoint_id,
    tasks' = tasks,
    slices' = slices,
    endpoints' = endpoints,
    sieve_active' = sieve_active,
    sieve_visited' = sieve_visited,
    sieve_order' = sieve_order,
    sieve_hand' = sieve_hand,
    sieve_waiting' = sieve_waiting,
    rails' = rails.put(path, { error_count: 0, cooldown_ns: 0, paused: false, resume_at_ns: 0 }),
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
    next_task_id' = next_task_id,
    next_slice_id' = next_slice_id,
    next_endpoint_id' = next_endpoint_id,
    tasks' = tasks,
    slices' = slices,
    endpoints' = endpoints,
    sieve_active' = sieve_active,
    sieve_visited' = sieve_visited,
    sieve_order' = sieve_order,
    sieve_hand' = sieve_hand,
    sieve_waiting' = sieve_waiting,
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

  // 4. Endpoint inflight count matches actual inflight slices & every inflight slice has a live endpoint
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

  // 5. DeviceQuota conservation: active_bytes per NIC == sum of inflight slice bytes on that NIC
  val inv_quota_conservation: bool =
    ALL_NICS.forall(nic =>
      quota_active.get(nic) == inflightBytesOnNic(slices, endpoints, nic)
    )

  // 6. Retry bound
  val inv_retry_bound: bool =
    slices.keys().forall(sid => slices.get(sid).retry_count <= MAX_RETRY_COUNT)

  // 7. SIEVE capacity, order/hand validity, & disjointness between active and waiting_list
  val inv_sieve_invariants: bool = {
    val activeIds = sieve_active.keys().map(p => sieve_active.get(p))
    sieve_active.keys().size() <= MAX_ENDPOINTS
      and sieve_active.keys().size() == sieve_order.length()
      and sieve_hand >= -1
      and (sieve_hand == -1 or sieve_hand < sieve_order.length())
      and activeIds.intersect(sieve_waiting).size() == 0
  }

  // 8. Pending async handshakes always reference live `EHandshaking` endpoints (prevents premature reclaim)
  val inv_pending_handshakes_integrity: bool = all {
    pending_handshakes.subseteq(endpoints.keys()),
    endpoints.keys().forall(epId =>
      pending_handshakes.contains(epId) == (endpoints.get(epId).status == EHandshaking)
    )
  }

  // 9. Tracked inflight WRs match the exact set of `SInflight` slices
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

  // Corner case 1: SIEVE evicts an endpoint while it still has inflight slices.
  val obs_sieve_evict_while_inflight: bool =
    sieve_waiting.exists(epId =>
      endpoints.keys().contains(epId) and endpoints.get(epId).inflight_count > 0
    )

  // Corner case 2: Multi-slice task with both failed and succeeded slices resolves as error.
  val obs_partial_fail_then_ok: bool =
    tasks.keys().exists(tid => {
      val t = tasks.get(tid)
      t.failed_slices > 0 and t.success_slices > 0
        and t.status != TPending and t.status != TCompleted
    })

  // Corner case 3: Rail circuit breaker trips into paused state.
  val obs_rail_paused: bool =
    ALL_PATHS.exists(p => rails.get(p).paused)

  // Corner case 4: Slice software timeout fires.
  val obs_timeout_occurred: bool =
    slices.keys().exists(sid => slices.get(sid).state == STimeout)

  // Corner case 5: SIEVE evicts an endpoint while its async handshake is still pending.
  val obs_evict_while_handshaking: bool =
    sieve_waiting.exists(epId => pending_handshakes.contains(epId))

  // Corner case 6: Peer 1's rail is paused while Peer 2's same (local_nic, remote_nic) rail stays healthy.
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
      // Endpoint 1 was evicted to sieve_waiting while still EHandshaking; completing it then reclaiming succeeds
      .then(endpointConnected(1))
      .then(reclaimEndpoint(1))
      .expect(
        not(endpoints.keys().contains(1))
          and not(pending_handshakes.contains(1))
          and all_invariants
      )
  }
}
