// Formal specification of RDMA Queue Pair (QP) lifetime across both
// initiator endpoints (`EngineShard` + `ProtocolMachine`) and passive
// responder endpoints (`TransferEngine::install_control_handlers` FIFO queue).
//
// Models the full IB/RoCE RC QP state machine:
//   NotCreated -> QInit (create_endpoint_qps)
//              -> QRts  (connect_endpoint_qps: INIT -> RTR -> RTS)
//              -> QErr  (reset_endpoint_qps: flushes all inflight WRs)
//              -> Destroyed (destroy_endpoint_qps: GC'd from backend)
//
// Proves:
//   1. Zero QP Use-After-Destroy (`inv_no_qp_use_after_destroy`)
//   2. Zero WQEs posted on unready/destroyed QPs & complete flush on QErr (`inv_qp_wr_state_safety`)
//   3. Strict Initiator Protocol <-> Backend QP sync & zero leaked initiator QPs (`inv_initiator_qp_sync`)
//   4. Bounded FIFO Passive QPs, rollback on connect error, & zero leaked passive QPs (`inv_passive_qp_fifo_no_leak`)
//   5. Strict ID disjointness between initiator and passive QPs (`inv_initiator_passive_disjoint`)
module qp_lifecycle {
  import maps_lib.* from "./lib/maps"

  type EpId = int

  // IB/RoCE RC QP verbs state in `RdmaBackend`
  type QpState =
    | QInit
    | QRts
    | QErr

  // Protocol-level endpoint state in `ProtocolMachine`
  type ProtoEpStatus =
    | PHandshaking
    | PReady
    | PReset

  type BackendQp = {
    state: QpState,
    wire_wrs: int,
    flushed_wrs: int
  }

  type LastAction =
    | Init
    | CreateInitiatorEp(EpId)
    | HandshakeCreateQp(EpId)
    | HandshakeConnectOk(EpId)
    | HandshakeConnectFailed(EpId)
    | PostWr(EpId)
    | CompleteWireWrOk(EpId)
    | ResetInitiatorQp(EpId)
    | DrainFlushedWr(EpId)
    | ReclaimAndDestroyInitiatorQp(EpId)
    | PassiveBootstrapOk(EpId)
    | PassiveBootstrapConnectErr(EpId)

  pure val MAX_INITIATOR_EPS: int = 2
  pure val MAX_QP_WR: int = 2
  pure val MAX_PASSIVE_QPS: int = 2
  pure val PASSIVE_ID_BASE: int = 100

  // =========================================================================
  // State variables
  // =========================================================================
  var next_init_id: EpId
  var next_passive_id: EpId

  // Protocol state for initiator endpoints.
  // Intentional abstraction: SIEVE is modeled as unordered sets (rather than importing
  // `sieve_lib`'s list-based hand) so Apalache symbolic verification (`--max-steps=8`)
  // stays tractable while full SIEVE order/hand fidelity is proved in `sieve_cache.qnt`.
  var proto_eps: EpId -> ProtoEpStatus
  var sieve_active: Set[EpId]
  var sieve_waiting: Set[EpId]
  var pending_handshakes: Set[EpId]

  // Backend verbs QP table (holds both initiator and passive QPs)
  var backend_qps: EpId -> BackendQp

  // Bounded FIFO queue of live passive responder QPs
  var passive_queue: List[EpId]
  var last_action: LastAction

  action init = all {
    next_init_id' = 1,
    next_passive_id' = PASSIVE_ID_BASE,
    proto_eps' = Map(),
    sieve_active' = Set(),
    sieve_waiting' = Set(),
    pending_handshakes' = Set(),
    backend_qps' = Map(),
    passive_queue' = List(),
    last_action' = Init,
  }

  // =========================================================================
  // Initiator QP Lifecycle Actions
  // =========================================================================

  // 1. Protocol creates an initiator endpoint (entering PHandshaking), evicting from SIEVE if full.
  action createInitiatorEp: bool = all {
    next_init_id < PASSIVE_ID_BASE,
    proto_eps.keys().size() < MAX_INITIATOR_EPS + 2,
    val id = next_init_id
    val needsEvict = sieve_active.size() >= MAX_INITIATOR_EPS
    val victim = if (needsEvict) sieve_active.fold(999, (acc, x) => if (x < acc) x else acc) else 0
    val nextActive =
      if (needsEvict) sieve_active.exclude(Set(victim)).union(Set(id))
      else sieve_active.union(Set(id))
    val nextWaiting =
      if (needsEvict) sieve_waiting.union(Set(victim))
      else sieve_waiting
    all {
      next_init_id' = next_init_id + 1,
      next_passive_id' = next_passive_id,
      proto_eps' = proto_eps.put(id, PHandshaking),
      sieve_active' = nextActive,
      sieve_waiting' = nextWaiting,
      pending_handshakes' = pending_handshakes.union(Set(id)),
      backend_qps' = backend_qps,
      passive_queue' = passive_queue,
      last_action' = CreateInitiatorEp(id),
    }
  }

  // 2. Async handshake step 1: `create_endpoint_qps` allocates backend QPs in QInit.
  action handshakeCreateQp(id: EpId): bool = all {
    pending_handshakes.contains(id),
    not(backend_qps.keys().contains(id)),
    next_init_id' = next_init_id,
    next_passive_id' = next_passive_id,
    proto_eps' = proto_eps,
    sieve_active' = sieve_active,
    sieve_waiting' = sieve_waiting,
    pending_handshakes' = pending_handshakes,
    backend_qps' = backend_qps.put(id, { state: QInit, wire_wrs: 0, flushed_wrs: 0 }),
    passive_queue' = passive_queue,
    last_action' = HandshakeCreateQp(id),
  }

  // 3a. Async handshake step 2 (Ok): `connect_endpoint_qps` transitions QInit -> QRts,
  //     and `EndpointConnected` transitions protocol PHandshaking -> PReady.
  action handshakeConnectOk(id: EpId): bool = all {
    pending_handshakes.contains(id),
    backend_qps.keys().contains(id),
    backend_qps.get(id).state == QInit,
    next_init_id' = next_init_id,
    next_passive_id' = next_passive_id,
    proto_eps' = proto_eps.put(id, PReady),
    sieve_active' = sieve_active,
    sieve_waiting' = sieve_waiting,
    pending_handshakes' = pending_handshakes.exclude(Set(id)),
    backend_qps' = backend_qps.put(id, { ...backend_qps.get(id), state: QRts }),
    passive_queue' = passive_queue,
    last_action' = HandshakeConnectOk(id),
  }

  // 3b. Async handshake step 2 (Err): bootstrap/connect fails -> `EndpointConnectFailed`
  //     transitions protocol to PReset, moves to sieve_waiting, and resets backend QP (if created).
  action handshakeConnectFailed(id: EpId): bool = all {
    pending_handshakes.contains(id),
    val nextBackend =
      if (backend_qps.keys().contains(id))
        backend_qps.put(id, { ...backend_qps.get(id), state: QErr })
      else
        backend_qps
    all {
      next_init_id' = next_init_id,
      next_passive_id' = next_passive_id,
      proto_eps' = proto_eps.put(id, PReset),
      sieve_active' = sieve_active.exclude(Set(id)),
      sieve_waiting' = sieve_waiting.union(Set(id)),
      pending_handshakes' = pending_handshakes.exclude(Set(id)),
      backend_qps' = nextBackend,
      passive_queue' = passive_queue,
      last_action' = HandshakeConnectFailed(id),
    }
  }

  // 4. `post_rdma`: post a WR onto a PReady / QRts initiator QP within MAX_QP_WR.
  action postWr(id: EpId): bool = all {
    proto_eps.keys().contains(id),
    proto_eps.get(id) == PReady,
    backend_qps.keys().contains(id),
    val qp = backend_qps.get(id)
    all {
      qp.state == QRts,
      qp.wire_wrs + qp.flushed_wrs < MAX_QP_WR,
      next_init_id' = next_init_id,
      next_passive_id' = next_passive_id,
      proto_eps' = proto_eps,
      sieve_active' = sieve_active,
      sieve_waiting' = sieve_waiting,
      pending_handshakes' = pending_handshakes,
      backend_qps' = backend_qps.put(id, { ...qp, wire_wrs: qp.wire_wrs + 1 }),
      passive_queue' = passive_queue,
      last_action' = PostWr(id),
    }
  }

  // 5a. Normal CQ completion (`WcStatus::Success`) drains 1 wire WR.
  action completeWireWrOk(id: EpId): bool = all {
    backend_qps.keys().contains(id),
    proto_eps.keys().contains(id),
    val qp = backend_qps.get(id)
    all {
      qp.wire_wrs > 0,
      next_init_id' = next_init_id,
      next_passive_id' = next_passive_id,
      proto_eps' = proto_eps,
      sieve_active' = sieve_active,
      sieve_waiting' = sieve_waiting,
      pending_handshakes' = pending_handshakes,
      backend_qps' = backend_qps.put(id, { ...qp, wire_wrs: qp.wire_wrs - 1 }),
      passive_queue' = passive_queue,
      last_action' = CompleteWireWrOk(id),
    }
  }

  // 5b. WQE error / timeout triggers `reset_endpoint_qps`: transitions QRts -> QErr,
  //     flushing all remaining wire_wrs into flushed_wrs and moving endpoint to sieve_waiting.
  action resetInitiatorQp(id: EpId): bool = all {
    proto_eps.keys().contains(id),
    proto_eps.get(id) == PReady,
    backend_qps.keys().contains(id),
    val qp = backend_qps.get(id)
    all {
      qp.state == QRts,
      next_init_id' = next_init_id,
      next_passive_id' = next_passive_id,
      proto_eps' = proto_eps.put(id, PReset),
      sieve_active' = sieve_active.exclude(Set(id)),
      sieve_waiting' = sieve_waiting.union(Set(id)),
      pending_handshakes' = pending_handshakes,
      backend_qps' = backend_qps.put(id, {
        state: QErr,
        wire_wrs: 0,
        flushed_wrs: qp.flushed_wrs + qp.wire_wrs
      }),
      passive_queue' = passive_queue,
      last_action' = ResetInitiatorQp(id),
    }
  }

  // 5c. Drain one flushed WR (`WcStatus::FlushErr`) from a QErr QP.
  action drainFlushedWr(id: EpId): bool = all {
    backend_qps.keys().contains(id),
    proto_eps.keys().contains(id),
    val qp = backend_qps.get(id)
    all {
      qp.state == QErr,
      qp.flushed_wrs > 0,
      next_init_id' = next_init_id,
      next_passive_id' = next_passive_id,
      proto_eps' = proto_eps,
      sieve_active' = sieve_active,
      sieve_waiting' = sieve_waiting,
      pending_handshakes' = pending_handshakes,
      backend_qps' = backend_qps.put(id, { ...qp, flushed_wrs: qp.flushed_wrs - 1 }),
      passive_queue' = passive_queue,
      last_action' = DrainFlushedWr(id),
    }
  }

  // 6. `ReclaimEndpoint` -> `destroy_endpoint_qps`: only when in sieve_waiting,
  //    handshake finished (`!= PHandshaking`), and ZERO wire or flushed WRs remain!
  action reclaimAndDestroyInitiatorQp(id: EpId): bool = all {
    sieve_waiting.contains(id),
    proto_eps.keys().contains(id),
    proto_eps.get(id) != PHandshaking,
    val drained =
      if (backend_qps.keys().contains(id)) {
        val qp = backend_qps.get(id)
        qp.wire_wrs == 0 and qp.flushed_wrs == 0
      } else {
        true
      }
    all {
      drained,
      next_init_id' = next_init_id,
      next_passive_id' = next_passive_id,
      proto_eps' = mapRemove(proto_eps, id),
      sieve_active' = sieve_active,
      sieve_waiting' = sieve_waiting.exclude(Set(id)),
      pending_handshakes' = pending_handshakes,
      backend_qps' = if (backend_qps.keys().contains(id)) mapRemove(backend_qps, id) else backend_qps,
      passive_queue' = passive_queue,
      last_action' = ReclaimAndDestroyInitiatorQp(id),
    }
  }

  // =========================================================================
  // Passive Responder QP Lifecycle Actions (Strict FIFO Bounded Queue)
  // =========================================================================

  // Peer bootstrap succeeds: creates & connects passive QP (QRts), pushes to FIFO queue,
  // and destroys the oldest passive QP if `len > MAX_PASSIVE_QPS`.
  action passiveBootstrapOk: bool = all {
    val id = next_passive_id
    val appended = passive_queue.append(id)
    val overCap = appended.length() > MAX_PASSIVE_QPS
    val evicted = if (overCap) appended[0] else 0
    val nextQueue = if (overCap) appended.slice(1, appended.length()) else appended
    val withNew = backend_qps.put(id, { state: QRts, wire_wrs: 0, flushed_wrs: 0 })
    val nextBackend = if (overCap) mapRemove(withNew, evicted) else withNew
    all {
      next_init_id' = next_init_id,
      next_passive_id' = next_passive_id + 1,
      proto_eps' = proto_eps,
      sieve_active' = sieve_active,
      sieve_waiting' = sieve_waiting,
      pending_handshakes' = pending_handshakes,
      backend_qps' = nextBackend,
      passive_queue' = nextQueue,
      last_action' = PassiveBootstrapOk(id),
    }
  }

  // Peer bootstrap connect fails after create_endpoint_qps: immediately destroys created QP.
  action passiveBootstrapConnectErr: bool = all {
    val id = next_passive_id
    all {
      next_init_id' = next_init_id,
      next_passive_id' = next_passive_id + 1,
      proto_eps' = proto_eps,
      sieve_active' = sieve_active,
      sieve_waiting' = sieve_waiting,
      pending_handshakes' = pending_handshakes,
      backend_qps' = backend_qps,
      passive_queue' = passive_queue,
      last_action' = PassiveBootstrapConnectErr(id),
    }
  }

  action step = any {
    createInitiatorEp,
    passiveBootstrapOk,
    passiveBootstrapConnectErr,
    all {
      proto_eps.keys().size() > 0,
      nondet id = proto_eps.keys().oneOf()
      any {
        handshakeCreateQp(id),
        handshakeConnectOk(id),
        handshakeConnectFailed(id),
        postWr(id),
        completeWireWrOk(id),
        resetInitiatorQp(id),
        drainFlushedWr(id),
        reclaimAndDestroyInitiatorQp(id),
      }
    },
  }

  // =========================================================================
  // QP Lifetime Safety Invariants
  // =========================================================================

  // 1. Every backend QP with active wire or flushed WRs is owned by a live protocol endpoint
  //    (zero QP use-after-destroy) and respects WR depth bounds.
  val inv_no_qp_use_after_destroy: bool =
    backend_qps.keys().forall(id => {
      val qp = backend_qps.get(id)
      qp.wire_wrs >= 0
        and qp.flushed_wrs >= 0
        and qp.wire_wrs + qp.flushed_wrs <= MAX_QP_WR
        and ((qp.wire_wrs > 0 or qp.flushed_wrs > 0) implies proto_eps.keys().contains(id))
    })

  // 2. QP verbs state safety: QInit has 0 WRs, QErr has 0 wire WRs (all flushed), QRts has 0 flushed WRs.
  val inv_qp_wr_state_safety: bool =
    backend_qps.keys().forall(id => {
      val qp = backend_qps.get(id)
      if (qp.state == QInit) qp.wire_wrs == 0 and qp.flushed_wrs == 0
      else if (qp.state == QErr) qp.wire_wrs == 0
      else qp.flushed_wrs == 0
    })

  // 3. Initiator Protocol <-> Backend QP sync & zero leaked initiator QPs.
  val inv_initiator_qp_sync: bool = {
    val backendInitIds = backend_qps.keys().filter(id => id < PASSIVE_ID_BASE)
    all {
      // No leaked initiator QPs in backend once GC'd from proto_eps
      backendInitIds.subseteq(proto_eps.keys()),
      // Every PReady endpoint has a live QRts backend QP
      proto_eps.keys().forall(id =>
        (proto_eps.get(id) == PReady) implies (
          backend_qps.keys().contains(id) and backend_qps.get(id).state == QRts
        )
      ),
      // Pending handshakes are never reclaimed/GC'd prematurely
      pending_handshakes.subseteq(proto_eps.keys()),
      proto_eps.keys().forall(id =>
        pending_handshakes.contains(id) == (proto_eps.get(id) == PHandshaking)
      ),
    }
  }

  // 4. Passive QPs are FIFO-bounded, always QRts, and never leak on connect error or eviction.
  val inv_passive_qp_fifo_no_leak: bool = {
    val passiveSet = passive_queue.foldl(Set(), (acc, id) => acc.union(Set(id)))
    val backendPassiveIds = backend_qps.keys().filter(id => id >= PASSIVE_ID_BASE)
    all {
      passive_queue.length() <= MAX_PASSIVE_QPS,
      passiveSet.size() == passive_queue.length(),
      backendPassiveIds == passiveSet,
      passiveSet.forall(id => backend_qps.get(id).state == QRts),
    }
  }

  // 5. Strict ID disjointness between initiator and passive QPs.
  val inv_initiator_passive_disjoint: bool = {
    val passiveSet = passive_queue.foldl(Set(), (acc, id) => acc.union(Set(id)))
    proto_eps.keys().intersect(passiveSet).size() == 0
  }

  val all_invariants: bool = all {
    inv_no_qp_use_after_destroy,
    inv_qp_wr_state_safety,
    inv_initiator_qp_sync,
    inv_passive_qp_fifo_no_leak,
    inv_initiator_passive_disjoint,
  }

  // =========================================================================
  // Built-in Quint Scenario Tests
  // =========================================================================

  run initiatorFullQpLifecycleTest = {
    init
      .then(createInitiatorEp)
      .then(handshakeCreateQp(1))
      .then(handshakeConnectOk(1))
      .then(postWr(1))
      .then(postWr(1))
      .then(completeWireWrOk(1))
      .then(resetInitiatorQp(1))
      .then(drainFlushedWr(1))
      .then(reclaimAndDestroyInitiatorQp(1))
      .expect(
        not(backend_qps.keys().contains(1))
          and not(proto_eps.keys().contains(1))
          and all_invariants
      )
  }

  run handshakeFailBeforeAndAfterCreateQpTest = {
    init
      // Case A: handshake fails before create_endpoint_qps
      .then(createInitiatorEp)
      .then(handshakeConnectFailed(1))
      .then(reclaimAndDestroyInitiatorQp(1))
      // Case B: handshake fails after create_endpoint_qps (QInit -> QErr -> Destroyed)
      .then(createInitiatorEp)
      .then(handshakeCreateQp(2))
      .then(handshakeConnectFailed(2))
      .then(reclaimAndDestroyInitiatorQp(2))
      .expect(
        backend_qps.keys().size() == 0
          and proto_eps.keys().size() == 0
          and all_invariants
      )
  }

  run passiveFifoEvictionAndConnectRollbackTest = {
    init
      .then(passiveBootstrapOk)       // id 100
      .then(passiveBootstrapOk)       // id 101
      .then(passiveBootstrapConnectErr) // id 102 rolled back immediately
      .then(passiveBootstrapOk)       // id 103 evicts oldest (100), keeps 101 & 103
      .expect(
        not(backend_qps.keys().contains(100))
          and backend_qps.keys().contains(101)
          and not(backend_qps.keys().contains(102))
          and backend_qps.keys().contains(103)
          and all_invariants
      )
  }
}
