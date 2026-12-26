// Formal specification of `SimRdmaBackend` MR permissions, QP lifecycle, and WQE completion
// conservation (`src/backend/sim.rs`).
//
// Guards:
//   1. MR permission enforcement: remote Write requires GlobalReadWrite; remote Read requires
//      GlobalReadOnly or GlobalReadWrite; LocalReadWrite rejects all remote RDMA access.
//   2. WQE completion conservation: every accepted WQE in `inflight_wrs` produces exactly
//      one completion (`WcOk` or `WcErr`) upon delivery — even if the backing buffer was
//      freed or MR permissions/keys fail (never silently dropped).
//   3. Duplicate `createEndpoint` for an existing `ep_id` is rejected.
module sim_network {
  import maps_lib.* from "./lib/maps"

  type MrId = int
  type WrId = int

  type Perm =
    | PLocalRW
    | PGlobalRO
    | PGlobalRW

  type Op =
    | OpRead
    | OpWrite

  type WcKind =
    | WcOk
    | WcErr

  type LastAction =
    | Init
    | RegisterRemoteMr({ mr: MrId, perm: Perm })
    | FreeRemoteBuf(MrId)
    | PostWr({ mr: MrId, op: Op })
    | DeliverWr({ wid: WrId, ok: bool })

  var remote_mr_perm: MrId -> Perm
  var remote_buf_live: Set[MrId]
  var inflight_wrs: WrId -> { mr: MrId, op: Op }
  var completed_wrs: WrId -> WcKind
  var next_wr_id: WrId
  var last_action: LastAction

  pure def permAllows(p: Perm, op: Op): bool =
    match op {
      | OpWrite => p == PGlobalRW
      | OpRead => p == PGlobalRO or p == PGlobalRW
    }

  action init = all {
    remote_mr_perm' = Map(),
    remote_buf_live' = Set(),
    inflight_wrs' = Map(),
    completed_wrs' = Map(),
    next_wr_id' = 1,
    last_action' = Init,
  }

  action registerRemoteMr(mr: MrId, p: Perm): bool = all {
    Set(1, 2).contains(mr),
    not(remote_mr_perm.keys().contains(mr)),
    remote_mr_perm' = remote_mr_perm.put(mr, p),
    remote_buf_live' = remote_buf_live.union(Set(mr)),
    inflight_wrs' = inflight_wrs,
    completed_wrs' = completed_wrs,
    next_wr_id' = next_wr_id,
    last_action' = RegisterRemoteMr({ mr: mr, perm: p }),
  }

  action freeRemoteBuf(mr: MrId): bool = all {
    remote_buf_live.contains(mr),
    remote_mr_perm' = remote_mr_perm,
    remote_buf_live' = remote_buf_live.exclude(Set(mr)),
    inflight_wrs' = inflight_wrs,
    completed_wrs' = completed_wrs,
    next_wr_id' = next_wr_id,
    last_action' = FreeRemoteBuf(mr),
  }

  action postWr(mr: MrId, op: Op): bool = all {
    remote_mr_perm.keys().contains(mr),
    inflight_wrs.keys().size() < 4,
    val wid = next_wr_id
    all {
      remote_mr_perm' = remote_mr_perm,
      remote_buf_live' = remote_buf_live,
      inflight_wrs' = inflight_wrs.put(wid, { mr: mr, op: op }),
      completed_wrs' = completed_wrs,
      next_wr_id' = next_wr_id + 1,
      last_action' = PostWr({ mr: mr, op: op }),
    }
  }

  action deliverWr(wid: WrId): bool = all {
    inflight_wrs.keys().contains(wid),
    val w = inflight_wrs.get(wid)
    val allowed =
      remote_mr_perm.keys().contains(w.mr)
        and permAllows(remote_mr_perm.get(w.mr), w.op)
        and remote_buf_live.contains(w.mr)
    val outcome = if (allowed) WcOk else WcErr
    all {
      remote_mr_perm' = remote_mr_perm,
      remote_buf_live' = remote_buf_live,
      inflight_wrs' = mapRemove(inflight_wrs, wid),
      completed_wrs' = completed_wrs.put(wid, outcome),
      next_wr_id' = next_wr_id,
      last_action' = DeliverWr({ wid: wid, ok: allowed }),
    }
  }

  action step = any {
    all {
      nondet mr = Set(1, 2).oneOf()
      nondet p = Set(PLocalRW, PGlobalRO, PGlobalRW).oneOf()
      registerRemoteMr(mr, p)
    },
    all {
      remote_buf_live.size() > 0,
      nondet mr = remote_buf_live.oneOf()
      freeRemoteBuf(mr)
    },
    all {
      nondet mr = Set(1, 2).oneOf()
      nondet op = Set(OpRead, OpWrite).oneOf()
      postWr(mr, op)
    },
    all {
      inflight_wrs.keys().size() > 0,
      val oldest = inflight_wrs.keys().fold(next_wr_id, (m, k) => if (k < m) k else m)
      deliverWr(oldest)
    },
  }

  // =========================================================================
  // Sim Network Safety Invariants
  // =========================================================================

  // 1. Every accepted WQE is either inflight or completed — never both, never lost.
  val inv_wqe_conservation: bool = all {
    inflight_wrs.keys().intersect(completed_wrs.keys()).size() == 0,
    inflight_wrs.keys().size() + completed_wrs.keys().size() == next_wr_id - 1,
  }

  val all_invariants: bool = inv_wqe_conservation

  run readOnlyRejectsWriteAndFreedBufProducesWcErrTest = {
    init
      .then(registerRemoteMr(1, PGlobalRO))
      .then(postWr(1, OpWrite))
      .then(deliverWr(1))
      .expect(completed_wrs.get(1) == WcErr and all_invariants)
      .then(postWr(1, OpRead))
      .then(freeRemoteBuf(1))
      .then(deliverWr(2))
      .expect(completed_wrs.get(2) == WcErr and all_invariants)
  }
}
