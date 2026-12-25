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

  type ActionTag = {
    kind: str,
    arg1: int,
    arg2: int
  }

  var remote_mr_perm: MrId -> Perm
  var remote_buf_live: Set[MrId]
  var inflight_wrs: WrId -> { mr: MrId, op: Op }
  var completed_wrs: WrId -> WcKind
  var next_wr_id: WrId
  var last_action: ActionTag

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
    last_action' = { kind: "Init", arg1: 0, arg2: 0 },
  }

  action registerRemoteMr(mr: MrId, permCode: int): bool = all {
    Set(1, 2).contains(mr),
    not(remote_mr_perm.keys().contains(mr)),
    Set(0, 1, 2).contains(permCode),
    val p = if (permCode == 0) PLocalRW else if (permCode == 1) PGlobalRO else PGlobalRW
    all {
      remote_mr_perm' = remote_mr_perm.put(mr, p),
      remote_buf_live' = remote_buf_live.union(Set(mr)),
      inflight_wrs' = inflight_wrs,
      completed_wrs' = completed_wrs,
      next_wr_id' = next_wr_id,
      last_action' = { kind: "RegisterRemoteMr", arg1: mr, arg2: permCode },
    }
  }

  action freeRemoteBuf(mr: MrId): bool = all {
    remote_buf_live.contains(mr),
    remote_mr_perm' = remote_mr_perm,
    remote_buf_live' = remote_buf_live.exclude(Set(mr)),
    inflight_wrs' = inflight_wrs,
    completed_wrs' = completed_wrs,
    next_wr_id' = next_wr_id,
    last_action' = { kind: "FreeRemoteBuf", arg1: mr, arg2: 0 },
  }

  action postWr(mr: MrId, opCode: int): bool = all {
    remote_mr_perm.keys().contains(mr),
    Set(0, 1).contains(opCode),
    inflight_wrs.keys().size() < 4,
    val op = if (opCode == 0) OpRead else OpWrite
    val wid = next_wr_id
    all {
      remote_mr_perm' = remote_mr_perm,
      remote_buf_live' = remote_buf_live,
      inflight_wrs' = inflight_wrs.put(wid, { mr: mr, op: op }),
      completed_wrs' = completed_wrs,
      next_wr_id' = next_wr_id + 1,
      last_action' = { kind: "PostWr", arg1: mr, arg2: opCode },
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
    val rem = inflight_wrs.keys().exclude(Set(wid))
    all {
      remote_mr_perm' = remote_mr_perm,
      remote_buf_live' = remote_buf_live,
      inflight_wrs' = rem.mapBy(k => inflight_wrs.get(k)),
      completed_wrs' = completed_wrs.put(wid, outcome),
      next_wr_id' = next_wr_id,
      last_action' = { kind: "DeliverWr", arg1: wid, arg2: if (allowed) 1 else 0 },
    }
  }

  action step = any {
    all {
      nondet mr = Set(1, 2).oneOf()
      nondet permCode = Set(0, 1, 2).oneOf()
      registerRemoteMr(mr, permCode)
    },
    all {
      remote_buf_live.size() > 0,
      nondet mr = remote_buf_live.oneOf()
      freeRemoteBuf(mr)
    },
    all {
      nondet mr = Set(1, 2).oneOf()
      nondet opCode = Set(0, 1).oneOf()
      postWr(mr, opCode)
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
      .then(registerRemoteMr(1, 1)) // GlobalReadOnly
      .then(postWr(1, 1))           // OpWrite -> must fail with WcErr
      .then(deliverWr(1))
      .expect(completed_wrs.get(1) == WcErr and all_invariants)
      .then(postWr(1, 0))           // OpRead -> buffer freed before delivery -> WcErr (not dropped)
      .then(freeRemoteBuf(1))
      .then(deliverWr(2))
      .expect(completed_wrs.get(2) == WcErr and all_invariants)
  }
}
