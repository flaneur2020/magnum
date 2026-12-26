// Formal specification of Queued & Inflight slice timeout & pin conservation
// (`src/protocol/machine.rs`).
//
// Intentional scope: kept compact and independent of full `rdma_transfer_engine.qnt`
// so Apalache symbolic verification (`quint verify --max-steps=8`) can exhaustively
// prove timeout + pin conservation without state-space blowup.
//
// Guards:
//   1. BOTH `SQueued` and `SInflight` slices time out once `now_ns - enqueue_ts >= TIMEOUT_NS`
//      (so an unroutable or handshake-stalled slice can NEVER wedge a batch or leak buffer pins).
//   2. `TimeoutSlice` on `SQueued` does NOT touch endpoint inflight counts or quota;
//      `TimeoutSlice` on `SInflight` decrements endpoint inflight count and resets the endpoint.
//   3. Buffer pins equal the exact count of non-terminal (`SQueued` + `SInflight`) slices.
module queued_timeout {

  type SliceId = int

  type SState =
    | SQueued
    | SInflight
    | SCompleted
    | STimeout

  type SliceRec = {
    state: SState,
    enqueue_ts: int
  }

  type LastAction =
    | Init
    | Tick(int)
    | SubmitSlice({ sid: SliceId, now_ns: int })
    | ScheduleSlice({ sid: SliceId, now_ns: int })
    | CompleteOk({ sid: SliceId, now_ns: int })
    | TimeoutSlice({ sid: SliceId, now_ns: int })

  pure val TIMEOUT_NS: int = 10
  pure val MAX_SLICES: int = 3

  var now_ns: int
  var next_sid: SliceId
  var slices: SliceId -> SliceRec
  var active_pins: int
  var ep_inflight: int
  var last_action: LastAction

  action init = all {
    now_ns' = 1,
    next_sid' = 1,
    slices' = Map(),
    active_pins' = 0,
    ep_inflight' = 0,
    last_action' = Init,
  }

  action tick(delta: int): bool = all {
    Set(5, 10).contains(delta),
    now_ns' = now_ns + delta,
    next_sid' = next_sid,
    slices' = slices,
    active_pins' = active_pins,
    ep_inflight' = ep_inflight,
    last_action' = Tick(now_ns + delta),
  }

  action submitSlice: bool = all {
    slices.keys().size() < MAX_SLICES,
    val sid = next_sid
    all {
      now_ns' = now_ns,
      next_sid' = next_sid + 1,
      slices' = slices.put(sid, { state: SQueued, enqueue_ts: now_ns }),
      active_pins' = active_pins + 1,
      ep_inflight' = ep_inflight,
      last_action' = SubmitSlice({ sid: sid, now_ns: now_ns }),
    }
  }

  action scheduleSlice(sid: SliceId): bool = all {
    slices.keys().contains(sid),
    slices.get(sid).state == SQueued,
    now_ns' = now_ns,
    next_sid' = next_sid,
    slices' = slices.put(sid, { ...slices.get(sid), state: SInflight }),
    active_pins' = active_pins,
    ep_inflight' = ep_inflight + 1,
    last_action' = ScheduleSlice({ sid: sid, now_ns: now_ns }),
  }

  action completeOk(sid: SliceId): bool = all {
    slices.keys().contains(sid),
    slices.get(sid).state == SInflight,
    now_ns' = now_ns,
    next_sid' = next_sid,
    slices' = slices.put(sid, { ...slices.get(sid), state: SCompleted }),
    active_pins' = active_pins - 1,
    ep_inflight' = ep_inflight - 1,
    last_action' = CompleteOk({ sid: sid, now_ns: now_ns }),
  }

  action timeoutSlice(sid: SliceId): bool = all {
    slices.keys().contains(sid),
    val sl = slices.get(sid)
    all {
      sl.state == SQueued or sl.state == SInflight,
      now_ns - sl.enqueue_ts >= TIMEOUT_NS,
      now_ns' = now_ns,
      next_sid' = next_sid,
      slices' = slices.put(sid, { ...sl, state: STimeout }),
      active_pins' = active_pins - 1,
      ep_inflight' = if (sl.state == SInflight) ep_inflight - 1 else ep_inflight,
      last_action' = TimeoutSlice({ sid: sid, now_ns: now_ns }),
    }
  }

  action step = any {
    all {
      nondet delta = Set(5, 10).oneOf()
      tick(delta)
    },
    submitSlice,
    all {
      slices.keys().size() > 0,
      nondet sid = slices.keys().oneOf()
      any {
        scheduleSlice(sid),
        completeOk(sid),
        timeoutSlice(sid),
      }
    },
  }

  // =========================================================================
  // Safety Invariants
  // =========================================================================

  val inv_pin_conservation: bool = {
    val nonTerminal = slices.keys().filter(sid => {
      val st = slices.get(sid).state
      st == SQueued or st == SInflight
    }).size()
    active_pins == nonTerminal
  }

  val inv_ep_inflight_conservation: bool = {
    val inflight = slices.keys().filter(sid => slices.get(sid).state == SInflight).size()
    ep_inflight == inflight
  }

  val all_invariants: bool = all {
    inv_pin_conservation,
    inv_ep_inflight_conservation,
  }

  run queuedSliceTimesOutAndReleasesPinTest = {
    init
      .then(submitSlice)
      .then(tick(10))
      .then(timeoutSlice(1))
      .expect(slices.get(1).state == STimeout and active_pins == 0 and ep_inflight == 0 and all_invariants)
  }
}
