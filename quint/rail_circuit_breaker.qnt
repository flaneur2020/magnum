// Formal specification of `RailMonitor` (`src/rail.rs`) circuit-breaker semantics.
//
// Guards:
//   1. Cooldown-elapsed recovery: a failure after `now_ns >= resume_at_ns` starts a fresh
//      error window (`error_count = 1`) instead of immediately re-pausing on 1 error.
//   2. No cooldown escalation while already paused (`paused and now_ns < resume_at_ns`
//      never doubles `cooldown_ns` repeatedly on a burst of inflight failures).
//   3. Positive cooldown bound: whenever `paused == true`, `resume_at_ns > last_error_ns`
//      and `cooldown_ns <= MAX_COOLDOWN_NS`.
//   4. Window expiration: errors older than `ERROR_WINDOW_NS` reset `error_count = 1`.
module rail_circuit_breaker {

  type RailId = int

  type RailState = {
    error_count: int,
    cooldown_ns: int,
    last_error_ns: int,
    paused: bool,
    resume_at_ns: int
  }

  type ActionTag = {
    kind: str,
    arg1: int,
    arg2: int
  }

  pure val RAILS: Set[RailId] = Set(0, 1)
  pure val ERROR_THRESHOLD: int = 2
  pure val ERROR_WINDOW_NS: int = 20
  pure val BASE_COOLDOWN_NS: int = 10
  pure val MAX_COOLDOWN_NS: int = 40

  var now_ns: int
  var rails: RailId -> RailState
  var last_action: ActionTag

  pure def emptyRail: RailState = {
    error_count: 0,
    cooldown_ns: 0,
    last_error_ns: 0,
    paused: false,
    resume_at_ns: 0
  }

  action init = all {
    now_ns' = 10,
    rails' = RAILS.mapBy(_ => emptyRail),
    last_action' = { kind: "Init", arg1: 10, arg2: 0 },
  }

  action tick(delta: int): bool = all {
    delta > 0,
    now_ns' = now_ns + delta,
    rails' = rails,
    last_action' = { kind: "Tick", arg1: now_ns + delta, arg2: 0 },
  }

  action markFailed(r: RailId): bool = all {
    RAILS.contains(r),
    val st = rails.get(r)
    // If already paused and cooldown has NOT elapsed, do not double-escalate cooldown.
    val stillPaused = st.paused and now_ns < st.resume_at_ns
    val nextSt =
      if (stillPaused) {
        { ...st, last_error_ns: now_ns }
      } else {
        // Either not paused, or cooldown elapsed (resumed): start fresh count if resumed or window expired.
        val resumed = st.paused and now_ns >= st.resume_at_ns
        val windowExpired = st.error_count == 0 or (now_ns - st.last_error_ns) > ERROR_WINDOW_NS
        val nextErr = if (resumed or windowExpired) 1 else st.error_count + 1
        if (nextErr >= ERROR_THRESHOLD) {
          val doubled = if (st.cooldown_ns == 0) BASE_COOLDOWN_NS else st.cooldown_ns * 2
          val nextCd = if (doubled > MAX_COOLDOWN_NS) MAX_COOLDOWN_NS else doubled
          {
            error_count: nextErr,
            cooldown_ns: nextCd,
            last_error_ns: now_ns,
            paused: true,
            resume_at_ns: now_ns + nextCd
          }
        } else {
          {
            error_count: nextErr,
            cooldown_ns: st.cooldown_ns,
            last_error_ns: now_ns,
            paused: false,
            resume_at_ns: 0
          }
        }
      }
    all {
      now_ns' = now_ns,
      rails' = rails.put(r, nextSt),
      last_action' = { kind: "MarkFailed", arg1: r, arg2: now_ns },
    }
  }

  action markRecovered(r: RailId): bool = all {
    RAILS.contains(r),
    now_ns' = now_ns,
    rails' = rails.put(r, emptyRail),
    last_action' = { kind: "MarkRecovered", arg1: r, arg2: 0 },
  }

  action step = any {
    nondet delta = Set(1, 5, 10, 25).oneOf()
    tick(delta),
    nondet r = RAILS.oneOf()
    any {
      markFailed(r),
      markRecovered(r),
    }
  }

  // =========================================================================
  // Safety Invariants
  // =========================================================================

  val inv_cooldown_bounds: bool =
    RAILS.forall(r => {
      val st = rails.get(r)
      st.cooldown_ns >= 0
        and st.cooldown_ns <= MAX_COOLDOWN_NS
        and (st.paused implies (st.cooldown_ns >= BASE_COOLDOWN_NS and st.resume_at_ns > 0))
    })

  val inv_error_count_nonneg: bool =
    RAILS.forall(r => rails.get(r).error_count >= 0)

  val inv_unpaused_below_threshold: bool =
    RAILS.forall(r => {
      val st = rails.get(r)
      not(st.paused) implies st.error_count < ERROR_THRESHOLD
    })

  val all_invariants: bool = all {
    inv_cooldown_bounds,
    inv_error_count_nonneg,
    inv_unpaused_below_threshold,
  }

  run resumeDoesNotRepauseOnSingleErrorTest = {
    init
      .then(markFailed(0))
      .then(markFailed(0)) // paused at t=10, cooldown=10, resume_at=20
      .then(markFailed(0)) // still paused at t=10: must NOT escalate cooldown to 20!
      .then(tick(10))      // t=20: resumed
      .then(markFailed(0)) // single error after resume: error_count=1, NOT paused!
      .expect(
        not(rails.get(0).paused)
          and rails.get(0).error_count == 1
          and rails.get(0).cooldown_ns == BASE_COOLDOWN_NS
          and all_invariants
      )
  }
}
