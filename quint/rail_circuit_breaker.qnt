// Formal specification of `RailMonitor` circuit-breaker (`src/rail.rs`).
//
// Imports pure circuit-breaker transitions from `quint/lib/rail.qnt` (single source of truth).
// Guards:
//   1. Cooldown-elapsed resume resets `error_count = 1` (never re-pauses on 1st error after resume).
//   2. Concurrent failures while already paused do NOT double-escalate `cooldown_ns`.
//   3. `paused == true` implies `cooldown_ns >= BASE_COOLDOWN_NS > 0` and `resume_at_ns > paused_at_ns`.
//   4. `error_window_ns` expiration resets `error_count` to 1.
module rail_circuit_breaker {
  import rail_lib.* from "./lib/rail"

  type RailId = int

  type LastAction =
    | Init
    | Tick(int)
    | MarkFailed({ rail: RailId, now_ns: int })
    | MarkRecovered(RailId)

  pure val RAILS: Set[RailId] = Set(0, 1)
  pure val ERR_THRESHOLD: int = 2
  pure val ERR_WINDOW_NS: int = 20
  pure val BASE_COOLDOWN_NS: int = 10
  pure val MAX_COOLDOWN_NS: int = 40

  var now_ns: int
  var rails: RailId -> RailRec
  var last_action: LastAction

  action init = all {
    now_ns' = 1,
    rails' = RAILS.mapBy(_ => INIT_RAIL),
    last_action' = Init,
  }

  action tick(delta: int): bool = all {
    Set(5, 10, 25).contains(delta),
    now_ns' = now_ns + delta,
    rails' = rails,
    last_action' = Tick(now_ns + delta),
  }

  action markFailed(r: RailId): bool = all {
    RAILS.contains(r),
    val cur = rails.get(r)
    val nextRail = railMarkFailed(cur, now_ns, ERR_THRESHOLD, ERR_WINDOW_NS, BASE_COOLDOWN_NS, MAX_COOLDOWN_NS)
    all {
      now_ns' = now_ns,
      rails' = rails.put(r, nextRail),
      last_action' = MarkFailed({ rail: r, now_ns: now_ns }),
    }
  }

  action markRecovered(r: RailId): bool = all {
    RAILS.contains(r),
    now_ns' = now_ns,
    rails' = rails.put(r, INIT_RAIL),
    last_action' = MarkRecovered(r),
  }

  action step = any {
    all {
      nondet delta = Set(5, 10, 25).oneOf()
      tick(delta)
    },
    all {
      nondet r = RAILS.oneOf()
      any {
        markFailed(r),
        markRecovered(r),
      }
    },
  }

  // =========================================================================
  // Circuit-Breaker Safety Invariants
  // =========================================================================

  val inv_cooldown_bounds: bool =
    RAILS.forall(r => {
      val st = rails.get(r)
      all {
        st.cooldown_ns >= 0,
        st.cooldown_ns <= MAX_COOLDOWN_NS,
        st.paused implies (st.cooldown_ns >= BASE_COOLDOWN_NS and st.resume_at_ns > st.paused_at_ns),
      }
    })

  val inv_error_count_non_negative: bool =
    RAILS.forall(r => rails.get(r).error_count >= 0)

  val all_invariants: bool = all {
    inv_cooldown_bounds,
    inv_error_count_non_negative,
  }

  run resumeDoesNotRepauseOnSingleErrorTest = {
    init
      .then(markFailed(0))
      .then(markFailed(0))
      .expect(rails.get(0).paused and rails.get(0).cooldown_ns == BASE_COOLDOWN_NS)
      // Concurrent failure while paused MUST NOT double-escalate cooldown_ns
      .then(markFailed(0))
      .expect(rails.get(0).paused and rails.get(0).cooldown_ns == BASE_COOLDOWN_NS)
      // Advance past cooldown, then 1 failure MUST NOT immediately re-pause
      .then(tick(10))
      .then(markFailed(0))
      .expect(not(rails.get(0).paused) and rails.get(0).error_count == 1 and all_invariants)
  }
}
