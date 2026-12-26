// Pure shared library for the deterministic RailMonitor circuit-breaker (`src/rail.rs`).
//
// Imported by both `quint/rail_circuit_breaker.qnt` and `quint/rdma_transfer_engine.qnt`
// so there is a single source of truth for exponential-backoff cooldown semantics.
module rail_lib {

  type RailRec = {
    error_count: int,
    cooldown_ns: int,
    last_error_ns: int,
    paused: bool,
    paused_at_ns: int,
    resume_at_ns: int
  }

  pure val INIT_RAIL: RailRec = {
    error_count: 0,
    cooldown_ns: 0,
    last_error_ns: 0,
    paused: false,
    paused_at_ns: 0,
    resume_at_ns: 0
  }

  pure def railCooldownElapsed(r: RailRec, nowNs: int): bool =
    (nowNs - r.paused_at_ns) >= r.cooldown_ns

  pure def railIsAvailable(r: RailRec, nowNs: int): bool =
    not(r.paused) or railCooldownElapsed(r, nowNs)

  pure def railMarkFailed(
    r: RailRec,
    nowNs: int,
    errThreshold: int,
    errWindowNs: int,
    baseCooldownNs: int,
    maxCooldownNs: int
  ): RailRec =
    // Already paused and cooldown has NOT elapsed: record timestamp only,
    // never double-escalate cooldown on concurrent failures from the same dead rail.
    if (r.paused and not(railCooldownElapsed(r, nowNs)))
      { ...r, last_error_ns: nowNs }
    else {
      val resumed = r.paused and railCooldownElapsed(r, nowNs)
      val windowExpired = (r.error_count == 0) or ((nowNs - r.last_error_ns) > errWindowNs)
      val nextErr = if (resumed or windowExpired) 1 else r.error_count + 1
      if (nextErr >= errThreshold) {
        val base = if (baseCooldownNs > 1) baseCooldownNs else 1
        val maxCd = if (maxCooldownNs > base) maxCooldownNs else base
        val rawCd = if (r.cooldown_ns == 0) base else r.cooldown_ns * 2
        val nextCd = if (rawCd > maxCd) maxCd else rawCd
        {
          error_count: nextErr,
          cooldown_ns: nextCd,
          last_error_ns: nowNs,
          paused: true,
          paused_at_ns: nowNs,
          resume_at_ns: nowNs + nextCd
        }
      } else {
        {
          error_count: nextErr,
          cooldown_ns: r.cooldown_ns,
          last_error_ns: nowNs,
          paused: false,
          paused_at_ns: 0,
          resume_at_ns: 0
        }
      }
    }

  pure def railReset(r: RailRec): RailRec =
    {
      error_count: 0,
      cooldown_ns: r.cooldown_ns,
      last_error_ns: r.last_error_ns,
      paused: false,
      paused_at_ns: 0,
      resume_at_ns: 0
    }
}
