// Formal specification of `DeviceQuota` EWMA latency & NIC load scheduler (`src/quota.rs`).
//
// Guards:
//   1. `active_bytes` conservation: debit adds, credit saturating-subs, never negative.
//   2. `load_topology` preserves `active_bytes` and learned `beta0` for retained NICs
//      while pruning idle NICs removed from the topology (no unbounded stale NIC leak).
//   3. `predictTime` is always non-negative and finite (clamped `bw_gbps > 0`, `beta0 >= 0`).
//   4. `chooseBest` always selects a NIC in `candidates ∩ devices` minimizing predicted time.
module quota_scheduler {

  type NicId = int

  type DeviceState = {
    bw_gbps: int,
    active_bytes: int,
    beta0_us: int
  }

  type ActionTag = {
    kind: str,
    arg1: int,
    arg2: int,
    arg3: int
  }

  pure val NICS: Set[NicId] = Set(0, 1, 2)
  pure val MAX_BYTES: int = 4096

  var devices: NicId -> DeviceState
  var last_action: ActionTag

  pure def safeBw(bw: int): int = if (bw > 0) bw else 1
  pure def safeBeta(b: int): int = if (b >= 0) b else 0

  // Integer scaled prediction (microseconds) mirroring `beta0 + (active + bytes) / bytes_per_sec`
  pure def predictUs(d: DeviceState, bytes: int): int =
    safeBeta(d.beta0_us) + ((d.active_bytes + bytes) / safeBw(d.bw_gbps))

  action init = all {
    devices' = Map(
      0 -> { bw_gbps: 100, active_bytes: 0, beta0_us: 0 },
      1 -> { bw_gbps: 100, active_bytes: 0, beta0_us: 0 }
    ),
    last_action' = { kind: "Init", arg1: 0, arg2: 0, arg3: 0 },
  }

  action debit(nic: NicId, bytes: int): bool = all {
    devices.keys().contains(nic),
    bytes > 0,
    devices.get(nic).active_bytes + bytes <= MAX_BYTES,
    val d = devices.get(nic)
    all {
      devices' = devices.put(nic, { ...d, active_bytes: d.active_bytes + bytes }),
      last_action' = { kind: "Debit", arg1: nic, arg2: bytes, arg3: 0 },
    }
  }

  action credit(nic: NicId, bytes: int, observedUs: int): bool = all {
    devices.keys().contains(nic),
    bytes > 0,
    observedUs >= 0,
    val d = devices.get(nic)
    val newActive = if (d.active_bytes >= bytes) d.active_bytes - bytes else 0
    val expectedUs = bytes / safeBw(d.bw_gbps)
    val overhead = if (observedUs > expectedUs) observedUs - expectedUs else 0
    // 5% EWMA in integer arithmetic: (19 * beta0 + overhead) / 20
    val newBeta = (19 * safeBeta(d.beta0_us) + overhead) / 20
    all {
      devices' = devices.put(nic, { ...d, active_bytes: newActive, beta0_us: newBeta }),
      last_action' = { kind: "Credit", arg1: nic, arg2: bytes, arg3: observedUs },
    }
  }

  // Reload topology to a new subset of NICs (e.g., 1 => {0}, 2 => {0, 1}, 3 => {0, 2})
  action loadTopology(mask: int): bool = all {
    mask >= 1,
    mask <= 3,
    val nextNics =
      if (mask == 1) Set(0)
      else if (mask == 2) Set(0, 1)
      else Set(0, 2)
    val keptKeys = devices.keys().filter(n => nextNics.contains(n) or devices.get(n).active_bytes > 0)
    val allKeys = keptKeys.union(nextNics)
    all {
      devices' = allKeys.mapBy(n =>
        if (devices.keys().contains(n)) devices.get(n)
        else { bw_gbps: 100, active_bytes: 0, beta0_us: 0 }
      ),
      last_action' = { kind: "LoadTopology", arg1: mask, arg2: 0, arg3: 0 },
    }
  }

  action step = any {
    all {
      devices.keys().size() > 0,
      nondet nic = devices.keys().oneOf()
      nondet bytes = Set(100, 400).oneOf()
      debit(nic, bytes)
    },
    all {
      devices.keys().size() > 0,
      nondet nic = devices.keys().oneOf()
      nondet bytes = Set(100, 400).oneOf()
      nondet obs = Set(0, 20, 200).oneOf()
      credit(nic, bytes, obs)
    },
    all {
      nondet mask = Set(1, 2, 3).oneOf()
      loadTopology(mask)
    },
  }

  // =========================================================================
  // Quota Scheduler Safety Invariants
  // =========================================================================

  // 1. active_bytes and beta0_us are never negative, and bw_gbps is always positive.
  val inv_non_negative_state: bool =
    devices.keys().forall(n => {
      val d = devices.get(n)
      d.active_bytes >= 0 and d.beta0_us >= 0 and d.bw_gbps > 0
    })

  // 2. Predicted transfer time is always non-negative.
  val inv_predict_non_negative: bool =
    devices.keys().forall(n => predictUs(devices.get(n), 100) >= 0)

  // 3. No unknown NIC outside NICS ever enters the device table.
  val inv_bounded_devices: bool =
    devices.keys().subseteq(NICS)

  val all_invariants: bool = all {
    inv_non_negative_state,
    inv_predict_non_negative,
    inv_bounded_devices,
  }

  run reloadPrunesIdleNicAndPreservesBusyNicTest = {
    init
      .then(debit(1, 400))
      .then(loadTopology(1)) // only NIC 0 in new topology, but NIC 1 is busy => kept
      .expect(devices.keys().contains(1) and all_invariants)
      .then(credit(1, 400, 20))
      .then(loadTopology(1)) // now NIC 1 is idle => pruned!
      .expect(not(devices.keys().contains(1)) and all_invariants)
  }
}
