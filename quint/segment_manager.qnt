// Formal specification of `SegmentManager` remote segment cache (`src/segment.rs`).
//
// Guards:
//   1. `name_to_id`, `id_to_name`, and `cache` remain a strict bijection.
//   2. Opening a remote segment whose name collides with `LOCAL_NAME` NEVER inserts
//      a shadow remote entry (returns `LOCAL_SEG_ID`).
//   3. `refresh_remote` rejects descriptor name mismatches and unknown IDs.
//   4. `version` is strictly monotonic on every mutating operation.
module segment_manager {

  type SegId = int
  type NameId = int

  type ActionTag = {
    kind: str,
    arg1: int,
    arg2: int
  }

  pure val LOCAL_SEG_ID: SegId = 0
  pure val LOCAL_NAME: NameId = 0
  pure val REMOTE_NAMES: Set[NameId] = Set(1, 2, 3)
  pure val ALL_NAMES: Set[NameId] = Set(0, 1, 2, 3)

  var next_id: SegId
  var version: int
  var name_to_id: NameId -> SegId
  var id_to_name: SegId -> NameId
  var cache_rev: SegId -> int
  var last_action: ActionTag

  action init = all {
    next_id' = 1,
    version' = 0,
    name_to_id' = Map(),
    id_to_name' = Map(),
    cache_rev' = Map(),
    last_action' = { kind: "Init", arg1: 0, arg2: 0 },
  }

  // Open a remote segment by name. Colliding with LOCAL_NAME is a no-op returning LOCAL_SEG_ID.
  action openRemote(name: NameId): bool = all {
    ALL_NAMES.contains(name),
    if (name == LOCAL_NAME) all {
      next_id' = next_id,
      version' = version,
      name_to_id' = name_to_id,
      id_to_name' = id_to_name,
      cache_rev' = cache_rev,
      last_action' = { kind: "OpenRemote", arg1: name, arg2: LOCAL_SEG_ID },
    } else if (name_to_id.keys().contains(name)) {
      val id = name_to_id.get(name)
      all {
        next_id' = next_id,
        version' = version + 1,
        name_to_id' = name_to_id,
        id_to_name' = id_to_name,
        cache_rev' = cache_rev.put(id, cache_rev.get(id) + 1),
        last_action' = { kind: "OpenRemote", arg1: name, arg2: id },
      }
    } else {
      val id = next_id
      all {
        next_id' = next_id + 1,
        version' = version + 1,
        name_to_id' = name_to_id.put(name, id),
        id_to_name' = id_to_name.put(id, name),
        cache_rev' = cache_rev.put(id, 1),
        last_action' = { kind: "OpenRemote", arg1: name, arg2: id },
      }
    }
  }

  // Refresh an existing remote segment; mismatched name is rejected (no state change).
  action refreshRemote(id: SegId, descName: NameId): bool = all {
    id_to_name.keys().contains(id),
    ALL_NAMES.contains(descName),
    if (id_to_name.get(id) == descName) all {
      next_id' = next_id,
      version' = version + 1,
      name_to_id' = name_to_id,
      id_to_name' = id_to_name,
      cache_rev' = cache_rev.put(id, cache_rev.get(id) + 1),
      last_action' = { kind: "RefreshRemote", arg1: id, arg2: descName },
    } else all {
      next_id' = next_id,
      version' = version,
      name_to_id' = name_to_id,
      id_to_name' = id_to_name,
      cache_rev' = cache_rev,
      last_action' = { kind: "RefreshRemoteMismatch", arg1: id, arg2: descName },
    }
  }

  action closeRemote(id: SegId): bool = all {
    id_to_name.keys().contains(id),
    val name = id_to_name.get(id)
    val remIds = id_to_name.keys().exclude(Set(id))
    val remNames = name_to_id.keys().exclude(Set(name))
    all {
      next_id' = next_id,
      version' = version + 1,
      name_to_id' = remNames.mapBy(n => name_to_id.get(n)),
      id_to_name' = remIds.mapBy(i => id_to_name.get(i)),
      cache_rev' = remIds.mapBy(i => cache_rev.get(i)),
      last_action' = { kind: "CloseRemote", arg1: id, arg2: 0 },
    }
  }

  action step = any {
    all {
      nondet name = ALL_NAMES.oneOf()
      openRemote(name)
    },
    all {
      id_to_name.keys().size() > 0,
      nondet id = id_to_name.keys().oneOf()
      nondet descName = ALL_NAMES.oneOf()
      refreshRemote(id, descName)
    },
    all {
      id_to_name.keys().size() > 0,
      nondet id = id_to_name.keys().oneOf()
      closeRemote(id)
    },
  }

  // =========================================================================
  // Segment Manager Safety Invariants
  // =========================================================================

  // 1. LOCAL_NAME and LOCAL_SEG_ID never appear in the remote segment tables.
  val inv_no_local_shadow: bool = all {
    not(name_to_id.keys().contains(LOCAL_NAME)),
    not(id_to_name.keys().contains(LOCAL_SEG_ID)),
  }

  // 2. name_to_id, id_to_name, and cache_rev form a strict bijection.
  val inv_bijection: bool = all {
    id_to_name.keys() == cache_rev.keys(),
    name_to_id.keys().size() == id_to_name.keys().size(),
    name_to_id.keys().forall(n => {
      val id = name_to_id.get(n)
      id_to_name.keys().contains(id) and id_to_name.get(id) == n
    }),
    id_to_name.keys().forall(id => {
      val n = id_to_name.get(id)
      name_to_id.keys().contains(n) and name_to_id.get(n) == id
    }),
  }

  // 3. All allocated remote IDs are strictly positive and < next_id.
  val inv_id_bounds: bool =
    id_to_name.keys().forall(id => id >= 1 and id < next_id)

  val all_invariants: bool = all {
    inv_no_local_shadow,
    inv_bijection,
    inv_id_bounds,
  }

  run localNameCollisionAndRefreshMismatchTest = {
    init
      .then(openRemote(LOCAL_NAME))
      .expect(name_to_id.keys().size() == 0 and all_invariants)
      .then(openRemote(1))
      .then(refreshRemote(1, 2))
      .expect(id_to_name.get(1) == 1 and all_invariants)
      .then(closeRemote(1))
      .expect(name_to_id.keys().size() == 0 and all_invariants)
  }
}
