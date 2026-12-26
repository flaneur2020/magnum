// Formal specification of `SieveEndpointStore` (`src/sieve.rs`).
//
// Imports pure SIEVE cache transitions from `quint/lib/sieve.qnt` (single source of truth).
// Guards:
//   1. `active` keys == `visited` keys == elements of `order` (exact bijection).
//   2. `active.size() <= MAX_SIZE`.
//   3. `hand == -1` or `0 <= hand < order.length()`.
//   4. `active` endpoint IDs and `waiting` endpoint IDs are strictly disjoint.
//   5. Removing the head (`pos == 0`) while `hand == 0` wraps `hand` to tail (`newOrder.length() - 1`).
module sieve_cache {
  import sieve_lib.* from "./lib/sieve"

  type Key = int
  type EpId = int

  type LastAction =
    | Init
    | Insert(Key)
    | Get(Key)
    | Remove(Key)
    | Reclaim(EpId)

  pure val KEYS: Set[Key] = Set(0, 1, 2, 3)
  pure val MAX_SIZE: int = 3

  var next_id: EpId
  var sieve: SieveState[Key]
  var last_action: LastAction

  action init = all {
    next_id' = 1,
    sieve' = SIEVE_EMPTY,
    last_action' = Init,
  }

  action insertKey(k: Key): bool = all {
    KEYS.contains(k),
    val id = next_id
    all {
      next_id' = next_id + 1,
      sieve' = sieveInsert(sieve, k, id, MAX_SIZE),
      last_action' = Insert(k),
    }
  }

  action getKey(k: Key): bool = all {
    KEYS.contains(k),
    next_id' = next_id,
    sieve' = sieveMarkVisited(sieve, k),
    last_action' = Get(k),
  }

  action removeKey(k: Key): bool = all {
    sieve.active.keys().contains(k),
    next_id' = next_id,
    sieve' = sieveRemoveByKey(sieve, k),
    last_action' = Remove(k),
  }

  action reclaimWaiting(id: EpId): bool = all {
    sieve.waiting.contains(id),
    next_id' = next_id,
    sieve' = sieveReclaim(sieve, id),
    last_action' = Reclaim(id),
  }

  action step = any {
    all {
      nondet k = KEYS.oneOf()
      any {
        insertKey(k),
        getKey(k),
        removeKey(k),
      }
    },
    all {
      sieve.waiting.size() > 0,
      nondet id = sieve.waiting.oneOf()
      reclaimWaiting(id)
    },
  }

  // =========================================================================
  // SIEVE Cache Safety Invariants
  // =========================================================================

  val inv_sieve_integrity: bool = sieveInvariant(sieve, MAX_SIZE)

  val all_invariants: bool = inv_sieve_integrity

  run headRemovalWrapsHandToTailTest = {
    init
      .then(insertKey(0))
      .then(insertKey(1))
      .then(insertKey(2))
      // Trigger eviction to initialize hand
      .then(getKey(0))
      .then(getKey(1))
      .then(insertKey(3))
      .expect(all_invariants)
      // Remove head element
      .then(removeKey(3))
      .expect(all_invariants)
  }
}
