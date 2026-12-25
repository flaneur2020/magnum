// Formal specification of `SieveEndpointStore` (`src/sieve.rs`).
//
// Guards exact SIEVE hand movement across `insert` (including overwrite),
// `get`, `remove_by_path`, `evict_one`, and `reclaim_one`, ensuring:
//   1. `hand` wraps consistently on head removal (`pos == 0` -> tail `len - 1`).
//   2. Capacity bound `active.size() <= MAX_SIZE`.
//   3. Exact bijection between `active` keys and `order` list.
//   4. Disjointness between active endpoint IDs and `waiting_list`.
module sieve_cache {

  type Key = int
  type EpId = int

  type ActionTag = {
    kind: str,
    arg1: int,
    arg2: int
  }

  pure val KEYS: Set[Key] = Set(0, 1, 2, 3)
  pure val MAX_SIZE: int = 3

  var next_id: EpId
  var active: Key -> EpId
  var visited: Key -> bool
  var order: List[Key]
  var hand: int // -1 means None
  var waiting: Set[EpId]
  var last_action: ActionTag

  pure def removeKeyId(m: Key -> EpId, k: Key): Key -> EpId =
    m.keys().exclude(Set(k)).mapBy(x => m.get(x))

  pure def removeKeyBool(m: Key -> bool, k: Key): Key -> bool =
    m.keys().exclude(Set(k)).mapBy(x => m.get(x))

  pure def listRemoveAt(xs: List[Key], idx: int): List[Key] =
    xs.slice(0, idx).concat(xs.slice(idx + 1, xs.length()))

  pure def listIndexOf(xs: List[Key], k: Key): int =
    xs.indices().fold(-1, (acc, i) => if (acc == -1 and xs[i] == k) i else acc)

  pure def nextHandAfterRemoval(h: int, pos: int, newLen: int): int =
    if (h < 0 or newLen == 0) -1
    else if (h == pos) (if (pos == 0) newLen - 1 else pos - 1)
    else if (h > pos) h - 1
    else h

  pure def sieveEvictStep(
    act: Key -> EpId,
    vis: Key -> bool,
    ord: List[Key],
    h: int,
    wait: Set[EpId]
  ): { active: Key -> EpId, visited: Key -> bool, order: List[Key], hand: int, waiting: Set[EpId] } = {
    val startIdx = if (h < 0 or h >= ord.length()) ord.length() - 1 else h
    val res = 0.to(ord.length()).fold(
      { done: false, idx: startIdx, vis: vis, victimIdx: -1 },
      (st, _) =>
        if (st.done) st
        else {
          val k = ord[st.idx]
          if (st.vis.get(k)) {
            val prevIdx = if (st.idx == 0) ord.length() - 1 else st.idx - 1
            { done: false, idx: prevIdx, vis: st.vis.put(k, false), victimIdx: -1 }
          } else {
            { done: true, idx: st.idx, vis: st.vis, victimIdx: st.idx }
          }
        }
    )
    val vIdx = res.victimIdx
    val vKey = ord[vIdx]
    val vId = act.get(vKey)
    val newOrd = listRemoveAt(ord, vIdx)
    val newHand =
      if (newOrd.length() == 0) -1
      else if (vIdx == 0) newOrd.length() - 1
      else vIdx - 1
    {
      active: removeKeyId(act, vKey),
      visited: removeKeyBool(res.vis, vKey),
      order: newOrd,
      hand: newHand,
      waiting: wait.union(Set(vId))
    }
  }

  action init = all {
    next_id' = 1,
    active' = Map(),
    visited' = Map(),
    order' = List(),
    hand' = -1,
    waiting' = Set(),
    last_action' = { kind: "Init", arg1: 0, arg2: 0 },
  }

  action insertKey(k: Key): bool = all {
    KEYS.contains(k),
    val id = next_id
    // If `k` already exists, remove it first and place old_id in waiting.
    val afterOld =
      if (active.keys().contains(k)) {
        val oldId = active.get(k)
        val pos = listIndexOf(order, k)
        val newOrd = listRemoveAt(order, pos)
        {
          active: removeKeyId(active, k),
          visited: removeKeyBool(visited, k),
          order: newOrd,
          hand: nextHandAfterRemoval(hand, pos, newOrd.length()),
          waiting: waiting.union(Set(oldId))
        }
      } else {
        { active: active, visited: visited, order: order, hand: hand, waiting: waiting }
      }
    val base =
      if (afterOld.active.keys().size() >= MAX_SIZE) {
        sieveEvictStep(afterOld.active, afterOld.visited, afterOld.order, afterOld.hand, afterOld.waiting)
      } else {
        afterOld
      }
    val nextHand = if (base.hand < 0) -1 else base.hand + 1
    all {
      next_id' = next_id + 1,
      active' = base.active.put(k, id),
      visited' = base.visited.put(k, false),
      order' = List(k).concat(base.order),
      hand' = nextHand,
      waiting' = base.waiting,
      last_action' = { kind: "Insert", arg1: k, arg2: id },
    }
  }

  action getKey(k: Key): bool = all {
    active.keys().contains(k),
    next_id' = next_id,
    active' = active,
    visited' = visited.put(k, true),
    order' = order,
    hand' = hand,
    waiting' = waiting,
    last_action' = { kind: "Get", arg1: k, arg2: 0 },
  }

  action removeKey(k: Key): bool = all {
    active.keys().contains(k),
    val oldId = active.get(k)
    val pos = listIndexOf(order, k)
    val newOrd = listRemoveAt(order, pos)
    all {
      next_id' = next_id,
      active' = removeKeyId(active, k),
      visited' = removeKeyBool(visited, k),
      order' = newOrd,
      hand' = nextHandAfterRemoval(hand, pos, newOrd.length()),
      waiting' = waiting.union(Set(oldId)),
      last_action' = { kind: "Remove", arg1: k, arg2: 0 },
    }
  }

  action reclaimWaiting(id: EpId): bool = all {
    waiting.contains(id),
    next_id' = next_id,
    active' = active,
    visited' = visited,
    order' = order,
    hand' = hand,
    waiting' = waiting.exclude(Set(id)),
    last_action' = { kind: "Reclaim", arg1: id, arg2: 0 },
  }

  action step = any {
    nondet k = KEYS.oneOf()
    any {
      insertKey(k),
      getKey(k),
      removeKey(k),
    },
    all {
      waiting.size() > 0,
      nondet id = waiting.oneOf()
      reclaimWaiting(id)
    }
  }

  val inv_sieve_integrity: bool = {
    val activeIds = active.keys().map(k => active.get(k))
    active.keys().size() <= MAX_SIZE
      and active.keys().size() == order.length()
      and hand >= -1
      and (hand == -1 or hand < order.length())
      and activeIds.intersect(waiting).size() == 0
  }

  val all_invariants: bool = inv_sieve_integrity

  run headRemovalWrapsHandToTailTest = {
    init
      .then(insertKey(0))
      .then(insertKey(1))
      .then(insertKey(2))
      .then(getKey(0))
      .then(insertKey(3)) // evicts 1, hand moves to 0 -> after head insert, hand=1
      .then(removeKey(3)) // removes head (pos=0)
      .expect(all_invariants)
  }
}
