// Pure shared library for the deterministic SIEVE endpoint cache (`src/sieve.rs`).
//
// Imported by both `quint/sieve_cache.qnt` and `quint/rdma_transfer_engine.qnt`
// so hand movement, wrap-to-tail on head removal, and deferred reclamation have
// a single source of truth.
module sieve_lib {

  type SieveState[k] = {
    active: k -> int,
    visited: k -> bool,
    order: List[k],
    hand: int, // -1 means None
    waiting: Set[int]
  }

  pure val SIEVE_EMPTY = {
    active: Map(),
    visited: Map(),
    order: [],
    hand: -1,
    waiting: Set()
  }

  pure def sieveRemoveMapKey(m: k -> v, key: k): k -> v =
    m.keys().exclude(Set(key)).mapBy(x => m.get(x))

  pure def sieveRemoveAt(xs: List[k], idx: int): List[k] =
    xs.slice(0, idx).concat(xs.slice(idx + 1, xs.length()))

  pure def sieveIndexOf(xs: List[k], key: k): int =
    xs.indices().fold(-1, (acc, i) => if (acc == -1 and xs[i] == key) i else acc)

  pure def sieveRemoveFromOrder(order: List[k], hand: int, key: k): { order: List[k], hand: int } = {
    val pos = sieveIndexOf(order, key)
    if (pos == -1) { order: order, hand: hand }
    else {
      val newOrder = sieveRemoveAt(order, pos)
      val newHand =
        if (newOrder.length() == 0) -1
        else if (hand == -1) -1
        else if (pos < hand) hand - 1
        else if (pos == hand) {
          if (pos > 0) pos - 1 else newOrder.length() - 1
        } else hand
      { order: newOrder, hand: newHand }
    }
  }

  // Exact single-victim SIEVE eviction matching `SieveEndpointStore::evict_one`.
  pure def sieveEvictOne(s: SieveState[k]): SieveState[k] = {
    val n = s.order.length()
    if (n == 0) s
    else {
      val start =
        if (s.hand == -1 or s.hand >= n) n - 1
        else s.hand
      val stepRes = range(0, 2 * n + 1).foldl(
        { found: false, idx: start, vmap: s.visited, victimIdx: start },
        (st, _) =>
          if (st.found) st
          else {
            val key = s.order[st.idx]
            if (st.vmap.get(key)) {
              val nextIdx = if (st.idx > 0) st.idx - 1 else n - 1
              { found: false, idx: nextIdx, vmap: st.vmap.put(key, false), victimIdx: st.victimIdx }
            } else {
              { found: true, idx: st.idx, vmap: st.vmap, victimIdx: st.idx }
            }
          }
      )
      val victimKey = s.order[stepRes.victimIdx]
      val victimEp = s.active.get(victimKey)
      val newOrder = sieveRemoveAt(s.order, stepRes.victimIdx)
      val newHand =
        if (newOrder.length() == 0) -1
        else if (stepRes.victimIdx > 0) stepRes.victimIdx - 1
        else newOrder.length() - 1
      {
        active: sieveRemoveMapKey(s.active, victimKey),
        visited: sieveRemoveMapKey(stepRes.vmap, victimKey),
        order: newOrder,
        hand: newHand,
        waiting: s.waiting.union(Set(victimEp))
      }
    }
  }

  pure def sieveInsert(s: SieveState[k], key: k, epId: int, maxSize: int): SieveState[k] = {
    val afterReplace =
      if (s.active.keys().contains(key)) {
        val oldId = s.active.get(key)
        val rm = sieveRemoveFromOrder(s.order, s.hand, key)
        {
          active: sieveRemoveMapKey(s.active, key),
          visited: sieveRemoveMapKey(s.visited, key),
          order: rm.order,
          hand: rm.hand,
          waiting: if (oldId != epId) s.waiting.union(Set(oldId)) else s.waiting
        }
      } else s
    val afterEvict =
      if (afterReplace.active.keys().size() >= maxSize) sieveEvictOne(afterReplace)
      else afterReplace
    {
      active: afterEvict.active.put(key, epId),
      visited: afterEvict.visited.put(key, false),
      order: [key].concat(afterEvict.order),
      hand: if (afterEvict.hand == -1) -1 else afterEvict.hand + 1,
      waiting: afterEvict.waiting.exclude(Set(epId))
    }
  }

  pure def sieveMarkVisited(s: SieveState[k], key: k): SieveState[k] =
    if (s.active.keys().contains(key)) { ...s, visited: s.visited.put(key, true) }
    else s

  pure def sieveRemoveByKey(s: SieveState[k], key: k): SieveState[k] =
    if (not(s.active.keys().contains(key))) s
    else {
      val epId = s.active.get(key)
      val rm = sieveRemoveFromOrder(s.order, s.hand, key)
      {
        active: sieveRemoveMapKey(s.active, key),
        visited: sieveRemoveMapKey(s.visited, key),
        order: rm.order,
        hand: rm.hand,
        waiting: s.waiting.union(Set(epId))
      }
    }

  pure def sieveRemoveById(s: SieveState[k], epId: int): SieveState[k] = {
    val matching = s.active.keys().filter(k => s.active.get(k) == epId)
    if (matching.size() == 0) s
    else {
      val k = matching.fold(s.order[0], (_, x) => x)
      sieveRemoveByKey(s, k)
    }
  }

  pure def sieveReclaim(s: SieveState[k], epId: int): SieveState[k] =
    { ...s, waiting: s.waiting.exclude(Set(epId)) }

  pure def sieveInvariant(s: SieveState[k], maxSize: int): bool = {
    val activeIds = s.active.keys().map(k => s.active.get(k))
    all {
      s.active.keys().size() <= maxSize,
      s.active.keys() == s.visited.keys(),
      s.order.length() == s.active.keys().size(),
      s.order.indices().forall(i => s.active.keys().contains(s.order[i])),
      s.hand == -1 or (s.hand >= 0 and s.hand < s.order.length()),
      activeIds.intersect(s.waiting).size() == 0,
    }
  }
}
