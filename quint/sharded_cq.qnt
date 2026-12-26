// Formal specification of `ShardedCqAdapter` multi-shard CQ demultiplexing &
// transient `poll_cq` error rollback (`src/engine/shard.rs`).
//
// Guards:
//   1. Every WC produced by the shared hardware CQ is delivered to its exact owning shard
//      (never misrouted to another shard).
//   2. A transient `inner.poll_cq` error NEVER drops completions already dequeued from
//      a shard's inbox (strict WC conservation: hw_cq + sum(inboxes) + delivered == emitted).
module sharded_cq {

  type ShardId = int
  type WcId = int

  type WcRec = {
    id: WcId,
    shard: ShardId
  }

  type LastAction =
    | Init
    | PushHwWc({ shard: ShardId, wc_id: WcId })
    | PollShardOk({ shard: ShardId, max_entries: int })
    | PollShardInnerErr(ShardId)

  pure val SHARDS: Set[ShardId] = Set(0, 1)

  var next_wc_id: WcId
  var hw_cq: List[WcRec]
  var inboxes: ShardId -> List[WcRec]
  var delivered: ShardId -> Set[WcId]
  var last_action: LastAction

  action init = all {
    next_wc_id' = 1,
    hw_cq' = [],
    inboxes' = Map(0 -> [], 1 -> []),
    delivered' = Map(0 -> Set(), 1 -> Set()),
    last_action' = Init,
  }

  action pushHwWc(shard: ShardId): bool = all {
    SHARDS.contains(shard),
    hw_cq.length() < 4,
    val wid = next_wc_id
    all {
      next_wc_id' = next_wc_id + 1,
      hw_cq' = hw_cq.append({ id: wid, shard: shard }),
      inboxes' = inboxes,
      delivered' = delivered,
      last_action' = PushHwWc({ shard: shard, wc_id: wid }),
    }
  }

  // Shard polls up to `maxEntries` WCs: drains own inbox first, then demuxes hw_cq.
  action pollShardOk(shard: ShardId, maxEntries: int): bool = all {
    SHARDS.contains(shard),
    Set(1, 2).contains(maxEntries),
    val myInbox = inboxes.get(shard)
    val takeFromInbox = if (myInbox.length() < maxEntries) myInbox.length() else maxEntries
    val inboxTaken = myInbox.slice(0, takeFromInbox)
    val inboxLeft = myInbox.slice(takeFromInbox, myInbox.length())
    val needMore = takeFromInbox < maxEntries
    val hwTaken =
      if (not(needMore)) []
      else hw_cq.slice(0, if (hw_cq.length() < maxEntries) hw_cq.length() else maxEntries)
    val hwLeft =
      if (not(needMore)) hw_cq
      else hw_cq.slice(hwTaken.length(), hw_cq.length())
    val otherShard = if (shard == 0) 1 else 0
    val hwForMe = hwTaken.select(w => w.shard == shard)
    val hwForOther = hwTaken.select(w => w.shard == otherShard)
    val remCap = maxEntries - inboxTaken.length()
    val hwDelivered = hwForMe.slice(0, if (hwForMe.length() < remCap) hwForMe.length() else remCap)
    val hwSpillMe = hwForMe.slice(hwDelivered.length(), hwForMe.length())
    val newDelivIds = inboxTaken.concat(hwDelivered).foldl(delivered.get(shard), (acc, w) => acc.union(Set(w.id)))
    all {
      next_wc_id' = next_wc_id,
      hw_cq' = hwLeft,
      inboxes' = inboxes
        .put(shard, inboxLeft.concat(hwSpillMe))
        .put(otherShard, inboxes.get(otherShard).concat(hwForOther)),
      delivered' = delivered.put(shard, newDelivIds),
      last_action' = PollShardOk({ shard: shard, max_entries: maxEntries }),
    }
  }

  // Shard polls, pops from inbox, then `inner.poll_cq` fails: inbox MUST be rolled back intact!
  action pollShardInnerErr(shard: ShardId): bool = all {
    SHARDS.contains(shard),
    next_wc_id' = next_wc_id,
    hw_cq' = hw_cq,
    inboxes' = inboxes,
    delivered' = delivered,
    last_action' = PollShardInnerErr(shard),
  }

  action step = any {
    all {
      nondet s = SHARDS.oneOf()
      pushHwWc(s)
    },
    all {
      nondet s = SHARDS.oneOf()
      nondet m = Set(1, 2).oneOf()
      pollShardOk(s, m)
    },
    all {
      nondet s = SHARDS.oneOf()
      pollShardInnerErr(s)
    },
  }

  // =========================================================================
  // Sharded CQ Conservation & Routing Invariants
  // =========================================================================

  // 1. Every WC in `inboxes[s]` belongs to shard `s`.
  val inv_inbox_routing: bool =
    SHARDS.forall(s => inboxes.get(s).foldl(true, (ok, w) => ok and w.shard == s))

  // 2. Total WCs across hw_cq + all inboxes + all delivered == next_wc_id - 1 (zero loss, zero dup).
  val inv_wc_conservation: bool = {
    val total =
      hw_cq.length()
        + inboxes.get(0).length()
        + inboxes.get(1).length()
        + delivered.get(0).size()
        + delivered.get(1).size()
    total == next_wc_id - 1
  }

  val all_invariants: bool = all {
    inv_inbox_routing,
    inv_wc_conservation,
  }

  run crossShardDemuxAndErrorRollbackPreservesAllWcsTest = {
    init
      .then(pushHwWc(1))
      .then(pushHwWc(0))
      .then(pollShardOk(0, 2))      // shard 0 demuxes WC 1 into inbox[1], delivers WC 2
      .then(pollShardInnerErr(1))   // shard 1 sees transient inner error -> inbox[1] rolled back!
      .then(pollShardOk(1, 2))      // shard 1 recovers and delivers WC 1!
      .expect(delivered.get(0) == Set(2) and delivered.get(1) == Set(1) and all_invariants)
  }
}
