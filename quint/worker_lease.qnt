// Formal specification of `ShardedWorkerGuard` exclusive worker lease &
// partial-spawn rollback (`src/engine/worker.rs`).
//
// Guards:
//   1. At most 1 active `ShardedWorkerGuard` lease per `TransferEngine`.
//   2. Spawned worker threads == NUM_SHARDS iff the lease is held (0 otherwise).
//   3. Partial thread-spawn failure rolls back already-spawned threads and releases the lease.
module worker_lease {

  type LastAction =
    | Init
    | TrySpawnOk
    | TrySpawnPartialErr
    | DropGuard

  pure val NUM_SHARDS: int = 2

  var lease_held: bool
  var spawned_threads: int
  var active_guards: int
  var last_action: LastAction

  action init = all {
    lease_held' = false,
    spawned_threads' = 0,
    active_guards' = 0,
    last_action' = Init,
  }

  action trySpawnOk: bool = all {
    not(lease_held),
    lease_held' = true,
    spawned_threads' = NUM_SHARDS,
    active_guards' = active_guards + 1,
    last_action' = TrySpawnOk,
  }

  action trySpawnPartialErr: bool = all {
    not(lease_held),
    lease_held' = false,
    spawned_threads' = 0,
    active_guards' = active_guards,
    last_action' = TrySpawnPartialErr,
  }

  action dropGuard: bool = all {
    active_guards > 0,
    lease_held' = false,
    spawned_threads' = 0,
    active_guards' = active_guards - 1,
    last_action' = DropGuard,
  }

  action step = any {
    trySpawnOk,
    trySpawnPartialErr,
    dropGuard,
  }

  val inv_exclusive_lease_and_no_orphan_threads: bool = all {
    active_guards >= 0,
    active_guards <= 1,
    lease_held == (active_guards == 1),
    spawned_threads == (if (lease_held) NUM_SHARDS else 0),
  }

  val all_invariants: bool = inv_exclusive_lease_and_no_orphan_threads

  run partialRollbackThenSpawnAndDropTest = {
    init
      .then(trySpawnPartialErr)
      .expect(not(lease_held) and spawned_threads == 0 and all_invariants)
      .then(trySpawnOk)
      .expect(lease_held and spawned_threads == NUM_SHARDS and all_invariants)
      .then(dropGuard)
      .expect(not(lease_held) and spawned_threads == 0 and all_invariants)
  }
}
