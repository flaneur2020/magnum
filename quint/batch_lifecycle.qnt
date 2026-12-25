// Formal specification of multi-task Batch lifecycle & `overall_status` (`src/protocol/machine.rs`).
//
// Guards:
//   1. An empty newly-allocated batch has status `BInitial` (NEVER `BCompleted`).
//   2. A batch with >= 1 failed task AND >= 1 pending task MUST report `BPending`
//      (so `wait_batch` never returns early before `free_batch` can succeed!).
//   3. `freeBatch` succeeds if and only if all tasks in the batch are terminal.
module batch_lifecycle {

  type TaskId = int

  type BatchStatus =
    | BInitial
    | BPending
    | BCompleted
    | BFailed

  type TaskStatus =
    | TPending
    | TCompleted
    | TFailed

  type ActionTag = {
    kind: str,
    arg1: int
  }

  pure val MAX_TASKS: int = 3

  var batch_exists: bool
  var next_task_id: TaskId
  var tasks: TaskId -> TaskStatus
  var last_action: ActionTag

  pure def overallStatus(batchExists: bool, ts: TaskId -> TaskStatus): BatchStatus =
    if (not(batchExists) or ts.keys().size() == 0) BInitial
    else if (ts.keys().exists(tid => ts.get(tid) == TPending)) BPending
    else if (ts.keys().exists(tid => ts.get(tid) == TFailed)) BFailed
    else BCompleted

  action init = all {
    batch_exists' = false,
    next_task_id' = 1,
    tasks' = Map(),
    last_action' = { kind: "Init", arg1: 0 },
  }

  action allocBatch: bool = all {
    not(batch_exists),
    batch_exists' = true,
    next_task_id' = 1,
    tasks' = Map(),
    last_action' = { kind: "AllocBatch", arg1: MAX_TASKS },
  }

  action submitTask: bool = all {
    batch_exists,
    tasks.keys().size() < MAX_TASKS,
    val tid = next_task_id
    all {
      batch_exists' = true,
      next_task_id' = next_task_id + 1,
      tasks' = tasks.put(tid, TPending),
      last_action' = { kind: "SubmitTask", arg1: tid },
    }
  }

  action resolveTaskOk(tid: TaskId): bool = all {
    batch_exists,
    tasks.keys().contains(tid),
    tasks.get(tid) == TPending,
    batch_exists' = true,
    next_task_id' = next_task_id,
    tasks' = tasks.put(tid, TCompleted),
    last_action' = { kind: "ResolveTaskOk", arg1: tid },
  }

  action resolveTaskErr(tid: TaskId): bool = all {
    batch_exists,
    tasks.keys().contains(tid),
    tasks.get(tid) == TPending,
    batch_exists' = true,
    next_task_id' = next_task_id,
    tasks' = tasks.put(tid, TFailed),
    last_action' = { kind: "ResolveTaskErr", arg1: tid },
  }

  action freeBatch: bool = all {
    batch_exists,
    not(tasks.keys().exists(tid => tasks.get(tid) == TPending)),
    batch_exists' = false,
    next_task_id' = 1,
    tasks' = Map(),
    last_action' = { kind: "FreeBatch", arg1: 0 },
  }

  action step = any {
    allocBatch,
    submitTask,
    all {
      tasks.keys().size() > 0,
      nondet tid = tasks.keys().oneOf()
      any {
        resolveTaskOk(tid),
        resolveTaskErr(tid),
      }
    },
    freeBatch,
  }

  // =========================================================================
  // Batch Status Safety Invariants
  // =========================================================================

  // 1. Empty batch is BInitial, never BCompleted.
  val inv_empty_batch_is_initial: bool =
    (batch_exists and tasks.keys().size() == 0) implies (overallStatus(batch_exists, tasks) == BInitial)

  // 2. Any batch with a pending task MUST report BPending even if another task already failed.
  val inv_pending_overrides_early_failure: bool =
    (batch_exists and tasks.keys().exists(tid => tasks.get(tid) == TPending))
      implies (overallStatus(batch_exists, tasks) == BPending)

  // 3. Terminal overallStatus guarantees freeBatch precondition holds.
  val inv_terminal_means_freeable: bool = {
    val st = overallStatus(batch_exists, tasks)
    (st == BCompleted or st == BFailed) implies not(tasks.keys().exists(tid => tasks.get(tid) == TPending))
  }

  val all_invariants: bool = all {
    inv_empty_batch_is_initial,
    inv_pending_overrides_early_failure,
    inv_terminal_means_freeable,
  }

  run failedTaskWithPendingSiblingStaysPendingTest = {
    init
      .then(allocBatch)
      .then(submitTask)
      .then(submitTask)
      .then(resolveTaskErr(1))
      .expect(overallStatus(batch_exists, tasks) == BPending and all_invariants)
      .then(resolveTaskOk(2))
      .expect(overallStatus(batch_exists, tasks) == BFailed and all_invariants)
      .then(freeBatch)
      .expect(all_invariants)
  }
}
