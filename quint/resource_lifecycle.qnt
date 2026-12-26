// Formal specification of bounded runtime resources & OS handle lifecycles:
//   1. `ShardedWorkerGuard` exclusive worker lease & partial-spawn rollback (`src/engine/worker.rs`)
//   2. GDR DMA-BUF file descriptor open -> register(ok|err) -> close lifecycle (`src/engine/memory_registry.rs`)
//   3. `GrpcControlPlane::ChannelPool` bounded HTTP/2 channel cache (`src/control/grpc.rs`)
//   4. `ThreadedHandshakeDriver` bounded worker pool & shutdown join (`src/engine/worker.rs`)
//   5. `TransferEngine::notify_rx` bounded `sync_channel` (`src/engine/mod.rs`)
//
// (Passive QPs, SegmentManager, and Batch/Slice GC are formally verified in their own
// dedicated MBT-checked specs: `qp_lifecycle.qnt`, `segment_manager.qnt`, `batch_lifecycle.qnt`.)
module resource_lifecycle {

  type PeerId = int

  type LastAction =
    | Init
    | TrySpawnWorkersOk
    | TrySpawnWorkersPartialErr
    | DropWorkerGuard
    | ExportDmabufFd
    | FinishDmabufReg(bool)
    | CacheGrpcChannel(PeerId)
    | EnqueueHandshake
    | CompleteHandshakeTask
    | DropHandshakePool
    | SendInboundNotif
    | DrainInboundNotifs

  pure val PEERS: Set[PeerId] = Set(1, 2, 3)
  pure val NUM_SHARDS: int = 2
  pure val MAX_CHANNELS: int = 2
  pure val MAX_HS_QUEUE: int = 2
  pure val HS_POOL_THREADS: int = 2
  pure val MAX_NOTIFS: int = 2

  // 1. Worker lease & threads
  var worker_lease: bool
  var spawned_threads: int
  var active_guards: int

  // 2. DMA-BUF FD open -> register -> close lifecycle
  var open_dmabuf_fds: int

  // 3. Bounded gRPC channel pool
  var grpc_channels: Set[PeerId]

  // 4. Bounded handshake thread pool
  var hs_pool_alive: bool
  var hs_threads: int
  var hs_queue: int

  // 5. Bounded inbound notification channel
  var inbound_notifs: int

  var last_action: LastAction

  action init = all {
    worker_lease' = false,
    spawned_threads' = 0,
    active_guards' = 0,
    open_dmabuf_fds' = 0,
    grpc_channels' = Set(),
    hs_pool_alive' = true,
    hs_threads' = HS_POOL_THREADS,
    hs_queue' = 0,
    inbound_notifs' = 0,
    last_action' = Init,
  }

  action keepWorkerAndFd = all {
    worker_lease' = worker_lease,
    spawned_threads' = spawned_threads,
    active_guards' = active_guards,
    open_dmabuf_fds' = open_dmabuf_fds,
  }

  action keepBoundedPools = all {
    grpc_channels' = grpc_channels,
    hs_pool_alive' = hs_pool_alive,
    hs_threads' = hs_threads,
    hs_queue' = hs_queue,
    inbound_notifs' = inbound_notifs,
  }

  // --- 1. Worker Lease ---
  action trySpawnWorkersOk: bool = all {
    not(worker_lease),
    worker_lease' = true,
    spawned_threads' = NUM_SHARDS,
    active_guards' = active_guards + 1,
    open_dmabuf_fds' = open_dmabuf_fds,
    keepBoundedPools,
    last_action' = TrySpawnWorkersOk,
  }

  // Partial thread-spawn failure must join already-spawned threads and release the lease.
  action trySpawnWorkersPartialErr: bool = all {
    not(worker_lease),
    worker_lease' = false,
    spawned_threads' = 0,
    active_guards' = active_guards,
    open_dmabuf_fds' = open_dmabuf_fds,
    keepBoundedPools,
    last_action' = TrySpawnWorkersPartialErr,
  }

  action dropWorkerGuard: bool = all {
    active_guards > 0,
    worker_lease' = false,
    spawned_threads' = 0,
    active_guards' = active_guards - 1,
    open_dmabuf_fds' = open_dmabuf_fds,
    keepBoundedPools,
    last_action' = DropWorkerGuard,
  }

  // --- 2. Two-step DMA-BUF FD lifecycle (export -> register ok/err + unconditional close) ---
  action exportDmabufFd: bool = all {
    open_dmabuf_fds == 0,
    worker_lease' = worker_lease,
    spawned_threads' = spawned_threads,
    active_guards' = active_guards,
    open_dmabuf_fds' = 1,
    keepBoundedPools,
    last_action' = ExportDmabufFd,
  }

  action finishDmabufReg(regOk: bool): bool = all {
    open_dmabuf_fds == 1,
    worker_lease' = worker_lease,
    spawned_threads' = spawned_threads,
    active_guards' = active_guards,
    open_dmabuf_fds' = 0, // unconditionally closed on BOTH Ok and Err
    keepBoundedPools,
    last_action' = FinishDmabufReg(regOk),
  }

  // --- 3. Bounded gRPC Channel Pool ---
  action cacheGrpcChannel(p: PeerId): bool = all {
    PEERS.contains(p),
    val nextCh =
      if (grpc_channels.contains(p)) grpc_channels
      else if (grpc_channels.size() < MAX_CHANNELS) grpc_channels.union(Set(p))
      else {
        val victim = grpc_channels.fold(0, (_, x) => x)
        grpc_channels.exclude(Set(victim)).union(Set(p))
      }
    all {
      keepWorkerAndFd,
      grpc_channels' = nextCh,
      hs_pool_alive' = hs_pool_alive,
      hs_threads' = hs_threads,
      hs_queue' = hs_queue,
      inbound_notifs' = inbound_notifs,
      last_action' = CacheGrpcChannel(p),
    }
  }

  // --- 4. Bounded Handshake Thread Pool ---
  action enqueueHandshake: bool = all {
    hs_pool_alive,
    hs_queue < MAX_HS_QUEUE,
    keepWorkerAndFd,
    grpc_channels' = grpc_channels,
    hs_pool_alive' = true,
    hs_threads' = hs_threads,
    hs_queue' = hs_queue + 1,
    inbound_notifs' = inbound_notifs,
    last_action' = EnqueueHandshake,
  }

  action completeHandshakeTask: bool = all {
    hs_pool_alive,
    hs_queue > 0,
    keepWorkerAndFd,
    grpc_channels' = grpc_channels,
    hs_pool_alive' = true,
    hs_threads' = hs_threads,
    hs_queue' = hs_queue - 1,
    inbound_notifs' = inbound_notifs,
    last_action' = CompleteHandshakeTask,
  }

  action dropHandshakePool: bool = all {
    hs_pool_alive,
    keepWorkerAndFd,
    grpc_channels' = grpc_channels,
    hs_pool_alive' = false,
    hs_threads' = 0,
    hs_queue' = 0,
    inbound_notifs' = inbound_notifs,
    last_action' = DropHandshakePool,
  }

  // --- 5. Bounded Inbound Notification Channel ---
  action sendInboundNotif: bool = all {
    inbound_notifs < MAX_NOTIFS,
    keepWorkerAndFd,
    grpc_channels' = grpc_channels,
    hs_pool_alive' = hs_pool_alive,
    hs_threads' = hs_threads,
    hs_queue' = hs_queue,
    inbound_notifs' = inbound_notifs + 1,
    last_action' = SendInboundNotif,
  }

  action drainInboundNotifs: bool = all {
    inbound_notifs > 0,
    keepWorkerAndFd,
    grpc_channels' = grpc_channels,
    hs_pool_alive' = hs_pool_alive,
    hs_threads' = hs_threads,
    hs_queue' = hs_queue,
    inbound_notifs' = 0,
    last_action' = DrainInboundNotifs,
  }

  action step = any {
    trySpawnWorkersOk,
    trySpawnWorkersPartialErr,
    dropWorkerGuard,
    exportDmabufFd,
    finishDmabufReg(true),
    finishDmabufReg(false),
    all {
      nondet p = PEERS.oneOf()
      cacheGrpcChannel(p)
    },
    enqueueHandshake,
    completeHandshakeTask,
    dropHandshakePool,
    sendInboundNotif,
    drainInboundNotifs,
  }

  // =========================================================================
  // Bounded Resource Safety Invariants
  // =========================================================================

  val inv_worker_lease_no_orphan_threads: bool = all {
    active_guards >= 0,
    active_guards <= 1,
    worker_lease == (active_guards == 1),
    spawned_threads == (if (worker_lease) NUM_SHARDS else 0),
  }

  val inv_dmabuf_fd_bounded: bool =
    open_dmabuf_fds >= 0 and open_dmabuf_fds <= 1

  val inv_grpc_channels_bounded: bool =
    grpc_channels.size() <= MAX_CHANNELS

  val inv_handshake_pool_bounded_and_joined: bool = all {
    hs_queue >= 0,
    hs_queue <= MAX_HS_QUEUE,
    hs_threads == (if (hs_pool_alive) HS_POOL_THREADS else 0),
    not(hs_pool_alive) implies (hs_queue == 0),
  }

  val inv_inbound_notifs_bounded: bool =
    inbound_notifs >= 0 and inbound_notifs <= MAX_NOTIFS

  val all_invariants: bool = all {
    inv_worker_lease_no_orphan_threads,
    inv_dmabuf_fd_bounded,
    inv_grpc_channels_bounded,
    inv_handshake_pool_bounded_and_joined,
    inv_inbound_notifs_bounded,
  }

  run workerLeaseAndDmabufLifecycleTest = {
    init
      .then(trySpawnWorkersPartialErr)
      .expect(not(worker_lease) and spawned_threads == 0 and all_invariants)
      .then(trySpawnWorkersOk)
      .expect(worker_lease and spawned_threads == NUM_SHARDS and all_invariants)
      .then(exportDmabufFd)
      .expect(open_dmabuf_fds == 1 and all_invariants)
      .then(finishDmabufReg(false))
      .expect(open_dmabuf_fds == 0 and all_invariants)
      .then(dropWorkerGuard)
      .expect(not(worker_lease) and spawned_threads == 0 and all_invariants)
  }
}
