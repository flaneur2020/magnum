// Formal specification of bounded runtime pools & OS handle lifecycles:
//   1. `ThreadedHandshakeDriver` bounded queue & shutdown join (`src/engine/worker.rs`)
//   2. `TransferEngine::notify_rx` bounded `sync_channel` (`src/engine/mod.rs`)
//   3. `GrpcControlPlane::ChannelPool` bounded HTTP/2 channel cache (`src/control/grpc.rs`)
//   4. Two-step GDR DMA-BUF FD open -> register(ok|err) -> unconditional close (`src/engine/memory_registry.rs`)
module bounded_pools {

  type PeerId = int

  type LastAction =
    | Init
    | EnqueueHandshake
    | CompleteHandshake
    | DropHandshakePool
    | SendNotif
    | DrainNotifs
    | CacheChannel(PeerId)
    | ExportDmabufFd
    | FinishDmabufReg(bool)

  pure val PEERS: Set[PeerId] = Set(1, 2, 3)
  pure val MAX_CHANNELS: int = 2
  pure val MAX_HS_QUEUE: int = 2
  pure val HS_POOL_THREADS: int = 2
  pure val MAX_NOTIFS: int = 2

  var hs_pool_alive: bool
  var hs_threads: int
  var hs_queue: int
  var inbound_notifs: int
  var grpc_channels: Set[PeerId]
  var open_dmabuf_fds: int
  var last_action: LastAction

  action init = all {
    hs_pool_alive' = true,
    hs_threads' = HS_POOL_THREADS,
    hs_queue' = 0,
    inbound_notifs' = 0,
    grpc_channels' = Set(),
    open_dmabuf_fds' = 0,
    last_action' = Init,
  }

  action enqueueHandshake: bool = all {
    hs_pool_alive,
    hs_queue < MAX_HS_QUEUE,
    hs_pool_alive' = true,
    hs_threads' = hs_threads,
    hs_queue' = hs_queue + 1,
    inbound_notifs' = inbound_notifs,
    grpc_channels' = grpc_channels,
    open_dmabuf_fds' = open_dmabuf_fds,
    last_action' = EnqueueHandshake,
  }

  action completeHandshake: bool = all {
    hs_pool_alive,
    hs_queue > 0,
    hs_pool_alive' = true,
    hs_threads' = hs_threads,
    hs_queue' = hs_queue - 1,
    inbound_notifs' = inbound_notifs,
    grpc_channels' = grpc_channels,
    open_dmabuf_fds' = open_dmabuf_fds,
    last_action' = CompleteHandshake,
  }

  action dropHandshakePool: bool = all {
    hs_pool_alive,
    hs_pool_alive' = false,
    hs_threads' = 0,
    hs_queue' = 0,
    inbound_notifs' = inbound_notifs,
    grpc_channels' = grpc_channels,
    open_dmabuf_fds' = open_dmabuf_fds,
    last_action' = DropHandshakePool,
  }

  action sendNotif: bool = all {
    inbound_notifs < MAX_NOTIFS,
    hs_pool_alive' = hs_pool_alive,
    hs_threads' = hs_threads,
    hs_queue' = hs_queue,
    inbound_notifs' = inbound_notifs + 1,
    grpc_channels' = grpc_channels,
    open_dmabuf_fds' = open_dmabuf_fds,
    last_action' = SendNotif,
  }

  action drainNotifs: bool = all {
    inbound_notifs > 0,
    hs_pool_alive' = hs_pool_alive,
    hs_threads' = hs_threads,
    hs_queue' = hs_queue,
    inbound_notifs' = 0,
    grpc_channels' = grpc_channels,
    open_dmabuf_fds' = open_dmabuf_fds,
    last_action' = DrainNotifs,
  }

  action cacheChannel(p: PeerId): bool = all {
    PEERS.contains(p),
    val nextCh =
      if (grpc_channels.contains(p)) grpc_channels
      else if (grpc_channels.size() < MAX_CHANNELS) grpc_channels.union(Set(p))
      else {
        val victim = grpc_channels.fold(0, (_, x) => x)
        grpc_channels.exclude(Set(victim)).union(Set(p))
      }
    all {
      hs_pool_alive' = hs_pool_alive,
      hs_threads' = hs_threads,
      hs_queue' = hs_queue,
      inbound_notifs' = inbound_notifs,
      grpc_channels' = nextCh,
      open_dmabuf_fds' = open_dmabuf_fds,
      last_action' = CacheChannel(p),
    }
  }

  action exportDmabufFd: bool = all {
    open_dmabuf_fds == 0,
    hs_pool_alive' = hs_pool_alive,
    hs_threads' = hs_threads,
    hs_queue' = hs_queue,
    inbound_notifs' = inbound_notifs,
    grpc_channels' = grpc_channels,
    open_dmabuf_fds' = 1,
    last_action' = ExportDmabufFd,
  }

  action finishDmabufReg(regOk: bool): bool = all {
    open_dmabuf_fds == 1,
    hs_pool_alive' = hs_pool_alive,
    hs_threads' = hs_threads,
    hs_queue' = hs_queue,
    inbound_notifs' = inbound_notifs,
    grpc_channels' = grpc_channels,
    open_dmabuf_fds' = 0,
    last_action' = FinishDmabufReg(regOk),
  }

  action step = any {
    enqueueHandshake,
    completeHandshake,
    dropHandshakePool,
    sendNotif,
    drainNotifs,
    all {
      nondet p = PEERS.oneOf()
      cacheChannel(p)
    },
    exportDmabufFd,
    finishDmabufReg(true),
    finishDmabufReg(false),
  }

  val inv_handshake_pool_bounded_and_joined: bool = all {
    hs_queue >= 0,
    hs_queue <= MAX_HS_QUEUE,
    hs_threads == (if (hs_pool_alive) HS_POOL_THREADS else 0),
    not(hs_pool_alive) implies (hs_queue == 0),
  }

  val inv_inbound_notifs_bounded: bool =
    inbound_notifs >= 0 and inbound_notifs <= MAX_NOTIFS

  val inv_grpc_channels_bounded: bool =
    grpc_channels.size() <= MAX_CHANNELS

  val inv_dmabuf_fd_bounded: bool =
    open_dmabuf_fds >= 0 and open_dmabuf_fds <= 1

  val all_invariants: bool = all {
    inv_handshake_pool_bounded_and_joined,
    inv_inbound_notifs_bounded,
    inv_grpc_channels_bounded,
    inv_dmabuf_fd_bounded,
  }

  run boundedPoolsAndDmabufCloseTest = {
    init
      .then(enqueueHandshake)
      .then(sendNotif)
      .then(exportDmabufFd)
      .then(finishDmabufReg(false))
      .then(drainNotifs)
      .then(dropHandshakePool)
      .expect(not(hs_pool_alive) and hs_threads == 0 and open_dmabuf_fds == 0 and all_invariants)
  }
}
