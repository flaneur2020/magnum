use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::engine::TransferEngine;
use crate::error::{MagnumError, Result};

/// Pluggable execution strategy for asynchronous endpoint handshakes.
///
/// Production engines use [`ThreadedHandshakeDriver`]; deterministic simulation
/// tests (DST) use [`QueuedHandshakeDriver`] so zero OS threads are spawned and
/// handshake ordering is 100% controlled by a seeded PRNG.
pub trait HandshakeDriver: Send + Sync {
    /// Enqueue an asynchronous handshake task without blocking the caller.
    /// Returns [`MagnumError::Busy`] if the driver's bounded queue is saturated.
    fn drive(&self, task: Box<dyn FnOnce() + Send + 'static>) -> Result<()>;
}

type HandshakeTask = Box<dyn FnOnce() + Send + 'static>;

/// Default production driver: fixed-size worker thread pool backed by a bounded
/// [`std::sync::mpsc::sync_channel`].
///
/// Guarantees bounded concurrency, non-blocking `try_send` backpressure (never
/// stalls shard `poll_work`), fallible thread-spawn rollback, and joins every
/// worker thread cleanly on [`Drop`].
pub struct ThreadedHandshakeDriver {
    tx: Mutex<Option<SyncSender<HandshakeTask>>>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl Default for ThreadedHandshakeDriver {
    fn default() -> Self {
        Self::new()
    }
}

impl ThreadedHandshakeDriver {
    /// Create a pool with 4 worker threads and a bounded queue of 256 pending handshakes.
    pub fn try_new() -> Result<Self> {
        Self::try_with_capacity(4, 256)
    }

    /// Create a pool with `num_threads` worker threads and a bounded queue of `queue_cap`,
    /// rolling back and joining already-spawned threads on OS spawn failure.
    pub fn try_with_capacity(num_threads: usize, queue_cap: usize) -> Result<Self> {
        let num_threads = num_threads.max(1);
        let queue_cap = queue_cap.max(1);
        let (tx, rx) = mpsc::sync_channel::<HandshakeTask>(queue_cap);
        let rx = Arc::new(Mutex::new(rx));
        let mut workers = Vec::with_capacity(num_threads);

        for i in 0..num_threads {
            let rx_clone = Arc::clone(&rx);
            let spawn_res = std::thread::Builder::new()
                .name(format!("magnum-handshake-{i}"))
                .spawn(move || loop {
                    let task = {
                        let guard = rx_clone.lock().unwrap();
                        guard.recv()
                    };
                    match task {
                        Ok(f) => f(),
                        Err(_) => break,
                    }
                });
            match spawn_res {
                Ok(handle) => workers.push(handle),
                Err(io_err) => {
                    drop(tx);
                    for h in workers {
                        let _ = h.join();
                    }
                    return Err(MagnumError::Io(format!(
                        "failed to spawn handshake pool worker {i}: {io_err}"
                    )));
                }
            }
        }

        Ok(Self {
            tx: Mutex::new(Some(tx)),
            workers: Mutex::new(workers),
        })
    }

    /// Panicking convenience constructor for tests.
    pub fn new() -> Self {
        Self::try_new().expect("failed to create ThreadedHandshakeDriver")
    }

    /// Panicking convenience constructor with custom bounds for tests.
    pub fn with_capacity(num_threads: usize, queue_cap: usize) -> Self {
        Self::try_with_capacity(num_threads, queue_cap)
            .expect("failed to create ThreadedHandshakeDriver")
    }
}

impl HandshakeDriver for ThreadedHandshakeDriver {
    fn drive(&self, task: HandshakeTask) -> Result<()> {
        let sender = self.tx.lock().unwrap().clone();
        let Some(tx) = sender else {
            return Err(MagnumError::InvalidState(
                "handshake driver pool is shut down".into(),
            ));
        };
        match tx.try_send(task) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) => Err(MagnumError::Busy(
                "handshake worker queue full".into(),
            )),
            Err(TrySendError::Disconnected(_)) => Err(MagnumError::InvalidState(
                "handshake driver pool is shut down".into(),
            )),
        }
    }
}

impl Drop for ThreadedHandshakeDriver {
    fn drop(&mut self) {
        // Close the channel first so all pool workers wake up and exit.
        let _ = self.tx.lock().unwrap().take();
        let cur = std::thread::current().id();
        let handles: Vec<JoinHandle<()>> = self.workers.lock().unwrap().drain(..).collect();
        for h in handles {
            if h.thread().id() != cur {
                let _ = h.join();
            }
        }
    }
}

/// Deterministic simulation driver: queues handshake tasks for single-threaded,
/// seed-controlled execution (reordering, delaying, or draining on demand).
#[derive(Default)]
pub struct QueuedHandshakeDriver {
    pending: Mutex<VecDeque<Box<dyn FnOnce() + Send + 'static>>>,
}

impl QueuedHandshakeDriver {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn pending_count(&self) -> usize {
        self.pending.lock().unwrap().len()
    }

    /// Execute the queued handshake at `index` (allowing deterministic reordering).
    pub fn run_at(&self, index: usize) -> bool {
        let task = {
            let mut q = self.pending.lock().unwrap();
            if index >= q.len() {
                return false;
            }
            q.remove(index)
        };
        if let Some(f) = task {
            f();
            true
        } else {
            false
        }
    }

    /// Execute all currently queued handshakes in FIFO order.
    pub fn drain_all(&self) -> usize {
        let mut count = 0;
        while self.run_at(0) {
            count += 1;
        }
        count
    }
}

impl HandshakeDriver for QueuedHandshakeDriver {
    fn drive(&self, task: Box<dyn FnOnce() + Send + 'static>) -> Result<()> {
        self.pending.lock().unwrap().push_back(task);
        Ok(())
    }
}

/// Optional observer callback invoked whenever a background shard worker encounters an error.
pub type WorkerErrorHandler = Arc<dyn Fn(usize, &MagnumError) + Send + Sync>;

/// Exclusive RAII lease handle for background per-shard worker threads started by
/// [`TransferEngine::start_workers`] or [`TransferEngine::start_workers_with_error_handler`].
///
/// Only one live `ShardedWorkerGuard` may exist per [`TransferEngine`] at a time
/// (enforced atomically at spawn time), preventing duplicate competing worker pools
/// and guaranteeing `workers_running` stays consistent until all threads are joined.
pub struct ShardedWorkerGuard {
    engine: Arc<TransferEngine>,
    stop: Arc<AtomicBool>,
    error_count: Arc<AtomicU64>,
    last_error: Arc<Mutex<Option<(usize, String)>>>,
    handles: Vec<JoinHandle<()>>,
}

impl ShardedWorkerGuard {
    pub(crate) fn try_spawn(
        engine: Arc<TransferEngine>,
        on_error: Option<WorkerErrorHandler>,
    ) -> Result<Self> {
        if engine
            .workers_running
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::Acquire)
            .is_err()
        {
            return Err(MagnumError::Busy(
                "background shard workers are already running for this engine".into(),
            ));
        }

        let stop = Arc::new(AtomicBool::new(false));
        let error_count = Arc::new(AtomicU64::new(0));
        let last_error: Arc<Mutex<Option<(usize, String)>>> = Arc::new(Mutex::new(None));
        let num_shards = engine.num_shards();

        let mut handles = Vec::with_capacity(num_shards);
        for shard_id in 0..num_shards {
            let eng = Arc::clone(&engine);
            let stop_flag = Arc::clone(&stop);
            let err_cnt = Arc::clone(&error_count);
            let last_err = Arc::clone(&last_error);
            let err_cb = on_error.clone();

            let spawn_res = std::thread::Builder::new()
                .name(format!("magnum-shard-{shard_id}"))
                .spawn(move || {
                    let mut idle_spins: u32 = 0;
                    while !stop_flag.load(Ordering::Relaxed) {
                        match eng.poll_shard_work(shard_id) {
                            Ok(true) => {
                                idle_spins = 0;
                            }
                            Ok(false) => {
                                idle_spins = idle_spins.saturating_add(1);
                                if idle_spins < 16 {
                                    std::thread::yield_now();
                                } else {
                                    std::thread::sleep(Duration::from_micros(100));
                                }
                            }
                            Err(err) => {
                                err_cnt.fetch_add(1, Ordering::Relaxed);
                                *last_err.lock().unwrap() = Some((shard_id, err.to_string()));
                                if let Some(ref cb) = err_cb {
                                    cb(shard_id, &err);
                                }
                                std::thread::sleep(Duration::from_micros(100));
                            }
                        }
                    }
                });

            match spawn_res {
                Ok(handle) => handles.push(handle),
                Err(io_err) => {
                    stop.store(true, Ordering::SeqCst);
                    for h in handles {
                        let _ = h.join();
                    }
                    engine.workers_running.store(false, Ordering::Release);
                    return Err(MagnumError::Io(format!(
                        "failed to spawn shard worker {shard_id}: {io_err}"
                    )));
                }
            }
        }

        Ok(Self {
            engine,
            stop,
            error_count,
            last_error,
            handles,
        })
    }

    /// Total number of errors observed across all background shard workers.
    pub fn error_count(&self) -> u64 {
        self.error_count.load(Ordering::Relaxed)
    }

    /// Most recent `(shard_id, error_message)` observed by a background worker, if any.
    pub fn last_error(&self) -> Option<(usize, String)> {
        self.last_error.lock().unwrap().clone()
    }

    /// Stop all shard worker threads and wait for them to exit.
    pub fn stop(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        if !self.stop.swap(true, Ordering::SeqCst) {
            for h in self.handles.drain(..) {
                let _ = h.join();
            }
            self.engine.workers_running.store(false, Ordering::Release);
        }
    }
}

impl Drop for ShardedWorkerGuard {
    fn drop(&mut self) {
        self.stop_inner();
    }
}
