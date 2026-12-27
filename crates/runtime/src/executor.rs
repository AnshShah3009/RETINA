use crate::Result;
use cv_hal::DeviceId;
use parking_lot::RwLock;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const RESIZE_TIMEOUT_SECS: u64 = 30;

/// RAII guard that decrements the inflight job counter on drop.
/// Ensures the counter is properly decremented even if the job panics.
struct JobGuard(Arc<AtomicUsize>);

impl Drop for JobGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Log a panic that nobody waits for. The panic hook has already printed where
/// it happened.
fn report_panic(payload: Box<dyn std::any::Any + Send>) {
    let message = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("no message");
    tracing::error!(
        "a job on thread '{}' panicked: {message}",
        std::thread::current().name().unwrap_or("unnamed")
    );
    // Its destructor may panic too, which nothing would catch.
    std::mem::forget(payload);
}

/// Pin the current thread to `core` and return whether that worked.
fn pin_current_thread(core: usize) -> bool {
    // The bits in the system's core mask. A larger id would panic.
    const MASK_BITS: usize = if cfg!(windows) { 64 } else { 1024 };
    core < MASK_BITS && core_affinity::set_for_current(core_affinity::CoreId { id: core })
}

/// Return an error if a thread cannot be pinned to one of `cores`.
fn check_cores(cores: &[usize]) -> Result<()> {
    // Trying it is the only test: the list of the system leaves out the cores
    // that the calling thread itself is not pinned to. macOS takes an affinity
    // as a mere hint, or not at all.
    if cfg!(target_os = "macos") {
        return Ok(());
    }
    let unusable = std::thread::scope(|scope| {
        scope
            .spawn(|| cores.iter().find(|&&core| !pin_current_thread(core)))
            .join()
    });
    match unusable {
        Ok(None) => Ok(()),
        Ok(Some(core)) => Err(crate::Error::RuntimeError(format!(
            "core_affinity: core {core} does not exist or may not be used"
        ))),
        Err(_) => Err(crate::Error::RuntimeError(
            "core_affinity: checking the cores failed".into(),
        )),
    }
}

#[derive(Clone)]
pub struct ExecutorConfig {
    pub num_threads: usize,
    pub name: String,
    pub work_stealing: bool,
    /// The core for each thread, by thread index. Threads past the end of the
    /// list are not pinned. A core that does not exist is an error, except on
    /// macOS, which takes a core as a mere hint, or not at all.
    pub core_affinity: Option<Vec<usize>>,
}

impl Default for ExecutorConfig {
    fn default() -> Self {
        Self {
            num_threads: num_cpus::get(),
            name: "executor".to_string(),
            work_stealing: true,
            core_affinity: None,
        }
    }
}

pub struct Executor {
    device_id: DeviceId,
    /// Shared rather than borrowed: a job holds the pool it runs on, not the
    /// lock. A job may submit more work to its own executor, and if it held the
    /// lock, that inner call would queue behind a resize that is itself waiting
    /// for the job to end.
    pool: RwLock<Arc<rayon::ThreadPool>>,
    /// The process that the threads of `pool` belong to.
    pid: AtomicU32,
    config: RwLock<ExecutorConfig>,
    inflight_jobs: Arc<AtomicUsize>,
    resizing: AtomicBool,
}

impl std::fmt::Debug for Executor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Executor")
            .field("device_id", &self.device_id)
            .field("num_threads", &self.config.read().num_threads)
            .field("inflight_jobs", &self.inflight_jobs.load(Ordering::Relaxed))
            .finish()
    }
}

impl Executor {
    pub fn new(device_id: DeviceId, num_threads: usize, name: &str) -> Result<Self> {
        Self::with_config(
            device_id,
            ExecutorConfig {
                num_threads,
                name: name.to_string(),
                ..Default::default()
            },
        )
    }

    pub fn with_config(device_id: DeviceId, config: ExecutorConfig) -> Result<Self> {
        let pool = Self::build_pool(&config)?;

        Ok(Self {
            device_id,
            pool: RwLock::new(Arc::new(pool)),
            pid: AtomicU32::new(std::process::id()),
            config: RwLock::new(config),
            inflight_jobs: Arc::new(AtomicUsize::new(0)),
            resizing: AtomicBool::new(false),
        })
    }

    fn build_pool(config: &ExecutorConfig) -> Result<rayon::ThreadPool> {
        let name_clone = config.name.clone();
        let cores_clone = config.core_affinity.clone();

        let mut builder = rayon::ThreadPoolBuilder::new()
            .num_threads(config.num_threads)
            .thread_name(move |idx| format!("{}-{}", name_clone, idx))
            // Without a handler, rayon aborts the process when a job panics.
            .panic_handler(report_panic);

        if let Some(cores) = cores_clone {
            check_cores(&cores)?;
            builder = builder.start_handler(move |idx| {
                if let Some(&core) = cores.get(idx) {
                    pin_current_thread(core);
                }
            });
        }

        builder
            .build()
            .map_err(|e| crate::Error::RuntimeError(format!("Failed to build thread pool: {}", e)))
    }

    /// The threads that run the jobs.
    ///
    /// Only the thread that calls `fork()` goes on in the child process. The
    /// pool of the parent would take jobs there and never run one, so the child
    /// gets a pool of its own at its first job.
    ///
    /// For libraries that take a pool. Jobs given to it directly do not count
    /// in [`load`](Self::load), and a resize does not wait for them. Ask for the
    /// pool at every use, since a resize or a fork replaces it.
    pub fn pool(&self) -> Arc<rayon::ThreadPool> {
        self.pool_in(std::process::id())
    }

    fn pool_in(&self, pid: u32) -> Arc<rayon::ThreadPool> {
        if self.pid.load(Ordering::Acquire) == pid {
            return self.pool.read().clone();
        }
        let mut pool = self.pool.write();
        if self.pid.load(Ordering::Acquire) != pid {
            let fresh = Self::build_pool(&self.config.read())
                .expect("threads for the executor of a forked process");
            // Dropping the old pool would wake threads that do not exist.
            std::mem::forget(std::mem::replace(&mut *pool, Arc::new(fresh)));
            // The jobs that were running are those of the parent.
            self.inflight_jobs.store(0, Ordering::SeqCst);
            self.resizing.store(false, Ordering::SeqCst);
            self.pid.store(pid, Ordering::Release);
        }
        pool.clone()
    }

    pub fn device_id(&self) -> DeviceId {
        self.device_id
    }

    pub fn num_threads(&self) -> usize {
        self.config.read().num_threads
    }

    pub fn work_stealing_enabled(&self) -> bool {
        self.config.read().work_stealing
    }

    /// Run `f` on the pool without waiting for it. If it panics, that is logged
    /// and the pool goes on.
    pub fn spawn<F>(&self, f: F)
    where
        F: FnOnce() + Send + 'static,
    {
        let pool = self.pool();
        let inflight = self.inflight_jobs.clone();
        inflight.fetch_add(1, Ordering::SeqCst);

        pool.spawn(move || {
            let _guard = JobGuard(inflight);
            f();
        });
    }

    pub fn install<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        let pool = self.pool();
        let inflight = self.inflight_jobs.clone();
        inflight.fetch_add(1, Ordering::SeqCst);
        let _guard = JobGuard(inflight);
        pool.install(f)
    }

    pub fn load(&self) -> usize {
        self.inflight_jobs.load(Ordering::Relaxed)
    }

    pub fn is_resizing(&self) -> bool {
        self.resizing.load(Ordering::Relaxed)
    }

    pub fn resize(&self, new_num_threads: usize) -> Result<()> {
        // A forked child first forgets the jobs and the resize of its parent.
        self.pool();
        if self
            .resizing
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::Relaxed)
            .is_err()
        {
            return Err(crate::Error::RuntimeError(
                "Executor is already being resized".into(),
            ));
        }

        let result = self.do_resize(new_num_threads);

        self.resizing.store(false, Ordering::Relaxed);
        result
    }

    fn do_resize(&self, new_num_threads: usize) -> Result<()> {
        self.rebuild_pool("resize", |config| config.num_threads = new_num_threads)
    }

    /// Wait until no job is running, then swap in a pool built from the changed
    /// configuration. `what` names the operation in a timeout error.
    fn rebuild_pool(&self, what: &str, change: impl FnOnce(&mut ExecutorConfig)) -> Result<()> {
        let timeout = Duration::from_secs(RESIZE_TIMEOUT_SECS);
        let start = Instant::now();
        let mut sleep_duration = Duration::from_micros(100);
        let max_sleep = Duration::from_millis(100);

        while self.load() > 0 {
            if start.elapsed() > timeout {
                return Err(crate::Error::RuntimeError(format!(
                    "Timeout waiting for jobs to complete during {what}"
                )));
            }
            std::thread::sleep(sleep_duration);
            sleep_duration = (sleep_duration * 2).min(max_sleep);
        }

        // Build from a copy, so that a failed build changes nothing. A job that
        // starts from here on finishes on the pool it started on.
        let mut config = self.config.read().clone();
        change(&mut config);
        let new_pool = Arc::new(Self::build_pool(&config)?);
        *self.pool.write() = new_pool;
        *self.config.write() = config;

        Ok(())
    }

    pub fn set_core_affinity(&self, cores: Vec<usize>) -> Result<()> {
        // A forked child first forgets the jobs and the resize of its parent.
        self.pool();
        if self
            .resizing
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::Relaxed)
            .is_err()
        {
            return Err(crate::Error::RuntimeError(
                "Executor is already being resized".into(),
            ));
        }

        let result = self.do_set_core_affinity(cores);

        self.resizing.store(false, Ordering::Relaxed);
        result
    }

    fn do_set_core_affinity(&self, cores: Vec<usize>) -> Result<()> {
        self.rebuild_pool("core affinity change", |config| {
            config.core_affinity = Some(cores)
        })
    }

    pub fn spawn_async<F, Fut>(&self, f: F) -> Result<()>
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: std::future::Future<Output = ()> + Send + 'static,
    {
        let inflight = self.inflight_jobs.clone();
        let handle = tokio::runtime::Handle::try_current().map_err(|_| {
            crate::Error::RuntimeError("No Tokio runtime available for spawn_async".into())
        })?;
        // Only count the job once we know it can actually be spawned, otherwise
        // the counter leaks permanently and resize()/set_core_affinity() spin
        // for 30s and then fail forever.
        inflight.fetch_add(1, Ordering::SeqCst);

        handle.spawn(async move {
            struct JobGuard(Arc<AtomicUsize>);
            impl Drop for JobGuard {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::SeqCst);
                }
            }
            let _guard = JobGuard(inflight);
            f().await;
        });

        Ok(())
    }

    pub fn spawn_batch<T, F>(&self, items: &[T], f: F)
    where
        T: Send + Sync,
        F: Fn(&T) + Send + Sync,
    {
        let pool = self.pool();
        let inflight = self.inflight_jobs.clone();
        inflight.fetch_add(1, Ordering::SeqCst);
        let _guard = JobGuard(inflight);

        pool.install(|| {
            use rayon::prelude::*;
            items.par_iter().for_each(|item| {
                f(item);
            });
        });
    }
}

pub struct ExecutorPool {
    device_id: DeviceId,
    executors: Vec<Arc<Executor>>,
}

impl ExecutorPool {
    pub fn new(device_id: DeviceId) -> Self {
        Self {
            device_id,
            executors: Vec::new(),
        }
    }

    pub fn add_executor(&mut self, executor: Arc<Executor>) {
        assert_eq!(executor.device_id(), self.device_id);
        self.executors.push(executor);
    }

    /// Remove an executor previously registered with [`add_executor`](Self::add_executor).
    ///
    /// Dropping the pool's reference lets the executor's rayon thread pool be
    /// torn down instead of leaking for the process lifetime.
    pub fn remove_executor(&mut self, executor: &Arc<Executor>) {
        self.executors.retain(|e| !Arc::ptr_eq(e, executor));
    }

    pub fn best_executor(&self) -> Option<Arc<Executor>> {
        self.executors.iter().min_by_key(|e| e.load()).cloned()
    }

    pub fn executor_count(&self) -> usize {
        self.executors.len()
    }

    pub fn total_load(&self) -> usize {
        self.executors.iter().map(|e| e.load()).sum()
    }

    pub fn least_loaded(&self) -> Option<(Arc<Executor>, usize)> {
        self.executors
            .iter()
            .map(|e| (e.clone(), e.load()))
            .min_by_key(|(_, load)| *load)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    #[test]
    fn test_executor_creation() {
        let executor = Executor::new(cv_hal::DeviceId(0), 4, "test").unwrap();
        assert_eq!(executor.num_threads(), 4);
        assert_eq!(executor.load(), 0);
    }

    /// The Python tests run jobs in a process that was really forked.
    #[test]
    fn a_forked_process_gets_threads_of_its_own() {
        let executor = Executor::new(cv_hal::DeviceId(0), 2, "test").unwrap();
        let parent = executor.pool();
        assert!(Arc::ptr_eq(&parent, &executor.pool()));

        executor.inflight_jobs.store(3, Ordering::SeqCst);
        executor.resizing.store(true, Ordering::SeqCst);
        let child_pid = std::process::id() + 1;
        let child = executor.pool_in(child_pid);
        assert!(!Arc::ptr_eq(&parent, &child));
        assert!(Arc::ptr_eq(&child, &executor.pool_in(child_pid)));
        assert_eq!(executor.load(), 0);
        assert!(!executor.is_resizing());
        assert_eq!(child.current_num_threads(), 2);
        assert_eq!(child.install(|| 6 * 7), 42);
    }

    #[test]
    fn test_executor_spawn() {
        let executor = Executor::new(cv_hal::DeviceId(0), 2, "test").unwrap();
        let counter = Arc::new(AtomicUsize::new(0));

        let counter_clone = counter.clone();
        executor.spawn(move || {
            counter_clone.fetch_add(1, Ordering::SeqCst);
        });

        // Poll with a deadline: a fixed 100 ms sleep failed when the whole
        // workspace's tests loaded the machine and the job had not run yet.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while counter.load(Ordering::SeqCst) == 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(counter.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_executor_pool() {
        let mut pool = ExecutorPool::new(cv_hal::DeviceId(0));

        let e1 = Arc::new(Executor::new(cv_hal::DeviceId(0), 2, "pool-1").unwrap());
        let e2 = Arc::new(Executor::new(cv_hal::DeviceId(0), 2, "pool-2").unwrap());

        pool.add_executor(e1.clone());
        pool.add_executor(e2.clone());

        assert_eq!(pool.executor_count(), 2);

        let best = pool.best_executor().unwrap();
        assert_eq!(best.load(), 0);
    }

    #[test]
    fn test_executor_pool_remove() {
        let mut pool = ExecutorPool::new(cv_hal::DeviceId(0));

        let e1 = Arc::new(Executor::new(cv_hal::DeviceId(0), 2, "rm-1").unwrap());
        let e2 = Arc::new(Executor::new(cv_hal::DeviceId(0), 2, "rm-2").unwrap());

        pool.add_executor(e1.clone());
        pool.add_executor(e2.clone());
        assert_eq!(pool.executor_count(), 2);

        pool.remove_executor(&e1);
        assert_eq!(pool.executor_count(), 1);
        let remaining = pool.best_executor().unwrap();
        assert!(Arc::ptr_eq(&remaining, &e2));

        // Removing an executor that is not registered is a no-op.
        pool.remove_executor(&e1);
        assert_eq!(pool.executor_count(), 1);
    }

    #[test]
    fn test_spawn_async_without_runtime_does_not_leak_inflight() {
        // No Tokio runtime on this test thread, so spawn_async must fail...
        let executor = Executor::new(cv_hal::DeviceId(0), 2, "async-test").unwrap();
        let res = executor.spawn_async(|| async {});
        assert!(res.is_err());
        // ...and it must not leave the in-flight counter incremented, otherwise
        // resize()/set_core_affinity() would spin for 30s and fail forever.
        assert_eq!(executor.load(), 0);
    }

    /// Poll until no job is running.
    fn wait_until_idle(executor: &Executor) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while executor.load() > 0 {
            assert!(Instant::now() < deadline, "a job never finished");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn test_a_panicking_job_leaves_the_pool_working() {
        let executor = Executor::new(cv_hal::DeviceId(0), 1, "panics").unwrap();
        executor.spawn(|| panic!("this panic is part of the test"));
        // A job may give work to its pool with rayon's own functions too.
        executor.spawn(|| rayon::spawn(|| std::panic::panic_any(7)));
        wait_until_idle(&executor);
        assert_eq!(executor.install(|| 7), 7);
    }

    /// macOS cannot pin a thread, so any core will do there.
    #[test]
    #[cfg(target_os = "macos")]
    fn test_cores_are_only_a_hint() {
        let config = ExecutorConfig {
            num_threads: 1,
            core_affinity: Some(vec![100_000]),
            ..Default::default()
        };
        let executor = Executor::with_config(cv_hal::DeviceId(0), config).unwrap();
        executor.set_core_affinity(vec![0]).unwrap();
        assert_eq!(executor.install(|| 7), 7);
    }

    #[test]
    #[cfg(not(target_os = "macos"))]
    fn test_a_core_that_does_not_exist_is_an_error() {
        // 1024 is one past the largest id that Linux's `cpu_set_t` can hold.
        for core in [1023, 1024, 100_000] {
            let config = ExecutorConfig {
                num_threads: 1,
                core_affinity: Some(vec![core]),
                ..Default::default()
            };
            assert!(Executor::with_config(cv_hal::DeviceId(0), config).is_err());
        }

        let first = core_affinity::get_core_ids().unwrap()[0].id;
        let executor = Executor::new(cv_hal::DeviceId(0), 1, "cores").unwrap();
        executor.set_core_affinity(vec![first]).unwrap();
        assert!(executor.set_core_affinity(vec![first, 1023]).is_err());
        // The failed call left the pool pinned to the first core.
        let pinned = executor.install(|| core_affinity::get_core_ids().unwrap());
        assert_eq!(pinned, [core_affinity::CoreId { id: first }]);
    }

    /// A job may use the executor it runs on while another thread resizes it.
    #[test]
    fn test_nested_calls_during_a_resize_do_not_deadlock() {
        let executor = Arc::new(Executor::new(cv_hal::DeviceId(0), 2, "nested").unwrap());
        let (done, finished) = std::sync::mpsc::channel();
        // Both threads are detached: joining them would hang on a deadlock.
        let resizing = Arc::downgrade(&executor);
        std::thread::spawn(move || {
            for threads in [1, 2].into_iter().cycle() {
                let Some(executor) = resizing.upgrade() else {
                    return;
                };
                let _ = executor.resize(threads);
            }
        });
        std::thread::spawn(move || {
            for _ in 0..1000 {
                executor.install(|| {
                    // Long enough for a resize that saw no jobs to reach the lock.
                    std::thread::sleep(Duration::from_micros(500));
                    executor.install(|| assert!((1..=2).contains(&executor.num_threads())));
                    executor.spawn_batch(&[1, 2, 3], |_| {});
                });
                std::thread::sleep(Duration::from_micros(500));
            }
            let _ = done.send(());
        });
        finished
            .recv_timeout(Duration::from_secs(20))
            .expect("a job deadlocked with a concurrent resize");
    }
}
