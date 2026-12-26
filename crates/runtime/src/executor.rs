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

#[derive(Clone)]
pub struct ExecutorConfig {
    pub num_threads: usize,
    pub name: String,
    pub work_stealing: bool,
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
            .thread_name(move |idx| format!("{}-{}", name_clone, idx));

        if let Some(cores) = cores_clone {
            builder = builder.start_handler(move |idx| {
                if idx < cores.len() {
                    let core_id = core_affinity::CoreId { id: cores[idx] };
                    core_affinity::set_for_current(core_id);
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
    fn pool(&self) -> Arc<rayon::ThreadPool> {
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
        // In a forked child this also forgets the jobs of the parent.
        self.pool();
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
        let child_pid = std::process::id() + 1;
        let child = executor.pool_in(child_pid);
        assert!(!Arc::ptr_eq(&parent, &child));
        assert!(Arc::ptr_eq(&child, &executor.pool_in(child_pid)));
        assert_eq!(executor.load(), 0);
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
