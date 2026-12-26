//! Threads for a process made with `fork()`, as `multiprocessing` does on Linux.
//!
//! Only the thread that calls `fork()` exists in the child. The thread pools of
//! the parent are still in its memory, but nobody works in them, and a job given
//! to one waits forever. So a child does its work in a pool of its own.
//! (`cv_runtime::Executor` does the same for the pools of the resource groups.)

use std::process;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::errors::{Error, Result};
use crate::runtime::DeviceChoice;

/// The stack of a main thread on Linux, where the work runs without a fork.
const STACK_BYTES: usize = 8 << 20;

/// Whether this is a child of the process that first used the library.
pub fn forked() -> bool {
    static FIRST: OnceLock<u32> = OnceLock::new();
    *FIRST.get_or_init(process::id) != process::id()
}

/// Run `f` where its parallel loops find threads that exist.
///
/// In a forked child `f` runs on a thread of the pool, and while it waits for
/// a parallel loop that thread takes on other calls. So `f` must not hold a
/// lock that such a call may want: lock before calling this.
pub fn on_live_threads<T: Send>(f: impl FnOnce() -> Result<T> + Send) -> Result<T> {
    if !forked() {
        return f();
    }
    let device = DeviceChoice::here();
    threads()?.install(|| device.apply(f))
}

/// The pool of this process.
fn threads() -> Result<Arc<ThreadPool>> {
    static POOL: Mutex<Option<(u32, Arc<ThreadPool>)>> = Mutex::new(None);
    let mut slot = POOL.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((pid, pool)) = &*slot
        && *pid == process::id()
    {
        return Ok(pool.clone());
    }
    let pool = ThreadPoolBuilder::new()
        .num_threads(rayon::current_num_threads())
        .stack_size(STACK_BYTES)
        .build()
        .map_err(|e| Error::Runtime(format!("no threads for the forked process: {e}")))?;
    let pool = Arc::new(pool);
    // A child of a child finds the pool of its parent here. Dropping that would
    // wake threads that do not exist.
    std::mem::forget(slot.replace((process::id(), pool.clone())));
    Ok(pool)
}
