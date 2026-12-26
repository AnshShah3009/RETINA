//! `init_global_thread_pool` when rayon already runs. One test in its own
//! file, because the pool belongs to the whole process.

use cv_core::{current_cpu_threads, init_global_thread_pool};

/// rayon says "The global thread pool has already been initialized."; the code
/// looked for "already initialized" in it, so the first parallel call before
/// `init` made every later `init` fail.
#[test]
fn a_pool_that_runs_already_is_accepted_if_it_fits() {
    rayon::join(|| (), || ());
    let threads = current_cpu_threads();
    assert_eq!(init_global_thread_pool(None), Ok(()));
    assert_eq!(init_global_thread_pool(Some(threads)), Ok(()));

    let error = init_global_thread_pool(Some(threads + 1)).unwrap_err();
    assert!(error.contains(&threads.to_string()), "{error}");
    assert!(error.contains(&(threads + 1).to_string()), "{error}");
    assert!(init_global_thread_pool(Some(0)).is_err());

    // A request that could not be met does not spoil the later ones.
    assert_eq!(init_global_thread_pool(None), Ok(()));
}
