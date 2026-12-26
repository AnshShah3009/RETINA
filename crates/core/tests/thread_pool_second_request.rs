//! A second `init_global_thread_pool` with another thread count. One test in
//! its own file, because the pool belongs to the whole process.

use cv_core::{current_cpu_threads, init_global_thread_pool};

/// The second request used to return `Ok` and change nothing.
#[test]
fn a_different_thread_count_is_an_error() {
    assert!(init_global_thread_pool(Some(0)).is_err());
    assert_eq!(init_global_thread_pool(Some(2)), Ok(()));
    assert_eq!(current_cpu_threads(), 2);
    assert_eq!(init_global_thread_pool(Some(2)), Ok(()));
    assert_eq!(init_global_thread_pool(None), Ok(()));
    let error = init_global_thread_pool(Some(4)).unwrap_err();
    assert!(error.contains('2') && error.contains('4'), "{error}");
    assert_eq!(current_cpu_threads(), 2);
}
