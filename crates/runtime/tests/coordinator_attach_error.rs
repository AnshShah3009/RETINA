//! A coordinator that cannot be used is reported, not left out in silence.
//!
//! In a test binary with one test: the scheduler reads `CV_RUNTIME_SHM` once.

use cv_runtime::orchestrator::scheduler;

#[test]
fn the_reason_for_a_missing_coordinator_is_named() {
    // SAFETY: the only test in this binary, before anything reads the variable.
    unsafe { std::env::set_var("CV_RUNTIME_SHM", "no/such/dir") };
    let scheduler = scheduler().unwrap();
    assert!(scheduler.coordinator_device_usage().is_none());
    let errors = [
        scheduler.reserve_device(1, 10).unwrap_err().to_string(),
        scheduler.release_device(1).unwrap_err().to_string(),
        scheduler.wait_for_gpu(1, 10).unwrap_err().to_string(),
        scheduler.mock_init_device(1, 10).unwrap_err().to_string(),
    ];
    for error in errors {
        assert!(error.contains("no/such/dir"), "{error}");
    }
}
