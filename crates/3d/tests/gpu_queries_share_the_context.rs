//! `is_gpu_available` and `gpu_info` ask the one global GPU context.
//!
//! Each call used to create a device of its own and throw it away.

use cv_hal::gpu::GpuContext;
use std::time::Instant;

#[test]
fn queries_use_the_global_context() {
    let available = cv_3d::is_gpu_available();
    // Before: still uninitialised here, whatever the answer was.
    assert_eq!(GpuContext::global().is_ok(), available);

    // A name, not the debug dump of wgpu's device it used to be.
    let info = cv_3d::gpu_info();
    assert_eq!(info.is_some(), available);
    assert!(!info.unwrap_or_default().contains("Device {"));

    // Creating a device takes tens of milliseconds; looking it up does not.
    let start = Instant::now();
    for _ in 0..1000 {
        assert_eq!(cv_3d::is_gpu_available(), available);
    }
    assert!(start.elapsed().as_secs() < 2, "{:?}", start.elapsed());
}
