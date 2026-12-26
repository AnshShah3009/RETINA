//! Releasing one buffer's VRAM reservation leaves the others alone.
//!
//! Kept in its own test binary with a single test: the scheduler reads
//! `CV_RUNTIME_SHM` once per process.

mod noop_gpu;

use cv_runtime::memory::UnifiedBuffer;
use cv_runtime::orchestrator::{WorkloadHint, scheduler};
use std::time::Duration;

const MB: usize = 1024 * 1024;

/// The scheduler is never dropped, so nothing else removes its region file.
struct RemoveRegion(String);

impl Drop for RemoveRegion {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(format!("/dev/shm/{}", self.0));
        let _ = std::fs::remove_file(std::env::temp_dir().join(format!("cv_runtime_{}", self.0)));
    }
}

fn used_mb(device_idx: u8) -> u32 {
    scheduler()
        .unwrap()
        .coordinator_device_usage()
        .expect("CV_RUNTIME_SHM must select the shared-memory coordinator")
        .iter()
        .find(|(idx, _, _)| *idx == device_idx)
        .map_or(0, |(_, used, _)| *used)
}

#[test]
fn a_buffer_releases_only_its_own_reservation() {
    let shm_name = format!("test_vram_release_{}", std::process::id());
    // SAFETY: the only test in this binary, before anything reads the variable.
    unsafe { std::env::set_var("CV_RUNTIME_SHM", &shm_name) };
    let _region = RemoveRegion(shm_name);

    let reg = cv_runtime::registry().unwrap();
    let cpu = reg.default_cpu().id();
    let cpu_idx = (cpu.0 & 0xff) as u8;
    let s = scheduler().unwrap();
    s.mock_init_device(cpu_idx, 1024).unwrap();

    // A failed upload (the CPU device has no GPU buffers) gives back the 3 MB
    // it reserved, not the 100 MB somebody else in this process holds.
    s.reserve_device(cpu_idx, 100).unwrap();
    let mut buffer: UnifiedBuffer<u8> = UnifiedBuffer::new(3 * MB).with_auto_reserve();
    assert!(buffer.sync_to_device(cpu).is_err());
    assert_eq!(used_mb(cpu_idx), 100);

    s.release_device(cpu_idx).unwrap();
    assert_eq!(used_mb(cpu_idx), 0);

    // A buffer that finds no room on another device stays where it is, and so
    // does its reservation.
    let small = noop_gpu::register().id;
    let large = noop_gpu::register().id;
    let (small_idx, large_idx) = (small.0 as u8, large.0 as u8);
    s.mock_init_device(small_idx, 2).unwrap();
    s.mock_init_device(large_idx, 1024).unwrap();
    let mut moving: UnifiedBuffer<u8> = UnifiedBuffer::new(3 * MB).with_auto_reserve();
    moving.sync_to_device(large).unwrap();
    assert_eq!(used_mb(large_idx), 3);
    assert!(moving.sync_to_device(small).is_err());
    assert_eq!(moving.device_id(), Some(large));
    assert_eq!((used_mb(small_idx), used_mb(large_idx)), (0, 3));
    // With room, the reservation moves along.
    let other = noop_gpu::register().id;
    s.mock_init_device(other.0 as u8, 1024).unwrap();
    moving.sync_to_device(other).unwrap();
    assert_eq!((used_mb(large_idx), used_mb(other.0 as u8)), (0, 3));
    drop(moving);
    assert_eq!(used_mb(other.0 as u8), 0);

    // Dropping one of two buffers on a GPU keeps the other one's reservation.
    let Some(gpu) = reg.default_gpu().map(|g| g.id()) else {
        eprintln!("no GPU: skipping the two-buffer half");
        return;
    };
    let gpu_idx = (gpu.0 & 0xff) as u8;
    let mut first: UnifiedBuffer<u8> = UnifiedBuffer::new(2 * MB).with_auto_reserve();
    let mut second: UnifiedBuffer<u8> = UnifiedBuffer::new(5 * MB).with_auto_reserve();
    first.sync_to_device(gpu).unwrap();
    second.sync_to_device(gpu).unwrap();
    assert_eq!(used_mb(gpu_idx), 7);

    // `used + needed` past u32::MAX is over budget, not a wrapped small sum.
    let (_, on_gpu) = s
        .best_gpu_with_wait(WorkloadHint::Default, u32::MAX, Some(Duration::ZERO))
        .unwrap();
    assert!(!on_gpu);

    drop(first);
    assert_eq!(used_mb(gpu_idx), 5);
    drop(second);
    assert_eq!(used_mb(gpu_idx), 0);
}
