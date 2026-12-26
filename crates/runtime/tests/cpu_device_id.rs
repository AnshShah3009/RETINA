//! The CPU keeps an id of its own, however many `CpuBackend`s a program makes.
//!
//! In a test binary with one test, as the ids were drawn from counters of the
//! process: the second `CpuBackend` got the id of the first GPU, whose
//! registration then replaced the CPU in the registry.

mod noop_gpu;

use cv_hal::BackendType;
use cv_hal::cpu::CpuBackend;
use cv_runtime::registry;

#[test]
fn a_gpu_does_not_take_the_place_of_the_cpu() {
    let _own = CpuBackend::new().unwrap();
    let registry = registry().unwrap();
    let gpu = noop_gpu::register();
    let cpu = registry.default_cpu();
    assert_eq!(cpu.backend(), BackendType::Cpu);
    assert_ne!(cpu.id(), gpu.id);
    let found = registry.get_device(gpu.id).unwrap();
    assert_ne!(found.backend(), BackendType::Cpu);
}
