//! Destroys the GPU devices that still exist when the process exits.
//!
//! NVIDIA's Vulkan driver compiles a pipeline a second time, better, once it has
//! been launched some hundred times, on a thread of its own. Its exit handler
//! frees what that thread works with and does not wait for it, so a process that
//! ends at that moment dies with a segmentation fault after its work is done.
//! Destroying the device does wait. Rust drops no statics, though, and the
//! device of [`GpuContext::global`](super::GpuContext::global) is in one, so
//! this has to be done in an exit handler. Handlers run in the reverse order of
//! their registration, and the driver has registered its own by the time there
//! is a device: this one runs first.
//!
//! This does not help a program that ends while a thread of its own still uses
//! the GPU. The driver frees everything under that thread too, and the program
//! has to join it first.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, Once, PoisonError, Weak};
use std::time::{Duration, Instant};

const NVIDIA: u32 = 0x10de;

/// How long launches in flight may take to end.
const PATIENCE: Duration = Duration::from_secs(2);

/// How long the exit may take altogether. The driver finishes the pipeline that
/// it is at, which takes a tenth of a second for most.
const LONGEST: Duration = Duration::from_secs(10);

static DEVICES: Mutex<Vec<Weak<wgpu::Device>>> = Mutex::new(Vec::new());

/// The process that the devices are in. A forked child has none of the threads
/// that would be waited for.
static PROCESS: AtomicU32 = AtomicU32::new(0);

/// Has `device` destroyed at exit if anything still holds it then.
pub(crate) fn destroy_at_exit(device: &Arc<wgpu::Device>) {
    let info = device.adapter_info();
    if info.backend != wgpu::Backend::Vulkan || info.vendor != NVIDIA {
        return;
    }
    let mut devices = DEVICES.lock().unwrap_or_else(PoisonError::into_inner);
    devices.retain(|device| device.strong_count() > 0);
    devices.push(Arc::downgrade(device));
    static REGISTERED: Once = Once::new();
    REGISTERED.call_once(|| {
        PROCESS.store(std::process::id(), Ordering::Relaxed);
        // SAFETY: the handler is a function that lives as long as the program
        // and does not unwind.
        if unsafe { libc::atexit(destroy_all) } != 0 {
            tracing::warn!("cannot register an exit handler for the GPU");
        }
    });
}

/// The same for a device whose other owners cannot be seen.
#[cfg(feature = "cubecl")]
pub(crate) fn destroy_shared_at_exit(device: wgpu::Device) {
    let device = Arc::new(device);
    destroy_at_exit(&device);
    // It never goes away before the end.
    std::mem::forget(device);
}

extern "C" fn destroy_all() {
    if PROCESS.load(Ordering::Relaxed) != std::process::id() {
        return;
    }
    // wgpu needs thread-local storage, and that of the exiting thread is gone.
    // A panic in the other thread ends there; there is nobody left to tell.
    let work = || {
        let mut devices = DEVICES.lock().unwrap_or_else(PoisonError::into_inner);
        for device in devices.drain(..).filter_map(|device| device.upgrade()) {
            destroy(&device);
            // The last owner would destroy it again.
            std::mem::forget(device);
        }
    };
    let Ok(thread) = std::thread::Builder::new().spawn(work) else {
        return;
    };
    let start = Instant::now();
    while !thread.is_finished() && start.elapsed() < LONGEST {
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn destroy(device: &wgpu::Device) {
    // Threads that are still running get errors from wgpu from here on, and
    // launch nothing more.
    device.destroy();
    let wait = wgpu::PollType::Wait {
        submission_index: None,
        timeout: Some(PATIENCE),
    };
    if device.poll(wait).is_err() {
        return;
    }
    // SAFETY: the GPU is done with the device, wgpu refuses to use it, and
    // `destroy_all` keeps wgpu from destroying it again. Objects that were made
    // from it are never freed, as the process ends.
    unsafe {
        if let Some(device) = device.as_hal::<wgpu::hal::api::Vulkan>() {
            device.raw_device().destroy_device(None);
        }
    }
}
