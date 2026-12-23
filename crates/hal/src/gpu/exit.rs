//! Destroys the GPU devices that still exist when the process exits.
//!
//! NVIDIA's Vulkan driver compiles a pipeline a second time, better, once it has
//! been launched some hundred times, on a thread of its own. Its exit handler
//! frees what that thread works with and does not wait for it, so a process that
//! ends at that moment dies with a segmentation fault after its work is done.
//! Destroying the device does wait. Rust drops no statics, though, and the
//! device of [`GpuContext::global`](super::GpuContext::global) is in one, so
//! this has to be done while the process exits, before the driver cleans up.
//!
//! Exit handlers run in the reverse order of their registration. The driver has
//! registered most of its own by the time there is a device, but not all: its
//! compiler sets up some tables when it is first used. If every kernel came from
//! the shader cache, that is in the background, long after the device was made,
//! and a handler of ours would run too late. What `exit` runs before any handler
//! are the destructors of thread-local variables of the thread that calls it, so
//! the main thread gets one when this library is loaded. A handler is registered
//! too, for a program that calls `exit` on another thread.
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

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod before_all_handlers {
    use std::ffi::{c_int, c_void};
    use std::ptr::null_mut;

    /// `__cxa_thread_atexit_impl(destructor, object, library)` has `destructor`
    /// run when the calling thread ends or calls `exit`.
    type AtThreadExit =
        unsafe extern "C" fn(extern "C" fn(*mut c_void), *mut c_void, *mut c_void) -> c_int;

    unsafe extern "C" {
        static __dso_handle: u8;
    }

    /// Run by the loader on the thread that loads the program or library.
    #[used]
    #[unsafe(link_section = ".init_array")]
    static REGISTER: extern "C" fn() = register;

    extern "C" fn register() {
        if !is_main_thread() {
            return;
        }
        // SAFETY: the function has this type in every glibc from 2.18, and older
        // ones do not have it. It takes any object pointer, and keeps the library
        // that the handle stands for loaded until then. If it fails, the exit
        // handler is left.
        unsafe {
            let function = libc::dlsym(libc::RTLD_DEFAULT, c"__cxa_thread_atexit_impl".as_ptr());
            if function.is_null() {
                return;
            }
            let at_thread_exit: AtThreadExit = std::mem::transmute(function);
            let library = (&raw const __dso_handle).cast_mut().cast();
            at_thread_exit(destroy, null_mut(), library);
        }
    }

    extern "C" fn destroy(_: *mut c_void) {
        super::destroy_all();
    }

    /// A child forked from another thread has that one as its main thread, but
    /// none of the devices.
    fn is_main_thread() -> bool {
        // SAFETY: neither call has any preconditions.
        unsafe { libc::gettid() == libc::getpid() }
    }
}

/// Does nothing the second time.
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
