//! `cv_native.runtime`: which device runs the work, and the shared-memory
//! coordinator that lets several processes share one GPU.

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use cv_hal::BackendType;
use cv_hal::compute::ComputeDevice;
use cv_runtime::device_registry::{BackendContext, registry};
use cv_runtime::observe::events::RuntimeEvent;
use cv_runtime::orchestrator::{
    AdaptiveLevel, ExecutionMode, GroupPolicy, ResourceGroup, RuntimeRunner, WorkloadHint,
    best_runner, default_runner, get_execution_mode as current_execution_mode, scheduler,
    set_execution_mode as set_mode,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::errors::{Error, Result};
use crate::fork::forked;
use crate::helpers::{choice, run};

// ── Device choice, used by every binding that can run on a GPU ───────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Device {
    Auto = 0,
    Cpu = 1,
    Gpu = 2,
}

const DEVICES: &[(&str, Device)] = &[
    ("auto", Device::Auto),
    ("cpu", Device::Cpu),
    ("gpu", Device::Gpu),
];

/// The process-wide choice made by `set_device`.
static DEVICE: AtomicU8 = AtomicU8::new(Device::Auto as u8);

thread_local! {
    /// The choice of the innermost `use_device` block on this thread.
    static OVERRIDE: Cell<Option<Device>> = const { Cell::new(None) };
}

/// The choice of a `use_device` block, to take it along to another thread.
#[derive(Clone, Copy)]
pub struct DeviceChoice(Option<Device>);

impl DeviceChoice {
    /// The choice on this thread.
    pub fn here() -> Self {
        Self(OVERRIDE.get())
    }

    /// Run `f` as if this thread were inside the block.
    pub fn apply<T>(self, f: impl FnOnce() -> T) -> T {
        struct Restore(Option<Device>);
        impl Drop for Restore {
            fn drop(&mut self) {
                OVERRIDE.set(self.0);
            }
        }
        // Also after a panic: this thread may be in the middle of another call.
        let _restore = Restore(OVERRIDE.replace(self.0));
        f()
    }
}

fn device() -> Device {
    OVERRIDE.get().unwrap_or_else(|| {
        let index = usize::from(DEVICE.load(Ordering::Relaxed));
        DEVICES[index].1
    })
}

fn device_name(device: Device) -> &'static str {
    DEVICES[device as usize].0
}

/// Whether the caller ruled the GPU out, for Rust functions that take no device.
pub fn cpu_only() -> bool {
    device() == Device::Cpu
}

/// The runner for the chosen device, for `*_ctx` functions that take one.
///
/// Call it inside [`run`]: the first call in a process looks for GPUs, which can
/// take a while.
pub fn runner() -> Result<RuntimeRunner> {
    Ok(match device() {
        Device::Auto if !forked() => best_runner()?.0,
        Device::Auto | Device::Cpu => default_runner()?,
        Device::Gpu => RuntimeRunner::Group(gpu_group()?),
    })
}

/// The runner for operations whose GPU kernel supports only one variant:
/// the chosen device when `gpu_supported`, the CPU otherwise.
pub fn runner_if(gpu_supported: bool) -> Result<RuntimeRunner> {
    if gpu_supported {
        runner()
    } else {
        Ok(default_runner()?)
    }
}

/// Like [`runner`], for functions that take a [`ResourceGroup`].
pub fn group() -> Result<Arc<ResourceGroup>> {
    Ok(match device() {
        Device::Auto if !forked() => scheduler()?.best_gpu_or_cpu()?,
        Device::Auto | Device::Cpu => cpu_group()?,
        Device::Gpu => gpu_group()?,
    })
}

fn cpu_group() -> Result<Arc<ResourceGroup>> {
    Ok(scheduler()?.get_default_group()?)
}

/// Like [`runner`], for functions that take a [`ComputeDevice`].
pub fn compute_device() -> Result<ComputeDevice<'static>> {
    Ok(runner()?.device()?)
}

/// A group on the default GPU.
///
/// It is not registered with the scheduler: a registered GPU group would change
/// what `"auto"` picks for the rest of the process.
fn gpu_group() -> Result<Arc<ResourceGroup>> {
    static GROUP: OnceLock<Arc<ResourceGroup>> = OnceLock::new();
    if forked() {
        // The parent may have opened it, and its driver has no threads here.
        return Err(Error::Runtime(
            "a process made with fork() cannot use the GPU after its parent has used \
             cv_native; use the 'spawn' start method of multiprocessing"
                .into(),
        ));
    }
    if let Some(group) = GROUP.get() {
        return Ok(group.clone());
    }
    let gpu = registry()?.default_gpu().ok_or_else(|| {
        Error::Runtime("no GPU available; use set_device('auto') or set_device('cpu')".into())
    })?;
    let group = ResourceGroup::new("cv_native.gpu", gpu.id(), 1, None, GroupPolicy::default())?;
    Ok(GROUP.get_or_init(|| Arc::new(group)).clone())
}

/// Choose the device for every following call in this process.
///
/// Args:
///     device: "auto" lets RETINA's scheduler decide (the default), "cpu" never uses a
///         GPU, "gpu" uses the GPU for every function that has a GPU version and the CPU
///         for the rest.
///
/// Raises:
///     RuntimeError: "gpu" was asked for and there is no usable GPU.
///
/// Example:
///     >>> from cv_native import runtime
///     >>> runtime.set_device("cpu")
///     >>> runtime.get_device()
///     'cpu'
///     >>> runtime.set_device("auto")
#[pyfunction]
fn set_device(py: Python<'_>, device: &str) -> PyResult<()> {
    let device = checked_device(py, device)?;
    DEVICE.store(device as u8, Ordering::Relaxed);
    Ok(())
}

/// Parse a device name and, for "gpu", make sure there is one.
fn checked_device(py: Python<'_>, name: &str) -> PyResult<Device> {
    let device = choice("device", name, DEVICES)?;
    if device == Device::Gpu {
        run(py, "set_device", || gpu_group().map(drop))?;
    }
    Ok(device)
}

/// Return the device in effect on this thread: "auto", "cpu" or "gpu".
///
/// Example:
///     >>> from cv_native import runtime
///     >>> runtime.get_device()
///     'auto'
#[pyfunction]
fn get_device() -> &'static str {
    device_name(device())
}

/// Choose the device for one `with` block, on the current thread only.
///
/// Args:
///     device: "auto", "cpu" or "gpu", as for `set_device`.
///
/// Example:
///     >>> from cv_native import runtime
///     >>> with runtime.use_device("cpu"):
///     ...     runtime.get_device()
///     'cpu'
///     >>> runtime.get_device()
///     'auto'
#[pyclass(module = "cv_native.runtime", name = "use_device")]
pub struct UseDevice {
    device: Device,
    previous: Vec<Option<Device>>,
}

#[pymethods]
impl UseDevice {
    #[new]
    fn new(py: Python<'_>, device: &str) -> PyResult<Self> {
        Ok(Self {
            device: checked_device(py, device)?,
            previous: Vec::new(),
        })
    }

    fn __enter__(&mut self) {
        self.previous.push(OVERRIDE.replace(Some(self.device)));
    }

    #[pyo3(signature = (*exc_info))]
    fn __exit__(&mut self, exc_info: &Bound<'_, PyTuple>) {
        let _ = exc_info;
        if let Some(previous) = self.previous.pop() {
            OVERRIDE.set(previous);
        }
    }
}

/// A compute device RETINA can use, as listed by `devices()`.
///
/// Attributes:
///     id: number of the device in RETINA's registry.
///     backend: "cpu", "webgpu", "vulkan", "metal", "mlx", ...
///     name: name of the adapter, or "cpu".
///     memory_mb: estimated memory in megabytes, 0 when unknown.
#[pyclass(module = "cv_native.runtime", name = "Device", frozen, get_all)]
pub struct PyDevice {
    id: u64,
    backend: String,
    name: String,
    memory_mb: u32,
}

#[pymethods]
impl PyDevice {
    fn __repr__(&self) -> String {
        format!(
            "Device(id={}, backend='{}', name='{}', memory_mb={})",
            self.id, self.backend, self.name, self.memory_mb
        )
    }
}

/// List the compute devices, the CPU first.
///
/// The first call looks for GPUs and starts the default one if there is one.
///
/// Returns:
///     A list of Device.
///
/// Example:
///     >>> from cv_native import runtime
///     >>> runtime.devices()[0].backend
///     'cpu'
#[pyfunction]
fn devices(py: Python<'_>) -> PyResult<Vec<PyDevice>> {
    run(py, "devices", || {
        let mut devices: Vec<PyDevice> = registry()?
            .all_devices()
            .iter()
            .map(|d| PyDevice {
                id: d.id().0.into(),
                backend: format!("{:?}", d.backend()).to_lowercase(),
                name: match d.context() {
                    BackendContext::Gpu(gpu) => gpu.device.adapter_info().name,
                    _ => format!("{:?}", d.backend()).to_lowercase(),
                },
                memory_mb: d.estimated_memory_mb(),
            })
            .collect();
        devices.sort_by_key(|d| (d.backend != "cpu", d.id));
        Ok(devices)
    })
}

/// Return whether `set_device("gpu")` would work.
///
/// It does not in a process made with `fork()` whose parent has used this package. Start
/// such a process with the 'spawn' method of `multiprocessing` instead.
///
/// The first call looks for GPUs and starts the default one if there is one.
///
/// Example:
///     >>> from cv_native import runtime
///     >>> runtime.gpu_available() in (True, False)
///     True
#[pyfunction]
fn gpu_available(py: Python<'_>) -> PyResult<bool> {
    run(py, "gpu_available", || {
        Ok(!forked()
            && registry()?
                .default_gpu()
                .is_some_and(|gpu| gpu.backend() != BackendType::Cpu))
    })
}

/// Return the number of CPU worker threads.
///
/// Set the environment variable RAYON_NUM_THREADS before the first call to change it.
///
/// Example:
///     >>> from cv_native import runtime
///     >>> runtime.num_threads() >= 1
///     True
#[pyfunction]
fn num_threads(py: Python<'_>) -> PyResult<usize> {
    // Counting starts the threads, so this is a use like any other: a child made
    // with `fork()` has to know that they are not its own.
    run(py, "num_threads", || Ok(rayon::current_num_threads()))
}

// ── Scheduling hints ─────────────────────────────────────────────────────────

/// What a long-lived worker (a DNN session) should be scheduled for.
#[pyclass(
    module = "cv_native.runtime",
    name = "WorkloadHint",
    eq,
    eq_int,
    from_py_object
)]
#[derive(Clone, Copy, PartialEq)]
pub enum PyWorkloadHint {
    Latency,
    Throughput,
    PowerSave,
    Default,
}

impl From<PyWorkloadHint> for WorkloadHint {
    fn from(hint: PyWorkloadHint) -> Self {
        match hint {
            PyWorkloadHint::Latency => WorkloadHint::Latency,
            PyWorkloadHint::Throughput => WorkloadHint::Throughput,
            PyWorkloadHint::PowerSave => WorkloadHint::PowerSave,
            PyWorkloadHint::Default => WorkloadHint::Default,
        }
    }
}

const EXECUTION_MODES: &[(&str, ExecutionMode)] = &[
    ("strict", ExecutionMode::Strict),
    ("normal", ExecutionMode::Normal),
    (
        "adaptive_basic",
        ExecutionMode::Adaptive(AdaptiveLevel::Basic),
    ),
    (
        "adaptive_aggressive",
        ExecutionMode::Adaptive(AdaptiveLevel::Aggressive),
    ),
];

/// Set how the scheduler reacts when a device fails or is full.
///
/// Args:
///     mode: "strict" (raise), "normal", "adaptive_basic" or "adaptive_aggressive"
///         (fall back to another device).
///
/// Example:
///     >>> from cv_native import runtime
///     >>> runtime.set_execution_mode("normal")
///     >>> runtime.get_execution_mode()
///     'normal'
#[pyfunction]
fn set_execution_mode(mode: &str) -> PyResult<()> {
    set_mode(choice("mode", mode, EXECUTION_MODES)?);
    Ok(())
}

/// Return the execution mode set by `set_execution_mode`.
///
/// Example:
///     >>> from cv_native import runtime
///     >>> runtime.get_execution_mode()
///     'normal'
#[pyfunction]
fn get_execution_mode() -> &'static str {
    let mode = current_execution_mode();
    EXECUTION_MODES
        .iter()
        .find(|(_, m)| *m == mode)
        .map_or("normal", |(name, _)| name)
}

/// Return the most recent decisions about where work ran, oldest first.
///
/// Use it to find work that fell back to the CPU.
///
/// Args:
///     count: the most entries to return.
///
/// Returns:
///     A list of dicts with the keys "operation", "intended", "actual", "reason"
///     (strings), "wait_ms" (int) and "fallback" (bool).
///
/// Example:
///     >>> from cv_native import runtime
///     >>> isinstance(runtime.dispatch_log(count=5), list)
///     True
#[pyfunction]
#[pyo3(signature = (count=50))]
fn dispatch_log(py: Python<'_>, count: usize) -> PyResult<Vec<Bound<'_, PyDict>>> {
    let events = cv_runtime::observability().get_recent_events(usize::MAX);
    let dispatches: Vec<&RuntimeEvent> = events
        .iter()
        .filter(|e| matches!(e, RuntimeEvent::Dispatch { .. }))
        .collect();
    let skip = dispatches.len().saturating_sub(count);
    let mut log = Vec::new();
    for event in &dispatches[skip..] {
        if let RuntimeEvent::Dispatch {
            operation,
            intended_backend,
            actual_backend,
            reason,
            wait_ms,
            ..
        } = event
        {
            let entry = PyDict::new(py);
            entry.set_item("operation", operation)?;
            entry.set_item("intended", format!("{intended_backend:?}").to_lowercase())?;
            entry.set_item("actual", format!("{actual_backend:?}").to_lowercase())?;
            entry.set_item("reason", format!("{reason:?}"))?;
            entry.set_item("wait_ms", wait_ms)?;
            entry.set_item("fallback", event.is_fallback())?;
            log.push(entry);
        }
    }
    Ok(log)
}

// ── GPU memory shared between processes ──────────────────────────────────────

/// Memory use of one device, summed over every process that shares the coordinator.
///
/// Attributes:
///     device: index of the device in the coordinator.
///     used_mb: reserved megabytes.
///     total_mb: megabytes that can be reserved.
#[pyclass(module = "cv_native.runtime", frozen, get_all)]
pub struct DeviceMemory {
    device: u8,
    used_mb: u32,
    total_mb: u32,
}

#[pymethods]
impl DeviceMemory {
    /// Megabytes that are still free.
    #[getter]
    fn free_mb(&self) -> u32 {
        self.total_mb.saturating_sub(self.used_mb)
    }

    fn __repr__(&self) -> String {
        format!(
            "DeviceMemory(device={}, used_mb={}, total_mb={})",
            self.device, self.used_mb, self.total_mb
        )
    }
}

/// Return the memory use of every device in the coordinator.
///
/// Processes that set the same CV_RUNTIME_SHM name share a coordinator. Without one
/// the list is empty.
///
/// Returns:
///     A list of DeviceMemory.
///
/// Example:
///     >>> from cv_native import runtime
///     >>> all(m.used_mb <= m.total_mb for m in runtime.device_memory())
///     True
#[pyfunction]
fn device_memory(py: Python<'_>) -> PyResult<Vec<DeviceMemory>> {
    run(py, "device_memory", || {
        Ok(scheduler()?
            .coordinator_device_usage()
            .unwrap_or_default()
            .into_iter()
            .map(|(device, used_mb, total_mb)| DeviceMemory {
                device,
                used_mb,
                total_mb,
            })
            .collect())
    })
}

/// Reserve device memory for this process.
///
/// Args:
///     device: index of the device in the coordinator.
///     memory_mb: megabytes to reserve.
///
/// Raises:
///     RuntimeError: there is no coordinator, or not enough memory is free.
///
/// Example:
///     >>> from cv_native import runtime
///     >>> runtime.reserve_device(0, 100)  # doctest: +SKIP
#[pyfunction]
fn reserve_device(py: Python<'_>, device: u8, memory_mb: u32) -> PyResult<()> {
    run(py, "reserve_device", || {
        Ok(scheduler()?.reserve_device(device, memory_mb)?)
    })
}

/// Give back everything this process reserved on a device.
///
/// Args:
///     device: index of the device in the coordinator.
///
/// Raises:
///     RuntimeError: there is no coordinator.
///
/// Example:
///     >>> from cv_native import runtime
///     >>> runtime.release_device(0)  # doctest: +SKIP
#[pyfunction]
fn release_device(py: Python<'_>, device: u8) -> PyResult<()> {
    run(py, "release_device", || {
        Ok(scheduler()?.release_device(device)?)
    })
}

/// Return the device with the most room, preferring the one this affinity group uses.
///
/// Args:
///     needed_mb: megabytes that must be free.
///
/// Returns:
///     The index of the device, or None when no device fits or there is no coordinator.
///
/// Example:
///     >>> from cv_native import runtime
///     >>> runtime.best_device(100)  # doctest: +SKIP
///     0
#[pyfunction]
fn best_device(py: Python<'_>, needed_mb: u32) -> PyResult<Option<u8>> {
    run(py, "best_device", || {
        Ok(scheduler()?.best_device_for_group(needed_mb))
    })
}

/// Join a group of processes that want to share a device.
///
/// A process is in one group at a time.
///
/// Args:
///     group_id: a positive number that the processes agree on.
///
/// Raises:
///     RuntimeError: there is no coordinator.
///
/// Example:
///     >>> from cv_native import runtime
///     >>> runtime.join_affinity_group(7)  # doctest: +SKIP
#[pyfunction]
fn join_affinity_group(py: Python<'_>, group_id: u32) -> PyResult<()> {
    crate::helpers::require("group_id", group_id, group_id > 0, "a positive number")?;
    run(py, "join_affinity_group", || {
        Ok(scheduler()?.join_affinity_group(group_id)?)
    })
}

/// Leave the group joined with `join_affinity_group`.
///
/// Raises:
///     RuntimeError: there is no coordinator.
///
/// Example:
///     >>> from cv_native import runtime
///     >>> runtime.leave_affinity_group()  # doctest: +SKIP
#[pyfunction]
fn leave_affinity_group(py: Python<'_>) -> PyResult<()> {
    run(py, "leave_affinity_group", || {
        // Group 0 means "no group" in the coordinator.
        Ok(scheduler()?.join_affinity_group(0)?)
    })
}

/// Wait until a device has memory free. Other Python threads keep running, and Ctrl-C
/// ends the wait.
///
/// Args:
///     device: index of the device in the coordinator.
///     needed_mb: megabytes that must be free.
///     timeout_ms: longest wait in milliseconds; None uses `get_gpu_wait_timeout()`.
///
/// Raises:
///     RuntimeError: the wait timed out, the device is smaller than `needed_mb`, or
///         there is no coordinator.
///
/// Example:
///     >>> from cv_native import runtime
///     >>> runtime.wait_for_gpu(0, 100, timeout_ms=5000)  # doctest: +SKIP
#[pyfunction]
#[pyo3(signature = (device, needed_mb, timeout_ms=None))]
fn wait_for_gpu(
    py: Python<'_>,
    device: u8,
    needed_mb: u32,
    timeout_ms: Option<u64>,
) -> PyResult<()> {
    /// Python learns of Ctrl-C between two slices of the wait.
    const SLICE: Duration = Duration::from_millis(100);
    let start = Instant::now();
    let limit = match timeout_ms {
        Some(timeout) => Duration::from_millis(timeout),
        None => run(py, "wait_for_gpu", || Ok(scheduler()?.gpu_wait_timeout()))?,
    };
    loop {
        let slice = limit.saturating_sub(start.elapsed()).min(SLICE);
        let begin = Instant::now();
        let outcome = run(py, "wait_for_gpu", || {
            Ok(scheduler()?.wait_for_gpu_with_timeout(device, needed_mb, Some(slice))?)
        });
        py.check_signals()?;
        // An error that comes before the slice is over is not about the time.
        let Err(cause) = outcome else { return Ok(()) };
        if begin.elapsed() < slice {
            return Err(cause);
        }
        if start.elapsed() >= limit {
            return Err(Error::Runtime(format!(
                "wait_for_gpu: device {device} did not have {needed_mb} MB free within {} s; \
                 the last attempt: {}",
                limit.as_secs_f64(),
                cause.value(py)
            ))
            .into());
        }
    }
}

/// Set how long this process waits for GPU memory before it falls back to the CPU.
///
/// Args:
///     timeout_ms: milliseconds; 0 does not wait. The default comes from
///         CV_GPU_WAIT_TIMEOUT_MS, or is 30 seconds.
///
/// Example:
///     >>> from cv_native import runtime
///     >>> runtime.set_gpu_wait_timeout(30_000)
///     >>> runtime.get_gpu_wait_timeout()
///     30000
#[pyfunction]
fn set_gpu_wait_timeout(py: Python<'_>, timeout_ms: u64) -> PyResult<()> {
    run(py, "set_gpu_wait_timeout", || {
        scheduler()?.set_gpu_wait_timeout(Duration::from_millis(timeout_ms));
        Ok(())
    })
}

/// Return how long this process waits for GPU memory, in milliseconds.
///
/// Example:
///     >>> from cv_native import runtime
///     >>> runtime.get_gpu_wait_timeout() >= 0
///     True
#[pyfunction]
fn get_gpu_wait_timeout(py: Python<'_>) -> PyResult<u64> {
    run(py, "get_gpu_wait_timeout", || {
        let millis = scheduler()?.gpu_wait_timeout().as_millis();
        Ok(u64::try_from(millis).unwrap_or(u64::MAX))
    })
}

/// Register a device with a memory limit in the coordinator, to test memory sharing
/// without a GPU.
///
/// Args:
///     device: index of the device in the coordinator.
///     total_mb: megabytes that can be reserved.
///
/// Raises:
///     OSError: there is no coordinator, or the index is out of range.
///
/// Example:
///     >>> from cv_native import runtime
///     >>> runtime.mock_init_device(0, 1000)  # doctest: +SKIP
#[pyfunction]
fn mock_init_device(py: Python<'_>, device: u8, total_mb: u32) -> PyResult<()> {
    run(py, "mock_init_device", || {
        Ok(scheduler()?.mock_init_device(device, total_mb)?)
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<UseDevice>()?;
    m.add_class::<PyDevice>()?;
    m.add_class::<PyWorkloadHint>()?;
    m.add_class::<DeviceMemory>()?;
    crate::functions!(
        m,
        set_device,
        get_device,
        devices,
        gpu_available,
        num_threads,
        set_execution_mode,
        get_execution_mode,
        dispatch_log,
        device_memory,
        reserve_device,
        release_device,
        best_device,
        join_affinity_group,
        leave_affinity_group,
        wait_for_gpu,
        set_gpu_wait_timeout,
        get_gpu_wait_timeout,
        mock_init_device,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{DEVICES, OVERRIDE, device, device_name};

    #[test]
    fn the_device_table_is_indexed_by_the_enum() {
        for (i, &(name, d)) in DEVICES.iter().enumerate() {
            assert_eq!(d as usize, i);
            assert_eq!(device_name(d), name);
        }
    }

    #[test]
    fn an_override_only_affects_its_own_thread() {
        OVERRIDE.set(Some(super::Device::Cpu));
        assert_eq!(device(), super::Device::Cpu);
        let other = std::thread::spawn(device).join().expect("thread");
        assert_eq!(other, super::Device::Auto);
        OVERRIDE.set(None);
    }
}
