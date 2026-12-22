//! Launches CubeCL kernels in pieces short enough for the rest of the system.
//!
//! The counterpart of [`GpuContext::run_kernel`](crate::gpu::GpuContext::run_kernel)
//! with the same budget and the same planner; see `gpu/pacing.rs` for the
//! reasons. [`run`] splits a launch into boxes of cubes and tells each box where
//! it lies through a [`Grid`], from which the kernel takes its positions instead
//! of from CubeCL's own `ABSOLUTE_POS` and `CUBE_POS`.
//!
//! Every kernel has a `Grid` parameter and only this module can make its launch
//! argument, so a launch that bypasses the budget does not compile.
//!
//! Not covered: the copy that CubeCL makes of a tensor with padded rows
//! (`into_contiguous`), which takes about as long as reading the tensor once.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use cubecl::prelude::*;
use cubecl_environment::stream::StreamId;

use crate::gpu::pacing::{Slicer, UnitCost, default_budget};

/// Where a launch lies inside the dispatch it is a part of.
#[derive(CubeType, CubeLaunch, Clone, Copy)]
pub struct Grid {
    /// Position of the first cube.
    x: u32,
    y: u32,
    z: u32,
    /// Extent of the whole dispatch in cubes. Nothing depends on that of z.
    count_x: u32,
    count_y: u32,
}

#[cube]
impl Grid {
    /// `CUBE_POS_X` in the whole dispatch.
    pub fn cube_x(&self) -> u32 {
        self.x + CUBE_POS_X
    }

    /// `CUBE_POS_Y` in the whole dispatch.
    pub fn cube_y(&self) -> u32 {
        self.y + CUBE_POS_Y
    }

    /// `CUBE_POS_Z` in the whole dispatch.
    pub fn cube_z(&self) -> u32 {
        self.z + CUBE_POS_Z
    }

    /// `ABSOLUTE_POS_X` in the whole dispatch.
    pub fn unit_x(&self) -> u32 {
        self.cube_x() * CUBE_DIM_X + UNIT_POS_X
    }

    /// `ABSOLUTE_POS_Y` in the whole dispatch.
    pub fn unit_y(&self) -> u32 {
        self.cube_y() * CUBE_DIM_Y + UNIT_POS_Y
    }

    /// `CUBE_POS` in the whole dispatch.
    pub fn cube(&self) -> usize {
        (self.cube_z() as usize * self.count_y as usize + self.cube_y() as usize)
            * self.count_x as usize
            + self.cube_x() as usize
    }

    /// `ABSOLUTE_POS` in the whole dispatch, for cubes with one row of units.
    pub fn unit(&self) -> usize {
        self.cube() * CUBE_DIM as usize + UNIT_POS as usize
    }
}

/// What the time of a launch depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Kernel {
    name: &'static str,
    variant: u64,
}

impl Kernel {
    pub const fn new(name: &'static str) -> Self {
        Self { name, variant: 0 }
    }

    /// Tell apart what `#[comptime]` arguments compile to different shaders.
    pub const fn variant(self, variant: u64) -> Self {
        Self { variant, ..self }
    }
}

#[derive(Clone, Copy, Default)]
struct Known {
    /// Whether the kernel was launched before, and so is compiled.
    compiled: bool,
    cost: Option<UnitCost>,
}

#[derive(Default)]
struct DeviceState {
    /// Held while a slice runs, so that each is timed on its own.
    turn: Arc<Mutex<()>>,
    /// `None` until first asked for, then the budget, zero for none.
    budget_ns: Option<f64>,
    known: HashMap<Kernel, Known>,
    /// Work launched and not waited for, by stream: only its own stream can
    /// wait for it.
    queued: HashMap<StreamId, Queued>,
}

#[derive(Default)]
struct Queued {
    ns: f64,
    kernels: Vec<Kernel>,
}

/// A client is a handle, so the state hangs on the device behind it. The key is
/// the hash of the client's service id, whose type CubeCL does not export.
static DEVICES: LazyLock<Mutex<HashMap<u64, DeviceState>>> = LazyLock::new(Mutex::default);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn with_state<T>(client: &Client, f: impl FnOnce(&mut DeviceState) -> T) -> T {
    let mut hasher = DefaultHasher::new();
    client.service_id().hash(&mut hasher);
    f(lock(&DEVICES).entry(hasher.finish()).or_default())
}

fn budget_ns(client: &Client) -> f64 {
    with_state(client, |state| {
        *state.budget_ns.get_or_insert_with(|| {
            // CubeCL does not say whether a wgpu device is an integrated GPU.
            // CUDA devices are not.
            let discrete = client.name().contains("cuda");
            default_budget(wgpu::DeviceType::Other, !discrete)
                .map_or(0.0, |budget| budget.as_nanos() as f64)
        })
    })
}

/// How long one launch on the device of `client` may keep the GPU busy, or
/// `None` if kernels are launched whole.
pub fn slice_budget(client: &Client) -> Option<Duration> {
    match budget_ns(client) {
        0.0 => None,
        ns => Some(Duration::from_nanos(ns as u64)),
    }
}

/// Change [`slice_budget`] for the device of `client`. The `CV_GPU_SLICE_MS`
/// environment variable sets it at start-up. `None` is for a GPU that nothing
/// else uses.
pub fn set_slice_budget(client: &Client, budget: Option<Duration>) {
    let ns = budget.map_or(0.0, |b| (b.as_nanos() as f64).max(1.0));
    with_state(client, |state| state.budget_ns = Some(ns));
}

/// Wait for the work of this stream and return how long that took.
fn wait(client: &Client) -> Duration {
    let start = Instant::now();
    // The only failure is a lost device; the next read reports it.
    if let Err(e) = cubecl::future::block_on(client.sync()) {
        tracing::warn!("waiting for the GPU failed: {e:?}");
    }
    start.elapsed()
}

/// Wait for the kernels launched without waiting. Forgets their costs if they
/// took much longer than expected, so that the next launch measures them again.
fn drain(client: &Client, budget_ns: f64) {
    let queued = with_state(client, |state| state.queued.remove(&StreamId::current()));
    let Some(queued) = queued else { return };
    let took = wait(client).as_nanos() as f64;
    if took > budget_ns && took > 4.0 * queued.ns {
        with_state(client, |state| {
            for kernel in &queued.kernels {
                if let Some(known) = state.known.get_mut(kernel) {
                    known.cost = None;
                }
            }
        });
    }
}

/// Account for work about to be launched without waiting for it.
fn enqueue(client: &Client, budget_ns: f64, kernel: Option<Kernel>, ns: f64) {
    let queued = with_state(client, |state| {
        state.queued.get(&StreamId::current()).map_or(0.0, |q| q.ns)
    });
    if queued + ns > budget_ns {
        drain(client, budget_ns);
    }
    with_state(client, |state| {
        let queued = state.queued.entry(StreamId::current()).or_default();
        queued.ns += ns;
        if let Some(kernel) = kernel
            && !queued.kernels.contains(&kernel)
        {
            queued.kernels.push(kernel);
        }
    });
}

/// Launch a kernel over `count` cubes, and return the number of launches that
/// took.
///
/// `launch` has to launch it over the count it is given and pass the [`Grid`]
/// on. It runs once if the kernel is known to be short, and does not wait for
/// it then. Otherwise it runs for one box of cubes after the other.
///
/// `work` says how the time of one cube scales with the arguments, as for
/// [`GpuContext::run_kernel`](crate::gpu::GpuContext::run_kernel).
///
/// # Panics
///
/// If `count` is not [`CubeCount::Static`].
pub fn run(
    client: &Client,
    kernel: Kernel,
    work: usize,
    count: CubeCount,
    launch: impl Fn(CubeCount, GridLaunch),
) -> u32 {
    let CubeCount::Static(x, y, z) = count else {
        panic!("{}: the number of cubes has to be known", kernel.name);
    };
    let part = |base: [u32; 3], size: [u32; 3]| {
        let grid = GridLaunch::new(base[0], base[1], base[2], x, y);
        launch(CubeCount::Static(size[0], size[1], size[2]), grid);
    };
    let total = u64::from(x) * u64::from(y) * u64::from(z);
    if total == 0 {
        return 0;
    }
    let budget = budget_ns(client);
    // A capture records launches, it does not run them, and cannot wait.
    if budget == 0.0 || client.is_capturing() {
        part([0; 3], [x, y, z]);
        return 1;
    }

    let work = work.max(1) as f64;
    let known = with_state(client, |state| *state.known.entry(kernel).or_default());
    if let Some(ns) = known.cost.map(|c| c.of_dispatch(total, work))
        && ns <= budget
    {
        enqueue(client, budget, Some(kernel), ns);
        part([0; 3], [x, y, z]);
        return 1;
    }

    let turn = with_state(client, |state| state.turn.clone());
    let mut slicer = Slicer::new((x, y, z), budget, known.cost.map(|c| c.group * work));
    let mut slices = 0;
    while let Some(slice) = slicer.next() {
        // Taken for each slice, so that other threads get theirs.
        let _turn = lock(&turn);
        drain(client, budget);
        let start = Instant::now();
        part(slice.base, slice.size);
        wait(client);
        if slices == 0 && !known.compiled {
            // Most of that was compiling the kernel.
            slicer.skip(slice);
        } else {
            slicer.record(slice, start.elapsed().as_nanos() as f64);
        }
        slices += 1;
    }
    with_state(client, |state| {
        let entry = state.known.entry(kernel).or_default();
        entry.compiled = true;
        if let Some(mut cost) = slicer.cost(work) {
            // Without a cube that ran alone, the earlier time still stands.
            if cost.single == 0.0 {
                cost.single = known.cost.map_or(0.0, |c| c.single);
            }
            entry.cost = Some(cost);
        }
    });
    slices
}

/// Whether a captured graph that takes `ns` nanoseconds may be replayed, which
/// happens in one piece. Accounts for it if so.
pub(super) fn admit_replay(client: &Client, ns: f64) -> bool {
    let budget = budget_ns(client);
    if budget != 0.0 {
        if ns > budget {
            return false;
        }
        enqueue(client, budget, None, ns);
    }
    true
}

/// How long `f` keeps the GPU busy, at most.
pub(super) fn measure(client: &Client, f: impl Fn()) -> f64 {
    // The first run compiles the kernels.
    f();
    wait(client);
    let start = Instant::now();
    f();
    wait(client);
    start.elapsed().as_nanos() as f64
}
