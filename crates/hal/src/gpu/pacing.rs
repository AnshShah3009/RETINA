//! Keeps GPU work in pieces short enough for the rest of the system.
//!
//! A GPU does not interrupt a compute dispatch to draw a window. On an
//! integrated GPU the desktop compositor shares one hardware queue with this
//! library, so a dispatch that runs for a second freezes the screen for a
//! second, and one that runs for a few seconds makes the driver reset the GPU,
//! which can take the whole desktop session with it.
//!
//! [`GpuContext::run_kernel`](super::GpuContext::run_kernel) is therefore the
//! only place in the workspace that launches a compute kernel. It holds two
//! promises, both in terms of the *slice budget* (a few milliseconds):
//!
//! * No submission is expected to run longer than the budget. A dispatch that
//!   would is split into boxes of workgroups, submitted one at a time, each
//!   after the previous one has finished. The first box is small, and the
//!   measured time of each box sets the size of the next.
//! * No more than one budget of work is queued. Kernels known to be cheap are
//!   submitted whole and without waiting, until their expected times add up to
//!   the budget.
//!
//! Workgroups of one dispatch cannot depend on each other, so the split does
//! not change results. The shader has to see the true workgroup ids, which is
//! what [`super::slice_shader`] arranges.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Budget on a GPU that shares its memory with the CPU, and so very likely
/// draws the desktop: a quarter of a frame at 60 Hz.
const SHARED_GPU_BUDGET: Duration = Duration::from_millis(4);
/// Budget on every other GPU. A discrete card can drive a display too; at this
/// length the wait between slices costs about one percent.
const DISCRETE_GPU_BUDGET: Duration = Duration::from_millis(10);
/// How much larger a slice may be than the one before it. Bounds the damage
/// when the first workgroups are cheap and the later ones are not.
const MAX_GROWTH: u64 = 4;

/// A compute pipeline together with what [`GpuContext`](super::GpuContext)
/// has learned about its running time.
///
/// Dereferences to the [`wgpu::ComputePipeline`], for its bind group layouts.
/// Launch it with [`GpuContext::run_kernel`](super::GpuContext::run_kernel).
#[derive(Debug, Clone)]
pub struct ComputeKernel {
    pub(crate) pipeline: wgpu::ComputePipeline,
    /// Whether the shader was rewritten to take a workgroup offset.
    pub(crate) sliceable: bool,
    pub(crate) cost: KernelCost,
}

impl std::ops::Deref for ComputeKernel {
    type Target = wgpu::ComputePipeline;

    fn deref(&self) -> &wgpu::ComputePipeline {
        &self.pipeline
    }
}

/// Measured time of a kernel, in nanoseconds per unit of work.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct UnitCost {
    /// Per workgroup when many run at once.
    pub(crate) group: f64,
    /// Of a workgroup that runs alone: no dispatch is faster than that.
    pub(crate) single: f64,
}

impl UnitCost {
    pub(crate) fn of_dispatch(self, groups: u64, work: f64) -> f64 {
        work * self.single.max(self.group * groups as f64)
    }
}

/// The last [`UnitCost`] of a kernel, shared by all its clones.
#[derive(Debug, Clone, Default)]
pub(crate) struct KernelCost(Arc<Mutex<Option<UnitCost>>>);

impl KernelCost {
    pub(crate) fn get(&self) -> Option<UnitCost> {
        *lock(&self.0)
    }

    pub(crate) fn set(&self, cost: Option<UnitCost>) {
        *lock(&self.0) = cost;
    }

    pub(crate) fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// How a call to [`GpuContext::run_kernel`](super::GpuContext::run_kernel) was
/// carried out.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LaunchReport {
    /// Number of submissions the dispatch was split into.
    pub slices: u32,
    /// The longest of them, from submission to completion. Zero when the
    /// kernel was submitted without waiting for it.
    pub longest: Duration,
}

/// A box of workgroups inside a dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Slice {
    pub(crate) base: [u32; 3],
    pub(crate) size: [u32; 3],
}

impl Slice {
    pub(crate) fn groups(&self) -> u64 {
        self.size.iter().map(|&n| u64::from(n)).product()
    }
}

/// Splits one dispatch into boxes, sized by the measured time of the previous
/// ones. Pure arithmetic: the caller submits and measures.
#[derive(Debug)]
pub(crate) struct Slicer {
    extent: [u64; 3],
    done: u64,
    /// Most workgroups the next slice may have.
    limit: u64,
    /// Slices of this size were too long; the next stay below.
    ceiling: u64,
    budget_ns: f64,
    /// Time of a single workgroup, once one has run on its own. No slice can
    /// be shorter, which matters when this is longer than the budget.
    single_ns: Option<f64>,
    /// Workgroups and cost per workgroup of the largest slice so far.
    largest: Option<(u64, f64)>,
}

impl Slicer {
    /// `cost` is the expected time of one workgroup in nanoseconds, if known.
    pub(crate) fn new(groups: (u32, u32, u32), budget_ns: f64, cost: Option<f64>) -> Self {
        let limit = match cost {
            // A quarter of the budget: the estimate comes from other data.
            Some(ns) if ns > 0.0 => (budget_ns / (4.0 * ns)) as u64,
            _ => 1,
        };
        Self {
            extent: [groups.0.into(), groups.1.into(), groups.2.into()],
            done: 0,
            limit: limit.max(1),
            ceiling: u64::MAX,
            budget_ns,
            single_ns: None,
            largest: None,
        }
    }

    /// The next box, or `None` when the dispatch is complete.
    pub(crate) fn next(&self) -> Option<Slice> {
        let [x, y, z] = self.extent;
        if self.done >= x * y * z {
            return None;
        }
        let at = [self.done % x, self.done / x % y, self.done / (x * y)];
        let size = if at[0] == 0 && at[1] == 0 && self.limit >= x * y {
            [x, y, (self.limit / (x * y)).min(z - at[2])]
        } else if at[0] == 0 && self.limit >= x {
            [x, (self.limit / x).min(y - at[1]), 1]
        } else {
            [self.limit.min(x - at[0]), 1, 1]
        };
        // Every component is at most the `u32` extent it was cut from.
        Some(Slice {
            base: at.map(|v| v as u32),
            size: size.map(|v| v as u32),
        })
    }

    /// Record that the box from [`Self::next`] ran, but that its time says
    /// nothing about the next ones.
    #[cfg(feature = "cubecl")]
    pub(crate) fn skip(&mut self, slice: Slice) {
        self.done += slice.groups();
    }

    /// Record that the box from [`Self::next`] took `elapsed_ns`.
    pub(crate) fn record(&mut self, slice: Slice, elapsed_ns: f64) {
        let groups = slice.groups();
        self.done += groups;
        let cost = elapsed_ns.max(1.0) / groups as f64;
        if self.largest.is_none_or(|(most, _)| groups >= most) {
            self.largest = Some((groups, cost));
        }
        if groups == 1 {
            if self.single_ns.is_none() {
                // Larger slices may have been called too long by a budget that
                // even this one does not meet.
                self.ceiling = u64::MAX;
            }
            self.single_ns = Some(self.single_ns.unwrap_or(f64::INFINITY).min(elapsed_ns));
        }
        let budget = self.budget_ns.max(1.5 * self.single_ns.unwrap_or(0.0));
        let affordable = (budget / cost) as u64;
        if elapsed_ns > budget {
            self.ceiling = groups.max(2);
            self.limit = affordable.min(self.limit).max(1);
        } else if groups * 2 > self.limit {
            // The condition skips boxes cut short by the edge of the dispatch,
            // which say little about how large the next one may be.
            if elapsed_ns * 4.0 < budget {
                self.ceiling = u64::MAX;
            }
            let growth = if elapsed_ns > self.budget_ns {
                2
            } else {
                MAX_GROWTH
            };
            let next = if self.single_ns.is_some_and(|ns| elapsed_ns < 1.25 * ns) {
                // No longer than a single workgroup, so they run side by side
                // and a few more are free.
                groups * growth
            } else {
                affordable.min(groups * growth)
            };
            self.limit = next.min(self.ceiling - 1).max(self.limit);
        }
    }

    /// What the slices tell about the kernel, for launches with `work` units
    /// per workgroup. The time per workgroup is that of the largest box, which
    /// is the least distorted by the fixed cost of a submission.
    pub(crate) fn cost(&self, work: f64) -> Option<UnitCost> {
        self.largest.map(|(_, group)| UnitCost {
            group: group / work,
            single: self.single_ns.unwrap_or(0.0) / work,
        })
    }
}

/// Expected time of the work submitted without waiting.
#[derive(Debug, Default)]
struct Queued {
    ns: AtomicU64,
    /// When the last of it was seen to finish.
    finished: Mutex<Option<Instant>>,
}

/// Per-device state behind [`GpuContext::run_kernel`](super::GpuContext::run_kernel).
#[derive(Debug)]
pub(crate) struct Pacer {
    /// Zero when pacing is off.
    budget_ns: AtomicU64,
    /// Held while a slice runs, so that threads take turns and each slice is
    /// timed on its own.
    turn: Mutex<()>,
    queued: Arc<Queued>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl Pacer {
    pub(crate) fn new(budget: Option<Duration>) -> Self {
        let pacer = Self {
            budget_ns: AtomicU64::new(0),
            turn: Mutex::new(()),
            queued: Arc::default(),
        };
        pacer.set_budget(budget);
        pacer
    }

    pub(crate) fn budget(&self) -> Option<Duration> {
        match self.budget_ns.load(Ordering::Relaxed) {
            0 => None,
            ns => Some(Duration::from_nanos(ns)),
        }
    }

    pub(crate) fn set_budget(&self, budget: Option<Duration>) {
        let ns = budget.map_or(0, |b| u64::try_from(b.as_nanos()).unwrap_or(u64::MAX));
        self.budget_ns.store(ns, Ordering::Relaxed);
    }

    pub(crate) fn turn(&self) -> MutexGuard<'_, ()> {
        lock(&self.turn)
    }

    /// Expected time, in nanoseconds, of the work submitted and not yet seen
    /// to finish.
    pub(crate) fn queued_ns(&self) -> f64 {
        self.queued.ns.load(Ordering::Acquire) as f64
    }

    /// Account for kernels submitted just now without waiting, expected to
    /// take `expected_ns` together. Their estimates are dropped if that turns
    /// out to be much too low, so that their next launch is measured again.
    pub(crate) fn track(&self, queue: &wgpu::Queue, costs: Vec<KernelCost>, expected_ns: f64) {
        let expected = expected_ns.ceil() as u64;
        let budget = self.budget_ns.load(Ordering::Relaxed) as f64;
        self.queued.ns.fetch_add(expected, Ordering::AcqRel);
        let queued = self.queued.clone();
        let submitted = Instant::now();
        queue.on_submitted_work_done(move || {
            queued.ns.fetch_sub(expected, Ordering::AcqRel);
            let now = Instant::now();
            let previous = lock(&queued.finished).replace(now);
            let started = previous.map_or(submitted, |p| p.max(submitted));
            let took = now.duration_since(started).as_nanos() as f64;
            if took > budget && took > 4.0 * expected_ns {
                costs.iter().for_each(|cost| cost.set(None));
            }
        });
    }
}

/// The slice budget for a device: `CV_GPU_SLICE_MS` if set (0 turns pacing
/// off), otherwise by the kind of GPU.
pub(crate) fn default_budget(kind: wgpu::DeviceType, shares_memory: bool) -> Option<Duration> {
    let automatic = match kind {
        // A software adapter runs on the CPU, which the system can preempt.
        wgpu::DeviceType::Cpu => None,
        _ if shares_memory => Some(SHARED_GPU_BUDGET),
        _ => Some(DISCRETE_GPU_BUDGET),
    };
    match std::env::var("CV_GPU_SLICE_MS") {
        Ok(text) => parse_budget(&text).unwrap_or_else(|| {
            tracing::warn!("CV_GPU_SLICE_MS={text:?} is not a number of milliseconds, ignored");
            automatic
        }),
        Err(_) => automatic,
    }
}

/// `Some(None)` means pacing off; `None` means `text` is not valid.
fn parse_budget(text: &str) -> Option<Option<Duration>> {
    let ms: f64 = text.trim().parse().ok()?;
    let budget = Duration::try_from_secs_f64(ms / 1000.0).ok()?;
    Some((!budget.is_zero()).then_some(budget))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: f64 = 1e6;

    /// Run a dispatch through the slicer on a simulated GPU where workgroup
    /// `i` takes `cost(i)` ns and every submission `overhead` ns. Returns the
    /// time of each slice and checks that every workgroup ran exactly once.
    fn simulate(
        groups: (u32, u32, u32),
        budget: f64,
        known: Option<f64>,
        overhead: f64,
        cost: impl Fn(u64) -> f64,
    ) -> Vec<f64> {
        simulate_parallel(groups, budget, known, overhead, 0.0, cost)
    }

    /// The same where no slice is faster than `latency`, the time that one
    /// workgroup takes however few run beside it.
    fn simulate_parallel(
        groups: (u32, u32, u32),
        budget: f64,
        known: Option<f64>,
        overhead: f64,
        latency: f64,
        cost: impl Fn(u64) -> f64,
    ) -> Vec<f64> {
        let (x, y, z) = (groups.0 as usize, groups.1 as usize, groups.2 as usize);
        let mut runs = vec![0u8; x * y * z];
        let mut slicer = Slicer::new(groups, budget, known);
        let mut times = Vec::new();
        while let Some(s) = slicer.next() {
            let mut t = overhead;
            let [bx, by, bz] = s.base.map(|v| v as usize);
            let [sx, sy, sz] = s.size.map(|v| v as usize);
            for k in bz..bz + sz {
                for j in by..by + sy {
                    for i in bx..bx + sx {
                        let id = i + x * (j + y * k);
                        runs[id] += 1;
                        t += cost(id as u64);
                    }
                }
            }
            let t = t.max(latency);
            slicer.record(s, t);
            times.push(t);
        }
        assert!(runs.iter().all(|&n| n == 1), "a workgroup ran 0 or 2 times");
        times
    }

    #[test]
    fn every_workgroup_runs_once_for_any_shape() {
        for groups in [(1, 1, 1), (7, 1, 1), (13, 5, 1), (4, 6, 9), (1, 1, 40)] {
            for cost in [10.0, 1e5, 1e7] {
                simulate(groups, 4.0 * MS, None, 5e4, |_| cost);
            }
        }
    }

    #[test]
    fn a_uniform_kernel_stays_within_the_budget() {
        // 2.6 s of work in total.
        let times = simulate((65535, 4, 1), 4.0 * MS, None, 5e4, |_| 1e4);
        assert!(times.iter().all(|&t| t <= 4.0 * MS + 5e4), "{times:?}");
        // And the slices are not needlessly small either.
        assert!(times.len() < 1500, "{} slices", times.len());
    }

    #[test]
    fn a_jump_in_cost_is_bounded_by_the_growth_limit() {
        // Cheap at first, then 1000 times as expensive.
        let times = simulate((40_000, 1, 1), 4.0 * MS, None, 5e4, |i| {
            if i < 10_000 { 1e2 } else { 1e5 }
        });
        let over = times.iter().filter(|&&t| t > 4.5 * MS).count();
        assert!(over <= 3, "{over} slices over budget");
    }

    #[test]
    fn a_known_cost_skips_the_small_slices() {
        let cold = simulate((100_000, 1, 1), 4.0 * MS, None, 5e4, |_| 1e3).len();
        let warm = simulate((100_000, 1, 1), 4.0 * MS, Some(1e3), 5e4, |_| 1e3).len();
        assert!(warm < cold, "{warm} {cold}");
    }

    #[test]
    fn a_wrong_estimate_costs_one_slice() {
        // The estimate is 100 times too low.
        let times = simulate((100_000, 1, 1), 4.0 * MS, Some(1e3), 5e4, |_| 1e5);
        assert!(times[1..].iter().all(|&t| t <= 4.5 * MS), "{times:?}");
    }

    #[test]
    fn slow_workgroups_run_side_by_side() {
        // One workgroup takes 10 ms, and so do 64 of them: smaller slices would
        // not be shorter, only more. Seen with a brute-force neighbour search.
        let times = simulate_parallel((235, 1, 1), 4.0 * MS, None, 5e4, 10.0 * MS, |_| 0.156 * MS);
        assert!(times.iter().sum::<f64>() < 140.0 * MS, "{times:?}");
        assert!(times.iter().all(|&t| t <= 20.0 * MS), "{times:?}");
        // Also with an estimate from an earlier run.
        let times = simulate_parallel(
            (2350, 1, 1),
            4.0 * MS,
            Some(0.156 * MS),
            5e4,
            10.0 * MS,
            |_| 0.156 * MS,
        );
        assert!(times.iter().sum::<f64>() < 700.0 * MS, "{times:?}");
    }

    #[test]
    fn slow_workgroups_that_do_not_overlap_run_alone() {
        let times = simulate((60, 1, 1), 4.0 * MS, None, 5e4, |_| 10.0 * MS);
        let longer = times.iter().filter(|&&t| t > 11.0 * MS).count();
        assert!(longer <= 1, "{times:?}");
    }

    #[test]
    fn a_short_row_does_not_shrink_the_slices() {
        // Rows of 33 leave a remainder of one workgroup after 32.
        let times = simulate((33, 1000, 1), 4.0 * MS, None, 5e4, |_| 1e4);
        assert!(times.len() < 200, "{} slices", times.len());
    }

    #[test]
    fn budget_text() {
        assert_eq!(parse_budget("0"), Some(None));
        assert_eq!(
            parse_budget(" 2.5 "),
            Some(Some(Duration::from_micros(2500)))
        );
        assert_eq!(parse_budget("-1"), None);
        assert_eq!(parse_budget("fast"), None);
    }

    #[test]
    fn a_gpu_that_shares_memory_gets_the_shorter_budget() {
        // Not `default_budget`: a developer may have the variable set.
        assert!(SHARED_GPU_BUDGET < DISCRETE_GPU_BUDGET);
        assert!(DISCRETE_GPU_BUDGET < Duration::from_millis(17));
    }
}
