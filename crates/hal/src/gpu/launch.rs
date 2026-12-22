//! Launching compute kernels. See [`super::pacing`] for the reasons.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use super::pacing::{ComputeKernel, KernelCost, LaunchReport, Slice, Slicer};
use super::{GpuContext, slice_shader};

fn whole(groups: (u32, u32, u32)) -> Slice {
    Slice {
        base: [0; 3],
        size: [groups.0, groups.1, groups.2],
    }
}

/// Record one slice of a dispatch over `groups`.
fn record(
    pass: &mut wgpu::ComputePass<'_>,
    kernel: &ComputeKernel,
    bind_groups: &[&wgpu::BindGroup],
    groups: (u32, u32, u32),
    slice: Slice,
) {
    pass.set_pipeline(&kernel.pipeline);
    for (i, bind_group) in bind_groups.iter().enumerate() {
        pass.set_bind_group(i as u32, *bind_group, &[]);
    }
    if kernel.sliceable {
        let data = slice_shader::immediates(slice.base, groups);
        pass.set_immediates(0, bytemuck::cast_slice(&data));
    }
    let [x, y, z] = slice.size;
    pass.dispatch_workgroups(x, y, z);
}

impl GpuContext {
    /// How long one submission may keep the GPU busy, or `None` if compute
    /// work is submitted whole.
    pub fn slice_budget(&self) -> Option<Duration> {
        self.pacer.budget()
    }

    /// Change [`Self::slice_budget`] for this device and all clones of this
    /// context. The `CV_GPU_SLICE_MS` environment variable sets it at start-up.
    ///
    /// `None` is for a GPU that nothing else uses: a long kernel then blocks
    /// everything on that GPU, the desktop included, and a driver may reset the
    /// GPU after a few seconds.
    pub fn set_slice_budget(&self, budget: Option<Duration>) {
        self.pacer.set_budget(budget);
    }

    /// Run `kernel` on a grid of `groups` workgroups, with `bind_groups[i]`
    /// bound at index `i`.
    ///
    /// This and [`KernelBatch`] are the only ways compute work is launched.
    /// Every submission is kept near [`Self::slice_budget`] by splitting long
    /// dispatches, so that the desktop and other programs get their turn on the
    /// GPU in between. A kernel known to be short is submitted without waiting
    /// for it. A long one, or one that was never timed before, has finished
    /// when this returns. Either way later submissions see its results.
    ///
    /// `work` says how the time of one workgroup scales with the arguments of
    /// this call, so that a time measured on one input predicts another: pass
    /// the length of the loop that the inputs control, such as the number of
    /// target points a search visits or the area of a filter window. Pass 1 if
    /// there is none.
    pub fn run_kernel(
        &self,
        kernel: &ComputeKernel,
        bind_groups: &[&wgpu::BindGroup],
        groups: (u32, u32, u32),
        work: u64,
    ) -> LaunchReport {
        let mut batch = self.kernel_batch();
        batch.run(kernel, bind_groups, groups, work)
    }

    /// Start a [`KernelBatch`].
    pub fn kernel_batch(&self) -> KernelBatch<'_> {
        KernelBatch {
            ctx: self,
            open: None,
            expected_ns: 0.0,
            costs: Vec::new(),
        }
    }

    /// Run a dispatch in measured slices, one at a time.
    fn run_sliced(
        &self,
        kernel: &ComputeKernel,
        bind_groups: &[&wgpu::BindGroup],
        groups: (u32, u32, u32),
        work: f64,
        budget_ns: f64,
    ) -> LaunchReport {
        let known = kernel.cost.get();
        let mut slicer = Slicer::new(groups, budget_ns, known.map(|c| c.group * work));
        let mut report = LaunchReport::default();
        while let Some(next) = slicer.next() {
            let slice = if kernel.sliceable {
                next
            } else {
                whole(groups)
            };
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            record(
                &mut encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default()),
                kernel,
                bind_groups,
                groups,
                slice,
            );
            let commands = encoder.finish();

            // Taken for each slice, so that other threads get theirs.
            let _turn = self.pacer.turn();
            if self.pacer.queued_ns() > 0.0 {
                self.wait_for(None);
            }
            let start = Instant::now();
            let index = self.submit_commands(commands);
            self.wait_for(Some(index));
            let took = start.elapsed();
            slicer.record(slice, took.as_nanos() as f64);
            report.slices += 1;
            report.longest = report.longest.max(took);
        }
        // Without a workgroup that ran alone, the earlier time still stands.
        let single = known.map_or(0.0, |c| c.single);
        kernel.cost.set(slicer.cost(work).map(|mut c| {
            c.single = if c.single > 0.0 { c.single } else { single };
            c
        }));
        report
    }

    fn submit_commands(&self, commands: wgpu::CommandBuffer) -> wgpu::SubmissionIndex {
        self.last_submission.fetch_add(1, Ordering::SeqCst);
        self.queue.submit(std::iter::once(commands))
    }

    /// Wait for `submission`, or for everything submitted so far.
    fn wait_for(&self, submission: Option<wgpu::SubmissionIndex>) {
        // The only failures are a lost device, on which nothing runs any more,
        // and a time-out, which is not set.
        if let Err(e) = self.device.poll(wgpu::PollType::Wait {
            submission_index: submission,
            timeout: None,
        }) {
            tracing::warn!("waiting for the GPU failed: {e}");
        }
    }
}

/// Runs a sequence of kernels like [`GpuContext::run_kernel`], but puts short
/// ones into a common submission, up to the slice budget. Worth it for
/// iterative methods with many short steps.
///
/// Kernels run in the order of the calls, and each sees the results of those
/// before it. The last of them are submitted when the batch is dropped, so drop
/// it before any other use of their results. A buffer written with
/// `Queue::write_buffer` during a batch changes for all kernels still in it;
/// give each step its own uniform buffer.
#[derive(Debug)]
pub struct KernelBatch<'a> {
    ctx: &'a GpuContext,
    /// The pass borrows nothing, but must end before its encoder is finished.
    open: Option<(wgpu::ComputePass<'static>, wgpu::CommandEncoder)>,
    expected_ns: f64,
    costs: Vec<KernelCost>,
}

impl KernelBatch<'_> {
    /// Add a kernel; the arguments are those of [`GpuContext::run_kernel`].
    pub fn run(
        &mut self,
        kernel: &ComputeKernel,
        bind_groups: &[&wgpu::BindGroup],
        groups: (u32, u32, u32),
        work: u64,
    ) -> LaunchReport {
        let total = u64::from(groups.0) * u64::from(groups.1) * u64::from(groups.2);
        if total == 0 {
            return LaunchReport::default();
        }
        let expected_ns = match self.ctx.pacer.budget() {
            None => 0.0,
            Some(budget) => {
                let budget_ns = budget.as_nanos() as f64;
                let work = work.max(1) as f64;
                match kernel.cost.get().map(|c| c.of_dispatch(total, work)) {
                    Some(ns) if ns <= budget_ns => {
                        if self.expected_ns + ns > budget_ns {
                            self.submit();
                        }
                        ns
                    }
                    _ => {
                        self.submit();
                        return self
                            .ctx
                            .run_sliced(kernel, bind_groups, groups, work, budget_ns);
                    }
                }
            }
        };

        let ctx = self.ctx;
        let (pass, _) = self.open.get_or_insert_with(|| {
            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            let pass = encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor::default())
                .forget_lifetime();
            (pass, encoder)
        });
        record(pass, kernel, bind_groups, groups, whole(groups));
        self.expected_ns += expected_ns;
        if !self.costs.iter().any(|c| c.is(&kernel.cost)) {
            self.costs.push(kernel.cost.clone());
        }
        LaunchReport {
            slices: 1,
            longest: Duration::ZERO,
        }
    }

    /// Submit what has been recorded. Waits first if that would queue more than
    /// one budget of work.
    fn submit(&mut self) {
        let Some((pass, encoder)) = self.open.take() else {
            return;
        };
        drop(pass);
        let commands = encoder.finish();
        let costs = std::mem::take(&mut self.costs);
        let expected_ns = std::mem::take(&mut self.expected_ns);
        let ctx = self.ctx;
        let Some(budget) = ctx.pacer.budget() else {
            ctx.submit_commands(commands);
            return;
        };
        let _turn = ctx.pacer.turn();
        if ctx.pacer.queued_ns() + expected_ns > budget.as_nanos() as f64 {
            ctx.wait_for(None);
        }
        ctx.submit_commands(commands);
        ctx.pacer.track(&ctx.queue, costs, expected_ns);
    }
}

impl Drop for KernelBatch<'_> {
    fn drop(&mut self) {
        self.submit();
    }
}
