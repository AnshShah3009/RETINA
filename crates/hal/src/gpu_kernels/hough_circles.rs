//! Gradient Hough transform for circles on the GPU, with the results of
//! `cv2.HoughCircles` and of the CPU backend, see [`crate::cpu::hough_gradient`].
//!
//! The GPU does what grows with the image, the votes and the radii. The host
//! follows the edges, as for [`super::canny`], works out their directions with
//! the arithmetic of the CPU, and sorts the circles.

use crate::context::HoughCirclesParams;
use crate::cpu::hough_gradient::{Candidate, Edges, Plan};
use crate::gpu::{ComputeKernel, GpuContext};
use crate::gpu_kernels::buffer_utils::read_buffer;
use crate::gpu_kernels::canny::canny_passes;
use crate::gpu_kernels::{MAX_WORKGROUPS_PER_DIM, bind_buffers, dispatch_1d, run_in_passes};
use crate::{GpuTensor, Result};
use cv_core::{Float, HoughCircle};
use wgpu::BufferUsages;
use wgpu::util::DeviceExt;

const SHADER: &str = include_str!("../../shaders/hough_circles.wgsl");

/// List entries that are read along with their number. More take another read.
const FIRST_READ: usize = 1 << 15;

/// Counts of edges by distance that are kept at once, 8 MiB.
const MAX_COUNTS: usize = 1 << 21;

/// Usage of the pooled buffers: all can be cleared and read.
const USAGE: BufferUsages = BufferUsages::STORAGE
    .union(BufferUsages::COPY_SRC)
    .union(BufferUsages::COPY_DST);

/// `Params` of the shader.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct CircleParams {
    width: u32,
    height: u32,
    count: u32,
    threshold: u32,
    min_radius: i32,
    min_square: f32,
    max_square: f32,
    scale: f32,
    num_bins: u32,
    base: u32,
    first: u32,
    end: u32,
    all_bits: u32,
}

/// `Centre` of the shader.
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Centre {
    place: [f32; 2],
    first: u32,
    end: u32,
}

/// [`hough_circles_gradient`] with the parameters of
/// [`crate::context::ComputeContext::hough_circles`]. Only `f32` images.
pub fn hough_circles<T: Float + bytemuck::Pod + bytemuck::Zeroable + 'static>(
    ctx: &GpuContext,
    input: &GpuTensor<T>,
    min_radius: T,
    max_radius: T,
    threshold: u32,
) -> Result<Vec<HoughCircle>> {
    // Only f32 WGSL shader available
    if cv_core::DataType::from_type::<T>().ok() != Some(cv_core::DataType::F32) {
        return Err(crate::Error::NotSupported(
            "Hough Circles GPU kernel only supports f32".into(),
        ));
    }
    let params =
        HoughCirclesParams::with_radii(min_radius.to_f32(), max_radius.to_f32(), threshold)?;
    crate::context::require_single_channel("hough_circles", &input.shape)?;
    find(ctx, input.storage.buffer(), input.shape.hw(), &params)
}

/// Circles in a single-channel image, exactly as
/// [`crate::cpu::hough_gradient::hough_circles`] finds them.
///
/// # Errors
///
/// More than one channel, a `dp` or `min_dist` that is not positive, or an
/// image too large for the buffers of the device.
pub fn hough_circles_gradient(
    ctx: &GpuContext,
    input: &GpuTensor<f32>,
    params: &HoughCirclesParams,
) -> Result<Vec<HoughCircle>> {
    crate::context::require_single_channel("hough_circles", &input.shape)?;
    find(ctx, input.storage.buffer(), input.shape.hw(), params)
}

fn find(
    ctx: &GpuContext,
    input: &wgpu::Buffer,
    (h, w): (usize, usize),
    params: &HoughCirclesParams,
) -> Result<Vec<HoughCircle>> {
    // Without pixels there is no plan, which keeps a zero-size input buffer out
    // of a binding.
    let Some(plan) = Plan::new(params, w, h)? else {
        return Ok(Vec::new());
    };
    let largest = List::size(w * h);
    if largest > ctx.device.limits().max_storage_buffer_binding_size {
        return Err(crate::Error::MemoryError(format!(
            "hough_circles: {w} x {h} pixels need a buffer of {largest} bytes"
        )));
    }

    let edges = Edges::new(candidates(ctx, input, (h, w), &plan)?, &plan);
    if edges.places.is_empty() {
        return Ok(Vec::new());
    }
    let centres = centres(ctx, &edges, &plan)?;
    if centres.is_empty() || plan.num_bins < 2 {
        return Ok(Vec::new());
    }
    Ok(plan.strongest(circles(ctx, &edges, &centres, &plan)?))
}

/// The pixels that Canny keeps before it follows the edges.
fn candidates(
    ctx: &GpuContext,
    input: &wgpu::Buffer,
    (h, w): (usize, usize),
    plan: &Plan,
) -> Result<Vec<Candidate>> {
    let canny = canny_passes(ctx, input, w, h, plan.canny, false, true);
    let list = List::new(ctx, w * h);
    let kernel = ctx.create_compute_pipeline(SHADER, "collect");
    let params = CircleParams {
        width: w as u32,
        height: h as u32,
        ..Default::default()
    };
    let params = uniform(ctx, &params);
    let buffers = [&canny.gradients, &canny.states, &list.0, &params];
    ctx.run_kernel(
        &kernel,
        &[&bind_buffers(ctx, &kernel, 0, &buffers)],
        dispatch_1d((w * h).div_ceil(4) as u32, 256),
        1,
    );
    canny.recycle(ctx);
    list.read(ctx)
}

/// The cells that can be centres.
fn centres(ctx: &GpuContext, edges: &Edges, plan: &Plan) -> Result<Vec<u32>> {
    let num_cells = plan.cols * plan.rows;
    let votes = zeros(ctx, (num_cells * 4) as u64);
    let rays = upload(ctx, &edges.rays);
    let params = CircleParams {
        width: plan.cols as u32,
        height: plan.rows as u32,
        count: edges.rays.len() as u32,
        threshold: plan.threshold,
        min_radius: plan.min_radius,
        ..Default::default()
    };
    let vote = ctx.create_compute_pipeline(SHADER, "vote");
    run_in_passes(
        ctx,
        &vote,
        dispatch_1d(params.count, 64),
        (plan.max_radius - plan.min_radius + 1) as u32,
        |radii| vec![bind_pass(ctx, &vote, &[&rays, &votes], params, radii)],
    );

    // No two maxima of a row are next to each other.
    let list = List::new(ctx, plan.cols.div_ceil(2) * plan.rows);
    let peaks = ctx.create_compute_pipeline(SHADER, "peaks");
    ctx.run_kernel(
        &peaks,
        &[&bind_pass(ctx, &peaks, &[&votes, &list.0], params, 0..0)],
        dispatch_1d(num_cells as u32, 256),
        1,
    );
    ctx.return_buffer(votes, USAGE);
    Ok(list.read(ctx)?.into_iter().map(|[cell, _]| cell).collect())
}

/// The best circle around each centre.
fn circles(
    ctx: &GpuContext,
    edges: &Edges,
    centres: &[u32],
    plan: &Plan,
) -> Result<Vec<HoughCircle>> {
    let num_bins = plan.num_bins;
    let radii: Vec<f32> = (0..num_bins).map(|bin| plan.radius(bin)).collect();
    let places = upload(ctx, &edges.places);
    let bin_starts = upload(ctx, &plan.bin_starts());
    let radius_of = upload(ctx, &radii);
    let at_once = (MAX_COUNTS / num_bins).clamp(1, MAX_WORKGROUPS_PER_DIM as usize);
    let counts = zeros(ctx, (at_once.min(centres.len()) * num_bins * 4) as u64);
    let results = zeros(ctx, (centres.len() * 8) as u64);
    let count = ctx.create_compute_pipeline(SHADER, "radii");
    let best = ctx.create_compute_pipeline(SHADER, "best");

    let square = |radius: i32| radius as f32 * radius as f32;
    let mut params = CircleParams {
        min_radius: plan.min_radius,
        min_square: square(plan.min_radius),
        max_square: square(plan.max_radius),
        scale: plan.bins_per_pixel(),
        num_bins: num_bins as u32,
        all_bits: u32::MAX,
        ..Default::default()
    };
    let middles: Vec<Centre> = centres
        .iter()
        .map(|&cell| {
            let place = plan.middle(cell);
            let near = edges.near(place[1], plan);
            Centre {
                place,
                first: near.start as u32,
                end: near.end as u32,
            }
        })
        .collect();
    for chunk in middles.chunks(at_once) {
        params.count = chunk.len() as u32;
        let around = upload(ctx, chunk);
        let most = chunk.iter().map(|c| c.end - c.first).max().unwrap_or(0);
        let buffers = [&places, &around, &bin_starts, &counts];
        run_in_passes(ctx, &count, (params.count, 1, 1), most, |edges| {
            vec![bind_pass(ctx, &count, &buffers, params, edges)]
        });
        let buffers = [&counts, &radius_of, &results];
        ctx.run_kernel(
            &best,
            &[&bind_pass(ctx, &best, &buffers, params, 0..0)],
            dispatch_1d(params.count, 64),
            num_bins as u64,
        );
        params.base += params.count;
    }

    let found: Result<Vec<[u32; 2]>> = read(ctx, &results, 0, centres.len());
    ctx.return_buffer(counts, USAGE);
    ctx.return_buffer(results, USAGE);
    let circle = |(m, [score, radius]): (&Centre, [u32; 2])| {
        HoughCircle::new(m.place[0], m.place[1], f32::from_bits(radius), score)
    };
    Ok(middles.iter().zip(found?).map(circle).collect())
}

/// `List` of the shader: the number of entries, and from byte 8 on the entries.
struct List(wgpu::Buffer);

impl List {
    fn size(capacity: usize) -> u64 {
        8 + 8 * capacity as u64
    }

    fn new(ctx: &GpuContext, capacity: usize) -> Self {
        let buffer = ctx.get_buffer(Self::size(capacity), USAGE);
        ctx.queue.write_buffer(&buffer, 0, &[0; 8]);
        Self(buffer)
    }

    /// The entries, in no particular order.
    fn read(self, ctx: &GpuContext) -> Result<Vec<[u32; 2]>> {
        let pooled = (self.0.size() / 8) as usize;
        let mut entries: Vec<[u32; 2]> = read(ctx, &self.0, 0, pooled.min(FIRST_READ))?;
        let end = 1 + entries[0][0] as usize;
        if end > entries.len() {
            entries.extend(read(ctx, &self.0, entries.len(), end - entries.len())?);
        }
        entries.truncate(end);
        entries.swap_remove(0);
        ctx.return_buffer(self.0, USAGE);
        Ok(entries)
    }
}

/// Pairs `first..first + len` of a buffer.
fn read(
    ctx: &GpuContext,
    buffer: &wgpu::Buffer,
    first: usize,
    len: usize,
) -> Result<Vec<[u32; 2]>> {
    let device = ctx.device.clone();
    pollster::block_on(read_buffer(
        device,
        &ctx.queue,
        buffer,
        8 * first as u64,
        8 * len,
    ))
}

/// A pooled buffer whose first `size` bytes are 0.
fn zeros(ctx: &GpuContext, size: u64) -> wgpu::Buffer {
    let buffer = ctx.get_buffer(size, USAGE);
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    encoder.clear_buffer(&buffer, 0, Some(size));
    ctx.submit(encoder);
    buffer
}

fn upload<T: bytemuck::Pod>(ctx: &GpuContext, data: &[T]) -> wgpu::Buffer {
    ctx.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Hough Circle Data"),
            contents: bytemuck::cast_slice(data),
            usage: BufferUsages::STORAGE,
        })
}

fn uniform(ctx: &GpuContext, params: &CircleParams) -> wgpu::Buffer {
    ctx.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Hough Circle Params"),
            contents: bytemuck::bytes_of(params),
            usage: BufferUsages::UNIFORM,
        })
}

/// Bind `buffers`, and after them `params` for a pass over some of the items.
fn bind_pass(
    ctx: &GpuContext,
    kernel: &ComputeKernel,
    buffers: &[&wgpu::Buffer],
    params: CircleParams,
    items: std::ops::Range<u32>,
) -> wgpu::BindGroup {
    let params = uniform(
        ctx,
        &CircleParams {
            first: items.start,
            end: items.end,
            ..params
        },
    );
    bind_buffers(ctx, kernel, 0, &[buffers, &[&params]].concat())
}
