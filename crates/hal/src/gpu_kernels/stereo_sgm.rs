//! Semi-global stereo matching on the GPU, with the disparities of the CPU
//! matcher in cv-calib3d (`SgmMatcher`) before its median and speckle filters.
//!
//! The sums over the eight paths need two bytes for every pixel and disparity,
//! so the image is matched in parts of whole bands. The matching costs are
//! worked out from the census wherever a path needs them.

use crate::context::StereoSgmParams;
use crate::gpu::{ComputeKernel, GpuContext, KernelBatch};
use crate::gpu_kernels::MAX_WORKGROUPS_PER_DIM;
use crate::storage::WgpuGpuStorage;
use crate::{Error, GpuTensor, Result};
use cv_core::DataType;
use std::marker::PhantomData;
use std::sync::Arc;
use wgpu::BufferUsages;
use wgpu::util::DeviceExt;

const SHADER: &str = include_str!("../../shaders/stereo_sgm.wgsl");

/// Memory for the sums, if a single band does not need more.
const BUDGET: u64 = 256 << 20;

/// Most disparities, four to an invocation of the largest portable workgroup.
const MAX_DISPARITIES: u32 = 1024;

/// Usage of the pooled buffers.
const USAGE: BufferUsages = BufferUsages::STORAGE
    .union(BufferUsages::COPY_SRC)
    .union(BufferUsages::COPY_DST);

/// `Params` of the shader.
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct SgmGpuParams {
    width: u32,
    height: u32,
    first_column: u32,
    columns: u32,
    first_row: u32,
    rows: u32,
    count: u32,
    min_disparity: i32,
    band: u32,
    lead: u32,
    p1: i32,
    keep: i32,
    tolerance: u32,
    slope: i32,
    target_offset: u32,
    _pad: u32,
    jumps: [i32; 256],
}

/// The disparities of the left image of a rectified pair, NaN where there is no
/// trusted match. See [`crate::context::ComputeContext::stereo_sgm`].
pub fn stereo_sgm(
    ctx: &GpuContext,
    left: &GpuTensor<u8>,
    right: &GpuTensor<u8>,
    params: &StereoSgmParams,
) -> Result<GpuTensor<f32>> {
    params.validate()?;
    for image in [left, right] {
        crate::context::require_single_channel("stereo_sgm", &image.shape)?;
    }
    if left.shape.hw() != right.shape.hw() {
        return Err(Error::InvalidInput(
            "Left and right images must have the same dimensions".into(),
        ));
    }
    let (height, width) = left.shape.hw();
    if width * height == 0 {
        return Ok(super::zeros_tensor(ctx, left.shape, DataType::F32));
    }
    let columns = params.testable_columns(width);
    let plan = Plan::new(ctx, params, (width, height), columns)?;
    let disparities = match plan {
        Some(plan) => plan.run(ctx, left.storage.buffer(), right.storage.buffer())?,
        // No column can be matched.
        None => ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("SGM Disparities"),
                contents: bytemuck::cast_slice(&vec![f32::NAN; width * height]),
                usage: USAGE,
            }),
    };
    Ok(cv_core::Tensor {
        storage: WgpuGpuStorage::from_buffer(Arc::new(disparities), width * height),
        shape: left.shape,
        dtype: DataType::F32,
        _phantom: PhantomData,
    })
}

/// What fits the device, for images with something to match.
struct Plan {
    params: SgmGpuParams,
    /// Invocations along the disparities.
    quads: u32,
    /// Bytes for the sums of a row, and the rows that are summed together.
    row_bytes: u64,
    rows_at_once: u32,
}

impl Plan {
    fn new(
        ctx: &GpuContext,
        options: &StereoSgmParams,
        (width, height): (usize, usize),
        columns: std::ops::Range<usize>,
    ) -> Result<Option<Self>> {
        let Some(count) = options.num_disparities().filter(|_| !columns.is_empty()) else {
            return Ok(None);
        };
        // The lines of a band and the 8x8 blocks of an image must fit a
        // dispatch, and a column 16 bits.
        let limits = ctx.device.limits();
        let most = MAX_WORKGROUPS_PER_DIM as usize;
        let lanes = limits
            .max_compute_invocations_per_workgroup
            .min(limits.max_compute_workgroup_size_x);
        if count > MAX_DISPARITIES.min(lanes.saturating_mul(4))
            || width + StereoSgmParams::BAND_ROWS > most
            || height.div_ceil(8) > most
        {
            return Err(Error::NotSupported(format!(
                "stereo_sgm: {width} x {height} pixels and {count} disparities"
            )));
        }
        // The pool rounds up to whole megabytes.
        let largest = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            >> 20
            << 20;
        let band = StereoSgmParams::BAND_ROWS as u64;
        let quads = count.div_ceil(4);
        let row_bytes = columns.len() as u64 * u64::from(quads) * 8;
        let bands = (BUDGET.min(largest) / (band * row_bytes)).max(1);
        // The census of both images, and the sums of a band.
        let needed = (8 * (width * height) as u64).max(band * row_bytes);
        if needed > largest || i32::try_from(2 * width * height).is_err() {
            return Err(Error::MemoryError(format!(
                "stereo_sgm: {width} x {height} pixels and {count} disparities need a \
                 buffer of {needed} bytes"
            )));
        }
        let rows_at_once = (bands * band).min(u64::from(MAX_WORKGROUPS_PER_DIM) / band * band);
        Ok(Some(Self {
            params: SgmGpuParams {
                width: width as u32,
                height: height as u32,
                first_column: columns.start as u32,
                columns: columns.len() as u32,
                first_row: 0,
                rows: 0,
                count,
                min_disparity: options.min_disparity,
                band: band as u32,
                lead: StereoSgmParams::LEAD_ROWS as u32,
                p1: options.p1 as i32,
                keep: options.kept_percent(),
                // A difference of `u32::MAX` never occurs.
                tolerance: options.max_left_right_difference.unwrap_or(u32::MAX),
                slope: 0,
                target_offset: 0,
                _pad: 0,
                jumps: options.jumps().map(i32::from),
            },
            quads,
            row_bytes,
            rows_at_once: rows_at_once as u32,
        }))
    }

    fn run(
        &self,
        ctx: &GpuContext,
        left: &wgpu::Buffer,
        right: &wgpu::Buffer,
    ) -> Result<wgpu::Buffer> {
        let all = &self.params;
        let pixels = u64::from(all.width) * u64::from(all.height);
        let rows_at_once = self.rows_at_once.min(all.height);
        let bytes = u64::from(rows_at_once) * self.row_bytes + 16 * pixels;
        // Without a scope an error would panic, but the caller can still match
        // on the CPU.
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let sums = ctx.get_buffer(u64::from(rows_at_once) * self.row_bytes, USAGE);
        let census = ctx.get_buffer(8 * pixels, USAGE);
        let winners = ctx.get_buffer(4 * pixels, USAGE);
        // Not from the pool, since the caller keeps it.
        let disparities = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("SGM Disparities"),
            size: 4 * pixels,
            usage: USAGE,
            mapped_at_creation: false,
        });
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(Error::MemoryError(format!(
                "stereo_sgm: no {bytes} bytes on the GPU: {e}"
            )));
        }
        clear(ctx, &winners);

        let shader = SHADER.replace(
            "const QUADS: u32 = 16u;",
            &format!("const QUADS: u32 = {}u;", self.quads),
        );
        let kernel = |entry: &str| ctx.create_compute_pipeline(&shader, entry);
        // Compiled once, since they do not depend on the number of disparities.
        let [take_census, check] =
            ["census", "check"].map(|entry| ctx.create_compute_pipeline(SHADER, entry));
        let mut launches = Launches {
            ctx,
            batch: ctx.kernel_batch(),
        };

        let over = |width: u32, rows: u32| (width.div_ceil(8), rows.div_ceil(8), 1);
        for (image, target_offset) in [(left, 0), (right, pixels as u32)] {
            let params = SgmGpuParams {
                target_offset,
                ..*all
            };
            let buffers = [(1, image), (2, &census)];
            launches.run(
                &take_census,
                params,
                &buffers,
                over(all.width, all.height),
                1,
            );
        }

        let [rows, bands, select_best] = ["rows", "bands", "select_best"].map(kernel);
        for first_row in (0..all.height).step_by(rows_at_once as usize) {
            let part = SgmGpuParams {
                first_row,
                rows: rows_at_once.min(all.height - first_row),
                ..*all
            };
            let buffers = [(1, left), (2, &census), (3, &sums)];
            let length = 2 * u64::from(part.columns);
            launches.run(&rows, part, &buffers, (part.rows, 1, 1), length);
            for slope in [0i32, 1, -1] {
                // A sloping line can enter at any row of the band.
                let lines = part.columns + slope.unsigned_abs() * (part.band - 1);
                let groups = (lines, part.rows.div_ceil(part.band), 1);
                let length = 2 * u64::from(part.band + part.lead);
                let params = SgmGpuParams { slope, ..part };
                launches.run(&bands, params, &buffers, groups, length);
            }
            let buffers = [(4, &sums), (5, &winners), (6, &disparities)];
            let groups = over(part.columns, part.rows);
            launches.run(&select_best, part, &buffers, groups, self.quads.into());
            let groups = over(part.width, part.rows);
            launches.run(&check, part, &buffers[1..], groups, 1);
        }
        drop(launches);

        for buffer in [sums, census, winners] {
            ctx.return_buffer(buffer, USAGE);
        }
        Ok(disparities)
    }
}

/// Launches kernels one after the other, each with its own parameters.
struct Launches<'a> {
    ctx: &'a GpuContext,
    batch: KernelBatch<'a>,
}

impl Launches<'_> {
    /// `buffers` come with their bindings.
    fn run(
        &mut self,
        kernel: &ComputeKernel,
        params: SgmGpuParams,
        buffers: &[(u32, &wgpu::Buffer)],
        groups: (u32, u32, u32),
        work: u64,
    ) {
        let device = &self.ctx.device;
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("SGM Params"),
            contents: bytemuck::bytes_of(&params),
            usage: BufferUsages::UNIFORM,
        });
        let entries: Vec<_> = std::iter::once(&(0, &params))
            .chain(buffers)
            .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SGM Bind Group"),
            layout: &kernel.get_bind_group_layout(0),
            entries: &entries,
        });
        self.batch.run(kernel, &[&bind_group], groups, work);
    }
}

fn clear(ctx: &GpuContext, buffer: &wgpu::Buffer) {
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    encoder.clear_buffer(buffer, 0, None);
    ctx.submit(encoder);
}
