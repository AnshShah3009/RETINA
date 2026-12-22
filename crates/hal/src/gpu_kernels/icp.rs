use crate::Result;
use crate::gpu::GpuContext;
use crate::gpu_kernels::buffer_utils::{create_buffer, read_buffer};
use crate::storage::GpuStorage;
use cv_core::Tensor;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct SearchParams {
    transform: [[f32; 4]; 3],
    num_src: u32,
    num_tgt: u32,
    limit: f32,
    _pad: u32, // pad to 16 bytes for WGSL uniform alignment
}

/// Points in a cloud. Each is packed as four floats `(x, y, z, 1)` in a
/// `(1, N, 4)` tensor, so the element count is 4N.
fn point_count(cloud: &Tensor<f32, GpuStorage<f32>>) -> u32 {
    (cloud.shape.len() / 4) as u32
}

/// Encode one compute pass of `shader` over `buffers`, bound in order.
fn encode_pass(
    ctx: &GpuContext,
    encoder: &mut wgpu::CommandEncoder,
    shader: &str,
    buffers: &[&wgpu::Buffer],
    (x, y, z): (u32, u32, u32),
) {
    let pipeline = ctx.create_compute_pipeline(shader, "main");
    let entries: Vec<wgpu::BindGroupEntry> = buffers
        .iter()
        .zip(0..)
        .map(|(buffer, binding)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ICP Bind Group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &bind_group, &[]);
    pass.dispatch_workgroups(x, y, z);
}

/// Encode the nearest-target search for every point of `src` moved by
/// `transform`. The result holds `[target index, bits of the squared distance]`
/// per source point, with an index of `u32::MAX` where no target is in range.
///
/// Both clouds must hold a point.
fn encode_search(
    ctx: &GpuContext,
    encoder: &mut wgpu::CommandEncoder,
    src: &Tensor<f32, GpuStorage<f32>>,
    tgt: &Tensor<f32, GpuStorage<f32>>,
    transform: &nalgebra::Matrix4<f32>,
    max_dist: f32,
) -> wgpu::Buffer {
    let (num_src, num_tgt) = (point_count(src), point_count(tgt));
    let output = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ICP Correspondence Output"),
        size: num_src as u64 * 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let row = |r: usize| std::array::from_fn(|c| transform[(r, c)]);
    // The search compares with `<`, and a target at exactly `max_dist` counts.
    let max_dist_sq = max_dist * max_dist;
    let limit = if max_dist_sq.is_nan() {
        0.0
    } else {
        max_dist_sq.next_up().min(f32::MAX)
    };
    let params = SearchParams {
        transform: [row(0), row(1), row(2)],
        num_src,
        num_tgt,
        limit,
        _pad: 0,
    };
    let params = create_buffer(&ctx.device, &[params], wgpu::BufferUsages::UNIFORM);
    encode_pass(
        ctx,
        encoder,
        include_str!("../../shaders/icp_correspondence.wgsl"),
        &[src.storage.buffer(), tgt.storage.buffer(), &output, &params],
        super::dispatch_1d(num_src, 64),
    );
    output
}

/// The nearest point of `tgt` within `max_dist` of every point of `src`, as
/// `(source index, target index, distance)` in the order of the source points.
/// The smaller target index wins a tie.
///
/// Brute force on the device. Points are packed `(x, y, z, 1)`.
pub fn icp_correspondences(
    ctx: &GpuContext,
    src: &Tensor<f32, GpuStorage<f32>>,
    tgt: &Tensor<f32, GpuStorage<f32>>,
    max_dist: f32,
) -> Result<Vec<(usize, usize, f32)>> {
    let num_src = point_count(src);
    if num_src == 0 || point_count(tgt) == 0 {
        return Ok(Vec::new());
    }

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let identity = nalgebra::Matrix4::identity();
    let output = encode_search(ctx, &mut encoder, src, tgt, &identity, max_dist);
    ctx.submit(encoder);

    let nearest: Vec<[u32; 2]> = pollster::block_on(read_buffer(
        ctx.device.clone(),
        &ctx.queue,
        &output,
        0,
        num_src as usize * 8,
    ))?;
    Ok(nearest
        .iter()
        .enumerate()
        .filter(|(_, [target, _])| *target != u32::MAX)
        .map(|(source, &[target, d2])| (source, target as usize, f32::from_bits(d2).sqrt()))
        .collect())
}

/// The Gauss-Newton system of a point-to-plane ICP step.
///
/// The twist is ordered translation first: the row of a correspondence between
/// the moved source point `p` and the target point `q` with normal `n` is
/// `J = [n, p x n]`, and its residual is `r = n . (p - q)`. The step is the
/// solution of `jtj * x = -jtr`.
///
/// The values are `f64` because the `f32` ones cannot always be solved: lever
/// arms about a distant origin make the rotation and translation columns agree
/// to more digits than `f32` has.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IcpNormalEquations {
    /// `J^T J`.
    pub jtj: nalgebra::Matrix6<f64>,
    /// `J^T r`.
    pub jtr: nalgebra::Vector6<f64>,
    /// Sum of the squared residuals.
    pub squared_error: f64,
    /// Number of correspondences in the sums.
    pub correspondences: usize,
}

/// Values in the partial sum of one workgroup: 28 products, the row count and
/// two origins. Same as `PARTIAL_LEN` in `icp_accumulate.wgsl`.
const PARTIAL_LEN: usize = 35;

/// Workgroups that reduce the normal equations, at most. Each sums an equal
/// share, so this bounds the read-back at 35 KiB.
const MAX_REDUCE_GROUPS: u32 = 256;

impl IcpNormalEquations {
    /// Add up the partials of `icp_accumulate.wgsl`.
    ///
    /// A workgroup sums `u = [n, p' x n, r']` with `p' = L (s - s0)` and
    /// `r' = n . (p' - (q - q0))`, where `L` is the linear part of `transform`
    /// and `s0`, `q0` are its origins. The row about the world origin is
    /// `A u` with `c = transform s0` and
    ///
    /// ```text
    ///     | I      0  0 |
    /// A = | [c]x   I  0 |
    ///     | (c-q0) 0  1 |
    /// ```
    ///
    /// so the partial becomes `A (sum u u^T) A^T`, evaluated here in `f64`.
    fn from_partials(partials: &[f32], transform: &nalgebra::Matrix4<f32>) -> Self {
        let transform = transform.cast::<f64>();
        let mut total = nalgebra::SMatrix::<f64, 7, 7>::zeros();
        let mut count = 0.0;
        for partial in partials.as_chunks::<PARTIAL_LEN>().0 {
            let rows = f64::from(partial[28]);
            if rows == 0.0 {
                continue;
            }
            count += rows;
            let mut local = nalgebra::SMatrix::<f64, 7, 7>::zeros();
            let mut products = partial.iter();
            for a in 0..7 {
                for b in a..7 {
                    let v = products.next().copied().map_or(0.0, f64::from);
                    local[(a, b)] = v;
                    local[(b, a)] = v;
                }
            }
            let origin = |at: usize| nalgebra::Vector3::from_fn(|i, _| f64::from(partial[at + i]));
            let c = transform.fixed_view::<3, 3>(0, 0) * origin(29)
                + transform.fixed_view::<3, 1>(0, 3);
            let mut to_world = nalgebra::SMatrix::<f64, 7, 7>::identity();
            to_world
                .fixed_view_mut::<3, 3>(3, 0)
                .copy_from(&c.cross_matrix());
            to_world
                .fixed_view_mut::<1, 3>(6, 0)
                .copy_from(&(c - origin(32)).transpose());
            total += to_world * local * to_world.transpose();
        }
        Self {
            jtj: total.fixed_view::<6, 6>(0, 0).into_owned(),
            jtr: total.fixed_view::<6, 1>(0, 6).into_owned(),
            squared_error: total[(6, 6)],
            correspondences: count as usize,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct AccumulateParams {
    linear: [[f32; 4]; 3],
    num_pairs: u32,
    num_source: u32,
    num_target: u32,
    invocations: u32,
    source_is_implicit: u32,
    _pad: [u32; 3],
}

/// Reduce the normal equations over the `num_pairs` entries of `pairs`, submit
/// `encoder` and read the partial sums back. No cloud leaves the device.
#[allow(clippy::too_many_arguments)]
fn reduce(
    ctx: &GpuContext,
    mut encoder: wgpu::CommandEncoder,
    source: &Tensor<f32, GpuStorage<f32>>,
    target: &Tensor<f32, GpuStorage<f32>>,
    target_normals: &Tensor<f32, GpuStorage<f32>>,
    pairs: &wgpu::Buffer,
    num_pairs: u32,
    source_is_implicit: bool,
    transform: &nalgebra::Matrix4<f32>,
) -> Result<IcpNormalEquations> {
    use wgpu::BufferUsages as Usage;
    let num_source = point_count(source);
    // The target's normal is read at the target's index.
    let num_target = point_count(target).min(point_count(target_normals));

    // The kernel would need five storage buffers and the device limit is four,
    // so both clouds go into one. This copy stays on the device.
    let points_usage = Usage::STORAGE | Usage::COPY_DST;
    let source_bytes = num_source as u64 * 16;
    let target_bytes = num_target as u64 * 16;
    let points = ctx.get_buffer(source_bytes + target_bytes, points_usage);
    encoder.copy_buffer_to_buffer(source.storage.buffer(), 0, &points, 0, source_bytes);
    encoder.copy_buffer_to_buffer(
        target.storage.buffer(),
        0,
        &points,
        source_bytes,
        target_bytes,
    );

    let groups = num_pairs.div_ceil(64).min(MAX_REDUCE_GROUPS);
    let partials_bytes = groups as usize * PARTIAL_LEN * 4;
    let partials_usage = Usage::STORAGE | Usage::COPY_SRC;
    let partials = ctx.get_buffer(partials_bytes as u64, partials_usage);

    let column = |c: usize| [transform[(0, c)], transform[(1, c)], transform[(2, c)], 0.0];
    let params = AccumulateParams {
        linear: [column(0), column(1), column(2)],
        num_pairs,
        num_source,
        num_target,
        invocations: groups * 64,
        source_is_implicit: source_is_implicit.into(),
        _pad: [0; 3],
    };
    let params = create_buffer(&ctx.device, &[params], Usage::UNIFORM);
    encode_pass(
        ctx,
        &mut encoder,
        include_str!("../../shaders/icp_accumulate.wgsl"),
        &[
            &points,
            target_normals.storage.buffer(),
            pairs,
            &partials,
            &params,
        ],
        (groups, 1, 1),
    );
    ctx.submit(encoder);

    let sums: Vec<f32> = pollster::block_on(read_buffer(
        ctx.device.clone(),
        &ctx.queue,
        &partials,
        0,
        partials_bytes,
    ))?;
    ctx.return_buffer(points, points_usage);
    ctx.return_buffer(partials, partials_usage);
    Ok(IcpNormalEquations::from_partials(&sums, transform))
}

/// `J^T J` and `J^T r` of the point-to-plane residuals over given
/// `(source, target)` index pairs, with the source moved by `transform`.
///
/// Points and normals are packed `(x, y, z, _)`. A pair that indexes past the
/// end of a cloud is dropped, as on the CPU. `transform` must be affine. The
/// sums are formed on the device and rounded to `f32` only at the end;
/// [`icp_normal_equations`] keeps them in `f64`.
pub fn icp_accumulate(
    ctx: &GpuContext,
    source: &Tensor<f32, GpuStorage<f32>>,
    target: &Tensor<f32, GpuStorage<f32>>,
    target_normals: &Tensor<f32, GpuStorage<f32>>,
    correspondences: &[(u32, u32)],
    transform: &nalgebra::Matrix4<f32>,
) -> Result<(nalgebra::Matrix6<f32>, nalgebra::Vector6<f32>)> {
    // No correspondences, or no point or normal for them to index (an empty
    // cloud is a zero-size buffer, which cannot be bound, and one of fewer
    // than four floats holds no point): a zero system, as on the CPU, which
    // skips every out-of-range pair.
    if correspondences.is_empty()
        || point_count(source) == 0
        || point_count(target) == 0
        || point_count(target_normals) == 0
    {
        return Ok((nalgebra::Matrix6::zeros(), nalgebra::Vector6::zeros()));
    }

    let pairs: Vec<[u32; 2]> = correspondences.iter().map(|&(s, t)| [s, t]).collect();
    let pairs = create_buffer(&ctx.device, &pairs, wgpu::BufferUsages::STORAGE);
    let encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let system = reduce(
        ctx,
        encoder,
        source,
        target,
        target_normals,
        &pairs,
        correspondences.len() as u32,
        false,
        transform,
    )?;
    Ok((system.jtj.cast(), system.jtr.cast()))
}

/// One point-to-plane ICP step on the device: move `source` by `transform`,
/// find the nearest target of every point within `max_dist`, and reduce the
/// normal equations. Only a few partial sums are read back, so this is much
/// cheaper than [`icp_correspondences`] followed by [`icp_accumulate`].
///
/// All tensors are `(1, N, 4)`, one `(x, y, z, _)` per point, and `target` has
/// one normal per point. `transform` must be affine. Without any correspondence
/// the system is zero.
///
/// # Errors
///
/// `InvalidInput` when the target and its normals differ in number or
/// `max_dist` is negative or NaN.
///
/// # Example
///
/// ```
/// use cv_core::{Tensor, TensorShape};
/// use cv_hal::gpu_kernels::icp::icp_normal_equations;
/// use cv_hal::tensor_ext::TensorToGpu;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // Nothing to run on without a GPU.
/// let Ok(gpu) = cv_hal::gpu::GpuContext::new() else { return Ok(()) };
/// let cloud = |p: [f32; 4]| <Tensor<f32>>::from_vec(p.to_vec(), TensorShape::new(1, 1, 4));
/// let source = cloud([1.0, 2.0, 0.25, 1.0])?.to_gpu_ctx(&gpu)?;
/// let target = cloud([1.0, 2.0, 0.0, 1.0])?.to_gpu_ctx(&gpu)?;
/// let normals = cloud([0.0, 0.0, 1.0, 0.0])?.to_gpu_ctx(&gpu)?;
///
/// let pose = nalgebra::Matrix4::identity();
/// let system = icp_normal_equations(&gpu, &source, &target, &normals, &pose, 0.5)?;
/// assert_eq!(system.correspondences, 1);
/// // J = [n, p x n] = [0, 0, 1, 2, -1, 0] and r = 0.25.
/// assert_eq!(system.jtr.as_slice(), [0.0, 0.0, 0.25, 0.5, -0.25, 0.0]);
/// assert_eq!(system.squared_error, 0.0625);
/// # Ok(())
/// # }
/// ```
pub fn icp_normal_equations(
    ctx: &GpuContext,
    source: &Tensor<f32, GpuStorage<f32>>,
    target: &Tensor<f32, GpuStorage<f32>>,
    target_normals: &Tensor<f32, GpuStorage<f32>>,
    transform: &nalgebra::Matrix4<f32>,
    max_dist: f32,
) -> Result<IcpNormalEquations> {
    if point_count(target) != point_count(target_normals) {
        return Err(crate::Error::InvalidInput(format!(
            "icp_normal_equations: {} target points but {} normals",
            point_count(target),
            point_count(target_normals)
        )));
    }
    if !(max_dist >= 0.0) {
        return Err(crate::Error::InvalidInput(format!(
            "icp_normal_equations: max_dist must be >= 0, got {max_dist}"
        )));
    }
    if point_count(source) == 0 || point_count(target) == 0 {
        return Ok(IcpNormalEquations {
            jtj: nalgebra::Matrix6::zeros(),
            jtr: nalgebra::Vector6::zeros(),
            squared_error: 0.0,
            correspondences: 0,
        });
    }

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let nearest = encode_search(ctx, &mut encoder, source, target, transform, max_dist);
    reduce(
        ctx,
        encoder,
        source,
        target,
        target_normals,
        &nearest,
        point_count(source),
        true,
        transform,
    )
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct IcpDenseParams {
    width: u32,
    height: u32,
    max_dist: f32,
    max_angle: f32,
}

pub fn dense_step(
    ctx: &GpuContext,
    source_depth: &Tensor<f32, GpuStorage<f32>>,
    target_data: &Tensor<f32, GpuStorage<f32>>,
    intrinsics: &[f32; 4],
    initial_guess: &nalgebra::Matrix4<f32>,
    max_dist: f32,
    max_angle: f32,
) -> Result<(nalgebra::Matrix6<f32>, nalgebra::Vector6<f32>)> {
    let (h, w) = source_depth.shape.hw();
    let num_pixels = (w * h) as u32;
    // No pixels, no correspondences: an empty system, as on the CPU, without
    // binding a zero-size buffer.
    if source_depth.shape.len() == 0 || target_data.shape.len() == 0 {
        return Ok((nalgebra::Matrix6::zeros(), nalgebra::Vector6::zeros()));
    }

    let scratch_size = (num_pixels * 27 * 4) as u64;
    let scratch_buffer = ctx.get_buffer(
        scratch_size,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
    );

    let params = IcpDenseParams {
        width: w as u32,
        height: h as u32,
        max_dist,
        max_angle: max_angle.cos(),
    };
    let params_buffer = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ICP Dense Params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

    let intrinsics_buffer = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ICP Intrinsics"),
            contents: bytemuck::cast_slice(intrinsics),
            usage: wgpu::BufferUsages::UNIFORM,
        });

    let inv_intrinsics = [
        1.0 / intrinsics[0],
        1.0 / intrinsics[1],
        intrinsics[2],
        intrinsics[3],
    ];
    let inv_intrinsics_buffer = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ICP Inv Intrinsics"),
            contents: bytemuck::cast_slice(&inv_intrinsics),
            usage: wgpu::BufferUsages::UNIFORM,
        });

    let mut pose_flat = [0.0f32; 16];
    pose_flat.copy_from_slice(initial_guess.as_slice());
    let pose_buffer = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ICP Pose"),
            contents: bytemuck::cast_slice(&pose_flat),
            usage: wgpu::BufferUsages::UNIFORM,
        });

    let shader_source = include_str!("../../shaders/icp_dense.wgsl");
    let pipeline = ctx.create_compute_pipeline(shader_source, "main");

    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ICP Dense BG"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: source_depth.storage.buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: target_data.storage.buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: scratch_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: params_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: intrinsics_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: inv_intrinsics_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: pose_buffer.as_entire_binding(),
            },
        ],
    });

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ICP Dense Compute"),
        });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups((w as u32).div_ceil(16), (h as u32).div_ceil(16), 1);
    }
    ctx.submit(encoder);

    // Reduction
    let reduce_shader = include_str!("../../shaders/icp_reduce.wgsl");
    let reduce_pipeline = ctx.create_compute_pipeline(reduce_shader, "main");

    let mut current_elements = num_pixels;
    let mut current_input = scratch_buffer;

    while current_elements > 1 {
        let workgroups = current_elements.div_ceil(128);
        let out_size = (workgroups * 27 * 4) as u64;
        let out_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Reduction Step"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let reduce_params = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::bytes_of(&current_elements),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let reduce_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ICP Reduce BG"),
            layout: &reduce_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: current_input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: reduce_params.as_entire_binding(),
                },
            ],
        });

        let mut red_enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = red_enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&reduce_pipeline);
            pass.set_bind_group(0, &reduce_bg, &[]);
            let (wg_x, wg_y, wg_z) = crate::gpu_kernels::dispatch_groups_1d(workgroups);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }
        ctx.submit(red_enc);

        current_input = out_buffer;
        current_elements = workgroups;
    }

    let final_data: Vec<f32> = pollster::block_on(crate::gpu_kernels::buffer_utils::read_buffer(
        ctx.device.clone(),
        &ctx.queue,
        &current_input, // Final result is here
        0,
        27 * 4,
    ))?;

    let mut ata = nalgebra::Matrix6::zeros();
    let mut atb = nalgebra::Vector6::zeros();

    let mut idx = 0;
    for i in 0..6 {
        for j in i..6 {
            ata[(i, j)] = final_data[idx];
            ata[(j, i)] = final_data[idx];
            idx += 1;
        }
    }
    for i in 0..6 {
        atb[i] = final_data[idx];
        idx += 1;
    }

    Ok((ata, atb))
}
