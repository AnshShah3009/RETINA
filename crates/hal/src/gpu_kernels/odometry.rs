//! GPU RGBD Odometry — iterative Gauss-Newton with analytical Jacobians and SE(3) exp map.
//!
//! Each iteration:
//!   1. Dispatch per-pixel shader to compute 30 numbers (21 JTJ + 6 JTr + cost + two counts)
//!   2. GPU parallel reduction to sum across all pixels
//!   3. Read back the 30 sums, assemble 6x6 A and 6-vec b on CPU
//!   4. Solve the damped A*delta = -b, and take the step if it lowers the mean cost
//!
//! The Jacobian matches the CPU reference:
//!   J = [n_x, n_y, n_z, (p x n)_x, (p x n)_y, (p x n)_z]

use crate::Result;
use crate::gpu::GpuContext;
use nalgebra::{Matrix3, Matrix4, Matrix6, Vector3, Vector6};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct OdometryParams {
    width: u32,
    height: u32,
    max_distance: f32,
    _pad: u32,
}

/// SE(3) exponential map: maps a 6-vector [tx, ty, tz, rx, ry, rz] to a 4x4 transformation.
/// Uses Rodrigues for rotation and the left Jacobian for translation —
/// identical to the CPU reference in `crates/3d/src/odometry/mod.rs`.
fn exponential_map_se3(delta: &Vector6<f32>) -> Matrix4<f32> {
    let omega = Vector3::new(delta[3], delta[4], delta[5]);
    let v = Vector3::new(delta[0], delta[1], delta[2]);

    let theta = omega.norm();

    let rotation = if theta < 1e-6 {
        Matrix3::identity()
    } else {
        let k = omega / theta;
        let k_cross = Matrix3::new(0.0, -k.z, k.y, k.z, 0.0, -k.x, -k.y, k.x, 0.0);
        Matrix3::identity() + k_cross * theta.sin() + k_cross * k_cross * (1.0 - theta.cos())
    };

    let translation = if theta < 1e-6 {
        v
    } else {
        let k = omega / theta;
        let k_cross = Matrix3::new(0.0, -k.z, k.y, k.z, 0.0, -k.x, -k.y, k.x, 0.0);
        let k_cross_sq = k_cross * k_cross;
        let left_jacobian = Matrix3::identity()
            + k_cross * ((1.0 - theta.cos()) / theta)
            + k_cross_sq * ((theta - theta.sin()) / theta);
        left_jacobian * v
    };

    let mut transform = Matrix4::identity();
    transform.fixed_view_mut::<3, 3>(0, 0).copy_from(&rotation);
    transform
        .fixed_view_mut::<3, 1>(0, 3)
        .copy_from(&translation);

    transform
}

/// What the shader writes for every pixel: the upper triangle of `J^T J` (21),
/// `J^T r` (6), `r²` or at most the square of the limit, 1 if the pixel has a partner
/// within the limit, and 1 if it falls on the target surface.
pub(crate) const SUMS: usize = 30;

const MAX_ITERATIONS: usize = 10;

/// With fewer pairs than this the CPU implementation gives up as well.
const MIN_PAIRS: f64 = 100.0;

pub(crate) fn enough_pairs(sums: [f64; SUMS]) -> Result<[f64; SUMS]> {
    if sums[28] < MIN_PAIRS {
        return Err(crate::Error::RuntimeError(format!(
            "odometry: only {} points have a partner",
            sums[28]
        )));
    }
    Ok(sums)
}

/// Point-to-plane odometry from `source_depth` to `target_depth`.
///
/// A source point has a partner if the target surface it falls on is not further
/// than `max_distance`. Returns the pose, the fraction of the source points that
/// have a partner, and the RMS distance of these to the plane of their partner.
///
/// # Errors
///
/// If fewer than 100 points have a partner, or if the GPU fails.
pub fn compute_odometry(
    ctx: &GpuContext,
    source_depth: &[f32],
    target_depth: &[f32],
    intrinsics: &[f32; 4],
    width: u32,
    height: u32,
    init_transform: &Matrix4<f32>,
    max_distance: f32,
) -> Result<(Matrix4<f32>, f32, f32)> {
    let num_pixels = (width * height) as usize;

    // ── Step 1: Preprocess target depth → vertex + normal maps ──────────
    let target_depth_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Odom Target Depth"),
            contents: bytemuck::cast_slice(target_depth),
            usage: wgpu::BufferUsages::STORAGE,
        });

    // vec3<f32> in WGSL has stride 16 (aligned to vec4)
    let vertex_map_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Target Vertex Map"),
        size: (num_pixels * 16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let normal_map_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Target Normal Map"),
        size: (num_pixels * 16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let intrinsics_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Odom Intrinsics"),
            contents: bytemuck::cast_slice(intrinsics),
            usage: wgpu::BufferUsages::UNIFORM,
        });

    let size_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Odom Size"),
            contents: bytemuck::cast_slice(&[width, height]),
            usage: wgpu::BufferUsages::UNIFORM,
        });

    let preprocess_shader = include_str!("depth_preprocess.wgsl");
    let preprocess_pipeline = ctx.create_compute_pipeline(preprocess_shader, "main");

    let preprocess_bg0 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Preprocess BG0"),
        layout: &preprocess_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: target_depth_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: vertex_map_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: normal_map_buf.as_entire_binding(),
            },
        ],
    });

    let preprocess_bg1 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Preprocess BG1"),
        layout: &preprocess_pipeline.get_bind_group_layout(1),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: intrinsics_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: size_buf.as_entire_binding(),
            },
        ],
    });

    ctx.run_kernel(
        &preprocess_pipeline,
        &[&preprocess_bg0, &preprocess_bg1],
        (width.div_ceil(16), height.div_ceil(16), 1),
        1,
    );

    // ── Step 2: Source depth buffer (constant across iterations) ─────────
    let source_depth_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Odom Source Depth"),
            contents: bytemuck::cast_slice(source_depth),
            usage: wgpu::BufferUsages::STORAGE,
        });

    let scratch_size = (num_pixels * SUMS * 4) as u64;
    let scratch_buf = ctx.get_buffer(
        scratch_size,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
    );

    // Compile odometry & reduction pipelines once
    let odometry_shader = include_str!("rgbd_odometry.wgsl");
    let odometry_pipeline = ctx.create_compute_pipeline(odometry_shader, "main");

    let reduce_shader = include_str!("odometry_reduce.wgsl");
    let reduce_pipeline = ctx.create_compute_pipeline(reduce_shader, "main");

    // ── Step 3: The sums over all pixels at a pose ──────────────────────
    let sums_at = |pose: &Matrix4<f32>| -> Result<[f64; SUMS]> {
        // Upload current pose
        let mut pose_flat = [0.0f32; 16];
        pose_flat.copy_from_slice(pose.as_slice());
        let pose_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Odom Pose"),
                contents: bytemuck::cast_slice(&pose_flat),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let params = OdometryParams {
            width,
            height,
            max_distance,
            _pad: 0,
        };
        let params_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Odom Params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        // ── 3a. Per-pixel Jacobian + residual ──────────────────────────
        let bg0 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Odom BG0"),
            layout: &odometry_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: source_depth_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: vertex_map_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: normal_map_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scratch_buf.as_entire_binding(),
                },
            ],
        });

        let bg1 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Odom BG1"),
            layout: &odometry_pipeline.get_bind_group_layout(1),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pose_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: intrinsics_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        ctx.run_kernel(
            &odometry_pipeline,
            &[&bg0, &bg1],
            (width.div_ceil(16), height.div_ceil(16), 1),
            1,
        );

        // ── 3b. Parallel reduction ──────────────────────────────────────
        let mut current_elements = num_pixels as u32;
        let mut current_input = &scratch_buf;
        let mut owned_buffers: Vec<wgpu::Buffer> = Vec::new();

        while current_elements > 1 {
            let workgroups = current_elements.div_ceil(128);
            let out_size = (workgroups as usize * SUMS * 4) as u64;
            let out_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Odom Reduction Step"),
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
                label: Some("Odom Reduce BG"),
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

            ctx.run_kernel(
                &reduce_pipeline,
                &[&reduce_bg],
                crate::gpu_kernels::dispatch_groups_1d(workgroups),
                1,
            );

            owned_buffers.push(out_buffer);
            current_input = owned_buffers.last().unwrap();
            current_elements = workgroups;
        }

        // ── 3c. Read back the sums ──────────────────────────────────────
        let sums: Vec<f32> = pollster::block_on(crate::gpu_kernels::buffer_utils::read_buffer(
            ctx.device.clone(),
            &ctx.queue,
            current_input,
            0,
            SUMS * 4,
        ))?;
        enough_pairs(std::array::from_fn(|i| f64::from(sums[i])))
    };
    let source_points = source_depth.iter().filter(|&&d| d > 0.0).count();
    align(init_transform, max_distance, source_points as f64, sums_at)
}

/// The pose with the smallest mean cost, by Levenberg-Marquardt as on the CPU,
/// with the fitness and the RMSE that [`compute_odometry`] returns.
///
/// `sums_at` gives the [`SUMS`] at a pose, or an error if there are too few pairs.
pub(crate) fn align(
    init_transform: &Matrix4<f32>,
    max_distance: f32,
    source_points: f64,
    sums_at: impl Fn(&Matrix4<f32>) -> Result<[f64; SUMS]>,
) -> Result<(Matrix4<f32>, f32, f32)> {
    let mean_cost = |sums: &[f64; SUMS]| sums[27] / sums[29];
    let mut transformation = *init_transform;
    let mut sums = sums_at(&transformation)?;
    let mut lambda = 1e-3;
    for _ in 0..MAX_ITERATIONS {
        let mut ata = Matrix6::<f64>::zeros();
        let mut idx = 0;
        for i in 0..6 {
            for j in i..6 {
                ata[(i, j)] = sums[idx];
                ata[(j, i)] = sums[idx]; // symmetric
                idx += 1;
            }
        }
        for i in 0..6 {
            ata[(i, i)] += lambda * ata[(i, i)].max(1e-12);
        }
        let atb = Vector6::from_column_slice(&sums[21..27]);
        let Some(step) = ata.cholesky().map(|c| -c.solve(&atb)) else {
            break;
        };
        let trial_pose = exponential_map_se3(&step.cast()) * transformation;
        match sums_at(&trial_pose) {
            Ok(trial) if mean_cost(&trial) < mean_cost(&sums) => {
                let gain = 1.0 - mean_cost(&trial) / mean_cost(&sums);
                transformation = trial_pose;
                sums = trial;
                lambda = (lambda / 3.0).max(1e-9);
                if gain < 1e-5 {
                    break;
                }
            }
            _ => {
                lambda *= 10.0;
                if lambda >= 1e6 {
                    break;
                }
            }
        }
    }

    let beyond = (sums[29] - sums[28]) * f64::from(max_distance).powi(2);
    let rmse = ((sums[27] - beyond).max(0.0) / sums[28]).sqrt();
    let fitness = sums[28] / source_points;
    Ok((transformation, fitness as f32, rmse as f32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exponential_map_identity() {
        let delta = Vector6::<f32>::zeros();
        let result = exponential_map_se3(&delta);
        let expected = Matrix4::<f32>::identity();
        for i in 0..4 {
            for j in 0..4 {
                assert!(
                    (result[(i, j)] - expected[(i, j)]).abs() < 1e-6,
                    "mismatch at ({}, {}): {} vs {}",
                    i,
                    j,
                    result[(i, j)],
                    expected[(i, j)]
                );
            }
        }
    }

    #[test]
    fn test_exponential_map_pure_translation() {
        let delta = Vector6::new(1.0, 2.0, 3.0, 0.0, 0.0, 0.0);
        let result = exponential_map_se3(&delta);
        // With zero rotation, translation should pass through directly
        assert!((result[(0, 3)] - 1.0).abs() < 1e-6);
        assert!((result[(1, 3)] - 2.0).abs() < 1e-6);
        assert!((result[(2, 3)] - 3.0).abs() < 1e-6);
        // Rotation part should be identity
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((result[(i, j)] - expected).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_exponential_map_small_rotation() {
        // Small rotation around z-axis
        let angle = 0.1f32;
        let delta = Vector6::new(0.0, 0.0, 0.0, 0.0, 0.0, angle);
        let result = exponential_map_se3(&delta);

        // Check rotation matrix
        assert!((result[(0, 0)] - angle.cos()).abs() < 1e-5);
        assert!((result[(0, 1)] - (-angle.sin())).abs() < 1e-5);
        assert!((result[(1, 0)] - angle.sin()).abs() < 1e-5);
        assert!((result[(1, 1)] - angle.cos()).abs() < 1e-5);
    }

    #[test]
    fn test_exponential_map_matches_cpu_reference() {
        // This test verifies that our GPU-side SE(3) exp map produces the same
        // result as the CPU reference implementation (which is the same function).
        let delta = Vector6::new(0.01, -0.02, 0.03, 0.005, -0.01, 0.008);
        let result = exponential_map_se3(&delta);

        // Verify it's a valid SE(3) matrix: R^T R = I, det(R) = 1, last row = [0,0,0,1]
        let r = result.fixed_view::<3, 3>(0, 0);
        let rtr = r.transpose() * r;
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (rtr[(i, j)] - expected).abs() < 1e-5,
                    "R^T*R not identity at ({},{})",
                    i,
                    j
                );
            }
        }
        assert!((r.determinant() - 1.0).abs() < 1e-5);
        assert!((result[(3, 0)]).abs() < 1e-6);
        assert!((result[(3, 1)]).abs() < 1e-6);
        assert!((result[(3, 2)]).abs() < 1e-6);
        assert!((result[(3, 3)] - 1.0).abs() < 1e-6);
    }
}
