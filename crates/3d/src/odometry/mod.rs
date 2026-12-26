//! RGBD Odometry
//!
//! Estimates camera motion from consecutive RGBD frames.
//! Implements multi-scale odometry with different loss functions.

use nalgebra::{Matrix4, Matrix6, Point3, Vector3, Vector6};
use rayon::prelude::*;
use std::borrow::Cow;

use cv_hal::compute::ComputeDevice;
use cv_hal::gpu::GpuContext;
use cv_runtime::orchestrator::RuntimeRunner;

/// RGBD Odometry result
#[derive(Debug, Clone)]
pub struct OdometryResult {
    pub transformation: Matrix4<f32>,
    pub fitness: f32,
    pub inlier_rmse: f32,
}

/// Odometry method
#[derive(Debug, Clone, Copy)]
pub enum OdometryMethod {
    PointToPlane,
    Intensity,
    Hybrid,
}

/// Settings of [`compute_rgbd_odometry_with`].
#[derive(Debug, Clone, Copy)]
pub struct OdometryOptions {
    pub method: OdometryMethod,
    /// A point further than this from the surface it falls on is not a match but
    /// something that moved or was hidden. In the unit of the depth images; the
    /// default is 0.07, the limit of Open3D in metres. The coarse levels of the
    /// pyramid allow 2, 4 and 8 times as much, so that a fast camera is followed.
    pub max_distance: f32,
}

impl Default for OdometryOptions {
    fn default() -> Self {
        Self {
            method: OdometryMethod::PointToPlane,
            max_distance: 0.07,
        }
    }
}

/// The GPU odometry kernel ignores both colour buffers and runs point-to-plane.
/// Only the geometric method may take it. Intensity and Hybrid read colour,
/// which that kernel never does.
fn geometric_gpu_kernel_applies(method: OdometryMethod) -> bool {
    matches!(method, OdometryMethod::PointToPlane)
}

/// The depth map with NaN and infinite samples, which mean "no measurement",
/// replaced by the zero every check below looks for: NaN passes `depth <= 0.0`.
fn missing_as_zero(depth: &[f32]) -> Cow<'_, [f32]> {
    if depth.iter().all(|d| d.is_finite()) {
        return Cow::Borrowed(depth);
    }
    let zeroed = |&d: &f32| if d.is_finite() { d } else { 0.0 };
    Cow::Owned(depth.iter().map(zeroed).collect())
}

/// Compute RGBD odometry between two frames using best available runner.
/// The depths are in metres; see [`OdometryOptions::max_distance`] for others.
#[allow(clippy::too_many_arguments)]
pub fn compute_rgbd_odometry(
    source_depth: &[f32],
    target_depth: &[f32],
    source_color: Option<&[Vector3<u8>]>,
    target_color: Option<&[Vector3<u8>]>,
    intrinsics: &crate::tsdf::CameraIntrinsics,
    width: usize,
    height: usize,
    method: OdometryMethod,
) -> Option<OdometryResult> {
    let runner = cv_runtime::best_runner().ok().map(|(r, _)| r)?;
    compute_rgbd_odometry_ctx(
        source_depth,
        target_depth,
        source_color,
        target_color,
        intrinsics,
        width,
        height,
        method,
        &runner,
    )
}

/// Compute RGBD odometry between two frames with explicit context.
/// The depths are in metres; see [`OdometryOptions::max_distance`] for others.
#[allow(clippy::too_many_arguments)]
pub fn compute_rgbd_odometry_ctx(
    source_depth: &[f32],
    target_depth: &[f32],
    source_color: Option<&[Vector3<u8>]>,
    target_color: Option<&[Vector3<u8>]>,
    intrinsics: &crate::tsdf::CameraIntrinsics,
    width: usize,
    height: usize,
    method: OdometryMethod,
    group: &RuntimeRunner,
) -> Option<OdometryResult> {
    let options = OdometryOptions {
        method,
        ..Default::default()
    };
    compute_rgbd_odometry_with(
        source_depth,
        target_depth,
        source_color,
        target_color,
        intrinsics,
        width,
        height,
        &options,
        group,
    )
}

/// The motion of the camera from the target to the source frame: the pose that
/// takes points of the source camera to the target camera.
///
/// `fitness` is the share of the source points that lie within
/// `options.max_distance` of the target depth, and `inlier_rmse` the RMS
/// difference of their depths. `None` if nothing could be matched.
#[allow(clippy::too_many_arguments)]
pub fn compute_rgbd_odometry_with(
    source_depth: &[f32],
    target_depth: &[f32],
    source_color: Option<&[Vector3<u8>]>,
    target_color: Option<&[Vector3<u8>]>,
    intrinsics: &crate::tsdf::CameraIntrinsics,
    width: usize,
    height: usize,
    options: &OdometryOptions,
    group: &RuntimeRunner,
) -> Option<OdometryResult> {
    let method = options.method;
    let source_depth = &*missing_as_zero(source_depth);
    let target_depth = &*missing_as_zero(target_depth);

    // The kernel solves point-to-plane and reads no colour, so Intensity and Hybrid
    // stay on the CPU.
    let gpu = match group.device() {
        Ok(ComputeDevice::Gpu(gpu)) if geometric_gpu_kernel_applies(method) => Some(gpu),
        _ => None,
    };

    // Multi-scale pyramid
    let scales = vec![0.125, 0.25, 0.5, 1.0];
    let mut transformation = Matrix4::identity();
    let mut solved = false;

    for scale in scales {
        let scaled_width = (width as f32 * scale) as usize;
        let scaled_height = (height as f32 * scale) as usize;

        // Create scaled intrinsics
        let scaled_intrinsics = crate::tsdf::CameraIntrinsics::new(
            intrinsics.fx * scale,
            intrinsics.fy * scale,
            intrinsics.cx * scale,
            intrinsics.cy * scale,
            scaled_width as u32,
            scaled_height as u32,
        );

        // Downsample depth images
        let source_scaled = downsample_depth(source_depth, width, height, scale);
        let target_scaled = downsample_depth(target_depth, width, height, scale);
        // Colours shrink with the frame. They used to be passed at full
        // resolution against scaled dimensions - the photometric paths then
        // indexed a full-res buffer with scaled strides, reading the wrong
        // pixels at every level but the finest.
        let source_color_scaled = source_color.map(|c| downsample_color(c, width, height, scale));
        let target_color_scaled = target_color.map(|c| downsample_color(c, width, height, scale));

        let limit = options.max_distance / scale;

        // Compute odometry at this scale
        let scale_result = match method {
            OdometryMethod::PointToPlane => gpu
                .and_then(|gpu| {
                    compute_point_to_plane_gpu(
                        gpu,
                        &source_scaled,
                        &target_scaled,
                        &scaled_intrinsics,
                        &transformation,
                        limit,
                    )
                })
                .or_else(|| {
                    compute_point_to_plane_ctx(
                        &source_scaled,
                        &target_scaled,
                        &scaled_intrinsics,
                        scaled_width,
                        scaled_height,
                        &transformation,
                        limit,
                        group,
                    )
                }),
            OdometryMethod::Intensity | OdometryMethod::Hybrid => compute_photometric(
                &source_scaled,
                &target_scaled,
                source_color_scaled.as_deref(),
                target_color_scaled.as_deref(),
                &scaled_intrinsics,
                scaled_width,
                scaled_height,
                &transformation,
                limit,
                matches!(method, OdometryMethod::Hybrid),
                group,
            ),
        };

        if let Some(result) = scale_result {
            transformation = result.transformation;
            solved = true;
        }
    }

    // No scale produced an answer. Returning `Some(identity)` here would hand
    // the caller a successful-looking result containing no information - the
    // exact failure `compute_hybrid` used to have, reintroduced at the
    // dispatch level. Nothing solved, nothing to report.
    if !solved {
        return None;
    }

    // Compute final fitness
    let (fitness, rmse) = evaluate_odometry_ctx(
        source_depth,
        target_depth,
        intrinsics,
        width,
        height,
        &transformation,
        options.max_distance,
        group,
    );

    // The pyramid loop above is best-effort: each scale returns `None` on
    // failure and the previous transform is kept. If *every* scale failed, the
    // transformation handed on is the identity - not because the camera did not
    // move, but because nothing was ever estimated. That is exactly the shape
    // of failure this crate has been removing: `compute_hybrid` used to return
    // `Some` with the identity and a fabricated `fitness: 0.0`, and `fitness`
    // is also `0.0` here when the whole pyramid failed, so a caller reading the
    // score alone could not tell the two apart. Returning the identity *as a
    // success* is the wrong half of the answer either way.
    //
    // Measured: a source frame with valid depth against a target frame with none
    // returned `Some(OdometryResult { transformation: identity,
    // fitness: 0.0, inlier_rmse: 0.0 })` - a "result" in which the camera did
    // not move, nothing was matched, and the RMSE of an empty match set is
    // reported as a perfect 0.0. The honest signal is the one the signature
    // already has: `None`, matching `compute_intensity` and `compute_hybrid`.
    if fitness <= 0.0 {
        return None;
    }

    Some(OdometryResult {
        transformation,
        fitness,
        inlier_rmse: rmse,
    })
}

/// One scale of [`compute_point_to_plane_ctx`] on the GPU, or `None` if it has too
/// few points or the GPU fails.
fn compute_point_to_plane_gpu(
    gpu: &GpuContext,
    source_depth: &[f32],
    target_depth: &[f32],
    k: &crate::tsdf::CameraIntrinsics,
    init_transform: &Matrix4<f32>,
    max_distance: f32,
) -> Option<OdometryResult> {
    // The kernel cannot tell that a slice is shorter than the frame.
    let pixels = k.width as usize * k.height as usize;
    if pixels == 0 || source_depth.len() < pixels || target_depth.len() < pixels {
        return None;
    }
    let (transformation, fitness, inlier_rmse) =
        cv_hal::gpu_kernels::odometry_gpu::compute_odometry(
            gpu,
            source_depth,
            target_depth,
            None,
            None,
            &[k.fx, k.fy, k.cx, k.cy],
            k.width,
            k.height,
            init_transform,
            max_distance,
        )
        .ok()?;
    Some(OdometryResult {
        transformation,
        fitness,
        inlier_rmse,
    })
}

/// The normal equations over the pixels of a frame.
struct Sums {
    ata: Matrix6<f64>,
    atb: Vector6<f64>,
    /// Sum of the squared residuals, each no larger than the square of its limit.
    cost: f64,
    /// Points with a partner within the limit.
    matched: usize,
    /// Points that fall on the target image where it has a value.
    seen: usize,
}

impl Sums {
    fn zero() -> Self {
        Self {
            ata: Matrix6::zeros(),
            atb: Vector6::zeros(),
            cost: 0.0,
            matched: 0,
            seen: 0,
        }
    }

    fn add(&mut self, jacobian: Vector6<f32>, residual: f32) {
        let jacobian = jacobian.cast::<f64>();
        let residual = f64::from(residual);
        self.ata += jacobian * jacobian.transpose();
        self.atb += jacobian * residual;
        self.cost += residual * residual;
    }

    fn mean_cost(&self) -> f64 {
        self.cost / self.seen.max(1) as f64
    }
}

/// Calls `pixel` with every source point, moved by `pose` into the target camera,
/// and its index. The sum is made row by row and then over the rows in order, so
/// it does not depend on the threads.
fn sum_over_points(
    source_depth: &[f32],
    k: &crate::tsdf::CameraIntrinsics,
    (width, height): (usize, usize),
    pose: &Matrix4<f32>,
    group: &RuntimeRunner,
    pixel: impl Fn(&mut Sums, usize, &Point3<f32>) + Sync,
) -> Sums {
    let rows: Vec<Sums> = group.run(|| {
        (0..height)
            .into_par_iter()
            .map(|v| {
                let mut sums = Sums::zero();
                for u in 0..width {
                    let idx = v * width + u;
                    // The slice may be shorter than the declared frame.
                    let Some(&depth) = source_depth.get(idx) else {
                        break;
                    };
                    if depth <= 0.0 {
                        continue;
                    }
                    let point = Point3::new(
                        (u as f32 - k.cx) * depth / k.fx,
                        (v as f32 - k.cy) * depth / k.fy,
                        depth,
                    );
                    pixel(&mut sums, idx, &pose.transform_point(&point));
                }
                sums
            })
            .collect()
    });
    rows.into_iter().fold(Sums::zero(), |a, b| Sums {
        ata: a.ata + b.ata,
        atb: a.atb + b.atb,
        cost: a.cost + b.cost,
        matched: a.matched + b.matched,
        seen: a.seen + b.seen,
    })
}

/// Adds the distance of `p` to the target surface it falls on, if that is within
/// `limit`. The Jacobian is that of `n . (p - q)` for a twist `(t, w)` applied
/// from the left: `(n, p x n)`. Returns whether there was a match.
fn add_point_to_plane(
    sums: &mut Sums,
    p: &Point3<f32>,
    vertex: &Point3<f32>,
    normal: &Vector3<f32>,
    limit: f32,
) -> bool {
    let residual = (p - vertex).dot(normal);
    if residual.abs() > limit {
        sums.cost += f64::from(limit) * f64::from(limit);
        return false;
    }
    let turn = p.coords.cross(normal);
    sums.add(
        Vector6::new(normal.x, normal.y, normal.z, turn.x, turn.y, turn.z),
        residual,
    );
    true
}

/// Point-to-plane odometry (6-DOF: translation + rotation)
#[allow(clippy::too_many_arguments)]
fn compute_point_to_plane_ctx(
    source_depth: &[f32],
    target_depth: &[f32],
    intrinsics: &crate::tsdf::CameraIntrinsics,
    width: usize,
    height: usize,
    init_transform: &Matrix4<f32>,
    limit: f32,
    group: &RuntimeRunner,
) -> Option<OdometryResult> {
    let (vertices, normals) =
        compute_vertex_normal_map_ctx(target_depth, intrinsics, width, height, group);
    let at = |pose: &Matrix4<f32>| {
        let size = (width, height);
        sum_over_points(source_depth, intrinsics, size, pose, group, |sums, _, p| {
            let Some(q) = nearest_pixel(p, intrinsics, width, height) else {
                return;
            };
            if vertices[q].z <= 0.0 || normals[q].norm_squared() < 1e-6 {
                return;
            }
            sums.seen += 1;
            if add_point_to_plane(sums, p, &vertices[q], &normals[q], limit) {
                sums.matched += 1;
            }
        })
    };
    minimise(init_transform, 10, at)
}

/// Levenberg-Marquardt from `start`, where `at` gives the sums at a pose.
///
/// Undamped steps overshoot in directions that the scene hardly determines, such
/// as sliding along a wall, and end in another minimum. A step is taken only if it
/// lowers the mean cost.
fn minimise(
    start: &Matrix4<f32>,
    max_iterations: usize,
    at: impl Fn(&Matrix4<f32>) -> Sums,
) -> Option<OdometryResult> {
    let mut pose = *start;
    let mut sums = at(&pose);
    let mut lambda = 1e-3;
    for _ in 0..max_iterations {
        if sums.matched < 100 {
            return None;
        }
        let mut damped = sums.ata;
        for i in 0..6 {
            damped[(i, i)] += lambda * sums.ata[(i, i)].max(1e-12);
        }
        let Some(step) = damped.cholesky().map(|c| -c.solve(&sums.atb)) else {
            break;
        };
        let trial_pose = exponential_map_se3(&step.cast()) * pose;
        let trial = at(&trial_pose);
        if trial.matched >= 100 && trial.mean_cost() < sums.mean_cost() {
            let gain = 1.0 - trial.mean_cost() / sums.mean_cost();
            pose = trial_pose;
            sums = trial;
            lambda = (lambda / 3.0).max(1e-9);
            if gain < 1e-5 {
                break;
            }
        } else {
            lambda *= 10.0;
            if lambda >= 1e6 {
                break;
            }
        }
    }
    Some(OdometryResult {
        transformation: pose,
        fitness: sums.matched as f32 / sums.seen.max(1) as f32,
        inlier_rmse: sums.mean_cost().sqrt() as f32,
    })
}

/// Exponential map from se(3) to SE(3)
///
/// Maps a 6-vector [tx, ty, tz, rx, ry, rz] to a 4x4 homogeneous transformation
/// matrix using Rodrigues' formula for rotation and the left Jacobian for translation.
pub(crate) fn exponential_map_se3(delta: &Vector6<f32>) -> Matrix4<f32> {
    let omega = Vector3::new(delta[3], delta[4], delta[5]);
    let v = Vector3::new(delta[0], delta[1], delta[2]);

    let theta = omega.norm();

    let rotation = if theta < 1e-6 {
        nalgebra::Matrix3::identity()
    } else {
        let k = omega / theta;
        let k_cross = nalgebra::Matrix3::new(0.0, -k.z, k.y, k.z, 0.0, -k.x, -k.y, k.x, 0.0);
        nalgebra::Matrix3::identity()
            + k_cross * theta.sin()
            + k_cross * k_cross * (1.0 - theta.cos())
    };

    // Proper SE(3) exponential map using left Jacobian
    let translation = if theta < 1e-6 {
        v
    } else {
        let k = omega / theta;
        let k_cross = nalgebra::Matrix3::new(0.0, -k.z, k.y, k.z, 0.0, -k.x, -k.y, k.x, 0.0);
        let k_cross_sq = k_cross * k_cross;
        let left_jacobian = nalgebra::Matrix3::identity()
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

/// Index of the pixel that a point in the camera frame falls on, if it is in
/// front of the camera and in the image.
///
/// Pixel `u` is backprojected through its integer coordinate, so the pixel is
/// the rounded projection. Cutting the fraction off instead sent a point that
/// has not moved to its left or upper neighbour whenever rounding left it at
/// `u - 1e-6`, and all others half a pixel that way on average.
fn nearest_pixel(
    p: &Point3<f32>,
    intrinsics: &crate::tsdf::CameraIntrinsics,
    width: usize,
    height: usize,
) -> Option<usize> {
    if p.z.is_nan() || p.z <= 0.0 {
        return None;
    }
    let u = (p.x * intrinsics.fx / p.z + intrinsics.cx).round();
    let v = (p.y * intrinsics.fy / p.z + intrinsics.cy).round();
    let inside = u >= 0.0 && v >= 0.0 && u < width as f32 && v < height as f32;
    inside.then(|| v as usize * width + u as usize)
}

/// Luminance of an RGB triple, the photometric signal direct alignment uses.
fn luminance(c: &Vector3<u8>) -> f32 {
    0.299 * c.x as f32 + 0.587 * c.y as f32 + 0.114 * c.z as f32
}

/// Bilinear samples of an image and its two gradients at floating coordinates;
/// `None` when the sample would touch outside the image.
fn sample3(
    img: &[f32],
    gx: &[f32],
    gy: &[f32],
    width: usize,
    height: usize,
    x: f32,
    y: f32,
) -> Option<[f32; 3]> {
    if x < 0.0 || y < 0.0 || x > (width - 1) as f32 || y > (height - 1) as f32 {
        return None;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let w = [
        (1.0 - fx) * (1.0 - fy),
        fx * (1.0 - fy),
        (1.0 - fx) * fy,
        fx * fy,
    ];
    let at = [
        y0 * width + x0,
        y0 * width + x1,
        y1 * width + x0,
        y1 * width + x1,
    ];
    Some([img, gx, gy].map(|m| (0..4).map(|i| m[at[i]] * w[i]).sum()))
}

/// Central-difference gradients of a single-channel image.
fn image_gradients(img: &[f32], width: usize, height: usize) -> (Vec<f32>, Vec<f32>) {
    let mut gx = vec![0.0f32; width * height];
    let mut gy = vec![0.0f32; width * height];
    for y in 0..height {
        for x in 0..width {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(width - 1);
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(height - 1);
            gx[y * width + x] = 0.5 * (img[y * width + xp] - img[y * width + xm]);
            gy[y * width + x] = 0.5 * (img[yp * width + x] - img[ym * width + x]);
        }
    }
    (gx, gy)
}

/// Intensity and hybrid odometry: direct image alignment, with or without the
/// distance to the target surface.
///
/// The photometric residual of a source point is the brightness of the target
/// image where the point falls, minus its own, both in `0..=1`. The pixel Jacobian
/// chains the derivative of the projection into the gradient of the target image.
/// With `geometry`, the point-to-plane residual in the unit of the depth is added
/// at the same weight.
///
/// A point whose depth is more than `limit` from the target depth at its pixel is
/// hidden or has moved, and its brightness says nothing.
///
/// Both colours are required: without them this is another problem, and the answer
/// is `None` rather than the solution of a weaker one.
#[allow(clippy::too_many_arguments)]
fn compute_photometric(
    source_depth: &[f32],
    target_depth: &[f32],
    source_color: Option<&[Vector3<u8>]>,
    target_color: Option<&[Vector3<u8>]>,
    intrinsics: &crate::tsdf::CameraIntrinsics,
    width: usize,
    height: usize,
    init_transform: &Matrix4<f32>,
    limit: f32,
    geometry: bool,
    group: &RuntimeRunner,
) -> Option<OdometryResult> {
    let src = source_color?;
    let tgt = target_color?;
    if src.len() < width * height || tgt.len() < width * height {
        return None;
    }
    /// What a hidden point costs, so that no step gains by hiding points.
    const HIDDEN: f64 = 0.1 * 0.1;

    let maps = geometry
        .then(|| compute_vertex_normal_map_ctx(target_depth, intrinsics, width, height, group));
    let brightness = |c: &Vector3<u8>| luminance(c) / 255.0;
    let source_i: Vec<f32> = src.iter().map(brightness).collect();
    let target_i: Vec<f32> = tgt.iter().map(brightness).collect();
    let (gx, gy) = image_gradients(&target_i, width, height);
    let (fx, fy) = (intrinsics.fx, intrinsics.fy);

    let at = |pose: &Matrix4<f32>| {
        let size = (width, height);
        sum_over_points(source_depth, intrinsics, size, pose, group, |sums, i, p| {
            let Some(q) = nearest_pixel(p, intrinsics, width, height) else {
                return;
            };
            let mut matched = false;
            let mut seen = false;
            if let Some((vertices, normals)) = &maps
                && vertices[q].z > 0.0
                && normals[q].norm_squared() > 1e-6
            {
                seen = true;
                matched = add_point_to_plane(sums, p, &vertices[q], &normals[q], limit);
            }
            let there = target_depth.get(q).copied().unwrap_or(0.0);
            if there > 0.0 && (p.z - there).abs() > limit {
                sums.cost += HIDDEN;
                seen = true;
            } else {
                let u = p.x * fx / p.z + intrinsics.cx;
                let v = p.y * fy / p.z + intrinsics.cy;
                if let Some([value, du, dv]) = sample3(&target_i, &gx, &gy, width, height, u, v) {
                    let (du, dv) = (du * fx / p.z, dv * fy / p.z);
                    let slope = Vector3::new(du, dv, -(du * p.x + dv * p.y) / p.z);
                    // d(p)/d(t) = I and d(p)/d(w) = -[p]x for a twist applied from
                    // the left, and a . (w x p) = w . (p x a).
                    let turn = p.coords.cross(&slope);
                    sums.add(
                        Vector6::new(slope.x, slope.y, slope.z, turn.x, turn.y, turn.z),
                        value - source_i[i],
                    );
                    matched = true;
                    seen = true;
                }
            }
            sums.matched += usize::from(matched);
            sums.seen += usize::from(seen);
        })
    };
    minimise(init_transform, 50, at)
}

/// Downsample a colour image the way [`downsample_depth`] shrinks depth: box
/// average over each output pixel's source footprint.
fn downsample_color(
    input: &[Vector3<u8>],
    width: usize,
    height: usize,
    scale: f32,
) -> Vec<Vector3<u8>> {
    let new_width = (width as f32 * scale) as usize;
    let new_height = (height as f32 * scale) as usize;
    if new_width == 0 || new_height == 0 || input.len() < width * height {
        return Vec::new();
    }
    let mut output = vec![Vector3::new(0u8, 0, 0); new_width * new_height];
    let sx = width as f32 / new_width as f32;
    let sy = height as f32 / new_height as f32;
    for y in 0..new_height {
        for x in 0..new_width {
            let x0 = (x as f32 * sx) as usize;
            let x1 = (((x + 1) as f32 * sx) as usize).max(x0 + 1).min(width);
            let y0 = (y as f32 * sy) as usize;
            let y1 = (((y + 1) as f32 * sy) as usize).max(y0 + 1).min(height);
            let (mut r, mut g, mut b, mut n) = (0f32, 0f32, 0f32, 0f32);
            for yy in y0..y1 {
                for xx in x0..x1 {
                    let c = input[yy * width + xx];
                    r += c.x as f32;
                    g += c.y as f32;
                    b += c.z as f32;
                    n += 1.0;
                }
            }
            output[y * new_width + x] = Vector3::new(
                (r / n).round() as u8,
                (g / n).round() as u8,
                (b / n).round() as u8,
            );
        }
    }
    output
}

/// Downsample depth image
#[allow(clippy::needless_range_loop)]
fn downsample_depth(input: &[f32], width: usize, height: usize, scale: f32) -> Vec<f32> {
    let new_width = (width as f32 * scale) as usize;
    let new_height = (height as f32 * scale) as usize;
    let mut output = vec![0.0; new_width * new_height];

    // At coarse pyramid scales the downsampled frame can be empty (and the
    // source frame can be zero-sized); return early so `par_chunks_mut(0)`
    // cannot panic and the `- 1` clamps below cannot underflow.
    if new_width == 0 || new_height == 0 {
        return output;
    }

    output
        .par_chunks_mut(new_width)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..new_width {
                let src_x = (x as f32 / scale) as usize;
                let src_y = (y as f32 / scale) as usize;
                let src_idx = (src_y.min(height.saturating_sub(1))) * width
                    + (src_x.min(width.saturating_sub(1)));
                // `src_idx` is clamped to `width * height`, but the slice may be
                // shorter than that: `compute_rgbd_odometry(&[1.0; 10], &[1.0;
                // 10], .., 64, 64, ..)` indexed element 2048 of a 10-element
                // slice and panicked. The zero-width guard further up does not
                // cover a non-zero frame with a short slice.
                if src_idx >= input.len() {
                    row[x] = 0.0;
                } else {
                    row[x] = input[src_idx];
                }
            }
        });

    output
}

/// Compute vertex and normal maps from depth with explicit context
fn compute_vertex_normal_map_ctx(
    depth: &[f32],
    intrinsics: &crate::tsdf::CameraIntrinsics,
    width: usize,
    height: usize,
    group: &RuntimeRunner,
) -> (Vec<Point3<f32>>, Vec<Vector3<f32>>) {
    let mut vertices = vec![Point3::origin(); width * height];
    let mut normals = vec![Vector3::zeros(); width * height];

    // A zero-dimension frame has no vertices to differentiate, and
    // `par_chunks_mut(0)` panics outright with "chunk_size must not be zero".
    //
    // This is reachable from the public entry point for any frame narrower than
    // 8 pixels: `compute_rgbd_odometry_ctx` runs a four-level pyramid whose
    // coarsest level is `scale = 0.125`, so a 7x7 frame downsamples to
    // `(7*0.125) as usize = 0` columns and every call panicked in a rayon
    // worker. A 1x1 frame and a declared 0x0 frame panic identically. The
    // `length_checks` regression test covers a *short slice*, not a *zero
    // dimension* — the two are different guards.
    if width == 0 || height == 0 {
        return (vertices, normals);
    }

    group.run(|| {
        // Compute vertices in parallel
        vertices.par_iter_mut().enumerate().for_each(|(idx, v)| {
            let x = (idx % width) as f32;
            let y = (idx / width) as f32;
            // A depth slice shorter than width*height used to index past the
            // end here; in a closure that means leaving the vertex at its
            // default rather than aborting the caller.
            let z = depth.get(idx).copied().unwrap_or(0.0);

            if z > 0.0 {
                let vx = (x - intrinsics.cx) * z / intrinsics.fx;
                let vy = (y - intrinsics.cy) * z / intrinsics.fy;
                *v = Point3::new(vx, vy, z);
            }
        });

        // Compute normals using central differences in parallel
        let vertices_ref = &vertices;
        normals
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, row)| {
                if y == 0 || y == height - 1 {
                    return;
                }
                for x in 1..width - 1 {
                    let idx = y * width + x;

                    let left = vertices_ref[idx - 1];
                    let right = vertices_ref[idx + 1];
                    let up = vertices_ref[(y - 1) * width + x];
                    let down = vertices_ref[(y + 1) * width + x];

                    if left.z > 0.0 && right.z > 0.0 && up.z > 0.0 && down.z > 0.0 {
                        let dx = right.coords - left.coords;
                        let dy = down.coords - up.coords;
                        row[x] = dx.cross(&dy).normalize();
                    }
                }
            });
    });

    (vertices, normals)
}

/// Evaluate odometry quality with explicit context
fn evaluate_odometry_ctx(
    source_depth: &[f32],
    target_depth: &[f32],
    intrinsics: &crate::tsdf::CameraIntrinsics,
    width: usize,
    height: usize,
    transformation: &Matrix4<f32>,
    max_distance: f32,
    group: &RuntimeRunner,
) -> (f32, f32) {
    let (total_error, valid_points) = group.run(|| {
        (0..height)
            .into_par_iter()
            .map(|v| {
                let mut local_error = 0.0;
                let mut local_valid = 0;
                for u in 0..width {
                    let idx = v * width + u;
                    // The slices may be shorter than the declared frame.
                    let Some(&depth) = source_depth.get(idx) else {
                        continue;
                    };

                    if depth <= 0.0 {
                        continue;
                    }

                    let x = (u as f32 - intrinsics.cx) * depth / intrinsics.fx;
                    let y = (v as f32 - intrinsics.cy) * depth / intrinsics.fy;
                    let z = depth;
                    let point = Point3::new(x, y, z);

                    let transformed = transformation.transform_point(&point);
                    if let Some(tidx) = nearest_pixel(&transformed, intrinsics, width, height) {
                        let Some(&target_z) = target_depth.get(tidx) else {
                            continue;
                        };

                        if target_z > 0.0 {
                            let error = (transformed.z - target_z).abs();
                            if error <= max_distance {
                                local_error += error * error;
                                local_valid += 1;
                            }
                        }
                    }
                }
                (local_error, local_valid)
            })
            .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    });

    if valid_points == 0 {
        return (0.0, 0.0);
    }

    let rmse = (total_error / valid_points as f32).sqrt();
    // The share of the pixels with valid SOURCE depth, not of all pixels.
    let total_source = source_depth.iter().filter(|&&d| d > 0.0).count() as f32;
    let fitness = if total_source > 0.0 {
        valid_points as f32 / total_source
    } else {
        0.0
    };

    (fitness, rmse)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_downsample_depth_zero_sized_frame() {
        // Empty and zero-sized frames must not panic (previously underflowed
        // on `height - 1` / `par_chunks_mut(0)`).
        assert!(downsample_depth(&[], 0, 0, 0.125).is_empty());
        assert!(downsample_depth(&[1.0, 2.0, 3.0, 4.0], 2, 2, 0.125).is_empty());
    }

    #[test]
    fn test_downsample_depth_basic() {
        // 4x4 frame at scale 0.5 -> 2x2, nearest-neighbour sampling.
        let input: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let out = downsample_depth(&input, 4, 4, 0.5);
        assert_eq!(out, vec![0.0, 2.0, 8.0, 10.0]);
    }

    /// The weights of BT.601 add up to 1; green was 0.589 instead of 0.587.
    #[test]
    fn white_has_full_luminance() {
        assert!((luminance(&Vector3::repeat(255)) - 255.0).abs() < 1e-3);
    }

    #[test]
    fn photometric_methods_do_not_use_the_geometric_gpu_kernel() {
        assert!(geometric_gpu_kernel_applies(OdometryMethod::PointToPlane));
        assert!(!geometric_gpu_kernel_applies(OdometryMethod::Intensity));
        assert!(!geometric_gpu_kernel_applies(OdometryMethod::Hybrid));
    }

    /// A flat plane has one normal, so point-to-plane cannot see a slide along
    /// the plane. Intensity reads the shifted texture and can.
    #[test]
    fn intensity_recovers_a_lateral_slide_point_to_plane_cannot() {
        let (w, h) = (64usize, 48usize);
        let k = crate::tsdf::CameraIntrinsics::new(
            100.0,
            100.0,
            (w as f32 - 1.0) / 2.0,
            (h as f32 - 1.0) / 2.0,
            w as u32,
            h as u32,
        );
        let (dx, dy) = (0.03f32, 0.015f32);
        let texture =
            |x: f32, y: f32| (127.0 + 90.0 * (20.0 * x).sin() * (15.0 * y).cos()).clamp(0.0, 255.0);
        let color = |v: f32| {
            let b = v.round().clamp(0.0, 255.0) as u8;
            Vector3::new(b, b, b)
        };
        let mut sd = vec![1.0f32; w * h];
        let td = vec![1.0f32; w * h];
        let mut sc = vec![Vector3::new(0u8, 0, 0); w * h];
        let mut tc = vec![Vector3::new(0u8, 0, 0); w * h];
        for v in 0..h {
            for u in 0..w {
                let idx = v * w + u;
                let (x, y) = ((u as f32 - k.cx) / k.fx, (v as f32 - k.cy) / k.fy);
                sd[idx] = 1.0;
                sc[idx] = color(texture(x, y));
                tc[idx] = color(texture(x - dx, y - dy));
            }
        }
        let runner = RuntimeRunner::Sync(cv_hal::DeviceId(0));
        let geometric =
            compute_point_to_plane_ctx(&sd, &td, &k, w, h, &Matrix4::identity(), 0.07, &runner)
                .expect("identical depth is a solved geometric problem");
        assert!(
            geometric.transformation[(0, 3)].abs() < 5e-3,
            "point-to-plane on a flat plane must not invent the in-plane slide, got {}",
            geometric.transformation[(0, 3)]
        );
        let photometric = compute_photometric(
            &sd,
            &td,
            Some(&sc),
            Some(&tc),
            &k,
            w,
            h,
            &Matrix4::identity(),
            0.07,
            false,
            &runner,
        )
        .expect("intensity must converge on a textured plane");
        let err = (photometric.transformation[(0, 3)] - dx)
            .abs()
            .max((photometric.transformation[(1, 3)] - dy).abs());
        assert!(
            err < 1e-2,
            "intensity should recover the lateral slide ({dx}, {dy}), got ({}, {}), err {err}",
            photometric.transformation[(0, 3)],
            photometric.transformation[(1, 3)]
        );
    }
}
