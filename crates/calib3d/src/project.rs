//! 3D-to-2D projection functions with optional Jacobian computation
//!
//! This module provides functions to project 3D points to 2D image coordinates
//! using camera intrinsics and extrinsics. Supports optional distortion and
//! Jacobian computation for optimization tasks.

use crate::Result;
use cv_core::{CameraIntrinsics, LensModel, Pose};
use nalgebra::{DMatrix, Matrix2x3, Matrix3, Point2, Point3, Vector3};
use rayon::prelude::*;

/// Options for projection with optional Jacobian computation
#[derive(Debug, Clone, Copy, Default)]
pub struct ProjectPointsOptions {
    /// Compute Jacobian matrices (adds computational cost)
    pub compute_jacobians: bool,
}

/// Result from projection with optional Jacobians
#[derive(Debug, Clone)]
pub struct ProjectPointsResult {
    /// Projected 2D image points
    pub image_points: Vec<Point2<f64>>,

    /// Jacobian w.r.t. rotation vector (3 params) - shape: 2N × 3
    /// Each point contributes 2 rows: [∂u/∂rx ∂u/∂ry ∂u/∂rz; ∂v/∂rx ∂v/∂ry ∂v/∂rz]
    pub jacobian_rotation: Option<DMatrix<f64>>,

    /// Jacobian w.r.t. translation vector (3 params) - shape: 2N × 3
    pub jacobian_translation: Option<DMatrix<f64>>,

    /// Jacobian w.r.t. intrinsics [fx, fy, cx, cy] - shape: 2N × 4
    pub jacobian_intrinsics: Option<DMatrix<f64>>,

    /// Jacobian w.r.t. distortion, one column per coefficient in the order of
    /// `LensModel::coefficients` - shape: 2N × 5 for [k1, k2, p1, p2, k3]
    pub jacobian_distortion: Option<DMatrix<f64>>,
}

/// Project 3D points to 2D without distortion
///
/// This is the simplest projection: camera coordinates -> normalized coordinates -> pixel coordinates.
/// Uses only focal length and principal point from camera intrinsics.
///
/// # Arguments
/// * `object_points` - 3D points in world coordinates
/// * `intrinsics` - Camera intrinsic matrix (focal length, principal point)
/// * `extrinsics` - Camera extrinsic matrix (rotation, translation)
///
/// # Returns
/// Vector of projected 2D points in pixel coordinates
///
/// # Errors
/// Returns error if any point has non-finite coordinates or is behind the camera (depth <= 0)
pub fn project_points(
    object_points: &[Point3<f64>],
    intrinsics: &CameraIntrinsics,
    extrinsics: &Pose,
) -> Result<Vec<Point2<f64>>> {
    object_points
        .par_iter()
        .map(|p| {
            let pc = extrinsics.rotation * p.coords + extrinsics.translation;
            // Documented rejection is depth <= 0, not |z| near zero: a point
            // behind the camera (z = -5) must not project through the pinhole.
            if !pc.iter().all(|v: &f64| v.is_finite()) || pc[2] <= 0.0 {
                return Err(cv_core::Error::AlgorithmError(
                    "project_points encountered non-finite or non-positive depth point".to_string(),
                ));
            }
            Ok(Point2::new(
                intrinsics.fx * (pc[0] / pc[2]) + intrinsics.cx,
                intrinsics.fy * (pc[1] / pc[2]) + intrinsics.cy,
            ))
        })
        .collect()
}

/// Project 3D points to 2D with distortion
///
/// This projection applies lens distortion after normalization.
/// More realistic for real camera models.
///
/// ```
/// use cv_calib3d::project_points_with_distortion;
/// use cv_core::{CameraIntrinsics, FisheyeDistortion, Pose};
/// use nalgebra::Point3;
///
/// let k = CameraIntrinsics::new(300.0, 300.0, 320.0, 240.0, 640, 480);
/// let lens = FisheyeDistortion::none();
/// // 45 degrees off the axis, which an ideal fisheye puts at f * pi / 4.
/// let points = [Point3::new(2.0, 0.0, 2.0)];
/// let pixels = project_points_with_distortion(&points, &k, &Pose::identity(), &lens).unwrap();
/// assert!((pixels[0].x - (320.0 + 300.0 * std::f64::consts::FRAC_PI_4)).abs() < 1e-9);
/// ```
///
/// # Arguments
/// * `object_points` - 3D points in world coordinates
/// * `intrinsics` - Camera intrinsic matrix
/// * `extrinsics` - Camera extrinsic matrix
/// * `distortion` - Any [`LensModel`]: [`cv_core::Distortion`],
///   [`cv_core::ExtendedDistortion`] or [`cv_core::FisheyeDistortion`]
///
/// # Returns
/// Vector of projected 2D points in pixel coordinates with distortion applied
///
/// # Errors
/// Returns error if any point has non-finite coordinates or is behind the camera
pub fn project_points_with_distortion<L: LensModel>(
    object_points: &[Point3<f64>],
    intrinsics: &CameraIntrinsics,
    extrinsics: &Pose,
    distortion: &L,
) -> Result<Vec<Point2<f64>>> {
    object_points
        .par_iter()
        .map(|p| {
            let pc = extrinsics.rotation * p.coords + extrinsics.translation;
            if !pc.iter().all(|v: &f64| v.is_finite()) || pc[2] <= 0.0 {
                return Err(cv_core::Error::AlgorithmError(
                    "project_points_with_distortion encountered non-finite or non-positive depth point"
                        .to_string(),
                ));
            }
            let x = pc[0] / pc[2];
            let y = pc[1] / pc[2];
            let (xd, yd) = distortion.distort(x, y);
            Ok(Point2::new(
                intrinsics.fx * xd + intrinsics.cx,
                intrinsics.fy * yd + intrinsics.cy,
            ))
        })
        .collect()
}

/// Project 3D points to 2D with distortion and optional Jacobian computation
///
/// This is the full projection pipeline with analytical Jacobians for optimization.
/// Used in bundle adjustment, calibration refinement, and covariance estimation.
///
/// # Arguments
/// * `object_points` - 3D points in world coordinates
/// * `intrinsics` - Camera intrinsic matrix
/// * `extrinsics` - Camera extrinsic matrix
/// * `distortion` - Any [`LensModel`]: [`cv_core::Distortion`],
///   [`cv_core::ExtendedDistortion`] or [`cv_core::FisheyeDistortion`]
/// * `options` - Options including whether to compute Jacobians
///
/// # Returns
/// ProjectPointsResult with projected points and optional Jacobian matrices
///
/// # Errors
/// Returns error if any point has non-finite coordinates or is behind the camera
pub fn project_points_with_jacobian<L: LensModel>(
    object_points: &[Point3<f64>],
    intrinsics: &CameraIntrinsics,
    extrinsics: &Pose,
    distortion: &L,
    options: ProjectPointsOptions,
) -> Result<ProjectPointsResult> {
    let n = object_points.len();
    let mut image_points = Vec::with_capacity(n);

    // Initialize Jacobian matrices if requested
    let mut jac_rot = if options.compute_jacobians {
        Some(DMatrix::zeros(2 * n, 3))
    } else {
        None
    };
    let mut jac_trans = if options.compute_jacobians {
        Some(DMatrix::zeros(2 * n, 3))
    } else {
        None
    };
    let mut jac_intr = if options.compute_jacobians {
        Some(DMatrix::zeros(2 * n, 4))
    } else {
        None
    };
    let mut jac_dist = if options.compute_jacobians {
        let coefficients = distortion.coefficients().as_ref().len();
        Some(DMatrix::zeros(2 * n, coefficients))
    } else {
        None
    };

    // Convert rotation matrix to axis-angle for Jacobian computation
    let rvec = if options.compute_jacobians {
        Some(rotation_matrix_to_rodrigues(&extrinsics.rotation_matrix()))
    } else {
        None
    };

    for (i, p_obj) in object_points.iter().enumerate() {
        // Transform to camera coordinates
        let p_cam = extrinsics.rotation * p_obj.coords + extrinsics.translation;

        if !p_cam.iter().all(|v| v.is_finite()) || p_cam[2] <= 0.0 {
            return Err(cv_core::Error::AlgorithmError(
                "Projection encountered non-finite or non-positive depth point".to_string(),
            ));
        }

        // Normalized image coordinates
        let x = p_cam[0] / p_cam[2];
        let y = p_cam[1] / p_cam[2];

        // Apply distortion
        let (xd, yd) = distortion.distort(x, y);

        // Project to pixel coordinates
        let u = intrinsics.fx * xd + intrinsics.cx;
        let v = intrinsics.fy * yd + intrinsics.cy;
        image_points.push(Point2::new(u, v));

        // Compute Jacobians if requested
        if let (Some(jr), Some(jt), Some(jk), Some(jd), Some(rv)) = (
            &mut jac_rot,
            &mut jac_trans,
            &mut jac_intr,
            &mut jac_dist,
            &rvec,
        ) {
            // Chain rule: ∂pixel/∂params = ∂pixel/∂distorted × ∂distorted/∂normalized × ∂normalized/∂camera × ∂camera/∂params
            compute_projection_jacobians(
                i, p_obj, &p_cam, x, y, xd, yd, intrinsics, extrinsics, distortion, rv, jr, jt, jk,
                jd,
            )?;
        }
    }

    Ok(ProjectPointsResult {
        image_points,
        jacobian_rotation: jac_rot,
        jacobian_translation: jac_trans,
        jacobian_intrinsics: jac_intr,
        jacobian_distortion: jac_dist,
    })
}

/// Convert rotation matrix to Rodrigues axis-angle representation.
///
/// Goes through a unit quaternion (Shepperd's method), which is stable over
/// the whole range. The direct formula `theta / (2 sin theta) * (R - R^T)^vee`
/// divides by `sin theta`, and near `theta = pi` both factors vanish, so the
/// axis came out as noise: the rotation Jacobian built from it was off by
/// 2.1e8 at theta = pi (axis (1, 2, 3)) and 5.3e5 at pi - 1e-7.
fn rotation_matrix_to_rodrigues(r: &Matrix3<f64>) -> Vector3<f64> {
    let rotation = nalgebra::Rotation3::from_matrix_unchecked(*r);
    nalgebra::UnitQuaternion::from_rotation_matrix(&rotation).scaled_axis()
}

/// The left Jacobian `J` of the rotation group at `rvec`.
///
/// The derivative of `exp(rvec) p` by `rvec` is `-[exp(rvec) p]x J`.
pub(crate) fn rotation_vector_jacobian(rvec: &Vector3<f64>) -> Matrix3<f64> {
    let theta2 = rvec.norm_squared();
    let theta = theta2.sqrt();
    // (1 - cos t) / t^2 and (t - sin t) / t^3, by series where they cancel.
    let (a, b) = if theta < 1e-2 {
        (
            0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0,
            1.0 / 6.0 - theta2 / 120.0 + theta2 * theta2 / 5040.0,
        )
    } else {
        (
            (1.0 - theta.cos()) / theta2,
            (theta - theta.sin()) / (theta2 * theta),
        )
    };
    let r = rvec.cross_matrix();
    Matrix3::identity() + r * a + r * r * b
}

/// Derivative of the pixel by the camera-frame point `pc`, whose normalised
/// coordinates are `(x, y)`.
#[inline]
pub(crate) fn camera_point_jacobian<L: LensModel>(
    intrinsics: &CameraIntrinsics,
    lens: &L,
    pc: &Vector3<f64>,
    x: f64,
    y: f64,
) -> Matrix2x3<f64> {
    let [[xx, xy], [yx, yy]] = lens.point_jacobian(x, y);
    let (fx, fy) = (intrinsics.fx / pc.z, intrinsics.fy / pc.z);
    Matrix2x3::new(
        fx * xx,
        fx * xy,
        -fx * (xx * x + xy * y),
        fy * yx,
        fy * yy,
        -fy * (yx * x + yy * y),
    )
}

/// Compute all projection Jacobians for a single point
#[allow(clippy::too_many_arguments)]
pub fn compute_projection_jacobians<L: LensModel>(
    point_idx: usize,
    p_obj: &Point3<f64>,
    p_cam: &Vector3<f64>,
    x: f64,
    y: f64,
    xd: f64,
    yd: f64,
    intrinsics: &CameraIntrinsics,
    extrinsics: &Pose,
    distortion: &L,
    rvec: &Vector3<f64>,
    jac_rot: &mut DMatrix<f64>,
    jac_trans: &mut DMatrix<f64>,
    jac_intr: &mut DMatrix<f64>,
    jac_dist: &mut DMatrix<f64>,
) -> cv_core::Result<()> {
    let row = 2 * point_idx;
    let by_point = camera_point_jacobian(intrinsics, distortion, p_cam, x, y);
    let rotated = extrinsics.rotation * p_obj.coords;
    let by_rotation = by_point * -rotated.cross_matrix() * rotation_vector_jacobian(rvec);
    for i in 0..2 {
        for k in 0..3 {
            jac_rot[(row + i, k)] = by_rotation[(i, k)];
            jac_trans[(row + i, k)] = by_point[(i, k)];
        }
    }

    // Jacobian w.r.t. intrinsics [fx, fy, cx, cy]
    jac_intr[(row, 0)] = xd; // ∂u/∂fx
    jac_intr[(row, 1)] = 0.0; // ∂u/∂fy
    jac_intr[(row, 2)] = 1.0; // ∂u/∂cx
    jac_intr[(row, 3)] = 0.0; // ∂u/∂cy

    jac_intr[(row + 1, 0)] = 0.0; // ∂v/∂fx
    jac_intr[(row + 1, 1)] = yd; // ∂v/∂fy
    jac_intr[(row + 1, 2)] = 0.0; // ∂v/∂cx
    jac_intr[(row + 1, 3)] = 1.0; // ∂v/∂cy

    // Jacobian w.r.t. distortion, one column per coefficient
    let mut by_lens = vec![[0.0; 2]; jac_dist.ncols()];
    distortion.coefficient_jacobian(x, y, &mut by_lens);
    for (k, [dx, dy]) in by_lens.iter().enumerate() {
        jac_dist[(row, k)] = intrinsics.fx * dx;
        jac_dist[(row + 1, k)] = intrinsics.fy * dy;
    }
    Ok(())
}
