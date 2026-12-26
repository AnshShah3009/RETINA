use crate::Result;
use cv_core::{CameraIntrinsics, CameraModel, LensModel, Pose};
use nalgebra::{Matrix3, Matrix3x4, Matrix4, Point2, Point3, Vector3, Vector4};
use rayon::prelude::*;

/// Linear triangulation from two views.
///
/// Reconstructs 3D points from corresponding 2D points in two camera views
/// using the DLT (Direct Linear Transform) method with SVD.
///
/// # Arguments
/// * `p1` - First camera projection matrix (3x4)
/// * `p2` - Second camera projection matrix (3x4)
/// * `pts1` - Corresponding 2D points in first view
/// * `pts2` - Corresponding 2D points in second view
///
/// # Returns
/// The points, each NaN if it is at infinity, or an error for lists of different
/// lengths and for numbers that are not finite.
pub fn triangulate_points(
    p1: &Matrix3x4<f64>,
    p2: &Matrix3x4<f64>,
    pts1: &[Point2<f64>],
    pts2: &[Point2<f64>],
) -> Result<Vec<Point3<f64>>> {
    if pts1.len() != pts2.len() {
        return Err(cv_core::Error::AlgorithmError(
            "triangulate_points requires equal point counts".to_string(),
        ));
    }

    // A NaN here is a mistake of the caller, unlike the NaN returned for a point
    // at infinity.
    for (i, (a, b)) in pts1.iter().zip(pts2.iter()).enumerate() {
        if [a.x, a.y, b.x, b.y].iter().any(|v| !v.is_finite()) {
            return Err(cv_core::Error::InvalidInput(format!(
                "triangulate_points: correspondence {i} is not finite \
                 ({}, {}, {}, {})",
                a.x, a.y, b.x, b.y
            )));
        }
    }
    for (name, m) in [("p1", p1), ("p2", p2)] {
        if m.iter().any(|v| !v.is_finite()) {
            return Err(cv_core::Error::InvalidInput(format!(
                "triangulate_points: projection matrix {name} is not finite"
            )));
        }
    }

    let triangulate = |(a, b): (&Point2<f64>, &Point2<f64>)| {
        let mut m = Matrix4::<f64>::zeros();
        for c in 0..4 {
            m[(0, c)] = a.x * p1[(2, c)] - p1[(0, c)];
            m[(1, c)] = a.y * p1[(2, c)] - p1[(1, c)];
            m[(2, c)] = b.x * p2[(2, c)] - p2[(0, c)];
            m[(3, c)] = b.y * p2[(2, c)] - p2[(1, c)];
        }
        let v = null_vector(m);
        let point = Point3::from(v.xyz() / v.w);
        // A point at infinity becomes NaN rather than a fake origin that would
        // poison downstream cheirality voting.
        let known = v.w.abs() >= 1e-12 && point.iter().all(|v| v.is_finite());
        if known { point } else { [f64::NAN; 3].into() }
    };
    Ok(if pts1.len() < PARALLEL_POINTS {
        pts1.iter().zip(pts2).map(triangulate).collect()
    } else {
        pts1.par_iter()
            .zip(pts2)
            .with_min_len(PARALLEL_POINTS / 4)
            .map(triangulate)
            .collect()
    })
}

/// The unit vector that `a` shortens most: the last right singular vector.
///
/// Turns pairs of columns until all are at right angles (one-sided Jacobi, as
/// OpenCV does), which takes a third of the time of `svd` for a matrix this small.
fn null_vector(mut a: Matrix4<f64>) -> Vector4<f64> {
    let mut v = Matrix4::identity();
    // Only a bound: the angles go to 90 degrees quadratically.
    for _ in 0..30 {
        let mut turned = false;
        for (i, j) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
            let (x, y) = (a.column(i), a.column(j));
            let (xx, yy, xy) = (x.norm_squared(), y.norm_squared(), x.dot(&y));
            if xy.abs() <= 4.0 * f64::EPSILON * (xx * yy).sqrt() {
                continue;
            }
            turned = true;
            let half = (yy - xx) / (2.0 * xy);
            let tan = half.signum() / (half.abs() + (1.0 + half * half).sqrt());
            let cos = 1.0 / (1.0 + tan * tan).sqrt();
            let sin = tan * cos;
            for m in [&mut a, &mut v] {
                for row in 0..4 {
                    let (x, y) = (m[(row, i)], m[(row, j)]);
                    m[(row, i)] = cos * x - sin * y;
                    m[(row, j)] = sin * x + cos * y;
                }
            }
        }
        if !turned {
            break;
        }
    }
    let lengths = Vector4::from_fn(|i, _| a.column(i).norm_squared());
    v.column(lengths.imin()).into_owned()
}

/// Fewer points than this are not worth the hand-over to other threads.
const PARALLEL_POINTS: usize = 1024;

/// The motion between two cameras from their essential matrix `E ~ [t]x R` and
/// matched pixels, as `cv2.recoverPose` finds it.
///
/// Four motions belong to an essential matrix. The one that puts most points in
/// front of both cameras is returned: the pose of the second camera relative to
/// the first, with a translation of length one. The scale and the sign of
/// `essential` do not matter.
///
/// # Errors
/// Fewer than five points, lists of different lengths, a singular camera
/// matrix, a matrix that is not finite or far from every `[t]x R`, or no motion
/// with at least half of the points in front of both cameras.
///
/// ```
/// use cv_calib3d::{project_points, recover_pose_from_essential};
/// use cv_core::{CameraIntrinsics, Pose};
/// use nalgebra::{Matrix3, Point3, Vector3};
///
/// let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
/// let first = Pose::new(Matrix3::identity(), Vector3::zeros());
/// let second = Pose::new(Matrix3::identity(), Vector3::new(-0.6, 0.0, 0.8));
/// let points: Vec<_> =
///     (0..9).map(|i| Point3::new((i % 3) as f64, (i / 3) as f64, 4.0 + (i % 2) as f64)).collect();
/// let a = project_points(&points, &k, &first).unwrap();
/// let b = project_points(&points, &k, &second).unwrap();
///
/// let essential = 7.0 * second.translation.cross_matrix();
/// let pose = recover_pose_from_essential(&essential, &a, &b, &k).unwrap();
/// assert!((pose.translation - second.translation).norm() < 1e-9);
/// ```
pub fn recover_pose_from_essential(
    essential: &Matrix3<f64>,
    pts1: &[Point2<f64>],
    pts2: &[Point2<f64>],
    intrinsics: &CameraIntrinsics,
) -> Result<Pose> {
    if pts1.len() != pts2.len() || pts1.len() < 5 {
        return Err(cv_core::Error::AlgorithmError(
            "recover_pose_from_essential needs >=5 paired points".to_string(),
        ));
    }
    // Identity for a camera without a focal length would quietly change what
    // "in front" means.
    let k_inv = intrinsics.try_inverse_matrix().ok_or_else(|| {
        cv_core::Error::InvalidInput(format!(
            "recover_pose_from_essential: intrinsics are singular (fx={}, fy={})",
            intrinsics.fx, intrinsics.fy
        ))
    })?;
    let (rotations, t) = decompose_essential(essential)?;

    // Counted together for `t` and `-t`, which turns the signs of both depths.
    let motions = rotations.map(|r| {
        let count = |(a, b): (&Point2<f64>, &Point2<f64>)| {
            let a = r * (k_inv * a.to_homogeneous());
            let b = k_inv * b.to_homogeneous();
            let (first, second) = depth_signs(&a, &b, &t);
            [
                usize::from(first > 0.0 && second > 0.0),
                usize::from(first < 0.0 && second < 0.0),
            ]
        };
        let sum = |x: [usize; 2], y: [usize; 2]| [x[0] + y[0], x[1] + y[1]];
        let in_front = pts1
            .par_iter()
            .zip(pts2)
            .with_min_len(PARALLEL_POINTS)
            .map(count)
            .reduce(|| [0; 2], sum);
        [(in_front[0], r, t), (in_front[1], r, -t)]
    });
    // The first of the best, so that a tie does not depend on anything else.
    let mut best = motions[0][0];
    for motion in motions.into_iter().flatten() {
        if motion.0 > best.0 {
            best = motion;
        }
    }
    let (in_front, r, t) = best;
    let wanted = pts1.len() / 2;
    if in_front < wanted {
        return Err(cv_core::Error::AlgorithmError(format!(
            "none of the four motions of the essential matrix puts {wanted} points in front of \
             both cameras"
        )));
    }
    Ok(Pose::new(r, t))
}

/// The two rotations and the direction `t` with `E ~ [t]x R` and `E ~ [-t]x R`.
///
/// `E = U diag(s, s, 0) V^T`. With `W` a quarter turn about the third axis,
/// `[u3]x U = U W diag(1, 1, 0)`, so `t` is the third column of `U`, and `R` is
/// `U W V^T` or `U W^T V^T`. The second is the first turned by half a turn about
/// `t`. See Hartley and Zisserman, "Multiple View Geometry", section 9.6.2.
fn decompose_essential(essential: &Matrix3<f64>) -> Result<([Matrix3<f64>; 2], Vector3<f64>)> {
    let invalid = || {
        cv_core::Error::InvalidInput(
            "the input is not an essential matrix: it is far from every [t]x R".into(),
        )
    };
    // The scale is arbitrary. Take the largest element out first, whose square
    // may overflow. `svd` does not return on a NaN.
    let largest = essential.amax();
    if !(largest > 0.0 && essential.iter().all(|v| v.is_finite())) {
        return Err(invalid());
    }
    let svd = (essential / largest).svd(true, true);
    let (Some(u), Some(v_t)) = (svd.u, svd.v_t) else {
        return Err(invalid());
    };
    // An estimate has singular values that are not quite `(s, s, 0)`. But where
    // they are far from it, as those of a matrix of rank one or of a rotation,
    // the decomposition means nothing.
    let s = svd.singular_values.normalize() * std::f64::consts::SQRT_2;
    if (s - Vector3::new(1.0, 1.0, 0.0)).norm() > 0.5 * std::f64::consts::SQRT_2 {
        return Err(invalid());
    }
    let w = Matrix3::new(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    // `-E` is the same essential matrix, which gives the sign to spare.
    let proper = |r: Matrix3<f64>| r * r.determinant().signum();
    let rotations = [proper(u * w * v_t), proper(u * w.transpose() * v_t)];
    Ok((rotations, u.column(2).into_owned()))
}

/// Numbers with the signs of the depths `x` and `y` that bring `x a + t` and
/// `y b` closest to each other. `a` and `b` are the directions to a point from
/// the two cameras, both in the axes of the second one.
fn depth_signs(a: &Vector3<f64>, b: &Vector3<f64>, t: &Vector3<f64>) -> (f64, f64) {
    let (ab, at, bt) = (a.dot(b), a.dot(t), b.dot(t));
    (ab * bt - b.dot(b) * at, a.dot(a) * bt - ab * at)
}

/// Linear Triangulation using the Direct Linear Transform (DLT) method.
pub struct Triangulator;

impl Triangulator {
    /// Triangulate a 3D point from two 2D observations and camera projection matrices.
    /// Observations should be in normalized camera coordinates (or pixel coordinates if P includes K).
    pub fn triangulate_linear(
        p1: &Matrix3x4<f64>,
        p2: &Matrix3x4<f64>,
        pt1: &[f64; 2],
        pt2: &[f64; 2],
    ) -> crate::Result<Vector3<f64>> {
        // `SVD::new` below does not return on non-finite input (its
        // convergence test is a comparison, and every comparison against NaN
        // is false): one NaN coordinate - or a NaN pose handed to
        // `triangulate_points` - hung this call. Same guard as the free
        // `triangulate_points` above.
        if pt1.iter().chain(pt2.iter()).any(|v| !v.is_finite())
            || p1.iter().chain(p2.iter()).any(|v| !v.is_finite())
        {
            return Err(cv_core::Error::InvalidInput(
                "triangulate_linear: non-finite observation or projection matrix".into(),
            ));
        }
        let mut a = Matrix4::zeros();

        // Observation 1: u1 = (P1_1 * X) / (P1_3 * X), v1 = (P1_2 * X) / (P1_3 * X)
        // -> u1 * (P1_3 * X) - P1_1 * X = 0
        // -> v1 * (P1_3 * X) - P1_2 * X = 0
        for j in 0..4 {
            a[(0, j)] = pt1[0] * p1[(2, j)] - p1[(0, j)];
            a[(1, j)] = pt1[1] * p1[(2, j)] - p1[(1, j)];
            a[(2, j)] = pt2[0] * p2[(2, j)] - p2[(0, j)];
            a[(3, j)] = pt2[1] * p2[(2, j)] - p2[(1, j)];
        }

        let svd = nalgebra::SVD::new(a, false, true);
        let v_t = svd
            .v_t
            .ok_or_else(|| cv_core::Error::AlgorithmError("SVD failed to compute V_t".into()))?;

        // Check for degeneracy: the smallest singular value should be significantly smaller than the second smallest
        if svd.singular_values[3] > 0.1 * svd.singular_values[2] {
            return Err(cv_core::Error::AlgorithmError(
                "Degenerate triangulation configuration".into(),
            ));
        }

        let x_h = v_t.row(3); // Last row of V^T

        if x_h[3].abs() < 1e-9 {
            return Err(cv_core::Error::AlgorithmError(
                "Point at infinity or degenerate".into(),
            ));
        }

        Ok(Vector3::new(
            x_h[0] / x_h[3],
            x_h[1] / x_h[3],
            x_h[2] / x_h[3],
        ))
    }

    /// Triangulate multiple points.
    pub fn triangulate_points(
        pose1: &Pose,
        pose2: &Pose,
        pts1: &[[f64; 2]],
        pts2: &[[f64; 2]],
    ) -> Vec<crate::Result<Vector3<f64>>> {
        // Construct projection matrices P = [R | t]
        // Assuming normalized camera coordinates (K = I)
        let p1 = pose1.matrix().fixed_view::<3, 4>(0, 0).into_owned();
        let p2 = pose2.matrix().fixed_view::<3, 4>(0, 0).into_owned();

        pts1.iter()
            .zip(pts2.iter())
            .map(|(pt1, pt2)| Self::triangulate_linear(&p1, &p2, pt1, pt2))
            .collect()
    }

    /// Estimate camera pose using iterative Levenberg-Marquardt refinement.
    /// Returns the refined Pose given an initial guess, 3D points, 2D projections, and camera intrinsics.
    ///
    /// The pose is perturbed as `R' = exp(w) R`, `t' = t + dt`; see
    /// [`Self::pnp_point_jacobian`] for the Jacobian of one residual.
    pub fn refine_pnp<L: LensModel>(
        initial_pose: &Pose,
        object_points: &[Vector3<f64>],
        image_points: &[[f64; 2]],
        model: &cv_core::PinholeModel<L>,
        max_iters: usize,
    ) -> Pose {
        let mut current_pose = *initial_pose;
        let mut lambda = 0.001;

        let n = object_points.len();

        for _ in 0..max_iters {
            let mut jtj = nalgebra::Matrix6::<f64>::zeros();
            let mut jtr = nalgebra::Vector6::<f64>::zeros();
            // Points behind the camera, and the error of the others.
            let mut current_err = (0, 0.0);

            let rot = current_pose.rotation;
            let t = current_pose.translation;

            for i in 0..n {
                let p_w = object_points[i];
                let p_c = rot * p_w + t; // Point in camera frame

                // A point behind the camera has no pixel, and no slope
                if p_c.z <= 1e-6 {
                    current_err.0 += 1;
                    continue;
                }

                let uv = model.project(&Point3::from(p_c));
                let r =
                    nalgebra::Vector2::new(uv.x - image_points[i][0], uv.y - image_points[i][1]);
                current_err.1 += r.norm_squared();

                let j = Self::pnp_point_jacobian(model, &rot, &t, &p_w);
                jtj += j.transpose() * j;
                jtr += j.transpose() * r;
            }

            let mut lhs = jtj;
            for k in 0..6 {
                lhs[(k, k)] *= 1.0 + lambda;
            }

            // Levenberg-Marquardt step: (J^T J + lambda diag) delta = -J^T r.
            if let Some(delta) = lhs.lu().solve(&(-jtr)) {
                let omega = Vector3::new(delta[0], delta[1], delta[2]);
                let dt = Vector3::new(delta[3], delta[4], delta[5]);

                let d_rot = nalgebra::Rotation3::new(omega);
                let next_rot = d_rot * current_pose.rotation.to_rotation_matrix();
                let next_t = current_pose.translation + dt;
                let next_pose = Pose::new(next_rot.into_inner(), next_t);

                // Simple check for improvement. Fewer points behind the camera
                // come first: a step must not lower the error by moving points
                // there.
                let mut next_err = (0, 0.0);
                for i in 0..n {
                    let p_c = next_pose.rotation * object_points[i] + next_pose.translation;
                    if p_c.z > 1e-6 {
                        let uv = model.project(&Point3::from(p_c));
                        next_err.1 += (uv.x - image_points[i][0]).powi(2)
                            + (uv.y - image_points[i][1]).powi(2);
                    } else {
                        next_err.0 += 1;
                    }
                }

                if next_err < current_err {
                    current_pose = next_pose;
                    lambda /= 10.0;
                    if delta.norm() < 1e-8 {
                        break;
                    }
                } else {
                    lambda *= 10.0;
                }
            } else {
                break;
            }
        }
        current_pose
    }

    /// Jacobian of the reprojection residual `project(R X + t) - x` of one
    /// point with respect to `(w, dt)`, for the perturbation `R' = exp(w) R`,
    /// `t' = t + dt` used by [`Self::refine_pnp`].
    ///
    /// The camera-frame point moves by `w x (R X) + dt`, so the rotation block
    /// is `J_proj * (-[R X]x)`. It used `-[R X + t]x`, the camera-frame point,
    /// which is the derivative of a different perturbation (one that also
    /// rotates `t`) and is wrong whenever `t != 0`: from 37 px RMS with the
    /// camera 6 units away, four iterations reached 1.1e-2 px instead of
    /// converging. `J_proj` includes the distortion.
    fn pnp_point_jacobian<L: LensModel>(
        model: &cv_core::PinholeModel<L>,
        rot: &nalgebra::UnitQuaternion<f64>,
        t: &Vector3<f64>,
        p_w: &Vector3<f64>,
    ) -> nalgebra::Matrix2x6<f64> {
        let rotated = rot * p_w;
        let p_c = rotated + t;
        let j_proj = crate::project::camera_point_jacobian(
            &model.intrinsics,
            &model.distortion,
            &p_c,
            p_c.x / p_c.z,
            p_c.y / p_c.z,
        );

        // d(p_c)/dw = -[R X]x, d(p_c)/dt = I.
        let neg_skew = nalgebra::Matrix3::new(
            0.0, rotated.z, -rotated.y, -rotated.z, 0.0, rotated.x, rotated.y, -rotated.x, 0.0,
        );
        let mut j = nalgebra::Matrix2x6::zeros();
        j.fixed_view_mut::<2, 3>(0, 0)
            .copy_from(&(j_proj * neg_skew));
        j.fixed_view_mut::<2, 3>(0, 3).copy_from(&j_proj);
        j
    }
    /// Refine a 3D point estimate using non-linear least squares (Gauss-Newton).
    pub fn refine_triangulation(
        projection_matrices: &[Matrix3x4<f64>],
        observations: &[[f64; 2]],
        initial_point: Vector3<f64>,
        max_iters: usize,
    ) -> Vector3<f64> {
        let mut p = initial_point;
        let mut lambda = 0.001; // Levenberg-Marquardt

        for _ in 0..max_iters {
            let mut jtj = Matrix3::<f64>::zeros();
            let mut jtr = Vector3::<f64>::zeros();
            let mut current_err = 0.0;

            for (i, p_mat) in projection_matrices.iter().enumerate() {
                let obs = observations[i];

                // Project point: x = PX
                let x_h = p_mat * p.insert_row(3, 1.0);
                let z_inv = 1.0 / x_h.z;
                let u = x_h.x * z_inv;
                let v = x_h.y * z_inv;

                let du = u - obs[0];
                let dv = v - obs[1];
                current_err += du * du + dv * dv;

                // Jacobian d(u,v) / d(X,Y,Z)
                // u = (p00*X + p01*Y + p02*Z + p03) / (p20*X + p21*Y + p22*Z + p23)
                // du/dX = (p00 * x_h.z - x_h.x * p20) / (x_h.z^2)
                let mut j = nalgebra::Matrix2x3::zeros();
                for k in 0..3 {
                    j[(0, k)] = (p_mat[(0, k)] * x_h.z - x_h.x * p_mat[(2, k)]) * (z_inv * z_inv);
                    j[(1, k)] = (p_mat[(1, k)] * x_h.z - x_h.y * p_mat[(2, k)]) * (z_inv * z_inv);
                }

                jtj += j.transpose() * j;
                jtr += j.transpose() * nalgebra::Vector2::new(du, dv);
            }

            // Solve (J^T J + lambda*I) * delta = J^T r
            let mut lhs = jtj;
            for i in 0..3 {
                lhs[(i, i)] *= 1.0 + lambda;
            }

            if let Some(delta) = lhs.lu().solve(&jtr) {
                let next_p = p - delta;

                // Check if error improved
                let mut next_err = 0.0;
                for (i, p_mat) in projection_matrices.iter().enumerate() {
                    let obs = observations[i];
                    let x_h = p_mat * next_p.insert_row(3, 1.0);
                    let z_inv = 1.0 / x_h.z;
                    let du = x_h.x * z_inv - obs[0];
                    let dv = x_h.y * z_inv - obs[1];
                    next_err += du * du + dv * dv;
                }

                if next_err < current_err {
                    p = next_p;
                    lambda /= 10.0;
                    if delta.norm() < 1e-8 {
                        break;
                    }
                } else {
                    lambda *= 10.0;
                }
            } else {
                break;
            }
        }
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Matrix3x4;

    /// `null_vector` shortens the vector exactly as far as the smallest singular
    /// value of `svd`, for columns of different size and for matrices of any
    /// rank.
    #[test]
    fn null_vector_reaches_the_smallest_singular_value() {
        let mut state = 1_u64;
        let mut random = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 30) as f64 - 1.0
        };
        for case in 0..2000 {
            let rank = case % 5;
            let rows = Matrix4::from_fn(|_, k| if k < rank { random() } else { 0.0 });
            let sizes = Matrix4::from_diagonal(&Vector4::new(500.0, 1.0, 1e-3, 1e4));
            let noise = 1e-6 * f64::from(case as u32 % 2);
            let a = rows * Matrix4::from_fn(|_, _| random()) * sizes
                + Matrix4::from_fn(|_, _| noise * random());
            let v = null_vector(a);
            assert!((v.norm() - 1.0).abs() < 1e-14, "case {case}");
            let smallest = a.svd(false, false).singular_values[3];
            let off = ((a * v).norm() - smallest).abs();
            assert!(off <= 1e-14 * a.norm(), "case {case}: off by {off}");
        }
    }

    /// The analytic Jacobian of `refine_pnp` equals central differences of
    /// the residual under its own perturbation `R' = exp(w) R`, `t' = t + dt`,
    /// with a distorted camera far from the origin. The camera-frame point
    /// used in place of `R X` (the old rotation block) is off by more than half
    /// the Jacobian's largest entry here.
    #[test]
    fn pnp_jacobian_matches_finite_differences() {
        let model = cv_core::PinholeModel::new(
            CameraIntrinsics::new(800.0, 790.0, 320.0, 240.0, 640, 480),
            cv_core::Distortion::new(-0.2, 0.05, 0.001, -0.002, 0.0),
        );
        let rot = nalgebra::UnitQuaternion::from_euler_angles(0.1, -0.2, 0.05);
        let t = Vector3::new(0.4, -0.3, 6.0);
        let p_w = Vector3::new(0.7, -0.5, 0.3);

        let residual = |w: Vector3<f64>, dt: Vector3<f64>| {
            let r = nalgebra::UnitQuaternion::from_scaled_axis(w) * rot;
            let q = model.project(&Point3::from(r * p_w + t + dt));
            nalgebra::Vector2::new(q.x, q.y)
        };
        let h = 1e-6;
        let mut fd = nalgebra::Matrix2x6::<f64>::zeros();
        for k in 0..6 {
            let mut e = nalgebra::Vector6::<f64>::zeros();
            e[k] = h;
            let split = |v: nalgebra::Vector6<f64>| {
                (
                    Vector3::new(v[0], v[1], v[2]),
                    Vector3::new(v[3], v[4], v[5]),
                )
            };
            let (wp, tp) = split(e);
            let (wm, tm) = split(-e);
            fd.set_column(k, &((residual(wp, tp) - residual(wm, tm)) / (2.0 * h)));
        }

        let analytic = Triangulator::pnp_point_jacobian(&model, &rot, &t, &p_w);
        let scale = fd.amax();
        assert!(
            (analytic - fd).amax() < 1e-5 * scale,
            "analytic {analytic} vs finite differences {fd}"
        );

        // The old rotation block, -[R X + t]x, against the same differences.
        let p_c = rot * p_w + t;
        let old_skew = Matrix3::new(0.0, p_c.z, -p_c.y, -p_c.z, 0.0, p_c.x, p_c.y, -p_c.x, 0.0);
        let j_proj = analytic.fixed_view::<2, 3>(0, 3).into_owned();
        let old_rot = j_proj * old_skew;
        let err = (old_rot - fd.fixed_view::<2, 3>(0, 0)).amax();
        assert!(err > 0.5 * scale, "old block error {err} vs scale {scale}");
    }

    #[test]
    fn test_triangulation() {
        // Camera 1 at origin
        let p1 = Matrix3x4::identity();
        // Camera 2 translated by 1.0 in x
        let mut p2 = Matrix3x4::identity();
        p2[(0, 3)] = -1.0;

        // Point at (0, 0, 5)
        let x_true = Vector3::new(0.0, 0.0, 5.0);

        // Project to cameras
        // x1 = (0, 0, 5) -> [0, 0, 5] -> (0/5, 0/5) = (0, 0)
        // x2 = (-1, 0, 5) -> [-1, 0, 5] -> (-1/5, 0/5) = (-0.2, 0)
        let pt1 = [0.0, 0.0];
        let pt2 = [-0.2, 0.0];

        let x_tri = Triangulator::triangulate_linear(&p1, &p2, &pt1, &pt2).unwrap();

        assert!((x_tri - x_true).norm() < 1e-6);
    }
}
