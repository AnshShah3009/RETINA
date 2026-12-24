/// Perspective-n-Point (PnP) pose estimation module
///
/// This module provides functions to estimate camera pose (rotation and translation)
/// given a set of 3D object points and their 2D image projections.
use crate::Result;
use crate::project::{camera_point_jacobian, rotation_vector_jacobian};
use cv_core::{CameraIntrinsics, CameraModel, Distortion, LensModel, Pose};
use cv_hal;
use cv_runtime::RuntimeRunner;
use nalgebra::{DMatrix, Matrix3, Matrix3x4, Matrix4, Point2, Point3, Rotation3, Vector3};
use rayon::prelude::*;

/// Reject non-finite correspondence input before it reaches an SVD.
///
/// Every solve below assembles a design matrix and decomposes it with
/// `.svd(true, true)`, and that call does not return on non-finite input:
/// nalgebra's bidiagonalisation decides convergence by comparison, and every
/// comparison against NaN is false. Measured: `solve_pnp_dlt` with one NaN
/// image point among twelve never returns and has to be killed.
///
/// A hang is worse than a wrong answer, because nothing reports it. So the
/// check is here, at the boundary where caller data enters, rather than
/// repeated at each of the eight SVD call sites below - a guard that has to be
/// remembered at each site is a guard that will be missed at the ninth.
fn require_finite_correspondences(
    object_points: &[Point3<f64>],
    image_points: &[Point2<f64>],
) -> Result<()> {
    let bad_object = object_points
        .iter()
        .position(|p| !p.coords.iter().all(|v| v.is_finite()));
    if let Some(i) = bad_object {
        return Err(cv_core::Error::InvalidInput(format!(
            "object_points[{i}] is not finite: {:?}",
            object_points[i].coords
        )));
    }
    let bad_image = image_points
        .iter()
        .position(|p| !p.x.is_finite() || !p.y.is_finite());
    if let Some(i) = bad_image {
        return Err(cv_core::Error::InvalidInput(format!(
            "image_points[{i}] is not finite: ({}, {})",
            image_points[i].x, image_points[i].y
        )));
    }
    Ok(())
}

/// Solves the Perspective-n-Point problem using Direct Linear Transform (DLT)
///
/// Object points are Hartley-normalized before assembly. Planar inputs (the
/// typical chessboard/calibration-target case) are detected automatically and
/// solved through a homography decomposition instead — plain DLT is rank
/// deficient there and returns an arbitrary mixture of solutions.
pub fn solve_pnp_dlt(
    object_points: &[Point3<f64>],
    image_points: &[Point2<f64>],
    intrinsics: &CameraIntrinsics,
) -> Result<Pose> {
    if object_points.len() != image_points.len() {
        return Err(cv_core::Error::AlgorithmError(
            "object_points and image_points must have equal length".to_string(),
        ));
    }
    if object_points.len() < 6 {
        return Err(cv_core::Error::AlgorithmError(
            "solve_pnp_dlt needs at least 6 correspondences".to_string(),
        ));
    }
    require_finite_correspondences(object_points, image_points)?;

    // A zero focal length makes the intrinsic matrix singular. Falling back to
    // the identity would silently treat every pixel as already normalised, which
    // is a wrong answer rather than a visible failure.
    let k_inv = intrinsics.try_inverse_matrix().ok_or_else(|| {
        cv_core::Error::InvalidInput(format!(
            "solve_pnp_dlt: intrinsics are singular (fx={}, fy={})",
            intrinsics.fx, intrinsics.fy
        ))
    })?;

    // Normalized image coordinates (K^-1 applied once up front).
    let norm_image: Vec<(f64, f64)> = image_points
        .iter()
        .map(|pix| {
            let x = k_inv * Vector3::new(pix.x, pix.y, 1.0);
            (x[0] / x[2], x[1] / x[2])
        })
        .collect();

    // ---- Planarity detection ----
    let n_pts = object_points.len();
    let centroid = object_points
        .iter()
        .fold(Vector3::<f64>::zeros(), |acc, p| acc + p.coords)
        / n_pts as f64;
    let mut cov = Matrix3::<f64>::zeros();
    for p in object_points {
        let d = p.coords - centroid;
        cov += d * d.transpose();
    }
    let cov_svd = cov.svd(true, true);
    let svs = cov_svd.singular_values;
    let planar = svs[0] > 1e-12 && svs[2] <= 1e-6 * svs[0];

    let pose = if planar {
        // ---- Homography-based pose for planar targets ----
        // Plane basis from the covariance eigenvectors.
        let u_mat = cov_svd.u.ok_or_else(|| {
            cv_core::Error::AlgorithmError("SVD failed in planarity analysis".to_string())
        })?;
        let u_axis = u_mat.column(0);
        let n_axis = u_mat.column(2);
        let v_axis = n_axis.cross(&u_axis);

        let src: Vec<(f64, f64)> = object_points
            .iter()
            .map(|p| {
                let d = p.coords - centroid;
                (d.dot(&u_axis), d.dot(&v_axis))
            })
            .collect();
        let (t_src, src_n) = hartley_2d(&src)?;

        // Homography DLT on normalized 2D -> normalized image.
        let mut h_sys = DMatrix::<f64>::zeros(2 * n_pts, 9);
        for (i, &(xw, yw)) in src_n.iter().enumerate() {
            let (xn, yn) = norm_image[i];
            let r0 = 2 * i;
            let r1 = r0 + 1;
            h_sys[(r0, 0)] = xw;
            h_sys[(r0, 1)] = yw;
            h_sys[(r0, 2)] = 1.0;
            h_sys[(r0, 6)] = -xn * xw;
            h_sys[(r0, 7)] = -xn * yw;
            h_sys[(r0, 8)] = -xn;
            h_sys[(r1, 3)] = xw;
            h_sys[(r1, 4)] = yw;
            h_sys[(r1, 5)] = 1.0;
            h_sys[(r1, 6)] = -yn * xw;
            h_sys[(r1, 7)] = -yn * yw;
            h_sys[(r1, 8)] = -yn;
        }
        let h_svd = h_sys.svd(true, true);
        let h_vt = h_svd.v_t.ok_or_else(|| {
            cv_core::Error::AlgorithmError("SVD failed in homography DLT".to_string())
        })?;
        let hv = h_vt.row(h_vt.nrows() - 1);
        let mut h_norm = Matrix3::<f64>::zeros();
        for r in 0..3 {
            for c in 0..3 {
                h_norm[(r, c)] = hv[r * 3 + c];
            }
        }
        if h_norm.norm().abs() < 1e-15 {
            return Err(cv_core::Error::AlgorithmError(
                "Degenerate homography in solve_pnp_dlt".to_string(),
            ));
        }

        // Undo the source-side Hartley transform: H = H_norm · T_src.
        let t_src_m = Matrix3::new(
            t_src[0], t_src[1], t_src[2], t_src[3], t_src[4], t_src[5], t_src[6], t_src[7],
            t_src[8],
        );
        let h = h_norm * t_src_m;

        // Decompose. The homography maps in-plane coordinates
        // `(a, b) = ((X - c)·u, (X - c)·v)` to the normalised image, and a
        // world point on the plane is `X = c + a·u + b·v`, so
        //
        //     x ~ R·X + t = [R·u  R·v  R·c + t] · (a, b, 1)ᵀ,
        //
        // i.e. `H ~ λ⁻¹ [R·u  R·v  R·c + t]`. The columns of `H` are therefore
        // the rotation expressed in the *plane* basis `B = [u v n]`, and the
        // third column is the camera-frame position of the centroid, not `t`.
        // Reading `[h1 h2 h1×h2]` as `R` and `h3` as `t` - what this used to
        // do - is right only when `B = I` and `c = 0`. Measured on a 5×5 board
        // whose origin is a corner: 225-577 px of reprojection error and a
        // translation 0.86 off at 2 m depth.
        let h1 = h.column(0);
        let h2 = h.column(1);
        let h3 = h.column(2);
        let norm1 = h1.norm();
        let norm2 = h2.norm();
        if norm1 < 1e-12 || norm2 < 1e-12 {
            return Err(cv_core::Error::AlgorithmError(
                "Degenerate homography columns in solve_pnp_dlt".to_string(),
            ));
        }
        // Scale from both rotation columns, sign from cheirality: the centroid
        // `R·c + t = λ·h3` must lie in front of the camera. `det([r1 r2 r1×r2])`
        // is `|r1×r2|² >= 0` whatever the sign of λ, so it cannot decide this.
        let mut lambda = 2.0 / (norm1 + norm2);
        if h3[2] * lambda < 0.0 {
            lambda = -lambda;
        }
        let r1 = lambda * h1;
        let r2 = lambda * h2;
        let r3 = r1.cross(&r2);
        let rr = Matrix3::from_columns(&[r1, r2, r3]);
        // Nearest rotation (removes noise-induced drift).
        let rr_svd = rr.svd(true, true);
        let ru = rr_svd.u.ok_or_else(|| {
            cv_core::Error::AlgorithmError("SVD failed in pose extraction".to_string())
        })?;
        let rv = rr_svd.v_t.ok_or_else(|| {
            cv_core::Error::AlgorithmError("SVD failed in pose extraction".to_string())
        })?;
        let mut rot_plane = ru * rv;
        if rot_plane.determinant() < 0.0 {
            let mut u2 = ru;
            for c in 0..3 {
                u2[(c, 2)] = -u2[(c, 2)];
            }
            rot_plane = u2 * rv;
        }
        // `rot_plane = R·B` with `B = [u v n]` a proper rotation (v = n × u),
        // so `R = rot_plane·Bᵀ`.
        let basis = Matrix3::from_columns(&[u_axis.into_owned(), v_axis, n_axis.into_owned()]);
        let rot = rot_plane * basis.transpose();
        let trans = lambda * h3 - rot * centroid;

        Pose::new(rot, trans)
    } else {
        // ---- General DLT with Hartley normalization of object points ----
        let mean = centroid;
        let rms = (object_points
            .iter()
            .map(|p| (p.coords - mean).norm())
            .sum::<f64>()
            / n_pts as f64)
            .max(1e-12);
        let scale = (3.0f64).sqrt() / rms;

        let mut a = DMatrix::<f64>::zeros(2 * n_pts, 12);
        for (i, obj) in object_points.iter().enumerate() {
            let d = obj.coords - mean;
            let xw = d[0] * scale;
            let yw = d[1] * scale;
            let zw = d[2] * scale;
            let (xn, yn) = norm_image[i];

            let r0 = 2 * i;
            let r1 = r0 + 1;

            a[(r0, 0)] = xw;
            a[(r0, 1)] = yw;
            a[(r0, 2)] = zw;
            a[(r0, 3)] = 1.0;
            a[(r0, 8)] = -xn * xw;
            a[(r0, 9)] = -xn * yw;
            a[(r0, 10)] = -xn * zw;
            a[(r0, 11)] = -xn;

            a[(r1, 4)] = xw;
            a[(r1, 5)] = yw;
            a[(r1, 6)] = zw;
            a[(r1, 7)] = 1.0;
            a[(r1, 8)] = -yn * xw;
            a[(r1, 9)] = -yn * yw;
            a[(r1, 10)] = -yn * zw;
            a[(r1, 11)] = -yn;
        }

        let svd = a.svd(true, true);
        let vt = svd.v_t.ok_or_else(|| {
            cv_core::Error::AlgorithmError("SVD failed in solve_pnp_dlt".to_string())
        })?;
        let p = vt.row(vt.nrows() - 1);

        let mut pmat = Matrix3x4::<f64>::zeros();
        for r in 0..3 {
            for c in 0..4 {
                pmat[(r, c)] = p[(0, r * 4 + c)];
            }
        }

        // Undo normalization: P = P′ · T  where  x_norm = T · x_world
        // (translate by centroid, scale by s).
        let t_fwd = Matrix4::new(
            scale,
            0.0,
            0.0,
            -scale * mean[0],
            0.0,
            scale,
            0.0,
            -scale * mean[1],
            0.0,
            0.0,
            scale,
            -scale * mean[2],
            0.0,
            0.0,
            0.0,
            1.0,
        );
        let mut full = Matrix4::<f64>::zeros();
        for r in 0..3 {
            for c in 0..4 {
                full[(r, c)] = pmat[(r, c)];
            }
        }
        full[(3, 3)] = 1.0;
        let p_denorm = full * t_fwd;
        for r in 0..3 {
            for c in 0..4 {
                pmat[(r, c)] = p_denorm[(r, c)];
            }
        }

        let m = Matrix3::new(
            pmat[(0, 0)],
            pmat[(0, 1)],
            pmat[(0, 2)],
            pmat[(1, 0)],
            pmat[(1, 1)],
            pmat[(1, 2)],
            pmat[(2, 0)],
            pmat[(2, 1)],
            pmat[(2, 2)],
        );
        let mut t = Vector3::new(pmat[(0, 3)], pmat[(1, 3)], pmat[(2, 3)]);

        let svd_m = m.svd(true, true);
        let u = svd_m.u.ok_or_else(|| {
            cv_core::Error::AlgorithmError("SVD U missing in solve_pnp_dlt".to_string())
        })?;
        let vt_m = svd_m.v_t.ok_or_else(|| {
            cv_core::Error::AlgorithmError("SVD V^T missing in solve_pnp_dlt".to_string())
        })?;

        let mut r = u * vt_m;
        let scale_m =
            (svd_m.singular_values[0] + svd_m.singular_values[1] + svd_m.singular_values[2]) / 3.0;
        if scale_m.abs() < 1e-12 {
            return Err(cv_core::Error::AlgorithmError(
                "Degenerate solve_pnp_dlt scale".to_string(),
            ));
        }
        t /= scale_m;

        if r.determinant() < 0.0 {
            r = -r;
            t = -t;
        }
        Pose::new(r, t)
    };

    Ok(pose)
}

/// Hartley 2D normalization: translate to centroid, scale so mean distance is sqrt(2).
///
/// Thin adapter over [`crate::dlt::hartley_normalize`], the single Hartley
/// normalisation implementation in the workspace. Returns the transform in
/// row-major `[f64; 9]` form for the projection-matrix assembly below.
fn hartley_2d(pts: &[(f64, f64)]) -> Result<([f64; 9], Vec<(f64, f64)>)> {
    let flat: Vec<[f64; 2]> = pts.iter().map(|p| [p.0, p.1]).collect();
    let (t, normalized) = crate::dlt::hartley_normalize(&flat).ok_or_else(|| {
        cv_core::Error::AlgorithmError("degenerate points in solve_pnp_dlt".to_string())
    })?;
    Ok((
        [
            t[(0, 0)],
            t[(0, 1)],
            t[(0, 2)], //
            t[(1, 0)],
            t[(1, 1)],
            t[(1, 2)], //
            t[(2, 0)],
            t[(2, 1)],
            t[(2, 2)],
        ],
        normalized.iter().map(|p| (p[0], p[1])).collect(),
    ))
}

/// Solves the PnP problem using RANSAC
///
/// See [`solve_pnp_ransac_lens`] for the other lens models.
pub fn solve_pnp_ransac(
    object_points: &[Point3<f64>],
    image_points: &[Point2<f64>],
    intrinsics: &CameraIntrinsics,
    distortion: Option<&Distortion>,
    reprojection_threshold_px: f64,
    max_iters: usize,
) -> Result<(Pose, Vec<bool>)> {
    solve_pnp_ransac_lens(
        object_points,
        image_points,
        intrinsics,
        distortion.unwrap_or(&Distortion::none()),
        reprojection_threshold_px,
        max_iters,
    )
}

/// Samples that are tried at the same time.
const RANSAC_ROUND: usize = 128;

/// A pose from one sample, and the points that agree with it.
struct Hypothesis {
    pose: Pose,
    count: usize,
    mean_err: f64,
}

impl Hypothesis {
    fn beats(&self, other: &Self) -> bool {
        self.count > other.count || (self.count == other.count && self.mean_err < other.mean_err)
    }
}

/// [`solve_pnp_ransac`] for any [`LensModel`], a fisheye lens included.
///
/// Errors are measured in the distorted image, in pixels. OpenCV's
/// `fisheye::solvePnPRansac` measures them after undistortion, where a pixel
/// near the edge of a wide lens is many times larger.
///
/// ```
/// use cv_calib3d::{project_points_with_distortion, solve_pnp_ransac_lens};
/// use cv_core::{CameraIntrinsics, FisheyeDistortion, Pose};
/// use nalgebra::{Matrix3, Point3, Vector3};
///
/// let k = CameraIntrinsics::new(300.0, 300.0, 320.0, 240.0, 640, 480);
/// let lens = FisheyeDistortion::new(0.05, -0.01, 0.0, 0.0);
/// let pose = Pose::new(Matrix3::identity(), Vector3::new(0.1, -0.2, 1.5));
/// let points: Vec<_> = (0..12)
///     .map(|i| Point3::new((i % 4) as f64 - 1.5, (i / 4) as f64 - 1.0, (i % 3) as f64 * 0.4))
///     .collect();
/// let mut pixels = project_points_with_distortion(&points, &k, &pose, &lens).unwrap();
/// pixels[5].x += 40.0;
/// let (found, inliers) = solve_pnp_ransac_lens(&points, &pixels, &k, &lens, 1.0, 100).unwrap();
/// assert!((found.translation - pose.translation).norm() < 1e-6);
/// assert_eq!(inliers.iter().filter(|&&i| i).count(), 11);
/// ```
pub fn solve_pnp_ransac_lens<L: LensModel>(
    object_points: &[Point3<f64>],
    image_points: &[Point2<f64>],
    intrinsics: &CameraIntrinsics,
    distortion: &L,
    reprojection_threshold_px: f64,
    max_iters: usize,
) -> Result<(Pose, Vec<bool>)> {
    if object_points.len() != image_points.len() || object_points.len() < 4 {
        return Err(cv_core::Error::AlgorithmError(
            "solve_pnp_ransac needs >=4 paired points".to_string(),
        ));
    }
    require_finite_correspondences(object_points, image_points)?;

    let n = object_points.len();
    let sample_k = 3usize;
    let iters = max_iters.max(64);
    let model = cv_core::PinholeModel::new(*intrinsics, *distortion);
    let error_px = |pose: &Pose, j: usize| {
        reprojection_error_px_dist(
            pose,
            intrinsics,
            distortion,
            &object_points[j],
            &image_points[j],
        )
    };
    // The best pose of a sample, if it is not worse than one with `known` inliers.
    let score = |i: usize, known: usize| -> Option<Hypothesis> {
        let idx = sample_unique_indices(n, sample_k, i as u64 + 11);
        let sample_obj = [0, 1, 2].map(|s| object_points[idx[s]].coords);
        let sample_img = [0, 1, 2].map(|s| [image_points[idx[s]].x, image_points[idx[s]].y]);
        let poses = PnpSolver::estimate_p3p(&sample_obj, &sample_img, &model).ok()?;
        let mut best: Option<Hypothesis> = None;
        for pose in poses {
            let least = best.as_ref().map_or(known, |b| b.count.max(known));
            let mut count = 0usize;
            let mut sum_err = 0.0f64;
            for j in 0..n {
                // Too few points left to reach the best count: this pose can
                // neither beat nor tie it.
                if count + (n - j) < least {
                    break;
                }
                let err = error_px(&pose, j);
                if err.is_finite() && err <= reprojection_threshold_px {
                    count += 1;
                    sum_err += err;
                }
            }
            if count == 0 || count < least {
                continue;
            }
            let found = Hypothesis {
                pose,
                count,
                mean_err: sum_err / count as f64,
            };
            if best.as_ref().is_none_or(|b| found.beats(b)) {
                best = Some(found);
            }
        }
        best
    };
    // Of two that are equally good the earlier one wins, so the outcome does not depend
    // on the number of threads. What one round finds saves the next one work.
    let mut best: Option<Hypothesis> = None;
    for first in (0..iters).step_by(RANSAC_ROUND) {
        let known = best.as_ref().map_or(0, |b| b.count);
        let round: Vec<Option<Hypothesis>> = (first..iters.min(first + RANSAC_ROUND))
            .into_par_iter()
            .with_min_len(8)
            .map(|i| score(i, known))
            .collect();
        for found in round.into_iter().flatten() {
            if best.as_ref().is_none_or(|b| found.beats(b)) {
                best = Some(found);
            }
        }
    }
    let best_pose = best.map(|b| b.pose);
    let best_inliers: Vec<bool> = match &best_pose {
        Some(pose) => (0..n)
            .map(|j| error_px(pose, j))
            .map(|e| e.is_finite() && e <= reprojection_threshold_px)
            .collect(),
        None => Vec::new(),
    };

    let best_pose = best_pose.ok_or_else(|| {
        cv_core::Error::AlgorithmError("RANSAC failed to estimate PnP pose".to_string())
    })?;

    let inlier_obj: Vec<Point3<f64>> = object_points
        .iter()
        .zip(best_inliers.iter())
        .filter_map(|(p, &m)| if m { Some(*p) } else { None })
        .collect();
    let inlier_img: Vec<Point2<f64>> = image_points
        .iter()
        .zip(best_inliers.iter())
        .filter_map(|(p, &m)| if m { Some(*p) } else { None })
        .collect();

    // Refine on the inliers whenever the refinement is over-determined
    // (>= 4 points). It used to require 6, so a 4- or 5-inlier result was
    // returned as the raw minimal-sample P3P pose. The refined pose is kept
    // only if it fits the inliers no worse, by the squared error that the
    // refinement lowers. The mean error prefers the P3P pose when there are few
    // inliers, because that pose fits its own three points exactly.
    let squared_error = |pose: &Pose| {
        inlier_obj
            .iter()
            .zip(&inlier_img)
            .map(|(o, i)| reprojection_error_px_dist(pose, intrinsics, distortion, o, i).powi(2))
            .sum::<f64>()
    };
    let refined_pose = if inlier_obj.len() >= 4 {
        match solve_pnp_refine_lens(
            &best_pose,
            &inlier_obj,
            &inlier_img,
            intrinsics,
            distortion,
            20,
        ) {
            Ok(p) if squared_error(&p) <= squared_error(&best_pose) => p,
            _ => best_pose,
        }
    } else {
        best_pose
    };

    Ok((refined_pose, best_inliers))
}

fn reprojection_error_px_dist<L: LensModel>(
    extrinsics: &Pose,
    intrinsics: &CameraIntrinsics,
    distortion: &L,
    object_point: &Point3<f64>,
    image_point: &Point2<f64>,
) -> f64 {
    // A point behind the camera is not an inlier, whatever pixel it would
    // mirror to. `project_point_dist` maps such points to (0, 0), so an
    // observation near the image origin used to score a behind-camera pose
    // as a good fit.
    let pc = extrinsics.rotation * object_point.coords + extrinsics.translation;
    if pc.z <= 0.0 {
        return f64::INFINITY;
    }
    let pred = project_camera_point(intrinsics, distortion, &pc);
    ((pred.x - image_point.x).powi(2) + (pred.y - image_point.y).powi(2)).sqrt()
}

/// Refines a pose on its reprojection error with Levenberg-Marquardt.
///
/// See [`solve_pnp_refine_lens`] for the other lens models.
pub fn solve_pnp_refine(
    initial: &Pose,
    object_points: &[Point3<f64>],
    image_points: &[Point2<f64>],
    intrinsics: &CameraIntrinsics,
    distortion: Option<&Distortion>,
    max_iters: usize,
) -> Result<Pose> {
    solve_pnp_refine_lens(
        initial,
        object_points,
        image_points,
        intrinsics,
        distortion.unwrap_or(&Distortion::none()),
        max_iters,
    )
}

/// [`solve_pnp_refine`] for any [`LensModel`].
pub fn solve_pnp_refine_lens<L: LensModel>(
    initial: &Pose,
    object_points: &[Point3<f64>],
    image_points: &[Point2<f64>],
    intrinsics: &CameraIntrinsics,
    lens: &L,
    max_iters: usize,
) -> Result<Pose> {
    let runner = cv_runtime::default_runner().unwrap_or_else(|_| {
        // Fallback to CPU registry on error
        cv_runtime::orchestrator::RuntimeRunner::Sync(cv_hal::DeviceId(0))
    });
    refine_pose(
        initial,
        object_points,
        image_points,
        intrinsics,
        lens,
        max_iters,
        &runner,
    )
}

/// The pose of a camera with any [`LensModel`], from at least four points:
/// EPnP on the viewing rays, or P3P where EPnP has no unique answer, then
/// [`solve_pnp_refine_lens`].
///
/// All points must be good matches; see [`solve_pnp_ransac_lens`] otherwise.
/// OpenCV's `fisheye::solvePnP` minimises the error after undistortion
/// instead, so on noisy points its pose fits the image less well.
///
/// # Errors
/// Fewer than four points, points that are not finite, or pixels that the lens
/// model cannot undistort.
///
/// ```
/// use cv_calib3d::{project_points_with_distortion, solve_pnp_lens};
/// use cv_core::{CameraIntrinsics, ExtendedDistortion, Pose};
/// use nalgebra::{Matrix3, Point3, Vector3};
///
/// let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
/// let lens = ExtendedDistortion::from_slice(&[0.9, 0.3, 0.0, 0.0, 0.02, 1.2, 0.5, 0.08]).unwrap();
/// let pose = Pose::new(Matrix3::identity(), Vector3::new(0.1, -0.2, 4.0));
/// let points: Vec<_> = (0..9)
///     .map(|i| Point3::new((i % 3) as f64, (i / 3) as f64, 0.0))
///     .collect();
/// let pixels = project_points_with_distortion(&points, &k, &pose, &lens).unwrap();
/// let found = solve_pnp_lens(&points, &pixels, &k, &lens).unwrap();
/// assert!((found.translation - pose.translation).norm() < 1e-8);
/// ```
pub fn solve_pnp_lens<L: LensModel>(
    object_points: &[Point3<f64>],
    image_points: &[Point2<f64>],
    intrinsics: &CameraIntrinsics,
    lens: &L,
) -> Result<Pose> {
    if object_points.len() != image_points.len() || object_points.len() < 4 {
        return Err(cv_core::Error::InvalidInput(
            "solve_pnp_lens needs >=4 paired points".to_string(),
        ));
    }
    let objects: Vec<Vector3<f64>> = object_points.iter().map(|p| p.coords).collect();
    let pixels: Vec<[f64; 2]> = image_points.iter().map(|p| [p.x, p.y]).collect();
    let model = cv_core::PinholeModel::new(*intrinsics, *lens);
    for pixel in image_points {
        model.try_unproject(pixel, 1.0)?;
    }
    let Ok(initial) = PnpSolver::estimate_epnp(&objects, &pixels, &model) else {
        // EPnP has no unique answer for a plane with a point beside it. The
        // pose of three points that fits all of them best does.
        let all = f64::INFINITY;
        return solve_pnp_ransac_lens(object_points, image_points, intrinsics, lens, all, 64)
            .map(|(pose, _)| pose);
    };
    solve_pnp_refine_lens(&initial, object_points, image_points, intrinsics, lens, 20)
}

/// Points per unit of work in [`solve_pnp_refine_ctx`].
const REFINE_CHUNK: usize = 1024;

/// Context-aware PnP refinement using Levenberg-Marquardt
pub fn solve_pnp_refine_ctx(
    initial: &Pose,
    object_points: &[Point3<f64>],
    image_points: &[Point2<f64>],
    intrinsics: &CameraIntrinsics,
    distortion: Option<&Distortion>,
    max_iters: usize,
    group: &RuntimeRunner,
) -> Result<Pose> {
    refine_pose(
        initial,
        object_points,
        image_points,
        intrinsics,
        distortion.unwrap_or(&Distortion::none()),
        max_iters,
        group,
    )
}

fn refine_pose<L: LensModel>(
    initial: &Pose,
    object_points: &[Point3<f64>],
    image_points: &[Point2<f64>],
    intrinsics: &CameraIntrinsics,
    distortion: &L,
    max_iters: usize,
    group: &RuntimeRunner,
) -> Result<Pose> {
    // Six pose parameters, two residuals per point: four points already
    // over-determine the refinement (OpenCV's solvePnPRefineLM needs 3).
    if object_points.len() != image_points.len() || object_points.len() < 4 {
        return Err(cv_core::Error::AlgorithmError(
            "solve_pnp_refine needs >=4 paired points".to_string(),
        ));
    }
    require_finite_correspondences(object_points, image_points)?;

    let mut params = extrinsics_to_params(initial);
    let mut lambda = 0.001;

    // Points are processed in fixed chunks whose sums are added in order, so
    // the result does not depend on how the pool splits the work. A single
    // chunk runs here: a hand-off to the pool costs more than its work.
    let sum_error = |pose: &Pose| -> f64 {
        let chunk = |(o, i): (&[Point3<f64>], &[Point2<f64>])| {
            o.iter()
                .zip(i)
                .map(|(p3, p2)| {
                    let pred = project_point_dist(intrinsics, distortion, pose, p3);
                    (pred.x - p2.x).powi(2) + (pred.y - p2.y).powi(2)
                })
                .sum::<f64>()
        };
        if object_points.len() <= REFINE_CHUNK {
            return chunk((object_points, image_points));
        }
        let parts: Vec<f64> = group.run(|| {
            object_points
                .par_chunks(REFINE_CHUNK)
                .zip(image_points.par_chunks(REFINE_CHUNK))
                .map(chunk)
                .collect()
        });
        parts.iter().sum()
    };

    // `J^T J` and `J^T r`. The derivative of the rotation vector is shared by
    // all points.
    let normal_equations = |params: &[f64; 6]| {
        let base = params_to_extrinsics(params);
        let by_vector = rotation_vector_jacobian(&Vector3::new(params[0], params[1], params[2]));
        let chunk = |(o, i): (&[Point3<f64>], &[Point2<f64>])| {
            let mut ata = nalgebra::Matrix6::<f64>::zeros();
            let mut atb = nalgebra::Vector6::<f64>::zeros();
            for (p3, p2) in o.iter().zip(i) {
                let rotated = base.rotation * p3.coords;
                let pc = rotated + base.translation;
                // Such a point has the same residual at every pose nearby.
                if pc.z.abs() <= 1e-12 {
                    continue;
                }
                let pred = project_camera_point(intrinsics, distortion, &pc);
                let by_point =
                    camera_point_jacobian(intrinsics, distortion, &pc, pc.x / pc.z, pc.y / pc.z);
                let mut j = nalgebra::Matrix2x6::<f64>::zeros();
                j.fixed_view_mut::<2, 3>(0, 0)
                    .copy_from(&(by_point * -rotated.cross_matrix() * by_vector));
                j.fixed_view_mut::<2, 3>(0, 3).copy_from(&by_point);
                let r = nalgebra::Vector2::new(pred.x - p2.x, pred.y - p2.y);
                ata += j.transpose() * j;
                atb += j.transpose() * r;
            }
            (ata, atb)
        };
        if object_points.len() <= REFINE_CHUNK {
            return chunk((object_points, image_points));
        }
        let parts: Vec<_> = group.run(|| {
            object_points
                .par_chunks(REFINE_CHUNK)
                .zip(image_points.par_chunks(REFINE_CHUNK))
                .map(chunk)
                .collect()
        });
        parts
            .iter()
            .fold(Default::default(), |(a, b), (pa, pb)| (a + pa, b + pb))
    };

    let mut current_err = sum_error(&params_to_extrinsics(&params));
    let (mut jtj, mut jtr) = normal_equations(&params);

    for _ in 0..max_iters {
        // Levenberg-Marquardt
        let mut lhs = jtj;
        for i in 0..6 {
            lhs[(i, i)] *= 1.0 + lambda;
        }

        if let Some(delta) = lhs.lu().solve(&jtr) {
            let mut next_params = params;
            for k in 0..6 {
                next_params[k] -= delta[k];
            }

            let next_err = sum_error(&params_to_extrinsics(&next_params));

            if next_err < current_err {
                params = next_params;
                current_err = next_err;
                lambda /= 10.0;
                if delta.norm() < 1e-8 {
                    break;
                }
                // A rejected step leaves the pose, and so these, unchanged.
                (jtj, jtr) = normal_equations(&params);
            } else {
                lambda *= 10.0;
            }
        } else {
            break;
        }
    }

    Ok(params_to_extrinsics(&params))
}

fn extrinsics_to_params(ext: &Pose) -> [f64; 6] {
    // Go through a quaternion, not `Rotation3::scaled_axis()`.
    //
    // That conversion takes the angle from `acos((trace - 1) / 2)`, and a
    // rotation that is the identity only up to roundoff can have a trace a few
    // ulps *above* 3: `solve_pnp_dlt` on 20 exactly projected points at world
    // scale 0.75 measured 3.0000000000000013. `acos` of an argument marginally
    // greater than 1 is NaN, and so is the whole axis, which poisons every LM
    // step and returns an all-NaN pose. The quaternion angle is an `atan2` of
    // the vector and scalar parts, so it stays finite and zero at identity
    // however the trace rounded. The conversion agrees with the old one to
    // roundoff for every genuinely non-identity rotation.
    let r = Rotation3::from_matrix_unchecked(ext.rotation_matrix());
    let omega = nalgebra::UnitQuaternion::from_rotation_matrix(&r).scaled_axis();
    [
        omega[0],
        omega[1],
        omega[2],
        ext.translation[0],
        ext.translation[1],
        ext.translation[2],
    ]
}

fn params_to_extrinsics(params: &[f64; 6]) -> Pose {
    let rot = Rotation3::new(Vector3::new(params[0], params[1], params[2])).into_inner();
    let t = Vector3::new(params[3], params[4], params[5]);
    Pose::new(rot, t)
}

fn project_point_dist<L: LensModel>(
    intrinsics: &CameraIntrinsics,
    distortion: &L,
    ext: &Pose,
    p: &Point3<f64>,
) -> Point2<f64> {
    let pc = ext.rotation * p.coords + ext.translation;
    project_camera_point(intrinsics, distortion, &pc)
}

fn project_camera_point<L: LensModel>(
    intrinsics: &CameraIntrinsics,
    distortion: &L,
    pc: &Vector3<f64>,
) -> Point2<f64> {
    if pc[2].abs() <= 1e-12 {
        return Point2::new(0.0, 0.0);
    }
    let x = pc[0] / pc[2];
    let y = pc[1] / pc[2];
    let (xd, yd) = distortion.distort(x, y);
    Point2::new(
        intrinsics.fx * xd + intrinsics.cx,
        intrinsics.fy * yd + intrinsics.cy,
    )
}

/// Perspective-n-Point (PnP) solver for absolute pose estimation.
pub struct PnpSolver;

/// Convolution of two dense polynomials, low-degree coefficient first.
///
/// Public only so the Grunert quartic assembly can be checked directly by
/// `tests/p3p_quartic_scaling_regression.rs`; it is not part of the PnP API
/// and no solver outside this module calls it.
pub fn pmul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

impl PnpSolver {
    /// Estimate absolute camera pose from 3 3D-2D correspondences using the
    /// P3P algorithm (Grunert's distance parametrization).
    ///
    /// Eliminating two of the three unknown camera-to-point distances yields
    /// a quartic in the ratio q = v/w; each real positive root reconstructs
    /// candidate distances, and the rigid transform mapping object points to
    /// their ray-scaled camera points is recovered by Kabsch/Umeyama.
    /// Returns up to 4 candidate poses; callers must disambiguate by
    /// cheirality or reprojection.
    pub fn estimate_p3p<L: LensModel>(
        object_points: &[nalgebra::Vector3<f64>; 3],
        image_points: &[[f64; 2]; 3],
        model: &cv_core::PinholeModel<L>,
    ) -> crate::Result<Vec<Pose>> {
        // Unit rays through each image point.
        let mut rays = [Vector3::zeros(); 3];
        for i in 0..3 {
            let pt_img = Point2::new(image_points[i][0], image_points[i][1]);
            let pt_cam = model.unproject(&pt_img, 1.0);
            let norm = pt_cam.coords.norm();
            // A pixel without an inverse in the lens model unprojects to NaN.
            if !(norm >= 1e-12) {
                return Err(cv_core::Error::InvalidInput(
                    "image point without a viewing ray".into(),
                ));
            }
            rays[i] = pt_cam.coords / norm;
        }

        // Work in units of the side `BC`. The quartic coefficients below are
        // sixth powers of a length and are compared with absolute thresholds,
        // so in raw object units a triangle of a few millimetres expressed in
        // metres (or metres in kilometres) fell under them and had no pose.
        let unit = (object_points[1] - object_points[2]).norm();
        if !(unit >= 1e-12) {
            return Err(cv_core::Error::InvalidInput(
                "P3P requires non-degenerate (non-collinear, distinct) points".into(),
            ));
        }
        let pa = object_points[0] / unit;
        let pb = object_points[1] / unit;
        let pc = object_points[2] / unit;

        // Side lengths, each opposite the apex angle between its rays.
        let sa = (pb - pc).norm(); // opposite angle(rB, rC)
        let sb = (pa - pc).norm(); // opposite angle(rA, rC)
        let sc = (pa - pb).norm(); // opposite angle(rA, rB)
        if sb < 1e-12 || sc < 1e-12 {
            return Err(cv_core::Error::InvalidInput(
                "P3P requires non-degenerate (non-collinear, distinct) points".into(),
            ));
        }
        let ca = rays[1].dot(&rays[2]);
        let cb = rays[0].dot(&rays[2]);
        let cg = rays[0].dot(&rays[1]);

        // Quartic coefficients in q = v/w, low-degree first.
        //   p(q) = [m·d(q) + a²·(q² − 1)] / [2a²(cg·q − cb)]
        //   w²  = a² / d(q),  d(q) = q² − 2ca·q + 1,  m = b² − c²
        // obtained by eliminating p from the law-of-cosines system:
        //   b²·d = a²(p² + 1 − 2p·cb),  c²·d = a²(p² + q² − 2pq·cg),
        //   w²  = a²/d.
        let m = sb * sb - sc * sc;
        let dpoly = [1.0, -2.0 * ca, 1.0];
        let npoly = [m * dpoly[0] - sa * sa, m * dpoly[1], m * dpoly[2] + sa * sa];
        let dpoly_d = [-2.0 * sa * sa * cb, 2.0 * sa * sa * cg];

        let t1 = pmul(&npoly, &npoly); // scaled by a² below
        let t2 = pmul(&npoly, &dpoly_d); // scaled by −2a²cb below
        // T3 = (a² − b²·d) · D²  where  a² appears ONLY in the constant term.
        let t3 = {
            let t = [sa * sa - sb * sb, 2.0 * sb * sb * ca, -sb * sb];
            pmul(&t, &pmul(&dpoly_d, &dpoly_d))
        };

        let mut coeff = [0.0f64; 5];
        for (deg, &v) in t1.iter().enumerate() {
            coeff[deg] += sa * sa * v;
        }
        for (deg, &v) in t2.iter().enumerate() {
            coeff[deg] += -2.0 * sa * sa * cb * v;
        }
        for (deg, &v) in t3.iter().enumerate() {
            coeff[deg] += v;
        }

        let c4 = coeff[4];
        if !c4.is_finite() || c4.abs() < 1e-14 {
            return Ok(Vec::new());
        }

        let mut companion = nalgebra::DMatrix::<f64>::zeros(4, 4);
        companion[(0, 3)] = -coeff[0] / c4;
        companion[(1, 3)] = -coeff[1] / c4;
        companion[(2, 3)] = -coeff[2] / c4;
        companion[(3, 3)] = -coeff[3] / c4;
        for i in 0..3 {
            companion[(i + 1, i)] = 1.0;
        }

        let roots = companion.complex_eigenvalues();

        let mut results = Vec::new();
        let mut seen_q: Vec<f64> = Vec::new();

        for root in roots.iter() {
            // Companion-matrix eigenvalues of a real quartic come in
            // conjugate pairs with tiny spurious imaginary parts; accept
            // roots whose imaginary component is negligible RELATIVE to the
            // real one, then polish with a Newton step on the quartic.
            let scale = root.re.abs().max(1.0);
            if root.im.abs() > 1e-6 * scale {
                continue;
            }
            let mut q = root.re;

            let poly_at = |x: f64| -> f64 {
                coeff[4] * x.powi(4)
                    + coeff[3] * x.powi(3)
                    + coeff[2] * x * x
                    + coeff[1] * x
                    + coeff[0]
            };
            let poly_prime = |x: f64| -> f64 {
                4.0 * coeff[4] * x.powi(3) + 3.0 * coeff[3] * x * x + 2.0 * coeff[2] * x + coeff[1]
            };
            for _ in 0..5 {
                let f = poly_at(q);
                let fp = poly_prime(q);
                if !fp.is_finite() || fp.abs() < 1e-14 {
                    break;
                }
                q -= f / fp;
            }

            if q <= 1e-8 || !q.is_finite() {
                continue;
            }
            if seen_q.iter().any(|&prev| (prev - q).abs() < 1e-9) {
                continue;
            }
            seen_q.push(q);

            let d = q * q - 2.0 * ca * q + 1.0;
            if d <= 1e-12 {
                continue;
            }
            let w_sq = sa * sa / d;
            if w_sq <= 0.0 || !w_sq.is_finite() {
                continue;
            }
            let w = w_sq.sqrt();

            let denom = 2.0 * sa * sa * (cg * q - cb);
            if denom.abs() < 1e-12 {
                continue;
            }
            let p = (m * d + sa * sa * (q * q - 1.0)) / denom;
            // The law-of-cosines system is satisfied by a negative distance
            // ratio too; that solution puts point A behind the camera.
            if p <= 1e-8 || !p.is_finite() {
                continue;
            }

            let cam_a = rays[0] * (p * w);
            let cam_b = rays[1] * (q * w);
            let cam_c = rays[2] * w;

            // Sanity: reconstructed side lengths must match.
            let tol = 1e-6 * sa.max(sb).max(sc).max(1.0);
            if ((cam_b - cam_c).norm() - sa).abs() > tol
                || ((cam_a - cam_c).norm() - sb).abs() > tol
                || ((cam_a - cam_b).norm() - sc).abs() > tol
            {
                continue;
            }

            // Kabsch (rigid, no scale): find R,t minimizing Σ|R·P + t − Q|²,
            // i.e. world→camera under this crate's convention.
            let src = [pa, pb, pc];
            let dst = [cam_a, cam_b, cam_c];
            let mut src_c = Vector3::zeros();
            let mut dst_c = Vector3::zeros();
            for i in 0..3 {
                src_c += src[i];
                dst_c += dst[i];
            }
            src_c /= 3.0;
            dst_c /= 3.0;

            let mut h_mat = Matrix3::<f64>::zeros();
            for i in 0..3 {
                let dp = src[i] - src_c;
                let dq = dst[i] - dst_c;
                h_mat += dp * dq.transpose();
            }
            let svd_h = h_mat.svd(true, true);
            let u = svd_h
                .u
                .ok_or_else(|| cv_core::Error::AlgorithmError("SVD failed in P3P".to_string()))?;
            let vt = svd_h
                .v_t
                .ok_or_else(|| cv_core::Error::AlgorithmError("SVD failed in P3P".to_string()))?;
            let mut r_rot = vt.transpose() * u.transpose();
            if r_rot.determinant() < 0.0 {
                // R = V diag(1, 1, -1) U^T: flip V's last *column*, which is
                // row 2 of V^T. Flipping column 2 of V^T instead gave a matrix
                // that maps none of the points, so on three points (rank-2
                // covariance, this branch about half the time) the true pose
                // was discarded by the check below.
                let mut vt_fix = vt;
                for cc in 0..3 {
                    vt_fix[(2, cc)] = -vt_fix[(2, cc)];
                }
                r_rot = vt_fix.transpose() * u.transpose();
            }
            let t_vec = dst_c - r_rot * src_c;

            // Reject mirrored solutions that fail side reconstruction again.
            let ok = src.iter().zip(dst.iter()).all(|(sp, dq)| {
                let pred = r_rot * sp + t_vec;
                (pred - dq).norm() < tol.max(1e-9)
            });
            if !ok {
                continue;
            }

            results.push(Pose::new(r_rot, t_vec * unit));
        }

        Ok(results)
    }

    /// Estimate absolute camera pose from n 3D-2D correspondences using the EPnP algorithm.
    ///
    /// Ref: Moreno-Noguer, F., Lepetit, V., & Fua, P. (2007).
    /// Accurate non-iterative O(n) solution to the PnP problem. ICCV.
    ///
    /// Needs at least 6 correspondences. The control points are combined from
    /// up to four null-space vectors with the paper's three beta
    /// approximations and Gauss-Newton, and the candidate with the smallest
    /// reprojection error is returned, as OpenCV's `SOLVEPNP_EPNP` does.
    /// Coplanar points are solved through their homography, like
    /// [`solve_pnp_dlt`].
    #[allow(clippy::needless_range_loop)]
    pub fn estimate_epnp<L: LensModel>(
        object_points: &[Vector3<f64>],
        image_points: &[[f64; 2]],
        model: &cv_core::PinholeModel<L>,
    ) -> crate::Result<Pose> {
        let n = object_points.len();
        if n < 4 {
            return Err(cv_core::Error::InvalidInput(
                "At least 4 points required for EPnP".into(),
            ));
        }
        if image_points.len() != n {
            return Err(cv_core::Error::InvalidInput(
                "EPnP needs one image point per object point".into(),
            ));
        }
        // The two SVDs below do not return on non-finite input; one NaN pixel
        // hung this call. Same guard as `solve_pnp_dlt`.
        if object_points
            .iter()
            .any(|p| !p.iter().all(|v| v.is_finite()))
            || image_points.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(cv_core::Error::InvalidInput(
                "EPnP correspondences must be finite".into(),
            ));
        }

        // 1. Choose 4 control points in world coordinates
        // We use the centroid and the principal components for maximum numerical stability.
        let mut centroid = Vector3::zeros();
        for p in object_points {
            centroid += p;
        }
        centroid /= n as f64;

        let mut cw = [Vector3::zeros(); 4];
        cw[0] = centroid;

        // PCA for the other 3 control points
        let mut cov = nalgebra::Matrix3::zeros();
        for p in object_points {
            let d = p - centroid;
            cov += d * d.transpose();
        }
        let svd = cov.svd(true, true);
        let v_t = svd
            .v_t
            .ok_or_else(|| cv_core::Error::AlgorithmError("SVD failed in EPnP".into()))?;
        if !(svd.singular_values[1] > 1e-12 * svd.singular_values[0]) {
            return Err(cv_core::Error::AlgorithmError(
                "estimate_epnp: the object points are collinear".into(),
            ));
        }
        // Coplanar points put the last control point on the centroid, and its
        // coordinates would be a division by rounding error. The pose then
        // follows from the plane's homography instead.
        if svd.singular_values[2] <= 1e-12 * svd.singular_values[0] {
            let object: Vec<Point3<f64>> = object_points.iter().map(|p| (*p).into()).collect();
            let normalized: Vec<Point2<f64>> = image_points
                .iter()
                .map(|p| {
                    let ray = model.unproject(&Point2::new(p[0], p[1]), 1.0);
                    Point2::new(ray.x, ray.y)
                })
                .collect();
            let unit = CameraIntrinsics::new(1.0, 1.0, 0.0, 0.0, 0, 0);
            return solve_pnp_dlt(&object, &normalized, &unit);
        }

        for i in 0..3 {
            let scale = (svd.singular_values[i] / n as f64).sqrt();
            cw[i + 1] = centroid + v_t.row(i).transpose() * scale;
        }

        // 2. Compute barycentric coordinates (alphas) for each point
        let mut m_alphas = nalgebra::DMatrix::<f64>::zeros(3, 3);
        for i in 0..3 {
            let d = cw[i + 1] - cw[0];
            m_alphas.set_column(i, &d);
        }
        let m_alphas_inv = m_alphas
            .try_inverse()
            .ok_or_else(|| cv_core::Error::AlgorithmError("Singular control points".into()))?;

        let mut alphas = Vec::with_capacity(n);
        for p in object_points {
            let res = &m_alphas_inv * (p - cw[0]);
            alphas.push([1.0 - res.sum(), res[0], res[1], res[2]]);
        }

        // 3. Construct the Mx = 0 system
        // We work in normalized camera coordinates (f=1, c=0) to handle distortion properly.
        let mut m = nalgebra::DMatrix::<f64>::zeros(2 * n, 12);
        let mut normalized = Vec::with_capacity(n);

        for i in 0..n {
            let pt_img = nalgebra::Point2::new(image_points[i][0], image_points[i][1]);
            // Unproject to unit depth plane (z=1)
            let pt_norm = model.unproject(&pt_img, 1.0);
            let u = pt_norm.x;
            let v = pt_norm.y;
            // Non-finite intrinsics in `model` reach the SVD this way.
            if !u.is_finite() || !v.is_finite() {
                return Err(cv_core::Error::InvalidInput(
                    "EPnP: an image point does not unproject to a finite ray".into(),
                ));
            }
            normalized.push([u, v]);

            let a = &alphas[i];

            for j in 0..4 {
                // Row 2i: alphaj * cj_x - u * alphaj * cj_z = 0
                m[(2 * i, 3 * j)] = a[j];
                m[(2 * i, 3 * j + 2)] = -u * a[j];

                // Row 2i+1: alphaj * cj_y - v * alphaj * cj_z = 0
                m[(2 * i + 1, 3 * j + 1)] = a[j];
                m[(2 * i + 1, 3 * j + 2)] = -v * a[j];
            }
        }

        // 4. Solve Mx = 0 using SVD to find the nullspace.
        //
        // `M` is `2n x 12`, so the null vector is row 11 of `V^T` - but nalgebra's
        // *thin* SVD returns a `v_t` of shape `min(2n, 12) x 12`, so for n = 4
        // (8 rows) and n = 5 (10 rows) row 11 does not exist and `row(11)`
        // panicked with "Matrix slicing out of bounds". The guard at the top of
        // this function only rejects `n < 4`, so the documented minimum *was*
        // the panic case. Same defect class as the `m x 9` DLT systems in
        // `crate::dlt::smallest_right_singular_vector`; same fix: pad the system
        // with zero rows up to 12 x 12 so the smallest right singular vector is
        // always among the rows `V^T` contains. Zero rows add no constraint, so
        // the null space - and the answer - are unchanged. Above `n = 6` the
        // system is already at least 12 rows tall and needs no padding.
        let m_padded = if m.nrows() < 12 {
            let mut padded = nalgebra::DMatrix::<f64>::zeros(12, 12);
            padded.view_mut((0, 0), (m.nrows(), 12)).copy_from(&m);
            padded
        } else {
            m
        };
        let svd_m = m_padded.svd(false, true);
        let v_t_m = svd_m
            .v_t
            .ok_or_else(|| cv_core::Error::AlgorithmError("SVD failed for M matrix".into()))?;

        // 4b. Refuse a system whose null space has more than one dimension on
        // exact data. Measured singular values of `M` (padded to 12 x 12):
        //
        // | n | dim of null space |
        // | --: | --: |
        // | 4 | 4 |
        // | 5 | 2 |
        // | 6 | 1 |
        // | 8 | 1 |
        //
        // With n < 6 the correspondences do not single out one pose, and
        // returning an arbitrary one is worse than refusing.
        //
        // The *smallest* singular value is not tested. It is zero only for
        // exact projections and grows with the measurement noise, so requiring
        // `sigma_min <= 1e-8 * sigma_max`, as this function used to, refused
        // every real input: 0.001 px of noise on 10 points was "degenerate".
        let sigma_max = svd_m.singular_values.iter().fold(0.0f64, |a, b| a.max(*b));
        let nullity = svd_m
            .singular_values
            .iter()
            .filter(|s| **s <= 1e-10 * sigma_max)
            .count();
        if nullity > 1 || !(sigma_max > 0.0) {
            return Err(cv_core::Error::AlgorithmError(format!(
                "estimate_epnp: {} correspondences give a {}-dimensional null space \
                 for the 12-unknown projection system, so no unique pose exists; \
                 at least 6 correspondences in general position are required",
                n, nullity
            )));
        }

        // 5. The control points in camera coordinates are a combination
        // `sum beta_k v_k` of the four right singular vectors with the
        // smallest singular values. On exact data `v_0` alone is enough; with
        // noise the next ones mix in, and taking `v_0` alone was off by a
        // median of 0.056 rad on 6 points with 0.5 px of noise, against 0.005
        // for this solution and for OpenCV. The betas are the ones that keep
        // the six distances between control points (paper, Sec. 3.3).
        let null: [[Vector3<f64>; 4]; 4] = std::array::from_fn(|k| {
            let row = v_t_m.row(11 - k);
            std::array::from_fn(|c| Vector3::new(row[3 * c], row[3 * c + 1], row[3 * c + 2]))
        });
        let (l, rho) = epnp_distance_system(&null, &cw);

        // 6. One pose per beta approximation, refined; keep the best.
        let mut best: Option<(f64, Pose)> = None;
        for betas in epnp_initial_betas(&l, &rho) {
            let Some(betas) = epnp_refine_betas(&l, &rho, betas) else {
                continue;
            };
            let mut cc = [Vector3::zeros(); 4];
            for (k, v) in null.iter().enumerate() {
                for c in 0..4 {
                    cc[c] += v[c] * betas[k];
                }
            }
            let mut camera: Vec<Vector3<f64>> = alphas
                .iter()
                .map(|a| cc[0] * a[0] + cc[1] * a[1] + cc[2] * a[2] + cc[3] * a[3])
                .collect();
            // The null space fixes the pose up to sign; the scene is in front.
            if camera.iter().map(|p| p.z).sum::<f64>() < 0.0 {
                for p in &mut camera {
                    *p = -*p;
                }
            }
            let Some(pose) = rigid_fit(object_points, &camera) else {
                continue;
            };
            let error: f64 = object_points
                .iter()
                .zip(&normalized)
                .map(|(p, uv)| {
                    let c = pose.rotation * p + pose.translation;
                    if c.z <= 0.0 {
                        return f64::INFINITY;
                    }
                    (c.x / c.z - uv[0]).hypot(c.y / c.z - uv[1])
                })
                .sum();
            if error.is_finite() && best.as_ref().is_none_or(|(e, _)| error < *e) {
                best = Some((error, pose));
            }
        }
        best.map(|(_, pose)| pose).ok_or_else(|| {
            cv_core::Error::AlgorithmError(
                "estimate_epnp: no candidate pose puts the points in front of the camera".into(),
            )
        })
    }
}

/// Products of betas in the order [`epnp_distance_system`] lays out its
/// columns: `b00 b01 b11 b02 b12 b22 b03 b13 b23 b33`.
const EPNP_BETA_PAIRS: [(usize, usize); 10] = [
    (0, 0),
    (0, 1),
    (1, 1),
    (0, 2),
    (1, 2),
    (2, 2),
    (0, 3),
    (1, 3),
    (2, 3),
    (3, 3),
];

/// The six equations `|c_a - c_b|^2 = |w_a - w_b|^2` between control points,
/// linear in the ten products of betas.
fn epnp_distance_system(
    null: &[[Vector3<f64>; 4]; 4],
    world: &[Vector3<f64>; 4],
) -> (nalgebra::SMatrix<f64, 6, 10>, nalgebra::Vector6<f64>) {
    let mut l = nalgebra::SMatrix::<f64, 6, 10>::zeros();
    let mut rho = nalgebra::Vector6::zeros();
    let edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    for (row, &(a, b)) in edges.iter().enumerate() {
        let d: [Vector3<f64>; 4] = std::array::from_fn(|k| null[k][a] - null[k][b]);
        for (col, &(i, j)) in EPNP_BETA_PAIRS.iter().enumerate() {
            l[(row, col)] = d[i].dot(&d[j]) * if i == j { 1.0 } else { 2.0 };
        }
        rho[row] = (world[a] - world[b]).norm_squared();
    }
    (l, rho)
}

/// Least squares on a selection of the columns of `l`.
fn epnp_solve_columns(
    l: &nalgebra::SMatrix<f64, 6, 10>,
    rho: &nalgebra::Vector6<f64>,
    columns: &[usize],
) -> Option<nalgebra::DVector<f64>> {
    let a = DMatrix::from_fn(6, columns.len(), |r, c| l[(r, columns[c])]);
    let svd = a.svd(true, true);
    let eps = 1e-14 * svd.singular_values.max();
    let b = nalgebra::DVector::from_column_slice(rho.as_slice());
    svd.solve(&b, eps).ok()
}

/// The paper's three starting points: the solution is dominated by one, two or
/// three null vectors. Same linearisations as OpenCV's `find_betas_approx_*`.
fn epnp_initial_betas(
    l: &nalgebra::SMatrix<f64, 6, 10>,
    rho: &nalgebra::Vector6<f64>,
) -> Vec<nalgebra::Vector4<f64>> {
    let mut out = Vec::with_capacity(3);
    if let Some(x) = epnp_solve_columns(l, rho, &[0, 1, 3, 6]) {
        let sign = if x[0] < 0.0 { -1.0 } else { 1.0 };
        let b0 = x[0].abs().sqrt();
        out.push(nalgebra::Vector4::new(
            b0,
            sign * x[1] / b0,
            sign * x[2] / b0,
            sign * x[3] / b0,
        ));
    }
    for columns in [&[0usize, 1, 2][..], &[0, 1, 2, 3, 4][..]] {
        let Some(x) = epnp_solve_columns(l, rho, columns) else {
            continue;
        };
        let sign = if x[0] < 0.0 { -1.0 } else { 1.0 };
        let mut b0 = x[0].abs().sqrt();
        let b1 = (sign * x[2]).max(0.0).sqrt();
        if x[1] < 0.0 {
            b0 = -b0;
        }
        let b2 = if columns.len() > 3 { x[3] / b0 } else { 0.0 };
        out.push(nalgebra::Vector4::new(b0, b1, b2, 0.0));
    }
    out
}

/// Gauss-Newton on the six distance equations over the four betas. `None` when
/// the iteration leaves the finite numbers (a vanishing leading beta).
fn epnp_refine_betas(
    l: &nalgebra::SMatrix<f64, 6, 10>,
    rho: &nalgebra::Vector6<f64>,
    mut betas: nalgebra::Vector4<f64>,
) -> Option<nalgebra::Vector4<f64>> {
    for _ in 0..5 {
        // Checked before the SVD, which does not return on non-finite input.
        if !betas.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut jacobian = nalgebra::Matrix6x4::<f64>::zeros();
        let mut residual = *rho;
        for (col, &(i, j)) in EPNP_BETA_PAIRS.iter().enumerate() {
            for row in 0..6 {
                let v = l[(row, col)];
                residual[row] -= v * betas[i] * betas[j];
                jacobian[(row, i)] += v * betas[j];
                jacobian[(row, j)] += v * betas[i];
            }
        }
        let svd = jacobian.svd(true, true);
        let eps = 1e-14 * svd.singular_values.max();
        betas += svd.solve(&residual, eps).ok()?;
    }
    betas.iter().all(|v| v.is_finite()).then_some(betas)
}

/// Rotation and translation minimising `sum |R src + t - dst|^2`.
fn rigid_fit(src: &[Vector3<f64>], dst: &[Vector3<f64>]) -> Option<Pose> {
    let n = src.len() as f64;
    let src_mean = src.iter().sum::<Vector3<f64>>() / n;
    let dst_mean = dst.iter().sum::<Vector3<f64>>() / n;
    let mut h = Matrix3::<f64>::zeros();
    for (s, d) in src.iter().zip(dst) {
        h += (d - dst_mean) * (s - src_mean).transpose();
    }
    if !h.iter().all(|v| v.is_finite()) {
        return None;
    }
    let svd = h.svd(true, true);
    let (mut u, v_t) = (svd.u?, svd.v_t?);
    if (u * v_t).determinant() < 0.0 {
        u.column_mut(2).neg_mut();
    }
    let r = u * v_t;
    Some(Pose::new(r, dst_mean - r * src_mean))
}

fn sample_unique_indices(n: usize, k: usize, seed: u64) -> Vec<usize> {
    let mut out = Vec::with_capacity(k);
    let mut used = vec![false; n];
    let mut state = seed ^ 0x9e3779b97f4a7c15;
    while out.len() < k {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        // The low bits of a power-of-two-modulus LCG have short periods: with
        // `state % n` and n = 2^m the whole sample was a function of
        // `seed mod n`, so RANSAC drew only n distinct samples however many
        // iterations it ran. The high bits are well mixed.
        let idx = ((state >> 33) as usize) % n;
        if !used[idx] {
            used[idx] = true;
            out.push(idx);
        }
    }
    out
}

#[cfg(test)]
mod dlt_planar_tests {
    use super::*;

    fn intrinsics() -> CameraIntrinsics {
        CameraIntrinsics::new(800.0, 810.0, 320.0, 240.0, 640, 480)
    }

    #[test]
    fn test_dlt_planar_target_low_reprojection_error() {
        // Regression: for planar targets (z=0 chessboard-style), plain DLT is
        // rank-deficient and previously returned poses with ~1000 px error.
        let intr = intrinsics();
        let r_true = Rotation3::from_axis_angle(
            &nalgebra::Unit::new_normalize(Vector3::new(1.0, 2.0, 3.0)),
            0.09,
        )
        .into_inner();
        let t_true = Vector3::new(0.1, -0.05, 2.0);

        // 7x7 grid of planar object points at z = 0.
        let object_points: Vec<Point3<f64>> = (0..49)
            .map(|i| {
                Point3::new(
                    (i % 7) as f64 * 0.03 - 0.09,
                    (i / 7) as f64 * 0.03 - 0.09,
                    0.0,
                )
            })
            .collect();

        let image_points: Vec<Point2<f64>> = object_points
            .iter()
            .map(|p| {
                let pc = r_true * p.coords + t_true;
                let pr = intr.project(&Point3::from(pc));
                Point2::new(pr.x, pr.y)
            })
            .collect();

        let pose = solve_pnp_dlt(&object_points, &image_points, &intr).unwrap();

        // Reprojection error with the recovered pose must be tiny.
        let r_rec = pose.rotation_matrix();
        let mut err_sq = 0.0;
        for (obj, img) in object_points.iter().zip(image_points.iter()) {
            let pc = r_rec * obj.coords + pose.translation;
            if pc[2] <= 0.0 {
                panic!("recovered pose places point behind camera");
            }
            let pr = intr.project(&Point3::from(pc));
            err_sq += (pr.x - img.x).powi(2) + (pr.y - img.y).powi(2);
        }
        let rms = (err_sq / object_points.len() as f64).sqrt();
        assert!(rms < 1e-3, "planar DLT reprojection RMS too large: {}", rms);
    }

    #[test]
    fn test_dlt_non_planar_low_reprojection_error() {
        let intr = intrinsics();
        let r_true = Rotation3::from_axis_angle(
            &nalgebra::Unit::new_normalize(Vector3::new(-2.0, 1.0, 0.5)),
            0.19,
        )
        .into_inner();
        let t_true = Vector3::new(0.2, 0.1, 2.5);

        // Non-planar cloud: two offset grids.
        let mut object_points: Vec<Point3<f64>> = Vec::new();
        for i in 0..36 {
            let x = (i % 6) as f64 * 0.04 - 0.1;
            let y = (i / 6) as f64 * 0.04 - 0.1;
            let z = if i % 2 == 0 { 0.0 } else { 0.08 };
            object_points.push(Point3::new(x, y, z));
        }

        let image_points: Vec<Point2<f64>> = object_points
            .iter()
            .map(|p| {
                let pc = r_true * p.coords + t_true;
                let pr = intr.project(&Point3::from(pc));
                Point2::new(pr.x, pr.y)
            })
            .collect();

        let pose = solve_pnp_dlt(&object_points, &image_points, &intr).unwrap();
        let r_rec = pose.rotation_matrix();
        let mut err_sq = 0.0;
        for (obj, img) in object_points.iter().zip(image_points.iter()) {
            let pc = r_rec * obj.coords + pose.translation;
            let pr = intr.project(&Point3::from(pc));
            err_sq += (pr.x - img.x).powi(2) + (pr.y - img.y).powi(2);
        }
        let rms = (err_sq / object_points.len() as f64).sqrt();
        assert!(
            rms < 1e-3,
            "non-planar DLT reprojection RMS too large: {}",
            rms
        );
    }
}

#[cfg(test)]
mod p3p_tests {
    use super::*;

    fn model() -> cv_core::PinholeModel {
        cv_core::PinholeModel {
            intrinsics: CameraIntrinsics::new(800.0, 810.0, 320.0, 240.0, 640, 480),
            distortion: cv_core::Distortion::none(),
        }
    }

    #[test]
    fn test_p3p_recovers_ground_truth() {
        let r_true = Rotation3::from_axis_angle(
            &nalgebra::Unit::new_normalize(Vector3::new(1.0, 2.0, 3.0)),
            0.3,
        )
        .into_inner();
        let t_true = Vector3::new(0.2, -0.1, 3.0);

        let obj = [
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(0.5, 0.0, 0.1),
            Vector3::new(0.1, 0.6, -0.05),
        ];

        let m = model();
        let mut img = [[0.0f64; 2]; 3];
        for i in 0..3 {
            let pc = r_true * obj[i] + t_true;
            let pr = m.intrinsics.project(&Point3::from(pc));
            img[i] = [pr.x, pr.y];
        }

        let poses = PnpSolver::estimate_p3p(&obj, &img, &m).expect("P3P should not error");

        assert!(!poses.is_empty(), "P3P must return at least one solution");
        // The ground-truth pose must be among the (up to 4) candidates.
        let matched = poses.iter().any(|pose| {
            let rel = r_true.transpose() * pose.rotation_matrix();
            let ang = ((rel[(0, 0)] + rel[(1, 1)] + rel[(2, 2)]) / 2.0)
                .clamp(-1.0, 1.0)
                .acos();
            ang < 1e-6 && (pose.translation - t_true).norm() < 1e-9
        });
        assert!(matched, "ground-truth pose missing from P3P candidates");
    }

    #[test]
    fn test_p3p_rejects_degenerate_input() {
        let m = model();
        // Duplicate object point -> zero-length side must be rejected.
        let obj = [
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(1.0, 1.0, 0.0),
        ];
        let img = [[100.0, 100.0], [100.0, 100.0], [300.0, 250.0]];
        assert!(PnpSolver::estimate_p3p(&obj, &img, &m).is_err());
    }
}
