//! Camera calibration module
//!
//! Provides functionality for camera calibration using planar patterns (chessboards)
//! and refinement of calibration results through iterative optimization.

use crate::Result;
use crate::calibration_solver::{self, Eye, Fixed, Loss, Rig, sights};
use crate::new_camera::require_camera;
use cv_core::{
    CameraIntrinsics, Distortion, ExtendedDistortion, FisheyeDistortion, LensModel, Pose,
};
use image::GrayImage;
use nalgebra::{DMatrix, Matrix3, Point2, Point3};
use rayon::prelude::*;
use std::path::Path;

use crate::pattern::find_chessboard_corners;

/// A calibrated camera, with the pose of the pattern in every view. The lens
/// is a [`LensModel`], by default the five-coefficient [`Distortion`].
#[derive(Debug, Clone)]
pub struct CameraCalibrationResult<L = Distortion> {
    pub intrinsics: CameraIntrinsics,
    pub extrinsics: Vec<Pose>,
    pub distortion: L,
    pub rms_reprojection_error: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CameraCalibrationOptions {
    /// Enforce fx/fy to match this ratio (fx = ratio * fy).
    pub fix_aspect_ratio: Option<f64>,
    /// Enforce principal point to these pixel coordinates.
    pub fix_principal_point: Option<(f64, f64)>,
    /// Start from this camera instead of estimating one, `CALIB_USE_INTRINSIC_GUESS`.
    /// What the options below fix keeps the value it has here. A stereo calibration
    /// starts both cameras from it.
    pub initial: Option<(CameraIntrinsics, Distortion)>,
    /// Fix tangential distortion coefficients (p1, p2) to zero
    pub zero_tangent_dist: bool,
    /// Fix focal length (fx, fy) during optimization: at that of `initial`, or else at a
    /// closed-form estimate, which ignores the lens and is rough
    pub fix_focal_length: bool,
    /// Fix radial distortion coefficient k1
    pub fix_k1: bool,
    /// Fix radial distortion coefficient k2
    pub fix_k2: bool,
    /// Fix radial distortion coefficient k3
    pub fix_k3: bool,
}

#[derive(Debug, Clone)]
pub struct CalibrationFileReport {
    pub total_images: usize,
    pub used_images: usize,
    pub rejected_images: Vec<usize>,
}

/// Generate 3D object points for a planar chessboard pattern
///
/// The object points are generated in the plane z=0, with x ranging from 0 to
/// (cols-1)*square_size and y ranging from 0 to (rows-1)*square_size.
pub fn generate_chessboard_object_points(
    pattern_size: (usize, usize),
    square_size: f64,
) -> Vec<Point3<f64>> {
    let (cols, rows) = pattern_size;
    let mut points = Vec::with_capacity(cols * rows);
    for y in 0..rows {
        for x in 0..cols {
            points.push(Point3::new(
                x as f64 * square_size,
                y as f64 * square_size,
                0.0,
            ));
        }
    }
    points
}

/// Calibrate camera using planar homographies with default options
///
/// Requires at least 3 views of a planar pattern with 4 or more correspondences
/// per view.
pub fn calibrate_camera_planar(
    object_points: &[Vec<Point3<f64>>],
    image_points: &[Vec<Point2<f64>>],
    image_size: (u32, u32),
) -> Result<CameraCalibrationResult> {
    calibrate_camera_planar_with_options(
        object_points,
        image_points,
        image_size,
        CameraCalibrationOptions::default(),
    )
}

/// Calibrate camera using planar homographies with options
///
/// The method requires at least 3 views of a planar pattern with 4 or more
/// correspondences per view. Object points must have z=0 (planar).
///
/// Without [`CameraCalibrationOptions::initial`] the refinement runs from two
/// closed-form estimates of the camera, and the result with the lower
/// reprojection error is returned.
pub fn calibrate_camera_planar_with_options(
    object_points: &[Vec<Point3<f64>>],
    image_points: &[Vec<Point2<f64>>],
    image_size: (u32, u32),
    options: CameraCalibrationOptions,
) -> Result<CameraCalibrationResult> {
    let starts = initial_calibrations(object_points, image_points, image_size, &options)?;
    calibrate_from(starts, object_points, image_points, options)
}

/// The best of the starts and of what they lead to. This estimates the
/// distortion, which the closed-form solver leaves at zero.
fn calibrate_from(
    starts: Vec<CameraCalibrationResult>,
    object_points: &[Vec<Point3<f64>>],
    image_points: &[Vec<Point2<f64>>],
    options: CameraCalibrationOptions,
) -> Result<CameraCalibrationResult> {
    let refined: Vec<_> = starts
        .par_iter()
        .map(|start| {
            refine_camera_calibration_iterative_with_options(
                start,
                object_points,
                image_points,
                MAX_ITERATIONS,
                options,
            )
        })
        .collect();
    best_calibration(refined.into_iter().flatten().chain(starts)).ok_or_else(|| {
        cv_core::Error::AlgorithmError(
            "calibrate_camera_planar produced non-finite or degenerate calibration".to_string(),
        )
    })
}

/// The valid calibration with the lowest reprojection error, the first of
/// equal ones.
fn best_calibration<L>(
    results: impl IntoIterator<Item = CameraCalibrationResult<L>>,
) -> Option<CameraCalibrationResult<L>> {
    results
        .into_iter()
        .filter(is_valid_camera_calibration)
        .min_by(|a, b| {
            a.rms_reprojection_error
                .total_cmp(&b.rms_reprojection_error)
        })
}

/// Bound on the refinement, which stops by itself when it has converged.
pub(crate) const MAX_ITERATIONS: usize = 300;

fn require_planar_views(
    object_points: &[Vec<Point3<f64>>],
    image_points: &[Vec<Point2<f64>>],
) -> Result<()> {
    if object_points.len() != image_points.len() || object_points.len() < 3 {
        return Err(cv_core::Error::AlgorithmError(
            "calibrate_camera_planar needs >=3 views with matching point sets".to_string(),
        ));
    }
    for (obj, img) in object_points.iter().zip(image_points.iter()) {
        if obj.len() != img.len() || obj.len() < 4 {
            return Err(cv_core::Error::AlgorithmError(
                "each calibration view needs >=4 correspondences".to_string(),
            ));
        }
        if obj.iter().any(|p| p.z.abs() > 1e-9) {
            return Err(cv_core::Error::AlgorithmError(
                "calibrate_camera_planar expects planar object points (z=0)".to_string(),
            ));
        }
    }
    Ok(())
}

/// The cameras from which [`calibrate_camera_planar_with_options`] starts:
/// the given one, or closed-form estimates without distortion.
fn initial_calibrations(
    object_points: &[Vec<Point3<f64>>],
    image_points: &[Vec<Point2<f64>>],
    image_size: (u32, u32),
    options: &CameraCalibrationOptions,
) -> Result<Vec<CameraCalibrationResult>> {
    require_planar_views(object_points, image_points)?;
    if let Some((camera, mut lens)) = options.initial {
        let (fx, fy, cx, cy) = (camera.fx, camera.fy, camera.cx, camera.cy);
        let k = Matrix3::new(fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0);
        let intrinsics = constrained_camera(&k, image_size, options)?;
        require_camera(&intrinsics)?;
        if options.zero_tangent_dist {
            (lens.p1, lens.p2) = (0.0, 0.0);
        }
        let extrinsics = board_poses(object_points, image_points, &intrinsics, &lens)?;
        return Ok(vec![CameraCalibrationResult {
            rms_reprojection_error: compute_rms_reprojection(
                &intrinsics,
                &extrinsics,
                &lens,
                object_points,
                image_points,
            )?,
            intrinsics,
            extrinsics,
            distortion: lens,
        }]);
    }

    let homographies = object_points
        .iter()
        .zip(image_points)
        .map(|(obj, img)| {
            let plane: Vec<Point2<f64>> = obj.iter().map(|p| Point2::new(p.x, p.y)).collect();
            estimate_homography_dlt(&plane, img)
        })
        .collect::<Result<Vec<_>>>()?;

    // Zhang's closed form needs the absolute conic `B` it solves for to be
    // definite. With few or nearly fronto-parallel views it often is not, and
    // then `sqrt(lambda / B11)` is NaN. With few views through a strong lens
    // it can also put the principal point far outside the image, from where
    // the refinement ends in a wrong minimum. OpenCV never uses Zhang's form:
    // it fixes the principal point at the image centre, solves the two focal
    // lengths from the vanishing points (`initIntrinsicParams2D`) and lets the
    // bundle adjustment free the rest. Neither start always leads to the
    // better minimum, so both are tried.
    let zhang = intrinsics_from_planar_homographies(&homographies).and_then(|k| {
        if is_plausible_camera_matrix(&k) {
            Ok(k)
        } else {
            Err(cv_core::Error::AlgorithmError(
                "the closed form of Zhang gives no camera".to_string(),
            ))
        }
    });
    let mut starts = Vec::with_capacity(2);
    let mut failure = None;
    for k in [zhang, opencv_initial_intrinsics(&homographies, image_size)] {
        let start = k
            .and_then(|k| constrained_camera(&k, image_size, options))
            .and_then(|intrinsics| {
                closed_form_poses(intrinsics, &homographies, object_points, image_points)
            });
        match start {
            Ok(start) => starts.push(start),
            Err(e) => failure = Some(e),
        }
    }
    match failure {
        Some(e) if starts.is_empty() => Err(e),
        _ => Ok(starts),
    }
}

/// The camera closest to `k` that has the aspect ratio and the principal point
/// that `options` fix.
fn constrained_camera(
    k: &Matrix3<f64>,
    image_size: (u32, u32),
    options: &CameraCalibrationOptions,
) -> Result<CameraIntrinsics> {
    let mut fx = k[(0, 0)];
    let mut fy = k[(1, 1)];
    let mut cx = k[(0, 2)];
    let mut cy = k[(1, 2)];
    if let Some(ratio) = options.fix_aspect_ratio {
        check_ratio(ratio)?;
        // Closest constrained fit to unconstrained (fx, fy) under fx = ratio * fy.
        fy = (ratio * fx + fy) / (ratio * ratio + 1.0);
        fx = ratio * fy;
    }
    if let Some((fixed_cx, fixed_cy)) = options.fix_principal_point {
        if !fixed_cx.is_finite() || !fixed_cy.is_finite() {
            return Err(cv_core::Error::AlgorithmError(
                "fix_principal_point must be finite".to_string(),
            ));
        }
        cx = fixed_cx;
        cy = fixed_cy;
    }
    Ok(CameraIntrinsics::new(
        fx,
        fy,
        cx,
        cy,
        image_size.0,
        image_size.1,
    ))
}

/// A calibration without distortion, with the poses that the homographies give.
fn closed_form_poses(
    intrinsics: CameraIntrinsics,
    homographies: &[Matrix3<f64>],
    object_points: &[Vec<Point3<f64>>],
    image_points: &[Vec<Point2<f64>>],
) -> Result<CameraCalibrationResult> {
    // A calibration that converged to a zero focal length would otherwise hand
    // back the identity here, leaving every pixel un-normalised - so the
    // extrinsic solve below ran in normalised coordinates while reporting a
    // plausible reprojection error.
    let k_inv = intrinsics.try_inverse_matrix().ok_or_else(|| {
        cv_core::Error::AlgorithmError(format!(
            "calibration produced singular intrinsics (fx={}, fy={})",
            intrinsics.fx, intrinsics.fy
        ))
    })?;
    let extrinsics = homographies
        .iter()
        .map(|h| extrinsics_from_homography(&k_inv, h))
        .collect::<Result<Vec<_>>>()?;
    let distortion = Distortion::none();
    let result = CameraCalibrationResult {
        rms_reprojection_error: compute_rms_reprojection(
            &intrinsics,
            &extrinsics,
            &distortion,
            object_points,
            image_points,
        )?,
        intrinsics,
        extrinsics,
        distortion,
    };
    if !is_valid_camera_calibration(&result) {
        return Err(cv_core::Error::AlgorithmError(
            "calibrate_camera_planar produced non-finite or degenerate calibration".to_string(),
        ));
    }
    Ok(result)
}

/// What [`calibrate_camera_extended`] fits, as the flags of
/// `cv::calibrateCamera` say it.
///
/// ```
/// use cv_calib3d::ExtendedCalibrationOptions;
///
/// // The rational model without k6: CALIB_RATIONAL_MODEL | CALIB_FIX_K6.
/// let mut options = ExtendedCalibrationOptions { rational: true, ..Default::default() };
/// options.fix_coefficients[7] = true;
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct ExtendedCalibrationOptions {
    /// The options of the five-coefficient calibration.
    pub base: CameraCalibrationOptions,
    /// Fit k4, k5 and k6: `CALIB_RATIONAL_MODEL`.
    pub rational: bool,
    /// Fit s1 to s4: `CALIB_THIN_PRISM_MODEL`.
    pub thin_prism: bool,
    /// Fit tau_x and tau_y: `CALIB_TILTED_MODEL`.
    pub tilted: bool,
    /// Start from this camera instead of estimating one, which is
    /// `CALIB_USE_INTRINSIC_GUESS`. What is fixed keeps the values it has,
    /// unless `base` gives another one. Without it, that of `base` is used.
    pub initial: Option<(CameraIntrinsics, ExtendedDistortion)>,
    /// Keep these coefficients at the values of `initial`, or else at zero, in
    /// the order k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, tau_x, tau_y:
    /// `CALIB_FIX_K1` and so on.
    pub fix_coefficients: [bool; 14],
}

impl ExtendedCalibrationOptions {
    /// [`fixed_parameters`] for the model with fourteen coefficients.
    pub(crate) fn fixed(&self) -> Fixed {
        let mut fixed = fixed_parameters(&self.base);
        fixed.lens[5..8].fill(!self.rational);
        fixed.lens[8..12].fill(!self.thin_prism);
        fixed.lens[12..14].fill(!self.tilted);
        for (fixed, keep) in fixed.lens.iter_mut().zip(self.fix_coefficients) {
            *fixed |= keep;
        }
        fixed
    }
}

/// Calibrates a camera with rational, thin-prism or tilted-sensor distortion
/// from planar views.
///
/// Needs views of at least four points each, with `z = 0`: at least three, or
/// one with [`initial`](ExtendedCalibrationOptions::initial). Without that it
/// fits the five coefficients, then these with each extra model, and so on up
/// to all that were asked for, each time from no distortion and from the next
/// smaller fits. It keeps the best result: a larger model never fits worse than
/// one that it contains. The extra coefficients take part of each other's
/// effect, so many different sets fit a few views equally well: compare
/// reprojection errors rather than coefficients.
///
/// The radial part of the lens can be inverted up to the farthest point of the
/// views, see [`LensModel::folds_within`]: its slope stays above 0.01, unless
/// that of `initial` does not. `cv::calibrateCamera` does not ask for that: on
/// few or noisy views its rational model often reaches a lower error with a
/// pole in the middle of the image, with which images cannot be undistorted.
///
/// ```
/// use cv_calib3d::{
///     ExtendedCalibrationOptions, calibrate_camera_extended, generate_chessboard_object_points,
///     project_points_with_distortion,
/// };
/// use cv_core::{CameraIntrinsics, ExtendedDistortion, Pose};
/// use nalgebra::{Rotation3, Vector3};
///
/// let k = CameraIntrinsics::new(500.0, 505.0, 322.0, 238.0, 640, 480);
/// let lens = ExtendedDistortion::from_slice(&[0.9, 0.3, 0.0, 0.0, 0.02, 1.2, 0.5, 0.08]).unwrap();
/// let board = generate_chessboard_object_points((9, 6), 0.05);
/// let views: Vec<_> = [[0.3, 0.1, 0.0], [-0.3, 0.2, 0.1], [0.1, -0.4, 0.2], [0.2, 0.4, -0.1]]
///     .iter()
///     .map(|r| {
///         let rotation = Rotation3::from_scaled_axis(Vector3::from(*r)).into_inner();
///         let pose = Pose::new(rotation, Vector3::new(-0.2, -0.12, 0.4));
///         project_points_with_distortion(&board, &k, &pose, &lens).unwrap()
///     })
///     .collect();
/// let options = ExtendedCalibrationOptions { rational: true, ..Default::default() };
/// let boards = vec![board; views.len()];
/// let camera = calibrate_camera_extended(&boards, &views, (640, 480), options).unwrap();
/// assert!(camera.rms_reprojection_error < 1e-3);
/// assert!((camera.intrinsics.fx - k.fx).abs() < 0.1);
/// ```
pub fn calibrate_camera_extended(
    object_points: &[Vec<Point3<f64>>],
    image_points: &[Vec<Point2<f64>>],
    image_size: (u32, u32),
    options: ExtendedCalibrationOptions,
) -> Result<CameraCalibrationResult<ExtendedDistortion>> {
    let fixed = options.fixed();
    let refine = |start: &CameraCalibrationResult<ExtendedDistortion>, fixed: &Fixed| {
        refine_calibration(start, object_points, image_points, fixed, MAX_ITERATIONS)
    };
    let missing =
        || cv_core::Error::AlgorithmError("calibrate_camera_extended found no camera".into());
    let initial = options.initial.or_else(|| {
        let (camera, lens) = options.base.initial?;
        Some((camera, ExtendedDistortion::from(lens)))
    });
    let least = if initial.is_some() { 1 } else { 3 };
    check_views(object_points, image_points, least)?;
    if let Some(initial) = initial {
        let start = guessed_calibration(object_points, image_points, initial, &options.base)?;
        return Some(refine(&start, &fixed)?)
            .filter(is_valid_camera_calibration)
            .ok_or_else(missing);
    }

    let closed_forms: Vec<_> =
        initial_calibrations(object_points, image_points, image_size, &options.base)?
            .into_iter()
            .map(|start| CameraCalibrationResult {
                intrinsics: start.intrinsics,
                extrinsics: start.extrinsics,
                distortion: ExtendedDistortion::from(start.distortion),
                rms_reprojection_error: start.rms_reprojection_error,
            })
            .collect();
    // The models have several minima. The five coefficients are fitted from
    // every closed form, each set of extra parts from the first of them and
    // from the best fit without each part. The number of a set has one bit for
    // each part, so smaller sets come first.
    let mut parts = vec![5..8, 8..12, 12..14];
    parts.retain(|part| fixed.lens[part.clone()].contains(&false));
    let mut fits: Vec<CameraCalibrationResult<ExtendedDistortion>> = Vec::new();
    for set in 0..1usize << parts.len() {
        let mut model = fixed;
        let from = if set == 0 { closed_forms.len() } else { 1 };
        let mut starts: Vec<_> = closed_forms.iter().take(from).collect();
        for (i, part) in parts.iter().enumerate() {
            if set & (1 << i) == 0 {
                model.lens[part.clone()].fill(true);
            } else {
                starts.push(&fits[set ^ (1 << i)]);
            }
        }
        let results: Vec<_> = starts
            .into_par_iter()
            .map(|start| refine(start, &model))
            .collect::<Result<_>>()?;
        fits.push(best_calibration(results).ok_or_else(missing)?);
    }
    fits.pop().ok_or_else(missing)
}

fn check_ratio(ratio: f64) -> Result<()> {
    if ratio.is_finite() && ratio > 0.0 {
        return Ok(());
    }
    Err(cv_core::Error::AlgorithmError(
        "fix_aspect_ratio must be finite and > 0".into(),
    ))
}

/// The start of a calibration from a camera that is roughly known.
fn guessed_calibration(
    object_points: &[Vec<Point3<f64>>],
    image_points: &[Vec<Point2<f64>>],
    (mut intrinsics, mut distortion): (CameraIntrinsics, ExtendedDistortion),
    options: &CameraCalibrationOptions,
) -> Result<CameraCalibrationResult<ExtendedDistortion>> {
    if let Some(center) = options.fix_principal_point {
        (intrinsics.cx, intrinsics.cy) = center;
    }
    // As in OpenCV, fy is the one that counts.
    if let Some(ratio) = options.fix_aspect_ratio {
        check_ratio(ratio)?;
        intrinsics.fx = ratio * intrinsics.fy;
    }
    if options.zero_tangent_dist {
        let mut c = distortion.coefficients();
        c[2..4].fill(0.0);
        distortion = ExtendedDistortion::from_coefficients(c);
    }
    crate::new_camera::require_camera(&intrinsics)?;
    Ok(CameraCalibrationResult {
        extrinsics: board_poses(object_points, image_points, &intrinsics, &distortion)?,
        intrinsics,
        distortion,
        rms_reprojection_error: f64::INFINITY,
    })
}

/// Refuses views that no planar calibration can use.
pub(crate) fn check_views(
    object_points: &[Vec<Point3<f64>>],
    image_points: &[Vec<Point2<f64>>],
    least: usize,
) -> Result<()> {
    if object_points.len() != image_points.len() || object_points.len() < least {
        return Err(cv_core::Error::InvalidInput(format!(
            "calibration needs the pattern and its image for at least {least} views, got {} and {}",
            object_points.len(),
            image_points.len()
        )));
    }
    for (view, (object, image)) in object_points.iter().zip(image_points).enumerate() {
        let finite = object
            .iter()
            .all(|p| p.x.is_finite() && p.y.is_finite() && p.z.abs() <= 1e-9)
            && image.iter().all(|p| p.x.is_finite() && p.y.is_finite());
        if object.len() != image.len() || object.len() < 4 || !finite {
            return Err(cv_core::Error::InvalidInput(format!(
                "calibration view {view} needs at least four finite points with z = 0, each \
                 with its place in the image"
            )));
        }
    }
    Ok(())
}

/// Options of [`calibrate_camera_fisheye`].
#[derive(Debug, Clone, Copy, Default)]
pub struct FisheyeCalibrationOptions {
    /// Start from this camera instead of estimating one. Fixed parameters keep
    /// the values it has.
    pub initial: Option<(CameraIntrinsics, FisheyeDistortion)>,
    /// Keep the focal lengths of `initial`.
    pub fix_focal_length: bool,
    /// Keep the principal point of `initial`, or else the image centre.
    pub fix_principal_point: bool,
    /// Keep k1 to k4 at the values of `initial`, or else at zero.
    pub fix_k: [bool; 4],
}

/// Calibrates a fisheye camera, with the lens model of [`FisheyeDistortion`],
/// from planar views.
///
/// Needs at least three views of at least four points each, with `z = 0`, less
/// than 90 degrees from the axis. There is no skew: it is the calibration of
/// `cv::fisheye::calibrate` with `CALIB_FIX_SKEW`.
///
/// ```
/// use cv_calib3d::{
///     FisheyeCalibrationOptions, calibrate_camera_fisheye, generate_chessboard_object_points,
///     project_points_with_distortion,
/// };
/// use cv_core::{CameraIntrinsics, FisheyeDistortion, Pose};
/// use nalgebra::{Rotation3, Vector3};
///
/// let k = CameraIntrinsics::new(300.0, 301.0, 322.0, 238.0, 640, 480);
/// let lens = FisheyeDistortion::new(0.05, -0.01, 0.002, -0.0005);
/// let board = generate_chessboard_object_points((9, 6), 0.1);
/// let views: Vec<_> = [[0.3, 0.1, 0.0], [-0.3, 0.2, 0.1], [0.1, -0.4, 0.2], [0.2, 0.4, -0.1]]
///     .iter()
///     .map(|r| {
///         let rotation = Rotation3::from_scaled_axis(Vector3::from(*r)).into_inner();
///         let pose = Pose::new(rotation, Vector3::new(-0.4, -0.25, 0.4));
///         project_points_with_distortion(&board, &k, &pose, &lens).unwrap()
///     })
///     .collect();
/// let boards = vec![board; views.len()];
/// let options = FisheyeCalibrationOptions::default();
/// let camera = calibrate_camera_fisheye(&boards, &views, (640, 480), options).unwrap();
/// assert!((camera.intrinsics.fx - k.fx).abs() < 1e-6);
/// assert!((camera.distortion.k1 - lens.k1).abs() < 1e-6);
/// ```
pub fn calibrate_camera_fisheye(
    object_points: &[Vec<Point3<f64>>],
    image_points: &[Vec<Point2<f64>>],
    image_size: (u32, u32),
    options: FisheyeCalibrationOptions,
) -> Result<CameraCalibrationResult<FisheyeDistortion>> {
    check_views(object_points, image_points, 3)?;

    // The scale between pixels and angles is unknown. OpenCV starts from 90
    // degrees at the edge of the longer side; trying narrower and wider lenses
    // too avoids poor starts when that is far off.
    let starts = match options.initial {
        Some(camera) => vec![camera],
        None => {
            let (w, h) = (f64::from(image_size.0), f64::from(image_size.1));
            let half = 0.5 * w.max(h);
            [90.0_f64, 60.0, 40.0, 120.0]
                .map(|edge| {
                    let f = half / edge.to_radians();
                    (
                        CameraIntrinsics::new(
                            f,
                            f,
                            0.5 * w - 0.5,
                            0.5 * h - 0.5,
                            image_size.0,
                            image_size.1,
                        ),
                        FisheyeDistortion::none(),
                    )
                })
                .to_vec()
        }
    };
    let fixed = fisheye_fixed_parameters(&options);

    let mut best: Option<CameraCalibrationResult<FisheyeDistortion>> = None;
    let mut failure = None;
    for (intrinsics, lens) in starts {
        let attempt =
            board_poses(object_points, image_points, &intrinsics, &lens).and_then(|extrinsics| {
                let start = CameraCalibrationResult {
                    intrinsics,
                    extrinsics,
                    distortion: lens,
                    rms_reprojection_error: f64::INFINITY,
                };
                refine_calibration(&start, object_points, image_points, &fixed, MAX_ITERATIONS)
            });
        match attempt {
            Ok(result) if is_valid_camera_calibration(&result) => {
                if best.as_ref().is_none_or(|b| {
                    result.rms_reprojection_error < b.rms_reprojection_error * (1.0 - 1e-9)
                }) {
                    best = Some(result);
                }
            }
            Ok(_) => {}
            Err(e) => failure = Some(e),
        }
    }
    best.ok_or_else(|| {
        failure.unwrap_or_else(|| {
            cv_core::Error::AlgorithmError("calibrate_camera_fisheye found no camera".into())
        })
    })
}

/// The pose of every planar view under a given camera.
pub(crate) fn board_poses<L: LensModel>(
    object_points: &[Vec<Point3<f64>>],
    image_points: &[Vec<Point2<f64>>],
    intrinsics: &CameraIntrinsics,
    lens: &L,
) -> Result<Vec<Pose>> {
    if intrinsics.try_inverse_matrix().is_none() {
        return Err(cv_core::Error::InvalidInput(
            "the camera has no focal length".into(),
        ));
    }
    object_points
        .par_iter()
        .zip(image_points)
        .map(|(object, image)| {
            // Rays near 90 degrees have huge tangents, and would be all that a
            // least-squares homography listens to.
            const MAX_TANGENT: f64 = 4.0;
            let (plane, rays): (Vec<_>, Vec<_>) = object
                .iter()
                .zip(image)
                .filter_map(|(p, q)| {
                    let x = (q.x - intrinsics.cx) / intrinsics.fx;
                    let y = (q.y - intrinsics.cy) / intrinsics.fy;
                    let (x, y) = lens.undistort(x, y)?;
                    (x.hypot(y) < MAX_TANGENT).then(|| (Point2::new(p.x, p.y), Point2::new(x, y)))
                })
                .unzip();
            let mut h = estimate_homography_dlt(&plane, &rays)?;
            // The board is in front of the camera.
            let depth: f64 = plane
                .iter()
                .map(|p| h[(2, 0)] * p.x + h[(2, 1)] * p.y + h[(2, 2)])
                .sum();
            if depth < 0.0 {
                h = -h;
            }
            let pose = extrinsics_from_homography(&Matrix3::identity(), &h)?;
            crate::pnp::solve_pnp_refine_lens(&pose, object, image, intrinsics, lens, 20)
        })
        .collect()
}

/// Calibrate camera from chessboard images with default options
pub fn calibrate_camera_from_chessboard_images(
    images: &[GrayImage],
    pattern_size: (usize, usize),
    square_size: f64,
) -> Result<CameraCalibrationResult> {
    calibrate_camera_from_chessboard_images_with_options(
        images,
        pattern_size,
        square_size,
        CameraCalibrationOptions::default(),
    )
}

/// Calibrate camera from chessboard images with options
pub fn calibrate_camera_from_chessboard_images_with_options(
    images: &[GrayImage],
    pattern_size: (usize, usize),
    square_size: f64,
    options: CameraCalibrationOptions,
) -> Result<CameraCalibrationResult> {
    if images.is_empty() {
        return Err(cv_core::Error::AlgorithmError(
            "calibrate_camera_from_chessboard_images: images cannot be empty".to_string(),
        ));
    }
    let (w, h) = images[0].dimensions();
    if images.iter().any(|img| img.dimensions() != (w, h)) {
        return Err(cv_core::Error::AlgorithmError(
            "all calibration images must have the same dimensions".to_string(),
        ));
    }

    let board = generate_chessboard_object_points(pattern_size, square_size);
    let mut object_points = Vec::new();
    let mut image_points = Vec::new();
    for img in images {
        if let Ok(corners) = find_chessboard_corners(img, pattern_size) {
            object_points.push(board.clone());
            image_points.push(corners);
        }
    }

    if object_points.len() < 3 {
        return Err(cv_core::Error::AlgorithmError(format!(
            "need at least 3 valid chessboard frames, found {}",
            object_points.len()
        )));
    }

    calibrate_camera_planar_with_options(&object_points, &image_points, (w, h), options)
}

/// Calibrate camera from chessboard image files with default options
pub fn calibrate_camera_from_chessboard_files<P: AsRef<Path>>(
    image_paths: &[P],
    pattern_size: (usize, usize),
    square_size: f64,
) -> Result<(CameraCalibrationResult, CalibrationFileReport)> {
    calibrate_camera_from_chessboard_files_with_options(
        image_paths,
        pattern_size,
        square_size,
        CameraCalibrationOptions::default(),
    )
}

/// Calibrate camera from chessboard image files with options
pub fn calibrate_camera_from_chessboard_files_with_options<P: AsRef<Path>>(
    image_paths: &[P],
    pattern_size: (usize, usize),
    square_size: f64,
    options: CameraCalibrationOptions,
) -> Result<(CameraCalibrationResult, CalibrationFileReport)> {
    if image_paths.is_empty() {
        return Err(cv_core::Error::AlgorithmError(
            "calibration file list cannot be empty".to_string(),
        ));
    }

    let board = generate_chessboard_object_points(pattern_size, square_size);
    let mut object_points = Vec::new();
    let mut image_points = Vec::new();
    let mut rejected = Vec::new();
    let mut expected_dims = None;

    for (idx, path) in image_paths.iter().enumerate() {
        let img = match image::open(path) {
            Ok(i) => i.to_luma8(),
            Err(_) => {
                rejected.push(idx);
                continue;
            }
        };

        if let Some((w, h)) = expected_dims {
            if img.dimensions() != (w, h) {
                rejected.push(idx);
                continue;
            }
        } else {
            expected_dims = Some(img.dimensions());
        }

        match find_chessboard_corners(&img, pattern_size) {
            Ok(corners) => {
                object_points.push(board.clone());
                image_points.push(corners);
            }
            Err(_) => rejected.push(idx),
        }
    }

    if object_points.len() < 3 {
        return Err(cv_core::Error::AlgorithmError(format!(
            "need at least 3 valid chessboard images, found {}",
            object_points.len()
        )));
    }
    let dims = expected_dims.ok_or_else(|| {
        cv_core::Error::AlgorithmError("no readable images in provided file list".to_string())
    })?;

    let calib = calibrate_camera_planar_with_options(&object_points, &image_points, dims, options)
        .map_err(|e| {
            cv_core::Error::AlgorithmError(format!(
                "camera calibration failed for file subset (used {} / {} images): {}",
                object_points.len(),
                image_paths.len(),
                e
            ))
        })?;
    let report = CalibrationFileReport {
        total_images: image_paths.len(),
        used_images: object_points.len(),
        rejected_images: rejected,
    };
    Ok((calib, report))
}

/// Refine camera calibration iteratively
///
/// Iteratively refines intrinsics, extrinsics, and distortion coefficients.
pub fn refine_camera_calibration_iterative(
    initial: &CameraCalibrationResult,
    object_points: &[Vec<Point3<f64>>],
    image_points: &[Vec<Point2<f64>>],
    max_iters: usize,
) -> Result<CameraCalibrationResult> {
    refine_camera_calibration_iterative_with_options(
        initial,
        object_points,
        image_points,
        max_iters,
        CameraCalibrationOptions::default(),
    )
}

/// Refine camera calibration iteratively, respecting the given `CameraCalibrationOptions`.
///
/// Iteratively refines intrinsics, extrinsics, and distortion coefficients with a
/// joint Levenberg-Marquardt bundle adjustment. The `fix_*` flags in `options`
/// freeze the corresponding parameters so they are never modified during optimization.
/// It starts from the argument `initial`; the option of that name is not used.
pub fn refine_camera_calibration_iterative_with_options(
    initial: &CameraCalibrationResult,
    object_points: &[Vec<Point3<f64>>],
    image_points: &[Vec<Point2<f64>>],
    max_iters: usize,
    options: CameraCalibrationOptions,
) -> Result<CameraCalibrationResult> {
    if object_points.len() != image_points.len() || object_points.len() != initial.extrinsics.len()
    {
        return Err(cv_core::Error::AlgorithmError(
            "refine_camera_calibration_iterative: inconsistent input sizes".to_string(),
        ));
    }

    let fixed = fixed_parameters(&options);
    let mut start = initial.clone();
    if let Some(center) = options.fix_principal_point.filter(|_| fixed.center) {
        (start.intrinsics.cx, start.intrinsics.cy) = center;
    }
    if options.zero_tangent_dist {
        (start.distortion.p1, start.distortion.p2) = (0.0, 0.0);
    }
    refine_calibration(&start, object_points, image_points, &fixed, max_iters)
}

/// The parameters that `options` fixes. The lens entries fit the models whose
/// coefficients start with k1, k2, p1, p2, k3.
pub(crate) fn fixed_parameters(options: &CameraCalibrationOptions) -> Fixed {
    let mut fixed = Fixed {
        focal: options.fix_focal_length,
        aspect: options
            .fix_aspect_ratio
            .filter(|r| r.is_finite() && *r > 0.0),
        center: options
            .fix_principal_point
            .is_some_and(|(cx, cy)| cx.is_finite() && cy.is_finite()),
        ..Fixed::default()
    };
    let tangential = options.zero_tangent_dist;
    fixed.lens[..5].copy_from_slice(&[
        options.fix_k1,
        options.fix_k2,
        tangential,
        tangential,
        options.fix_k3,
    ]);
    fixed
}

/// [`fixed_parameters`] for a fisheye lens.
pub(crate) fn fisheye_fixed_parameters(options: &FisheyeCalibrationOptions) -> Fixed {
    let mut fixed = Fixed {
        focal: options.fix_focal_length,
        center: options.fix_principal_point,
        ..Fixed::default()
    };
    fixed.lens[..4].copy_from_slice(&options.fix_k);
    fixed
}

/// Minimises the reprojection error of a calibration with any lens model.
fn refine_calibration<L: LensModel>(
    initial: &CameraCalibrationResult<L>,
    object_points: &[Vec<Point3<f64>>],
    image_points: &[Vec<Point2<f64>>],
    fixed: &Fixed,
    max_iters: usize,
) -> Result<CameraCalibrationResult<L>> {
    // A non-finite starting point or observation makes every residual NaN;
    // no step can then lower the cost, so the loop used to stall and hand
    // the input back as `Ok` (measured: `fx = NaN` in, `Ok(fx = NaN)` out).
    let k0 = &initial.intrinsics;
    let finite_start = [k0.fx, k0.fy, k0.cx, k0.cy]
        .iter()
        .chain(initial.distortion.coefficients().as_ref())
        .all(|v| v.is_finite())
        && initial.extrinsics.iter().all(|e| {
            e.translation.iter().all(|v| v.is_finite())
                && e.rotation_matrix().iter().all(|v| v.is_finite())
        });
    let finite_points = object_points
        .iter()
        .flatten()
        .all(|p| p.coords.iter().all(|v| v.is_finite()))
        && image_points
            .iter()
            .flatten()
            .all(|p| p.x.is_finite() && p.y.is_finite());
    if !finite_start || !finite_points {
        return Err(cv_core::Error::InvalidInput(
            "refine_camera_calibration_iterative: the initial calibration and the points \
             must be finite"
                .to_string(),
        ));
    }
    if object_points.iter().all(|v| v.is_empty()) {
        return Err(cv_core::Error::AlgorithmError(
            "refine_camera_calibration_iterative: no points to refine".to_string(),
        ));
    }

    let rig = calibration_solver::minimize(
        Rig {
            cameras: vec![Eye {
                intrinsics: initial.intrinsics,
                lens: initial.distortion,
            }],
            poses: vec![Pose::identity()],
            boards: initial.extrinsics.clone(),
        },
        &sights(object_points, image_points),
        std::slice::from_ref(fixed),
        Loss::Squares,
        max_iters,
    );
    let camera = rig.cameras[0];
    let rms = compute_rms_reprojection(
        &camera.intrinsics,
        &rig.boards,
        &camera.lens,
        object_points,
        image_points,
    )?;
    Ok(CameraCalibrationResult {
        intrinsics: camera.intrinsics,
        extrinsics: rig.boards,
        distortion: camera.lens,
        rms_reprojection_error: rms,
    })
}

// ============================================================================
// HELPER FUNCTIONS
// ============================================================================

/// Estimate homography using Direct Linear Transform (DLT)
///
/// Thin adapter over [`crate::dlt::solve_dlt_homography`], the single normalised
/// DLT implementation in the workspace.
fn estimate_homography_dlt(src: &[Point2<f64>], dst: &[Point2<f64>]) -> Result<Matrix3<f64>> {
    if src.len() != dst.len() || src.len() < 4 {
        return Err(cv_core::Error::AlgorithmError(
            "estimate_homography_dlt needs >=4 paired points".to_string(),
        ));
    }

    let src: Vec<[f64; 2]> = src.iter().map(|p| [p.x, p.y]).collect();
    let dst: Vec<[f64; 2]> = dst.iter().map(|p| [p.x, p.y]).collect();
    crate::dlt::solve_dlt_homography(&src, &dst).ok_or_else(|| {
        cv_core::Error::AlgorithmError("SVD failed in estimate_homography_dlt".to_string())
    })
}

/// Compute intrinsic matrix from planar homographies
fn intrinsics_from_planar_homographies(homographies: &[Matrix3<f64>]) -> Result<Matrix3<f64>> {
    if homographies.len() < 3 {
        return Err(cv_core::Error::AlgorithmError(
            "need at least 3 homographies for planar calibration".to_string(),
        ));
    }

    let mut v = DMatrix::<f64>::zeros(2 * homographies.len(), 6);
    for (i, h) in homographies.iter().enumerate() {
        let v12 = v_ij(h, 0, 1);
        let v11 = v_ij(h, 0, 0);
        let v22 = v_ij(h, 1, 1);
        for j in 0..6 {
            v[(2 * i, j)] = v12[j];
            v[(2 * i + 1, j)] = v11[j] - v22[j];
        }
    }

    let svd = v.svd(true, true);
    let vt = svd.v_t.ok_or_else(|| {
        cv_core::Error::AlgorithmError(
            "SVD failed in intrinsics_from_planar_homographies".to_string(),
        )
    })?;
    let b = vt.row(vt.nrows() - 1);
    let mut b11 = b[(0, 0)];
    let mut b12 = b[(0, 1)];
    let mut b22 = b[(0, 2)];
    let mut b13 = b[(0, 3)];
    let mut b23 = b[(0, 4)];
    let mut b33 = b[(0, 5)];

    let mut denom = b11 * b22 - b12 * b12;
    if denom.abs() < 1e-18 || b11.abs() < 1e-18 {
        return Err(cv_core::Error::AlgorithmError(
            "degenerate calibration system".to_string(),
        ));
    }

    let mut v0 = (b12 * b13 - b11 * b23) / denom;
    let mut lambda = b33 - (b13 * b13 + v0 * (b12 * b13 - b11 * b23)) / b11;

    // Nullspace sign is arbitrary; flip once if needed.
    if lambda <= 0.0 {
        b11 = -b11;
        b12 = -b12;
        b22 = -b22;
        b13 = -b13;
        b23 = -b23;
        b33 = -b33;
        denom = b11 * b22 - b12 * b12;
        if denom.abs() < 1e-18 || b11.abs() < 1e-18 {
            return Err(cv_core::Error::AlgorithmError(
                "degenerate calibration system after sign flip".to_string(),
            ));
        }
        v0 = (b12 * b13 - b11 * b23) / denom;
        lambda = b33 - (b13 * b13 + v0 * (b12 * b13 - b11 * b23)) / b11;
    }
    if lambda <= 0.0 {
        return Err(cv_core::Error::AlgorithmError(
            "invalid lambda in planar calibration".to_string(),
        ));
    }
    let alpha = (lambda / b11).sqrt();
    let beta = (lambda * b11 / denom).sqrt();
    let gamma = -b12 * alpha * alpha * beta / lambda;
    let u0 = gamma * v0 / beta - b13 * alpha * alpha / lambda;

    Ok(Matrix3::new(alpha, gamma, u0, 0.0, beta, v0, 0.0, 0.0, 1.0))
}

/// A closed-form camera matrix that can seed calibration: finite, with
/// positive focal lengths.
fn is_plausible_camera_matrix(k: &Matrix3<f64>) -> bool {
    k.iter().all(|v| v.is_finite()) && k[(0, 0)] > 0.0 && k[(1, 1)] > 0.0
}

/// OpenCV's `initIntrinsicParams2D`: principal point at the image centre,
/// focal lengths from the orthogonality of each view's vanishing points.
///
/// For each homography (shifted so the principal point is the origin) the
/// directions `h = H·e1`, `v = H·e2` and their bisectors `(h ± v)/2` are
/// images of orthogonal pairs, so `x1·x2/fx² + y1·y2/fy² + z1·z2 = 0`; that
/// is linear in `(1/fx², 1/fy²)` and solved over all views in least squares.
fn opencv_initial_intrinsics(
    homographies: &[Matrix3<f64>],
    image_size: (u32, u32),
) -> Result<Matrix3<f64>> {
    let cx = if image_size.0 == 0 {
        0.5
    } else {
        (image_size.0 as f64 - 1.0) * 0.5
    };
    let cy = if image_size.1 == 0 {
        0.5
    } else {
        (image_size.1 as f64 - 1.0) * 0.5
    };
    let mut a = DMatrix::<f64>::zeros(2 * homographies.len(), 2);
    let mut b = nalgebra::DVector::<f64>::zeros(2 * homographies.len());
    for (i, h) in homographies.iter().enumerate() {
        let mut h = *h;
        for c in 0..3 {
            h[(0, c)] -= h[(2, c)] * cx;
            h[(1, c)] -= h[(2, c)] * cy;
        }
        let mut hv = h.column(0).into_owned();
        let mut vv = h.column(1).into_owned();
        let mut d1 = (hv + vv) * 0.5;
        let mut d2 = (hv - vv) * 0.5;
        for v in [&mut hv, &mut vv, &mut d1, &mut d2] {
            let n = v.norm();
            if n > 0.0 {
                *v /= n;
            }
        }
        a[(2 * i, 0)] = hv[0] * vv[0];
        a[(2 * i, 1)] = hv[1] * vv[1];
        a[(2 * i + 1, 0)] = d1[0] * d2[0];
        a[(2 * i + 1, 1)] = d1[1] * d2[1];
        b[2 * i] = -hv[2] * vv[2];
        b[2 * i + 1] = -d1[2] * d2[2];
    }
    let f = a
        .svd(true, true)
        .solve(&b, 1e-12)
        .map_err(|e| cv_core::Error::AlgorithmError(format!("initial intrinsics: {e}")))?;
    let fx = (1.0 / f[0]).abs().sqrt();
    let fy = (1.0 / f[1]).abs().sqrt();
    let k = Matrix3::new(fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0);
    if !is_plausible_camera_matrix(&k) {
        return Err(cv_core::Error::AlgorithmError(
            "degenerate calibration system: no closed-form focal length".to_string(),
        ));
    }
    Ok(k)
}

/// Compute camera extrinsics from homography
fn extrinsics_from_homography(k_inv: &Matrix3<f64>, h: &Matrix3<f64>) -> Result<Pose> {
    let h1 = h.column(0).into_owned();
    let h2 = h.column(1).into_owned();
    let h3 = h.column(2).into_owned();

    let r1_raw = k_inv * h1;
    let r2_raw = k_inv * h2;
    let t_raw = k_inv * h3;
    let scale = 1.0 / r1_raw.norm().max(1e-18);

    let r1 = r1_raw * scale;
    let r2 = r2_raw * scale;
    let r3 = r1.cross(&r2);
    let mut r = Matrix3::from_columns(&[r1, r2, r3]);

    let svd = r.svd(true, true);
    let u = svd.u.ok_or_else(|| {
        cv_core::Error::AlgorithmError("SVD U missing in extrinsics_from_homography".to_string())
    })?;
    let vt = svd.v_t.ok_or_else(|| {
        cv_core::Error::AlgorithmError("SVD V^T missing in extrinsics_from_homography".to_string())
    })?;
    r = u * vt;
    if r.determinant() < 0.0 {
        r = -r;
    }

    let t = t_raw * scale;
    Ok(Pose::new(r, t))
}

/// Compute RMS reprojection error, accounting for lens distortion when present.
#[allow(clippy::type_complexity)]
pub(crate) fn compute_rms_reprojection<L: LensModel>(
    intrinsics: &CameraIntrinsics,
    extrinsics: &[Pose],
    distortion: &L,
    object_points: &[Vec<Point3<f64>>],
    image_points: &[Vec<Point2<f64>>],
) -> Result<f64> {
    if extrinsics.len() != object_points.len() || object_points.len() != image_points.len() {
        return Err(cv_core::Error::AlgorithmError(
            "compute_rms_reprojection: mismatched batch sizes".to_string(),
        ));
    }

    let (sq_sum, count) = extrinsics
        .par_iter()
        .zip(object_points.par_iter())
        .zip(image_points.par_iter())
        .map(
            |((ext, obj), img): ((&Pose, &Vec<Point3<f64>>), &Vec<Point2<f64>>)| {
                let mut local_sq_sum = 0.0f64;
                let mut local_count = 0usize;
                for (p3, p2) in obj.iter().zip(img.iter()) {
                    let pc = ext.rotation * p3.coords + ext.translation;
                    if pc[2].abs() <= 1e-18 {
                        continue;
                    }
                    let xn = pc[0] / pc[2];
                    let yn = pc[1] / pc[2];
                    let (xd, yd) = distortion.distort(xn, yn);
                    let u = intrinsics.fx * xd + intrinsics.cx;
                    let v = intrinsics.fy * yd + intrinsics.cy;
                    let du = u - p2.x;
                    let dv = v - p2.y;
                    local_sq_sum += du * du + dv * dv;
                    local_count += 1;
                }
                (local_sq_sum, local_count)
            },
        )
        .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));

    if count == 0 {
        return Err(cv_core::Error::AlgorithmError(
            "compute_rms_reprojection: no valid points".to_string(),
        ));
    }
    Ok((sq_sum / count as f64).sqrt())
}

/// Check if camera calibration result is valid
fn is_valid_camera_calibration<L>(result: &CameraCalibrationResult<L>) -> bool {
    let k = &result.intrinsics;
    let intrinsics_valid = k.fx.is_finite()
        && k.fy.is_finite()
        && k.cx.is_finite()
        && k.cy.is_finite()
        && k.fx.abs() > 1e-12
        && k.fy.abs() > 1e-12;
    if !intrinsics_valid || !result.rms_reprojection_error.is_finite() {
        return false;
    }

    result.extrinsics.iter().all(|ext| {
        ext.rotation_matrix().iter().all(|v: &f64| v.is_finite())
            && ext.translation.iter().all(|v: &f64| v.is_finite())
    })
}

/// Helper function to compute v_ij for intrinsic calibration
fn v_ij(h: &Matrix3<f64>, i: usize, j: usize) -> [f64; 6] {
    [
        h[(0, i)] * h[(0, j)],
        h[(0, i)] * h[(1, j)] + h[(1, i)] * h[(0, j)],
        h[(1, i)] * h[(1, j)],
        h[(2, i)] * h[(0, j)] + h[(0, i)] * h[(2, j)],
        h[(2, i)] * h[(1, j)] + h[(1, i)] * h[(2, j)],
        h[(2, i)] * h[(2, j)],
    ]
}
