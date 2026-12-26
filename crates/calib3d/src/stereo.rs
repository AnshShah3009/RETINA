use crate::calibration::*;
use crate::calibration_solver::{self, Eye, Fixed, Pair, Views};
use crate::essential_fundamental::*;
use crate::new_camera::{Bounds, fisheye_new_camera_matrix, ideal, require_camera, turned};
use crate::new_camera::{undistorted_border, valid_part};
use crate::pattern::find_chessboard_corners;
use cv_core::{
    CameraIntrinsics, Distortion, Error, ExtendedDistortion, FisheyeDistortion, LensModel, Pose,
    Rect,
};
use image::GrayImage;
use nalgebra::{Matrix3, Matrix3x4, Matrix4, Point2, Point3, UnitQuaternion, Vector3};
use std::path::Path;

use crate::Result;

#[derive(Debug, Clone)]
pub struct StereoRectifyMatrices {
    pub r1: Matrix3<f64>,
    pub r2: Matrix3<f64>,
    pub p1: Matrix3x4<f64>,
    pub p2: Matrix3x4<f64>,
    pub q: Matrix4<f64>,
}

#[derive(Debug, Clone)]
pub struct StereoCalibrationResult<L = Distortion> {
    pub left: CameraCalibrationResult<L>,
    pub right: CameraCalibrationResult<L>,
    /// From the left camera's frame to the right one's.
    pub relative_extrinsics: Pose,
    pub essential_matrix: Matrix3<f64>,
    pub fundamental_matrix: Matrix3<f64>,
    /// Over the points of both cameras, in pixels.
    pub rms_reprojection_error: f64,
}

#[derive(Debug, Clone)]
pub struct StereoCalibrationFileReport {
    pub total_pairs: usize,
    pub used_pairs: usize,
    pub rejected_pairs: Vec<usize>,
}

pub fn stereo_calibrate_planar(
    object_points: &[Vec<Point3<f64>>],
    left_image_points: &[Vec<Point2<f64>>],
    right_image_points: &[Vec<Point2<f64>>],
    image_size: (u32, u32),
) -> Result<StereoCalibrationResult> {
    stereo_calibrate_planar_with_options(
        object_points,
        left_image_points,
        right_image_points,
        image_size,
        CameraCalibrationOptions::default(),
    )
}

/// Calibrates both cameras, first each on its own, then everything together
/// with the one pose between them.
pub fn stereo_calibrate_planar_with_options(
    object_points: &[Vec<Point3<f64>>],
    left_image_points: &[Vec<Point2<f64>>],
    right_image_points: &[Vec<Point2<f64>>],
    image_size: (u32, u32),
    options: CameraCalibrationOptions,
) -> Result<StereoCalibrationResult> {
    if object_points.len() != left_image_points.len()
        || object_points.len() != right_image_points.len()
    {
        return Err(cv_core::Error::AlgorithmError(
            "stereo_calibrate_planar expects matching batch sizes".to_string(),
        ));
    }
    if object_points.len() < 3 {
        return Err(cv_core::Error::AlgorithmError(
            "stereo_calibrate_planar needs at least 3 views".to_string(),
        ));
    }

    let left = calibrate_camera_planar_with_options(
        object_points,
        left_image_points,
        image_size,
        options,
    )?;
    let right = calibrate_camera_planar_with_options(
        object_points,
        right_image_points,
        image_size,
        options,
    )?;

    let fixed = fixed_parameters(&options);
    calibrate_pair(
        object_points,
        [left_image_points, right_image_points],
        [left, right],
        [&fixed, &fixed],
    )
}

/// The pose between two calibrated cameras that saw the same planar boards at
/// the same time, `cv2.stereoCalibrate`.
///
/// `left` and `right` are the cameras and their lenses; the image sizes may
/// differ. One view is enough, more make the result better. With
/// `refine_cameras` their parameters move too, from the given ones, to fit all
/// points of both cameras best. A lens coefficient that is zero stays zero.
/// That takes at least three views.
///
/// # Errors
/// Different numbers of views or points, a view with fewer than four points,
/// points that are not finite or have `z != 0`, or cameras that cannot be
/// placed.
pub fn stereo_calibrate_lens<L: LensModel>(
    object_points: &[Vec<Point3<f64>>],
    left_image_points: &[Vec<Point2<f64>>],
    right_image_points: &[Vec<Point2<f64>>],
    left: (&CameraIntrinsics, &L),
    right: (&CameraIntrinsics, &L),
    refine_cameras: bool,
) -> Result<StereoCalibrationResult<L>> {
    let least = if refine_cameras { 3 } else { 1 };
    check_views(object_points, left_image_points, least)?;
    check_views(object_points, right_image_points, least)?;

    let sides = [(left, left_image_points), (right, right_image_points)];
    let mut cameras = Vec::with_capacity(2);
    for ((intrinsics, lens), image_points) in sides {
        let extrinsics = board_poses(object_points, image_points, intrinsics, lens)?;
        cameras.push(CameraCalibrationResult {
            intrinsics: *intrinsics,
            extrinsics,
            distortion: *lens,
            rms_reprojection_error: 0.0,
        });
    }
    let fixed = [left.1, right.1].map(|lens| {
        let mut fixed = Fixed {
            focal: !refine_cameras,
            center: !refine_cameras,
            ..Fixed::default()
        };
        for (fixed, c) in fixed.lens.iter_mut().zip(lens.coefficients().as_ref()) {
            *fixed = !refine_cameras || *c == 0.0;
        }
        fixed
    });
    let (Some(right), Some(left)) = (cameras.pop(), cameras.pop()) else {
        unreachable!("two cameras went in");
    };
    calibrate_pair(
        object_points,
        [left_image_points, right_image_points],
        [left, right],
        [&fixed[0], &fixed[1]],
    )
}

/// [`stereo_calibrate_lens`] with the choice of what is fitted of each camera,
/// left and right, which is that of [`calibrate_camera_extended`]: with or
/// without a camera to start from, and with any of the 14 coefficients free or
/// fixed.
///
/// First calibrates each camera on its own, then both together with the one
/// pose between them. Needs at least three views, or one if both cameras have an
/// initial one.
///
/// ```
/// use cv_calib3d::{
///     ExtendedCalibrationOptions, generate_chessboard_object_points,
///     project_points_with_distortion, stereo_calibrate_extended,
/// };
/// use cv_core::{CameraIntrinsics, ExtendedDistortion, Pose};
/// use nalgebra::{Rotation3, Vector3};
///
/// let k = CameraIntrinsics::new(500.0, 505.0, 322.0, 238.0, 640, 480);
/// let lens = ExtendedDistortion::from_slice(&[0.9, 0.3, 0.0, 0.0, 0.02, 1.2, 0.5, 0.08]).unwrap();
/// let pose = |r: [f64; 3], t: [f64; 3]| {
///     Pose::new(Rotation3::from_scaled_axis(r.into()).into_inner(), Vector3::from(t))
/// };
/// let right_from_left = pose([0.0, 0.05, 0.0], [-0.1, 0.0, 0.0]);
/// let board = generate_chessboard_object_points((9, 6), 0.05);
/// let (mut left, mut right) = (Vec::new(), Vec::new());
/// for r in [[0.3, 0.1, 0.0], [-0.3, 0.2, 0.1], [0.1, -0.4, 0.2], [0.2, 0.4, -0.1]] {
///     let view = pose(r, [-0.15, -0.12, 0.5]);
///     let see = |pose| project_points_with_distortion(&board, &k, &pose, &lens).unwrap();
///     left.push(see(view));
///     right.push(see(right_from_left.compose(&view)));
/// }
/// let boards = vec![board; left.len()];
/// let options = ExtendedCalibrationOptions { rational: true, ..Default::default() };
/// let sizes = [(640, 480); 2];
/// let rig = stereo_calibrate_extended(&boards, &left, &right, sizes, [&options; 2]).unwrap();
/// assert!(rig.rms_reprojection_error < 1e-3);
/// assert!((rig.relative_extrinsics.translation.x + 0.1).abs() < 1e-4);
/// ```
///
/// # Errors
/// As [`calibrate_camera_extended`] for either camera, and different numbers
/// of views.
pub fn stereo_calibrate_extended(
    object_points: &[Vec<Point3<f64>>],
    left_image_points: &[Vec<Point2<f64>>],
    right_image_points: &[Vec<Point2<f64>>],
    image_sizes: [(u32, u32); 2],
    options: [&ExtendedCalibrationOptions; 2],
) -> Result<StereoCalibrationResult<ExtendedDistortion>> {
    let calibrate = |points, side: usize| {
        calibrate_camera_extended(object_points, points, image_sizes[side], *options[side])
    };
    let left = calibrate(left_image_points, 0)?;
    let right = calibrate(right_image_points, 1)?;
    let fixed = options.map(ExtendedCalibrationOptions::fixed);
    calibrate_pair(
        object_points,
        [left_image_points, right_image_points],
        [left, right],
        [&fixed[0], &fixed[1]],
    )
}

/// Fits the pose between two cameras, the boards and what is free of the
/// cameras to all points at once, starting from two separate calibrations.
fn calibrate_pair<L: LensModel>(
    object: &[Vec<Point3<f64>>],
    images: [&[Vec<Point2<f64>>]; 2],
    [left, right]: [CameraCalibrationResult<L>; 2],
    fixed: [&Fixed; 2],
) -> Result<StereoCalibrationResult<L>> {
    // Every view has an opinion on the pose between the cameras. The median
    // ignores a board whose own pose came out wrong.
    let each: Vec<Pose> = left
        .extrinsics
        .iter()
        .zip(&right.extrinsics)
        .map(|(left, right)| right.compose(&left.inverse()))
        .collect();
    let reference = each
        .first()
        .ok_or_else(|| Error::InvalidInput("stereo calibration without views".into()))?
        .rotation;
    let median = |value: &dyn Fn(&Pose) -> f64| {
        let mut values: Vec<f64> = each.iter().map(value).collect();
        values.sort_by(f64::total_cmp);
        0.5 * (values[(values.len() - 1) / 2] + values[values.len() / 2])
    };
    let turn = |pose: &Pose| (pose.rotation * reference.inverse()).scaled_axis();
    let turn = Vector3::from_fn(|i, _| median(&|pose| turn(pose)[i]));
    let right_from_left = Pose::from_quat_translation(
        UnitQuaternion::from_scaled_axis(turn) * reference,
        Vector3::from_fn(|i, _| median(&|pose| pose.translation[i])),
    );

    let start = Pair {
        left: Eye {
            intrinsics: left.intrinsics,
            lens: left.distortion,
        },
        right: Eye {
            intrinsics: right.intrinsics,
            lens: right.distortion,
        },
        right_from_left,
        poses: left.extrinsics,
    };
    let seen = images.map(|image| Views { object, image });
    let pair = calibration_solver::minimize_pair(start, seen, fixed, MAX_ITERATIONS);

    let extrinsics = [
        pair.poses.clone(),
        (pair.poses.iter())
            .map(|pose| pair.right_from_left.compose(pose))
            .collect(),
    ];
    let mut cameras = Vec::with_capacity(2);
    for ((eye, extrinsics), image) in [pair.left, pair.right]
        .into_iter()
        .zip(extrinsics)
        .zip(images)
    {
        let rms = compute_rms_reprojection(&eye.intrinsics, &extrinsics, &eye.lens, object, image)?;
        cameras.push(CameraCalibrationResult {
            intrinsics: eye.intrinsics,
            extrinsics,
            distortion: eye.lens,
            rms_reprojection_error: rms,
        });
    }
    let (Some(right), Some(left)) = (cameras.pop(), cameras.pop()) else {
        unreachable!("two cameras went in");
    };
    // Both cameras have the same number of points.
    let rms = (left.rms_reprojection_error).hypot(right.rms_reprojection_error)
        * std::f64::consts::FRAC_1_SQRT_2;
    if !rms.is_finite() {
        return Err(Error::AlgorithmError(
            "stereo calibration found no pose between the cameras".into(),
        ));
    }
    let essential_matrix = essential_from_extrinsics(&pair.right_from_left);
    let fundamental_matrix =
        fundamental_from_essential(&essential_matrix, &left.intrinsics, &right.intrinsics);
    Ok(StereoCalibrationResult {
        left,
        right,
        relative_extrinsics: pair.right_from_left,
        essential_matrix,
        fundamental_matrix,
        rms_reprojection_error: rms,
    })
}

pub fn stereo_calibrate_from_chessboard_images(
    left_images: &[GrayImage],
    right_images: &[GrayImage],
    pattern_size: (usize, usize),
    square_size: f64,
) -> Result<StereoCalibrationResult> {
    stereo_calibrate_from_chessboard_images_with_options(
        left_images,
        right_images,
        pattern_size,
        square_size,
        CameraCalibrationOptions::default(),
    )
}

pub fn stereo_calibrate_from_chessboard_images_with_options(
    left_images: &[GrayImage],
    right_images: &[GrayImage],
    pattern_size: (usize, usize),
    square_size: f64,
    options: CameraCalibrationOptions,
) -> Result<StereoCalibrationResult> {
    if left_images.len() != right_images.len() || left_images.is_empty() {
        return Err(cv_core::Error::AlgorithmError(
            "left/right image lists must be non-empty and equal-sized".to_string(),
        ));
    }

    let (w, h) = left_images[0].dimensions();
    if left_images.iter().any(|i| i.dimensions() != (w, h))
        || right_images.iter().any(|i| i.dimensions() != (w, h))
    {
        return Err(cv_core::Error::AlgorithmError(
            "all stereo calibration images must share the same dimensions".to_string(),
        ));
    }

    let board = generate_chessboard_object_points(pattern_size, square_size);
    let mut object_points = Vec::new();
    let mut left_points = Vec::new();
    let mut right_points = Vec::new();

    for (l, r) in left_images.iter().zip(right_images.iter()) {
        let cl = find_chessboard_corners(l, pattern_size);
        let cr = find_chessboard_corners(r, pattern_size);
        if let (Ok(pl), Ok(pr)) = (cl, cr) {
            object_points.push(board.clone());
            left_points.push(pl);
            right_points.push(pr);
        }
    }

    if object_points.len() < 3 {
        return Err(cv_core::Error::AlgorithmError(format!(
            "need at least 3 valid stereo chessboard pairs, found {}",
            object_points.len()
        )));
    }

    stereo_calibrate_planar_with_options(
        &object_points,
        &left_points,
        &right_points,
        (w, h),
        options,
    )
}

pub fn stereo_calibrate_from_chessboard_files<P: AsRef<Path>>(
    left_paths: &[P],
    right_paths: &[P],
    pattern_size: (usize, usize),
    square_size: f64,
) -> Result<(StereoCalibrationResult, StereoCalibrationFileReport)> {
    stereo_calibrate_from_chessboard_files_with_options(
        left_paths,
        right_paths,
        pattern_size,
        square_size,
        CameraCalibrationOptions::default(),
    )
}

pub fn stereo_calibrate_from_chessboard_files_with_options<P: AsRef<Path>>(
    left_paths: &[P],
    right_paths: &[P],
    pattern_size: (usize, usize),
    square_size: f64,
    options: CameraCalibrationOptions,
) -> Result<(StereoCalibrationResult, StereoCalibrationFileReport)> {
    if left_paths.len() != right_paths.len() || left_paths.is_empty() {
        return Err(cv_core::Error::AlgorithmError(
            "left/right file lists must be non-empty and equal-sized".to_string(),
        ));
    }

    let board = generate_chessboard_object_points(pattern_size, square_size);
    let mut object_points = Vec::new();
    let mut left_points = Vec::new();
    let mut right_points = Vec::new();
    let mut rejected = Vec::new();
    let mut expected_dims = None;

    for i in 0..left_paths.len() {
        let left = image::open(&left_paths[i]).map(|v| v.to_luma8());
        let right = image::open(&right_paths[i]).map(|v| v.to_luma8());
        let (left, right) = match (left, right) {
            (Ok(l), Ok(r)) => (l, r),
            _ => {
                rejected.push(i);
                continue;
            }
        };

        if let Some((w, h)) = expected_dims {
            if left.dimensions() != (w, h) || right.dimensions() != (w, h) {
                rejected.push(i);
                continue;
            }
        } else {
            expected_dims = Some(left.dimensions());
        }

        let cl = find_chessboard_corners(&left, pattern_size);
        let cr = find_chessboard_corners(&right, pattern_size);
        if let (Ok(pl), Ok(pr)) = (cl, cr) {
            object_points.push(board.clone());
            left_points.push(pl);
            right_points.push(pr);
        } else {
            rejected.push(i);
        }
    }

    if object_points.len() < 3 {
        return Err(cv_core::Error::AlgorithmError(format!(
            "need at least 3 valid stereo pairs, found {}",
            object_points.len()
        )));
    }
    let dims = expected_dims.ok_or_else(|| {
        cv_core::Error::AlgorithmError(
            "no readable stereo pairs in provided file lists".to_string(),
        )
    })?;

    let calib = stereo_calibrate_planar_with_options(
        &object_points,
        &left_points,
        &right_points,
        dims,
        options,
    )
    .map_err(|e| {
        cv_core::Error::AlgorithmError(format!(
            "stereo calibration failed for file subset (used {} / {} pairs): {}",
            object_points.len(),
            left_paths.len(),
            e
        ))
    })?;
    let report = StereoCalibrationFileReport {
        total_pairs: left_paths.len(),
        used_pairs: object_points.len(),
        rejected_pairs: rejected,
    };
    Ok((calib, report))
}

pub fn stereo_rectify_matrices(
    left_intrinsics: &CameraIntrinsics,
    right_intrinsics: &CameraIntrinsics,
    left_extrinsics: &Pose,
    right_extrinsics: &Pose,
) -> Result<StereoRectifyMatrices> {
    // A non-finite input has no rectification; without this check a NaN
    // baseline passed the `norm() <= 1e-12` test (NaN compares false) and
    // came back as `Ok` with every matrix NaN.
    let finite_k = |k: &CameraIntrinsics| [k.fx, k.fy, k.cx, k.cy].iter().all(|v| v.is_finite());
    let finite_pose = |p: &Pose| {
        p.translation.iter().all(|v| v.is_finite())
            && p.rotation_matrix().iter().all(|v| v.is_finite())
    };
    if !finite_k(left_intrinsics)
        || !finite_k(right_intrinsics)
        || !finite_pose(left_extrinsics)
        || !finite_pose(right_extrinsics)
    {
        return Err(cv_core::Error::InvalidInput(
            "stereo_rectify_matrices: intrinsics and extrinsics must be finite".to_string(),
        ));
    }
    let r_left = left_extrinsics.rotation_matrix();
    let r_right = right_extrinsics.rotation_matrix();

    // Relative pose: X_right = M · X_left + T.
    let m = r_right * r_left.transpose();
    let t_rel = right_extrinsics.translation - m * left_extrinsics.translation;
    if t_rel.norm() <= 1e-12 {
        return Err(cv_core::Error::AlgorithmError(
            "stereo_rectify_matrices requires non-zero baseline".to_string(),
        ));
    }

    let (r1, r2, t_new, idx) = level(&m, &t_rel);

    // One focal length for both axes and both cameras, as `cvStereoRectify`
    // does: the smaller of the two cameras' focal lengths on the axis *across*
    // the baseline (`fy` for a side-by-side rig, `fx` for a vertical one).
    // `Q` below carries a single focal length in `Q(2, 3)` and reprojects
    // `X = (u - cx)·B/d`, `Y = (v - cy)·B/d`, which inverts `P1` only when
    // `P1` has `fx == fy`. Averaging `fx` and `fy` separately kept them
    // distinct, so with `fx = 500`, `fy = 650` a point at `Y = 0.4` came back
    // from `Q` at `Y = 0.52` (and a vertical rig's depth was off by fx/fy).
    let f_across = |k: &CameraIntrinsics| if idx == 0 { k.fy } else { k.fx };
    let f_new = f_across(left_intrinsics).min(f_across(right_intrinsics));
    let fx = f_new;
    let fy = f_new;
    let cx1 = 0.5 * (left_intrinsics.cx + right_intrinsics.cx);
    let cx2 = cx1;
    let cy = 0.5 * (left_intrinsics.cy + right_intrinsics.cy);

    let p1 = Matrix3x4::new(
        fx, 0.0, cx1, 0.0, //
        0.0, fy, cy, 0.0, //
        0.0, 0.0, 1.0, 0.0,
    );
    let mut p2 = Matrix3x4::new(
        fx, 0.0, cx2, 0.0, //
        0.0, fy, cy, 0.0, //
        0.0, 0.0, 1.0, 0.0,
    );
    // OpenCV puts the baseline in the row of the axis it lies on, scaled by
    // the focal length: P2[idx][3] = T'[idx] * f.
    p2[(idx, 3)] = t_new[idx] * if idx == 0 { fx } else { fy };

    // Disparity-to-depth, OpenCV's layout: Q(3,2) = -1/T'[idx],
    // Q(3,3) = (c1 - c2)/T'[idx] along the baseline's axis.
    let tb = t_new[idx];
    let mut q = Matrix4::<f64>::zeros();
    q[(0, 0)] = 1.0;
    q[(0, 3)] = -cx1;
    q[(1, 1)] = 1.0;
    q[(1, 3)] = -cy;
    q[(2, 3)] = fx;
    q[(3, 2)] = -1.0 / tb;
    q[(3, 3)] = if idx == 0 { (cx1 - cx2) / tb } else { 0.0 };

    Ok(StereoRectifyMatrices { r1, r2, p1, p2, q })
}

/// The rotations of the left and the right camera, the position of the left
/// camera for the turned right one, and the axis it lies on.
type Leveled = (Matrix3<f64>, Matrix3<f64>, Vector3<f64>, usize);

/// The rotations that make both cameras look the same way, across the line
/// between them. `x_right = m x_left + t_rel`.
fn level(m: &Matrix3<f64>, t_rel: &Vector3<f64>) -> Leveled {
    // Bouguet's method as OpenCV's `cvStereoRectify` implements it: split the
    // relative rotation in half between the cameras, then apply one common
    // rotation that turns the baseline onto the coordinate axis it is already
    // closest to (x for side-by-side rigs, y for vertical ones), *keeping its
    // sign*. The previous construction always turned the baseline onto +x, so
    // a right camera mounted to the left came out rotated 180 deg
    // (R1 = diag(-1, -1, 1)) and a vertical rig 90 deg, where OpenCV leaves
    // both unrotated and moves the sign into P2.
    //
    // The axis-angle goes through a quaternion: `Rotation3::scaled_axis()` is
    // NaN for a matrix whose trace rounds above 3, which `R * R^T` of two
    // parallel cameras often does.
    let half = nalgebra::UnitQuaternion::from_rotation_matrix(
        &nalgebra::Rotation3::from_matrix_unchecked(*m),
    )
    .scaled_axis()
        * -0.5;
    let r_r = nalgebra::Rotation3::from_scaled_axis(half).into_inner();
    let t = r_r * t_rel;
    let idx = if t.x.abs() > t.y.abs() { 0 } else { 1 };
    let c = t[idx];
    let mut uu = Vector3::<f64>::zeros();
    uu[idx] = if c > 0.0 { 1.0 } else { -1.0 };
    let ww = t.cross(&uu);
    let nw = ww.norm();
    let w_r = if nw > 0.0 {
        let angle = (c.abs() / t.norm()).clamp(-1.0, 1.0).acos();
        nalgebra::Rotation3::from_scaled_axis(ww * (angle / nw)).into_inner()
    } else {
        Matrix3::identity()
    };
    let r1 = w_r * r_r.transpose();
    let r2 = w_r * r_r;
    let t_new = r2 * t_rel;
    (r1, r2, t_new, idx)
}

/// How to rectify a stereo pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StereoRectifyOptions {
    /// 0 shows only valid pixels, 1 every pixel of both images; `None` keeps
    /// the scale of the cameras, enlarged as far as `new_size` is larger.
    /// Where the cameras turn so far that no scale fills both images, 0 leaves
    /// a part of one empty; see [`StereoRectification::valid`]. 1 can cut off
    /// a side that lies beyond the principal point, as in cropped images.
    pub alpha: Option<f64>,
    /// Size of the rectified images, by default that of the left camera.
    pub new_size: Option<(u32, u32)>,
    /// Gives both cameras the same principal point, so a point far away has a
    /// disparity of zero. Otherwise each image is centred on its own, which
    /// shows more of a scene that is close.
    pub zero_disparity: bool,
}

impl Default for StereoRectifyOptions {
    fn default() -> Self {
        Self {
            alpha: Some(0.0),
            new_size: None,
            zero_disparity: true,
        }
    }
}

/// Matrices of a rectified pair, and the rectangles of the left and right
/// image that hold only valid pixels.
#[derive(Debug, Clone)]
pub struct StereoRectification {
    pub matrices: StereoRectifyMatrices,
    pub valid: [Rect; 2],
}

/// Rectifies a pair of cameras with lenses, `cv2.stereoRectify`: afterwards a
/// point lies on the same row of both images, or on the same column if one
/// camera is above the other.
///
/// The cameras must carry their image sizes, and `right_from_left` is the pose
/// that [`stereo_calibrate_lens`] finds. Build the images with
/// [`init_undistort_rectify_map`](crate::init_undistort_rectify_map).
///
/// # Errors
/// Cameras that are not finite or stand at the same place, empty images, an
/// `alpha` outside 0 to 1, a lens without an inverse on the border of its image,
/// or cameras that have to turn so far that a part of their image ends up 90
/// degrees or more from the new axis. With `alpha`, also cameras that turn so
/// far that no scale fills any of the images, or, above 0, brings them in whole.
/// For fisheye lenses see [`stereo_rectify_fisheye`].
pub fn stereo_rectify<L: LensModel>(
    left: (&CameraIntrinsics, &L),
    right: (&CameraIntrinsics, &L),
    right_from_left: &Pose,
    options: &StereoRectifyOptions,
) -> Result<StereoRectification> {
    let (r1, r2, t, axis) = level_cameras([left.0, right.0], right_from_left)?;
    let new_size = options.new_size.unwrap_or((left.0.width, left.0.height));
    if new_size.0 < 2 || new_size.1 < 2 {
        return Err(Error::InvalidInput(
            "the new images must be at least 2x2".into(),
        ));
    }
    if options.alpha.is_some_and(|a| !(0.0..=1.0).contains(&a)) {
        return Err(Error::InvalidInput("alpha must be between 0 and 1".into()));
    }
    let views = [(left, &r1), (right, &r2)];

    // The scale of the cameras: the focal length across the baseline.
    let larger = |new: u32, old: u32| f64::from(new) / f64::from(old);
    let mut f = f64::INFINITY;
    let mut corners = [[[0.0; 2]; 4]; 2];
    for (((k, lens), rotation), corners) in views.iter().zip(&mut corners) {
        let own = if axis == 0 { k.fy } else { k.fx };
        f = f.min(own.abs() * larger(new_size.0, k.width).min(larger(new_size.1, k.height)));
        let last = [f64::from(k.width) - 1.0, f64::from(k.height) - 1.0];
        for (i, corner) in corners.iter_mut().enumerate() {
            let pixel = [(i % 2) as f64 * last[0], (i / 2) as f64 * last[1]];
            *corner = turned(rotation, ideal(k, *lens, pixel)?)?;
        }
    }
    // Centre what each camera sees.
    let last = [f64::from(new_size.0) - 1.0, f64::from(new_size.1) - 1.0];
    let mut centers = corners.map(|corners| {
        [0, 1].map(|i| 0.5 * last[i] - f * corners.iter().map(|p| p[i]).sum::<f64>() / 4.0)
    });
    share_center(&mut centers, axis, options.zero_disparity);

    let mut inner = Vec::with_capacity(2);
    let mut outer = Vec::with_capacity(2);
    for ((k, lens), rotation) in &views {
        let (inside, outside) = undistorted_border(k, *lens, (k.width, k.height), rotation)?;
        inner.push(inside);
        outer.push(outside);
    }
    if let Some(alpha) = options.alpha {
        let fill = if alpha < 1.0 {
            fill_scale(&inner, &centers, last)?
        } else {
            0.0
        };
        let show_all = if alpha > 0.0 {
            show_all_scale(&outer, &centers, last)?
        } else {
            0.0
        };
        f = fill * (1.0 - alpha) + show_all * alpha;
    }
    let valid = [0, 1].map(|i| valid_part(&inner[i], [f, f], centers[i], new_size));
    Ok(StereoRectification {
        matrices: assemble(r1, r2, t[axis], axis, f, centers),
        valid,
    })
}

/// [`stereo_rectify`] for fisheye lenses, `cv2.fisheye.stereoRectify`.
///
/// The scale comes from the middle of each side of the images, so the corners
/// may lie outside what a flat image can show. `balance` goes from 0, only
/// valid pixels, to 1, all of them, and `fov_scale` widens the field of view.
/// The rectangles in the result are empty when a corner of the image has no
/// place in a flat image.
///
/// # Errors
/// As [`stereo_rectify`], and a side of an image that the turned camera sees at
/// 90 degrees or more from its axis.
pub fn stereo_rectify_fisheye(
    left: (&CameraIntrinsics, &FisheyeDistortion),
    right: (&CameraIntrinsics, &FisheyeDistortion),
    right_from_left: &Pose,
    balance: f64,
    new_size: Option<(u32, u32)>,
    zero_disparity: bool,
    fov_scale: f64,
) -> Result<StereoRectification> {
    let (r1, r2, t, axis) = level_cameras([left.0, right.0], right_from_left)?;
    let new_size = new_size.unwrap_or((left.0.width, left.0.height));
    let views = [(left, &r1), (right, &r2)];
    let mut f = f64::INFINITY;
    let mut centers = [[0.0; 2]; 2];
    for (((k, lens), rotation), center) in views.iter().zip(&mut centers) {
        let new = fisheye_new_camera_matrix(
            k,
            lens,
            (k.width, k.height),
            rotation,
            balance,
            Some(new_size),
            fov_scale,
        )?;
        f = f.min(if axis == 0 { new.fy } else { new.fx });
        *center = [new.cx, new.cy];
    }
    share_center(&mut centers, axis, zero_disparity);
    let valid = [0, 1].map(|i| {
        let ((k, lens), rotation) = views[i];
        undistorted_border(k, lens, (k.width, k.height), rotation)
            .map(|(inner, _)| valid_part(&inner, [f, f], centers[i], new_size))
            .unwrap_or_default()
    });
    Ok(StereoRectification {
        matrices: assemble(r1, r2, t[axis], axis, f, centers),
        valid,
    })
}

/// [`level`] for cameras that have been checked.
fn level_cameras(cameras: [&CameraIntrinsics; 2], right_from_left: &Pose) -> Result<Leveled> {
    for k in cameras {
        require_camera(k)?;
        if k.width < 2 || k.height < 2 {
            return Err(Error::InvalidInput(
                "stereo rectification needs cameras with an image size".into(),
            ));
        }
    }
    let (m, t) = (
        right_from_left.rotation_matrix(),
        right_from_left.translation,
    );
    if !m.iter().chain(t.iter()).all(|v| v.is_finite()) || t.norm() <= 1e-12 {
        return Err(Error::InvalidInput(
            "stereo rectification needs two cameras at different, finite places".into(),
        ));
    }
    Ok(level(&m, &t))
}

/// Rows must agree between the images, and columns too if asked for.
fn share_center(centers: &mut [[f64; 2]; 2], axis: usize, both: bool) {
    for i in 0..2 {
        if both || i != axis {
            let mean = 0.5 * (centers[0][i] + centers[1][i]);
            (centers[0][i], centers[1][i]) = (mean, mean);
        }
    }
}

/// For each side of both images: the distance from the principal point to the side, and how
/// far `bounds` reach that way at a focal length of 1. Both are negative beyond the other side.
fn reaches<'a>(
    bounds: &'a [Bounds],
    centers: &'a [[f64; 2]; 2],
    last: [f64; 2],
) -> impl Iterator<Item = (f64, f64)> + 'a {
    bounds.iter().zip(centers).flat_map(move |(b, c)| {
        [0, 1]
            .into_iter()
            .flat_map(move |i| [(c[i], -b.min[i]), (last[i] - c[i], b.max[i])])
    })
}

/// The smallest scale at which both images are full.
///
/// In a rig that turns a lot, or with a principal point outside the image, a camera may not see
/// the axis. Then `inner` has to end before a side, at every scale or at small ones only, and
/// there may be no such scale. As in OpenCV this is left out: a part of the image stays empty,
/// and the valid rectangles tell which.
fn fill_scale(inner: &[Bounds], centers: &[[f64; 2]; 2], last: [f64; 2]) -> Result<f64> {
    let scale = reaches(inner, centers, last)
        .filter(|&(side, reach)| side > 0.0 && reach > 0.0)
        .map(|(side, reach)| side / reach)
        .fold(0.0, f64::max);
    if scale > 0.0 {
        Ok(scale)
    } else {
        Err(Error::AlgorithmError(
            "neither rectified image shows anything of its camera".into(),
        ))
    }
}

/// The largest scale at which neither image reaches beyond a side of the new ones.
///
/// Where both the image and the side lie on the other side of the principal point, the image
/// has to be large enough instead. That is left out as in [`fill_scale`], because two cropped
/// images rarely have a scale that suits both.
fn show_all_scale(outer: &[Bounds], centers: &[[f64; 2]; 2], last: [f64; 2]) -> Result<f64> {
    let mut scale = f64::INFINITY;
    for (side, reach) in reaches(outer, centers, last).filter(|&(_, reach)| reach > 0.0) {
        if side <= 0.0 {
            return Err(Error::AlgorithmError(
                "the cameras turn too far for a rectified image that shows all of both; without \
                 alpha the scale of the cameras stays"
                    .into(),
            ));
        }
        scale = scale.min(side / reach);
    }
    Ok(scale)
}

/// `t` is the distance between the cameras along `axis`, with its sign.
fn assemble(
    r1: Matrix3<f64>,
    r2: Matrix3<f64>,
    t: f64,
    axis: usize,
    f: f64,
    [c1, c2]: [[f64; 2]; 2],
) -> StereoRectifyMatrices {
    let projection = |c: [f64; 2]| {
        Matrix3x4::new(
            f, 0.0, c[0], 0.0, //
            0.0, f, c[1], 0.0, //
            0.0, 0.0, 1.0, 0.0,
        )
    };
    let mut p2 = projection(c2);
    p2[(axis, 3)] = t * f;
    let q = Matrix4::new(
        1.0,
        0.0,
        0.0,
        -c1[0], //
        0.0,
        1.0,
        0.0,
        -c1[1], //
        0.0,
        0.0,
        0.0,
        f, //
        0.0,
        0.0,
        -1.0 / t,
        (c1[axis] - c2[axis]) / t,
    );
    StereoRectifyMatrices {
        r1,
        r2,
        p1: projection(c1),
        p2,
        q,
    }
}

/// Fisheye stereo rectification that ignores the lenses; prefer
/// [`stereo_rectify_fisheye`], which fits the view to them.
///
/// Computes rectification matrices for a stereo pair using fisheye camera models.
/// Uses the same Bouguet-style rotation splitting as `stereo_rectify_matrices` but
/// with fisheye-appropriate new camera matrices (reduced FOV to avoid excessive distortion).
///
/// # Arguments
/// * `left_intrinsics` / `right_intrinsics` — Pinhole intrinsics (fx, fy, cx, cy)
/// * `left_fisheye` / `right_fisheye` — Fisheye distortion coefficients (k1-k4)
/// * `left_extrinsics` / `right_extrinsics` — Camera poses
/// * `fov_scale` — Field-of-view scaling factor (0.0-1.0). Lower = less distortion, more cropping.
pub fn fisheye_stereo_rectify(
    left_intrinsics: &CameraIntrinsics,
    right_intrinsics: &CameraIntrinsics,
    _left_fisheye: &cv_core::FisheyeDistortion,
    _right_fisheye: &cv_core::FisheyeDistortion,
    left_extrinsics: &Pose,
    right_extrinsics: &Pose,
    fov_scale: f64,
) -> Result<StereoRectifyMatrices> {
    // Compute standard stereo rectification (rotation + projection)
    let result = stereo_rectify_matrices(
        left_intrinsics,
        right_intrinsics,
        left_extrinsics,
        right_extrinsics,
    )?;

    // Scale the focal length in the new projection matrices to reduce FOV
    // This avoids extreme warping at the edges of fisheye images
    let scale = fov_scale.clamp(0.1, 1.0);

    let mut p1 = result.p1;
    let mut p2 = result.p2;
    p1[(0, 0)] *= scale; // fx
    p1[(1, 1)] *= scale; // fy
    p2[(0, 0)] *= scale;
    p2[(1, 1)] *= scale;
    // The baseline lives in the row of the axis it lies on: row 0 for a
    // side-by-side rig, row 1 for a vertical one (see `stereo_rectify_matrices`,
    // which writes `P2[idx][3]`). Scaling only row 0 left a vertical rig's
    // baseline unscaled while its focal length shrank, so Q recovered a depth
    // off by exactly `fov_scale` (measured: 1.5 instead of 3.0 at scale 0.5).
    p2[(0, 3)] *= scale;
    p2[(1, 3)] *= scale;

    // Keep Q consistent with the scaled projection matrices so disparity-to-depth
    // mapping stays correct. Only the focal length in Q changes: scaling P1/P2
    // scales fx and also scales the pixel disparities by the same factor, so the
    // depth relation Z = fx'·B/d' is unchanged in form. The physical baseline
    // Tx = P2[0][3]/P2[0][0] is unaffected by the scale, so Q[(3,2)] = -1/Tx and
    // Q[(3,3)] = (cx1-cx2)/Tx must stay unscaled (dividing them by `scale` made
    // recovered depth off by scale²).
    let mut q = result.q;
    q[(2, 3)] *= scale;

    Ok(StereoRectifyMatrices {
        r1: result.r1,
        r2: result.r2,
        p1,
        p2,
        q,
    })
}

#[cfg(test)]
mod rectify_tests {
    use super::*;
    use nalgebra::{Rotation3, Unit};

    #[test]
    fn test_rectify_scanline_alignment_and_q_depth() {
        // Non-trivial poses: both cameras rotated and translated arbitrarily.
        let intr_l = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let intr_r = CameraIntrinsics::new(505.0, 502.0, 315.0, 242.0, 640, 480);

        let r_l =
            Rotation3::from_axis_angle(&Unit::new_normalize(Vector3::new(0.1, 0.05, 1.0)), 0.15)
                .into_inner();
        let r_r =
            Rotation3::from_axis_angle(&Unit::new_normalize(Vector3::new(-0.07, 0.12, 1.0)), -0.22)
                .into_inner();
        let left = Pose::new(r_l, Vector3::new(0.02, -0.01, 0.05));
        let right = Pose::new(r_r, Vector3::new(-0.18, 0.03, 0.06));

        let m = stereo_rectify_matrices(&intr_l, &intr_r, &left, &right)
            .expect("rectification must succeed");

        // World-frame orientations of the rectified cameras must be identical
        // (parallel axes ⇒ epipolar lines horizontal on common scanlines).
        let o_left = m.r1 * left.rotation_matrix();
        let o_right = m.r2 * right.rotation_matrix();
        let axis_err = rotation_vector_from_matrix(&(o_left.transpose() * o_right)).norm();
        assert!(axis_err < 1e-9, "rectified axes differ by {}", axis_err);

        // Baseline must map to +x in both rectified frames.
        let c_l = -(left.rotation_matrix().transpose() * left.translation);
        let c_r = -(right.rotation_matrix().transpose() * right.translation);
        let b_w = c_r - c_l;
        let b_l = left.rotation_matrix() * b_w;
        let b_r = right.rotation_matrix() * b_w;
        assert!((m.r1 * b_l)[1].abs() < 1e-9 && (m.r1 * b_l)[2].abs() < 1e-9);
        assert!((m.r2 * b_r)[1].abs() < 1e-9 && (m.r2 * b_r)[2].abs() < 1e-9);
        assert!((m.r1 * b_l)[0] > 0.0);

        // Q must reproject a synthetic 3D point through its disparity exactly.
        let p_world = Point3::new(0.4, 0.25, 3.0);
        // Rectified frame coordinates. Both P1 and P2 take coordinates in
        // the COMMON rectified frame (anchored at the left camera); P2's tx
        // encodes the baseline.
        let pr_l = m.r1 * left.rotation_matrix() * (p_world - c_l);

        let pl = m.p1 * nalgebra::Vector4::new(pr_l.x, pr_l.y, pr_l.z, 1.0);
        let pr = m.p2 * nalgebra::Vector4::new(pr_l.x, pr_l.y, pr_l.z, 1.0);
        let ul = pl.x / pl.z;
        let ur = pr.x / pr.z;
        let vl = pl.y / pl.z;
        let vr = pr.y / pr.z;
        // Scanline alignment after rectification:
        assert!(
            (vl - vr).abs() < 1e-6,
            "scanline misalignment: {} vs {}",
            vl,
            vr
        );

        let disparity = ul - ur;
        assert!(disparity > 0.0, "left disparity must be positive");

        let hq = m.q * nalgebra::Vector4::new(ul, vl, disparity, 1.0);
        let rec = Point3::new(hq.x / hq.w, hq.y / hq.w, hq.z / hq.w);
        // Depth via Q must equal true Z (fx·B/d), not fx²·B/d.
        let baseline = b_w.norm();
        let expected_z = {
            // The rectified focal length (one for both axes, see the function).
            let f = m.p1[(0, 0)];
            f * baseline / disparity
        };
        assert!(
            (rec.z - expected_z).abs() / expected_z < 1e-6,
            "Q depth {} != expected {}",
            rec.z,
            expected_z
        );
    }

    #[test]
    fn test_fisheye_rectify_q_depth_uses_scaled_focal() {
        // Same non-trivial geometry as the pinhole case, but going through
        // `fisheye_stereo_rectify` with a FOV scale that shrinks the rectified
        // focal length. Recovered depth must still be Z = fx'·B / d'
        // (fx' = scale·fx), i.e. the Q entries must not be divided by `scale`.
        let intr_l = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let intr_r = CameraIntrinsics::new(505.0, 502.0, 315.0, 242.0, 640, 480);

        let r_l =
            Rotation3::from_axis_angle(&Unit::new_normalize(Vector3::new(0.1, 0.05, 1.0)), 0.15)
                .into_inner();
        let r_r =
            Rotation3::from_axis_angle(&Unit::new_normalize(Vector3::new(-0.07, 0.12, 1.0)), -0.22)
                .into_inner();
        let left = Pose::new(r_l, Vector3::new(0.02, -0.01, 0.05));
        let right = Pose::new(r_r, Vector3::new(-0.18, 0.03, 0.06));

        let fish = cv_core::FisheyeDistortion::none();
        let fov_scale = 0.5;
        let m = fisheye_stereo_rectify(&intr_l, &intr_r, &fish, &fish, &left, &right, fov_scale)
            .expect("fisheye rectification must succeed");

        // Rectified focal must have been scaled down by exactly `fov_scale`.
        // cv2.stereoRectify: min of the focal lengths across the baseline.
        let fx_unscaled = intr_l.fy.min(intr_r.fy);
        assert!((m.p1[(0, 0)] - fov_scale * fx_unscaled).abs() < 1e-9);

        let c_l = -(left.rotation_matrix().transpose() * left.translation);
        let c_r = -(right.rotation_matrix().transpose() * right.translation);
        let baseline = (c_r - c_l).norm();

        let p_world = Point3::new(0.4, 0.25, 3.0);
        let pr_l = m.r1 * left.rotation_matrix() * (p_world - c_l);
        let pl = m.p1 * nalgebra::Vector4::new(pr_l.x, pr_l.y, pr_l.z, 1.0);
        let pr = m.p2 * nalgebra::Vector4::new(pr_l.x, pr_l.y, pr_l.z, 1.0);
        let ul = pl.x / pl.z;
        let ur = pr.x / pr.z;
        let vl = pl.y / pl.z;
        let disparity = ul - ur;
        assert!(disparity > 0.0, "left disparity must be positive");

        let hq = m.q * nalgebra::Vector4::new(ul, vl, disparity, 1.0);
        let rec_z = hq.z / hq.w;

        let fx_scaled = fx_unscaled * fov_scale;
        let expected_z = fx_scaled * baseline / disparity;
        assert!(
            (rec_z - expected_z).abs() / expected_z < 1e-6,
            "Q depth {} != expected {} (fov_scale={})",
            rec_z,
            expected_z,
            fov_scale
        );
    }

    fn rotation_vector_from_matrix(r: &nalgebra::Matrix3<f64>) -> nalgebra::Vector3<f64> {
        let trace = r[(0, 0)] + r[(1, 1)] + r[(2, 2)];
        let angle = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos();
        let denom = 2.0 * angle.sin();
        if denom.abs() < 1e-10 {
            return nalgebra::Vector3::zeros();
        }
        nalgebra::Vector3::new(
            (r[(2, 1)] - r[(1, 2)]) / denom * angle,
            (r[(0, 2)] - r[(2, 0)]) / denom * angle,
            (r[(1, 0)] - r[(0, 1)]) / denom * angle,
        )
    }
}
