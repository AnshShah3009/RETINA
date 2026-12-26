//! `cv_native.stereo`: depth from two cameras (cv-calib3d).

use cv_calib3d::{
    CameraUncertainty, DisparityMap, ExtendedCalibrationOptions, FisheyeCalibrationOptions,
    RigCalibration, RigCamera, SgmMatcher, StereoCalibrationResult, StereoMatcherCtx,
    StereoRectifyOptions,
};
use cv_core::{CameraIntrinsics, ExtendedDistortion, FisheyeDistortion, LensModel, Pose, Rect};
use cv_slam::Lens;
use nalgebra::{Matrix4, Point2};
use numpy::{PyArray1, PyArray2, PyArray3};
use pyo3::prelude::*;

use crate::calib::{
    coefficient_count, read_boards, read_camera, read_coefficients, read_images, same_points,
};
use crate::errors::Error;
use crate::functions;
use crate::helpers::{
    Gray, array_nd, array1, array2, image_size, lens as read_lens, matrix, matrix_to_py,
    points_or_nan, pose as read_pose, poses_to_py, positive, read, require, run, same_length,
    size as checked_size, value_error,
};
use crate::runtime::runner_if;

type Matrix<'py> = Bound<'py, PyArray2<f64>>;
type Lenses<'py> = (Matrix<'py>, Bound<'py, PyArray1<f64>>);
type Rectangle = (u32, u32, u32, u32);
type Rectified<'py> = (
    Matrix<'py>,
    Matrix<'py>,
    Matrix<'py>,
    Matrix<'py>,
    Matrix<'py>,
    Rectangle,
    Rectangle,
);

fn lens(name: &str, coefficients: Option<&Bound<'_, PyAny>>, fisheye: bool) -> PyResult<Lens> {
    match coefficients {
        Some(c) => read_lens(name, c, fisheye),
        None if fisheye => Ok(FisheyeDistortion::none().into()),
        None => Ok(ExtendedDistortion::none().into()),
    }
}

/// Which coefficients of a perspective lens to fit.
struct Choice {
    rational: bool,
    thin_prism: bool,
    tilted: bool,
    /// Those that stay as they are.
    kept: [bool; 14],
}

impl Choice {
    /// `None` if the caller chose nothing.
    fn new(
        rational: bool,
        thin_prism: bool,
        tilted: bool,
        fix_coefficients: &[String],
    ) -> PyResult<Option<Self>> {
        let any = rational || thin_prism || tilted || !fix_coefficients.is_empty();
        let kept = read_coefficients(fix_coefficients)?;
        Ok(any.then_some(Self {
            rational,
            thin_prism,
            tilted,
            kept,
        }))
    }

    /// Number of coefficients of the chosen model.
    fn count(&self) -> usize {
        coefficient_count(self.rational, self.thin_prism, self.tilted)
    }

    /// Improves a known camera. A coefficient that is 0 stays 0, unless its
    /// part of the model was chosen.
    fn improve(
        &self,
        k: CameraIntrinsics,
        lens: &ExtendedDistortion,
    ) -> ExtendedCalibrationOptions {
        let c = lens.coefficients();
        let chosen = |i: usize| match i {
            0..5 => false,
            5..8 => self.rational,
            8..12 => self.thin_prism,
            _ => self.tilted,
        };
        ExtendedCalibrationOptions {
            rational: true,
            thin_prism: true,
            tilted: true,
            initial: Some((k, *lens)),
            fix_coefficients: std::array::from_fn(|i| self.kept[i] || (c[i] == 0.0 && !chosen(i))),
            ..Default::default()
        }
    }
}

/// Run the body with `$l` and `$r` as the models inside two [`Lens`]es of one
/// kind.
macro_rules! with_lenses {
    ($left:expr, $right:expr, ($l:ident, $r:ident) => $body:expr) => {
        match ($left, $right) {
            (Lens::Perspective($l), Lens::Perspective($r)) => $body,
            (Lens::Fisheye($l), Lens::Fisheye($r)) => $body,
            _ => unreachable!("one flag decides the kind of both lenses"),
        }
    };
}

/// Find how two cameras stand to each other from views of a flat pattern that both saw at the
/// same time, `cv2.stereoCalibrate`.
///
/// Args:
///     object_points: the pattern in its own frame, (N, 3) float32 or float64 with z = 0: one
///         array for all views, or a sequence with one for each view.
///     left_points, right_points: for each view, where the left and the right camera saw them,
///         (N, 2) float32 or float64.
///     left_camera_matrix, right_camera_matrix: (3, 3) float64, from
///         `calib.calibrate_camera` or `calib.calibrate_fisheye_camera`.
///     left_dist_coeffs, right_dist_coeffs: float64 in OpenCV's order. None is no lens.
///     fisheye: the coefficients are the four of OpenCV's `fisheye` model.
///     refine_cameras: also improve both cameras, such that all points fit best. A
///         coefficient that is 0 stays 0, unless its model is asked for next. Needs 3 views;
///         otherwise one is enough.
///     rational, thin_prism, tilted: with `refine_cameras` also fit k4 to k6, s1 to s4, or the
///         tilt of the sensor, whatever they were. Not for fisheye lenses.
///     fix_coefficients: names of coefficients that `refine_cameras` keeps as they are, see
///         `calib.calibrate_camera`. Not for fisheye lenses.
///
/// Returns:
///     (pose, error, (left_camera_matrix, left_dist_coeffs), (right_camera_matrix,
///     right_dist_coeffs)): the transform from the left to the right camera, (4, 4) float64,
///     with the unit of `object_points`; the root mean square of the distances between seen
///     and projected points, in pixels; and the cameras, as they were or refined.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib, stereo
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> board, view, rig = calib.chessboard_points((9, 6), 0.05), np.eye(4), np.eye(4)
///     >>> view[:3, 3], rig[0, 3] = [-0.2, -0.1, 0.6], -0.12  # the right camera is 12 cm away
///     >>> left = calib.project_points(board, view, K)
///     >>> right = calib.project_points(board, rig @ view, K)
///     >>> pose, error, *cameras = stereo.calibrate_stereo(board, [left], [right], K, None, K, None)
///     >>> bool(np.allclose(pose, rig, atol=1e-6))
///     True
#[pyfunction]
#[pyo3(signature = (
    object_points, left_points, right_points, left_camera_matrix, left_dist_coeffs,
    right_camera_matrix, right_dist_coeffs, fisheye=false, refine_cameras=false, rational=false,
    thin_prism=false, tilted=false, fix_coefficients=vec![]
), text_signature = "(object_points, left_points, right_points, left_camera_matrix, \
    left_dist_coeffs, right_camera_matrix, right_dist_coeffs, fisheye=False, \
    refine_cameras=False, rational=False, thin_prism=False, tilted=False, fix_coefficients=())")]
#[allow(clippy::too_many_arguments)]
fn calibrate_stereo<'py>(
    py: Python<'py>,
    object_points: &Bound<'py, PyAny>,
    left_points: &Bound<'py, PyAny>,
    right_points: &Bound<'py, PyAny>,
    left_camera_matrix: &Bound<'py, PyAny>,
    left_dist_coeffs: Option<&Bound<'py, PyAny>>,
    right_camera_matrix: &Bound<'py, PyAny>,
    right_dist_coeffs: Option<&Bound<'py, PyAny>>,
    fisheye: bool,
    refine_cameras: bool,
    rational: bool,
    thin_prism: bool,
    tilted: bool,
    fix_coefficients: Vec<String>,
) -> PyResult<(Matrix<'py>, f64, Lenses<'py>, Lenses<'py>)> {
    let left_k = read_camera("left_camera_matrix", left_camera_matrix, (0, 0))?;
    let right_k = read_camera("right_camera_matrix", right_camera_matrix, (0, 0))?;
    let left_lens = lens("left_dist_coeffs", left_dist_coeffs, fisheye)?;
    let right_lens = lens("right_dist_coeffs", right_dist_coeffs, fisheye)?;
    let choice = Choice::new(rational, thin_prism, tilted, &fix_coefficients)?;
    if choice.is_some() && (fisheye || !refine_cameras) {
        return Err(value_error(
            "refine_cameras",
            "a choice of coefficients needs refine_cameras=True and fisheye=False",
        ));
    }
    let least = if refine_cameras { 3 } else { 1 };
    let left = read_images("left_points", left_points, least)?;
    let right = read_images("right_points", right_points, least)?;
    let views = left.len();
    require(
        "right_points",
        right.len(),
        right.len() == views,
        &format!("{views} views like left_points"),
    )?;
    let boards = read_boards(object_points, views)?;
    same_points("left_points", &left, &boards)?;
    same_points("right_points", &right, &boards)?;

    // As many coefficients as came in.
    let length = |c: Option<&Bound<'_, PyAny>>| match c {
        Some(c) => c.len(),
        None => Ok(if fisheye { 4 } else { 5 }),
    };
    let mut lengths = (length(left_dist_coeffs)?, length(right_dist_coeffs)?);
    if let (Lens::Perspective(l), Lens::Perspective(r), Some(choice)) =
        (&left_lens, &right_lens, &choice)
    {
        let options = [choice.improve(left_k, l), choice.improve(right_k, r)];
        let result = run(py, "calibrate_stereo", || {
            let sizes = [(0, 0); 2]; // Only an estimate of the cameras would need them.
            let options = [&options[0], &options[1]];
            Ok::<_, Error>(cv_calib3d::stereo_calibrate_extended(
                &boards, &left, &right, sizes, options,
            )?)
        })?;
        let least = choice.count();
        lengths = (lengths.0.max(least), lengths.1.max(least));
        return result_to_py(py, &result, lengths);
    }
    with_lenses!(&left_lens, &right_lens, (l, r) => {
        let result = run(py, "calibrate_stereo", || {
            let result = cv_calib3d::stereo_calibrate_lens(
                &boards, &left, &right, (&left_k, l), (&right_k, r), refine_cameras,
            )?;
            Ok::<_, Error>(result)
        })?;
        result_to_py(py, &result, lengths)
    })
}

fn result_to_py<'py, L: LensModel>(
    py: Python<'py>,
    result: &StereoCalibrationResult<L>,
    (left, right): (usize, usize),
) -> PyResult<(Matrix<'py>, f64, Lenses<'py>, Lenses<'py>)> {
    let camera = |camera: &cv_calib3d::CameraCalibrationResult<L>, n: usize| {
        let lens = camera.distortion.coefficients().as_ref()[..n].to_vec();
        PyResult::Ok((
            matrix_to_py(py, &camera.intrinsics.matrix())?,
            array1(py, lens),
        ))
    };
    Ok((
        matrix_to_py(py, &result.relative_extrinsics.matrix())?,
        result.rms_reprojection_error,
        camera(&result.left, left)?,
        camera(&result.right, right)?,
    ))
}

/// Camera matrix and coefficients.
type KnownCamera<'py> = (Bound<'py, PyAny>, Option<Bound<'py, PyAny>>);
/// Poses, error, cameras, boards, errors by view, uncertainties.
type CameraRig<'py> = (
    Bound<'py, PyArray3<f64>>,
    f64,
    Vec<Lenses<'py>>,
    Bound<'py, PyArray3<f64>>,
    Matrix<'py>,
    Vec<Uncertainty<'py>>,
);
type Uncertainty<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Matrix<'py>,
);

/// Find any number of cameras that are fixed to each other from views of a flat pattern,
/// `cv2.calibrateMultiview`.
///
/// Not every camera has to see every view. It is enough that common views link any two cameras,
/// if need be through others in between. Each camera is calibrated alone, unless it is known,
/// then poses and cameras are fitted to all points at once. OpenCV fits only the poses in this
/// last step.
///
/// Args:
///     object_points: the pattern in its own frame, (N, 3) float32 or float64 with z = 0: one
///         array for all views, or a sequence with one for each view.
///     image_points: for each camera a sequence with the pixels of each view, (N, 2) float32 or
///         float64. None is a view in which the camera did not see the pattern, and a row of
///         NaN a point that it did not see.
///     sizes: (width, height) of the images of each camera. Only needed without `cameras`.
///     cameras: the (camera_matrix, dist_coeffs) of each camera, for example from
///         `calib.calibrate_camera`, where dist_coeffs may be None. If given, one common view is
///         enough. Otherwise each camera needs 3 views, better 10 or more.
///     fisheye: the cameras have OpenCV's `fisheye` model: one bool for all or one for each.
///     refine_cameras: also improve `cameras`. A coefficient that is 0 stays 0, unless its model
///         is asked for next.
///     rational, thin_prism, tilted: also fit k4 to k6, s1 to s4, or the tilt of the sensor.
///     fix_coefficients: names of coefficients to keep as they are, 0 without `cameras`, see
///         `calib.calibrate_camera`. Keeping k3 is safer with few views. These four are for the
///         cameras that are not `fisheye`, and with `cameras` they need `refine_cameras`.
///     outlier_scale: an error of this many pixels counts half, and larger ones less, so that
///         wrong corners do little harm. A few times the usual error is a good choice. None
///         counts all points the same.
///
/// Returns:
///     (poses, error, cameras, board_poses, view_errors, uncertainty): the transforms from the
///     first camera to each, (C, 4, 4) float64, with the unit of `object_points`; the root mean
///     square of the distances between seen and projected points, in pixels; a list with the
///     (camera_matrix, dist_coeffs) of each camera; the transforms from the pattern to the first
///     camera, (V, 4, 4) float64, NaN where no camera saw enough of it; the error of each camera
///     in each view, (C, V) float64, NaN where it did not see the pattern; and for each camera
///     the standard deviations of fx, fy, cx, cy and of the coefficients, and the (6, 6)
///     covariance of its pose, first of a rotation vector in the frame of the camera, then of
///     the translation. They are 0 for what was fixed and inf for what the views do not tell.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib, stereo
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> board, view, rig = calib.chessboard_points((9, 6), 0.05), np.eye(4), np.eye(4)
///     >>> view[:3, 3], rig[0, 3] = [-0.2, -0.1, 0.6], -0.12  # each 12 cm from the one before
///     >>> see = lambda pose: calib.project_points(board, pose @ view, K)
///     >>> images = [[see(np.eye(4)), None], [see(rig), see(np.eye(4))], [None, see(rig)]]
///     >>> poses, error, *rest = stereo.calibrate_cameras(board, images, cameras=[(K, None)] * 3)
///     >>> bool(np.allclose(poses[2], rig @ rig, atol=1e-6))
///     True
#[pyfunction]
#[pyo3(signature = (
    object_points, image_points, sizes=None, cameras=None, fisheye=None, refine_cameras=false,
    rational=false, thin_prism=false, tilted=false, fix_coefficients=vec![], outlier_scale=None
), text_signature = "(object_points, image_points, sizes=None, cameras=None, fisheye=None, \
    refine_cameras=False, rational=False, thin_prism=False, tilted=False, fix_coefficients=(), \
    outlier_scale=None)")]
#[allow(clippy::too_many_arguments)]
fn calibrate_cameras<'py>(
    py: Python<'py>,
    object_points: &Bound<'py, PyAny>,
    image_points: &Bound<'py, PyAny>,
    sizes: Option<Vec<(u32, u32)>>,
    cameras: Option<Vec<KnownCamera<'py>>>,
    fisheye: Option<&Bound<'py, PyAny>>,
    refine_cameras: bool,
    rational: bool,
    thin_prism: bool,
    tilted: bool,
    fix_coefficients: Vec<String>,
    outlier_scale: Option<f64>,
) -> PyResult<CameraRig<'py>> {
    let images = read_sightings(image_points)?;
    let count = images.len();
    let views = images[0].len();
    let fisheye = one_or_each("fisheye", fisheye, count)?;
    let choice = Choice::new(rational, thin_prism, tilted, &fix_coefficients)?;
    if choice.is_some() && !fisheye.contains(&false) {
        return Err(value_error(
            "fisheye",
            "a choice of coefficients needs a camera that is not fisheye",
        ));
    }
    if choice.is_some() && cameras.is_some() && !refine_cameras {
        return Err(value_error(
            "refine_cameras",
            "a choice of coefficients for known cameras needs refine_cameras=True",
        ));
    }
    let cameras: Vec<(RigCamera, usize)> = match (cameras, sizes) {
        (Some(cameras), _) => {
            same_length("cameras", cameras.len(), count)?;
            let cameras = cameras.iter().zip(&fisheye).enumerate();
            cameras
                .map(|(i, (camera, &fisheye))| {
                    let choice = choice.as_ref();
                    known_camera(
                        &format!("cameras[{i}]"),
                        camera,
                        fisheye,
                        refine_cameras,
                        choice,
                    )
                })
                .collect::<PyResult<_>>()?
        }
        (None, None) => {
            return Err(value_error("sizes", "expected sizes or cameras, got None"));
        }
        (None, Some(sizes)) => {
            same_length("sizes", sizes.len(), count)?;
            let cameras = sizes.into_iter().zip(&fisheye);
            cameras
                .map(|(size, &fisheye)| unknown_camera(size, fisheye, choice.as_ref()))
                .collect::<PyResult<_>>()?
        }
    };
    if let Some(scale) = outlier_scale {
        positive("outlier_scale", scale)?;
    }
    let boards = read_boards(object_points, views)?;
    for (i, images) in images.iter().enumerate() {
        for (j, (image, board)) in images.iter().zip(&boards).enumerate() {
            if !image.is_empty() {
                let name = format!("image_points[{i}][{j}]");
                same_length(&name, image.len(), board.len())?;
            }
        }
    }
    let (cameras, lengths): (Vec<_>, Vec<_>) = cameras.into_iter().unzip();
    let rig = run(py, "calibrate_cameras", || {
        let rig = cv_calib3d::calibrate_cameras(&boards, &images, &cameras, outlier_scale)?;
        Ok::<_, Error>(rig)
    })?;
    rig_to_py(py, &rig, &lengths)
}

/// What every camera saw in every view, empty for None.
fn read_sightings(points: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<Vec<Point2<f64>>>>> {
    let mut cameras: Vec<Vec<Vec<Point2<f64>>>> = Vec::new();
    for (i, views) in points.try_iter()?.enumerate() {
        let read = |(j, image): (usize, PyResult<Bound<'_, PyAny>>)| {
            let image = image?;
            if image.is_none() {
                return Ok(Vec::new());
            }
            points_or_nan(&format!("image_points[{i}][{j}]"), &image)
        };
        let camera = views?.try_iter()?.enumerate().map(read);
        let camera = camera.collect::<PyResult<Vec<_>>>()?;
        let expected = cameras.first().map_or(camera.len(), Vec::len);
        let name = format!("image_points[{i}]");
        let views = format!("{} views like the first camera", expected);
        require(&name, camera.len(), camera.len() == expected, &views)?;
        require(&name, 0, !camera.is_empty(), "at least 1 view")?;
        cameras.push(camera);
    }
    require("image_points", 0, !cameras.is_empty(), "at least 1 camera")?;
    Ok(cameras)
}

/// One flag for all cameras or one for each. None is False.
fn one_or_each(name: &str, flag: Option<&Bound<'_, PyAny>>, count: usize) -> PyResult<Vec<bool>> {
    let Some(flag) = flag else {
        return Ok(vec![false; count]);
    };
    if let Ok(flag) = flag.extract::<bool>() {
        return Ok(vec![flag; count]);
    }
    let flags: Vec<bool> = flag.extract()?;
    same_length(name, flags.len(), count)?;
    Ok(flags)
}

/// A camera that was calibrated before, and how many coefficients to return.
fn known_camera(
    name: &str,
    (k, coefficients): &KnownCamera<'_>,
    fisheye: bool,
    refine: bool,
    choice: Option<&Choice>,
) -> PyResult<(RigCamera, usize)> {
    let intrinsics = read_camera(name, k, (0, 0))?;
    let lens = lens(name, coefficients.as_ref(), fisheye)?;
    let given = coefficients.as_ref().map(PyAnyMethods::len).transpose()?;
    let length = given.unwrap_or(if fisheye { 4 } else { 5 });
    if let (Lens::Perspective(lens), Some(choice)) = (&lens, choice) {
        let camera = RigCamera::Perspective {
            image_size: (0, 0), // Only an estimate of the camera would need it.
            options: choice.improve(intrinsics, lens),
        };
        return Ok((camera, length.max(choice.count())));
    }
    let camera = RigCamera::Known {
        intrinsics,
        lens,
        refine,
    };
    Ok((camera, length))
}

/// A camera to calibrate, and how many coefficients its lens has.
fn unknown_camera(
    size: (u32, u32),
    fisheye: bool,
    choice: Option<&Choice>,
) -> PyResult<(RigCamera, usize)> {
    let image_size = checked_size("sizes", size)?;
    if fisheye {
        let options = FisheyeCalibrationOptions::default();
        return Ok((
            RigCamera::Fisheye {
                image_size,
                options,
            },
            4,
        ));
    }
    let options = choice.map_or_else(ExtendedCalibrationOptions::default, |choice| {
        ExtendedCalibrationOptions {
            rational: choice.rational,
            thin_prism: choice.thin_prism,
            tilted: choice.tilted,
            fix_coefficients: choice.kept,
            ..Default::default()
        }
    });
    let camera = RigCamera::Perspective {
        image_size,
        options,
    };
    Ok((camera, choice.map_or(5, Choice::count)))
}

fn rig_to_py<'py>(
    py: Python<'py>,
    rig: &RigCalibration,
    lengths: &[usize],
) -> PyResult<CameraRig<'py>> {
    let camera = |(camera, &n): (&cv_calib3d::CalibratedCamera, &usize)| {
        let lens = match &camera.lens {
            Lens::Perspective(lens) => lens.coefficients()[..n].to_vec(),
            Lens::Fisheye(lens) => lens.coefficients()[..n].to_vec(),
        };
        let k = matrix_to_py(py, &camera.intrinsics.matrix())?;
        PyResult::Ok((k, array1(py, lens)))
    };
    let uncertainty = |(camera, &n): (&cv_calib3d::CalibratedCamera, &usize)| {
        let CameraUncertainty {
            intrinsics,
            lens,
            pose,
        } = &camera.uncertainty;
        PyResult::Ok((
            array1(py, intrinsics.to_vec()),
            array1(py, lens[..n].to_vec()),
            matrix_to_py(py, pose)?,
        ))
    };
    let cameras = || rig.cameras.iter().zip(lengths);
    let missing = Matrix4::repeat(f64::NAN);
    let boards = rig.board_poses.iter();
    let boards = boards.map(|pose| pose.as_ref().map_or(missing, Pose::matrix));
    let errors = rig.view_errors.iter().flatten();
    Ok((
        poses_to_py(py, rig.cameras.iter().map(|camera| camera.pose.matrix()))?,
        rig.rms_reprojection_error,
        cameras().map(camera).collect::<PyResult<_>>()?,
        poses_to_py(py, boards)?,
        array2(
            py,
            errors.map(|error| error.unwrap_or(f64::NAN)).collect(),
            rig.board_poses.len(),
        )?,
        cameras().map(uncertainty).collect::<PyResult<_>>()?,
    ))
}

/// Find how to turn and scale the images of two cameras such that a point lies on the same row
/// of both, `cv2.stereoRectify`.
///
/// `calib.undistort_maps` makes the images: give it the camera matrix and lens of a camera, its
/// rotation, and the first three columns of its projection as `new_camera_matrix`.
///
/// Args:
///     left_camera_matrix, left_dist_coeffs, right_camera_matrix, right_dist_coeffs, fisheye:
///         see `calibrate_stereo`.
///     size: (width, height) of the images of both cameras.
///     pose: (4, 4) float64 transform from the left to the right camera, as
///         `calibrate_stereo` finds it.
///     alpha: 0 shows only valid pixels, 1 every pixel of both images. None keeps the scale of
///         the cameras; for a fisheye lens it is the same as 0.
///     new_size: (width, height) of the rectified images. None is `size`.
///     zero_disparity: a point far away has a disparity of 0. False centres each image on its
///         own, which shows more of a scene that is close. `CALIB_ZERO_DISPARITY`.
///
/// Returns:
///     (left_rotation, right_rotation, left_projection, right_projection, q, left_valid,
///     right_valid): (3, 3) float64 rotations from the cameras to the rectified ones; their
///     (3, 4) float64 projections, for points in the frame of the rectified left camera; the
///     (4, 4) float64 matrix for `disparity_to_points`; and (x, y, width, height) of the
///     valid part of each image. If one camera is above the other, points share a column
///     instead of a row.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import stereo
///     >>> K, rig = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]]), np.eye(4)
///     >>> rig[0, 3] = -0.12  # the right camera is 12 cm to the right
///     >>> _, _, _, right, q, _, _ = stereo.rectify_stereo(K, None, K, None, (640, 480), rig)
///     >>> print(round(-right[0, 3] / right[0, 0], 6))  # the distance between the cameras
///     0.12
#[pyfunction]
#[pyo3(signature = (
    left_camera_matrix, left_dist_coeffs, right_camera_matrix, right_dist_coeffs, size, pose,
    alpha=Some(0.0), new_size=None, zero_disparity=true, fisheye=false
), text_signature = "(left_camera_matrix, left_dist_coeffs, right_camera_matrix, \
    right_dist_coeffs, size, pose, alpha=0.0, new_size=None, zero_disparity=True, fisheye=False)")]
#[allow(clippy::too_many_arguments)]
fn rectify_stereo<'py>(
    py: Python<'py>,
    left_camera_matrix: &Bound<'py, PyAny>,
    left_dist_coeffs: Option<&Bound<'py, PyAny>>,
    right_camera_matrix: &Bound<'py, PyAny>,
    right_dist_coeffs: Option<&Bound<'py, PyAny>>,
    size: (u32, u32),
    pose: &Bound<'py, PyAny>,
    alpha: Option<f64>,
    new_size: Option<(u32, u32)>,
    zero_disparity: bool,
    fisheye: bool,
) -> PyResult<Rectified<'py>> {
    let size = checked_size("size", size)?;
    let new_size = new_size.map(|s| checked_size("new_size", s)).transpose()?;
    let left_k = read_camera("left_camera_matrix", left_camera_matrix, size)?;
    let right_k = read_camera("right_camera_matrix", right_camera_matrix, size)?;
    let left_lens = lens("left_dist_coeffs", left_dist_coeffs, fisheye)?;
    let right_lens = lens("right_dist_coeffs", right_dist_coeffs, fisheye)?;
    let pose = read_pose("pose", pose)?;
    if let Some(alpha) = alpha {
        require("alpha", alpha, (0.0..=1.0).contains(&alpha), "0 to 1")?;
    }
    let found = run(py, "rectify_stereo", || {
        let found = match (&left_lens, &right_lens) {
            (Lens::Fisheye(l), Lens::Fisheye(r)) => cv_calib3d::stereo_rectify_fisheye(
                (&left_k, l),
                (&right_k, r),
                &pose,
                alpha.unwrap_or(0.0),
                new_size,
                zero_disparity,
                1.0,
            )?,
            _ => with_lenses!(&left_lens, &right_lens, (l, r) => {
                let options = StereoRectifyOptions { alpha, new_size, zero_disparity };
                cv_calib3d::stereo_rectify((&left_k, l), (&right_k, r), &pose, &options)?
            }),
        };
        Ok::<_, Error>(found)
    })?;
    let rectangle = |r: &Rect| (r.x as u32, r.y as u32, r.w as u32, r.h as u32);
    let m = &found.matrices;
    Ok((
        matrix_to_py(py, &m.r1)?,
        matrix_to_py(py, &m.r2)?,
        matrix_to_py(py, &m.p1)?,
        matrix_to_py(py, &m.p2)?,
        matrix_to_py(py, &m.q)?,
        rectangle(&found.valid[0]),
        rectangle(&found.valid[1]),
    ))
}

/// Match two rectified images by semi-global matching, `cv2.StereoSGBM`.
///
/// Args:
///     left, right: (H, W) or (H, W, 1) uint8, of the same shape. Their brightness may differ.
///     max_disparity: the largest disparity that is tried. A point nearer than
///         focal length * distance of the cameras / max_disparity is not found.
///     min_disparity: the smallest one; may be negative.
///     p1, p2: penalties for a disparity that changes by one, or by more, from a pixel to its
///         neighbour, 0 <= p1 <= p2 <= 4000. Larger ones give smoother surfaces.
///     uniqueness_ratio: by how many percent, 0 to 99, the second-best match must be worse.
///         0 gives more disparities on surfaces with little texture, and more wrong ones.
///     max_left_right_difference: how far the disparity seen from the right image may differ.
///         None skips that check.
///     speckle_size: islands of at most this many pixels are removed.
///
/// Returns:
///     (H, W) float32 disparities, column in left minus column in right, with fractions. NaN
///     without a trusted match, as in the first `max_disparity` columns.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import stereo
///     >>> scene = np.random.default_rng(0).integers(0, 256, (60, 200), np.uint8)
///     >>> disparity = stereo.disparity_sgm(scene[:, :180], scene[:, 12:192], max_disparity=31)
///     >>> print(np.nanmedian(disparity).round())
///     12.0
#[pyfunction]
#[pyo3(signature = (
    left, right, max_disparity=64, min_disparity=0, p1=12, p2=60, uniqueness_ratio=5,
    max_left_right_difference=Some(1), speckle_size=100
), text_signature = "(left, right, max_disparity=64, min_disparity=0, p1=12, p2=60, \
    uniqueness_ratio=5, max_left_right_difference=1, speckle_size=100)")]
#[allow(clippy::too_many_arguments)]
fn disparity_sgm<'py>(
    py: Python<'py>,
    left: &Bound<'py, PyAny>,
    right: &Bound<'py, PyAny>,
    max_disparity: i32,
    min_disparity: i32,
    p1: u32,
    p2: u32,
    uniqueness_ratio: u32,
    max_left_right_difference: Option<u32>,
    speckle_size: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let left = Gray::read("left", left)?;
    let right = left.read_same_size("right", right)?.image;
    let left = left.image;
    let expected = format!("at least min_disparity, {min_disparity}");
    require(
        "max_disparity",
        max_disparity,
        max_disparity >= min_disparity,
        &expected,
    )?;
    require("p2", p2, p2 <= 4000, "at most 4000")?;
    require("p1", p1, p1 <= p2, "at most p2")?;
    require(
        "uniqueness_ratio",
        uniqueness_ratio,
        uniqueness_ratio < 100,
        "0 to 99",
    )?;
    let matcher = SgmMatcher {
        min_disparity,
        max_disparity,
        p1,
        p2,
        uniqueness_ratio,
        max_left_right_difference,
        speckle_size,
        ..SgmMatcher::default()
    };
    let map = run(py, "disparity_sgm", || {
        Ok::<_, Error>(matcher.compute_ctx(&left, &right, &runner_if(false)?)?)
    })?;
    array2(py, map.data, left.width() as usize)
}

fn read_disparity(obj: &Bound<'_, PyAny>) -> PyResult<DisparityMap> {
    let input = read::<f32>("disparity", obj, "(H, W)")?;
    let (height, width) = image_size("disparity", &input.shape)?;
    Ok(DisparityMap {
        data: input.data,
        width,
        height,
        min_disparity: i32::MIN,
        max_disparity: i32::MAX,
    })
}

/// Find the points that a disparity map shows, `cv2.reprojectImageTo3D`.
///
/// Args:
///     disparity: (H, W) float32, NaN where there is none.
///     q: (4, 4) float64 from `rectify_stereo`.
///
/// Returns:
///     (H, W, 3) float32 in the frame of the rectified left camera, in the unit of the pose
///     given to `rectify_stereo`. NaN without a disparity and for a point at infinity.
///     `points[np.isfinite(points[..., 2])]` is the (N, 3) that `geometry` takes.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import stereo
///     >>> K, rig = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]]), np.eye(4)
///     >>> rig[0, 3] = -0.12
///     >>> q = stereo.rectify_stereo(K, None, K, None, (640, 480), rig, alpha=None)[4]
///     >>> disparity = np.full((480, 640), 30, np.float32)
///     >>> print(stereo.disparity_to_points(disparity, q)[0, 0, 2])  # 500 * 0.12 / 30
///     2.0
#[pyfunction]
fn disparity_to_points<'py>(
    py: Python<'py>,
    disparity: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let map = read_disparity(disparity)?;
    let q = matrix::<4, 4>("q", q)?;
    let points = run(py, "disparity_to_points", || {
        let points = cv_calib3d::reproject_disparity(&map, &q);
        Ok::<_, Error>(points.into_iter().flatten().collect::<Vec<f32>>())
    })?;
    let shape = [map.height as usize, map.width as usize, 3];
    Ok(array_nd(py, points, &shape)?.cast_into()?)
}

/// Remove small islands from a disparity map, `cv2.filterSpeckles`. `disparity_sgm` does it.
///
/// Args:
///     disparity: (H, W) float32, NaN where there is none.
///     max_size: islands of at most this many pixels are removed.
///     max_step: neighbours whose disparities differ by at most this belong together.
///
/// Returns:
///     Like disparity, with NaN in place of the islands.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import stereo
///     >>> disparity = np.array([[5, 5, 5, 40, 40, 5, 5, 5]], np.float32)
///     >>> stereo.filter_speckles(disparity, max_size=2)
///     array([[ 5.,  5.,  5., nan, nan,  5.,  5.,  5.]], dtype=float32)
#[pyfunction]
#[pyo3(signature = (disparity, max_size=100, max_step=1.0))]
fn filter_speckles<'py>(
    py: Python<'py>,
    disparity: &Bound<'py, PyAny>,
    max_size: usize,
    max_step: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let mut map = read_disparity(disparity)?;
    require("max_step", max_step, max_step >= 0.0, "0 or more")?;
    run(py, "filter_speckles", || {
        cv_calib3d::filter_speckles(&mut map, max_size, max_step);
        Ok::<_, Error>(())
    })?;
    let width = map.width as usize;
    array2(py, map.data, width)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(
        m,
        calibrate_cameras,
        calibrate_stereo,
        rectify_stereo,
        disparity_sgm,
        disparity_to_points,
        filter_speckles,
    );
    Ok(())
}
