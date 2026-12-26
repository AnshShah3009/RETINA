//! `cv_native.calib`: cameras, lenses, poses and two-view geometry (cv-calib3d).

use cv_calib3d::{
    CameraCalibrationOptions, CameraCalibrationResult, ExtendedCalibrationOptions,
    FisheyeCalibrationOptions, ScoreMethod, SubpixCriteria, UsacOptions, UsacResult,
};
use cv_core::{CameraIntrinsics, ExtendedDistortion, FisheyeDistortion, LensModel, Pose};
use cv_imgproc::{BorderMode, Interpolation};
use cv_slam::Lens;
use nalgebra::{Matrix3, Point, Point2, Point3};
use numpy::{PyArray1, PyArray2, PyArray3, PyArrayDyn, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;

use crate::errors::Error;
use crate::functions;
use crate::helpers::{
    Gray, array1, array2, choice, fisheye_lens, fits_in_memory, lens as read_lens, matrix,
    matrix_to_py, perspective_lens, pinhole, points_f64, pose as read_pose, poses_to_py, positive,
    require, rows, run, same_length, size as checked_size, value_error,
};
use crate::runtime::runner;

type Matrix<'py> = Bound<'py, PyArray2<f64>>;
type Mask<'py> = Bound<'py, PyArray1<bool>>;
/// Where every pixel comes from: the column, then the row.
type Maps<'py> = (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>);
/// Camera matrix, distortion, poses and error.
type Calibration<'py> = (
    Matrix<'py>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray3<f64>>,
    f64,
);

/// Run the body with `$l` as the lens model inside a [`Lens`].
macro_rules! with_lens {
    ($lens:expr, $l:ident => $body:expr) => {
        match $lens {
            Lens::Perspective($l) => $body,
            Lens::Fisheye($l) => $body,
        }
    };
}

// After the macro, which `pose` needs.
mod epipolar;
mod hand_eye;
mod pose;
mod rig;
mod transforms;

fn camera(obj: &Bound<'_, PyAny>, size: (u32, u32)) -> PyResult<CameraIntrinsics> {
    read_camera("camera_matrix", obj, size)
}

pub fn read_camera(
    name: &str,
    obj: &Bound<'_, PyAny>,
    (width, height): (u32, u32),
) -> PyResult<CameraIntrinsics> {
    let [fx, fy, cx, cy] = pinhole(name, obj)?;
    Ok(CameraIntrinsics::new(fx, fy, cx, cy, width, height))
}

pub fn lens(coefficients: Option<&Bound<'_, PyAny>>, fisheye: bool) -> PyResult<Lens> {
    match coefficients {
        Some(c) => read_lens("dist_coeffs", c, fisheye),
        None if fisheye => Ok(FisheyeDistortion::new(0.0, 0.0, 0.0, 0.0).into()),
        None => Ok(ExtendedDistortion::none().into()),
    }
}

// ── The pattern ──────────────────────────────────────────────────────────────

/// `(columns, rows)` of inner corners.
fn pattern((columns, rows): (usize, usize), least: usize) -> PyResult<(usize, usize)> {
    if columns < least || rows < least || columns.saturating_mul(rows) > 1 << 20 {
        return Err(value_error(
            "pattern_size",
            format!(
                "expected (columns, rows) of at least {least} inner corners, got ({columns}, {rows})"
            ),
        ));
    }
    Ok((columns, rows))
}

/// List the inner corners of a chessboard in its own frame, for `calibrate_camera`.
///
/// Args:
///     pattern_size: (columns, rows) of inner corners.
///     square_size: length of the side of a square. The poses are in its unit.
///
/// Returns:
///     (columns * rows, 3) float32, row by row, with z = 0.
///
/// Example:
///     >>> from cv_native import calib
///     >>> calib.chessboard_points((2, 2), 0.5)
///     array([[0. , 0. , 0. ],
///            [0.5, 0. , 0. ],
///            [0. , 0.5, 0. ],
///            [0.5, 0.5, 0. ]], dtype=float32)
#[pyfunction]
#[pyo3(signature = (pattern_size, square_size=1.0))]
fn chessboard_points(
    py: Python<'_>,
    pattern_size: (usize, usize),
    square_size: f64,
) -> PyResult<Bound<'_, PyArray2<f32>>> {
    let pattern_size = pattern(pattern_size, 1)?;
    positive("square_size", square_size)?;
    let points = cv_calib3d::generate_chessboard_object_points(pattern_size, square_size);
    rows(py, points.iter().map(|p| [p.x, p.y, p.z].map(|v| v as f32)))
}

/// Find the inner corners of a chessboard, `cv2.findChessboardCorners` with
/// `cv2.cornerSubPix`.
///
/// Args:
///     image: (H, W) or (H, W, 1) uint8.
///     pattern_size: (columns, rows) of inner corners, at least 2 each.
///
/// Returns:
///     (columns * rows, 2) float64 pixels, row by row as `chessboard_points` lists them, or
///     None if the image does not show the whole board. The order may start at the opposite
///     corner, as a board looks the same when it is turned by 180 degrees.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> board = np.indices((6, 8)).sum(0) % 2 * 200 + 20  # 7 x 5 inner corners
///     >>> image = np.kron(board, np.ones((20, 20))).astype(np.uint8)
///     >>> image = np.pad(image, 30, constant_values=220)
///     >>> calib.find_chessboard_corners(image, (7, 5)).shape
///     (35, 2)
///     >>> calib.find_chessboard_corners(image, (9, 5)) is None
///     True
#[pyfunction]
fn find_chessboard_corners<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    pattern_size: (usize, usize),
) -> PyResult<Option<Matrix<'py>>> {
    let image = Gray::read("image", image)?.image;
    let pattern_size = pattern(pattern_size, 2)?;
    let corners = run(py, "find_chessboard_corners", || {
        // With valid arguments an error means that there is no board.
        Ok::<_, Error>(cv_calib3d::find_chessboard_corners(&image, pattern_size).ok())
    })?;
    corners
        .map(|corners| rows(py, corners.iter().map(|p| [p.x, p.y])))
        .transpose()
}

/// Move corners to where the gradients around them meet, `cv2.cornerSubPix`.
///
/// Args:
///     image: (H, W) or (H, W, 1) uint8.
///     corners: (N, 2) float32 or float64 pixels, near the true corners.
///     window: distance from the corner in pixels, on both axes, that is looked at.
///     max_iterations: bound on the steps per corner, at most 100.
///     epsilon: stop when a step is not longer than this, in pixels.
///
/// Returns:
///     (N, 2) float64. A corner that would leave its window stays where it was.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> image = np.zeros((40, 40), np.uint8)
///     >>> image[20:, 20:] = 200  # its corner lies between pixels 19 and 20
///     >>> calib.corner_subpix(image, np.array([[21.0, 18.0]])).round(1)
///     array([[19.6, 19.6]])
#[pyfunction]
#[pyo3(signature = (image, corners, window=5, max_iterations=30, epsilon=0.001))]
fn corner_subpix<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    corners: &Bound<'py, PyAny>,
    window: usize,
    max_iterations: usize,
    epsilon: f64,
) -> PyResult<Matrix<'py>> {
    let image = Gray::read("image", image)?.image;
    let mut corners = points_f64::<2>("corners", corners)?;
    require("window", window, (1..=1000).contains(&window), "1 to 1000")?;
    require(
        "max_iterations",
        max_iterations,
        max_iterations > 0,
        "at least 1",
    )?;
    require("epsilon", epsilon, epsilon >= 0.0, "0 or more")?;
    let criteria = SubpixCriteria {
        max_iters: Some(max_iterations),
        epsilon: Some(epsilon),
    };
    run(py, "corner_subpix", || {
        cv_calib3d::corner_subpix_with(&image, &mut corners, (window, window), None, criteria)?;
        Ok::<_, Error>(())
    })?;
    rows(py, corners.iter().map(|p| [p.x, p.y]))
}

// ── Calibration ──────────────────────────────────────────────────────────────

pub type Views<const D: usize> = Vec<Vec<nalgebra::Point<f64, D>>>;

/// What a camera saw in every view.
pub fn read_images(name: &str, points: &Bound<'_, PyAny>, least: usize) -> PyResult<Views<2>> {
    let mut images: Views<2> = Vec::new();
    for (i, points) in points.try_iter()?.enumerate() {
        images.push(points_f64(&format!("{name}[{i}]"), &points?)?);
    }
    let views = images.len();
    let expected = if least == 1 {
        "at least 1 view".into()
    } else {
        format!("at least {least} views")
    };
    require(name, views, views >= least, &expected)?;
    Ok(images)
}

/// The pattern of every view, from one for all or one for each.
pub fn read_boards(object_points: &Bound<'_, PyAny>, views: usize) -> PyResult<Views<3>> {
    let one_board = object_points
        .cast::<PyUntypedArray>()
        .is_ok_and(|a| a.ndim() == 2);
    if one_board {
        let board = points_f64("object_points", object_points)?;
        flat("object_points", &board)?;
        return Ok(vec![board; views]);
    }
    let mut boards: Views<3> = Vec::new();
    for (i, points) in object_points.try_iter()?.enumerate() {
        let name = format!("object_points[{i}]");
        let board = points_f64(&name, &points?)?;
        flat(&name, &board)?;
        boards.push(board);
    }
    let expected = format!("one array for all views or {views} of them");
    let n = boards.len();
    require("object_points", n, n == views, &expected)?;
    Ok(boards)
}

/// Every view must have as many pixels as its pattern has points.
pub fn same_points(name: &str, images: &Views<2>, boards: &Views<3>) -> PyResult<()> {
    for (i, (image, board)) in images.iter().zip(boards).enumerate() {
        same_length(&format!("{name}[{i}]"), image.len(), board.len())?;
    }
    Ok(())
}

/// The matching points of every view.
fn read_views(
    object_points: &Bound<'_, PyAny>,
    image_points: &Bound<'_, PyAny>,
    least: usize,
) -> PyResult<(Views<3>, Views<2>)> {
    let image = read_images("image_points", image_points, least)?;
    let object = read_boards(object_points, image.len())?;
    same_points("image_points", &image, &object)?;
    Ok((object, image))
}

fn flat(name: &str, board: &[Point3<f64>]) -> PyResult<()> {
    require(name, board.len(), board.len() >= 4, "at least 4 points")?;
    match board.iter().position(|p| p.z.abs() > 1e-9) {
        Some(i) => Err(value_error(
            name,
            format!(
                "expected a flat pattern with z = 0, but row {i} has z = {}",
                board[i].z
            ),
        )),
        None => Ok(()),
    }
}

fn calibration_to_py<'py, L: LensModel>(
    py: Python<'py>,
    result: &CameraCalibrationResult<L>,
    coefficients: usize,
) -> PyResult<Calibration<'py>> {
    let lens = result.distortion.coefficients().as_ref()[..coefficients].to_vec();
    Ok((
        matrix_to_py(py, &result.intrinsics.matrix())?,
        array1(py, lens),
        poses_to_py(py, result.extrinsics.iter().map(Pose::matrix))?,
        result.rms_reprojection_error,
    ))
}

const COEFFICIENTS: [&str; 14] = [
    "k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4", "tau_x", "tau_y",
];

/// Which of the 14 coefficients are named.
pub fn read_coefficients(names: &[String]) -> PyResult<[bool; 14]> {
    let options: Vec<(&str, usize)> = COEFFICIENTS.into_iter().zip(0..).collect();
    let mut found = [false; 14];
    for name in names {
        found[choice("fix_coefficients", name, &options)?] = true;
    }
    Ok(found)
}

/// How many coefficients OpenCV returns for a lens model.
pub fn coefficient_count(rational: bool, thin_prism: bool, tilted: bool) -> usize {
    match (rational, thin_prism, tilted) {
        (_, _, true) => 14,
        (_, true, _) => 12,
        (true, ..) => 8,
        _ => 5,
    }
}

/// Find the camera matrix and the lens from views of a flat pattern, `cv2.calibrateCamera`.
///
/// Args:
///     object_points: the pattern in its own frame, (N, 3) float32 or float64 with z = 0: one
///         array for all views, or a sequence with one for each view.
///     image_points: for each view, where the camera saw them, (N, 2) float32 or float64. At
///         least 3 views that differ in tilt, better 10 or more that fill the image. One is
///         enough with `camera_matrix`, if what it cannot tell is fixed.
///     size: (width, height) of the images.
///     rational: also fit k4, k5 and k6, for wide lenses. `CALIB_RATIONAL_MODEL`.
///     thin_prism: also fit s1 to s4. `CALIB_THIN_PRISM_MODEL`.
///     tilted: also fit the tilt of the sensor. `CALIB_TILTED_MODEL`.
///     zero_tangential: keep p1 and p2 at 0. `CALIB_ZERO_TANGENT_DIST`.
///     fix_k3: keep k3 at 0, or at its value in `dist_coeffs`, which is safer with few views.
///         `CALIB_FIX_K3`.
///     fix_aspect_ratio: keep fx / fy at this value. With `camera_matrix`, fy is what counts.
///     fix_principal_point: keep (cx, cy) at this place.
///     camera_matrix: (3, 3) float64 to start from, instead of an estimate.
///         `CALIB_USE_INTRINSIC_GUESS`.
///     dist_coeffs: the coefficients to start from, with `camera_matrix`. Those of a model that
///         is not fitted stay as they are.
///     fix_focal_length: keep fx and fy of `camera_matrix`. `CALIB_FIX_FOCAL_LENGTH`.
///     fix_coefficients: names of coefficients to keep at the values of `dist_coeffs`, or else
///         at 0: k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, tau_x, tau_y. `CALIB_FIX_K1`
///         and so on.
///
/// Returns:
///     (camera_matrix, dist_coeffs, poses, error): (3, 3) float64; float64 in OpenCV's order,
///     5 of them, or 8, 12 or 14 with the rational, thin-prism or tilted model or if
///     `dist_coeffs` has more; the
///     pattern-to-camera transform of each view, (V, 4, 4) float64; and the root mean square
///     of the distances between seen and projected points, in pixels. The error can be larger
///     than OpenCV's, which also accepts lenses with a pole or a fold between the points, beyond
///     which no pixel can be undistorted.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> board = calib.chessboard_points((9, 6), 0.05)
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> views = []
///     >>> for tilt in (-0.5, 0.2, 0.5):  # stands in for find_chessboard_corners on photos
///     ...     c, s = np.cos(tilt), np.sin(tilt)
///     ...     x, y = [[1, 0, 0], [0, c, -s], [0, s, c]], [[c, 0, s], [0, 1, 0], [-s, 0, c]]
///     ...     pose = np.eye(4)
///     ...     pose[:3, :3], pose[:3, 3] = np.array(x) @ y, [-0.2, -0.1, 0.6]
///     ...     views.append(calib.project_points(board, pose, K))
///     >>> camera_matrix, dist_coeffs, poses, error = calib.calibrate_camera(
///     ...     board, views, (640, 480), fix_k3=True)
///     >>> bool(np.allclose(camera_matrix, K, atol=0.01)), error < 1e-3
///     (True, True)
#[pyfunction]
#[pyo3(signature = (
    object_points, image_points, size, rational=false, thin_prism=false, tilted=false,
    zero_tangential=false, fix_k3=false, fix_aspect_ratio=None, fix_principal_point=None,
    camera_matrix=None, dist_coeffs=None, fix_focal_length=false, fix_coefficients=vec![]
), text_signature = "(object_points, image_points, size, rational=False, thin_prism=False, \
    tilted=False, zero_tangential=False, fix_k3=False, fix_aspect_ratio=None, \
    fix_principal_point=None, camera_matrix=None, dist_coeffs=None, fix_focal_length=False, \
    fix_coefficients=())")]
#[allow(clippy::too_many_arguments)]
fn calibrate_camera<'py>(
    py: Python<'py>,
    object_points: &Bound<'py, PyAny>,
    image_points: &Bound<'py, PyAny>,
    size: (u32, u32),
    rational: bool,
    thin_prism: bool,
    tilted: bool,
    zero_tangential: bool,
    fix_k3: bool,
    fix_aspect_ratio: Option<f64>,
    fix_principal_point: Option<(f64, f64)>,
    camera_matrix: Option<&Bound<'py, PyAny>>,
    dist_coeffs: Option<&Bound<'py, PyAny>>,
    fix_focal_length: bool,
    fix_coefficients: Vec<String>,
) -> PyResult<Calibration<'py>> {
    let size = checked_size("size", size)?;
    if let Some(ratio) = fix_aspect_ratio {
        positive("fix_aspect_ratio", ratio)?;
    }
    if let Some((x, y)) = fix_principal_point
        && !(x.is_finite() && y.is_finite())
    {
        return Err(value_error(
            "fix_principal_point",
            "expected finite numbers",
        ));
    }
    let fix_coefficients = read_coefficients(&fix_coefficients)?;
    let initial = match (camera_matrix, dist_coeffs) {
        (Some(k), c) => {
            let lens = match c {
                Some(c) => perspective_lens("dist_coeffs", c)?,
                None => ExtendedDistortion::none(),
            };
            Some((camera(k, size)?, lens))
        }
        (None, None) if !fix_focal_length => None,
        _ => {
            return Err(value_error(
                "camera_matrix",
                "dist_coeffs and fix_focal_length need one to start from",
            ));
        }
    };
    let least = if initial.is_some() { 1 } else { 3 };
    let (object, image) = read_views(object_points, image_points, least)?;
    let options = ExtendedCalibrationOptions {
        base: CameraCalibrationOptions {
            fix_aspect_ratio,
            fix_principal_point,
            zero_tangent_dist: zero_tangential,
            fix_k3,
            fix_focal_length,
            ..Default::default()
        },
        rational,
        thin_prism,
        tilted,
        initial,
        fix_coefficients,
    };
    let given = dist_coeffs.map_or(Ok(0), |c| c.len())?;
    let coefficients = coefficient_count(rational, thin_prism, tilted).max(given);
    let result = run(py, "calibrate_camera", || {
        let result = cv_calib3d::calibrate_camera_extended(&object, &image, size, options)?;
        Ok::<_, Error>(result)
    })?;
    calibration_to_py(py, &result, coefficients)
}

/// Find the camera matrix and the lens of a fisheye camera, `cv2.fisheye.calibrate` with
/// `CALIB_FIX_SKEW`.
///
/// Args:
///     object_points, image_points, size: see `calibrate_camera`. Every point must be less than
///         90 degrees from the axis of the camera.
///
/// Returns:
///     (camera_matrix, dist_coeffs, poses, error) as `calibrate_camera`, with the 4
///     coefficients that the other functions take with `fisheye=True`.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> board = calib.chessboard_points((9, 6), 0.05)
///     >>> K = np.array([[300.0, 0, 320], [0, 300, 240], [0, 0, 1]])
///     >>> lens, views = np.array([0.05, -0.01, 0, 0]), []
///     >>> for tilt in (-0.5, 0.2, 0.5):  # stands in for find_chessboard_corners on photos
///     ...     c, s = np.cos(tilt), np.sin(tilt)
///     ...     x, y = [[1, 0, 0], [0, c, -s], [0, s, c]], [[c, 0, s], [0, 1, 0], [-s, 0, c]]
///     ...     pose = np.eye(4)
///     ...     pose[:3, :3], pose[:3, 3] = np.array(x) @ y, [-0.2, -0.1, 0.3]
///     ...     views.append(calib.project_points(board, pose, K, lens, fisheye=True))
///     >>> camera_matrix, dist_coeffs, poses, error = calib.calibrate_fisheye_camera(
///     ...     board, views, (640, 480))
///     >>> bool(np.allclose(camera_matrix, K, atol=0.1)), dist_coeffs.shape
///     (True, (4,))
#[pyfunction]
fn calibrate_fisheye_camera<'py>(
    py: Python<'py>,
    object_points: &Bound<'py, PyAny>,
    image_points: &Bound<'py, PyAny>,
    size: (u32, u32),
) -> PyResult<Calibration<'py>> {
    let size = checked_size("size", size)?;
    let (object, image) = read_views(object_points, image_points, 3)?;
    let options = FisheyeCalibrationOptions::default();
    let result = run(py, "calibrate_fisheye_camera", || {
        let result = cv_calib3d::calibrate_camera_fisheye(&object, &image, size, options)?;
        Ok::<_, Error>(result)
    })?;
    calibration_to_py(py, &result, 4)
}

// ── The lens ─────────────────────────────────────────────────────────────────

/// Find the pixels at which a camera sees points, `cv2.projectPoints`.
///
/// Args:
///     points: (N, 3) float32 or float64.
///     pose: (4, 4) float64, from the frame of the points to that of the camera.
///     camera_matrix: (3, 3) float64 pinhole matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
///     dist_coeffs: float64 in OpenCV's order, 4, 5, 8, 12 or 14 of them. None is no lens.
///     fisheye: `dist_coeffs` are the four of OpenCV's `fisheye` model.
///
/// Returns:
///     (N, 2) float64 pixels, which may lie outside the image. Unlike in OpenCV a point behind
///     the camera is an error.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> calib.project_points(np.array([[0.2, 0.0, 2.0]]), np.eye(4), K)
///     array([[370., 240.]])
#[pyfunction]
#[pyo3(signature = (points, pose, camera_matrix, dist_coeffs=None, fisheye=false))]
fn project_points<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyAny>,
    pose: &Bound<'py, PyAny>,
    camera_matrix: &Bound<'py, PyAny>,
    dist_coeffs: Option<&Bound<'py, PyAny>>,
    fisheye: bool,
) -> PyResult<Matrix<'py>> {
    let points = points_f64::<3>("points", points)?;
    let pose = read_pose("pose", pose)?;
    let camera = camera(camera_matrix, (0, 0))?;
    let lens = lens(dist_coeffs, fisheye)?;
    let row = pose.rotation_matrix().row(2).into_owned();
    let behind = |p: &Point3<f64>| (row * p.coords)[0] + pose.translation.z <= 0.0;
    if let Some(i) = points.iter().position(behind) {
        return Err(value_error(
            "points",
            format!("row {i} is not in front of the camera"),
        ));
    }
    let pixels = run(py, "project_points", || {
        Ok::<_, Error>(with_lens!(&lens, l => {
            cv_calib3d::project_points_with_distortion(&points, &camera, &pose, l)?
        }))
    })?;
    rows(py, pixels.iter().map(|p| [p.x, p.y]))
}

/// Move pixels to where a camera without a lens would see them, `cv2.undistortPoints`
/// with `P` set to the camera matrix.
///
/// Args:
///     points: (N, 2) float32 or float64 pixels.
///     camera_matrix, dist_coeffs, fisheye: see `project_points`.
///
/// Returns:
///     (N, 2) float64 pixels of the same camera matrix. A row is NaN where the lens model has
///     no inverse, which happens far outside the image.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> barrel = np.array([-0.2, 0, 0, 0])
///     >>> calib.undistort_points(np.array([[320.0, 240], [620, 240]]), K, barrel).round(1)
///     array([[320. , 240. ],
///            [648.3, 240. ]])
#[pyfunction]
#[pyo3(signature = (points, camera_matrix, dist_coeffs, fisheye=false))]
fn undistort_points<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyAny>,
    camera_matrix: &Bound<'py, PyAny>,
    dist_coeffs: &Bound<'py, PyAny>,
    fisheye: bool,
) -> PyResult<Matrix<'py>> {
    let points = points_f64::<2>("points", points)?;
    let k = camera(camera_matrix, (0, 0))?;
    let lens = lens(Some(dist_coeffs), fisheye)?;
    let ideal = run(py, "undistort_points", || {
        let undistort = |p: &Point2<f64>| {
            let (x, y) = ((p.x - k.cx) / k.fx, (p.y - k.cy) / k.fy);
            let ideal = with_lens!(&lens, l => l.undistort(x, y));
            ideal.map_or([f64::NAN; 2], |(x, y)| [k.fx * x + k.cx, k.fy * y + k.cy])
        };
        Ok::<_, Error>(points.iter().map(undistort).collect::<Vec<_>>())
    })?;
    rows(py, ideal)
}

/// The two maps of [`undistort_maps`].
fn maps(
    lens: &Lens,
    camera: &CameraIntrinsics,
    size: (u32, u32),
    rectification: &Matrix3<f64>,
    new_camera: &CameraIntrinsics,
) -> cv_core::Result<(Vec<f32>, Vec<f32>)> {
    with_lens!(lens, l => {
        cv_calib3d::init_undistort_rectify_map(size, camera, l, rectification, new_camera)
    })
}

/// Make the maps with which `imgproc.remap` takes a lens out of images,
/// `cv2.initUndistortRectifyMap`.
///
/// Args:
///     camera_matrix, dist_coeffs, fisheye: see `project_points`.
///     size: (width, height) of the result.
///     rectification: (3, 3) float64 rotation from the camera to the one of the result. None
///         keeps the direction.
///     new_camera_matrix: (3, 3) float64 pinhole matrix of the result, such as that of
///         `optimal_camera_matrix`. None keeps `camera_matrix`.
///
/// Returns:
///     (map_x, map_y), each (height, width) float32.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib, imgproc
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> map_x, map_y = calib.undistort_maps(K, np.array([-0.2, 0, 0, 0]), (640, 480))
///     >>> frame = np.zeros((480, 640), np.uint8)  # the maps serve every frame of a video
///     >>> imgproc.remap(frame, map_x, map_y).shape
///     (480, 640)
#[pyfunction]
#[pyo3(signature = (
    camera_matrix, dist_coeffs, size, rectification=None, new_camera_matrix=None, fisheye=false
))]
fn undistort_maps<'py>(
    py: Python<'py>,
    camera_matrix: &Bound<'py, PyAny>,
    dist_coeffs: &Bound<'py, PyAny>,
    size: (u32, u32),
    rectification: Option<&Bound<'py, PyAny>>,
    new_camera_matrix: Option<&Bound<'py, PyAny>>,
    fisheye: bool,
) -> PyResult<Maps<'py>> {
    let size = checked_size("size", size)?;
    let camera = camera(camera_matrix, size)?;
    let lens = lens(Some(dist_coeffs), fisheye)?;
    let turn = match rectification {
        Some(turn) => matrix::<3, 3>("rectification", turn)?,
        None => Matrix3::identity(),
    };
    if turn.try_inverse().is_none() {
        return Err(value_error(
            "rectification",
            "expected an invertible matrix",
        ));
    }
    let new = new_camera(new_camera_matrix, &camera)?;
    let pixels = size.0 as usize * size.1 as usize;
    fits_in_memory("size", pixels, 2 * size_of::<f32>())?;
    let (x, y) = run(py, "undistort_maps", || {
        Ok::<_, Error>(maps(&lens, &camera, size, &turn, &new)?)
    })?;
    let width = size.0 as usize;
    Ok((array2(py, x, width)?, array2(py, y, width)?))
}

/// The camera of an undistorted image, `old` unless there is a matrix.
fn new_camera(
    matrix: Option<&Bound<'_, PyAny>>,
    old: &CameraIntrinsics,
) -> PyResult<CameraIntrinsics> {
    let Some(matrix) = matrix else {
        return Ok(*old);
    };
    let [fx, fy, cx, cy] = pinhole("new_camera_matrix", matrix)?;
    Ok(CameraIntrinsics::new(fx, fy, cx, cy, old.width, old.height))
}

/// Take the distortion of a lens out of an image, `cv2.undistort`.
///
/// Args:
///     image: (H, W) or (H, W, 1) uint8.
///     camera_matrix, dist_coeffs, fisheye: see `project_points`.
///     new_camera_matrix: see `undistort_maps`. The size stays that of the image.
///
/// Returns:
///     Like image. Pixels that the camera did not see are 0.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> image = np.full((480, 640), 200, np.uint8)
///     >>> pincushion = np.array([0.2, 0, 0, 0])
///     >>> calib.undistort_image(image, K, pincushion)[[0, 240], 320]
///     array([  0, 200], dtype=uint8)
#[pyfunction]
#[pyo3(signature = (image, camera_matrix, dist_coeffs, new_camera_matrix=None, fisheye=false))]
fn undistort_image<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    camera_matrix: &Bound<'py, PyAny>,
    dist_coeffs: &Bound<'py, PyAny>,
    new_camera_matrix: Option<&Bound<'py, PyAny>>,
    fisheye: bool,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let image = Gray::read("image", image)?;
    let (width, height) = image.image.dimensions();
    let camera = camera(camera_matrix, (width, height))?;
    let lens = lens(Some(dist_coeffs), fisheye)?;
    let new = new_camera(new_camera_matrix, &camera)?;
    image.filter(py, "undistort_image", |src| {
        let (x, y) = maps(&lens, &camera, (width, height), &Matrix3::identity(), &new)?;
        Ok(cv_imgproc::remap_ex_ctx(
            src,
            &x,
            &y,
            width,
            height,
            Interpolation::Linear,
            BorderMode::Constant(0),
            &runner()?,
        ))
    })
}

/// Choose the camera matrix of an undistorted image, `cv2.getOptimalNewCameraMatrix`.
///
/// Args:
///     camera_matrix, dist_coeffs: see `project_points`. For a fisheye lens use
///         `optimal_fisheye_camera_matrix`.
///     size: (width, height) of the image.
///     alpha: from 0, where the result has valid pixels only, to 1, where it shows all pixels
///         of the image and has an empty border.
///     new_size: (width, height) of the result, None for `size`.
///     center_principal_point: put the principal point into the centre of the result.
///
/// Returns:
///     (camera_matrix, valid): (3, 3) float64, and the (x, y, width, height) in the result in
///     which all pixels are valid.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> barrel = np.array([-0.2, 0.05, 0, 0])
///     >>> everything, valid = calib.optimal_camera_matrix(K, barrel, (640, 480), alpha=1.0)
///     >>> bool(everything[0, 0] < 500), valid[2] < 640
///     (True, True)
#[pyfunction]
#[pyo3(signature = (
    camera_matrix, dist_coeffs, size, alpha=0.0, new_size=None, center_principal_point=false
))]
fn optimal_camera_matrix<'py>(
    py: Python<'py>,
    camera_matrix: &Bound<'py, PyAny>,
    dist_coeffs: &Bound<'py, PyAny>,
    size: (u32, u32),
    alpha: f64,
    new_size: Option<(u32, u32)>,
    center_principal_point: bool,
) -> PyResult<(Matrix<'py>, (i64, i64, i64, i64))> {
    let size = checked_size("size", size)?;
    let new_size = new_size.map(|s| checked_size("new_size", s)).transpose()?;
    let camera = camera(camera_matrix, size)?;
    let lens = lens(Some(dist_coeffs), false)?;
    require("alpha", alpha, (0.0..=1.0).contains(&alpha), "0 to 1")?;
    let (new, valid) = run(py, "optimal_camera_matrix", || {
        Ok::<_, Error>(
            with_lens!(&lens, l => cv_calib3d::get_optimal_new_camera_matrix(
            &camera, l, size, alpha, new_size, center_principal_point,
        )?),
        )
    })?;
    let valid = [valid.x, valid.y, valid.w, valid.h].map(|v| v.round() as i64);
    Ok((matrix_to_py(py, &new.matrix())?, valid.into()))
}

/// Choose the camera matrix of an undistorted fisheye image,
/// `cv2.fisheye.estimateNewCameraMatrixForUndistortRectify`.
///
/// Args:
///     camera_matrix: (3, 3) float64 pinhole matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
///     dist_coeffs: (4,) float64, the coefficients of OpenCV's `fisheye` model.
///     size: (width, height) of the image.
///     balance: from 0, where the result has valid pixels only, to 1, where it shows the image
///         up to the middle of its sides.
///     new_size: (width, height) of the result, None for `size`.
///     fov_scale: more than 1 widens the field of view.
///
/// Returns:
///     (3, 3) float64.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[300.0, 0, 320], [0, 300, 240], [0, 0, 1]])
///     >>> lens = np.array([0.02, 0, 0, 0])
///     >>> narrow, wide = (
///     ...     calib.optimal_fisheye_camera_matrix(K, lens, (640, 480), balance)
///     ...     for balance in (0.0, 1.0))
///     >>> bool(wide[0, 0] < narrow[0, 0])
///     True
#[pyfunction]
#[pyo3(signature = (
    camera_matrix, dist_coeffs, size, balance=0.0, new_size=None, fov_scale=1.0
))]
fn optimal_fisheye_camera_matrix<'py>(
    py: Python<'py>,
    camera_matrix: &Bound<'py, PyAny>,
    dist_coeffs: &Bound<'py, PyAny>,
    size: (u32, u32),
    balance: f64,
    new_size: Option<(u32, u32)>,
    fov_scale: f64,
) -> PyResult<Matrix<'py>> {
    let size = checked_size("size", size)?;
    let new_size = new_size.map(|s| checked_size("new_size", s)).transpose()?;
    let camera = camera(camera_matrix, size)?;
    let lens = fisheye_lens("dist_coeffs", dist_coeffs)?;
    require("balance", balance, (0.0..=1.0).contains(&balance), "0 to 1")?;
    positive("fov_scale", fov_scale)?;
    let new = run(py, "optimal_fisheye_camera_matrix", || {
        let straight = Matrix3::identity();
        Ok::<_, Error>(cv_calib3d::fisheye_new_camera_matrix(
            &camera, &lens, size, &straight, balance, new_size, fov_scale,
        )?)
    })?;
    matrix_to_py(py, &new.matrix())
}

// ── Poses ────────────────────────────────────────────────────────────────────

/// Points of a scene and where an image shows them.
type Scene = (Vec<Point3<f64>>, Vec<Point2<f64>>);

/// Reads as many points of a scene as of the image, at least four.
fn read_scene(
    object_points: &Bound<'_, PyAny>,
    image_points: &Bound<'_, PyAny>,
) -> PyResult<Scene> {
    let object = points_f64::<3>("object_points", object_points)?;
    let count = object.len();
    require("object_points", count, count >= 4, "at least 4 points")?;
    let image = points_f64::<2>("image_points", image_points)?;
    same_length("image_points", image.len(), count)?;
    Ok((object, image))
}

/// Find the pose of a camera from points it sees, `cv2.solvePnP`.
///
/// Args:
///     object_points: (N, 3) float32 or float64, at least 4 points.
///     image_points: (N, 2) float32 or float64, the pixel of each. All must be right; see
///         `solve_pnp_ransac` otherwise.
///     camera_matrix, dist_coeffs, fisheye: see `project_points`.
///
/// Returns:
///     (4, 4) float64, from the frame of the points to that of the camera: the matrix of the
///     `rvec` and `tvec` of OpenCV. It minimises the distances in the image. Points on a line
///     are refused, as every turn about the line gives the same image.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> board = calib.chessboard_points((4, 3))
///     >>> pose = np.eye(4)
///     >>> pose[:3, 3] = [-1, 0, 8]
///     >>> found = calib.solve_pnp(board, calib.project_points(board, pose, K), K)
///     >>> bool(np.allclose(found, pose, atol=1e-6))
///     True
#[pyfunction]
#[pyo3(signature = (object_points, image_points, camera_matrix, dist_coeffs=None, fisheye=false))]
fn solve_pnp<'py>(
    py: Python<'py>,
    object_points: &Bound<'py, PyAny>,
    image_points: &Bound<'py, PyAny>,
    camera_matrix: &Bound<'py, PyAny>,
    dist_coeffs: Option<&Bound<'py, PyAny>>,
    fisheye: bool,
) -> PyResult<Matrix<'py>> {
    let (object, image) = read_scene(object_points, image_points)?;
    let camera = camera(camera_matrix, (0, 0))?;
    let lens = lens(dist_coeffs, fisheye)?;
    let pose = run(py, "solve_pnp", || {
        Ok::<_, Error>(with_lens!(&lens, l => {
            cv_calib3d::solve_pnp_lens(&object, &image, &camera, l)?
        }))
    })?;
    matrix_to_py(py, &pose.matrix())
}

const SCORINGS: &[(&str, ScoreMethod)] = &[
    ("msac", ScoreMethod::Msac),
    ("magsac", ScoreMethod::Magsac),
    ("ransac", ScoreMethod::Ransac),
    ("lmeds", ScoreMethod::Lmeds),
];

fn robust(
    threshold: f64,
    confidence: f64,
    max_iterations: usize,
    scoring: &str,
) -> PyResult<UsacOptions> {
    let between = confidence > 0.0 && confidence < 1.0;
    Ok(UsacOptions {
        threshold: positive("threshold", threshold)?,
        confidence: require("confidence", confidence, between, "between 0 and 1")?,
        max_iterations: require(
            "max_iterations",
            max_iterations,
            max_iterations > 0,
            "at least 1",
        )?,
        scoring: choice("scoring", scoring, SCORINGS)?,
        ..UsacOptions::default()
    })
}

fn fit_to_py<'py, const R: usize>(
    py: Python<'py>,
    fit: UsacResult<nalgebra::SMatrix<f64, R, R>>,
) -> PyResult<(Matrix<'py>, Mask<'py>)> {
    Ok((matrix_to_py(py, &fit.model)?, array1(py, fit.mask)))
}

/// Find the pose of a camera from points of which some are wrong, `cv2.solvePnPRansac`.
///
/// Args:
///     object_points, image_points, camera_matrix, dist_coeffs, fisheye: see `solve_pnp`.
///     threshold: largest distance in pixels between where a right point is seen and where the
///         pose puts it.
///     confidence: probability of having tried a sample of right points only.
///     max_iterations: bound on the number of samples.
///     scoring: see `find_homography`.
///
/// Returns:
///     (pose, inliers): see `solve_pnp`; and which points agree with it, (N,) bool. The same
///     input gives the same result. It is an error if no pose agrees with four points.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> board, pose = calib.chessboard_points((4, 3)), np.eye(4)
///     >>> pose[:3, 3] = [-1, 0, 8]
///     >>> pixels = calib.project_points(board, pose, K)
///     >>> pixels[5] += 30
///     >>> found, inliers = calib.solve_pnp_ransac(board, pixels, K)
///     >>> bool(np.allclose(found, pose, atol=1e-6)), np.flatnonzero(~inliers)
///     (True, array([5]))
#[pyfunction]
#[pyo3(signature = (
    object_points, image_points, camera_matrix, dist_coeffs=None, fisheye=false, threshold=3.0,
    confidence=0.999, max_iterations=5000, scoring="msac"
))]
#[allow(clippy::too_many_arguments)]
fn solve_pnp_ransac<'py>(
    py: Python<'py>,
    object_points: &Bound<'py, PyAny>,
    image_points: &Bound<'py, PyAny>,
    camera_matrix: &Bound<'py, PyAny>,
    dist_coeffs: Option<&Bound<'py, PyAny>>,
    fisheye: bool,
    threshold: f64,
    confidence: f64,
    max_iterations: usize,
    scoring: &str,
) -> PyResult<(Matrix<'py>, Mask<'py>)> {
    let (object, image) = read_scene(object_points, image_points)?;
    let camera = camera(camera_matrix, (0, 0))?;
    let lens = lens(dist_coeffs, fisheye)?;
    let options = robust(threshold, confidence, max_iterations, scoring)?;
    let fit = run(py, "solve_pnp_ransac", || {
        Ok::<_, Error>(with_lens!(&lens, l => {
            cv_calib3d::solve_pnp_usac(&object, &image, &camera, l, &options)?
        }))
    })?;
    Ok((matrix_to_py(py, &fit.model.matrix())?, array1(py, fit.mask)))
}

// ── Two views ────────────────────────────────────────────────────────────────

type Pairs<const D: usize = 2> = (Vec<Point<f64, D>>, Vec<Point<f64, D>>);

/// Matching points of two images.
fn read_pairs(
    first: (&str, &Bound<'_, PyAny>),
    second: (&str, &Bound<'_, PyAny>),
    least: usize,
) -> PyResult<Pairs> {
    read_matches::<2>(first, second, least)
}

/// As many points of the first list as of the second, and at least `least`.
fn read_matches<const D: usize>(
    (name1, points1): (&str, &Bound<'_, PyAny>),
    (name2, points2): (&str, &Bound<'_, PyAny>),
    least: usize,
) -> PyResult<Pairs<D>> {
    let first = points_f64::<D>(name1, points1)?;
    let count = first.len();
    let expected = format!("at least {least} points");
    require(name1, count, count >= least, &expected)?;
    let second = points_f64::<D>(name2, points2)?;
    same_length(name2, second.len(), count)?;
    Ok((first, second))
}

/// Find the perspective transform between two views of a plane, `cv2.findHomography` with a
/// `USAC_*` method.
///
/// Args:
///     source, target: (N, 2) float32 or float64 matching points, at least 4.
///     threshold: largest distance in the target between a right point and its match.
///     confidence: probability of having tried a sample of right points only.
///     max_iterations: bound on the number of samples.
///     scoring: what makes a model better: "msac", squared errors up to the threshold;
///         "magsac", the same over all smaller thresholds, for a threshold that may be too
///         large; "ransac", the number of inliers; or "lmeds", the median error, which needs
///         no threshold but more than half of the points to be right.
///
/// Returns:
///     (homography, inliers): (3, 3) float64 with 1 as the last entry, for
///     `imgproc.warp_perspective`; and which points agree with it, (N,) bool. The same input
///     gives the same result.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> source = np.array([[0.0, 0], [9, 0], [9, 9], [0, 9], [4, 5], [2, 7]])
///     >>> target = source * 2 + 1
///     >>> target[4] = 100
///     >>> homography, inliers = calib.find_homography(source, target)
///     >>> homography.round(6) + 0.0
///     array([[2., 0., 1.],
///            [0., 2., 1.],
///            [0., 0., 1.]])
///     >>> inliers
///     array([ True,  True,  True,  True, False,  True])
#[pyfunction]
#[pyo3(signature = (
    source, target, threshold=3.0, confidence=0.999, max_iterations=5000, scoring="msac"
))]
fn find_homography<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    target: &Bound<'py, PyAny>,
    threshold: f64,
    confidence: f64,
    max_iterations: usize,
    scoring: &str,
) -> PyResult<(Matrix<'py>, Mask<'py>)> {
    let (source, target) = read_pairs(("source", source), ("target", target), 4)?;
    let options = robust(threshold, confidence, max_iterations, scoring)?;
    let fit = run(py, "find_homography", || {
        Ok::<_, Error>(cv_calib3d::find_homography_usac(
            &source, &target, &options,
        )?)
    })?;
    fit_to_py(py, fit)
}

/// Find the fundamental matrix of two images, `cv2.findFundamentalMat` with a `USAC_*` method.
///
/// Args:
///     points1, points2: (N, 2) float32 or float64 matching pixels, at least 7 that do not lie
///         in one plane. Take the lens out first, see `undistort_points`.
///     threshold: largest distance in pixels of a right match from the epipolar line.
///     confidence, max_iterations, scoring: see `find_homography`.
///
/// Returns:
///     (fundamental, inliers): (3, 3) float64 of norm 1 with x2 @ F @ x1 = 0 for the
///     homogeneous pixels of a match; and which matches agree with it, (N,) bool. The same
///     input gives the same result.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> scene = np.random.default_rng(0).uniform([-1, -1, 3], [1, 1, 6], (40, 3))
///     >>> moved = np.eye(4)
///     >>> moved[0, 3] = -0.5
///     >>> points1 = calib.project_points(scene, np.eye(4), K)
///     >>> points2 = calib.project_points(scene, moved, K)
///     >>> fundamental, inliers = calib.find_fundamental_matrix(points1, points2)
///     >>> np.abs(fundamental).round(3)  # a sideways motion keeps every point on its row
///     array([[0.   , 0.   , 0.   ],
///            [0.   , 0.   , 0.707],
///            [0.   , 0.707, 0.   ]])
#[pyfunction]
#[pyo3(signature = (
    points1, points2, threshold=1.0, confidence=0.999, max_iterations=5000, scoring="msac"
))]
fn find_fundamental_matrix<'py>(
    py: Python<'py>,
    points1: &Bound<'py, PyAny>,
    points2: &Bound<'py, PyAny>,
    threshold: f64,
    confidence: f64,
    max_iterations: usize,
    scoring: &str,
) -> PyResult<(Matrix<'py>, Mask<'py>)> {
    let (first, second) = read_pairs(("points1", points1), ("points2", points2), 7)?;
    let options = robust(threshold, confidence, max_iterations, scoring)?;
    let fit = run(py, "find_fundamental_matrix", || {
        Ok::<_, Error>(cv_calib3d::find_fundamental_mat_usac(
            &first, &second, &options,
        )?)
    })?;
    fit_to_py(py, fit)
}

/// Find the essential matrix of two images of one camera, `cv2.findEssentialMat` with a
/// `USAC_*` method.
///
/// Args:
///     points1, points2: (N, 2) float32 or float64 matching pixels, at least 5. Take the lens
///         out first, see `undistort_points`.
///     camera_matrix: (3, 3) float64 pinhole matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
///     threshold, confidence, max_iterations, scoring: see `find_fundamental_matrix`.
///
/// Returns:
///     (essential, inliers): (3, 3) float64 for `recover_pose`; and which matches agree with
///     it, (N,) bool. The same input gives the same result.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> scene = np.random.default_rng(0).uniform([-1, -1, 3], [1, 1, 6], (40, 3))
///     >>> moved = np.eye(4)
///     >>> moved[0, 3] = -0.5
///     >>> points1 = calib.project_points(scene, np.eye(4), K)
///     >>> points2 = calib.project_points(scene, moved, K)
///     >>> essential, inliers = calib.find_essential_matrix(points1, points2, K)
///     >>> pose = calib.recover_pose(essential, points1, points2, K)
///     >>> pose[:3, 3].round(3) + 0.0  # the direction, without the length
///     array([-1.,  0.,  0.])
#[pyfunction]
#[pyo3(signature = (
    points1, points2, camera_matrix, threshold=1.0, confidence=0.999, max_iterations=5000,
    scoring="msac"
))]
#[allow(clippy::too_many_arguments)]
fn find_essential_matrix<'py>(
    py: Python<'py>,
    points1: &Bound<'py, PyAny>,
    points2: &Bound<'py, PyAny>,
    camera_matrix: &Bound<'py, PyAny>,
    threshold: f64,
    confidence: f64,
    max_iterations: usize,
    scoring: &str,
) -> PyResult<(Matrix<'py>, Mask<'py>)> {
    let (first, second) = read_pairs(("points1", points1), ("points2", points2), 5)?;
    let camera = camera(camera_matrix, (0, 0))?;
    let options = robust(threshold, confidence, max_iterations, scoring)?;
    let fit = run(py, "find_essential_matrix", || {
        let fit = cv_calib3d::find_essential_mat_usac(&first, &second, &camera, &options)?;
        Ok::<_, Error>(fit)
    })?;
    fit_to_py(py, fit)
}

/// Find the motion between two images from their essential matrix, `cv2.recoverPose`.
///
/// Args:
///     essential: (3, 3) float64 from `find_essential_matrix`. Its scale does not matter.
///     points1, points2: (N, 2) float32 or float64 matching pixels, at least 5: the inliers.
///         They decide which of the four possible motions puts the scene before both cameras.
///     camera_matrix: (3, 3) float64 pinhole matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
///
/// Returns:
///     (4, 4) float64, from the frame of the first camera to that of the second. The
///     translation has length 1, as images do not tell the scale.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> scene = np.random.default_rng(0).uniform([-1, -1, 3], [1, 1, 6], (40, 3))
///     >>> moved = np.eye(4)
///     >>> moved[0, 3] = -1
///     >>> points1 = calib.project_points(scene, np.eye(4), K)
///     >>> points2 = calib.project_points(scene, moved, K)
///     >>> essential = np.array([[0.0, 0, 0], [0, 0, 1], [0, -1, 0]])
///     >>> bool(np.allclose(calib.recover_pose(essential, points1, points2, K), moved))
///     True
#[pyfunction]
fn recover_pose<'py>(
    py: Python<'py>,
    essential: &Bound<'py, PyAny>,
    points1: &Bound<'py, PyAny>,
    points2: &Bound<'py, PyAny>,
    camera_matrix: &Bound<'py, PyAny>,
) -> PyResult<Matrix<'py>> {
    let essential = matrix::<3, 3>("essential", essential)?;
    let (first, second) = read_pairs(("points1", points1), ("points2", points2), 5)?;
    let camera = camera(camera_matrix, (0, 0))?;
    let pose = run(py, "recover_pose", || {
        let pose = cv_calib3d::recover_pose_from_essential(&essential, &first, &second, &camera)?;
        Ok::<_, Error>(pose)
    })?;
    matrix_to_py(py, &pose.matrix())
}

/// Find the points that two cameras see, `cv2.triangulatePoints`.
///
/// Args:
///     projection1, projection2: (3, 4) float64, camera_matrix @ pose[:3] of each camera.
///     points1, points2: (N, 2) float32 or float64 matching pixels without distortion.
///
/// Returns:
///     (N, 3) float32, not homogeneous as in OpenCV. A row is NaN for a point at infinity.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> first, second = np.eye(4), np.eye(4)
///     >>> second[0, 3] = -0.5
///     >>> pixels = [calib.project_points(np.array([[0.2, 0.1, 4.0]]), p, K)
///     ...           for p in (first, second)]
///     >>> calib.triangulate_points(K @ first[:3], K @ second[:3], *pixels).round(4)
///     array([[0.2, 0.1, 4. ]], dtype=float32)
#[pyfunction]
fn triangulate_points<'py>(
    py: Python<'py>,
    projection1: &Bound<'py, PyAny>,
    projection2: &Bound<'py, PyAny>,
    points1: &Bound<'py, PyAny>,
    points2: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let projection1 = matrix::<3, 4>("projection1", projection1)?;
    let projection2 = matrix::<3, 4>("projection2", projection2)?;
    let (first, second) = read_pairs(("points1", points1), ("points2", points2), 0)?;
    let points = run(py, "triangulate_points", || {
        let points = cv_calib3d::triangulate_points(&projection1, &projection2, &first, &second)?;
        Ok::<_, Error>(points)
    })?;
    rows(py, points.iter().map(|p| [p.x, p.y, p.z].map(|v| v as f32)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(
        m,
        chessboard_points,
        find_chessboard_corners,
        corner_subpix,
        calibrate_camera,
        calibrate_fisheye_camera,
        project_points,
        undistort_points,
        undistort_maps,
        undistort_image,
        optimal_camera_matrix,
        optimal_fisheye_camera_matrix,
        solve_pnp,
        solve_pnp_ransac,
        find_homography,
        find_fundamental_matrix,
        find_essential_matrix,
        recover_pose,
        triangulate_points,
        pose::refine_pose,
        pose::solve_p3p,
        pose::rotation_matrix,
        pose::rotation_vector,
        hand_eye::calibrate_hand_eye,
        hand_eye::calibrate_robot_world_hand_eye,
        transforms::estimate_affine_2d,
        transforms::estimate_similarity_2d,
        transforms::estimate_affine_3d,
        transforms::estimate_similarity_3d,
        transforms::fit_similarity_3d,
        epipolar::decompose_homography,
        epipolar::two_view_geometry,
        epipolar::epipolar_lines,
        epipolar::sampson_distances,
        epipolar::correct_matches,
        epipolar::triangulate_tracks,
        epipolar::decompose_projection,
    );
    rig::register(m)
}
