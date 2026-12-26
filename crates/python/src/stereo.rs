//! `cv_native.stereo`: depth from two cameras (cv-calib3d).

use cv_calib3d::{
    DisparityMap, ExtendedCalibrationOptions, SgmMatcher, StereoCalibrationResult,
    StereoMatcherCtx, StereoRectifyOptions,
};
use cv_core::{ExtendedDistortion, FisheyeDistortion, LensModel, Rect};
use cv_slam::Lens;
use numpy::{PyArray1, PyArray2, PyArray3};
use pyo3::prelude::*;

use crate::calib::{
    coefficient_count, read_boards, read_camera, read_coefficients, read_images, same_points,
};
use crate::errors::Error;
use crate::functions;
use crate::helpers::{
    Gray, array_nd, array1, array2, image_size, lens as read_lens, matrix, matrix_to_py,
    pose as read_pose, read, require, run, size as checked_size, value_error,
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
    let choose = rational || thin_prism || tilted || !fix_coefficients.is_empty();
    if choose && (fisheye || !refine_cameras) {
        return Err(value_error(
            "refine_cameras",
            "a choice of coefficients needs refine_cameras=True and fisheye=False",
        ));
    }
    let kept = read_coefficients(&fix_coefficients)?;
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
    if let (Lens::Perspective(l), Lens::Perspective(r), true) = (&left_lens, &right_lens, choose) {
        let fitted = |i: usize| match i {
            0..5 => false,
            5..8 => rational,
            8..12 => thin_prism,
            _ => tilted,
        };
        let options = [(left_k, l), (right_k, r)].map(|(k, lens)| {
            let c = lens.coefficients();
            ExtendedCalibrationOptions {
                rational: true,
                thin_prism: true,
                tilted: true,
                initial: Some((k, *lens)),
                fix_coefficients: std::array::from_fn(|i| kept[i] || (c[i] == 0.0 && !fitted(i))),
                ..Default::default()
            }
        });
        let result = run(py, "calibrate_stereo", || {
            let sizes = [(0, 0); 2]; // Only an estimate of the cameras would need them.
            let options = [&options[0], &options[1]];
            Ok::<_, Error>(cv_calib3d::stereo_calibrate_extended(
                &boards, &left, &right, sizes, options,
            )?)
        })?;
        let least = coefficient_count(rational, thin_prism, tilted);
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
        calibrate_stereo,
        rectify_stereo,
        disparity_sgm,
        disparity_to_points,
        filter_speckles,
    );
    Ok(())
}
