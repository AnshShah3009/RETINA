//! The part of `cv_native.calib` for rigs of cameras, poses with a prior, and the kind of
//! an image pair (cv-calib3d).

use cv_calib3d::image_pair::ImagePairConfig;
use cv_calib3d::{ImagePairClass, PosePrior, PoseRefineOptions, RefinedPose, RigCamera};
use cv_core::{CameraIntrinsics, ExtendedDistortion, FisheyeDistortion, Pose};
use cv_slam::Lens;
use nalgebra::{Point2, Point3};
use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;

use crate::calib::{lens as read_lens_or_none, read_camera, read_pairs, robust};
use crate::errors::Error;
use crate::functions;
use crate::helpers::{
    array1, fisheye_lens, indices, lens as read_lens, matrix, matrix_to_py, points_f64,
    pose as read_pose, positive, read, run, same_length, value_error,
};

type Matrix<'py> = Bound<'py, PyArray2<f64>>;
type Mask<'py> = Bound<'py, PyArray1<bool>>;

/// The cameras of a rig, all with the same kind of lens.
enum Rig {
    Perspective(Vec<RigCamera<ExtendedDistortion>>),
    Fisheye(Vec<RigCamera<FisheyeDistortion>>),
}

/// Run the body with `$cameras` as the list of cameras inside a [`Rig`].
macro_rules! with_rig {
    ($rig:expr, $cameras:ident => $body:expr) => {
        match $rig {
            Rig::Perspective($cameras) => $body,
            Rig::Fisheye($cameras) => $body,
        }
    };
}

/// One item per camera, from a list or an array of them.
fn each<'py, T>(
    obj: &Bound<'py, PyAny>,
    read: impl Fn(&Bound<'py, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    obj.try_iter()?.map(|item| read(&item?)).collect()
}

fn read_rig(
    camera_matrices: &Bound<'_, PyAny>,
    cams_from_rig: &Bound<'_, PyAny>,
    dist_coeffs: Option<&Bound<'_, PyAny>>,
    fisheye: bool,
) -> PyResult<Rig> {
    let intrinsics = each(camera_matrices, |k| {
        read_camera("camera_matrices", k, (0, 0))
    })?;
    let count = intrinsics.len();
    if count == 0 {
        return Err(value_error("camera_matrices", "expected at least 1 camera"));
    }
    let poses = each(cams_from_rig, |pose| read_pose("cams_from_rig", pose))?;
    same_length("cams_from_rig", poses.len(), count)?;
    if fisheye {
        let lenses = match dist_coeffs {
            Some(all) => each(all, |c| fisheye_lens("dist_coeffs", c))?,
            None => vec![FisheyeDistortion::new(0.0, 0.0, 0.0, 0.0); count],
        };
        same_length("dist_coeffs", lenses.len(), count)?;
        return Ok(Rig::Fisheye(build(&intrinsics, &poses, lenses)));
    }
    let lenses = match dist_coeffs {
        Some(all) => each(all, |c| match read_lens("dist_coeffs", c, false)? {
            Lens::Perspective(lens) => Ok(lens),
            Lens::Fisheye(_) => Err(value_error("dist_coeffs", "expected no fisheye lens")),
        })?,
        None => vec![ExtendedDistortion::none(); count],
    };
    same_length("dist_coeffs", lenses.len(), count)?;
    Ok(Rig::Perspective(build(&intrinsics, &poses, lenses)))
}

fn build<L>(intrinsics: &[CameraIntrinsics], poses: &[Pose], lenses: Vec<L>) -> Vec<RigCamera<L>> {
    let cameras = intrinsics.iter().zip(poses).zip(lenses);
    cameras
        .map(|((&intrinsics, &cam_from_rig), lens)| RigCamera {
            intrinsics,
            lens,
            cam_from_rig,
        })
        .collect()
}

/// Points, their pixels, and the camera of each pixel.
type RigScene = (Vec<Point3<f64>>, Vec<Point2<f64>>, Vec<usize>);

fn read_rig_scene(
    object_points: &Bound<'_, PyAny>,
    image_points: &Bound<'_, PyAny>,
    camera_indices: &Bound<'_, PyAny>,
) -> PyResult<RigScene> {
    let object = points_f64::<3>("object_points", object_points)?;
    let image = points_f64::<2>("image_points", image_points)?;
    same_length("image_points", image.len(), object.len())?;
    let cameras = indices("camera_indices", camera_indices, "(N,)")?;
    same_length("camera_indices", cameras.len(), object.len())?;
    Ok((object, image, cameras))
}

/// Find the pose of a rig of cameras from points they see, of which some are wrong.
///
/// The cameras are fixed to each other. No camera has to see enough points for a pose of its
/// own: four in all of them together are the least, more are needed to find the wrong ones.
/// With one camera this is `solve_pnp_ransac`.
///
/// Args:
///     object_points: (N, 3) float32 or float64, at least 4 points.
///     image_points: (N, 2) float32 or float64, the pixel of each.
///     camera_indices: (N,) int64, the camera that each pixel comes from.
///     camera_matrices: a (3, 3) float64 matrix per camera, as a list or as (C, 3, 3).
///     cams_from_rig: a (4, 4) float64 pose per camera, from the frame of the rig to that of
///         the camera.
///     dist_coeffs: the lens of every camera, a list of what `project_points` takes. None for
///         no distortion.
///     fisheye: the lenses follow the model of `cv2.fisheye`.
///     threshold: largest distance in pixels between where a right point is seen and where the
///         pose puts it.
///     confidence: probability of having tried a sample of right points only.
///     max_iterations: bound on the number of samples.
///     scoring: see `find_homography`.
///
/// Returns:
///     (pose, inliers): (4, 4) float64, from the frame of the points to that of the rig; and
///     which points agree with it, (N,) bool. The same input gives the same result.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> left, right = np.eye(4), np.eye(4)
///     >>> right[0, 3] = -0.2  # 20 cm beside the left one, which is the rig's origin
///     >>> board, pose = calib.chessboard_points((4, 3)), np.eye(4)
///     >>> pose[:3, 3] = [-1, 0, 8]
///     >>> camera = np.arange(12) % 2
///     >>> pixels = np.where(camera[:, None] == 0, calib.project_points(board, left @ pose, K),
///     ...                   calib.project_points(board, right @ pose, K))
///     >>> pixels[5] += 30
///     >>> found, inliers = calib.solve_rig_pnp_ransac(board, pixels, camera, [K, K], [left, right])
///     >>> bool(np.allclose(found, pose, atol=1e-6)), np.flatnonzero(~inliers)
///     (True, array([5]))
#[pyfunction]
#[pyo3(signature = (
    object_points, image_points, camera_indices, camera_matrices, cams_from_rig,
    dist_coeffs=None, fisheye=false, threshold=3.0, confidence=0.999, max_iterations=5000,
    scoring="msac"
))]
#[allow(clippy::too_many_arguments)]
fn solve_rig_pnp_ransac<'py>(
    py: Python<'py>,
    object_points: &Bound<'py, PyAny>,
    image_points: &Bound<'py, PyAny>,
    camera_indices: &Bound<'py, PyAny>,
    camera_matrices: &Bound<'py, PyAny>,
    cams_from_rig: &Bound<'py, PyAny>,
    dist_coeffs: Option<&Bound<'py, PyAny>>,
    fisheye: bool,
    threshold: f64,
    confidence: f64,
    max_iterations: usize,
    scoring: &str,
) -> PyResult<(Matrix<'py>, Mask<'py>)> {
    let (object, image, of) = read_rig_scene(object_points, image_points, camera_indices)?;
    let rig = read_rig(camera_matrices, cams_from_rig, dist_coeffs, fisheye)?;
    let options = robust(threshold, confidence, max_iterations, scoring)?;
    let fit = run(py, "solve_rig_pnp_ransac", || {
        Ok::<_, Error>(with_rig!(&rig, cameras => {
            cv_calib3d::solve_rig_pnp_usac(&object, &image, &of, cameras, &options)?
        }))
    })?;
    Ok((matrix_to_py(py, &fit.model.matrix())?, array1(py, fit.mask)))
}

/// Find the pose of a rig of cameras in a map whose unit of length is unknown, and that unit.
///
/// Args:
///     object_points: (N, 3) float32 or float64, at least 5 points of the map.
///     image_points, camera_indices, camera_matrices, cams_from_rig, dist_coeffs, fisheye,
///         threshold, confidence, max_iterations, scoring: see `solve_rig_pnp_ransac`. The
///         pixels must come from cameras in different places.
///
/// Returns:
///     (pose, scale, inliers): the pose, (4, 4) float64, puts a point X of the map at
///     `pose @ [*(scale * X), 1]` in the frame of the rig; `scale` is the length of the map's
///     unit in that of `cams_from_rig`; and which points agree with both, (N,) bool.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> left, right = np.eye(4), np.eye(4)
///     >>> right[0, 3] = -0.2
///     >>> board, pose = calib.chessboard_points((4, 3), 0.5), np.eye(4)
///     >>> pose[:3, 3] = [-1, 0, 3]
///     >>> camera = np.arange(12) % 2
///     >>> pixels = np.where(camera[:, None] == 0, calib.project_points(board, left @ pose, K),
///     ...                   calib.project_points(board, right @ pose, K))
///     >>> found, scale, inliers = calib.solve_rig_pnp_scale_ransac(
///     ...     board * 10, pixels, camera, [K, K], [left, right])
///     >>> bool(np.allclose(found, pose, atol=1e-6)), round(scale, 6)
///     (True, 0.1)
#[pyfunction]
#[pyo3(signature = (
    object_points, image_points, camera_indices, camera_matrices, cams_from_rig,
    dist_coeffs=None, fisheye=false, threshold=3.0, confidence=0.999, max_iterations=5000,
    scoring="msac"
))]
#[allow(clippy::too_many_arguments)]
fn solve_rig_pnp_scale_ransac<'py>(
    py: Python<'py>,
    object_points: &Bound<'py, PyAny>,
    image_points: &Bound<'py, PyAny>,
    camera_indices: &Bound<'py, PyAny>,
    camera_matrices: &Bound<'py, PyAny>,
    cams_from_rig: &Bound<'py, PyAny>,
    dist_coeffs: Option<&Bound<'py, PyAny>>,
    fisheye: bool,
    threshold: f64,
    confidence: f64,
    max_iterations: usize,
    scoring: &str,
) -> PyResult<(Matrix<'py>, f64, Mask<'py>)> {
    let (object, image, of) = read_rig_scene(object_points, image_points, camera_indices)?;
    let rig = read_rig(camera_matrices, cams_from_rig, dist_coeffs, fisheye)?;
    let options = robust(threshold, confidence, max_iterations, scoring)?;
    let fit = run(py, "solve_rig_pnp_scale_ransac", || {
        Ok::<_, Error>(with_rig!(&rig, cameras => {
            cv_calib3d::solve_rig_pnp_scale_usac(&object, &image, &of, cameras, &options)?
        }))
    })?;
    let pose = fit.model.isometry.to_homogeneous();
    Ok((
        matrix_to_py(py, &pose)?,
        fit.model.scaling(),
        array1(py, fit.mask),
    ))
}

/// Find how a rig of cameras moved between two moments, from matches of which some are wrong.
///
/// Unlike one camera, a rig tells the length of its motion too. That length is unknown,
/// and the one returned arbitrary, if the rig moves without a turn and no camera sees again
/// what another one saw.
///
/// Args:
///     points1, points2: (N, 2) float32 or float64, matching pixels before and after the
///         motion, at least 7, with the distortion of the lens. Some camera needs 5 matches
///         with the same camera.
///     camera_indices1, camera_indices2: (N,) int64, the camera that each pixel comes from.
///     camera_matrices, cams_from_rig, dist_coeffs, fisheye: see `solve_rig_pnp_ransac`.
///     threshold: largest Sampson distance of a right match in pixels.
///     confidence, max_iterations, scoring: see `solve_rig_pnp_ransac`.
///
/// Returns:
///     (pose, inliers): (4, 4) float64, from the frame of the rig before to that after the
///     motion; and which matches agree with it, (N,) bool.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> left, right, motion = np.eye(4), np.eye(4), np.eye(4)
///     >>> right[0, 3] = -0.5
///     >>> motion[:3, 3] = [0.1, 0.0, -0.4]
///     >>> points = np.random.default_rng(0).uniform([-1, -1, 3], [1, 1, 6], (30, 3))
///     >>> first = calib.project_points(points, left, K)
///     >>> second = calib.project_points(points, right @ motion, K)
///     >>> second[20:] = calib.project_points(points[20:], left @ motion, K)
///     >>> found, inliers = calib.estimate_rig_motion(
///     ...     first, second, np.zeros(30, int), np.repeat([1, 0], [20, 10]), [K, K], [left, right])
///     >>> bool(np.allclose(found, motion, atol=1e-6))
///     True
#[pyfunction]
#[pyo3(signature = (
    points1, points2, camera_indices1, camera_indices2, camera_matrices, cams_from_rig,
    dist_coeffs=None, fisheye=false, threshold=1.0, confidence=0.999, max_iterations=5000,
    scoring="msac"
))]
#[allow(clippy::too_many_arguments)]
fn estimate_rig_motion<'py>(
    py: Python<'py>,
    points1: &Bound<'py, PyAny>,
    points2: &Bound<'py, PyAny>,
    camera_indices1: &Bound<'py, PyAny>,
    camera_indices2: &Bound<'py, PyAny>,
    camera_matrices: &Bound<'py, PyAny>,
    cams_from_rig: &Bound<'py, PyAny>,
    dist_coeffs: Option<&Bound<'py, PyAny>>,
    fisheye: bool,
    threshold: f64,
    confidence: f64,
    max_iterations: usize,
    scoring: &str,
) -> PyResult<(Matrix<'py>, Mask<'py>)> {
    let (first, second) = read_pairs(("points1", points1), ("points2", points2), 7)?;
    let of_first = indices("camera_indices1", camera_indices1, "(N,)")?;
    same_length("camera_indices1", of_first.len(), first.len())?;
    let of_second = indices("camera_indices2", camera_indices2, "(N,)")?;
    same_length("camera_indices2", of_second.len(), first.len())?;
    let rig = read_rig(camera_matrices, cams_from_rig, dist_coeffs, fisheye)?;
    let options = robust(threshold, confidence, max_iterations, scoring)?;
    let fit = run(py, "estimate_rig_motion", || {
        Ok::<_, Error>(with_rig!(&rig, cameras => {
            cv_calib3d::estimate_rig_motion_usac(
                &first, &second, &of_first, &of_second, cameras, &options,
            )?
        }))
    })?;
    Ok((matrix_to_py(py, &fit.model.matrix())?, array1(py, fit.mask)))
}

/// The optional arguments of the two refinements.
struct Refinement {
    weights: Option<Vec<f64>>,
    cauchy_scale: Option<f64>,
    prior: Option<PosePrior>,
}

impl Refinement {
    fn read(
        weights: Option<&Bound<'_, PyAny>>,
        cauchy_scale: Option<f64>,
        prior_pose: Option<&Bound<'_, PyAny>>,
        prior_information: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let weights = weights
            .map(|w| Ok::<_, PyErr>(read::<f64>("weights", w, "(N,)")?.data))
            .transpose()?;
        let prior = match (prior_pose, prior_information) {
            (Some(pose), Some(information)) => Some(PosePrior {
                pose: read_pose("prior_pose", pose)?,
                information: matrix("prior_information", information)?,
            }),
            (None, None) => None,
            (Some(_), None) => {
                return Err(value_error("prior_information", "missing for `prior_pose`"));
            }
            (None, Some(_)) => {
                return Err(value_error("prior_pose", "missing for `prior_information`"));
            }
        };
        Ok(Self {
            weights,
            cauchy_scale: cauchy_scale
                .map(|c| positive("cauchy_scale", c))
                .transpose()?,
            prior,
        })
    }

    fn options(&self) -> PoseRefineOptions<'_> {
        PoseRefineOptions {
            weights: self.weights.as_deref(),
            cauchy_scale: self.cauchy_scale,
            prior: self.prior,
            ..Default::default()
        }
    }
}

fn refined_to_py<'py>(py: Python<'py>, fit: &RefinedPose) -> PyResult<(Matrix<'py>, Matrix<'py>)> {
    Ok((
        matrix_to_py(py, &fit.pose.matrix())?,
        matrix_to_py(py, &fit.information)?,
    ))
}

/// Improve the pose of a camera, with weights, a robust loss and what is known about the pose.
///
/// Without options it finds the pose of `cv2.solvePnPRefineLM`. With a prior any number of
/// points will do.
///
/// Args:
///     initial_pose: (4, 4) float64, a pose near the right one, from the frame of the points
///         to that of the camera.
///     object_points: (N, 3) float32 or float64. Points that `initial_pose` puts behind the
///         camera are ignored.
///     image_points: (N, 2) float32 or float64, the pixel of each.
///     camera_matrix, dist_coeffs, fisheye: see `project_points`.
///     weights: (N,) float64, 1 over the variance of each pixel. None for 1.
///     cauchy_scale: distance in pixels, times the root of the weight, from which on a point
///         loses influence, against outliers. None for squared errors.
///     prior_pose: (4, 4) float64, the pose expected before the points were seen.
///     prior_information: (6, 6) float64, the inverse covariance of `prior_pose`: first the
///         rotation as a vector in the frame of the camera, in radians, then the position of
///         the camera in the frame of the points. Zeros stand for unknown.
///
/// Returns:
///     (pose, information): (4, 4) float64, and the inverse covariance of it, (6, 6) float64 as
///     `prior_information`. Both can be the prior for the next points.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> board, pose, start = calib.chessboard_points((4, 3)), np.eye(4), np.eye(4)
///     >>> pose[:3, 3], start[:3, 3] = [-1, 0, 8], [-0.9, 0.1, 7.5]
///     >>> found, information = calib.refine_pnp(start, board, calib.project_points(board, pose, K), K)
///     >>> bool(np.allclose(found, pose, atol=1e-6))
///     True
///     >>> np.sqrt(np.diag(np.linalg.inv(information)))[3:].round(3)  # of the position
///     array([0.036, 0.036, 0.013])
#[pyfunction]
#[pyo3(signature = (
    initial_pose, object_points, image_points, camera_matrix, dist_coeffs=None, fisheye=false,
    weights=None, cauchy_scale=None, prior_pose=None, prior_information=None
))]
#[allow(clippy::too_many_arguments)]
fn refine_pnp<'py>(
    py: Python<'py>,
    initial_pose: &Bound<'py, PyAny>,
    object_points: &Bound<'py, PyAny>,
    image_points: &Bound<'py, PyAny>,
    camera_matrix: &Bound<'py, PyAny>,
    dist_coeffs: Option<&Bound<'py, PyAny>>,
    fisheye: bool,
    weights: Option<&Bound<'py, PyAny>>,
    cauchy_scale: Option<f64>,
    prior_pose: Option<&Bound<'py, PyAny>>,
    prior_information: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Matrix<'py>, Matrix<'py>)> {
    let initial = read_pose("initial_pose", initial_pose)?;
    let object = points_f64::<3>("object_points", object_points)?;
    let image = points_f64::<2>("image_points", image_points)?;
    same_length("image_points", image.len(), object.len())?;
    let camera = read_camera("camera_matrix", camera_matrix, (0, 0))?;
    let lens = read_lens_or_none(dist_coeffs, fisheye)?;
    let refinement = Refinement::read(weights, cauchy_scale, prior_pose, prior_information)?;
    let fit = run(py, "refine_pnp", || {
        let options = refinement.options();
        Ok::<_, Error>(match &lens {
            Lens::Perspective(l) => {
                cv_calib3d::solve_pnp_refine_prior(&initial, &object, &image, &camera, l, &options)?
            }
            Lens::Fisheye(l) => {
                cv_calib3d::solve_pnp_refine_prior(&initial, &object, &image, &camera, l, &options)?
            }
        })
    })?;
    refined_to_py(py, &fit)
}

/// Improve the pose of a rig of cameras on the pixels of all of them, as `refine_pnp`.
///
/// Args:
///     initial_pose: (4, 4) float64, a pose near the right one, from the frame of the points
///         to that of the rig.
///     object_points, image_points, camera_indices, camera_matrices, cams_from_rig, dist_coeffs,
///         fisheye: see `solve_rig_pnp_ransac`.
///     weights, cauchy_scale, prior_pose, prior_information: see `refine_pnp`, with the rig in
///         place of the camera.
///
/// Returns:
///     (pose, information): see `refine_pnp`.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> left, right = np.eye(4), np.eye(4)
///     >>> right[0, 3] = -0.2
///     >>> board, pose = calib.chessboard_points((4, 3)), np.eye(4)
///     >>> pose[:3, 3] = [-1, 0, 8]
///     >>> pixels = np.concatenate([calib.project_points(board, left @ pose, K),
///     ...                          calib.project_points(board, right @ pose, K)])
///     >>> start = pose.copy()
///     >>> start[:3, 3] += 0.1
///     >>> found, _ = calib.refine_rig_pnp(start, np.concatenate([board, board]), pixels,
///     ...                                 np.repeat([0, 1], 12), [K, K], [left, right])
///     >>> bool(np.allclose(found, pose, atol=1e-6))
///     True
#[pyfunction]
#[pyo3(signature = (
    initial_pose, object_points, image_points, camera_indices, camera_matrices, cams_from_rig,
    dist_coeffs=None, fisheye=false, weights=None, cauchy_scale=None, prior_pose=None,
    prior_information=None
))]
#[allow(clippy::too_many_arguments)]
fn refine_rig_pnp<'py>(
    py: Python<'py>,
    initial_pose: &Bound<'py, PyAny>,
    object_points: &Bound<'py, PyAny>,
    image_points: &Bound<'py, PyAny>,
    camera_indices: &Bound<'py, PyAny>,
    camera_matrices: &Bound<'py, PyAny>,
    cams_from_rig: &Bound<'py, PyAny>,
    dist_coeffs: Option<&Bound<'py, PyAny>>,
    fisheye: bool,
    weights: Option<&Bound<'py, PyAny>>,
    cauchy_scale: Option<f64>,
    prior_pose: Option<&Bound<'py, PyAny>>,
    prior_information: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Matrix<'py>, Matrix<'py>)> {
    let initial = read_pose("initial_pose", initial_pose)?;
    let (object, image, of) = read_rig_scene(object_points, image_points, camera_indices)?;
    let rig = read_rig(camera_matrices, cams_from_rig, dist_coeffs, fisheye)?;
    let refinement = Refinement::read(weights, cauchy_scale, prior_pose, prior_information)?;
    let fit = run(py, "refine_rig_pnp", || {
        let options = refinement.options();
        Ok::<_, Error>(with_rig!(&rig, cameras => {
            cv_calib3d::refine_rig_pose(&initial, &object, &image, &of, cameras, &options)?
        }))
    })?;
    refined_to_py(py, &fit)
}

/// What two images have in common, from `classify_image_pair`.
///
/// Attributes:
///     kind: "calibrated", the camera moved and the camera matrices are right: there is a pose,
///         and points can be triangulated; "uncalibrated", only a fundamental matrix explains
///         the matches, as the camera matrices are missing or wrong; "planar", the camera moved
///         before a plane; "rotation", it only turned, and nothing can be triangulated;
///         "planar_or_rotation", one of the two, without camera matrices to tell them apart;
///         or "degenerate", too few matches agree on anything.
///     inliers: which matches agree with the model of `kind`, (N,) bool.
///     pose: (4, 4) float64 from the first camera to the second, with a translation of length 1,
///         or 0 for a rotation. None without a camera, or if a plane allows two poses.
///     fundamental: (3, 3) float64, x2 @ F @ x1 = 0 in pixels, or None if the matches leave it
///         open.
///     homography: (3, 3) float64, x2 ~ H @ x1 in pixels, or None.
///     triangulation_angle: median angle in radians between the two rays of an inlier. A small
///         one means uncertain depths. None without a pose.
///     essential_inliers, fundamental_inliers, homography_inliers: number of matches that the
///         best model of each type explains.
#[pyclass(module = "cv_native.calib", frozen, get_all)]
pub struct ImagePair {
    kind: &'static str,
    inliers: Py<PyArray1<bool>>,
    pose: Option<Py<PyArray2<f64>>>,
    fundamental: Option<Py<PyArray2<f64>>>,
    homography: Option<Py<PyArray2<f64>>>,
    triangulation_angle: Option<f64>,
    essential_inliers: usize,
    fundamental_inliers: usize,
    homography_inliers: usize,
}

#[pymethods]
impl ImagePair {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let inliers = self.inliers.bind(py).readonly();
        let inliers = inliers.as_slice()?;
        Ok(format!(
            "ImagePair(kind='{}', inliers={} of {})",
            self.kind,
            inliers.iter().filter(|i| **i).count(),
            inliers.len()
        ))
    }
}

/// Find out what kind of geometry two images have, from matches of which some are wrong.
///
/// It decides as COLMAP does. An essential matrix that explains 95 % of the matches that a
/// fundamental matrix does shows that the camera matrices are right. A homography that explains
/// 80 % of either shows a plane or a rotation.
///
/// Args:
///     points1, points2: (N, 2) float32 or float64, matching pixels without the distortion of
///         the lens.
///     camera_matrix1, camera_matrix2: (3, 3) float64 of both images, or None for both.
///     threshold: largest distance in pixels of a right match from its epipolar line. For a
///         homography, whose errors have two components, 1.27 times as much.
///     min_inliers: a pair with fewer right matches is "degenerate".
///
/// Returns:
///     ImagePair: the kind of the pair, its models and its inliers. The same input gives the
///     same result.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> points = np.random.default_rng(0).uniform([-1, -1, 3], [1, 1, 6], (80, 3))
///     >>> second = np.eye(4)
///     >>> second[0, 3] = -0.5
///     >>> pixels = [calib.project_points(points, pose, K) for pose in (np.eye(4), second)]
///     >>> pair = calib.classify_image_pair(*pixels, K, K)
///     >>> pair
///     ImagePair(kind='calibrated', inliers=80 of 80)
///     >>> pair.pose[:3, 3].round(3) + 0.0
///     array([-1.,  0.,  0.])
///     >>> calib.classify_image_pair(*pixels).kind
///     'uncalibrated'
#[pyfunction]
#[pyo3(signature = (
    points1, points2, camera_matrix1=None, camera_matrix2=None, threshold=1.5, min_inliers=15
))]
fn classify_image_pair<'py>(
    py: Python<'py>,
    points1: &Bound<'py, PyAny>,
    points2: &Bound<'py, PyAny>,
    camera_matrix1: Option<&Bound<'py, PyAny>>,
    camera_matrix2: Option<&Bound<'py, PyAny>>,
    threshold: f64,
    min_inliers: usize,
) -> PyResult<ImagePair> {
    let (first, second) = read_pairs(("points1", points1), ("points2", points2), 0)?;
    let cameras = match (camera_matrix1, camera_matrix2) {
        (Some(k1), Some(k2)) => Some((
            read_camera("camera_matrix1", k1, (0, 0))?,
            read_camera("camera_matrix2", k2, (0, 0))?,
        )),
        (None, None) => None,
        (Some(_), None) => return Err(value_error("camera_matrix2", "missing")),
        (None, Some(_)) => return Err(value_error("camera_matrix1", "missing")),
    };
    positive("threshold", threshold)?;
    let mut config = ImagePairConfig::default();
    let two_view = &mut config.two_view;
    two_view.homography_threshold_px *= threshold / two_view.epipolar_threshold_px;
    two_view.epipolar_threshold_px = threshold;
    two_view.min_inliers = min_inliers;
    let pair = run(py, "classify_image_pair", || {
        let cameras = cameras.as_ref().map(|(k1, k2)| (k1, k2));
        Ok::<_, Error>(cv_calib3d::classify_image_pair(
            &first, &second, cameras, &config,
        )?)
    })?;
    let matrix = |m: Option<nalgebra::Matrix3<f64>>| {
        m.map(|m| Ok::<_, PyErr>(matrix_to_py(py, &m)?.unbind()))
            .transpose()
    };
    let pose = pair.geometry.as_ref().and_then(|g| g.pose);
    Ok(ImagePair {
        kind: match pair.class {
            ImagePairClass::Degenerate => "degenerate",
            ImagePairClass::Calibrated => "calibrated",
            ImagePairClass::Uncalibrated => "uncalibrated",
            ImagePairClass::Planar => "planar",
            ImagePairClass::PureRotation => "rotation",
            ImagePairClass::PlanarOrRotation => "planar_or_rotation",
        },
        inliers: array1(py, pair.inliers).unbind(),
        pose: pose
            .map(|p| Ok::<_, PyErr>(matrix_to_py(py, &p.matrix())?.unbind()))
            .transpose()?,
        fundamental: matrix(pair.fundamental)?,
        homography: matrix(pair.homography)?,
        triangulation_angle: pair.triangulation_angle,
        essential_inliers: pair.essential_inliers,
        fundamental_inliers: pair.fundamental_inliers,
        homography_inliers: pair.homography_inliers,
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ImagePair>()?;
    functions!(
        m,
        solve_rig_pnp_ransac,
        solve_rig_pnp_scale_ransac,
        refine_pnp,
        refine_rig_pnp,
        estimate_rig_motion,
        classify_image_pair,
    );
    Ok(())
}
