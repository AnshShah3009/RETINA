//! Poses from known starts and from three points, and rotation vectors.

use nalgebra::{Rotation3, UnitQuaternion, Vector3};

use super::*;
use crate::helpers::{array_nd, read, read_f64};

/// Improve the pose of a camera from where it sees points, `cv2.solvePnPRefineLM`.
///
/// Args:
///     object_points, image_points: see `solve_pnp`.
///     pose: (4, 4) float64, from the frame of the points to that of the camera: the start, such
///         as the pose of the last frame of a video.
///     camera_matrix, dist_coeffs, fisheye: see `project_points`.
///     max_iterations: bound on the steps.
///
/// Returns:
///     (4, 4) float64, the pose near the start with the least squared distances in the image.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> board, pose = calib.chessboard_points((4, 3)), np.eye(4)
///     >>> pose[:3, 3] = [-1, 0, 8]
///     >>> pixels = calib.project_points(board, pose, K)
///     >>> start = pose.copy()
///     >>> start[:3, 3] += 0.3
///     >>> bool(np.allclose(calib.refine_pose(board, pixels, start, K), pose, atol=1e-6))
///     True
#[pyfunction]
#[pyo3(signature = (
    object_points, image_points, pose, camera_matrix, dist_coeffs=None, fisheye=false,
    max_iterations=20
))]
#[allow(clippy::too_many_arguments)]
pub(super) fn refine_pose<'py>(
    py: Python<'py>,
    object_points: &Bound<'py, PyAny>,
    image_points: &Bound<'py, PyAny>,
    pose: &Bound<'py, PyAny>,
    camera_matrix: &Bound<'py, PyAny>,
    dist_coeffs: Option<&Bound<'py, PyAny>>,
    fisheye: bool,
    max_iterations: usize,
) -> PyResult<Matrix<'py>> {
    let (object, image) = read_scene(object_points, image_points)?;
    let start = read_pose("pose", pose)?;
    let camera = camera(camera_matrix, (0, 0))?;
    let lens = lens(dist_coeffs, fisheye)?;
    let refined = run(py, "refine_pose", || {
        Ok::<_, Error>(with_lens!(&lens, l => {
            cv_calib3d::solve_pnp_refine_lens(&start, &object, &image, &camera, l, max_iterations)?
        }))
    })?;
    matrix_to_py(py, &refined.matrix())
}

/// Find all poses from which a camera sees three points where it does, `cv2.solveP3P`.
///
/// Args:
///     object_points: (3, 3) float32 or float64, three points that are not on a line.
///     image_points: (3, 2) float32 or float64, the pixel of each.
///     camera_matrix, dist_coeffs, fisheye: see `project_points`.
///
/// Returns:
///     (S, 4, 4) float64, from the frame of the points to that of the camera: up to four, or
///     none. A fourth point tells which is right.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> points, pose = np.array([[0.0, 0, 0], [1, 0, 0.5], [0, 1, 0]]), np.eye(4)
///     >>> pose[:3, 3] = [0.1, -0.2, 4]
///     >>> poses = calib.solve_p3p(points, calib.project_points(points, pose, K), K)
///     >>> poses.shape[1:], bool(np.isclose(poses, pose).all((1, 2)).any())
///     ((4, 4), True)
#[pyfunction]
#[pyo3(signature = (object_points, image_points, camera_matrix, dist_coeffs=None, fisheye=false))]
pub(super) fn solve_p3p<'py>(
    py: Python<'py>,
    object_points: &Bound<'py, PyAny>,
    image_points: &Bound<'py, PyAny>,
    camera_matrix: &Bound<'py, PyAny>,
    dist_coeffs: Option<&Bound<'py, PyAny>>,
    fisheye: bool,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let object = points_f64::<3>("object_points", object_points)?;
    require("object_points", object.len(), object.len() == 3, "3 points")?;
    let image = points_f64::<2>("image_points", image_points)?;
    same_length("image_points", image.len(), 3)?;
    let object = [0, 1, 2].map(|i| object[i].coords);
    let image = [0, 1, 2].map(|i| [image[i].x, image[i].y]);
    let camera = camera(camera_matrix, (0, 0))?;
    let lens = lens(dist_coeffs, fisheye)?;
    let poses = run(py, "solve_p3p", || {
        Ok::<_, Error>(with_lens!(&lens, l => {
            let model = cv_core::PinholeModel::new(camera, *l);
            cv_calib3d::PnpSolver::estimate_p3p(&object, &image, &model)?
        }))
    })?;
    poses_to_py(py, poses.iter().map(Pose::matrix))
}

/// Turn rotation vectors into rotation matrices, `cv2.Rodrigues`.
///
/// Args:
///     vectors: (3,) or (N, 3) float32 or float64. The direction is the axis and the length the
///         angle in radians, as in the `rvec` of OpenCV.
///
/// Returns:
///     (3, 3) or (N, 3, 3) float64.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> calib.rotation_matrix(np.array([0, 0, np.pi / 2])).round(6) + 0.0
///     array([[ 0., -1.,  0.],
///            [ 1.,  0.,  0.],
///            [ 0.,  0.,  1.]])
#[pyfunction]
pub(super) fn rotation_matrix<'py>(
    py: Python<'py>,
    vectors: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let input = read_f64("vectors", vectors, "(3,) or (N, 3)")?;
    if !input.data.iter().all(|v| v.is_finite()) {
        return Err(value_error("vectors", "expected finite values"));
    }
    let vectors = input.data.as_chunks::<3>().0;
    let matrices = vectors
        .iter()
        // nalgebra stores columns first; the rows are those of the transpose.
        .flat_map(|&v| Rotation3::new(Vector3::from(v)).matrix().transpose().data.0)
        .flatten()
        .collect();
    let mut shape = input.shape;
    shape.push(3);
    array_nd(py, matrices, &shape)
}

/// Turn rotation matrices into rotation vectors, `cv2.Rodrigues`.
///
/// Args:
///     matrices: (3, 3) or (N, 3, 3) float64 rotations, such as `poses[:, :3, :3]`. Unlike in
///         OpenCV a matrix that is not a rotation is an error.
///
/// Returns:
///     (3,) or (N, 3) float64. The direction is the axis and the length, at most pi, the angle
///     in radians. For half a turn both signs are right, and it is one of them.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> quarter = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
///     >>> calib.rotation_vector(quarter).round(4) + 0.0
///     array([0.    , 0.    , 1.5708])
#[pyfunction]
pub(super) fn rotation_vector<'py>(
    py: Python<'py>,
    matrices: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let input = read::<f64>("matrices", matrices, "(3, 3) or (N, 3, 3)")?;
    let mut vectors = Vec::with_capacity(input.data.len() / 3);
    for (i, m) in input.data.as_chunks::<9>().0.iter().enumerate() {
        let m = Matrix3::from_row_slice(m);
        let pose = Pose::try_new(m, Vector3::zeros())
            .map_err(|e| value_error("matrices", format!("matrix {i}: {e}")))?;
        let rotation: UnitQuaternion<f64> = pose.rotation;
        vectors.extend(rotation.scaled_axis().iter());
    }
    array_nd(py, vectors, &input.shape[..input.shape.len() - 1])
}
