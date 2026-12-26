//! Where a camera is mounted on a robot, or stands beside it.

use cv_calib3d::{HandEyeMethod, RobotWorldHandEyeMethod};
use nalgebra::{Matrix3, Vector3};

use super::*;
use crate::helpers::poses;

const HAND_EYE: &[(&str, HandEyeMethod)] = &[
    ("tsai", HandEyeMethod::Tsai),
    ("park", HandEyeMethod::Park),
    ("horaud", HandEyeMethod::Horaud),
    ("andreff", HandEyeMethod::Andreff),
    ("daniilidis", HandEyeMethod::Daniilidis),
];

const ROBOT_WORLD: &[(&str, RobotWorldHandEyeMethod)] = &[
    ("shah", RobotWorldHandEyeMethod::Shah),
    ("li", RobotWorldHandEyeMethod::Li),
];

/// Rotations and translations of poses.
type Motions = (Vec<Matrix3<f64>>, Vec<Vector3<f64>>);

/// Two lists with a pose each for every view.
fn read_motions(
    (name1, poses1): (&str, &Bound<'_, PyAny>),
    (name2, poses2): (&str, &Bound<'_, PyAny>),
) -> PyResult<(Motions, Motions)> {
    let first = poses(name1, poses1)?;
    let views = first.len();
    require(name1, views, views >= 3, "at least 3 transforms")?;
    let second = poses(name2, poses2)?;
    same_length(name2, second.len(), views)?;
    let split = |poses: Vec<Pose>| -> Motions {
        let parts = poses.iter().map(|p| (p.rotation_matrix(), p.translation));
        parts.unzip()
    };
    Ok((split(first), split(second)))
}

/// The error for valid poses without an answer.
fn undecided(name: &str) -> Error {
    Error::Value(format!(
        "{name}: the transforms must turn about at least two different axes"
    ))
}

/// Find where a camera is mounted on the hand of a robot, `cv2.calibrateHandEye`.
///
/// Move the robot to several places from which the camera sees one pattern that does not move,
/// and turn the hand about different axes, by 30 degrees or more where that is possible: the
/// result is as good as the rotations are large.
///
/// Args:
///     gripper_to_base: (N, 4, 4) float64, at least 3, from the robot: the pose of its hand.
///     target_to_camera: (N, 4, 4) float64, from `solve_pnp` or `calibrate_camera`: the pose of
///         the pattern in the frame of the camera at each of these places.
///     method: "park" and "horaud", rotation before translation; "tsai", the same and the
///         default of OpenCV, with a larger error when the camera turns far; "daniilidis",
///         both at once; "andreff", both at once, whose translation suffers most from noise.
///
/// Returns:
///     (4, 4) float64, from the frame of the camera to that of the hand.
///
/// For a camera that stands beside the robot and looks at a pattern on its hand, pass the
/// inverse, base to gripper. The result is then the transform from the camera to the base.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> camera_to_gripper, target_to_base = np.eye(4), np.eye(4)
///     >>> camera_to_gripper[:3, 3], target_to_base[:3, 3] = [0, 0.05, 0.1], [0.5, 0, 1]
///     >>> gripper_to_base = np.tile(np.eye(4), (4, 1, 1))
///     >>> gripper_to_base[:, :3, :3] = calib.rotation_matrix(
///     ...     np.array([[0.0, 0, 0], [0.5, 0, 0], [0, 0.6, 0], [0.3, 0, 0.7]]))
///     >>> target_to_camera = np.linalg.inv(gripper_to_base @ camera_to_gripper) @ target_to_base
///     >>> calib.calibrate_hand_eye(gripper_to_base, target_to_camera).round(3) + 0.0
///     array([[1.  , 0.  , 0.  , 0.  ],
///            [0.  , 1.  , 0.  , 0.05],
///            [0.  , 0.  , 1.  , 0.1 ],
///            [0.  , 0.  , 0.  , 1.  ]])
#[pyfunction]
#[pyo3(signature = (gripper_to_base, target_to_camera, method="park"))]
pub(super) fn calibrate_hand_eye<'py>(
    py: Python<'py>,
    gripper_to_base: &Bound<'py, PyAny>,
    target_to_camera: &Bound<'py, PyAny>,
    method: &str,
) -> PyResult<Matrix<'py>> {
    let ((rg, tg), (rc, tc)) = read_motions(
        ("gripper_to_base", gripper_to_base),
        ("target_to_camera", target_to_camera),
    )?;
    let method = choice("method", method, HAND_EYE)?;
    let (r, t) = run(py, "calibrate_hand_eye", || {
        cv_calib3d::calibrate_hand_eye(&rg, &tg, &rc, &tc, method)
            .ok_or_else(|| undecided("gripper_to_base"))
    })?;
    matrix_to_py(py, &Pose::new(r, t).matrix())
}

/// Find where a robot stands in the world and where the camera is on its hand,
/// `cv2.calibrateRobotWorldHandEye`.
///
/// Args:
///     world_to_camera: (N, 4, 4) float64, at least 3: where the camera saw the world, such as a
///         pattern that does not move, from `solve_pnp`.
///     base_to_gripper: (N, 4, 4) float64, from the robot: the inverse of the pose of its hand
///         at each of these places. The hand must turn about different axes.
///     method: "shah", rotations before translations; or "li", all at once.
///
/// Returns:
///     (base_to_world, gripper_to_camera), each (4, 4) float64.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> gripper_to_camera, base_to_world = np.eye(4), np.eye(4)
///     >>> gripper_to_camera[:3, 3], base_to_world[:3, 3] = [0, 0, -0.1], [0.5, 0, 0]
///     >>> base_to_gripper = np.tile(np.eye(4), (4, 1, 1))
///     >>> base_to_gripper[:, :3, :3] = calib.rotation_matrix(
///     ...     np.array([[0.0, 0, 0], [0.5, 0, 0], [0, 0.6, 0], [0.3, 0, 0.7]]))
///     >>> world_to_camera = gripper_to_camera @ base_to_gripper @ np.linalg.inv(base_to_world)
///     >>> world, camera = calib.calibrate_robot_world_hand_eye(world_to_camera, base_to_gripper)
///     >>> bool(np.allclose(world, base_to_world)), bool(np.allclose(camera, gripper_to_camera))
///     (True, True)
#[pyfunction]
#[pyo3(signature = (world_to_camera, base_to_gripper, method="shah"))]
pub(super) fn calibrate_robot_world_hand_eye<'py>(
    py: Python<'py>,
    world_to_camera: &Bound<'py, PyAny>,
    base_to_gripper: &Bound<'py, PyAny>,
    method: &str,
) -> PyResult<(Matrix<'py>, Matrix<'py>)> {
    let ((rc, tc), (rg, tg)) = read_motions(
        ("world_to_camera", world_to_camera),
        ("base_to_gripper", base_to_gripper),
    )?;
    let method = choice("method", method, ROBOT_WORLD)?;
    let (rx, tx, rz, tz) = run(py, "calibrate_robot_world_hand_eye", || {
        cv_calib3d::calibrate_robot_world_hand_eye(&rc, &tc, &rg, &tg, method)
            .ok_or_else(|| undecided("world_to_camera"))
    })?;
    Ok((
        matrix_to_py(py, &Pose::new(rx, tx).matrix())?,
        matrix_to_py(py, &Pose::new(rz, tz).matrix())?,
    ))
}
