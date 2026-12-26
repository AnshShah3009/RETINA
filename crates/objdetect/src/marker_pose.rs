//! The pose of a square marker through any lens.

use cv_calib3d::{
    project_points_with_distortion, solve_pnp_ippe, solve_pnp_refine_lens, undistort_points,
};
use cv_core::{CameraIntrinsics, Error, LensModel, Pose, Result};
use nalgebra::{Point2, Point3};

/// Largest corner reprojection error [`fit_marker_pose`] accepts, as a
/// fraction of the marker's longest side in the image. Detection noise is a
/// pixel or less; an error this large means the corners are not a square seen
/// by this camera.
const MAX_ERROR: f64 = 0.25;

/// Finds the marker-to-camera pose that fits the four corners best, and the
/// root mean square of what remains between them and the projected marker, in
/// pixels.
///
/// The marker's frame is OpenCV's: the origin is its centre, x points to its
/// right, y to its top and z out of its face, towards a camera that sees it.
///
/// Four corners often fit two poses nearly as well: the marker tilted one way,
/// or the other way about the line of sight. Both are computed in closed form
/// ([`solve_pnp_ippe`]), refined with Levenberg-Marquardt on the pixel
/// reprojection error, and compared. [`boards::marker_pose`](crate::boards::marker_pose)
/// returns both.
///
/// # Errors
/// [`Error::InvalidInput`] when `marker_length` is not a positive number. Any
/// other error means that no pose explains the corners: they are not finite, do
/// not form a convex quadrilateral (coincident, collinear or folded), or the
/// best pose misses one of them by more than a quarter of the marker's size.
///
/// ```
/// use cv_core::{CameraIntrinsics, ExtendedDistortion};
/// use cv_objdetect::marker_pose::fit_marker_pose;
/// use nalgebra::Point2;
///
/// // A marker of 10 cm that is 100 pixels wide, seen by a camera with f = 500.
/// let corners = [[270., 190.], [370., 190.], [370., 290.], [270., 290.]].map(Point2::from);
/// let camera = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
/// let (pose, error) =
///     fit_marker_pose(&corners, 0.1, &camera, &ExtendedDistortion::none()).unwrap();
/// assert!((pose.translation.z - 0.5).abs() < 1e-9 && error < 1e-6);
/// // The face of the marker is turned to the camera.
/// assert!((pose.rotation * nalgebra::Vector3::z()).z < -0.999);
/// ```
pub fn fit_marker_pose<L: LensModel>(
    corners: &[Point2<f64>; 4],
    marker_length: f64,
    camera: &CameraIntrinsics,
    lens: &L,
) -> Result<(Pose, f64)> {
    let h = marker_length / 2.0;
    let square = [[-h, h], [h, h], [h, -h], [-h, -h]].map(|[x, y]| Point3::new(x, y, 0.0));
    fit_square(&square, corners, camera, lens)
}

/// [`fit_marker_pose`] for the corners of a square in the plane `z = 0`, which
/// fix its frame. The second one lies in the direction of x from the first.
pub(crate) fn fit_square<L: LensModel>(
    points: &[Point3<f64>; 4],
    corners: &[Point2<f64>; 4],
    camera: &CameraIntrinsics,
    lens: &L,
) -> Result<(Pose, f64)> {
    let length = points[1].x - points[0].x;
    if !(length > 0.0 && length.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "marker pose: marker_length must be a positive number, got {length}"
        )));
    }
    let straight = undistort_points(corners, camera, lens)?;
    if !is_strictly_convex(&straight) {
        return Err(Error::AlgorithmError(
            "marker pose: the corners are not a convex quadrilateral, so they are not a \
             square seen in perspective"
                .into(),
        ));
    }
    let starts = solve_pnp_ippe(points, corners, camera, lens)?.map(|start| start.pose);

    let misses = |pose: &Pose| match project_points_with_distortion(points, camera, pose, lens) {
        Ok(seen) => [0, 1, 2, 3].map(|i| (seen[i] - corners[i]).norm()),
        Err(_) => [f64::INFINITY; 4],
    };
    let (pose, missed, error) = starts
        .into_iter()
        .flat_map(|start| {
            let refined = solve_pnp_refine_lens(&start, points, corners, camera, lens, 50);
            [Some(start), refined.ok()]
        })
        .flatten()
        .map(|pose| {
            let missed = misses(&pose);
            let error = (missed.iter().map(|m| m * m).sum::<f64>() / 4.0).sqrt();
            (pose, missed.into_iter().fold(0.0, f64::max), error)
        })
        .fold((starts[0], f64::INFINITY, f64::INFINITY), |best, next| {
            if next.2 < best.2 { next } else { best }
        });

    let side = (0..4)
        .map(|i| (corners[(i + 1) % 4] - corners[i]).norm())
        .fold(0.0, f64::max);
    if missed > MAX_ERROR * side {
        return Err(Error::AlgorithmError(format!(
            "marker pose: the best pose misses a corner by {missed:.1} px on a marker {side:.1} px \
             wide, so the corners are not a square seen by this camera"
        )));
    }
    Ok((pose, error))
}

/// Whether the four points turn the same way, and by a real angle, at every
/// corner. `false` when any coordinate is not finite.
fn is_strictly_convex(quad: &[Point2<f64>]) -> bool {
    let turns: Vec<f64> = (0..4)
        .map(|i| {
            let a = quad[(i + 1) % 4] - quad[i];
            let b = quad[(i + 2) % 4] - quad[(i + 1) % 4];
            a.perp(&b) / (a.norm() * b.norm())
        })
        .collect();
    // About 0.06 degrees: below that the quadrilateral is a triangle.
    turns.iter().all(|&t| t > 1e-3) || turns.iter().all(|&t| t < -1e-3)
}
