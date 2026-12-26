//! Poses of several cameras that are fixed to each other: a rig.
//!
//! The viewing rays of a rig do not meet in one point. That gives a pose from
//! points that no single camera sees enough of, and a metric scale.

// `!(x > 0.0)` is also true for NaN, which must not pass.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod absolute;
mod minimal;
mod refine;
mod relative;

pub use absolute::{solve_rig_pnp_scale_usac, solve_rig_pnp_usac};
pub use minimal::{solve_rig_p3p, solve_rig_p4p_scale};
pub use refine::{
    PosePrior, PoseRefineOptions, RefinedPose, refine_rig_pose, solve_pnp_refine_prior,
};
pub use relative::estimate_rig_motion_usac;

use crate::Result;
use cv_core::{CameraIntrinsics, Distortion, Error, LensModel, PinholeModel, Pose};
use nalgebra::{Matrix3, Point2, Point3, Vector3};

/// A camera whose place on a rig is known, for example a
/// [`CalibratedCamera`](crate::CalibratedCamera) with its lens taken out of the
/// [`Lens`](crate::Lens).
///
/// ```
/// use cv_calib3d::MountedCamera;
/// use cv_core::{CameraIntrinsics, Distortion, Pose};
/// use nalgebra::{Matrix3, Vector3};
///
/// let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
/// // The right one of a pair, 12 cm beside the left one, which is the origin.
/// let right = MountedCamera {
///     intrinsics: k,
///     lens: Distortion::none(),
///     cam_from_rig: Pose::new(Matrix3::identity(), Vector3::new(-0.12, 0.0, 0.0)),
/// };
/// assert!((right.center().x - 0.12).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct MountedCamera<L = Distortion> {
    /// Focal lengths and principal point.
    pub intrinsics: CameraIntrinsics,
    /// The lens distortion.
    pub lens: L,
    /// Takes a point from the frame of the rig to that of the camera.
    pub cam_from_rig: Pose,
}

impl<L> MountedCamera<L> {
    /// A camera on its own: the frame of the rig is that of the camera.
    ///
    /// ```
    /// use cv_calib3d::MountedCamera;
    /// use cv_core::{CameraIntrinsics, Distortion};
    ///
    /// let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
    /// assert_eq!(MountedCamera::single(k, Distortion::none()).center().norm(), 0.0);
    /// ```
    pub fn single(intrinsics: CameraIntrinsics, lens: L) -> Self {
        Self {
            intrinsics,
            lens,
            cam_from_rig: Pose::identity(),
        }
    }

    /// Where the camera is, in the frame of the rig.
    pub fn center(&self) -> Vector3<f64> {
        self.cam_from_rig.inverse().translation
    }
}

/// A camera with its matrices worked out.
struct Prepared<L> {
    model: PinholeModel<L>,
    rotation: Matrix3<f64>,
    translation: Vector3<f64>,
    center: Vector3<f64>,
}

impl<L: LensModel> Prepared<L> {
    fn new(camera: &MountedCamera<L>) -> Self {
        Self {
            model: PinholeModel::new(camera.intrinsics, camera.lens),
            rotation: camera.cam_from_rig.rotation_matrix(),
            translation: camera.cam_from_rig.translation,
            center: camera.center(),
        }
    }

    /// The mean of the two focal lengths, in pixels.
    fn focal(&self) -> f64 {
        let k = &self.model.intrinsics;
        0.5 * (k.fx.abs() + k.fy.abs())
    }

    /// The pixel of a point in the frame of the camera, in front of it.
    #[inline]
    fn pixel(&self, p: &Vector3<f64>) -> Point2<f64> {
        let k = &self.model.intrinsics;
        let (x, y) = self.model.distortion.distort(p.x / p.z, p.y / p.z);
        Point2::new(k.fx * x + k.cx, k.fy * y + k.cy)
    }

    /// The direction of a pixel in the frame of the rig, with a depth of 1.
    /// `None` where the lens has no inverse.
    fn direction(&self, pixel: &Point2<f64>) -> Option<Vector3<f64>> {
        let ray = self.model.try_unproject(pixel, 1.0).ok()?;
        Some(self.rotation.tr_mul(&ray.coords)).filter(|d| d.iter().all(|v| v.is_finite()))
    }
}

/// Checks a rig and which of its cameras took the pixels.
fn prepare<L: LensModel>(
    name: &str,
    cameras: &[MountedCamera<L>],
    camera_indices: &[usize],
    pixels: &[Point2<f64>],
) -> Result<Vec<Prepared<L>>> {
    if camera_indices.len() != pixels.len() {
        return Err(Error::InvalidInput(format!(
            "{name}: {} pixels but {} camera indices",
            pixels.len(),
            camera_indices.len()
        )));
    }
    if let Some(i) = camera_indices.iter().find(|&&i| i >= cameras.len()) {
        return Err(Error::InvalidInput(format!(
            "{name}: camera index {i} in a rig of {}",
            cameras.len()
        )));
    }
    if !pixels.iter().all(|p| p.x.is_finite() && p.y.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "{name}: a pixel is not finite"
        )));
    }
    for camera in cameras {
        let pose = camera.cam_from_rig.matrix();
        if camera.intrinsics.try_inverse_matrix().is_none() || !pose.iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "{name}: a camera has no focal length or a pose that is not finite"
            )));
        }
    }
    Ok(cameras.iter().map(Prepared::new).collect())
}

/// Whether the centres of two cameras are the same up to the rounding of their
/// poses, so that nothing tells a length.
fn is_same_place(a: &Vector3<f64>, b: &Vector3<f64>) -> bool {
    (a - b).norm() <= 1e-12 * a.norm().max(b.norm())
}

/// A place among the points, or zero without points: the median on every axis,
/// which a wrong point far away does not move.
///
/// Map coordinates may lie thousands of kilometres from their origin. Turns
/// about that origin and moves are then the same up to rounding, so poses are
/// computed for coordinates from this place on.
fn middle(points: &[Point3<f64>]) -> Vector3<f64> {
    if points.is_empty() {
        return Vector3::zeros();
    }
    Vector3::from_fn(|axis, _| {
        let mut values: Vec<f64> = points.iter().map(|p| p[axis]).collect();
        *values
            .select_nth_unstable_by(points.len() / 2, f64::total_cmp)
            .1
    })
}

/// [`prepare`], for pixels of known points.
fn prepare_scene<L: LensModel>(
    name: &str,
    object_points: &[Point3<f64>],
    image_points: &[Point2<f64>],
    camera_indices: &[usize],
    cameras: &[MountedCamera<L>],
) -> Result<Vec<Prepared<L>>> {
    if object_points.len() != image_points.len() {
        return Err(Error::InvalidInput(format!(
            "{name}: {} points but {} pixels",
            object_points.len(),
            image_points.len()
        )));
    }
    if !object_points
        .iter()
        .all(|p| p.iter().all(|v| v.is_finite()))
    {
        return Err(Error::InvalidInput(format!(
            "{name}: a point is not finite"
        )));
    }
    prepare(name, cameras, camera_indices, image_points)
}
