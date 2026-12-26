//! The pose of a rig that most of the points agree on.

use super::minimal::solve;
use super::refine::{Observation, PoseRefineOptions, refine};
use super::{MountedCamera, Prepared, is_same_place, middle, prepare_scene};
use crate::Result;
use crate::robust_fit::{Problem, UsacOptions, search};
use crate::usac::UsacResult;
use cv_core::{Error, LensModel, Pose};
use nalgebra::{Point2, Point3, Similarity3, Vector3};

/// The pose of a rig that most of the points agree on, from samples of three
/// points in any of its cameras.
///
/// Pixel `i` shows point `i` in the camera `camera_indices[i]`. The pose maps
/// the frame of the points to that of the rig. Errors are distances in the
/// distorted images, in pixels, and the pose minimises the squared errors of the
/// inliers of all cameras.
///
/// A rig of one camera gives what [`solve_pnp_usac`](crate::solve_pnp_usac)
/// gives.
///
/// # Errors
/// Fewer than four points, lists of different lengths, values that are not
/// finite, an index of no camera, or only degenerate samples.
///
/// ```
/// use cv_calib3d::{MountedCamera, UsacOptions, solve_rig_pnp_usac};
/// use cv_core::{CameraIntrinsics, Distortion, Pose, project_point};
/// use nalgebra::{Matrix3, Point3, Rotation3, Vector3};
///
/// // Two cameras back to back.
/// let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
/// let back = Rotation3::from_axis_angle(&Vector3::y_axis(), std::f64::consts::PI).into_inner();
/// let cameras = [(Matrix3::identity(), 0.1), (back, 0.1)].map(|(r, z)| MountedCamera {
///     intrinsics: k,
///     lens: Distortion::none(),
///     cam_from_rig: Pose::new(r, Vector3::new(0.0, 0.0, -z)),
/// });
/// let truth = Pose::new(Matrix3::identity(), Vector3::new(0.3, 0.1, -0.2));
/// let (mut points, mut pixels, mut indices) = (vec![], vec![], vec![]);
/// for i in 0..20 {
///     let a = i as f64;
///     let camera = i % 2;
///     let seen = Point3::new(a.sin(), 0.7 * (2.0 * a).cos(), 3.0 + (3.0 * a).sin());
///     let in_rig = cameras[camera].cam_from_rig.inverse().transform_point(&seen);
///     points.push(truth.inverse().transform_point(&in_rig));
///     pixels.push(project_point(&seen, &k, None, None).unwrap());
///     indices.push(camera);
/// }
/// pixels[3].x += 50.0;
/// let fit = solve_rig_pnp_usac(&points, &pixels, &indices, &cameras, &UsacOptions::new(2.0))?;
/// assert!((fit.model.translation - truth.translation).norm() < 1e-8);
/// assert_eq!((fit.inliers, fit.mask[3]), (19, false));
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn solve_rig_pnp_usac<L: LensModel>(
    object_points: &[Point3<f64>],
    image_points: &[Point2<f64>],
    camera_indices: &[usize],
    cameras: &[MountedCamera<L>],
    options: &UsacOptions,
) -> Result<UsacResult<Pose>> {
    let name = "solve_rig_pnp_usac";
    let cameras = prepare_scene(name, object_points, image_points, camera_indices, cameras)?;
    let problem =
        RigProblem::<L, 6>::new(name, object_points, image_points, camera_indices, cameras)?;
    let fit = problem.search(options)?;
    let isometry = fit.model.isometry;
    Ok(UsacResult {
        model: Pose::from_quat_translation(isometry.rotation, isometry.translation.vector),
        inliers: fit.inliers,
        score: fit.score,
        mask: fit.mask,
        iterations: fit.iterations,
    })
}

/// The pose of a rig among points whose unit of length is unknown, and that
/// unit, from samples of four points.
///
/// As [`solve_rig_pnp_usac`]. The result maps a point `X` to `s R X + t` in the
/// frame and the unit of the rig, so `s` is the metric scale of a map from
/// structure from motion. It is as good as the distance between the cameras is
/// large compared with that of the points.
///
/// # Errors
/// As [`solve_rig_pnp_usac`], for fewer than five points, or if all pixels come
/// from cameras in one place.
///
/// ```
/// use cv_calib3d::{MountedCamera, UsacOptions, solve_rig_pnp_scale_usac};
/// use cv_core::{CameraIntrinsics, Distortion, Pose, project_point};
/// use nalgebra::{Matrix3, Point3, Similarity3, Vector3};
///
/// // Two cameras side by side, half a metre apart.
/// let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
/// let cameras = [0.0, 0.5].map(|x| MountedCamera {
///     intrinsics: k,
///     lens: Distortion::none(),
///     cam_from_rig: Pose::new(Matrix3::identity(), Vector3::new(-x, 0.0, 0.0)),
/// });
/// // One unit of the map is 4 metres.
/// let truth = Similarity3::new(Vector3::new(0.3, 0.1, 2.0), Vector3::new(0.0, 0.2, 0.0), 4.0);
/// let (mut points, mut pixels, mut indices) = (vec![], vec![], vec![]);
/// for i in 0..20 {
///     let a = i as f64;
///     let in_rig = Point3::new(a.sin(), 0.7 * (2.0 * a).cos(), 3.0 + (3.0 * a).sin());
///     points.push(truth.inverse_transform_point(&in_rig));
///     let seen = cameras[i % 2].cam_from_rig.transform_point(&in_rig);
///     pixels.push(project_point(&seen, &k, None, None).unwrap());
///     indices.push(i % 2);
/// }
/// let options = UsacOptions::new(2.0);
/// let fit = solve_rig_pnp_scale_usac(&points, &pixels, &indices, &cameras, &options)?;
/// assert!((fit.model.scaling() - 4.0).abs() < 1e-6);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn solve_rig_pnp_scale_usac<L: LensModel>(
    object_points: &[Point3<f64>],
    image_points: &[Point2<f64>],
    camera_indices: &[usize],
    cameras: &[MountedCamera<L>],
    options: &UsacOptions,
) -> Result<UsacResult<Similarity3<f64>>> {
    let name = "solve_rig_pnp_scale_usac";
    let cameras = prepare_scene(name, object_points, image_points, camera_indices, cameras)?;
    let mut centers = camera_indices.iter().map(|&i| cameras[i].center);
    if let Some(first) = centers.next()
        && centers.all(|c| is_same_place(&c, &first))
    {
        return Err(Error::InvalidInput(format!(
            "{name}: cameras in one place do not tell the scale"
        )));
    }
    let problem =
        RigProblem::<L, 7>::new(name, object_points, image_points, camera_indices, cameras)?;
    problem.search(options)
}

/// Finds a pose with `UNKNOWNS = 6`, and the scale too with 7.
struct RigProblem<'a, L, const UNKNOWNS: usize> {
    /// The points, from `middle` on.
    object: Vec<Vector3<f64>>,
    middle: Vector3<f64>,
    image: &'a [Point2<f64>],
    indices: &'a [usize],
    cameras: Vec<Prepared<L>>,
    /// Of every pixel, in the frame of the rig.
    directions: Vec<Option<Vector3<f64>>>,
}

impl<'a, L: LensModel, const UNKNOWNS: usize> RigProblem<'a, L, UNKNOWNS> {
    fn new(
        name: &str,
        object: &[Point3<f64>],
        image: &'a [Point2<f64>],
        indices: &'a [usize],
        cameras: Vec<Prepared<L>>,
    ) -> Result<Self> {
        let least = Self::SAMPLE + 1;
        if object.len() < least {
            return Err(Error::InvalidInput(format!(
                "{name} needs at least {least} points, got {}",
                object.len()
            )));
        }
        let directions = image
            .iter()
            .zip(indices)
            .map(|(pixel, &i)| cameras[i].direction(pixel))
            .collect();
        let middle = middle(object);
        Ok(Self {
            object: object.iter().map(|p| p.coords - middle).collect(),
            middle,
            image,
            indices,
            cameras,
            directions,
        })
    }

    /// The model that most points agree on, for the points as they were given.
    fn search(&self, options: &UsacOptions) -> Result<UsacResult<Similarity3<f64>>> {
        let mut fit = search(self, options)?;
        let middle = fit.model.isometry.rotation * self.middle * fit.model.scaling();
        fit.model.isometry.translation.vector -= middle;
        Ok(fit)
    }

    fn rays<const P: usize>(&self, sample: &[usize]) -> Option<[[Vector3<f64>; P]; 3]> {
        let mut rays = [[Vector3::zeros(); P]; 3];
        for (k, &i) in sample.iter().enumerate() {
            rays[0][k] = self.cameras[self.indices[i]].center;
            rays[1][k] = self.directions[i]?;
            rays[2][k] = self.object[i];
        }
        Some(rays)
    }
}

impl<L: LensModel, const UNKNOWNS: usize> Problem for RigProblem<'_, L, UNKNOWNS> {
    type Model = Similarity3<f64>;
    const SAMPLE: usize = UNKNOWNS - 3;

    fn len(&self) -> usize {
        self.object.len()
    }

    fn solve(&self, sample: &[usize], models: &mut Vec<Self::Model>) {
        if UNKNOWNS == 7 {
            if let Some([origins, directions, points]) = self.rays(sample) {
                solve::<4, 8, 4>(&origins, &directions, &points, models);
            }
        } else if let Some([origins, directions, points]) = self.rays(sample) {
            solve::<3, 6, 3>(&origins, &directions, &points, models);
        }
    }

    fn refit(&self, inliers: &[usize], start: &Self::Model) -> Option<Self::Model> {
        let observations = inliers
            .iter()
            .map(|&i| Observation {
                point: self.object[i],
                pixel: self.image[i],
                camera: self.indices[i],
                weight: 1.0,
            })
            .collect();
        let options = PoseRefineOptions {
            max_iterations: 10,
            ..Default::default()
        };
        refine::<L, UNKNOWNS>(&self.cameras, observations, start, &options).map(|fit| fit.model)
    }

    fn squared_errors(
        &self,
        model: &Self::Model,
        points: impl Iterator<Item = usize>,
        out: &mut [f64],
    ) {
        let rotation = model.isometry.rotation.to_rotation_matrix().into_inner() * model.scaling();
        let translation = model.isometry.translation.vector;
        for (i, e) in points.zip(out) {
            let camera = &self.cameras[self.indices[i]];
            let in_rig = rotation * self.object[i] + translation;
            let p = camera.rotation * in_rig + camera.translation;
            // A point behind the camera has no pixel.
            *e = if p.z > 0.0 {
                (camera.pixel(&p) - self.image[i]).norm_squared()
            } else {
                f64::INFINITY
            };
        }
    }

    /// Images side by side, so that neighbours come from one camera.
    fn positions(&self) -> Vec<Point2<f64>> {
        let extent = self
            .image
            .iter()
            .fold(0.0f64, |m, p| m.max(p.x.abs()).max(p.y.abs()));
        self.image
            .iter()
            .zip(self.indices)
            .map(|(p, &i)| Point2::new(p.x + 4.0 * extent * i as f64, p.y))
            .collect()
    }
}
