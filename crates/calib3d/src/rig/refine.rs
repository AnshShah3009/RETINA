//! Refinement of a pose on the pixels of one or several cameras, with weights,
//! a robust loss and a prior.

use super::{MountedCamera, Prepared, middle, prepare_scene};
use crate::Result;
use crate::project::camera_point_jacobian;
use cv_core::{CameraIntrinsics, Error, LensModel, Pose};
use nalgebra::{
    Matrix3, Matrix6, Point2, Point3, SMatrix, SVector, Similarity3, UnitQuaternion, Vector3,
    Vector6,
};
use rayon::prelude::*;

/// What is known about a pose before any pixel is seen, for
/// [`PoseRefineOptions::prior`].
///
/// The deviation of a pose from the prior has six elements: the rotation vector
/// from the prior to the pose in the frame of the camera (or rig), and the
/// difference of the two positions in the frame of the points. It costs
/// `d' * information * d`, so the information is the inverse of the covariance.
///
/// ```
/// use cv_calib3d::PosePrior;
/// use cv_core::Pose;
/// use nalgebra::{Matrix3, Vector3};
///
/// // From an odometry that is right to 0.01 rad and 5 cm.
/// let prior = PosePrior::from_sigmas(Pose::identity(), 0.01, 0.05);
/// assert!((prior.information[(0, 0)] - 1e4).abs() < 1e-6);
/// // From a satellite receiver: it does not know where the camera looks.
/// let gps = PosePrior::from_position(&Vector3::new(4.0, 5.0, 1.0), &(Matrix3::identity() * 0.25));
/// assert_eq!(gps.unwrap().information[(0, 0)], 0.0);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct PosePrior {
    /// The expected pose, from the frame of the points to that of the camera.
    pub pose: Pose,
    /// Inverse covariance: the rotation, then the position.
    pub information: Matrix6<f64>,
}

impl PosePrior {
    /// A prior with the same standard deviation on all axes, in radians and in
    /// the unit of the points. Infinity stands for unknown.
    pub fn from_sigmas(pose: Pose, rotation: f64, position: f64) -> Self {
        let (r, p) = (rotation.powi(-2), position.powi(-2));
        Self {
            pose,
            information: Matrix6::from_diagonal(&Vector6::new(r, r, r, p, p, p)),
        }
    }

    /// A prior on the position of the camera only. `None` if the covariance has
    /// no inverse.
    pub fn from_position(position: &Vector3<f64>, covariance: &Matrix3<f64>) -> Option<Self> {
        let mut information = Matrix6::zeros();
        information
            .fixed_view_mut::<3, 3>(3, 3)
            .copy_from(&covariance.cholesky()?.inverse());
        Some(Self {
            pose: Pose::new(Matrix3::identity(), -position),
            information,
        })
    }

    /// The deviation of `pose`, and its derivative by [`step`] of the pose.
    fn deviation(&self, pose: &Pose) -> (Vector6<f64>, Matrix6<f64>) {
        let turn = (pose.rotation * self.pose.rotation.inverse()).scaled_axis();
        let moved = position(pose) - position(&self.pose);
        let mut derivative = position_derivative(pose);
        // The inverse of the left Jacobian of the rotations.
        let angle = turn.norm();
        let cross = turn.cross_matrix();
        let second = if angle < 1e-4 {
            1.0 / 12.0
        } else {
            (1.0 - 0.5 * angle * (0.5 * angle).cos() / (0.5 * angle).sin()) / (angle * angle)
        };
        derivative
            .fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&(Matrix3::identity() - cross * 0.5 + cross * cross * second));
        let deviation = Vector6::new(turn.x, turn.y, turn.z, moved.x, moved.y, moved.z);
        (deviation, derivative)
    }
}

/// Settings of [`refine_rig_pose`] and [`solve_pnp_refine_prior`].
///
/// ```
/// use cv_calib3d::PoseRefineOptions;
///
/// let options = PoseRefineOptions { cauchy_scale: Some(1.0), ..Default::default() };
/// assert!(options.weights.is_none() && options.prior.is_none());
/// ```
#[derive(Debug, Clone, Copy)]
pub struct PoseRefineOptions<'a> {
    /// A factor for the squared pixel distance of each point: 1 over the
    /// variance of its pixel. `None` for 1 everywhere.
    pub weights: Option<&'a [f64]>,
    /// Limits the influence of outliers with the loss of Cauchy,
    /// `c^2 ln(1 + e^2 / c^2)` instead of `e^2`. The scale `c` is the distance,
    /// after weighting, from which on a point counts less.
    pub cauchy_scale: Option<f64>,
    /// What is known about the pose. It is compared with the pixels, so its
    /// information and the weights must be in the right proportion: with
    /// weights of 1 the pixels have a standard deviation of 1.
    pub prior: Option<PosePrior>,
    /// Bound on the number of steps.
    pub max_iterations: usize,
}

impl Default for PoseRefineOptions<'_> {
    fn default() -> Self {
        Self {
            weights: None,
            cauchy_scale: None,
            prior: None,
            max_iterations: 50,
        }
    }
}

/// The result of [`refine_rig_pose`] and [`solve_pnp_refine_prior`].
#[derive(Debug, Clone, Copy)]
pub struct RefinedPose {
    /// The pose with the least cost.
    pub pose: Pose,
    /// How well it is known: the inverse covariance of the rotation and the
    /// position, as in [`PosePrior`], if the weights and the prior are right.
    pub information: Matrix6<f64>,
    /// Half of the sum of all costs, the prior included.
    pub cost: f64,
}

impl RefinedPose {
    /// The covariance of the rotation and the position, or `None` if the points
    /// and the prior leave one of them open.
    pub fn covariance(&self) -> Option<Matrix6<f64>> {
        self.information.cholesky().map(|c| c.inverse())
    }

    /// This result as what is known before the next pixels.
    pub fn as_prior(&self) -> PosePrior {
        PosePrior {
            pose: self.pose,
            information: self.information,
        }
    }
}

/// Refines the pose of a camera on weighted pixels and a prior.
///
/// As [`solve_pnp_refine_lens`](crate::solve_pnp_refine_lens), which it equals
/// with the default options. With a prior any number of points is enough, and
/// the result says how well it is known.
///
/// Points that `initial` puts behind the camera have no influence.
///
/// # Errors
/// Lists of different lengths, values that are not finite, negative weights, or
/// points and a prior that leave the pose open.
///
/// ```
/// use cv_calib3d::{PosePrior, PoseRefineOptions, project_points, solve_pnp_refine_prior};
/// use cv_core::{CameraIntrinsics, Distortion, Pose};
/// use nalgebra::{Matrix3, Point3, Vector3};
///
/// let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
/// let pose = Pose::new(Matrix3::identity(), Vector3::new(0.1, -0.2, 4.0));
/// // Two points alone do not fix a pose, but they correct a drifted one.
/// let points = [Point3::new(-1.0, 0.0, 0.0), Point3::new(1.0, 0.5, 0.0)];
/// let pixels = project_points(&points, &k, &pose).unwrap();
/// let drifted = Pose::new(Matrix3::identity(), Vector3::new(0.15, -0.2, 4.0));
/// let options = PoseRefineOptions {
///     prior: Some(PosePrior::from_sigmas(drifted, 1e-4, 0.05)),
///     ..Default::default()
/// };
/// let found = solve_pnp_refine_prior(&drifted, &points, &pixels, &k, &Distortion::none(), &options)?;
/// assert!((found.pose.translation - pose.translation).norm() < 1e-3);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn solve_pnp_refine_prior<L: LensModel>(
    initial: &Pose,
    object_points: &[Point3<f64>],
    image_points: &[Point2<f64>],
    intrinsics: &CameraIntrinsics,
    lens: &L,
    options: &PoseRefineOptions,
) -> Result<RefinedPose> {
    let camera = MountedCamera {
        intrinsics: *intrinsics,
        lens: *lens,
        cam_from_rig: Pose::identity(),
    };
    refine_rig_pose(
        initial,
        object_points,
        image_points,
        &vec![0; image_points.len()],
        &[camera],
        options,
    )
}

/// Refines the pose of a rig on the pixels of all of its cameras.
///
/// Pixel `i` belongs to point `i` and to the camera `camera_indices[i]`. The
/// pose maps the frame of the points to that of the rig. The Levenberg-Marquardt
/// method finds the least sum of the squared pixel distances, with the weights,
/// the loss and the prior of `options`.
///
/// Points that `initial` puts behind their camera have no influence.
///
/// # Errors
/// Lists of different lengths, values that are not finite, an index of no
/// camera, negative weights, or points and a prior that leave the pose open.
///
/// ```
/// use cv_calib3d::{PoseRefineOptions, MountedCamera, refine_rig_pose};
/// use cv_core::{CameraIntrinsics, Distortion, Pose};
/// use nalgebra::{Matrix3, Point3, Rotation3, Vector3};
///
/// // One camera looks ahead, one to the right.
/// let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
/// let side = Rotation3::from_axis_angle(&Vector3::y_axis(), -1.5).into_inner();
/// let cameras = [
///     (Matrix3::identity(), Vector3::zeros()),
///     (side, Vector3::new(0.0, 0.0, 0.3)),
/// ]
/// .map(|(r, t)| MountedCamera {
///     intrinsics: k,
///     lens: Distortion::none(),
///     cam_from_rig: Pose::new(r, t),
/// });
/// let truth = Pose::new(Matrix3::identity(), Vector3::new(0.1, 0.0, 0.2));
/// let mut points = Vec::new();
/// let mut pixels = Vec::new();
/// let mut indices = Vec::new();
/// for i in 0..8 {
///     let camera = &cameras[i % 2];
///     let seen = Point3::new(0.3 * (i as f64).sin(), 0.2 * (i as f64).cos(), 2.0 + i as f64 * 0.1);
///     points.push(truth.inverse().transform_point(
///         &camera.cam_from_rig.inverse().transform_point(&seen),
///     ));
///     pixels.push(cv_core::project_point(&seen, &k, None, None).unwrap());
///     indices.push(i % 2);
/// }
/// let options = PoseRefineOptions::default();
/// let found = refine_rig_pose(&Pose::identity(), &points, &pixels, &indices, &cameras, &options)?;
/// assert!((found.pose.translation - truth.translation).norm() < 1e-9);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn refine_rig_pose<L: LensModel>(
    initial: &Pose,
    object_points: &[Point3<f64>],
    image_points: &[Point2<f64>],
    camera_indices: &[usize],
    cameras: &[MountedCamera<L>],
    options: &PoseRefineOptions,
) -> Result<RefinedPose> {
    let name = "refine_rig_pose";
    let cameras = prepare_scene(name, object_points, image_points, camera_indices, cameras)?;
    check(name, initial, object_points.len(), options)?;
    // Without points the prior alone counts, near the start.
    let origin = match object_points {
        [] => position(initial),
        points => middle(points),
    };
    let observations: Vec<Observation> = (0..object_points.len())
        .map(|i| Observation {
            point: object_points[i].coords - origin,
            pixel: image_points[i],
            camera: camera_indices[i],
            weight: options.weights.map_or(1.0, |w| w[i]),
        })
        .collect();
    let initial = from_origin(initial, &origin);
    let start = Similarity3::from_parts(initial.translation.into(), initial.rotation, 1.0);
    let options = PoseRefineOptions {
        prior: options.prior.map(|prior| PosePrior {
            pose: from_origin(&prior.pose, &origin),
            ..prior
        }),
        ..*options
    };
    let fit = refine::<L, 6>(&cameras, observations, &start, &options).ok_or_else(|| {
        Error::AlgorithmError(format!(
            "{name}: the points and the prior leave the pose open"
        ))
    })?;
    let pose = pose_of(&fit.model);
    // The information is about the rotation and the position, not the steps.
    let by_position = step_by_position(&pose);
    let information = by_position.transpose() * fit.hessian * by_position;
    Ok(RefinedPose {
        pose: from_origin(&pose, &-origin),
        information: (information + information.transpose()) * 0.5,
        cost: fit.cost,
    })
}

fn check(name: &str, initial: &Pose, points: usize, options: &PoseRefineOptions) -> Result<()> {
    let invalid = |problem: String| Err(Error::InvalidInput(format!("{name}: {problem}")));
    if !initial.matrix().iter().all(|v| v.is_finite()) {
        return invalid("the initial pose is not finite".into());
    }
    if let Some(weights) = options.weights {
        if weights.len() != points {
            return invalid(format!("{points} points but {} weights", weights.len()));
        }
        if !weights.iter().all(|w| *w >= 0.0 && w.is_finite()) {
            return invalid("the weights must be finite and not negative".into());
        }
    }
    if let Some(scale) = options.cauchy_scale
        && !(scale > 0.0 && scale.is_finite())
    {
        return invalid(format!(
            "the scale of the loss must be positive, got {scale}"
        ));
    }
    if let Some(prior) = &options.prior {
        let pose = prior.pose.matrix();
        let mut values = prior.information.iter().chain(pose.iter());
        // Of a semidefinite matrix only rounding makes an eigenvalue negative.
        let slack = 1e-9 * prior.information.amax();
        if !values.all(|v| v.is_finite())
            || (prior.information - prior.information.transpose()).amax() > slack
            || prior.information.symmetric_eigenvalues().min() < -slack
        {
            return invalid("the information of the prior is not a covariance's inverse".into());
        }
    }
    Ok(())
}

/// The position of a camera with this pose.
fn position(pose: &Pose) -> Vector3<f64> {
    -(pose.rotation.inverse() * pose.translation)
}

/// Derivative of the rotation and the position by a [`step`] of the pose.
fn position_derivative(pose: &Pose) -> Matrix6<f64> {
    let back = pose.rotation_matrix().transpose();
    let mut out = Matrix6::identity();
    out.fixed_view_mut::<3, 3>(3, 0)
        .copy_from(&(-back * pose.translation.cross_matrix()));
    out.fixed_view_mut::<3, 3>(3, 3).copy_from(&-back);
    out
}

/// The inverse of [`position_derivative`].
fn step_by_position(pose: &Pose) -> Matrix6<f64> {
    let mut out = Matrix6::identity();
    out.fixed_view_mut::<3, 3>(3, 0)
        .copy_from(&-pose.translation.cross_matrix());
    out.fixed_view_mut::<3, 3>(3, 3)
        .copy_from(&-pose.rotation_matrix());
    out
}

/// `pose`, for points whose coordinates count from `origin` on.
fn from_origin(pose: &Pose, origin: &Vector3<f64>) -> Pose {
    Pose::from_quat_translation(pose.rotation, pose.rotation * origin + pose.translation)
}

/// A pixel, and the point that it shows.
#[derive(Debug, Clone, Copy)]
pub(super) struct Observation {
    pub point: Vector3<f64>,
    pub pixel: Point2<f64>,
    pub camera: usize,
    pub weight: f64,
}

/// The model of [`refine`], with half its cost and that cost's second derivative.
pub(super) struct Fit<const N: usize> {
    pub model: Similarity3<f64>,
    pub hessian: SMatrix<f64, N, N>,
    pub cost: f64,
}

/// Observations per unit of work.
const CHUNK: usize = 1024;

/// The sum over chunks of observations, on several threads when there is more
/// than one. The chunks are fixed and added in order, so that the result does
/// not depend on the threads.
fn sum<T: Send, A>(
    observations: &[Observation],
    chunk: impl Fn(&[Observation]) -> T + Sync + Send,
    zero: A,
    add: impl Fn(A, T) -> A,
) -> A {
    if observations.len() <= CHUNK {
        return add(zero, chunk(observations));
    }
    let parts: Vec<T> = observations.par_chunks(CHUNK).map(chunk).collect();
    parts.into_iter().fold(zero, add)
}

/// Levenberg-Marquardt over the rotation, the translation and, with `N = 7`,
/// the logarithm of the scale. `None` if the observations leave one open.
pub(super) fn refine<L: LensModel, const N: usize>(
    cameras: &[Prepared<L>],
    mut observations: Vec<Observation>,
    start: &Similarity3<f64>,
    options: &PoseRefineOptions,
) -> Option<Fit<N>> {
    let in_camera = |o: &Observation, rotation: &Matrix3<f64>, model: &Similarity3<f64>| {
        let camera = &cameras[o.camera];
        let turned = rotation * o.point;
        let p = camera.rotation * (turned + model.isometry.translation.vector) + camera.translation;
        (turned, p)
    };
    let scaled_rotation = |model: &Similarity3<f64>| {
        model.isometry.rotation.to_rotation_matrix().into_inner() * model.scaling()
    };
    let rotation = scaled_rotation(start);
    observations.retain(|o| o.weight > 0.0 && in_camera(o, &rotation, start).1.z > 0.0);

    let square = options.cauchy_scale.map(|c| c * c);
    // Of a pose with a point behind its camera infinity.
    let cost = |model: &Similarity3<f64>| {
        let rotation = scaled_rotation(model);
        let of_chunk = |chunk: &[Observation]| {
            let mut total = 0.0;
            for o in chunk {
                let (_, p) = in_camera(o, &rotation, model);
                if !(p.z > 0.0) {
                    return f64::INFINITY;
                }
                let e = o.weight * (cameras[o.camera].pixel(&p) - o.pixel).norm_squared();
                total += square.map_or(e, |c| c * (e / c).ln_1p());
            }
            0.5 * total
        };
        let of_prior = options.prior.map_or(0.0, |prior| {
            let (d, _) = prior.deviation(&pose_of(model));
            0.5 * d.dot(&(prior.information * d))
        });
        sum(&observations, of_chunk, of_prior, |a, b| a + b)
    };
    let normal_equations = |model: &Similarity3<f64>| {
        let rotation = scaled_rotation(model);
        let of_chunk = |chunk: &[Observation]| {
            let mut hessian = SMatrix::<f64, N, N>::zeros();
            let mut gradient = SVector::<f64, N>::zeros();
            for o in chunk {
                let camera = &cameras[o.camera];
                let (turned, p) = in_camera(o, &rotation, model);
                let (k, lens) = (&camera.model.intrinsics, &camera.model.distortion);
                let r = camera.pixel(&p) - o.pixel;
                let weight = match square {
                    Some(c) => o.weight / (1.0 + o.weight * r.norm_squared() / c),
                    None => o.weight,
                };
                let by_rig =
                    camera_point_jacobian(k, lens, &p, p.x / p.z, p.y / p.z) * camera.rotation;
                for (row, r) in [(0, r.x), (1, r.y)] {
                    let g = Vector3::new(by_rig[(row, 0)], by_rig[(row, 1)], by_rig[(row, 2)]);
                    let by_turn = turned.cross(&g);
                    let j = SVector::<f64, N>::from_fn(|i, _| match i {
                        0..3 => by_turn[i],
                        3..6 => g[i - 3],
                        _ => g.dot(&turned),
                    });
                    // The upper triangle, by columns.
                    for column in 0..N {
                        let scaled = weight * j[column];
                        for row in 0..=column {
                            hessian[(row, column)] += scaled * j[row];
                        }
                        gradient[column] += scaled * r;
                    }
                }
            }
            (hessian, gradient)
        };
        let zero = (SMatrix::<f64, N, N>::zeros(), SVector::<f64, N>::zeros());
        let (mut hessian, mut gradient) =
            sum(&observations, of_chunk, zero, |a, b| (a.0 + b.0, a.1 + b.1));
        hessian.fill_lower_triangle_with_upper_triangle();
        if let Some(prior) = &options.prior {
            let (d, j) = prior.deviation(&pose_of(model));
            let weighted = j.transpose() * prior.information;
            let (h, g) = (weighted * j, weighted * d);
            for i in 0..6 {
                gradient[i] += g[i];
                for k in 0..6 {
                    hessian[(i, k)] += h[(i, k)];
                }
            }
        }
        (hessian, gradient)
    };

    let mut model = *start;
    let mut least = cost(&model);
    let (mut hessian, mut gradient) = normal_equations(&model);
    let mut damping = 1e-4;
    for _ in 0..options.max_iterations {
        let mut damped = hessian;
        for i in 0..N {
            damped[(i, i)] *= 1.0 + damping;
        }
        let Some(delta) = damped.cholesky().map(|c| c.solve(&-gradient)) else {
            damping = damping.max(1e-6) * 100.0;
            if damping > 1e6 {
                break;
            }
            continue;
        };
        let next = step(&model, &delta);
        let next_cost = cost(&next);
        if next_cost < least {
            let gain = least - next_cost;
            (model, least) = (next, next_cost);
            damping = (damping * 0.1).max(1e-12);
            (hessian, gradient) = normal_equations(&model);
            if gain <= 1e-14 * least {
                break;
            }
        } else {
            // Near the least cost only rounding is left to gain.
            let expected = -0.5 * gradient.dot(&delta);
            if expected <= 1e-12 * least || damping > 1e6 {
                break;
            }
            damping = (damping * 10.0).max(1e-6);
        }
    }
    (is_definite(&hessian) && least.is_finite()).then_some(Fit {
        model,
        hessian,
        cost: least,
    })
}

/// Whether every unknown has its own influence on the cost, in any unit.
fn is_definite<const N: usize>(hessian: &SMatrix<f64, N, N>) -> bool {
    let unit = SVector::<f64, N>::from_fn(|i, _| 1.0 / hessian[(i, i)].sqrt());
    let scaled = SMatrix::<f64, N, N>::from_fn(|i, j| hessian[(i, j)] * unit[i] * unit[j]);
    scaled
        .cholesky()
        .is_some_and(|c| (0..N).all(|i| c.l_dirty()[(i, i)] > 1e-6))
}

fn pose_of(model: &Similarity3<f64>) -> Pose {
    Pose::from_quat_translation(model.isometry.rotation, model.isometry.translation.vector)
}

/// Turns the points about the origin of the rig, scales and moves them.
fn step<const N: usize>(model: &Similarity3<f64>, delta: &SVector<f64, N>) -> Similarity3<f64> {
    let turn = UnitQuaternion::new(Vector3::new(delta[0], delta[1], delta[2]));
    let moved = model.isometry.translation.vector + Vector3::new(delta[3], delta[4], delta[5]);
    let scale = if N == 7 { delta[6].exp() } else { 1.0 };
    let rotation = UnitQuaternion::new_normalize((turn * model.isometry.rotation).into_inner());
    Similarity3::from_parts(moved.into(), rotation, model.scaling() * scale)
}
