//! Factors that tie keyframes to the inertial measurements between them.

use super::so3::{right_jacobian, right_jacobian_inverse};
use super::{ImuBias, ImuNoise, PreintegratedImu};
use crate::factor_graph::{Factor, Key, NoiseModel, Values, Variable};
use crate::factors::BetweenFactor;
use cv_core::{Error, Result};
use nalgebra::{DMatrix, DVector, Isometry3, Matrix3, SMatrix, SVector, Vector3};

pub(super) type Vector9 = SVector<f64, 9>;
type Matrix9x6 = SMatrix<f64, 9, 6>;
type Matrix9x3 = SMatrix<f64, 9, 3>;

/// Pose and velocity of the body at a keyframe.
#[derive(Clone, Copy)]
pub(super) struct State {
    pub pose: Isometry3<f64>,
    pub velocity: Vector3<f64>,
}

/// Derivatives of [`residual`]. A pose is perturbed as in
/// [`Variable::retract`]: translation first, then rotation, both in the body frame.
pub(super) struct Jacobians {
    pub pose_i: Matrix9x6,
    pub velocity_i: Matrix9x3,
    pub pose_j: Matrix9x6,
    pub velocity_j: Matrix9x3,
    pub bias: Matrix9x6,
    pub gravity: Matrix9x3,
}

/// Rotation, velocity and position of `j` as seen from `i`, against the measured ones.
pub(super) fn residual(
    imu: &PreintegratedImu,
    i: &State,
    j: &State,
    bias: &ImuBias,
    gravity: &Vector3<f64>,
) -> Vector9 {
    let measured = imu.corrected(bias);
    let (velocity, position) = relative(imu.duration(), i, j, gravity);
    let rotation = measured.rotation.inverse() * i.pose.rotation.inverse() * j.pose.rotation;
    stack(
        rotation.scaled_axis(),
        velocity - measured.velocity,
        position - measured.position,
    )
}

/// Change of velocity and position without gravity, in the frame of `i`.
fn relative(t: f64, i: &State, j: &State, gravity: &Vector3<f64>) -> (Vector3<f64>, Vector3<f64>) {
    let to_body = i.pose.rotation.inverse();
    let moved = j.pose.translation.vector - i.pose.translation.vector;
    (
        to_body * (j.velocity - i.velocity - gravity * t),
        to_body * (moved - i.velocity * t - gravity * (0.5 * t * t)),
    )
}

fn stack(a: Vector3<f64>, b: Vector3<f64>, c: Vector3<f64>) -> Vector9 {
    let mut out = Vector9::zeros();
    out.fixed_rows_mut::<3>(0).copy_from(&a);
    out.fixed_rows_mut::<3>(3).copy_from(&b);
    out.fixed_rows_mut::<3>(6).copy_from(&c);
    out
}

pub(super) fn jacobians(
    imu: &PreintegratedImu,
    i: &State,
    j: &State,
    bias: &ImuBias,
    gravity: &Vector3<f64>,
) -> Jacobians {
    let t = imu.duration();
    let to_body = i.pose.rotation.inverse().to_rotation_matrix().into_inner();
    let relative_rotation = (i.pose.rotation.inverse() * j.pose.rotation)
        .to_rotation_matrix()
        .into_inner();
    let measured = imu.corrected(bias).rotation;
    let error = measured.inverse() * i.pose.rotation.inverse() * j.pose.rotation;
    let log_by_right = right_jacobian_inverse(&error.scaled_axis());
    let (velocity, position) = relative(t, i, j, gravity);

    let mut pose_i = Matrix9x6::zeros();
    set(
        &mut pose_i,
        0,
        3,
        -log_by_right * relative_rotation.transpose(),
    );
    set(&mut pose_i, 3, 3, velocity.cross_matrix());
    set(&mut pose_i, 6, 0, -Matrix3::identity());
    set(&mut pose_i, 6, 3, position.cross_matrix());
    let mut pose_j = Matrix9x6::zeros();
    set(&mut pose_j, 0, 3, log_by_right);
    set(&mut pose_j, 6, 0, relative_rotation);

    let mut velocity_i = Matrix9x3::zeros();
    set(&mut velocity_i, 3, 0, -to_body);
    set(&mut velocity_i, 6, 0, -to_body * t);
    let mut velocity_j = Matrix9x3::zeros();
    set(&mut velocity_j, 3, 0, to_body);
    let mut by_gravity = Matrix9x3::zeros();
    set(&mut by_gravity, 3, 0, -to_body * t);
    set(&mut by_gravity, 6, 0, -to_body * (0.5 * t * t));

    // The bias turns the measured rotation by Exp(J δ) on its right.
    let by_bias = imu.bias_jacobian.fixed_view::<3, 3>(0, 0).into_owned();
    let correction = by_bias * (bias.gyro - imu.bias.gyro);
    let from_error = error.inverse().to_rotation_matrix().into_inner();
    let mut bias = -imu.bias_jacobian;
    let rotation = -log_by_right * from_error * right_jacobian(&correction) * by_bias;
    set(&mut bias, 0, 0, rotation);
    Jacobians {
        pose_i,
        velocity_i,
        pose_j,
        velocity_j,
        bias,
        gravity: by_gravity,
    }
}

fn set<const C: usize>(m: &mut SMatrix<f64, 9, C>, row: usize, col: usize, part: Matrix3<f64>) {
    m.view_mut((row, col), (3, 3)).copy_from(&part);
}

pub(super) fn dynamic<const C: usize>(m: &SMatrix<f64, 9, C>) -> DMatrix<f64> {
    DMatrix::from_column_slice(9, C, m.as_slice())
}

fn state(values: &Values, pose: &Key, velocity: &Key) -> State {
    State {
        pose: *values.at_pose3(pose).expect("pose not found"),
        velocity: velocity_of(values, velocity),
    }
}

pub(super) fn velocity_of(values: &Values, key: &Key) -> Vector3<f64> {
    match values.get(key).expect("velocity not found") {
        Variable::Point3(p) => p.coords,
        Variable::Vector(v) if v.len() == 3 => Vector3::new(v[0], v[1], v[2]),
        _ => panic!("ImuFactor: a velocity needs 3 elements"),
    }
}

pub(super) fn bias_of(values: &Values, key: &Key) -> ImuBias {
    ImuBias::from_variable(values.get(key).expect("bias not found"))
        .expect("ImuFactor: a bias needs 6 elements")
}

/// The covariance as a noise model, if the residual can be whitened with it.
pub(super) fn noise_of(covariance: DMatrix<f64>) -> Result<NoiseModel> {
    let positive = covariance
        .clone()
        .try_inverse()
        .is_some_and(|inverse| inverse.cholesky().is_some());
    if positive {
        Ok(NoiseModel::Full(covariance))
    } else {
        Err(Error::InvalidInput(
            "the covariance of the IMU measurement is singular: it has no samples, or its \
             noise parameters differ by too many orders of magnitude"
                .into(),
        ))
    }
}

/// Two keyframes and the samples between them, with one bias.
///
/// The keys are pose, velocity, pose, velocity, bias. The bias may be the one at
/// the first keyframe, or one that several factors share; its drift between the two
/// keyframes is part of the covariance. [`CombinedImuFactor`] also estimates it.
pub struct ImuFactor {
    keys: [Key; 5],
    imu: PreintegratedImu,
    gravity: Vector3<f64>,
    noise: NoiseModel,
}

impl ImuFactor {
    /// `first` and `second` are the pose and the velocity of a keyframe.
    ///
    /// An error when `imu` has no samples.
    pub fn new(
        first: [Key; 2],
        second: [Key; 2],
        bias: Key,
        imu: PreintegratedImu,
        gravity: Vector3<f64>,
    ) -> Result<Self> {
        let covariance = DMatrix::from_column_slice(9, 9, imu.covariance.as_slice());
        Ok(Self {
            keys: [first[0], first[1], second[0], second[1], bias],
            noise: noise_of(covariance)?,
            imu,
            gravity,
        })
    }
}

impl Factor for ImuFactor {
    fn keys(&self) -> &[Key] {
        &self.keys
    }

    fn dim(&self) -> usize {
        9
    }

    fn error(&self, values: &Values) -> DVector<f64> {
        let [pi, vi, pj, vj, b] = &self.keys;
        let (i, j) = (state(values, pi, vi), state(values, pj, vj));
        let r = residual(&self.imu, &i, &j, &bias_of(values, b), &self.gravity);
        DVector::from_column_slice(r.as_slice())
    }

    fn noise_model(&self) -> &NoiseModel {
        &self.noise
    }

    fn jacobians(&self, values: &Values) -> Option<Vec<DMatrix<f64>>> {
        let [pi, vi, pj, vj, b] = &self.keys;
        let (i, j) = (state(values, pi, vi), state(values, pj, vj));
        let d = jacobians(&self.imu, &i, &j, &bias_of(values, b), &self.gravity);
        Some(vec![
            dynamic(&d.pose_i),
            dynamic(&d.velocity_i),
            dynamic(&d.pose_j),
            dynamic(&d.velocity_j),
            dynamic(&d.bias),
        ])
    }
}

/// Two keyframes with a bias each, and the samples between them.
///
/// The keys are pose, velocity, bias of the first keyframe, then of the second.
/// The residual has 15 elements: the 9 of [`ImuFactor`] and the change of the
/// bias. Their covariance is joint, since a bias that drifts also spoils the
/// measured motion.
///
/// ```
/// use cv_optimize::factor_graph::{FactorGraph, GNConfig, Key, NoiseModel, Values, Variable};
/// use cv_optimize::factors::PriorFactor;
/// use cv_optimize::imu::{CombinedImuFactor, ImuBias, ImuNoise, PreintegratedImu};
/// use nalgebra::{DVector, Isometry3, Vector3};
///
/// // From rest, 1 s with 2 m/s² along x.
/// let mut imu = PreintegratedImu::new(ImuNoise::default(), ImuBias::default())?;
/// for _ in 0..200 {
///     imu.integrate(Vector3::zeros(), Vector3::new(2.0, 0.0, 9.81), 0.005)?;
/// }
/// let keys = |i| ['x', 'v', 'b'].map(|c| Key::symbol(c, i));
/// let state = || [
///     Variable::Pose3(Isometry3::identity()),
///     Variable::Vector(DVector::zeros(3)),
///     ImuBias::default().to_variable(),
/// ];
/// let (mut graph, mut values) = (FactorGraph::new(), Values::new());
/// for (key, value) in keys(0).into_iter().zip(state()) {
///     let noise = NoiseModel::Isotropic(1e-3, value.dim());
///     graph.add(PriorFactor::new(key, value, noise));
/// }
/// graph.add(CombinedImuFactor::new(keys(0), keys(1), imu, Vector3::new(0.0, 0.0, -9.81))?);
/// for (key, value) in keys(0).into_iter().chain(keys(1)).zip(state().into_iter().chain(state())) {
///     values.insert(key, value);
/// }
/// let solution = graph.optimize_gn(&values, &GNConfig::default()).unwrap();
/// let pose = solution.at_pose3(&keys(1)[0]).unwrap();
/// assert!((pose.translation.vector - Vector3::x()).norm() < 1e-6);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub struct CombinedImuFactor {
    keys: [Key; 6],
    imu: PreintegratedImu,
    gravity: Vector3<f64>,
    noise: NoiseModel,
}

impl CombinedImuFactor {
    /// `first` and `second` are the pose, the velocity and the bias of a keyframe.
    ///
    /// An error when `imu` has no samples.
    pub fn new(
        first: [Key; 3],
        second: [Key; 3],
        imu: PreintegratedImu,
        gravity: Vector3<f64>,
    ) -> Result<Self> {
        let covariance = DMatrix::from_column_slice(15, 15, imu.covariance().as_slice());
        Ok(Self {
            keys: [
                first[0], first[1], first[2], second[0], second[1], second[2],
            ],
            noise: noise_of(covariance)?,
            imu,
            gravity,
        })
    }
}

impl Factor for CombinedImuFactor {
    fn keys(&self) -> &[Key] {
        &self.keys
    }

    fn dim(&self) -> usize {
        15
    }

    fn error(&self, values: &Values) -> DVector<f64> {
        let [pi, vi, bi, pj, vj, bj] = &self.keys;
        let (i, j) = (state(values, pi, vi), state(values, pj, vj));
        let (bias, next) = (bias_of(values, bi), bias_of(values, bj));
        let r = residual(&self.imu, &i, &j, &bias, &self.gravity);
        let mut out = DVector::zeros(15);
        out.rows_mut(0, 9).copy_from(&r);
        out.rows_mut(9, 6)
            .copy_from(&(next.vector() - bias.vector()));
        out
    }

    fn noise_model(&self) -> &NoiseModel {
        &self.noise
    }

    fn jacobians(&self, values: &Values) -> Option<Vec<DMatrix<f64>>> {
        let [pi, vi, bi, pj, vj, _] = &self.keys;
        let (i, j) = (state(values, pi, vi), state(values, pj, vj));
        let d = jacobians(&self.imu, &i, &j, &bias_of(values, bi), &self.gravity);
        let mut bias_i = dynamic(&d.bias).resize_vertically(15, 0.0);
        let mut bias_j = DMatrix::zeros(15, 6);
        for k in 0..6 {
            bias_i[(9 + k, k)] = -1.0;
            bias_j[(9 + k, k)] = 1.0;
        }
        Some(vec![
            dynamic(&d.pose_i).resize_vertically(15, 0.0),
            dynamic(&d.velocity_i).resize_vertically(15, 0.0),
            bias_i,
            dynamic(&d.pose_j).resize_vertically(15, 0.0),
            dynamic(&d.velocity_j).resize_vertically(15, 0.0),
            bias_j,
        ])
    }
}

/// The random walk of the bias over `duration` seconds, as a factor between two biases.
///
/// For use beside [`ImuFactor`]; a [`CombinedImuFactor`] contains it.
///
/// ```
/// use cv_optimize::factor_graph::{Factor, Key};
/// use cv_optimize::imu::{ImuNoise, bias_walk_factor};
///
/// let noise = ImuNoise { gyro_walk: 1e-4, ..ImuNoise::default() };
/// let factor = bias_walk_factor(Key::symbol('b', 0), Key::symbol('b', 1), &noise, 4.0)?;
/// let weights = factor.noise_model().sqrt_information();
/// assert!((weights[(0, 0)] - 1.0 / 2e-4).abs() < 1e-6);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn bias_walk_factor(
    first: Key,
    second: Key,
    noise: &ImuNoise,
    duration: f64,
) -> Result<BetweenFactor> {
    noise.validate()?;
    if !(duration > 0.0 && duration.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "the duration of a bias walk must be positive, got {duration}"
        )));
    }
    let [g, a] = [noise.gyro_walk, noise.accel_walk].map(|walk| walk * duration.sqrt());
    Ok(BetweenFactor::new(
        first,
        second,
        ImuBias::default().to_variable(),
        NoiseModel::Diagonal(DVector::from_vec(vec![g, g, g, a, a, a])),
    ))
}
