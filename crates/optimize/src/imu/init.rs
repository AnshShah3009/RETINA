//! First estimate of biases, gravity, velocities and scale from a camera trajectory.
//!
//! Three steps, from what is easy to what needs all of it:
//!
//! 1. the gyroscope bias from the rotations alone;
//! 2. velocities, scale and gravity of known length in closed form, which is the
//!    global minimum of a quadratic problem with one quadratic constraint;
//! 3. all of them, the accelerometer bias and the camera poses together, weighted
//!    with the noise of the IMU and of the poses.
//!
//! Step 3 is the inertial-only estimate of Campos, Montiel, Tardós ("Inertial-Only
//! Optimization for Visual-Inertial Initialization", ICRA 2020), except that the
//! poses are not exact but have a noise. A camera is wrong by more than the IMU
//! between two keyframes, and taking the poses as exact puts that error into the
//! velocities and the scale.

use super::factor::{Jacobians, State, dynamic, jacobians, noise_of, residual, velocity_of};
use super::factor::{Vector9, bias_of};
use super::so3::right_jacobian_inverse;
use super::{ImuBias, PreintegratedImu};
use crate::factor_graph::{Factor, FactorGraph, Key, LMParams, NoiseModel, Values, Variable};
use crate::factors::PriorFactor;
use cv_core::{Error, Result};
use nalgebra::{
    DMatrix, DVector, Isometry3, Matrix3, Point3, SMatrix, SymmetricEigen, Translation3, Vector3,
};

/// Options of [`initialize_imu`].
#[derive(Debug, Clone)]
pub struct ImuInitConfig {
    /// Pose of the camera in the IMU frame, from calibration.
    pub body_from_camera: Isometry3<f64>,
    /// Length of gravity in m/s².
    pub gravity: f64,
    /// Whether the unit of the camera positions is unknown, as with one camera.
    pub estimate_scale: bool,
    /// Standard deviation of the camera rotations in radians, per axis.
    pub rotation_sigma: f64,
    /// Standard deviation of the camera positions in their own unit, per axis.
    /// `None` takes 1 % of the median distance between two keyframes, which must not be 0.
    pub position_sigma: Option<f64>,
    /// How far the gyroscope bias may be from the one that the measurements were
    /// integrated with, as a standard deviation in rad/s.
    pub gyro_bias_sigma: f64,
    /// The same for the accelerometer bias in m/s².
    /// A short trajectory hardly tells it from a tilt of gravity.
    pub accel_bias_sigma: f64,
}

impl Default for ImuInitConfig {
    fn default() -> Self {
        Self {
            body_from_camera: Isometry3::identity(),
            gravity: 9.81,
            estimate_scale: true,
            rotation_sigma: 1e-3,
            position_sigma: None,
            gyro_bias_sigma: 0.1,
            accel_bias_sigma: 0.1,
        }
    }
}

/// What [`initialize_imu`] found, in the axes of the camera trajectory and in metres.
#[derive(Debug, Clone)]
pub struct ImuInitialization {
    pub bias: ImuBias,
    pub gravity: Vector3<f64>,
    /// Metres per unit of the camera positions.
    pub scale: f64,
    /// Relative standard deviation of `scale`; 0 when it was not estimated. The
    /// scale only shows when the acceleration changes. A value above some percent
    /// asks for a longer or livelier trajectory. It is as true as the standard
    /// deviations in [`ImuInitConfig`].
    pub scale_sigma: f64,
    /// Poses of the IMU in the world, one per keyframe.
    pub poses: Vec<Isometry3<f64>>,
    /// Velocities of the IMU in the world, one per keyframe.
    pub velocities: Vec<Vector3<f64>>,
}

/// Gyroscope bias, gravity, velocities and scale from a camera trajectory.
///
/// `cameras` are the world-from-camera poses of the keyframes, with positions in any
/// unit when [`ImuInitConfig::estimate_scale`] is set, and `imu[k]` are the
/// measurements from keyframe `k` to `k + 1`. It takes 3 keyframes, or 4 with an
/// unknown scale; 10 over some seconds make a good estimate. One bias holds for all; the
/// one that `imu[0]` was integrated with is its first estimate.
///
/// An error when the motion does not determine the result, for example at a constant
/// velocity. Noise can hide that, so look at [`ImuInitialization::scale_sigma`] too.
///
/// ```
/// use cv_optimize::imu::*;
/// use nalgebra::{Isometry3, Vector3};
///
/// // A camera that swings along x and z, with the positions in units of half a metre.
/// let position = |t: f64| Vector3::new((2.0 * t).sin(), 0.0, t.cos());
/// let accel = |t: f64| Vector3::new(-4.0 * (2.0 * t).sin(), 0.0, 9.81 - t.cos());
/// let log: Vec<ImuReading> = (0..=400)
///     .map(|k| f64::from(k) * 0.005)
///     .map(|time| ImuReading { time, gyro: Vector3::zeros(), accel: accel(time) })
///     .collect();
/// let cameras: Vec<Isometry3<f64>> = (0..=8)
///     .map(|k| Isometry3::new(position(f64::from(k) * 0.25) / 0.5, Vector3::zeros()))
///     .collect();
/// let imu = (0..8)
///     .map(|k| f64::from(k) * 0.25)
///     .map(|t| PreintegratedImu::between(ImuNoise::default(), ImuBias::default(), &log, t, t + 0.25))
///     .collect::<Result<Vec<_>, _>>()?;
///
/// let found = initialize_imu(&cameras, &imu, &ImuInitConfig::default())?;
/// assert!((found.scale - 0.5).abs() < 1e-3);
/// assert!((found.gravity - Vector3::new(0.0, 0.0, -9.81)).norm() < 0.01);
/// assert!((found.velocities[0] - Vector3::new(2.0, 0.0, 0.0)).norm() < 0.01);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn initialize_imu(
    cameras: &[Isometry3<f64>],
    imu: &[PreintegratedImu],
    config: &ImuInitConfig,
) -> Result<ImuInitialization> {
    let position_sigma = validate(cameras, imu, config)?;
    let first = imu[0].bias;
    let imu = without_gyro_bias(cameras, imu, config)?;
    let start = closed_form(cameras, &imu, config)?;
    refine(cameras, &imu, config, position_sigma, &first, &start)
}

/// Checks the input and returns the standard deviation of the positions.
fn validate(
    cameras: &[Isometry3<f64>],
    imu: &[PreintegratedImu],
    config: &ImuInitConfig,
) -> Result<f64> {
    let need = if config.estimate_scale { 4 } else { 3 };
    if cameras.len() < need || imu.len() + 1 != cameras.len() {
        return Err(Error::InvalidInput(format!(
            "IMU initialisation takes at least {need} keyframes and one measurement between each \
             two, got {} and {}",
            cameras.len(),
            imu.len()
        )));
    }
    if imu.iter().any(PreintegratedImu::is_empty) {
        return Err(Error::InvalidInput(
            "an IMU measurement has no samples".into(),
        ));
    }
    let finite = |p: &Isometry3<f64>| p.to_homogeneous().iter().all(|v| v.is_finite());
    if !cameras.iter().chain([&config.body_from_camera]).all(finite) {
        return Err(Error::InvalidInput(
            "the camera poses must be finite".into(),
        ));
    }
    let mut steps: Vec<f64> = cameras
        .windows(2)
        .map(|w| (w[1].translation.vector - w[0].translation.vector).norm())
        .collect();
    steps.sort_by(f64::total_cmp);
    let position_sigma = config
        .position_sigma
        .unwrap_or(0.01 * steps[steps.len() / 2]);
    let numbers = [
        ("gravity", config.gravity),
        ("rotation_sigma", config.rotation_sigma),
        ("position_sigma", position_sigma),
        ("gyro_bias_sigma", config.gyro_bias_sigma),
        ("accel_bias_sigma", config.accel_bias_sigma),
    ];
    for (name, value) in numbers {
        if !(value > 0.0 && value.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "`{name}` of the IMU initialisation must be a positive number, got {value}"
            )));
        }
    }
    Ok(position_sigma)
}

/// Pose of the IMU for a camera pose whose position is in units of `scale` metres.
fn body(camera: &Isometry3<f64>, config: &ImuInitConfig, scale: f64) -> Isometry3<f64> {
    let scaled = Isometry3::from_parts(
        Translation3::from(camera.translation.vector * scale),
        camera.rotation,
    );
    scaled * config.body_from_camera.inverse()
}

/// Integrates the measurements again with one bias for all: the accelerometer bias of
/// the first, and the gyroscope bias that makes them agree best with the rotations of
/// the cameras.
fn without_gyro_bias(
    cameras: &[Isometry3<f64>],
    imu: &[PreintegratedImu],
    config: &ImuInitConfig,
) -> Result<Vec<PreintegratedImu>> {
    let mut bias = imu[0].bias;
    let one_bias = |m: &PreintegratedImu| match m.bias == bias {
        true => m.clone(),
        false => m.with_bias(bias),
    };
    let mut imu: Vec<_> = imu.iter().map(one_bias).collect();
    for _ in 0..5 {
        let mut h = Matrix3::zeros();
        let mut b = Vector3::zeros();
        for (m, pair) in imu.iter().zip(cameras.windows(2)) {
            let turn = [&pair[0], &pair[1]].map(|c| body(c, config, 1.0).rotation);
            let error = m.delta.rotation.inverse() * turn[0].inverse() * turn[1];
            let r = error.scaled_axis();
            let j = -right_jacobian_inverse(&r)
                * error.inverse().to_rotation_matrix().into_inner()
                * m.bias_jacobian.fixed_view::<3, 3>(0, 0);
            // The poses are wrong by the same angle whatever the time between them.
            h += j.transpose() * j;
            b += j.transpose() * r;
        }
        let step = h
            .cholesky()
            .ok_or_else(|| Error::AlgorithmError("the gyroscope bias is not determined".into()))?
            .solve(&b);
        bias.gyro -= step;
        for m in &mut imu {
            *m = m.with_bias(bias);
        }
        if step.norm() < 1e-9 {
            break;
        }
    }
    Ok(imu)
}

/// First estimate: scale, gravity and velocities.
struct Start {
    scale: f64,
    gravity: Vector3<f64>,
    velocities: Vec<Vector3<f64>>,
}

/// Velocities, scale and gravity that fit the measured velocity and position changes
/// best in the least-squares sense, with gravity of the given length.
///
/// Every equation is linear. Velocities and scale are eliminated, which leaves a
/// quadratic function of gravity on a sphere.
fn closed_form(
    cameras: &[Isometry3<f64>],
    imu: &[PreintegratedImu],
    config: &ImuInitConfig,
) -> Result<Start> {
    let n = 3 * cameras.len() + usize::from(config.estimate_scale);
    // Position of the camera in the frame of the body, turned into the world.
    let arm = |c: &Isometry3<f64>| body(c, config, 0.0).translation.vector;
    let mut h = DMatrix::zeros(n, n);
    let mut h_gravity = DMatrix::zeros(n, 3);
    let mut b = DVector::zeros(n);
    let mut m = Matrix3::zeros();
    let mut rhs = Vector3::zeros();
    for (k, (imu, pair)) in imu.iter().zip(cameras.windows(2)).enumerate() {
        let t = imu.duration;
        let turn = body(&pair[0], config, 1.0).rotation;
        let moved = pair[1].translation.vector - pair[0].translation.vector;
        let mut position = turn * imu.delta.position + arm(&pair[0]) - arm(&pair[1]);
        if !config.estimate_scale {
            position -= moved;
        }
        // Rows in m/s: the change of velocity, and that of position per second.
        // Columns: two velocities and the scale.
        let mut a = SMatrix::<f64, 6, 7>::zeros();
        let mut gravity = SMatrix::<f64, 6, 3>::zeros();
        for i in 0..3 {
            a[(i, i)] = -1.0;
            a[(i, 3 + i)] = 1.0;
            a[(3 + i, i)] = -1.0;
            a[(3 + i, 6)] = moved[i] / t;
            gravity[(i, i)] = -t;
            gravity[(3 + i, i)] = -0.5 * t;
        }
        let mut y = SMatrix::<f64, 6, 1>::zeros();
        y.fixed_rows_mut::<3>(0)
            .copy_from(&(turn * imu.delta.velocity));
        y.fixed_rows_mut::<3>(3).copy_from(&(position / t));

        let columns = if config.estimate_scale { 7 } else { 6 };
        let column = |i: usize| if i < 6 { 3 * k + i } else { n - 1 };
        let (ata, atg, aty) = (
            a.transpose() * a,
            a.transpose() * gravity,
            a.transpose() * y,
        );
        for i in 0..columns {
            for j in 0..columns {
                h[(column(i), column(j))] += ata[(i, j)];
            }
            for j in 0..3 {
                h_gravity[(column(i), j)] += atg[(i, j)];
            }
            b[column(i)] += aty[i];
        }
        m += gravity.transpose() * gravity;
        rhs += gravity.transpose() * y;
    }
    let undetermined = || {
        Error::AlgorithmError(
            "the motion does not determine gravity, the velocities and the scale; it needs \
             changing acceleration"
                .into(),
        )
    };
    let solver = h.cholesky().ok_or_else(undetermined)?;
    let reduce = h_gravity.transpose() * solver.inverse();
    let gravity = quadratic_on_sphere(
        &(m - &reduce * &h_gravity),
        &(rhs - &reduce * &b),
        config.gravity,
    )
    .ok_or_else(undetermined)?;
    let solution = solver.solve(&(b - h_gravity * gravity));
    let scale = if config.estimate_scale {
        solution[n - 1]
    } else {
        1.0
    };
    if !(scale > 0.0 && scale.is_finite()) {
        return Err(undetermined());
    }
    Ok(Start {
        scale,
        gravity,
        velocities: (0..cameras.len())
            .map(|k| solution.fixed_rows::<3>(3 * k).into_owned())
            .collect(),
    })
}

/// Global minimum of `x' M x / 2 - y' x` over all `x` of length `radius`.
///
/// It solves `(M + λ I) x = y` with the `λ` above `-min(eigenvalue)` that gives `x`
/// its length; the length falls as `λ` rises, so bisection finds it. `None` when no `λ`
/// does, because `y` has nothing along the flattest axis: then two minima are equal.
fn quadratic_on_sphere(m: &Matrix3<f64>, y: &Vector3<f64>, radius: f64) -> Option<Vector3<f64>> {
    let eigen = SymmetricEigen::new((m + m.transpose()) * 0.5);
    let y = eigen.eigenvectors.transpose() * y;
    let x = |lambda: f64| y.zip_map(&eigen.eigenvalues, |y, e| y / (e + lambda));
    let smallest = eigen.eigenvalues.min();
    let (mut low, mut high) = (-smallest, y.norm() / radius - smallest);
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if x(middle).norm() > radius {
            low = middle;
        } else {
            high = middle;
        }
    }
    let x = x(high);
    ((x.norm() / radius - 1.0).abs() < 1e-3).then(|| eigen.eigenvectors * x * (radius / x.norm()))
}

fn key(kind: char, k: usize) -> Key {
    Key::symbol(kind, k as u64)
}

const BIAS: usize = 0;

/// Step 3: everything at once, from the closed-form estimate. `bias` is the one that
/// the measurements came with.
fn refine(
    cameras: &[Isometry3<f64>],
    imu: &[PreintegratedImu],
    config: &ImuInitConfig,
    position_sigma: f64,
    bias: &ImuBias,
    start: &Start,
) -> Result<ImuInitialization> {
    let mut graph = FactorGraph::new();
    let mut values = Values::new();
    let (p, r) = (position_sigma, config.rotation_sigma);
    for (k, (camera, velocity)) in cameras.iter().zip(&start.velocities).enumerate() {
        let noise = NoiseModel::Diagonal(DVector::from_vec(vec![p, p, p, r, r, r]));
        graph.add(PriorFactor::new(
            key('x', k),
            Variable::Pose3(*camera),
            noise,
        ));
        values.insert(key('x', k), Variable::Pose3(*camera));
        values.insert(key('v', k), Variable::Point3(Point3::from(*velocity)));
    }
    let (g, a) = (config.gyro_bias_sigma, config.accel_bias_sigma);
    graph.add(PriorFactor::new(
        key('b', BIAS),
        bias.to_variable(),
        NoiseModel::Diagonal(DVector::from_vec(vec![g, g, g, a, a, a])),
    ));
    values.insert(key('b', BIAS), imu[0].bias.to_variable());
    graph.add(GravityLength::new(config.gravity));
    values.insert(key('g', 0), Variable::Point3(Point3::from(start.gravity)));
    if config.estimate_scale {
        values.insert(key('s', 0), Variable::Scalar(start.scale.ln()));
    }
    for (k, imu) in imu.iter().enumerate() {
        graph.add(CameraImuFactor::new(k, imu.clone(), config)?);
    }

    let params = LMParams {
        max_iters: 30,
        tolerance: 1e-7,
        ..LMParams::default()
    };
    let solution = graph
        .optimize_lm(&values, &params)
        .map_err(Error::AlgorithmError)?;
    let scale = scale_of(&solution, config);
    let missing = || Error::AlgorithmError("the IMU initialisation did not converge".into());
    let poses = (0..cameras.len()).map(|k| solution.at_pose3(&key('x', k)));
    let out = ImuInitialization {
        bias: bias_of(&solution, &key('b', BIAS)),
        gravity: velocity_of(&solution, &key('g', 0)),
        scale,
        scale_sigma: if config.estimate_scale {
            graph
                .standard_deviations(&solution, &key('s', 0))
                .ok_or_else(missing)?[0]
        } else {
            0.0
        },
        poses: poses
            .map(|p| p.map(|p| body(p, config, scale)))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(missing)?,
        velocities: (0..cameras.len())
            .map(|k| velocity_of(&solution, &key('v', k)))
            .collect(),
    };
    if graph.total_error(&solution).is_finite() {
        Ok(out)
    } else {
        Err(missing())
    }
}

fn scale_of(values: &Values, config: &ImuInitConfig) -> f64 {
    match values.get(&key('s', 0)) {
        Some(Variable::Scalar(log)) if config.estimate_scale => log.exp(),
        _ => 1.0,
    }
}

/// Holds gravity, a free vector, to its length.
struct GravityLength {
    key: Key,
    length: f64,
    noise: NoiseModel,
}

impl GravityLength {
    fn new(length: f64) -> Self {
        Self {
            key: key('g', 0),
            length,
            noise: NoiseModel::Isotropic(1e-4 * length, 1),
        }
    }
}

impl Factor for GravityLength {
    fn keys(&self) -> &[Key] {
        std::slice::from_ref(&self.key)
    }

    fn dim(&self) -> usize {
        1
    }

    fn error(&self, values: &Values) -> DVector<f64> {
        DVector::from_element(1, velocity_of(values, &self.key).norm() - self.length)
    }

    fn noise_model(&self) -> &NoiseModel {
        &self.noise
    }

    fn jacobians(&self, values: &Values) -> Option<Vec<DMatrix<f64>>> {
        let g = velocity_of(values, &self.key).normalize();
        Some(vec![DMatrix::from_row_slice(1, 3, g.as_slice())])
    }
}

/// The IMU residual between two *camera* poses with an unknown unit of length, and
/// unknown gravity.
struct CameraImuFactor {
    /// Pose and velocity twice, bias, gravity and, if unknown, the scale.
    keys: Vec<Key>,
    imu: PreintegratedImu,
    config: ImuInitConfig,
    noise: NoiseModel,
}

impl CameraImuFactor {
    fn new(k: usize, imu: PreintegratedImu, config: &ImuInitConfig) -> Result<Self> {
        let mut keys = vec![
            key('x', k),
            key('v', k),
            key('x', k + 1),
            key('v', k + 1),
            key('b', BIAS),
            key('g', 0),
        ];
        if config.estimate_scale {
            keys.push(key('s', 0));
        }
        let covariance = DMatrix::from_column_slice(9, 9, imu.covariance.as_slice());
        Ok(Self {
            keys,
            noise: noise_of(covariance)?,
            imu,
            config: config.clone(),
        })
    }

    fn camera<'a>(&self, values: &'a Values, end: usize) -> &'a Isometry3<f64> {
        values
            .at_pose3(&self.keys[2 * end])
            .expect("pose not found")
    }

    fn state(&self, values: &Values, end: usize) -> State {
        let scale = scale_of(values, &self.config);
        State {
            pose: body(self.camera(values, end), &self.config, scale),
            velocity: velocity_of(values, &self.keys[2 * end + 1]),
        }
    }

    /// How a camera pose, and the logarithm of the scale, move the pose of the body.
    fn body_by_camera(&self, values: &Values, end: usize) -> (SMatrix<f64, 6, 6>, Vector3<f64>) {
        let scale = scale_of(values, &self.config);
        let camera = self.camera(values, end);
        let extrinsic = &self.config.body_from_camera;
        let turn = extrinsic.rotation.to_rotation_matrix().into_inner();
        let arm = extrinsic.inverse().translation.vector;
        let mut by_pose = SMatrix::<f64, 6, 6>::zeros();
        by_pose
            .fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&(turn * scale));
        by_pose
            .fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&(-turn * arm.cross_matrix()));
        by_pose.fixed_view_mut::<3, 3>(3, 3).copy_from(&turn);
        let by_scale = turn * (camera.rotation.inverse() * camera.translation.vector) * scale;
        (by_pose, by_scale)
    }
}

impl Factor for CameraImuFactor {
    fn keys(&self) -> &[Key] {
        &self.keys
    }

    fn dim(&self) -> usize {
        9
    }

    fn error(&self, values: &Values) -> DVector<f64> {
        let r: Vector9 = residual(
            &self.imu,
            &self.state(values, 0),
            &self.state(values, 1),
            &bias_of(values, &self.keys[4]),
            &velocity_of(values, &self.keys[5]),
        );
        DVector::from_column_slice(r.as_slice())
    }

    fn noise_model(&self) -> &NoiseModel {
        &self.noise
    }

    fn jacobians(&self, values: &Values) -> Option<Vec<DMatrix<f64>>> {
        let d: Jacobians = jacobians(
            &self.imu,
            &self.state(values, 0),
            &self.state(values, 1),
            &bias_of(values, &self.keys[4]),
            &velocity_of(values, &self.keys[5]),
        );
        let (pose_i, scale_i) = self.body_by_camera(values, 0);
        let (pose_j, scale_j) = self.body_by_camera(values, 1);
        let mut out = vec![
            dynamic(&(d.pose_i * pose_i)),
            dynamic(&d.velocity_i),
            dynamic(&(d.pose_j * pose_j)),
            dynamic(&d.velocity_j),
            dynamic(&d.bias),
            dynamic(&d.gravity),
        ];
        if self.config.estimate_scale {
            let by_scale =
                d.pose_i.fixed_columns::<3>(0) * scale_i + d.pose_j.fixed_columns::<3>(0) * scale_j;
            out.push(dynamic(&by_scale));
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factor_graph::numerical_jacobians;
    use crate::imu::ImuNoise;

    #[test]
    fn camera_factor_jacobians() {
        let noise = ImuNoise::default();
        let mut imu = PreintegratedImu::new(noise, ImuBias::default()).unwrap();
        for k in 0..20 {
            let k = f64::from(k);
            let gyro = Vector3::new(0.4 + 0.1 * k, -0.7, 1.5 - 0.05 * k);
            let accel = Vector3::new(1.0, 9.0 - 0.3 * k, 3.0);
            imu.integrate(gyro, accel, 0.02).unwrap();
        }
        let config = ImuInitConfig {
            body_from_camera: Isometry3::new(
                Vector3::new(0.1, -0.3, 0.2),
                Vector3::new(1.2, 0.3, -0.8),
            ),
            ..ImuInitConfig::default()
        };
        let factor = CameraImuFactor::new(0, imu, &config).unwrap();
        let mut values = Values::new();
        let vector = |x, y, z| Vector3::<f64>::new(x, y, z);
        let first = Isometry3::new(vector(4.0, 1.0, -2.0), vector(0.5, -0.4, 1.0));
        let second = Isometry3::new(vector(4.5, 0.7, -1.0), vector(0.3, -0.9, 1.6));
        values.insert(key('x', 0), Variable::Pose3(first));
        values.insert(key('x', 1), Variable::Pose3(second));
        values.insert(key('v', 0), Variable::Point3(Point3::new(1.0, 2.0, 3.0)));
        values.insert(key('v', 1), Variable::Point3(Point3::new(-1.0, 0.4, 0.7)));
        let bias = ImuBias::new(vector(0.02, -0.03, 0.01), vector(0.1, 0.2, -0.3));
        values.insert(key('b', 0), bias.to_variable());
        values.insert(key('g', 0), Variable::Point3(Point3::new(1.0, -9.0, 3.0)));
        values.insert(key('s', 0), Variable::Scalar(0.6));
        let got = factor.jacobians(&values).unwrap();
        let want = numerical_jacobians(&factor, &values);
        assert_eq!(got.len(), 7);
        for (k, (got, want)) in got.iter().zip(&want).enumerate() {
            let error = (got - want).amax();
            assert!(error < 1e-7, "key {k}: {error:e}\n{got}\n{want}");
        }
    }

    /// Against a dense search over the sphere.
    #[test]
    fn quadratic_minimum_on_a_sphere() {
        let m = Matrix3::new(3.0, 0.5, -0.2, 0.5, 1.0, 0.7, -0.2, 0.7, 2.0);
        let cost = |x: &Vector3<f64>, y: &Vector3<f64>| 0.5 * x.dot(&(m * x)) - y.dot(x);
        // The free minimum of the first is outside, of the second inside the sphere.
        for y in [Vector3::new(30.0, -10.0, 5.0), Vector3::new(0.3, 0.2, -0.1)] {
            let x = quadratic_on_sphere(&m, &y, 2.0).unwrap();
            assert!((x.norm() - 2.0).abs() < 1e-12);
            let mut best = f64::INFINITY;
            for i in 0..=300 {
                for j in 0..600 {
                    let (a, b) = (f64::from(i) * 0.01047198, f64::from(j) * 0.01047198);
                    let p = Vector3::new(a.sin() * b.cos(), a.sin() * b.sin(), a.cos()) * 2.0;
                    best = best.min(cost(&p, &y));
                }
            }
            let got = cost(&x, &y);
            assert!(got <= best && got > best - 1e-2, "{got} against {best}");
        }
    }

    #[test]
    fn two_equal_minima_on_a_sphere_are_no_answer() {
        let m = Matrix3::from_diagonal(&Vector3::new(1.0, 2.0, 3.0));
        for y in [Vector3::zeros(), Vector3::new(0.0, 0.1, 0.1)] {
            assert_eq!(quadratic_on_sphere(&m, &y, 2.0), None);
        }
        assert!(quadratic_on_sphere(&m, &Vector3::new(0.1, 0.1, 0.1), 2.0).is_some());
    }
}
