//! Inertial measurements between two instants, as one relative motion.
//!
//! A gyroscope and an accelerometer give hundreds of samples a second, a camera a
//! few keyframes. [`PreintegratedImu`] sums the samples between two keyframes into
//! a rotation, a velocity and a position change that do not depend on where the
//! body was, how fast it moved, or on gravity, so an optimiser may move the
//! keyframes without integrating again (Forster, Carlone, Dellaert, Scaramuzza:
//! "On-Manifold Preintegration for Real-Time Visual-Inertial Odometry", T-RO 2017).
//! It carries the 15x15 covariance of the result, with the drift of the biases,
//! and the derivatives with respect to the biases.
//!
//! - [`CombinedImuFactor`] joins two keyframes with a bias each,
//!   [`ImuFactor`] two keyframes with one bias, and [`bias_walk_factor`] two biases.
//! - [`ImuConstraint`] is the first of these for solvers without a factor graph.
//! - [`initialize_imu`] finds the gyroscope bias, gravity, the velocities and the
//!   scale of a camera trajectory, which the factors need as a first estimate.
//!
//! # Conventions
//!
//! - A pose is world from body, a [`Pose3`](crate::factor_graph::Variable::Pose3).
//!   The body is the IMU. A velocity is in the world, a variable with 3 elements.
//! - A bias is a [`Vector`](crate::factor_graph::Variable::Vector) of 6 elements,
//!   gyroscope first. It is subtracted from a measurement.
//! - Gravity is the acceleration of a falling body in the world, `(0, 0, -9.81)`
//!   when z points up. An accelerometer at rest measures its opposite.
//! - Residuals and covariances have the order rotation, velocity, position,
//!   gyroscope bias, accelerometer bias.
//!
//! # Integration within a sample
//!
//! Gyroscope and accelerometer are taken as constant in the body frame during a
//! sample, and the motion that follows is integrated exactly, also when the body
//! turns. Forster's sums hold the direction of the acceleration in the *world*
//! for a sample, which costs an error of first order in the sample period.
//!
//! # Example
//!
//! ```
//! use cv_optimize::imu::{ImuBias, ImuNoise, PreintegratedImu};
//! use nalgebra::{Isometry3, Vector3};
//!
//! // A body at rest measures gravity upwards.
//! let mut imu = PreintegratedImu::new(ImuNoise::default(), ImuBias::default())?;
//! for _ in 0..100 {
//!     imu.integrate(Vector3::zeros(), Vector3::new(0.0, 0.0, 9.81), 0.01)?;
//! }
//! let start = Isometry3::translation(1.0, 2.0, 3.0);
//! let gravity = Vector3::new(0.0, 0.0, -9.81);
//! let (pose, velocity) = imu.predict(&start, &Vector3::zeros(), &ImuBias::default(), &gravity);
//! assert!((pose.translation.vector - start.translation.vector).norm() < 1e-9);
//! assert!(velocity.norm() < 1e-9);
//! # Ok::<(), cv_core::Error>(())
//! ```

mod constraint;
mod factor;
mod init;
mod so3;

pub use constraint::{ImuConstraint, ImuState, LinearImu};
pub use factor::{CombinedImuFactor, ImuFactor, bias_walk_factor};
pub use init::{ImuInitConfig, ImuInitialization, initialize_imu};

use crate::factor_graph::Variable;
use cv_core::{Error, Result};
use nalgebra::{
    DVector, Isometry3, Matrix3, SMatrix, SVector, Translation3, UnitQuaternion, Vector3,
};
use so3::{TurnIntegrals, right_jacobian};

type Matrix9 = SMatrix<f64, 9, 9>;
type Matrix9x6 = SMatrix<f64, 9, 6>;
type Vector6 = SVector<f64, 6>;

/// Noise of an IMU as its data sheet gives it, per square root of a hertz.
///
/// All five must be positive. The default is the ADIS16448 of the EuRoC data set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuNoise {
    /// White noise of the gyroscope in rad/s/√Hz.
    pub gyro: f64,
    /// White noise of the accelerometer in m/s²/√Hz.
    pub accel: f64,
    /// Random walk of the gyroscope bias in rad/s²/√Hz.
    pub gyro_walk: f64,
    /// Random walk of the accelerometer bias in m/s³/√Hz.
    pub accel_walk: f64,
    /// Error of the integration itself in m/√s, for motion between the samples.
    pub integration: f64,
}

impl Default for ImuNoise {
    fn default() -> Self {
        Self {
            gyro: 1.6968e-4,
            accel: 2.0e-3,
            gyro_walk: 1.9393e-5,
            accel_walk: 3.0e-3,
            integration: 1e-5,
        }
    }
}

impl ImuNoise {
    fn validate(&self) -> Result<()> {
        let fields = [
            ("gyro", self.gyro),
            ("accel", self.accel),
            ("gyro_walk", self.gyro_walk),
            ("accel_walk", self.accel_walk),
            ("integration", self.integration),
        ];
        for (name, value) in fields {
            if !(value > 0.0 && value.is_finite()) {
                return Err(Error::InvalidInput(format!(
                    "IMU noise `{name}` must be a positive number, got {value}"
                )));
            }
        }
        Ok(())
    }
}

/// Constant offsets of the gyroscope (rad/s) and the accelerometer (m/s²).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ImuBias {
    pub gyro: Vector3<f64>,
    pub accel: Vector3<f64>,
}

impl ImuBias {
    pub fn new(gyro: Vector3<f64>, accel: Vector3<f64>) -> Self {
        Self { gyro, accel }
    }

    /// The variable of a factor graph that holds this bias.
    pub fn to_variable(&self) -> Variable {
        Variable::Vector(DVector::from_column_slice(self.vector().as_slice()))
    }

    /// The bias in a variable with 6 elements, `None` for any other.
    pub fn from_variable(variable: &Variable) -> Option<Self> {
        match variable {
            Variable::Vector(v) if v.len() == 6 => Some(Self::from_slice(v.as_slice())),
            _ => None,
        }
    }

    fn from_slice(v: &[f64]) -> Self {
        Self::new(
            Vector3::from_column_slice(&v[..3]),
            Vector3::from_column_slice(&v[3..6]),
        )
    }

    fn vector(&self) -> Vector6 {
        let (g, a) = (self.gyro, self.accel);
        Vector6::new(g.x, g.y, g.z, a.x, a.y, a.z)
    }
}

/// One line of an IMU log.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuReading {
    /// Time in seconds.
    pub time: f64,
    /// Angular velocity in the body frame, rad/s.
    pub gyro: Vector3<f64>,
    /// Acceleration without gravity (specific force) in the body frame, m/s².
    pub accel: Vector3<f64>,
}

#[derive(Debug, Clone, Copy)]
struct Sample {
    gyro: Vector3<f64>,
    accel: Vector3<f64>,
    dt: f64,
}

/// Change of rotation, velocity and position in the frame of the first body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuDelta {
    pub rotation: UnitQuaternion<f64>,
    pub velocity: Vector3<f64>,
    pub position: Vector3<f64>,
}

/// The samples between two instants, integrated into one relative motion.
///
/// The [module documentation](self) has the conventions and an example.
#[derive(Debug, Clone)]
pub struct PreintegratedImu {
    noise: ImuNoise,
    bias: ImuBias,
    samples: Vec<Sample>,
    duration: f64,
    delta: ImuDelta,
    /// Derivative of the delta with respect to the bias (gyroscope, accelerometer).
    bias_jacobian: Matrix9x6,
    /// Covariance of the delta, and its covariance with the two biases at the end.
    /// The covariance of these is `duration` times the squared random walks.
    covariance: Matrix9,
    bias_covariance: Matrix9x6,
}

impl PreintegratedImu {
    /// Nothing measured yet. `bias` is the best estimate at hand.
    pub fn new(noise: ImuNoise, bias: ImuBias) -> Result<Self> {
        noise.validate()?;
        if !bias.vector().iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidInput("the IMU bias must be finite".into()));
        }
        Ok(Self::empty(noise, bias))
    }

    fn empty(noise: ImuNoise, bias: ImuBias) -> Self {
        Self {
            noise,
            bias,
            samples: Vec::new(),
            duration: 0.0,
            delta: ImuDelta {
                rotation: UnitQuaternion::identity(),
                velocity: Vector3::zeros(),
                position: Vector3::zeros(),
            },
            bias_jacobian: Matrix9x6::zeros(),
            covariance: Matrix9::zeros(),
            bias_covariance: Matrix9x6::zeros(),
        }
    }

    /// Integrate a log from `start` to `end`, two times in seconds.
    ///
    /// The readings must be in order of time and reach from `start` or earlier to
    /// `end` or later. The measurement is interpolated between two readings, so
    /// neither time has to fall on one.
    ///
    /// ```
    /// use cv_optimize::imu::{ImuBias, ImuNoise, ImuReading, PreintegratedImu};
    /// use nalgebra::Vector3;
    ///
    /// // The acceleration grows as `t`, so the velocity after 1 s is 1/2.
    /// let log: Vec<ImuReading> = (0..=20)
    ///     .map(|i| f64::from(i) * 0.05)
    ///     .map(|time| ImuReading { time, gyro: Vector3::zeros(), accel: Vector3::x() * time })
    ///     .collect();
    /// let (noise, bias) = (ImuNoise::default(), ImuBias::default());
    /// let imu = PreintegratedImu::between(noise, bias, &log, 0.01, 0.99)?;
    /// assert!((imu.delta().velocity.x - (0.99 * 0.99 - 0.01 * 0.01) / 2.0).abs() < 1e-12);
    /// # Ok::<(), cv_core::Error>(())
    /// ```
    pub fn between(
        noise: ImuNoise,
        bias: ImuBias,
        readings: &[ImuReading],
        start: f64,
        end: f64,
    ) -> Result<Self> {
        let mut out = Self::new(noise, bias)?;
        if start >= end || start.is_nan() || end.is_nan() {
            return Err(Error::InvalidInput(format!(
                "the start {start} must be before the end {end}"
            )));
        }
        let covered =
            |first: &ImuReading, last: &ImuReading| first.time <= start && end <= last.time;
        if !matches!(readings, [first, .., last] if covered(first, last)) {
            return Err(Error::InvalidInput(format!(
                "the IMU readings do not cover the time from {start} to {end}"
            )));
        }
        // The last reading at or before `start`, and the first at or after `end`.
        let from = readings.partition_point(|r| r.time <= start).max(1) - 1;
        let to = readings.partition_point(|r| r.time < end);
        if from >= to || to >= readings.len() {
            return Err(Error::InvalidInput(
                "the times of the IMU readings must increase".into(),
            ));
        }
        out.samples.reserve(to - from);
        for pair in readings[from..=to].windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            let period = b.time - a.time;
            if period <= 0.0 || period.is_nan() {
                return Err(Error::InvalidInput(format!(
                    "the times of the IMU readings must increase, got {} after {}",
                    b.time, a.time
                )));
            }
            let (t0, t1) = (a.time.max(start), b.time.min(end));
            let middle = (0.5 * (t0 + t1) - a.time) / period;
            let gyro = a.gyro.lerp(&b.gyro, middle);
            let accel = a.accel.lerp(&b.accel, middle);
            out.integrate(gyro, accel, t1 - t0)?;
        }
        Ok(out)
    }

    /// Add a sample: angular velocity (rad/s) and specific force (m/s²) in the body
    /// frame, which hold for `dt` seconds.
    pub fn integrate(&mut self, gyro: Vector3<f64>, accel: Vector3<f64>, dt: f64) -> Result<()> {
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "the duration of an IMU sample must be positive, got {dt}"
            )));
        }
        if !gyro.iter().chain(accel.iter()).all(|v| v.is_finite()) {
            return Err(Error::InvalidInput("an IMU sample must be finite".into()));
        }
        self.add(Sample { gyro, accel, dt });
        Ok(())
    }

    fn add(&mut self, sample: Sample) {
        let dt = sample.dt;
        let accel = sample.accel - self.bias.accel;
        let turn = (sample.gyro - self.bias.gyro) * dt;
        let step = TurnIntegrals::new(&turn, &accel);
        let before = self.delta.rotation.to_rotation_matrix().into_inner();
        let (once, twice) = (before * step.once * dt, before * step.twice * (dt * dt));

        // How an error of the state before, and one of the sample, moves the state after.
        let turned = UnitQuaternion::from_scaled_axis(turn);
        let mut state = Matrix9::identity();
        let mut set =
            |row, col, m: Matrix3<f64>| state.fixed_view_mut::<3, 3>(row, col).copy_from(&m);
        set(0, 0, turned.inverse().to_rotation_matrix().into_inner());
        set(3, 0, -before * (step.once * accel * dt).cross_matrix());
        set(
            6,
            0,
            -before * (step.twice * accel * (dt * dt)).cross_matrix(),
        );
        set(6, 3, Matrix3::from_diagonal_element(dt));
        let mut input = Matrix9x6::zeros();
        let mut set =
            |row, col, m: Matrix3<f64>| input.fixed_view_mut::<3, 3>(row, col).copy_from(&m);
        set(0, 0, right_jacobian(&turn) * dt);
        set(3, 0, before * step.once_by_phi * (dt * dt));
        set(6, 0, before * step.twice_by_phi * (dt * dt * dt));
        set(3, 3, once);
        set(6, 3, twice);

        self.propagate_covariance(&state, &input, dt);
        self.bias_jacobian = state * self.bias_jacobian - input;
        self.delta.position += self.delta.velocity * dt + twice * accel;
        self.delta.velocity += once * accel;
        self.delta.rotation =
            UnitQuaternion::new_normalize((self.delta.rotation * turned).into_inner());
        self.duration += dt;
        self.samples.push(sample);
    }

    /// A sample is too large by the walk of the bias since the start, and by white
    /// noise of variance `σ² / dt`. Both enter with a minus sign, since the
    /// residual is the true motion against the integrated one.
    fn propagate_covariance(&mut self, state: &Matrix9, input: &Matrix9x6, dt: f64) {
        let walk = self.walk_variance();
        let white = self.per_axis(self.noise.gyro.powi(2) / dt, self.noise.accel.powi(2) / dt);
        let moved = state * self.bias_covariance;
        let cross = moved * input.transpose();
        self.covariance = state * self.covariance * state.transpose()
            + scale_columns(input, &(white + walk)) * input.transpose()
            - cross
            - cross.transpose();
        for i in 6..9 {
            self.covariance[(i, i)] += self.noise.integration.powi(2) * dt;
        }
        self.bias_covariance = moved - scale_columns(input, &walk);
    }

    fn per_axis(&self, gyro: f64, accel: f64) -> Vector6 {
        Vector6::new(gyro, gyro, gyro, accel, accel, accel)
    }

    /// Variance that the biases gained since the start.
    fn walk_variance(&self) -> Vector6 {
        let n = &self.noise;
        self.per_axis(n.gyro_walk.powi(2), n.accel_walk.powi(2)) * self.duration
    }

    /// The same samples with another bias.
    ///
    /// The factors correct for a change of the bias to first order. When an
    /// optimiser moves it far, more than about 0.01 rad/s or 0.1 m/s², integrating
    /// again is more accurate.
    pub fn with_bias(&self, bias: ImuBias) -> Self {
        let mut out = Self::empty(self.noise, bias);
        out.samples.reserve(self.samples.len());
        for &sample in &self.samples {
            out.add(sample);
        }
        out
    }

    /// The same samples with another noise, for example a larger one where errors that are not
    /// noise count: a scale factor of the sensor, or axes that are not quite at right angles.
    ///
    /// # Errors
    /// If a number of `noise` is not positive.
    pub fn with_noise(&self, noise: ImuNoise) -> Result<Self> {
        noise.validate()?;
        let mut out = Self::empty(noise, self.bias);
        out.samples.reserve(self.samples.len());
        for &sample in &self.samples {
            out.add(sample);
        }
        Ok(out)
    }

    /// This measurement and then `next`, which begins where this one ends, as one. The bias
    /// is that of this one.
    ///
    /// ```
    /// # use cv_optimize::imu::{ImuBias, ImuNoise, PreintegratedImu};
    /// # use nalgebra::Vector3;
    /// let mut half = PreintegratedImu::new(ImuNoise::default(), ImuBias::default())?;
    /// half.integrate(Vector3::zeros(), Vector3::x(), 0.5)?;
    /// let whole = half.followed_by(&half);
    /// assert!((whole.delta().position.x - 0.5).abs() < 1e-12);
    /// # Ok::<(), cv_core::Error>(())
    /// ```
    pub fn followed_by(&self, next: &Self) -> Self {
        let mut out = self.clone();
        out.samples.reserve(next.samples.len());
        for &sample in &next.samples {
            out.add(sample);
        }
        out
    }

    /// Seconds from the first to the last instant.
    pub fn duration(&self) -> f64 {
        self.duration
    }

    /// Number of integrated samples.
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Bias that the samples were integrated with.
    pub fn bias(&self) -> &ImuBias {
        &self.bias
    }

    /// Motion for the bias that the samples were integrated with.
    pub fn delta(&self) -> &ImuDelta {
        &self.delta
    }

    /// Motion for another bias, to first order in its change.
    pub fn corrected(&self, bias: &ImuBias) -> ImuDelta {
        let change = self.bias_jacobian * (bias.vector() - self.bias.vector());
        let part = |i: usize| change.fixed_rows::<3>(i).into_owned();
        ImuDelta {
            rotation: self.delta.rotation * UnitQuaternion::from_scaled_axis(part(0)),
            velocity: self.delta.velocity + part(3),
            position: self.delta.position + part(6),
        }
    }

    /// Covariance of the residual of [`CombinedImuFactor`]: rotation, velocity,
    /// position, and the change of the gyroscope and of the accelerometer bias.
    pub fn covariance(&self) -> SMatrix<f64, 15, 15> {
        let mut out = SMatrix::<f64, 15, 15>::zeros();
        out.fixed_view_mut::<9, 9>(0, 0).copy_from(&self.covariance);
        out.fixed_view_mut::<9, 6>(0, 9)
            .copy_from(&self.bias_covariance);
        out.fixed_view_mut::<6, 9>(9, 0)
            .copy_from(&self.bias_covariance.transpose());
        for (i, variance) in self.walk_variance().iter().enumerate() {
            out[(9 + i, 9 + i)] = *variance;
        }
        out
    }

    /// Pose and velocity at the end for those at the start.
    pub fn predict(
        &self,
        pose: &Isometry3<f64>,
        velocity: &Vector3<f64>,
        bias: &ImuBias,
        gravity: &Vector3<f64>,
    ) -> (Isometry3<f64>, Vector3<f64>) {
        let (d, t) = (self.corrected(bias), self.duration);
        let position = pose.translation.vector
            + velocity * t
            + gravity * (0.5 * t * t)
            + pose.rotation * d.position;
        (
            Isometry3::from_parts(Translation3::from(position), pose.rotation * d.rotation),
            velocity + gravity * t + pose.rotation * d.velocity,
        )
    }
}

fn scale_columns(m: &Matrix9x6, factors: &Vector6) -> Matrix9x6 {
    let mut out = *m;
    for (mut column, f) in out.column_iter_mut().zip(factors.iter()) {
        column *= *f;
    }
    out
}
