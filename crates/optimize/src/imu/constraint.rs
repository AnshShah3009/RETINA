//! The inertial measurement between two states, for solvers with a layout of their own.

use super::factor::{self, State, residual};
use super::{ImuBias, PreintegratedImu};
use cv_core::{Error, Result};
use nalgebra::{Isometry3, SMatrix, SVector, Translation3, UnitQuaternion, Vector3};

/// Pose, velocity and bias of an IMU at one instant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuState {
    /// World from body.
    pub pose: Isometry3<f64>,
    /// In the world, m/s.
    pub velocity: Vector3<f64>,
    pub bias: ImuBias,
}

impl ImuState {
    /// The state after a small step: translation and rotation in the frame of the body,
    /// velocity in the world, gyroscope and accelerometer bias, 3 elements each.
    pub fn retract(&self, step: &SVector<f64, 15>) -> Self {
        let part = |i: usize| step.fixed_rows::<3>(i).into_owned();
        let moved = Isometry3::from_parts(
            Translation3::from(part(0)),
            UnitQuaternion::from_scaled_axis(part(3)),
        );
        let mut pose = self.pose * moved;
        pose.rotation.renormalize();
        Self {
            pose,
            velocity: self.velocity + part(6),
            bias: ImuBias::new(self.bias.gyro + part(9), self.bias.accel + part(12)),
        }
    }
}

/// What a [`PreintegratedImu`] says about the states at its two ends.
///
/// The same as a [`CombinedImuFactor`](super::CombinedImuFactor) in matrices of a fixed
/// size, for a bundle adjustment or a filter that does not use a
/// [`FactorGraph`](crate::factor_graph::FactorGraph).
///
/// ```
/// use cv_optimize::imu::{ImuBias, ImuConstraint, ImuNoise, ImuState, PreintegratedImu};
/// use nalgebra::{Isometry3, Vector3};
///
/// // From rest, 1 s with 2 m/s² along x.
/// let (bias, gravity) = (ImuBias::default(), Vector3::new(0.0, 0.0, -9.81));
/// let mut imu = PreintegratedImu::new(ImuNoise::default(), bias)?;
/// for _ in 0..200 {
///     imu.integrate(Vector3::zeros(), Vector3::new(2.0, 0.0, 9.81), 0.005)?;
/// }
/// let start = ImuState { pose: Isometry3::identity(), velocity: Vector3::zeros(), bias };
/// let constraint = ImuConstraint::new(&imu, gravity)?;
/// let end = constraint.predict(&start);
/// assert!((end.pose.translation.vector - Vector3::x()).norm() < 1e-9);
/// assert!(constraint.error(&start, &end).norm() < 1e-6);
/// # Ok::<(), cv_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct ImuConstraint<'a> {
    imu: &'a PreintegratedImu,
    gravity: Vector3<f64>,
    /// Turns a residual into one with unit covariance.
    whiten: SMatrix<f64, 15, 15>,
}

/// [`ImuConstraint::error`] and its derivatives for the steps of [`ImuState::retract`].
#[derive(Debug, Clone)]
pub struct LinearImu {
    pub error: SVector<f64, 15>,
    pub first: SMatrix<f64, 15, 15>,
    pub second: SMatrix<f64, 15, 15>,
}

impl<'a> ImuConstraint<'a> {
    /// An error when `imu` has no samples.
    pub fn new(imu: &'a PreintegratedImu, gravity: Vector3<f64>) -> Result<Self> {
        let whiten = imu
            .covariance()
            .cholesky()
            .and_then(|c| c.l().try_inverse());
        let singular = || {
            Error::InvalidInput(
                "the covariance of the IMU measurement is singular: it has no samples, or its \
                 noise parameters differ by too many orders of magnitude"
                    .into(),
            )
        };
        Ok(Self {
            imu,
            gravity,
            whiten: whiten.ok_or_else(singular)?,
        })
    }

    /// The state at the end for one at the start.
    pub fn predict(&self, first: &ImuState) -> ImuState {
        let (pose, velocity) =
            self.imu
                .predict(&first.pose, &first.velocity, &first.bias, &self.gravity);
        ImuState {
            pose,
            velocity,
            bias: first.bias,
        }
    }

    /// How far two states are from the measurement, in standard deviations.
    pub fn error(&self, first: &ImuState, second: &ImuState) -> SVector<f64, 15> {
        let motion = residual(
            self.imu,
            &State::of(first),
            &State::of(second),
            &first.bias,
            &self.gravity,
        );
        let mut r = SVector::<f64, 15>::zeros();
        r.fixed_rows_mut::<9>(0).copy_from(&motion);
        r.fixed_rows_mut::<6>(9)
            .copy_from(&(second.bias.vector() - first.bias.vector()));
        self.whiten * r
    }

    pub fn linearize(&self, first: &ImuState, second: &ImuState) -> LinearImu {
        let (i, j) = (State::of(first), State::of(second));
        let d = factor::jacobians(self.imu, &i, &j, &first.bias, &self.gravity);
        let mut by_first = SMatrix::<f64, 15, 15>::zeros();
        by_first.fixed_view_mut::<9, 6>(0, 0).copy_from(&d.pose_i);
        by_first
            .fixed_view_mut::<9, 3>(0, 6)
            .copy_from(&d.velocity_i);
        by_first.fixed_view_mut::<9, 6>(0, 9).copy_from(&d.bias);
        let mut by_second = SMatrix::<f64, 15, 15>::zeros();
        by_second.fixed_view_mut::<9, 6>(0, 0).copy_from(&d.pose_j);
        by_second
            .fixed_view_mut::<9, 3>(0, 6)
            .copy_from(&d.velocity_j);
        for k in 9..15 {
            by_first[(k, k)] = -1.0;
            by_second[(k, k)] = 1.0;
        }
        LinearImu {
            error: self.error(first, second),
            first: self.whiten * by_first,
            second: self.whiten * by_second,
        }
    }
}

impl State {
    fn of(state: &ImuState) -> Self {
        Self {
            pose: state.pose,
            velocity: state.velocity,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imu::ImuNoise;

    fn measured() -> (PreintegratedImu, ImuState) {
        let bias = ImuBias::new(
            Vector3::new(0.01, -0.02, 0.03),
            Vector3::new(0.1, 0.05, -0.1),
        );
        let mut imu = PreintegratedImu::new(ImuNoise::default(), bias).unwrap();
        for k in 0..60 {
            let t = f64::from(k) * 0.005;
            let gyro = Vector3::new(0.5 * t.sin(), 1.0, -0.7 + t);
            imu.integrate(gyro, Vector3::new(1.0 - t, 2.0 * t, 9.0), 0.005)
                .unwrap();
        }
        let start = ImuState {
            pose: Isometry3::new(Vector3::new(1.0, 2.0, 3.0), Vector3::new(0.3, -0.5, 0.8)),
            velocity: Vector3::new(0.4, -1.0, 0.2),
            bias: ImuBias::new(bias.gyro * 1.1, bias.accel * 0.9),
        };
        (imu, start)
    }

    #[test]
    fn derivatives_match_finite_differences() {
        let (imu, first) = measured();
        let constraint = ImuConstraint::new(&imu, Vector3::new(0.1, 0.2, -9.8)).unwrap();
        let mut off = SVector::<f64, 15>::zeros();
        for (k, v) in off.iter_mut().enumerate() {
            *v = 1e-3 * (k as f64 - 7.0);
        }
        let second = constraint.predict(&first).retract(&off);
        let linear = constraint.linearize(&first, &second);
        assert_eq!(linear.error, constraint.error(&first, &second));
        for k in 0..15 {
            let h = 1e-6;
            let mut step = SVector::<f64, 15>::zeros();
            step[k] = h;
            let (ahead, back) = (first.retract(&step), first.retract(&-step));
            let of_first =
                (constraint.error(&ahead, &second) - constraint.error(&back, &second)) / (2.0 * h);
            let (ahead, back) = (second.retract(&step), second.retract(&-step));
            let of_second =
                (constraint.error(&first, &ahead) - constraint.error(&first, &back)) / (2.0 * h);
            for (numeric, column) in [
                (of_first, linear.first.column(k)),
                (of_second, linear.second.column(k)),
            ] {
                let error = (numeric - column).norm() / column.norm().max(1.0);
                assert!(error < 1e-5, "column {k}: {error}");
            }
        }
    }

    #[test]
    fn the_error_has_unit_covariance_like_the_factor() {
        let (imu, first) = measured();
        let gravity = Vector3::new(0.0, 0.0, -9.81);
        let constraint = ImuConstraint::new(&imu, gravity).unwrap();
        let mut off = SVector::<f64, 15>::zeros();
        off.fill(1e-3);
        let second = constraint.predict(&first).retract(&off);
        let covariance = imu.covariance();
        let whitened = constraint.whiten * covariance * constraint.whiten.transpose();
        assert!((whitened - SMatrix::identity()).norm() < 1e-8);
        assert!(constraint.error(&first, &second).norm() > 1.0);
    }

    #[test]
    fn no_samples_are_refused() {
        let imu = PreintegratedImu::new(ImuNoise::default(), ImuBias::default()).unwrap();
        assert!(ImuConstraint::new(&imu, Vector3::zeros()).is_err());
    }
}
