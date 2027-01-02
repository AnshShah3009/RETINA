//! The inertial part of `cv_native.optimize` (cv-optimize, `imu`).

use cv_optimize::imu::{self, ImuBias, ImuInitConfig, ImuReading};
use nalgebra::{Isometry3, SMatrix, Vector3};
use numpy::{PyArray1, PyArray2, PyArray3};
use pyo3::prelude::*;

use crate::helpers::{
    array1, matrix_to_py, pose, poses_to_py, positive, read, read_finite, rows, run, same_length,
    value_error,
};

/// The bias from a (6,) array, zero without one.
fn read_bias(name: &str, bias: Option<&Bound<'_, PyAny>>) -> PyResult<ImuBias> {
    let Some(bias) = bias else {
        return Ok(ImuBias::default());
    };
    let v = finite(name, bias, "(6,)")?;
    Ok(ImuBias::new(vector(&v[..3]), vector(&v[3..])))
}

pub fn bias_to_py<'py>(py: Python<'py>, bias: &ImuBias) -> Bound<'py, PyArray1<f64>> {
    array1(py, bias.to_variable().to_vector().as_slice().to_vec())
}

fn finite(name: &str, obj: &Bound<'_, PyAny>, shape: &str) -> PyResult<Vec<f64>> {
    Ok(read_finite(name, obj, shape)?.data)
}

/// A finite `(3,)` array.
pub fn vector3(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<Vector3<f64>> {
    Ok(vector(&finite(name, obj, "(3,)")?))
}

fn vector(v: &[f64]) -> Vector3<f64> {
    Vector3::from_column_slice(v)
}

pub fn vector_to_py<'py>(py: Python<'py>, v: &Vector3<f64>) -> Bound<'py, PyArray1<f64>> {
    array1(py, v.as_slice().to_vec())
}

/// Noise of a gyroscope and an accelerometer, as their data sheets give it.
///
/// Args:
///     gyro: white noise of the gyroscope, rad/s/sqrt(Hz).
///     accel: white noise of the accelerometer, m/s^2/sqrt(Hz).
///     gyro_walk: random walk of the gyroscope bias, rad/s^2/sqrt(Hz).
///     accel_walk: random walk of the accelerometer bias, m/s^3/sqrt(Hz).
///     integration: error of the motion between the samples, m/sqrt(s).
///
/// The defaults are those of the EuRoC data set. All must be positive.
///
/// Example:
///     >>> from cv_native import optimize
///     >>> optimize.ImuNoise(accel=0.01).accel
///     0.01
#[pyclass(module = "cv_native.optimize", frozen, get_all)]
pub struct ImuNoise {
    gyro: f64,
    accel: f64,
    gyro_walk: f64,
    accel_walk: f64,
    integration: f64,
}

#[pymethods]
impl ImuNoise {
    #[new]
    #[pyo3(signature = (
        gyro=1.6968e-4, accel=2.0e-3, gyro_walk=1.9393e-5, accel_walk=3.0e-3, integration=1e-5
    ))]
    fn new(
        gyro: f64,
        accel: f64,
        gyro_walk: f64,
        accel_walk: f64,
        integration: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            gyro: positive("gyro", gyro)?,
            accel: positive("accel", accel)?,
            gyro_walk: positive("gyro_walk", gyro_walk)?,
            accel_walk: positive("accel_walk", accel_walk)?,
            integration: positive("integration", integration)?,
        })
    }
}

impl ImuNoise {
    pub fn inner(&self) -> imu::ImuNoise {
        imu::ImuNoise {
            gyro: self.gyro,
            accel: self.accel,
            gyro_walk: self.gyro_walk,
            accel_walk: self.accel_walk,
            integration: self.integration,
        }
    }
}

/// The IMU samples between two keyframes, integrated into one relative motion.
///
/// `preintegrate_imu` makes these, `FactorGraph.add_imu` and `initialize_imu` take them.
/// `rotation`, `velocity` and `position` are the changes in the body frame of the first
/// keyframe, without gravity and without the velocity the body had.
#[pyclass(module = "cv_native.optimize", frozen)]
pub struct PreintegratedImu {
    pub inner: imu::PreintegratedImu,
}

#[pymethods]
impl PreintegratedImu {
    /// Seconds between the two keyframes.
    #[getter]
    fn duration(&self) -> f64 {
        self.inner.duration()
    }

    /// Change of rotation, (3, 3) float64: the body frame at the end, seen from the start.
    #[getter]
    fn rotation<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let rotation = self.inner.delta().rotation.to_rotation_matrix();
        matrix_to_py(py, rotation.matrix())
    }

    /// Change of velocity in m/s, (3,) float64.
    #[getter]
    fn velocity<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vector_to_py(py, &self.inner.delta().velocity)
    }

    /// Change of position in m, (3,) float64.
    #[getter]
    fn position<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vector_to_py(py, &self.inner.delta().position)
    }

    /// The bias it was integrated with, (6,) float64: gyroscope, accelerometer.
    #[getter]
    fn bias<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        bias_to_py(py, self.inner.bias())
    }

    /// Covariance, (15, 15) float64: rotation, velocity, position, change of the gyroscope
    /// bias and of the accelerometer bias.
    #[getter]
    fn covariance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let covariance: SMatrix<f64, 15, 15> = self.inner.covariance();
        matrix_to_py(py, &covariance)
    }

    /// Integrate the same samples again with another bias.
    ///
    /// Args:
    ///     bias: (6,) float64, gyroscope (rad/s) and accelerometer (m/s^2).
    fn with_bias(&self, py: Python<'_>, bias: &Bound<'_, PyAny>) -> PyResult<Self> {
        let bias = read_bias("bias", Some(bias))?;
        let inner = run(py, "PreintegratedImu.with_bias", || {
            Ok(self.inner.with_bias(bias))
        })?;
        Ok(Self { inner })
    }

    /// The same samples with another noise, for example a larger one where errors count that
    /// are not noise, like a wrong scale factor of the sensor.
    ///
    /// Args:
    ///     noise: an ImuNoise.
    fn with_noise(&self, py: Python<'_>, noise: PyRef<'_, ImuNoise>) -> PyResult<Self> {
        let noise = noise.inner();
        let inner = run(py, "PreintegratedImu.with_noise", || {
            Ok(self.inner.with_noise(noise)?)
        })?;
        Ok(Self { inner })
    }

    /// Pose and velocity at the end for those at the start.
    ///
    /// Args:
    ///     pose: world-from-body transform, (4, 4) float64.
    ///     velocity: in the world, (3,) float64.
    ///     gravity: (3,) float64, for example [0, 0, -9.81] when z points up.
    ///     bias: (6,) float64; the bias it was integrated with if missing.
    ///
    /// Returns:
    ///     (pose, velocity) as they came in.
    #[pyo3(signature = (pose, velocity, gravity, bias=None))]
    #[allow(clippy::type_complexity)]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        pose: &Bound<'py, PyAny>,
        velocity: &Bound<'py, PyAny>,
        gravity: &Bound<'py, PyAny>,
        bias: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>)> {
        let pose = crate::helpers::pose("pose", pose)?.into();
        let velocity = vector3("velocity", velocity)?;
        let gravity = vector3("gravity", gravity)?;
        let bias = match bias {
            Some(_) => read_bias("bias", bias)?,
            None => *self.inner.bias(),
        };
        let (pose, velocity) = self.inner.predict(&pose, &velocity, &bias, &gravity);
        Ok((
            matrix_to_py(py, &pose.to_homogeneous())?,
            vector_to_py(py, &velocity),
        ))
    }
}

/// An IMU log from `(N,)` times and two `(N, 3)` arrays.
pub fn read_log(
    times: &Bound<'_, PyAny>,
    gyro: &Bound<'_, PyAny>,
    accel: &Bound<'_, PyAny>,
) -> PyResult<Vec<ImuReading>> {
    let times = finite("times", times, "(N,)")?;
    let gyro = finite("gyro", gyro, "(N, 3)")?;
    let accel = finite("accel", accel, "(N, 3)")?;
    same_length("gyro", gyro.len() / 3, times.len())?;
    same_length("accel", accel.len() / 3, times.len())?;
    if times.windows(2).any(|w| w[0] >= w[1]) {
        return Err(value_error("times", "expected rising times"));
    }
    Ok(times
        .iter()
        .zip(gyro.as_chunks::<3>().0.iter().zip(accel.as_chunks::<3>().0))
        .map(|(&time, (&gyro, &accel))| ImuReading {
            time,
            gyro: gyro.into(),
            accel: accel.into(),
        })
        .collect())
}

/// Integrate an IMU log between keyframes.
///
/// Args:
///     times: rising time of each reading in seconds, (N,) float64.
///     gyro: angular velocity in the body frame, (N, 3) float64, rad/s.
///     accel: specific force in the body frame, (N, 3) float64, m/s^2. At rest it is
///         gravity, pointing up.
///     keyframes: rising times of K keyframes, (K,) float64, within `times`. The readings
///         are interpolated there.
///     noise: an ImuNoise; its defaults if missing.
///     bias: first estimate of the bias, (6,) float64, gyroscope then accelerometer; zero if
///         missing.
///
/// Returns:
///     A list of K - 1 PreintegratedImu, one from each keyframe to the next.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import optimize
///     >>> times = np.arange(101) / 100
///     >>> gyro, accel = np.zeros((101, 3)), np.tile([2.0, 0.0, 9.81], (101, 1))
///     >>> first, second = optimize.preintegrate_imu(times, gyro, accel, np.array([0.0, 0.5, 1.0]))
///     >>> pose, velocity = first.predict(np.eye(4), np.zeros(3), np.array([0, 0, -9.81]))
///     >>> (pose[:3, 3].round(9) + 0.0).tolist(), (velocity.round(9) + 0.0).tolist()
///     ([0.25, 0.0, 0.0], [1.0, 0.0, 0.0])
#[pyfunction]
#[pyo3(signature = (times, gyro, accel, keyframes, noise=None, bias=None))]
fn preintegrate_imu(
    py: Python<'_>,
    times: &Bound<'_, PyAny>,
    gyro: &Bound<'_, PyAny>,
    accel: &Bound<'_, PyAny>,
    keyframes: &Bound<'_, PyAny>,
    noise: Option<PyRef<'_, ImuNoise>>,
    bias: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<PreintegratedImu>> {
    let readings = read_log(times, gyro, accel)?;
    let keyframes = finite("keyframes", keyframes, "(K,)")?;
    if keyframes.len() < 2 || keyframes.windows(2).any(|w| w[0] >= w[1]) {
        return Err(value_error("keyframes", "expected at least 2 rising times"));
    }
    let noise = noise.map(|n| n.inner()).unwrap_or_default();
    let bias = read_bias("bias", bias)?;
    run(py, "preintegrate_imu", || {
        keyframes
            .windows(2)
            .map(|w| {
                let inner = imu::PreintegratedImu::between(noise, bias, &readings, w[0], w[1])?;
                Ok(PreintegratedImu { inner })
            })
            .collect()
    })
}

/// What `initialize_imu` found, in the axes of the camera trajectory and in metres.
#[pyclass(module = "cv_native.optimize", frozen)]
pub struct ImuInitialization {
    inner: imu::ImuInitialization,
}

#[pymethods]
impl ImuInitialization {
    /// Bias, (6,) float64: gyroscope (rad/s), accelerometer (m/s^2).
    #[getter]
    fn bias<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        bias_to_py(py, &self.inner.bias)
    }

    /// Acceleration of a falling body, (3,) float64.
    #[getter]
    fn gravity<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vector_to_py(py, &self.inner.gravity)
    }

    /// Metres per unit of the camera positions.
    #[getter]
    fn scale(&self) -> f64 {
        self.inner.scale
    }

    /// Relative standard deviation of the scale; 0 when it was not estimated. Above some
    /// percent, a longer trajectory with more acceleration is needed.
    #[getter]
    fn scale_sigma(&self) -> f64 {
        self.inner.scale_sigma
    }

    /// World-from-body transforms of the K keyframes in metres, (K, 4, 4) float64.
    #[getter]
    fn poses<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        poses_to_py(py, self.inner.poses.iter().map(|p| p.to_homogeneous()))
    }

    /// Velocities of the body at the K keyframes, (K, 3) float64.
    #[getter]
    fn velocities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        rows(py, self.inner.velocities.iter().map(|&v| v.into()))
    }
}

/// Find the biases, gravity, velocities and scale from camera poses and an IMU.
///
/// This gives `FactorGraph.add_imu` the first estimate it needs.
///
/// Args:
///     cameras: world-from-camera transforms of K keyframes, (K, 4, 4) float64, in any world
///         frame. At least 3, or 4 with an unknown scale; 10 over some seconds are good.
///     imu: the K - 1 results of `preintegrate_imu` between them. The bias they were
///         integrated with is the first estimate.
///     body_from_camera: pose of the camera in the IMU frame, (4, 4) float64; the identity if
///         missing.
///     gravity: its length, m/s^2.
///     estimate_scale: the unit of the camera positions is unknown, as with one camera.
///     rotation_sigma: standard deviation of the camera rotations, radians.
///     position_sigma: standard deviation of the camera positions in their unit; 1 % of the
///         median distance between two keyframes if missing.
///     gyro_bias_sigma: expected error of the gyroscope bias in `imu`, rad/s.
///     accel_bias_sigma: expected error of the accelerometer bias in `imu`, m/s^2.
///
/// Returns:
///     An ImuInitialization. See its `scale_sigma` for how well the motion shows the scale.
///
/// Raises:
///     RuntimeError: the motion does not determine the result.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import optimize
///     >>> t = np.arange(401) / 200
///     >>> accel = np.stack([-4 * np.sin(2 * t), 0 * t, 9.81 - np.cos(t)], axis=1)
///     >>> keyframes = np.arange(9) / 4
///     >>> imu = optimize.preintegrate_imu(t, np.zeros((401, 3)), accel, keyframes)
///     >>> cameras = np.tile(np.eye(4), (9, 1, 1))
///     >>> cameras[:, 0, 3] = 2 * np.sin(2 * keyframes)  # in units of half a metre
///     >>> cameras[:, 2, 3] = 2 * np.cos(keyframes)
///     >>> found = optimize.initialize_imu(cameras, imu)
///     >>> round(found.scale, 3), (found.gravity.round(1) + 0.0).tolist()
///     (0.5, [0.0, 0.0, -9.8])
#[pyfunction]
#[pyo3(signature = (
    cameras, imu, body_from_camera=None, gravity=9.81, estimate_scale=true, rotation_sigma=1e-3,
    position_sigma=None, gyro_bias_sigma=0.1, accel_bias_sigma=0.1
))]
#[allow(clippy::too_many_arguments)]
fn initialize_imu(
    py: Python<'_>,
    cameras: &Bound<'_, PyAny>,
    imu: Vec<PyRef<'_, PreintegratedImu>>,
    body_from_camera: Option<&Bound<'_, PyAny>>,
    gravity: f64,
    estimate_scale: bool,
    rotation_sigma: f64,
    position_sigma: Option<f64>,
    gyro_bias_sigma: f64,
    accel_bias_sigma: f64,
) -> PyResult<ImuInitialization> {
    read::<f64>("cameras", cameras, "(K, 4, 4)")?;
    let cameras = cameras
        .try_iter()?
        .enumerate()
        .map(|(k, c)| Ok(pose(&format!("cameras[{k}]"), &c?)?.into()))
        .collect::<PyResult<Vec<Isometry3<f64>>>>()?;
    let measurements: Vec<_> = imu.iter().map(|m| m.inner.clone()).collect();
    let config = ImuInitConfig {
        body_from_camera: match body_from_camera {
            Some(p) => pose("body_from_camera", p)?.into(),
            None => Isometry3::identity(),
        },
        gravity: positive("gravity", gravity)?,
        estimate_scale,
        rotation_sigma: positive("rotation_sigma", rotation_sigma)?,
        position_sigma: position_sigma
            .map(|s| positive("position_sigma", s))
            .transpose()?,
        gyro_bias_sigma: positive("gyro_bias_sigma", gyro_bias_sigma)?,
        accel_bias_sigma: positive("accel_bias_sigma", accel_bias_sigma)?,
    };
    let inner = run(py, "initialize_imu", || {
        Ok(imu::initialize_imu(&cameras, &measurements, &config)?)
    })?;
    Ok(ImuInitialization { inner })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ImuNoise>()?;
    m.add_class::<PreintegratedImu>()?;
    m.add_class::<ImuInitialization>()?;
    crate::functions!(m, preintegrate_imu, initialize_imu);
    Ok(())
}
