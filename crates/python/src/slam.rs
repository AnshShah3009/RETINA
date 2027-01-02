//! `cv_native.slam`: visual SLAM (cv-slam).

use std::sync::{Mutex, PoisonError};

use cv_core::CameraIntrinsics;
use numpy::{PyArray1, PyArray2, PyArray3};
use pyo3::prelude::*;

use crate::errors::{Error, Result};
use crate::helpers::{
    Gray, index_array, lens, matrix_to_py, pinhole, pose, poses_to_py, positive, read, require,
    run, run_locked, size as checked_size, value_error,
};
use crate::imu::{ImuNoise, bias_to_py, read_log, vector_to_py};
use crate::runtime;

/// What the getters report.
#[derive(Debug, Clone, Copy, Default)]
struct Counts {
    loops: usize,
    points: usize,
    keyframes: usize,
}

impl Counts {
    fn of(slam: &cv_slam::Slam) -> Self {
        let closer = slam.loop_closer.as_ref();
        Self {
            loops: closer.map_or(0, |closer| closer.closures.len()),
            points: slam.map.points.len(),
            keyframes: slam.map.keyframes.len(),
        }
    }
}

/// Tracks a camera through a sequence of gray images, with or without depth.
///
/// Args:
///     size: (width, height) of the images.
///     camera_matrix: (3, 3) float64 pinhole matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
///     dist_coeffs: distortion of the lens, if the images show it: float64, in OpenCV's order,
///         4, 5, 8, 12 or 14 of them (k1, k2, p1, p2, k3, ...). The images need not be
///         undistorted then. Stereo pairs are rectified and have none.
///     fisheye: `dist_coeffs` are the four of OpenCV's `fisheye` model.
///
/// Without depth or an IMU (`set_imu`) the map has no known scale: its unit is arbitrary. The first
/// depth image that fits makes it metric, with all that `trajectory` returns; poses returned before that stay in
/// the old unit. With depth, a tracker made while `runtime.set_device` selects a GPU also aligns
/// each depth image with the last one there, which refines the returned pose; everything else
/// runs on the CPU.
///
/// Several threads may use one tracker. Their calls take turns, except for `num_map_points`,
/// `num_keyframes` and `num_loops`, which give the state after the last frame at once. A process
/// made with `fork()` cannot go on with a tracker of its parent, and gets a RuntimeError.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import slam
///     >>> K = np.array([[525.0, 0, 319.5], [0, 525.0, 239.5], [0, 0, 1]])
///     >>> slam.Slam((640, 480), K).num_map_points
///     0
#[pyclass(module = "cv_native.slam", frozen)]
pub struct Slam {
    inner: Mutex<cv_slam::Slam>,
    /// Apart from `inner`, so that a viewer need not wait for the end of a frame.
    counts: Mutex<Counts>,
    /// The process that the threads of its loop closer are in.
    process: u32,
    width: u32,
    height: u32,
}

#[pymethods]
impl Slam {
    #[new]
    #[pyo3(signature = (size, camera_matrix, dist_coeffs=None, fisheye=false))]
    fn new(
        py: Python<'_>,
        size: (u32, u32),
        camera_matrix: &Bound<'_, PyAny>,
        dist_coeffs: Option<&Bound<'_, PyAny>>,
        fisheye: bool,
    ) -> PyResult<Self> {
        let (width, height) = checked_size("size", size)?;
        let [fx, fy, cx, cy] = pinhole("camera_matrix", camera_matrix)?;
        let intrinsics = CameraIntrinsics::new(fx, fy, cx, cy, width, height);
        let lens = dist_coeffs
            .map(|c| lens("dist_coeffs", c, fisheye))
            .transpose()?;
        let inner = run(py, "Slam", || {
            let mut slam = cv_slam::Slam::new(runtime::group()?, intrinsics);
            slam.tracker.lens = lens;
            Ok(slam)
        })?;
        Ok(Self {
            counts: Mutex::new(Counts::of(&inner)),
            inner: Mutex::new(inner),
            process: std::process::id(),
            width,
            height,
        })
    }

    /// Track one frame.
    ///
    /// Args:
    ///     image: gray image, (H, W) uint8.
    ///     depth: depth along the optical axis in metres, (H, W) float32; values that are not
    ///         positive and finite are missing. With depth the first frame starts the map.
    ///
    /// Returns:
    ///     (pose, tracked): the world-to-camera transform, (4, 4) float64, and the indices of
    ///     the map points seen in this frame, (M,) int64.
    ///
    /// Raises:
    ///     RuntimeError: the frame has no pose. Without depth that is normal for the first
    ///         frames, until the camera has moved enough to start the map.
    #[pyo3(signature = (image, depth=None))]
    #[allow(clippy::type_complexity)]
    fn process_frame<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        depth: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<i64>>)> {
        let gray = self.frame("image", image)?;
        let shape = format!("({}, {})", self.height, self.width);
        let depth = depth.map(|d| read::<f32>("depth", d, &shape)).transpose()?;
        let (pose, tracked) = self.work(py, "Slam.process_frame", |slam| {
            match &depth {
                Some(d) => slam.process_image_with_depth(&gray, &d.data),
                None => slam.process_image(&gray),
            }
            .map_err(Error::Runtime)
        })?;
        Ok((matrix_to_py(py, &pose.matrix())?, index_array(py, tracked)))
    }

    /// Track one frame of a rectified stereo camera.
    ///
    /// Args:
    ///     left: gray image, (H, W) uint8; the pose is that of this camera.
    ///     right: gray image, (H, W) uint8, with every point on the same row as in `left`. Both
    ///         cameras have the camera matrix of the tracker.
    ///     baseline: distance between the cameras in metres. It gives the map its scale.
    ///     max_disparity: largest shift between the images in pixels, which sets the nearest
    ///         depth that can be measured, fx * baseline / max_disparity.
    ///
    /// Returns:
    ///     (pose, tracked), as `process_frame` returns them. The first frame starts the map.
    ///
    /// Raises:
    ///     RuntimeError: the frame has no pose.
    #[pyo3(signature = (left, right, baseline, max_disparity=128))]
    #[allow(clippy::type_complexity)]
    fn process_stereo<'py>(
        &self,
        py: Python<'py>,
        left: &Bound<'py, PyAny>,
        right: &Bound<'py, PyAny>,
        baseline: f64,
        max_disparity: usize,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<i64>>)> {
        let (left, right) = (self.frame("left", left)?, self.frame("right", right)?);
        let positive = baseline.is_finite() && baseline > 0.0;
        require("baseline", baseline, positive, "a positive distance")?;
        let width = self.width as usize;
        require(
            "max_disparity",
            max_disparity,
            (1..=width).contains(&max_disparity),
            "1 to the image width",
        )?;
        let rig = cv_slam::StereoRig {
            max_disparity,
            ..cv_slam::StereoRig::new(baseline)
        };
        let (pose, tracked) = self.work(py, "Slam.process_stereo", |slam| {
            slam.process_stereo_images(&left, &right, &rig)
                .map_err(Error::Runtime)
        })?;
        Ok((matrix_to_py(py, &pose.matrix())?, index_array(py, tracked)))
    }

    /// Use an IMU that is fixed to the camera, from the next frame on.
    ///
    /// Call `feed_imu` before each frame then. The IMU predicts where the camera goes, so a
    /// fast turn or a moment without a view is survived more often. After two seconds or more
    /// of motion with changing speed, the map of a single camera gets the metre as its unit,
    /// with all that `trajectory` returns; poses returned before that stay in the old unit.
    ///
    /// Args:
    ///     body_from_camera: pose of the camera in the IMU frame, (4, 4) float64: takes points
    ///         from the camera to the IMU. The identity if missing.
    ///     noise: an `optimize.ImuNoise`; its defaults if missing.
    ///     gravity: its length, m/s^2.
    ///
    /// Example:
    ///     >>> import numpy as np
    ///     >>> from cv_native import optimize, slam
    ///     >>> K = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
    ///     >>> tracker = slam.Slam((320, 240), K)
    ///     >>> tracker.set_imu(np.eye(4), optimize.ImuNoise(gyro=2e-4))
    ///     >>> times = np.arange(11) / 200
    ///     >>> accel = np.tile([0.0, -9.81, 0.0], (11, 1))  # at rest, y points down
    ///     >>> tracker.feed_imu(times, np.zeros((11, 3)), accel, 0.05)
    ///     >>> tracker.inertial_state is None  # no image yet
    ///     True
    #[pyo3(signature = (body_from_camera=None, noise=None, gravity=9.81))]
    fn set_imu(
        &self,
        py: Python<'_>,
        body_from_camera: Option<&Bound<'_, PyAny>>,
        noise: Option<PyRef<'_, ImuNoise>>,
        gravity: f64,
    ) -> PyResult<()> {
        let camera = body_from_camera.map(|p| pose("body_from_camera", p));
        let rig = cv_slam::ImuRig {
            gravity: positive("gravity", gravity)?,
            ..cv_slam::ImuRig::new(
                camera.transpose()?.unwrap_or_default(),
                noise.map(|n| n.inner()).unwrap_or_default(),
            )
        };
        self.work(py, "Slam.set_imu", |slam| {
            slam.set_imu(rig);
            Ok(())
        })
    }

    /// Hand over what the IMU measured up to the next frame.
    ///
    /// The readings go on from those before and reach to `frame_time`; the last one may be
    /// later, and some may be given twice. A frame without this call interrupts the chain of
    /// measurements.
    ///
    /// Args:
    ///     times: rising time of each reading in seconds, (N,) float64.
    ///     gyro: angular velocity in the IMU frame, (N, 3) float64, rad/s.
    ///     accel: specific force in the IMU frame, (N, 3) float64, m/s^2. At rest it is
    ///         gravity, pointing up.
    ///     frame_time: when the next frame was taken, on the same clock.
    ///
    /// Raises:
    ///     RuntimeError: without `set_imu`, or if `frame_time` is not after the last one.
    fn feed_imu(
        &self,
        py: Python<'_>,
        times: &Bound<'_, PyAny>,
        gyro: &Bound<'_, PyAny>,
        accel: &Bound<'_, PyAny>,
        frame_time: f64,
    ) -> PyResult<()> {
        let readings = read_log(times, gyro, accel)?;
        self.work(py, "Slam.feed_imu", |slam| {
            slam.feed_imu(&readings, frame_time).map_err(Error::Runtime)
        })
    }

    /// Pose, speed, biases and gravity at the last frame, an InertialState. None until there
    /// was enough motion to find them.
    ///
    /// For up to two seconds without a pose from the images, this goes on with the IMU alone.
    #[getter]
    fn inertial_state(&self, py: Python<'_>) -> PyResult<Option<InertialState>> {
        let state = self.work(py, "Slam.inertial_state", |slam| Ok(slam.inertial_state()))?;
        Ok(state.map(|inner| InertialState { inner }))
    }

    /// Poses of all frames so far, corrected by everything learned since.
    ///
    /// The map moves when it is adjusted and when a loop is closed, and the frames move with
    /// it. `process_frame` returns what was known at the time; this is the better record of
    /// the path.
    ///
    /// A camera that finds no way back into the map goes on in a new part of it, until it
    /// recognises a place of the old one. Poses can only be compared within a part.
    ///
    /// Waits for loops that are still being closed, see `finish`.
    ///
    /// Returns:
    ///     (poses, parts), one entry for each call of `process_frame` and `process_stereo`:
    ///     world-to-camera transforms, (N, 4, 4) float64, and the part of the map each is in,
    ///     (N,) int64. A frame that got no pose is all NaN, in part -1.
    #[allow(clippy::type_complexity)]
    fn trajectory<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray3<f64>>, Bound<'py, PyArray1<i64>>)> {
        let places = self.work(py, "Slam.trajectory", |slam| {
            slam.finish();
            Ok(slam.trajectory())
        })?;
        let missing = nalgebra::Matrix4::from_element(f64::NAN);
        let pose = |place: &Option<cv_slam::Place>| {
            let place = place.as_ref();
            place.map_or(missing, |place| place.world_to_camera.matrix())
        };
        let part = |place: &Option<cv_slam::Place>| place.as_ref().map_or(-1, |p| p.part as i64);
        let poses = poses_to_py(py, places.iter().map(pose))?;
        let parts = places.iter().map(part).collect();
        Ok((poses, PyArray1::from_vec(py, parts)))
    }

    /// Wait until the loops that have been found are closed.
    ///
    /// Loops are closed in the background, and the map is corrected some frames after the
    /// one that came back to a known place. More frames can follow.
    fn finish(&self, py: Python<'_>) -> PyResult<()> {
        self.work(py, "Slam.finish", |slam| {
            slam.finish();
            Ok(())
        })
    }

    /// Number of loops closed and parts of the map joined so far.
    #[getter]
    fn num_loops(&self) -> usize {
        self.counts().loops
    }

    /// Number of points in the map.
    #[getter]
    fn num_map_points(&self) -> usize {
        self.counts().points
    }

    /// Number of keyframes in the map.
    #[getter]
    fn num_keyframes(&self) -> usize {
        self.counts().keyframes
    }
}

impl Slam {
    /// Run `f` on the tracker, after the calls of other threads.
    fn work<T: Send>(
        &self,
        py: Python<'_>,
        what: &str,
        f: impl FnOnce(&mut cv_slam::Slam) -> Result<T> + Send,
    ) -> PyResult<T> {
        if self.process != std::process::id() {
            return Err(Error::Runtime(format!(
                "{what}: this tracker belongs to the parent process, where its threads are; \
                 make a new one after fork()"
            ))
            .into());
        }
        run_locked(py, what, &self.inner, |slam| {
            let result = f(slam);
            // A frame without a pose may have changed the map as well.
            *self.counts.lock().unwrap_or_else(PoisonError::into_inner) = Counts::of(slam);
            result
        })
    }

    fn counts(&self) -> Counts {
        *self.counts.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A gray image of the size the tracker was made for.
    fn frame(&self, name: &str, image: &Bound<'_, PyAny>) -> PyResult<image::GrayImage> {
        let gray = Gray::read(name, image)?.image;
        if gray.dimensions() == (self.width, self.height) {
            return Ok(gray);
        }
        let (expected, got) = ((self.height, self.width), (gray.height(), gray.width()));
        Err(value_error(
            name,
            format!("expected shape {expected:?}, got {got:?}"),
        ))
    }
}

/// What the IMU beside a camera has found out, in the world of the map, in metres and seconds.
#[pyclass(module = "cv_native.slam", frozen)]
pub struct InertialState {
    inner: cv_slam::InertialState,
}

#[pymethods]
impl InertialState {
    /// Time of the last frame in seconds.
    #[getter]
    fn time(&self) -> f64 {
        self.inner.time
    }

    /// World-to-camera transform at that time, (4, 4) float64. For a frame that got no pose
    /// from its image, this is what the IMU says.
    #[getter]
    fn pose<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        matrix_to_py(py, &self.inner.world_to_camera.matrix())
    }

    /// Velocity of the IMU, (3,) float64, m/s.
    #[getter]
    fn velocity<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vector_to_py(py, &self.inner.velocity)
    }

    /// Bias, (6,) float64: gyroscope (rad/s), accelerometer (m/s^2).
    #[getter]
    fn bias<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        bias_to_py(py, &self.inner.bias)
    }

    /// Acceleration of a falling body, (3,) float64, m/s^2. It points down.
    #[getter]
    fn gravity<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vector_to_py(py, &self.inner.gravity)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<InertialState>()?;
    m.add_class::<Slam>()
}
