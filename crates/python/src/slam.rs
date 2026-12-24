//! `cv_native.slam`: visual SLAM (cv-slam).

use cv_core::{CameraIntrinsics, ExtendedDistortion, FisheyeDistortion};
use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods};
use pyo3::prelude::*;

use crate::errors::Error;
use crate::helpers::{
    Gray, index_array, matrix_to_py, pinhole, read, require, run, size as checked_size, value_error,
};
use crate::runtime;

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
/// Without depth the map has no known scale: its unit is arbitrary. With depth, a tracker made
/// while `runtime.set_device` selects a GPU also aligns each depth image with the last one there,
/// which refines the returned pose; everything else runs on the CPU.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import slam
///     >>> K = np.array([[525.0, 0, 319.5], [0, 525.0, 239.5], [0, 0, 1]])
///     >>> slam.Slam((640, 480), K).num_map_points
///     0
#[pyclass(module = "cv_native.slam")]
pub struct Slam {
    inner: cv_slam::Slam,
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
        let lens = dist_coeffs.map(|c| lens(c, fisheye)).transpose()?;
        let inner = run(py, "Slam", || {
            let mut slam = cv_slam::Slam::new(runtime::group()?, intrinsics);
            slam.tracker.lens = lens;
            Ok(slam)
        })?;
        Ok(Self {
            inner,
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
        &mut self,
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        depth: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<i64>>)> {
        let gray = self.frame("image", image)?;
        let shape = format!("({}, {})", self.height, self.width);
        let depth = depth.map(|d| read::<f32>("depth", d, &shape)).transpose()?;
        let inner = &mut self.inner;
        let (pose, tracked) = run(py, "Slam.process_frame", || {
            match &depth {
                Some(d) => inner.process_image_with_depth(&gray, &d.data),
                None => inner.process_image(&gray),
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
        &mut self,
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
        let inner = &mut self.inner;
        let (pose, tracked) = run(py, "Slam.process_stereo", || {
            inner
                .process_stereo_images(&left, &right, &rig)
                .map_err(Error::Runtime)
        })?;
        Ok((matrix_to_py(py, &pose.matrix())?, index_array(py, tracked)))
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
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray3<f64>>, Bound<'py, PyArray1<i64>>)> {
        self.finish(py)?;
        let places = self.inner.trajectory();
        let mut poses = Vec::with_capacity(16 * places.len());
        let mut parts = Vec::with_capacity(places.len());
        for place in &places {
            match place {
                Some(place) => {
                    let pose = place.world_to_camera.matrix();
                    // nalgebra stores columns first; iterate the transpose to emit rows.
                    poses.extend(pose.transpose().iter().copied());
                    parts.push(place.part as i64);
                }
                None => {
                    poses.extend([f64::NAN; 16]);
                    parts.push(-1);
                }
            }
        }
        let poses = PyArray1::from_vec(py, poses).reshape([places.len(), 4, 4])?;
        Ok((poses, PyArray1::from_vec(py, parts)))
    }

    /// Wait until the loops that have been found are closed.
    ///
    /// Loops are closed in the background, and the map is corrected some frames after the
    /// one that came back to a known place. More frames can follow.
    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        let inner = &mut self.inner;
        run(py, "Slam.finish", || {
            inner.finish();
            Ok(())
        })
    }

    /// Number of loops closed and parts of the map joined so far.
    #[getter]
    fn num_loops(&self) -> usize {
        let closer = self.inner.loop_closer.as_ref();
        closer.map_or(0, |closer| closer.closures.len())
    }

    /// Number of points in the map.
    #[getter]
    fn num_map_points(&self) -> usize {
        self.inner.map.points.len()
    }

    /// Number of keyframes in the map.
    #[getter]
    fn num_keyframes(&self) -> usize {
        self.inner.map.keyframes.len()
    }
}

/// The lens with these coefficients of OpenCV.
fn lens(coefficients: &Bound<'_, PyAny>, fisheye: bool) -> PyResult<cv_slam::Lens> {
    let name = "dist_coeffs";
    let c = read::<f64>(name, coefficients, "(N,)")?.data;
    if !fisheye {
        let lens = ExtendedDistortion::from_slice(&c);
        return Ok(lens.map_err(|e| value_error(name, e.to_string()))?.into());
    }
    match c[..] {
        [k1, k2, k3, k4] if c.iter().all(|v| v.is_finite()) => {
            Ok(FisheyeDistortion::new(k1, k2, k3, k4).into())
        }
        _ => Err(value_error(
            name,
            "a fisheye lens has 4 finite coefficients".to_string(),
        )),
    }
}

impl Slam {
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

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Slam>()
}
