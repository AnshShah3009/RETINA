//! `cv_native.slam`: visual SLAM (cv-slam).

use cv_core::CameraIntrinsics;
use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;

use crate::errors::Error;
use crate::helpers::{
    Gray, index_array, matrix_to_py, pinhole, read, run, size as checked_size, value_error,
};
use crate::runtime;

/// Tracks a camera through a sequence of gray images, with or without depth.
///
/// Args:
///     size: (width, height) of the images.
///     camera_matrix: (3, 3) float64 pinhole matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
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
    fn new(py: Python<'_>, size: (u32, u32), camera_matrix: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (width, height) = checked_size("size", size)?;
        let [fx, fy, cx, cy] = pinhole("camera_matrix", camera_matrix)?;
        let intrinsics = CameraIntrinsics::new(fx, fy, cx, cy, width, height);
        let inner = run(py, "Slam", || {
            Ok(cv_slam::Slam::new(runtime::group()?, intrinsics))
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
        let gray = Gray::read("image", image)?.image;
        let shape = format!("({}, {})", self.height, self.width);
        if gray.dimensions() != (self.width, self.height) {
            return Err(value_error(
                "image",
                format!(
                    "expected shape {shape}, got ({}, {})",
                    gray.height(),
                    gray.width()
                ),
            ));
        }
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

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Slam>()
}
