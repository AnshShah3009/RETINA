//! `cv_native.sfm`: structure from motion (cv-sfm).

use cv_core::{CameraIntrinsics, Descriptor, Descriptors};
use cv_features::matcher::DescriptorKind;
use cv_sfm::{MapperConfig, PairSelection, View};
use numpy::{PyArray1, PyArray2, PyArray3};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::errors::Error;
use crate::features::PyKeyPoints;
use crate::functions;
use crate::helpers::{
    index_array, lens, pinhole, poses_to_py, read, require, rows, run, same_length,
    size as checked_size,
};

/// Cameras and points that `map_views` found.
///
/// Its frame is that of the first two views it was started from, and its unit is arbitrary:
/// images alone leave both open. `len()` is the number of points.
#[pyclass(module = "cv_native.sfm", frozen)]
pub struct Reconstruction {
    pub(crate) inner: cv_sfm::Reconstruction,
}

#[pymethods]
impl Reconstruction {
    /// The views that have a camera, as indices into the list given to `map_views`, ascending,
    /// (N,) int64.
    #[getter]
    fn views<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        index_array(py, self.inner.view_indices())
    }

    /// The world-to-camera transform of each of the `views`, (N, 4, 4) float64.
    #[getter]
    fn poses<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let cameras = self.inner.cameras.iter();
        poses_to_py(py, cameras.map(|(_, pose)| pose.matrix()))
    }

    /// The points, (P, 3) float32, as `geometry.PointCloud` takes them.
    #[getter]
    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let points = self.inner.points.iter();
        rows(py, points.map(|p| [p.x as f32, p.y as f32, p.z as f32]))
    }

    /// Which keypoint sees which point, (O, 3) int64 of (point, view, keypoint). The view and
    /// the keypoint count as in the input of `map_views`. Every point has two or more.
    #[getter]
    fn observations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let points = self.inner.observations.iter().enumerate();
        let all = points.flat_map(|(point, seen)| {
            seen.iter()
                .map(move |&(view, keypoint)| [point as i64, view as i64, keypoint as i64])
        });
        rows(py, all)
    }

    fn __len__(&self) -> usize {
        self.inner.points.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "Reconstruction({} views, {} points)",
            self.inner.len(),
            self.inner.points.len()
        )
    }
}

/// Find the cameras of a series of images and the points they see, from features alone.
///
/// Args:
///     features: for each image what a detector returned: a sequence of (keypoints,
///         descriptors), KeyPoints and (N, B) uint8. The images are in the order they were
///         taken, by one camera. SIFT gives the most accurate maps, detected with `root=True`.
///     size: (width, height) of the images.
///     camera_matrix: (3, 3) float64 pinhole matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
///     dist_coeffs: distortion of the lens, if the images show it: float64, in OpenCV's order,
///         4, 5, 8, 12 or 14 of them (k1, k2, p1, p2, k3, ...). The keypoints are corrected.
///     fisheye: `dist_coeffs` are the four of OpenCV's `fisheye` model.
///     window: each image is matched with this many that follow it; `len(features)` matches
///         all. Places that the camera comes back to are found in any case.
///
/// Returns:
///     A list of Reconstruction. The first explains most of the images. Others follow if some
///     images show a part of the scene that cannot be located in it; each has a frame and a
///     unit of its own. The list is empty if no two images determine a motion.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import features, sfm
///     >>> rng = np.random.default_rng(0)
///     >>> points = rng.uniform([-1, -1, 4], [2, 1, 7], (200, 3))
///     >>> descriptors = rng.integers(0, 256, (200, 32), np.uint8)
///     >>> views = []
///     >>> for i in range(4):  # a camera that moves to the right
///     ...     x, y, z = (points - [0.2 * i, 0, 0]).T
///     ...     xy = np.stack([500 * x / z + 320, 500 * y / z + 240], axis=1)
///     ...     views.append((features.KeyPoints(xy), descriptors))
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> world = sfm.map_views(views, (640, 480), K)[0]
///     >>> world.views
///     array([0, 1, 2, 3])
///     >>> world.poses.shape
///     (4, 4, 4)
#[pyfunction]
#[pyo3(signature = (features, size, camera_matrix, dist_coeffs=None, fisheye=false, window=5))]
fn map_views(
    py: Python<'_>,
    features: &Bound<'_, PyAny>,
    size: (u32, u32),
    camera_matrix: &Bound<'_, PyAny>,
    dist_coeffs: Option<&Bound<'_, PyAny>>,
    fisheye: bool,
    window: usize,
) -> PyResult<Vec<Reconstruction>> {
    let (width, height) = checked_size("size", size)?;
    let [fx, fy, cx, cy] = pinhole("camera_matrix", camera_matrix)?;
    let intrinsics = CameraIntrinsics::new(fx, fy, cx, cy, width, height);
    let lens = dist_coeffs
        .map(|c| lens("dist_coeffs", c, fisheye))
        .transpose()?;
    require("window", window, window > 0, "at least 1")?;
    let mut views = read_features(features)?;

    let maps = run(py, "map_views", || {
        // Without a lens every keypoint stays. With one, `kept` says which.
        let mut kept: Vec<Option<Vec<usize>>> = vec![None; views.len()];
        if let Some(lens) = &lens {
            for (view, kept) in views.iter_mut().zip(&mut kept) {
                *kept = Some(lens.correct(view, &intrinsics)?);
            }
        }
        let sift = views
            .iter()
            .any(|view| DescriptorKind::of(view) == DescriptorKind::Float);
        let config = MapperConfig {
            pair_selection: PairSelection::Sequential { window },
            ..if sift {
                MapperConfig::for_sift()
            } else {
                MapperConfig::default()
            }
        };
        let views: Vec<View> = views
            .into_iter()
            .map(|view| View::from_descriptors(view, width, height))
            .collect();
        let mapping = cv_sfm::map_views(&views, &intrinsics, &config);

        let mut maps = vec![mapping.reconstruction];
        maps.extend(mapping.others);
        maps.retain(|map| !map.is_empty());
        for (view, keypoint) in maps
            .iter_mut()
            .flat_map(|map| map.observations.iter_mut().flatten())
        {
            if let Some(kept) = &kept[*view] {
                *keypoint = kept[*keypoint];
            }
        }
        Ok::<_, Error>(maps)
    })?;
    Ok(maps
        .into_iter()
        .map(|inner| Reconstruction { inner })
        .collect())
}

/// The descriptors of each view, with the keypoints they belong to.
pub(crate) fn read_features(features: &Bound<'_, PyAny>) -> PyResult<Vec<Descriptors>> {
    let mut views: Vec<Descriptors> = Vec::new();
    let mut bytes = None;
    for (i, item) in features.try_iter()?.enumerate() {
        let name = format!("features[{i}]");
        let Ok((keypoints, descriptors)) =
            item?.extract::<(PyRef<'_, PyKeyPoints>, Bound<'_, PyAny>)>()
        else {
            return Err(PyTypeError::new_err(format!(
                "{name}: expected (keypoints, descriptors) as a detector returns them"
            )));
        };
        let shape = bytes.map_or("(N, B)".to_string(), |bytes| format!("(N, {bytes})"));
        let input = read::<u8>(&name, &descriptors, &shape)?;
        let width = input.shape[1];
        require(&name, width, width > 0, "descriptors of at least 1 byte")?;
        bytes = Some(width);
        let keypoints = &keypoints.0.keypoints;
        same_length(&name, input.shape[0], keypoints.len())?;
        let descriptors = input.data.chunks_exact(width).zip(keypoints);
        views.push(Descriptors {
            descriptors: descriptors
                .map(|(data, keypoint)| Descriptor::new(data.to_vec(), *keypoint))
                .collect(),
        });
    }
    Ok(views)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Reconstruction>()?;
    functions!(m, map_views);
    Ok(())
}
