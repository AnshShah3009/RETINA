//! `cv_native.sfm`: structure from motion (cv-sfm).

use cv_core::{CameraIntrinsics, Descriptor, Descriptors, Distortion, PinholeModel};
use cv_features::matcher::DescriptorKind;
use cv_sfm::{CameraRefinement, MapperConfig, PairSelection, PhotoConfig, View};
use numpy::{PyArray1, PyArray2, PyArray3, PyArrayDyn};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::errors::Error;
use crate::features::PyKeyPoints;
use crate::functions;
use crate::helpers::{
    array_nd, index_array, lens, pinhole, poses_to_py, read, require, rows, run, same_length,
    size as checked_size, value_error,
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

/// Cameras, points and lenses that `map_photos` found.
#[pyclass(module = "cv_native.sfm", frozen)]
pub struct PhotoReconstruction {
    maps: Vec<Py<Reconstruction>>,
    cameras: Vec<PinholeModel>,
    camera_of: Vec<usize>,
    converged: bool,
}

#[pymethods]
impl PhotoReconstruction {
    /// The maps, a list of Reconstruction. The first explains most of the photos. Others
    /// follow if some photos show a part of the scene that cannot be located in it; each has
    /// a frame and a unit of its own. Empty if no two photos determine a motion.
    #[getter]
    fn maps(&self, py: Python<'_>) -> Vec<Py<Reconstruction>> {
        self.maps.iter().map(|map| map.clone_ref(py)).collect()
    }

    /// The pinhole matrix of each camera, (C, 3, 3) float64.
    #[getter]
    fn camera_matrices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let all = self.cameras.iter().flat_map(|camera| {
            let k = &camera.intrinsics;
            [k.fx, 0.0, k.cx, 0.0, k.fy, k.cy, 0.0, 0.0, 1.0]
        });
        array_nd(py, all.collect(), &[self.cameras.len(), 3, 3])
    }

    /// The distortion of each camera, (C, 5) float64: (k1, k2, p1, p2, k3) as OpenCV has them.
    #[getter]
    fn dist_coeffs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let all = self.cameras.iter().flat_map(|camera| {
            let d = &camera.distortion;
            [d.k1, d.k2, d.p1, d.p2, d.k3]
        });
        array_nd(py, all.collect(), &[self.cameras.len(), 5])
    }

    /// The camera that each photo was taken with, (N,) int64.
    #[getter]
    fn camera_of<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        index_array(py, self.camera_of.clone())
    }

    /// Whether the cameras no longer changed by more than two pixels at the end. If not, the
    /// photos may not tell the focal length, or the lens is of another kind.
    #[getter]
    fn converged(&self) -> bool {
        self.converged
    }

    fn __repr__(&self) -> String {
        format!(
            "PhotoReconstruction({} maps, {} cameras)",
            self.maps.len(),
            self.cameras.len()
        )
    }
}

/// Find the cameras of photos in any order, the points they see, and the focal length and the
/// distortion of cameras that nobody calibrated.
///
/// The focal length can only be found if the views turn towards each other. Photos from a camera
/// that moves along without turning, or of a single flat wall, fit many.
///
/// Args:
///     features: for each photo what a detector returned: a sequence of (keypoints,
///         descriptors), KeyPoints and (N, B) uint8. The keypoints keep the distortion of the
///         lens. SIFT gives the most accurate maps, detected with `root=True`.
///     sizes: (width, height) of all photos, or a sequence with that of each.
///     camera_of: which camera each photo was taken with, a sequence of int from 0. By default
///         photos of the same size are from one camera. The fewer cameras there are, the better
///         each is determined.
///     camera_matrices: (C, 3, 3) float64, the pinhole matrices to start from, for each camera.
///         By default they follow from the matches between the photos, with the principal point in
///         the middle.
///     dist_coeffs: (C, D) float64, the distortion to start from, in OpenCV's order (k1, k2, p1,
///         p2, k3), 2, 4 or 5 of them. Needs `camera_matrices`.
///     refine: "radial" finds the focal lengths and k1 and k2, "focal" the focal lengths only,
///         "none" takes the cameras as they are given.
///     similar: compare each photo only with this many that look most like it. For hundreds of
///         photos and more; by default each is compared with all others.
///
/// Returns:
///     A PhotoReconstruction.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import features, sfm
///     >>> rng = np.random.default_rng(0)
///     >>> points = rng.uniform([-2, -1.5, -2], [2, 1.5, 2], (300, 3))
///     >>> descriptors = rng.integers(0, 256, (300, 32), np.uint8)
///     >>> photos = []
///     >>> for angle in [0.4, -0.2, 0.0, 0.6, 0.2, -0.4]:  # around the scene, in no order
///     ...     c, s = np.cos(angle), np.sin(angle)
///     ...     x, y, z = (points @ [[c, 0, -s], [0, 1, 0], [s, 0, c]] + [0, 0, 6]).T
///     ...     xy = np.stack([700 * x / z + 319.5, 700 * y / z + 239.5], axis=1)
///     ...     photos.append((features.KeyPoints(xy), descriptors))
///     >>> found = sfm.map_photos(photos, (640, 480))
///     >>> len(found.maps[0].views)
///     6
///     >>> round(found.camera_matrices[0, 0, 0])
///     700
#[pyfunction]
#[pyo3(signature = (features, sizes, camera_of=None, camera_matrices=None, dist_coeffs=None, refine="radial", similar=None))]
#[allow(clippy::too_many_arguments)]
fn map_photos(
    py: Python<'_>,
    features: &Bound<'_, PyAny>,
    sizes: &Bound<'_, PyAny>,
    camera_of: Option<Vec<usize>>,
    camera_matrices: Option<&Bound<'_, PyAny>>,
    dist_coeffs: Option<&Bound<'_, PyAny>>,
    refine: &str,
    similar: Option<usize>,
) -> PyResult<PhotoReconstruction> {
    let refine = match refine {
        "radial" => CameraRefinement::FocalAndRadial,
        "focal" => CameraRefinement::Focal,
        "none" => CameraRefinement::None,
        other => {
            let what = format!("expected 'radial', 'focal' or 'none', got {other:?}");
            return Err(value_error("refine", what));
        }
    };
    let views = read_features(features)?;
    let sizes: Vec<(u32, u32)> = match sizes.extract::<(u32, u32)>() {
        Ok(size) => vec![size; views.len()],
        Err(_) => sizes.extract().map_err(|_| {
            PyTypeError::new_err("sizes: expected (width, height) or a sequence of them")
        })?,
    };
    same_length("sizes", sizes.len(), views.len())?;
    for &size in &sizes {
        checked_size("sizes", size)?;
    }
    let camera_of = match camera_of {
        Some(camera_of) => {
            same_length("camera_of", camera_of.len(), views.len())?;
            camera_of
        }
        None => {
            let mut kinds: Vec<(u32, u32)> = Vec::new();
            let camera = |size: &(u32, u32)| {
                kinds
                    .iter()
                    .position(|kind| kind == size)
                    .unwrap_or_else(|| {
                        kinds.push(*size);
                        kinds.len() - 1
                    })
            };
            sizes.iter().map(camera).collect()
        }
    };
    let named = camera_of.iter().max().map_or(0, |&last| last + 1);
    // A number far too large must not reserve memory for as many cameras.
    require(
        "camera_of",
        named,
        named <= views.len(),
        "below the number of photos",
    )?;
    let cameras = first_cameras(camera_matrices, dist_coeffs, &sizes, &camera_of, named)?;
    if refine == CameraRefinement::None && camera_matrices.is_none() {
        let what = "needed when refine is 'none'";
        return Err(value_error("camera_matrices", what));
    }
    if let Some(similar) = similar {
        require("similar", similar, similar > 0, "at least 1")?;
    }

    let found = run(py, "map_photos", || {
        let sift = views
            .iter()
            .any(|view| DescriptorKind::of(view) == DescriptorKind::Float);
        let config = PhotoConfig {
            mapper: MapperConfig {
                pair_selection: match similar {
                    None => PairSelection::Exhaustive,
                    Some(neighbours) => PairSelection::Retrieval {
                        vocab_size: 1000,
                        neighbours,
                        seed: 0,
                    },
                },
                ..if sift {
                    MapperConfig::for_sift()
                } else {
                    MapperConfig::default()
                }
            },
            refine,
            ..PhotoConfig::default()
        };
        let views: Vec<View> = (views.into_iter().zip(&sizes))
            .map(|(view, &(width, height))| View::from_descriptors(view, width, height))
            .collect();
        Ok(cv_sfm::map_photos(&views, &camera_of, &cameras, &config)?)
    })?;
    let mut maps = vec![found.mapping.reconstruction];
    maps.extend(found.mapping.others);
    maps.retain(|map| !map.is_empty());
    Ok(PhotoReconstruction {
        maps: (maps.into_iter())
            .map(|inner| Py::new(py, Reconstruction { inner }))
            .collect::<PyResult<_>>()?,
        cameras: found.cameras,
        camera_of,
        converged: found.converged,
    })
}

/// The cameras that `map_photos` starts from, as many as the photos `named`.
fn first_cameras(
    matrices: Option<&Bound<'_, PyAny>>,
    dist_coeffs: Option<&Bound<'_, PyAny>>,
    sizes: &[(u32, u32)],
    camera_of: &[usize],
    named: usize,
) -> PyResult<Vec<Option<PinholeModel>>> {
    let Some(matrices) = matrices else {
        if dist_coeffs.is_some() {
            return Err(value_error("dist_coeffs", "needs camera_matrices"));
        }
        return Ok(vec![None; named]);
    };
    let input = read::<f64>("camera_matrices", matrices, "(C, 3, 3)")?;
    let count = input.shape[0];
    let enough = format!("at least {named}, one for each camera of camera_of");
    require("camera_matrices", count, count >= named, &enough)?;
    let lenses = match dist_coeffs {
        None => vec![Distortion::none(); count],
        Some(d) => {
            let d = read::<f64>("dist_coeffs", d, "(C, D)")?;
            same_length("dist_coeffs", d.shape[0], count)?;
            let width = d.shape[1];
            require(
                "dist_coeffs",
                width,
                matches!(width, 2 | 4 | 5),
                "2, 4 or 5 values",
            )?;
            let value = |row: &[f64], i: usize| row.get(i).copied().unwrap_or(0.0);
            (d.data.chunks_exact(width))
                .map(|r| {
                    Distortion::new(
                        value(r, 0),
                        value(r, 1),
                        value(r, 2),
                        value(r, 3),
                        value(r, 4),
                    )
                })
                .collect()
        }
    };
    let mut cameras = Vec::with_capacity(count);
    for (i, (k, lens)) in input.data.as_chunks::<9>().0.iter().zip(lenses).enumerate() {
        let sound = [k[1], k[3], k[6], k[7]] == [0.0; 4] && k[8] == 1.0;
        if !(sound && k[0] > 0.0 && k[4] > 0.0 && k.iter().all(|v| v.is_finite())) {
            let what = format!(
                "camera {i}: expected [[fx, 0, cx], [0, fy, cy], [0, 0, 1]] with positive fx and fy"
            );
            return Err(value_error("camera_matrices", what));
        }
        let photo = camera_of.iter().position(|&camera| camera == i);
        let (width, height) = photo.map_or((1, 1), |photo| sizes[photo]);
        let intrinsics = CameraIntrinsics::new(k[0], k[4], k[2], k[5], width, height);
        cameras.push(Some(PinholeModel::new(intrinsics, lens)));
    }
    Ok(cameras)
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
    m.add_class::<PhotoReconstruction>()?;
    functions!(m, map_views, map_photos);
    Ok(())
}
