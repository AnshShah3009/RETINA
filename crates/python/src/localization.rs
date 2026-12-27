//! `cv_native.localization`: where an image was taken, given a map (cv-localization).

use cv_core::{CameraIntrinsics, Descriptor, Descriptors, Pose};
use cv_localization::{
    Database, Landmark, LocalizationResult, Localizer, LocalizerConfig, PosedView, Triangulation,
    TriangulationConfig,
};
use nalgebra::Point3;
use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;
use std::collections::HashMap;

use crate::errors::Error;
use crate::features::PyKeyPoints;
use crate::functions;
use crate::helpers::{
    index_array, lens, matrix_to_py, pinhole, pose, read, require, rows, run, same_length,
    size as checked_size, value_error,
};
use crate::sfm::{Reconstruction, read_features};

/// Points in space with the descriptors of the images that see them, from `build_map` or
/// `map_from_reconstruction`. `len()` is the number of points.
#[pyclass(module = "cv_native.localization", frozen)]
pub struct LandmarkMap {
    database: Database,
    /// (point, view, keypoint), counted as the caller did.
    observations: Vec<[i64; 3]>,
    /// The caller's number of each image of the database.
    views: Vec<usize>,
    descriptor_bytes: usize,
}

#[pymethods]
impl LandmarkMap {
    /// The points, (P, 3) float32, as `geometry.PointCloud` takes them.
    #[getter]
    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let points = self.database.landmarks().iter().map(|l| l.position);
        rows(py, points.map(|p| [p.x as f32, p.y as f32, p.z as f32]))
    }

    /// Which keypoint sees which point, (O, 3) int64 of (point, view, keypoint). The view and
    /// the keypoint count as in the features the map was made from.
    #[getter]
    fn observations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        rows(py, self.observations.iter().copied())
    }

    /// Find the pose of the camera that took an image of the mapped place.
    ///
    /// The images of the map most like it are found, matched, and the pose is computed from
    /// the points that they see. The result does not depend on the number of threads.
    ///
    /// Args:
    ///     keypoints: what the detector of the map's features returned for the image.
    ///     descriptors: the same, (N, B) uint8.
    ///     size: (width, height) of the image.
    ///     camera_matrix: (3, 3) float64 pinhole matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
    ///         It may be another camera than the one of the map.
    ///     dist_coeffs: distortion of the lens, if the image shows it: float64, in OpenCV's
    ///         order, 4, 5, 8, 12 or 14 of them. The keypoints are corrected.
    ///     fisheye: `dist_coeffs` are the four of OpenCV's `fisheye` model.
    ///     candidates: how many images of the map are matched in full.
    ///     min_inliers: matches that must agree on the pose. Fewer find more images, and more
    ///         wrong poses.
    ///
    /// Returns:
    ///     A Location, or None if too few matches agree on a pose, if they are all in one
    ///     corner of the image, or if they fit another pose nearly as well.
    #[pyo3(signature = (keypoints, descriptors, size, camera_matrix, dist_coeffs=None,
                        fisheye=false, candidates=10, min_inliers=12))]
    #[allow(clippy::too_many_arguments)]
    fn localize(
        &self,
        py: Python<'_>,
        keypoints: PyRef<'_, PyKeyPoints>,
        descriptors: &Bound<'_, PyAny>,
        size: (u32, u32),
        camera_matrix: &Bound<'_, PyAny>,
        dist_coeffs: Option<&Bound<'_, PyAny>>,
        fisheye: bool,
        candidates: usize,
        min_inliers: usize,
    ) -> PyResult<Option<Location>> {
        let camera = Camera::read(size, camera_matrix, dist_coeffs, fisheye)?;
        require("candidates", candidates, candidates > 0, "at least 1")?;
        require("min_inliers", min_inliers, min_inliers >= 6, "at least 6")?;
        let shape = format!("(N, {})", self.descriptor_bytes);
        let input = read::<u8>("descriptors", descriptors, &shape)?;
        let keypoints = &keypoints.0.keypoints;
        same_length("descriptors", input.shape[0], keypoints.len())?;
        let mut query = Descriptors {
            descriptors: input
                .data
                .chunks_exact(self.descriptor_bytes)
                .zip(keypoints)
                .map(|(data, keypoint)| Descriptor::new(data.to_vec(), *keypoint))
                .collect(),
        };
        let config = LocalizerConfig {
            candidates,
            pooled_views: candidates,
            min_matches: min_inliers,
            ..LocalizerConfig::default()
        };
        let found = run(py, "localize", || {
            let kept = camera.correct(&mut query)?;
            let keypoints: Vec<_> = query.iter().map(|d| d.keypoint).collect();
            let localizer = Localizer::new(&self.database, config);
            let found = localizer.localize(&keypoints, &query, &camera.intrinsics);
            Ok::<_, Error>(found.map(|mut found| {
                for (keypoint, _) in &mut found.inlier_pairs {
                    *keypoint = kept[*keypoint];
                }
                for image in &mut found.candidates {
                    *image = self.views[*image];
                }
                found
            }))
        })?;
        Ok(found.map(|inner| Location { inner }))
    }

    fn __len__(&self) -> usize {
        self.database.landmark_count()
    }

    fn __repr__(&self) -> String {
        format!(
            "LandmarkMap({} views, {} points)",
            self.views.len(),
            self.database.landmark_count()
        )
    }
}

/// Where a camera was, from `LandmarkMap.localize`.
#[pyclass(module = "cv_native.localization", frozen)]
pub struct Location {
    inner: LocalizationResult,
}

#[pymethods]
impl Location {
    /// The transform from the world of the map to the camera, (4, 4) float64.
    #[getter]
    fn pose<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        matrix_to_py(py, &self.inner.pose.matrix())
    }

    /// The matches that agree with the pose, (M, 2) int64 of (keypoint, point).
    #[getter]
    fn inliers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let pairs = self.inner.inlier_pairs.iter();
        rows(
            py,
            pairs.map(|&(keypoint, point)| [keypoint as i64, point as i64]),
        )
    }

    /// The images of the map that were matched, the most similar first, (C,) int64.
    #[getter]
    fn views<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        index_array(py, self.inner.candidates.iter().copied())
    }

    /// Root mean square distance in pixels between the inliers and their projected points.
    #[getter]
    fn error(&self) -> f64 {
        self.inner.reprojection_rmse
    }

    /// Standard deviation of the camera's place in its least certain direction, in the unit of
    /// the map, as the scatter of the inliers implies. Errors of the map itself come on top.
    #[getter]
    fn position_std(&self) -> f64 {
        self.inner.position_std
    }

    /// The same for the orientation, in degrees.
    #[getter]
    fn rotation_std(&self) -> f64 {
        self.inner.rotation_std_deg
    }

    fn __repr__(&self) -> String {
        format!(
            "Location({} inliers, error {:.2} px)",
            self.inner.inliers, self.inner.reprojection_rmse
        )
    }
}

/// Make a map from images whose poses are known, for example from a motion capture system,
/// a robot, or marker boards.
///
/// The features of neighbouring images are matched along their epipolar lines and
/// triangulated. For images without poses use `sfm.map_views` and `map_from_reconstruction`.
///
/// Args:
///     features: for each image what a detector returned: a sequence of (keypoints,
///         descriptors), KeyPoints and (N, B) uint8. SIFT with `root=True` finds the most
///         images again, ORB with `even_spread` is several times faster.
///     poses: the world-to-camera transform of each image, a sequence of (4, 4) float64.
///     size: (width, height) of the images.
///     camera_matrix: (3, 3) float64 pinhole matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
///     dist_coeffs: distortion of the lens, if the images show it: float64, in OpenCV's order,
///         4, 5, 8, 12 or 14 of them. The keypoints are corrected.
///     fisheye: `dist_coeffs` are the four of OpenCV's `fisheye` model.
///     neighbors: each image is matched with this many of the nearest that look in a similar
///         direction.
///
/// Returns:
///     A LandmarkMap in the frame and the unit of the poses.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import features, localization
///     >>> rng = np.random.default_rng(0)
///     >>> points = rng.uniform([-1, -1, 4], [2, 1, 7], (200, 3))
///     >>> descriptors = rng.integers(0, 256, (200, 32), np.uint8)
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> def seen(x):  # what a camera at (x, 0, 0) sees
///     ...     p = (points - [x, 0, 0]) @ K.T
///     ...     return features.KeyPoints(p[:, :2] / p[:, 2:]), descriptors
///     >>> poses = [np.eye(4) for _ in range(4)]
///     >>> for i, pose in enumerate(poses):
///     ...     pose[0, 3] = -0.2 * i
///     >>> world = localization.build_map([seen(0.2 * i) for i in range(4)], poses, (640, 480), K)
///     >>> location = world.localize(*seen(0.3), (640, 480), K)
///     >>> bool(np.allclose(location.pose[:3, 3], [-0.3, 0, 0], atol=1e-3))
///     True
#[pyfunction]
#[pyo3(signature = (features, poses, size, camera_matrix, dist_coeffs=None, fisheye=false,
                    neighbors=30))]
#[allow(clippy::too_many_arguments)]
fn build_map(
    py: Python<'_>,
    features: &Bound<'_, PyAny>,
    poses: &Bound<'_, PyAny>,
    size: (u32, u32),
    camera_matrix: &Bound<'_, PyAny>,
    dist_coeffs: Option<&Bound<'_, PyAny>>,
    fisheye: bool,
    neighbors: usize,
) -> PyResult<LandmarkMap> {
    let camera = Camera::read(size, camera_matrix, dist_coeffs, fisheye)?;
    require("neighbors", neighbors, neighbors > 0, "at least 1")?;
    let views = read_features(features)?;
    let poses: Vec<Pose> = poses
        .try_iter()?
        .enumerate()
        .map(|(i, item)| pose(&format!("poses[{i}]"), &item?))
        .collect::<PyResult<_>>()?;
    same_length("poses", poses.len(), views.len())?;
    run(py, "build_map", || {
        let views = poses.into_iter().zip(views).enumerate();
        let (views, kept) = camera.posed(views.map(|(i, (pose, view))| (i, pose, view)))?;
        let config = TriangulationConfig {
            neighbors,
            ..TriangulationConfig::default()
        };
        let points = Triangulation::new(&views, &camera.intrinsics, &config);
        Ok::<_, Error>(LandmarkMap::new(points, views, &kept))
    })
}

/// Make a map from what `sfm.map_views` found, or `sfm.map_photos` with photos of one camera,
/// to locate more images in it.
///
/// Args:
///     reconstruction: one of the maps.
///     features: the features it was made from.
///     size: the size given with them.
///     camera_matrix: the camera matrix given to `map_views` or found by `map_photos`.
///     dist_coeffs: the distortion, likewise.
///     fisheye: the same as there.
///
/// Returns:
///     A LandmarkMap in the frame and the unit of the reconstruction, with its points.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import features, localization, sfm
///     >>> rng = np.random.default_rng(0)
///     >>> points = rng.uniform([-1, -1, 4], [2, 1, 7], (200, 3))
///     >>> descriptors = rng.integers(0, 256, (200, 32), np.uint8)
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> views = []
///     >>> for i in range(4):  # a camera that moves to the right
///     ...     p = (points - [0.2 * i, 0, 0]) @ K.T
///     ...     views.append((features.KeyPoints(p[:, :2] / p[:, 2:]), descriptors))
///     >>> scene = sfm.map_views(views, (640, 480), K)[0]
///     >>> world = localization.map_from_reconstruction(scene, views, (640, 480), K)
///     >>> location = world.localize(*views[2], (640, 480), K)
///     >>> bool(np.allclose(location.pose, scene.poses[2], atol=1e-3))
///     True
#[pyfunction]
#[pyo3(signature = (reconstruction, features, size, camera_matrix, dist_coeffs=None,
                    fisheye=false))]
fn map_from_reconstruction(
    py: Python<'_>,
    reconstruction: PyRef<'_, Reconstruction>,
    features: &Bound<'_, PyAny>,
    size: (u32, u32),
    camera_matrix: &Bound<'_, PyAny>,
    dist_coeffs: Option<&Bound<'_, PyAny>>,
    fisheye: bool,
) -> PyResult<LandmarkMap> {
    let camera = Camera::read(size, camera_matrix, dist_coeffs, fisheye)?;
    let features = read_features(features)?;
    let world = &reconstruction.inner;
    let unknown =
        |&(view, keypoint): &(usize, usize)| features.get(view).is_none_or(|f| keypoint >= f.len());
    if world
        .view_indices()
        .iter()
        .any(|&view| view >= features.len())
        || world.observations.iter().flatten().any(unknown)
    {
        return Err(value_error(
            "features",
            "expected those that the reconstruction was made from",
        ));
    }
    run(py, "map_from_reconstruction", || {
        let views = world.cameras.iter();
        let (views, kept) =
            camera.posed(views.map(|&(view, pose)| (view, pose, features[view].clone())))?;
        let points = with_points(&world.points, &world.observations, &views, &kept);
        Ok::<_, Error>(LandmarkMap::new(points, views, &kept))
    })
}

/// The views of a map: the caller's number of each, and that of each keypoint that is left
/// after the correction for the lens, ascending.
type Kept = Vec<(usize, Vec<usize>)>;

/// Known points with the descriptors of the views that see them.
fn with_points(
    points: &[Point3<f64>],
    observations: &[Vec<(usize, usize)>],
    views: &[PosedView],
    kept: &Kept,
) -> Triangulation {
    let index_of: HashMap<usize, usize> = kept
        .iter()
        .enumerate()
        .map(|(i, (number, _))| (*number, i))
        .collect();
    let place = |&(view, keypoint): &(usize, usize)| {
        let index = *index_of.get(&view)?;
        Some((index, kept[index].1.binary_search(&keypoint).ok()?))
    };
    let mut found = Triangulation::default();
    for (&position, seen) in points.iter().zip(observations) {
        let seen: Vec<(usize, usize)> = seen.iter().filter_map(place).collect();
        let descriptors = seen.iter();
        found.landmarks.push(Landmark {
            position,
            descriptors: descriptors
                .map(|&(view, i)| views[view].descriptors.descriptors[i].clone())
                .collect(),
        });
        found.observations.push(seen);
    }
    found
}

impl LandmarkMap {
    fn new(points: Triangulation, views: Vec<PosedView>, kept: &Kept) -> Self {
        let observations = points.observations.iter().enumerate();
        Self {
            observations: observations
                .flat_map(|(point, seen)| {
                    seen.iter().map(move |&(view, i)| {
                        let (number, keypoints) = &kept[view];
                        [point as i64, *number as i64, keypoints[i] as i64]
                    })
                })
                .collect(),
            views: kept.iter().map(|(number, _)| *number).collect(),
            descriptor_bytes: views
                .iter()
                .find_map(|view| view.descriptors.descriptors.first())
                .map_or(1, |d| d.data.len()),
            database: points.into_database(views, None),
        }
    }
}

/// The camera that took the images.
struct Camera {
    intrinsics: CameraIntrinsics,
    lens: Option<cv_slam::Lens>,
}

impl Camera {
    fn read(
        size: (u32, u32),
        camera_matrix: &Bound<'_, PyAny>,
        dist_coeffs: Option<&Bound<'_, PyAny>>,
        fisheye: bool,
    ) -> PyResult<Self> {
        let (width, height) = checked_size("size", size)?;
        let [fx, fy, cx, cy] = pinhole("camera_matrix", camera_matrix)?;
        Ok(Self {
            intrinsics: CameraIntrinsics::new(fx, fy, cx, cy, width, height),
            lens: dist_coeffs
                .map(|c| lens("dist_coeffs", c, fisheye))
                .transpose()?,
        })
    }

    /// Move the keypoints to where a pinhole camera sees them. Returns which are left: the
    /// lens model has no inverse far outside the image.
    fn correct(&self, features: &mut Descriptors) -> Result<Vec<usize>, Error> {
        match &self.lens {
            Some(lens) => Ok(lens.correct(features, &self.intrinsics)?),
            None => Ok((0..features.len()).collect()),
        }
    }

    fn posed(
        &self,
        views: impl Iterator<Item = (usize, Pose, Descriptors)>,
    ) -> Result<(Vec<PosedView>, Kept), Error> {
        let mut posed = Vec::new();
        let mut kept = Vec::new();
        for (number, pose, mut descriptors) in views {
            kept.push((number, self.correct(&mut descriptors)?));
            posed.push(PosedView { pose, descriptors });
        }
        Ok((posed, kept))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LandmarkMap>()?;
    m.add_class::<Location>()?;
    functions!(m, build_map, map_from_reconstruction);
    Ok(())
}
