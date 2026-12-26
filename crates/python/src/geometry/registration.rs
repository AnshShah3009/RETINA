//! Rigid registration of two point clouds (cv-registration) or RGB-D images (cv-3d).

use cv_3d::{OdometryMethod, OdometryOptions};
use cv_core::point_cloud::PointCloud;
use cv_registration::registration::{RobustLossType, global::FPFHFeature};
use cv_registration::{
    FastGlobalRegistrationOption, GlobalRegistrationResult, ICPResult, RansacRegistrationOption,
    registration as registration_functions,
};
use nalgebra::Matrix4;
use numpy::PyArray2;
use pyo3::prelude::*;

use super::cloud::{read_cloud, read_cloud_with_normals};
use crate::errors::Error;
use crate::helpers::{
    array2, choice, finite, image_size, indices, matrix, matrix_to_py, pinhole, points, positive,
    read, read_rgb, require, rows, run, value_error,
};
use crate::runtime;

/// A rigid transform that moves the source onto the target, and how well it fits.
///
/// Attributes:
///     transformation: (4, 4) float64; a source point p moves to T @ [p, 1].
///     fitness: fraction of the source points that have a target point within the maximum
///         distance. 1 is best.
///     inlier_rmse: root mean square distance of those pairs.
///     correspondences: (M, 2) int64 pairs of source and target indices that global
///         registration matched, None for ICP and odometry.
#[pyclass(module = "cv_native.geometry", frozen, get_all)]
pub struct RegistrationResult {
    transformation: Py<PyArray2<f64>>,
    fitness: f64,
    inlier_rmse: f64,
    correspondences: Option<Py<PyArray2<i64>>>,
}

impl RegistrationResult {
    fn new(
        py: Python<'_>,
        transformation: &Matrix4<f32>,
        fitness: f32,
        inlier_rmse: f32,
    ) -> PyResult<Self> {
        Ok(Self {
            transformation: matrix_to_py(py, transformation)?.unbind(),
            fitness: fitness.into(),
            inlier_rmse: inlier_rmse.into(),
            correspondences: None,
        })
    }

    fn icp(py: Python<'_>, r: &ICPResult) -> PyResult<Self> {
        Self::new(py, &r.transformation, r.fitness, r.inlier_rmse)
    }

    fn global(py: Python<'_>, r: GlobalRegistrationResult) -> PyResult<Self> {
        let pairs = r.correspondences.iter().map(|&(s, t)| [s as i64, t as i64]);
        Ok(Self {
            correspondences: Some(rows(py, pairs)?.unbind()),
            ..Self::new(py, &r.transformation, r.fitness, r.inlier_rmse)?
        })
    }
}

#[pymethods]
impl RegistrationResult {
    fn __repr__(&self) -> String {
        format!(
            "RegistrationResult(fitness={:.4}, inlier_rmse={:.4})",
            self.fitness, self.inlier_rmse
        )
    }
}

/// The pose to start from: the identity unless the caller has a better guess.
fn initial(init: Option<&Bound<'_, PyAny>>) -> PyResult<Matrix4<f32>> {
    init.map_or_else(
        || Ok(Matrix4::identity()),
        |init| Ok(matrix::<4, 4>("init", init)?.cast()),
    )
}

/// Both clouds of a registration, with finite points.
fn pair(
    source: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    target_normals: bool,
) -> PyResult<(PointCloud, PointCloud)> {
    let source = read_cloud("source", source)?;
    let target = if target_normals {
        read_cloud_with_normals("target", target)?
    } else {
        read_cloud("target", target)?
    };
    finite("source", &source.points)?;
    finite("target", &target.points)?;
    Ok((source, target))
}

fn no_overlap() -> Error {
    Error::Runtime(
        "registration failed: fewer than 3 pairs of points are within the maximum \
         correspondence distance; start closer or increase it"
            .into(),
    )
}

/// Align two clouds that are already close, with point-to-plane ICP.
///
/// Args:
///     source: PointCloud or (N, 3) float32, the cloud that moves.
///     target: PointCloud with normals.
///     max_correspondence_distance: ignore pairs of points further apart than this.
///     init: (4, 4) float64, the transform to start from; the identity when omitted.
///     max_iterations: the most iterations.
///
/// Returns:
///     A RegistrationResult for the pose that the iterations end at.
///
/// Raises:
///     RuntimeError: fewer than 3 points are within the distance at `init`.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> target = geometry.create_sphere((0, 0, 0), radius=1.0, num_points=2000)
///     >>> target = geometry.PointCloud(target.points * np.float32([1, 2, 3]))
///     >>> target.normals = geometry.estimate_normals(target)
///     >>> source = target.points - np.float32([0.02, 0.01, 0])
///     >>> result = geometry.registration_icp(source, target, 0.2)
///     >>> result.transformation[:3, 3].round(2) + 0.0
///     array([0.02, 0.01, 0.  ])
#[pyfunction]
#[pyo3(signature = (source, target, max_correspondence_distance, init=None, max_iterations=30))]
fn registration_icp(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    max_correspondence_distance: f32,
    init: Option<&Bound<'_, PyAny>>,
    max_iterations: usize,
) -> PyResult<RegistrationResult> {
    let (source, target) = pair(source, target, true)?;
    let distance = positive("max_correspondence_distance", max_correspondence_distance)?;
    let init = initial(init)?;
    let result = run(py, "registration_icp", || {
        let device = runtime::compute_device()?;
        Ok(registration_functions::registration_icp_point_to_plane_ctx(
            &source,
            &target,
            distance,
            &init,
            max_iterations,
            &device,
        )?)
    })?;
    RegistrationResult::icp(py, &result)
}

/// Align two clouds with point-to-plane ICP at several distances, coarse to fine.
///
/// Args:
///     source: PointCloud or (N, 3) float32, the cloud that moves.
///     target: PointCloud with normals.
///     max_correspondence_distances: one distance per stage, usually decreasing.
///     init: (4, 4) float64, the transform to start from; the identity when omitted.
///     max_iterations: the most iterations per stage.
///
/// Returns:
///     A RegistrationResult for the last stage that worked.
///
/// Raises:
///     RuntimeError: every stage had fewer than 3 pairs of points.
///
/// Example:
///     >>> from cv_native import geometry
///     >>> cloud = geometry.create_sphere((0, 0, 0), radius=1.0, num_points=500)
///     >>> geometry.registration_multi_scale_icp(cloud, cloud, [0.5, 0.1]).fitness
///     1.0
#[pyfunction]
#[pyo3(signature = (source, target, max_correspondence_distances, init=None, max_iterations=30))]
fn registration_multi_scale_icp(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    max_correspondence_distances: Vec<f32>,
    init: Option<&Bound<'_, PyAny>>,
    max_iterations: usize,
) -> PyResult<RegistrationResult> {
    let (source, target) = pair(source, target, true)?;
    for &distance in &max_correspondence_distances {
        positive("max_correspondence_distances", distance)?;
    }
    let init = initial(init)?;
    let result = run(py, "registration_multi_scale_icp", || {
        registration_functions::registration_multi_scale_icp(
            &source,
            &target,
            &max_correspondence_distances,
            &init,
            max_iterations,
        )
        .ok_or_else(no_overlap)
    })?;
    RegistrationResult::icp(py, &result)
}

/// Align two colored clouds that are already close, by shape and color together.
///
/// Color fixes the sliding that shape alone cannot, for example along a wall.
///
/// Args:
///     source: PointCloud with colors, the cloud that moves.
///     target: PointCloud with normals and colors.
///     max_correspondence_distance: ignore pairs of points further apart than this.
///     init: (4, 4) float64, the transform to start from; the identity when omitted.
///     max_iterations: the most iterations.
///     lambda_geometric: weight of shape against color, 0 to 1.
///
/// Returns:
///     A RegistrationResult.
///
/// Raises:
///     RuntimeError: fewer than 3 points are within the distance at `init`.
///
/// Example:
///     >>> from cv_native import geometry
///     >>> cloud = geometry.create_sphere((0, 0, 0), radius=1.0, num_points=500)
///     >>> cloud.colors = abs(cloud.points)
///     >>> geometry.registration_colored_icp(cloud, cloud, 0.2).fitness
///     1.0
#[pyfunction]
#[pyo3(signature = (
    source, target, max_correspondence_distance, init=None, max_iterations=30,
    lambda_geometric=0.968
))]
fn registration_colored_icp(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    max_correspondence_distance: f32,
    init: Option<&Bound<'_, PyAny>>,
    max_iterations: usize,
    lambda_geometric: f32,
) -> PyResult<RegistrationResult> {
    let (source, target) = pair(source, target, true)?;
    for (name, cloud) in [("source", &source), ("target", &target)] {
        if cloud.colors.is_none() {
            return Err(value_error(name, "expected a PointCloud with colors"));
        }
    }
    let distance = positive("max_correspondence_distance", max_correspondence_distance)?;
    require(
        "lambda_geometric",
        lambda_geometric,
        (0.0..=1.0).contains(&lambda_geometric),
        "0 to 1",
    )?;
    let init = initial(init)?;
    let r = run(py, "registration_colored_icp", || {
        cv_registration::registration_colored_icp(
            &source,
            &target,
            distance,
            &init,
            max_iterations,
            lambda_geometric,
        )
        .ok_or_else(no_overlap)
    })?;
    RegistrationResult::new(py, &r.transformation, r.fitness, r.inlier_rmse)
}

/// Align matched points when many of the matches are wrong, with graduated non-convexity.
///
/// The points may be any distance apart.
///
/// Args:
///     source, target: (N, 3) and (M, 3) float32, finite.
///     correspondences: (K, 2) int64, pairs of indices into source and target.
///     max_correspondence_distance: residual at which a pair counts as wrong.
///     loss: "geman_mcclure", "truncated" (truncated least squares) or "welsch".
///
/// Returns:
///     A RegistrationResult; its fitness is the fraction of the pairs that fit.
///
/// Raises:
///     RuntimeError: the pairs do not determine a transform.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> source = np.random.default_rng(0).random((50, 3), np.float32)
///     >>> pairs = np.stack([np.arange(50), np.arange(50)], 1)
///     >>> pairs[:10, 1] = pairs[9::-1, 1]
///     >>> result = geometry.registration_gnc(source, source + np.float32(2), pairs, 0.05)
///     >>> result.transformation[:3, 3].round(3)
///     array([2., 2., 2.])
#[pyfunction]
#[pyo3(signature = (
    source, target, correspondences, max_correspondence_distance, loss="geman_mcclure"
))]
fn registration_gnc(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    correspondences: &Bound<'_, PyAny>,
    max_correspondence_distance: f32,
    loss: &str,
) -> PyResult<RegistrationResult> {
    let source = points("source", source)?;
    let target = points("target", target)?;
    finite("source", &source)?;
    finite("target", &target)?;
    let flat = indices("correspondences", correspondences, "(K, 2)")?;
    let pairs: Vec<(usize, usize)> = flat
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[s, t]| (s, t))
        .collect();
    if let Some((s, t)) = pairs
        .iter()
        .find(|&&(s, t)| s >= source.len() || t >= target.len())
    {
        return Err(value_error(
            "correspondences",
            format!(
                "the pair ({s}, {t}) is out of range for {} source and {} target points",
                source.len(),
                target.len()
            ),
        ));
    }
    let distance = positive("max_correspondence_distance", max_correspondence_distance)?;
    let loss = match loss {
        "geman_mcclure" => RobustLossType::GemanMcClure,
        "truncated" => RobustLossType::TruncatedLeastSquares,
        "welsch" => RobustLossType::Welsch,
        _ => {
            return Err(value_error(
                "loss",
                format!("expected \"geman_mcclure\", \"truncated\" or \"welsch\", got {loss:?}"),
            ));
        }
    };
    let r = run(py, "registration_gnc", || {
        cv_registration::registration_gnc(&source, &target, &pairs, distance, loss).ok_or_else(
            || Error::Runtime("registration failed: the pairs do not determine a transform".into()),
        )
    })?;
    RegistrationResult::new(py, &r.transformation, r.fitness, r.inlier_rmse)
}

/// Describe the shape around every point with fast point feature histograms.
///
/// Args:
///     cloud: PointCloud, best with normals; they are estimated when missing.
///     radius: size of the neighbourhood, about 5 times the distance between points.
///
/// Returns:
///     (N, 33) float32.
///
/// Example:
///     >>> from cv_native import geometry
///     >>> cloud = geometry.create_sphere((0, 0, 0), radius=1.0, num_points=500)
///     >>> geometry.compute_fpfh(cloud, radius=0.3).shape
///     (500, 33)
#[pyfunction]
fn compute_fpfh<'py>(
    py: Python<'py>,
    cloud: &Bound<'py, PyAny>,
    radius: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let cloud = read_cloud("cloud", cloud)?;
    finite("cloud", &cloud.points)?;
    positive("radius", radius)?;
    let features = run(py, "compute_fpfh", || {
        let features = cv_registration::compute_fpfh_features(&cloud, radius)?;
        Ok(features.iter().flat_map(|f| f.histogram).collect())
    })?;
    array2(py, features, 33)
}

/// One FPFH row per point of `cloud`.
fn read_features(
    name: &str,
    obj: &Bound<'_, PyAny>,
    cloud: &PointCloud,
) -> PyResult<Vec<FPFHFeature>> {
    let input = read::<f32>(name, obj, &format!("({}, 33)", cloud.len()))?;
    Ok(input
        .data
        .as_chunks::<33>()
        .0
        .iter()
        .map(|&histogram| FPFHFeature { histogram })
        .collect())
}

/// Align two clouds from any starting position, with RANSAC on feature matches.
///
/// Refine the result with `registration_icp`. Look at the fitness: clouds that do not
/// overlap raise an error or give a low one, but large planes fit each other anywhere.
///
/// Args:
///     source, target: PointCloud or (N, 3) float32.
///     source_features, target_features: (N, 33) float32 from `compute_fpfh`.
///     max_correspondence_distance: distance within which a moved point counts as matched,
///         about 1.5 times the distance between points.
///     max_iterations: the most samples to try.
///     confidence: stop when a better sample would have been found with this probability.
///     mutual_filter: use only matches where each point is the best match of the other.
///     edge_length_similarity: drop a sample when the distances between its points differ
///         by more than this factor between the clouds, 0 to 1.
///     seed: the same seed gives the same result.
///
/// Returns:
///     A RegistrationResult with the feature matches that agree with it.
///
/// Raises:
///     RuntimeError: no transform was found.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> points = np.random.default_rng(0).random((300, 3), np.float32)
///     >>> features = geometry.compute_fpfh(points, radius=0.3)
///     >>> moved = points + np.float32([5, 0, 0])
///     >>> result = geometry.registration_ransac(points, moved, features, features, 0.05)
///     >>> result.transformation[:3, 3].round(3) + 0.0
///     array([5., 0., 0.])
#[pyfunction]
#[pyo3(signature = (
    source, target, source_features, target_features, max_correspondence_distance,
    max_iterations=100_000, confidence=0.999, mutual_filter=true, edge_length_similarity=0.9,
    seed=0
))]
#[allow(clippy::too_many_arguments)]
fn registration_ransac(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    source_features: &Bound<'_, PyAny>,
    target_features: &Bound<'_, PyAny>,
    max_correspondence_distance: f32,
    max_iterations: usize,
    confidence: f64,
    mutual_filter: bool,
    edge_length_similarity: f32,
    seed: u64,
) -> PyResult<RegistrationResult> {
    let (source, target) = pair(source, target, false)?;
    let source_features = read_features("source_features", source_features, &source)?;
    let target_features = read_features("target_features", target_features, &target)?;
    let share = |v: f64| (0.0..=1.0).contains(&v);
    let option = RansacRegistrationOption {
        max_correspondence_distance: positive(
            "max_correspondence_distance",
            max_correspondence_distance,
        )?,
        max_iterations,
        confidence: require("confidence", confidence, share(confidence), "0 to 1")?,
        mutual_filter,
        edge_length_similarity: require(
            "edge_length_similarity",
            edge_length_similarity,
            share(edge_length_similarity.into()),
            "0 to 1",
        )?,
        seed,
        ..Default::default()
    };
    let result = run(py, "registration_ransac", || {
        Ok(cv_registration::registration_ransac(
            &source,
            &target,
            &source_features,
            &target_features,
            &option,
        )?)
    })?;
    RegistrationResult::global(py, result)
}

/// Align two clouds from any starting position, with fast global registration.
///
/// Refine the result with `registration_icp`.
///
/// Args:
///     source, target: PointCloud or (N, 3) float32.
///     source_features, target_features: (N, 33) float32 from `compute_fpfh`.
///     max_correspondence_distance: distance within which a moved point counts as matched.
///     max_iterations: number of steps of the optimisation.
///     ratio: keep a feature match only when it is this much better than the second best.
///     max_correspondences: the most matches to use, taken at random from those that
///         keep the distances between their points.
///
/// Returns:
///     A RegistrationResult with its correspondences. Check its fitness: a pose is
///     returned for clouds that do not match, too.
///
/// Raises:
///     RuntimeError: no transform was found.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> points = np.random.default_rng(0).random((300, 3), np.float32)
///     >>> features = geometry.compute_fpfh(points, radius=0.3)
///     >>> result = geometry.registration_fgr(points, points, features, features, 0.05)
///     >>> result.fitness > 0.9
///     True
#[pyfunction]
#[pyo3(signature = (
    source, target, source_features, target_features, max_correspondence_distance,
    max_iterations=64, ratio=0.95, max_correspondences=1000
))]
#[allow(clippy::too_many_arguments)]
fn registration_fgr(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    source_features: &Bound<'_, PyAny>,
    target_features: &Bound<'_, PyAny>,
    max_correspondence_distance: f64,
    max_iterations: usize,
    ratio: f64,
    max_correspondences: usize,
) -> PyResult<RegistrationResult> {
    let (source, target) = pair(source, target, false)?;
    let source_features = read_features("source_features", source_features, &source)?;
    let target_features = read_features("target_features", target_features, &target)?;
    let option = FastGlobalRegistrationOption {
        maximum_correspondence_distance: positive(
            "max_correspondence_distance",
            max_correspondence_distance,
        )?,
        iteration_number: max_iterations,
        maximum_tuple_count: max_correspondences,
        tuple_scale: require("ratio", ratio, ratio > 0.0 && ratio <= 1.0, "0 to 1")?,
    };
    let result = run(py, "registration_fgr", || {
        Ok(
            registration_functions::registration_fgr_based_on_feature_matching(
                &source,
                &target,
                &source_features,
                &target_features,
                option,
            )?,
        )
    })?;
    RegistrationResult::global(py, result)
}

/// Measure how well a transform aligns two clouds.
///
/// Args:
///     source, target: PointCloud or (N, 3) float32.
///     transformation: (4, 4) float64.
///     max_correspondence_distance: distance within which a moved point counts as matched.
///
/// Returns:
///     A RegistrationResult holding `transformation`.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> points = np.random.default_rng(0).random((300, 3), np.float32)
///     >>> geometry.evaluate_registration(points, points, np.eye(4), 0.01)
///     RegistrationResult(fitness=1.0000, inlier_rmse=0.0000)
#[pyfunction]
fn evaluate_registration(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    transformation: &Bound<'_, PyAny>,
    max_correspondence_distance: f32,
) -> PyResult<RegistrationResult> {
    let (source, target) = pair(source, target, false)?;
    let transformation = matrix::<4, 4>("transformation", transformation)?.cast();
    let distance = positive("max_correspondence_distance", max_correspondence_distance)?;
    let (fitness, rmse) = run(py, "evaluate_registration", || {
        Ok(registration_functions::evaluate_registration(
            &source,
            &target,
            &transformation,
            distance,
        ))
    })?;
    RegistrationResult::new(py, &transformation, fitness, rmse)
}

/// Compute how strongly the matched points fix each direction of motion.
///
/// Args:
///     source, target: PointCloud or (N, 3) float32.
///     transformation: (4, 4) float64 that aligns them.
///     max_correspondence_distance: distance within which a moved point counts as matched.
///
/// Returns:
///     The (6, 6) float64 information matrix for a pose-graph edge, rotation first, then
///     translation.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> points = np.random.default_rng(0).random((300, 3), np.float32)
///     >>> float(geometry.registration_information(points, points, np.eye(4), 0.01)[5, 5])
///     300.0
#[pyfunction]
fn registration_information<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    target: &Bound<'py, PyAny>,
    transformation: &Bound<'py, PyAny>,
    max_correspondence_distance: f32,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (source, target) = pair(source, target, false)?;
    let transformation = matrix::<4, 4>("transformation", transformation)?.cast();
    let distance = positive("max_correspondence_distance", max_correspondence_distance)?;
    let information = run(py, "registration_information", || {
        Ok(
            registration_functions::get_information_matrix_from_point_clouds(
                &source,
                &target,
                &transformation,
                distance,
            ),
        )
    })?;
    matrix_to_py(py, &information)
}

const ODOMETRY_METHODS: &[(&str, OdometryMethod)] = &[
    ("point_to_plane", OdometryMethod::PointToPlane),
    ("intensity", OdometryMethod::Intensity),
    ("hybrid", OdometryMethod::Hybrid),
];

/// The motion of a depth camera between two images, `open3d.t.pipelines.odometry`.
///
/// Args:
///     source_depth, target_depth: (H, W) float32, in metres; a pixel without a measurement is
///         0 or NaN.
///     camera_matrix: (3, 3) of both images.
///     source_color, target_color: (H, W, 3) uint8, as seen by the depth camera. "intensity"
///         and "hybrid" need them.
///     method: "point_to_plane" compares the surfaces, "intensity" the brightness and "hybrid"
///         both. A flat wall holds the camera only by its texture.
///     max_distance: a point farther than this from the surface that it falls on was hidden or
///         has moved, and does not count.
///
/// Returns:
///     A RegistrationResult. Its transformation takes points of the source camera to the target
///     camera; the fitness is the fraction of the source points that lie within `max_distance`.
///
/// Raises:
///     RuntimeError: too few points of the images fit together.
///
/// Note:
///     The motion must be small, as between neighbouring images of a video. "point_to_plane" runs
///     on the GPU if there is one.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> v, u = np.mgrid[:120, :160].astype(np.float32)
///     >>> depth = 2 + 0.1 * np.sin(u / 9) * np.cos(v / 9)
///     >>> K = np.array([[150.0, 0, 79.5], [0, 150, 59.5], [0, 0, 1]])
///     >>> closer = geometry.rgbd_odometry(depth - 0.02, depth, K)
///     >>> bool(abs(closer.transformation[2, 3] - 0.02) < 0.002)
///     True
#[pyfunction]
#[pyo3(signature = (
    source_depth, target_depth, camera_matrix, source_color=None, target_color=None,
    method="point_to_plane", max_distance=0.07
))]
fn rgbd_odometry(
    py: Python<'_>,
    source_depth: &Bound<'_, PyAny>,
    target_depth: &Bound<'_, PyAny>,
    camera_matrix: &Bound<'_, PyAny>,
    source_color: Option<&Bound<'_, PyAny>>,
    target_color: Option<&Bound<'_, PyAny>>,
    method: &str,
    max_distance: f32,
) -> PyResult<RegistrationResult> {
    let source = read::<f32>("source_depth", source_depth, "(H, W)")?;
    let target = read::<f32>("target_depth", target_depth, "(H, W)")?;
    let (height, width) = image_size("source_depth", &source.shape)?;
    let same_size = |name: &str, shape: [usize; 2]| {
        if shape == source.shape[..] {
            return Ok(());
        }
        let problem = format!(
            "expected the size of source_depth, {:?}, got {shape:?}",
            source.shape
        );
        Err(value_error(name, problem))
    };
    same_size("target_depth", [target.shape[0], target.shape[1]])?;
    let [fx, fy, cx, cy] = pinhole("camera_matrix", camera_matrix)?.map(|v| v as f32);
    let options = OdometryOptions {
        method: choice("method", method, ODOMETRY_METHODS)?,
        max_distance: positive("max_distance", max_distance)?,
    };
    let colors = |name: &str, image: Option<&Bound<'_, PyAny>>| -> PyResult<Option<Vec<_>>> {
        if matches!(options.method, OdometryMethod::PointToPlane) {
            return Ok(None);
        }
        let image =
            image.ok_or_else(|| value_error(name, format!("{method} needs the colours")))?;
        let image = read_rgb(name, image)?;
        same_size(name, [image.height() as usize, image.width() as usize])?;
        Ok(Some(image.pixels().map(|p| p.0.into()).collect()))
    };
    let source_color = colors("source_color", source_color)?;
    let target_color = colors("target_color", target_color)?;
    let camera = cv_3d::tsdf::CameraIntrinsics::new(fx, fy, cx, cy, width, height);
    let found = run(py, "rgbd_odometry", || {
        cv_3d::compute_rgbd_odometry_with(
            &source.data,
            &target.data,
            source_color.as_deref(),
            target_color.as_deref(),
            &camera,
            width as usize,
            height as usize,
            &options,
            &runtime::runner()?,
        )
        .ok_or_else(|| {
            Error::Runtime("odometry failed: too few points of the two images fit together".into())
        })
    })?;
    RegistrationResult::new(py, &found.transformation, found.fitness, found.inlier_rmse)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RegistrationResult>()?;
    crate::functions!(
        m,
        registration_icp,
        registration_multi_scale_icp,
        registration_colored_icp,
        registration_gnc,
        registration_ransac,
        compute_fpfh,
        registration_fgr,
        evaluate_registration,
        registration_information,
        rgbd_odometry,
    );
    Ok(())
}
