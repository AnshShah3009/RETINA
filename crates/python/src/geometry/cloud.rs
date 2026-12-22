//! `PointCloud` and the functions that filter, describe and segment one.

use cv_core::point_cloud::PointCloud;
use nalgebra::{Point3, Vector3};
use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;

use crate::errors::Error;
use crate::helpers::{
    array1, choice, finite, index_array, pinhole, points, positive, read, require, rows, run,
    same_length, value_error, vectors,
};
use crate::runtime;

pub(super) type Points<'py> = Bound<'py, PyArray2<f32>>;
type Indices<'py> = Bound<'py, PyArray1<i64>>;

/// Points with optional normals and colors.
///
/// Args:
///     points: (N, 3) float32.
///     normals: (N, 3) float32, one per point.
///     colors: (N, 3) float32 in [0, 1], RGB, one per point.
///
/// `points`, `normals` and `colors` are copies: change a cloud by assigning to
/// `normals` or `colors`, or by making a new one. `len(cloud)` is the number of points.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> cloud = geometry.PointCloud(np.zeros((5, 3), np.float32))
///     >>> cloud.colors = np.ones((5, 3), np.float32)
///     >>> cloud
///     PointCloud(5 points, colors)
#[pyclass(module = "cv_native.geometry", name = "PointCloud")]
#[derive(Clone)]
pub struct PyPointCloud(pub PointCloud);

#[pymethods]
impl PyPointCloud {
    #[new]
    #[pyo3(signature = (points, normals=None, colors=None))]
    fn new(
        points: &Bound<'_, PyAny>,
        normals: Option<&Bound<'_, PyAny>>,
        colors: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut cloud = Self(PointCloud::new(crate::helpers::points("points", points)?));
        cloud.set_normals(normals)?;
        cloud.set_colors(colors)?;
        Ok(cloud)
    }

    /// The points, (N, 3) float32.
    #[getter]
    fn points<'py>(&self, py: Python<'py>) -> PyResult<Points<'py>> {
        rows(py, self.0.points.iter().map(|&p| p.into()))
    }

    /// The normals, (N, 3) float32, or None.
    #[getter]
    fn normals<'py>(&self, py: Python<'py>) -> PyResult<Option<Points<'py>>> {
        normals_to_py(py, self.0.normals.as_deref())
    }

    #[setter]
    fn set_normals(&mut self, normals: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.0.normals = normals
            .map(|n| vectors("normals", n, Some(self.0.len())))
            .transpose()?;
        Ok(())
    }

    /// The colors, (N, 3) float32 RGB in [0, 1], or None.
    #[getter]
    fn colors<'py>(&self, py: Python<'py>) -> PyResult<Option<Points<'py>>> {
        colors_to_py(py, self.0.colors.as_deref())
    }

    #[setter]
    fn set_colors(&mut self, colors: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.0.colors = read_colors(colors, self.0.len())?;
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    fn __repr__(&self) -> String {
        let normals = self.0.normals.as_ref().map_or("", |_| ", normals");
        let colors = self.0.colors.as_ref().map_or("", |_| ", colors");
        format!("PointCloud({} points{normals}{colors})", self.0.len())
    }
}

/// One color per item, or none.
pub(super) fn read_colors(
    colors: Option<&Bound<'_, PyAny>>,
    count: usize,
) -> PyResult<Option<Vec<Point3<f32>>>> {
    let Some(colors) = colors else {
        return Ok(None);
    };
    let colors = points("colors", colors)?;
    same_length("colors", colors.len(), count)?;
    Ok(Some(colors))
}

pub(super) fn normals_to_py<'py>(
    py: Python<'py>,
    normals: Option<&[Vector3<f32>]>,
) -> PyResult<Option<Points<'py>>> {
    normals
        .map(|n| rows(py, n.iter().map(|&n| n.into())))
        .transpose()
}

pub(super) fn colors_to_py<'py>(
    py: Python<'py>,
    colors: Option<&[Point3<f32>]>,
) -> PyResult<Option<Points<'py>>> {
    colors
        .map(|c| rows(py, c.iter().map(|&c| c.into())))
        .transpose()
}

/// A `cloud` argument: a `PointCloud`, or an `(N, 3)` float32 array of points.
pub(super) fn read_cloud(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<PointCloud> {
    if let Ok(cloud) = obj.cast::<PyPointCloud>() {
        return Ok(cloud.borrow().0.clone());
    }
    Ok(PointCloud::new(points(name, obj)?))
}

/// Like [`read_cloud`], for functions that cannot work without normals.
pub(super) fn read_cloud_with_normals(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<PointCloud> {
    let cloud = read_cloud(name, obj)?;
    if cloud.normals.is_none() {
        return Err(value_error(
            name,
            "expected a PointCloud with normals; set them from estimate_normals()",
        ));
    }
    Ok(cloud)
}

fn to_f64(points: &[Point3<f32>]) -> Vec<Point3<f64>> {
    points.iter().map(|p| p.cast()).collect()
}

/// The filtered cloud and the indices of its points in the original.
fn filtered(
    py: Python<'_>,
    (cloud, kept): (PointCloud, Vec<usize>),
) -> (PyPointCloud, Indices<'_>) {
    (PyPointCloud(cloud), index_array(py, kept))
}

/// Average the points in each cube of a regular grid.
///
/// Args:
///     cloud: PointCloud or (N, 3) float32.
///     voxel_size: side of the cubes, in the units of the points.
///
/// Returns:
///     A PointCloud with one point per occupied cube; normals and colors are averaged too.
///     The order of the points is not specified.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> points = np.array([[0.1, 0.1, 0.1], [0.3, 0.1, 0.1], [2, 2, 2]], np.float32)
///     >>> len(geometry.voxel_down_sample(points, voxel_size=1.0))
///     2
#[pyfunction]
fn voxel_down_sample(
    py: Python<'_>,
    cloud: &Bound<'_, PyAny>,
    voxel_size: f32,
) -> PyResult<PyPointCloud> {
    let cloud = read_cloud("cloud", cloud)?;
    positive("voxel_size", voxel_size)?;
    run(py, "voxel_down_sample", || {
        Ok(PyPointCloud(cv_pointcloud::voxel_down_sample(
            &cloud, voxel_size,
        )))
    })
}

/// Remove points that are far from their neighbours compared with the rest of the cloud.
///
/// Args:
///     cloud: PointCloud or (N, 3) float32.
///     nb_neighbors: number of nearest points to average over, the point itself included.
///     std_ratio: keep points whose average distance is below mean + std_ratio * std.
///
/// Returns:
///     (cloud, indices): the points that were kept, and their int64 indices in the input.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> points = np.random.default_rng(0).normal(size=(100, 3)).astype(np.float32)
///     >>> points[7] = 50
///     >>> kept, indices = geometry.remove_statistical_outliers(points, 10, 2.0)
///     >>> 7 in indices
///     False
#[pyfunction]
#[pyo3(signature = (cloud, nb_neighbors=20, std_ratio=2.0))]
fn remove_statistical_outliers<'py>(
    py: Python<'py>,
    cloud: &Bound<'py, PyAny>,
    nb_neighbors: usize,
    std_ratio: f64,
) -> PyResult<(PyPointCloud, Indices<'py>)> {
    let cloud = read_cloud("cloud", cloud)?;
    require(
        "nb_neighbors",
        nb_neighbors,
        nb_neighbors > 0,
        "a positive number",
    )?;
    positive("std_ratio", std_ratio)?;
    let kept = run(py, "remove_statistical_outliers", || {
        Ok(cv_pointcloud::remove_statistical_outliers(
            &cloud,
            nb_neighbors,
            std_ratio,
        ))
    })?;
    Ok(filtered(py, kept))
}

/// Remove points with fewer than `nb_points` other points within `radius`.
///
/// Args:
///     cloud: PointCloud or (N, 3) float32, finite.
///     nb_points: number of neighbours a point needs, not counting itself.
///     radius: search radius, in the units of the points.
///
/// Returns:
///     (cloud, indices): the points that were kept, and their int64 indices in the input.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> points = np.array([[0, 0, 0], [0.1, 0, 0], [9, 9, 9]], np.float32)
///     >>> geometry.remove_radius_outliers(points, nb_points=1, radius=0.5)[1]
///     array([0, 1])
#[pyfunction]
fn remove_radius_outliers<'py>(
    py: Python<'py>,
    cloud: &Bound<'py, PyAny>,
    nb_points: usize,
    radius: f32,
) -> PyResult<(PyPointCloud, Indices<'py>)> {
    let cloud = read_cloud("cloud", cloud)?;
    finite("cloud", &cloud.points)?;
    positive("radius", radius)?;
    let kept = run(py, "remove_radius_outliers", || {
        Ok(cv_pointcloud::remove_radius_outliers(
            &cloud, radius, nb_points,
        ))
    })?;
    Ok(filtered(py, kept))
}

/// Find the points inside an axis-aligned box, its sides included.
///
/// Args:
///     cloud: PointCloud or (N, 3) float32.
///     min_bound, max_bound: opposite corners (x, y, z) of the box.
///
/// Returns:
///     Their indices, (M,) int64. NaN points are outside every box.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> points = np.array([[0, 0, 0], [1, 1, 1], [5, 5, 5]], np.float32)
///     >>> points[geometry.crop_indices(points, (0, 0, 0), (2, 2, 2))].shape
///     (2, 3)
#[pyfunction]
fn crop_indices<'py>(
    py: Python<'py>,
    cloud: &Bound<'py, PyAny>,
    min_bound: [f64; 3],
    max_bound: [f64; 3],
) -> PyResult<Indices<'py>> {
    let cloud = read_cloud("cloud", cloud)?;
    let kept = run(py, "crop_indices", || {
        let (_, kept) =
            cv_3d::crop_aabb(&to_f64(&cloud.points), &min_bound.into(), &max_bound.into());
        Ok(kept)
    })?;
    Ok(index_array(py, kept))
}

type NormalMethod = fn(&[Point3<f32>], usize) -> Vec<Vector3<f32>>;

const NORMAL_METHODS: &[(&str, NormalMethod)] = &[
    ("auto", cv_3d::estimate_normals_auto),
    ("cpu", cv_3d::estimate_normals_cpu),
    ("gpu", cv_3d::estimate_normals_gpu),
    ("gpu_tiled", cv_3d::estimate_normals_gpu_tiled),
    ("hybrid", cv_3d::estimate_normals_hybrid),
    ("kdtree", cv_3d::estimate_normals_cpu_kdtree),
    ("approx_integral", |points, _| {
        cv_3d::estimate_normals_approx_integral(points)
    }),
];

/// Estimate a surface normal at every point from its nearest neighbours.
///
/// Args:
///     cloud: PointCloud or (N, 3) float32.
///     k: number of neighbours, at least 3.
///     method: "auto" uses the GPU when there is one and `runtime` allows it. "cpu" and
///         "kdtree" are the CPU versions (approximate and exact neighbours), "gpu",
///         "gpu_tiled" and "hybrid" the GPU versions, which fall back to the CPU without a
///         GPU. "approx_integral" is a fast estimate for points stored in scan order; it
///         ignores `k`.
///
/// Returns:
///     Unit normals, (N, 3) float32. Their sign is arbitrary, see `orient_normals`.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> x, y = np.meshgrid(np.arange(10.0), np.arange(10.0))
///     >>> plane = np.stack([x, y, 0 * x], -1).reshape(-1, 3).astype(np.float32)
///     >>> cloud = geometry.PointCloud(plane)
///     >>> cloud.normals = geometry.estimate_normals(cloud, k=8, method="cpu")
///     >>> bool(np.allclose(np.abs(cloud.normals[:, 2]), 1, atol=1e-4))
///     True
#[pyfunction]
#[pyo3(signature = (cloud, k=15, method="auto"))]
fn estimate_normals<'py>(
    py: Python<'py>,
    cloud: &Bound<'py, PyAny>,
    k: usize,
    method: &str,
) -> PyResult<Points<'py>> {
    let cloud = read_cloud("cloud", cloud)?;
    require("k", k, k >= 3, "at least 3 neighbours")?;
    let method = match method {
        "auto" if runtime::cpu_only() => "cpu",
        other => other,
    };
    let estimate = choice("method", method, NORMAL_METHODS)?;
    let normals = run(py, "estimate_normals", || Ok(estimate(&cloud.points, k)))?;
    rows(py, normals.into_iter().map(Into::into))
}

/// Flip normals so that neighbouring points agree on which side is outside.
///
/// Args:
///     cloud: PointCloud with normals.
///     k: number of neighbours that vote.
///
/// Returns:
///     The normals with their signs changed, (N, 3) float32.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> x, y = np.meshgrid(np.arange(5.0), np.arange(5.0))
///     >>> plane = np.stack([x, y, 0 * x], -1).reshape(-1, 3).astype(np.float32)
///     >>> normals = np.tile(np.float32([0, 0, 1]), (25, 1))
///     >>> normals[3] *= -1
///     >>> cloud = geometry.PointCloud(plane, normals)
///     >>> len(np.unique(geometry.orient_normals(cloud, k=6)[:, 2]))
///     1
#[pyfunction]
#[pyo3(signature = (cloud, k=15))]
fn orient_normals<'py>(
    py: Python<'py>,
    cloud: &Bound<'py, PyAny>,
    k: usize,
) -> PyResult<Points<'py>> {
    let mut cloud = read_cloud_with_normals("cloud", cloud)?;
    require("k", k, k > 0, "a positive number")?;
    let normals = run(py, "orient_normals", || {
        cv_pointcloud::orient_normals(&mut cloud, k);
        Ok(cloud.normals.unwrap_or_default())
    })?;
    rows(py, normals.into_iter().map(Into::into))
}

/// Compute normals from the neighbouring pixels of a depth image.
///
/// Args:
///     depth: (H, W) float32, depth along the optical axis.
///     camera_matrix: (3, 3) float64 pinhole matrix.
///
/// Returns:
///     Unit normals that face the camera, (H, W, 3) float32.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> K = np.array([[100.0, 0, 8], [0, 100.0, 8], [0, 0, 1]])
///     >>> wall = np.full((16, 16), 2.0, np.float32)
///     >>> geometry.estimate_normals_from_depth(wall, K)[8, 8].round(3) + 0.0
///     array([ 0.,  0., -1.], dtype=float32)
#[pyfunction]
fn estimate_normals_from_depth<'py>(
    py: Python<'py>,
    depth: &Bound<'py, PyAny>,
    camera_matrix: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, numpy::PyArrayDyn<f32>>> {
    let depth = read::<f32>("depth", depth, "(H, W)")?;
    let [fx, fy, cx, cy] = pinhole("camera_matrix", camera_matrix)?.map(|v| v as f32);
    let (h, w) = (depth.shape[0], depth.shape[1]);
    let normals = run(py, "estimate_normals_from_depth", || {
        let normals = cv_3d::estimate_normals_from_depth(&depth.data, w, h, fx, fy, cx, cy);
        Ok(normals.iter().flat_map(|n| [n.x, n.y, n.z]).collect())
    })?;
    crate::helpers::array_nd(py, normals, &[h, w, 3])
}

/// Find the largest plane with RANSAC.
///
/// Args:
///     cloud: PointCloud or (N, 3) float32.
///     distance_threshold: largest distance of an inlier from the plane.
///     num_iterations: number of planes to try.
///
/// Returns:
///     (plane, indices): the coefficients (a, b, c, d) of ax + by + cz + d = 0, (4,)
///     float64, and the int64 indices of the inliers.
///
/// Raises:
///     RuntimeError: no plane was found, for example because all points are on a line.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> points = np.random.default_rng(0).random((200, 3), np.float32)
///     >>> points[:150, 2] = 0.5
///     >>> plane, inliers = geometry.segment_plane(points, 0.01, num_iterations=200)
///     >>> len(inliers) >= 150
///     True
#[pyfunction]
#[pyo3(signature = (cloud, distance_threshold, num_iterations=1000))]
fn segment_plane<'py>(
    py: Python<'py>,
    cloud: &Bound<'py, PyAny>,
    distance_threshold: f32,
    num_iterations: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Indices<'py>)> {
    let cloud = read_cloud("cloud", cloud)?;
    positive("distance_threshold", distance_threshold)?;
    let count = cloud.len();
    require("cloud", count, count >= 3, "at least 3 points")?;
    let (plane, inliers) = run(py, "segment_plane", || {
        let (plane, inliers) =
            cv_pointcloud::segment_plane(&cloud, distance_threshold, 3, num_iterations);
        let plane = plane.ok_or_else(|| Error::Runtime("no plane found".into()))?;
        Ok((plane, inliers))
    })?;
    Ok((
        array1(py, plane.map(f64::from).to_vec()),
        index_array(py, inliers),
    ))
}

/// Group points that are close together, with DBSCAN.
///
/// Args:
///     cloud: PointCloud or (N, 3) float32, finite.
///     eps: distance within which points are neighbours.
///     min_points: number of neighbours that start a cluster.
///
/// Returns:
///     The cluster of each point, (N,) int32, counted from 0; -1 is noise.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> points = np.array([[0, 0, 0], [0.1, 0, 0], [5, 0, 0], [5.1, 0, 0]], np.float32)
///     >>> geometry.cluster_dbscan(points, eps=0.5, min_points=2)
///     array([0, 0, 1, 1], dtype=int32)
#[pyfunction]
fn cluster_dbscan<'py>(
    py: Python<'py>,
    cloud: &Bound<'py, PyAny>,
    eps: f32,
    min_points: usize,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let cloud = read_cloud("cloud", cloud)?;
    finite("cloud", &cloud.points)?;
    positive("eps", eps)?;
    let labels = run(py, "cluster_dbscan", || {
        Ok(cv_pointcloud::cluster_dbscan(&cloud, eps, min_points))
    })?;
    Ok(array1(py, labels))
}

/// Find the points that are not hidden behind others, seen from `viewpoint`.
///
/// Args:
///     cloud: PointCloud or (N, 3) float32, at least 4 points that are not on one plane.
///     viewpoint: (x, y, z) of the camera.
///     radius: radius of the spherical flip; larger keeps more points. 0 chooses it from the
///         size of the cloud.
///
/// Returns:
///     The indices of the visible points, (M,) int64.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> cube = np.stack(np.meshgrid([0, 1], [0, 1], [0, 1]), -1).reshape(-1, 3)
///     >>> visible = geometry.hidden_point_removal(cube.astype(np.float32), (0.5, 0.5, 9))
///     >>> set(cube[visible][:, 2].tolist()) >= {1}
///     True
#[pyfunction]
#[pyo3(signature = (cloud, viewpoint, radius=0.0))]
fn hidden_point_removal<'py>(
    py: Python<'py>,
    cloud: &Bound<'py, PyAny>,
    viewpoint: [f64; 3],
    radius: f64,
) -> PyResult<Indices<'py>> {
    let cloud = read_cloud("cloud", cloud)?;
    finite("cloud", &cloud.points)?;
    require(
        "radius",
        radius,
        radius >= 0.0,
        "a number that is not negative",
    )?;
    let visible = run(py, "hidden_point_removal", || {
        cv_3d::hidden_point_removal::hidden_point_removal(
            &to_f64(&cloud.points),
            &viewpoint.into(),
            radius,
        )
        .map(|r| r.visible_indices)
        .map_err(Error::Value)
    })?;
    Ok(index_array(py, visible))
}

/// Compute an axis-aligned bounding box.
///
/// Args:
///     cloud: PointCloud or (N, 3) float32, not empty.
///
/// Returns:
///     (2, 3) float64: the smallest and the largest corner.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> geometry.axis_aligned_bounds(np.array([[0, 5, 1], [2, 3, 1]], np.float32))
///     array([[0., 3., 1.],
///            [2., 5., 1.]])
#[pyfunction]
fn axis_aligned_bounds<'py>(
    py: Python<'py>,
    cloud: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let cloud = read_cloud("cloud", cloud)?;
    require("cloud", cloud.len(), !cloud.is_empty(), "at least 1 point")?;
    let (min, max) = run(py, "axis_aligned_bounds", || {
        Ok(cv_3d::compute_aabb(&to_f64(&cloud.points)))
    })?;
    rows(py, [min.into(), max.into()])
}

/// Compute a bounding box aligned with the principal axes of the points.
///
/// Args:
///     cloud: PointCloud or (N, 3) float32, not empty and finite.
///
/// Returns:
///     (center, axes, half_extents): (3,) float64; (3, 3) float64 with one unit axis per
///     row; (3,) float64 with half the size along each axis.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> points = np.array([[0, 0, 0], [4, 0, 0], [0, 2, 0], [4, 2, 0]], np.float32)
///     >>> center, axes, half_extents = geometry.oriented_bounds(points)
///     >>> center.round(6), half_extents.round(6)
///     (array([2., 1., 0.]), array([2., 1., 0.]))
#[pyfunction]
#[allow(clippy::type_complexity)]
fn oriented_bounds<'py>(
    py: Python<'py>,
    cloud: &Bound<'py, PyAny>,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let cloud = read_cloud("cloud", cloud)?;
    require("cloud", cloud.len(), !cloud.is_empty(), "at least 1 point")?;
    finite("cloud", &cloud.points)?;
    let obb = run(py, "oriented_bounds", || {
        Ok(cv_3d::compute_obb(&to_f64(&cloud.points)))
    })?;
    Ok((
        array1(py, obb.center.iter().copied().collect()),
        rows(py, obb.axes.map(Into::into))?,
        array1(py, obb.extents.iter().copied().collect()),
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPointCloud>()?;
    crate::functions!(
        m,
        voxel_down_sample,
        remove_statistical_outliers,
        remove_radius_outliers,
        crop_indices,
        estimate_normals,
        orient_normals,
        estimate_normals_from_depth,
        segment_plane,
        cluster_dbscan,
        hidden_point_removal,
        axis_aligned_bounds,
        oriented_bounds,
    );
    Ok(())
}
