//! Geometry of points and polygons in the plane (cv-geometry2d).

use cv_geometry2d::{Point2D, Polygon};
use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;

use crate::helpers::{array1, points2, require, rows, run};

fn read_points(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<Vec<Point2D>> {
    Ok(points2(name, obj)?
        .into_iter()
        .map(|[x, y]| Point2D::new(x, y))
        .collect())
}

/// Read a polygon and repeat its first vertex at the end, as `Polygon` expects.
fn read_polygon(obj: &Bound<'_, PyAny>) -> PyResult<Polygon> {
    let mut ring = read_points("polygon", obj)?;
    require(
        "polygon",
        ring.len(),
        ring.len() >= 3,
        "at least 3 vertices",
    )?;
    if ring.first() != ring.last() {
        ring.push(ring[0].clone());
    }
    Ok(Polygon::new(ring, vec![]))
}

/// Compute the convex hull of 2-D points.
///
/// Args:
///     points: (N, 2) float64; NaN points are ignored.
///
/// Returns:
///     The corners of the hull, (M, 2) float64, counter-clockwise with y up.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> points = np.array([[0.0, 0], [2, 0], [1, 1], [2, 2], [0, 2]])
///     >>> geometry.convex_hull_2d(points)
///     array([[0., 0.],
///            [2., 0.],
///            [2., 2.],
///            [0., 2.]])
#[pyfunction]
fn convex_hull_2d<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let points = read_points("points", points)?;
    let mut ring = run(py, "convex_hull_2d", || {
        Ok(cv_geometry2d::convex_hull(&points).exterior)
    })?;
    // The ring is closed: its last vertex repeats the first.
    ring.pop();
    rows(py, ring.iter().map(|p| [p.x, p.y]))
}

/// Triangulate 2-D points so that no point is inside the circle around a triangle.
///
/// Args:
///     points: (N, 2) float64; NaN and repeated points are left out.
///
/// Returns:
///     (M, 3) int64 indices into `points`, counter-clockwise with y up. Empty when the points
///     are on a line.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> square = np.array([[0.0, 0], [1, 0], [1, 1], [0, 1]])
///     >>> geometry.delaunay_2d(square).shape
///     (2, 3)
#[pyfunction]
fn delaunay_2d<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let points = read_points("points", points)?;
    let triangles = run(py, "delaunay_2d", || {
        Ok(cv_geometry2d::delaunay_triangulation(&points))
    })?;
    rows(py, triangles.into_iter().map(|t| t.map(|i| i as i64)))
}

/// Compute the area of a polygon.
///
/// Args:
///     polygon: (N, 2) float64 vertices in order, at least 3; repeating the first is optional.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> geometry.polygon_area(np.array([[0.0, 0], [4, 0], [4, 3]]))
///     6.0
#[pyfunction]
fn polygon_area(polygon: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(read_polygon(polygon)?.area())
}

/// Test which points are inside a polygon.
///
/// Args:
///     points: (N, 2) float64.
///     polygon: (M, 2) float64 vertices in order, at least 3.
///
/// Returns:
///     (N,) bool. For points exactly on an edge the answer is not specified.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> square = np.array([[0.0, 0], [2, 0], [2, 2], [0, 2]])
///     >>> geometry.points_in_polygon(np.array([[1.0, 1], [3, 1]]), square)
///     array([ True, False])
#[pyfunction]
fn points_in_polygon<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyAny>,
    polygon: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let points = read_points("points", points)?;
    let polygon = read_polygon(polygon)?;
    let inside = run(py, "points_in_polygon", || {
        Ok(points
            .iter()
            .map(|p| cv_geometry2d::point_in_polygon(p, &polygon))
            .collect())
    })?;
    Ok(array1(py, inside))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::functions!(
        m,
        convex_hull_2d,
        delaunay_2d,
        polygon_area,
        points_in_polygon,
    );
    Ok(())
}
