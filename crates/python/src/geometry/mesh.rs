//! `TriangleMesh`, surface reconstruction and mesh processing.

use cv_3d::mesh::{TriangleMesh, processing, reconstruction};
use cv_core::point_cloud::PointCloud;
use numpy::PyArray2;
use pyo3::prelude::*;

use super::cloud::{
    Points, PyPointCloud, colors_to_py, normals_to_py, read_cloud, read_cloud_with_normals,
    read_colors,
};
use crate::errors::Error;
use crate::helpers::{
    finite, fits_in_memory, indices, points, positive, require, rows, run, value_error, vectors,
};

/// Triangles over shared vertices, with optional vertex normals and colors.
///
/// Args:
///     vertices: (V, 3) float32.
///     faces: (F, 3) int64, the vertices of each triangle, counter-clockwise from outside.
///     normals: (V, 3) float32, one per vertex.
///     colors: (V, 3) float32 in [0, 1], RGB, one per vertex.
///
/// The array attributes are copies; assign to `normals` or `colors` to change them.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> vertices = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], np.float32)
///     >>> mesh = geometry.TriangleMesh(vertices, np.array([[0, 1, 2]]))
///     >>> mesh.surface_area
///     2.0
#[pyclass(module = "cv_native.geometry", name = "TriangleMesh")]
#[derive(Clone)]
pub struct PyTriangleMesh(pub TriangleMesh);

#[pymethods]
impl PyTriangleMesh {
    #[new]
    #[pyo3(signature = (vertices, faces, normals=None, colors=None))]
    fn new(
        vertices: &Bound<'_, PyAny>,
        faces: &Bound<'_, PyAny>,
        normals: Option<&Bound<'_, PyAny>>,
        colors: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let vertices = points("vertices", vertices)?;
        let corners = indices("faces", faces, "(F, 3)")?;
        if let Some(bad) = corners.iter().find(|&&i| i >= vertices.len()) {
            return Err(value_error(
                "faces",
                format!("vertex {bad} does not exist, there are {}", vertices.len()),
            ));
        }
        let faces = corners.as_chunks::<3>().0.to_vec();
        let mut mesh = Self(TriangleMesh::with_vertices_and_faces(vertices, faces));
        mesh.set_normals(normals)?;
        mesh.set_colors(colors)?;
        Ok(mesh)
    }

    /// The vertices, (V, 3) float32.
    #[getter]
    fn vertices<'py>(&self, py: Python<'py>) -> PyResult<Points<'py>> {
        rows(py, self.0.vertices.iter().map(|&p| p.into()))
    }

    /// The triangles, (F, 3) int64.
    #[getter]
    fn faces<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        rows(py, self.0.faces.iter().map(|f| f.map(|i| i as i64)))
    }

    /// The vertex normals, (V, 3) float32, or None.
    #[getter]
    fn normals<'py>(&self, py: Python<'py>) -> PyResult<Option<Points<'py>>> {
        normals_to_py(py, self.0.normals.as_deref())
    }

    #[setter]
    fn set_normals(&mut self, normals: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.0.normals = normals
            .map(|n| vectors("normals", n, Some(self.0.num_vertices())))
            .transpose()?;
        Ok(())
    }

    /// The vertex colors, (V, 3) float32 RGB in [0, 1], or None.
    #[getter]
    fn colors<'py>(&self, py: Python<'py>) -> PyResult<Option<Points<'py>>> {
        colors_to_py(py, self.0.colors.as_deref())
    }

    #[setter]
    fn set_colors(&mut self, colors: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.0.colors = read_colors(colors, self.0.num_vertices())?;
        Ok(())
    }

    /// Total area of the triangles.
    #[getter]
    fn surface_area(&self, py: Python<'_>) -> PyResult<f64> {
        run(py, "TriangleMesh.surface_area", || {
            Ok(self.0.surface_area().into())
        })
    }

    /// Set the vertex normals to the average normal of the adjacent triangles.
    fn compute_vertex_normals(&mut self, py: Python<'_>) -> PyResult<()> {
        let mesh = &mut self.0;
        run(py, "TriangleMesh.compute_vertex_normals", || {
            mesh.compute_vertex_normals();
            Ok(())
        })
    }

    /// Compute the unit normal of every triangle, (F, 3) float32.
    fn compute_face_normals<'py>(&self, py: Python<'py>) -> PyResult<Points<'py>> {
        let normals = run(py, "TriangleMesh.compute_face_normals", || {
            Ok(self.0.compute_face_normals())
        })?;
        rows(py, normals.into_iter().map(Into::into))
    }

    /// Draw random points from the surface, uniformly by area; other ones for every seed.
    #[pyo3(signature = (num_points, seed=0))]
    fn sample_points(
        &self,
        py: Python<'_>,
        num_points: usize,
        seed: u64,
    ) -> PyResult<PyPointCloud> {
        fits_in_memory("num_points", num_points, size_of::<[f32; 3]>())?;
        run(py, "TriangleMesh.sample_points", || {
            Ok(PyPointCloud(self.0.sample_points_seeded(num_points, seed)))
        })
    }

    /// Format the vertices and faces as a Wavefront OBJ file.
    fn to_obj(&self) -> String {
        let vertices = self
            .0
            .vertices
            .iter()
            .map(|v| format!("v {} {} {}\n", v.x, v.y, v.z));
        let faces = self
            .0
            .faces
            .iter()
            .map(|f| format!("f {} {} {}\n", f[0] + 1, f[1] + 1, f[2] + 1));
        vertices.chain(faces).collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "TriangleMesh({} vertices, {} faces)",
            self.0.num_vertices(),
            self.0.num_faces()
        )
    }
}

// ── Reconstruction ───────────────────────────────────────────────────────────

/// Make a PointCloud of evenly spread points on a sphere, with outward normals.
///
/// Args:
///     center: (x, y, z).
///     radius: radius of the sphere.
///     num_points: number of points.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> cloud = geometry.create_sphere((0, 0, 0), radius=2.0, num_points=100)
///     >>> bool(np.allclose(np.linalg.norm(cloud.points, axis=1), 2.0, atol=1e-5))
///     True
#[pyfunction]
fn create_sphere(
    py: Python<'_>,
    center: [f32; 3],
    radius: f32,
    num_points: usize,
) -> PyResult<PyPointCloud> {
    positive("radius", radius)?;
    require("num_points", num_points, num_points > 1, "at least 2")?;
    // A point and a normal each.
    fits_in_memory("num_points", num_points, 2 * size_of::<[f32; 3]>())?;
    run(py, "create_sphere", || {
        Ok(PyPointCloud(reconstruction::create_sphere_point_cloud(
            center.into(),
            radius,
            num_points,
        )))
    })
}

/// Reconstruct a surface by rolling a ball over the points.
///
/// Args:
///     cloud: PointCloud or (N, 3) float32, finite. Give it oriented normals unless the
///         surface is a height field; without normals they are estimated with positive z.
///     radius: radius of the ball, a little more than the distance between points.
///
/// Returns:
///     A TriangleMesh over the points of the cloud.
///
/// Example:
///     >>> from cv_native import geometry
///     >>> sphere = geometry.create_sphere((0, 0, 0), radius=1.0, num_points=500)
///     >>> mesh = geometry.ball_pivoting(sphere, radius=0.2)
///     >>> round(mesh.surface_area, 1)  # of 4 pi
///     12.5
#[pyfunction]
fn ball_pivoting(
    py: Python<'_>,
    cloud: &Bound<'_, PyAny>,
    radius: f32,
) -> PyResult<PyTriangleMesh> {
    reconstruct(
        py,
        "ball_pivoting",
        cloud,
        ("radius", radius),
        reconstruction::ball_pivoting,
    )
}

/// Reconstruct a surface with an alpha shape.
///
/// RETINA computes it by ball pivoting, so it equals `ball_pivoting(cloud, alpha)`.
///
/// Args:
///     cloud: PointCloud or (N, 3) float32, finite; see `ball_pivoting`.
///     alpha: radius of the ball.
///
/// Returns:
///     A TriangleMesh over the points of the cloud.
///
/// Example:
///     >>> from cv_native import geometry
///     >>> sphere = geometry.create_sphere((0, 0, 0), radius=1.0, num_points=500)
///     >>> geometry.alpha_shapes(sphere, alpha=0.2)
///     TriangleMesh(500 vertices, 996 faces)
#[pyfunction]
fn alpha_shapes(py: Python<'_>, cloud: &Bound<'_, PyAny>, alpha: f32) -> PyResult<PyTriangleMesh> {
    reconstruct(py, "alpha_shapes", cloud, ("alpha", alpha), |cloud, a| {
        reconstruction::alpha_shapes(cloud, a)
    })
}

fn reconstruct(
    py: Python<'_>,
    what: &str,
    cloud: &Bound<'_, PyAny>,
    (name, radius): (&str, f32),
    f: fn(&PointCloud, f32) -> TriangleMesh,
) -> PyResult<PyTriangleMesh> {
    let cloud = read_cloud("cloud", cloud)?;
    finite("cloud", &cloud.points)?;
    positive(name, radius)?;
    run(py, what, || Ok(PyTriangleMesh(f(&cloud, radius))))
}

/// Reconstruct a closed, smooth surface by solving a Poisson equation.
///
/// Args:
///     cloud: PointCloud with oriented normals, finite.
///     depth: the surface is computed on a grid of 2**depth cells per side, 1 to 8.
///
/// Returns:
///     A TriangleMesh; its vertices are not points of the cloud. Its triangles and normals
///     face the way the normals of the cloud do.
///
/// Raises:
///     RuntimeError: the points and normals do not enclose a surface.
///
/// Example:
///     >>> from cv_native import geometry
///     >>> sphere = geometry.create_sphere((0, 0, 0), radius=1.0, num_points=500)
///     >>> len(geometry.poisson(sphere, depth=4).faces) > 100
///     True
#[pyfunction]
#[pyo3(signature = (cloud, depth=6))]
fn poisson(py: Python<'_>, cloud: &Bound<'_, PyAny>, depth: usize) -> PyResult<PyTriangleMesh> {
    let cloud = read_cloud_with_normals("cloud", cloud)?;
    finite("cloud", &cloud.points)?;
    require("cloud", cloud.len(), !cloud.is_empty(), "at least 1 point")?;
    require("depth", depth, (1..=8).contains(&depth), "1 to 8")?;
    run(py, "poisson", || {
        reconstruction::poisson_reconstruction(&cloud, depth, 1.0)
            .map(PyTriangleMesh)
            .ok_or_else(|| Error::Runtime("poisson: the points do not enclose a surface".into()))
    })
}

// ── Processing ───────────────────────────────────────────────────────────────

/// Run an in-place mesh function on a copy.
fn processed(
    py: Python<'_>,
    what: &str,
    mesh: &PyTriangleMesh,
    f: impl FnOnce(&mut TriangleMesh) + Send,
) -> PyResult<PyTriangleMesh> {
    let mut mesh = mesh.clone();
    run(py, what, || {
        f(&mut mesh.0);
        Ok(mesh)
    })
}

/// Smooth a mesh by moving each vertex towards the average of its neighbours.
///
/// Args:
///     mesh: TriangleMesh.
///     iterations: number of passes.
///     strength: fraction of the way to move, 0 to 1. The mesh shrinks; see
///         `smooth_taubin`.
///
/// Returns:
///     A new TriangleMesh with recomputed normals.
///
/// Example:
///     >>> from cv_native import geometry
///     >>> sphere = geometry.create_sphere((0, 0, 0), radius=1.0, num_points=500)
///     >>> mesh = geometry.poisson(sphere, depth=4)
///     >>> geometry.smooth_laplacian(mesh, 5).surface_area < mesh.surface_area
///     True
#[pyfunction]
#[pyo3(signature = (mesh, iterations=1, strength=0.5))]
fn smooth_laplacian(
    py: Python<'_>,
    mesh: &PyTriangleMesh,
    iterations: usize,
    strength: f32,
) -> PyResult<PyTriangleMesh> {
    require(
        "strength",
        strength,
        (0.0..=1.0).contains(&strength),
        "0 to 1",
    )?;
    processed(py, "smooth_laplacian", mesh, |m| {
        processing::laplacian_smooth(m, iterations, strength);
    })
}

/// Smooth a mesh without shrinking it: a pass inwards, then a pass outwards.
///
/// Args:
///     mesh: TriangleMesh.
///     iterations: number of pairs of passes.
///     strength: step of the first pass, 0 to 1.
///     mu: step of the second pass, negative and larger in size than `strength`.
///
/// Returns:
///     A new TriangleMesh with recomputed normals.
///
/// Example:
///     >>> from cv_native import geometry
///     >>> sphere = geometry.create_sphere((0, 0, 0), radius=1.0, num_points=500)
///     >>> smooth = geometry.smooth_taubin(geometry.ball_pivoting(sphere, 0.2), 2)
///     >>> round(smooth.surface_area, 1)
///     12.5
#[pyfunction]
#[pyo3(signature = (mesh, iterations=1, strength=0.5, mu=-0.53))]
fn smooth_taubin(
    py: Python<'_>,
    mesh: &PyTriangleMesh,
    iterations: usize,
    strength: f32,
    mu: f32,
) -> PyResult<PyTriangleMesh> {
    require(
        "strength",
        strength,
        (0.0..=1.0).contains(&strength),
        "0 to 1",
    )?;
    require("mu", mu, mu.is_finite() && mu <= 0.0, "a negative number")?;
    processed(py, "smooth_taubin", mesh, |m| {
        processing::taubin_smooth(m, iterations, strength, mu);
    })
}

/// Reduce the number of triangles by collapsing the edges that change the surface least.
///
/// The cost of an edge is its quadric error (Garland and Heckbert 1997). The border of the
/// surface is held in place, no triangle is turned over, and colors are averaged.
///
/// Args:
///     mesh: TriangleMesh.
///     target_ratio: fraction of the triangles to keep, 0 to 1.
///
/// Returns:
///     A new TriangleMesh. It has more triangles than asked for if no edge can go without
///     folding or tearing the surface.
///
/// Example:
///     >>> from cv_native import geometry
///     >>> sphere = geometry.create_sphere((0, 0, 0), radius=1.0, num_points=500)
///     >>> mesh = geometry.ball_pivoting(sphere, 0.2)
///     >>> len(geometry.simplify_edge_collapse(mesh, 0.5).faces) <= 0.5 * len(mesh.faces)
///     True
#[pyfunction]
fn simplify_edge_collapse(
    py: Python<'_>,
    mesh: &PyTriangleMesh,
    target_ratio: f32,
) -> PyResult<PyTriangleMesh> {
    require(
        "target_ratio",
        target_ratio,
        (0.0..=1.0).contains(&target_ratio),
        "0 to 1",
    )?;
    processed(py, "simplify_edge_collapse", mesh, |m| {
        processing::simplify_edge_collapse(m, target_ratio);
    })
}

/// Reduce the number of triangles by merging the vertices in each cube of a grid.
///
/// Args:
///     mesh: TriangleMesh.
///     voxel_size: side of the cubes, in the units of the vertices.
///
/// Returns:
///     A new TriangleMesh.
///
/// Example:
///     >>> from cv_native import geometry
///     >>> sphere = geometry.create_sphere((0, 0, 0), radius=1.0, num_points=500)
///     >>> mesh = geometry.ball_pivoting(sphere, 0.2)
///     >>> len(geometry.simplify_vertex_clustering(mesh, 0.3).vertices) < 500
///     True
#[pyfunction]
fn simplify_vertex_clustering(
    py: Python<'_>,
    mesh: &PyTriangleMesh,
    voxel_size: f32,
) -> PyResult<PyTriangleMesh> {
    positive("voxel_size", voxel_size)?;
    processed(py, "simplify_vertex_clustering", mesh, |m| {
        processing::simplify_vertex_clustering(m, voxel_size);
    })
}

/// Split every triangle into four and smooth, with Loop's scheme.
///
/// Args:
///     mesh: TriangleMesh.
///
/// Returns:
///     A new TriangleMesh.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> vertices = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], np.float32)
///     >>> triangle = geometry.TriangleMesh(vertices, np.array([[0, 1, 2]]))
///     >>> geometry.subdivide_loop(triangle)
///     TriangleMesh(6 vertices, 4 faces)
#[pyfunction]
fn subdivide_loop(py: Python<'_>, mesh: &PyTriangleMesh) -> PyResult<PyTriangleMesh> {
    processed(py, "subdivide_loop", mesh, processing::loop_subdivision)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTriangleMesh>()?;
    crate::functions!(
        m,
        create_sphere,
        ball_pivoting,
        alpha_shapes,
        poisson,
        smooth_laplacian,
        smooth_taubin,
        simplify_edge_collapse,
        simplify_vertex_clustering,
        subdivide_loop,
    );
    Ok(())
}
