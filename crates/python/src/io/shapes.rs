//! Point clouds and triangle meshes, by the ending of the file name.

use std::io::Write;
use std::path::PathBuf;

use cv_core::PointCloud;
use cv_io::{ObjMesh, PlyFormat, PlyOptions, TriangleMesh};
use nalgebra::Vector3;
use numpy::PyArray1;
use pyo3::prelude::*;

use super::{format_of, offset_to_py, read_file, read_offset, read_path, write_file, write_path};
use crate::functions;
use crate::geometry::{PyPointCloud, PyTriangleMesh, read_cloud};
use crate::helpers::{finite, value_error};

#[derive(Clone, Copy, PartialEq)]
enum CloudFormat {
    Ply,
    Pcd,
    Obj,
    Las,
}

const CLOUDS: &[(&str, CloudFormat)] = &[
    ("ply", CloudFormat::Ply),
    ("pcd", CloudFormat::Pcd),
    ("obj", CloudFormat::Obj),
    ("las", CloudFormat::Las),
    ("laz", CloudFormat::Las),
];

/// Read a point cloud with its normals and colors, `open3d.io.read_point_cloud`.
///
/// Args:
///     path: a file that ends in .ply, .pcd, .obj, .las or .laz. Text, binary and compressed
///         forms are told apart by their content. Of an .obj file the vertices are read, with
///         their normals and colors.
///
/// Returns:
///     A geometry.PointCloud. Its points are float32: for map coordinates, which need more
///     digits, use `read_point_cloud_with_offset`.
///
/// Raises:
///     OSError: the file cannot be read; FileNotFoundError if there is none.
///     ValueError: the file is damaged, or its name has another ending. Points with a
///         coordinate that is not finite are an error too, where Open3D keeps them.
///
/// Example:
///     >>> import os, tempfile
///     >>> import numpy as np
///     >>> from cv_native import io
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     path = os.path.join(folder, "cloud.pcd")
///     ...     io.write_point_cloud(path, np.zeros((5, 3), np.float32))
///     ...     io.read_point_cloud(path)
///     PointCloud(5 points)
#[pyfunction]
fn read_point_cloud(py: Python<'_>, path: PathBuf) -> PyResult<PyPointCloud> {
    let cloud = match format_of(&path, CLOUDS)? {
        CloudFormat::Ply => read_file(py, "read_point_cloud", &path, |f| Ok(cv_io::read_ply(f)?)),
        CloudFormat::Pcd => read_file(py, "read_point_cloud", &path, |f| Ok(cv_io::read_pcd(f)?)),
        CloudFormat::Obj => read_file(py, "read_point_cloud", &path, |f| Ok(cv_io::read_obj(f)?)),
        CloudFormat::Las => read_path(py, "read_point_cloud", &path, |path| {
            Ok(las_cloud(cv_io::read_las(path)?))
        }),
    }?;
    Ok(PyPointCloud(cloud))
}

/// Read a point cloud whose coordinates are too large for float32, such as map coordinates.
///
/// Args:
///     path: as for `read_point_cloud`.
///
/// Returns:
///     (cloud, offset): a geometry.PointCloud near the origin, and the (3,) float64 offset that
///     was subtracted from its points: the first point, rounded to whole units.
///     `cloud.points + offset` is what the file holds.
///
/// Example:
///     >>> import os, tempfile
///     >>> import numpy as np
///     >>> from cv_native import io
///     >>> points = np.array([[0, 0, 0], [0.01, 0.02, 0]], np.float32)
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     path = os.path.join(folder, "survey.ply")
///     ...     io.write_point_cloud(path, points, offset=(500_000, 5_000_000, 420))
///     ...     cloud, offset = io.read_point_cloud_with_offset(path)
///     >>> offset.tolist()
///     [500000.0, 5000000.0, 420.0]
///     >>> bool(np.allclose(cloud.points, points))
///     True
#[pyfunction]
fn read_point_cloud_with_offset(
    py: Python<'_>,
    path: PathBuf,
) -> PyResult<(PyPointCloud, Bound<'_, PyArray1<f64>>)> {
    const WHAT: &str = "read_point_cloud_with_offset";
    let (cloud, offset) = match format_of(&path, CLOUDS)? {
        CloudFormat::Ply => read_file(py, WHAT, &path, |f| Ok(cv_io::read_ply_with_offset(f)?)),
        CloudFormat::Pcd => read_file(py, WHAT, &path, |f| Ok(cv_io::read_pcd_with_offset(f)?)),
        CloudFormat::Obj => read_file(py, WHAT, &path, |f| {
            let (mesh, offset) = ObjMesh::read_with_offset(f)?;
            Ok((PointCloud::new(mesh.vertices), offset))
        }),
        CloudFormat::Las => read_path(py, WHAT, &path, |path| {
            let (data, offset) = cv_io::read_las_with_offset(path)?;
            Ok((las_cloud(data), offset))
        }),
    }?;
    Ok((PyPointCloud(cloud), offset_to_py(py, offset)))
}

/// The cloud of a LAS file, without a copy.
fn las_cloud(data: cv_io::LasData) -> PointCloud {
    let mut cloud = PointCloud::new(data.points);
    cloud.colors = data.colors;
    cloud
}

/// Write a point cloud with its normals and colors, `open3d.io.write_point_cloud`.
///
/// Args:
///     path: a file that ends in .ply, .pcd, .obj, .las or .laz. An existing file is replaced.
///         A .las or .laz file gets the points and colors, the others the normals too.
///     cloud: geometry.PointCloud or (N, 3) float32.
///     ascii: write text instead of binary numbers, for .ply and .pcd. An .obj file is always
///         text.
///     compressed: compress the points of a .pcd file. A .laz file always is compressed.
///     offset: (x, y, z) to add to the points, as `read_point_cloud_with_offset` returns it, for
///         .ply, .las and .laz.
///
/// Colors are stored in 8 bits per channel, in .las and .laz files in 16. Give finite points:
/// .las and .laz files cannot hold others, and `read_point_cloud` refuses a file with them.
///
/// Example:
///     >>> import os, tempfile
///     >>> import numpy as np
///     >>> from cv_native import geometry, io
///     >>> cloud = geometry.PointCloud(np.eye(3, dtype=np.float32))
///     >>> cloud.colors = np.eye(3, dtype=np.float32)
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     path = os.path.join(folder, "cloud.ply")
///     ...     io.write_point_cloud(path, cloud, ascii=True)
///     ...     print(open(path).read().splitlines()[-1])
///     0 0 1 0 0 255
#[pyfunction]
#[pyo3(signature = (path, cloud, *, ascii=false, compressed=false, offset=None))]
fn write_point_cloud(
    py: Python<'_>,
    path: PathBuf,
    cloud: &Bound<'_, PyAny>,
    ascii: bool,
    compressed: bool,
    offset: Option<[f64; 3]>,
) -> PyResult<()> {
    const WHAT: &str = "write_point_cloud";
    let format = format_of(&path, CLOUDS)?;
    use CloudFormat::{Las, Obj, Pcd, Ply};
    applies("ascii", ascii, format != Las, ".ply, .pcd and .obj")?;
    applies("compressed", compressed, format == Pcd, ".pcd")?;
    applies(
        "offset",
        offset.is_some(),
        matches!(format, Ply | Las),
        ".ply, .las and .laz",
    )?;
    if ascii && compressed {
        return Err(value_error(
            "compressed",
            "text cannot be compressed; leave out ascii",
        ));
    }
    let offset = read_offset(offset)?;
    let cloud = read_cloud("cloud", cloud)?;
    match format {
        Ply => write_file(py, WHAT, &path, |f| {
            Ok(cv_io::write_ply_with(
                f,
                &cloud,
                &ply_options(ascii, offset),
            )?)
        }),
        Pcd => write_file(py, WHAT, &path, |f| {
            Ok(match (ascii, compressed) {
                (true, _) => cv_io::write_pcd(f, &cloud),
                (_, true) => cv_io::write_pcd_binary_compressed(f, &cloud),
                _ => cv_io::write_pcd_binary(f, &cloud),
            }?)
        }),
        Obj => write_file(py, WHAT, &path, |f| Ok(cv_io::write_obj(f, &cloud)?)),
        Las => write_path(py, WHAT, &path, |path| {
            let data = cv_io::point_cloud_to_las(&cloud);
            Ok(cv_io::write_las_with_offset(
                path,
                &data,
                &offset.unwrap_or_default(),
            )?)
        }),
    }
}

/// Refuse an option that the format of the file does not have.
fn applies(name: &str, given: bool, known: bool, formats: &str) -> PyResult<()> {
    if given && !known {
        return Err(value_error(
            name,
            format!("only {formats} files have this option"),
        ));
    }
    Ok(())
}

fn ply_options(ascii: bool, offset: Option<Vector3<f64>>) -> PlyOptions {
    let format = if ascii {
        PlyFormat::Ascii
    } else {
        PlyFormat::default()
    };
    PlyOptions {
        format,
        offset,
        ..PlyOptions::default()
    }
}

// ── Meshes ───────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq)]
enum MeshFormat {
    Ply,
    Obj,
    Stl,
    Gltf,
}

const MESHES: &[(&str, MeshFormat)] = &[
    ("ply", MeshFormat::Ply),
    ("obj", MeshFormat::Obj),
    ("stl", MeshFormat::Stl),
    ("gltf", MeshFormat::Gltf),
    ("glb", MeshFormat::Gltf),
];

/// Those that can hold more digits than float32 has.
const MESHES_WITH_OFFSET: &[(&str, MeshFormat)] =
    &[("ply", MeshFormat::Ply), ("obj", MeshFormat::Obj)];

/// There is no writer for .gltf, which needs a second file for the numbers.
const WRITTEN_MESHES: &[(&str, MeshFormat)] = &[
    ("ply", MeshFormat::Ply),
    ("obj", MeshFormat::Obj),
    ("stl", MeshFormat::Stl),
    ("glb", MeshFormat::Gltf),
];

/// Read a triangle mesh, `open3d.io.read_triangle_mesh`.
///
/// Args:
///     path: a file that ends in .ply, .obj, .stl, .gltf or .glb. Polygons are split into
///         triangles. The meshes of a glTF scene are placed in the scene and joined. Vertex
///         normals are read from .ply, .gltf and .glb, vertex colors from .ply only, and
///         textures not at all.
///
/// Returns:
///     A geometry.TriangleMesh. From an .stl file every triangle has three vertices of its own,
///     as it does in the file.
///
/// Raises:
///     OSError: the file cannot be read; FileNotFoundError if there is none.
///     ValueError: the file is damaged, or its name has another ending.
///
/// Example:
///     >>> import os, tempfile
///     >>> from cv_native import io
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     path = os.path.join(folder, "square.obj")
///     ...     with open(path, "w") as file:
///     ...         _ = file.write("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n")
///     ...     io.read_triangle_mesh(path)
///     TriangleMesh(4 vertices, 2 faces)
#[pyfunction]
fn read_triangle_mesh(py: Python<'_>, path: PathBuf) -> PyResult<PyTriangleMesh> {
    const WHAT: &str = "read_triangle_mesh";
    let mesh = match format_of(&path, MESHES)? {
        MeshFormat::Ply => read_file(py, WHAT, &path, |f| Ok(cv_io::read_ply_mesh(f)?)),
        MeshFormat::Obj => read_file(
            py,
            WHAT,
            &path,
            |f| Ok(ObjMesh::read(f)?.to_triangle_mesh()),
        ),
        MeshFormat::Stl => read_file(py, WHAT, &path, |f| Ok(cv_io::read_stl(f)?)),
        MeshFormat::Gltf => read_path(py, WHAT, &path, |path| Ok(join(cv_io::read_gltf(path)?))),
    }?;
    Ok(PyTriangleMesh(mesh))
}

/// Read a mesh whose coordinates are too large for float32, such as map coordinates.
///
/// Args:
///     path: a file that ends in .ply or .obj. The other formats only hold float32.
///
/// Returns:
///     (mesh, offset): a geometry.TriangleMesh near the origin, and the (3,) float64 offset that
///     was subtracted from its vertices: the first vertex, rounded to whole units.
///     `mesh.vertices + offset` is what the file holds.
///
/// Example:
///     >>> import os, tempfile
///     >>> from cv_native import io
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     path = os.path.join(folder, "roof.obj")
///     ...     with open(path, "w") as file:
///     ...         _ = file.write("v 500000 5000000 9\nv 500000.25 5000000 9\nv 500000 5000001 9\nf 1 2 3\n")
///     ...     mesh, offset = io.read_triangle_mesh_with_offset(path)
///     >>> mesh.vertices[1].tolist(), offset.tolist()
///     ([0.25, 0.0, 0.0], [500000.0, 5000000.0, 9.0])
#[pyfunction]
fn read_triangle_mesh_with_offset(
    py: Python<'_>,
    path: PathBuf,
) -> PyResult<(PyTriangleMesh, Bound<'_, PyArray1<f64>>)> {
    let format = format_of(&path, MESHES_WITH_OFFSET)?;
    let (mesh, offset) = read_file(py, "read_triangle_mesh_with_offset", &path, |f| {
        if format == MeshFormat::Ply {
            return Ok(cv_io::read_ply_mesh_with_offset(f)?);
        }
        let (mesh, offset) = ObjMesh::read_with_offset(f)?;
        Ok((mesh.to_triangle_mesh(), offset))
    })?;
    Ok((PyTriangleMesh(mesh), offset_to_py(py, offset)))
}

/// One mesh out of the parts of a scene. Normals stay if every part has them.
fn join(parts: Vec<cv_io::GltfMesh>) -> TriangleMesh {
    let mut mesh = TriangleMesh::new();
    let mut normals = Some(Vec::new());
    for part in parts {
        let first = mesh.vertices.len();
        mesh.vertices.extend(part.vertices);
        let faces = part.faces.into_iter();
        mesh.faces.extend(faces.map(|face| face.map(|i| i + first)));
        normals = normals.zip(part.normals).map(|(mut all, more)| {
            all.extend(more);
            all
        });
    }
    mesh.normals = normals.filter(|n| !n.is_empty() && n.len() == mesh.vertices.len());
    mesh
}

/// Write a triangle mesh, `open3d.io.write_triangle_mesh`.
///
/// Args:
///     path: a file that ends in .ply, .obj, .stl or .glb. An existing file is replaced. Vertex
///         normals are written to .ply and .glb, vertex colors to .ply only.
///     mesh: geometry.TriangleMesh.
///     ascii: write text instead of binary numbers, for .ply and .stl. An .obj file is always
///         text.
///     offset: (x, y, z) to add to the vertices, as `read_triangle_mesh_with_offset` returns it,
///         for .ply.
///
/// Give finite vertices: a .glb file cannot hold others, and `read_triangle_mesh` refuses a file
/// with them.
///
/// Example:
///     >>> import os, tempfile
///     >>> import numpy as np
///     >>> from cv_native import geometry, io
///     >>> mesh = geometry.TriangleMesh(np.eye(3, dtype=np.float32), np.array([[0, 1, 2]]))
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     path = os.path.join(folder, "mesh.stl")
///     ...     io.write_triangle_mesh(path, mesh)
///     ...     os.path.getsize(path)
///     134
#[pyfunction]
#[pyo3(signature = (path, mesh, *, ascii=false, offset=None))]
fn write_triangle_mesh(
    py: Python<'_>,
    path: PathBuf,
    mesh: PyRef<'_, PyTriangleMesh>,
    ascii: bool,
    offset: Option<[f64; 3]>,
) -> PyResult<()> {
    const WHAT: &str = "write_triangle_mesh";
    let format = format_of(&path, WRITTEN_MESHES)?;
    applies(
        "ascii",
        ascii,
        format != MeshFormat::Gltf,
        ".ply, .obj and .stl",
    )?;
    applies(
        "offset",
        offset.is_some(),
        format == MeshFormat::Ply,
        ".ply",
    )?;
    let offset = read_offset(offset)?;
    let mesh = &mesh.0;
    if format == MeshFormat::Gltf {
        finite("mesh.vertices", &mesh.vertices)?; // glTF allows no others
    }
    match format {
        MeshFormat::Ply => write_file(py, WHAT, &path, |f| {
            Ok(cv_io::write_ply_mesh(f, mesh, &ply_options(ascii, offset))?)
        }),
        MeshFormat::Obj => write_file(py, WHAT, &path, |f| {
            for v in &mesh.vertices {
                writeln!(f, "v {} {} {}", v.x, v.y, v.z)?;
            }
            for [a, b, c] in &mesh.faces {
                writeln!(f, "f {} {} {}", a + 1, b + 1, c + 1)?;
            }
            Ok(())
        }),
        MeshFormat::Stl => write_file(py, WHAT, &path, |f| Ok(cv_io::write_stl(f, mesh, !ascii)?)),
        MeshFormat::Gltf => write_path(py, WHAT, &path, |path| {
            let normals = mesh.normals.as_deref();
            Ok(cv_io::write_glb(
                path,
                &mesh.vertices,
                &mesh.faces,
                normals,
            )?)
        }),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(
        m,
        read_point_cloud,
        read_point_cloud_with_offset,
        write_point_cloud,
        read_triangle_mesh,
        read_triangle_mesh_with_offset,
        write_triangle_mesh,
    );
    Ok(())
}
