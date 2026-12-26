//! `TSDFVolume`: fuse depth images into one surface.

use std::sync::Mutex;

use cv_3d::mesh::TriangleMesh;
use nalgebra::{Matrix4, Point3, Vector3};
use pyo3::prelude::*;

use super::cloud::PyPointCloud;
use super::mesh::PyTriangleMesh;
use crate::helpers::{image_size, matrix, pinhole, positive, read, run_locked};
use crate::runtime;

/// A volume that merges depth images from known camera poses.
///
/// Memory is only used near surfaces.
///
/// Args:
///     voxel_size: side of a voxel, in metres.
///     truncation: distance from a surface at which its influence ends; 4 to 5 voxels.
///     depth_scale: depth image units per metre: 1000 for millimetres, 1 for metres.
///     max_depth: ignore depths beyond this many metres; no limit when omitted.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import geometry
///     >>> K = np.array([[60.0, 0, 32], [0, 60.0, 24], [0, 0, 1]])
///     >>> volume = geometry.TSDFVolume(0.05, 0.2, depth_scale=1.0)
///     >>> volume.integrate(np.full((48, 64), 1.0, np.float32), K)
///     >>> mesh = volume.extract_mesh()
///     >>> bool(np.allclose(mesh.vertices[:, 2], 1.0, atol=0.01))
///     True
#[pyclass(module = "cv_native.geometry", frozen)]
pub struct TSDFVolume(Mutex<cv_3d::TSDFVolume>);

#[pymethods]
impl TSDFVolume {
    #[new]
    #[pyo3(signature = (voxel_size, truncation, depth_scale=1000.0, max_depth=None))]
    fn new(
        voxel_size: f32,
        truncation: f32,
        depth_scale: f32,
        max_depth: Option<f32>,
    ) -> PyResult<Self> {
        positive("voxel_size", voxel_size)?;
        positive("truncation", truncation)?;
        positive("depth_scale", depth_scale)?;
        let mut volume =
            cv_3d::TSDFVolume::new(voxel_size, truncation).with_depth_scale(depth_scale);
        if let Some(max_depth) = max_depth {
            positive("max_depth", max_depth)?;
            volume = volume.with_max_depth(max_depth);
        }
        Ok(Self(Mutex::new(volume)))
    }

    /// Merge one depth image.
    ///
    /// Args:
    ///     depth: (H, W) float32, depth along the optical axis; 0 is missing.
    ///     camera_matrix: (3, 3) float64 pinhole matrix.
    ///     pose: (4, 4) float64 camera-to-world transform; the identity when omitted.
    ///     color: (H, W, 3) uint8 image to color the surface with.
    #[pyo3(signature = (depth, camera_matrix, pose=None, color=None))]
    fn integrate(
        &self,
        py: Python<'_>,
        depth: &Bound<'_, PyAny>,
        camera_matrix: &Bound<'_, PyAny>,
        pose: Option<&Bound<'_, PyAny>>,
        color: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let depth = read::<f32>("depth", depth, "(H, W)")?;
        let (h, w) = image_size("depth", &depth.shape)?;
        let [fx, fy, cx, cy] = pinhole("camera_matrix", camera_matrix)?.map(|v| v as f32);
        let intrinsics = cv_3d::CameraIntrinsics::new(fx, fy, cx, cy, w, h);
        let pose: Matrix4<f32> = match pose {
            Some(pose) => matrix::<4, 4>("pose", pose)?.cast(),
            None => Matrix4::identity(),
        };
        let color: Option<Vec<Vector3<u8>>> = color
            .map(|c| {
                let input = read::<u8>("color", c, &format!("({h}, {w}, 3)"))?;
                let (pixels, _) = input.data.as_chunks::<3>();
                Ok::<_, PyErr>(pixels.iter().map(|&p| p.into()).collect())
            })
            .transpose()?;
        run_locked(py, "TSDFVolume.integrate", &self.0, |volume| {
            let runner = runtime::runner()?;
            Ok(volume.integrate_ctx(
                &depth.data,
                color.as_deref(),
                &intrinsics,
                &pose,
                w as usize,
                h as usize,
                &runner,
            )?)
        })
    }

    /// Extract the surface as a TriangleMesh with normals and colors.
    ///
    /// Triangles do not share vertices: vertices 3 i to 3 i + 2 belong to triangle i.
    fn extract_mesh(&self, py: Python<'_>) -> PyResult<PyTriangleMesh> {
        run_locked(py, "TSDFVolume.extract_mesh", &self.0, |volume| {
            let triangles = volume.extract_mesh();
            let faces = (0..triangles.len())
                .map(|i| [3 * i, 3 * i + 1, 3 * i + 2])
                .collect();
            let vertices = triangles.iter().flat_map(|t| t.vertices).collect();
            let mut mesh = TriangleMesh::with_vertices_and_faces(vertices, faces);
            mesh.normals = Some(triangles.iter().flat_map(|t| t.normals).collect());
            mesh.colors = Some(
                triangles
                    .iter()
                    .flat_map(|t| t.colors)
                    .map(unit_color)
                    .collect(),
            );
            Ok(PyTriangleMesh(mesh))
        })
    }

    /// Extract the surface as a PointCloud with normals and colors.
    fn extract_point_cloud(&self, py: Python<'_>) -> PyResult<PyPointCloud> {
        run_locked(py, "TSDFVolume.extract_point_cloud", &self.0, |volume| {
            let points = volume.extract_point_cloud();
            Ok(PyPointCloud(cv_core::PointCloud {
                points: points.iter().map(|p| p.0).collect(),
                normals: Some(points.iter().map(|p| p.1).collect()),
                colors: Some(points.iter().map(|p| unit_color(p.2)).collect()),
            }))
        })
    }
}

/// 8-bit color to the [0, 1] range that clouds and meshes use.
fn unit_color(c: Vector3<u8>) -> Point3<f32> {
    Point3::from(c.map(|v| f32::from(v) / 255.0))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TSDFVolume>()
}
