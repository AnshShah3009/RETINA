//! `cv_native.geometry`: point clouds, meshes, registration, fusion and planar
//! geometry (cv-pointcloud, cv-3d, cv-registration, cv-geometry2d).

mod cloud;
mod mesh;
mod planar;
mod registration;
mod search;
mod tsdf;

use pyo3::prelude::*;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    cloud::register(m)?;
    search::register(m)?;
    mesh::register(m)?;
    registration::register(m)?;
    tsdf::register(m)?;
    planar::register(m)
}
