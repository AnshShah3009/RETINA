#![forbid(unsafe_code)]
//! 3D File I/O Module
//!
//! Supports reading and writing point clouds and meshes in various formats:
//! - PLY (Polygon File Format)
//! - OBJ (Wavefront Object)
//! - STL (STereoLithography)
//! - PCD (Point Cloud Data - PCL format)
//! - SPLAT (scenes of 3D Gaussians, for web viewers)

pub mod datasets;
mod georef;
pub mod mesh;
pub mod obj;
pub mod pcd;
pub mod ply;
mod polygon;
pub mod splat;
pub mod stl;

#[cfg(feature = "gltf")]
pub mod gltf_io;
#[cfg(feature = "las")]
pub mod las_io;

#[cfg(feature = "gltf")]
pub use gltf_io::{GltfMesh, gltf_to_triangle_mesh, read_gltf, write_glb};
#[cfg(feature = "las")]
pub use las_io::{
    LasData, filter_by_classification, filter_by_mask, las_to_point_cloud, point_cloud_to_las,
    read_las, read_las_with_offset, write_las, write_las_with_offset,
};
pub use obj::{ObjMesh, read_obj, write_obj};
pub use pcd::{
    PcdData, read_pcd, read_pcd_with_offset, write_pcd, write_pcd_binary,
    write_pcd_binary_compressed,
};
pub use ply::{
    PlyFormat, PlyOptions, read_ply, read_ply_mesh, read_ply_mesh_with_offset,
    read_ply_with_offset, write_ply, write_ply_mesh, write_ply_with,
};
pub use splat::{Splat, read_splat, write_splat};
pub use stl::{read_stl, write_stl, write_stl_ascii, write_stl_binary};
// TriangleMesh is now the authoritative definition from cv-3d, re-exported here for convenience
pub use mesh::TriangleMesh;

pub use cv_core::{Error, Result};

/// A 0-1 colour channel as a byte, rounded to nearest like Open3D.
pub(crate) fn color_to_u8(v: f32) -> u8 {
    // The cast saturates, and maps NaN to 0.
    (v * 255.0).round() as u8
}

/// Backward compatibility alias for deprecated custom error type
#[deprecated(
    since = "0.1.0",
    note = "Use cv_core::Error instead. This type exists only for backward compatibility."
)]
pub type IoError = cv_core::Error;

/// Deprecated Result type alias - use cv_core::Result instead
#[deprecated(
    since = "0.1.0",
    note = "Use cv_core::Result instead. This type alias exists only for backward compatibility."
)]
pub type IoResult<T> = cv_core::Result<T>;
