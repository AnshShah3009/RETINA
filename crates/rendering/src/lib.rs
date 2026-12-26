#![forbid(unsafe_code)]
//! Rendering algorithms for computer vision
//!
//! This crate provides rendering and novel view synthesis algorithms:
//! - 3D Gaussian Splatting
//! - Differentiable rasterization
//! - Training splats from a COLMAP reconstruction, and meshes from splats
//! - Triangle meshes to depth and colour images
//! - Future: NeRF, neural rendering methods

pub mod gaussian_splatting;
pub mod mesh;

pub use gaussian_splatting::{
    Camera, DensificationConfig, DifferentiableRasterizer, Gaussian, GaussianCloud,
    GaussianOptimizer, GaussianRasterizer, GaussianTrainer, ProjectedGaussian, RasterizationResult,
    SphericalHarmonics, TrainingConfig, read_ply_gaussian_cloud, write_ply_gaussian_cloud,
};
pub use mesh::{Faces, MeshImage, MeshStyle, Shading, draw_mesh, render_mesh, render_mesh_depth};
