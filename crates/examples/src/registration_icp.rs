#![forbid(unsafe_code)]
//! Example: Point Cloud Registration
//!
//! Moves the corners of a cube and lets point-to-plane ICP find the motion.
//!
//! Run with: cargo run --example registration_icp

use cv_core::PointCloud;
use cv_registration::{ICPResult, registration_icp_point_to_plane};
use nalgebra::{Matrix4, Point3, Vector3};

/// How far the target is from the source.
pub const SHIFT: [f32; 3] = [0.1, 0.1, 0.0];

/// The corners of a cube, and the same corners moved by [`SHIFT`].
///
/// Point-to-plane ICP only sees motion along the target's normals. They
/// therefore point outwards from the corners; if all of them were (0, 0, 1), a
/// shift in x and y would leave every residual at zero.
pub fn scene() -> cv_core::Result<(PointCloud, PointCloud)> {
    let corners: Vec<Point3<f32>> = (0..8)
        .map(|i| Point3::new((i & 1) as f32, (i >> 1 & 1) as f32, (i >> 2) as f32))
        .collect();
    let center = Point3::new(0.5, 0.5, 0.5);
    let normals = corners.iter().map(|p| (p - center).normalize()).collect();
    let moved = corners.iter().map(|p| p + Vector3::from(SHIFT)).collect();
    let target = PointCloud::new(moved).with_normals(normals)?;
    Ok((PointCloud::new(corners), target))
}

/// Register `source` to `target`, starting from no motion at all.
pub fn register(source: &PointCloud, target: &PointCloud) -> Option<ICPResult> {
    registration_icp_point_to_plane(
        source,
        target,
        1.0,                  // max correspondence distance
        &Matrix4::identity(), // initial transformation
        50,                   // max iterations
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== ICP Registration Example ===\n");

    let (source, target) = scene()?;
    println!("Source points: {}", source.points.len());
    println!("Target points: {}", target.points.len());
    println!("Target moved by {SHIFT:?}");

    let icp = register(&source, &target).ok_or("registration failed")?;
    println!("\nRegistration Results:");
    println!("  Fitness: {:.4}", icp.fitness);
    println!("  RMSE: {:.6}", icp.inlier_rmse);
    println!("  Iterations: {}", icp.num_iterations);
    println!("\nTransformation matrix:");
    for row in icp.transformation.row_iter() {
        println!(
            "  [{:.4}, {:.4}, {:.4}, {:.4}]",
            row[0], row[1], row[2], row[3]
        );
    }

    println!("\n=== Example Complete ===");
    Ok(())
}
