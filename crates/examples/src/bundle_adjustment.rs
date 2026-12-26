#![forbid(unsafe_code)]
//! Example: Bundle Adjustment
//!
//! Four cameras see twenty points. The poses and points are disturbed, and
//! bundle adjustment brings the reprojection error back to zero.
//!
//! Run with: cargo run --example bundle_adjustment

use cv_core::{CameraIntrinsics, Pose, Result};
use cv_sfm::bundle_adjustment::{BundleAdjustmentConfig, SfMState, bundle_adjust};
use nalgebra::{Point3, UnitQuaternion, Vector3};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Cameras in a row that look at a cloud of points, with exact observations but
/// disturbed poses and points. The first camera is exact, as it stays fixed.
pub fn disturbed_scene() -> SfMState {
    let mut rng = StdRng::seed_from_u64(3);
    let intrinsics = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
    let poses: Vec<Pose> = (0..4)
        .map(|i| Pose {
            rotation: UnitQuaternion::from_euler_angles(0.0, 0.05 * i as f64, 0.0),
            translation: Vector3::new(-0.4 * i as f64, 0.0, 0.0),
        })
        .collect();

    let mut state = SfMState::new(intrinsics);
    let mut noise = |size: f64| Vector3::from_fn(|_, _| rng.random_range(-size..size));
    for (i, pose) in poses.iter().enumerate() {
        let size = if i == 0 { 0.0 } else { 1.0 };
        let turn = UnitQuaternion::from_scaled_axis(noise(0.01) * size);
        state.add_camera(Pose {
            rotation: turn * pose.rotation,
            translation: pose.translation + noise(0.03) * size,
        });
    }
    for _ in 0..20 {
        let point = Point3::new(0.0, 0.0, 6.0) + noise(1.5);
        let seen = |(i, pose): (usize, &Pose)| {
            let in_camera = pose.rotation * point + pose.translation;
            (i, intrinsics.project(&in_camera))
        };
        let observations = poses.iter().enumerate().map(seen).collect();
        state.add_landmark(point + noise(0.05), observations);
    }
    state
}

/// Refine the scene. Returns the mean squared reprojection error in pixels
/// before and after.
pub fn refine(state: &mut SfMState) -> Result<(f64, f64)> {
    let before = state.total_reprojection_error();
    let config = BundleAdjustmentConfig {
        // Every observation belongs to its point, so none has to be dropped.
        robust_kernel: false,
        convergence_threshold: 1e-12,
        ..Default::default()
    };
    bundle_adjust(state, &config)?;
    Ok((before, state.total_reprojection_error()))
}

fn main() -> Result<()> {
    println!("=== cv-sfm Bundle Adjustment Example ===\n");

    let mut state = disturbed_scene();
    println!("Cameras: {}", state.cameras.len());
    println!("Points:  {}", state.landmarks.len());
    let (before, after) = refine(&mut state)?;
    println!("Mean squared reprojection error before: {before:.3} px^2");
    println!("Mean squared reprojection error after:  {after:.3e} px^2");

    println!("\n=== Example Complete ===");
    Ok(())
}
