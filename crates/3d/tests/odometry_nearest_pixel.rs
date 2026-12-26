//! A frame compared with itself has not moved, and the error is zero.

use cv_3d::CameraIntrinsics;
use cv_3d::odometry::{OdometryMethod, compute_rgbd_odometry};

/// The projection was cut off instead of rounded, so points that had not moved
/// were compared with their left or upper neighbour wherever `x / z * f + c`
/// came out as `u - 1e-6`.
#[test]
fn identical_frames_have_no_error() {
    const W: usize = 96;
    const H: usize = 64;
    let k = CameraIntrinsics::new(83.0, 81.0, 47.3, 31.7, W as u32, H as u32);
    let depth: Vec<f32> = (0..W * H)
        .map(|i| {
            let (u, v) = ((i % W) as f32, (i / W) as f32);
            1.5 + 0.2 * (u * 0.11).sin() * (v * 0.13).cos()
        })
        .collect();
    let method = OdometryMethod::PointToPlane;
    let result = compute_rgbd_odometry(&depth, &depth, None, None, &k, W, H, method).unwrap();
    assert!(result.inlier_rmse < 1e-5, "{}", result.inlier_rmse);
    let moved = (result.transformation - nalgebra::Matrix4::identity()).norm();
    assert!(moved < 1e-5, "{moved}");
    assert!(result.fitness > 0.999, "{}", result.fitness);
}
