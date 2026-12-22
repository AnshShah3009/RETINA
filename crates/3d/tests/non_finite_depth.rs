//! A NaN or infinite depth means "no measurement", exactly like a zero. Depth
//! cameras and stereo matchers write all three.

use cv_3d::gpu::tsdf::integrate_depth;
use cv_3d::tsdf::CameraIntrinsics;
use cv_3d::{OdometryMethod, compute_rgbd_odometry};
use nalgebra::{Matrix4, Vector3};

const W: usize = 64;
const H: usize = 48;

/// Depth of a wavy wall seen by a camera shifted by `shift` along x.
fn frame(shift: f32) -> Vec<f32> {
    let mut depth = Vec::with_capacity(W * H);
    for v in 0..H {
        for u in 0..W {
            let (x, y) = ((u as f32 - 32.0) / 80.0 + shift, (v as f32 - 24.0) / 80.0);
            depth.push(1.0 + 0.1 * (6.0 * x).sin() + 0.1 * (5.0 * y).cos());
        }
    }
    depth
}

/// The checks were written as `depth <= 0.0`, which NaN passes: one bad pixel
/// in 3072 made `inlier_rmse` NaN and `fitness` larger than 1.
#[test]
fn odometry_treats_non_finite_depth_as_missing() {
    let k = CameraIntrinsics::new(80.0, 80.0, 32.0, 24.0, W as u32, H as u32);
    let color: Vec<Vector3<u8>> = (0..W * H)
        .map(|i| Vector3::repeat((i % W * 3) as u8))
        .collect();
    for method in [
        OdometryMethod::PointToPlane,
        OdometryMethod::Intensity,
        OdometryMethod::Hybrid,
    ] {
        let run = |bad: f32| {
            let (mut source, mut target) = (frame(0.0), frame(0.01));
            // One pixel every pyramid level samples, one only the finest does.
            for i in [16 * W + 24, 21 * W + 33] {
                source[i] = bad;
                target[i + 7] = bad;
            }
            let c = Some(&color[..]);
            compute_rgbd_odometry(&source, &target, c, c, &k, W, H, method)
                .map(|r| (r.transformation, r.fitness, r.inlier_rmse))
        };
        let missing = run(0.0);
        if let Some((_, fitness, rmse)) = missing {
            assert!((0.0..=1.0).contains(&fitness) && rmse.is_finite());
        } else {
            assert!(
                !matches!(method, OdometryMethod::PointToPlane),
                "the fixture must give the geometric method something to solve"
            );
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(run(bad), missing, "{method:?} with {bad} depth");
        }
    }
}

const N: usize = 16;

fn integrate(depth: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let (mut vol, mut weights) = (vec![1.0; N * N * N], vec![0.0; N * N * N]);
    let k = [20.0, 20.0, 1.0, 1.0];
    let pose = Matrix4::identity();
    integrate_depth(depth, 8, 8, &pose, &k, &mut vol, &mut weights, 0.05, 0.15).unwrap();
    (vol, weights)
}

/// A NaN used to be averaged into every voxel on its ray, where it stayed.
#[test]
fn tsdf_integration_treats_non_finite_depth_as_missing() {
    let mut depth = vec![0.5f32; 64];
    depth[2 * 8 + 3] = 0.0;
    let missing = integrate(&depth);
    assert!(missing.1.iter().any(|&w| w > 0.0));
    for bad in [f32::NAN, f32::INFINITY] {
        depth[2 * 8 + 3] = bad;
        assert!(integrate(&depth) == missing, "depth {bad}");
    }
}
