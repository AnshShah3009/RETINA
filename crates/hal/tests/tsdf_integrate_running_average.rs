//! `tsdf_integrate` keeps the running average of its samples.
//!
//! A voxel stores the mean of the truncated distances seen so far. The weight
//! is capped at 50 so that old frames fade, but the mean has to be divided by
//! the weight that was actually summed, `old_weight + 1` (KinectFusion,
//! Newcombe et al. 2011, eq. 11; Open3D's volumes divide by it too). Dividing
//! by the capped weight added `sample / 50` to the voxel on every frame past
//! the 50th.

use cv_core::storage::CpuStorage;
use cv_core::{Tensor, TensorShape};
use cv_hal::context::ComputeContext;
use cv_hal::cpu::CpuBackend;

type T32 = Tensor<f32, CpuStorage<f32>>;

const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];
const NX: usize = 4;
const NY: usize = 4;
const NZ: usize = 8;

fn empty_volume() -> T32 {
    Tensor::from_vec(
        vec![0.0; NX * NY * NZ * 2],
        TensorShape::new(2 * NZ, NY, NX),
    )
    .unwrap()
}

/// Integrate one frame in which every pixel reads `depth`.
fn integrate(volume: &mut T32, depth: f32) {
    let frame = Tensor::from_vec(vec![depth; 64 * 64], TensorShape::new(1, 64, 64)).unwrap();
    CpuBackend::new()
        .unwrap()
        .tsdf_integrate(&frame, &IDENTITY, &[64.0, 64.0, 0.0, 0.0], volume, 0.1, 0.2)
        .unwrap();
}

/// `(tsdf, weight)` of the first column of voxels, one per depth slice.
fn column(volume: &T32) -> Vec<(f32, f32)> {
    volume
        .as_slice()
        .unwrap()
        .chunks(NX * NY * 2)
        .map(|slice| (slice[0], slice[1]))
        .collect()
}

/// A static wall at 0.42 m gives the same sample every frame, so the average
/// is that sample however many frames are fused. Slices 1..=5 hold voxel
/// centres 0.15, 0.25, 0.35, 0.45, 0.55 m: `(0.42 - z) / 0.2`, clamped to 1.
/// (Slice 0 projects outside the frame, slices 6 and 7 are behind the band.)
///
/// Open3D 0.20's `UniformTSDFVolume` on the same scene also holds the values
/// it had after frame 1 at frame 1000 (0.8844 and 0.8844 in slice 2; it scales
/// the distance along the ray, hence not 0.85). After 1000 frames this
/// function had slice 1 at 20.0 and slice 5 at -13.0.
#[test]
fn a_static_scene_does_not_drift_past_the_weight_cap() {
    let mut volume = empty_volume();
    let want = [1.0, 0.85, 0.35, -0.15, -0.65];
    for frame in 1..=1000 {
        integrate(&mut volume, 0.42);
        if [1, 50, 51, 100, 1000].contains(&frame) {
            for (z, want) in want.iter().enumerate() {
                let (tsdf, weight) = column(&volume)[z + 1];
                assert!(
                    (tsdf - want).abs() < 1e-4,
                    "frame {frame}, slice {}: tsdf {tsdf}, want {want}",
                    z + 1
                );
                assert_eq!(weight, frame.min(50) as f32, "frame {frame}");
            }
        }
    }
}

/// The cap still does its job: a wall that moves is followed, at the rate of a
/// weight-50 average. Slice 3 (0.35 m) goes from 0.35 to 0.10 when the wall
/// moves from 0.42 to 0.37 m; after `n` frames `0.25 * (50/51)^n` is left.
#[test]
fn a_moved_surface_is_followed_after_the_cap() {
    let mut volume = empty_volume();
    for _ in 0..60 {
        integrate(&mut volume, 0.42);
    }
    for _ in 0..100 {
        integrate(&mut volume, 0.37);
    }
    let want = 0.10 + 0.25 * (50.0f64 / 51.0).powi(100) as f32;
    let (tsdf, _) = column(&volume)[3];
    assert!((tsdf - want).abs() < 1e-4, "tsdf {tsdf}, want {want}");
}

/// A NaN depth is a missing measurement, as 0 is: depth cameras report both.
/// Open3D integrates a pixel only `if (d > 0)`, which NaN fails. The test here
/// was `d <= 0 || d > 10`, which NaN passes, and one such frame left every
/// voxel it touched NaN for good.
#[test]
fn a_nan_depth_is_not_integrated() {
    let mut volume = empty_volume();
    integrate(&mut volume, 0.42);
    let before = volume.as_slice().unwrap().to_vec();
    for missing in [f32::NAN, 0.0, -1.0, f32::INFINITY] {
        integrate(&mut volume, missing);
        assert_eq!(volume.as_slice().unwrap(), before, "depth {missing}");
    }
}
