//! `tsdf_raycast` casts the image rows in parallel. Each row, in each of the
//! four planes, must be what casting that row alone gives.

use cv_core::storage::CpuStorage;
use cv_core::{Tensor, TensorShape};
use cv_hal::context::ComputeContext;
use cv_hal::cpu::CpuBackend;

const N: usize = 32;
const VOXEL: f32 = 2.0 / N as f32;

/// A sphere of radius 0.6 off the volume's centre, so no two rows are alike.
fn sphere() -> Tensor<f32, CpuStorage<f32>> {
    let centre = |i: usize| (i as f32 + 0.5) * VOXEL - 1.0;
    let mut data = Vec::with_capacity(N * N * N * 2);
    for z in 0..N {
        for y in 0..N {
            for x in 0..N {
                let (dx, dy, dz) = (centre(x) - 0.1, centre(y) + 0.2, centre(z));
                let d = (dx * dx + dy * dy + dz * dz).sqrt() - 0.6;
                data.extend([(d / (4.0 * VOXEL)).clamp(-1.0, 1.0), 1.0]);
            }
        }
    }
    Tensor::from_vec(data, TensorShape::new(2 * N, N, N)).unwrap()
}

/// Raycast `w x h` pixels whose first row is row `top` of the full image.
fn raycast(volume: &Tensor<f32, CpuStorage<f32>>, w: u32, h: u32, top: f32) -> Vec<f32> {
    let world_to_camera = [
        [1.0, 0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0, -1.0],
        [0.0, 0.0, 1.0, 0.8],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let out = CpuBackend::new()
        .unwrap()
        .tsdf_raycast(
            volume,
            &world_to_camera,
            &[40.0, 40.0, 20.0, 15.0 - top],
            (w, h),
            (0.1, 4.0),
            VOXEL,
            4.0 * VOXEL,
        )
        .unwrap();
    assert_eq!(out.shape, TensorShape::new(4, h as usize, w as usize));
    out.as_slice().unwrap().to_vec()
}

#[test]
fn every_row_is_the_row_cast_alone() {
    let (w, h) = (40usize, 30usize);
    let volume = sphere();
    let full = raycast(&volume, w as u32, h as u32, 0.0);
    let hits = full[..w * h].iter().filter(|d| **d > 0.0).count();
    assert!(hits > 100, "the sphere should be in view, {hits} hits");
    for v in 0..h {
        let alone = raycast(&volume, w as u32, 1, v as f32);
        for c in 0..4 {
            assert_eq!(
                full[(c * h + v) * w..][..w],
                alone[c * w..][..w],
                "plane {c}, row {v}"
            );
        }
    }
}

#[test]
fn an_empty_image_has_no_pixels() {
    let volume = sphere();
    for (w, h) in [(0, 0), (0, 5), (5, 0)] {
        assert!(raycast(&volume, w, h, 0.0).is_empty());
    }
}
