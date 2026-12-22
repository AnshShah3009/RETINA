//! `CpuBackend::tsdf_raycast` against an exact surface.
//!
//! The volume holds the signed distance to the plane `z = wall`, linear for
//! three voxels on either side. Trilinear sampling and the linear crossing
//! between two march steps are both exact on such a field, so the depth has to
//! be the plane's, up to rounding.

use cv_core::storage::CpuStorage;
use cv_core::{Tensor, TensorShape};
use cv_hal::context::ComputeContext;
use cv_hal::cpu::CpuBackend;

const N: usize = 40;
const VOXEL: f32 = 0.05;
const TRUNC: f32 = 3.0 * VOXEL;
const TOL: f32 = 1e-4;

/// Camera at (1, 1, 0) in the volume, looking along +z.
const FACING: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, -1.0],
    [0.0, 1.0, 0.0, -1.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn wall_volume(wall: f32) -> Tensor<f32, CpuStorage<f32>> {
    let mut data = Vec::with_capacity(N * N * N * 2);
    for z in 0..N {
        let tsdf = ((wall - (z as f32 + 0.5) * VOXEL) / TRUNC).clamp(-1.0, 1.0);
        for _ in 0..N * N {
            data.extend([tsdf, 1.0]);
        }
    }
    Tensor::from_vec(data, TensorShape::new(2 * N, N, N)).unwrap()
}

/// The depth plane of a `w x h` raycast.
fn depth(
    volume: &Tensor<f32, CpuStorage<f32>>,
    world_to_camera: &[[f32; 4]; 4],
    intrinsics: [f32; 4],
    (w, h): (usize, usize),
) -> Vec<f32> {
    let out = CpuBackend::new()
        .unwrap()
        .tsdf_raycast(
            volume,
            world_to_camera,
            &intrinsics,
            (w as u32, h as u32),
            (0.1, 3.0),
            VOXEL,
            TRUNC,
        )
        .unwrap();
    out.as_slice().unwrap()[..w * h].to_vec()
}

/// The crossing lies between the last positive and the first negative sample.
/// It was placed the same distance *behind* the negative one, up to one voxel
/// too deep, depending on where the wall falls within the march step.
#[test]
fn the_crossing_is_interpolated_on_the_near_side() {
    for i in 0..20 {
        let wall = 1.0 + 0.0071 * i as f32;
        // One pixel, on the optical axis.
        let d = depth(&wall_volume(wall), &FACING, [50.0, 50.0, 0.0, 0.0], (1, 1))[0];
        assert!((d - wall).abs() < TOL, "wall at {wall}, depth {d}");
    }
}
