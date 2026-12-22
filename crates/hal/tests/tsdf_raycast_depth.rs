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

/// Depth is the camera-frame Z of the hit, the quantity `tsdf_integrate` reads
/// and the GPU shader writes, so a wall facing the camera has one depth over
/// the whole image. The CPU returned the distance along the ray: 1.097 m in
/// the corner of this image, for a wall at 1.013 m.
#[test]
fn a_facing_wall_has_one_depth_over_the_image() {
    let (w, h) = (32, 24);
    let depth = depth(
        &wall_volume(1.013),
        &FACING,
        [48.0, 48.0, 16.0, 12.0],
        (w, h),
    );
    for (p, d) in depth.iter().enumerate() {
        assert!(
            (d - 1.013).abs() < TOL,
            "pixel ({}, {}): depth {d}",
            p % w,
            p / w
        );
    }
}

/// The same with the camera turned about its Y axis. The ray through pixel
/// `(u, v)` at depth `Z` is at `x_cam = (u - cx) / fx * Z`, and meets the wall
/// where `z_world = sin(a) * x_cam + cos(a) * Z = wall` (camera at `z = 0`).
#[test]
fn a_slanted_wall_has_the_camera_z_of_each_pixel() {
    let (w, h) = (32, 24);
    let (fx, cx) = (48.0f32, 16.0f32);
    let (sin, cos) = 0.35f32.sin_cos();
    // Rows are the camera axes in the world; the translation is -R * (1, 1, 0).
    let pose = [
        [cos, 0.0, sin, -cos],
        [0.0, 1.0, 0.0, -1.0],
        [-sin, 0.0, cos, sin],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let wall = 0.9;
    let depth = depth(&wall_volume(wall), &pose, [fx, fx, cx, 12.0], (w, h));
    for (p, d) in depth.iter().enumerate() {
        let (u, v) = (p % w, p / w);
        let want = wall / (sin * (u as f32 - cx) / fx + cos);
        assert!((d - want).abs() < TOL, "pixel ({u}, {v}): {d}, want {want}");
    }
}
