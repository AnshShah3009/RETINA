//! `gpu::tsdf::integrate_depth` must read the pixel a voxel projects to.
//!
//! Pixel `u` backprojects through its integer coordinate, so a voxel belongs to
//! the pixel its projection rounds to, as in `TSDFVolume` and the GPU kernel.
//! Truncation read a pixel up to one off, and gave pixel 0 to voxels as far as
//! a whole pixel outside the image.

use cv_3d::gpu::tsdf::integrate_depth;
use nalgebra::Matrix4;

const N: usize = 16;

#[test]
fn tsdf_integration_reads_the_nearest_pixel() {
    // Only pixel (3, 1) has a measurement.
    let mut depth = vec![0.0f32; 64];
    depth[8 + 3] = 0.5;
    let (mut vol, mut weights) = (vec![1.0; N * N * N], vec![0.0; N * N * N]);
    let k = [20.0, 20.0, 1.0, 1.0];
    let pose = Matrix4::identity();
    integrate_depth(&depth, 8, 8, &pose, &k, &mut vol, &mut weights, 0.05, 0.15).unwrap();
    let mut seen = 0;
    for iz in 1..N {
        for iy in 0..N {
            for ix in 0..N {
                let z = iz as f32 * 0.05;
                let u = 20.0 * ix as f32 * 0.05 / z + 1.0;
                let v = 20.0 * iy as f32 * 0.05 / z + 1.0;
                let near = (u - 3.0).abs() < 0.499 && (v - 1.0).abs() < 0.499;
                let far = (u - 3.0).abs() > 0.501 || (v - 1.0).abs() > 0.501;
                let hit = weights[ix + iy * N + iz * N * N] > 0.0;
                assert!(
                    !(hit && far),
                    "voxel projecting to ({u}, {v}) read pixel (3, 1)"
                );
                if near && z < 0.6 {
                    assert!(hit, "voxel projecting to ({u}, {v}) missed pixel (3, 1)");
                    seen += 1;
                }
            }
        }
    }
    assert!(seen > 0);
}
