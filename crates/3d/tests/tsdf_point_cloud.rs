//! `TSDFVolume::extract_point_cloud` returns the zero crossings, as Open3D's
//! `UniformTSDFVolume.extract_point_cloud` does, not the voxels whose value
//! happens to be small.
//!
//! The reference numbers come from Open3D 0.20.0: voxel 0.02 with voxel centres
//! at `(i + 0.5) * 0.02`, a 64x64 frame, fx = fy = 100, cx = cy = 32, identity
//! pose.

use cv_3d::tsdf::TSDFVolume;
use cv_core::CameraIntrinsicsF32 as CameraIntrinsics;
use nalgebra::{Matrix4, Point3, Vector3};

const VOXEL: f32 = 0.02;
const SIZE: usize = 64;
const COLOR: [u8; 3] = [200, 100, 50];

/// The plane `normal . p = d`, seen from the origin.
fn plane_volume(normal: Vector3<f32>, d: f32, trunc: f32) -> TSDFVolume {
    let mut depth = Vec::with_capacity(SIZE * SIZE);
    for v in 0..SIZE {
        for u in 0..SIZE {
            let ray = Vector3::new((u as f32 - 32.0) / 100.0, (v as f32 - 32.0) / 100.0, 1.0);
            depth.push(d / normal.dot(&ray));
        }
    }
    let mut vol = TSDFVolume::new(VOXEL, trunc).with_depth_scale(1.0);
    let k = CameraIntrinsics::new(100.0, 100.0, 32.0, 32.0, SIZE as u32, SIZE as u32);
    let colors = vec![Vector3::from(COLOR); SIZE * SIZE];
    vol.integrate(&depth, Some(&colors), &k, &Matrix4::identity(), SIZE, SIZE)
        .unwrap();
    vol
}

/// The surface points of that plane.
fn plane_points(
    normal: Vector3<f32>,
    d: f32,
    trunc: f32,
) -> Vec<(Point3<f32>, Vector3<f32>, Vector3<u8>)> {
    plane_volume(normal, d, trunc).extract_point_cloud()
}

/// A wall halfway between two voxel centres (z = 1) has no voxel near zero and
/// used to give no points at all.
#[test]
fn a_frontal_wall_gives_one_point_per_voxel_column() {
    for trunc in [0.06, 0.08] {
        for z in [1.0, 1.005, 1.01] {
            let points = plane_points(Vector3::z(), z, trunc);
            assert_eq!(points.len(), 1024, "z {z} trunc {trunc}: Open3D gives 1024");
            for (p, n, c) in &points {
                assert!((p.z - z).abs() < 1e-5, "z {z} trunc {trunc}: point {p:?}");
                assert!(n.z < -0.9999, "z {z} trunc {trunc}: normal {n:?} at {p:?}");
                assert_eq!(*c, Vector3::from(COLOR));
            }
        }
    }
}

/// Open3D: 1685 points, at most 2.4 mm off the plane; inside |x|, |y| < 0.2 the
/// normals are at most 7.6 degrees off. Normals used to be up to 103 degrees
/// off, because the gradient stopped at the 8-voxel block faces and read
/// unobserved voxels.
#[test]
fn a_tilted_wall_matches_open3d() {
    let normal = Vector3::new(0.5, 0.0, 0.75f32.sqrt());
    for trunc in [0.06, 0.08] {
        let points = plane_points(normal, normal.z, trunc);
        assert_eq!(points.len(), 1685, "trunc {trunc}");
        let mut worst = 0.0f32;
        for (p, n, _) in &points {
            let off = (normal.dot(&p.coords) - normal.z).abs();
            assert!(off < 0.0025, "trunc {trunc}: {p:?} is {off} off the plane");
            if p.x.abs() < 0.2 && p.y.abs() < 0.2 {
                worst = worst.max((-normal.dot(n)).clamp(-1.0, 1.0).acos().to_degrees());
            }
        }
        assert!(
            worst < 7.7,
            "trunc {trunc}: worst normal {worst} degrees off"
        );
    }
}

/// The blocks live in a `HashMap`; its order used to be the output order, of
/// the points and of the mesh.
#[test]
fn the_order_is_the_same_every_time() {
    let run = || {
        let volume = plane_volume(Vector3::new(0.5, 0.0, 0.75f32.sqrt()), 0.8, 0.06);
        let mesh = volume.extract_mesh();
        let vertices: Vec<_> = mesh.iter().map(|t| t.vertices).collect();
        (volume.extract_point_cloud(), vertices)
    };
    let first = run();
    assert!(!first.0.is_empty() && !first.1.is_empty());
    for _ in 0..3 {
        assert!(run() == first);
    }
}
