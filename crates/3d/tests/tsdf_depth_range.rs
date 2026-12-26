//! How far `TSDFVolume` integrates, and that it says no to sizes of zero.

use cv_3d::{CameraIntrinsics, TSDFVolume};
use nalgebra::{Matrix4, Vector3};

const W: usize = 64;
const H: usize = 48;

fn camera() -> CameraIntrinsics {
    CameraIntrinsics::new(60.0, 60.0, 32.0, 24.0, W as u32, H as u32)
}

fn integrate(volume: &mut TSDFVolume, depth: f32) -> cv_core::Result<()> {
    let wall = vec![depth; W * H];
    volume.integrate(&wall, None, &camera(), &Matrix4::identity(), W, H)
}

/// Everything beyond 10 m was dropped, with `Ok(())`. Open3D 0.20 meshes the
/// wall at 20 m with 17760 triangles.
#[test]
fn a_wall_at_twenty_metres_is_meshed() {
    for (scale, unit) in [(1.0, 1.0), (1.0, 10.0)] {
        let mut volume = TSDFVolume::new(0.1 * unit, 0.4 * unit).with_depth_scale(scale);
        integrate(&mut volume, 20.0 * unit).unwrap();
        let mesh = volume.extract_mesh();
        assert!(mesh.len() > 10_000, "{} triangles", mesh.len());
        for v in mesh.iter().flat_map(|t| &t.vertices) {
            assert!((v.z / unit - 20.0).abs() < 0.05, "{v:?}");
        }
    }
}

/// The band started no nearer than 0.01 of any unit, so a wall at 5 mm was
/// missed in metres and meshed in millimetres.
#[test]
fn the_unit_of_length_does_not_matter() {
    let faces = |unit: f32| {
        let mut volume = TSDFVolume::new(0.02 * unit, 0.08 * unit).with_depth_scale(1.0);
        // Just behind the border between two blocks, at 31 * 0.16.
        integrate(&mut volume, 4.965 * unit).unwrap();
        for v in volume.extract_mesh().iter().flat_map(|t| &t.vertices) {
            assert!((v.z / unit - 4.965).abs() < 0.01, "{v:?}");
        }
        volume.extract_mesh().len()
    };
    let want = faces(1.0);
    assert!(want > 10_000);
    // Powers of two, so that the rounding is the same.
    for unit in [1.0 / 1024.0, 1024.0] {
        assert_eq!(faces(unit), want, "unit {unit}");
    }
}

#[test]
fn max_depth_is_the_last_depth_that_counts() {
    for (depth, any) in [(9.5, true), (10.0, true), (10.5, false)] {
        let mut volume = TSDFVolume::new(0.1, 0.4)
            .with_depth_scale(1.0)
            .with_max_depth(10.0);
        integrate(&mut volume, depth).unwrap();
        assert_eq!(!volume.extract_mesh().is_empty(), any, "depth {depth}");
    }
}

/// A depth that f32 voxels cannot place, such as f32::MAX for "nothing seen",
/// adds nothing and does no harm.
#[test]
fn absurd_depths_are_skipped() {
    let mut volume = TSDFVolume::new(0.01, 0.04).with_depth_scale(1.0);
    for depth in [1e9, 1e30, f32::MAX, f32::INFINITY, f32::NAN, -1.0] {
        integrate(&mut volume, depth).unwrap();
        assert!(volume.extract_mesh().is_empty(), "depth {depth}");
    }
}

/// A voxel size of zero took usize::MAX steps along the first ray.
#[test]
fn sizes_that_are_not_positive_are_errors() {
    for (voxel, truncation, scale) in [
        (0.0, 0.1, 1.0),
        (-0.1, 0.1, 1.0),
        (f32::NAN, 0.1, 1.0),
        (0.1, 0.0, 1.0),
        (0.1, 0.1, 0.0),
    ] {
        let mut volume = TSDFVolume::new(voxel, truncation).with_depth_scale(scale);
        assert!(integrate(&mut volume, 1.0).is_err());
    }
}

/// Every voxel in the band around the surface along a pixel's ray is stored:
/// the search for blocks must not step over any.
#[test]
fn no_block_along_a_ray_is_missed() {
    // A tilted view, so that the rays cross the blocks at all angles.
    let pose = nalgebra::Isometry3::new(
        Vector3::new(0.13, -0.41, 0.27),
        Vector3::new(0.5, -0.7, 0.3),
    )
    .to_homogeneous();
    let (voxel, truncation) = (0.01, 0.05);
    let depth: Vec<f32> = (0..W * H)
        .map(|i| 1.0 + 0.2 * ((i % W) as f32 * 0.1).sin() + 0.002 * (i / W) as f32)
        .collect();
    let mut volume = TSDFVolume::new(voxel, truncation).with_depth_scale(1.0);
    volume
        .integrate(&depth, None, &camera(), &pose, W, H)
        .unwrap();
    // Each surface point has a zero crossing next to it, in all of its image.
    let points = volume.extract_point_cloud();
    for (i, &d) in depth.iter().enumerate() {
        let (u, v) = ((i % W) as f32, (i / W) as f32);
        if u < 2.0 || v < 2.0 || u > W as f32 - 3.0 || v > H as f32 - 3.0 {
            continue;
        }
        let at = nalgebra::Point3::new((u - 32.0) / 60.0 * d, (v - 24.0) / 60.0 * d, d);
        let at = pose.transform_point(&at);
        let nearest = points
            .iter()
            .map(|(p, _, _)| (p - at).norm())
            .fold(f32::INFINITY, f32::min);
        assert!(nearest < 1.5 * voxel, "pixel ({u}, {v}): {nearest}");
    }
}

/// Missing depth is often marked with the largest number of the format. Every such
/// pixel had voxel blocks of its own, which took gigabytes for one frame.
#[test]
fn a_frame_of_missing_depth_marks_is_an_error_and_leaves_the_volume_alone() {
    let (width, height) = (320, 240);
    let k = CameraIntrinsics::new(262.0, 262.0, 159.5, 119.5, width, height);
    let pixels = (width * height) as usize;
    let mut volume = TSDFVolume::new(0.004, 0.02);
    let mut integrate = |depth: &[f32]| {
        let pose = Matrix4::identity();
        volume.integrate(depth, None, &k, &pose, width as usize, height as usize)?;
        Ok::<_, cv_core::Error>(volume.extract_mesh().len())
    };
    let good = integrate(&vec![1000.0; pixels]).unwrap();
    let error = integrate(&vec![65535.0; pixels]).unwrap_err().to_string();
    assert!(error.contains("with_max_depth"), "{error}");
    assert_eq!(integrate(&vec![1000.0; pixels]).unwrap(), good);
}
