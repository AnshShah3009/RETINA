//! `segment_plane` must return the plane of all its points, not of three.

mod clouds;

use clouds::SplitMix;
use cv_core::PointCloud;
use cv_pointcloud::segment_plane;
use nalgebra::{Point3, Vector3};

/// 5000 points of `z = 0` with 0.01 noise and 3000 of clutter, moved by `far`.
fn floor_and_clutter(seed: u64, far: Vector3<f64>) -> PointCloud {
    let mut rng = SplitMix(seed);
    let points = (0..8000).map(|i| {
        let [x, y, z] = std::array::from_fn(|_| 2.0 * rng.unit());
        let normal =
            (-2.0 * (1.0 - rng.unit()).ln()).sqrt() * (std::f64::consts::TAU * rng.unit()).cos();
        let z = if i < 5000 { 0.01 * normal } else { z - 1.0 };
        Point3::from((Vector3::new(x, y, z) + far).cast::<f32>())
    });
    PointCloud::new(points.collect())
}

/// Open3D 0.20 is 0.02 to 0.14 degrees off on such clouds. The plane through
/// three points was up to 0.9 degrees off.
#[test]
fn the_plane_is_fitted_to_all_its_points() {
    // In map coordinates too, where f32 holds millimetres.
    for far in [Vector3::zeros(), Vector3::new(4000.0, -7000.0, 300.0)] {
        for seed in 0..8 {
            let cloud = floor_and_clutter(seed, far);
            let (plane, on_it) = segment_plane(&cloud, 0.03, 3, 1000);
            let [a, b, c, d] = plane.unwrap().map(f64::from);
            let tilt = a.hypot(b).atan2(c.abs()).to_degrees();
            assert!(tilt < 0.06, "seed {seed}: {tilt} degrees");
            // Height of the plane at the middle of the floor.
            let height = -(a * (far.x + 1.0) + b * (far.y + 1.0) + d) / c - far.z;
            assert!(height.abs() < 0.002, "seed {seed}: {height} m high");
            // 99.7 % of the floor is within 3 sigma, and 3 % of the clutter.
            assert!((5020..5150).contains(&on_it.len()), "{}", on_it.len());
        }
    }
}

#[test]
fn no_plane_is_no_panic() {
    let line = PointCloud::new((0..50).map(|i| Point3::new(i as f32, 0.0, 0.0)).collect());
    let cloud = floor_and_clutter(1, Vector3::zeros());
    for (cloud, threshold, n, iterations) in [
        (&line, 0.1, 3, 1000),
        (&cloud, 0.0, 3, 1000),
        (&cloud, f32::NAN, 3, 1000),
        (&cloud, 0.1, 2, 1000),
        (&cloud, 0.1, 3, 0),
    ] {
        assert_eq!(
            segment_plane(cloud, threshold, n, iterations),
            (None, vec![])
        );
    }
}
