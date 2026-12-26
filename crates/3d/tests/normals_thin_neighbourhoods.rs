//! Normals where the neighbours lie almost on a line.
//!
//! The covariance was summed and solved in f32. On the rings of a lidar scan
//! the nearest neighbours follow the ring, the two smaller eigenvalues are
//! then a rounding error apart, and a vector inside the plane came back as the
//! normal: 41325 of 46800 normals of a noise-free tilted ground plane were
//! more than 5 degrees off. Open3D 0.20 has a largest error of 0.009 degrees on
//! the same points.

use cv_3d::gpu::point_cloud as pc;
use nalgebra::{Point3, Rotation3, Vector3};

type Method = fn(&[Point3<f32>], usize) -> Vec<Vector3<f32>>;

const METHODS: [(&str, Method); 2] = [
    ("cpu", |points, k| pc::compute_normals_cpu(points, k, 0.0)),
    ("kdtree", pc::compute_normals_cpu_kdtree),
];

/// The largest angle between a normal and `truth`, in degrees.
fn worst_angle(normals: &[Vector3<f32>], truth: &Vector3<f64>) -> f64 {
    normals
        .iter()
        .map(|n| {
            let n = n.cast::<f64>();
            n.cross(truth).norm().atan2(n.dot(truth).abs())
        })
        .fold(0.0, f64::max)
        .to_degrees()
}

/// 26 rings of radius 5 to 30 m on the ground 1.8 m below the sensor.
fn lidar_ground(tilt: &Rotation3<f64>) -> Vec<Point3<f32>> {
    let mut points = Vec::new();
    for ring in 0..26 {
        let radius = 5.0 + f64::from(ring);
        for step in 0..1800 {
            let azimuth = (0.2 * f64::from(step)).to_radians();
            let p = Point3::new(radius * azimuth.cos(), radius * azimuth.sin(), -1.8);
            points.push((tilt * p).cast::<f32>());
        }
    }
    points
}

#[test]
fn lidar_rings_on_a_plane() {
    for tilt in [
        Rotation3::identity(),
        Rotation3::from_euler_angles(0.6, -0.8, 1.9),
    ] {
        let points = lidar_ground(&tilt);
        let truth = tilt * Vector3::z();
        for (name, normals) in METHODS {
            let worst = worst_angle(&normals(&points, 15), &truth);
            // The points themselves are rounded to f32: Open3D is 0.009 off.
            assert!(worst < 0.02, "{name}: {worst} degrees");
        }
    }
}

#[test]
fn a_strip_a_millimetre_wide() {
    // 2000 random points on 10 m x 1 mm at z = 0.
    let mut state = 1u64;
    let mut random = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 40) as f32 / (1u32 << 24) as f32
    };
    let points: Vec<Point3<f32>> = (0..2000)
        .map(|_| Point3::new(10.0 * random(), 1e-3 * random(), 0.0))
        .collect();
    for (name, normals) in METHODS {
        let worst = worst_angle(&normals(&points, 15), &Vector3::z());
        assert!(worst < 1e-3, "{name}: {worst} degrees");
    }
}
