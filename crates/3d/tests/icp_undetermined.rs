//! Point-to-plane ICP where the pairs leave directions open.
//!
//! One plane fixes 3 of 6 directions. An LU decomposition divided rounding
//! noise by rounding noise there, and the source slid and turned by degrees
//! and decimetres. On a level plane it refused to answer.

use cv_3d::gpu::registration::icp_point_to_plane;
use nalgebra::{Matrix4, Point3, Vector3};

type Points = Vec<Point3<f32>>;

/// A 40 x 40 grid on a plane with the normal `n`, its normals, and the grid
/// `lift` above it.
fn plane_and_source(
    n: Vector3<f64>,
    centre: Vector3<f64>,
    lift: f64,
) -> (Points, Points, Vec<Vector3<f32>>) {
    let n = n.normalize();
    let a = n.cross(&Vector3::x()).normalize();
    let b = n.cross(&a);
    let grid = |lift: f64| -> Points {
        (0..1600)
            .map(|i| {
                let [x, y] = [i % 40, i / 40].map(|k| f64::from(k) / 19.5 - 1.0);
                Point3::from((centre + a * x + b * y + n * (0.5 + lift)).cast())
            })
            .collect()
    };
    (grid(lift), grid(0.0), vec![n.cast(); 1600])
}

fn rotation_angle(m: &Matrix4<f32>) -> f32 {
    (m.fixed_view::<3, 3>(0, 0) - nalgebra::Matrix3::identity()).norm()
}

#[test]
fn a_source_above_a_plane_moves_along_the_normal_only() {
    for (n, centre, tolerance) in [
        (Vector3::new(0.3, 0.2, 1.0), Vector3::zeros(), 1e-5),
        (Vector3::z(), Vector3::zeros(), 1e-5),
        // f32 coordinates at 500 m are 3e-5 apart.
        (
            Vector3::new(0.3, 0.2, 1.0),
            Vector3::new(500.0, -300.0, 20.0),
            1e-4,
        ),
    ] {
        let (source, target, normals) = plane_and_source(n, centre, 0.02);
        let m = icp_point_to_plane(&source, &target, &normals, 0.1, 30).unwrap();
        assert!(rotation_angle(&m) < tolerance, "{n:?} at {centre:?}: {m}");
        // Measured in the middle of the cloud, where the turn has no arm.
        let middle = Point3::from(centre.cast::<f32>());
        let shift = m.transform_point(&middle) - middle;
        let want = (n.normalize() * -0.02).cast::<f32>();
        assert!((shift - want).norm() < tolerance, "{n:?}: {shift:?}");
    }
}

/// What the plane does determine, the tilt, is still corrected.
#[test]
fn a_tilted_source_is_laid_onto_the_plane() {
    let (_, target, normals) = plane_and_source(Vector3::z(), Vector3::zeros(), 0.0);
    let tilt = nalgebra::Rotation3::from_axis_angle(&Vector3::x_axis(), 0.02f32);
    let source: Vec<_> = target.iter().map(|p| tilt * p).collect();
    let m = icp_point_to_plane(&source, &target, &normals, 0.2, 30).unwrap();
    for p in &source {
        assert!((m.transform_point(p).z - 0.5).abs() < 1e-5);
    }
}

/// A pipe can turn about its axis and slide along it. Far from the origin the
/// rounding of the f32 points must not pass for a direction that is determined.
#[test]
fn a_pipe_does_not_spin_or_slide() {
    let axis = nalgebra::Rotation3::from_euler_angles(0.4, -0.3, 0.0) * Vector3::z();
    let (a, b) = {
        let a = axis.cross(&Vector3::x()).normalize();
        (a, axis.cross(&a))
    };
    for (centre, tolerance) in [
        (Vector3::zeros(), 1e-5),
        (Vector3::new(500.0, -300.0, 20.0), 3e-4),
        (Vector3::new(4000.0, 3000.0, 100.0), 3e-3),
    ] {
        let pipe = |radius: f64, shift: Vector3<f64>| -> (Points, Vec<Vector3<f32>>) {
            (0..4000)
                .map(|i| {
                    let angle = f64::from(i % 100) * std::f64::consts::TAU / 100.0;
                    let n = a * angle.cos() + b * angle.sin();
                    let along = axis * (f64::from(i / 100) / 20.0 - 1.0);
                    let p = centre + shift + along + n * radius;
                    (Point3::from(p.cast::<f32>()), n.cast::<f32>())
                })
                .unzip()
        };
        let (target, normals) = pipe(0.5, Vector3::zeros());
        let (source, _) = pipe(0.5, a * 0.01);
        let m = icp_point_to_plane(&source, &target, &normals, 0.1, 30).unwrap();
        assert!(rotation_angle(&m) < tolerance, "at {centre:?}: {m}");
        // In f64, about the centre.
        let c = centre.push(1.0);
        let shift = (m.cast::<f64>() * c - c).xyz();
        assert!(
            (shift + a * 0.01).norm() < 2.0 * f64::from(tolerance),
            "{shift:?}"
        );
    }
}
