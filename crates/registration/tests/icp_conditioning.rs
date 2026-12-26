//! Point-to-plane ICP must not depend on where the origin is, and must solve
//! the motions that a flat target does determine. On the GPU path too, where
//! there is a GPU.

use cv_core::point_cloud::PointCloud;
use cv_hal::compute::ComputeDevice;
use cv_hal::gpu::GpuContext;
use cv_registration::registration::{
    registration_colored_icp, registration_icp_point_to_plane, registration_icp_point_to_plane_ctx,
};
use nalgebra::{Matrix4, Point3, Rotation3, Vector3};
use std::sync::OnceLock;

/// A wavy 2x2 surface with exact normals, its corner at `offset`.
fn wavy_surface(offset: Vector3<f32>) -> PointCloud {
    let n = 60;
    let (mut points, mut normals) = (Vec::new(), Vec::new());
    for i in 0..n {
        for j in 0..n {
            let (x, y) = (i as f32 / n as f32 * 2.0, j as f32 / n as f32 * 2.0);
            let z = 0.2 * (3.0 * x).sin() + 0.15 * (4.0 * y).cos();
            let (dx, dy) = (0.6 * (3.0 * x).cos(), -0.6 * (4.0 * y).sin());
            points.push(Point3::new(x, y, z) + offset);
            normals.push(Vector3::new(-dx, -dy, 1.0).normalize());
        }
    }
    PointCloud {
        points,
        normals: Some(normals),
        colors: None,
    }
}

/// The GPU, if there is one.
fn gpu() -> Option<ComputeDevice<'static>> {
    static GPU: OnceLock<Option<GpuContext>> = OnceLock::new();
    let context = GPU.get_or_init(|| GpuContext::new().ok()).as_ref();
    if context.is_none() {
        eprintln!("no GPU: only the CPU path is checked");
    }
    context.map(ComputeDevice::Gpu)
}

/// RMS distance between `transform * source[i]` and `target[i]`, in f64.
fn error_to_truth(transform: &Matrix4<f32>, source: &PointCloud, target: &PointCloud) -> f64 {
    let t = transform.cast::<f64>();
    let sum: f64 = source
        .points
        .iter()
        .zip(&target.points)
        .map(|(s, q)| (t.transform_point(&s.cast()) - q.cast::<f64>()).norm_squared())
        .sum();
    (sum / source.points.len() as f64).sqrt()
}

/// The normal equations were summed in f32 about the origin. The lever arm of
/// the rotation rows is then the distance to the origin, and at 500 units (a
/// map in local survey coordinates) the solve returned noise: the initial error
/// of 0.041 was still 0.019 after 50 iterations.
#[test]
fn icp_converges_far_from_the_origin() {
    for offset in [0.0f32, 100.0, 500.0, 1000.0, 5000.0] {
        let target = wavy_surface(Vector3::new(offset, offset, 0.0));
        let centre = Point3::new(offset + 1.0, offset + 1.0, 0.0);
        let tilt = Rotation3::from_euler_angles(0.02f32, -0.015, 0.03);
        let shift = Vector3::new(0.02, -0.01, 0.015);
        let moved = |p: &Point3<f32>| centre + tilt * (p - centre) + shift;
        let source = PointCloud {
            points: target.points.iter().map(moved).collect(),
            normals: None,
            colors: None,
        };
        let init = Matrix4::identity();
        let cpu = registration_icp_point_to_plane(&source, &target, 0.2, &init, 50).unwrap();
        let on_gpu = gpu().map(|d| {
            registration_icp_point_to_plane_ctx(&source, &target, 0.2, &init, 50, &d).unwrap()
        });
        for (name, result) in [("cpu", Some(cpu)), ("gpu", on_gpu)] {
            let Some(result) = result else { continue };
            let error = error_to_truth(&result.transformation, &source, &target);
            // f32 coordinates resolve 6e-8 of their size.
            let resolution = 1e-5 + 5e-7 * f64::from(offset);
            assert!(
                error < resolution,
                "{name}, offset {offset}: {error} from the truth after {} iterations, \
                 want < {resolution}",
                result.num_iterations
            );
        }
    }
}

/// A plane fixes the distance along its normal and the tilt, not the slide or
/// the spin. Unless the normal was an axis, rounding hid the singularity from
/// the exact inverse, the garbage step made things worse, and the unmoved pose
/// came back as the result.
#[test]
fn icp_onto_a_tilted_plane_closes_the_gap() {
    let normals = [
        Vector3::new(0.0f32, 0.0, 1.0),
        Vector3::new(0.6, 0.0, 0.8),
        Vector3::new(0.3, 0.5, 0.8).normalize(),
    ];
    for normal in normals {
        for offset in [0.0f32, 10.0] {
            let a = normal.cross(&Vector3::y()).normalize();
            let b = normal.cross(&a);
            let corner = Vector3::new(offset, offset, 0.0);
            let points: Vec<Point3<f32>> = (0..1600)
                .map(|i| {
                    let (u, v) = ((i / 40) as f32 * 0.05, (i % 40) as f32 * 0.05);
                    Point3::from(a * u + b * v + corner)
                })
                .collect();
            // One flat colour, so colored ICP has nothing more to go on.
            let grey = vec![Point3::new(0.5f32, 0.5, 0.5); points.len()];
            let source = PointCloud {
                points: points.iter().map(|p| p + normal * 0.02).collect(),
                normals: None,
                colors: Some(grey.clone()),
            };
            let target = PointCloud {
                normals: Some(vec![normal; points.len()]),
                points,
                colors: Some(grey),
            };
            let init = Matrix4::identity();
            let plain = registration_icp_point_to_plane(&source, &target, 0.2, &init, 30).unwrap();
            let colored =
                registration_colored_icp(&source, &target, 0.2, &init, 30, 0.968).unwrap();
            let mut results = vec![
                ("plain", plain.transformation, plain.inlier_rmse),
                ("colored", colored.transformation, colored.inlier_rmse),
            ];
            if let Some(d) = gpu() {
                let r = registration_icp_point_to_plane_ctx(&source, &target, 0.2, &init, 30, &d)
                    .unwrap();
                results.push(("gpu", r.transformation, r.inlier_rmse));
            }
            for (name, transformation, rmse) in results {
                // Nothing asks for a slide, so the smallest motion is the exact one.
                let error = error_to_truth(&transformation, &source, &target);
                assert!(
                    error < 1e-5 && rmse < 1e-5,
                    "{name}, normal {normal:?} offset {offset}: {error} from the truth, rmse {rmse}"
                );
            }
        }
    }
}

/// A pipe can turn about its axis and slide along it. Far from the origin the
/// rounding of the f32 points must not pass for a direction that is determined.
#[test]
fn a_pipe_does_not_spin_or_slide() {
    let axis = Rotation3::from_euler_angles(0.4, -0.3, 0.0) * Vector3::z();
    let a = axis.cross(&Vector3::x()).normalize();
    let b = axis.cross(&a);
    for (centre, tolerance) in [
        (Vector3::zeros(), 1e-5),
        (Vector3::new(500.0, -300.0, 20.0), 3e-4),
        (Vector3::new(4000.0, 3000.0, 100.0), 3e-3),
    ] {
        let pipe = |shift: Vector3<f64>| {
            let (points, normals) = (0..4000)
                .map(|i| {
                    let angle = f64::from(i % 100) * std::f64::consts::TAU / 100.0;
                    let n = a * angle.cos() + b * angle.sin();
                    let along = axis * (f64::from(i / 100) / 20.0 - 1.0);
                    let p = centre + shift + along + n * 0.5;
                    (Point3::from(p.cast::<f32>()), n.cast::<f32>())
                })
                .unzip();
            PointCloud {
                points,
                normals: Some(normals),
                colors: None,
            }
        };
        let (source, target) = (pipe(a * 0.01), pipe(Vector3::zeros()));
        let init = Matrix4::identity();
        let mut results =
            vec![registration_icp_point_to_plane(&source, &target, 0.1, &init, 30).unwrap()];
        if let Some(gpu) = gpu() {
            results.push(
                registration_icp_point_to_plane_ctx(&source, &target, 0.1, &init, 30, &gpu)
                    .unwrap(),
            );
        }
        for result in results {
            let m = result.transformation.cast::<f64>();
            let turn = (m.fixed_view::<3, 3>(0, 0) - nalgebra::Matrix3::identity()).norm();
            assert!(turn < tolerance, "at {centre:?}: {m}");
            let c = centre.push(1.0);
            let shift = (m * c - c).xyz();
            assert!(
                (shift + a * 0.01).norm() < 2.0 * tolerance,
                "at {centre:?}: {shift:?}"
            );
        }
    }
}
