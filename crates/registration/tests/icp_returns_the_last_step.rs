//! ICP returns the pose it converged to, as Open3D does.
//!
//! It used to return the step with the highest fitness. That is the share of
//! points with a neighbour within the maximum distance, and ICP does not maximise
//! it: with noise, outliers or partial overlap a pose near the start can have a few
//! pairs more than the converged one. On the partly overlapping scene below the
//! result was 2.2 degrees off, and Open3D's 0.02.

mod scenes;

use cv_core::PointCloud;
use cv_hal::compute::ComputeDevice;
use cv_hal::gpu::GpuContext;
use cv_registration::{
    evaluate_registration, registration_colored_icp, registration_icp_point_to_plane,
    registration_icp_point_to_plane_ctx, registration_multi_scale_icp,
};
use nalgebra::{Matrix4, Point3, Vector3};
use scenes::{distance, errors, references, rigid, scene};

const COUNT: usize = 3000;
const OPEN3D: &str = include_str!("fixtures/icp_open3d.txt");

/// Compare a method with Open3D on every scene.
fn compare(
    method: &str,
    run: impl Fn(&PointCloud, &PointCloud, &Matrix4<f32>) -> (Matrix4<f32>, f32, f32),
) {
    for line in references(OPEN3D).filter(|line| line[1] == method) {
        let name = line[0];
        let want: Vec<f64> = line[2..].iter().map(|v| v.parse().unwrap()).collect();
        let (source, target, truth) = scene(name, COUNT);
        let start = truth * rigid([0.05, 0.03, -0.04], [0.08, -0.07, 0.05]);
        let (pose, fitness, rmse) = run(&source, &target, &start.cast());

        let mut open3d = Matrix4::identity();
        for (i, v) in want[2..].iter().enumerate() {
            open3d[(i / 4, i % 4)] = *v;
        }
        let (degrees, metres) = errors(&pose, &open3d);
        assert!(
            degrees < 0.02 && metres < 5e-4,
            "{method} on {name}: {degrees} degrees and {metres} m from Open3D's pose; \
             {:?} from the true one",
            errors(&pose, &truth)
        );
        assert!(
            (f64::from(fitness) - want[0]).abs() < 1e-3 && (f64::from(rmse) - want[1]).abs() < 1e-4,
            "{method} on {name}: fitness {fitness} and RMSE {rmse}, Open3D {:?}",
            &want[..2]
        );
        let evaluated = evaluate_registration(&source, &target, &pose, distance(COUNT));
        assert!(
            (evaluated.0 - fitness).abs() < 1e-6 && (evaluated.1 - rmse).abs() < 1e-6,
            "{method} on {name}: reported {:?}, evaluated {evaluated:?}",
            (fitness, rmse)
        );
    }
}

#[test]
fn point_to_plane_equals_open3d() {
    compare("plane", |source, target, start| {
        let r =
            registration_icp_point_to_plane(source, target, distance(COUNT), start, 50).unwrap();
        (r.transformation, r.fitness, r.inlier_rmse)
    });
}

#[test]
fn every_stage_of_multi_scale_equals_open3d() {
    compare("plane", |source, target, start| {
        let distances = [0.3, distance(COUNT)];
        let r = registration_multi_scale_icp(source, target, &distances, start, 50).unwrap();
        (r.transformation, r.fitness, r.inlier_rmse)
    });
}

#[test]
fn colored_equals_open3d() {
    compare("color", |source, target, start| {
        let r =
            registration_colored_icp(source, target, distance(COUNT), start, 50, 0.968).unwrap();
        (r.transformation, r.fitness, r.inlier_rmse)
    });
}

#[test]
fn the_gpu_path_equals_open3d() {
    let Ok(gpu) = GpuContext::new() else {
        eprintln!("no GPU: skipping");
        return;
    };
    compare("plane", |source, target, start| {
        let device = ComputeDevice::Gpu(&gpu);
        let r = registration_icp_point_to_plane_ctx(
            source,
            target,
            distance(COUNT),
            start,
            50,
            &device,
        )
        .unwrap();
        (r.transformation, r.fitness, r.inlier_rmse)
    });
}

/// Without a step, the result is the start and its metrics.
#[test]
fn no_iterations_evaluate_the_start() {
    let (source, target, truth) = scene("full", COUNT);
    let start = truth.cast();
    let (fitness, rmse) = evaluate_registration(&source, &target, &start, distance(COUNT));
    let cpu = registration_icp_point_to_plane(&source, &target, distance(COUNT), &start, 0);
    let gpu = GpuContext::new().ok().map(|gpu| {
        registration_icp_point_to_plane_ctx(
            &source,
            &target,
            distance(COUNT),
            &start,
            0,
            &ComputeDevice::Gpu(&gpu),
        )
        .unwrap()
    });
    for r in cpu.into_iter().chain(gpu) {
        assert_eq!((r.transformation, r.num_iterations), (start, 0));
        assert!((r.fitness - fitness).abs() < 1e-6 && (r.inlier_rmse - rmse).abs() < 1e-6);
    }
}

/// A step that leaves fewer than three pairs is not taken: there is nothing to
/// measure it by.
#[test]
fn a_step_out_of_reach_is_not_returned() {
    // A plane whose normals lean by 0.05 to either side, and points that are 0.02
    // above or below it to match: a motion of 0.02 / 0.05 = 0.4 explains all of it.
    let side = |i: usize| {
        if (i / 6 + i % 6).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    };
    let points: Vec<_> = (0..36)
        .map(|i| Point3::new((i / 6) as f32, (i % 6) as f32, 0.0))
        .collect();
    let normals = (0..36).map(|i| Vector3::new(0.05 * side(i), 0.0, 1.0).normalize());
    let source = points.iter().enumerate();
    let source = source.map(|(i, p)| p + Vector3::new(0.0, 0.0, 0.02 * side(i)));
    let source = PointCloud::new(source.collect());
    let target = PointCloud::new(points)
        .with_normals(normals.collect())
        .unwrap();
    let start = Matrix4::identity();
    let r = registration_icp_point_to_plane(&source, &target, 0.05, &start, 20).unwrap();
    assert_eq!((r.transformation, r.num_iterations), (start, 0));
    assert_eq!(r.fitness, 1.0);
    assert!((r.inlier_rmse - 0.02).abs() < 1e-6, "{r:?}");
}
