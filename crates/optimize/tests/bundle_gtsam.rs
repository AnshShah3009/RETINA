#![forbid(unsafe_code)]
//! `BundleProblem::solve` against GTSAM 4.3.0 (`fixtures/bundle_gtsam.py`): a
//! weight on every observation, right-image columns on some of them, wrong
//! observations under Huber's kernel, a wall and points close to the cameras.

use cv_core::{CameraIntrinsics, Pose};
use cv_optimize::bundle_adjustment::*;
use cv_optimize::robust_kernel::RobustKernel;
use nalgebra::{Point2, Point3, UnitQuaternion, Vector3};

const FIXTURE: &str = include_str!("fixtures/bundle_gtsam.txt");
const HUBER: f64 = 2.447;

fn numbers(line: &str) -> Vec<f64> {
    line.split_whitespace()
        .map_while(|v| v.parse().ok())
        .collect()
}

fn pose(v: &[f64]) -> Pose {
    let q = UnitQuaternion::from_scaled_axis(Vector3::new(v[0], v[1], v[2]));
    Pose::from_quat_translation(q, Vector3::new(v[3], v[4], v[5]))
}

/// The problem with its first `fixed` cameras held, and GTSAM's minimum.
fn load(variant: &str, stereo: bool, fixed: usize) -> (BundleProblem, f64, Vec<Pose>) {
    let mut lines = FIXTURE.lines();
    let h = numbers(lines.next().unwrap());
    let mut p = BundleProblem::new(CameraIntrinsics::new(h[3], h[4], h[5], h[6], 640, 480));
    p.baseline = h[7];
    for (c, line) in lines.by_ref().take(h[0] as usize).enumerate() {
        p.add_camera(pose(&numbers(line)[1..]), c < fixed);
    }
    for x in lines.by_ref().take(h[1] as usize).map(numbers) {
        p.add_point(Point3::new(x[0], x[1], x[2]));
    }
    for o in lines.by_ref().take(h[2] as usize).map(numbers) {
        p.add_observation(o[0] as usize, o[1] as usize, Point2::new(o[2], o[3]));
        let last = p.observations.last_mut().unwrap();
        last.right_x = (stereo && !o[4].is_nan()).then_some(o[4]);
        last.weight = o[5];
    }
    let mut lines = lines.skip_while(|l| l.split_whitespace().nth(1) != Some(variant));
    let cost = lines.next().unwrap().split_whitespace().nth(2).unwrap();
    let cameras = lines.take(h[0] as usize).map(|l| pose(&numbers(l)));
    (p, cost.parse().unwrap(), cameras.collect())
}

#[test]
fn reaches_the_minimum_of_gtsam() {
    // Without right-image columns, two fixed cameras are needed for the scale.
    for (variant, stereo, fixed) in [("mono", false, 2), ("stereo", true, 1)] {
        for solver in [ReducedSolver::Dense, ReducedSolver::Sparse] {
            let (mut problem, cost, cameras) = load(variant, stereo, fixed);
            let options = BundleOptions {
                max_iterations: 500,
                kernel: RobustKernel::Huber(HUBER),
                solver,
                cost_tolerance: 0.0,
                step_tolerance: 1e-12,
                ..Default::default()
            };
            let report = problem.solve(&options).unwrap();
            let mut worst = 0.0f64;
            for (ours, theirs) in problem.cameras.iter().zip(&cameras) {
                worst = worst
                    .max(ours.pose.rotation.angle_to(&theirs.rotation))
                    .max((ours.pose.translation - theirs.translation).norm());
            }
            assert!((report.final_cost - cost).abs() < 1e-8 * cost, "{variant}");
            assert!(worst < 1e-6, "{variant}: {worst:.1e}");
        }
    }
}
