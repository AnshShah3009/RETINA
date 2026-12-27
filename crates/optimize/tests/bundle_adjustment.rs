#![forbid(unsafe_code)]
//! `BundleProblem::solve` against SciPy's `least_squares`, on the problem in
//! `fixtures/bundle_small.txt` (written by `fixtures/bundle_problem.py`), and
//! on degenerate input.

use cv_core::{CameraIntrinsics, Distortion, Pose, RobustLoss};
use cv_optimize::bundle_adjustment::*;
use cv_optimize::robust_kernel::RobustKernel;
use nalgebra::{Point2, Point3, UnitQuaternion, Vector3};

/// Parse a file of `bundle_problem.py`. Returns the right-image columns too, so
/// that a test can choose between monocular and stereo residuals.
fn parse(text: &str) -> (BundleProblem, Vec<f64>) {
    let mut lines = text.lines().map(|l| {
        l.split_whitespace()
            .map_while(|v| v.parse::<f64>().ok())
            .collect::<Vec<f64>>()
    });
    let h = lines.next().unwrap();
    let mut p = BundleProblem::new(CameraIntrinsics::new(h[3], h[4], h[5], h[6], 640, 480));
    p.baseline = h[7];
    for c in lines.by_ref().take(h[0] as usize) {
        let q = UnitQuaternion::from_scaled_axis(Vector3::new(c[1], c[2], c[3]));
        p.add_camera(
            Pose::from_quat_translation(q, Vector3::new(c[4], c[5], c[6])),
            c[0] == 1.0,
        );
    }
    for x in lines.by_ref().take(h[1] as usize) {
        p.add_point(Point3::new(x[0], x[1], x[2]));
    }
    let mut right = Vec::new();
    for o in lines.take(h[2] as usize) {
        p.add_observation(o[0] as usize, o[1] as usize, Point2::new(o[2], o[3]));
        right.push(o[4]);
    }
    (p, right)
}

const FIXTURE: &str = include_str!("fixtures/bundle_small.txt");

fn small() -> BundleProblem {
    parse(FIXTURE).0
}

fn small_stereo() -> BundleProblem {
    let (mut p, right) = parse(FIXTURE);
    for (o, r) in p.observations.iter_mut().zip(right) {
        o.right_x = Some(r);
    }
    p
}

/// Cost, fx, fy, cx, cy at SciPy's minimum.
fn expected(variant: &str) -> [f64; 5] {
    let line = FIXTURE
        .lines()
        .find(|l| l.split_whitespace().nth(1) == Some(variant))
        .unwrap();
    let mut values = line.split_whitespace().skip(2).map(|v| v.parse().unwrap());
    [(); 5].map(|_| values.next().unwrap())
}

fn tight(solver: ReducedSolver) -> BundleOptions {
    BundleOptions {
        max_iterations: 300,
        kernel: RobustKernel::Huber(2.0),
        solver,
        cost_tolerance: 1e-13,
        step_tolerance: 1e-13,
        ..Default::default()
    }
}

fn check(variant: &str, mut problem: BundleProblem, options: BundleOptions) {
    let [cost, fx, fy, cx, cy] = expected(variant);
    let report = problem.solve(&options).unwrap();
    println!("{variant}: {report:?}, SciPy {cost}");
    assert!(
        (report.final_cost - cost).abs() < 1e-7 * cost,
        "{variant}: cost {} against SciPy's {cost}",
        report.final_cost
    );
    let k = problem.intrinsics[0];
    for (name, ours, theirs) in [
        ("fx", k.fx, fx),
        ("fy", k.fy, fy),
        ("cx", k.cx, cx),
        ("cy", k.cy, cy),
    ] {
        // SciPy stops at a relative cost change of 1e-14, which leaves the
        // weakly determined principal point free to about this much.
        assert!(
            (ours - theirs).abs() < 0.02,
            "{variant}: {name} {ours} against {theirs}"
        );
    }
}

#[test]
fn reaches_the_scipy_minimum() {
    for solver in [
        ReducedSolver::Auto,
        ReducedSolver::Dense,
        ReducedSolver::Sparse,
    ] {
        let plain = BundleOptions {
            kernel: RobustKernel::None,
            ..tight(solver)
        };
        check("plain", small(), plain);
        check("huber", small(), tight(solver));
        check("stereo", small_stereo(), tight(solver));
        let focal = BundleOptions {
            refine_intrinsics: IntrinsicsRefinement::Focal,
            ..tight(solver)
        };
        check("focal", small(), focal);
        let all = BundleOptions {
            refine_intrinsics: IntrinsicsRefinement::FocalAndPrincipalPoint,
            ..tight(solver)
        };
        check("intrinsics", small_stereo(), all);
    }
}

/// Two groups with one estimate each: splitting the cameras of a problem whose
/// cameras are identical can only lower the cost, and both estimates move.
#[test]
fn separate_intrinsics_groups_are_refined_separately() {
    let options = BundleOptions {
        refine_intrinsics: IntrinsicsRefinement::Focal,
        ..tight(ReducedSolver::Auto)
    };
    let mut one = small();
    let shared = one.solve(&options).unwrap().final_cost;
    let mut two = small();
    two.intrinsics.push(two.intrinsics[0]);
    for c in two.cameras.iter_mut().skip(3) {
        c.intrinsics = 1;
    }
    let split = two.solve(&options).unwrap().final_cost;
    println!("shared {shared}, split {split}, {:?}", two.intrinsics);
    assert!(split < shared);
    assert_ne!(two.intrinsics[0].fx, two.intrinsics[1].fx);
    // The generator used fx = 520 for every camera and started from 530.4.
    assert!(two.intrinsics.iter().all(|k| (k.fx - 520.0).abs() < 8.0));
}

/// Fixed cameras must come back bit for bit, and the outliers must be visible.
#[test]
fn keeps_fixed_cameras_and_reports_outliers() {
    let mut p = small();
    let before = p.cameras[1].pose;
    p.solve(&tight(ReducedSolver::Auto)).unwrap();
    // A redescending kernel needs a start this good: it ignores what is far off.
    let kernel = RobustKernel::from(RobustLoss::Tukey { mu: 8.0 });
    p.solve(&BundleOptions {
        kernel,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(p.cameras[1].pose.rotation, before.rotation);
    assert_eq!(p.cameras[1].pose.translation, before.translation);
    let errors = p.reprojection_errors();
    assert_eq!(errors.len(), p.observations.len());
    let large = errors.iter().filter(|e| **e > 8.0).count();
    assert!(
        (1..=20).contains(&large),
        "{large} of {} are outliers",
        errors.len()
    );
}

#[test]
fn empty_and_immobile_problems_are_left_alone() {
    let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
    let mut empty = BundleProblem::new(k);
    let r = empty.solve(&BundleOptions::default()).unwrap();
    assert_eq!(r.termination, BundleTermination::NothingToOptimise);
    assert_eq!((r.initial_cost, r.iterations), (0.0, 0));

    // A camera and a point that nothing connects.
    let mut p = BundleProblem::new(k);
    p.add_camera(Pose::identity(), false);
    p.add_point(Point3::new(0.0, 0.0, 3.0));
    p.solve(&BundleOptions::default()).unwrap();
    assert_eq!(p.points[0], Point3::new(0.0, 0.0, 3.0));

    // One observation of one point, by a fixed and by a free camera. The depth
    // cannot be determined; the point must still land on the ray.
    for fixed in [true, false] {
        let mut p = BundleProblem::new(k);
        p.add_camera(Pose::identity(), fixed);
        p.add_point(Point3::new(0.0, 0.0, 3.0));
        p.add_observation(0, 0, Point2::new(330.0, 240.0));
        let r = p.solve(&BundleOptions::default()).unwrap();
        assert!(r.final_cost < 1e-9, "fixed={fixed}: {r:?}");
        assert!(p.points[0].iter().all(|v| v.is_finite()));
    }
}

/// All cameras fixed: triangulation refinement only.
#[test]
fn refines_points_under_fixed_cameras() {
    let mut p = small();
    for c in &mut p.cameras {
        c.fixed = true;
    }
    let r = p.solve(&tight(ReducedSolver::Auto)).unwrap();
    assert_eq!(r.termination, BundleTermination::Converged);
    assert!(r.final_cost < 0.9 * r.initial_cost, "{r:?}");
}

#[test]
fn a_point_behind_its_camera_is_ignored_and_reported() {
    let mut p = small();
    let clean = p
        .clone()
        .solve(&tight(ReducedSolver::Auto))
        .unwrap()
        .final_cost;
    let behind = p.add_point(Point3::new(0.0, 0.0, -5.0));
    p.add_observation(2, behind, Point2::new(100.0, 100.0));
    let r = p.solve(&tight(ReducedSolver::Auto)).unwrap();
    assert_eq!(r.ignored_observations, 1);
    assert!((r.final_cost - clean).abs() < 1e-7 * clean);
    assert_eq!(p.points[behind], Point3::new(0.0, 0.0, -5.0));
    assert_eq!(*p.reprojection_errors().last().unwrap(), f64::INFINITY);
}

#[test]
fn invalid_input_is_an_error_and_changes_nothing() {
    let cases: [(&str, fn(&mut BundleProblem)); 9] = [
        ("camera index", |p| p.observations[3].camera = 99),
        ("point index", |p| p.observations[3].point = 99_999),
        ("NaN pixel", |p| p.observations[3].pixel.x = f64::NAN),
        ("NaN weight", |p| p.observations[3].weight = f64::NAN),
        ("NaN point", |p| p.points[0].y = f64::NAN),
        ("NaN pose", |p| p.cameras[2].pose.translation.x = f64::NAN),
        ("focal", |p| p.intrinsics[0].fx = 0.0),
        ("intrinsics index", |p| p.cameras[0].intrinsics = 1),
        ("stereo without baseline", |p| {
            p.baseline = 0.0;
            p.observations[0].right_x = Some(10.0);
        }),
    ];
    for (what, spoil) in cases {
        let mut p = small();
        spoil(&mut p);
        let before = p.points[5];
        assert!(p.solve(&BundleOptions::default()).is_err(), "{what}");
        assert_eq!(p.points[5], before, "{what}");
    }
    let bad_kernel = BundleOptions {
        kernel: RobustKernel::Huber(-1.0),
        ..Default::default()
    };
    assert!(small().solve(&bad_kernel).is_err());
}

#[test]
fn result_does_not_depend_on_the_thread_count() {
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut p = small_stereo();
                p.solve(&BundleOptions {
                    refine_intrinsics: IntrinsicsRefinement::Focal,
                    ..Default::default()
                })
                .unwrap();
                p.points
            })
    };
    assert_eq!(run(1), run(6));
}

/// `BA_PROBLEM=/tmp/ba50.txt cargo test -p cv-optimize --test bundle_adjustment
/// -- --ignored --nocapture`, with a file from `bundle_problem.py problem 50 100`.
#[test]
#[ignore = "timing; needs BA_PROBLEM"]
fn time_a_generated_problem() {
    let path = std::env::var("BA_PROBLEM").expect("BA_PROBLEM names a problem file");
    let (problem, _) = parse(&std::fs::read_to_string(path).unwrap());
    // Plain squares with one fixed camera is what `cv_sfm::bundle_adjust`
    // minimises with `robust_kernel: false`.
    let mut one_fixed = problem.clone();
    one_fixed.cameras[1].fixed = false;
    let huber = RobustKernel::Huber(2.0);
    for (problem, kernel, solver) in [
        (&one_fixed, RobustKernel::None, ReducedSolver::Auto),
        (&problem, huber, ReducedSolver::Auto),
        (&problem, huber, ReducedSolver::Dense),
        (&problem, huber, ReducedSolver::Sparse),
    ] {
        let options = BundleOptions {
            kernel,
            solver,
            ..Default::default()
        };
        let mut times = Vec::new();
        let mut report = None;
        for _ in 0..7 {
            let mut p = problem.clone();
            let t = std::time::Instant::now();
            report = Some(p.solve(&options).unwrap());
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "{kernel:?} {solver:?}: median {:.1} ms (min {:.1}), {report:?}",
            times[3], times[0]
        );
    }
}

/// Two unlike lenses look at the same scene, and each is refined from a guess
/// that is 25 % off and knows no distortion.
#[test]
fn focal_lengths_and_radial_distortion_of_two_cameras() {
    let truth = [
        (
            CameraIntrinsics::new(520.0, 546.0, 320.0, 240.0, 640, 480),
            [-0.21, 0.06],
        ),
        (
            CameraIntrinsics::new(900.0, 900.0, 500.0, 375.0, 1000, 750),
            [0.08, -0.03],
        ),
    ];
    let mut p = BundleProblem::new(truth[0].0);
    p.intrinsics.push(truth[1].0);
    let points: Vec<Point3<f64>> = (0..240)
        .map(|i| {
            let i = f64::from(i);
            let (x, y) = ((0.37 * i).sin(), (0.61 * i + 1.0).cos());
            Point3::new(2.2 * x, 1.6 * y, 4.0 + 1.5 * (0.23 * i).sin())
        })
        .collect();
    for x in &points {
        p.add_point(*x);
    }
    for i in 0..10 {
        let at = f64::from(i) - 4.5;
        let q = UnitQuaternion::from_euler_angles(0.03 * at, -0.08 * at, 0.2 * (at * 1.7).sin());
        let pose = Pose::from_quat_translation(q, Vector3::new(0.35 * at, 0.1 * at.cos(), 0.0));
        let camera = p.add_camera(pose, i < 2);
        p.cameras[camera].intrinsics = (i % 2) as usize;
        let (k, [k1, k2]) = truth[(i % 2) as usize];
        for (j, x) in points.iter().enumerate() {
            let c = pose.transform_point(x);
            let (a, b) = Distortion::new(k1, k2, 0.0, 0.0, 0.0).apply(c.x / c.z, c.y / c.z);
            p.add_observation(camera, j, Point2::new(k.fx * a + k.cx, k.fy * b + k.cy));
        }
    }
    for k in &mut p.intrinsics {
        k.fx *= 1.25;
        k.fy *= 1.25;
    }
    let options = BundleOptions {
        max_iterations: 100,
        refine_intrinsics: IntrinsicsRefinement::FocalAndRadial,
        cost_tolerance: 1e-14,
        ..Default::default()
    };
    let report = p.solve(&options).unwrap();
    assert!(report.final_cost < 1e-12, "{report:?}");
    for (i, (k, radial)) in truth.iter().enumerate() {
        let got = &p.intrinsics[i];
        assert!((got.fx - k.fx).abs() < 1e-4, "{i}: {got:?}");
        assert!((got.fy - k.fy).abs() < 1e-4, "{i}: {got:?}");
        assert_eq!((got.cx, got.cy), (k.cx, k.cy));
        for (got, want) in p.radial[i].iter().zip(radial) {
            assert!((got - want).abs() < 1e-6, "{i}: {:?}", p.radial[i]);
        }
    }
    assert!(p.reprojection_errors().iter().all(|e| *e < 1e-5));

    // A lens that is known takes part as it is.
    let mut fixed = p.clone();
    fixed.cameras[5].pose.translation.x += 0.01;
    fixed
        .solve(&BundleOptions {
            cost_tolerance: 1e-14,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(fixed.radial, p.radial);
    assert!((fixed.cameras[5].pose.translation - p.cameras[5].pose.translation).norm() < 1e-7);

    // A rectified pair has no distortion left.
    fixed.baseline = 0.1;
    fixed.observations[0].right_x = Some(100.0);
    assert!(fixed.solve(&BundleOptions::default()).is_err());
    let mut wrong = p;
    wrong.radial[1][0] = f64::NAN;
    assert!(wrong.solve(&BundleOptions::default()).is_err());
}
