//! The robust estimators against cv2 5.1.0, with every choice of scoring,
//! sampling and local optimisation. `fixtures/usac_cv2.py` made the values.

use cv_calib3d::{
    LocalOptimMethod, ScoreMethod, UsacOptions, UsacResult, UsacSampling, estimate_affine_2d,
    estimate_affine_3d, estimate_affine_partial_2d, estimate_similarity_3d,
    find_essential_mat_usac, find_fundamental_mat_usac, find_homography_usac, fit_similarity_3d,
    solve_pnp_usac,
};
use cv_core::{CameraIntrinsics, Distortion};
use nalgebra::{Isometry3, Point, Point2, Point3, Vector3};

const REFERENCE: &str = include_str!("fixtures/usac_cv2.txt");

fn values(name: &str) -> Vec<f64> {
    let line = REFERENCE
        .lines()
        .find_map(|l| l.strip_prefix(name)?.strip_prefix(' '));
    line.unwrap()
        .split(' ')
        .map(|v| v.parse().unwrap())
        .collect()
}

fn points<const D: usize>(name: &str) -> Vec<Point<f64, D>> {
    values(name).chunks(D).map(Point::from_slice).collect()
}

fn camera() -> CameraIntrinsics {
    CameraIntrinsics::new(700.0, 710.0, 320.0, 240.0, 640, 480)
}

fn lens() -> Distortion {
    Distortion::new(-0.2, 0.05, 1e-3, -2e-3, 0.01)
}

/// Rows of a model, to compare with cv2's.
fn rows<const R: usize, const C: usize>(m: nalgebra::SMatrix<f64, R, C>) -> Vec<f64> {
    m.transpose().as_slice().to_vec()
}

type Flat = cv_calib3d::Result<UsacResult<Vec<f64>>>;

fn flat<M>(fit: cv_calib3d::Result<UsacResult<M>>, model: impl Fn(M) -> Vec<f64>) -> Flat {
    fit.map(|fit| UsacResult {
        model: model(fit.model),
        inliers: fit.inliers,
        score: fit.score,
        mask: fit.mask,
        iterations: fit.iterations,
    })
}

/// The sign of an epipolar matrix is open.
fn signed(name: &str, mut model: Vec<f64>) -> Vec<f64> {
    let dot: f64 = model
        .iter()
        .zip(values(&format!("{name}.model")))
        .map(|(a, b)| a * b)
        .sum();
    model.iter_mut().for_each(|v| *v *= dot.signum());
    model
}

/// Every estimator, on its points from the fixture.
fn estimate(name: &str, options: &UsacOptions) -> Flat {
    let (from, to) = (format!("{name}.from"), format!("{name}.to"));
    match name {
        "affine" => flat(
            estimate_affine_2d(&points(&from), &points(&to), options),
            rows,
        ),
        "partial" => flat(
            estimate_affine_partial_2d(&points(&from), &points(&to), options),
            rows,
        ),
        "affine3" => flat(
            estimate_affine_3d(&points(&from), &points(&to), options),
            rows,
        ),
        "similar" => flat(
            estimate_similarity_3d(&points(&from), &points(&to), true, options),
            |m| rows(m.to_homogeneous().fixed_rows::<3>(0).into_owned()),
        ),
        "homography" => flat(
            find_homography_usac(&points(&from), &points(&to), options),
            rows,
        ),
        "fundamental" => flat(
            find_fundamental_mat_usac(&points(&from), &points(&to), options),
            |m| signed(name, rows(m)),
        ),
        "essential" => flat(
            find_essential_mat_usac(&points(&from), &points(&to), &camera(), options),
            |m| signed(name, rows(m / m.norm())),
        ),
        "pose" => flat(
            solve_pnp_usac(&points(&from), &points(&to), &camera(), &lens(), options),
            |p| rows(p.matrix().fixed_rows::<3>(0).into_owned()),
        ),
        _ => unreachable!(),
    }
}

/// Name, inlier threshold, and the largest difference from the reference
/// relative to the size of each element.
const ALL: [(&str, f64, f64); 8] = [
    ("affine", 2.0, 1e-9),
    ("partial", 2.0, 1e-9),
    ("affine3", 0.2, 1e-9),
    ("similar", 0.2, 1e-9),
    ("homography", 2.0, 1e-9),
    ("fundamental", 2.0, 1e-8),
    ("essential", 2.0, 1e-7),
    ("pose", 2.0, 1e-7),
];

fn difference(name: &str, model: &[f64]) -> f64 {
    let expected = values(&format!("{name}.model"));
    assert_eq!(model.len(), expected.len());
    let pairs = model.iter().zip(&expected);
    pairs
        .map(|(a, b)| (a - b).abs() / b.abs().max(1e-3))
        .fold(0.0, f64::max)
}

#[test]
fn every_option_finds_the_model_of_cv2() {
    let mut bad = Vec::new();
    for (name, threshold, tolerance) in ALL {
        let mask: Vec<bool> = values(&format!("{name}.mask"))
            .iter()
            .map(|v| *v > 0.0)
            .collect();
        for scoring in [ScoreMethod::Ransac, ScoreMethod::Msac, ScoreMethod::Magsac] {
            for sampling in [
                UsacSampling::Uniform,
                UsacSampling::Napsac,
                UsacSampling::ProgressiveNapsac,
            ] {
                for local_optim in [
                    LocalOptimMethod::Null,
                    LocalOptimMethod::InnerLo,
                    LocalOptimMethod::InnerAndIterLo,
                ] {
                    let options = UsacOptions {
                        scoring,
                        sampling,
                        local_optim,
                        confidence: 0.9999,
                        ..UsacOptions::new(threshold)
                    };
                    let what = format!("{name} {scoring:?} {sampling:?} {local_optim:?}");
                    let fit = estimate(name, &options).unwrap();
                    let d = difference(name, &fit.model);
                    if fit.mask != mask || fit.inliers != 60 || !(d < tolerance) {
                        bad.push(format!("{what}: {} inliers, off by {d:e}", fit.inliers));
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{} fits:\n{}", bad.len(), bad.join("\n"));
}

/// The median needs no threshold.
#[test]
fn least_median() {
    for (name, _, _) in ALL {
        let options = UsacOptions {
            scoring: ScoreMethod::Lmeds,
            ..UsacOptions::new(1e-9)
        };
        let fit = estimate(name, &options).unwrap();
        assert!(fit.inliers >= 50, "{name}: {}", fit.inliers);
        assert!(!fit.mask[..30].contains(&true), "{name}");
    }
}

#[test]
fn the_seed_decides() {
    for (name, threshold, _) in ALL {
        // One sample, so that its luck shows.
        let run = |seed| {
            let options = UsacOptions {
                seed,
                max_iterations: 1,
                local_optim: LocalOptimMethod::Null,
                ..UsacOptions::new(threshold)
            };
            estimate(name, &options).ok().map(|fit| fit.model)
        };
        assert_eq!(run(5), run(5), "{name}");
        assert!((0..20).any(|seed| run(seed) != run(5)), "{name}");
    }
}

#[test]
fn closed_form_similarity() {
    let good = |name| points::<3>(name)[30..].to_vec();
    let (from, to) = (good("similar.from"), good("similar.to"));
    let fit = fit_similarity_3d(&from, &to, true).unwrap();
    let fit = rows(fit.to_homogeneous().fixed_rows::<3>(0).into_owned());
    assert!(difference("similar", &fit) < 1e-12);

    let rigid = fit_similarity_3d(&from, &to, false).unwrap();
    assert_eq!(rigid.scaling(), 1.0);
    // A mirror image has no exact fit, and must not give a reflection.
    let mirrored: Vec<_> = from.iter().map(|p| Point3::new(-p.x, p.y, p.z)).collect();
    let fit = fit_similarity_3d(&from, &mirrored, true).unwrap();
    let rotation = fit.isometry.rotation.to_rotation_matrix();
    assert!((rotation.matrix().determinant() - 1.0).abs() < 1e-12);

    let line: Vec<_> = (0..9)
        .map(|i| Point3::new(i as f64, 2.0 * i as f64, 1.0))
        .collect();
    assert!(fit_similarity_3d(&line, &line, true).is_err());
    assert!(fit_similarity_3d(&[], &[], true).is_err());
    assert!(fit_similarity_3d(&from, &to[1..], true).is_err());
}

/// A rotation does not fit three wrong pairs, so the first sample can leave no
/// inlier at all. The search must go on.
#[test]
fn a_first_sample_without_inliers_does_not_end_the_search() {
    let truth = Isometry3::new(Vector3::new(2.0, 0.0, 1.0), Vector3::new(0.4, -1.1, 0.3));
    let from: Vec<_> = (0..80)
        .map(|i| {
            let i = f64::from(i);
            Point3::new((1.7 * i).sin(), (2.9 * i).cos(), 4.5 + (0.7 * i).sin())
        })
        .collect();
    let mut to: Vec<_> = from.iter().map(|p| truth * p).collect();
    for p in to.iter_mut().step_by(4) {
        p.coords += Vector3::repeat(1.0);
    }
    for seed in 0..50 {
        let options = UsacOptions {
            seed,
            ..UsacOptions::new(0.01)
        };
        let fit = estimate_similarity_3d(&from, &to, false, &options).unwrap();
        assert_eq!(fit.inliers, 60, "seed {seed}");
        assert!((fit.model.isometry.to_homogeneous() - truth.to_homogeneous()).amax() < 1e-12);
    }
}

#[test]
fn unusable_input() {
    type Two = Vec<Point2<f64>>;
    type Estimator = fn(&[Point2<f64>], &[Point2<f64>], &UsacOptions) -> bool;
    let all: [(usize, Estimator); 6] = [
        (3, |a, b, o| estimate_affine_2d(a, b, o).is_ok()),
        (2, |a, b, o| estimate_affine_partial_2d(a, b, o).is_ok()),
        (4, |a, b, o| find_homography_usac(a, b, o).is_ok()),
        (7, |a, b, o| find_fundamental_mat_usac(a, b, o).is_ok()),
        (5, |a, b, o| {
            find_essential_mat_usac(a, b, &camera(), o).is_ok()
        }),
        (4, |a, b, o| {
            // Depths that vary, so that only `a` can be degenerate.
            let object: Vec<_> = a
                .iter()
                .enumerate()
                .map(|(i, p)| Point3::new(p.x / 200.0, p.y / 200.0, 4.0 + (i % 3) as f64))
                .collect();
            solve_pnp_usac(&object, b, &camera(), &lens(), o).is_ok()
        }),
    ];
    let options = UsacOptions::new(2.0);
    let (a, b): (Two, Two) = (points("essential.from"), points("essential.to"));
    let (a, b) = (&a[30..], &b[30..]);
    for (which, (least, run)) in all.iter().enumerate() {
        assert!(!run(&[], &[], &options), "{which}: empty");
        assert!(!run(&a[..1], &b[..1], &options), "{which}: one");
        assert!(
            !run(&a[..least - 1], &b[..least - 1], &options),
            "{which}: too few"
        );
        assert!(!run(a, &b[1..], &options), "{which}: lengths");
        for value in [f64::NAN, f64::INFINITY] {
            let mut wrong = b.to_vec();
            wrong[7].y = value;
            assert!(!run(a, &wrong, &options), "{which}: {value}");
            let mut wrong = a.to_vec();
            wrong[0].x = value;
            assert!(!run(&wrong, b, &options), "{which}: {value}");
        }
        for threshold in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                !run(a, b, &UsacOptions::new(threshold)),
                "{which}: {threshold}"
            );
        }
        let doubtful = UsacOptions {
            confidence: f64::NAN,
            ..options
        };
        assert!(!run(a, b, &doubtful), "{which}: confidence");
        let none = UsacOptions {
            max_iterations: 0,
            ..options
        };
        assert!(!run(a, b, &none), "{which}: no samples");
        for sampling in [UsacSampling::Uniform, UsacSampling::Napsac] {
            let same = vec![Point2::new(3.0, 4.0); 20];
            let options = UsacOptions {
                sampling,
                max_iterations: 200,
                ..options
            };
            assert!(
                !run(&same, &same, &options),
                "{which}: one place, {sampling:?}"
            );
        }
    }
    // Lines leave everything but the partial affine transform and the pose of a
    // scene with depth open.
    let line: Two = (0..20)
        .map(|i| Point2::new(i as f64 * 13.7 + 2.1, i as f64 * 7.3 + 0.4))
        .collect();
    assert!(!all[0].1(&line, &line, &options));
    assert!(all[1].1(&line, &line, &options));
    assert!(!all[2].1(&line, &line, &options));
    let line3: Vec<_> = line
        .iter()
        .map(|p| Point3::new(p.x, p.y, p.x + p.y))
        .collect();
    assert!(estimate_similarity_3d(&line3, &line3, true, &options).is_err());
    // Points in a plane fix a similarity, but no affine transform.
    let plane: Vec<_> = a
        .iter()
        .map(|p| Point3::new(p.x, p.y, 0.3 * p.x - p.y))
        .collect();
    assert!(estimate_affine_3d(&plane, &plane, &options).is_err());
    assert!(estimate_similarity_3d(&plane, &plane, true, &options).is_ok());

    let blind = CameraIntrinsics::new(0.0, 700.0, 320.0, 240.0, 640, 480);
    assert!(find_essential_mat_usac(a, b, &blind, &options).is_err());
}

/// The smallest input of each estimator.
#[test]
fn minimal_samples() {
    for (name, threshold, count) in [
        ("affine", 2.0, 3),
        ("partial", 2.0, 2),
        ("homography", 2.0, 4),
        ("fundamental", 2.0, 7),
        ("essential", 2.0, 5),
    ] {
        let cut = |part: &str| points::<2>(&format!("{name}.{part}"))[30..30 + count].to_vec();
        let (a, b) = (cut("from"), cut("to"));
        let options = UsacOptions::new(threshold);
        let inliers = match name {
            "affine" => estimate_affine_2d(&a, &b, &options).unwrap().inliers,
            "partial" => {
                estimate_affine_partial_2d(&a, &b, &options)
                    .unwrap()
                    .inliers
            }
            "homography" => find_homography_usac(&a, &b, &options).unwrap().inliers,
            "fundamental" => find_fundamental_mat_usac(&a, &b, &options).unwrap().inliers,
            _ => {
                find_essential_mat_usac(&a, &b, &camera(), &options)
                    .unwrap()
                    .inliers
            }
        };
        assert_eq!(inliers, count, "{name}");
    }
}
