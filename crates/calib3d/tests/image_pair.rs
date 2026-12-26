//! `classify_image_pair` on synthetic pairs whose kind is known.

use cv_calib3d::image_pair::ImagePairConfig;
use cv_calib3d::{ImagePair, ImagePairClass, classify_image_pair};
use cv_core::CameraIntrinsics;
use nalgebra::{Matrix3, Point2, Rotation3, Vector3};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::f64::consts::TAU;

struct Pair {
    first: Vec<Point2<f64>>,
    second: Vec<Point2<f64>>,
    /// Angle between the rays to each point.
    angles: Vec<f64>,
}

fn camera(focal: f64) -> CameraIntrinsics {
    CameraIntrinsics::new(focal, focal, 320.0, 240.0, 640, 480)
}

fn turn() -> Matrix3<f64> {
    Rotation3::from_euler_angles(0.03, -0.12, 0.02).into_inner()
}

/// 300 matches with 0.5 pixels of noise, a fifth of them wrong.
fn pair(depth: fn(f64, f64, f64) -> f64, shift: Vector3<f64>, seed: u64) -> Pair {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut out = Pair {
        first: vec![],
        second: vec![],
        angles: vec![],
    };
    while out.first.len() < 300 {
        let (x, y) = (rng.random_range(-0.6..0.6), rng.random_range(-0.45..0.45));
        let p = Vector3::new(x, y, 1.0) * depth(x, y, rng.random_range(-1.0..1.0));
        let q = turn() * p + shift;
        let mut project = |v: &Vector3<f64>| {
            let size = 0.5 * (-2.0 * rng.random_range(1e-300f64..1.0).ln()).sqrt();
            let (sin, cos) = rng.random_range(0.0..TAU).sin_cos();
            Point2::new(
                500.0 * v.x / v.z + 320.0 + size * sin,
                500.0 * v.y / v.z + 240.0 + size * cos,
            )
        };
        let (a, mut b) = (project(&p), project(&q));
        if !(0.0..640.0).contains(&b.x) || !(0.0..480.0).contains(&b.y) {
            continue;
        }
        if out.first.len() % 5 == 0 {
            b = Point2::new(rng.random_range(0.0..640.0), rng.random_range(0.0..480.0));
        }
        out.first.push(a);
        out.second.push(b);
        out.angles.push((turn() * p).angle(&q));
    }
    out
}

fn cloud(_: f64, _: f64, random: f64) -> f64 {
    5.0 + 2.0 * random
}

fn wall(x: f64, y: f64, _: f64) -> f64 {
    4.0 / (1.0 - 0.45 * x + 0.2 * y)
}

fn classify(pair: &Pair, focal: Option<f64>) -> ImagePair {
    let k = focal.map(camera);
    let cameras = k.as_ref().map(|k| (k, k));
    let config = ImagePairConfig::default();
    classify_image_pair(&pair.first, &pair.second, cameras, &config).unwrap()
}

const SHIFT: [f64; 3] = [0.7, -0.1, 0.15];

/// Largest `x2' F x1` of the true points, in pixels from the line.
fn epipolar_error(f: &Matrix3<f64>, shift: Vector3<f64>) -> f64 {
    let mut worst = 0.0f64;
    for i in 0..100 {
        let a = f64::from(i);
        let p = Vector3::new(0.5 * a.sin(), 0.4 * (1.7 * a).cos(), 1.0) * (5.0 + (2.3 * a).sin());
        let q = turn() * p + shift;
        let k = camera(500.0).matrix();
        let line = f * (k * p / p.z);
        worst = worst.max((k * q / q.z).dot(&line).abs() / line.xy().norm());
    }
    worst
}

#[test]
fn a_moving_camera_is_calibrated() {
    for seed in 0..10 {
        let pair = pair(cloud, SHIFT.into(), seed);
        let found = classify(&pair, Some(500.0));
        assert_eq!(found.class, ImagePairClass::Calibrated, "{seed}");
        // 240 good matches; one in 300 is outside three deviations.
        let good = |i: usize| i % 5 != 0;
        let kept = (0..300).filter(|&i| good(i) && found.inliers[i]).count();
        assert!(kept >= 230, "{seed}: {kept}");
        let mut angles: Vec<f64> = (0..300)
            .filter(|&i| good(i))
            .map(|i| pair.angles[i])
            .collect();
        angles.sort_by(f64::total_cmp);
        let angle = found.triangulation_angle.unwrap();
        assert!((angle - angles[120]).abs() < 0.01, "{seed}: {angle}");
        assert!(epipolar_error(&found.fundamental.unwrap(), SHIFT.into()) < 1.0);
        let t = found.geometry.unwrap().pose.unwrap().translation;
        assert!(t.angle(&Vector3::from(SHIFT)) < 0.03, "{seed}: {t}");
    }
}

#[test]
fn a_wrong_or_missing_camera_is_found_out() {
    let pair = pair(cloud, SHIFT.into(), 1);
    for focal in [Some(250.0), Some(1100.0), None] {
        let found = classify(&pair, focal);
        assert_eq!(found.class, ImagePairClass::Uncalibrated, "{focal:?}");
        assert!(found.geometry.is_none() && found.triangulation_angle.is_none());
        assert!((found.essential_inliers as f64) < 0.95 * found.fundamental_inliers as f64);
        if focal == Some(1100.0) {
            assert!(found.essential_inliers > 0);
        }
        let error = epipolar_error(&found.fundamental.unwrap(), SHIFT.into());
        assert!(error < 2.0, "{focal:?}: {error}");
        assert_eq!(
            found.inliers.iter().filter(|i| **i).count(),
            found.fundamental_inliers
        );
    }
}

#[test]
fn planes_and_rotations_have_no_epipolar_geometry_of_their_own() {
    for seed in 0..10 {
        let planar = pair(wall, SHIFT.into(), seed);
        let turned = pair(cloud, Vector3::zeros(), seed);
        let found = classify(&planar, Some(500.0));
        assert_eq!(found.class, ImagePairClass::Planar, "{seed}");
        let found = classify(&turned, Some(500.0));
        assert_eq!(found.class, ImagePairClass::PureRotation, "{seed}");
        assert_eq!(found.triangulation_angle, Some(0.0));
        assert!(found.fundamental.is_none());
        for pair in [&planar, &turned] {
            let found = classify(pair, None);
            assert_eq!(found.class, ImagePairClass::PlanarOrRotation, "{seed}");
            assert!(found.fundamental.is_none());
        }
        // K R K^-1 for a rotation.
        let k = camera(500.0).matrix();
        let expected = k * turn() * k.try_inverse().unwrap();
        let h = found.homography.unwrap();
        let h = h * (expected[(2, 2)] / h[(2, 2)]);
        for corner in [[0.0, 0.0], [639.0, 0.0], [320.0, 240.0], [639.0, 479.0]] {
            let x = Vector3::new(corner[0], corner[1], 1.0);
            let (a, b) = (h * x, expected * x);
            let error = (a.xy() / a.z - b.xy() / b.z).norm();
            assert!(error < 1.5, "{seed} {corner:?}: {error}");
        }
    }
}

#[test]
fn wrong_matches_are_degenerate() {
    let mut rng = StdRng::seed_from_u64(5);
    let mut points = || -> Vec<Point2<f64>> {
        (0..60)
            .map(|_| Point2::new(rng.random_range(0.0..640.0), rng.random_range(0.0..480.0)))
            .collect()
    };
    let random = Pair {
        first: points(),
        second: points(),
        angles: vec![],
    };
    let nothing = Pair {
        first: vec![],
        second: vec![],
        angles: vec![],
    };
    for pair in [&random, &nothing] {
        for focal in [Some(500.0), None] {
            let found = classify(pair, focal);
            assert_eq!(found.class, ImagePairClass::Degenerate);
            assert_eq!(found.inliers, vec![false; pair.first.len()]);
            assert!(found.fundamental.is_none() && found.geometry.is_none());
        }
    }
}

#[test]
fn bad_input_is_an_error() {
    let good = pair(cloud, SHIFT.into(), 1);
    let config = ImagePairConfig::default();
    let (first, second) = (&good.first, &good.second);
    assert!(classify_image_pair(&first[1..], second, None, &config).is_err());
    let mut bad = first.clone();
    bad[7].y = f64::NAN;
    assert!(classify_image_pair(&bad, second, None, &config).is_err());
    let (k, none) = (camera(500.0), camera(0.0));
    for threshold in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        for cameras in [None, Some((&k, &k))] {
            let mut bad = config;
            bad.two_view.epipolar_threshold_px = threshold;
            assert!(classify_image_pair(first, second, cameras, &bad).is_err());
            let mut bad = config;
            bad.two_view.homography_threshold_px = threshold;
            assert!(classify_image_pair(first, second, cameras, &bad).is_err());
        }
    }
    let mut bad = config;
    bad.two_view.confidence = 1.5;
    assert!(classify_image_pair(first, second, None, &bad).is_err());
    assert!(classify_image_pair(first, second, Some((&k, &none)), &config).is_err());
}
