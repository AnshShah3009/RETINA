//! What `bundle_adjust` recovers, what it drops and what it refuses.

use cv_core::{CameraIntrinsics, Pose};
use cv_sfm::bundle_adjustment::{BundleAdjustmentConfig, SfMState, bundle_adjust};
use nalgebra::{Point2, Point3, Rotation3, Vector3};

/// Uniform in -1..1.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        2.0 * ((self.0 >> 11) as f64 / (1u64 << 53) as f64) - 1.0
    }

    fn vector(&mut self) -> Vector3<f64> {
        Vector3::new(self.next(), self.next(), self.next())
    }
}

/// `cameras` on an arc around a cloud, each point seen by up to six
/// neighbours to within half a pixel. Every tenth landmark has one observation
/// tens of pixels off. All but the first camera start 3 cm away.
fn scene(cameras: usize, points: usize) -> SfMState {
    let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
    let mut rng = Rng(88_172_645_463_325_252);
    let truth: Vec<Pose> = (0..cameras)
        .map(|i| {
            let a = i as f64 / cameras as f64 * 1.2;
            let rotation = Rotation3::from_euler_angles(0.02, a, 0.01);
            let centre = Vector3::new(6.0 * a.sin(), 0.2 * (3.0 * a).sin(), 6.0 - 6.0 * a.cos());
            Pose::new(rotation.into_inner(), -(rotation * centre))
        })
        .collect();
    let mut state = SfMState::new(k);
    for (i, pose) in truth.iter().enumerate() {
        let mut pose = *pose;
        if i > 0 {
            pose.translation += rng.vector() * 0.03;
        }
        state.add_camera(pose);
    }
    for j in 0..points {
        let x = rng.vector().component_mul(&Vector3::new(1.5, 1.2, 1.0)) + Vector3::z() * 6.0;
        let first = j % (cameras - 1);
        let mut observations: Vec<(usize, Point2<f64>)> = (first..(first + 6).min(cameras))
            .map(|i| {
                let uv = k.project(&truth[i].transform_point(&Point3::from(x)));
                (i, uv + Vector3::new(rng.next(), rng.next(), 0.0).xy() * 0.5)
            })
            .collect();
        if j % 10 == 0 {
            observations[0].1.x += 40.0;
            observations[0].1.y -= 30.0;
        }
        state.add_landmark(Point3::from(x + rng.vector() * 0.03), observations);
    }
    state
}

/// The map has to fit the good landmarks as well as one made without the others.
#[test]
fn wrong_observations_are_dropped_and_do_not_bend_the_map() {
    let is_wrong = |j: usize| j.is_multiple_of(10);
    let config = BundleAdjustmentConfig {
        max_iterations: 30,
        ..BundleAdjustmentConfig::default()
    };
    let mut state = scene(30, 3000);
    let mut reference = state.clone();
    bundle_adjust(&mut state, &config).unwrap();
    for (j, landmark) in state.landmarks.iter().enumerate() {
        assert!(landmark.is_valid || is_wrong(j), "{j} was dropped");
    }
    let kept = (state.landmarks.iter().step_by(10))
        .filter(|l| l.is_valid)
        .count();
    // A point seen twice can move to where the two rays nearly meet.
    assert!(kept <= 10, "{kept} of 300 kept");

    for map in [&mut state, &mut reference] {
        for (j, landmark) in map.landmarks.iter_mut().enumerate() {
            landmark.is_valid = !is_wrong(j);
        }
    }
    let plain = BundleAdjustmentConfig {
        robust_kernel: false,
        ..config
    };
    bundle_adjust(&mut reference, &plain).unwrap();
    let error = state.total_reprojection_error();
    let best = reference.total_reprojection_error();
    assert!(error < 1.02 * best, "{error} px^2, {best} is possible");
}

#[test]
fn without_the_robust_kernel_no_landmark_is_dropped() {
    let mut state = scene(5, 100);
    let config = BundleAdjustmentConfig {
        robust_kernel: false,
        ..BundleAdjustmentConfig::default()
    };
    let before = state.total_reprojection_error();
    let report = bundle_adjust(&mut state, &config).unwrap();
    assert!(state.landmarks.iter().all(|l| l.is_valid));
    assert!(report.final_cost < report.initial_cost);
    assert!(state.total_reprojection_error() < before);
}

/// Landmarks marked invalid, unknown cameras and non-finite positions take no
/// part, and stay as they are.
#[test]
fn what_cannot_be_adjusted_is_left_alone() {
    let config = BundleAdjustmentConfig {
        robust_kernel: false,
        ..BundleAdjustmentConfig::default()
    };
    let mut clean = scene(5, 100);
    let mut state = clean.clone();
    bundle_adjust(&mut clean, &config).unwrap();

    let anywhere = vec![(1, Point2::new(3.0, 4.0)), (2, Point2::new(600.0, 9.0))];
    let invalid = state.add_landmark(Point3::new(0.1, 0.2, 6.0), anywhere.clone());
    state.landmarks[invalid].is_valid = false;
    let nan = state.add_landmark(Point3::new(f64::NAN, 0.0, 6.0), anywhere);
    state.landmarks[0].add_observation(99, Point2::new(1.0, 1.0));
    bundle_adjust(&mut state, &config).unwrap();

    assert_eq!(
        state.landmarks[invalid].position,
        Point3::new(0.1, 0.2, 6.0)
    );
    assert!(state.landmarks[nan].position.x.is_nan());
    for (a, b) in state.cameras.iter().zip(&clean.cameras) {
        assert!((a.translation - b.translation).norm() < 1e-12);
    }
}

#[test]
fn a_camera_that_is_not_finite_is_an_error() {
    let mut state = scene(4, 40);
    state.cameras[2].translation.x = f64::NAN;
    let points: Vec<_> = state.landmarks.iter().map(|l| l.position).collect();
    assert!(bundle_adjust(&mut state, &BundleAdjustmentConfig::default()).is_err());
    let after: Vec<_> = state.landmarks.iter().map(|l| l.position).collect();
    assert_eq!(points, after);
    assert!(state.landmarks.iter().all(|l| l.is_valid));
}
