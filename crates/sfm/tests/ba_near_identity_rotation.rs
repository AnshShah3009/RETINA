//! Bundle adjustment with cameras whose rotation is the identity up to
//! roundoff, or a half turn.
//!
//! The solver's rotation parameters were read through a rotation matrix and
//! `Rotation3::scaled_axis()`. Its angle is `acos((trace - 1) / 2)`, which is
//! NaN when roundoff puts the trace above 3, and its axis comes from
//! `R - R^T`, which vanishes for a half turn. The pose is stored as a unit
//! quaternion, whose own axis-angle has neither problem.

use cv_core::{CameraIntrinsics, Pose};
use cv_sfm::bundle_adjustment::{BundleAdjustmentConfig, SfMState, bundle_adjust};
use nalgebra::{Point2, Point3, UnitQuaternion, Vector3};

fn intrinsics() -> CameraIntrinsics {
    CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480)
}

/// Three cameras that share one orientation up to `tiny`, expressed relative
/// to the first: `q * tiny * q^-1`, the identity up to about a nanoradian.
fn translating_camera(world: UnitQuaternion<f64>, tiny: UnitQuaternion<f64>) -> SfMState {
    let k = intrinsics();
    let mut state = SfMState::new(k);
    let truth: Vec<Pose> = (0..3)
        .map(|i| {
            let mut p = Pose::identity();
            p.rotation = world * tiny * world.inverse();
            p.translation = Vector3::new(-0.4 * i as f64, 0.05 * i as f64, 0.0);
            p
        })
        .collect();
    for (i, pose) in truth.iter().enumerate() {
        let mut p = *pose;
        if i > 0 {
            p.translation += Vector3::new(0.02, -0.01, 0.02);
        }
        state.add_camera(p);
    }
    for j in 0..40 {
        let t = j as f64;
        let x = Point3::new(
            (t * 0.37).sin() * 1.5,
            (t * 0.53).cos(),
            5.0 + (t * 0.29).sin(),
        );
        let obs: Vec<(usize, Point2<f64>)> = truth
            .iter()
            .enumerate()
            .map(|(i, p)| {
                (
                    i,
                    k.project(&Point3::from(p.rotation * x.coords + p.translation)),
                )
            })
            .collect();
        state.add_landmark(x + Vector3::new(0.02, 0.01, -0.03), obs);
    }
    state
}

#[test]
fn a_purely_translating_camera_is_adjusted() {
    let mut s = 3u64;
    let mut rnd = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as f64 / (1u64 << 30) as f64 - 1.0
    };
    let mut bad = 0;
    for _ in 0..100 {
        let world = UnitQuaternion::new(Vector3::new(rnd(), rnd(), rnd()) * 2.0);
        let tiny = UnitQuaternion::new(Vector3::new(rnd(), rnd(), rnd()) * 1e-9);
        let mut state = translating_camera(world, tiny);
        let before = state.total_reprojection_error();
        bundle_adjust(&mut state, &BundleAdjustmentConfig::default());
        let after = state.total_reprojection_error();
        // NaN fails the comparison.
        if !(after < 0.01 * before) {
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "{bad}/100 scenes were not improved");
}

#[test]
fn parameters_round_trip_a_half_turn() {
    for axis in [
        Vector3::x(),
        Vector3::y(),
        Vector3::z(),
        Vector3::new(1.0, 2.0, -2.0) / 3.0,
    ] {
        let mut pose = Pose::identity();
        pose.rotation = UnitQuaternion::new(axis * std::f64::consts::PI);
        let mut state = SfMState::new(intrinsics());
        state.add_camera(pose);
        let params = state.to_parameters();
        state.from_parameters(&params);
        let err = state.cameras[0].rotation.angle_to(&pose.rotation);
        assert!(
            err < 1e-7,
            "half turn about {axis:?} came back {err} rad off"
        );
    }
}
