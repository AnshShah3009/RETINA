//! A pose that is stored as a rounded matrix and read back again and again, as
//! the keyframes of a map are, stays a rigid motion.
//!
//! The quaternion taken from the matrix used to be kept as it came out. Its
//! length differed from one by the rounding of the matrix, the next matrix
//! carried that as a scale, and the error grew with every turn. Keyframes ended
//! up metres away after some twenty adjustments.

use cv_core::Pose;
use nalgebra::{UnitQuaternion, Vector3};

#[test]
fn a_rounded_pose_can_be_read_back_any_number_of_times() {
    for i in 0..200 {
        let i = f64::from(i);
        let axis = Vector3::new((i * 0.7).sin(), (i * 1.3).cos(), (i * 2.1).sin());
        let start = UnitQuaternion::from_scaled_axis(axis.normalize() * (i * 0.0157));
        let mut pose = Pose::from_quat_translation(start, Vector3::new(1.0, -2.0, 0.5));
        for _ in 0..100 {
            let stored = pose.rotation_matrix().cast::<f32>();
            pose = Pose::new(stored.cast::<f64>(), pose.translation);
        }
        let r = pose.rotation_matrix();
        let error = (r * r.transpose() - nalgebra::Matrix3::identity()).norm();
        assert!(error < 1e-12, "turn {i}: off a rotation by {error:.1e}");
        assert!(
            pose.rotation.angle_to(&start) < 1e-4,
            "turn {i}: moved by {:.1e}",
            pose.rotation.angle_to(&start)
        );
    }
}
