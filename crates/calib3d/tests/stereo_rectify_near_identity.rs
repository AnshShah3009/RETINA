//! `stereo_rectify_matrices` for a rig whose cameras are parallel up to
//! roundoff.
//!
//! The relative rotation of two cameras with the same orientation is
//! `R * R^T`, which is the identity only to roundoff. Its axis-angle was read
//! with `Rotation3::scaled_axis()`, whose `acos` gets an argument just above 1
//! for such a matrix, so all five matrices came back NaN with an `Ok`.
//! `cv2.stereoRectify` returns the parallel-rig answer.

use cv_calib3d::stereo_rectify_matrices;
use cv_core::{CameraIntrinsics, Pose};
use nalgebra::{Matrix3, Rotation3, Vector3};

#[test]
fn parallel_cameras_in_any_world_frame_rectify_to_the_identity() {
    let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
    let mut s = 7u64;
    let mut rnd = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as f64 / (1u64 << 30) as f64 - 1.0
    };
    let mut bad = 0;
    for _ in 0..500 {
        let world = Rotation3::new(Vector3::new(rnd(), rnd(), rnd()) * 2.0);
        // The same orientation reached with a 1e-9 rad disturbance, as an
        // optimiser leaves it.
        let tiny = Rotation3::new(Vector3::new(rnd(), rnd(), rnd()) * 1e-9);
        let t = Vector3::new(rnd(), rnd(), rnd());
        let left = Pose::new(world.into_inner(), t);
        let right = Pose::new(
            (tiny * world).into_inner(),
            tiny * t + Vector3::new(-0.1, 0.0, 0.0),
        );
        let m = stereo_rectify_matrices(&k, &k, &left, &right).unwrap();
        let err = (m.r1 - Matrix3::identity())
            .norm()
            .max((m.r2 - Matrix3::identity()).norm())
            .max((m.p2[(0, 3)] / m.p2[(0, 0)] + 0.1).abs());
        // NaN fails the comparison.
        if !(err < 1e-6) {
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "{bad}/500 parallel rigs were not rectified");
}
