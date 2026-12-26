#![forbid(unsafe_code)]
//! How many samples `solve_pnp_ransac` draws.

use cv_calib3d::solve_pnp_ransac;
use cv_core::{CameraIntrinsics, Pose};
use nalgebra::{Point2, Point3, UnitQuaternion, Vector3};

/// Equally spread numbers in -1..1, always the same.
fn spread(i: usize, step: f64) -> f64 {
    2.0 * (i as f64 * step).fract() - 1.0
}

/// 200 points with pixel errors of up to 1.5 px on each axis, of which `wrong` in ten
/// are seen at another place.
fn scene(wrong: usize) -> (Vec<Point3<f64>>, Vec<Point2<f64>>, CameraIntrinsics, Pose) {
    let k = CameraIntrinsics::new(517.3, 516.5, 318.6, 255.3, 640, 480);
    let truth = Pose::from_quat_translation(
        UnitQuaternion::from_scaled_axis(Vector3::new(0.4, -0.9, 0.3)),
        Vector3::new(0.3, -0.5, 0.8),
    );
    let (points, pixels) = (0..200)
        .map(|i| {
            let at =
                |sx, sy| Point2::new(320.0 + 300.0 * spread(i, sx), 240.0 + 220.0 * spread(i, sy));
            let pixel = at(0.618_034, 0.414_214);
            let depth = 3.0 + 2.0 * spread(i, 0.732_051);
            let point = truth.inverse().transform_point(&k.unproject(pixel, depth));
            let noise = Vector3::new(spread(i, 0.236_068), spread(i, 0.645_751), 0.0) * 1.5;
            let seen = if i % 10 < wrong {
                at(0.316_625, 0.872_983)
            } else {
                pixel + noise.xy()
            };
            (point, seen)
        })
        .unzip();
    (points, pixels, k, truth)
}

/// With a fixed number of samples each call took time in proportion to `max_iters`, and
/// here the 2000 of the mapper were 3 to 15 times as many as needed. The search ends once a
/// better pose is unlikely, so a larger limit changes nothing.
#[test]
fn the_search_ends_once_a_better_pose_is_unlikely() {
    for wrong in [0, 3, 5] {
        let (points, pixels, k, truth) = scene(wrong);
        let solve = |limit| solve_pnp_ransac(&points, &pixels, &k, None, 4.0, limit).unwrap();
        let (pose, inliers) = solve(1000);
        let (same, _) = solve(100_000);
        assert_eq!(pose.translation, same.translation, "{wrong} of 10 wrong");
        assert_eq!(pose.rotation, same.rotation, "{wrong} of 10 wrong");

        let right = (0..200).filter(|i| i % 10 >= wrong).count();
        let found = (0..200).filter(|&i| i % 10 >= wrong && inliers[i]).count();
        assert!(found as f64 >= 0.97 * right as f64, "{found} of {right}");
        let centre = |p: &Pose| p.inverse().translation;
        let shift = (centre(&pose) - centre(&truth)).norm();
        assert!(shift < 0.01, "{wrong} of 10 wrong: {shift:.4}");
        assert!(pose.rotation.angle_to(&truth.rotation).to_degrees() < 0.2);
    }
}

/// Few inliers need many samples: one in five points is right, so only one sample in 125
/// has no outlier, and the search must not give up early.
#[test]
fn few_inliers_are_still_found() {
    let (points, pixels, k, truth) = scene(8);
    let (pose, inliers) = solve_pnp_ransac(&points, &pixels, &k, None, 4.0, 5000).unwrap();
    assert!((0..200).filter(|&i| i % 10 >= 8 && inliers[i]).count() >= 37);
    let shift = pose.inverse().translation - truth.inverse().translation;
    assert!(shift.norm() < 0.05, "{:.4}", shift.norm());
}
