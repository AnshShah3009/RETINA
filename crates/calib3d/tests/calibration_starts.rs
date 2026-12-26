//! Calibrations that depend on where the refinement starts.

use cv_calib3d::{
    CameraCalibrationOptions, ExtendedCalibrationOptions, calibrate_camera_extended,
    calibrate_camera_planar, calibrate_camera_planar_with_options,
    generate_chessboard_object_points, project_points_with_distortion,
    stereo_calibrate_planar_with_options,
};
use cv_core::{CameraIntrinsics, Distortion, Pose};
use nalgebra::{Point2, Point3, Rotation3, Vector3};

type Views<T> = Vec<Vec<T>>;

/// Four views without noise through a barrel lens, for which Zhang's closed form puts the
/// principal point far outside the image. `cv2.calibrateCamera` (5.1) finds fx = 1200.003 with
/// an rms of 1.2e-5 px.
fn barrel_views() -> (
    CameraIntrinsics,
    Distortion,
    Views<Point3<f64>>,
    Views<Point2<f64>>,
) {
    let k = CameraIntrinsics::new(1200.0, 1200.0, 320.0, 240.0, 640, 480);
    let lens = Distortion::new(-0.4, 0.15, 0.0, 0.0, 0.0);
    let board = generate_chessboard_object_points((9, 6), 0.03);
    let images: Vec<_> = [
        ([0.0, -0.09, -0.05], [-0.239, -0.304, 1.545]),
        ([0.0, -0.12, 0.36], [0.156, -0.081, 1.977]),
        ([-0.28, -0.3, 0.46], [0.259, 0.124, 1.989]),
        ([0.06, -0.29, -0.24], [-0.063, -0.06, 0.639]),
    ]
    .map(|(r, t)| {
        let rotation = Rotation3::from_scaled_axis(Vector3::from(r)).into_inner();
        let pose = Pose::new(rotation, Vector3::from(t));
        project_points_with_distortion(&board, &k, &pose, &lens).unwrap()
    })
    .into();
    (k, lens, vec![board; images.len()], images)
}

fn assert_found(k: &CameraIntrinsics, truth: &CameraIntrinsics, rms: f64) {
    assert!(rms < 1e-3, "rms {rms}, camera {k:?}");
    for (got, want) in [
        (k.fx, truth.fx),
        (k.fy, truth.fy),
        (k.cx, truth.cx),
        (k.cy, truth.cy),
    ] {
        assert!((got - want).abs() < 1.0, "camera {k:?}");
    }
}

#[test]
fn few_views_through_a_strong_lens_give_the_camera() {
    let (k, _, boards, images) = barrel_views();
    let found = calibrate_camera_planar(&boards, &images, (640, 480)).unwrap();
    assert_found(&found.intrinsics, &k, found.rms_reprojection_error);

    let options = ExtendedCalibrationOptions::default();
    let found = calibrate_camera_extended(&boards, &images, (640, 480), options).unwrap();
    assert_found(&found.intrinsics, &k, found.rms_reprojection_error);
}

/// The refinement goes on from the given camera, and what is fixed keeps its values.
#[test]
fn a_known_camera_is_the_start() {
    let (k, lens, boards, images) = barrel_views();
    let size = (640, 480);
    let calibrate =
        |options| calibrate_camera_planar_with_options(&boards, &images, size, options).unwrap();
    let near = CameraIntrinsics::new(1150.0, 1230.0, 310.0, 250.0, 640, 480);
    let found = calibrate(CameraCalibrationOptions {
        initial: Some((near, Distortion::none())),
        ..Default::default()
    });
    assert_found(&found.intrinsics, &k, found.rms_reprojection_error);

    let known = CameraCalibrationOptions {
        initial: Some((k, lens)),
        fix_focal_length: true,
        fix_k1: true,
        fix_k3: true,
        ..Default::default()
    };
    let found = calibrate(known);
    assert_eq!((found.intrinsics.fx, found.intrinsics.fy), (1200.0, 1200.0));
    assert_eq!((found.distortion.k1, found.distortion.k3), (-0.4, 0.0));
    assert_found(&found.intrinsics, &k, found.rms_reprojection_error);

    // A wrong value stays as well, at the cost of a larger error.
    let wrong = CameraIntrinsics { fx: 1100.0, ..k };
    let found = calibrate(CameraCalibrationOptions {
        initial: Some((wrong, lens)),
        ..known
    });
    assert_eq!((found.intrinsics.fx, found.intrinsics.fy), (1100.0, 1200.0));
    assert!(found.rms_reprojection_error > 0.05);

    let options = ExtendedCalibrationOptions {
        base: known,
        rational: true,
        ..Default::default()
    };
    let found = calibrate_camera_extended(&boards, &images, size, options).unwrap();
    assert_eq!((found.intrinsics.fx, found.intrinsics.fy), (1200.0, 1200.0));
    assert!(found.rms_reprojection_error < 1e-3);
}

#[test]
fn a_start_that_is_no_camera_is_an_error() {
    let (k, lens, boards, images) = barrel_views();
    for (camera, lens) in [
        (CameraIntrinsics { fx: 0.0, ..k }, lens),
        (CameraIntrinsics { cy: f64::NAN, ..k }, lens),
        (k, Distortion::new(f64::NAN, 0.0, 0.0, 0.0, 0.0)),
    ] {
        let options = CameraCalibrationOptions {
            initial: Some((camera, lens)),
            ..Default::default()
        };
        let found = calibrate_camera_planar_with_options(&boards, &images, (640, 480), options);
        assert!(found.is_err(), "{found:?}");
    }
}

/// Random views without noise, so that only the true camera has an error of zero. Zhang's
/// closed form alone leads to a wrong minimum in 9 of the rigs with 3 views and in one with 4.
#[test]
fn few_random_views_rarely_lead_to_a_wrong_minimum() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut random = move |low: f64, high: f64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        low + (high - low) * (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let board = generate_chessboard_object_points((9, 6), 0.03);
    let center = Vector3::new(0.12, 0.075, 0.0);
    for (views, most) in [(3, 1), (4, 0)] {
        let mut bad = Vec::new();
        for rig in 0..150 {
            let f = [500.0, 800.0, 1200.0][rig % 3];
            let k = CameraIntrinsics::new(f, f, 320.0, 240.0, 640, 480);
            let (k1, k2) = [(-0.4, 0.15), (-0.3, 0.1)][rig % 2];
            let lens = Distortion::new(k1, k2, 0.0, 0.0, 0.0);
            let mut images = Vec::new();
            while images.len() < views {
                let r = Vector3::from_fn(|_, _| random(-0.6, 0.6));
                let rotation = Rotation3::from_scaled_axis(r);
                let depth = random(0.3, 1.0) * f / 600.0;
                let at = Vector3::new(
                    random(-0.4, 0.4) * 640.0 / f * depth,
                    random(-0.4, 0.4) * 480.0 / f * depth,
                    depth,
                );
                let pose = Pose::new(rotation.into_inner(), at - rotation * center);
                // The lens model folds back beyond this radius.
                let radius = 0.8 * (-1.0 / (3.0 * k1)).sqrt();
                let fits = board.iter().all(|p| {
                    let p = rotation * p.coords + pose.translation;
                    (p.x / p.z).hypot(p.y / p.z) < radius
                });
                let seen = project_points_with_distortion(&board, &k, &pose, &lens).unwrap();
                let inside =
                    |p: &Point2<f64>| (0.0..=639.0).contains(&p.x) && (0.0..=479.0).contains(&p.y);
                if fits && seen.iter().all(inside) {
                    images.push(seen);
                }
            }
            let boards = vec![board.clone(); views];
            let found = calibrate_camera_planar(&boards, &images, (640, 480)).unwrap();
            if found.rms_reprojection_error > 0.01 {
                bad.push((rig, found.rms_reprojection_error, found.intrinsics.fx));
            }
        }
        assert!(bad.len() <= most, "{views} views: {bad:?}");
    }
}

/// Four corners a view are enough for a given camera, and both cameras of a rig start from it.
#[test]
fn a_known_camera_needs_four_corners_and_serves_a_stereo_rig() {
    let (k, lens, boards, images) = barrel_views();
    let four = |i: &usize| [0, 8, 45, 53].contains(i);
    let few_boards: Vec<Vec<_>> = boards
        .iter()
        .map(|v| (0..54).filter(four).map(|i| v[i]).collect())
        .collect();
    let few_images: Vec<Vec<_>> = images
        .iter()
        .map(|v| (0..54).filter(four).map(|i| v[i]).collect())
        .collect();
    let options = CameraCalibrationOptions {
        initial: Some((k, lens)),
        fix_focal_length: true,
        fix_k1: true,
        fix_k2: true,
        fix_k3: true,
        ..Default::default()
    };
    let size = (640, 480);
    let found =
        calibrate_camera_planar_with_options(&few_boards, &few_images, size, options).unwrap();
    assert_found(&found.intrinsics, &k, found.rms_reprojection_error);

    let baseline = Vector3::new(-0.03, 0.0, 0.0);
    let right: Vec<_> = found
        .extrinsics
        .iter()
        .map(|pose| {
            let pose = Pose::new(pose.rotation_matrix(), pose.translation + baseline);
            project_points_with_distortion(&boards[0], &k, &pose, &lens).unwrap()
        })
        .collect();
    let rig =
        stereo_calibrate_planar_with_options(&boards, &images, &right, size, options).unwrap();
    for camera in [&rig.left, &rig.right] {
        assert_found(&camera.intrinsics, &k, camera.rms_reprojection_error);
        assert_eq!(
            (camera.intrinsics.fx, camera.intrinsics.fy),
            (1200.0, 1200.0)
        );
    }
    assert!((rig.relative_extrinsics.translation - baseline).norm() < 1e-6);
}
