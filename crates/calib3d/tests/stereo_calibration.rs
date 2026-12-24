//! Stereo calibration fits both cameras, all boards and the one pose between
//! the cameras to all points at once.
//!
//! It used to calibrate each camera on its own and average the poses between
//! them. On the 13 image pairs of OpenCV's samples that left a reprojection
//! error of 0.245 pixels; `cv2.stereoCalibrate` and the joint fit reach 0.215.

use cv_calib3d::{
    StereoCalibrationResult, generate_chessboard_object_points, stereo_calibrate_lens,
    stereo_calibrate_planar,
};
use cv_core::{CameraIntrinsics, Distortion, LensModel, Pose};
use nalgebra::{Point2, Point3, Rotation3, Vector3};

struct Rig {
    cameras: [(CameraIntrinsics, Distortion); 2],
    right_from_left: Pose,
    boards: Vec<Vec<Point3<f64>>>,
    images: [Vec<Vec<Point2<f64>>>; 2],
}

fn pose(angles: [f64; 3], shift: [f64; 3]) -> Pose {
    let turn = Rotation3::from_euler_angles(angles[0], angles[1], angles[2]);
    Pose::new(turn.into_inner(), Vector3::from(shift))
}

fn pixel((k, lens): &(CameraIntrinsics, Distortion), pose: &Pose, p: &Point3<f64>) -> Point2<f64> {
    let pc = pose.rotation * p.coords + pose.translation;
    let (x, y) = LensModel::distort(lens, pc.x / pc.z, pc.y / pc.z);
    Point2::new(k.fx * x + k.cx, k.fy * y + k.cy)
}

/// Six boards; every coordinate is off by up to `noise` pixels.
fn rig(noise: f64) -> Rig {
    let cameras = [
        (
            CameraIntrinsics::new(533.0, 531.0, 342.0, 235.0, 640, 480),
            Distortion::new(-0.28, 0.05, 0.001, -0.0003, 0.0),
        ),
        // Another image size, and turned the other way round.
        (
            CameraIntrinsics::new(810.0, 808.0, 505.0, 390.0, 1024, 768),
            Distortion::new(-0.15, 0.02, 0.0, 0.0005, 0.0),
        ),
    ];
    let right_from_left = pose([0.02, 0.05, 1.5], [-0.15, 0.02, 0.01]);
    let board = generate_chessboard_object_points((9, 6), 0.03);
    let turns = [
        [0.4, 0.1, 0.0],
        [-0.4, 0.2, 0.1],
        [0.1, -0.5, 0.2],
        [0.2, 0.5, -0.1],
        [-0.3, -0.3, 0.3],
        [0.05, 0.3, 1.0],
    ];
    let mut seed = 7u64;
    let mut off = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        noise * ((seed >> 33) as f64 / f64::from(1u32 << 30) - 1.0)
    };
    let mut images = [Vec::new(), Vec::new()];
    for (i, turn) in turns.into_iter().enumerate() {
        let left = pose(turn, [-0.05, -0.1, 0.5 + 0.03 * i as f64]);
        let right = right_from_left.compose(&left);
        for ((camera, pose), images) in cameras.iter().zip([left, right]).zip(&mut images) {
            let seen = board.iter().map(|p| pixel(camera, &pose, p));
            images.push(
                seen.map(|q| Point2::new(q.x + off(), q.y + off()))
                    .collect(),
            );
        }
    }
    Rig {
        cameras,
        right_from_left,
        boards: vec![board; turns.len()],
        images,
    }
}

/// Mean squared error of the right camera when `right_from_left` changes.
fn cost(rig: &Rig, found: &StereoCalibrationResult, right_from_left: &Pose) -> f64 {
    let camera = (found.right.intrinsics, found.right.distortion);
    let mut sum = 0.0;
    for ((board, image), left) in rig
        .boards
        .iter()
        .zip(&rig.images[1])
        .zip(&found.left.extrinsics)
    {
        let right = right_from_left.compose(left);
        for (p, q) in board.iter().zip(image) {
            sum += (pixel(&camera, &right, p) - q).norm_squared();
        }
    }
    sum / (54 * rig.boards.len()) as f64
}

#[test]
fn no_other_pose_between_the_cameras_fits_better() {
    let rig = rig(0.5);
    let [left, right] = &rig.images;
    let found = stereo_calibrate_planar(&rig.boards, left, right, (640, 480)).unwrap();
    let best = cost(&rig, &found, &found.relative_extrinsics);
    assert!((best.sqrt() - found.right.rms_reprojection_error).abs() < 1e-9);
    for axis in 0..6 {
        for step in [-1e-5, 1e-5] {
            let mut change = [0.0; 6];
            change[axis] = step;
            let [a, b, c, x, y, z] = change;
            let other = pose([a, b, c], [x, y, z]).compose(&found.relative_extrinsics);
            let other = cost(&rig, &found, &other);
            assert!(other > best, "axis {axis}: {other} instead of {best}");
        }
    }
}

#[test]
fn calibrated_cameras_need_one_view() {
    let rig = rig(0.0);
    let [left, right] = &rig.images;
    let [l, r] = &rig.cameras;
    for views in [1, 6] {
        let found = stereo_calibrate_lens(
            &rig.boards[..views],
            &left[..views],
            &right[..views],
            (&l.0, &l.1),
            (&r.0, &r.1),
            false,
        )
        .unwrap();
        let error = (found.relative_extrinsics.matrix() - rig.right_from_left.matrix()).abs();
        assert!(error.max() < 1e-7, "{views} views: {error}");
        assert!(found.rms_reprojection_error < 1e-6);
        assert_eq!(found.left.intrinsics.matrix(), l.0.matrix());
    }
}

/// The start is as far off as a calibration from a few poor images.
#[test]
fn refining_the_cameras_finds_them() {
    let rig = rig(0.0);
    let [left, right] = &rig.images;
    let start = rig.cameras.map(|(mut k, mut lens)| {
        (k.fx, k.fy, k.cx) = (k.fx * 1.03, k.fy * 0.98, k.cx + 6.0);
        lens.k1 *= 0.8;
        (k, lens)
    });
    let [l, r] = &start;
    let (l, r) = ((&l.0, &l.1), (&r.0, &r.1));
    let found = stereo_calibrate_lens(&rig.boards, left, right, l, r, true).unwrap();
    assert!(found.rms_reprojection_error < 1e-6);
    for (found, (k, lens)) in [&found.left, &found.right].into_iter().zip(&rig.cameras) {
        assert!((found.intrinsics.matrix() - k.matrix()).abs().max() < 1e-4);
        assert!((found.distortion.k1 - lens.k1).abs() < 1e-6);
        assert_eq!(found.distortion.k3, 0.0);
    }
    let few = stereo_calibrate_lens(&rig.boards[..2], &left[..2], &right[..2], l, r, true);
    assert!(few.is_err());
}

#[test]
fn unusable_points_are_an_error() {
    let rig = rig(0.0);
    let [left, right] = &rig.images;
    let [l, r] = &rig.cameras;
    let calibrate = |boards: &[Vec<Point3<f64>>], right: &[Vec<Point2<f64>>]| {
        stereo_calibrate_lens(boards, left, right, (&l.0, &l.1), (&r.0, &r.1), false).is_err()
    };
    assert!(calibrate(&rig.boards, &right[..5]));
    assert!(calibrate(&[], &[]));
    let mut bad = right.clone();
    bad[2][3].x = f64::NAN;
    assert!(calibrate(&rig.boards, &bad));
    bad[2].truncate(3);
    assert!(calibrate(&rig.boards, &bad));
    let mut solid = rig.boards.clone();
    solid[1][0].z = 0.1;
    assert!(calibrate(&solid, right));
}
