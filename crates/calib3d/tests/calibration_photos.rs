//! Calibration with every lens model on the photos of a real stereo camera,
//! against cv2 5.1.0. `fixtures/chessboard_photos_cv2.py` made the values.

use cv_calib3d::{
    CameraCalibrationOptions, CameraCalibrationResult, ExtendedCalibrationOptions,
    calibrate_camera_extended, calibrate_camera_planar, generate_chessboard_object_points,
    stereo_calibrate_extended, undistort_points,
};
use cv_core::{CameraIntrinsics, ExtendedDistortion, LensModel};
use nalgebra::{Point2, Point3};

const REFERENCE: &str = include_str!("fixtures/chessboard_photos_cv2.txt");
const SIZE: (u32, u32) = (640, 480);
const SIDES: [&str; 2] = ["left", "right"];

fn records(name: &str) -> Vec<Vec<f64>> {
    REFERENCE
        .lines()
        .filter_map(|l| l.strip_prefix(name)?.strip_prefix(' '))
        .map(|l| l.split(' ').map(|v| v.parse().unwrap()).collect())
        .collect()
}

fn photos(side: &str) -> Vec<Vec<Point2<f64>>> {
    let corners = |v: &Vec<f64>| v.chunks(2).map(|p| Point2::new(p[0], p[1])).collect();
    records(side).iter().map(corners).collect()
}

fn boards(views: usize) -> Vec<Vec<Point3<f64>>> {
    vec![generate_chessboard_object_points((9, 6), 1.0); views]
}

fn model(name: &str) -> ExtendedCalibrationOptions {
    let mut options = ExtendedCalibrationOptions {
        rational: name.starts_with("rational"),
        thin_prism: name == "thin_prism",
        tilted: name == "tilted",
        ..Default::default()
    };
    if name == "rational_fix_k5_k6" {
        options.fix_coefficients[6..8].fill(true);
    }
    options
}

/// The error, fx, fy, cx, cy and the 14 coefficients.
fn values(camera: &CameraCalibrationResult<ExtendedDistortion>) -> Vec<f64> {
    let k = &camera.intrinsics;
    let mut out = vec![camera.rms_reprojection_error, k.fx, k.fy, k.cx, k.cy];
    out.extend(camera.distortion.coefficients());
    out
}

#[track_caller]
fn assert_same(name: &str, ours: &[f64], theirs: &[f64]) {
    assert_eq!(ours.len(), theirs.len());
    assert!((ours[0] - theirs[0]).abs() < 1e-8, "{name}: {ours:?}");
    for (a, b) in ours[1..].iter().zip(&theirs[1..]) {
        assert!((a - b).abs() < 1e-4 * b.abs().max(1.0), "{name}: {a}, {b}");
    }
}

/// The left camera's error has several minima with the rational and the tilted
/// model, see below.
#[test]
fn cameras_are_those_of_opencv() {
    for (name, sides) in [
        ("brown", &SIDES[..]),
        ("rational", &SIDES[1..]),
        ("rational_fix_k5_k6", &SIDES[..]),
        ("thin_prism", &SIDES[..]),
        ("tilted", &SIDES[1..]),
    ] {
        for side in sides {
            let views = photos(side);
            let options = model(name);
            let ours =
                calibrate_camera_extended(&boards(views.len()), &views, SIZE, options).unwrap();
            let name = format!("{name}.{side}");
            assert_same(&name, &values(&ours), &records(&name)[0]);
        }
    }
}

/// The two minima with `CALIB_TILTED_MODEL` differ by a thousandth of a pixel.
#[test]
fn a_better_minimum_than_that_of_opencv() {
    let [left, right] = SIDES.map(photos);
    let (boards, options) = (boards(left.len()), model("tilted"));
    let camera = calibrate_camera_extended(&boards, &left, SIZE, options).unwrap();
    let theirs = records("tilted.left")[0][0];
    assert!((theirs - 2e-3..theirs).contains(&camera.rms_reprojection_error));
    let rig = stereo_calibrate_extended(&boards, &left, &right, [SIZE; 2], [&options; 2]).unwrap();
    let theirs = records("tilted.rig")[0][0];
    assert!((theirs - 2e-3..theirs).contains(&rig.rms_reprojection_error));
}

/// With `CALIB_RATIONAL_MODEL` cv2 reaches an error of 0.398 on the left photos,
/// with a pole 155 pixels from the centre of the image: no pixel farther out
/// has a place in the undistorted image.
#[test]
fn every_lens_can_be_inverted() {
    let theirs = &records("rational.left")[0];
    let lens = ExtendedDistortion::from_slice(&theirs[5..]).unwrap();
    assert!(lens.folds_within(0.3));

    for side in SIDES {
        let views = photos(side);
        let boards = boards(views.len());
        let five = calibrate_camera_planar(&boards, &views, SIZE).unwrap();
        let mut smaller = five.rms_reprojection_error;
        for (thin_prism, tilted) in [(false, false), (true, false), (true, true)] {
            let options = ExtendedCalibrationOptions {
                rational: true,
                thin_prism,
                tilted,
                ..Default::default()
            };
            let ours = calibrate_camera_extended(&boards, &views, SIZE, options).unwrap();
            assert!(ours.rms_reprojection_error < smaller, "{side}: {ours:?}");
            smaller = ours.rms_reprojection_error;
            assert_inverts(&views, &ours);
        }
    }
}

/// The lens rises up to the farthest point of the board, and
/// undistorted neighbours along its rows stay in order.
#[track_caller]
fn assert_inverts(
    views: &[Vec<Point2<f64>>],
    camera: &CameraCalibrationResult<ExtendedDistortion>,
) {
    for (view, pose) in views.iter().zip(&camera.extrinsics) {
        for p in &boards(1)[0] {
            let seen = pose.rotation_matrix() * p.coords + pose.translation;
            let radius = seen.x.hypot(seen.y) / seen.z;
            assert!(camera.distortion.rises_within(radius, 0.0099), "{camera:?}");
        }
        let ideal = undistort_points(view, &camera.intrinsics, &camera.distortion).unwrap();
        for (a, b) in view.windows(2).zip(ideal.windows(2)) {
            assert!((a[1] - a[0]).dot(&(b[1] - b[0])) > 0.0, "{camera:?}");
        }
    }
}

/// Also when the pair together would fit better with others.
#[test]
fn the_lenses_of_a_rig_can_be_inverted() {
    let [left, right] = SIDES.map(photos);
    let boards = boards(left.len());
    let mut options = model("rational");
    options.thin_prism = true;
    let rig = stereo_calibrate_extended(&boards, &left, &right, [SIZE; 2], [&options; 2]).unwrap();
    assert_inverts(&left, &rig.left);
    assert_inverts(&right, &rig.right);
}

/// Not even one that lacks another of its parts: the left photos leave the
/// rational model with a tilt a better minimum than the way through the
/// rational model with thin prisms.
#[test]
fn no_part_of_a_model_fits_better_than_the_whole() {
    let views = photos("left");
    for views in [&views[..], &views[..6]] {
        let boards = boards(views.len());
        let error = |parts: usize| {
            let options = ExtendedCalibrationOptions {
                rational: parts & 1 != 0,
                thin_prism: parts & 2 != 0,
                tilted: parts & 4 != 0,
                ..Default::default()
            };
            let camera = calibrate_camera_extended(&boards, views, SIZE, options).unwrap();
            camera.rms_reprojection_error
        };
        let errors: Vec<f64> = (0..8).map(error).collect();
        for whole in 1..8 {
            for part in (0..whole).filter(|part| part & whole == *part) {
                assert!(
                    errors[whole] <= errors[part] + 1e-12,
                    "{whole} {part}: {errors:?}"
                );
            }
        }
    }
}

/// The minimum of the error of `cv2.projectPoints`, near to where
/// `cv2.stereoCalibrate` stops.
#[test]
fn the_rig_is_that_of_opencv() {
    let [left, right] = SIDES.map(photos);
    let boards = boards(left.len());
    for name in ["brown", "rational_fix_k5_k6", "thin_prism"] {
        let options = model(name);
        let ours =
            stereo_calibrate_extended(&boards, &left, &right, [SIZE; 2], [&options; 2]).unwrap();
        let pose = &ours.relative_extrinsics;
        let mut rig = vec![ours.rms_reprojection_error];
        rig.extend(pose.rotation.scaled_axis().iter());
        rig.extend(pose.translation.iter());
        assert_same(name, &rig, &records(&format!("{name}.rig"))[0]);
        for camera in [&ours.left, &ours.right] {
            let c = camera.distortion.coefficients();
            for (i, fixed) in options.fix_coefficients.iter().enumerate() {
                assert!(!fixed || c[i] == 0.0, "{name}: {c:?}");
            }
        }
    }
}

/// Two photos are too few to find the principal point.
#[test]
fn a_guess_keeps_what_is_fixed() {
    let views = &photos("left")[..2];
    let k = CameraIntrinsics::new(500.0, 500.0, 330.0, 240.0, 640, 480);
    let c = [-0.1, 0.02, 1e-3, -1e-3, 0.0, 0.05, 0.01, 0.0];
    let mut fix_coefficients = [true; 14];
    fix_coefficients[0] = false;
    let options = ExtendedCalibrationOptions {
        base: CameraCalibrationOptions {
            fix_principal_point: Some((330.0, 240.0)),
            ..Default::default()
        },
        initial: Some((k, ExtendedDistortion::from_slice(&c).unwrap())),
        rational: true,
        fix_coefficients,
        ..Default::default()
    };
    let ours = calibrate_camera_extended(&boards(2), views, SIZE, options).unwrap();
    assert_same("guess", &values(&ours), &records("guess")[0]);
    assert_eq!(ours.distortion.coefficients()[1..8], c[1..]);

    // The ratio holds although everything else is fixed too.
    let mut stretched = options;
    stretched.base.fix_aspect_ratio = Some(1.1);
    stretched.base.fix_focal_length = true;
    let ours = calibrate_camera_extended(&boards(2), views, SIZE, stretched).unwrap();
    assert_eq!(
        (ours.intrinsics.fx, ours.intrinsics.fy),
        (1.1 * 500.0, 500.0)
    );
    stretched.base.fix_aspect_ratio = Some(-1.0);
    assert!(calibrate_camera_extended(&boards(2), views, SIZE, stretched).is_err());

    // Without a guess two views are not enough, and none never are.
    let blind = ExtendedCalibrationOptions {
        initial: None,
        ..options
    };
    assert!(calibrate_camera_extended(&boards(2), views, SIZE, blind).is_err());
    assert!(calibrate_camera_extended(&[], &[], SIZE, options).is_err());
    let mut torn = photos("left");
    torn[1][5].x = f64::NAN;
    let blind = calibrate_camera_extended(&boards(13), &torn, SIZE, model("rational"));
    assert!(matches!(blind, Err(cv_core::Error::InvalidInput(_))));
    let mut bad = options;
    bad.initial = Some((
        CameraIntrinsics { fx: f64::NAN, ..k },
        ExtendedDistortion::none(),
    ));
    assert!(calibrate_camera_extended(&boards(2), views, SIZE, bad).is_err());
}
