//! Calibration of noisy boards against cv2 5.1.0, for every lens model.
//! `fixtures/calibration_cv2.py` made the values.

use cv_calib3d::{
    CameraCalibrationOptions, CameraCalibrationResult, ExtendedCalibrationOptions,
    FisheyeCalibrationOptions, calibrate_camera_extended, calibrate_camera_fisheye,
    calibrate_camera_planar, generate_chessboard_object_points, project_points_with_distortion,
};
use cv_core::{CameraIntrinsics, FisheyeDistortion, LensModel, Pose};
use nalgebra::{Point2, Point3, Rotation3, Vector3};

const REFERENCE: &str = include_str!("fixtures/calibration_cv2.txt");
const SIZE: (u32, u32) = (1280, 960);

fn records(name: &str) -> Vec<Vec<f64>> {
    REFERENCE
        .lines()
        .filter_map(|l| l.strip_prefix(name)?.strip_prefix(' '))
        .map(|l| l.split(' ').map(|v| v.parse().unwrap()).collect())
        .collect()
}

type Views = (Vec<Vec<Point3<f64>>>, Vec<Vec<Point2<f64>>>);

fn views(name: &str) -> Views {
    let views: Vec<Vec<Point2<f64>>> = records(&format!("{name}.view"))
        .iter()
        .map(|v| v.chunks(2).map(|p| Point2::new(p[0], p[1])).collect())
        .collect();
    let board = generate_chessboard_object_points((8, 6), 0.1875);
    (vec![board; views.len()], views)
}

/// The error, fx, fy, cx, cy and the coefficients, minus cv2's.
fn difference<L: LensModel>(name: &str, ours: &CameraCalibrationResult<L>) -> Vec<f64> {
    let k = &ours.intrinsics;
    let coefficients = ours.distortion.coefficients();
    [ours.rms_reprojection_error, k.fx, k.fy, k.cx, k.cy]
        .iter()
        .chain(coefficients.as_ref())
        .zip(&records(name)[0])
        .map(|(a, b)| a - b)
        .collect()
}

#[test]
fn five_coefficients() {
    let (object, image) = views("pinhole");
    let ours = calibrate_camera_planar(&object, &image, SIZE).unwrap();
    let d = difference("brown", &ours);
    assert_eq!(d.len(), 10);
    assert!(d[0].abs() < 1e-7, "error: {d:?}");
    assert!(d[1..5].iter().all(|d| d.abs() < 1e-3), "camera: {d:?}");
    assert!(d[5..].iter().all(|d| d.abs() < 1e-5), "lens: {d:?}");
}

/// Different coefficients fit equally well, so only the error is comparable.
#[test]
fn fourteen_coefficients_fit_no_worse() {
    let (object, image) = views("pinhole");
    let mut previous = f64::INFINITY;
    for (name, more) in [("rational", false), ("all", true)] {
        let options = ExtendedCalibrationOptions {
            rational: true,
            thin_prism: more,
            tilted: more,
            ..Default::default()
        };
        let ours = calibrate_camera_extended(&object, &image, SIZE, options).unwrap();
        let d = difference(name, &ours);
        assert_eq!(d.len(), 19);
        assert!(d[0] < 1e-6, "{name}: {d:?}");
        assert!(ours.rms_reprojection_error < previous);
        previous = ours.rms_reprojection_error;
        if !more {
            let c = ours.distortion.coefficients();
            assert!(c[8..].iter().all(|&c| c == 0.0), "{c:?}");
        }
    }
}

#[test]
fn fisheye() {
    let (object, image) = views("fisheye");
    let options = FisheyeCalibrationOptions::default();
    let ours = calibrate_camera_fisheye(&object, &image, SIZE, options).unwrap();
    let d = difference("equidistant", &ours);
    assert_eq!(d.len(), 9);
    assert!(d[0].abs() < 1e-7, "error: {d:?}");
    assert!(d[1..5].iter().all(|d| d.abs() < 1e-3), "camera: {d:?}");
    assert!(d[5..].iter().all(|d| d.abs() < 1e-5), "lens: {d:?}");
}

#[test]
fn fisheye_options_fix_parameters() {
    let (object, image) = views("fisheye");
    let start = CameraIntrinsics::new(405.0, 396.0, 650.0, 470.0, SIZE.0, SIZE.1);
    let lens = FisheyeDistortion::new(0.05, 0.0, 0.0, 0.01);
    let calibrate = |options| calibrate_camera_fisheye(&object, &image, SIZE, options).unwrap();
    let ours = calibrate(FisheyeCalibrationOptions {
        initial: Some((start, lens)),
        fix_principal_point: true,
        fix_k: [false, false, true, true],
        ..Default::default()
    });
    assert_eq!((ours.intrinsics.cx, ours.intrinsics.cy), (650.0, 470.0));
    assert_eq!((ours.distortion.k3, ours.distortion.k4), (0.0, 0.01));
    assert_ne!(ours.intrinsics.fx, 405.0);
    assert_ne!(ours.distortion.k1, 0.05);
    let ours = calibrate(FisheyeCalibrationOptions {
        initial: Some((start, lens)),
        fix_focal_length: true,
        ..Default::default()
    });
    assert_eq!((ours.intrinsics.fx, ours.intrinsics.fy), (405.0, 396.0));
    let ours = calibrate(FisheyeCalibrationOptions {
        fix_principal_point: true,
        ..Default::default()
    });
    assert_eq!((ours.intrinsics.cx, ours.intrinsics.cy), (639.5, 479.5));
}

/// Exact views of lenses from 40 to 170 degrees wide: the search for a start
/// has to find each.
#[test]
fn fisheye_finds_narrow_and_wide_lenses() {
    let board = generate_chessboard_object_points((8, 6), 0.2);
    let lens = FisheyeDistortion::new(0.03, -0.01, 0.002, -0.0005);
    for f in [430.0, 700.0, 1100.0, 1800.0] {
        let k = CameraIntrinsics::new(f, 1.02 * f, 650.0, 470.0, SIZE.0, SIZE.1);
        let image: Vec<_> = [
            [0.0, 0.0, 0.0],
            [0.5, 0.1, 0.0],
            [-0.5, 0.2, -0.1],
            [0.1, 0.6, 0.0],
            [-0.1, -0.6, 0.2],
        ]
        .iter()
        .map(|r| {
            let rotation = Rotation3::from_scaled_axis(Vector3::from(*r)).into_inner();
            let depth = 0.6 + f / 900.0;
            let pose = Pose::new(rotation, Vector3::new(-0.7, -0.5, depth));
            project_points_with_distortion(&board, &k, &pose, &lens).unwrap()
        })
        .collect();
        let object = vec![board.clone(); image.len()];
        let ours = calibrate_camera_fisheye(&object, &image, SIZE, Default::default()).unwrap();
        assert!(ours.rms_reprojection_error < 1e-8, "f = {f}: {ours:?}");
        assert!((ours.intrinsics.fx - f).abs() < 1e-4, "f = {f}: {ours:?}");
        assert!((ours.distortion.k1 - lens.k1).abs() < 1e-5, "f = {f}");
    }
}

#[test]
fn bad_input_is_an_error() {
    let (object, image) = views("fisheye");
    let both = |object: &[Vec<Point3<f64>>], image: &[Vec<Point2<f64>>]| {
        let fisheye = calibrate_camera_fisheye(object, image, SIZE, Default::default());
        let options = ExtendedCalibrationOptions {
            base: CameraCalibrationOptions::default(),
            rational: true,
            ..Default::default()
        };
        let extended = calibrate_camera_extended(object, image, SIZE, options);
        assert_eq!(fisheye.is_ok(), extended.is_ok());
        fisheye.is_ok()
    };
    assert!(!both(&[], &[]));
    assert!(!both(&object[..2], &image[..2]));
    assert!(!both(&object, &image[..5]));
    let mut few = image.clone();
    few[1].truncate(3);
    assert!(!both(&object, &few));
    let mut nan = image.clone();
    nan[1][3].x = f64::NAN;
    assert!(!both(&object, &nan));
    let mut raised = object.clone();
    raised[0][0].z = 0.1;
    assert!(!both(&raised, &image));
    // Every view the same point.
    let point = vec![vec![Point2::new(5.0, 5.0); 48]; 6];
    assert!(!both(&object, &point));
}
