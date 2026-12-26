//! `solve_pnp_ippe` against `cv2.solvePnPGeneric(..., flags=SOLVEPNP_IPPE)` of
//! OpenCV 5.1, and on views with a known answer.

use cv_calib3d::{project_points_with_distortion, solve_pnp_ippe};
use cv_core::{CameraIntrinsics, Distortion, FisheyeDistortion, LensModel, Pose};
use nalgebra::{Point2, Point3, UnitQuaternion, Vector3};

fn camera() -> CameraIntrinsics {
    CameraIntrinsics::new(820.0, 790.0, 640.0, 360.0, 1280, 720)
}

fn square(half: f64) -> Vec<Point3<f64>> {
    [[-half, half], [half, half], [half, -half], [-half, -half]]
        .map(|[x, y]| Point3::new(x, y, 0.0))
        .to_vec()
}

/// Rotation vector, translation and error of the two solutions.
type Expected = [([f64; 3], [f64; 3], f64); 2];

fn assert_poses(
    object: &[Point3<f64>],
    pixels: &[[f64; 2]],
    lens: &Distortion,
    expected: Expected,
    tolerance: f64,
) {
    let pixels: Vec<Point2<f64>> = pixels.iter().copied().map(Point2::from).collect();
    let found = solve_pnp_ippe(object, &pixels, &camera(), lens).unwrap();
    for (found, (r, t, error)) in found.iter().zip(expected) {
        let turn = UnitQuaternion::from_scaled_axis(Vector3::from(r));
        let angle = found.pose.rotation.angle_to(&turn);
        let shift = (found.pose.translation - Vector3::from(t)).norm();
        assert!(angle < tolerance, "rotation off by {angle:e}");
        assert!(shift < tolerance, "translation off by {shift:e}");
        assert!(
            (found.rms_error - error).abs() < 10.0 * tolerance,
            "error {} instead of {error}",
            found.rms_error
        );
    }
}

/// The corners of a square with noise. The errors of OpenCV are multiplied by
/// the square root of 2: it averages over 8 coordinates, not 4 points.
#[test]
fn both_poses_of_a_square_are_those_of_opencv() {
    let pixels = [
        [709.34, 279.168],
        [755.386, 287.158],
        [746.967, 328.258],
        [699.889, 319.995],
    ];
    let expected = [
        (
            [2.790961262686, 0.299299272554, -0.148300111742],
            [0.149003270284, -0.099572254754, 1.390903295914],
            0.082756355192,
        ),
        (
            [-2.636029948314, -0.226585044862, 0.123098687918],
            [0.148874042142, -0.098695056347, 1.390350345323],
            0.592711223408,
        ),
    ];
    assert_poses(&square(0.04), &pixels, &Distortion::none(), expected, 1e-8);
}

/// A 4 x 3 grid whose plane is tilted in its own frame, through a lens.
///
/// Twelve noisy points do not fit one homography. OpenCV and this library each
/// take a linear estimate, but not of the same algebraic error, so the poses
/// are equal only to a small part of the noise: 0.3 pixels are 4e-4 rad here.
#[test]
fn a_tilted_plane_through_a_lens_gives_the_poses_of_opencv() {
    let object: Vec<Point3<f64>> = (0..12)
        .map(|i| {
            let (x, y) = ((i % 4) as f64, (i / 4) as f64);
            Point3::new(
                0.3 + 0.051572034 * x - 0.015613603 * y,
                0.1 + 0.0068950173 * x + 0.056221946 * y,
                -0.2 + 0.029879492 * x + 0.01397527 * y,
            )
        })
        .collect();
    let pixels = [
        [696.164, 438.685],
        [744.954, 451.561],
        [795.761, 466.678],
        [849.4, 480.428],
        [683.779, 486.709],
        [731.919, 501.764],
        [782.409, 517.424],
        [835.21, 532.866],
        [671.887, 535.274],
        [718.876, 550.838],
        [768.85, 567.212],
        [820.59, 584.013],
    ];
    let lens = Distortion::new(-0.21, 0.08, 0.001, -0.0007, 0.02);
    let expected = [
        (
            [-0.412877901041, 0.896885032595, 0.098568115314],
            [0.049127986143, 0.104547824469, 1.30203415863],
            0.339744153012,
        ),
        (
            [-0.6701439332, 0.30157881085, 0.006828442032],
            [-0.159305191342, 0.158459629525, 1.196720637122],
            2.790145420571,
        ),
    ];
    assert_poses(&object, &pixels, &lens, expected, 5e-5);
}

fn assert_exact<L: LensModel>(lens: &L) {
    let k = camera();
    let object = square(0.05);
    for i in 0..60 {
        let turn = 0.37 * i as f64;
        let tilt = 0.15 + 0.02 * i as f64;
        let axis = Vector3::new(turn.cos(), turn.sin(), 0.0);
        let facing = UnitQuaternion::from_scaled_axis(Vector3::x() * std::f64::consts::PI);
        let truth = Pose {
            rotation: UnitQuaternion::from_scaled_axis(axis * tilt)
                * facing
                * UnitQuaternion::from_scaled_axis(Vector3::z() * 1.1 * i as f64),
            translation: Vector3::new(0.2 * turn.sin(), 0.15 * turn.cos(), 0.8),
        };
        let pixels = project_points_with_distortion(&object, &k, &truth, lens).unwrap();
        let [best, other] = solve_pnp_ippe(&object, &pixels, &k, lens).unwrap();
        assert!(best.rms_error < 1e-6, "view {i}: {}", best.rms_error);
        assert!(best.pose.rotation.angle_to(&truth.rotation) < 1e-6);
        assert!((best.pose.translation - truth.translation).norm() < 1e-6);
        assert!(other.rms_error >= best.rms_error);
    }
}

#[test]
fn an_exact_view_gives_the_exact_pose_through_any_lens() {
    assert_exact(&Distortion::none());
    assert_exact(&Distortion::new(-0.25, 0.09, 0.001, -0.002, 0.0));
    assert_exact(&FisheyeDistortion::new(0.05, -0.01, 0.002, 0.0));
}

#[test]
fn input_that_is_not_a_view_of_a_plane_is_refused() {
    let k = camera();
    let none = Distortion::none();
    let pixels = [
        [600.0, 300.0],
        [680.0, 300.0],
        [680.0, 380.0],
        [600.0, 380.0],
    ]
    .map(Point2::from);
    let solve = |object: &[Point3<f64>], pixels: &[Point2<f64>]| {
        solve_pnp_ippe(object, pixels, &k, &none).is_ok()
    };
    assert!(solve(&square(1.0), &pixels));
    assert!(!solve(&square(1.0)[..3], &pixels[..3]));
    assert!(!solve(&square(1.0), &pixels[..3]));

    let mut bent = square(1.0);
    bent[2].z = 0.1;
    assert!(!solve(&bent, &pixels));
    let line = [0.0, 1.0, 2.0, 3.0].map(|x| Point3::new(x, x, 0.0));
    assert!(!solve(&line, &pixels));
    let slanted = [0.0, 1.0, 2.0, 3.0].map(|x| Point3::new(x, x, x));
    assert!(!solve(&slanted, &pixels));
    let mut open = square(1.0);
    open[1].x = f64::NAN;
    assert!(!solve(&open, &pixels));
    let mut lost = pixels;
    lost[3].y = f64::INFINITY;
    assert!(!solve(&square(1.0), &lost));
    assert!(!solve(&square(1.0), &[pixels[0]; 4]));
}
