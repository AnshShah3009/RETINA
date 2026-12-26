//! `marker_pose::fit_marker_pose` against known poses and OpenCV 5.1.

use cv_calib3d::project_points_with_distortion;
use cv_core::{CameraIntrinsics, Error, ExtendedDistortion, FisheyeDistortion, LensModel, Pose};
use cv_objdetect::aruco::{DetectedMarker, estimate_marker_pose};
use cv_objdetect::marker_pose::fit_marker_pose;
use nalgebra::{Point2, Point3, UnitQuaternion, Vector3};
use std::f64::consts::PI;

const LENGTH: f64 = 0.05;

fn camera() -> CameraIntrinsics {
    CameraIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480)
}

/// Corners with 0.3 px of noise on markers about 37 px wide, for which
/// `cv2.solvePnP(..., SOLVEPNP_ITERATIVE)` ends in the worse of two minima.
/// Then its error (rms, px), and the error, the marker's z axis and the
/// translation of the better `SOLVEPNP_IPPE_SQUARE` solution after
/// `solvePnPRefineLM`. All from cv2 5.1.
#[allow(clippy::type_complexity)]
const TWO_MINIMA: [([[f64; 2]; 4], f64, f64, [f64; 3], [f64; 3]); 4] = [
    (
        [
            [211.66, 223.287],
            [187.245, 198.587],
            [214.144, 171.564],
            [238.552, 197.192],
        ],
        1.4024,
        0.2830,
        [0.4681, 0.3129, -0.8265],
        [-0.14172, -0.05595, 0.79589],
    ),
    (
        [
            [442.425, 176.13],
            [430.506, 157.275],
            [436.351, 124.101],
            [448.548, 144.013],
        ],
        0.6513,
        0.2084,
        [0.85, 0.0187, -0.5264],
        [0.15909, -0.11908, 0.79786],
    ),
    (
        [
            [424.252, 181.693],
            [400.721, 158.719],
            [428.202, 131.471],
            [451.264, 153.904],
        ],
        2.3932,
        0.4180,
        [0.2103, 0.474, -0.8551],
        [0.14069, -0.11035, 0.79493],
    ),
    (
        [
            [385.272, 230.151],
            [419.882, 241.981],
            [406.181, 270.469],
            [370.883, 259.179],
        ],
        2.9267,
        0.3697,
        [-0.1052, -0.5722, -0.8133],
        [0.10106, 0.01362, 0.80332],
    ),
];

#[test]
fn the_better_of_two_poses_is_found() {
    for (corners, iterative, best, normal, shift) in TWO_MINIMA {
        let corners = corners.map(Point2::from);
        let none = ExtendedDistortion::none();
        let (pose, error) = fit_marker_pose(&corners, LENGTH, &camera(), &none).unwrap();
        assert!(
            (error - best).abs() < 1e-4,
            "{error}, OpenCV {best}, iterative {iterative}"
        );
        let z = pose.rotation * Vector3::z();
        assert!((z - Vector3::from(normal)).norm() < 1e-3, "{z}");
        assert!(
            (pose.translation - Vector3::from(shift)).norm() < 1e-4,
            "{}",
            pose.translation
        );
    }
}

fn poses_come_back<L: LensModel>(lens: &L) {
    let h = LENGTH / 2.0;
    let square = [[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]].map(Point3::from);
    for i in 0..60 {
        let i = f64::from(i);
        let tilt = Vector3::new((i * 1.7).sin(), (i * 2.3).cos(), 0.0) * 0.8;
        let truth = Pose {
            rotation: UnitQuaternion::from_scaled_axis(tilt)
                * UnitQuaternion::from_scaled_axis(Vector3::x() * PI)
                * UnitQuaternion::from_scaled_axis(Vector3::z() * i),
            translation: Vector3::new(0.1 * (i * 0.9).sin(), 0.08 * (i * 1.3).cos(), 0.3),
        };
        let seen = project_points_with_distortion(&square, &camera(), &truth, lens).unwrap();
        let corners = [seen[0], seen[1], seen[2], seen[3]];
        let (pose, error) = fit_marker_pose(&corners, LENGTH, &camera(), lens).unwrap();
        assert!(error < 1e-6, "{i}: {error}");
        assert!(pose.rotation.angle_to(&truth.rotation) < 1e-6, "{i}");
        assert!((pose.translation - truth.translation).norm() < 1e-7, "{i}");
    }
}

#[test]
fn poses_come_back_through_every_lens() {
    poses_come_back(&ExtendedDistortion::none());
    let rational = [-0.3, 0.1, 0.001, -0.0005, 0.0, 0.05, 0.02, 0.0];
    poses_come_back(&ExtendedDistortion::from_slice(&rational).unwrap());
    poses_come_back(&FisheyeDistortion::new(0.05, -0.01, 0.002, -0.0005));
}

#[test]
fn corners_of_no_square_have_no_pose() {
    let none = ExtendedDistortion::none();
    let folded = [[0.0, 0.0], [50.0, 0.0], [0.0, 50.0], [50.0, 50.0]];
    let nan = [[0.0, 0.0], [50.0, f64::NAN], [50.0, 50.0], [0.0, 50.0]];
    for corners in [folded, nan] {
        assert!(fit_marker_pose(&corners.map(Point2::from), LENGTH, &camera(), &none).is_err());
    }
}

#[test]
fn a_marker_has_a_positive_length() {
    let none = ExtendedDistortion::none();
    let corners = [[270., 190.], [370., 190.], [370., 290.], [270., 290.]];
    let matrix = [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]];
    let marker = DetectedMarker {
        id: 0,
        corners: corners.map(|[x, y]| (x, y)),
    };
    // A negative one would turn the marker by half a turn.
    for length in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        let fit = fit_marker_pose(&corners.map(Point2::from), length, &camera(), &none);
        assert!(matches!(fit, Err(Error::InvalidInput(_))), "{length}");
        let fit = estimate_marker_pose(&marker, length, &matrix, &[0.0; 5]);
        assert!(matches!(fit, Err(Error::InvalidInput(_))), "{length}");
    }
}
