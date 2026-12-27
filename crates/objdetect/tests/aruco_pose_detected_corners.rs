//! `aruco::estimate_marker_pose` on corners as a detector delivers them.
//!
//! `ArucoDetector` returns whole-pixel corners unless sub-pixel refinement is
//! on, and no rigid pose reproduces those exactly. The function accepted a pose
//! only within 1e-6 of the marker's size, so it returned an error for every
//! marker found in an image; only corners projected from a known pose passed.
//! It also turned the rotation of an upside-down marker (180 degrees in the
//! image plane) into noise, by dividing by `sin(pi)`.
//!
//! The reference is `cv2.solvePnP(object_points, corners, K, dist)` (OpenCV
//! 5.1) with the object points of `estimatePoseSingleMarkers`:
//!
//! ```python
//! K = [[600, 0, 320], [0, 600, 240], [0, 0, 1]]
//! object_points = [[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]]  # h = 0.025
//! ```
//!
//! followed by `cv2.solvePnPRefineLM` until nothing changes: `solvePnP` alone
//! stops 1.5e-4 away from the best rotation of the first case.

use cv_core::{CpuTensor, TensorShape};
use cv_objdetect::aruco::{
    ArucoDetector, ArucoDictionary, DetectedMarker, draw_marker, estimate_marker_pose,
};

const K: [[f64; 3]; 3] = [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]];
const SIDE: f64 = 0.05;
const NO_DISTORTION: [f64; 5] = [0.0; 5];

struct Case {
    corners: [(f64, f64); 4],
    dist: [f64; 5],
    rvec: [f64; 3],
    tvec: [f64; 3],
}

/// Poses projected to the image, corners rounded to pixels, solved by OpenCV.
const CASES: [Case; 4] = [
    // Nearly frontal.
    Case {
        corners: [
            (298.0, 172.0),
            (372.0, 172.0),
            (372.0, 248.0),
            (298.0, 248.0),
        ],
        dist: NO_DISTORTION,
        rvec: [
            3.1685427373896378,
            -0.007420576939193973,
            0.2658771093166493,
        ],
        tvec: [
            0.010175097774574393,
            -0.019772531819604082,
            0.3966618618920796,
        ],
    },
    // Tilted.
    Case {
        corners: [
            (344.0, 232.0),
            (424.0, 242.0),
            (396.0, 312.0),
            (320.0, 306.0),
        ],
        dist: NO_DISTORTION,
        rvec: [
            -2.5929707766610095,
            -0.26869094934330434,
            -0.4220618532495195,
        ],
        tvec: [
            0.02986766505162822,
            0.019837574706812713,
            0.3476242232148395,
        ],
    },
    // Almost upside down.
    Case {
        corners: [
            (291.0, 304.0),
            (190.0, 313.0),
            (193.0, 220.0),
            (288.0, 210.0),
        ],
        dist: NO_DISTORTION,
        rvec: [-0.11617023159846855, -2.960964692497094, 0.5973178201809916],
        tvec: [-0.03987731317194, 0.01011258573086764, 0.29940491247742856],
    },
    // Through a wide-angle lens.
    Case {
        corners: [
            (355.0, 207.0),
            (392.0, 119.0),
            (483.0, 154.0),
            (443.0, 237.0),
        ],
        dist: [-0.28, 0.07, 0.001, -0.0005, 0.0],
        rvec: [-2.24181208197076, 1.5722085340502636, 0.4093370044145398],
        tvec: [
            0.05004606418451432,
            -0.030133014969363024,
            0.30059893968417567,
        ],
    },
];

/// Angle between two rotations. The vectors themselves jump at half a turn,
/// which is where every upright marker is.
fn rotation_difference(a: nalgebra::Vector3<f64>, b: nalgebra::Vector3<f64>) -> f64 {
    nalgebra::UnitQuaternion::new(a).angle_to(&nalgebra::UnitQuaternion::new(b))
}

fn marker(corners: [(f64, f64); 4]) -> DetectedMarker {
    DetectedMarker { id: 0, corners }
}

#[test]
fn whole_pixel_corners_give_opencvs_pose() {
    for (i, c) in CASES.iter().enumerate() {
        let (rvec, tvec) = estimate_marker_pose(&marker(c.corners), SIDE, &K, &c.dist)
            .unwrap_or_else(|e| panic!("case {i}: {e}"));
        let dr = rotation_difference(rvec, nalgebra::Vector3::from(c.rvec));
        let dt = (tvec - nalgebra::Vector3::from(c.tvec)).norm();
        assert!(dr < 1e-4, "case {i}: rvec {rvec:?} against {:?}", c.rvec);
        assert!(dt < 1e-5, "case {i}: tvec {tvec:?} against {:?}", c.tvec);
    }
}

/// `cv2.solvePnP` gives `rvec = (0, pi, 0)`, `tvec = (0, 0, 0.3)`.
#[test]
fn an_upside_down_marker_has_a_finite_rotation_of_pi() {
    let corners = [
        (370.0, 290.0),
        (270.0, 290.0),
        (270.0, 190.0),
        (370.0, 190.0),
    ];
    let (rvec, tvec) = estimate_marker_pose(&marker(corners), SIDE, &K, &NO_DISTORTION).unwrap();
    assert!(
        rvec.x.abs() < 1e-6
            && (rvec.y.abs() - std::f64::consts::PI).abs() < 1e-6
            && rvec.z.abs() < 1e-6,
        "{rvec:?}"
    );
    assert!((tvec - nalgebra::Vector3::new(0.0, 0.0, 0.3)).norm() < 1e-6);
}

/// End to end: draw a marker seen at an angle, detect it, pose it.
#[test]
fn a_detected_marker_can_be_posed() {
    let (w, h, size) = (640usize, 480usize, 240usize);
    // Upright and frontal is (pi, 0, 0).
    let rvec = nalgebra::Vector3::new(2.7, 0.3, 0.4);
    let tvec = nalgebra::Vector3::new(0.02, -0.01, 0.3);
    let r = nalgebra::Rotation3::new(rvec).into_inner();
    let marker_to_ray =
        nalgebra::Matrix3::from_columns(&[r.column(0).into(), r.column(1).into(), tvec]);
    let ray_to_marker = marker_to_ray.try_inverse().unwrap();

    let code = draw_marker(ArucoDictionary::Dict4x4_50, 7, size).unwrap();
    let code = code.as_slice().unwrap();
    let mut img = vec![255u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let ray =
                nalgebra::Vector3::new((x as f64 - 320.0) / 600.0, (y as f64 - 240.0) / 600.0, 1.0);
            let p = ray_to_marker * ray;
            let u = (p.x / p.z / SIDE + 0.5) * size as f64;
            let v = (0.5 - p.y / p.z / SIDE) * size as f64;
            if u >= 0.0 && v >= 0.0 && u < size as f64 && v < size as f64 {
                img[y * w + x] = code[v as usize * size + u as usize];
            }
        }
    }
    let img = CpuTensor::from_vec(img, TensorShape::new(1, h, w)).unwrap();
    let found = ArucoDetector::new(ArucoDictionary::Dict4x4_50)
        .detect_u8(&img)
        .unwrap();
    assert_eq!(found.len(), 1);
    let (got_r, got_t) = estimate_marker_pose(&found[0], SIDE, &K, &NO_DISTORTION).unwrap();
    // The marker is about 90 pixels wide, so a corner off by one pixel moves
    // the pose by a percent or so.
    assert!((got_t - tvec).norm() < 0.01, "tvec {got_t:?}");
    assert!(rotation_difference(got_r, rvec) < 0.1, "rvec {got_r:?}");
}

/// Corners no square marker can produce are still refused.
#[test]
fn impossible_corners_are_an_error() {
    let folded = [
        (300.0, 200.0),
        (380.0, 200.0),
        (320.0, 220.0),
        (300.0, 280.0),
    ];
    let collinear = [
        (300.0, 200.0),
        (340.0, 200.0),
        (380.0, 200.0),
        (300.0, 280.0),
    ];
    let coincident = [
        (300.0, 200.0),
        (380.0, 200.0),
        (380.0, 200.0),
        (300.0, 280.0),
    ];
    let not_finite = [
        (300.0, 200.0),
        (f64::NAN, 200.0),
        (380.0, 280.0),
        (300.0, 280.0),
    ];
    for corners in [folded, collinear, coincident, not_finite] {
        assert!(
            estimate_marker_pose(&marker(corners), SIDE, &K, &NO_DISTORTION).is_err(),
            "{corners:?}"
        );
    }
}
