//! Poses of markers and boards against OpenCV 5.1, and on synthetic scenes.

use cv_core::{
    CameraIntrinsics, CpuTensor, Distortion, FisheyeDistortion, LensModel, Pose, TensorShape,
};
use cv_objdetect::aruco::{
    ArucoDetector, ArucoDictionary, CornerRefineMethod, DetectedMarker, DetectorParameters,
    draw_marker,
};
use cv_objdetect::boards::{MarkerBoard, MountedCamera, marker_pose};
use cv_objdetect::charuco::CharucoBoard;
use cv_objdetect::marker_pose::fit_marker_pose;
use nalgebra::{Point2, Point3, UnitQuaternion, Vector3};

mod marker_scene;
use marker_scene::{Noise, view};

fn camera() -> CameraIntrinsics {
    CameraIntrinsics::new(900.0, 905.0, 640.0, 360.0, 1280, 720)
}

fn lens() -> Distortion {
    Distortion::new(-0.18, 0.06, 0.0008, -0.0011, 0.0)
}

fn pose(r: [f64; 3], t: [f64; 3]) -> Pose {
    Pose::from_quat_translation(
        UnitQuaternion::from_scaled_axis(Vector3::from(r)),
        Vector3::from(t),
    )
}

/// Angle and distance between two poses.
fn apart(a: &Pose, b: &Pose) -> (f64, f64) {
    (
        a.rotation.angle_to(&b.rotation),
        (a.translation - b.translation).norm(),
    )
}

fn assert_near(a: &Pose, b: &Pose, angle: f64, shift: f64) {
    let (r, t) = apart(a, b);
    assert!(r < angle && t < shift, "off by {r:e} rad and {t:e}");
}

/// The seven markers of a 4 x 3 board that one view shows, with noise of 0.4
/// pixels, rounded to 0.01.
const BOARD_VIEW: [(usize, [(f64, f64); 4]); 7] = [
    (
        0,
        [
            (660.28, 309.03),
            (685.24, 343.07),
            (645.5, 371.19),
            (619.34, 339.06),
        ],
    ),
    (
        2,
        [
            (718.74, 388.9),
            (739.51, 418.03),
            (702.43, 443.05),
            (680.75, 415.48),
        ],
    ),
    (
        3,
        [
            (743.7, 424.09),
            (763.89, 450.67),
            (727.9, 476.04),
            (708.26, 450.02),
        ],
    ),
    (
        5,
        [
            (641.53, 385.55),
            (666.26, 415.11),
            (628.46, 442.3),
            (603.02, 412.65),
        ],
    ),
    (
        7,
        [
            (699.3, 456.34),
            (720.42, 481.45),
            (684.38, 506.16),
            (662.18, 481.64),
        ],
    ),
    (
        8,
        [
            (560.51, 381.22),
            (588.11, 412.74),
            (549.42, 439.95),
            (521.34, 409.37),
        ],
    ),
    (
        11,
        [
            (654.46, 487.86),
            (675.49, 512.47),
            (641.13, 536.74),
            (618.18, 512.53),
        ],
    ),
];

fn board_view() -> Vec<DetectedMarker> {
    BOARD_VIEW
        .map(|(id, corners)| DetectedMarker { id, corners })
        .to_vec()
}

/// The least squares pose, from Gauss-Newton steps in NumPy until the gradient
/// vanished. `cv2.solvePnP` and `solvePnPRefineLM` with 200 iterations on the
/// points of `cv2.aruco.GridBoard((4, 3), 0.05, 0.012)`, which are floats of 32
/// bits, end 6e-8 rad and 2e-8 m from it, with an error of 0.442385880 pixels.
fn board_pose() -> Pose {
    pose(
        [0.345867458031, -0.505141810523, 0.900553546437],
        [0.020355617223, -0.050223545402, 0.899742677912],
    )
}

/// Both minima from Gauss-Newton steps in NumPy until the gradient vanished.
/// `cv2.solvePnPGeneric(..., SOLVEPNP_IPPE_SQUARE)` followed by
/// `solvePnPRefineLM` (200 iterations) ends within 5e-7 of them. The marker is
/// 6 cm wide and 37 pixels in the image. The noise of 0.3 pixels makes the wrong
/// tilt fit better: the true rotation vector is (2.75, 0.4, 0.3). `cv2.solvePnP`
/// ends between the two, with an error of 0.546 pixels.
#[test]
fn both_poses_of_a_marker_are_the_minima_of_opencv() {
    let corners = [
        [508.44, 410.51],
        [542.77, 420.77],
        [532.5, 454.18],
        [498.29, 443.52],
    ]
    .map(Point2::from);
    let found = marker_pose(&corners, 0.06, &camera(), &lens()).unwrap();
    let best = pose(
        [-2.94067692615, -0.460794525504, -0.117961135141],
        [-0.200583666577, 0.12070824125, 1.504937837942],
    );
    assert_near(&found.pose, &best, 1e-8, 1e-8);
    assert!((found.rms_error - 0.14475861032).abs() < 1e-9);

    let other = found.other.expect("two solutions");
    let second = pose(
        [2.747529358898, 0.391562852758, 0.211213439709],
        [-0.200551752856, 0.120453796423, 1.505339518314],
    );
    assert_near(&other.pose, &second, 1e-8, 1e-8);
    assert!((other.rms_error - 0.17209333228).abs() < 1e-9);
    assert_eq!(found.used, [(0, 0)]);
}

#[test]
fn a_board_has_the_least_squares_pose() {
    let board = MarkerBoard::grid(4, 3, 0.05, 0.012, 0).unwrap();
    assert_eq!(board.corners(5).unwrap()[2], Point3::new(0.112, 0.112, 0.0));
    let found = (board.estimate_pose(&board_view(), &camera(), &lens(), 3.0)).unwrap();
    assert_near(&found.pose, &board_pose(), 1e-8, 1e-8);
    assert!((found.rms_error - 0.44238678559).abs() < 1e-9);
    assert_eq!(found.used.len(), 7);
    let other = found.other.expect("a flat board has a second minimum");
    assert!(other.rms_error > 5.0 * found.rms_error && found.ambiguity() < 0.2);
}

/// Marker 7 read as marker 4. `cv2.solvePnP` is then wrong by 0.31 rad and 4 cm.
#[test]
fn a_wrong_id_does_not_change_the_pose_of_a_board() {
    let board = MarkerBoard::grid(4, 3, 0.05, 0.012, 0).unwrap();
    let mut seen = board_view();
    let good: Vec<_> = seen.iter().filter(|m| m.id != 7).cloned().collect();
    seen.iter_mut().filter(|m| m.id == 7).for_each(|m| m.id = 4);
    // An id that is not on the board, and a second marker 0 somewhere else.
    seen.push(DetectedMarker { id: 40, ..seen[0] });
    seen.insert(0, DetectedMarker { id: 0, ..seen[3] });

    let found = (board.estimate_pose(&seen, &camera(), &lens(), 3.0)).unwrap();
    assert_eq!(
        found.used,
        [(0, 0), (0, 2), (0, 3), (0, 5), (0, 8), (0, 11)]
    );
    let without = (board.estimate_pose(&good, &camera(), &lens(), 3.0)).unwrap();
    assert_near(&found.pose, &without.pose, 1e-9, 1e-9);
    assert_near(&found.pose, &board_pose(), 0.01, 0.002);
}

/// A box with a marker on each of five sides, 3 cameras in a half circle around
/// it. The pose from all of them has to be better than from the first alone.
fn assert_rig<L: LensModel>(lens: L) {
    let side = |r: [f64; 3], t: [f64; 3]| pose(r, t);
    let quarter = std::f64::consts::FRAC_PI_2;
    let boxed = MarkerBoard::from_poses([
        (3, side([0.0, 0.0, 0.0], [0.0, 0.0, 0.1]), 0.12),
        (4, side([0.0, quarter, 0.0], [0.1, 0.0, 0.0]), 0.12),
        (5, side([0.0, -quarter, 0.0], [-0.1, 0.0, 0.0]), 0.12),
        (6, side([quarter, 0.0, 0.0], [0.0, -0.1, 0.0]), 0.12),
        (7, side([-quarter, 0.0, 0.0], [0.0, 0.1, 0.0]), 0.12),
    ])
    .unwrap();
    // The rig is the frame of the first camera; the others look at the box from
    // 60 degrees to the right and to the left.
    let ahead = Vector3::new(0.0, 0.0, 1.2);
    let around = |angle: f64| {
        let turn = UnitQuaternion::from_scaled_axis(Vector3::y() * angle);
        Pose::from_quat_translation(turn, ahead - turn * ahead)
    };
    let cameras = [0.0, 1.05, -1.05].map(|angle| MountedCamera {
        intrinsics: camera(),
        lens,
        cam_from_rig: around(angle),
    });

    let mut noise = Noise::new(3);
    let (mut one, mut all) = (0.0, 0.0);
    for i in 0..40 {
        let phase = 0.7 * i as f64;
        let truth = pose(
            [
                2.9 + 0.2 * phase.sin(),
                0.3 * phase.cos(),
                0.2 * phase.sin(),
            ],
            [0.05 * phase.cos(), 0.04 * phase.sin(), 1.2],
        );
        let views: Vec<_> = (cameras.iter())
            .map(|c| view(&boxed, c, &truth, 0.3, &mut noise))
            .collect();
        assert!(views.iter().all(|v| !v.is_empty()));
        let single = (boxed.estimate_pose(&views[0], &camera(), &lens, 3.0)).unwrap();
        let found = boxed.estimate_rig_pose(&views, &cameras, 3.0).unwrap();
        assert_eq!(found.used.len(), views.iter().map(Vec::len).sum::<usize>());
        assert_near(&found.pose, &truth, 0.01, 0.002);
        one += apart(&single.pose, &truth).0.powi(2);
        all += apart(&found.pose, &truth).0.powi(2);
    }
    let rms = |sum: f64| (sum / 40.0).sqrt();
    assert!(rms(all) < 0.0025, "{}", rms(all));
    assert!(rms(all) < 0.7 * rms(one), "{} and {}", rms(all), rms(one));
}

#[test]
fn a_rig_sees_a_box_better_than_one_camera() {
    assert_rig(Distortion::none());
    assert_rig(lens());
    assert_rig(FisheyeDistortion::new(0.03, -0.01, 0.002, 0.0));
}

/// An image of a grid of 4x4 markers through a lens: the mean of 3 x 3 rays per
/// pixel, whose centre is at the whole number. 20 is black and 220 white.
fn picture(
    size: (usize, usize, f64, f64),
    k: &CameraIntrinsics,
    lens: &Distortion,
    cam_from_board: &Pose,
) -> CpuTensor<u8> {
    let (columns, rows, length, gap) = size;
    let markers: Vec<CpuTensor<u8>> = (0..columns * rows)
        .map(|id| draw_marker(ArucoDictionary::Dict4x4_50, id, 6).unwrap())
        .collect();
    let black = |x: f64, y: f64| {
        let (column, row) = ((x / (length + gap)).floor(), (y / (length + gap)).floor());
        let cell =
            [x - column * (length + gap), y - row * (length + gap)].map(|v| 6.0 * v / length);
        let on_grid = column >= 0.0 && row >= 0.0 && column < columns as f64 && row < rows as f64;
        on_grid
            && cell.iter().all(|c| *c < 6.0)
            && markers[row as usize * columns + column as usize]
                .as_slice()
                .unwrap()[cell[1] as usize * 6 + cell[0] as usize]
                == 0
    };
    let rotation = cam_from_board.rotation_matrix();
    let centre = cam_from_board.inverse().translation;
    let ray = |u: f64, v: f64| {
        let (x, y) = lens
            .undistort((u - k.cx) / k.fx, (v - k.cy) / k.fy)
            .unwrap();
        let along = rotation.tr_mul(&Vector3::new(x, y, 1.0));
        let there = centre - along * (centre.z / along.z);
        black(there.x, there.y)
    };
    let pixels = (0..k.height * k.width).map(|i| {
        let (u, v) = ((i % k.width) as f64, (i / k.width) as f64);
        let dark = (0..9)
            .filter(|s| {
                ray(
                    u + f64::from(s % 3 - 1) / 3.0,
                    v + f64::from(s / 3 - 1) / 3.0,
                )
            })
            .count();
        (220.5 - 200.0 * dark as f64 / 9.0) as u8
    });
    let shape = TensorShape::new(1, k.height as usize, k.width as usize);
    CpuTensor::from_vec(pixels.collect(), shape).unwrap()
}

/// From images to a pose: a camera looks at a rendered board, and the
/// refinement of the corners has to pay off.
#[test]
fn a_picture_of_a_board_gives_its_pose() {
    let k = CameraIntrinsics::new(620.0, 620.0, 320.0, 240.0, 640, 480);
    let board = MarkerBoard::grid(3, 2, 0.05, 0.02, 0).unwrap();
    let middle = Vector3::new(0.095, 0.06, 0.0);
    let views: Vec<(Pose, CpuTensor<u8>)> = (0..4)
        .map(|i| {
            let phase = 1.3 * i as f64;
            let turn = [0.4 * phase.sin(), 0.5 * phase.cos(), 0.3 * phase];
            let turn = UnitQuaternion::from_scaled_axis(Vector3::from(turn));
            let ahead = Vector3::new(0.01, -0.01, 0.45);
            let truth = Pose::from_quat_translation(turn, ahead - turn * middle);
            let image = picture((3, 2, 0.05, 0.02), &k, &lens(), &truth);
            (truth, image)
        })
        .collect();
    let largest_error = |corner_refinement_method| {
        let params = DetectorParameters {
            corner_refinement_method,
            ..Default::default()
        };
        let detector = ArucoDetector::with_parameters(ArucoDictionary::Dict4x4_50, params);
        let errors = views.iter().map(|(truth, image)| {
            let seen = detector.detect_u8(image).unwrap();
            let found = board.estimate_pose(&seen, &k, &lens(), 3.0).unwrap();
            assert_eq!(found.used.len(), 6);
            apart(&found.pose, truth)
        });
        errors.fold((0.0, 0.0), |a: (f64, f64), b| (a.0.max(b.0), a.1.max(b.1)))
    };
    let rough = largest_error(CornerRefineMethod::None);
    let fine = largest_error(CornerRefineMethod::Subpix);
    assert!(fine.0 < 0.002 && fine.1 < 0.0005, "{fine:?}, {rough:?}");
    assert!(
        fine.0 < 0.5 * rough.0 && fine.1 < 0.5 * rough.1,
        "{fine:?}, {rough:?}"
    );
}

/// `boards::marker_pose` and `marker_pose::fit_marker_pose` have the same frame
/// and the same best pose.
#[test]
fn both_functions_for_one_marker_agree() {
    let (k, lens) = (camera(), lens());
    for marker in board_view() {
        let corners = marker.corners.map(|(x, y)| Point2::new(x, y));
        let found = marker_pose(&corners, 0.05, &k, &lens).unwrap();
        let (pose, error) = fit_marker_pose(&corners, 0.05, &k, &lens).unwrap();
        assert_near(&found.pose, &pose, 1e-6, 1e-6);
        assert!((found.rms_error - error).abs() < 1e-9);
    }
}

/// The markers of a ChArUco board are where `cv2.aruco.CharucoBoard` has them.
#[test]
fn a_charuco_board_is_a_marker_board() {
    let mut charuco = CharucoBoard::new(5, 4, 0.04, 0.03, ArucoDictionary::Dict4x4_50);
    let board = MarkerBoard::try_from(&charuco).unwrap();
    assert_eq!(board.len(), 10);
    // cv2.aruco.CharucoBoard((5, 4), 0.04, 0.03, dictionary).getObjPoints()[2]
    let corners = [
        [0.005, 0.045],
        [0.035, 0.045],
        [0.035, 0.075],
        [0.005, 0.075],
    ];
    for (found, [x, y]) in board.corners(2).unwrap().iter().zip(corners) {
        assert!((found - Point3::new(x, y, 0.0)).norm() < 1e-12);
    }

    // The same places with the ids that the board was printed with.
    charuco.marker_ids = Some((20..30).collect());
    let renumbered = MarkerBoard::try_from(&charuco).unwrap();
    assert!(renumbered.ids().eq(20..30));
    assert_eq!(renumbered.corners(22), board.corners(2));
    charuco.marker_ids = Some((20..29).collect());
    assert!(MarkerBoard::try_from(&charuco).is_err());
    charuco.marker_ids = Some(vec![7; 10]);
    assert!(MarkerBoard::try_from(&charuco).is_err());
}

#[test]
fn impossible_input_is_an_error() {
    let k = camera();
    let none = Distortion::none();
    let square = [[600., 300.], [640., 300.], [640., 340.], [600., 340.]].map(Point2::from);
    assert!(marker_pose(&square, 0.1, &k, &none).is_ok());
    for length in [0.0, -0.1, f64::NAN] {
        assert!(marker_pose(&square, length, &k, &none).is_err());
    }
    let mut folded = square;
    folded.swap(1, 2);
    assert!(marker_pose(&folded, 0.1, &k, &none).is_err());
    let mut open = square;
    open[2].x = f64::NAN;
    assert!(marker_pose(&open, 0.1, &k, &none).is_err());
    assert!(marker_pose(&[square[0]; 4], 0.1, &k, &none).is_err());
    let flat = CameraIntrinsics::new(0.0, 900.0, 640.0, 360.0, 1280, 720);
    assert!(marker_pose(&square, 0.1, &flat, &none).is_err());

    assert!(MarkerBoard::grid(0, 2, 0.1, 0.1, 0).is_err());
    assert!(MarkerBoard::grid(2, 2, 0.1, -0.1, 0).is_err());
    let corners = *(MarkerBoard::grid(1, 1, 0.1, 0.0, 0).unwrap().corners(0)).unwrap();
    assert!(MarkerBoard::from_corners([(1, corners), (1, corners)]).is_err());
    assert!(MarkerBoard::from_corners([(1, [corners[0]; 4])]).is_err());

    let board = MarkerBoard::grid(2, 2, 0.1, 0.1, 0).unwrap();
    let camera = MountedCamera::single(k, none);
    let nothing: [Vec<DetectedMarker>; 1] = [Vec::new()];
    assert!(board.estimate_rig_pose(&nothing, &[camera], 3.0).is_err());
    assert!((board.estimate_rig_pose(&nothing, &[camera, camera], 3.0)).is_err());
    let seen = [DetectedMarker {
        id: 0,
        corners: square.map(|p| (p.x, p.y)),
    }];
    assert!(board.estimate_pose(&seen, &k, &none, 3.0).is_ok());
    assert!(board.estimate_pose(&seen, &k, &none, 0.0).is_err());
}
