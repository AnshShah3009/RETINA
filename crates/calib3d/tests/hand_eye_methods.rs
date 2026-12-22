//! Every hand-eye method is its own solver, and gives what OpenCV 4.13 gives.

use cv_calib3d::{
    HandEyeMethod, RobotWorldHandEyeMethod, calibrate_hand_eye, calibrate_robot_world_hand_eye,
};
use nalgebra::{Matrix3, Rotation3, Vector3};

type Motion = (Matrix3<f64>, Vector3<f64>);

const HAND_EYE: [HandEyeMethod; 5] = [
    HandEyeMethod::Tsai,
    HandEyeMethod::Park,
    HandEyeMethod::Horaud,
    HandEyeMethod::Andreff,
    HandEyeMethod::Daniilidis,
];
const ROBOT_WORLD: [RobotWorldHandEyeMethod; 2] =
    [RobotWorldHandEyeMethod::Shah, RobotWorldHandEyeMethod::Li];

fn motion(rotation: [f64; 3], translation: [f64; 3]) -> Motion {
    (
        Rotation3::new(Vector3::from(rotation)).into_inner(),
        Vector3::from(translation),
    )
}

fn compose(a: &Motion, b: &Motion) -> Motion {
    (a.0 * b.0, a.0 * b.1 + a.1)
}

fn inverse(a: &Motion) -> Motion {
    (a.0.transpose(), -(a.0.transpose() * a.1))
}

fn split(motions: &[Motion]) -> (Vec<Matrix3<f64>>, Vec<Vector3<f64>>) {
    motions.iter().copied().unzip()
}

fn hand_eye(grippers: &[Motion], targets: &[Motion], method: HandEyeMethod) -> Option<Motion> {
    let ((rg, tg), (rc, tc)) = (split(grippers), split(targets));
    calibrate_hand_eye(&rg, &tg, &rc, &tc, method)
}

/// `(base2world, gripper2cam)`.
fn robot_world(
    grippers: &[Motion],
    targets: &[Motion],
    method: RobotWorldHandEyeMethod,
) -> Option<(Motion, Motion)> {
    let bases: Vec<Motion> = grippers.iter().map(inverse).collect();
    let ((ra, ta), (rb, tb)) = (split(targets), split(&bases));
    calibrate_robot_world_hand_eye(&ra, &ta, &rb, &tb, method)
        .map(|(rx, tx, rz, tz)| ((rx, tx), (rz, tz)))
}

/// Largest difference of an entry of the rotation matrix or the translation.
fn difference(a: &Motion, b: &Motion) -> f64 {
    (a.0 - b.0).amax().max((a.1 - b.1).amax())
}

/// `gripper2base` and `target2cam` of six views, with 5 mrad and 2 mm of noise
/// on the target poses.
fn noisy_views() -> (Vec<Motion>, Vec<Motion>) {
    #[rustfmt::skip]
    let views = [
        ([-0.160411, -0.380969, -0.601724], [-0.215799, 0.148547, 0.196216], [0.184227, 0.527967, 0.723946], [0.21364, -0.257119, 0.603673]),
        ([-0.200366, -0.717312, 0.099945], [0.206965, -0.125756, -0.409147], [-0.198128, 0.729488, 0.065766], [0.749993, 0.488642, 1.02397]),
        ([0.118225, -0.111087, -0.193157], [0.182799, 0.320076, -0.071427], [-0.354949, 0.322101, 0.693428], [-0.055943, 0.110267, 1.228652]),
        ([-0.10957, -0.493623, 0.311378], [-0.224626, 0.06181, -0.100344], [-0.461208, 0.5287, 0.039491], [0.322181, 0.330636, 0.749615]),
        ([-0.17027, 0.457406, 0.205635], [0.464358, 0.123693, 0.106884], [-0.517475, -0.371349, 0.401725], [-1.163627, 0.291027, 0.649703]),
        ([-0.118328, 0.349914, -0.469252], [-0.203242, -0.007153, 0.34946], [-0.061519, -0.16168, 0.901005], [-0.325391, -0.21258, 0.441873]),
    ];
    views
        .iter()
        .map(|&(rg, tg, rc, tc)| (motion(rg, tg), motion(rc, tc)))
        .unzip()
}

/// `cv2.calibrateHandEye` of 4.13 on the same views. The answers of two methods
/// differ by 1e-5 to 1e-3 here, far more than the tolerance.
#[test]
fn each_method_matches_its_opencv_namesake() {
    #[rustfmt::skip]
    let expected = [
        ([0.5604713854096914, -0.704239019967061, 0.1120915549869693], [0.014255115914214621, -0.08539155539047025, -0.014092172157726505]),
        ([0.5602459299749053, -0.7047199971212287, 0.11213335757051499], [0.014134410007174279, -0.08552093537887648, -0.014245307943689636]),
        ([0.5602261275035046, -0.7046905195160487, 0.11209672948139135], [0.01413392379565313, -0.08551420850031428, -0.014229410776611696]),
        ([0.5606610477653865, -0.7039756976668405, 0.11275662546495466], [0.014266723637831574, -0.08531916796031647, -0.014031558741189776]),
        ([0.5616660049536776, -0.70303750948899, 0.11346162915733056], [0.014484497426966045, -0.0849566457410777, -0.013783608091963575]),
    ];
    let (grippers, targets) = noisy_views();
    for (method, (r, t)) in HAND_EYE.into_iter().zip(expected) {
        let found = hand_eye(&grippers, &targets, method).unwrap();
        let off = difference(&found, &motion(r, t));
        assert!(off < 1e-9, "{method:?}: {off:e}");
    }
}

/// The same for `cv2.calibrateRobotWorldHandEye`.
#[test]
fn each_robot_world_method_matches_its_opencv_namesake() {
    #[rustfmt::skip]
    let expected = [
        ([0.0462823779525721, 0.6871657023849708, -0.4690706153583156], [0.30254836285165054, -0.015483341198272604, -0.9167092978553276],
         [-0.5602260687608862, 0.7046904395922456, -0.11209669873213315], [-0.009086946550330016, 0.08259924283447352, -0.028441803976537422]),
        ([0.045986820666876885, 0.6865208384460909, -0.469834917296849], [0.302804168120924, -0.015101002370376537, -0.9176017694431571],
         [-0.5604898763829458, 0.7038297200890772, -0.11281780865848862], [-0.009258172968885328, 0.08268386282461826, -0.02948432615930835]),
    ];
    let (grippers, targets) = noisy_views();
    for (method, (rx, tx, rz, tz)) in ROBOT_WORLD.into_iter().zip(expected) {
        let (x, z) = robot_world(&grippers, &targets, method).unwrap();
        let off = difference(&x, &motion(rx, tx)).max(difference(&z, &motion(rz, tz)));
        assert!(off < 1e-9, "{method:?}: {off:e}");
    }
}

/// Exact views of a camera mounted at `cam2gripper`, turned by `rotations`.
fn exact_views(cam2gripper: &Motion, rotations: &[[f64; 3]]) -> (Vec<Motion>, Vec<Motion>) {
    let target2base = motion([0.4, -0.7, 0.2], [0.6, 0.1, 0.9]);
    rotations
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let i = i as f64;
            let gripper = motion(r, [0.1 * i, 0.3 - 0.05 * i * i, 0.2 * (i * 2.0).sin()]);
            let camera = compose(&gripper, cam2gripper);
            (gripper, compose(&inverse(&camera), &target2base))
        })
        .unzip()
}

const TURNS: [[f64; 3]; 5] = [
    [0.0, 0.0, 0.0],
    [0.9, 0.1, -0.2],
    [-0.2, 1.3, 0.4],
    [2.0, -1.0, 1.9],
    [-1.6, 0.3, -2.2],
];

/// A camera is often mounted turned by half or a quarter of a turn, and Tsai's
/// parameters are infinite at half a turn. Rotations between views go up to
/// nearly 180 degrees, where the sign of a quaternion is easily mistaken.
#[test]
fn exact_views_give_the_exact_mount_whatever_its_rotation() {
    use std::f64::consts::{FRAC_PI_2, PI};
    let third = PI / 3f64.sqrt();
    for mount in [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, FRAC_PI_2],
        [PI, 0.0, 0.0],
        [0.0, PI, 0.0],
        [0.0, 0.0, PI],
        [third, third, third],
        [2.9, -1.0, 0.3],
    ] {
        for offset in [[0.0; 3], [0.03, -0.06, 0.11]] {
            let x = motion(mount, offset);
            let (grippers, targets) = exact_views(&x, &TURNS);
            for method in HAND_EYE {
                let found = hand_eye(&grippers, &targets, method).unwrap();
                let off = difference(&found, &x);
                assert!(off < 1e-9, "{method:?}, {mount:?}, {offset:?}: {off:e}");
            }
            for method in ROBOT_WORLD {
                let (_, z) = robot_world(&grippers, &targets, method).unwrap();
                let off = difference(&inverse(&z), &x);
                assert!(off < 1e-9, "{method:?}, {mount:?}, {offset:?}: {off:e}");
            }
        }
    }
}

/// Three views are the least that can fix the mount, two rotation axes the least
/// variety. With one axis, or none, any answer would be made up.
#[test]
fn motions_about_fewer_than_two_axes_are_refused() {
    let x = motion([0.3, -0.5, 0.8], [0.03, -0.06, 0.11]);
    let one_axis = [0.0, 0.3, 0.8, 1.5].map(|a| [0.6 * a, 0.0, 0.8 * a]);
    let half_turns = [0.0, 1.0, 2.0].map(|a| [0.0, a * std::f64::consts::PI, 0.0]);
    let same = [[0.2, -0.4, 0.1]; 4];
    for (rotations, solvable) in [
        (&TURNS[..3], true),
        (&TURNS[..2], false),
        (&TURNS[..0], false),
        (&one_axis[..], false),
        (&half_turns[..], false),
        (&same[..], false),
    ] {
        let (grippers, targets) = exact_views(&x, rotations);
        for method in HAND_EYE {
            let found = hand_eye(&grippers, &targets, method);
            assert_eq!(found.is_some(), solvable, "{method:?}, {rotations:?}");
            assert!(
                found.is_none_or(|f| difference(&f, &x) < 1e-9),
                "{method:?}"
            );
        }
        for method in ROBOT_WORLD {
            let found = robot_world(&grippers, &targets, method);
            assert_eq!(found.is_some(), solvable, "{method:?}, {rotations:?}");
        }
    }
}

#[test]
fn non_finite_and_uneven_input_is_refused() {
    let x = motion([0.3, -0.5, 0.8], [0.03, -0.06, 0.11]);
    let (grippers, targets) = exact_views(&x, &TURNS);
    let mut bad_rotation = targets.clone();
    bad_rotation[1].0[(2, 0)] = f64::NAN;
    let mut bad_translation = targets.clone();
    bad_translation[4].1.y = f64::INFINITY;
    for targets in [&bad_rotation[..], &bad_translation, &targets[..4]] {
        for method in HAND_EYE {
            assert!(hand_eye(&grippers, targets, method).is_none(), "{method:?}");
        }
        for method in ROBOT_WORLD {
            assert!(
                robot_world(&grippers, targets, method).is_none(),
                "{method:?}"
            );
        }
    }
}
