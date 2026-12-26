//! Calibration of rigs whose cameras do not all see the same boards.
//!
//! The scenes are synthetic: a ring of cameras around the place where the board
//! is moved, so that only neighbours ever see it together.

use cv_calib3d::{
    CalibratedCamera, CameraUncertainty, ExtendedCalibrationOptions, FisheyeCalibrationOptions,
    Lens, RigCalibration, RigCamera, calibrate_cameras, generate_chessboard_object_points,
    project_points_with_distortion, stereo_calibrate_lens,
};
use cv_core::{
    CameraIntrinsics, Distortion, ExtendedDistortion, FisheyeDistortion, LensModel, Pose,
};
use nalgebra::{Matrix6, Point2, Point3, Rotation3, UnitQuaternion, Vector3, Vector6};

type Images = Vec<Vec<Vec<Point2<f64>>>>;

/// Numbers between -1 and 1 (SplitMix64, whose streams from neighbouring seeds
/// do not resemble each other).
struct Random(u64);

impl Random {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0xbf58_476d_1ce4_e5b9))
    }

    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 33) as f64 / f64::from(1u32 << 30) - 1.0
    }

    /// Normally distributed: twelve uniform numbers have a variance of 4.
    fn normal(&mut self) -> f64 {
        0.5 * (0..12).map(|_| self.next()).sum::<f64>()
    }
}

fn pose(turn: [f64; 3], shift: [f64; 3]) -> Pose {
    let turn = Rotation3::from_euler_angles(turn[0], turn[1], turn[2]);
    Pose::new(turn.into_inner(), Vector3::from(shift))
}

struct Scene {
    cameras: Vec<(CameraIntrinsics, Lens)>,
    /// From the first camera to each.
    poses: Vec<Pose>,
    board: Vec<Point3<f64>>,
    /// From the board to the first camera.
    boards: Vec<Pose>,
    images: Images,
}

fn project(
    (k, lens): &(CameraIntrinsics, Lens),
    pose: &Pose,
    p: &[Point3<f64>],
) -> Vec<Point2<f64>> {
    match lens {
        Lens::Perspective(lens) => project_points_with_distortion(p, k, pose, lens),
        Lens::Fisheye(lens) => project_points_with_distortion(p, k, pose, lens),
    }
    .unwrap()
}

/// `count` cameras in a row on a circle, 30 degrees apart, all looking at its
/// centre 1 m away. Every other one has a fisheye lens. The board is shown to
/// each two neighbours `views` times.
fn ring(count: usize, views: usize) -> Scene {
    let cameras: Vec<(CameraIntrinsics, Lens)> = (0..count)
        .map(|i| {
            let more = 5.0 * i as f64;
            match i % 2 {
                0 => (
                    CameraIntrinsics::new(610.0 + more, 612.0, 325.0, 236.0, 640, 480),
                    Distortion::new(-0.2, 0.06, 0.001, -0.0005, 0.0).into(),
                ),
                _ => (
                    CameraIntrinsics::new(500.0, 498.0 - more, 508.0, 390.0, 1024, 768),
                    FisheyeDistortion::new(0.05, -0.01, 0.002, -0.0005).into(),
                ),
            }
        })
        .collect();
    let from_center: Vec<Pose> = (0..count)
        .map(|i| pose([0.0, 0.52 * i as f64, 0.0], [0.0, 0.01 * i as f64, 1.0]))
        .collect();
    let to_center = from_center[0].inverse();
    let board = generate_chessboard_object_points((8, 6), 0.04);
    let mut random = Random::new(3);
    let mut boards = Vec::new();
    let mut images = vec![Vec::new(); count];
    for left in 0..count - 1 {
        for _ in 0..views {
            let mut r = || random.next();
            // Facing the point between the two cameras.
            let turn = [
                0.45 * r(),
                0.45 * r() - 0.52 * (left as f64 + 0.5),
                0.3 * r(),
            ];
            let turn = pose(turn, [0.04 * r(), 0.04 * r(), 0.08 * r()]);
            let in_center = turn.compose(&pose([0.0; 3], [-0.14, -0.1, 0.0]));
            for i in 0..count {
                images[i].push(match i == left || i == left + 1 {
                    true => project(&cameras[i], &from_center[i].compose(&in_center), &board),
                    false => Vec::new(),
                });
            }
            boards.push(from_center[0].compose(&in_center));
        }
    }
    Scene {
        cameras,
        poses: from_center.iter().map(|p| p.compose(&to_center)).collect(),
        board,
        boards,
        images,
    }
}

impl Scene {
    fn noisy(&self, sigma: f64, seed: u64) -> Images {
        let mut random = Random::new(seed);
        let mut images = self.images.clone();
        for q in images.iter_mut().flatten().flatten() {
            q.x += sigma * random.normal();
            q.y += sigma * random.normal();
        }
        images
    }

    fn unknown(&self) -> Vec<RigCamera> {
        let cameras = self.cameras.iter();
        cameras
            .map(|(k, lens)| match lens {
                Lens::Perspective(_) => {
                    let mut options = ExtendedCalibrationOptions::default();
                    options.base.fix_k3 = true;
                    RigCamera::Perspective {
                        image_size: (k.width, k.height),
                        options,
                    }
                }
                Lens::Fisheye(_) => RigCamera::Fisheye {
                    image_size: (k.width, k.height),
                    options: FisheyeCalibrationOptions::default(),
                },
            })
            .collect()
    }

    fn known(&self, refine: bool) -> Vec<RigCamera> {
        let cameras = self.cameras.iter();
        cameras
            .map(|&(intrinsics, lens)| RigCamera::Known {
                intrinsics,
                lens,
                refine,
            })
            .collect()
    }

    fn calibrate(&self, images: &Images, cameras: &[RigCamera]) -> RigCalibration {
        let boards = vec![self.board.clone(); self.boards.len()];
        calibrate_cameras(&boards, images, cameras, None).unwrap()
    }
}

fn coefficients(lens: &Lens) -> Vec<f64> {
    match lens {
        Lens::Perspective(lens) => lens.coefficients().to_vec(),
        Lens::Fisheye(lens) => lens.coefficients().to_vec(),
    }
}

/// The turn and shift from one pose to another, as `CameraUncertainty` counts
/// them.
fn change(from: &Pose, to: &Pose) -> Vector6<f64> {
    let turn = (to.rotation * from.rotation.inverse()).scaled_axis();
    let shift = to.translation - from.translation;
    Vector6::new(turn.x, turn.y, turn.z, shift.x, shift.y, shift.z)
}

fn sum_of_squares(scene: &Scene, found: &RigCalibration, images: &Images) -> f64 {
    let mut sum = 0.0;
    for (camera, images) in found.cameras.iter().zip(images) {
        for (board, image) in found.board_poses.iter().zip(images) {
            let (Some(board), false) = (board, image.is_empty()) else {
                continue;
            };
            let eye = (camera.intrinsics, camera.lens);
            let seen = project(&eye, &camera.pose.compose(board), &scene.board);
            sum += seen
                .iter()
                .zip(image)
                .map(|(p, q)| (p - q).norm_squared())
                .sum::<f64>();
        }
    }
    sum
}

#[test]
fn a_ring_of_unknown_cameras_is_found_from_views_of_two_each() {
    let scene = ring(5, 6);
    let found = scene.calibrate(&scene.images, &scene.unknown());
    assert!(found.rms_reprojection_error < 1e-6);
    for (found, ((k, lens), pose)) in found
        .cameras
        .iter()
        .zip(scene.cameras.iter().zip(&scene.poses))
    {
        assert!((found.intrinsics.matrix() - k.matrix()).norm() < 1e-3);
        for (found, k) in coefficients(&found.lens).iter().zip(coefficients(lens)) {
            assert!((found - k).abs() < 1e-4, "{found} {k}");
        }
        assert!(change(pose, &found.pose).norm() < 1e-6);
    }
    for (found, board) in found.board_poses.iter().zip(&scene.boards) {
        assert!(change(board, &found.unwrap()).norm() < 1e-6);
    }
    // The first camera saw the first six boards.
    let seen: Vec<bool> = found.view_errors[0].iter().map(Option::is_some).collect();
    assert_eq!(seen, (0..24).map(|view| view < 6).collect::<Vec<_>>());
}

#[test]
fn known_cameras_need_one_common_view() {
    let scene = ring(4, 1);
    let found = scene.calibrate(&scene.images, &scene.known(false));
    for (found, (camera, pose)) in found
        .cameras
        .iter()
        .zip(scene.cameras.iter().zip(&scene.poses))
    {
        assert_eq!(found.intrinsics.matrix(), camera.0.matrix());
        assert_eq!(coefficients(&found.lens), coefficients(&camera.1));
        assert!(change(pose, &found.pose).norm() < 1e-6);
        assert_eq!(found.uncertainty.intrinsics, [0.0; 4]);
    }
}

/// The result is a minimum over every parameter, and the errors are those of
/// the result.
#[test]
fn nothing_else_fits_better() {
    let scene = ring(3, 5);
    let images = scene.noisy(0.3, 5);
    let found = scene.calibrate(&images, &scene.unknown());
    let best = sum_of_squares(&scene, &found, &images);
    let points = 2 * 48 * scene.boards.len();
    assert!((found.rms_reprojection_error - (best / points as f64).sqrt()).abs() < 1e-9);

    let worse = |change: &dyn Fn(&mut RigCalibration, f64), step: f64| {
        for step in [-step, step] {
            let mut other = found.clone();
            change(&mut other, step);
            let cost = sum_of_squares(&scene, &other, &images);
            assert!(cost > best, "{step}: {cost} {best}");
        }
    };
    let moved = |pose: &Pose, axis: usize, step: f64| {
        let mut change = Vector6::zeros();
        change[axis] = step;
        let turn = UnitQuaternion::from_scaled_axis(change.fixed_rows::<3>(0).into_owned());
        Pose::from_quat_translation(
            turn * pose.rotation,
            pose.translation + change.fixed_rows::<3>(3),
        )
    };
    for camera in 0..3 {
        worse(&|rig, step| rig.cameras[camera].intrinsics.fx += step, 1e-2);
        worse(&|rig, step| rig.cameras[camera].intrinsics.cy += step, 1e-2);
        for axis in 0..if camera == 0 { 0 } else { 6 } {
            worse(
                &|rig, step| {
                    let pose = &mut rig.cameras[camera].pose;
                    *pose = moved(pose, axis, step);
                },
                1e-5,
            );
        }
    }
    for axis in 0..6 {
        worse(
            &|rig, step| rig.board_poses[7] = rig.board_poses[7].map(|p| moved(&p, axis, step)),
            1e-5,
        );
    }
}

#[test]
fn two_cameras_are_a_stereo_pair() {
    let scene = ring(2, 6);
    let images = scene.noisy(0.4, 11);
    // Two lenses of one kind, as `stereo_calibrate_lens` takes them.
    let k = scene.cameras[0].0;
    let lens = ExtendedDistortion::from(Distortion::new(-0.2, 0.06, 0.001, -0.0005, 0.0));
    let boards = vec![scene.board.clone(); 6];
    let pair = |refine| {
        let camera = RigCamera::Known {
            intrinsics: k,
            lens: lens.into(),
            refine,
        };
        let rig = calibrate_cameras(&boards, &images, &[camera; 2], None).unwrap();
        let [left, right] = [&images[0], &images[1]];
        let stereo =
            stereo_calibrate_lens(&boards, left, right, (&k, &lens), (&k, &lens), refine).unwrap();
        (rig, stereo)
    };
    for refine in [false, true] {
        let (rig, stereo) = pair(refine);
        assert!((rig.rms_reprojection_error / stereo.rms_reprojection_error - 1.0).abs() < 1e-9);
        let between = change(&stereo.relative_extrinsics, &rig.cameras[1].pose);
        assert!(between.norm() < 1e-6, "{between}");
        assert!((rig.cameras[1].intrinsics.fx - stereo.right.intrinsics.fx).abs() < 1e-2);
    }
}

/// The predicted uncertainty is how much the result scatters when the same
/// scene is seen with other noise. The noise is small, since the prediction is
/// linear: with ten times as much, ten views leave the lens and the centre of
/// the fisheye camera so vague that they scatter up to a third more.
#[test]
fn the_uncertainty_is_the_scatter_of_the_result() {
    let scene = ring(3, 5);
    let boards = vec![scene.board.clone(); scene.boards.len()];
    // One corner in twenty is wrong by up to 25 times the noise.
    let with_wrong_corners = |run| {
        let mut random = Random::new(1000 + run);
        let mut images = scene.noisy(0.02, run);
        for q in images.iter_mut().flatten().flatten() {
            if random.next() > 0.9 {
                q.x += 0.5 * random.next();
                q.y += 0.5 * random.next();
            }
        }
        images
    };
    scatter(&scene, |run| {
        scene.calibrate(&scene.noisy(0.02, run), &scene.known(true))
    });
    scatter(&scene, |run| {
        let images = scene.noisy(0.02, run);
        calibrate_cameras(&boards, &images, &scene.known(true), Some(0.03)).unwrap()
    });
    scatter(&scene, |run| {
        let images = with_wrong_corners(run);
        calibrate_cameras(&boards, &images, &scene.known(true), Some(0.05)).unwrap()
    });
}

fn scatter(scene: &Scene, calibrate: impl Fn(u64) -> RigCalibration) {
    const RUNS: usize = 150;
    let runs: Vec<RigCalibration> = (0..RUNS as u64).map(calibrate).collect();
    let n = RUNS as f64;
    for camera in 0..3 {
        let truth = &scene.cameras[camera];
        let runs = || runs.iter().map(|rig| &rig.cameras[camera]);
        // Camera parameters. 150 runs give a deviation to 6 %.
        type Value<'a> = &'a dyn Fn(&CameraIntrinsics, &Lens) -> f64;
        let scatter = |value: Value, predicted: &dyn Fn(&CameraUncertainty) -> f64| {
            let right = value(&truth.0, &truth.1);
            let off = |c: &CalibratedCamera| value(&c.intrinsics, &c.lens) - right;
            let found = (runs().map(|c| off(c).powi(2)).sum::<f64>() / n).sqrt();
            let predicted = runs().map(|c| predicted(&c.uncertainty)).sum::<f64>() / n;
            assert!((found / predicted - 1.0).abs() < 0.2, "{found} {predicted}");
        };
        scatter(&|k, _| k.fx, &|u| u.intrinsics[0]);
        scatter(&|k, _| k.fy, &|u| u.intrinsics[1]);
        scatter(&|k, _| k.cx, &|u| u.intrinsics[2]);
        scatter(&|k, _| k.cy, &|u| u.intrinsics[3]);
        scatter(&|_, lens| coefficients(lens)[0], &|u| u.lens[0]);
        let first = &runs().next().unwrap().uncertainty;
        if camera == 0 {
            assert_eq!(first.pose, Matrix6::zeros());
            assert_eq!(first.lens[4], 0.0);
            continue;
        }
        // The squared distance in units of the covariance is that of a normal
        // variable with six dimensions: 6 on average, sqrt(12 / 150) = 0.28 off.
        let distance = runs().map(|found| {
            let off = change(&scene.poses[camera], &found.pose);
            off.dot(&(found.uncertainty.pose.try_inverse().unwrap() * off))
        });
        let mean = distance.sum::<f64>() / n;
        assert!((mean - 6.0).abs() < 1.0, "{mean}");
    }
}

/// A camera whose boards are all parallel to its image, at one depth: nothing
/// tells a longer focal length from a larger distance, nor the centre from a
/// shift. What the other camera saw tells everything about that one but where
/// it is from the first.
#[test]
fn only_what_the_views_leave_open_is_infinitely_uncertain() {
    let scene = ring(2, 4);
    let k = CameraIntrinsics::new(600.0, 610.0, 320.0, 240.0, 640, 480);
    let lens = Lens::from(Distortion::none());
    let mut boards = scene.boards.clone();
    let mut images = scene.images.clone();
    images[0].iter_mut().for_each(Vec::clear);
    for i in 0..4 {
        let x = 0.03 * f64::from(i);
        let board = pose([0.0, 0.0, 0.1 * x], [x - 0.15, 0.05 - x, 1.0]);
        images[0].push(project(&(k, lens), &board, &scene.board));
        images[1].push(project(
            &scene.cameras[1],
            &scene.poses[1].compose(&board),
            &scene.board,
        ));
        boards.push(board);
    }
    let mut cameras = scene.known(true);
    cameras[0] = RigCamera::Known {
        intrinsics: k,
        lens,
        refine: true,
    };
    let found = calibrate_cameras(&vec![scene.board.clone(); 8], &images, &cameras, None).unwrap();
    let [first, second] = [0, 1].map(|i| &found.cameras[i].uncertainty);
    assert_eq!(first.intrinsics, [f64::INFINITY; 4]);
    assert!(second.intrinsics.iter().all(|&s| s < 1e-3), "{second:?}");
    assert!(second.lens.iter().all(|&s| s < 1e-3), "{second:?}");
    for i in 0..6 {
        assert_eq!(second.pose[(i, i)].is_finite(), i < 3, "{second:?}");
    }
}

/// Every option of the calibration of one camera counts in a rig, too.
#[test]
fn a_camera_starts_from_and_keeps_what_its_options_say() {
    let scene = ring(2, 1);
    // One view is enough for a camera whose options leave nothing open, here
    // of a lens with a k4 that is not refined.
    let c = [-0.2, 0.06, 0.001, -0.0005, 0.0, 0.01, 0.0, 0.0];
    let lens = ExtendedDistortion::from_slice(&c).unwrap();
    let camera = (scene.cameras[0].0, Lens::from(lens));
    let mut images = scene.images.clone();
    images[0][0] = project(&camera, &scene.boards[0], &scene.board);
    let mut options = ExtendedCalibrationOptions {
        initial: Some((camera.0, lens)),
        fix_coefficients: [true; 14],
        ..Default::default()
    };
    options.base.fix_focal_length = true;
    options.base.fix_principal_point = Some((camera.0.cx, camera.0.cy));
    let mut cameras = scene.known(false);
    cameras[0] = RigCamera::Perspective {
        image_size: (640, 480),
        options,
    };
    let found = scene.calibrate(&images, &cameras);
    assert!(found.rms_reprojection_error < 1e-6);
    assert_eq!(
        coefficients(&found.cameras[0].lens),
        coefficients(&camera.1)
    );
    assert!(change(&scene.poses[1], &found.cameras[1].pose).norm() < 1e-6);

    let scene = ring(2, 6);
    let mut cameras = scene.unknown();
    let RigCamera::Perspective { options, .. } = &mut cameras[0] else {
        unreachable!("the first camera is a perspective one");
    };
    options.fix_coefficients[1] = true;
    let found = scene.calibrate(&scene.images, &cameras);
    assert_eq!(coefficients(&found.cameras[0].lens)[1], 0.0);
    assert_eq!(found.cameras[0].uncertainty.lens[1], 0.0);
}

/// All points but one on a line fit many poses of the board, however many
/// points there are.
#[test]
fn a_line_and_one_point_do_not_place_a_board() {
    let scene = ring(3, 5);
    let mut images = scene.images.clone();
    let unseen = Point2::new(f64::NAN, f64::NAN);
    // The first row, and one point of the second.
    images[1][0][9..].fill(unseen);
    for i in 0..2 {
        images[i][1][9..].fill(unseen);
    }
    // Two points of the second row are enough.
    images[1][2][10..].fill(unseen);
    images[0][2].clear();
    for cameras in [scene.unknown(), scene.known(false)] {
        let found = scene.calibrate(&images, &cameras);
        assert!(found.rms_reprojection_error < 1e-6);
        for (found, pose) in found.cameras.iter().zip(&scene.poses) {
            assert!(change(pose, &found.pose).norm() < 1e-6);
        }
        let placed = [0, 1, 2].map(|view| found.board_poses[view].is_some());
        assert_eq!(placed, [true, false, true]);
    }
}

#[test]
fn points_that_were_not_seen_are_left_out() {
    let scene = ring(3, 6);
    let mut images = scene.images.clone();
    let unseen = Point2::new(f64::NAN, f64::NAN);
    // Half a board, two points, a line of points, and no view of camera 0 at all
    // where camera 1 sees only a line.
    images[1][0][..24].fill(unseen);
    images[1][1][2..].fill(unseen);
    images[1][2][8..].fill(unseen);
    images[0][3].clear();
    images[1][3][8..].fill(unseen);
    let found = scene.calibrate(&images, &scene.unknown());
    assert!(found.rms_reprojection_error < 1e-6);
    for (found, pose) in found.cameras.iter().zip(&scene.poses) {
        assert!(change(pose, &found.pose).norm() < 1e-6);
    }
    assert!(found.board_poses[3].is_none());
    assert!(found.view_errors[1][3].is_none());
    assert!(found.view_errors[1][1].is_some());
}

#[test]
fn wrong_corners_do_not_bend_a_robust_fit() {
    let scene = ring(3, 6);
    let mut images = scene.noisy(0.2, 1);
    for (view, image) in images[1].iter_mut().enumerate() {
        image[(7 * view) % 48].x += 15.0;
    }
    let boards = vec![scene.board.clone(); scene.boards.len()];
    let clean = scene.calibrate(&scene.noisy(0.2, 1), &scene.unknown());
    // How far the wrong corners move the camera that saw them, and the last one.
    let moved = |scale| {
        let rig = calibrate_cameras(&boards, &images, &scene.unknown(), scale).unwrap();
        let k = rig.cameras[1].intrinsics.matrix() - clean.cameras[1].intrinsics.matrix();
        let pose = change(&clean.cameras[2].pose, &rig.cameras[2].pose);
        (k.norm(), pose.norm())
    };
    let (plain, robust) = (moved(None), moved(Some(1.0)));
    assert!(
        robust.0 < 0.2 * plain.0 && robust.1 < 0.2 * plain.1,
        "{robust:?} {plain:?}"
    );
}

#[test]
fn cameras_that_cannot_be_found_are_an_error() {
    let scene = ring(4, 3);
    let boards = vec![scene.board.clone(); 9];
    let message = |images: &Images, cameras: &[RigCamera], scale| {
        let result = calibrate_cameras(&boards, images, cameras, scale);
        result.unwrap_err().to_string()
    };
    // Without the views that cameras 1 and 2 share there are two rigs.
    let mut apart = scene.images.clone();
    apart[1][3..6].iter_mut().for_each(Vec::clear);
    let error = message(&apart, &scene.known(false), None);
    assert!(error.contains("[2, 3]"), "{error}");
    let mut few = scene.images.clone();
    few[0][0].clear();
    let error = message(&few, &scene.unknown(), None);
    assert!(error.contains("camera 0 needs 3 views"), "{error}");
    let mut short = scene.images.clone();
    short[2][4].pop();
    let error = message(&short, &scene.unknown(), None);
    assert!(
        error.contains("camera 2 has 47 pixels in view 4"),
        "{error}"
    );
    let error = message(&scene.images, &scene.unknown()[..3], None);
    assert!(error.contains("3 cameras"), "{error}");
    let lines = scene.images[0][..1].iter().map(|image| {
        let mut image = image.clone();
        image[9..].fill(Point2::new(f64::NAN, f64::NAN));
        image
    });
    let one = calibrate_cameras(
        &boards[..1],
        &[lines.collect()],
        &scene.known(false)[..1],
        None,
    );
    let error = one.unwrap_err().to_string();
    assert!(error.contains("no camera saw enough"), "{error}");
    let error = calibrate_cameras(&boards, &[], &[], None).unwrap_err();
    assert!(error.to_string().contains("no cameras"), "{error}");
    let (k, lens) = scene.cameras[2];
    let flat = CameraIntrinsics { fx: 0.0, ..k };
    let vague = Lens::from(Distortion::new(f64::NAN, 0.0, 0.0, 0.0, 0.0));
    for (intrinsics, lens) in [(flat, lens), (k, vague)] {
        let mut cameras = scene.known(false);
        cameras[2] = RigCamera::Known {
            intrinsics,
            lens,
            refine: false,
        };
        let error = message(&scene.images, &cameras, None);
        assert!(error.contains("camera 2 needs finite"), "{error}");
    }
    let error = message(&scene.images, &scene.unknown(), Some(0.0));
    assert!(error.contains("outlier_scale"), "{error}");
}
