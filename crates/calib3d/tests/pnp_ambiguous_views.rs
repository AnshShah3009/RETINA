//! Pose estimation where the start of the refinement decides the outcome:
//! small or flat targets far away, points on a line, and matches that agree on
//! nothing.
//!
//! A target that is small against its distance has two minima of the
//! reprojection error, one for each direction of its tilt. The solvers refined
//! only the pose they found first, and stopped after 20 steps. The expected
//! values come from `cv2.solvePnPRefineLM` 5.1, started at the true pose.

use cv_calib3d::{
    ScoreMethod, UsacOptions, project_points, solve_pnp_dlt, solve_pnp_lens, solve_pnp_ransac,
    solve_pnp_refine, solve_pnp_usac,
};
use cv_core::{CameraIntrinsics, Distortion, Pose};
use nalgebra::{Matrix3, Point2, Point3, Rotation3, Vector3};

fn camera() -> CameraIntrinsics {
    CameraIntrinsics::new(800.0, 800.0, 320.0, 240.0, 640, 480)
}

struct Lcg(u64);
impl Lcg {
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        lo + (hi - lo) * (self.0 >> 33) as f64 / (1u64 << 31) as f64
    }
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.range(-0.5, 0.5)).sum()
    }
    /// A random rotation, and a place at `depth` close to the optical axis.
    fn pose(&mut self, depth: f64) -> Pose {
        let q = nalgebra::Vector4::from_fn(|_, _| self.normal());
        let q = nalgebra::UnitQuaternion::from_quaternion(q.into());
        let side = 0.15 * depth;
        let t = Vector3::new(self.range(-side, side), self.range(-side, side), depth);
        Pose::new(q.to_rotation_matrix().into_inner(), t)
    }
}

fn rms(pose: &Pose, object: &[Point3<f64>], image: &[Point2<f64>]) -> f64 {
    let sum: f64 = object
        .iter()
        .zip(image)
        .map(|(p, q)| {
            let c = pose.rotation * p.coords + pose.translation;
            if c.z <= 0.0 {
                return f64::INFINITY;
            }
            (800.0 * c.x / c.z + 320.0 - q.x).powi(2) + (800.0 * c.y / c.z + 240.0 - q.y).powi(2)
        })
        .sum();
    (sum / object.len() as f64).sqrt()
}

fn board(columns: usize, rows: usize, square: f64) -> Vec<Point3<f64>> {
    (0..columns * rows)
        .map(|i| {
            let x = (i / rows) as f64 - 0.5 * (columns - 1) as f64;
            let y = (i % rows) as f64 - 0.5 * (rows - 1) as f64;
            Point3::new(x * square, y * square, 0.0)
        })
        .collect()
}

type Solver = fn(&[Point3<f64>], &[Point2<f64>]) -> Pose;

const SOLVERS: [(&str, Solver); 4] = [
    ("solve_pnp_lens", |object, image| {
        solve_pnp_lens(object, image, &camera(), &Distortion::none()).unwrap()
    }),
    ("solve_pnp_ransac", |object, image| {
        let (pose, inliers) = solve_pnp_ransac(object, image, &camera(), None, 3.0, 100).unwrap();
        check_inliers(&pose, object, image, &inliers);
        pose
    }),
    ("solve_pnp_usac", |object, image| {
        usac(object, image, ScoreMethod::Msac)
    }),
    ("solve_pnp_usac, MAGSAC", |object, image| {
        usac(object, image, ScoreMethod::Magsac)
    }),
];

fn usac(object: &[Point3<f64>], image: &[Point2<f64>], scoring: ScoreMethod) -> Pose {
    let options = UsacOptions {
        scoring,
        ..UsacOptions::new(3.0)
    };
    let fit = solve_pnp_usac(object, image, &camera(), &Distortion::none(), &options).unwrap();
    check_inliers(&fit.model, object, image, &fit.mask);
    fit.model
}

/// The inliers are those of the pose that comes with them.
fn check_inliers(pose: &Pose, object: &[Point3<f64>], image: &[Point2<f64>], inliers: &[bool]) {
    for (i, inlier) in inliers.iter().enumerate() {
        let error = rms(pose, &object[i..=i], &image[i..=i]);
        assert_eq!(error <= 3.0, *inlier, "point {i}: {error} px");
    }
}

/// `count` noisy views at `depth`, and how many of them each solver ends more
/// than 2 % above the error of the best pose near the truth.
fn missed(
    count: usize,
    depth: f64,
    noise: f64,
    object: impl Fn(&mut Lcg) -> Vec<Point3<f64>>,
) -> [usize; 4] {
    let mut rng = Lcg(1);
    let mut missed = [0; 4];
    for _ in 0..count {
        let object = object(&mut rng);
        let truth = rng.pose(depth);
        let mut image = project_points(&object, &camera(), &truth).unwrap();
        for p in &mut image {
            *p += nalgebra::Vector2::new(rng.normal(), rng.normal()) * noise;
        }
        let best = solve_pnp_refine(&truth, &object, &image, &camera(), None, 500).unwrap();
        let limit = 1.02 * rms(&best, &object, &image);
        for (missed, (_, solve)) in missed.iter_mut().zip(SOLVERS) {
            *missed += usize::from(rms(&solve(&object, &image), &object, &image) > limit);
        }
    }
    missed
}

/// Before: 223 of 300 boards at the better minimum with `solve_pnp_usac`.
#[test]
fn a_board_far_away_gets_the_better_of_its_two_tilts() {
    let missed = missed(300, 3.0, 0.3, |_| board(7, 5, 0.03));
    assert!(missed.iter().all(|&m| m <= 3), "missed {missed:?} of 300");
}

#[test]
fn a_small_board_gets_the_better_of_its_two_tilts() {
    let missed = missed(500, 5.0, 0.3, |_| board(4, 3, 0.05));
    assert!(missed.iter().all(|&m| m <= 5), "missed {missed:?} of 500");
}

#[test]
fn a_square_marker_gets_the_better_of_its_two_tilts() {
    let missed = missed(500, 2.0, 0.3, |_| board(2, 2, 0.1));
    assert!(missed.iter().all(|&m| m <= 5), "missed {missed:?} of 500");
}

/// Eight points in a cube, 30 times as far away as the cube is wide.
#[test]
fn a_few_points_far_away_get_the_best_pose() {
    let missed = missed(1000, 60.0, 0.5, |rng| {
        (0..8)
            .map(|_| Point3::from_slice(&[0; 3].map(|_| rng.range(-1.0, 1.0))))
            .collect()
    });
    assert!(missed.iter().all(|&m| m <= 5), "missed {missed:?} of 1000");
}

/// Where the origin of the object points lies must not matter, but the
/// refinement turned the points about it, and hardly got anywhere with a board
/// 50 units from it.
#[test]
fn a_board_far_from_its_origin_gets_the_best_pose() {
    let away = Vector3::new(50.0, 20.0, -10.0);
    let object: Vec<_> = board(7, 5, 0.03).iter().map(|p| p + away).collect();
    let mut rng = Lcg(1);
    let mut missed = [0; 4];
    for _ in 0..300 {
        let mut truth = rng.pose(3.0);
        truth.translation -= truth.rotation * away;
        let mut image = project_points(&object, &camera(), &truth).unwrap();
        for p in &mut image {
            *p += nalgebra::Vector2::new(rng.normal(), rng.normal()) * 0.3;
        }
        // The same view with the origin in the board.
        let near = board(7, 5, 0.03);
        let start = Pose::new(
            truth.rotation_matrix(),
            truth.rotation * away + truth.translation,
        );
        let best = solve_pnp_refine(&start, &near, &image, &camera(), None, 500).unwrap();
        let limit = 1.02 * rms(&best, &near, &image);
        for (missed, (_, solve)) in missed.iter_mut().zip(SOLVERS) {
            *missed += usize::from(rms(&solve(&object, &image), &object, &image) > limit);
        }
    }
    assert!(missed.iter().all(|&m| m <= 3), "missed {missed:?} of 300");
}

fn points3<const N: usize>(p: [[f64; 3]; N]) -> Vec<Point3<f64>> {
    p.map(Point3::from).to_vec()
}

fn points2<const N: usize>(p: [[f64; 2]; N]) -> Vec<Point2<f64>> {
    p.map(Point2::from).to_vec()
}

fn assert_pose(name: &str, pose: &Pose, rotation: [f64; 3], translation: [f64; 3]) {
    let expected = Rotation3::new(Vector3::from(rotation)).into_inner();
    let off = (pose.rotation_matrix() - expected).norm();
    assert!(off < 2e-3, "{name}: rotation off by {off}");
    let off = (pose.translation - Vector3::from(translation)).norm();
    assert!(off < 2e-3 * translation[2], "{name}: place off by {off}");
}

/// The other tilt has an error of 0.632 px and all points as inliers.
#[test]
fn the_tilt_of_a_board_from_opencv() {
    let object = board(4, 3, 0.05);
    let image = points2([
        [300.0, 134.7],
        [304.8, 147.0],
        [309.0, 159.2],
        [301.3, 134.2],
        [305.5, 146.2],
        [310.3, 158.2],
        [301.7, 133.5],
        [306.2, 145.8],
        [311.0, 158.1],
        [302.5, 131.7],
        [308.0, 144.5],
        [312.6, 158.0],
    ]);
    for (name, solve) in SOLVERS {
        let pose = solve(&object, &image);
        let error = rms(&pose, &object, &image);
        assert!((error - 0.380).abs() < 1e-3, "{name}: {error} px");
        assert_pose(
            name,
            &pose,
            [0.3447, 1.4711, -0.2216],
            [-0.0528, -0.3565, 3.0323],
        );
    }
}

/// The refinement needs more than 20 steps from the pose of EPnP, and returned
/// one with an error of 4.6 px.
#[test]
fn the_refinement_goes_on_until_it_has_converged() {
    let object = points3([
        [0.022, 0.506, -0.704],
        [0.639, 0.367, 0.574],
        [-0.617, 0.605, -0.617],
        [-0.837, 0.71, 0.723],
        [0.753, -0.056, -0.452],
        [-0.986, 0.291, 0.44],
        [0.671, -0.436, -0.57],
        [0.279, 0.61, 0.927],
    ]);
    let image = points2([
        [315.8, 243.1],
        [331.5, 234.7],
        [314.4, 245.1],
        [330.2, 239.1],
        [317.6, 234.7],
        [324.6, 236.0],
        [314.6, 230.3],
        [336.4, 236.9],
    ]);
    for (name, solve) in SOLVERS {
        let pose = solve(&object, &image);
        let error = rms(&pose, &object, &image);
        assert!((error - 0.4605).abs() < 1e-3, "{name}: {error} px");
        assert_pose(
            name,
            &pose,
            [0.2834, 1.2933, -0.2967],
            [0.0846, -0.4744, 60.2258],
        );
    }
}

/// The turn about the line is open, so no pose is right.
#[test]
fn points_on_a_line_are_refused() {
    let turn = Rotation3::new(Vector3::new(0.3, 0.2, 0.1));
    let pose = Pose::new(Matrix3::identity(), Vector3::new(0.0, 0.0, 5.0));
    for size in [1e-4, 1.0, 1e4] {
        let object: Vec<_> = (0..8)
            .map(|i| turn * Point3::new(size * (i as f64 / 3.5 - 1.0), 0.0, 0.0))
            .collect();
        let pose = Pose::new(pose.rotation_matrix(), pose.translation * size);
        let image = project_points(&object, &camera(), &pose).unwrap();
        let (k, lens) = (camera(), Distortion::none());
        assert!(solve_pnp_lens(&object, &image, &k, &lens).is_err());
        assert!(solve_pnp_dlt(&object, &image, &k).is_err());
        assert!(solve_pnp_ransac(&object, &image, &k, None, 3.0, 100).is_err());
        assert!(solve_pnp_usac(&object, &image, &k, &lens, &UsacOptions::new(3.0)).is_err());
    }
}

/// The unit of the object points must not decide how a flat target is solved.
#[test]
fn a_tiny_flat_target_is_solved_as_a_plane() {
    for unit in [1e-9, 1e-6, 1.0, 1e6] {
        let object = board(4, 3, 0.05 * unit);
        let truth = Pose::new(
            Rotation3::new(Vector3::new(0.4, -0.3, 0.2)).into_inner(),
            Vector3::new(0.02, 0.01, 0.6) * unit,
        );
        let image = project_points(&object, &camera(), &truth).unwrap();
        let pose = solve_pnp_dlt(&object, &image, &camera()).unwrap();
        assert!(
            (pose.translation - truth.translation).norm() < 1e-6 * unit,
            "unit {unit}"
        );
    }
}

/// A pose from three points always fits these three, so three inliers mean that
/// no other match agrees. `cv2.solvePnPRansac` returns `False` for this input.
#[test]
fn matches_without_a_common_pose_are_refused() {
    let object = points3([
        [0.3, -0.5, -0.9],
        [-1.0, 0.6, 0.8],
        [0.2, 0.5, 0.1],
        [0.9, 0.6, -1.0],
        [0.7, -0.9, 0.5],
        [-0.6, 0.7, 0.1],
        [-0.4, -0.2, -0.9],
        [-0.8, 0.3, 0.3],
    ]);
    let image = points2([
        [394.0, 184.0],
        [638.0, 471.0],
        [439.0, 312.0],
        [441.0, 187.0],
        [86.0, 346.0],
        [336.0, 149.0],
        [311.0, 427.0],
        [598.0, 172.0],
    ]);
    let (k, lens) = (camera(), Distortion::none());
    let options = UsacOptions::new(3.0);
    assert!(solve_pnp_usac(&object, &image, &k, &lens, &options).is_err());
    assert!(solve_pnp_ransac(&object, &image, &k, None, 3.0, 500).is_err());
}

/// Four good matches among wrong ones are enough, and so are four alone.
#[test]
fn four_matches_with_a_common_pose_are_accepted() {
    let object = points3([
        [0.3, -0.5, -0.9],
        [-1.0, 0.6, 0.8],
        [0.2, 0.5, 0.1],
        [0.9, 0.6, -1.0],
        [0.7, -0.9, 0.5],
        [-0.6, 0.7, 0.1],
    ]);
    let truth = Pose::new(
        Rotation3::new(Vector3::new(0.3, -0.2, 0.5)).into_inner(),
        Vector3::new(0.1, 0.2, 5.0),
    );
    let mut image = project_points(&object, &camera(), &truth).unwrap();
    image[1].x += 90.0;
    image[4].y -= 70.0;
    let (k, lens) = (camera(), Distortion::none());
    let options = UsacOptions::new(1.0);
    let fit = solve_pnp_usac(&object, &image, &k, &lens, &options).unwrap();
    assert_eq!(fit.mask, [true, false, true, true, false, true]);
    assert!((fit.model.translation - truth.translation).norm() < 1e-6);
    let (pose, inliers) = solve_pnp_ransac(&object, &image, &k, None, 1.0, 500).unwrap();
    assert_eq!(inliers, fit.mask);
    assert!((pose.translation - truth.translation).norm() < 1e-6);
    let four = [0, 2, 3, 5];
    let (object, image) = (four.map(|i| object[i]), four.map(|i| image[i]));
    let fit = solve_pnp_usac(&object, &image, &k, &lens, &options).unwrap();
    assert!((fit.model.translation - truth.translation).norm() < 1e-6);
}
