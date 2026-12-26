//! `PnpSolver::estimate_p3p` must find the true pose from symmetric views too.
//!
//! When the camera looks at an isosceles triangle from its plane of symmetry,
//! two solutions share one of the two distance ratios. The quartic for this
//! ratio then has a double root and the formula for the other ratio is 0 / 0,
//! so the solver dropped both, and the true pose with them: three corners of a
//! square seen from above its centre had no solution at all, where
//! `cv2.solveP3P` 5.1 finds the pose.

use cv_calib3d::pnp::PnpSolver;
use cv_core::{CameraIntrinsics, Distortion, PinholeModel, Pose};
use nalgebra::{Matrix3, Rotation3, Vector3};

const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

struct Lcg(u64);
impl Lcg {
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        lo + (hi - lo) * (self.0 >> 33) as f64 / (1u64 << 31) as f64
    }
    fn vector(&mut self, size: f64) -> Vector3<f64> {
        Vector3::from_fn(|_, _| self.range(-size, size))
    }
}

fn model() -> PinholeModel {
    PinholeModel::new(
        CameraIntrinsics::new(800.0, 800.0, 320.0, 240.0, 640, 480),
        Distortion::none(),
    )
}

/// All poses for the exact image of `object`. Each must be a rotation that puts
/// the points in front of the camera and on their pixels.
fn solve(object: &[Vector3<f64>; 3], truth: &Pose) -> Vec<Pose> {
    let pixel = |pose: &Pose, p: &Vector3<f64>| {
        let c = pose.rotation * p + pose.translation;
        assert!(c.z > 0.0, "a point is behind the camera");
        [800.0 * c.x / c.z + 320.0, 800.0 * c.y / c.z + 240.0]
    };
    let image = object.map(|p| pixel(truth, &p));
    let poses = PnpSolver::estimate_p3p(object, &image, &model()).unwrap();
    assert!(poses.len() <= 4);
    for pose in &poses {
        let r = pose.rotation_matrix();
        assert!((r.transpose() * r - Matrix3::identity()).norm() < 1e-9);
        assert!((r.determinant() - 1.0).abs() < 1e-9);
        for (p, q) in object.iter().zip(&image) {
            let [x, y] = pixel(pose, p);
            assert!((x - q[0]).hypot(y - q[1]) < 1e-6);
        }
    }
    poses
}

/// Distance of the nearest solution to the true pose.
fn error(object: &[Vector3<f64>; 3], truth: &Pose) -> f64 {
    solve(object, truth)
        .iter()
        .map(|pose| {
            (pose.rotation_matrix() - truth.rotation_matrix()).norm()
                + (pose.translation - truth.translation).norm() / truth.translation.norm()
        })
        .fold(f64::INFINITY, f64::min)
}

#[test]
fn a_camera_in_the_symmetry_plane_of_the_triangle_finds_its_pose() {
    let h = 0.75_f64.sqrt();
    let ahead = Pose::new(Matrix3::identity(), Vector3::new(0.0, 0.0, 2.0));
    let tilted = Pose::new(
        Rotation3::new(Vector3::new(0.4, 0.0, 0.0)).into_inner(),
        Vector3::new(0.0, 0.2, 3.0),
    );
    let corners = [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]];
    let equilateral = [[0.0, 1.0], [-h, -0.5], [h, -0.5]];
    let isosceles = [[0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]];
    for (name, triangle, pose) in [
        ("corners of a square", corners, ahead),
        ("equilateral", equilateral, ahead),
        ("equilateral, tilted", equilateral, tilted),
        ("isosceles", isosceles, ahead),
        ("isosceles, tilted", isosceles, tilted),
    ] {
        for order in ORDERS {
            let object = order.map(|i| Vector3::new(triangle[i][0], triangle[i][1], 0.0));
            let error = error(&object, &pose);
            assert!(error < 1e-6, "{name}, order {order:?}: {error}");
        }
    }
}

/// Close to the symmetry, down to rounding, nothing gets lost either.
#[test]
fn a_nearly_symmetric_view_finds_its_pose() {
    let mut rng = Lcg(5);
    for exponent in 1..=17 {
        let off = 10f64.powi(-exponent);
        for _ in 0..50 {
            let object = [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]]
                .map(|p| Vector3::new(p[0], p[1], 0.0) + rng.vector(off));
            let pose = Pose::new(
                Rotation3::new(rng.vector(off)).into_inner(),
                Vector3::new(0.0, 0.0, 2.0) + rng.vector(off),
            );
            let error = error(&object, &pose);
            assert!(error < 1e-6, "off by {off}: {error}");
        }
    }
}

/// Every triangle of a 7 x 5 board that is seen straight on; 7 % had no true
/// pose here. `cv2.solveP3P` 5.1 misses 277 of the 6176 by more than 1e-3 with
/// `SOLVEPNP_P3P`, and 430 with `SOLVEPNP_AP3P`.
#[test]
fn every_triangle_of_a_board_seen_straight_on_finds_the_pose() {
    let corner = |i: usize| Vector3::new((i % 7) as f64 - 3.0, (i / 7) as f64 - 2.0, 0.0);
    let pose = Pose::new(Matrix3::identity(), Vector3::new(0.0, 0.0, 15.0));
    let (mut solved, mut lost) = (0, Vec::new());
    for a in 0..35 {
        for b in 0..a {
            for c in 0..b {
                let object = [corner(a), corner(b), corner(c)];
                let area = (object[1] - object[0]).cross(&(object[2] - object[0]));
                if area.norm() < 0.5 {
                    continue;
                }
                let error = error(&object, &pose);
                // Where the camera stands over the circumcircle of the
                // triangle, two solutions coincide, and the pose is only as
                // good as the square root of the rounding errors. Over three
                // places of this circle there are three (the second derivative
                // along the null vector of the equations is zero too), which
                // leaves the cube root of 1e-15.
                if error < 5e-5 {
                    solved += 1;
                } else {
                    lost.push(([a, b, c], error));
                }
            }
        }
    }
    assert!(
        lost.is_empty(),
        "{} lost, {solved} solved: {lost:?}",
        lost.len()
    );
}

/// General triangles, near and as far as a thousand times their size.
/// `cv2.solveP3P` 5.1 finds the pose of all such views too.
#[test]
fn random_triangles_find_the_pose() {
    let mut rng = Lcg(11);
    for depth in [3.0, 5.0, 60.0, 1000.0] {
        let mut lost = 0;
        for _ in 0..3000 {
            let object = [0; 3].map(|_| rng.vector(1.0));
            let pose = Pose::new(
                Rotation3::new(rng.vector(2.0)).into_inner(),
                Vector3::new(rng.range(-0.5, 0.5), rng.range(-0.5, 0.5), depth),
            );
            lost += usize::from(error(&object, &pose) > 1e-6 * depth);
        }
        assert_eq!(lost, 0, "depth {depth}, of 3000");
    }
}

/// Two points close together leave the pose well defined, but the equation of
/// their distance is almost lost next to the other two. `cv2.solveP3P` 5.1 loses
/// 4 of 20000 poses with `SOLVEPNP_P3P` at a side of 1e-3, and `SOLVEPNP_AP3P`
/// none.
#[test]
fn a_triangle_with_a_short_side_finds_its_pose() {
    let mut rng = Lcg(17);
    for short in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5] {
        for order in ORDERS {
            let mut lost = 0;
            for _ in 0..2000 {
                let (p, q) = (rng.vector(1.0), rng.vector(1.0));
                // Away from the line `p q`, or no pose could be told.
                let across = (p - q).cross(&rng.vector(1.0)).normalize();
                let corners = [p, p + (across + rng.vector(0.5)) * short, q];
                let object = order.map(|i| corners[i]);
                let pose = Pose::new(
                    Rotation3::new(rng.vector(2.0)).into_inner(),
                    Vector3::new(0.1, -0.2, 4.0),
                );
                lost += usize::from(error(&object, &pose) > 1e-3);
            }
            assert_eq!(lost, 0, "side {short}, order {order:?}, of 2000");
        }
    }
}

#[test]
fn points_on_a_line_are_refused() {
    let line = [-1.0, 0.25, 1.0].map(|s| Vector3::new(0.9, 0.3, -0.2) * s);
    let image = line.map(|p| {
        let z = p.z + 5.0;
        [800.0 * p.x / z + 320.0, 800.0 * p.y / z + 240.0]
    });
    assert!(PnpSolver::estimate_p3p(&line, &image, &model()).is_err());
}

#[test]
fn three_equal_pixels_have_no_pose() {
    let object = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].map(Vector3::from);
    for pixel in [[320.0, 240.0], [17.5, 400.0]] {
        let poses = PnpSolver::estimate_p3p(&object, &[pixel; 3], &model()).unwrap();
        assert!(poses.is_empty());
    }
}
