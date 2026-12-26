//! An essential matrix is only defined up to scale, so
//! `recover_pose_from_essential` must return the same pose for all of its
//! multiples. It compared the matrix as given with `[t]x R`, whose norm is
//! `sqrt(2)`, and refused every matrix with a norm below 0.94 or above 2.83.
//! `cv2.recoverPose` 5.1 returns the pose to 1e-15 for each scale below.

use cv_calib3d::{recover_pose_from_essential, triangulate_points};
use cv_core::CameraIntrinsics;
use nalgebra::{Matrix3, Matrix3x4, Point2, Point3, Rotation3, Vector3};

struct Lcg(u64);
impl Lcg {
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        lo + (hi - lo) * (self.0 >> 33) as f64 / (1u64 << 31) as f64
    }
}

struct Scene {
    k: CameraIntrinsics,
    r: Matrix3<f64>,
    t: Vector3<f64>,
    points: Vec<Point3<f64>>,
    first: Vec<Point2<f64>>,
    second: Vec<Point2<f64>>,
}

/// `n` points three to six units in front of two cameras, and their pixels.
fn scene(n: usize) -> Scene {
    let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
    let r = Rotation3::new(Vector3::new(0.1, -0.2, 0.05)).into_inner();
    let t = Vector3::new(-0.8, 0.6, 0.0);
    let mut rng = Lcg(3);
    let points: Vec<_> = (0..n)
        .map(|_| {
            Point3::new(
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
                rng.range(3.0, 6.0),
            )
        })
        .collect();
    let pixel = |p: Vector3<f64>| Point2::new(500.0 * p.x / p.z + 320.0, 500.0 * p.y / p.z + 240.0);
    Scene {
        first: points.iter().map(|p| pixel(p.coords)).collect(),
        second: points.iter().map(|p| pixel(r * p.coords + t)).collect(),
        k,
        r,
        t,
        points,
    }
}

#[test]
fn every_scale_of_the_essential_matrix_gives_the_pose() {
    let s = scene(40);
    let e = s.t.cross_matrix() * s.r;
    let scales = [
        1e-160,
        1e-3,
        0.1,
        0.5,
        0.66,
        1.0,
        2.1,
        3.0,
        10.0,
        100.0,
        -10.0,
        1e160,
        1.0 / e[(2, 2)],
    ];
    for scale in scales {
        let pose = recover_pose_from_essential(&(scale * e), &s.first, &s.second, &s.k)
            .unwrap_or_else(|error| panic!("scale {scale}: {error}"));
        assert!(
            (pose.rotation_matrix() - s.r).norm() < 1e-9,
            "scale {scale}"
        );
        assert!((pose.translation - s.t).norm() < 1e-9, "scale {scale}");
    }
}

/// A product `K^T F K` of an estimated `F` has two unequal singular values, and
/// a camera with wrong matches still has most points in front of it.
#[test]
fn an_inexact_essential_matrix_and_wrong_matches_still_give_the_pose() {
    let mut s = scene(100);
    let mut rng = Lcg(8);
    for pixel in &mut s.second[..30] {
        *pixel = Point2::new(rng.range(0.0, 640.0), rng.range(0.0, 480.0));
    }
    let noise = Matrix3::from_fn(|_, _| rng.range(-0.005, 0.005));
    let e = 40.0 * (s.t.cross_matrix() * s.r + noise);
    let pose = recover_pose_from_essential(&e, &s.first, &s.second, &s.k).unwrap();
    assert!((pose.rotation_matrix() - s.r).norm() < 0.03);
    assert!((pose.translation - s.t).norm() < 0.03);
}

/// `svd` does not return on a NaN. The zero matrix, a matrix of rank one and
/// the identity have no decomposition into a rotation and a translation.
#[test]
fn matrices_that_are_not_essential_are_refused() {
    let s = scene(40);
    let refused = [
        Matrix3::repeat(f64::NAN),
        Matrix3::repeat(f64::INFINITY),
        Matrix3::zeros(),
        Matrix3::from_diagonal(&Vector3::new(0.7, 0.0, 0.0)),
        0.7 * Matrix3::identity(),
    ];
    for e in refused {
        assert!(
            recover_pose_from_essential(&e, &s.first, &s.second, &s.k).is_err(),
            "{e}"
        );
    }
}

/// Large inputs are split over the threads. Each point must be the one that a
/// call of its own returns, bit by bit, and the scene point.
#[test]
fn many_points_are_triangulated_like_one_at_a_time() {
    let s = scene(5000);
    let p1 = Matrix3x4::identity();
    let mut p2 = Matrix3x4::zeros();
    p2.fixed_view_mut::<3, 3>(0, 0).copy_from(&s.r);
    p2.set_column(3, &s.t);
    let k = Matrix3::new(500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0, 0.0, 1.0);
    let (p1, p2) = (k * p1, k * p2);
    let all = triangulate_points(&p1, &p2, &s.first, &s.second).unwrap();
    assert_eq!(all.len(), s.points.len());
    for (i, point) in all.iter().enumerate() {
        let one = triangulate_points(&p1, &p2, &s.first[i..=i], &s.second[i..=i]).unwrap();
        assert_eq!(*point, one[0], "point {i}");
        assert!((point - s.points[i]).norm() < 1e-9, "point {i}");
    }
    let e = s.t.cross_matrix() * s.r;
    let pose = recover_pose_from_essential(&e, &s.first, &s.second, &s.k).unwrap();
    assert!((pose.translation - s.t).norm() < 1e-9);
}
