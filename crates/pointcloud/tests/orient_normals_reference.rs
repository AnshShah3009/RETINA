//! `orient_normals` against Open3D's `orient_normals_consistent_tangent_plane`
//! and OpenCV 5.1's `orientNormalsConsistent`.
//!
//! It walked the neighbour graph depth-first in search order, so orientation
//! crossed an edge of a cube wherever the walk happened to reach it, instead of
//! through the most parallel neighbours.
//!
//! References: Open3D 0.20.0 and OpenCV 5.1.0 on the same clouds, normals from
//! `KDTreeSearchParamKNN(12)`, `k = 12`. The clouds come from SplitMix64, so
//! the Python side is `u = ((z ^ z >> 31) >> 11) * 2**-53` with the usual
//! constants, then the formulas in `cube` and `torus` below. Normals on the
//! wrong side, both libraries alike:
//!
//! | cloud, 2500 points | seed 1 | 2 | 3 | 4 | 5 |
//! |---|---|---|---|---|---|
//! | cube | 0 | 2 | 0 | 0 | 1 |
//! | torus | 0 | 0 | 0 | 0 | 0 |
//!
//! With `k = 15`, cubes 1 to 8 give 0, 2, 0, 0, 1, 0, 0, 3 in both. The
//! depth-first walk left 1438, 1604 and 1491 of the 2500 normals of cubes 2, 4
//! and 7 on the wrong side.

use cv_core::PointCloud;
use cv_pointcloud::{estimate_normals, orient_normals, orient_normals_to_viewpoint};
use nalgebra::{Point3, Vector3};

struct SplitMix(u64);

impl SplitMix {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 * 2f64.powi(-53)
    }
}

type Cloud = (Vec<Point3<f32>>, Vec<Vector3<f32>>);

/// Points on the faces of `[-1, 1]^3` with their outward normals.
fn cube(n: usize, seed: u64) -> Cloud {
    let mut r = SplitMix(seed);
    (0..n)
        .map(|_| {
            let face = (r.unit() * 6.0) as usize;
            let a = 2.0 * r.unit() - 1.0;
            let b = 2.0 * r.unit() - 1.0;
            let side = if face.is_multiple_of(2) { 1.0 } else { -1.0 };
            let axis = face / 2;
            let (mut p, mut q) = (Point3::origin(), Vector3::zeros());
            p[axis] = side as f32;
            p[(axis + 1) % 3] = a as f32;
            p[(axis + 2) % 3] = b as f32;
            q[axis] = side as f32;
            (p, q)
        })
        .unzip()
}

/// Points on a torus around `z` (radii 1 and 0.35) with their outward normals.
fn torus(n: usize, seed: u64) -> Cloud {
    let mut r = SplitMix(seed);
    (0..n)
        .map(|_| {
            let u = std::f64::consts::TAU * r.unit();
            let v = std::f64::consts::TAU * r.unit();
            let ring = 1.0 + 0.35 * v.cos();
            (
                Point3::new(
                    (ring * u.cos()) as f32,
                    (ring * u.sin()) as f32,
                    (0.35 * v.sin()) as f32,
                ),
                Vector3::new(
                    (v.cos() * u.cos()) as f32,
                    (v.cos() * u.sin()) as f32,
                    v.sin() as f32,
                ),
            )
        })
        .unzip()
}

/// Estimates normals, scrambles their signs, orients them and counts how many
/// point against the true outward normal.
fn wrong_side((points, truth): &Cloud, k: usize) -> usize {
    let mut pc = PointCloud::new(points.clone());
    estimate_normals(&mut pc, 12);
    let mut signs = SplitMix(99);
    for n in pc.normals.as_mut().unwrap() {
        if signs.unit() < 0.5 {
            *n = -*n;
        }
    }
    orient_normals(&mut pc, k);
    let normals = pc.normals.unwrap();
    normals
        .iter()
        .zip(truth)
        .filter(|(n, t)| n.dot(t) < 0.0)
        .count()
}

#[test]
fn cube_matches_open3d_and_opencv() {
    let wrong: Vec<usize> = (1..=5).map(|s| wrong_side(&cube(2500, s), 12)).collect();
    assert_eq!(wrong, [0, 2, 0, 0, 1]);
    let wrong: Vec<usize> = (1..=8).map(|s| wrong_side(&cube(2500, s), 15)).collect();
    assert_eq!(wrong, [0, 2, 0, 0, 1, 0, 0, 3]);
}

#[test]
fn torus_matches_open3d_and_opencv() {
    let wrong: Vec<usize> = (1..=5).map(|s| wrong_side(&torus(2500, s), 12)).collect();
    assert_eq!(wrong, [0; 5]);
}

/// Two bodies that no neighbour edge joins are each oriented outward. OpenCV
/// turns every normal away from the common centroid here, and Open3D joins the
/// bodies by one long edge.
#[test]
fn separate_bodies_are_oriented_one_by_one() {
    let (mut points, mut truth) = torus(1200, 3);
    let (more, more_truth) = torus(1200, 4);
    points.extend(more.iter().map(|p| p + Vector3::new(0.0, 0.0, 10.0)));
    truth.extend(more_truth);
    assert_eq!(wrong_side(&(points, truth), 12), 0);
}

/// Only signs change: lengths and axes stay as they came in.
#[test]
fn only_the_sign_changes() {
    let (points, truth) = cube(300, 11);
    let given: Vec<_> = truth
        .iter()
        .enumerate()
        .map(|(i, n)| n * if i % 3 == 0 { -2.5 } else { 0.5 })
        .collect();
    let mut pc = PointCloud::new(points).with_normals(given.clone()).unwrap();
    orient_normals(&mut pc, 12);
    for (a, b) in pc.normals.unwrap().iter().zip(&given) {
        assert!(*a == *b || *a == -*b, "{a:?} from {b:?}");
    }
}

#[test]
fn unusable_normals_do_not_carry_orientation() {
    let points: Vec<_> = (0..9).map(|i| Point3::new(i as f32, 0.0, 0.0)).collect();
    let mut normals: Vec<_> = (0..9)
        .map(|i| Vector3::z() * if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    normals[4] = Vector3::zeros();
    normals[6] = Vector3::new(f32::NAN, 0.0, 1.0);
    let mut pc = PointCloud::new(points).with_normals(normals).unwrap();
    orient_normals(&mut pc, 4);
    let got = pc.normals.unwrap();
    assert_eq!(got[4], Vector3::zeros());
    assert!(got[6].x.is_nan());
    for i in [0, 1, 2, 3, 5, 7, 8] {
        assert_eq!(got[i], Vector3::z(), "point {i}");
    }
}

#[test]
fn small_or_mismatched_clouds_are_left_alone() {
    let mut empty = PointCloud::new(Vec::new());
    empty.normals = Some(Vec::new());
    orient_normals(&mut empty, 5);
    assert_eq!(empty.normals, Some(Vec::new()));

    // One point: its normal is turned to +Z, like the seed of any other cloud.
    let mut one = PointCloud::new(vec![Point3::origin()]);
    one.normals = Some(vec![Vector3::new(0.6, 0.0, -0.8)]);
    orient_normals(&mut one, 5);
    assert_eq!(one.normals, Some(vec![Vector3::new(-0.6, 0.0, 0.8)]));

    // Fewer normals than points used to index out of bounds.
    let (points, _) = cube(50, 1);
    let mut short = PointCloud::new(points);
    short.normals = Some(vec![Vector3::x(); 3]);
    orient_normals(&mut short, 5);
    assert_eq!(short.normals, Some(vec![Vector3::x(); 3]));
}

/// OpenCV 5.1.0, `cv2.orientNormals(points, normals, (0.5, -2, 3))`.
#[test]
fn viewpoint_matches_opencv() {
    let points = vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 2.0, 5.0),
        Point3::new(-4.0, 1.0, 3.0),
        Point3::new(0.5, -2.0, 3.0),
        Point3::new(0.0, -2.0, 3.0),
    ];
    let normals = vec![
        Vector3::new(0.0, 0.0, -1.0),
        Vector3::new(0.0, 0.6, -0.8),
        Vector3::new(0.6, 0.8, 0.0),
        Vector3::new(0.0, 1.0, 0.0),
        Vector3::new(0.0, 1.0, 0.0),
    ];
    let mut pc = PointCloud::new(points).with_normals(normals).unwrap();
    orient_normals_to_viewpoint(&mut pc, &Point3::new(0.5, -2.0, 3.0)).unwrap();
    let want = [
        [0.0, 0.0, 1.0],
        [0.0, -0.6, 0.8],
        [0.6, 0.8, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    assert_eq!(pc.normals.unwrap(), want.map(Vector3::from));
}

#[test]
fn viewpoint_rejects_what_it_cannot_orient() {
    let eye = Point3::new(0.0, 0.0, 1.0);
    let mut none = PointCloud::new(vec![Point3::origin()]);
    assert!(orient_normals_to_viewpoint(&mut none, &eye).is_err());

    let mut short = PointCloud::new(vec![Point3::origin(); 2]);
    short.normals = Some(vec![-Vector3::z()]);
    assert!(orient_normals_to_viewpoint(&mut short, &eye).is_err());

    let mut pc = PointCloud::new(vec![Point3::origin(), Point3::new(f32::NAN, 0.0, 0.0)]);
    pc.normals = Some(vec![-Vector3::z(); 2]);
    let nan = Point3::new(0.0, f32::NAN, 0.0);
    assert!(orient_normals_to_viewpoint(&mut pc, &nan).is_err());
    orient_normals_to_viewpoint(&mut pc, &eye).unwrap();
    assert_eq!(pc.normals, Some(vec![Vector3::z(), -Vector3::z()]));

    let mut empty = PointCloud::new(Vec::new());
    empty.normals = Some(Vec::new());
    assert!(orient_normals_to_viewpoint(&mut empty, &eye).is_ok());
}
