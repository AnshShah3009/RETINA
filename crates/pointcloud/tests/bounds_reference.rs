//! `median_spacing` and `bounding_sphere` against OpenCV 5.1.0, Open3D 0.20.0
//! and SciPy, on the clouds in `clouds`.

mod clouds;

use clouds::{Cloud, SplitMix, cube, torus};
use cv_core::PointCloud;
use cv_pointcloud::{bounding_sphere, median_spacing};
use nalgebra::{Point3, Vector3};

fn cloud((points, _): Cloud) -> PointCloud {
    PointCloud::new(points)
}

/// `cv2.estimateMedianSpacing`, and the same element of the sorted
/// `compute_nearest_neighbor_distance` of Open3D.
#[test]
fn median_spacing_matches_opencv_and_open3d() {
    for (cloud, want) in [
        (cloud(torus(1000, 3)), 0.0543343320645916),
        (cloud(cube(999, 2)), 0.07301891237098303),
        (cloud(cube(400, 7)), 0.10937572643043422),
    ] {
        let got = median_spacing(&cloud).unwrap() as f64;
        assert!((got - want).abs() < 1e-8, "{got} instead of {want}");
    }
}

/// The least radius SciPy's Nelder-Mead reaches from the centroid, and
/// `cv2.approxEnclosingSphere3D`, which is never smaller.
#[test]
fn bounding_sphere_is_the_smallest() {
    for (cloud, smallest, opencv) in [
        (cloud(torus(1000, 3)), 1.3499751127942845, 1.351766586303711),
        (cloud(cube(999, 2)), 1.6989189024853488, 1.700352668762207),
        (cloud(cube(400, 7)), 1.6540466842533073, 1.677868366241455),
    ] {
        let (center, radius) = bounding_sphere(&cloud).unwrap();
        assert!((radius as f64 - smallest).abs() < 1e-6, "{radius}");
        assert!((radius as f64) < opencv);
        let center = center.cast::<f64>();
        for p in &cloud.points {
            assert!((p.cast::<f64>() - center).norm() <= radius as f64);
        }
    }
}

/// Small clouds, where the answer can be found by trying every sphere through
/// two, three or four of the points.
#[test]
fn bounding_sphere_equals_brute_force() {
    let mut rng = SplitMix(8);
    for round in 0..40 {
        let n = 2 + round % 7;
        // Every other cloud is flat, so that no four points hold a sphere.
        let depth = (round % 2) as f64;
        let points: Vec<Vector3<f64>> = (0..n)
            .map(|_| {
                let v = [rng.unit(), rng.unit(), rng.unit() * depth];
                Vector3::from(v.map(|v| v as f32 as f64))
            })
            .collect();
        let mut best = f64::INFINITY;
        for mask in 1u32..1 << n {
            let chosen: Vec<_> = (0..n).filter(|i| mask >> i & 1 == 1).collect();
            if !(2..=4).contains(&chosen.len()) {
                continue;
            }
            // Equations e . c = |e|^2 / 2, completed by the pseudo-inverse.
            let origin = points[chosen[0]];
            let rows: Vec<_> = chosen[1..].iter().map(|&i| points[i] - origin).collect();
            let a = nalgebra::DMatrix::from_fn(rows.len(), 3, |i, j| rows[i][j]);
            let b = nalgebra::DVector::from_fn(rows.len(), |i, _| rows[i].norm_squared() / 2.0);
            let c = a.svd(true, true).solve(&b, 1e-9).unwrap();
            let c = origin + Vector3::new(c[0], c[1], c[2]);
            let radius = points.iter().map(|p| (p - c).norm()).fold(0.0, f64::max);
            best = best.min(radius);
        }
        let cloud = points.iter().map(|p| Point3::from(p.cast::<f32>()));
        let (_, radius) = bounding_sphere(&PointCloud::new(cloud.collect())).unwrap();
        assert!(
            (radius as f64 - best).abs() < 1e-6,
            "round {round}: {radius} instead of {best}"
        );
    }
}

/// One point and a small triangle opposite to it. The four points hold the
/// sphere, but were taken for coplanar when the triangle was smaller than about
/// 1e-4, and the result had twice the radius.
#[test]
fn bounding_sphere_of_a_thin_rod() {
    for size in [1e-2f32, 1e-3, 2e-4, 1e-4, 5e-5, 1e-5, 2e-6, 1e-6] {
        let corner = |k: f32| {
            let (sin, cos) = (k * std::f32::consts::TAU / 3.0).sin_cos();
            Point3::new(1.0, size * cos, size * sin)
        };
        let points = [Point3::origin(), corner(0.0), corner(1.0), corner(2.0)];
        for turn in 0..4 {
            let mut points = points.to_vec();
            points.rotate_left(turn);
            let (center, radius) = bounding_sphere(&PointCloud::new(points)).unwrap();
            // The circle around the triangle lies on the sphere, and so does the
            // origin: (1 - r)^2 + size^2 = r^2.
            let want = 0.5 * (1.0 + f64::from(size).powi(2));
            assert!(
                (f64::from(radius) - want).abs() < 2e-7,
                "triangle of {size}, first point {turn}: radius {radius}"
            );
            assert!((center - Point3::new(want as f32, 0.0, 0.0)).norm() < 2e-4);
        }
    }
}

#[test]
fn degenerate_clouds() {
    let nan = Point3::new(f32::NAN, 0.0, 0.0);
    let p = Point3::new(1.0, 2.0, 3.0);
    let sphere = |points: &[Point3<f32>]| bounding_sphere(&PointCloud::new(points.to_vec()));
    let spacing = |points: &[Point3<f32>]| median_spacing(&PointCloud::new(points.to_vec()));

    assert_eq!(sphere(&[]), None);
    assert_eq!(sphere(&[nan]), None);
    assert_eq!(sphere(&[p, nan]), Some((p, 0.0)));
    assert_eq!(sphere(&[p; 9]), Some((p, 0.0)));

    assert_eq!(spacing(&[]), None);
    assert_eq!(spacing(&[p, nan]), None);
    assert_eq!(spacing(&[p; 9]), Some(0.0));
    let q = Point3::new(1.0, 2.0, 5.0);
    assert_eq!(spacing(&[p, nan, q]), Some(2.0));

    // Points on a line and the corners of a cube, which have no single set of
    // points that holds the sphere.
    let line: Vec<_> = (0..7).map(|i| Point3::new(i as f32, 0.0, 0.0)).collect();
    assert_eq!(sphere(&line), Some((Point3::new(3.0, 0.0, 0.0), 3.0)));
    let bit = |i: u32, b: u32| (i >> b & 1) as f32;
    let corners: Vec<_> = (0..8)
        .map(|i| Point3::new(bit(i, 0), bit(i, 1), bit(i, 2)))
        .collect();
    let (center, radius) = sphere(&corners).unwrap();
    assert!((center - Point3::new(0.5, 0.5, 0.5)).norm() < 1e-6);
    assert!((radius - 0.75f32.sqrt()).abs() < 1e-6);
}
