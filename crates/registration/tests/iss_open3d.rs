//! ISS key points against `open3d.geometry.keypoint.compute_iss_keypoints` of
//! Open3D 0.20 on a scene of `scenes`.

mod scenes;

use cv_core::{Error, PointCloud};
use cv_registration::registration::global::{ISSDetector, compute_iss_features};
use nalgebra::{Point3, Vector3};

fn key_points(cloud: &PointCloud, detector: &ISSDetector) -> Vec<usize> {
    let found = compute_iss_features(cloud, detector.clone()).unwrap();
    found.iter().map(|f| f.keypoint_index).collect()
}

/// `compute_iss_keypoints(source, saliency_radius, non_max_radius, gamma_21,
/// gamma_32, min_neighbors)`, the points it returns as indices.
#[test]
fn finds_the_points_of_open3d() {
    let (cloud, _, _) = scenes::scene("noise", 3000);
    let mut detector = ISSDetector {
        saliency_radius: 0.4,
        non_max_radius: 0.25,
        ..Default::default()
    };
    let open3d = [
        147, 161, 274, 357, 373, 374, 450, 541, 572, 622, 625, 638, 667, 737, 747, 798, 823, 895,
        923, 1006, 1046, 1079, 1107, 1145, 1189, 1246, 1255, 1340, 1347, 1483, 1486, 1560, 1564,
        1654, 1736, 1766, 1778, 1801, 1807, 1887, 1971, 1983, 2013, 2050, 2053, 2105, 2213, 2308,
        2444, 2506, 2755, 2797, 2840, 2860, 2970, 2997,
    ];
    assert_eq!(key_points(&cloud, &detector), open3d);

    // A suppression radius larger than the other one used to be cut to it.
    detector = ISSDetector {
        saliency_radius: 0.3,
        non_max_radius: 0.6,
        gamma_21: 0.9,
        gamma_32: 0.5,
        min_neighbors: 8,
        min_eigenvalue: 0.0,
    };
    let open3d = [97, 512, 895, 928, 1094, 1133, 1336, 2179, 2240, 2434, 2882];
    assert_eq!(key_points(&cloud, &detector), open3d);

    // It used to be read nowhere.
    detector.min_eigenvalue = 1e9;
    assert!(key_points(&cloud, &detector).is_empty());
}

/// Every point that survived the spacing filter was returned: 289 of these.
#[test]
fn a_plane_has_no_key_points() {
    let along = Vector3::new(0.6, 0.0, 0.8);
    let across = Vector3::new(0.8 * 0.6, 0.8, -0.6 * 0.6);
    let place = |i: usize| along * (0.02 * (i % 50) as f32) + across * (0.02 * (i / 50) as f32);
    let level = |i: usize| Vector3::new(0.02 * (i % 50) as f32, 0.02 * (i / 50) as f32, 0.0);
    // The rounding of the tilted points is no structure either.
    for points in [
        (0..2500).map(level).collect::<Vec<_>>(),
        (0..2500).map(place).collect(),
    ] {
        let cloud = PointCloud::new(points.into_iter().map(Point3::from).collect());
        assert!(key_points(&cloud, &ISSDetector::default()).is_empty());
    }
}

#[test]
fn copies_and_missing_points_change_nothing() {
    let (cloud, _, _) = scenes::scene("noise", 1000);
    let mut detector = ISSDetector {
        saliency_radius: 0.5,
        non_max_radius: 0.4,
        ..Default::default()
    };
    let expected = key_points(&cloud, &detector);
    assert!(!expected.is_empty());

    let mut with_gaps = cloud.points.clone();
    with_gaps.insert(0, Point3::new(f32::NAN, 0.0, 0.0));
    let found = key_points(&PointCloud::new(with_gaps), &detector);
    assert_eq!(found, expected.iter().map(|i| i + 1).collect::<Vec<_>>());

    // Twice every point: the same spread, and one key point of each pair.
    detector.min_neighbors *= 2;
    let twice = [cloud.points.clone(), cloud.points.clone()].concat();
    assert_eq!(key_points(&PointCloud::new(twice), &detector), expected);
}

#[test]
fn rejects_radii_that_hold_nothing() {
    let cloud = PointCloud::new(vec![Point3::origin(); 9]);
    for (saliency_radius, non_max_radius) in [(0.0, 0.1), (0.1, -1.0), (f32::NAN, 0.1)] {
        let detector = ISSDetector {
            saliency_radius,
            non_max_radius,
            ..Default::default()
        };
        let found = compute_iss_features(&cloud, detector);
        assert!(matches!(found, Err(Error::InvalidInput(_))));
    }
}
