//! When a pose is believed: matches that fit it are not enough if they are all in one corner
//! or if they fit another pose as well. And landmarks of uncertain depth must not pull at it.

use cv_core::{CameraIntrinsics, Descriptor, Descriptors, KeyPoint, Pose};
use cv_localization::{Database, DatabaseImage, Landmark, Localizer, LocalizerConfig};
use nalgebra::{Point3, Rotation3, Vector3};

fn camera() -> CameraIntrinsics {
    CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480)
}

/// A pose that is turned by `degrees` and moved by `x`.
fn pose(degrees: f64, x: f64) -> Pose {
    let turn = Rotation3::from_euler_angles(0.0, degrees.to_radians(), 0.0).into_inner();
    Pose::new(turn, Vector3::new(x, 0.0, 0.0))
}

/// The landmark that `pose` sees at `(x, y)` with this depth.
fn landmark(pose: &Pose, x: f64, y: f64, depth: f64) -> Point3<f64> {
    let k = camera();
    let seen = Vector3::new((x - k.cx) / k.fx * depth, (y - k.cy) / k.fy * depth, depth);
    Point3::from(pose.rotation.inverse() * (seen - pose.translation))
}

/// A descriptor of random bytes, always the same one for a landmark.
fn look(i: usize) -> Vec<u8> {
    let mut state = i as u64 + 1;
    (0..32)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(99);
            (state >> 40) as u8
        })
        .collect()
}

fn features(places: &[(f64, f64)]) -> (Vec<KeyPoint>, Descriptors) {
    let keypoints: Vec<KeyPoint> = places.iter().map(|&(x, y)| KeyPoint::new(x, y)).collect();
    let descriptors = keypoints
        .iter()
        .enumerate()
        .map(|(i, &k)| Descriptor::new(look(i), k))
        .collect();
    (keypoints, Descriptors { descriptors })
}

/// A database of one image that shows all landmarks, wherever.
fn database(positions: &[Point3<f64>]) -> Database {
    let mut database = Database::new(None);
    for &position in positions {
        database.add_landmark(Landmark {
            position,
            descriptors: vec![],
        });
    }
    let (keypoints, descriptors) = features(&vec![(0.0, 0.0); positions.len()]);
    database.add_image(DatabaseImage {
        id: 0,
        pose: None,
        keypoints,
        descriptors,
        landmarks: (0..positions.len()).map(Some).collect(),
    });
    database.build();
    database
}

/// Places all over the image, or within `size` pixels of its corner.
fn places(count: usize, size: f64) -> Vec<(f64, f64)> {
    (0..count)
        .map(|i| {
            let (a, b) = ((i as f64 * 0.618).fract(), (i as f64 * 0.755).fract());
            (20.0 + a * size, 20.0 + b * size * 0.7)
        })
        .collect()
}

fn depth(i: usize) -> f64 {
    3.0 + 2.0 * (i as f64 * 0.31).fract()
}

#[test]
fn matches_in_one_corner_do_not_make_a_pose() {
    let truth = pose(10.0, 0.5);
    let localize = |size, min_cells| {
        let places = places(40, size);
        let positions: Vec<_> = places
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| landmark(&truth, x, y, depth(i)))
            .collect();
        let (keypoints, descriptors) = features(&places);
        let config = LocalizerConfig {
            min_cells,
            ..LocalizerConfig::default()
        };
        Localizer::new(&database(&positions), config).localize(&keypoints, &descriptors, &camera())
    };
    let default = LocalizerConfig::default().min_cells;
    let found = localize(600.0, default).expect("matches all over the image");
    assert!((found.pose.translation - truth.translation).norm() < 1e-6);
    assert_eq!(
        found.inlier_pairs,
        (0..40).map(|i| (i, i)).collect::<Vec<_>>()
    );
    assert!(localize(55.0, default).is_none(), "all within 55 pixels");
    assert!(localize(55.0, 1).is_some(), "unless one asks for it");
}

/// Of 30 matches that fit one pose and some that fit another, neither is believed if they
/// are nearly as many: the scene has changed, or the map contradicts itself.
#[test]
fn two_poses_with_equal_support_give_none() {
    let (first, second) = (pose(0.0, 0.0), pose(20.0, -0.8));
    let localize = |others: usize| {
        let places = places(30 + others, 600.0);
        let positions: Vec<_> = places
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| landmark(if i < 30 { &first } else { &second }, x, y, depth(i)))
            .collect();
        let (keypoints, descriptors) = features(&places);
        Localizer::new(&database(&positions), LocalizerConfig::default()).localize(
            &keypoints,
            &descriptors,
            &camera(),
        )
    };
    let found = localize(14).expect("30 against 14");
    assert!((found.pose.translation - first.translation).norm() < 1e-6);
    assert!(found.inliers >= 30);
    assert!(localize(27).is_none(), "30 against 27");
}

/// A map of repeated rooms: the two poses look the same way and are only moved. Neither of
/// two places that are 2 m apart is believed. Poses 10 cm or 2 degrees apart, at landmarks 3
/// to 5 m away, are the same one, however far the origin of the map is.
#[test]
fn a_place_that_is_there_twice_gives_none() {
    let localize = |degrees: f64, apart: f64| {
        let at = |degrees: f64, x: f64| {
            let turn = pose(degrees, 0.0).rotation_matrix();
            Pose::new(turn, -turn * Vector3::new(100.0 + x, 0.0, 0.0))
        };
        let poses = [at(0.0, 0.0), at(degrees, apart)];
        let places = places(60, 600.0);
        let positions: Vec<_> = places
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| landmark(&poses[i % 2], x, y, depth(i)))
            .collect();
        let (keypoints, descriptors) = features(&places);
        Localizer::new(&database(&positions), LocalizerConfig::default()).localize(
            &keypoints,
            &descriptors,
            &camera(),
        )
    };
    assert!(localize(0.0, 2.0).is_none(), "30 against 30, 2 m apart");
    assert!(localize(0.0, 0.1).is_some());
    assert!(localize(2.0, 0.0).is_some());
}

/// Half of the landmarks were seen by cameras 5 cm apart only, and their depth is wrong by
/// 3 percent. A query from the side sees them up to 3 pixels off, each to the same side. The
/// other half was seen from 2 m apart, and is right.
#[test]
fn landmarks_of_uncertain_depth_have_little_say() {
    let query = pose(12.0, -1.0);
    let k = camera();
    let truth: Vec<Point3<f64>> = places(80, 600.0)
        .iter()
        .enumerate()
        .map(|(i, &(x, y))| landmark(&query, x, y, depth(i)))
        .collect();
    let places: Vec<(f64, f64)> = truth
        .iter()
        .map(|p| {
            let seen = k.project(&Point3::from(query.rotation * p.coords + query.translation));
            (seen.x, seen.y)
        })
        .collect();
    let (keypoints, descriptors) = features(&places);
    let error = |with_poses: bool| {
        let mut database = Database::new(None);
        for (i, p) in truth.iter().enumerate() {
            let scale = if i % 2 == 0 { 1.03 } else { 1.0 };
            database.add_landmark(Landmark {
                position: p * scale,
                descriptors: vec![],
            });
        }
        for (id, x) in [0.0, 0.05, -2.0].into_iter().enumerate() {
            database.add_image(DatabaseImage {
                id,
                pose: with_poses.then(|| pose(0.0, x)),
                keypoints: keypoints.clone(),
                descriptors: descriptors.clone(),
                landmarks: (0..80)
                    .map(|i| (i % 2 == 0 || id != 1).then_some(i))
                    .map(|l| l.filter(|i| i % 2 == 1 || id != 2))
                    .collect(),
            });
        }
        database.build();
        let found = Localizer::new(&database, LocalizerConfig::default())
            .localize(&keypoints, &descriptors, &k)
            .expect("40 exact landmarks");
        (found.pose.inverse().translation - query.inverse().translation).norm()
    };
    let (weighted, plain) = (error(true), error(false));
    assert!(
        weighted < 0.25 * plain,
        "{weighted} m, without weights {plain} m"
    );
    assert!(weighted < 0.01, "{weighted} m");
}
