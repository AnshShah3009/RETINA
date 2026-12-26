//! `farthest_point_sampling` against Open3D 0.20.0's
//! `farthest_point_down_sample(count, 5)` on the clouds in `clouds`. Open3D
//! returns the points in cloud order, so sets are compared; the order comes
//! from a plain NumPy scan in `f64`, which picks the same sets.

mod clouds;

use clouds::{cube, torus};
use cv_core::PointCloud;
use cv_pointcloud::farthest_point_sampling;
use nalgebra::Point3;

#[test]
fn picks_the_points_open3d_picks() {
    let cases = [
        (
            cube(1500, 3).0,
            [
                5, 955, 1372, 270, 1077, 1036, 399, 140, 928, 434, 832, 306, 1437, 941, 703, 572,
                1359, 68, 126, 1334, 853, 1374, 1246, 811,
            ],
            153745,
        ),
        (
            torus(1500, 3).0,
            [
                5, 919, 587, 350, 690, 723, 733, 622, 1483, 503, 817, 1095, 239, 245, 1046, 213,
                860, 39, 1061, 1363, 1012, 596, 4, 1170,
            ],
            146137,
        ),
    ];
    for (points, first, sum_of_200) in cases {
        let cloud = PointCloud::new(points);
        let got = farthest_point_sampling(&cloud, 200, 5, 0.0).unwrap();
        assert_eq!(got[..24], first);
        assert_eq!(got.len(), 200);
        assert_eq!(got.iter().sum::<usize>(), sum_of_200);
    }
}

/// Skipping buckets must not change anything, ties included: a grid has many
/// equally far points.
#[test]
fn equals_the_full_scan() {
    let grid = (0..1331).map(|i| [i % 11, i / 11 % 11, i / 121]);
    let grid = grid.map(|p| Point3::from(p.map(|v| v as f32 * 0.1)));
    for points in [grid.collect(), cube(777, 9).0, torus(65, 2).0] {
        let mut nearest = vec![f32::INFINITY; points.len()];
        let mut want = vec![7];
        while want.len() < points.len() {
            let from: Point3<f32> = points[want[want.len() - 1]];
            let mut best = (0.0, 0);
            for (i, p) in points.iter().enumerate() {
                let d = p - from;
                nearest[i] = nearest[i].min(d.x * d.x + d.y * d.y + d.z * d.z);
                if nearest[i] > best.0 {
                    best = (nearest[i], i);
                }
            }
            want.push(best.1);
        }
        let cloud = PointCloud::new(points);
        let got = farthest_point_sampling(&cloud, usize::MAX, 7, 0.0).unwrap();
        assert_eq!(got, want);
    }
}

#[test]
fn stops_at_the_distance_limit_and_at_duplicates() {
    let cloud = PointCloud::new(cube(2000, 4).0);
    let got = farthest_point_sampling(&cloud, 2000, 0, 0.5).unwrap();
    let at = |i: usize| cloud.points[i];
    assert!(got.len() > 10 && got.len() < 200);
    for (k, &i) in got.iter().enumerate() {
        assert!(got[..k].iter().all(|&j| (at(i) - at(j)).norm() >= 0.5));
    }
    let near = |p: &Point3<f32>| got.iter().any(|&j| (p - at(j)).norm() < 0.5);
    assert!(cloud.points.iter().all(near));

    let mut twice = vec![Point3::origin(); 100];
    twice[60].x = 1.0;
    let twice = PointCloud::new(twice);
    let got = farthest_point_sampling(&twice, 10, 3, 0.0).unwrap();
    assert_eq!(got, [3, 60]);
}

#[test]
fn handles_empty_single_and_non_finite_input() {
    let empty = PointCloud::new(Vec::new());
    assert!(farthest_point_sampling(&empty, 3, 0, 0.0).is_err());

    let mut cloud = PointCloud::new(vec![Point3::origin()]);
    assert_eq!(farthest_point_sampling(&cloud, 3, 0, 0.0).unwrap(), [0]);
    assert!(
        farthest_point_sampling(&cloud, 0, 0, 0.0)
            .unwrap()
            .is_empty()
    );
    assert!(farthest_point_sampling(&cloud, 1, 1, 0.0).is_err());
    assert!(farthest_point_sampling(&cloud, 1, 0, -1.0).is_err());
    assert!(farthest_point_sampling(&cloud, 1, 0, f32::NAN).is_err());

    cloud.points.push(Point3::new(f32::INFINITY, 0.0, 0.0));
    cloud.points.push(Point3::new(0.0, f32::NAN, 0.0));
    cloud.points.push(Point3::new(0.0, 1.0, 0.0));
    assert_eq!(farthest_point_sampling(&cloud, 4, 0, 0.0).unwrap(), [0, 3]);
    assert!(farthest_point_sampling(&cloud, 4, 1, 0.0).is_err());
}
