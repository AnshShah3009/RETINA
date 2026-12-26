//! The k-d tree splits where the points are spread out, and leaves out points
//! that are not finite.

use cv_3d::spatial::KDTree;
use nalgebra::Point3;
use rand::{RngExt, SeedableRng, rngs::StdRng};

#[test]
fn queries_match_brute_force_on_flat_clouds() {
    let mut rng = StdRng::seed_from_u64(5);
    // A volume, a plane, a line and a single position.
    for spread in [[1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0; 3]] {
        let mut point = || Point3::from(spread.map(|s: f32| s * rng.random::<f32>()));
        let points: Vec<_> = (0..500).map(|_| point()).collect();
        let mut items: Vec<_> = points.iter().copied().zip(0..).collect();
        let built = KDTree::build(&mut items);
        let mut inserted = KDTree::new();
        for (i, &p) in points.iter().enumerate() {
            inserted.insert(p, i);
        }
        for _ in 0..50 {
            let query = point();
            let mut want: Vec<f32> = points.iter().map(|p| (p - query).norm_squared()).collect();
            want.sort_by(f32::total_cmp);
            for tree in [&built, &inserted] {
                let found = tree.k_nearest_neighbors(&query, 7);
                let got: Vec<f32> = found.iter().map(|n| n.2).collect();
                assert_eq!(got, want[..7]);
                assert_eq!(tree.nearest_neighbor(&query).unwrap().2, want[0]);
                let within = tree.search_radius(&query, 0.2);
                assert_eq!(
                    within.len(),
                    want.iter().filter(|&&d| d <= 0.2 * 0.2).count()
                );
            }
        }
    }
}

#[test]
fn points_that_are_not_finite_are_left_out() {
    let good = Point3::new(1.0f32, 0.0, 0.0);
    let bad = [
        Point3::new(f32::NAN, 0.0, 0.0),
        Point3::new(0.0, f32::INFINITY, 0.0),
    ];
    let mut inserted = KDTree::new();
    inserted.insert(bad[0], 0);
    inserted.insert(good, 1);
    inserted.insert(bad[1], 2);
    let built = KDTree::build(&mut [(bad[0], 0), (good, 1), (bad[1], 2)]);
    for tree in [&inserted, &built] {
        assert_eq!(tree.nearest_neighbor(&good), Some((good, 1, 0.0)));
        assert_eq!(tree.k_nearest_neighbors(&good, 3).len(), 1);
        assert_eq!(tree.search_radius(&good, f32::MAX).len(), 1);
        assert_eq!(tree.nearest_neighbor(&bad[0]), None);
        assert!(tree.k_nearest_neighbors(&bad[0], 3).is_empty());
    }
}
