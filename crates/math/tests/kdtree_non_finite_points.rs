//! `KDTree` over a cloud in which some points are NaN or infinite, as in the
//! back-projection of a depth map with holes. Every answer must be the one a
//! brute-force search over the finite points gives. (`scipy.spatial.cKDTree`
//! refuses such input; this tree has always accepted it and left the
//! non-finite points out of its answers.)

use cv_math::spatial::KDTree;

fn cloud(n: usize, bad: impl Fn(usize) -> Option<f64>) -> Vec<Vec<f64>> {
    let mut s = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|i| {
            let mut p = vec![next(), next(), next()];
            if let Some(v) = bad(i) {
                p[i % 3] = v;
            }
            p
        })
        .collect()
}

fn brute(points: &[Vec<f64>], q: &[f64]) -> Vec<(usize, f64)> {
    let mut all: Vec<(usize, f64)> = points
        .iter()
        .enumerate()
        .filter(|(_, p)| p.iter().all(|v| v.is_finite()))
        .map(|(i, p)| {
            let d2: f64 = p.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum();
            (i, d2.sqrt())
        })
        .collect();
    all.sort_by(|a, b| a.1.total_cmp(&b.1));
    all
}

fn check(points: &[Vec<f64>], what: &str) {
    let tree = KDTree::new(points).unwrap();
    for (i, q) in cloud(50, |_| None).iter().enumerate() {
        let want = brute(points, q);
        let got = tree.query(q, 5);
        assert_eq!(got, want[..5], "{what}: 5 nearest of query {i}");

        let mut ball = tree.query_ball(q, 0.25);
        ball.sort_unstable();
        let mut want: Vec<usize> = want.iter().filter(|w| w.1 <= 0.25).map(|w| w.0).collect();
        want.sort_unstable();
        assert_eq!(ball, want, "{what}: ball around query {i}");
    }
}

#[test]
fn holes_in_a_cloud_do_not_hide_finite_neighbours() {
    for n in [100, 1000] {
        check(&cloud(n, |_| None), "no holes");
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for every in [2, 3, 7, 50] {
                let points = cloud(n, |i| (i % every == 0).then_some(bad));
                check(&points, &format!("{n} points, every {every}th is {bad}"));
            }
        }
    }
}

#[test]
fn a_cloud_without_one_finite_point_has_no_neighbours() {
    let tree = KDTree::new(&cloud(40, |_| Some(f64::NAN))).unwrap();
    assert!(tree.query(&[0.5; 3], 3).is_empty());
    assert!(tree.query_ball(&[0.5; 3], 10.0).is_empty());
    assert!(tree.query_pairs(10.0).is_empty());
}
