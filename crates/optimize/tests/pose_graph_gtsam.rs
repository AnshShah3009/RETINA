#![forbid(unsafe_code)]
//! Pose graphs against GTSAM 4.3.0 (`fixtures/pose_graph_gtsam.py`): loops in
//! both directions, a different full information matrix on every edge, two fixed
//! nodes, and robust kernels.

use cv_optimize::pose_graph::{PoseGraph, SimilarityGraph};
use cv_optimize::robust_kernel::RobustKernel;
use nalgebra::{SMatrix, Similarity3, Translation3, UnitQuaternion, Vector3};
use std::f64::consts::TAU;

const N: usize = 20;
const LOOPS: [(usize, usize); 3] = [(19, 0), (3, 14), (17, 5)];
const FIXED: [usize; 2] = [0, 7];

type Info = SMatrix<f64, 7, 7>;

fn make(w: [f64; 3], t: [f64; 3], s: f64) -> Similarity3<f64> {
    let q = UnitQuaternion::from_scaled_axis(Vector3::from(w));
    Similarity3::from_parts(Translation3::from(Vector3::from(t)), q, s)
}

fn truth(k: usize, with_scale: bool) -> Similarity3<f64> {
    let (k, a) = (k as f64, TAU * k as f64 / N as f64);
    let s = if with_scale { 1.0 + 0.3 * a.sin() } else { 1.0 };
    make(
        [0.2 * k.sin(), a, 0.15 * (2.0 * k).cos()],
        [3.0 * a.cos(), 0.4 * (2.0 * a).sin(), 3.0 * a.sin()],
        s,
    )
}

/// The edges of `pose_graph_gtsam.py`.
fn edges(with_scale: bool, level: f64, wrong: bool) -> Vec<(usize, usize, Similarity3<f64>, Info)> {
    (0..N - 1)
        .map(|k| (k, k + 1))
        .chain(LOOPS)
        .enumerate()
        .map(|(e, (i, j))| {
            let e = e as f64;
            let n: [f64; 7] =
                std::array::from_fn(|k| level * (1.3 * e + 0.7 * (k as f64 + 1.0)).sin());
            let s = if with_scale { n[6].exp() } else { 1.0 };
            let noise = make([n[3], n[4], n[5]], [n[0], n[1], n[2]], s);
            let z = if wrong && (i, j) == (3, 14) {
                make([0.5, 0.2, -0.4], [1.0, 2.0, 0.5], 1.0)
            } else {
                truth(i, with_scale).inverse() * truth(j, with_scale) * noise
            };
            let d = [20.0, 30.0, 6.0, 100.0, 50.0, 80.0, 10.0];
            let b = Info::from_fn(|r, c| {
                let wave = 0.25 * (1.0 + 3.0 * r as f64 + 5.0 * c as f64 + e).sin();
                d[r] * (f64::from(u8::from(r == c)) + wave)
            });
            // Without a scale only the first six rows and columns exist.
            let dof = if with_scale { 7 } else { 6 };
            let info = b.rows(0, dof).tr_mul(&b.rows(0, dof));
            (i, j, z, Info::from_fn(|r, c| info[(r, c)]))
        })
        .collect()
}

/// Optimise with `kernel` on the loops. Returns the cost and the nodes.
fn solve(
    with_scale: bool,
    level: f64,
    kernel: RobustKernel,
    wrong: bool,
) -> (f64, Vec<Similarity3<f64>>) {
    let edges = edges(with_scale, level, wrong);
    let mut start = vec![truth(0, with_scale)];
    for k in 1..N {
        start.push(if FIXED.contains(&k) {
            truth(k, with_scale)
        } else {
            start[k - 1] * edges[k - 1].2
        });
    }
    let of = |i, j| {
        if LOOPS.contains(&(i, j)) {
            kernel
        } else {
            RobustKernel::None
        }
    };
    if with_scale {
        let mut graph = SimilarityGraph::new();
        for (k, x) in start.iter().enumerate() {
            graph.add_node(k, *x);
        }
        FIXED.iter().for_each(|k| graph.set_fixed(*k));
        for (i, j, z, info) in edges {
            graph.add_edge(i, j, z, info, of(i, j));
        }
        let cost = graph.optimize(200).unwrap();
        (cost, (0..N).map(|k| graph.nodes[&k]).collect())
    } else {
        let mut graph = PoseGraph::new();
        for (k, x) in start.iter().enumerate() {
            graph.add_node(k, x.isometry);
        }
        FIXED.iter().for_each(|k| graph.set_fixed(*k));
        for (i, j, z, info) in edges {
            let info = info.fixed_view::<6, 6>(0, 0).into_owned();
            graph.add_robust_edge(i, j, z.isometry, info, of(i, j));
        }
        let cost = graph.optimize(200).unwrap();
        let nodes = (0..N).map(|k| Similarity3::from_isometry(graph.nodes[&k], 1.0));
        (cost, nodes.collect())
    }
}

const EXPECTED: &str = include_str!("fixtures/pose_graph_gtsam.txt");

/// Relative distance of the cost from GTSAM's, and the largest difference of a
/// parameter of nodes 4, 12 and 18.
fn compare(name: &str, (cost, nodes): (f64, Vec<Similarity3<f64>>)) -> (f64, f64) {
    let mut lines = EXPECTED.lines().skip_while(|l| !l.starts_with(name));
    let head = lines.next().unwrap().split_whitespace().nth(1).unwrap();
    let theirs: f64 = head.parse().unwrap();
    let mut worst = 0.0f64;
    for (k, line) in [4, 12, 18].into_iter().zip(lines) {
        let (t, w) = (nodes[k].isometry.translation, nodes[k].isometry.rotation);
        let w = w.scaled_axis();
        let ours = [t.x, t.y, t.z, w.x, w.y, w.z, nodes[k].scaling()];
        let expected = line.split_whitespace().map(|v| v.parse::<f64>().unwrap());
        for (a, b) in ours.into_iter().zip(expected) {
            worst = worst.max((a - b).abs());
        }
    }
    let relative = (cost - theirs).abs() / theirs;
    (relative, worst)
}

/// The same residual: the minimum must agree, with kernels and a wrong loop too.
#[test]
fn reaches_the_minimum_of_gtsam() {
    for (name, with_scale) in [("rigid", false), ("similar", true)] {
        for (variant, kernel) in [
            ("large", RobustKernel::None),
            ("huber", RobustKernel::Huber(2.0)),
            ("geman", RobustKernel::GemanMcClure(50.0)),
        ] {
            let wrong = kernel != RobustKernel::None;
            let found = solve(with_scale, 0.05, kernel, wrong);
            let (cost, worst) = compare(&format!("{name}-{variant}-same"), found);
            assert!(cost < 1e-9, "{name} {variant}: {cost:.1e}");
            // With a kernel the last steps shrink slowly.
            assert!(worst < 1e-5, "{name} {variant}: {worst:.1e}");
        }
    }
}

/// GTSAM's own `BetweenFactorPose3` and `BetweenFactorSimilarity3` measure the
/// translation of the error along its screw motion. That differs to second
/// order: 50 times the disturbance may differ 2500 times as much.
#[test]
fn small_disturbances_give_the_minimum_of_the_factors_of_gtsam() {
    for (name, with_scale) in [("rigid", false), ("similar", true)] {
        for (variant, level, limit) in [("small", 0.001, 1e-5), ("large", 0.05, 2.5e-2)] {
            let found = solve(with_scale, level, RobustKernel::None, false);
            let (_, worst) = compare(&format!("{name}-{variant}-native"), found);
            assert!(worst < limit, "{name} {variant}: {worst:.1e}");
        }
    }
}
