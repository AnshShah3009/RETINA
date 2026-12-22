#![forbid(unsafe_code)]
//! Pose graphs against SciPy's minimum (`fixtures/pose_graph_reference.py`),
//! with false loop closures, and on degenerate input.

use cv_optimize::pose_graph::{PoseGraph, SimilarityGraph};
use cv_optimize::robust_kernel::RobustKernel;
use nalgebra::{Isometry3, Matrix6, SMatrix, Similarity3, Translation3, UnitQuaternion, Vector3};

const N: usize = 12;

/// The measurements of `pose_graph_reference.py`.
fn ring(with_scale: bool) -> Vec<(usize, usize, Similarity3<f64>)> {
    let turn = std::f64::consts::TAU / N as f64;
    (0..N)
        .map(|i| {
            let k = i as f64;
            let w = Vector3::new(
                0.03 * (k + 1.0).sin(),
                turn + 0.02 * (3.0 * k).cos(),
                0.03 * (2.0 * k).sin(),
            );
            let t = Vector3::new(
                1.0 + 0.05 * (5.0 * k).sin(),
                0.04 * k.cos(),
                0.05 * (7.0 * k + 1.0).sin(),
            );
            let s = if with_scale {
                1.0 + 0.03 * (k + 0.5).sin() + 0.02
            } else {
                1.0
            };
            let q = UnitQuaternion::from_scaled_axis(w);
            (
                i,
                (i + 1) % N,
                Similarity3::from_parts(Translation3::from(t), q, s),
            )
        })
        .collect()
}

fn information() -> SMatrix<f64, 7, 7> {
    let mut info = SMatrix::from_diagonal(&[4.0, 9.0, 16.0, 100.0, 64.0, 81.0, 50.0].into());
    info[(0, 4)] = 5.0;
    info[(4, 0)] = 5.0;
    info
}

/// The ring with nodes from chained odometry, the first one fixed.
fn rigid_ring() -> PoseGraph {
    let mut graph = PoseGraph::new();
    graph.add_node(0, Isometry3::identity());
    graph.set_fixed(0);
    let info: Matrix6<f64> = information().fixed_view::<6, 6>(0, 0).into_owned();
    for (i, j, z) in ring(false) {
        if j > 0 {
            graph.add_node(j, graph.nodes[&i] * z.isometry);
        }
        graph.add_edge(i, j, z.isometry, info);
    }
    graph
}

#[test]
fn rigid_ring_reaches_the_scipy_minimum() {
    let mut graph = rigid_ring();
    let cost = graph.optimize(50).unwrap();
    assert!((cost - 0.045_865_686_398_649_77).abs() < 1e-12, "{cost}");
    let t = graph.nodes[&6].translation.vector;
    let scipy = Vector3::new(1.030_710_630_5, 0.181_228_838_7, -3.718_280_858_4);
    assert!((t - scipy).norm() < 1e-7, "{t}");
    assert_eq!(graph.nodes[&0], Isometry3::identity(), "node 0 is fixed");
}

#[test]
fn similarity_ring_reaches_the_scipy_minimum() {
    let mut graph = SimilarityGraph::new();
    graph.add_node(0, Similarity3::identity());
    graph.set_fixed(0);
    for (i, j, z) in ring(true) {
        if j > 0 {
            graph.add_node(j, graph.nodes[&i] * z);
        }
        graph.add_edge(i, j, z, information(), RobustKernel::None);
    }
    let cost = graph.optimize(50).unwrap();
    assert!((cost - 0.275_288_819_551_237_4).abs() < 1e-11, "{cost}");
    let node = graph.nodes[&6];
    let scipy = Vector3::new(1.003_593_798_4, 0.187_411_304_0, -3.860_206_354_1);
    assert!(
        (node.isometry.translation.vector - scipy).norm() < 1e-7,
        "{node}"
    );
    assert!((node.scaling() - 0.990_694_648_9).abs() < 1e-8);
}

/// One false loop closure. Without a kernel it drags the ring; with one, the
/// nodes stay where the correct edges put them.
#[test]
fn a_kernel_rejects_a_false_loop() {
    let mut clean = rigid_ring();
    clean.optimize(50).unwrap();
    let worst = |graph: &PoseGraph| {
        (0..N)
            .map(|k| {
                (graph.nodes[&k].translation.vector - clean.nodes[&k].translation.vector).norm()
            })
            .fold(0.0, f64::max)
    };
    let run = |kernel| {
        let mut graph = rigid_ring();
        let info = Matrix6::identity() * 50.0;
        graph.add_robust_edge(2, 8, Isometry3::translation(0.1, 0.2, 0.0), info, kernel);
        graph.optimize(100).unwrap();
        worst(&graph)
    };
    let plain = run(RobustKernel::None);
    let robust = run(RobustKernel::GemanMcClure(3.0));
    println!("largest displacement: {plain:.3} without a kernel, {robust:.4} with one");
    assert!(plain > 0.5, "{plain}");
    assert!(robust < 0.01, "{robust}");
}

/// A similarity loop whose odometry lost half its scale on the way round.
#[test]
fn scale_drift_is_spread_over_the_loop() {
    const STEPS: usize = 40;
    let turn = std::f64::consts::TAU / STEPS as f64;
    let shrink = 0.5f64.powf(1.0 / STEPS as f64);
    let step = |s: f64| {
        let q = UnitQuaternion::from_scaled_axis(Vector3::y() * turn);
        Similarity3::from_parts(Translation3::new(1.0, 0.0, 0.0), q, s)
    };
    let mut truth = vec![Similarity3::identity()];
    let mut graph = SimilarityGraph::new();
    graph.add_node(0, Similarity3::identity());
    graph.set_fixed(0);
    let info = SMatrix::identity() * 100.0;
    for k in 1..STEPS {
        truth.push(truth[k - 1] * step(1.0));
        // The front end sees every step in the shrinking units of its map: a
        // rigid motion there, and a similarity only when the loop closes.
        let scale = shrink.powi(k as i32 - 1);
        let mut z = step(1.0);
        z.isometry.translation.vector *= scale;
        graph.add_node(k, graph.nodes[&(k - 1)] * z);
        graph.add_edge(k - 1, k, z, info, RobustKernel::None);
    }
    let mut closing = step(1.0);
    let last = shrink.powi(STEPS as i32 - 1);
    closing.isometry.translation.vector *= last;
    closing.set_scaling(last);
    // Node 0 seen in the units of the last node, in which it is this small.
    graph.add_edge(STEPS - 1, 0, closing, info, RobustKernel::Huber(1.0));
    let error = |graph: &SimilarityGraph| {
        let sum: f64 = (0..STEPS)
            .map(|k| {
                let centre = graph.nodes[&k].isometry.translation.vector;
                (centre - truth[k].isometry.translation.vector).norm_squared()
            })
            .sum();
        (sum / STEPS as f64).sqrt()
    };
    let before = error(&graph);
    graph.optimize(100).unwrap();
    let after = error(&graph);
    println!("RMS position error {before:.3} before, {after:.3} after, over 40 steps of 1");
    assert!(after < 0.35 * before, "{before} -> {after}");
}

#[test]
fn degenerate_graphs() {
    assert_eq!(PoseGraph::new().optimize(5), Ok(0.0));

    let mut single = PoseGraph::new();
    single.add_node(7, Isometry3::translation(1.0, 2.0, 3.0));
    // An edge from a node to itself cannot be satisfied by moving the node.
    single.add_edge(
        7,
        7,
        Isometry3::translation(2.0, 0.0, 0.0),
        Matrix6::identity(),
    );
    assert_eq!(single.optimize(5), Ok(4.0));
    assert_eq!(single.nodes[&7], Isometry3::translation(1.0, 2.0, 3.0));

    // No fixed node: the graph may drift, but not away from its solution.
    let mut floating = rigid_ring();
    floating.fixed_nodes.clear();
    floating.add_node(99, Isometry3::translation(5.0, 0.0, 0.0));
    let cost = floating.optimize(50).unwrap();
    assert!((cost - 0.045_865_686_4).abs() < 1e-9, "{cost}");
    assert_eq!(floating.nodes[&99], Isometry3::translation(5.0, 0.0, 0.0));

    // Everything fixed: the cost is still reported.
    let mut fixed = rigid_ring();
    fixed.fixed_nodes.extend(0..N);
    assert!(fixed.optimize(50).unwrap() > 1.0);
}

#[test]
fn values_that_are_not_finite_are_errors() {
    let nan = Isometry3::translation(f64::NAN, 0.0, 0.0);
    let mut edge = rigid_ring();
    edge.add_edge(0, 5, nan, Matrix6::identity());
    assert!(edge.optimize(5).is_err());
    let mut info = rigid_ring();
    info.add_edge(
        0,
        5,
        Isometry3::identity(),
        Matrix6::identity() * f64::INFINITY,
    );
    assert!(info.optimize(5).is_err());
    let mut node = rigid_ring();
    node.add_node(3, nan);
    assert!(node.optimize(5).is_err());
    let mut kernel = rigid_ring();
    let bad = RobustKernel::Cauchy(0.0);
    kernel.add_robust_edge(0, 5, Isometry3::identity(), Matrix6::identity(), bad);
    assert!(kernel.optimize(5).is_err());
}

/// `POSE_GRAPH=sphere2500.txt cargo test -p cv-optimize --test
/// pose_graph_reference -- --ignored --nocapture`, with a file in the TORO
/// format, e.g. from the examples of GTSAM.
#[test]
#[ignore = "timing; needs POSE_GRAPH"]
fn time_a_toro_file() {
    let path = std::env::var("POSE_GRAPH").expect("POSE_GRAPH names a TORO file");
    let limit: usize = std::env::var("NODES").map_or(usize::MAX, |n| n.parse().unwrap());
    let text = std::fs::read_to_string(path).unwrap();
    let edges: Vec<(usize, usize, Isometry3<f64>, Matrix6<f64>)> = text
        .lines()
        .filter_map(|l| l.strip_prefix("EDGE3"))
        .map(|l| {
            let v: Vec<f64> = l.split_whitespace().map(|v| v.parse().unwrap()).collect();
            let mut info = Matrix6::zeros();
            let mut upper = v[8..29].iter();
            for r in 0..6 {
                for c in r..6 {
                    info[(r, c)] = *upper.next().unwrap();
                    info[(c, r)] = info[(r, c)];
                }
            }
            let q = UnitQuaternion::from_euler_angles(v[5], v[6], v[7]);
            let z = Isometry3::from_parts(Translation3::new(v[2], v[3], v[4]), q);
            (v[0] as usize, v[1] as usize, z, info)
        })
        .filter(|e| e.0 < limit && e.1 < limit)
        .collect();
    let mut times = Vec::new();
    let mut costs = (0.0, 0.0);
    for _ in 0..5 {
        let mut graph = PoseGraph::new();
        graph.add_node(0, Isometry3::identity());
        graph.set_fixed(0);
        for (i, j, z, info) in &edges {
            if *j == *i + 1 {
                graph.add_node(*j, graph.nodes[i] * z);
            }
            graph.add_edge(*i, *j, *z, *info);
        }
        costs.0 = graph.optimize(0).unwrap();
        let t = std::time::Instant::now();
        costs.1 = graph.optimize(100).unwrap();
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{} edges, cost {costs:?}, median {:.0} ms ({:.0})",
        edges.len(),
        times[2],
        times[0]
    );
}
