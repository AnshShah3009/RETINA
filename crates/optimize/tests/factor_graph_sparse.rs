//! Large graphs: the normal equations are sparse, and are solved as such.

use cv_optimize::factor_graph::{
    FactorGraph, GNConfig, Key, LMParams, NoiseModel, Values, Variable,
};
use cv_optimize::factors::{BetweenFactor, PriorFactor, ProjectionFactor};
use nalgebra::{DMatrix, DVector, Isometry3, Point3, Vector2, Vector3};

fn point(x: f64, y: f64, z: f64) -> Variable {
    Variable::Point3(Point3::new(x, y, z))
}

/// A ring of `n` points, in which the steps say `x` grows by 1 and the closure that it
/// has grown by `n - 1 - gap`. Each of the `n` equal measurements takes `gap / n`.
/// A dense matrix for 20000 points would have 3.6e9 entries (29 GB).
#[test]
fn a_loop_closure_is_spread_over_a_long_chain() {
    let (n, gap) = (20_000u64, 5.0);
    let mut graph = FactorGraph::new();
    let mut initial = Values::new();
    graph.add(PriorFactor::new(
        Key(0),
        point(0.0, 0.0, 0.0),
        NoiseModel::Isotropic(1e-3, 3),
    ));
    let noise = || NoiseModel::Isotropic(0.1, 3);
    for i in 0..n {
        initial.insert(Key(i), point(1.1 * i as f64, 0.3, -0.2));
        if i > 0 {
            graph.add(BetweenFactor::new(
                Key(i - 1),
                Key(i),
                point(1.0, 0.0, 0.0),
                noise(),
            ));
        }
    }
    let closure = point((n - 1) as f64 - gap, 0.0, 0.0);
    graph.add(BetweenFactor::new(Key(0), Key(n - 1), closure, noise()));

    let config = GNConfig {
        max_iters: 3,
        ..GNConfig::default()
    };
    let gn = graph.optimize_gn(&initial, &config).unwrap();
    let lm = graph.optimize_lm(&initial, &LMParams::default()).unwrap();
    for (solution, tolerance) in [(gn, 1e-6), (lm, 1e-3)] {
        for i in (0..n).step_by(997).chain([n - 1]) {
            let expected = i as f64 * (1.0 - gap / n as f64);
            let p = solution.at_point3(&Key(i)).unwrap();
            let off = (p.coords - Vector3::new(expected, 0.0, 0.0)).norm();
            assert!(off < tolerance, "point {i}: {p}, expected {expected}");
        }
    }
}

/// Variables of 1, 2, 3 and 5 values in a graph with random links. The solution must
/// satisfy the normal equations, which are set up here on their own.
#[test]
fn variables_of_different_sizes_are_solved_together() {
    let mut seed = 7u64;
    let mut random = |n: usize| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as usize % n
    };
    // One group of variables for every size, since a link needs equal sizes. The last
    // graph is so full that it takes the dense way.
    let cases: [(usize, &[usize]); 3] = [(70, &[1, 2, 3, 5]), (2000, &[1, 2, 3, 5]), (2000, &[5])];
    for (links, sizes) in cases {
        let per_size = 40;
        let mut graph = FactorGraph::new();
        let mut initial = Values::new();
        let offset = |key: usize| -> usize { (0..key).map(|k| sizes[k % sizes.len()]).sum() };
        let total = offset(per_size * sizes.len());
        let mut h = DMatrix::<f64>::zeros(total, total);
        let mut b = DVector::<f64>::zeros(total);
        for key in 0..per_size * sizes.len() {
            let dim = sizes[key % sizes.len()];
            initial.insert(Key(key as u64), Variable::Vector(DVector::zeros(dim)));
            let prior = DVector::from_fn(dim, |_, _| random(100) as f64 / 10.0);
            let sigma = 1.0 + random(5) as f64;
            for i in 0..dim {
                h[(offset(key) + i, offset(key) + i)] += 1.0 / (sigma * sigma);
                b[offset(key) + i] += prior[i] / (sigma * sigma);
            }
            let noise = NoiseModel::Isotropic(sigma, dim);
            graph.add(PriorFactor::new(
                Key(key as u64),
                Variable::Vector(prior),
                noise,
            ));
        }
        for _ in 0..links {
            let group = random(sizes.len());
            let (from, to) = (random(per_size), random(per_size));
            if from == to {
                continue;
            }
            let (from, to) = (from * sizes.len() + group, to * sizes.len() + group);
            let dim = sizes[group];
            let step = DVector::from_fn(dim, |_, _| random(100) as f64 / 10.0);
            for i in 0..dim {
                let (f, t) = (offset(from) + i, offset(to) + i);
                h[(f, f)] += 4.0;
                h[(t, t)] += 4.0;
                h[(f, t)] -= 4.0;
                h[(t, f)] -= 4.0;
                b[f] -= 4.0 * step[i];
                b[t] += 4.0 * step[i];
            }
            graph.add(BetweenFactor::new(
                Key(from as u64),
                Key(to as u64),
                Variable::Vector(step),
                NoiseModel::Isotropic(0.5, dim),
            ));
        }
        let expected = h.cholesky().unwrap().solve(&b);
        let solution = graph.optimize_gn(&initial, &GNConfig::default()).unwrap();
        for key in 0..per_size * sizes.len() {
            let v = solution.get(&Key(key as u64)).unwrap().to_vector();
            let off = (&v - expected.rows(offset(key), v.len())).amax();
            assert!(
                off < 1e-9,
                "{links} links, variable {key} is off by {off:e}"
            );
        }
    }
}

/// Poses and points in one graph, seen without noise: the solvers must find the truth, and
/// the same bits with one thread as with many.
#[test]
fn bundle_of_poses_and_points_does_not_depend_on_threads() {
    let pose = |i: u64| {
        let i = i as f64;
        Isometry3::new(
            Vector3::new(0.4 * i, 0.1 * (0.7 * i).sin(), 0.0),
            Vector3::new(0.01 * i.sin(), 0.02 * i.cos(), 0.01 * i),
        )
    };
    let landmark = |j: u64| {
        let j = j as f64;
        Point3::new(0.05 * j, (1.3 * j).sin(), 5.0 + (0.9 * j).cos())
    };
    let (poses, points) = (40u64, 320u64);
    let mut graph = FactorGraph::new();
    let mut initial = Values::new();
    for i in 0..poses {
        if i < 2 {
            let noise = NoiseModel::Isotropic(1e-4, 6);
            graph.add(PriorFactor::new(Key(i), Variable::Pose3(pose(i)), noise));
        }
        let nudge = Isometry3::new(
            Vector3::new(0.02, -0.01, 0.02),
            Vector3::new(0.0, 0.004, 0.0),
        );
        initial.insert(Key(i), Variable::Pose3(pose(i) * nudge));
    }
    for j in 0..points {
        let p = landmark(j);
        initial.insert(
            Key(1000 + j),
            Variable::Point3(p + Vector3::new(0.03, 0.02, -0.05)),
        );
        for i in 0..poses {
            let q = pose(i).inverse_transform_point(&p);
            if q.x.abs() < 0.5 * q.z {
                let pixel = Vector2::new(500.0 * q.x / q.z + 320.0, 500.0 * q.y / q.z + 240.0);
                graph.add(ProjectionFactor::new(
                    Key(i),
                    Key(1000 + j),
                    pixel,
                    500.0,
                    500.0,
                    320.0,
                    240.0,
                    NoiseModel::Isotropic(1.0, 2),
                ));
            }
        }
    }
    let solve = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| graph.optimize_lm(&initial, &LMParams::default()).unwrap())
    };
    let (one, four) = (solve(1), solve(4));
    for i in 0..poses {
        let p = one.at_pose3(&Key(i)).unwrap();
        assert_eq!(p, four.at_pose3(&Key(i)).unwrap());
        let off = (pose(i).inverse() * p).translation.vector.norm();
        assert!(off < 1e-6, "pose {i} is off by {off:e}");
    }
    assert!(graph.total_error(&one) < 1e-9);
}
