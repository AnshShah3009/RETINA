//! `Isam2Solver::update` against the solution of the whole problem.
//!
//! An update used to solve for the new variables and their neighbours with all others
//! held at their values, which is not smoothing: a loop closure moved nothing but its two
//! ends, and what the past says about a velocity or a bias was lost.

use cv_optimize::factor_graph::{Factor, Key, NoiseModel, Values, Variable};
use cv_optimize::factors::{BetweenFactor, PriorFactor};
use cv_optimize::isam2::{Isam2Config, Isam2Solver};
use nalgebra::{DMatrix, DVector, Isometry3, Vector3};

/// Pseudo-random numbers in `[0, 1)` from a fixed seed.
struct Random(u64);

impl Random {
    fn number(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005);
        self.0 = self.0.wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f64 / (1u64 << 24) as f64
    }

    fn below(&mut self, n: usize) -> usize {
        (self.number() * n as f64) as usize
    }
}

fn scalar(v: f64) -> Variable {
    Variable::Scalar(v)
}

fn value(solver: &Isam2Solver, k: usize) -> f64 {
    match solver.estimate(&Key(k as u64)) {
        Some(Variable::Scalar(v)) => *v,
        other => panic!("variable {k}: {other:?}"),
    }
}

/// A measurement of `x[j] - x[i]`, or of `x[j]` alone.
struct Row {
    i: Option<usize>,
    j: usize,
    value: f64,
    sigma: f64,
}

impl Row {
    fn factor(&self) -> Box<dyn Factor> {
        let (j, value) = (Key(self.j as u64), scalar(self.value));
        let noise = NoiseModel::Isotropic(self.sigma, 1);
        match self.i {
            Some(i) => Box::new(BetweenFactor::new(Key(i as u64), j, value, noise)),
            None => Box::new(PriorFactor::new(j, value, noise)),
        }
    }
}

/// The least-squares solution over the first `n` variables, by dense normal equations.
fn dense(rows: &[Row], n: usize) -> DVector<f64> {
    let (mut h, mut b) = (DMatrix::zeros(n, n), DVector::zeros(n));
    for row in rows.iter().filter(|r| r.j < n && r.i.is_none_or(|i| i < n)) {
        let mut a = DVector::zeros(n);
        a[row.j] = 1.0 / row.sigma;
        if let Some(i) = row.i {
            a[i] = -1.0 / row.sigma;
        }
        h += &a * a.transpose();
        b += &a * (row.value / row.sigma);
    }
    h.cholesky().unwrap().solve(&b)
}

/// Random graphs that grow by one to three variables per update, with loop closures,
/// factors whose variable comes later, and updates that add only a factor. The factors
/// are linear, so every update must give the exact solution of all of them, up to the
/// damping of 1e-11 on variables whose standard deviations differ by a factor of 20.
#[test]
fn every_update_solves_the_whole_linear_problem() {
    for seed in 0..20 {
        let mut random = Random(seed);
        let mut solver = Isam2Solver::new(Isam2Config::default());
        let mut rows: Vec<Row> = Vec::new();
        let mut n = 0;
        for step in 0..30 {
            let added = if step % 4 == 3 {
                0
            } else {
                1 + random.below(3)
            };
            let first_row = rows.len();
            let mut values = Values::new();
            for j in n..n + added {
                values.insert(Key(j as u64), scalar(10.0 * random.number()));
                let mut add = |i, j| {
                    let (value, sigma) = (random.number(), 0.05 + random.number());
                    rows.push(Row { i, j, value, sigma });
                };
                match j {
                    0 => add(None, 0),
                    _ => add(Some(j - 1), j),
                }
                if j % 5 == 2 {
                    // To a variable that the next updates bring.
                    add(Some(j), j + 3);
                }
            }
            n += added;
            if step % 3 == 0 && n > 2 {
                let (i, j) = (random.below(n - 1), n - 1);
                let (value, sigma) = (random.number(), 0.05 + random.number());
                let i = Some(i);
                rows.push(Row { i, j, value, sigma });
            }
            let factors = rows[first_row..].iter().map(Row::factor).collect();
            solver.update(factors, values).unwrap();

            let want = dense(&rows, n);
            for k in 0..n {
                let error = (value(&solver, k) - want[k]).abs();
                assert!(error < 1e-7, "seed {seed}, step {step}, x{k}: {error:e}");
            }
        }
        assert_eq!(
            (solver.num_variables(), solver.num_factors()),
            (n, rows.len())
        );
        // The estimate was already the minimum.
        let before = solver.total_error();
        let after = solver.optimize_batch().unwrap();
        assert!((before - after).abs() < 1e-9 * after, "{before} {after}");
    }
}

/// A chain of `n` steps that are 10 % too long is closed by one measurement as exact as
/// each step. The correction spreads evenly over all of them.
#[test]
fn a_loop_closure_moves_the_whole_chain() {
    let n = 20;
    let mut solver = Isam2Solver::new(Isam2Config::default());
    let row = |i, j, value| {
        let sigma = 0.1;
        Row { i, j, value, sigma }.factor()
    };
    for k in 0..=n {
        let factor = match k {
            0 => row(None, 0, 0.0),
            _ => row(Some(k - 1), k, 1.1),
        };
        let mut values = Values::new();
        values.insert(Key(k as u64), scalar(1.1 * k as f64));
        solver.update(vec![factor], values).unwrap();
    }
    let closure = row(Some(0), n, n as f64);
    solver.update(vec![closure], Values::new()).unwrap();
    // The surplus of 2 is shared by the 20 steps and the closure.
    let step = 1.1 - 2.0 / 21.0;
    for k in 0..=n {
        let got = value(&solver, k);
        assert!((got - step * k as f64).abs() < 1e-7, "x{k} = {got}");
    }
    let cost = 21.0 * (2.0f64 / 21.0 / 0.1).powi(2);
    assert!((solver.total_error() - cost).abs() < 1e-6);
}

/// Poses on a circle, with turns and steps that are a little wrong and a closed loop.
#[test]
fn a_pose_loop_ends_near_the_batch_solution() {
    let n = 24;
    let step = |k: usize| {
        let wrong = 0.004 * (k as f64).sin();
        let turn = Vector3::new(wrong, -wrong, std::f64::consts::TAU / n as f64 + wrong);
        Isometry3::new(Vector3::new(1.0 + 3.0 * wrong, wrong, 0.0), turn)
    };
    let noise = || {
        let (t, r) = (0.05, 0.01);
        NoiseModel::Diagonal(DVector::from_vec(vec![t, t, t, r, r, r]))
    };
    let mut solver = Isam2Solver::new(Isam2Config::default());
    let mut pose = Isometry3::identity();
    for k in 0..n {
        let key = Key(k as u64);
        let mut factors: Vec<Box<dyn Factor>> = Vec::new();
        if k == 0 {
            let origin = Variable::Pose3(pose);
            factors.push(Box::new(PriorFactor::new(key, origin, noise())));
        } else {
            pose *= step(k);
            let moved = Variable::Pose3(step(k));
            let before = Key(k as u64 - 1);
            factors.push(Box::new(BetweenFactor::new(before, key, moved, noise())));
        }
        if k == n - 1 {
            let moved = Variable::Pose3(step(0));
            factors.push(Box::new(BetweenFactor::new(key, Key(0), moved, noise())));
        }
        let mut values = Values::new();
        values.insert(key, Variable::Pose3(pose));
        solver.update(factors, values).unwrap();
    }
    let positions = |solver: &Isam2Solver| -> Vec<Vector3<f64>> {
        let pose = |k| solver.estimate_pose3(&Key(k)).unwrap();
        (0..n as u64).map(|k| pose(k).translation.vector).collect()
    };
    let (incremental, cost) = (positions(&solver), solver.total_error());
    let best = solver.optimize_batch().unwrap();
    assert!(cost < 1.01 * best, "{cost} {best}");
    for (a, b) in incremental.iter().zip(positions(&solver)) {
        assert!((a - b).norm() < 2e-3, "{a} {b}");
    }
}

/// A variable without factors keeps its value. A chain without a prior keeps its centre up
/// to rounding (1e-16) over damping (1e-11), and its length, which is measured, exactly.
#[test]
fn undetermined_variables_stay_where_they_are() {
    let mut solver = Isam2Solver::new(Isam2Config::default());
    let mut values = Values::new();
    for (k, v) in [(0, 0.0), (1, 0.8), (7, 5.0)] {
        values.insert(Key(k), scalar(v));
    }
    let row = Row {
        i: Some(0),
        j: 1,
        value: 1.0,
        sigma: 1e3,
    };
    solver.update(vec![row.factor()], values).unwrap();
    let [x0, x1, x7] = [0, 1, 7].map(|k| value(&solver, k));
    assert_eq!(x7, 5.0);
    assert!((x1 - x0 - 1.0).abs() < 1e-10, "{x0} {x1}");
    assert!((x0 + 0.1).abs() < 1e-5, "{x0}");
}

/// A chain with a stiff step of 1 cm and an origin that is known to 100 m only: weak,
/// but determined, so the start value does not matter.
#[test]
fn a_weak_prior_is_not_damped_away() {
    let n = 30;
    let mut solver = Isam2Solver::new(Isam2Config::default());
    let (mut factors, mut values) = (Vec::new(), Values::new());
    for k in 0..n {
        let (i, value, sigma) = match k {
            0 => (None, 0.0, 1e2),
            _ => (Some(k - 1), 1.0, 1e-2),
        };
        let row = Row {
            i,
            j: k,
            value,
            sigma,
        };
        factors.push(row.factor());
        values.insert(Key(k as u64), scalar(k as f64 + 50.0));
    }
    solver.update(factors, values).unwrap();
    for k in 0..n {
        let got = value(&solver, k);
        assert!((got - k as f64).abs() < 1e-6, "x{k} = {got}");
    }
}

/// After a value that is not a number, a new value makes the solver work again.
#[test]
fn a_failed_update_can_be_repaired() {
    let mut solver = Isam2Solver::new(Isam2Config::default());
    let row = |i, j, value| {
        let sigma = 0.1;
        Row { i, j, value, sigma }.factor()
    };
    let one = |k, v| {
        let mut values = Values::new();
        values.insert(Key(k), scalar(v));
        values
    };
    solver.update(vec![row(None, 0, 1.0)], one(0, 0.0)).unwrap();
    let step = vec![row(Some(0), 1, 1.0)];
    assert!(solver.update(step, one(1, f64::NAN)).is_err());
    assert!((value(&solver, 0) - 1.0).abs() < 1e-9);
    solver.update(Vec::new(), one(1, 7.0)).unwrap();
    assert!((value(&solver, 0) - 1.0).abs() < 1e-9);
    assert!((value(&solver, 1) - 2.0).abs() < 1e-9);
}

/// A new value for an old variable is where the solution starts again.
#[test]
fn values_can_be_replaced() {
    let mut solver = Isam2Solver::new(Isam2Config::default());
    let row = |i, j, value| {
        let sigma = 0.1;
        Row { i, j, value, sigma }.factor()
    };
    let mut values = Values::new();
    values.insert(Key(0), scalar(0.0));
    values.insert(Key(1), scalar(0.0));
    let factors = vec![row(None, 0, 1.0), row(Some(0), 1, 1.0)];
    solver.update(factors, values).unwrap();
    let mut again = Values::new();
    again.insert(Key(0), scalar(50.0));
    solver.update(Vec::new(), again).unwrap();
    assert!((value(&solver, 0) - 1.0).abs() < 1e-7);
    assert!((value(&solver, 1) - 2.0).abs() < 1e-7);
}

/// A measurement that is not a number is an error, and the estimate stays as it was.
#[test]
fn a_measurement_that_is_no_number_is_an_error() {
    let mut solver = Isam2Solver::new(Isam2Config::default());
    let mut values = Values::new();
    values.insert(Key(0), scalar(0.0));
    let row = Row {
        i: None,
        j: 0,
        value: f64::NAN,
        sigma: 0.1,
    };
    assert!(solver.update(vec![row.factor()], values).is_err());
    assert_eq!(value(&solver, 0), 0.0);
}

/// `A x + B y - c` for two variables with two elements.
struct Affine {
    keys: [Key; 2],
    parts: [DMatrix<f64>; 2],
    c: DVector<f64>,
    noise: NoiseModel,
}

impl Factor for Affine {
    fn keys(&self) -> &[Key] {
        &self.keys
    }

    fn dim(&self) -> usize {
        2
    }

    fn error(&self, values: &Values) -> DVector<f64> {
        let [x, y] = self.keys.map(|k| values.get(&k).unwrap().to_vector());
        &self.parts[0] * x + &self.parts[1] * y - &self.c
    }

    fn noise_model(&self) -> &NoiseModel {
        &self.noise
    }

    fn jacobians(&self, _: &Values) -> Option<Vec<DMatrix<f64>>> {
        Some(self.parts.to_vec())
    }
}

/// With both keys the same the factor is `(A + B) x - c`.
#[test]
fn a_factor_may_name_a_variable_twice() {
    let factor = || Affine {
        keys: [Key(4), Key(4)],
        parts: [
            DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 0.5, 3.0]),
            DMatrix::from_row_slice(2, 2, &[2.0, -1.0, 4.0, 1.0]),
        ],
        c: DVector::from_vec(vec![5.0, 1.0]),
        noise: NoiseModel::Isotropic(0.5, 2),
    };
    let prior = Variable::Vector(DVector::from_vec(vec![3.0, -2.0]));
    let mut values = Values::new();
    values.insert(Key(4), Variable::Vector(DVector::zeros(2)));
    let mut solver = Isam2Solver::new(Isam2Config::default());
    let factors: Vec<Box<dyn Factor>> = vec![
        Box::new(factor()),
        Box::new(PriorFactor::new(Key(4), prior.clone(), NoiseModel::Unit(2))),
    ];
    solver.update(factors, values).unwrap();

    let a = &factor().parts[0] + &factor().parts[1];
    let h = a.tr_mul(&a) * 4.0 + DMatrix::identity(2, 2);
    let b = a.tr_mul(&factor().c) * 4.0 + prior.to_vector();
    let want = h.cholesky().unwrap().solve(&b);
    let got = solver.estimate(&Key(4)).unwrap().to_vector();
    assert!((&got - &want).norm() < 1e-9, "{got} {want}");
}
