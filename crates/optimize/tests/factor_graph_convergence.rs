//! When the factor graph solvers stop, and that the answer does not depend on the units
//! of the caller.

use cv_optimize::factor_graph::{
    Factor, FactorGraph, GNConfig, Key, LMParams, NoiseModel, Values, Variable, numerical_jacobians,
};
use cv_optimize::factors::{
    BearingFactor, BetweenFactor, PriorFactor, ProjectionFactor, RangeFactor,
};
use nalgebra::{DMatrix, DVector, Isometry3, Point3, Vector2, Vector3};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

fn both(graph: &FactorGraph, initial: &Values) -> [(&'static str, Values); 2] {
    let lm = graph.optimize_lm(initial, &LMParams::default());
    let gn = graph.optimize_gn(initial, &GNConfig::default());
    [("lm", lm.unwrap()), ("gn", gn.unwrap())]
}

fn vector(v: &[f64]) -> Variable {
    Variable::Vector(DVector::from_column_slice(v))
}

/// A scalar residual `f(x)` with its derivative, which counts how often it is asked for.
struct Counted {
    key: Key,
    f: fn(f64) -> (f64, f64),
    noise: NoiseModel,
    linearized: Arc<AtomicUsize>,
}

impl Counted {
    fn graph(f: fn(f64) -> (f64, f64)) -> (FactorGraph, Arc<AtomicUsize>) {
        let linearized = Arc::new(AtomicUsize::new(0));
        let mut graph = FactorGraph::new();
        graph.add(Self {
            key: Key(0),
            f,
            noise: NoiseModel::Unit(1),
            linearized: linearized.clone(),
        });
        (graph, linearized)
    }

    fn at(&self, values: &Values) -> (f64, f64) {
        (self.f)(values.get(&self.key).unwrap().to_vector()[0])
    }
}

impl Factor for Counted {
    fn keys(&self) -> &[Key] {
        std::slice::from_ref(&self.key)
    }
    fn dim(&self) -> usize {
        1
    }
    fn error(&self, values: &Values) -> DVector<f64> {
        DVector::from_element(1, self.at(values).0)
    }
    fn noise_model(&self) -> &NoiseModel {
        &self.noise
    }
    fn jacobians(&self, values: &Values) -> Option<Vec<DMatrix<f64>>> {
        self.linearized.fetch_add(1, Ordering::Relaxed);
        Some(vec![DMatrix::from_element(1, 1, self.at(values).1)])
    }
}

fn scalar(x: f64) -> Values {
    let mut values = Values::new();
    values.insert(Key(0), Variable::Scalar(x));
    values
}

fn value(values: &Values) -> f64 {
    values.get(&Key(0)).unwrap().to_vector()[0]
}

/// At the minimum no step lowers the cost. Each was refused and the next one tried, with
/// a new linearisation, until the iterations ran out: 100 of them here.
#[test]
fn lm_stops_when_it_starts_at_the_minimum() {
    // The cost of the second is not zero at its minimum, x = 1.
    let residuals: [fn(f64) -> (f64, f64); 2] = [
        |x| (x - 1.0, 1.0),
        |x| {
            (
                (3.0 + (x - 1.0).powi(2)).sqrt(),
                (x - 1.0) / (3.0 + (x - 1.0).powi(2)).sqrt(),
            )
        },
    ];
    for f in residuals {
        let (graph, linearized) = Counted::graph(f);
        let solution = graph.optimize_lm(&scalar(1.0), &LMParams::default());
        assert_eq!(value(&solution.unwrap()), 1.0);
        let count = linearized.load(Ordering::Relaxed);
        assert!(count <= 2, "{count} linearisations at the minimum");
    }
}

/// A refused step leaves the values as they were, and the linear system with them.
/// The undamped step for `atan(x) = 0` diverges from x = 20, so many are refused.
#[test]
fn lm_linearizes_only_after_a_step_was_taken() {
    let (graph, linearized) = Counted::graph(|x| (x.atan(), 1.0 / (1.0 + x * x)));
    let one = LMParams {
        max_iters: 3,
        ..LMParams::default()
    };
    let solution = graph.optimize_lm(&scalar(20.0), &one).unwrap();
    assert_eq!(value(&solution), 20.0, "the first steps are refused");
    assert_eq!(linearized.load(Ordering::Relaxed), 1);

    let solution = graph.optimize_lm(&scalar(20.0), &LMParams::default());
    assert!(value(&solution.unwrap()).abs() < 1e-9);
}

/// A cost that is not a number at the start cannot be compared with anything.
#[test]
fn lm_reports_a_start_without_a_finite_cost() {
    let (graph, _) = Counted::graph(|x| (x, 1.0));
    let result = graph.optimize_lm(&scalar(f64::NAN), &LMParams::default());
    assert!(result.is_err());
}

const ANCHORS: [[f64; 2]; 3] = [[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]];

/// Three known points and the distances from them to a fourth at (1, 2).
fn trilateration(scale: f64, wrap: fn(RangeFactor) -> Box<dyn Factor>) -> (FactorGraph, Values) {
    let mut graph = FactorGraph::new();
    let mut initial = Values::new();
    for (i, a) in ANCHORS.iter().enumerate() {
        let key = Key(i as u64);
        let anchor = Variable::Point2([a[0] * scale, a[1] * scale]);
        let distance = (a[0] - 1.0f64).hypot(a[1] - 2.0) * scale;
        let noise = NoiseModel::Isotropic(1e-3 * scale, 2);
        graph.add(PriorFactor::new(key, anchor.clone(), noise));
        let noise = NoiseModel::Isotropic(0.1 * scale, 1);
        graph.add(Boxed(wrap(RangeFactor::new(key, Key(9), distance, noise))));
        initial.insert(key, anchor);
    }
    initial.insert(Key(9), Variable::Point2([3.0 * scale, scale]));
    (graph, initial)
}

struct Boxed(Box<dyn Factor>);

impl Factor for Boxed {
    fn keys(&self) -> &[Key] {
        self.0.keys()
    }
    fn dim(&self) -> usize {
        self.0.dim()
    }
    fn error(&self, values: &Values) -> DVector<f64> {
        self.0.error(values)
    }
    fn noise_model(&self) -> &NoiseModel {
        self.0.noise_model()
    }
    fn jacobians(&self, values: &Values) -> Option<Vec<DMatrix<f64>>> {
        self.0.jacobians(values)
    }
}

/// A factor whose author gave no Jacobians.
struct NoJacobians(RangeFactor);

impl Factor for NoJacobians {
    fn keys(&self) -> &[Key] {
        self.0.keys()
    }
    fn dim(&self) -> usize {
        self.0.dim()
    }
    fn error(&self, values: &Values) -> DVector<f64> {
        self.0.error(values)
    }
    fn noise_model(&self) -> &NoiseModel {
        self.0.noise_model()
    }
}

/// The same problem in other units has the same answer in other units. At 1e-6 it used to
/// be (2.007, 2.097) with a cost of 157, returned as a success.
#[test]
fn the_answer_does_not_depend_on_the_unit_of_length() {
    let kinds: [fn(RangeFactor) -> Box<dyn Factor>; 2] =
        [|f| Box::new(f), |f| Box::new(NoJacobians(f))];
    for (kind, wrap) in kinds.into_iter().enumerate() {
        for scale in [1e9, 1e3, 1.0, 1e-3, 1e-5, 1e-6, 1e-8] {
            let (graph, initial) = trilateration(scale, wrap);
            for (method, solution) in both(&graph, &initial) {
                let p = solution.get(&Key(9)).unwrap().to_vector() / scale;
                let off = (p[0] - 1.0).hypot(p[1] - 2.0);
                let cost = graph.total_error(&solution);
                assert!(
                    off < 1e-6 && cost < 1e-9,
                    "{method}, kind {kind}, scale {scale:e}: {p}, cost {cost:e}"
                );
            }
        }
    }
}

/// Nor on the size of the noise, as long as its proportions stay the same.
#[test]
fn a_linear_problem_is_solved_at_every_scale_of_values_and_noise() {
    for (scale, sigma) in [
        (1.0, 1.0),
        (1e-8, 1e-8),
        (1e-8, 1.0),
        (1.0, 1e5),
        (1e6, 1e-3),
    ] {
        let mut graph = FactorGraph::new();
        let noise = || NoiseModel::Isotropic(sigma, 2);
        graph.add(PriorFactor::new(Key(0), vector(&[scale, 0.0]), noise()));
        let step = vector(&[scale, scale]);
        graph.add(BetweenFactor::new(Key(0), Key(1), step, noise()));
        let mut initial = Values::new();
        initial.insert(Key(0), vector(&[0.0, 0.0]));
        initial.insert(Key(1), vector(&[0.0, 0.0]));
        for (method, solution) in both(&graph, &initial) {
            let a = solution.get(&Key(0)).unwrap().to_vector() / scale;
            let b = solution.get(&Key(1)).unwrap().to_vector() / scale;
            let off = (a[0] - 1.0).hypot(a[1]).max((b[0] - 2.0).hypot(b[1] - 1.0));
            assert!(off < 1e-9, "{method}, {scale:e}, sigma {sigma:e}: {a} {b}");
        }
    }
}

/// Points held in place by a very small sigma, at coordinates as large as those of a map.
/// The rounding of such a prior is large beside everything else in standard deviations, but
/// that says nothing about the point that is measured from them: its first step of a
/// metre passed for rounding error and was the last.
#[test]
fn fixed_points_with_large_coordinates_do_not_end_the_search() {
    for sigma in [1e-3, 1e-6, 1e-9] {
        let origin = [5e6, 4e6];
        let mut graph = FactorGraph::new();
        let mut initial = Values::new();
        for (i, a) in ANCHORS.iter().enumerate() {
            let key = Key(i as u64);
            let anchor = Variable::Point2([origin[0] + a[0], origin[1] + a[1]]);
            let noise = NoiseModel::Isotropic(sigma, 2);
            graph.add(PriorFactor::new(key, anchor.clone(), noise));
            let distance = (a[0] - 1.0f64).hypot(a[1] - 2.0);
            graph.add(RangeFactor::new(key, Key(9), distance, NoiseModel::Unit(1)));
            initial.insert(key, anchor);
        }
        let start = Variable::Point2([origin[0] + 3.0, origin[1] + 1.0]);
        initial.insert(Key(9), start);
        for (method, solution) in both(&graph, &initial) {
            let p = solution.get(&Key(9)).unwrap().to_vector();
            let off = (p[0] - origin[0] - 1.0).hypot(p[1] - origin[1] - 2.0);
            assert!(off < 1e-6, "{method}, sigma {sigma:e}: off by {off:e}");
        }
    }
}

/// A chain with exact steps hangs on a weak prior at 1 and starts at 0, so all of it has to
/// move together. The damping, a share of the strong information in the steps, holds it
/// back, and a cost that has nothing to do with it makes the little that is left look
/// negligible. The search used to end at 0.
#[test]
fn lm_moves_a_stiff_chain_to_its_weak_prior() {
    for (sigma, outlier) in [(1e-3, 0.0), (1e-3, 1e3), (1e-4, 1e3), (1e-5, 1e2)] {
        let mut graph = FactorGraph::new();
        let mut initial = Values::new();
        let prior = |key, x| PriorFactor::new(Key(key), Variable::Scalar(x), NoiseModel::Unit(1));
        graph.add(prior(0, 1.0));
        for i in 0..50 {
            initial.insert(Key(i), Variable::Scalar(i as f64));
            if i > 0 {
                let noise = NoiseModel::Isotropic(sigma, 1);
                let step = Variable::Scalar(1.0);
                graph.add(BetweenFactor::new(Key(i - 1), Key(i), step, noise));
            }
        }
        // Two measurements that contradict each other, with a cost of 2 outlier^2.
        initial.insert(Key(100), Variable::Scalar(0.0));
        graph.add(prior(100, -outlier));
        graph.add(prior(100, outlier));
        for (method, solution) in both(&graph, &initial) {
            for i in [0, 49] {
                let x = solution.get(&Key(i)).unwrap().to_vector()[0];
                let off = (x - (i as f64 + 1.0)).abs();
                // The promised accuracy: `tolerance` standard deviations per unit of residual.
                let allowed = 1e-6 * outlier.max(1.0) * 2.0;
                assert!(
                    off < allowed,
                    "{method}, sigma {sigma:e}, outlier {outlier:e}: point {i} off by {off:e}"
                );
            }
        }
    }
}

/// The residual of a point behind the camera is a constant of 1e6 pixels that no step can
/// change. It is no measure for the steps of everything else: with a pixel noise of 0.01 the
/// search ended with each distance off by many standard deviations.
#[test]
fn a_point_behind_the_camera_does_not_end_the_search() {
    let (mut graph, mut initial) = trilateration(1.0, |f| Box::new(f));
    initial.insert(Key(10), Variable::Pose3(Isometry3::identity()));
    initial.insert(Key(11), Variable::Point3(Point3::new(0.0, 0.0, -1.0)));
    let noise = NoiseModel::Isotropic(0.01, 2);
    let pixel = Vector2::new(320.0, 240.0);
    graph.add(ProjectionFactor::new(
        Key(10),
        Key(11),
        pixel,
        500.0,
        500.0,
        320.0,
        240.0,
        noise,
    ));
    for (method, solution) in both(&graph, &initial) {
        let p = solution.get(&Key(9)).unwrap().to_vector();
        let off = (p[0] - 1.0).hypot(p[1] - 2.0);
        assert!(off < 1e-6, "{method}: off by {off:e}");
    }
}

/// Without a prior the origin is free. The differences still have one answer, also when
/// the information is far below the constant 1e-6 that used to be added to it.
#[test]
fn a_graph_without_an_origin_keeps_its_shape() {
    for sigma in [1e-3, 1.0, 1e5] {
        let mut graph = FactorGraph::new();
        let noise = || NoiseModel::Isotropic(sigma, 3);
        for i in 0..4 {
            let step = vector(&[1.0, 0.5, -0.25]);
            graph.add(BetweenFactor::new(Key(i), Key(i + 1), step, noise()));
        }
        let mut initial = Values::new();
        for i in 0..5 {
            initial.insert(Key(i), vector(&[0.0; 3]));
        }
        for (method, solution) in both(&graph, &initial) {
            let at = |i| solution.get(&Key(i)).unwrap().to_vector();
            let off = (at(4) - at(0) - DVector::from_vec(vec![4.0, 2.0, -1.0])).norm();
            assert!(off < 1e-6, "{method}, sigma {sigma:e}: off by {off:e}");
        }
    }
}

/// The step of the differences has to be small beside the distances in the problem. The
/// direction to a point 1e-8 away was differenced over 2e-5.
#[test]
fn numerical_jacobians_fit_the_size_of_the_values() {
    for scale in [1.0, 1e-3, 1e-6, 1e-8] {
        let noise = NoiseModel::Unit(2);
        let factor = BearingFactor::new(Key(0), Key(1), Vector2::new(0.1, 0.2), noise);
        let mut values = Values::new();
        values.insert(Key(0), Variable::Pose3(Isometry3::identity()));
        let point = Vector3::new(2.0, 0.0, 0.0) * scale;
        values.insert(Key(1), Variable::Point3(Point3::from(point)));
        let jacobian = &numerical_jacobians(&factor, &values)[1] * scale;
        // On the x axis: d(azimuth) = dy / x and d(elevation) = dz / x.
        let expected = DMatrix::from_row_slice(2, 3, &[0.0, 0.5, 0.0, 0.0, 0.0, 0.5]);
        let off = (&jacobian - expected).abs().max();
        assert!(off < 1e-6, "scale {scale:e}: {jacobian}");
    }
}

/// A value of (almost) zero says nothing about the scale of the function. A step in
/// proportion to it would drown in the rounding of the constant.
#[test]
fn numerical_jacobians_survive_values_near_zero() {
    let f: fn(f64) -> (f64, f64) = |x| ((x + 0.3).sin() + 2.0, 0.0);
    for x in [0.0, 1e-300, 1e-17, -1e-12, 1e-9, 1e-6] {
        let factor = Counted {
            key: Key(0),
            f,
            noise: NoiseModel::Unit(1),
            linearized: Arc::default(),
        };
        let slope = numerical_jacobians(&factor, &scalar(x))[0][(0, 0)];
        assert!((slope - (x + 0.3).cos()).abs() < 1e-8, "at {x:e}: {slope}");
    }
}
