//! The solvers compute numerical Jacobians on one shared copy of the values,
//! perturbing a variable and putting it back. A perturbation left behind would
//! change the Jacobians of the factors that follow, so the result must be
//! identical to the bit to the one of factors that hand out Jacobians computed
//! on a copy of their own.

use cv_optimize::factor_graph::{
    Factor, FactorGraph, GNConfig, Key, LMParams, NoiseModel, Values, Variable, numerical_jacobians,
};
use cv_optimize::factors::{BetweenFactor, PriorFactor, RangeFactor};
use cv_optimize::isam2::{Isam2Config, Isam2Solver};
use nalgebra::{DMatrix, DVector, Isometry3, Point3, Vector3};

/// Gives the wrapped factor "analytic" Jacobians, taken on a fresh copy.
struct OwnCopy(Box<dyn Factor>);

impl Factor for OwnCopy {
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
        Some(numerical_jacobians(self.0.as_ref(), values))
    }
}

struct Shared(Box<dyn Factor>);

impl Factor for Shared {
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

fn step() -> Isometry3<f64> {
    Isometry3::new(
        Vector3::new(1.0, 0.1, -0.05),
        Vector3::new(0.02, -0.01, 0.2),
    )
}

/// A chain of poses with a loop closure that does not quite fit, and ranges
/// from every pose to one landmark.
fn problem(poses: u64) -> (Vec<Box<dyn Factor>>, Values) {
    let landmark = Key(1000);
    let noise = |s: f64| NoiseModel::Isotropic(s, 6);
    let mut factors: Vec<Box<dyn Factor>> = vec![Box::new(PriorFactor::new(
        Key(0),
        Variable::Pose3(Isometry3::identity()),
        noise(0.01),
    ))];
    let mut values = Values::new();
    let mut truth = Isometry3::identity();
    for i in 0..poses {
        let off = 0.03 * (i as f64 * 1.7).sin();
        let nudge = Isometry3::new(Vector3::new(off, -off, off), Vector3::new(off, off, -off));
        values.insert(Key(i), Variable::Pose3(truth * nudge));
        if i > 0 {
            factors.push(Box::new(BetweenFactor::new(
                Key(i - 1),
                Key(i),
                Variable::Pose3(step()),
                noise(0.1),
            )));
        }
        let range = (truth.translation.vector - Vector3::new(2.0, 3.0, 1.0)).norm();
        factors.push(Box::new(RangeFactor::new(
            Key(i),
            landmark,
            range,
            NoiseModel::Isotropic(0.1, 1),
        )));
        truth *= step();
    }
    values.insert(landmark, Variable::Point3(Point3::new(2.1, 2.8, 1.1)));
    let mut closure = Isometry3::identity();
    for _ in 1..poses {
        closure *= step();
    }
    closure.translation.vector.x += 0.05;
    factors.push(Box::new(BetweenFactor::new(
        Key(0),
        Key(poses - 1),
        Variable::Pose3(closure),
        noise(0.1),
    )));
    (factors, values)
}

fn bits(values: &Values) -> Vec<(u64, Vec<u64>)> {
    let mut all: Vec<_> = values
        .values
        .iter()
        .map(|(k, v)| {
            let coordinates = match v {
                Variable::Pose3(p) => {
                    let q = p.rotation.coords;
                    let t = p.translation.vector;
                    vec![t.x, t.y, t.z, q.x, q.y, q.z, q.w]
                }
                other => other.to_vector().iter().copied().collect(),
            };
            (k.0, coordinates.iter().map(|c| c.to_bits()).collect())
        })
        .collect();
    all.sort();
    all
}

#[test]
fn a_shared_copy_of_the_values_changes_nothing() {
    let (mut shared, mut own) = (FactorGraph::new(), FactorGraph::new());
    let (factors, values) = problem(8);
    for f in factors {
        shared.add(Shared(f));
    }
    for f in problem(8).0 {
        own.add(OwnCopy(f));
    }
    let gn = |g: &FactorGraph| g.optimize_gn(&values, &GNConfig::default()).unwrap();
    let lm = |g: &FactorGraph| g.optimize_lm(&values, &LMParams::default()).unwrap();
    assert_eq!(bits(&gn(&shared)), bits(&gn(&own)));
    assert_eq!(bits(&lm(&shared)), bits(&lm(&own)));
    assert_ne!(bits(&gn(&shared)), bits(&values), "the solver did not move");

    let isam = |wrap: fn(Box<dyn Factor>) -> Box<dyn Factor>| {
        let mut solver = Isam2Solver::new(Isam2Config::default());
        let (factors, values) = problem(8);
        let factors = factors.into_iter().map(wrap).collect();
        solver.update(factors, values.clone()).unwrap();
        let mut out = Values::new();
        for k in values.keys() {
            out.insert(*k, solver.estimate(k).unwrap().clone());
        }
        bits(&out)
    };
    assert_eq!(
        isam(|f| Box::new(Shared(f))),
        isam(|f| Box::new(OwnCopy(f)))
    );
}
