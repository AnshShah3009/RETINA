//! GTSAM-equivalent factor graph framework for nonlinear least-squares optimization.
//!
//! Provides a type-safe, extensible factor graph with Gauss-Newton and
//! Levenberg-Marquardt solvers. Variables live on manifolds (SE(3), R^n, etc.)
//! and are updated via the retract/local operations.

use crate::block_cholesky::dense_cholesky_solve;
use crate::differences::derivative;
use crate::variable_cholesky::{MIN_PIVOT, VariableCholesky};
use nalgebra::{DMatrix, DVector, Isometry3, Point3, Vector3};
use rayon::prelude::*;
use std::collections::HashMap;

// ── Key ──────────────────────────────────────────────────────────────────────

/// Type-safe variable key (GTSAM-style symbol encoding).
///
/// The upper 8 bits store an ASCII character symbol, the lower 56 bits store
/// a numeric index.  For example `Key::symbol('x', 0)` produces a unique key
/// for the first pose variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Key(pub u64);

impl Key {
    /// Create a key from a character symbol and index: `Key::symbol('x', 0)`.
    pub fn symbol(c: char, idx: u64) -> Self {
        Key((c as u64) << 56 | idx)
    }

    /// Extract the numeric index (lower 56 bits).
    pub fn index(&self) -> u64 {
        self.0 & 0x00ffffffffffffff
    }

    /// Extract the symbol character (upper 8 bits).
    pub fn symbol_char(&self) -> char {
        ((self.0 >> 56) & 0xff) as u8 as char
    }
}

impl std::fmt::Display for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}{}", self.symbol_char(), self.index())
    }
}

// ── Variable ─────────────────────────────────────────────────────────────────

/// Variable types that can live in a [`Values`] container.
#[derive(Debug, Clone)]
pub enum Variable {
    /// 2-D pose: (x, y, theta).
    Pose2(Vector3<f64>),
    /// 3-D rigid-body pose in SE(3).
    Pose3(Isometry3<f64>),
    /// 2-D Euclidean point.
    Point2([f64; 2]),
    /// 3-D Euclidean point.
    Point3(Point3<f64>),
    /// Scalar value.
    Scalar(f64),
    /// Arbitrary-dimension vector.
    Vector(DVector<f64>),
}

impl Variable {
    /// Tangent-space dimension of this variable.
    pub fn dim(&self) -> usize {
        match self {
            Variable::Pose2(_) => 3,
            Variable::Pose3(_) => 6,
            Variable::Point2(_) => 2,
            Variable::Point3(_) => 3,
            Variable::Scalar(_) => 1,
            Variable::Vector(v) => v.len(),
        }
    }

    /// Linearisation point as a flat vector (used internally by the solver).
    pub fn to_vector(&self) -> DVector<f64> {
        match self {
            Variable::Pose2(v) => DVector::from_column_slice(v.as_slice()),
            Variable::Pose3(iso) => {
                let t = iso.translation.vector;
                let r = iso.rotation.scaled_axis();
                DVector::from_vec(vec![t.x, t.y, t.z, r.x, r.y, r.z])
            }
            Variable::Point2(p) => DVector::from_vec(vec![p[0], p[1]]),
            Variable::Point3(p) => DVector::from_vec(vec![p.x, p.y, p.z]),
            Variable::Scalar(s) => DVector::from_vec(vec![*s]),
            Variable::Vector(v) => v.clone(),
        }
    }

    /// Manifold retraction: `self (+) delta`.
    ///
    /// For Euclidean variables this is plain addition.  For SE(3) the delta is
    /// applied as a right-side exponential map update.
    pub fn retract(&self, delta: &DVector<f64>) -> Variable {
        match self {
            Variable::Pose2(v) => Variable::Pose2(v + Vector3::new(delta[0], delta[1], delta[2])),
            Variable::Pose3(iso) => {
                let dt = Vector3::new(delta[0], delta[1], delta[2]);
                let dr = Vector3::new(delta[3], delta[4], delta[5]);
                let d_iso = Isometry3::new(dt, dr);
                Variable::Pose3(iso * d_iso)
            }
            Variable::Point2(p) => Variable::Point2([p[0] + delta[0], p[1] + delta[1]]),
            Variable::Point3(p) => {
                Variable::Point3(Point3::new(p.x + delta[0], p.y + delta[1], p.z + delta[2]))
            }
            Variable::Scalar(s) => Variable::Scalar(s + delta[0]),
            Variable::Vector(v) => Variable::Vector(v + delta),
        }
    }

    /// Local coordinates: tangent-space difference `other (-) self`.
    pub fn local(&self, other: &Variable) -> DVector<f64> {
        match (self, other) {
            (Variable::Pose3(a), Variable::Pose3(b)) => {
                let d = a.inverse() * b;
                let t = d.translation.vector;
                let r = d.rotation.scaled_axis();
                DVector::from_vec(vec![t.x, t.y, t.z, r.x, r.y, r.z])
            }
            // The heading is an angle, so its difference is wrapped to
            // [-π, π), as `BetweenFactor` already does for its Pose2 residual.
            // A plain subtraction made `π - 0.01` and `-π + 0.01` differ by
            // -6.26 rad instead of 0.02, so a `PriorFactor<Pose2>` the value
            // satisfies reported a 2π heading error, and iSAM2's
            // relinearisation test (which also calls `local`) saw a 2π change.
            (Variable::Pose2(a), Variable::Pose2(b)) => {
                let d = b - a;
                let theta = (d.z + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI)
                    - std::f64::consts::PI;
                DVector::from_vec(vec![d.x, d.y, theta])
            }
            _ => other.to_vector() - self.to_vector(),
        }
    }

    /// How many of the tangent directions, which come first, are not angles.
    fn num_lengths(&self) -> usize {
        match self {
            Variable::Pose2(_) => 2,
            Variable::Pose3(_) => 3,
            _ => self.dim(),
        }
    }

    /// How large the value is in each tangent direction, to judge the size of a step: the
    /// length of a position or vector, and 1 for an angle.
    fn sizes(&self) -> DVector<f64> {
        let mut sizes = DVector::from_element(self.dim(), 1.0);
        let lengths = self.num_lengths();
        let length = self.to_vector().rows(0, lengths).norm();
        sizes.rows_mut(0, lengths).fill(length);
        sizes
    }
}

// ── NoiseModel ───────────────────────────────────────────────────────────────

/// Gaussian noise model for a factor.
#[derive(Debug, Clone)]
pub enum NoiseModel {
    /// Diagonal covariance with per-component standard deviations.
    Diagonal(DVector<f64>),
    /// Isotropic noise: single sigma repeated `dim` times.
    Isotropic(f64, usize),
    /// Unit covariance (identity information).
    Unit(usize),
    /// Full covariance matrix.
    Full(DMatrix<f64>),
}

impl NoiseModel {
    /// Residual dimension.
    pub fn dim(&self) -> usize {
        match self {
            NoiseModel::Diagonal(v) => v.len(),
            NoiseModel::Isotropic(_, d) => *d,
            NoiseModel::Unit(d) => *d,
            NoiseModel::Full(m) => m.nrows(),
        }
    }

    /// Square-root information matrix (whitening matrix).
    ///
    /// For a noise model with covariance Sigma the square-root information is
    /// Sigma^{-1/2} such that whitened_error = sqrt_info * error.
    pub fn sqrt_information(&self) -> DMatrix<f64> {
        match self {
            NoiseModel::Diagonal(sigmas) => {
                let n = sigmas.len();
                let mut m = DMatrix::zeros(n, n);
                for i in 0..n {
                    m[(i, i)] = 1.0 / sigmas[i];
                }
                m
            }
            NoiseModel::Isotropic(sigma, dim) => DMatrix::identity(*dim, *dim) * (1.0 / sigma),
            NoiseModel::Unit(dim) => DMatrix::identity(*dim, *dim),
            NoiseModel::Full(cov) => {
                // Sigma^{-1/2} via Cholesky of Sigma^{-1}
                let n = cov.nrows();
                match cov.clone().try_inverse() {
                    Some(info) => match info.cholesky() {
                        Some(chol) => chol.l().transpose(),
                        None => DMatrix::identity(n, n),
                    },
                    None => DMatrix::identity(n, n),
                }
            }
        }
    }

    /// Information matrix (Sigma^{-1}).
    pub fn information(&self) -> DMatrix<f64> {
        let sq = self.sqrt_information();
        sq.transpose() * &sq
    }
}

// ── Factor trait ─────────────────────────────────────────────────────────────

/// Core factor trait.  Every factor computes an unwhitened residual and
/// provides its noise model and the keys of the variables it connects.
pub trait Factor: Send + Sync {
    /// Variable keys this factor depends on.
    fn keys(&self) -> &[Key];

    /// Residual dimension (unwhitened).
    fn dim(&self) -> usize;

    /// Unwhitened residual vector.
    fn error(&self, values: &Values) -> DVector<f64>;

    /// Noise model for this factor.
    fn noise_model(&self) -> &NoiseModel;

    /// Whitened error: `sqrt_info * error`.
    fn whitened_error(&self, values: &Values) -> DVector<f64> {
        let sqrt_info = self.noise_model().sqrt_information();
        sqrt_info * self.error(values)
    }

    /// Jacobians w.r.t. each connected variable.
    ///
    /// The default implementation returns empty (the solver will use numerical
    /// differentiation).  Override to provide analytical Jacobians.
    fn jacobians(&self, _values: &Values) -> Option<Vec<DMatrix<f64>>> {
        None
    }
}

/// Numerical Jacobians via central differences.
///
/// The step is 1e-5, or less where that is not small beside the values, as for
/// positions of micrometres in metres.
pub fn numerical_jacobians(factor: &dyn Factor, values: &Values) -> Vec<DMatrix<f64>> {
    numerical_jacobians_in(factor, &mut values.clone())
}

/// [`numerical_jacobians`] on a set of values it may change: each variable is
/// perturbed in place and put back, so `values` is the same afterwards.
///
/// A solver makes one copy of the values it needs and passes it for every factor. A
/// copy of all per perturbation made one linearisation cost factors x variables.
pub(crate) fn numerical_jacobians_in(
    factor: &dyn Factor,
    values: &mut Values,
) -> Vec<DMatrix<f64>> {
    let keys = factor.keys().to_vec();
    let m = factor.error(values).len();

    let mut jacobians = Vec::with_capacity(keys.len());
    for key in &keys {
        let var = values.get(key).expect("variable not found for key").clone();
        let n = var.dim();
        let sizes = var.sizes();
        let mut jac = DMatrix::zeros(m, n);

        for j in 0..n {
            let moved = |step: f64| {
                let mut delta = DVector::zeros(n);
                delta[j] = step;
                values.insert(*key, var.retract(&delta));
                factor.error(values)
            };
            jac.set_column(j, &derivative(moved, sizes[j]));
        }
        values.insert(*key, var);
        jacobians.push(jac);
    }
    jacobians
}

// ── Values ───────────────────────────────────────────────────────────────────

/// Container for variable estimates.
#[derive(Debug, Clone, Default)]
pub struct Values {
    pub values: HashMap<Key, Variable>,
}

impl Values {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, key: Key, value: Variable) {
        self.values.insert(key, value);
    }

    pub fn get(&self, key: &Key) -> Option<&Variable> {
        self.values.get(key)
    }

    pub fn contains(&self, key: &Key) -> bool {
        self.values.contains_key(key)
    }

    /// Whether every key in `keys` has a value.
    ///
    /// A factor may legally name a variable that has no value yet: graphs are
    /// built incrementally, and the constraint that reaches the next pose is
    /// usually added with the current one, before that pose's initial value
    /// arrives. Such a factor cannot be evaluated at this point, and the answer
    /// is to leave it out of every quantity computed from these values — not to
    /// demand a value from a factor that the linear system already skips.
    pub fn contains_all(&self, keys: &[Key]) -> bool {
        keys.iter().all(|k| self.values.contains_key(k))
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn keys(&self) -> impl Iterator<Item = &Key> {
        self.values.keys()
    }

    /// Convenience accessor for Pose3 variables.
    pub fn at_pose3(&self, key: &Key) -> Option<&Isometry3<f64>> {
        match self.values.get(key)? {
            Variable::Pose3(iso) => Some(iso),
            _ => None,
        }
    }

    /// Convenience accessor for Point3 variables.
    pub fn at_point3(&self, key: &Key) -> Option<&Point3<f64>> {
        match self.values.get(key)? {
            Variable::Point3(p) => Some(p),
            _ => None,
        }
    }

    /// Apply a stacked delta vector to all variables according to the given
    /// ordering, producing a new Values.
    pub fn retract(&self, delta: &DVector<f64>, ordering: &[Key]) -> Values {
        let mut result = self.clone();
        let mut offset = 0;
        for key in ordering {
            if let Some(var) = self.values.get(key) {
                let d = var.dim();
                let dv = delta.rows(offset, d).clone_owned();
                result.insert(*key, var.retract(&dv));
                offset += d;
            }
        }
        result
    }
}

// ── Solver configs ───────────────────────────────────────────────────────────

/// Configuration for Gauss-Newton optimization.
pub struct GNConfig {
    pub max_iters: usize,
    /// The solver ends with a step whose length, in standard deviations of the
    /// measurements, is at most this share of the length of the residual. This does not
    /// depend on the units of the variables.
    pub tolerance: f64,
}

impl Default for GNConfig {
    fn default() -> Self {
        Self {
            max_iters: 100,
            tolerance: 1e-6,
        }
    }
}

/// Configuration for Levenberg-Marquardt optimization.
pub struct LMParams {
    /// Most steps that are tried, whether they are taken or not.
    pub max_iters: usize,
    /// As in [`GNConfig::tolerance`].
    pub tolerance: f64,
    /// Damping of the first step, as a share of the diagonal of the normal equations.
    pub initial_lambda: f64,
    /// The damping is divided by this after a step was taken and multiplied by it when
    /// the step did not lower the cost.
    pub lambda_factor: f64,
}

impl Default for LMParams {
    fn default() -> Self {
        Self {
            max_iters: 100,
            tolerance: 1e-6,
            initial_lambda: 1e-3,
            lambda_factor: 10.0,
        }
    }
}

// ── FactorGraph ──────────────────────────────────────────────────────────────

/// A nonlinear factor graph.
#[derive(Default)]
pub struct FactorGraph {
    factors: Vec<Box<dyn Factor>>,
}

impl FactorGraph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a factor to the graph.
    pub fn add<F: Factor + 'static>(&mut self, factor: F) {
        self.factors.push(Box::new(factor));
    }

    pub fn len(&self) -> usize {
        self.factors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.factors.is_empty()
    }

    /// Total (squared) whitened error: sum of ||whitened_error||^2.
    ///
    /// Factors naming a variable that has no value are skipped, exactly as the
    /// solvers skip them. The two must agree: `total_error` is the cost that the
    /// normal equations of a step minimise, and the factors that contribute to one
    /// are the factors that contribute to the other. Evaluating an unevaluable
    /// factor panicked on the ready-made factors' `Values::get(..).expect(..)`, so
    /// `optimize_gn` succeeded on a graph that `optimize_lm` and `total_error`
    /// aborted on.
    pub fn total_error(&self, values: &Values) -> f64 {
        // Summed in the order of the factors, so the threads do not change the result.
        self.costs(values).iter().sum()
    }

    /// The share of each factor in [`Self::total_error`].
    fn costs(&self, values: &Values) -> Vec<f64> {
        self.factors
            .par_iter()
            .with_min_len(MIN_FACTORS)
            .map(|f| {
                if values.contains_all(f.keys()) {
                    f.whitened_error(values).norm_squared()
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// Build variable ordering from factor keys (deterministic, sorted).
    fn build_ordering(&self, values: &Values) -> Vec<Key> {
        let mut keys: Vec<Key> = values.values.keys().copied().collect();
        keys.sort_by_key(|k| k.0);
        keys
    }

    /// Linearises all factors that can be evaluated, and hands them to `add` in order.
    /// `position` numbers the variables.
    fn for_each_term(
        &self,
        values: &Values,
        position: &HashMap<Key, usize>,
        mut add: impl FnMut(&Term),
    ) {
        for chunk in self.factors.chunks(4096) {
            let terms: Vec<Option<Term>> = chunk
                .par_iter()
                .with_min_len(MIN_FACTORS)
                .map(|factor| Term::new(factor.as_ref(), values, position))
                .collect();
            terms.iter().flatten().for_each(&mut add);
        }
    }

    /// Standard deviations of a variable at the minimum `values`, one per tangent
    /// direction. `None` when the graph does not determine it.
    pub(crate) fn standard_deviations(&self, values: &Values, key: &Key) -> Option<DVector<f64>> {
        let dim = values.get(key)?.dim();
        let ordering = self.build_ordering(values);
        let mut system = NormalEquations::new(self, values, &ordering);
        system.linearize(values);
        let offset = system.offsets[*system.position.get(key)?];
        let mut unit = DMatrix::zeros(system.b.len(), dim);
        unit.view_mut((offset, 0), (dim, dim)).fill_with_identity();
        // Not `damping(0.0)`, which would hold directions that no factor depends on.
        let covariance = system.solve_for(&DVector::zeros(system.b.len()), unit)?;
        Some(DVector::from_fn(dim, |k, _| {
            covariance[(offset + k, k)].sqrt()
        }))
    }

    /// Gauss-Newton optimization.
    ///
    /// The part of the variables that the factors leave open, such as the origin of a
    /// chain without a prior, stays near its initial value.
    pub fn optimize_gn(&self, initial: &Values, config: &GNConfig) -> Result<Values, String> {
        let ordering = self.build_ordering(initial);
        let mut values = initial.clone();
        let mut system = NormalEquations::new(self, initial, &ordering);

        for _iter in 0..config.max_iters {
            system.linearize(&values);
            let dx = system.solve(&system.damping(0.0)).or_else(|| {
                // For a matrix that is not positive definite.
                let scale = system.diagonal_by_unit(&values);
                let mut shares = [1e-10, 1e-7, 1e-4].iter();
                shares.find_map(|&share| system.solve(&(share * &scale)))
            });
            let Some(dx) = dx else {
                return Err("Cholesky decomposition failed".into());
            };
            let settled = system.is_negligible(&dx, 0.0, config.tolerance);
            values = values.retract(&dx, &ordering);
            if settled {
                break;
            }
        }

        Ok(values)
    }

    /// Levenberg-Marquardt optimization.
    ///
    /// # Errors
    /// When the cost of the initial values is not finite, or no step can be computed.
    pub fn optimize_lm(&self, initial: &Values, config: &LMParams) -> Result<Values, String> {
        let ordering = self.build_ordering(initial);
        let mut values = initial.clone();
        let mut lambda = config.initial_lambda;
        let mut costs = self.costs(&values);
        if !costs.iter().sum::<f64>().is_finite() {
            return Err("the cost of the initial values is not finite".into());
        }
        let mut system = NormalEquations::new(self, initial, &ordering);
        let mut moved = true;
        // Whether the least damping was tried since the last step worth having.
        let mut freed = false;

        for _iter in 0..config.max_iters {
            if costs.iter().all(|&c| c == 0.0) {
                break;
            }
            if std::mem::take(&mut moved) {
                system.linearize(&values);
            }
            let step = system.solve(&system.damping(lambda));
            let mut settled = false;
            if let Some(dx) = &step {
                settled = system.is_negligible(dx, lambda, config.tolerance);
                let candidate = values.retract(dx, &ordering);
                let candidate_costs = self.costs(&candidate);
                // Factor by factor: beside the sum of all, a small decrease would drown in
                // the rounding of a large cost that does not change.
                let changes = candidate_costs
                    .iter()
                    .zip(&costs)
                    .map(|(new, old)| new - old);
                if changes.sum::<f64>() < 0.0 {
                    values = candidate;
                    costs = candidate_costs;
                    moved = true;
                }
            }
            if settled {
                // The damping may be what makes the step short: a share of the strong
                // information in a variable can hide a direction with little of it.
                if freed || lambda <= MIN_LAMBDA {
                    break;
                }
                freed = true;
                lambda = MIN_LAMBDA;
            } else if moved {
                freed = false;
                lambda /= config.lambda_factor;
            } else {
                if lambda > MAX_LAMBDA {
                    match step {
                        Some(_) => break,
                        None => return Err("Cholesky decomposition failed".into()),
                    }
                }
                lambda = lambda.max(MIN_LAMBDA) * config.lambda_factor;
            }
        }

        Ok(values)
    }
}

/// Bounds of the damping in [`FactorGraph::optimize_lm`]: less makes no difference, and
/// with more there is no step left.
const MIN_LAMBDA: f64 = 1e-12;
const MAX_LAMBDA: f64 = 1e16;

/// Fewest factors that are worth a parallel task.
const MIN_FACTORS: usize = 32;

/// Where each variable starts in a stacked vector, and the length of that at the end.
fn offsets<'a>(variables: impl Iterator<Item = &'a Variable>) -> Vec<usize> {
    let mut out = vec![0];
    for variable in variables {
        out.push(out[out.len() - 1] + variable.dim());
    }
    out
}

/// What one factor adds to the normal equations.
struct Term {
    /// Numbers of its variables.
    variables: Vec<usize>,
    /// `J'J` and `J'r` of the whitened Jacobian and residual, and `r'r`.
    h: DMatrix<f64>,
    b: DVector<f64>,
    cost: f64,
}

impl Term {
    /// `None` for a factor that names a variable without a value.
    fn new(factor: &dyn Factor, values: &Values, position: &HashMap<Key, usize>) -> Option<Self> {
        let keys = factor.keys();
        if !values.contains_all(keys) {
            return None;
        }
        let variables: Option<Vec<usize>> = keys.iter().map(|k| position.get(k).copied()).collect();
        let jacobians = factor.jacobians(values).unwrap_or_else(|| {
            let mut own = Values::new();
            for key in keys {
                own.insert(*key, values.values[key].clone());
            }
            numerical_jacobians_in(factor, &mut own)
        });
        let error = factor.error(values);
        let columns = jacobians.iter().map(DMatrix::ncols).sum();
        let mut jacobian = DMatrix::zeros(error.len(), columns);
        let mut column = 0;
        for j in &jacobians {
            jacobian.columns_mut(column, j.ncols()).copy_from(j);
            column += j.ncols();
        }
        let whitening = factor.noise_model().sqrt_information();
        let jacobian = &whitening * jacobian;
        let error = whitening * error;
        Some(Self {
            variables: variables?,
            h: jacobian.tr_mul(&jacobian),
            b: jacobian.tr_mul(&error),
            cost: error.norm_squared(),
        })
    }

    /// Row in the stacked vector for each row of `h`.
    fn rows(&self, offsets: &[usize]) -> Vec<usize> {
        let ranges = self.variables.iter().map(|&v| offsets[v]..offsets[v + 1]);
        ranges.flatten().collect()
    }
}

enum Hessian {
    Sparse(Box<VariableCholesky>),
    Dense(DMatrix<f64>),
}

/// The normal equations `H dx = -b` of a graph. The order of elimination is found once
/// and serves every linearisation.
struct NormalEquations<'a> {
    graph: &'a FactorGraph,
    ordering: &'a [Key],
    position: HashMap<Key, usize>,
    offsets: Vec<usize>,
    h: Hessian,
    diagonal: DVector<f64>,
    b: DVector<f64>,
    /// `r'r` where the factors were linearised, without those that no step can change,
    /// such as the observation of a point behind the camera.
    cost: f64,
    /// For each variable the squared length of `J x` of all its factors. The rounding of
    /// their residuals is proportional to its root.
    reach: Vec<f64>,
}

impl<'a> NormalEquations<'a> {
    fn new(graph: &'a FactorGraph, values: &Values, ordering: &'a [Key]) -> Self {
        let position: HashMap<Key, usize> =
            ordering.iter().enumerate().map(|(i, k)| (*k, i)).collect();
        let offsets = offsets(ordering.iter().filter_map(|k| values.get(k)));
        let dims: Vec<usize> = offsets.windows(2).map(|w| w[1] - w[0]).collect();
        let cliques: Vec<Vec<usize>> = graph
            .factors
            .iter()
            .filter_map(|f| f.keys().iter().map(|k| position.get(k).copied()).collect())
            .collect();
        let sparse = VariableCholesky::new(&dims, cliques.iter().map(Vec::as_slice));
        let h = if sparse.is_dense() {
            Hessian::Dense(DMatrix::zeros(0, 0))
        } else {
            Hessian::Sparse(Box::new(sparse))
        };
        let n = offsets[ordering.len()];
        Self {
            graph,
            ordering,
            position,
            offsets,
            h,
            diagonal: DVector::zeros(n),
            b: DVector::zeros(n),
            cost: 0.0,
            reach: vec![0.0; ordering.len()],
        }
    }

    fn linearize(&mut self, values: &Values) {
        let n = self.b.len();
        match &mut self.h {
            Hessian::Dense(h) => *h = DMatrix::zeros(n, n),
            Hessian::Sparse(h) => h.set_zero(),
        }
        self.b.fill(0.0);
        self.diagonal.fill(0.0);
        self.cost = 0.0;
        self.reach.fill(0.0);
        let variables = self.ordering.iter().filter_map(|k| values.get(k));
        let sizes: Vec<f64> = variables
            .flat_map(|v| v.sizes().data.as_vec().clone())
            .collect();
        self.graph.for_each_term(values, &self.position, |term| {
            let rows = term.rows(&self.offsets);
            let mut reach = 0.0;
            for (c, &column) in rows.iter().enumerate() {
                self.b[column] += term.b[c];
                reach += term.h[(c, c)] * sizes[column] * sizes[column];
                for (r, &row) in rows.iter().enumerate() {
                    // A factor may name a variable twice.
                    if row == column {
                        self.diagonal[row] += term.h[(r, c)];
                    }
                }
            }
            for &v in &term.variables {
                self.reach[v] += reach;
            }
            if term.h.diagonal().iter().any(|&d| d != 0.0) {
                self.cost += term.cost;
            }
            match &mut self.h {
                Hessian::Sparse(h) => h.add(&term.variables, &term.h),
                Hessian::Dense(h) => {
                    for (c, &column) in rows.iter().enumerate() {
                        for (r, &row) in rows.iter().enumerate() {
                            h[(row, column)] += term.h[(r, c)];
                        }
                    }
                }
            }
        });
    }

    /// `lambda diag(H)`.
    fn damping(&self, lambda: f64) -> DVector<f64> {
        // Any number keeps a direction where it is that no factor depends on.
        self.diagonal
            .map(|d| if d == 0.0 { 1.0 } else { lambda * d })
    }

    /// The largest diagonal entry of `H` among the coordinates of each variable that have
    /// the same unit. A little of it holds open directions, while no unit or axis is
    /// preferred.
    fn diagonal_by_unit(&self, values: &Values) -> DVector<f64> {
        let mut out = DVector::zeros(self.diagonal.len());
        for (key, start) in self.ordering.iter().zip(&self.offsets) {
            let Some(var) = values.get(key) else { continue };
            let angles = start + var.num_lengths();
            for group in [*start..angles, angles..start + var.dim()] {
                let largest = group.clone().map(|i| self.diagonal[i]).fold(0.0, f64::max);
                for i in group {
                    out[i] = if largest == 0.0 { 1.0 } else { largest };
                }
            }
        }
        out
    }

    /// The step for `H` with `damping` added to its diagonal, or `None` when that is not
    /// positive definite.
    fn solve(&mut self, damping: &DVector<f64>) -> Option<DVector<f64>> {
        let b = DMatrix::from_column_slice(self.b.len(), 1, (-&self.b).as_slice());
        let dx = self.solve_for(damping, b)?.column(0).into_owned();
        dx.iter().all(|v| v.is_finite()).then_some(dx)
    }

    /// As [`Self::solve`], for the columns of another right-hand side.
    fn solve_for(&mut self, damping: &DVector<f64>, mut x: DMatrix<f64>) -> Option<DMatrix<f64>> {
        match &mut self.h {
            Hessian::Sparse(h) => {
                if !h.factor(damping) {
                    return None;
                }
                for mut column in x.column_iter_mut() {
                    let solution = h.solve(&column.clone_owned());
                    column.copy_from(&solution);
                }
            }
            Hessian::Dense(h) => {
                let mut l = h.clone();
                let diagonal = &self.diagonal + damping;
                l.set_diagonal(&diagonal);
                if !dense_cholesky_solve(&mut l, &mut x) {
                    return None;
                }
                let pivots = l.diagonal();
                let mut pivots = pivots.iter().zip(&diagonal);
                if !pivots.all(|(l, d)| l * l > MIN_PIVOT * d) {
                    return None;
                }
            }
        }
        Some(x)
    }

    /// Whether a step is too short to matter: the decrease of the cost it promises is at
    /// most `tolerance^2` of the cost, or it is the rounding error of every variable.
    fn is_negligible(&self, dx: &DVector<f64>, lambda: f64, tolerance: f64) -> bool {
        const ROUNDING: f64 = 1e-12;
        // In the metric of the diagonal, which has no units.
        let square = |i: usize| self.diagonal[i] * dx[i] * dx[i];
        let step: f64 = (0..dx.len()).map(square).sum();
        // r'r - |r + J dx|^2, with (H + lambda diag(H)) dx = -b put in.
        let decrease = lambda * step - self.b.dot(dx);
        if decrease <= tolerance * tolerance * self.cost {
            return true;
        }
        // Each variable on its own: the rounding of one with much information says nothing
        // about the others.
        let mut variables = self.offsets.windows(2).zip(&self.reach);
        variables.all(|(range, reach)| {
            let step: f64 = (range[0]..range[1]).map(square).sum();
            step <= ROUNDING * ROUNDING * reach
        })
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // A minimal prior factor for testing
    struct TestPriorPose3 {
        key: Key,
        prior: Isometry3<f64>,
        noise: NoiseModel,
    }

    impl Factor for TestPriorPose3 {
        fn keys(&self) -> &[Key] {
            std::slice::from_ref(&self.key)
        }
        fn dim(&self) -> usize {
            6
        }
        fn error(&self, values: &Values) -> DVector<f64> {
            let pose = values.at_pose3(&self.key).unwrap();
            let d = self.prior.inverse() * pose;
            let t = d.translation.vector;
            let r = d.rotation.scaled_axis();
            DVector::from_vec(vec![t.x, t.y, t.z, r.x, r.y, r.z])
        }
        fn noise_model(&self) -> &NoiseModel {
            &self.noise
        }
    }

    // A minimal between factor for testing
    struct TestBetweenPose3 {
        keys: [Key; 2],
        measured: Isometry3<f64>,
        noise: NoiseModel,
    }

    impl Factor for TestBetweenPose3 {
        fn keys(&self) -> &[Key] {
            &self.keys
        }
        fn dim(&self) -> usize {
            6
        }
        fn error(&self, values: &Values) -> DVector<f64> {
            let p1 = values.at_pose3(&self.keys[0]).unwrap();
            let p2 = values.at_pose3(&self.keys[1]).unwrap();
            let predicted = p1.inverse() * p2;
            let d = self.measured.inverse() * predicted;
            let t = d.translation.vector;
            let r = d.rotation.scaled_axis();
            DVector::from_vec(vec![t.x, t.y, t.z, r.x, r.y, r.z])
        }
        fn noise_model(&self) -> &NoiseModel {
            &self.noise
        }
    }

    #[test]
    fn test_key_symbol() {
        let k = Key::symbol('x', 42);
        assert_eq!(k.symbol_char(), 'x');
        assert_eq!(k.index(), 42);
    }

    #[test]
    fn test_variable_dim() {
        assert_eq!(Variable::Pose2(Vector3::zeros()).dim(), 3);
        assert_eq!(Variable::Pose3(Isometry3::identity()).dim(), 6);
        assert_eq!(Variable::Point2([0.0; 2]).dim(), 2);
        assert_eq!(Variable::Point3(Point3::origin()).dim(), 3);
        assert_eq!(Variable::Scalar(0.0).dim(), 1);
        assert_eq!(Variable::Vector(DVector::zeros(7)).dim(), 7);
    }

    #[test]
    fn test_variable_retract_pose3() {
        let iso = Isometry3::identity();
        let var = Variable::Pose3(iso);
        let delta = DVector::from_vec(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let updated = var.retract(&delta);
        if let Variable::Pose3(new_iso) = updated {
            assert!((new_iso.translation.vector.x - 1.0).abs() < 1e-10);
        } else {
            panic!("expected Pose3");
        }
    }

    #[test]
    fn test_noise_model_diagonal() {
        let nm = NoiseModel::Diagonal(DVector::from_vec(vec![0.1, 0.2]));
        assert_eq!(nm.dim(), 2);
        let sq = nm.sqrt_information();
        assert!((sq[(0, 0)] - 10.0).abs() < 1e-10);
        assert!((sq[(1, 1)] - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_noise_model_isotropic() {
        let nm = NoiseModel::Isotropic(0.5, 3);
        assert_eq!(nm.dim(), 3);
        let sq = nm.sqrt_information();
        for i in 0..3 {
            assert!((sq[(i, i)] - 2.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_values_retract() {
        let mut vals = Values::new();
        let k1 = Key::symbol('x', 0);
        let k2 = Key::symbol('x', 1);
        vals.insert(k1, Variable::Point3(Point3::origin()));
        vals.insert(k2, Variable::Point3(Point3::new(1.0, 0.0, 0.0)));

        let mut ordering = vec![k1, k2];
        ordering.sort_by_key(|k| k.0);

        let delta = DVector::from_vec(vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]);
        let new_vals = vals.retract(&delta, &ordering);

        let p1 = new_vals.at_point3(&k1).unwrap();
        let p2 = new_vals.at_point3(&k2).unwrap();
        assert!((p1.x - 0.1).abs() < 1e-10);
        assert!((p2.x - 1.4).abs() < 1e-10);
    }

    #[test]
    fn test_factor_graph_prior_only() {
        let mut graph = FactorGraph::new();
        let k = Key::symbol('x', 0);

        let prior = Isometry3::translation(1.0, 0.0, 0.0);
        graph.add(TestPriorPose3 {
            key: k,
            prior,
            noise: NoiseModel::Isotropic(0.1, 6),
        });

        let mut initial = Values::new();
        initial.insert(k, Variable::Pose3(Isometry3::translation(1.5, 0.1, -0.1)));

        let result = graph.optimize_gn(&initial, &GNConfig::default()).unwrap();
        let pose = result.at_pose3(&k).unwrap();
        assert!(
            (pose.translation.vector.x - 1.0).abs() < 0.01,
            "expected x~1.0, got {}",
            pose.translation.vector.x
        );
        assert!(
            (pose.translation.vector.y).abs() < 0.01,
            "expected y~0.0, got {}",
            pose.translation.vector.y
        );
    }

    #[test]
    fn test_factor_graph_pose_chain_gn() {
        // 3-pose chain with between factors
        let mut graph = FactorGraph::new();
        let x0 = Key::symbol('x', 0);
        let x1 = Key::symbol('x', 1);
        let x2 = Key::symbol('x', 2);

        // Strong prior on x0 at the origin
        graph.add(TestPriorPose3 {
            key: x0,
            prior: Isometry3::identity(),
            noise: NoiseModel::Isotropic(0.001, 6),
        });

        // Between x0->x1: 1m in x
        graph.add(TestBetweenPose3 {
            keys: [x0, x1],
            measured: Isometry3::translation(1.0, 0.0, 0.0),
            noise: NoiseModel::Isotropic(0.1, 6),
        });

        // Between x1->x2: 1m in x
        graph.add(TestBetweenPose3 {
            keys: [x1, x2],
            measured: Isometry3::translation(1.0, 0.0, 0.0),
            noise: NoiseModel::Isotropic(0.1, 6),
        });

        // Initial estimates with noise
        let mut initial = Values::new();
        initial.insert(x0, Variable::Pose3(Isometry3::translation(0.1, 0.05, 0.0)));
        initial.insert(x1, Variable::Pose3(Isometry3::translation(1.2, -0.1, 0.0)));
        initial.insert(x2, Variable::Pose3(Isometry3::translation(2.3, 0.1, 0.0)));

        let result = graph.optimize_gn(&initial, &GNConfig::default()).unwrap();

        let p0 = result.at_pose3(&x0).unwrap();
        let p1 = result.at_pose3(&x1).unwrap();
        let p2 = result.at_pose3(&x2).unwrap();

        assert!(p0.translation.vector.x.abs() < 0.05);
        assert!((p1.translation.vector.x - 1.0).abs() < 0.1);
        assert!((p2.translation.vector.x - 2.0).abs() < 0.1);
    }

    #[test]
    fn test_factor_graph_lm() {
        let mut graph = FactorGraph::new();
        let k = Key::symbol('x', 0);

        graph.add(TestPriorPose3 {
            key: k,
            prior: Isometry3::translation(2.0, 3.0, 0.0),
            noise: NoiseModel::Isotropic(0.1, 6),
        });

        let mut initial = Values::new();
        initial.insert(k, Variable::Pose3(Isometry3::translation(2.5, 3.5, 0.5)));

        let result = graph.optimize_lm(&initial, &LMParams::default()).unwrap();
        let pose = result.at_pose3(&k).unwrap();
        assert!((pose.translation.vector.x - 2.0).abs() < 0.01);
        assert!((pose.translation.vector.y - 3.0).abs() < 0.01);
    }

    #[test]
    fn test_total_error_decreases() {
        let mut graph = FactorGraph::new();
        let k = Key::symbol('x', 0);

        graph.add(TestPriorPose3 {
            key: k,
            prior: Isometry3::identity(),
            noise: NoiseModel::Isotropic(1.0, 6),
        });

        let mut initial = Values::new();
        initial.insert(k, Variable::Pose3(Isometry3::translation(5.0, 5.0, 5.0)));

        let err_before = graph.total_error(&initial);
        let result = graph.optimize_gn(&initial, &GNConfig::default()).unwrap();
        let err_after = graph.total_error(&result);

        assert!(
            err_after < err_before,
            "error should decrease: {} -> {}",
            err_before,
            err_after
        );
    }

    // A factor whose second key has no value: must be skipped, not panic.
    struct DanglingBetween {
        keys: [Key; 2],
        noise: NoiseModel,
    }

    impl Factor for DanglingBetween {
        fn keys(&self) -> &[Key] {
            &self.keys
        }
        fn dim(&self) -> usize {
            1
        }
        fn error(&self, _values: &Values) -> DVector<f64> {
            DVector::zeros(1)
        }
        fn noise_model(&self) -> &NoiseModel {
            &self.noise
        }
        fn jacobians(&self, _values: &Values) -> Option<Vec<DMatrix<f64>>> {
            Some(vec![DMatrix::zeros(1, 6), DMatrix::zeros(1, 6)])
        }
    }

    #[test]
    fn test_optimize_with_factor_referencing_missing_key_does_not_panic() {
        let mut graph = FactorGraph::new();
        let k = Key::symbol('x', 0);
        graph.add(TestPriorPose3 {
            key: k,
            prior: Isometry3::identity(),
            noise: NoiseModel::Isotropic(0.1, 6),
        });
        // References a key that has no value.
        graph.add(DanglingBetween {
            keys: [k, Key::symbol('x', 7)],
            noise: NoiseModel::Isotropic(1.0, 1),
        });

        let mut initial = Values::new();
        initial.insert(k, Variable::Pose3(Isometry3::translation(0.5, 0.0, 0.0)));

        let result = graph.optimize_gn(&initial, &GNConfig::default());
        assert!(result.is_ok(), "optimize_gn must not panic: {result:?}");
    }
}
