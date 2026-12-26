//! `cv_native.optimize`: factor graphs, minimisation and linear systems
//! (cv-optimize, cv-math).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Mutex;

use cv_math::sparse::{CsrMatrix, cg_solve};
use cv_optimize::factor_graph::{
    FactorGraph as Graph, GNConfig, Key, LMParams, NoiseModel, Values, Variable,
};
use cv_optimize::factors::{BetweenFactor, PriorFactor, RangeFactor};
use cv_optimize::general::{NelderMeadConfig, minimize_nelder_mead as nelder_mead};
use cv_optimize::imu::CombinedImuFactor;
use nalgebra::{DVector, Point3, Vector3};
use numpy::{PyArray1, PyArray2, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors::Error;
use crate::helpers::{
    array1, index_array, indices, matrix_to_py, pose, read, read_finite, require, rows, run,
    run_locked, value_error,
};
use crate::imu::{PreintegratedImu, vector3};

fn sigma_ok(sigma: f64) -> PyResult<f64> {
    require(
        "sigma",
        sigma,
        sigma > 0.0 && sigma.is_finite(),
        "a positive number",
    )
}

/// A `(D,)` float64 array of finite values, at least one.
fn vector(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let v = read_finite(name, obj, "(D,)")?.data;
    if v.is_empty() {
        return Err(value_error(name, "expected at least one element"));
    }
    Ok(v)
}

fn variable(v: Vec<f64>) -> Variable {
    match v[..] {
        [x] => Variable::Scalar(x),
        [x, y] => Variable::Point2([x, y]),
        [x, y, z] => Variable::Point3(Point3::new(x, y, z)),
        _ => Variable::Vector(DVector::from_vec(v)),
    }
}

/// A variable: a `(4, 4)` pose or a `(D,)` vector, both float64.
fn read_variable(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<Variable> {
    let is_pose = obj
        .cast::<PyUntypedArray>()
        .is_ok_and(|a| a.shape() == [4, 4]);
    if is_pose {
        Ok(Variable::Pose3(pose(name, obj)?.into()))
    } else {
        Ok(variable(vector(name, obj)?))
    }
}

/// `sigma` for every one of `dim` elements: a number, or a `(dim,)` array.
fn read_noise(sigma: &Bound<'_, PyAny>, dim: usize) -> PyResult<NoiseModel> {
    if let Ok(sigma) = sigma.extract::<f64>() {
        return Ok(NoiseModel::Isotropic(sigma_ok(sigma)?, dim));
    }
    let sigmas = read::<f64>("sigma", sigma, &format!("({dim},)"))?.data;
    for &s in &sigmas {
        sigma_ok(s)?;
    }
    Ok(NoiseModel::Diagonal(DVector::from_vec(sigmas)))
}

// ── iSAM2 ────────────────────────────────────────────────────────────────────

/// Incremental smoothing (iSAM2) over 3-D positions.
///
/// Add poses and factors, then call `update()` to solve for everything added so far.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import optimize
///     >>> isam = optimize.Isam2()
///     >>> isam.add_pose(0, np.zeros(3))
///     >>> isam.add_pose(1, np.array([0.8, 0.0, 0.0]))
///     >>> isam.add_factor(0, 1, np.array([1.0, 0.0, 0.0]), sigma=0.1)
///     >>> isam.update()
///     >>> isam.num_nodes, isam.num_factors
///     (2, 1)
#[pyclass(module = "cv_native.optimize", frozen)]
pub struct Isam2(Mutex<Smoother>);

struct Smoother {
    inner: cv_optimize::isam2::Isam2,
    /// Ids that a factor may name; the Rust solver panics on an unknown one.
    poses: BTreeSet<usize>,
}

/// The Rust solver keeps ids from here on for landmarks.
const MAX_POSE_ID: usize = 1_000_000;

#[pymethods]
impl Isam2 {
    #[new]
    fn new() -> Self {
        Self(Mutex::new(Smoother {
            inner: cv_optimize::isam2::Isam2::new(),
            poses: BTreeSet::new(),
        }))
    }

    /// Add a pose variable.
    ///
    /// Args:
    ///     id: number of the pose, below 1 000 000.
    ///     position: first estimate, (3,) float64.
    fn add_pose(&self, py: Python<'_>, id: usize, position: &Bound<'_, PyAny>) -> PyResult<()> {
        require("id", id, id < MAX_POSE_ID, "a number below 1000000")?;
        let p = read_finite("position", position, "(3,)")?.data;
        run_locked(py, "Isam2.add_pose", &self.0, |isam| {
            isam.inner.add_pose(id, Vector3::new(p[0], p[1], p[2]));
            isam.poses.insert(id);
            Ok(())
        })
    }

    /// Add a measurement of the offset between two poses.
    ///
    /// Args:
    ///     from_id, to_id: poses that were added before.
    ///     measurement: position of `to_id` minus position of `from_id`, (3,) float64.
    ///     sigma: standard deviation of the measurement.
    fn add_factor(
        &self,
        py: Python<'_>,
        from_id: usize,
        to_id: usize,
        measurement: &Bound<'_, PyAny>,
        sigma: f64,
    ) -> PyResult<()> {
        let known = run_locked(py, "Isam2.add_factor", &self.0, |isam| {
            Ok([from_id, to_id].map(|id| isam.poses.contains(&id)))
        })?;
        for (name, id, known) in [("from_id", from_id, known[0]), ("to_id", to_id, known[1])] {
            require(name, id, known, "a pose added with add_pose")?;
        }
        let m = read_finite("measurement", measurement, "(3,)")?.data;
        let sigma = sigma_ok(sigma)?;
        run_locked(py, "Isam2.add_factor", &self.0, |isam| {
            isam.inner
                .add_factor(from_id, to_id, DVector::from_vec(m), sigma);
            Ok(())
        })
    }

    /// Take in everything added since the last call and update the estimate.
    fn update(&self, py: Python<'_>) -> PyResult<()> {
        run_locked(py, "Isam2.update", &self.0, |isam| {
            isam.inner.update().map_err(Error::Runtime)
        })
    }

    /// Solve the whole problem again from the current estimate.
    fn optimize(&self, py: Python<'_>) -> PyResult<()> {
        run_locked(py, "Isam2.optimize", &self.0, |isam| {
            isam.inner.optimize().map_err(Error::Runtime)
        })
    }

    /// Return the estimate of a pose, (3,) float64, or None before it was updated.
    fn get_pose<'py>(
        &self,
        py: Python<'py>,
        id: usize,
    ) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let pose = run_locked(py, "Isam2.get_pose", &self.0, |isam| {
            Ok(isam.inner.get_pose(id))
        })?;
        Ok(pose.map(|p| array1(py, vec![p.x, p.y, p.z])))
    }

    /// Return (ids, positions) of all poses, (N,) int64 and (N, 3) float64, by rising id.
    #[allow(clippy::type_complexity)]
    fn get_all_poses<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray2<f64>>)> {
        let poses = run_locked(py, "Isam2.get_all_poses", &self.0, |isam| {
            Ok(isam.inner.get_all_poses())
        })?;
        let ids = index_array(py, poses.iter().map(|(id, _)| *id));
        let positions = rows(py, poses.iter().map(|(_, p)| [p.x, p.y, p.z]))?;
        Ok((ids, positions))
    }

    /// Number of variables after the last update.
    #[getter]
    fn num_nodes(&self, py: Python<'_>) -> PyResult<usize> {
        run_locked(py, "Isam2.num_nodes", &self.0, |isam| {
            Ok(isam.inner.num_nodes())
        })
    }

    /// Number of factors after the last update.
    #[getter]
    fn num_factors(&self, py: Python<'_>) -> PyResult<usize> {
        run_locked(py, "Isam2.num_factors", &self.0, |isam| {
            Ok(isam.inner.num_factors())
        })
    }
}

// ── Factor graph ─────────────────────────────────────────────────────────────

/// What a factor needs from a variable.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Need {
    /// Exactly this many elements.
    Exactly(usize),
    /// A 2-D or 3-D position, for a range measurement.
    Position,
    /// A 3-D pose.
    Pose,
}

impl Need {
    fn of(variable: &Variable) -> Self {
        match variable {
            Variable::Pose3(_) => Need::Pose,
            other => Need::Exactly(other.dim()),
        }
    }

    /// What is left when both must hold.
    fn and(self, other: Self) -> Option<Self> {
        match (self, other) {
            (a, b) if a == b => Some(a),
            (Need::Position, Need::Exactly(2 | 3)) => Some(other),
            (Need::Exactly(2 | 3), Need::Position) => Some(self),
            _ => None,
        }
    }
}

impl std::fmt::Display for Need {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Need::Exactly(dim) => write!(f, "{dim}"),
            Need::Position => write!(f, "2 or 3"),
            Need::Pose => write!(f, "a (4, 4) pose"),
        }
    }
}

/// A least-squares problem made of variables and measurements between them.
///
/// Variables are named by an integer. Each is a float64 vector of any length, or a 3-D pose:
/// a (4, 4) float64 transform with 6 degrees of freedom, a translation along its own axes and
/// then a rotation about them.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import optimize
///     >>> graph = optimize.FactorGraph()
///     >>> graph.add_prior(0, np.array([0.0, 0.0]), sigma=0.1)
///     >>> graph.add_between(0, 1, np.array([1.0, 0.0]), sigma=0.1)
///     >>> solution = graph.optimize({0: np.array([0.1, 0.1]), 1: np.array([0.7, 0.2])})
///     >>> (solution[1].round(6) + 0.0).tolist()
///     [1.0, 0.0]
#[pyclass(module = "cv_native.optimize")]
pub struct FactorGraph {
    inner: Graph,
    /// What the factors need from each variable, checked before every solve: the
    /// Rust factors panic on a missing variable or one of another length.
    needs: BTreeMap<u64, Need>,
}

impl FactorGraph {
    /// Notes what a new factor needs from its variables, or nothing when one conflicts.
    fn need(&mut self, needs: &[(&str, u64, Need)]) -> PyResult<()> {
        let mut merged = BTreeMap::new();
        for &(name, key, need) in needs {
            let need = match merged.get(&key).or_else(|| self.needs.get(&key)) {
                Some(old) => Need::and(*old, need).ok_or_else(|| {
                    let problem = "has another length in an earlier factor than";
                    value_error(name, format!("variable {key} {problem} {need} here"))
                })?,
                None => need,
            };
            merged.insert(key, need);
        }
        self.needs.extend(merged);
        Ok(())
    }

    fn values(&self, name: &str, dict: &Bound<'_, PyDict>) -> PyResult<Values> {
        let mut values = Values::new();
        for (key, value) in dict {
            let key: u64 = key
                .extract()
                .map_err(|_| value_error(name, format!("expected int keys, got {key}")))?;
            let value = read_variable(&format!("{name}[{key}]"), &value)?;
            let got = Need::of(&value);
            if let Some(need) = self.needs.get(&key)
                && need.and(got).is_none()
            {
                return Err(value_error(
                    &format!("{name}[{key}]"),
                    format!("a factor needs another length than {got}"),
                ));
            }
            values.insert(Key(key), value);
        }
        if let Some(key) = self.needs.keys().find(|k| !values.contains(&Key(**k))) {
            return Err(value_error(name, format!("no value for variable {key}")));
        }
        Ok(values)
    }
}

#[pymethods]
impl FactorGraph {
    #[new]
    fn new() -> Self {
        Self {
            inner: Graph::new(),
            needs: BTreeMap::new(),
        }
    }

    /// Tie a variable to a value.
    ///
    /// Args:
    ///     key: number of the variable.
    ///     value: (D,) float64, or a pose, (4, 4) float64.
    ///     sigma: standard deviation of every element, or (D,) float64 with one for each; 6
    ///         for a pose, translation first, in its own axes.
    fn add_prior(
        &mut self,
        key: u64,
        value: &Bound<'_, PyAny>,
        sigma: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let value = read_variable("value", value)?;
        let noise = read_noise(sigma, value.dim())?;
        self.need(&[("key", key, Need::of(&value))])?;
        self.inner.add(PriorFactor::new(Key(key), value, noise));
        Ok(())
    }

    /// Add a measurement of the difference between two variables.
    ///
    /// Args:
    ///     key1, key2: numbers of the variables.
    ///     measurement: value of `key2` minus value of `key1`, (D,) float64, or for poses
    ///         `inv(pose1) @ pose2`, (4, 4) float64.
    ///     sigma: as for `add_prior`.
    fn add_between(
        &mut self,
        key1: u64,
        key2: u64,
        measurement: &Bound<'_, PyAny>,
        sigma: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let measurement = read_variable("measurement", measurement)?;
        let noise = read_noise(sigma, measurement.dim())?;
        let need = Need::of(&measurement);
        self.need(&[("key1", key1, need), ("key2", key2, need)])?;
        self.inner
            .add(BetweenFactor::new(Key(key1), Key(key2), measurement, noise));
        Ok(())
    }

    /// Add a measurement of the distance between two 2-D or 3-D positions.
    ///
    /// Args:
    ///     key1, key2: numbers of the variables.
    ///     distance: measured distance.
    ///     sigma: standard deviation of the distance.
    fn add_range(&mut self, key1: u64, key2: u64, distance: f64, sigma: f64) -> PyResult<()> {
        let sigma = sigma_ok(sigma)?;
        require(
            "distance",
            distance,
            distance >= 0.0 && distance.is_finite(),
            "a number that is not negative",
        )?;
        self.need(&[
            ("key1", key1, Need::Position),
            ("key2", key2, Need::Position),
        ])?;
        self.inner.add(RangeFactor::new(
            Key(key1),
            Key(key2),
            distance,
            NoiseModel::Isotropic(sigma, 1),
        ));
        Ok(())
    }

    /// Add the inertial measurements between two keyframes (the combined IMU factor).
    ///
    /// Args:
    ///     first, second: for each keyframe the numbers of three variables: its world-from-body
    ///         pose (4, 4), its velocity (3,) in the world, and its bias (6,), gyroscope then
    ///         accelerometer.
    ///     imu: one result of `preintegrate_imu`.
    ///     gravity: (3,) float64, for example [0, 0, -9.81] when z points up.
    fn add_imu(
        &mut self,
        first: (u64, u64, u64),
        second: (u64, u64, u64),
        imu: PyRef<'_, PreintegratedImu>,
        gravity: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let gravity = vector3("gravity", gravity)?;
        let keys = |(pose, velocity, bias)| [Key(pose), Key(velocity), Key(bias)];
        let factor = CombinedImuFactor::new(keys(first), keys(second), imu.inner.clone(), gravity)
            .map_err(Error::from)?;
        self.need(&[
            ("first", first.0, Need::Pose),
            ("first", first.1, Need::Exactly(3)),
            ("first", first.2, Need::Exactly(6)),
            ("second", second.0, Need::Pose),
            ("second", second.1, Need::Exactly(3)),
            ("second", second.2, Need::Exactly(6)),
        ])?;
        self.inner.add(factor);
        Ok(())
    }

    /// Find the values that fit the measurements best.
    ///
    /// What no measurement fixes, such as the position of a graph without a prior, stays
    /// near its initial value.
    ///
    /// Args:
    ///     initial: first estimate of every variable, a dict from key to (D,) or (4, 4) float64.
    ///     method: "lm" (Levenberg-Marquardt) or "gn" (Gauss-Newton).
    ///     max_iters: most iterations.
    ///
    /// Returns:
    ///     A dict from key to (D,) or (4, 4) float64.
    ///
    /// Raises:
    ///     RuntimeError: the problem cannot be solved, for example because the errors of the
    ///         initial values are not finite.
    #[pyo3(signature = (initial, method="lm", max_iters=100))]
    fn optimize<'py>(
        &self,
        py: Python<'py>,
        initial: &Bound<'py, PyDict>,
        method: &str,
        max_iters: usize,
    ) -> PyResult<HashMap<u64, Bound<'py, PyAny>>> {
        let lm = crate::helpers::choice("method", method, &[("lm", true), ("gn", false)])?;
        let initial = self.values("initial", initial)?;
        let solution = run(py, "FactorGraph.optimize", || {
            if lm {
                let params = LMParams {
                    max_iters,
                    ..LMParams::default()
                };
                self.inner.optimize_lm(&initial, &params)
            } else {
                let config = GNConfig {
                    max_iters,
                    ..GNConfig::default()
                };
                self.inner.optimize_gn(&initial, &config)
            }
            .map_err(Error::Runtime)
        })?;
        let to_py = |v: &Variable| -> PyResult<Bound<'py, PyAny>> {
            match v {
                Variable::Pose3(p) => Ok(matrix_to_py(py, &p.to_homogeneous())?.into_any()),
                v => Ok(array1(py, v.to_vector().as_slice().to_vec()).into_any()),
            }
        };
        solution
            .values
            .iter()
            .map(|(key, v)| Ok((key.0, to_py(v)?)))
            .collect()
    }

    /// Return the sum of squared errors, each divided by its variance.
    ///
    /// Args:
    ///     values: a dict from key to (D,) or (4, 4) float64, for every variable.
    fn total_error(&self, py: Python<'_>, values: &Bound<'_, PyDict>) -> PyResult<f64> {
        let values = self.values("values", values)?;
        run(py, "FactorGraph.total_error", || {
            Ok(self.inner.total_error(&values))
        })
    }

    /// Number of factors in the graph.
    #[getter]
    fn num_factors(&self) -> usize {
        self.inner.len()
    }
}

// ── Functions ────────────────────────────────────────────────────────────────

/// Minimise a function without derivatives, with the Nelder-Mead simplex method.
///
/// Args:
///     f: function from an (N,) float64 array to a float. An exception it raises ends the
///         search and is raised here.
///     x0: starting point, (N,) float64.
///     max_iters: most iterations.
///
/// Returns:
///     (x, value): the best point, (N,) float64, and the value of `f` there.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import optimize
///     >>> x, value = optimize.minimize_nelder_mead(
///     ...     lambda x: (x[0] - 3) ** 2 + 1, np.array([0.0]))
///     >>> round(float(x[0]), 3), round(value, 6)
///     (3.0, 1.0)
#[pyfunction]
#[pyo3(signature = (f, x0, max_iters=1000))]
fn minimize_nelder_mead<'py>(
    py: Python<'py>,
    f: &Bound<'py, PyAny>,
    x0: &Bound<'py, PyAny>,
    max_iters: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    let x0 = vector("x0", x0)?;
    let config = NelderMeadConfig {
        max_iters,
        ..NelderMeadConfig::default()
    };
    // An exception in the objective must end the call. Treating it as "very bad
    // here" would let the search return a point it never evaluated, as a result.
    // After the first one Python is not called again and the search runs dry.
    let failure = std::cell::RefCell::new(None);
    let objective = |x: &[f64]| {
        if failure.borrow().is_some() {
            return f64::MAX;
        }
        f.call1((array1(py, x.to_vec()),))
            .and_then(|v| v.extract::<f64>())
            .unwrap_or_else(|e| {
                *failure.borrow_mut() = Some(e);
                f64::MAX
            })
    };
    // The objective needs the GIL, so this cannot go through `helpers::run`.
    let result = catch_unwind(AssertUnwindSafe(|| nelder_mead(objective, &x0, &config)));
    if let Some(e) = failure.into_inner() {
        return Err(e);
    }
    let result =
        result.map_err(|_| Error::Runtime("minimize_nelder_mead: internal error".into()))?;
    Ok((array1(py, result.x), result.fun))
}

/// Solve A x = b for a sparse symmetric positive definite A, with conjugate gradients.
///
/// Args:
///     row, col: position of each entry of A, (K,) int64. Entries at the same position add up.
///     data: value of each entry, (K,) float64.
///     b: right-hand side, (N,) float64. A is N x N.
///     max_iters: most iterations.
///     tolerance: largest residual norm that counts as solved, relative to the norm of b.
///
/// Returns:
///     x, (N,) float64.
///
/// Raises:
///     RuntimeError: the iteration did not converge.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import optimize
///     >>> diagonal = np.arange(2)
///     >>> x = optimize.solve_cg(diagonal, diagonal, np.array([2.0, 4.0]), np.array([4.0, 4.0]))
///     >>> x.round(9).tolist()
///     [2.0, 1.0]
#[pyfunction]
#[pyo3(signature = (row, col, data, b, max_iters=1000, tolerance=1e-10))]
fn solve_cg<'py>(
    py: Python<'py>,
    row: &Bound<'py, PyAny>,
    col: &Bound<'py, PyAny>,
    data: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    max_iters: usize,
    tolerance: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let data = read_finite("data", data, "(K,)")?.data;
    let b = vector("b", b)?;
    let n = b.len();
    let index = |name: &str, obj| {
        let index = indices(name, obj, "(K,)")?;
        crate::helpers::same_length(name, index.len(), data.len())?;
        if let Some(i) = index.iter().find(|&&i| i >= n) {
            return Err(value_error(
                name,
                format!("expected indices below {n}, the length of b, got {i}"),
            ));
        }
        Ok(index)
    };
    let (row, col) = (index("row", row)?, index("col", col)?);
    let x = run(py, "solve_cg", || {
        let entries: Vec<(usize, usize, f64)> = row
            .iter()
            .zip(&col)
            .zip(&data)
            .map(|((&r, &c), &v)| (r, c, v))
            .collect();
        let a = CsrMatrix::from_triplets(n, n, &entries);
        cg_solve(&a, &DVector::from_vec(b), max_iters, tolerance).map_err(Error::Runtime)
    })?;
    Ok(array1(py, x.as_slice().to_vec()))
}

/// Fit the line y = slope * x + intercept, like `scipy.stats.linregress`.
///
/// Args:
///     x, y: at least 3 samples, both (N,) float64.
///
/// Returns:
///     (slope, intercept, r_squared).
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import optimize
///     >>> x = np.array([0.0, 1.0, 2.0])
///     >>> optimize.linear_regression(x, 2 * x + 1)
///     (2.0, 1.0, 1.0)
#[pyfunction]
fn linear_regression(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let x = read::<f64>("x", x, "(N,)")?.data;
    let y = read::<f64>("y", y, "(N,)")?.data;
    let fit = run(py, "linear_regression", || {
        cv_math::stats::linregress(&x, &y).map_err(Error::Value)
    })?;
    Ok((fit.slope, fit.intercept, fit.r_squared))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Isam2>()?;
    m.add_class::<FactorGraph>()?;
    crate::functions!(m, minimize_nelder_mead, solve_cg, linear_regression);
    crate::imu::register(m)
}
