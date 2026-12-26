//! Levenberg-Marquardt curve fitting.

use crate::differences::{STEP, derivative};
use nalgebra::{DMatrix, DVector};

/// Result of a curve-fitting run.
#[derive(Debug, Clone)]
pub struct CurveFitResult {
    /// Optimal parameter vector.
    pub params: Vec<f64>,
    /// Approximate parameter covariance matrix (row-major, n x n).
    pub covariance: Vec<Vec<f64>>,
    /// Residuals at the solution (y_data - model).
    pub residuals: Vec<f64>,
    /// Coefficient of determination.
    pub r_squared: f64,
}

/// Fit a parametric model to data using Levenberg-Marquardt.
///
/// # Arguments
/// * `model` - Function `model(x, params) -> y` to fit.
/// * `x_data` - Independent variable data.
/// * `y_data` - Dependent variable data (same length as `x_data`).
/// * `p0` - Initial parameter guess.
/// * `max_iters` - Maximum number of LM iterations.
///
/// The units of the parameters and of the data do not matter: a parameter may be of the
/// order of 1e-12 as well as of 1e12, and both may occur in one model.
///
/// ```
/// use cv_optimize::general::curve_fit;
/// // Binding curve with a constant of 50 picomolar.
/// let x: Vec<f64> = (1..=20).map(|i| i as f64 * 1e-11).collect();
/// let y: Vec<f64> = x.iter().map(|x| x / (x + 5e-11)).collect();
/// let fit = curve_fit(|x, p| x / (x + p[0]), &x, &y, &[1e-11], 100).unwrap();
/// assert!((fit.params[0] / 5e-11 - 1.0).abs() < 1e-9);
/// ```
#[allow(clippy::needless_range_loop)]
pub fn curve_fit(
    model: impl Fn(f64, &[f64]) -> f64,
    x_data: &[f64],
    y_data: &[f64],
    p0: &[f64],
    max_iters: usize,
) -> Result<CurveFitResult, String> {
    let m = x_data.len();
    let np = p0.len();
    if m != y_data.len() {
        return Err("x_data and y_data must have the same length".into());
    }
    if m < np {
        return Err("Need at least as many data points as parameters".into());
    }
    // A model with *no* parameters has nothing to fit, and used to walk into
    // the covariance solve on a zero-by-zero `J^T J` and panic there.
    //
    // Measured against baseline `4029e46`, sweeping the empty shapes:
    //
    // ```text
    //   m=0 np=0  PANIC     attempt to subtract with overflow
    //   m=0 np=1  Err       "Need at least as many data points as parameters"
    //   m=0 np=2  Err       "Need at least as many data points as parameters"
    //   m=1 np=0  PANIC     attempt to subtract with overflow
    //   m=2 np=0  PANIC     attempt to subtract with overflow
    // ```
    //
    // (nalgebra-0.33.2 `linalg/solve.rs:125`, `for i in 0..dim - 1` with
    // `dim == 0`). So the panic is on `np == 0`, not on empty data: empty data
    // with a real model is already handled by the `m < np` guard above, and a
    // guard written for `m == 0` would have been dead code. The invariant is
    // `np == 0` — and it holds for every `m`, which is why `m=1` and `m=2` with
    // no parameters panicked just as hard as the fully empty case.
    //
    // There is a well-defined answer here: with no parameters the residuals are
    // whatever the model produces on the caller's empty parameter vector, and
    // the fit cannot change them. Report exactly that instead of unwinding, so
    // a caller can still read `r_squared` and the residuals off the result.
    if np == 0 {
        let residuals: Vec<f64> = (0..m).map(|i| y_data[i] - model(x_data[i], p0)).collect();
        let cost: f64 = residuals.iter().map(|v| v * v).sum();
        return Ok(CurveFitResult {
            params: p0.to_vec(),
            covariance: Vec::new(),
            r_squared: r_squared(cost, y_data),
            residuals,
        });
    }

    let mut params = p0.to_vec();
    let mut lambda = 1e-3;

    let residuals =
        |p: &[f64]| -> Vec<f64> { (0..m).map(|i| y_data[i] - model(x_data[i], p)).collect() };

    // J^T J and J^T r, where J[i][k] = d(model(x_i, p)) / d(p_k)
    let normal_equations = |p: &[f64], r: &[f64]| -> (DMatrix<f64>, DVector<f64>) {
        let mut j = DMatrix::zeros(m, np);
        for k in 0..np {
            j.set_column(k, &slope(&model, x_data, p, k));
        }
        (j.tr_mul(&j), j.tr_mul(&DVector::from_column_slice(r)))
    };

    let mut r = residuals(&params);
    let mut cost: f64 = r.iter().map(|v| v * v).sum();
    let (mut jtj, mut jtr) = normal_equations(&params, &r);

    for _ in 0..max_iters {
        if cost == 0.0 {
            break;
        }
        // Solve (J^T J + lambda * diag(J^T J)) * dp = J^T r, scaled to a unit diagonal so
        // that parameters of different units do not lose digits to each other.
        let scale = column_lengths(&jtj);
        let a = DMatrix::from_fn(np, np, |i, k| {
            let damping = if i == k { lambda } else { 0.0 };
            jtj[(i, k)] / scale[i] / scale[k] + damping
        });
        let Ok(scaled) = cv_math::linalg::solve(&a, &jtr.component_div(&scale)) else {
            break;
        };

        let new_params: Vec<f64> = (0..np).map(|i| params[i] + scaled[i] / scale[i]).collect();
        let new_r = residuals(&new_params);
        let new_cost: f64 = new_r.iter().map(|v| v * v).sum();

        // The change of the model by the step, against that by the parameters as a whole
        // and against the residual. None of these has the units of a parameter.
        let step = scaled.norm();
        let whole = (0..np)
            .map(|i| (params[i] * scale[i]).powi(2))
            .sum::<f64>()
            .sqrt();
        let accepted = new_cost < cost;
        let settled = step <= 1e-12 * whole || (!accepted && step * step <= 1e-14 * cost);
        let last_lambda = lambda;

        if accepted {
            params = new_params;
            r = new_r;
            cost = new_cost;
            lambda *= 0.1;
            (jtj, jtr) = normal_equations(&params, &r);
        } else {
            lambda = lambda.max(1e-15) * 10.0;
        }

        // A short step means little when it was the damping that made it short.
        if (settled && (!accepted || last_lambda <= 1.0)) || lambda > 1e16 {
            break;
        }
    }

    // With `m == np` there are no residual degrees of freedom: the residual
    // variance, and with it the covariance, is not estimable. SciPy's
    // `curve_fit` fills `pcov` with `inf` in that case. Dividing by a
    // substitute `dof = 1` instead scaled `(JᵀJ)⁻¹` by the round-off RSS of an
    // exact interpolation and reported a covariance of zero - "known exactly"
    // for parameters whose uncertainty the data says nothing about. The
    // covariance below is therefore `inf` when `m == np`; `s2` is only used
    // when `m > np` (`m < np` is rejected above).
    let s2 = cost / (m - np).max(1) as f64;

    // Covariance approximation: (J^T J)^{-1} * cost / (m - np).
    //
    // When J^T J is singular — two parameters that only appear in a product, a
    // parameter the model ignores, a redundant parameterisation — the inverse
    // does not exist, but `(J^T J)^+` (the Moore-Penrose pseudo-inverse) is the
    // correct limit: it is the minimum-norm solution of the normal equations and
    // its diagonal is large exactly where the parameters are unidentifiable. A
    // zero matrix is not: it reports a covariance of zero, i.e. parameters known
    // exactly, in the one case where they are not determined at all.
    let covariance = if m <= np {
        vec![vec![f64::INFINITY; np]; np]
    } else {
        match invert_normal_matrix(&jtj) {
            Some(inv) => rows_of(&(inv * s2)),
            None => {
                // SVD failed to converge: leave the covariance at zero rather than
                // fabricate numbers, but say so on stderr.
                match jtj.clone().pseudo_inverse(1e-12 * jtj.amax()) {
                    Ok(pinv) => rows_of(&(pinv * s2)),
                    Err(e) => {
                        eprintln!(
                            "curve_fit: pseudo-inverse of J^T J failed ({e:?}); covariance unset"
                        );
                        vec![vec![0.0; np]; np]
                    }
                }
            }
        }
    };

    // R-squared
    let r_squared = r_squared(cost, y_data);

    let residuals = r;
    Ok(CurveFitResult {
        params,
        covariance,
        residuals,
        r_squared,
    })
}

/// Derivative of the model by parameter `k` at every `x`.
fn slope(
    model: &impl Fn(f64, &[f64]) -> f64,
    x_data: &[f64],
    params: &[f64],
    k: usize,
) -> DVector<f64> {
    let mut p = params.to_vec();
    let mut at = |step: f64| {
        p[k] = params[k] + step;
        DVector::from_iterator(x_data.len(), x_data.iter().map(|&x| model(x, &p)))
    };
    // A step in proportion to the parameter, if it shows in the values of the model. It
    // does not for a parameter that is close to zero for its scale.
    let step = STEP * params[k].abs();
    if step > 0.0 {
        let (plus, minus) = (at(step), at(-step));
        let difference = &plus - &minus;
        let rounding = f64::EPSILON * plus.amax().max(minus.amax());
        if difference.iter().all(|v| v.is_finite()) && rounding < 1e-6 * difference.amax() {
            return difference / (2.0 * step);
        }
    }
    let central = derivative(&mut at, params[k].abs());
    if central.iter().all(|v| v.is_finite()) {
        return central;
    }
    // The model may be defined on one side only, like a square root at zero.
    let step = 1e-8 * params[k].abs().max(1.0);
    (at(step) - at(0.0)) / step
}

/// Roots of the diagonal of `J^T J`, and 1 for a column of zeros.
fn column_lengths(jtj: &DMatrix<f64>) -> DVector<f64> {
    jtj.diagonal().map(|d| if d > 0.0 { d.sqrt() } else { 1.0 })
}

/// Inverse of `J^T J`, or `None` when it is singular up to rounding.
fn invert_normal_matrix(jtj: &DMatrix<f64>) -> Option<DMatrix<f64>> {
    let scale = column_lengths(jtj);
    let n = scale.len();
    let unit = DMatrix::from_fn(n, n, |i, k| jtj[(i, k)] / scale[i] / scale[k]);
    let inverse = cv_math::linalg::inv(&unit).ok()?;
    // A variance is positive.
    if !inverse.diagonal().iter().all(|&v| v > 0.0) {
        return None;
    }
    Some(DMatrix::from_fn(n, n, |i, k| {
        inverse[(i, k)] / scale[i] / scale[k]
    }))
}

fn rows_of(a: &DMatrix<f64>) -> Vec<Vec<f64>> {
    a.row_iter().map(|r| r.iter().copied().collect()).collect()
}

/// Coefficient of determination; 1 for data that do not vary.
fn r_squared(cost: f64, y_data: &[f64]) -> f64 {
    let mean = y_data.iter().sum::<f64>() / y_data.len().max(1) as f64;
    let total: f64 = y_data.iter().map(|&y| (y - mean).powi(2)).sum();
    let rounding: f64 = y_data.iter().map(|&y| (f64::EPSILON * y).powi(2)).sum();
    if total > rounding {
        1.0 - cost / total
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve_fit_linear() {
        // y = a*x + b, true: a=2, b=1
        let x_data: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let y_data: Vec<f64> = x_data.iter().map(|&x| 2.0 * x + 1.0).collect();

        let model = |x: f64, p: &[f64]| p[0] * x + p[1];
        let res = curve_fit(model, &x_data, &y_data, &[0.0, 0.0], 100).unwrap();

        assert!(
            (res.params[0] - 2.0).abs() < 1e-6,
            "a ≈ 2, got {}",
            res.params[0]
        );
        assert!(
            (res.params[1] - 1.0).abs() < 1e-6,
            "b ≈ 1, got {}",
            res.params[1]
        );
        assert!(res.r_squared > 0.9999);
    }

    #[test]
    fn curve_fit_exponential_decay() {
        // y = A * exp(-k * x), true: A=5, k=0.3
        let x_data: Vec<f64> = (0..30).map(|i| i as f64 * 0.5).collect();
        let y_data: Vec<f64> = x_data.iter().map(|&x| 5.0 * (-0.3 * x).exp()).collect();

        let model = |x: f64, p: &[f64]| p[0] * (-p[1] * x).exp();
        let res = curve_fit(model, &x_data, &y_data, &[1.0, 0.1], 200).unwrap();

        assert!(
            (res.params[0] - 5.0).abs() < 0.1,
            "A ≈ 5, got {}",
            res.params[0]
        );
        assert!(
            (res.params[1] - 0.3).abs() < 0.01,
            "k ≈ 0.3, got {}",
            res.params[1]
        );
        assert!(res.r_squared > 0.999);
    }

    /// The covariance must be `(JᵀJ)⁻¹ · cost/(m-np)` for a well-conditioned
    /// problem: check it against the closed form for a straight-line fit, where
    /// `JᵀJ = [[Σx², Σx], [Σx, m]]`.
    #[test]
    fn curve_fit_covariance_matches_the_closed_form() {
        // Deterministic pseudo-noise so the residual variance is non-trivial.
        let x_data: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let noise = |i: usize| ((i * 37 % 11) as f64 - 5.0) * 0.01;
        let y_data: Vec<f64> = x_data
            .iter()
            .enumerate()
            .map(|(i, &x)| 2.0 * x + 1.0 + noise(i))
            .collect();

        let model = |x: f64, p: &[f64]| p[0] * x + p[1];
        let res = curve_fit(model, &x_data, &y_data, &[0.0, 0.0], 100).unwrap();

        let m = x_data.len() as f64;
        let sxx: f64 = x_data.iter().map(|x| x * x).sum();
        let sx: f64 = x_data.iter().sum();
        let det = sxx * m - sx * sx;
        let cost: f64 = res.residuals.iter().map(|r| r * r).sum();
        let s2 = cost / (m - 2.0);

        let expected = [
            [m / det * s2, -sx / det * s2],
            [-sx / det * s2, sxx / det * s2],
        ];
        let scale = expected[0][0].abs() + expected[1][1].abs();
        assert!(
            scale > 0.0,
            "the control needs a non-zero residual variance"
        );
        // The tolerance is loose because the model is differentiated by forward
        // differences: `(f(p+h) - f(p))/h` with `h = 1e-8·|p|` carries ~1e-8
        // relative error, which the covariance inherits. Five significant digits
        // against the closed form is still a real check.
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (res.covariance[i][j] - expected[i][j]).abs() <= 1e-5 * scale,
                    "cov[{i}][{j}] = {} but the closed form is {}",
                    res.covariance[i][j],
                    expected[i][j]
                );
            }
        }
    }

    /// A singular `JᵀJ` (here `y = a·b·x` with the two parameters identified only
    /// up to a common scale) has no inverse. A zero covariance is *not* its
    /// limit: zeros mean the parameters are known exactly, in the one case where
    /// the data cannot separate them at all. Measured before the fix: the whole
    /// 2x2 covariance came back `[[0, 0], [0, 0]]`.
    #[test]
    fn curve_fit_singular_normal_matrix_does_not_report_zero_covariance() {
        let x_data: Vec<f64> = (1..=10).map(|i| i as f64).collect();
        // Noise keeps the residual variance non-zero, so a correct covariance is
        // non-zero and the test cannot pass on `s2 == 0` alone.
        let noise = |i: usize| ((i * 29 % 7) as f64 - 3.0) * 0.05;
        let y_data: Vec<f64> = x_data
            .iter()
            .enumerate()
            .map(|(i, &x)| 6.0 * x + noise(i))
            .collect();
        let model = |x: f64, p: &[f64]| p[0] * p[1] * x;

        let res = curve_fit(model, &x_data, &y_data, &[2.0, 3.0], 100).unwrap();
        assert!(
            (res.params[0] * res.params[1] - 6.0).abs() < 0.1,
            "the fit itself is still right: {:?}",
            res.params
        );
        let covariance = nalgebra::DMatrix::from_fn(2, 2, |i, j| res.covariance[i][j]);
        assert!(
            covariance.iter().any(|v| v.abs() > 0.0),
            "singular JᵀJ reported an all-zero covariance: {:?}",
            res.covariance
        );
        assert!(
            covariance[(0, 0)] > 0.0 && covariance[(1, 1)] > 0.0,
            "the unidentifiable directions must have positive variance: {:?}",
            res.covariance
        );
    }
}
