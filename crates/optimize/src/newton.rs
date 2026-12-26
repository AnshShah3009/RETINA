//! Newton's method for root finding.

/// Find a root of `f` using Newton's method.
///
/// # Arguments
/// * `f` - Function whose root is sought.
/// * `fprime` - Derivative of `f`.
/// * `x0` - Initial guess.
/// * `tol` - Tolerance on `x`, to which `4 eps |x|` is added, as in [`brentq`].
/// * `max_iter` - Maximum iterations.
///
/// # Errors
/// `Err` when the derivative vanishes, when `max_iter` steps were not enough, and when the
/// steps die down at a point that is not a root. Such a point is told from a root by the
/// sign of `f`, which does not change within the tolerance, and by `|f| >= tol`. An
/// iteration cap is not convergence: returning the iterate as `Ok` would hand the caller a
/// point that is not a root (Newton oscillates between 0 and 1 forever on
/// `x^3 - 2x + 2` from `x0 = 0`, for example) with no way to tell.
///
/// ```
/// let root = cv_optimize::general::newton(|x| x * x - 2e10, |x| 2.0 * x, 1e5, 1e-12, 50);
/// assert!((root.unwrap() / 2e10_f64.sqrt() - 1.0).abs() < 1e-15);
/// ```
///
/// [`brentq`]: crate::general::brentq
pub fn newton(
    f: impl Fn(f64) -> f64,
    fprime: impl Fn(f64) -> f64,
    x0: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, String> {
    let mut x = x0;
    for iteration in 0..=max_iter {
        let fx = f(x);
        if fx == 0.0 {
            return Ok(x);
        }
        let fp = fprime(x);
        if fp == 0.0 {
            return Err("Derivative is zero; Newton's method cannot continue".into());
        }
        let x_new = x - fx / fp;
        let reach = tol + 4.0 * f64::EPSILON * x_new.abs();
        if (x_new - x).abs() <= reach {
            // The step stopped moving. That is only a root if `f` agrees, so verify
            // rather than assume.
            let f_new = f(x_new);
            let (below, above) = (f(x_new - reach), f(x_new + reach));
            let changes_sign = below.min(above) <= 0.0 && below.max(above) >= 0.0;
            return if f_new.abs() < tol || changes_sign {
                Ok(x_new)
            } else {
                Err(format!(
                    "Newton's method stalled at x = {x_new}: step size {} but |f(x)| = {}",
                    (x_new - x).abs(),
                    f_new.abs()
                ))
            };
        }
        if iteration < max_iter {
            x = x_new;
        }
    }

    Err(format!(
        "Newton's method did not converge in {max_iter} iterations: |f({x})| = {:e}, tol {tol:e}",
        f(x).abs()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newton_cos_x_minus_x() {
        // Root of cos(x) - x = 0 (Dottie number ≈ 0.7390851332)
        let root = newton(|x| x.cos() - x, |x| -x.sin() - 1.0, 0.5, 1e-12, 100).unwrap();
        assert!(
            (root.cos() - root).abs() < 1e-10,
            "cos(root) should equal root, got {}",
            root
        );
        assert!((root - 0.7390851332).abs() < 1e-8);
    }

    #[test]
    fn newton_square_root() {
        // Root of x^2 - 5 = 0 => sqrt(5)
        let root = newton(|x| x * x - 5.0, |x| 2.0 * x, 2.0, 1e-12, 100).unwrap();
        assert!((root - 5.0_f64.sqrt()).abs() < 1e-10);
    }

    /// A 2-cycle is not a root. `x^3 - 2x + 2` maps 0 -> 1 -> 0 forever, so
    /// Newton never converges however many iterations it is allowed; the old
    /// code returned `Ok` at the iteration cap, and the callers could not tell
    /// the returned `x` was not a root (`|f(x)| = 2.0`, not `tol = 1e-12`).
    #[test]
    fn newton_two_cycle_reports_failure_instead_of_a_non_root() {
        let f = |x: f64| x.powi(3) - 2.0 * x + 2.0;
        let fp = |x: f64| 3.0 * x * x - 2.0;

        for max_iter in [1usize, 2, 5, 100] {
            match newton(f, fp, 0.0, 1e-12, max_iter) {
                Ok(x) => panic!(
                    "max_iter={max_iter}: two-cycle returned Ok({x}) with |f(x)| = {}",
                    f(x).abs()
                ),
                Err(e) => assert!(
                    e.contains("did not converge"),
                    "max_iter={max_iter}: unexpected error: {e}"
                ),
            }
        }
    }

    /// Control: a genuine root must still be returned, and the real root of that
    /// cubic (≈ -1.769292) must be reachable from a starting point that is not
    /// on the cycle.
    #[test]
    fn newton_still_finds_the_real_cubic_root() {
        let f = |x: f64| x.powi(3) - 2.0 * x + 2.0;
        let fp = |x: f64| 3.0 * x * x - 2.0;
        let root = newton(f, fp, -2.0, 1e-12, 100).expect("must converge from -2");
        assert!(
            (root + 1.769_292_354_238_631_4).abs() < 1e-9,
            "root = {root}"
        );
        assert!(f(root).abs() < 1e-12);
    }

    /// Control: a stalled step is not a root either. `f = 1` has no root, and the
    /// huge derivative makes every Newton step `-1e-13`: below `tol`, while `|f|`
    /// stays at 1. The old code returned `Ok(-1e-13)` from this path.
    #[test]
    fn newton_rejects_a_non_root_when_the_step_does_not_move() {
        let f = |_x: f64| 1.0;
        let fp = |_x: f64| 1e13;
        match newton(f, fp, 0.0, 1e-12, 100) {
            Ok(x) => panic!("stalled step returned Ok({x}) with |f(x)| = {}", f(x).abs()),
            Err(e) => assert!(
                e.contains("stalled") || e.contains("did not converge"),
                "{e}"
            ),
        }
    }

    /// The tolerance used to be on `|f|`, in whose units it means something else for every
    /// function: rounding keeps `x^2 - 2e10` above 1e-12 at its root, which came back as
    /// an error, and `1e-13 (x - 1.5)` was below it at the start, 0.5 away from the root.
    #[test]
    fn newton_tolerance_is_in_x_not_in_f() {
        let root = newton(|x| x * x - 2e10, |x| 2.0 * x, 1e5, 1e-12, 100).unwrap();
        assert!((root - 141_421.356_237_309_5).abs() < 1e-10, "{root}");
        let root = newton(|x| 1e-13 * (x - 1.5), |_| 1e-13, 1.0, 1e-12, 100).unwrap();
        assert!((root - 1.5).abs() < 1e-12, "{root}");
        let root = newton(|x| 1e-40 * (x - 1.5), |_| 1e-40, 1.0, 1e-12, 100).unwrap();
        assert!((root - 1.5).abs() < 1e-12, "{root}");
    }

    /// A double root has no change of sign. The steps halve the distance.
    #[test]
    fn newton_finds_a_double_root() {
        let f = |x: f64| 3.0 * (x - 1.0).powi(2);
        let root = newton(f, |x| 6.0 * (x - 1.0), 2.0, 1e-8, 100).unwrap();
        assert!((root - 1.0).abs() < 2e-8, "{root}");
    }
}
