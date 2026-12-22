//! `minimize` without a gradient, started very close to a coordinate plane.
//!
//! Reference: `scipy.optimize.minimize(f, x0, jac="3-point")` (SciPy 1.17.1).
//! It steps by `eps^(1/3) * max(1, |x|)`, and from every start below reaches
//! (1, 2) for the quadratic and (1, 1) for Rosenbrock's function.

use cv_optimize::general::{Method, minimize};

fn quadratic(x: &[f64]) -> f64 {
    (x[0] - 1.0).powi(2) + (x[1] - 2.0).powi(2)
}

fn rosenbrock(x: &[f64]) -> f64 {
    (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2)
}

#[test]
fn a_start_close_to_zero_still_reaches_the_minimum() {
    for method in [Method::Bfgs, Method::LBfgsB] {
        for s in [0.0, 1e-10, 1e-8, -1e-9, 1e-5, 1.0, 50.0] {
            let r = minimize(quadratic, &[s, s], method, None);
            assert!(
                (r.x[0] - 1.0).abs() < 1e-6 && (r.x[1] - 2.0).abs() < 1e-6,
                "{method:?} from {s:e}: {:?} (converged = {})",
                r.x,
                r.converged
            );
        }
        let r = minimize(rosenbrock, &[1e-10, 1e-10], method, None);
        assert!(
            (r.x[0] - 1.0).abs() < 1e-4 && (r.x[1] - 1.0).abs() < 1e-4,
            "{method:?} on Rosenbrock: {:?} (converged = {})",
            r.x,
            r.converged
        );
    }
}
