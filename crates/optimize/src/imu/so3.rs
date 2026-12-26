//! Series and Jacobians of the rotation group SO(3).

use nalgebra::{Matrix3, Vector3};

/// `b(θ) = Σ (-1)^k θ^2k / (2k + offset)!` and `b'(θ) / θ`.
///
/// Offsets 2, 3 and 4 are the coefficients of the powers of a rotation vector in
/// the integrals of its exponential.
fn series(theta2: f64, offset: u32) -> (f64, f64) {
    let factorial = |n: u32| (1..=n).map(f64::from).product::<f64>();
    if theta2 < 1.0 {
        // Nine terms leave less than 1e-17 at θ = 1.
        let (mut value, mut slope) = (0.0, 0.0);
        let mut term = 1.0 / factorial(offset);
        for k in 0..9u32 {
            value += term;
            let next = -term / f64::from((2 * k + offset + 1) * (2 * k + offset + 2));
            slope += next * f64::from(2 * (k + 1));
            term = next * theta2;
        }
        return (value, slope);
    }
    let theta = theta2.sqrt();
    let (s, c) = theta.sin_cos();
    match offset {
        2 => {
            let b = (1.0 - c) / theta2;
            (b, (s / theta - 2.0 * b) / theta2)
        }
        3 => {
            let b = (theta - s) / (theta2 * theta);
            (b, ((1.0 - c) / theta2 - 3.0 * b) / theta2)
        }
        _ => {
            let b = (0.5 * theta2 - 1.0 + c) / (theta2 * theta2);
            (b, ((theta - s) / (theta2 * theta) - 4.0 * b) / theta2)
        }
    }
}

/// `a0 I + b [φ] + c [φ]²`, with `b` and `c` from [`series`].
fn polynomial(phi: &Vector3<f64>, a0: f64, b: f64, c: f64) -> Matrix3<f64> {
    let k = phi.cross_matrix();
    Matrix3::from_diagonal_element(a0) + k * b + k * k * c
}

/// Right Jacobian: `Exp(φ + δ) ≈ Exp(φ) Exp(Jr(φ) δ)`.
pub(super) fn right_jacobian(phi: &Vector3<f64>) -> Matrix3<f64> {
    let t = phi.norm_squared();
    polynomial(phi, 1.0, -series(t, 2).0, series(t, 3).0)
}

/// Inverse of the right Jacobian, for `|φ| ≤ π`.
pub(super) fn right_jacobian_inverse(phi: &Vector3<f64>) -> Matrix3<f64> {
    let t = phi.norm_squared();
    let half = 0.5 * t.sqrt();
    // The rounding error of the quotient grows as 1 / θ², but [φ]² shrinks as θ².
    let second = if t < 1e-6 {
        1.0 / 12.0
    } else {
        (1.0 - half * half.cos() / half.sin()) / t
    };
    polynomial(phi, 1.0, 0.5, second)
}

/// `∫∫ Exp(s φ) a` once and twice over `s` in `[0, 1]`, as matrices acting on `a`,
/// and the derivatives of both vectors with respect to `φ`.
///
/// They are what a body that turns by `φ` while it feels the constant acceleration
/// `a` in its own frame adds to its velocity and position, per unit of time.
pub(super) struct TurnIntegrals {
    pub once: Matrix3<f64>,
    pub twice: Matrix3<f64>,
    pub once_by_phi: Matrix3<f64>,
    pub twice_by_phi: Matrix3<f64>,
}

impl TurnIntegrals {
    pub fn new(phi: &Vector3<f64>, a: &Vector3<f64>) -> Self {
        let t = phi.norm_squared();
        let [b2, b3, b4] = [2, 3, 4].map(|offset| series(t, offset));
        Self {
            once: polynomial(phi, 1.0, b2.0, b3.0),
            twice: polynomial(phi, 0.5, b3.0, b4.0),
            once_by_phi: product_derivative(phi, a, b2, b3),
            twice_by_phi: product_derivative(phi, a, b3, b4),
        }
    }
}

/// Derivative of `b φ×a + c φ×(φ×a)` with respect to `φ`.
fn product_derivative(
    phi: &Vector3<f64>,
    a: &Vector3<f64>,
    (b, b_slope): (f64, f64),
    (c, c_slope): (f64, f64),
) -> Matrix3<f64> {
    let first = phi.cross(a);
    let second = phi.cross(&first);
    let second_by_phi = Matrix3::from_diagonal_element(phi.dot(a)) + phi * a.transpose()
        - a * phi.transpose() * 2.0;
    a.cross_matrix() * -b
        + second_by_phi * c
        + (first * b_slope + second * c_slope) * phi.transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::UnitQuaternion;

    const ANGLES: [f64; 9] = [0.0, 1e-8, 1e-4, 9e-4, 0.1, 0.999, 1.001, 2.5, 3.1];

    fn axis() -> Vector3<f64> {
        Vector3::new(0.6, -0.48, 0.64)
    }

    #[test]
    fn right_jacobian_and_its_inverse() {
        let h = 1e-6;
        for angle in ANGLES {
            let phi = axis() * angle;
            let r = UnitQuaternion::from_scaled_axis(phi);
            let j = right_jacobian(&phi);
            for k in 0..3 {
                let d = Vector3::ith(k, h);
                let col = ((r.inverse() * UnitQuaternion::from_scaled_axis(phi + d)).scaled_axis()
                    - (r.inverse() * UnitQuaternion::from_scaled_axis(phi - d)).scaled_axis())
                    / (2.0 * h);
                assert!(
                    (col - j.column(k)).norm() < 1e-8,
                    "angle {angle}, column {k}"
                );
            }
            let one = j * right_jacobian_inverse(&phi);
            assert!(
                (one - Matrix3::identity()).norm() < 1e-9,
                "angle {angle}: {one}"
            );
        }
    }

    /// The integrals against Simpson's rule, their derivatives against differences.
    #[test]
    fn integrals_of_a_turning_acceleration() {
        let a = Vector3::new(1.0, -2.0, 9.0);
        let n = 200;
        for angle in ANGLES {
            let phi = axis() * angle;
            let (mut once, mut twice) = (Vector3::zeros(), Vector3::zeros());
            for i in 0..=n {
                let s = f64::from(i) / f64::from(n);
                let w = match i {
                    0 => 1.0,
                    i if i == n => 1.0,
                    i => f64::from(2 + 2 * (i % 2)),
                } / f64::from(3 * n);
                let turned = UnitQuaternion::from_scaled_axis(phi * s) * a;
                once += turned * w;
                twice += turned * ((1.0 - s) * w);
            }
            let got = TurnIntegrals::new(&phi, &a);
            assert!((got.once * a - once).norm() < 1e-8, "angle {angle}");
            assert!((got.twice * a - twice).norm() < 1e-8, "angle {angle}");
            let h = 1e-6;
            for k in 0..3 {
                let d = Vector3::ith(k, h);
                let plus = TurnIntegrals::new(&(phi + d), &a);
                let minus = TurnIntegrals::new(&(phi - d), &a);
                let once = (plus.once - minus.once) * a / (2.0 * h);
                let twice = (plus.twice - minus.twice) * a / (2.0 * h);
                assert!(
                    (once - got.once_by_phi.column(k)).norm() < 1e-7,
                    "angle {angle}"
                );
                assert!(
                    (twice - got.twice_by_phi.column(k)).norm() < 1e-7,
                    "angle {angle}"
                );
            }
        }
    }
}
