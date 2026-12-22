//! Robust kernels for the nonlinear least-squares solvers of this crate.

use cv_core::RobustLoss;

/// A kernel `rho` applied to the squared norm of a residual, so the objective is
/// `1/2 * sum(rho(|r|^2))`, the convention of `scipy.optimize.least_squares`
/// and Ceres. Every kernel is the identity to first order at zero, and its
/// parameter is the residual norm around which it starts to discount.
///
/// [`cv_core::RobustLoss`] has the same family in `f32`. That resolution is too
/// coarse for a solver that accepts a step because the total cost fell by one
/// part in 10^8, so the solvers use this type; `From` converts.
///
/// ```
/// use cv_optimize::robust_kernel::RobustKernel;
///
/// // (rho, d rho / d squared norm) of a residual of norm 3 beyond a threshold of 1.
/// assert_eq!(RobustKernel::Huber(1.0).evaluate(9.0), (5.0, 1.0 / 3.0));
/// assert_eq!(RobustKernel::None.evaluate(9.0), (9.0, 1.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RobustKernel {
    /// Plain least squares: `rho = s`.
    #[default]
    None,
    /// `s` up to `c^2`, then `2 c sqrt(s) - c^2`: linear in the residual.
    Huber(f64),
    /// `c^2 ln(1 + s / c^2)`.
    Cauchy(f64),
    /// `c^2 s / (c^2 + s)`: bounded by `c^2`.
    GemanMcClure(f64),
    /// `c^2 (1 - exp(-s / c^2))`: bounded by `c^2`.
    Welsch(f64),
    /// Tukey's biweight: constant, with no influence at all, beyond `c`.
    Tukey(f64),
    /// `min(s, c^2)`: no influence beyond `c`.
    Truncated(f64),
}

impl RobustKernel {
    /// `rho(s)` and its derivative, which is the weight of the residual in the
    /// normal equations.
    #[inline]
    pub fn evaluate(&self, s: f64) -> (f64, f64) {
        match *self {
            Self::None => (s, 1.0),
            Self::Huber(c) => {
                if s <= c * c {
                    (s, 1.0)
                } else {
                    let r = s.sqrt();
                    (2.0 * c * r - c * c, c / r)
                }
            }
            Self::Cauchy(c) => {
                let c2 = c * c;
                (c2 * (s / c2).ln_1p(), c2 / (c2 + s))
            }
            Self::GemanMcClure(c) => {
                let c2 = c * c;
                let w = c2 / (c2 + s);
                (s * w, w * w)
            }
            Self::Welsch(c) => {
                let c2 = c * c;
                (-c2 * (-s / c2).exp_m1(), (-s / c2).exp())
            }
            Self::Tukey(c) => {
                let c2 = c * c;
                if s >= c2 {
                    (c2 / 3.0, 0.0)
                } else {
                    let t = 1.0 - s / c2;
                    (c2 / 3.0 * (1.0 - t * t * t), t * t)
                }
            }
            Self::Truncated(c) => {
                if s < c * c {
                    (s, 1.0)
                } else {
                    (c * c, 0.0)
                }
            }
        }
    }

    /// Whether the parameter is a positive finite number.
    pub fn is_valid(&self) -> bool {
        match *self {
            Self::None => true,
            Self::Huber(c)
            | Self::Cauchy(c)
            | Self::GemanMcClure(c)
            | Self::Welsch(c)
            | Self::Tukey(c)
            | Self::Truncated(c) => c.is_finite() && c > 0.0,
        }
    }
}

/// Keeps the threshold of each loss. `RobustLoss` writes the Geman-McClure and
/// Welsch parameter as a squared threshold and scales some losses by one half;
/// a constant factor does not move the minimum.
impl From<RobustLoss> for RobustKernel {
    fn from(loss: RobustLoss) -> Self {
        match loss {
            RobustLoss::Huber { mu } => Self::Huber(mu.into()),
            RobustLoss::Cauchy { mu } => Self::Cauchy(mu.into()),
            RobustLoss::GemanMcClure { mu } => Self::GemanMcClure(f64::from(mu).sqrt()),
            RobustLoss::Welsch { mu } => Self::Welsch(f64::from(mu).sqrt()),
            RobustLoss::Tukey { mu } => Self::Tukey(mu.into()),
            RobustLoss::TruncatedLeastSquares { c } => Self::Truncated(c.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [RobustKernel; 7] = [
        RobustKernel::None,
        RobustKernel::Huber(1.5),
        RobustKernel::Cauchy(1.5),
        RobustKernel::GemanMcClure(1.5),
        RobustKernel::Welsch(1.5),
        RobustKernel::Tukey(1.5),
        RobustKernel::Truncated(1.5),
    ];

    #[test]
    fn weight_is_the_derivative_of_rho() {
        for k in ALL {
            assert_eq!(k.evaluate(0.0), (0.0, 1.0), "{k:?}");
            for s in [0.01, 0.8, 2.0, 2.5, 30.0] {
                let h = 1e-6;
                let fd = (k.evaluate(s + h).0 - k.evaluate(s - h).0) / (2.0 * h);
                assert!((fd - k.evaluate(s).1).abs() < 1e-8, "{k:?} at {s}");
            }
        }
    }

    /// `scipy.optimize.least_squares` 1.17 with `loss='huber'` and `'cauchy'`,
    /// `f_scale=1.5`: `C**2 * rho((f/C)**2)`.
    #[test]
    fn huber_and_cauchy_match_scipy() {
        for (s, huber, cauchy) in [
            (0.8, 0.8, 0.684_475_592_406_731),
            (30.0, 14.181_676_725_154_984, 5.990_822_610_807_269),
        ] {
            assert!((RobustKernel::Huber(1.5).evaluate(s).0 - huber).abs() < 1e-12);
            assert!((RobustKernel::Cauchy(1.5).evaluate(s).0 - cauchy).abs() < 1e-12);
        }
    }

    /// The `f32` losses divided by their curvature at zero, which only scales
    /// the objective.
    #[test]
    fn conversion_keeps_the_weights() {
        for loss in [
            RobustLoss::Huber { mu: 1.5 },
            RobustLoss::Cauchy { mu: 1.5 },
            RobustLoss::GemanMcClure { mu: 1.5 },
            RobustLoss::Welsch { mu: 1.5 },
            RobustLoss::Tukey { mu: 1.5 },
            RobustLoss::TruncatedLeastSquares { c: 1.5 },
        ] {
            for r in [0.1f32, 0.9, 1.4, 1.6, 7.0] {
                let w = RobustKernel::from(loss).evaluate(f64::from(r * r)).1;
                assert!((w - f64::from(loss.weight(r))).abs() < 1e-6, "{loss:?} {r}");
            }
        }
    }

    #[test]
    fn validity() {
        assert!(ALL.iter().all(RobustKernel::is_valid));
        for c in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(!RobustKernel::Huber(c).is_valid());
        }
    }
}
