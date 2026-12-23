//! Graduated Non-Convexity (GNC) Robust Optimization
//!
//! GNC is a robust optimization technique that gradually transforms a convex
//! surrogate into the target robust cost function. This allows optimization
//! to escape local minima and effectively reject outliers.
//!
//! Based on "Graduated Non-Convexity for Robust Spatial Perception" by Yang et al.

use super::fit_rigid;
use cv_core::RobustLoss;
use nalgebra::{Matrix4, Point3};

/// How much narrower the loss gets with every step (Yang et al. 2020, remark 5).
const NARROWING: f64 = 1.4;

/// GNC optimizer for robust registration
pub struct GNCOptimizer {
    pub loss: RobustLoss,
    /// The most steps with `loss` itself, after the widened ones.
    pub max_iterations: usize,
    /// The most steps with a widened loss. How wide the first one has to be
    /// depends on the residuals; it narrows 1.4 times per step, or faster when
    /// these steps would not suffice.
    pub gnc_iterations: usize,
    /// Stop when a step lowers the cost by less than this fraction of it.
    pub convergence_threshold: f32,
    /// The correspondence-distance budget the caller asked for.
    ///
    /// Kept separately because the robust-loss scale is a *squared* quantity
    /// (`mu: max_residual * max_residual`), so it cannot be used as the inlier
    /// gate without comparing a distance against a distance-squared.
    pub max_correspondence_distance: f32,
}

impl GNCOptimizer {
    /// Create new GNC optimizer with Geman-McClure loss
    pub fn new_geman_mcclure(max_residual: f32) -> Self {
        Self {
            max_correspondence_distance: max_residual,
            loss: RobustLoss::GemanMcClure {
                mu: max_residual * max_residual,
            },
            max_iterations: 50,
            gnc_iterations: 100,
            convergence_threshold: 1e-6,
        }
    }

    /// Create new GNC optimizer with Truncated Least Squares (best for outlier rejection)
    pub fn new_tls(max_residual: f32) -> Self {
        Self {
            max_correspondence_distance: max_residual,
            loss: RobustLoss::TruncatedLeastSquares { c: max_residual },
            max_iterations: 50,
            gnc_iterations: 100,
            convergence_threshold: 1e-6,
        }
    }

    /// Create new GNC optimizer with Welsch loss
    pub fn new_welsch(max_residual: f32) -> Self {
        Self {
            max_correspondence_distance: max_residual,
            loss: RobustLoss::Welsch {
                mu: max_residual * max_residual,
            },
            max_iterations: 50,
            gnc_iterations: 100,
            convergence_threshold: 1e-6,
        }
    }

    /// Solve robust registration using GNC
    ///
    /// The first pose is the least-squares fit of all pairs, so the clouds may
    /// be any distance apart. The loss starts so wide that the largest residual
    /// of that fit still counts, which makes the problem close to convex, and
    /// narrows to `self.loss` with one weighted fit per step (algorithm 1 of
    /// Yang et al.). `init_transform` is used when it has a lower cost than the
    /// pose found in this way. Last, the fits go on with `self.loss` until the
    /// cost settles.
    ///
    /// `None` if a pair is out of range or not finite, or if the pairs do not
    /// determine a motion: fewer than three, or all on a line.
    pub fn solve_registration(
        &self,
        source: &[Point3<f32>],
        target: &[Point3<f32>],
        correspondences: &[(usize, usize)],
        init_transform: &Matrix4<f32>,
    ) -> Option<GNCResult> {
        let pairs: Vec<(Point3<f32>, Point3<f32>)> = correspondences
            .iter()
            .map(|&(s, t)| Some((*source.get(s)?, *target.get(t)?)))
            .collect::<Option<_>>()?;
        if pairs.len() < 3 {
            return None;
        }
        let residuals = |pose: &Matrix4<f64>| -> Vec<f64> {
            let distance = |(s, t): &(Point3<f32>, Point3<f32>)| {
                (pose.transform_point(&s.cast()) - t.cast::<f64>()).norm()
            };
            pairs.iter().map(distance).collect()
        };
        let fit = |residuals: &[f64], widening: f64| {
            let weights = residuals.iter().map(|&r| self.weight(r, widening));
            fit_rigid(pairs.iter().zip(weights).map(|(&(s, t), w)| (s, t, w)))
        };
        // Always under the loss the caller asked for. The costs of two widths
        // cannot be compared: a wide loss gives a higher one to the same pose.
        let cost = |residuals: &[f64]| -> f64 {
            let cost = |&r: &f64| f64::from(self.loss.evaluate(r as f32));
            residuals.iter().map(cost).sum()
        };

        let mut pose = fit(&vec![0.0; pairs.len()], 1.0)?;
        let mut errors = residuals(&pose);
        let largest = errors.iter().copied().fold(0.0, f64::max);
        let mut widening = (2.0 * largest * largest / self.scale_squared()).max(1.0);
        let narrowing = NARROWING.max(widening.powf(1.0 / self.gnc_iterations as f64));
        while widening > 1.0 {
            let Some(next) = fit(&errors, widening) else {
                break;
            };
            pose = next;
            errors = residuals(&pose);
            widening /= narrowing;
        }

        let mut lowest = cost(&errors);
        let start = init_transform.cast();
        let start_errors = residuals(&start);
        if cost(&start_errors) < lowest {
            lowest = cost(&start_errors);
            (pose, errors) = (start, start_errors);
        }
        for _ in 0..self.max_iterations {
            // No step raises the cost, as every loss here is concave in the
            // squared residual, except by rounding.
            let Some(next) = fit(&errors, 1.0) else {
                break;
            };
            let next_errors = residuals(&next);
            let gain = lowest - cost(&next_errors);
            if gain > 0.0 {
                lowest -= gain;
                (pose, errors) = (next, next_errors);
            }
            if gain <= f64::from(self.convergence_threshold) * lowest {
                break;
            }
        }

        // Measured at the pose that is returned, which is rounded.
        let transformation: Matrix4<f32> = pose.cast();
        let inliers: Vec<f64> = residuals(&transformation.cast())
            .into_iter()
            .filter(|&r| r < f64::from(self.max_correspondence_distance))
            .collect();
        let rmse = if !inliers.is_empty() {
            let squared_errors: f64 = inliers.iter().map(|r| r * r).sum();
            (squared_errors / inliers.len() as f64).sqrt() as f32
        } else {
            // An empty inlier set is zero *support*, not zero error: every
            // correspondence was found and every one of them fell outside the
            // gate, so the residual is known to exceed
            // `max_correspondence_distance`. Reporting 0.0 claims the opposite,
            // and `fitness` beside it reports 0.0 as well - zero inliers *and*
            // zero error at once, which is not a coherent answer for any
            // transform.
            //
            // Measured: `max_correspondence_distance = 0.0` on perfectly matching
            // clouds gave `Some(GNCResult { fitness: 0.0, inlier_rmse: 0.0,
            // inlier_count: 0, .. })` before the fix. A gate of zero is an
            // ordinary way to ask "what does this report with no inlier budget",
            // and it returned a perfect error score.
            //
            // `INFINITY` rather than `NaN`, for the reason spelled out on
            // `evaluate_registration`: it sorts as worse than any finite error
            // under the ordinary `<` a caller uses to ask "did this converge".
            f32::INFINITY
        };

        Some(GNCResult {
            transformation,
            fitness: inliers.len() as f32 / pairs.len() as f32,
            inlier_rmse: rmse,
            inlier_count: inliers.len(),
            total_correspondences: pairs.len(),
            cost: lowest as f32,
        })
    }

    /// The square of the residual at which the loss begins to give in.
    fn scale_squared(&self) -> f64 {
        let scale = f64::from(self.loss.get_param());
        match self.loss {
            RobustLoss::GemanMcClure { .. } | RobustLoss::Welsch { .. } => scale,
            RobustLoss::TruncatedLeastSquares { .. }
            | RobustLoss::Huber { .. }
            | RobustLoss::Cauchy { .. }
            | RobustLoss::Tukey { .. } => scale * scale,
        }
    }

    /// Weight of a pair under the loss with its squared scale `widening` times
    /// as large. 1 is the loss itself.
    fn weight(&self, residual: f64, widening: f64) -> f64 {
        let wide = widening as f32;
        let loss = match self.loss {
            // Cutting off at a wider distance leaves a problem as far from
            // convex. This is the surrogate of Yang et al., equation 14, whose
            // mu is 1 / widening: the weight falls to 0 over a range.
            RobustLoss::TruncatedLeastSquares { c } if widening > 1.0 => {
                let mu = 1.0 / widening;
                let ratio = residual / f64::from(c);
                return if ratio * ratio <= mu / (mu + 1.0) {
                    1.0
                } else {
                    ((mu * (mu + 1.0)).sqrt() / ratio - mu).max(0.0)
                };
            }
            RobustLoss::TruncatedLeastSquares { c } => RobustLoss::TruncatedLeastSquares { c },
            RobustLoss::GemanMcClure { mu } => RobustLoss::GemanMcClure { mu: mu * wide },
            RobustLoss::Welsch { mu } => RobustLoss::Welsch { mu: mu * wide },
            RobustLoss::Huber { mu } => RobustLoss::Huber {
                mu: mu * wide.sqrt(),
            },
            RobustLoss::Cauchy { mu } => RobustLoss::Cauchy {
                mu: mu * wide.sqrt(),
            },
            RobustLoss::Tukey { mu } => RobustLoss::Tukey {
                mu: mu * wide.sqrt(),
            },
        };
        loss.weight(residual as f32).into()
    }
}

/// Result from GNC optimization
#[derive(Debug, Clone)]
pub struct GNCResult {
    pub transformation: Matrix4<f32>,
    pub fitness: f32,
    pub inlier_rmse: f32,
    pub inlier_count: usize,
    pub total_correspondences: usize,
    pub cost: f32,
}

/// Convenience function for robust registration with GNC
pub fn registration_gnc(
    source: &[Point3<f32>],
    target: &[Point3<f32>],
    correspondences: &[(usize, usize)],
    max_correspondence_distance: f32,
    loss_type: RobustLossType,
) -> Option<GNCResult> {
    // Reject non-finite input explicitly.
    //
    // Without this the malformed point is dropped *by accident* rather than by
    // design: its residual is NaN, `exp(-NaN)` is 0, so every robust loss
    // assigns it weight 0 and it quietly contributes nothing. Measured, clouds
    // differing only in one NaN coordinate:
    //
    //     finite  -> fitness 1.000000, rmse 0.000000
    //     one NaN -> fitness 0.983333, rmse 0.000000
    //
    // Both `Some`, with a correct-looking identity transform. So the answer is
    // right, but the caller is told a malformed cloud registered cleanly, and
    // the point count that vanished (1 of 60 here) is only visible by comparing
    // `fitness` against 59/60. That is an accident of `exp`, not a contract, and
    // a loss whose weight does not saturate would poison the covariance instead.
    for &(src_idx, tgt_idx) in correspondences.iter() {
        let src_finite = source
            .get(src_idx)
            .is_some_and(|p| p.coords.iter().all(|v| v.is_finite()));
        let tgt_finite = target
            .get(tgt_idx)
            .is_some_and(|p| p.coords.iter().all(|v| v.is_finite()));
        if !src_finite || !tgt_finite {
            return None;
        }
    }
    for p in source.iter().chain(target.iter()) {
        if !p.coords.iter().all(|v| v.is_finite()) {
            return None;
        }
    }

    let optimizer = match loss_type {
        RobustLossType::GemanMcClure => {
            GNCOptimizer::new_geman_mcclure(max_correspondence_distance)
        }
        RobustLossType::TruncatedLeastSquares => GNCOptimizer::new_tls(max_correspondence_distance),
        RobustLossType::Welsch => GNCOptimizer::new_welsch(max_correspondence_distance),
    };

    optimizer.solve_registration(source, target, correspondences, &Matrix4::identity())
}

/// Type of robust loss to use
#[derive(Debug, Clone, Copy)]
pub enum RobustLossType {
    GemanMcClure,
    TruncatedLeastSquares,
    Welsch,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_geman_mcclure_loss() {
        let loss = RobustLoss::GemanMcClure { mu: 1.0 };

        // Small residual - approximately quadratic
        let small = loss.evaluate(0.1);
        assert!(small < 0.01);

        // Large residual - saturates
        let large = loss.evaluate(10.0);
        assert!(large < 1.0); // Should be close to mu

        // Weight decreases for large residuals
        let w_small = loss.weight(0.1);
        let w_large = loss.weight(10.0);
        assert!(w_large < w_small);
    }

    #[test]
    fn a_widened_loss_gives_every_pair_a_say_and_ends_at_the_loss_itself() {
        for optimizer in [
            GNCOptimizer::new_geman_mcclure(0.05),
            GNCOptimizer::new_tls(0.05),
            GNCOptimizer::new_welsch(0.05),
        ] {
            assert!((optimizer.scale_squared() - 0.0025).abs() < 1e-9);
            // A fit depends on the ratios of the weights only.
            let ratio = |far, near, widening| {
                optimizer.weight(far, widening) / optimizer.weight(near, widening)
            };
            // The largest residual sets the first width to 2 r^2 / c^2.
            for largest in [0.1, 3.0, 5000.0] {
                let widening = 2.0 * largest * largest / 0.0025;
                let say = ratio(largest, largest / 2.0, widening);
                assert!((0.2..1.0).contains(&say), "{largest}: {say}");
            }
            let mut last = 1.0;
            for widening in [1000.0, 30.0, 3.0, 1.0] {
                let say = ratio(0.2, 0.02, widening);
                assert!(say <= last, "{widening}: {say} after {last}");
                last = say;
            }
            assert!(last < 0.01, "{last}");
            for residual in [0.0, 0.01, 0.04, 0.06, 1.0] {
                let target = optimizer.loss.weight(residual as f32);
                assert_eq!(optimizer.weight(residual, 1.0), f64::from(target));
            }
        }
    }

    #[test]
    fn test_tls_loss() {
        let loss = RobustLoss::TruncatedLeastSquares { c: 1.0 };

        // Inlier - quadratic
        let inlier = loss.evaluate(0.5);
        assert_eq!(inlier, 0.25);

        // Outlier - truncated
        let outlier = loss.evaluate(2.0);
        assert_eq!(outlier, 1.0);

        // Outlier weight is zero
        let w_outlier = loss.weight(2.0);
        assert_eq!(w_outlier, 0.0);
    }
}
