//! Robust Estimation Module
//!
//! Provides a generic RANSAC implementation that can be used for any model estimation task.

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use std::marker::PhantomData;

/// Start of the random samples: the same data gives the same result, as in OpenCV.
const SEED: u64 = 0;

/// Configuration for robust estimation
#[derive(Debug, Clone)]
pub struct RobustConfig {
    pub threshold: f64,
    pub max_iterations: usize,
    pub confidence: f64,
}

impl Default for RobustConfig {
    fn default() -> Self {
        Self {
            threshold: 1.0,
            max_iterations: 1000,
            confidence: 0.99,
        }
    }
}

/// Result of robust estimation
#[derive(Debug, Clone)]
pub struct RobustResult<M> {
    pub model: Option<M>,
    pub inliers: Vec<bool>,
    pub num_inliers: usize,
    pub residual: f64,
}

/// Trait for models that can be estimated robustly
pub trait RobustModel<D> {
    type Model: Clone;

    /// Minimum number of data points required to estimate the model
    fn min_sample_size(&self) -> usize;

    /// Estimate model from a minimal sample
    fn estimate(&self, data: &[&D]) -> Option<Self::Model>;

    /// Compute error for a single data point against the model
    fn compute_error(&self, model: &Self::Model, data: &D) -> f64;
}

/// Generic RANSAC engine
pub struct Ransac<D, M: RobustModel<D>> {
    config: RobustConfig,
    _phantom: PhantomData<(D, M)>,
}

impl<D, M: RobustModel<D>> Ransac<D, M> {
    pub fn new(config: RobustConfig) -> Self {
        Self {
            config,
            _phantom: PhantomData,
        }
    }

    pub fn run(&self, estimator: &M, data: &[D]) -> RobustResult<M::Model> {
        let n = data.len();
        let k = estimator.min_sample_size();

        if n < k {
            return RobustResult {
                model: None,
                inliers: vec![false; n],
                num_inliers: 0,
                residual: f64::INFINITY,
            };
        }

        let mut best_model = None;
        let mut best_inliers = vec![false; n];
        let mut best_num_inliers = 0;
        let mut best_residual = f64::INFINITY;

        // Adaptive iteration bound (Fischler & Bolles 1981)
        let mut adaptive_k = self.config.max_iterations as f64;

        let mut rng = StdRng::seed_from_u64(SEED);
        let mut indices: Vec<usize> = (0..n).collect();

        for iteration in 0..self.config.max_iterations {
            // Terminate when the loop counter exceeds the adaptive bound
            if iteration as f64 >= adaptive_k {
                break;
            }

            // 1. Sample
            // Only k indices are needed: shuffle k, not all n.
            let (chosen, _) = indices.partial_shuffle(&mut rng, k);
            let sample: Vec<&D> = chosen.iter().map(|&i| &data[i]).collect();

            // 2. Estimate
            if let Some(model) = estimator.estimate(&sample) {
                // 3. Score
                let mut inliers = vec![false; n];
                let mut num_inliers = 0;
                let mut total_error = 0.0;

                for (j, d) in data.iter().enumerate() {
                    let err = estimator.compute_error(&model, d);
                    if err < self.config.threshold {
                        inliers[j] = true;
                        num_inliers += 1;
                        total_error += err;
                    }
                }

                let residual = if num_inliers > 0 {
                    total_error / num_inliers as f64
                } else {
                    f64::INFINITY
                };

                if num_inliers > best_num_inliers
                    || (num_inliers == best_num_inliers && residual < best_residual)
                {
                    best_num_inliers = num_inliers;
                    best_inliers = inliers;
                    best_model = Some(model);
                    best_residual = residual;

                    // Update adaptive iteration bound:
                    // w = inlier ratio, k = log(1 - confidence) / log(1 - w^sample_size)
                    let w = best_num_inliers as f64 / n as f64;
                    let w_k = w.powi(k as i32);
                    if w_k >= 1.0 {
                        // Every point is an inlier: no later sample can do
                        // better. The formula's `ln(0)` used to be skipped
                        // here, leaving the bound at max_iterations, so the
                        // easiest possible input ran the longest.
                        adaptive_k = (iteration + 1) as f64;
                    } else if w_k > 0.0 {
                        let new_k = (1.0 - self.config.confidence).ln() / (1.0 - w_k).ln();
                        adaptive_k = new_k.min(self.config.max_iterations as f64);
                    }
                }
            }
        }

        // Final refit on the consensus set, as OpenCV does after RANSAC: the
        // winning model came from one minimal sample, so it carries that
        // sample's noise (and, with the all-inlier early stop, is simply the
        // first sample drawn). Estimators that use every point they are given
        // (DLT homography, 8-point F) return the least-squares model on the
        // inliers. The refit is kept only if it is no worse - at least as many
        // inliers and no larger mean error - so an estimator that only reads
        // its first k points cannot make the result worse.
        if best_model.is_some() && best_num_inliers > k {
            {
                let consensus: Vec<&D> = data
                    .iter()
                    .zip(&best_inliers)
                    .filter_map(|(d, &inl)| inl.then_some(d))
                    .collect();
                if let Some(refit) = estimator.estimate(&consensus) {
                    let mut inliers = vec![false; n];
                    let (mut count, mut total) = (0usize, 0.0f64);
                    for (j, d) in data.iter().enumerate() {
                        let err = estimator.compute_error(&refit, d);
                        if err < self.config.threshold {
                            inliers[j] = true;
                            count += 1;
                            total += err;
                        }
                    }
                    let residual = if count > 0 {
                        total / count as f64
                    } else {
                        f64::INFINITY
                    };
                    if count >= best_num_inliers && residual <= best_residual {
                        best_model = Some(refit);
                        best_inliers = inliers;
                        best_num_inliers = count;
                        best_residual = residual;
                    }
                }
            }
        }

        RobustResult {
            model: best_model,
            inliers: best_inliers,
            num_inliers: best_num_inliers,
            residual: best_residual,
        }
    }
}

/// Generic LMedS (Least Median of Squares) engine
pub struct LMedS<D, M: RobustModel<D>> {
    config: RobustConfig,
    _phantom: PhantomData<(D, M)>,
}

impl<D, M: RobustModel<D>> LMedS<D, M> {
    pub fn new(config: RobustConfig) -> Self {
        Self {
            config,
            _phantom: PhantomData,
        }
    }

    pub fn run(&self, estimator: &M, data: &[D]) -> RobustResult<M::Model> {
        let n = data.len();
        let k = estimator.min_sample_size();

        if n < k {
            return RobustResult {
                model: None,
                inliers: vec![false; n],
                num_inliers: 0,
                residual: f64::INFINITY,
            };
        }

        let mut best_model = None;
        let mut best_median_error = f64::INFINITY;

        let mut rng = StdRng::seed_from_u64(SEED);
        let mut indices: Vec<usize> = (0..n).collect();

        for _ in 0..self.config.max_iterations {
            indices.shuffle(&mut rng);
            let sample: Vec<&D> = (0..k).map(|i| &data[indices[i]]).collect();

            if let Some(model) = estimator.estimate(&sample) {
                let mut errors: Vec<f64> = data
                    .iter()
                    .map(|d| estimator.compute_error(&model, d))
                    .filter(|&e| e.is_finite())
                    .collect();

                if errors.is_empty() {
                    continue;
                }

                // Square the errors so the sqrt in the sigma formula is correct:
                // compute_error() returns Euclidean distances (unsquared), but the
                // sigma formula assumes squared errors under the median.
                errors.iter_mut().for_each(|e| *e = *e * *e);

                errors.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

                let median_error = errors[errors.len() / 2];

                if median_error < best_median_error {
                    best_median_error = median_error;
                    best_model = Some(model);
                }
            }
        }

        // Final inlier count based on the best model and a derived threshold
        // Standard LMedS threshold: 2.5 * 1.4826 * (1 + 5/(n-k)) * sqrt(best_median_error)
        let mut inliers = vec![false; n];
        let mut num_inliers = 0;
        let mut best_residual = f64::INFINITY;

        if let Some(ref model) = best_model {
            // `n - k` is zero exactly when the minimal sample is the whole data
            // set, and the standard `1 + 5/(n-k)` factor then divides by zero.
            // Because the median residual is also zero for an exact fit, the
            // `0 * inf` that followed made the threshold NaN and no point could
            // ever be classified as an inlier. Floor the degrees of freedom at
            // one so the scale stays finite.
            let dof = (n - k).max(1) as f64;
            let sigma = 1.4826 * (1.0 + 5.0 / dof) * best_median_error.sqrt();
            let threshold = 2.5 * sigma;
            let mut total_error = 0.0;

            for (j, d) in data.iter().enumerate() {
                // Inclusive: an exact fit has a median residual of zero, so the
                // derived threshold is zero too, and the points with zero
                // residual are precisely the consensus. Testing `err < threshold`
                // rejected every one of them and reported a perfectly fit model
                // as having no inliers.
                let err = estimator.compute_error(model, d);
                if err <= threshold {
                    inliers[j] = true;
                    num_inliers += 1;
                    total_error += err;
                }
            }
            best_residual = if num_inliers > 0 {
                total_error / num_inliers as f64
            } else {
                f64::INFINITY
            };
        }

        RobustResult {
            model: best_model,
            inliers,
            num_inliers,
            residual: best_residual,
        }
    }
}

/// Generic PROSAC (Progressive Sample Consensus) engine
pub struct Prosac<D, M: RobustModel<D>> {
    config: RobustConfig,
    _phantom: PhantomData<(D, M)>,
}

impl<D, M: RobustModel<D>> Prosac<D, M> {
    pub fn new(config: RobustConfig) -> Self {
        Self {
            config,
            _phantom: PhantomData,
        }
    }

    /// Run PROSAC estimation.
    /// data: The data points, MUST BE SORTED BY QUALITY (best first).
    pub fn run(&self, estimator: &M, data: &[D]) -> RobustResult<M::Model> {
        let n = data.len();
        let m = estimator.min_sample_size();

        if n < m {
            return RobustResult {
                model: None,
                inliers: vec![false; n],
                num_inliers: 0,
                residual: f64::INFINITY,
            };
        }

        let mut best_model = None;
        let mut best_inliers = vec![false; n];
        let mut best_num_inliers = 0;
        let mut best_residual = f64::INFINITY;

        let mut rng = StdRng::seed_from_u64(SEED);

        // PROSAC parameters
        let t_max = self.config.max_iterations;
        let mut n_sub = m;

        // Precompute C(N, m) for the growth function denominator
        let mut c_total = 1.0_f64;
        for i in 0..m {
            c_total *= (n - i) as f64 / (m - i) as f64;
        }

        // Initialize t_n = C(m, m) / C(N, m) * t_max = 1 / C(N, m) * t_max
        let mut t_n = t_max as f64 / c_total;

        // Adaptive iteration bound (same as RANSAC)
        let mut adaptive_k = t_max as f64;

        for t in 1..=t_max {
            // Terminate when the loop counter exceeds the adaptive bound
            if t as f64 > adaptive_k {
                break;
            }

            // 1. Determine size of subset to sample from (Growth Function)
            // Progressive sampling: starts with small subset of high-quality data
            // Use recurrence: T_{n+1} = (n+1)/(n+1-m) * T_n
            while t > t_n as usize && n_sub < n {
                let prev_n_sub = n_sub as f64;
                n_sub += 1;
                t_n = t_n * (prev_n_sub + 1.0) / (prev_n_sub + 1.0 - m as f64);
            }

            // 2. Sample
            let mut sample_indices = Vec::with_capacity(m);
            if n_sub < n {
                // Choice of m-1 points from n_sub-1 and 1 point being the n_sub-th
                sample_indices.push(n_sub - 1);
                let mut pool: Vec<usize> = (0..n_sub - 1).collect();
                pool.shuffle(&mut rng);
                sample_indices.extend(pool.iter().take(m - 1));
            } else {
                // Standard RANSAC sampling if subset reached full data
                let mut pool: Vec<usize> = (0..n).collect();
                pool.shuffle(&mut rng);
                sample_indices.extend(pool.iter().take(m));
            }

            let sample: Vec<&D> = sample_indices.iter().map(|&idx| &data[idx]).collect();

            // 3. Estimate & Score
            if let Some(model) = estimator.estimate(&sample) {
                let mut inliers = vec![false; n];
                let mut num_inliers = 0;
                let mut total_error = 0.0;

                for (j, d) in data.iter().enumerate() {
                    let err = estimator.compute_error(&model, d);
                    if err < self.config.threshold {
                        inliers[j] = true;
                        num_inliers += 1;
                        total_error += err;
                    }
                }

                let residual = if num_inliers > 0 {
                    total_error / num_inliers as f64
                } else {
                    f64::INFINITY
                };

                if num_inliers > best_num_inliers
                    || (num_inliers == best_num_inliers && residual < best_residual)
                {
                    best_num_inliers = num_inliers;
                    best_inliers = inliers;
                    best_model = Some(model);
                    best_residual = residual;

                    // Update adaptive iteration bound
                    let w = best_num_inliers as f64 / n as f64;
                    let w_m = w.powi(m as i32);
                    if w_m > 0.0 && w_m < 1.0 {
                        let new_k = (1.0 - self.config.confidence).ln() / (1.0 - w_m).ln();
                        adaptive_k = new_k.min(t_max as f64);
                    }
                }
            }
        }

        RobustResult {
            model: best_model,
            inliers: best_inliers,
            num_inliers: best_num_inliers,
            residual: best_residual,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Point2;

    #[derive(Clone)]
    struct LineModel {
        a: f64,
        b: f64,
        c: f64,
    }

    struct LineEstimator;

    impl LineEstimator {
        fn fit_line(p1: &Point2<f64>, p2: &Point2<f64>) -> LineModel {
            let dx = p2.x - p1.x;
            let dy = p2.y - p1.y;
            let norm = (dx * dx + dy * dy).sqrt();
            if norm < 1e-10 {
                LineModel {
                    a: 0.0,
                    b: 0.0,
                    c: 0.0,
                }
            } else {
                LineModel {
                    a: dy / norm,
                    b: -dx / norm,
                    c: -(dy * p1.x - dx * p1.y) / norm,
                }
            }
        }

        fn distance(model: &LineModel, p: &Point2<f64>) -> f64 {
            (model.a * p.x + model.b * p.y + model.c).abs()
        }
    }

    impl RobustModel<Point2<f64>> for LineEstimator {
        type Model = LineModel;

        fn min_sample_size(&self) -> usize {
            2
        }

        fn estimate(&self, data: &[&Point2<f64>]) -> Option<Self::Model> {
            if data.len() < 2 {
                return None;
            }
            Some(Self::fit_line(data[0], data[1]))
        }

        fn compute_error(&self, model: &Self::Model, point: &Point2<f64>) -> f64 {
            Self::distance(model, point)
        }
    }

    fn create_line_points(
        a: f64,
        b: f64,
        c: f64,
        n_inliers: usize,
        n_outliers: usize,
        noise: f64,
    ) -> Vec<Point2<f64>> {
        use rand::RngExt;
        let mut rng = rand::rng();
        let mut points = Vec::new();

        for i in 0..n_inliers {
            let x = i as f64 * 0.1;
            let y = if b.abs() > 1e-10 {
                -(a * x + c) / b
            } else {
                -c / a
            };
            let y = y + rng.random_range(-noise..noise);
            points.push(Point2::new(x, y));
        }

        for _ in 0..n_outliers {
            let x = rng.random_range(0.0..10.0);
            let y = rng.random_range(-10.0..10.0);
            points.push(Point2::new(x, y));
        }

        points
    }

    #[test]
    fn the_same_data_gives_the_same_result() {
        // Few iterations on noisy points, so that another sample gives another line.
        let points = create_line_points(1.0, -1.0, 0.0, 60, 40, 0.3);
        let config = RobustConfig {
            threshold: 0.2,
            max_iterations: 8,
            confidence: 0.999,
        };
        let line = |fit: RobustResult<LineModel>| fit.model.map(|m| [m.a, m.b, m.c]);
        for _ in 0..5 {
            let c = || config.clone();
            let ransac = || line(Ransac::new(c()).run(&LineEstimator, &points));
            assert_eq!(ransac(), ransac(), "RANSAC");
            let lmeds = || line(LMedS::new(c()).run(&LineEstimator, &points));
            assert_eq!(lmeds(), lmeds(), "LMedS");
            let prosac = || line(Prosac::new(c()).run(&LineEstimator, &points));
            assert_eq!(prosac(), prosac(), "PROSAC");
        }
    }

    mod ransac_tests {
        use super::*;

        #[test]
        fn test_ransac_perfect_data() {
            let points: Vec<Point2<f64>> = (0..10)
                .map(|i| Point2::new(i as f64, i as f64 * 2.0))
                .collect();

            let ransac = Ransac::new(RobustConfig {
                threshold: 0.1,
                confidence: 0.99,
                max_iterations: 100,
            });

            let estimator = LineEstimator;
            let result = ransac.run(&estimator, &points);

            assert!(result.model.is_some());
            assert!(result.num_inliers >= 8);
        }

        #[test]
        fn test_ransac_with_outliers() {
            let points = create_line_points(2.0, -1.0, 0.0, 20, 5, 0.01);

            let ransac = Ransac::new(RobustConfig {
                threshold: 0.2,
                confidence: 0.99,
                max_iterations: 1000,
            });

            let estimator = LineEstimator;
            let result = ransac.run(&estimator, &points);

            assert!(result.model.is_some());
            assert!(result.num_inliers >= 15);
        }

        #[test]
        fn test_ransac_insufficient_points() {
            let points = vec![Point2::new(0.0, 0.0)];

            let ransac = Ransac::new(RobustConfig {
                threshold: 0.1,
                confidence: 0.99,
                max_iterations: 100,
            });

            let estimator = LineEstimator;
            let result = ransac.run(&estimator, &points);

            assert!(result.model.is_none());
            assert_eq!(result.num_inliers, 0);
        }

        #[test]
        fn test_ransac_empty_data() {
            let points: Vec<Point2<f64>> = vec![];

            let ransac = Ransac::new(RobustConfig {
                threshold: 0.1,
                confidence: 0.99,
                max_iterations: 100,
            });

            let estimator = LineEstimator;
            let result = ransac.run(&estimator, &points);

            assert!(result.model.is_none());
        }

        #[test]
        fn test_ransac_config_default() {
            let config = RobustConfig::default();

            assert_eq!(config.threshold, 1.0);
            assert_eq!(config.confidence, 0.99);
            assert_eq!(config.max_iterations, 1000);
        }

        #[test]
        fn test_ransac_recovers_line_model() {
            // Generate points on y = 2x (i.e., -2x + y = 0, or line a=2, b=-1, c=0)
            // with a few outliers.
            let mut points: Vec<Point2<f64>> = (0..50)
                .map(|i| {
                    let x = i as f64 * 0.2;
                    Point2::new(x, 2.0 * x)
                })
                .collect();
            // Add outliers far from the line
            points.push(Point2::new(1.0, 20.0));
            points.push(Point2::new(3.0, -15.0));
            points.push(Point2::new(5.0, 25.0));

            let ransac = Ransac::new(RobustConfig {
                threshold: 0.5,
                confidence: 0.99,
                max_iterations: 2000,
            });

            let estimator = LineEstimator;
            let result = ransac.run(&estimator, &points);

            let model = result.model.expect("RANSAC should find a model");

            // Check that the recovered line is close to the true line y=2x
            // for inlier points: the residual (distance to model) should be < 0.5
            let mut max_inlier_residual = 0.0f64;
            for (j, p) in points.iter().enumerate() {
                if result.inliers[j] {
                    let dist = LineEstimator::distance(&model, p);
                    if dist > max_inlier_residual {
                        max_inlier_residual = dist;
                    }
                }
            }
            assert!(
                max_inlier_residual < 0.5,
                "All inlier residuals should be < 0.5, but max was {}",
                max_inlier_residual
            );

            // Also verify that the model is close to the true line y=2x by
            // evaluating at two well-separated points
            let d1 = LineEstimator::distance(&model, &Point2::new(0.0, 0.0));
            let d5 = LineEstimator::distance(&model, &Point2::new(5.0, 10.0));
            assert!(
                d1 < 0.5,
                "Origin (0,0) should be close to the recovered line, distance = {}",
                d1
            );
            assert!(
                d5 < 0.5,
                "Point (5,10) should be close to the recovered line, distance = {}",
                d5
            );
        }
    }

    mod lmeds_tests {
        use super::*;

        #[test]
        fn test_lmeds_perfect_data() {
            let points: Vec<Point2<f64>> = (0..10)
                .map(|i| Point2::new(i as f64, i as f64 * 2.0))
                .collect();

            let lmeds = LMedS::new(RobustConfig {
                threshold: 0.1,
                max_iterations: 100,
                confidence: 0.99,
            });

            let estimator = LineEstimator;
            let result = lmeds.run(&estimator, &points);

            assert!(result.model.is_some());
        }

        #[test]
        fn test_lmeds_with_outliers() {
            let points = create_line_points(1.0, -1.0, 0.0, 20, 10, 0.01);

            let lmeds = LMedS::new(RobustConfig {
                threshold: 0.3,
                max_iterations: 500,
                confidence: 0.99,
            });

            let estimator = LineEstimator;
            let result = lmeds.run(&estimator, &points);

            assert!(result.model.is_some());
        }

        #[test]
        fn test_lmeds_handles_nan() {
            let mut points: Vec<Point2<f64>> =
                (0..10).map(|i| Point2::new(i as f64, i as f64)).collect();
            points.push(Point2::new(f64::NAN, 0.0));

            let lmeds = LMedS::new(RobustConfig {
                threshold: 0.1,
                max_iterations: 100,
                confidence: 0.99,
            });

            let estimator = LineEstimator;
            let result = lmeds.run(&estimator, &points);

            assert!(result.model.is_some());
        }
    }

    mod prosac_tests {
        use super::*;

        #[test]
        fn test_prosac_perfect_data() {
            let points: Vec<Point2<f64>> = (0..10)
                .map(|i| Point2::new(i as f64, i as f64 * 2.0))
                .collect();

            let prosac = Prosac::new(RobustConfig {
                threshold: 0.1,
                confidence: 0.99,
                max_iterations: 100,
            });

            let estimator = LineEstimator;
            let result = prosac.run(&estimator, &points);

            assert!(result.model.is_some());
        }

        #[test]
        fn test_prosac_with_outliers() {
            let points = create_line_points(1.5, -1.0, 0.5, 20, 5, 0.01);

            let prosac = Prosac::new(RobustConfig {
                threshold: 0.2,
                confidence: 0.99,
                max_iterations: 500,
            });

            let estimator = LineEstimator;
            let result = prosac.run(&estimator, &points);

            assert!(result.model.is_some());
        }
    }

    mod robust_result_tests {
        use super::*;

        #[test]
        fn test_robust_result_default() {
            let result: RobustResult<LineModel> = RobustResult {
                model: None,
                inliers: vec![],
                num_inliers: 0,
                residual: f64::INFINITY,
            };

            assert!(result.model.is_none());
            assert_eq!(result.num_inliers, 0);
        }
    }

    /// A model that fits its own sample exactly must report that sample as inliers.
    ///
    /// LMedS derives its inlier threshold from the median residual:
    /// `2.5 * 1.4826 * (1 + 5/(n-k)) * sqrt(median)`. Two things went wrong in that
    /// derivation. For an exact fit the median is `0`, so the threshold is `0`, and
    /// the strict `err < threshold` test then rejects every point - a model the
    /// estimator had just fit with zero error was reported as having no consensus
    /// at all (`num_inliers = 0`, `residual = inf`). And when `n == k` the `5/(n-k)`
    /// term is a division by zero, so `0 * inf` made the threshold `NaN`, which
    /// likewise rejects everything. Downstream code that filters on the inlier
    /// mask or the residual therefore sees an empty result for perfectly clean
    /// data.
    #[test]
    fn exact_fit_reports_the_points_it_fit_as_inliers() {
        use nalgebra::Point2;

        struct Line;
        impl Line {
            fn fit(p1: &Point2<f64>, p2: &Point2<f64>) -> (f64, f64, f64) {
                let (dx, dy) = (p2.x - p1.x, p2.y - p1.y);
                let norm = (dx * dx + dy * dy).sqrt();
                if norm < 1e-10 {
                    (0.0, 0.0, 0.0)
                } else {
                    (dy / norm, -dx / norm, -(dy * p1.x - dx * p1.y) / norm)
                }
            }
            fn dist(m: &(f64, f64, f64), p: &Point2<f64>) -> f64 {
                (m.0 * p.x + m.1 * p.y + m.2).abs()
            }
        }
        impl RobustModel<Point2<f64>> for Line {
            type Model = (f64, f64, f64);
            fn min_sample_size(&self) -> usize {
                2
            }
            fn estimate(&self, data: &[&Point2<f64>]) -> Option<Self::Model> {
                if data.len() < 2 {
                    return None;
                }
                Some(Self::fit(data[0], data[1]))
            }
            fn compute_error(&self, m: &Self::Model, p: &Point2<f64>) -> f64 {
                Self::dist(m, p)
            }
        }

        let lmeds = LMedS::new(RobustConfig {
            threshold: 0.1,
            max_iterations: 20,
            confidence: 0.99,
        });

        // More points than the minimal sample: all lie exactly on y = 2x.
        let scored: Vec<Point2<f64>> = (0..10)
            .map(|i| Point2::new(i as f64, 2.0 * i as f64))
            .collect();
        let result = lmeds.run(&Line, &scored);
        assert!(result.model.is_some(), "no model for an exact fit");
        assert_eq!(
            result.num_inliers,
            scored.len(),
            "an exact fit reported {} of {} points as inliers (inliers={:?}, residual={})",
            result.num_inliers,
            scored.len(),
            result.inliers,
            result.residual
        );
        assert!(result.inliers.iter().all(|&inl| inl));
        assert_eq!(result.residual, 0.0);

        // Exactly the minimal sample: the `n - k` in the threshold is zero.
        let minimal = vec![Point2::new(0.0f64, 0.0), Point2::new(1.0, 2.0)];
        let result = lmeds.run(&Line, &minimal);
        assert!(result.model.is_some(), "no model at n == k");
        assert_eq!(
            result.num_inliers, 2,
            "n == k reported {} inliers (inliers={:?}, residual={})",
            result.num_inliers, result.inliers, result.residual
        );
        assert!(result.inliers.iter().all(|&inl| inl));
    }

    /// With every point an inlier, the first exact model ends the search.
    #[test]
    fn ransac_stops_at_once_when_every_point_is_an_inlier() {
        use std::cell::Cell;
        struct Counting<'a>(&'a Cell<usize>);
        impl RobustModel<Point2<f64>> for Counting<'_> {
            type Model = LineModel;
            fn min_sample_size(&self) -> usize {
                2
            }
            fn estimate(&self, data: &[&Point2<f64>]) -> Option<LineModel> {
                self.0.set(self.0.get() + 1);
                LineEstimator.estimate(data)
            }
            fn compute_error(&self, m: &LineModel, p: &Point2<f64>) -> f64 {
                LineEstimator.compute_error(m, p)
            }
        }
        let pts: Vec<Point2<f64>> = (0..50)
            .map(|i| Point2::new(i as f64, 2.0 * i as f64))
            .collect();
        let calls = Cell::new(0);
        let ransac = Ransac::new(RobustConfig {
            threshold: 1e-6,
            max_iterations: 1000,
            confidence: 0.99,
        });
        let r = ransac.run(&Counting(&calls), &pts);
        assert_eq!(r.num_inliers, 50);
        // One sampled model, then one consensus refit.
        assert_eq!(
            calls.get(),
            2,
            "{} estimator calls on an all-inlier set",
            calls.get()
        );
    }
}
