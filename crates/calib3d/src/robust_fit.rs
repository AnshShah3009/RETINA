//! The robust estimator behind the `*_usac` functions and the affine and
//! similarity fits: hypotheses from minimal samples, a choice of scores, and
//! refits of every new best model.

use crate::Result;
use crate::usac::{LocalOptimMethod, ScoreMethod, UsacResult, UsacSampling, compute_neighbors};
use cv_core::Error;
use nalgebra::Point2;

/// How the robust estimators search: [`crate::find_homography_usac`],
/// [`crate::find_fundamental_mat_usac`], [`crate::find_essential_mat_usac`],
/// [`crate::solve_pnp_usac`], [`crate::estimate_affine_2d`],
/// [`crate::estimate_affine_partial_2d`], [`crate::estimate_affine_3d`] and
/// [`crate::estimate_similarity_3d`].
///
/// The default counts what `cv::USAC_DEFAULT` counts: uniform samples, the MSAC
/// score and local optimisation.
///
/// ```
/// use cv_calib3d::{ScoreMethod, UsacOptions};
///
/// let options = UsacOptions { scoring: ScoreMethod::Magsac, ..UsacOptions::new(2.0) };
/// assert_eq!(options.threshold, 2.0);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct UsacOptions {
    /// Largest error of an inlier, in the units of the target points: pixels
    /// for images. [`ScoreMethod::Lmeds`] ignores it.
    pub threshold: f64,
    /// Probability of having drawn a sample without outliers.
    pub confidence: f64,
    /// Bound on the number of samples.
    pub max_iterations: usize,
    /// What makes a model better than another.
    ///
    /// - `Ransac`: more inliers, then smaller errors.
    /// - `Msac`: the squared errors, each limited to the squared threshold.
    /// - `Magsac`: the MSAC score averaged over all thresholds up to
    ///   `threshold`, which matters less when that is too large.
    /// - `Lmeds`: the median error. Needs no threshold, and at most half of the
    ///   points may be outliers.
    pub scoring: ScoreMethod,
    /// How samples are drawn. `Napsac` takes neighbouring points, which helps
    /// when the inliers form clusters in the source points.
    /// `ProgressiveNapsac` takes them in every second sample.
    pub sampling: UsacSampling,
    /// Refits of every promising model to its inliers. `InnerAndIterLo` also
    /// draws samples from those inliers once the search has taken 100 samples,
    /// which finds models among many more outliers. The final model is always a
    /// refit.
    pub local_optim: LocalOptimMethod,
    /// The same seed gives the same result.
    pub seed: u64,
}

impl UsacOptions {
    /// The defaults with this inlier threshold.
    pub fn new(threshold: f64) -> Self {
        Self {
            threshold,
            ..Self::default()
        }
    }
}

impl Default for UsacOptions {
    fn default() -> Self {
        Self {
            threshold: 3.0,
            confidence: 0.999,
            max_iterations: 5000,
            scoring: ScoreMethod::Msac,
            sampling: UsacSampling::Uniform,
            local_optim: LocalOptimMethod::InnerAndIterLo,
            seed: 0,
        }
    }
}

/// Points per call of [`Problem::squared_errors`].
pub(crate) const BLOCK: usize = 64;

/// A model to fit to point correspondences.
pub(crate) trait Problem {
    type Model: Clone;
    /// Size of a minimal sample.
    const SAMPLE: usize;
    /// How many points of a sample must be inliers for a good model.
    const CLEAN: usize = Self::SAMPLE;
    /// Fewer inliers than this are no result.
    const MIN_INLIERS: usize = Self::SAMPLE;

    fn len(&self) -> usize;

    /// The models that fit a minimal sample exactly.
    fn solve(&self, sample: &[usize], models: &mut Vec<Self::Model>);

    /// The least-squares model of `inliers`, near `start`.
    fn refit(&self, inliers: &[usize], start: &Self::Model) -> Option<Self::Model>;

    /// A last step from the least-squares model of all `inliers`, for a problem
    /// with a better estimate than that. Its result is not compared by score.
    fn polish(&self, _inliers: &[usize], _model: &Self::Model) -> Option<Self::Model> {
        None
    }

    /// The least-squares model at another minimum of the error, if that is
    /// lower than the one of `model`. Refits of `model` cannot get there.
    fn better_minimum(&self, _inliers: &[usize], _model: &Self::Model) -> Option<Self::Model> {
        None
    }

    /// Squared errors of at most [`BLOCK`] points. `NaN` counts as an outlier.
    fn squared_errors(
        &self,
        model: &Self::Model,
        points: impl Iterator<Item = usize>,
        out: &mut [f64],
    );

    /// Where the points are, for [`UsacSampling::Napsac`].
    fn positions(&self) -> Vec<Point2<f64>>;

    /// Another model to try in place of one with these `inliers`, when most of
    /// them are in a special position that does not determine it. `limit` is the
    /// squared threshold.
    fn beyond_degeneracy(
        &self,
        _inliers: &[usize],
        _limit: f64,
        _sampler: &mut Sampler,
    ) -> Option<Self::Model> {
        None
    }
}

/// Deterministic sampler of distinct indices.
pub(crate) struct Sampler(pub u64);

impl Sampler {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n
    }

    /// `out.len()` distinct indices below `n`.
    pub(crate) fn draw(&mut self, n: usize, out: &mut [usize]) {
        for i in 0..out.len() {
            loop {
                let index = self.below(n);
                if !out[..i].contains(&index) {
                    out[i] = index;
                    break;
                }
            }
        }
    }
}

struct Search<'a, P: Problem> {
    problem: &'a P,
    options: &'a UsacOptions,
    /// Squared inlier threshold.
    limit: f64,
    /// Errors, for the median.
    errors: Vec<f64>,
    /// Points for [`Search::is_hopeless`], or none.
    probe: Vec<usize>,
}

impl<P: Problem> Search<'_, P> {
    /// The cost of points with these squared errors, at most one per point.
    fn limited(&self, errors: &[f64]) -> f64 {
        let per_limit = 1.0 / self.limit;
        // `min` returns the other operand for a NaN.
        let relative = errors.iter().map(|e| (e * per_limit).min(1.0));
        match self.options.scoring {
            // An inlier costs less than one point in total, so that the count
            // decides and the errors break ties.
            ScoreMethod::Ransac => {
                let per_point = 1.0 / self.problem.len() as f64;
                relative
                    .map(|u| if u < 1.0 { u * per_point } else { 1.0 })
                    .sum()
            }
            // The integral of min(e^2 / t^2, 1) over t from 0 to the threshold,
            // for u = (e / threshold)^2.
            ScoreMethod::Magsac => relative.map(|u| 2.0 * u.sqrt() - u).sum(),
            ScoreMethod::Msac | ScoreMethod::Lmeds => relative.sum(),
        }
    }

    /// Whether a few random points say that a model is worse than `best`. They
    /// cost two standard deviations more than they would if it were as good.
    fn is_hopeless(&self, model: &P::Model, best: f64) -> bool {
        if self.probe.is_empty() || !best.is_finite() {
            return false;
        }
        let mut errors = [0.0; BLOCK];
        self.problem
            .squared_errors(model, self.probe.iter().copied(), &mut errors);
        let mean = best / self.problem.len() as f64;
        let expected = mean * BLOCK as f64;
        self.limited(&errors) > expected + 2.0 * (expected * (1.0 - mean)).max(0.0).sqrt()
    }

    /// The cost of a model, or infinity once it passes `best`.
    fn cost(&mut self, model: &P::Model, best: f64) -> f64 {
        let n = self.problem.len();
        let median = self.options.scoring == ScoreMethod::Lmeds;
        self.errors.clear();
        let mut cost = 0.0;
        let mut block = [0.0; BLOCK];
        let mut start = 0;
        while start < n {
            let end = n.min(start + BLOCK);
            let errors = &mut block[..end - start];
            self.problem.squared_errors(model, start..end, errors);
            if median {
                let known = |e: &f64| if e.is_nan() { f64::INFINITY } else { *e };
                self.errors.extend(errors.iter().map(known));
            } else {
                cost += self.limited(errors);
            }
            if cost >= best {
                return f64::INFINITY;
            }
            start = end;
        }
        if median {
            let middle = n / 2;
            let (below, upper, _) = self.errors.select_nth_unstable_by(middle, f64::total_cmp);
            let upper = *upper;
            cost = if n % 2 == 1 {
                upper
            } else {
                0.5 * (upper + below.iter().copied().fold(0.0, f64::max))
            };
        }
        cost
    }

    /// The largest squared error of an inlier for a model of this cost.
    fn band(&self, cost: f64) -> f64 {
        if self.options.scoring != ScoreMethod::Lmeds {
            return self.limit;
        }
        // The robust standard deviation of Rousseeuw and Leroy, times 2.5.
        let spare = (self.problem.len() - P::SAMPLE).max(1) as f64;
        let sigma = 2.5 * 1.4826 * (1.0 + 5.0 / spare) * cost.sqrt();
        sigma.powi(2).max(1e-24)
    }

    fn inliers(&self, model: &P::Model, limit: f64) -> Vec<usize> {
        within(self.problem, model, 0..self.problem.len(), limit)
    }

    /// Replaces `best` by better models of samples from its own inliers.
    ///
    /// Few outliers fit a model that is only half right. A sample from its
    /// inliers is therefore much more often free of outliers than one from all
    /// points, by a factor of 100 and more for large samples (Chum, Matas and
    /// Kittler 2003).
    fn resample(&mut self, best: &mut (P::Model, f64), seed: u64) {
        let mut sampler = Sampler(seed);
        let mut sample = vec![0; P::SAMPLE];
        let mut models = Vec::new();
        for _ in 0..3 {
            let before = best.1;
            let inliers = self.inliers(&best.0, self.band(before));
            if inliers.len() <= P::SAMPLE {
                return;
            }
            for _ in 0..40 {
                sampler.draw(inliers.len(), &mut sample);
                for index in &mut sample {
                    *index = inliers[*index];
                }
                models.clear();
                self.problem.solve(&sample, &mut models);
                for model in models.drain(..) {
                    if self.is_hopeless(&model, best.1) {
                        continue;
                    }
                    let cost = self.cost(&model, best.1);
                    if cost < best.1 {
                        *best = (model, cost);
                    }
                }
            }
            if best.1 == before {
                return;
            }
        }
    }

    /// Refits `best` to at most `most` of its inliers while that lowers the cost.
    fn polish(&mut self, best: &mut (P::Model, f64), most: usize) {
        let attempt = |search: &mut Self, best: &mut (P::Model, f64), limit: f64| {
            let mut chosen = search.inliers(&best.0, limit);
            if chosen.len() < P::SAMPLE {
                return false;
            }
            if chosen.len() > most {
                let step = chosen.len().div_ceil(most);
                chosen = chosen.into_iter().step_by(step).collect();
            }
            let Some(model) = search.problem.refit(&chosen, &best.0) else {
                return false;
            };
            let cost = search.cost(&model, best.1);
            let better = cost < best.1;
            if better {
                *best = (model, cost);
            }
            better
        };
        // A sample of close points extrapolates badly. A wider band first
        // recovers the inliers that its model misses.
        let wide = 4.0 * self.band(best.1);
        attempt(self, best, wide);
        for _ in 0..10 {
            let before = best.1;
            let band = self.band(before);
            // The search only ranks models, and its winner is refitted to the end.
            if !attempt(self, best, band) || best.1 > 0.99 * before {
                break;
            }
        }
    }

    /// The least-squares model of its own inliers, near `model`, and these. The
    /// scores of MAGSAC and LMedS have their minimum elsewhere. A refit that
    /// loses inliers is not taken.
    fn least_squares(&self, mut model: P::Model, band: f64) -> (P::Model, Vec<usize>) {
        let mut inliers = self.inliers(&model, band);
        for _ in 0..10 {
            let Some(refit) = self.problem.refit(&inliers, &model) else {
                break;
            };
            let found = self.inliers(&refit, band);
            if found.len() < inliers.len() {
                break;
            }
            model = refit;
            if found == inliers {
                break;
            }
            inliers = found;
        }
        (model, inliers)
    }

    /// The sum of the squared errors, each at most `band`.
    fn limited_squares(&self, model: &P::Model, band: f64) -> f64 {
        let n = self.problem.len();
        let mut block = [0.0; BLOCK];
        let mut sum = 0.0;
        for start in (0..n).step_by(BLOCK) {
            let end = n.min(start + BLOCK);
            let errors = &mut block[..end - start];
            self.problem.squared_errors(model, start..end, errors);
            // `min` returns the other operand for a NaN.
            sum += errors.iter().map(|e| e.min(band)).sum::<f64>();
        }
        sum
    }
}

/// Samples after which a search is known to be a long one, with few inliers.
/// From then on it is worth looking for better models around the best ones;
/// before, the next clean sample comes sooner.
const LONG: usize = 100;

/// Inliers that a refit uses while the search only ranks models.
const REFIT: usize = 1000;

/// The `points` whose squared error is at most `limit`.
pub(crate) fn within<P: Problem>(
    problem: &P,
    model: &P::Model,
    points: impl IntoIterator<Item = usize>,
    limit: f64,
) -> Vec<usize> {
    let mut points = points.into_iter();
    let mut block = [0; BLOCK];
    let mut errors = [0.0; BLOCK];
    let mut found = Vec::new();
    loop {
        let mut count = 0;
        for (slot, i) in block.iter_mut().zip(points.by_ref()) {
            *slot = i;
            count += 1;
        }
        let block = &block[..count];
        problem.squared_errors(model, block.iter().copied(), &mut errors);
        let good = block.iter().zip(&errors).filter(|(_, e)| **e <= limit);
        found.extend(good.map(|(i, _)| *i));
        if count < BLOCK {
            return found;
        }
    }
}

/// Samples needed to draw one free of outliers with the given confidence, when
/// `share` of the points are inliers. Infinitely many when there are none.
pub(crate) fn samples_needed(share: f64, sample: usize, confidence: f64) -> f64 {
    let clean = share.powi(sample as i32);
    if clean >= 1.0 {
        return 1.0;
    }
    // `ln_1p` keeps a tiny share apart from none, which needs endless samples.
    ((1.0 - confidence.clamp(0.0, 1.0 - 1e-12)).ln() / (-clean).ln_1p()).max(1.0)
}

/// Finds the model that `problem`'s points agree on best.
pub(crate) fn search<P: Problem>(
    problem: &P,
    options: &UsacOptions,
) -> Result<UsacResult<P::Model>> {
    let n = problem.len();
    if n < P::SAMPLE {
        return Err(Error::InvalidInput(format!(
            "at least {} correspondences are needed, got {n}",
            P::SAMPLE
        )));
    }
    if !(options.threshold > 0.0 && options.threshold.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "the inlier threshold must be positive, got {}",
            options.threshold
        )));
    }
    if !(0.0..=1.0).contains(&options.confidence) {
        return Err(Error::InvalidInput(format!(
            "the confidence must be between 0 and 1, got {}",
            options.confidence
        )));
    }
    let neighbors = if options.sampling == UsacSampling::Uniform {
        Vec::new()
    } else {
        compute_neighbors(&problem.positions(), 3 * P::SAMPLE)
    };
    // In progressive sampling only every second sample counts.
    let draws = if options.sampling == UsacSampling::ProgressiveNapsac {
        2.0
    } else {
        1.0
    };

    let mut search = Search {
        problem,
        options,
        limit: options.threshold * options.threshold,
        errors: Vec::new(),
        probe: Vec::new(),
    };
    let mut sampler = Sampler(options.seed ^ 0x9e37_79b9_7f4a_7c15);
    if n >= 4 * BLOCK && options.scoring != ScoreMethod::Lmeds {
        search.probe = vec![0; BLOCK];
        sampler.draw(n, &mut search.probe);
    }
    let mut sample = vec![0; P::SAMPLE];
    let mut models = Vec::new();
    let mut best: Option<(P::Model, f64)> = None;
    let mut needed = options.max_iterations as f64;
    let median = options.scoring == ScoreMethod::Lmeds;
    if median {
        // The share of inliers is unknown: every model has half of the points
        // within its median error, the first and worst one included. Expect as
        // many outliers as the median tolerates.
        needed = needed.min(draws * samples_needed(0.5, P::CLEAN, options.confidence));
    }
    // The cost of the last sampled model that led to a better one, without the
    // refits.
    let mut sampled = f64::INFINITY;
    let mut iterations = 0;
    while (iterations as f64) < needed {
        iterations += 1;
        let near = match options.sampling {
            UsacSampling::Uniform => None,
            UsacSampling::ProgressiveNapsac if iterations % 2 == 0 => None,
            _ => {
                let center = sampler.below(n);
                Some((center, &neighbors[center])).filter(|(_, near)| near.len() >= P::SAMPLE)
            }
        };
        match near {
            Some((center, near)) => {
                sampler.draw(near.len(), &mut sample[1..]);
                sample[0] = center;
                for index in &mut sample[1..] {
                    *index = near[*index];
                }
            }
            None => sampler.draw(n, &mut sample),
        }
        models.clear();
        problem.solve(&sample, &mut models);
        let long = iterations >= LONG;
        // The refits make the best model hard to beat. In a long search, models
        // that are only better than it was before them get theirs as well.
        let mut limit = match &best {
            Some(best) if !long => best.1,
            _ => sampled,
        };
        let mut candidate = None;
        for model in models.drain(..) {
            if search.is_hopeless(&model, limit) {
                continue;
            }
            let cost = search.cost(&model, limit);
            if cost < limit {
                limit = cost;
                sampled = cost;
                candidate = Some((model, cost));
            }
        }
        if iterations == LONG && candidate.is_none() {
            candidate = best.clone();
        }
        let Some(mut candidate) = candidate else {
            continue;
        };
        if long && options.local_optim == LocalOptimMethod::InnerAndIterLo {
            search.resample(&mut candidate, sampler.0);
        }
        if options.local_optim != LocalOptimMethod::Null {
            search.polish(&mut candidate, REFIT);
        }
        if best.as_ref().is_some_and(|best| best.1 <= candidate.1) {
            continue;
        }
        let best = best.insert(candidate);
        if median {
            continue;
        }
        let share = search.inliers(&best.0, search.limit).len() as f64 / n as f64;
        needed = needed.min(draws * samples_needed(share, P::CLEAN, options.confidence));
    }
    let Some(mut best) = best else {
        return Err(Error::AlgorithmError(
            "no sample of the points gives a model".into(),
        ));
    };
    search.polish(&mut best, usize::MAX);
    // The median error does not see the half of the points that is worse.
    if !median {
        let inliers = search.inliers(&best.0, search.limit);
        if let Some(model) = problem.beyond_degeneracy(&inliers, search.limit, &mut sampler) {
            let cost = search.cost(&model, f64::INFINITY);
            let mut other = (model, cost);
            search.polish(&mut other, usize::MAX);
            if other.1 < best.1 {
                best = other;
            }
        }
    }
    let band = search.band(best.1);
    let (mut model, mut inliers) = search.least_squares(best.0, band);
    if let Some(other) = problem.better_minimum(&inliers, &model) {
        let (other, others) = search.least_squares(other, band);
        if search.limited_squares(&other, band) < search.limited_squares(&model, band) {
            (model, inliers) = (other, others);
        }
    }
    if let Some(polished) = problem.polish(&inliers, &model) {
        inliers = search.inliers(&polished, band);
        model = polished;
    }
    let score = search.cost(&model, f64::INFINITY);
    if inliers.len() < P::MIN_INLIERS {
        return Err(Error::AlgorithmError("no model has enough inliers".into()));
    }
    let mut mask = vec![false; n];
    for &i in &inliers {
        mask[i] = true;
    }
    Ok(UsacResult {
        model,
        inliers: inliers.len(),
        score,
        mask,
        iterations,
    })
}

#[cfg(test)]
mod tests {
    use super::samples_needed;

    #[test]
    fn a_tiny_share_of_inliers_needs_many_samples() {
        // ln(0.001) / ln(1 - 0.5^4).
        assert!((samples_needed(0.5, 4, 0.999) - 107.033).abs() < 1e-3);
        // 1 - 1e-24 rounds to 1, whose logarithm once made one sample enough.
        let needed = samples_needed(1e-4, 6, 0.999);
        assert!((needed / 6.907_755e24 - 1.0).abs() < 1e-6, "{needed}");
        assert_eq!(samples_needed(0.0, 4, 0.999), f64::INFINITY);
        assert_eq!(samples_needed(1.0, 4, 0.999), 1.0);
    }
}
