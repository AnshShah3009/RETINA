//! Enhanced RANSAC variants from OpenCV 5.x
//!
//! - **USAC**: Universal SAC with progressive NAPSAC sampling + LO-RANSAC polishing
//! - **NAPSAC**: Nearest-neighbor guided sampling for locally connected structures
//! - **MAGSAC**: Margin-adaptive σ-consensus scoring instead of hard threshold

use nalgebra::Point2;
use rand::rngs::StdRng;
use rand::{Rng, RngExt, SeedableRng};
use rayon::prelude::*;
use std::collections::HashSet;

/// Sampling method for RANSAC
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UsacSampling {
    /// Uniform random sampling
    Uniform,
    /// Progressive NAPSAC — nearest-neighbor guided
    ProgressiveNapsac,
    /// NAPSAC-only sampling
    Napsac,
}

/// Local optimization method
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LocalOptimMethod {
    /// No local optimization
    Null,
    /// Refits a promising model to its inliers
    InnerLo,
    /// The same, and in a long search samples from those inliers first
    InnerAndIterLo,
}

/// Scoring method — the family a scorer implements.
///
/// [`UsacOptions`](crate::UsacOptions) selects one by name.
///
/// Not consumed by [`estimate_usac`]: which family a scorer belongs to is the
/// caller's choice, expressed by which closure they pass. It was previously
/// stored in a `UsacParams::score` field that nothing read.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScoreMethod {
    /// Classic RANSAC: count inliers with hard threshold
    Ransac,
    /// MSAC: M-estimator-based scoring
    Msac,
    /// MAGSAC: σ-consensus margin-adaptive scoring
    Magsac,
    /// LMedS: least median of squares
    Lmeds,
}

/// USAC parameters
///
/// # Three parameters are deliberately absent
///
/// `threshold`, `score` (a [`ScoreMethod`]) and `magsac_sigma_max` used to sit
/// here as documented public fields. They were never read: [`estimate_usac`]
/// delegates inlier classification and model ranking entirely to the
/// caller-supplied `scorer` closure, which returns `(inliers, score, mask)`, so
/// a threshold or a σ bound set here had no effect on anything and read as
/// configuration that worked. They are removed rather than wired up, because
/// threading a second, conflicting source of inlier definitions through the
/// scorer API would reintroduce the same ambiguity in a harder-to-spot place.
///
/// The practical consequence for a caller: build the scorer from the values you
/// want and pass `UsacParams` with only the sampling and iteration controls.
/// [`scorers::score_magsac`] and [`scorers::score_ransac`] take the threshold
/// (and σ bound) as arguments for exactly this reason.
#[derive(Clone)]
pub struct UsacParams {
    /// Iteration budget. `0` selects the adaptive count derived from
    /// `confidence` and the best model's inlier ratio (capped at 10 000);
    /// any other value runs exactly that many iterations.
    pub max_iterations: usize,
    /// Confidence level (probability of sampling all-inlier set)
    pub confidence: f64,
    /// Sampling method
    pub sampling: UsacSampling,
    /// Local optimization method
    pub local_optim: LocalOptimMethod,
    /// NAPSAC neighborhood size
    pub neighbor_count: usize,
    /// Minimum inlier ratio to trigger LO
    pub lo_inlier_ratio: f64,
}

impl Default for UsacParams {
    fn default() -> Self {
        Self {
            max_iterations: 2000,
            confidence: 0.999,
            sampling: UsacSampling::ProgressiveNapsac,
            local_optim: LocalOptimMethod::InnerLo,
            neighbor_count: 8,
            lo_inlier_ratio: 0.1,
        }
    }
}

/// Result of model estimation with quality metrics
#[derive(Debug, Clone)]
pub struct UsacResult<M> {
    /// Best model found.
    pub model: M,
    /// Number of inliers of `model`.
    pub inliers: usize,
    /// Score the caller's scorer gave `model`: a **cost, lower is better**.
    /// [`estimate_usac`] keeps the hypothesis with the smallest score, and
    /// every scorer in [`scorers`] returns a cost (MSAC/MAGSAC truncated
    /// residuals, RANSAC's outlier count).
    pub score: f64,
    /// Per-correspondence inlier flags for `model`.
    pub mask: Vec<bool>,
    /// Hypotheses evaluated before stopping.
    pub iterations: usize,
}

/// USAC-based model estimation
///
/// `scorer(model, points)` returns `(inliers, score, mask)`, where `score` is
/// a **cost**: the hypothesis with the lowest score wins (ties keep the
/// earlier one), and that score is reported in [`UsacResult::score`].
pub fn estimate_usac<M, E, S>(
    points: &[Point2<f64>],
    params: &UsacParams,
    estimator: &E,
    scorer: &S,
    sample_size: usize,
) -> Option<UsacResult<M>>
where
    M: Clone,
    E: Fn(&[Point2<f64>], &[usize]) -> Option<M>,
    S: Fn(&M, &[Point2<f64>]) -> (usize, f64, Vec<bool>),
{
    let n = points.len();
    if n < sample_size {
        return None;
    }

    // The same points give the same result.
    let mut rng = StdRng::seed_from_u64(0);
    let mut best_model: Option<M> = None;
    let mut best_inliers = 0;
    let mut best_score = f64::MAX;
    let mut best_mask = vec![false; n];

    // Precompute neighbor indices for NAPSAC
    let neighbors = if matches!(
        params.sampling,
        UsacSampling::Napsac | UsacSampling::ProgressiveNapsac
    ) {
        compute_neighbors(points, params.neighbor_count)
    } else {
        vec![Vec::new(); n]
    };

    // `max_iterations == 0` selects the adaptive count, as OpenCV's RANSAC
    // computes it: start from a cap and, whenever the best model improves,
    // lower the bound to N = ln(1 - confidence) / ln(1 - w^s) for that
    // model's inlier ratio w. A nonzero `max_iterations` is a fixed budget.
    //
    // The adaptive mode used to fix N once from an *assumed* 50% inlier ratio
    // and never revisit it: at a true 30% ratio with s = 4 that is 107
    // iterations and P(success) = 1 - (1 - 0.3^4)^107 ~= 0.58, not the 0.999
    // asked for.
    const ADAPTIVE_CAP: usize = 10_000;
    let cap = if params.max_iterations == 0 {
        ADAPTIVE_CAP
    } else {
        params.max_iterations
    };
    let confidence = params.confidence.clamp(0.0, 0.999_999);
    let required = |inliers: usize| -> usize {
        let p_good = (inliers as f64 / n as f64).powi(sample_size.min(64) as i32);
        if p_good >= 1.0 - 1e-12 {
            1
        } else if p_good <= 0.0 {
            usize::MAX
        } else {
            (((1.0 - confidence).ln() / (1.0 - p_good).ln()).ceil() as usize).max(1)
        }
    };
    let mut bound = cap;
    let mut iter = 0;

    while iter < bound {
        let sample = match params.sampling {
            UsacSampling::Uniform => sample_uniform(&mut rng, n, sample_size),
            UsacSampling::Napsac => sample_napsac(&mut rng, &neighbors, n, sample_size),
            UsacSampling::ProgressiveNapsac => {
                if iter < bound / 2 {
                    sample_uniform(&mut rng, n, sample_size)
                } else {
                    sample_napsac(&mut rng, &neighbors, n, sample_size)
                }
            }
        };
        iter += 1;

        // Skip degenerate samples (e.g. duplicate/collinear points); they
        // must not abort the whole search.
        let Some(model) = estimator(points, &sample) else {
            continue;
        };
        let (inliers, score, mask) = scorer(&model, points);

        // Local optimization. The refit replaces the model only when it scores
        // better: it minimises the estimator's own error over the old inlier
        // set, which need not lower the scorer's cost.
        let (model, inliers, score, mask) = if inliers
            >= (n as f64 * params.lo_inlier_ratio) as usize
            && params.local_optim != LocalOptimMethod::Null
        {
            refine_local(points, &model, &mask, params, estimator, scorer)
                .filter(|refit| refit.2 < score)
                .unwrap_or((model, inliers, score, mask))
        } else {
            (model, inliers, score, mask)
        };

        if score < best_score {
            best_model = Some(model);
            best_inliers = inliers;
            best_score = score;
            best_mask = mask;
            if params.max_iterations == 0 {
                bound = bound.min(required(best_inliers)).max(iter);
            }
        }
    }

    best_model.map(|m| UsacResult {
        model: m,
        inliers: best_inliers,
        score: best_score,
        mask: best_mask,
        iterations: iter,
    })
}

/// The `k` nearest neighbours of every point, nearest first; ties keep the lower
/// index. Points that are not finite come last.
pub(crate) fn compute_neighbors(points: &[Point2<f64>], k: usize) -> Vec<Vec<usize>> {
    let n = points.len();
    let k = k.min(n.saturating_sub(1));
    if k == 0 {
        return vec![Vec::new(); n];
    }
    let tree = PointTree::new(points);
    (0..n)
        .into_par_iter()
        .with_min_len(256)
        .map(|i| tree.nearest(i, k).0)
        .collect()
}

/// Points per leaf of a [`PointTree`].
const LEAF: usize = 8;

/// A k-d tree over points in the plane.
struct PointTree<'a> {
    points: &'a [Point2<f64>],
    /// The finite points, those of a node next to each other.
    order: Vec<usize>,
    nodes: Vec<TreeNode>,
    /// The other points, ascending.
    unordered: Vec<usize>,
}

/// The points `order[start..end]`.
struct TreeNode {
    low: Point2<f64>,
    high: Point2<f64>,
    /// The lowest index among them, which decides ties. Without it a search
    /// among many equal points would visit all of them.
    first: usize,
    start: usize,
    end: usize,
    /// The second child; the first one follows its parent. 0 for a leaf.
    second: usize,
}

impl<'a> PointTree<'a> {
    fn new(points: &'a [Point2<f64>]) -> Self {
        let finite = |i: &usize| points[*i].x.is_finite() && points[*i].y.is_finite();
        let (order, unordered) = (0..points.len()).partition(finite);
        let mut tree = Self {
            points,
            order,
            nodes: Vec::new(),
            unordered,
        };
        if !tree.order.is_empty() {
            tree.split(0, tree.order.len());
        }
        tree
    }

    /// Adds the node of `order[start..end]` and those below it. Halving keeps
    /// the depth logarithmic.
    fn split(&mut self, start: usize, end: usize) {
        let points = self.points;
        let indices = &mut self.order[start..end];
        let mut low = points[indices[0]];
        let mut high = low;
        let mut first = indices[0];
        for &i in indices.iter() {
            low = low.inf(&points[i]);
            high = high.sup(&points[i]);
            first = first.min(i);
        }
        let node = self.nodes.len();
        self.nodes.push(TreeNode {
            low,
            high,
            first,
            start,
            end,
            second: 0,
        });
        if indices.len() <= LEAF {
            return;
        }
        let axis = usize::from(high.y - low.y > high.x - low.x);
        let half = indices.len() / 2;
        indices.select_nth_unstable_by(half, |&a, &b| {
            points[a][axis].total_cmp(&points[b][axis]).then(a.cmp(&b))
        });
        self.split(start, start + half);
        self.nodes[node].second = self.nodes.len();
        self.split(start + half, end);
    }

    /// The `k` nearest neighbours of point `i`, and the number of points
    /// compared to find them.
    fn nearest(&self, i: usize, k: usize) -> (Vec<usize>, usize) {
        let p = self.points[i];
        // Squared distance and index, ascending.
        let mut found: Vec<(f64, usize)> = Vec::with_capacity(k + 1);
        let mut visited = 0;
        let before =
            |a: (f64, usize), b: (f64, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).is_lt();
        // No point of a node comes before this.
        let bound = |node: &TreeNode| {
            let outside = |axis: usize| {
                (node.low[axis] - p[axis])
                    .max(p[axis] - node.high[axis])
                    .max(0.0)
            };
            (outside(0).powi(2) + outside(1).powi(2), node.first)
        };
        let mut open = Vec::new();
        if p.x.is_finite() && p.y.is_finite() {
            open.push((bound(&self.nodes[0]), 0));
        }
        while let Some((least, at)) = open.pop() {
            if found.len() == k && !before(least, found[k - 1]) {
                continue;
            }
            let node = &self.nodes[at];
            if node.second > 0 {
                let [a, b] = [at + 1, node.second].map(|child| (bound(&self.nodes[child]), child));
                // The nearer child goes last and is searched first.
                open.extend(if before(a.0, b.0) { [b, a] } else { [a, b] });
                continue;
            }
            for &j in self.order[node.start..node.end].iter().filter(|j| **j != i) {
                visited += 1;
                let entry = ((self.points[j] - p).norm_squared(), j);
                if found.len() < k || before(entry, found[k - 1]) {
                    let place = found.partition_point(|e| before(*e, entry));
                    found.insert(place, entry);
                    found.truncate(k);
                }
            }
        }
        let mut nearest: Vec<usize> = found.into_iter().map(|(_, j)| j).collect();
        if nearest.len() < k {
            // Every finite point is in the list already, or `p` is not finite.
            let rest: Vec<usize> = if nearest.is_empty() {
                (0..self.points.len()).collect()
            } else {
                self.unordered.clone()
            };
            let missing = k - nearest.len();
            nearest.extend(rest.into_iter().filter(|j| *j != i).take(missing));
        }
        (nearest, visited)
    }
}

/// Uniform random sampling
fn sample_uniform(rng: &mut impl Rng, n: usize, sample_size: usize) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..n).collect();
    let mut sample = Vec::with_capacity(sample_size);
    for i in 0..sample_size {
        let j = rng.random_range(i..n);
        indices.swap(i, j);
        sample.push(indices[i]);
    }
    sample
}

/// NAPSAC guided sampling
fn sample_napsac(
    rng: &mut impl Rng,
    neighbors: &[Vec<usize>],
    n: usize,
    sample_size: usize,
) -> Vec<usize> {
    let i0 = rng.random_range(0..n);
    let mut used = HashSet::new();
    used.insert(i0);
    let mut sample = vec![i0];

    while sample.len() < sample_size {
        if sample.len() == 1 {
            // Sample from neighbors of first point
            let ni = &neighbors[i0];
            if !ni.is_empty() {
                let next = ni[rng.random_range(0..ni.len())];
                if used.insert(next) {
                    sample.push(next);
                } else {
                    break;
                }
            } else {
                break;
            }
        } else {
            // Fill remaining uniformly
            let idx = rng.random_range(0..n);
            if used.insert(idx) {
                sample.push(idx);
            }
        }
    }

    // If we couldn't get enough NAPSAC samples, fill uniformly
    while sample.len() < sample_size {
        let idx = rng.random_range(0..n);
        if used.insert(idx) {
            sample.push(idx);
        }
    }
    sample
}

/// Local model refinement on best inliers
fn refine_local<M: Clone>(
    points: &[Point2<f64>],
    _model: &M,
    mask: &[bool],
    _params: &UsacParams,
    estimator: &impl Fn(&[Point2<f64>], &[usize]) -> Option<M>,
    scorer: &impl Fn(&M, &[Point2<f64>]) -> (usize, f64, Vec<bool>),
) -> Option<(M, usize, f64, Vec<bool>)> {
    let inlier_indices: Vec<usize> = (0..points.len()).filter(|&i| mask[i]).collect();
    if inlier_indices.len() < 4 {
        return None;
    }
    let refined = estimator(points, &inlier_indices)?;
    let (inliers, score, mask) = scorer(&refined, points);
    Some((refined, inliers, score, mask))
}

/// Scoring functions
pub mod scorers {
    use super::*;

    /// MSAC scoring: the truncated quadratic cost `sum(min(d^2, t^2))`,
    /// minimized, with the hard-threshold inlier count alongside it.
    ///
    /// The `residual` closure is the model-distance metric this API always
    /// needed: a generic `M: Clone` carries no way to measure how far a point
    /// lies from a model. Before it existed this function could not work - it
    /// first returned `(0, 0.0, mask)` for *every* model (silently zero
    /// inliers), then panicked - so no working caller can be broken by the
    /// signature.
    pub fn score_msac<M, F>(
        model: &M,
        points: &[Point2<f64>],
        threshold: f64,
        residual: F,
    ) -> (usize, f64, Vec<bool>)
    where
        F: Fn(&M, &Point2<f64>) -> f64,
    {
        let t2 = threshold * threshold;
        let mut inliers = 0;
        let mut score = 0.0;
        let mut mask = vec![false; points.len()];
        for (i, p) in points.iter().enumerate() {
            let d = residual(model, p);
            let d2 = d * d;
            if d < threshold {
                inliers += 1;
                mask[i] = true;
            }
            score += if d2 < t2 { d2 } else { t2 };
        }
        (inliers, score, mask)
    }

    /// MAGSAC-style scoring: the MSAC truncated-quadratic cost marginalised
    /// over noise levels, rather than evaluated at one threshold. The cost is
    /// averaged over `K = 10` thresholds `sigma_max * k / K`, each term
    /// normalised by its threshold squared so every level contributes on the
    /// same scale; inliers and the mask are those within `sigma_max`.
    ///
    /// This is a marginalised MSAC in the spirit of MAGSAC (Barath et al.
    /// 2019), not MAGSAC++'s chi-distribution weighting. It replaces an
    /// integer sweep `1..=sigma_max as usize` that never ran for
    /// `sigma_max < 1` - every model scored `(0, f64::MAX)`, so
    /// `estimate_usac` returned `None` on a perfect line at `sigma_max = 0.5`
    /// - and that, because inlier counts only grow with the threshold, always
    /// picked the largest integer sigma: plain MSAC at `floor(sigma_max)`.
    pub fn score_magsac<M, F>(
        model: &M,
        points: &[Point2<f64>],
        sigma_max: f64,
        residual: F,
    ) -> (usize, f64, Vec<bool>)
    where
        F: Fn(&M, &Point2<f64>) -> f64,
    {
        if !(sigma_max > 0.0) || !sigma_max.is_finite() {
            return (0, f64::MAX, vec![false; points.len()]);
        }
        const K: usize = 10;
        let mut cost = 0.0;
        for k in 1..=K {
            let t = sigma_max * k as f64 / K as f64;
            let (_, s, _) = score_msac(model, points, t, &residual);
            cost += s / (t * t);
        }
        let (inliers, _, mask) = score_msac(model, points, sigma_max, &residual);
        (inliers, cost / K as f64, mask)
    }

    /// RANSAC hard-threshold scoring: the inlier count decides, and the score
    /// is the **outlier** count so the caller's `score < best_score` minimizer
    /// ranks more-inlier models first.
    ///
    /// This used to delegate to [`score_msac`] and therefore panicked exactly
    /// as it did, while its documentation called it "the usable scorer".
    pub fn score_ransac<M, F>(
        model: &M,
        points: &[Point2<f64>],
        threshold: f64,
        residual: F,
    ) -> (usize, f64, Vec<bool>)
    where
        F: Fn(&M, &Point2<f64>) -> f64,
    {
        let mut inliers = 0;
        let mut score = 0.0;
        let mut mask = vec![false; points.len()];
        for (i, p) in points.iter().enumerate() {
            if residual(model, p) < threshold {
                inliers += 1;
                mask[i] = true;
            } else {
                score += 1.0;
            }
        }
        (inliers, score, mask)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line_model(points: &[Point2<f64>], sample: &[usize]) -> Option<(f64, f64)> {
        if sample.len() < 2 {
            return None;
        }
        let p1 = points[sample[0]];
        let p2 = points[sample[1]];
        let dx = p2.x - p1.x;
        if dx.abs() < 1e-10 {
            return None;
        }
        let m = (p2.y - p1.y) / dx;
        let b = p1.y - m * p1.x;
        Some((m, b))
    }

    fn line_score(model: &(f64, f64), points: &[Point2<f64>]) -> (usize, f64, Vec<bool>) {
        let t = 0.1;
        let t2 = t * t;
        let mut inliers = 0;
        let mut score = 0.0;
        let mut mask = vec![false; points.len()];
        for (i, p) in points.iter().enumerate() {
            let d = (p.y - (model.0 * p.x + model.1)).abs();
            if d * d < t2 {
                inliers += 1;
                mask[i] = true;
                score += d;
            } else {
                score += t;
            }
        }
        (inliers, score, mask)
    }

    /// The residual metric the `scorers` functions take.
    fn line_residual(model: &(f64, f64), p: &Point2<f64>) -> f64 {
        (p.y - (model.0 * p.x + model.1)).abs()
    }

    /// The bounded neighbour search returns what a full sort by distance, then
    /// index, returns, on scattered points and on a grid full of ties.
    #[test]
    fn neighbors_match_a_full_sort() {
        let mut s: u64 = 5;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        for cell in [0.0, 60.0] {
            let pts: Vec<Point2<f64>> = (0..200)
                .map(|_| {
                    let (x, y) = (rnd() * 640.0, rnd() * 480.0);
                    if cell > 0.0 {
                        Point2::new((x / cell).floor(), (y / cell).floor())
                    } else {
                        Point2::new(x, y)
                    }
                })
                .collect();
            for k in [0, 1, 8, 500] {
                let got = compute_neighbors(&pts, k);
                for (i, a) in pts.iter().enumerate() {
                    let mut all: Vec<(f64, usize)> = (0..pts.len())
                        .filter(|&j| j != i)
                        .map(|j| ((pts[j].x - a.x).hypot(pts[j].y - a.y), j))
                        .collect();
                    all.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let want: Vec<usize> = all.iter().take(k).map(|e| e.1).collect();
                    assert_eq!(got[i], want, "cell {cell}, k {k}, point {i}");
                }
            }
        }
    }

    /// The work per point does not grow with the number of points, wherever they
    /// lie: comparing every pair of 100,000 matches took minutes.
    #[test]
    fn neighbors_are_found_without_comparing_every_pair() {
        let mut s: u64 = 9;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let n = 20_000;
        let scattered: Vec<_> = (0..n)
            .map(|_| Point2::new(rnd() * 4000.0, rnd() * 3000.0))
            .collect();
        // Half of the points in one spot, one of the others very far away.
        let mut clusters: Vec<_> = (0..n)
            .map(|i| Point2::new(rnd(), rnd()) * if i % 2 == 0 { 1e-6 } else { 4000.0 })
            .collect();
        clusters[1] = Point2::new(3.4e38, 3.4e38);
        let same = vec![Point2::new(3.0, 4.0); n];
        let line: Vec<_> = (0..n).map(|i| Point2::new(5.0, (i % 100) as f64)).collect();
        for (what, points) in [
            ("scattered", scattered),
            ("clusters", clusters),
            ("same", same),
            ("line", line),
        ] {
            let tree = PointTree::new(&points);
            let visited: usize = (0..n).map(|i| tree.nearest(i, 12).1).sum();
            assert!(visited < 100 * n, "{what}: {} per point", visited / n);
        }
    }

    /// Points without a position are nobody's neighbours while others are left.
    #[test]
    fn neighbors_of_points_that_are_not_finite() {
        let mut points: Vec<_> = (0..12).map(|i| Point2::new(i as f64, 0.0)).collect();
        points[4].x = f64::NAN;
        points[7].y = f64::INFINITY;
        let all = compute_neighbors(&points, 11);
        assert_eq!(all[3], [2, 1, 5, 0, 6, 8, 9, 10, 11, 4, 7]);
        assert_eq!(compute_neighbors(&points, 3)[4], [0, 1, 2]);
        assert!(compute_neighbors(&points[..1], 3)[0].is_empty());
        assert!(compute_neighbors(&[], 3).is_empty());
    }

    /// The scorers are real functions now, so they are tested like any other:
    /// each must rank a true model above a wrong one, and report the same
    /// inlier set. (They previously panicked unconditionally - `score_ransac`
    /// included, despite its docs - so there was nothing to test.)
    #[test]
    fn scorers_rank_the_true_model_first() {
        let pts: Vec<Point2<f64>> = (0..20)
            .map(|i| Point2::new(i as f64, 2.0 * i as f64 + 1.0))
            .collect();
        let good = (2.0, 1.0);
        let bad = (0.0, 10.0);

        let (gi, gs, gm) = scorers::score_ransac(&good, &pts, 0.1, line_residual);
        let (bi, bs, _bm) = scorers::score_ransac(&bad, &pts, 0.1, line_residual);
        assert_eq!(gi, 20, "the true model fits every point");
        assert_eq!(bi, 0, "the wrong model fits none");
        assert!(gs < bs, "outlier count must decrease with quality");
        assert!(gm.iter().all(|&m| m));

        let (mi, ms, _) = scorers::score_msac(&good, &pts, 0.1, line_residual);
        assert_eq!(mi, 20);
        assert!(
            ms < scorers::score_msac(&bad, &pts, 0.1, line_residual).1,
            "MSAC cost must rank the true model lower"
        );

        let (ai, _, am) = scorers::score_magsac(&good, &pts, 3.0, line_residual);
        assert_eq!(ai, 20);
        assert_eq!(am.len(), pts.len());
    }

    /// `UsacResult::score` is the smallest score the scorer produced: the
    /// estimator minimises. (Its documentation used to say "higher is
    /// better".)
    #[test]
    fn result_score_is_the_minimum_the_scorer_returned() {
        use std::cell::RefCell;
        let pts: Vec<Point2<f64>> = (0..30)
            .map(|x| Point2::new(x as f64, if x % 3 == 0 { 50.0 } else { x as f64 }))
            .collect();
        let seen = RefCell::new(Vec::new());
        let scorer = |m: &(f64, f64), p: &[Point2<f64>]| {
            let r = line_score(m, p);
            seen.borrow_mut().push(r.1);
            r
        };
        let params = UsacParams {
            max_iterations: 200,
            ..UsacParams::default()
        };
        let res = estimate_usac(&pts, &params, &line_model, &scorer, 2).unwrap();
        let seen = seen.borrow();
        let min = seen.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = seen.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        assert!(min < max, "the scorer must have seen different models");
        assert_eq!(res.score, min);
        // And the cheapest model is the true line y = x.
        assert!((res.model.0 - 1.0).abs() < 1e-9 && res.model.1.abs() < 1e-9);
    }

    #[test]
    fn the_same_points_give_the_same_result() {
        let pts: Vec<Point2<f64>> = (0..60)
            .map(|i| Point2::new(i as f64, 2.0 * i as f64 + (i * 37 % 23) as f64 * 0.05))
            .collect();
        let params = UsacParams {
            max_iterations: 5,
            ..UsacParams::default()
        };
        let fit = || estimate_usac(&pts, &params, &line_model, &line_score, 2).map(|r| r.model);
        for _ in 0..5 {
            assert_eq!(fit(), fit());
        }
    }

    #[test]
    fn test_usac_line_fit() {
        use rand::RngExt;
        let mut rng = rand::rng();

        let mut pts = Vec::new();
        // Ground truth: y = 2x + 5
        for x in 0..50 {
            pts.push(Point2::new(
                x as f64,
                2.0 * x as f64 + 5.0 + rng.random_range(-0.05..0.05),
            ));
        }
        // Add outliers
        for _ in 0..20 {
            pts.push(Point2::new(
                rng.random_range(0.0..50.0),
                rng.random_range(0.0..100.0),
            ));
        }

        // The inlier threshold lives in the scorer, not in `UsacParams` — it
        // used to be duplicated as a field that nothing read.
        let params = UsacParams::default();

        let result = estimate_usac(&pts, &params, &line_model, &line_score, 2);
        assert!(result.is_some());
        let res = result.unwrap();
        assert!(res.inliers >= 40);
    }

    #[test]
    fn test_usac_auto_iterations_finds_model() {
        // max_iterations == 0 selects the adaptive iteration count. The old
        // formula degenerated to zero iterations and always returned None.
        let mut pts = Vec::new();
        for x in 0..40 {
            pts.push(Point2::new(x as f64, 3.0 * x as f64 + 1.0));
        }
        for _ in 0..10 {
            pts.push(Point2::new(100.0, 0.0));
        }

        let params = UsacParams {
            max_iterations: 0,
            ..Default::default()
        };

        let result = estimate_usac(&pts, &params, &line_model, &line_score, 2);
        assert!(result.is_some(), "auto-iteration USAC must find the line");
        let res = result.unwrap();
        assert!(res.iterations > 0);
        assert!(res.inliers >= 40);
    }

    /// `score_magsac` must work below sigma 1 and rank models by fit.
    #[test]
    fn magsac_scores_below_unit_sigma() {
        let pts: Vec<Point2<f64>> = (0..30)
            .map(|i| Point2::new(i as f64, 2.0 * i as f64 + 1.0))
            .collect();
        let (inl, score, _) = scorers::score_magsac(&(2.0, 1.0), &pts, 0.5, line_residual);
        assert_eq!(inl, 30);
        assert!(score < 1e-12, "{score}");
        let near = scorers::score_magsac(&(2.0, 1.2), &pts, 0.5, line_residual).1;
        let far = scorers::score_magsac(&(2.0, 3.0), &pts, 0.5, line_residual).1;
        assert!(score < near && near < far, "{score} {near} {far}");
    }

    /// Adaptive iterations follow the best model's inlier ratio: an all-inlier
    /// problem stops after a handful, and a 30%-inlier problem still meets
    /// the requested confidence (it used to run a fixed 107 iterations).
    #[test]
    fn adaptive_iterations_track_the_inlier_ratio() {
        let line = |x: f64| 3.0 * x + 1.0;
        let clean: Vec<Point2<f64>> = (0..50)
            .map(|x| Point2::new(x as f64, line(x as f64)))
            .collect();
        let params = UsacParams {
            max_iterations: 0,
            sampling: UsacSampling::Uniform,
            local_optim: LocalOptimMethod::Null,
            ..Default::default()
        };
        let res = estimate_usac(&clean, &params, &line_model, &line_score, 2).unwrap();
        assert!(
            res.iterations <= 5,
            "all-inlier run took {} iterations",
            res.iterations
        );

        let mut s: u64 = 1;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut found = 0;
        for _ in 0..40 {
            let mut pts: Vec<Point2<f64>> = (0..30)
                .map(|x| Point2::new(x as f64, line(x as f64)))
                .collect();
            for _ in 0..70 {
                pts.push(Point2::new(rnd() * 30.0, rnd() * 100.0));
            }
            if let Some(r) = estimate_usac(&pts, &params, &line_model, &line_score, 2)
                && r.inliers >= 30
            {
                found += 1;
            }
        }
        // At confidence 0.999 per run, 38/40 fails with probability ~1e-4.
        // The old fixed count (24 iterations here, from an assumed 50% ratio)
        // succeeds ~90% per run, i.e. ~36/40.
        assert!(found >= 38, "30%-inlier problems solved {found}/40");
    }
}
