//! RANSAC-based Global Registration
//!
//! Uses FPFH feature matching to establish correspondences and RANSAC
//! (with SVD-based rigid transform estimation) to find the best alignment.
//! Also includes Fast Global Registration (FGR) via graduated non-convexity.

#![allow(deprecated)]

use cv_core::point_cloud::PointCloud;
use cv_core::{Error, Result};
use nalgebra::{Matrix4, Point3};
use rayon::prelude::*;
use std::collections::HashSet;

use super::fpfh::FPFHFeature;
use crate::registration::{SimpleNN, evaluate_registration, fit_rigid};

/// Registration result
#[derive(Debug, Clone)]
pub struct GlobalRegistrationResult {
    pub transformation: Matrix4<f32>,
    /// Fraction of all source points with a target point within the maximum
    /// distance. Low for clouds that do not overlap.
    pub fitness: f32,
    /// Root mean square distance of those pairs.
    pub inlier_rmse: f32,
    /// Feature matches, `(source index, target index)`, that agree with
    /// `transformation`.
    pub correspondences: Vec<(usize, usize)>,
}

/// Squared L2 between two FPFH histograms, summed in bin order. The same
/// reduction the linear scan used, so an exact tie stays an exact tie.
fn histogram_dist2(a: &[f32; 33], b: &[f32; 33]) -> f32 {
    a.iter().zip(b.iter()).map(|(a, b)| (a - b).powi(2)).sum()
}

/// Exact nearest neighbour over 33-D FPFH histograms, in a tree of boxes.
///
/// The scan kept the first strict minimum (`dist < best`), which is the lower
/// index on a tie. A candidate replaces the incumbent only when its distance is
/// strictly smaller, or equal and its index is lower. A node is skipped only
/// when it is *strictly* farther than the current worst accepted distance, or
/// as far and without a lower index.
struct FpfhNn {
    /// The histograms in the order of the leaves, with their index.
    entries: Vec<([f32; 33], usize)>,
    /// Depth first, so that the left child is the next node.
    nodes: Vec<FpfhNode>,
}

struct FpfhNode {
    low: [f32; 33],
    high: [f32; 33],
    /// The lowest index in the node.
    first: usize,
    /// The histograms of the node.
    entries: std::ops::Range<usize>,
    /// The right child. `None` for a leaf.
    right: Option<usize>,
}

impl FpfhNode {
    /// Distance to the box. Every term and the order of the sum are those of
    /// [`histogram_dist2`], and rounding keeps the order of two numbers, so this
    /// is never larger than the computed distance to a histogram in the box.
    fn distance(&self, query: &[f32; 33]) -> f32 {
        let sum: f32 = (0..33)
            .map(|bin| {
                let q = query[bin];
                (q - q.clamp(self.low[bin], self.high[bin])).powi(2)
            })
            .sum();
        sum.sqrt()
    }
}

const FPFH_LEAF: usize = 12;

/// The best two of a search, as Euclidean distances.
struct FpfhMatch {
    best: f32,
    index: usize,
    second: f32,
    /// Whether the runner-up is wanted, or only the best.
    two: bool,
}

impl FpfhMatch {
    fn consider(&mut self, idx: usize, dist: f32) {
        if dist < self.best || (dist == self.best && idx < self.index) {
            // On a tie the displaced point is still a neighbour at this
            // distance, so the runner-up collapses onto it.
            if self.index != usize::MAX {
                self.second = self.best;
            }
            self.best = dist;
            self.index = idx;
        } else if dist < self.second {
            self.second = dist;
        }
    }

    /// Whether nothing in `node`, at `distance`, can change the result.
    fn rules_out(&self, node: &FpfhNode, distance: f32) -> bool {
        // The runner-up is the prune threshold if it is wanted.
        let worst = if self.two { self.second } else { self.best };
        distance > worst || (distance == worst && node.first > self.index)
    }
}

impl FpfhNn {
    fn build(features: &[FPFHFeature]) -> Self {
        // A histogram that is not finite is at no distance from anything.
        let mut entries: Vec<_> = features
            .iter()
            .enumerate()
            .filter(|(_, f)| f.histogram.iter().all(|v| v.is_finite()))
            .map(|(i, f)| (f.histogram, i))
            .collect();
        let mut nodes = Vec::new();
        if !entries.is_empty() {
            let all = 0..entries.len();
            Self::build_range(&mut entries, &mut nodes, all);
        }
        Self { entries, nodes }
    }

    fn build_range(
        entries: &mut [([f32; 33], usize)],
        nodes: &mut Vec<FpfhNode>,
        range: std::ops::Range<usize>,
    ) {
        let part = &mut entries[range.clone()];
        let (mut low, mut first) = part[0];
        let mut high = low;
        for (hist, index) in part.iter() {
            first = first.min(*index);
            for bin in 0..33 {
                low[bin] = low[bin].min(hist[bin]);
                high[bin] = high[bin].max(hist[bin]);
            }
        }
        let id = nodes.len();
        nodes.push(FpfhNode {
            low,
            high,
            first,
            entries: range.clone(),
            right: None,
        });
        if part.len() <= FPFH_LEAF {
            return;
        }
        // Split the widest axis. Taking the axes in turn wasted most levels:
        // many bins of an FPFH histogram are close to empty in every point.
        let width = |bin: &usize| high[*bin] - low[*bin];
        let axis = (0..33)
            .max_by(|a, b| width(a).total_cmp(&width(b)))
            .unwrap_or(0);
        let half = part.len() / 2;
        part.select_nth_unstable_by(half, |a, b| {
            a.0[axis].total_cmp(&b.0[axis]).then(a.1.cmp(&b.1))
        });
        let middle = range.start + half;
        Self::build_range(entries, nodes, range.start..middle);
        nodes[id].right = Some(nodes.len());
        Self::build_range(entries, nodes, middle..range.end);
    }

    /// `(index, Euclidean distance)`. Empty or entirely non-finite input
    /// returns `(0, f32::MAX)`, which is what the scan left in its
    /// initialisers.
    fn nearest(&self, query: &[f32; 33]) -> (usize, f32) {
        let found = self.search(query, false);
        if found.index == usize::MAX {
            (0, f32::MAX)
        } else {
            (found.index, found.best)
        }
    }

    /// `(best index, best distance, second distance)`. `second` is `f32::MAX`
    /// when only one finite histogram exists, matching the scan's sentinel.
    /// `None` when nothing finite was seen.
    fn nearest_two(&self, query: &[f32; 33]) -> Option<(usize, f32, f32)> {
        let found = self.search(query, true);
        // The scan's runner-up sentinel is `f32::MAX`, which is finite, so a
        // lone target still enters the ratio test.
        (found.index != usize::MAX).then_some((found.index, found.best, found.second.min(f32::MAX)))
    }

    fn search(&self, query: &[f32; 33], two: bool) -> FpfhMatch {
        let mut found = FpfhMatch {
            best: f32::INFINITY,
            index: usize::MAX,
            second: f32::INFINITY,
            two,
        };
        if !self.nodes.is_empty() && query.iter().all(|v| v.is_finite()) {
            self.visit(0, query, &mut found);
        }
        found
    }

    fn visit(&self, id: usize, query: &[f32; 33], found: &mut FpfhMatch) {
        let node = &self.nodes[id];
        let Some(right) = node.right else {
            for (hist, idx) in &self.entries[node.entries.clone()] {
                // Euclidean, not squared: two sums of squares can share a
                // sqrt, and the scan's strict `<` is on the sqrt.
                found.consider(*idx, histogram_dist2(query, hist).sqrt());
            }
            return;
        };
        let mut children = [id + 1, right].map(|child| (self.nodes[child].distance(query), child));
        if children[1].0 < children[0].0 {
            children.swap(0, 1);
        }
        for (distance, child) in children {
            if !found.rules_out(&self.nodes[child], distance) {
                self.visit(child, query, found);
            }
        }
    }
}

/// Options for [`registration_ransac`]. The defaults are those of Open3D's
/// global registration tutorial.
#[derive(Debug, Clone)]
pub struct RansacRegistrationOption {
    /// Points closer than this match, in the units of the clouds. About 1.5
    /// times the distance between points.
    pub max_correspondence_distance: f32,
    /// Feature matches per hypothesis. Fewer than 3 count as 3.
    pub sample_size: usize,
    /// The most hypotheses to try.
    pub max_iterations: usize,
    /// Stop when a better hypothesis would have been found with this
    /// probability; 1 tries all of `max_iterations`.
    pub confidence: f64,
    /// Use only the matches where each point is the best match of the other.
    /// All matches are used when fewer than a tenth of them are left.
    pub mutual_filter: bool,
    /// Skip a hypothesis when an edge between two of its points is shorter in
    /// one cloud than this fraction of the edge in the other. 0 to 1.
    pub edge_length_similarity: f32,
    /// Equal seeds give equal results, whatever the number of threads.
    pub seed: u64,
}

impl Default for RansacRegistrationOption {
    fn default() -> Self {
        Self {
            max_correspondence_distance: 0.075,
            sample_size: 3,
            max_iterations: 100_000,
            confidence: 0.999,
            mutual_filter: true,
            edge_length_similarity: 0.9,
            seed: 0,
        }
    }
}

/// Global registration using RANSAC: [`registration_ransac`] with the default
/// options except for the ones given here.
pub fn registration_ransac_based_on_feature_matching(
    source: &PointCloud,
    target: &PointCloud,
    source_features: &[FPFHFeature],
    target_features: &[FPFHFeature],
    max_correspondence_distance: f32,
    ransac_n: usize,
    max_iterations: usize,
) -> Result<GlobalRegistrationResult> {
    registration_ransac(
        source,
        target,
        source_features,
        target_features,
        &RansacRegistrationOption {
            max_correspondence_distance,
            sample_size: ransac_n,
            max_iterations,
            ..Default::default()
        },
    )
}

/// Global registration using RANSAC on matches of FPFH features, for clouds in
/// any position. Refine the result with ICP.
///
/// Follows Open3D's `RegistrationRANSACBasedOnFeatureMatching`:
///
/// 1. Match every source feature with the nearest target feature.
/// 2. Fit a rigid motion to a few random matches. Drop it if the edges between
///    the points differ in length, or if it does not bring them together.
/// 3. Fit it again to all matches that agree with it. Open3D has no such step;
///    without it the result carries the noise of a few points.
/// 4. Score it by the whole clouds: the share of source points with a target
///    point within the distance, then the smaller error. The matches cannot be
///    trusted with this, since most of them are wrong.
/// 5. Stop when enough hypotheses were tried for the share of matches that
///    agree with the best one.
///
/// A result is not a success by itself. Clouds without overlap give an error or a
/// low `fitness`, but not one near 0 when both hold large planes, because planes
/// fit each other anywhere: 0.2 to 0.55 for the two ends of a room.
///
/// # Errors
///
/// `InvalidInput` for options out of range or a feature count that differs from
/// the point count, `RuntimeError` when there are too few matches or no
/// hypothesis passes the checks.
pub fn registration_ransac(
    source: &PointCloud,
    target: &PointCloud,
    source_features: &[FPFHFeature],
    target_features: &[FPFHFeature],
    option: &RansacRegistrationOption,
) -> Result<GlobalRegistrationResult> {
    let distance = option.max_correspondence_distance;
    if !(distance > 0.0
        && (0.0..=1.0).contains(&option.confidence)
        && (0.0..=1.0).contains(&option.edge_length_similarity))
    {
        return Err(Error::InvalidInput(format!(
            "RANSAC registration: the distance must be positive, the confidence and the \
             edge length similarity 0 to 1, got {option:?}"
        )));
    }
    if source_features.len() != source.points.len() || target_features.len() != target.points.len()
    {
        return Err(Error::InvalidInput(format!(
            "RANSAC registration: {} and {} features for {} and {} points",
            source_features.len(),
            target_features.len(),
            source.points.len(),
            target.points.len()
        )));
    }

    // All matches count. Only the 1000 with the closest features used to be
    // kept, but close features are not good matches: on a plane they are all
    // alike. Of 12000 points in a room, 1 to 6 of the closest 1000 were right,
    // and 279 to 785 of them all. The clouds were then aligned floor on wall,
    // with a fitness of 0.02 to 0.25.
    let mut matches = match_features(source_features, target_features, option.mutual_filter);
    let finite = |p: &Point3<f32>| p.coords.iter().all(|v| v.is_finite());
    matches.retain(|&(s, t)| finite(&source.points[s]) && finite(&target.points[t]));
    let sample_size = option.sample_size.max(3);
    if matches.len() < sample_size {
        return Err(Error::RuntimeError(
            "Insufficient correspondences".to_string(),
        ));
    }

    let target_nn = SimpleNN::new(target.points.iter().copied().filter(finite).collect());
    let mut best: Option<(Hypothesis, Score)> = None;
    let mut scored = HashSet::new();
    let mut limit = option.max_iterations;
    let mut start = 0;
    while start < limit {
        let end = limit.min(start + BATCH);
        let hypotheses: Vec<(usize, Hypothesis)> = (start..end)
            .into_par_iter()
            .filter_map(|i| {
                let sample = draw(option.seed, i, matches.len(), sample_size);
                let sample: Vec<_> = sample.into_iter().map(|m| matches[m]).collect();
                let pose = fit_sample(source, target, &sample, option)?;
                Some((
                    i,
                    Hypothesis::refined(source, target, &matches, pose, distance),
                ))
            })
            .collect();
        // Right samples end at the same few poses, which need one score.
        let mut hypotheses = hypotheses
            .into_iter()
            .filter(|(_, h)| scored.insert(h.pose.map(f32::to_bits)))
            .peekable();
        while hypotheses.peek().is_some_and(|&(i, _)| i < limit) {
            let group: Vec<_> = hypotheses.by_ref().take(GROUP).collect();
            let to_beat = best.as_ref().map_or(0, |(_, score)| score.pairs);
            let scores: Vec<Option<Score>> = group
                .par_iter()
                .map(|(_, h)| Score::of(source, &target_nn, &h.pose, distance, to_beat))
                .collect();
            // In the order of the hypotheses, so that the threads have no say.
            for ((i, hypothesis), score) in group.into_iter().zip(scores) {
                if i >= limit {
                    break;
                }
                let Some(score) = score else { continue };
                if best.as_ref().is_some_and(|(_, best)| !score.better(best)) {
                    continue;
                }
                let right = hypothesis.agree.len() as f64 / matches.len() as f64;
                let right = right.powi(sample_size as i32);
                best = Some((hypothesis, score));
                if right > 0.0 && option.confidence < 1.0 {
                    let needed = (1.0 - option.confidence).ln() / (-right).ln_1p();
                    limit = limit.min(needed.ceil() as usize);
                }
            }
        }
        start = end;
    }

    let (hypothesis, score) =
        best.ok_or_else(|| Error::RuntimeError("RANSAC failed to find model".to_string()))?;
    Ok(GlobalRegistrationResult {
        transformation: hypothesis.pose,
        fitness: score.pairs as f32 / source.points.len() as f32,
        inlier_rmse: if score.pairs > 0 {
            (score.error / score.pairs as f64).sqrt() as f32
        } else {
            f32::INFINITY
        },
        correspondences: hypothesis.agree,
    })
}

/// Hypotheses drawn at once.
const BATCH: usize = 1024;
/// Hypotheses scored at once. More of them use more threads, but are scored
/// without knowing the best one among them.
const GROUP: usize = 8;
/// Rounds of fitting to the matches that agree. It settles after a few.
const MAX_REFITS: usize = 20;
/// Below this share of mutual matches all are used, as in Open3D.
const MUTUAL_RATIO: f32 = 0.1;

/// The nearest target feature of every source feature, `(source, target)` in
/// the order of the source. A feature that is not finite has no match.
///
/// The match used to be gated by `max_correspondence_distance` - a *metric*
/// distance in the point cloud's units, applied to a distance between 33-D FPFH
/// histograms (which sum to ~100 per sub-histogram). The two scales are
/// unrelated, so the gate kept or dropped matches arbitrarily. Geometric
/// consistency is RANSAC's job, using that distance as its inlier threshold.
fn match_features(
    source: &[FPFHFeature],
    target: &[FPFHFeature],
    mutual: bool,
) -> Vec<(usize, usize)> {
    let to_target = nearest_features(target, &source.iter().map(Some).collect::<Vec<_>>());
    let all: Vec<(usize, usize)> = to_target
        .iter()
        .enumerate()
        .filter_map(|(s, t)| Some((s, (*t)?)))
        .collect();
    if !mutual {
        return all;
    }
    mutual_matches(all, source, target)
}

/// The pairs of `all` where the source feature is also the nearest one of the
/// target feature, or all of them if fewer than a tenth are.
fn mutual_matches(
    all: Vec<(usize, usize)>,
    source: &[FPFHFeature],
    target: &[FPFHFeature],
) -> Vec<(usize, usize)> {
    // Only a target feature that was matched can be matched mutually.
    let mut asked = vec![None; target.len()];
    for &(_, t) in &all {
        asked[t] = Some(&target[t]);
    }
    let to_source = nearest_features(source, &asked);
    let both: Vec<_> = all
        .iter()
        .copied()
        .filter(|&(s, t)| to_source[t] == Some(s))
        .collect();
    if (both.len() as f32) < MUTUAL_RATIO * all.len() as f32 {
        all
    } else {
        both
    }
}

/// Exact nearest neighbour of each query in FPFH space; a tie names the lower index.
fn nearest_features(
    features: &[FPFHFeature],
    queries: &[Option<&FPFHFeature>],
) -> Vec<Option<usize>> {
    let tree = FpfhNn::build(features);
    queries
        .par_iter()
        .map(|query| {
            let (index, distance) = tree.nearest(&(*query)?.histogram);
            (distance < f32::MAX).then_some(index)
        })
        .collect()
}

/// `count` different numbers below `len`, chosen by the seed and the number of
/// the hypothesis alone. splitmix64 (Vigna 2015).
fn draw(seed: u64, iteration: usize, len: usize, count: usize) -> Vec<usize> {
    const STEP: u64 = 0x9e37_79b9_7f4a_7c15;
    let mix = |mut z: u64| {
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut state = mix(mix(seed.wrapping_add(STEP)) ^ iteration as u64);
    let mut chosen = Vec::with_capacity(count);
    while chosen.len() < count {
        state = state.wrapping_add(STEP);
        let index = ((u128::from(mix(state)) * len as u128) >> 64) as usize;
        if !chosen.contains(&index) {
            chosen.push(index);
        }
    }
    chosen
}

/// The motion of a sample of matched points, if they can belong together.
fn fit_sample(
    source: &PointCloud,
    target: &PointCloud,
    sample: &[(usize, usize)],
    option: &RansacRegistrationOption,
) -> Option<Matrix4<f32>> {
    let points = |&(s, t): &(usize, usize)| (source.points[s], target.points[t]);
    // Cheap, and it drops most of the wrong samples: a rigid motion keeps
    // lengths.
    let similar = |a: f32, b: f32| {
        a >= option.edge_length_similarity * b && b >= option.edge_length_similarity * a
    };
    for (i, (s, t)) in sample.iter().map(points).enumerate() {
        for (other_s, other_t) in sample[..i].iter().map(points) {
            if !similar((s - other_s).norm(), (t - other_t).norm()) {
                return None;
            }
        }
    }
    let pose = fit_rigid(sample.iter().map(points).map(|(s, t)| (s, t, 1.0)))?.cast();
    let agree = agreeing(
        source,
        target,
        sample,
        &pose,
        option.max_correspondence_distance,
    );
    (agree.len() == sample.len()).then_some(pose)
}

/// A pose and the matches that agree with it.
struct Hypothesis {
    pose: Matrix4<f32>,
    agree: Vec<(usize, usize)>,
}

impl Hypothesis {
    /// Fit the pose of a sample again to all matches that agree with it (Chum et
    /// al. 2003), until they stay the same.
    ///
    /// The pose of a sample carries the noise of its few matches. Each round
    /// lowers the sum of the squared distances of the matches, cut off at
    /// `distance`: the fit is the best one for the matches that agree, and
    /// choosing them again cannot raise it.
    fn refined(
        source: &PointCloud,
        target: &PointCloud,
        matches: &[(usize, usize)],
        mut pose: Matrix4<f32>,
        distance: f32,
    ) -> Self {
        let mut agree = agreeing(source, target, matches, &pose, distance);
        for _ in 0..MAX_REFITS {
            let pairs = agree
                .iter()
                .map(|&(s, t)| (source.points[s], target.points[t], 1.0));
            let Some(refit) = fit_rigid(pairs) else {
                break;
            };
            pose = refit.cast();
            let next = agreeing(source, target, matches, &pose, distance);
            let settled = next == agree;
            agree = next;
            if settled {
                break;
            }
        }
        Self { pose, agree }
    }
}

/// The matches that `pose` brings within `distance`.
fn agreeing(
    source: &PointCloud,
    target: &PointCloud,
    matches: &[(usize, usize)],
    pose: &Matrix4<f32>,
    distance: f32,
) -> Vec<(usize, usize)> {
    matches
        .iter()
        .copied()
        .filter(|&(s, t)| {
            (pose.transform_point(&source.points[s]) - target.points[t]).norm() < distance
        })
        .collect()
}

/// How well a pose aligns the whole clouds.
struct Score {
    /// Source points with a target point within the distance.
    pairs: usize,
    /// Sum of the squared distances of these pairs.
    error: f64,
}

impl Score {
    /// `None` as soon as there cannot be `to_beat` pairs any more, which is
    /// early for most wrong poses.
    fn of(
        source: &PointCloud,
        target_nn: &SimpleNN,
        pose: &Matrix4<f32>,
        distance: f32,
        to_beat: usize,
    ) -> Option<Self> {
        let mut score = Self {
            pairs: 0,
            error: 0.0,
        };
        let mut misses_left = source.points.len().checked_sub(to_beat)?;
        for p in &source.points {
            match target_nn.nearest_within(&pose.transform_point(p), distance) {
                Some((_, d2)) => {
                    score.pairs += 1;
                    score.error += f64::from(d2);
                }
                None => misses_left = misses_left.checked_sub(1)?,
            }
        }
        Some(score)
    }

    /// More pairs, or as many with a smaller error.
    fn better(&self, other: &Self) -> bool {
        self.pairs > other.pairs || (self.pairs == other.pairs && self.error < other.error)
    }
}

/// Fast global registration of features: Zhou, Park & Koltun, ECCV 2016.
///
/// Much quicker than [`registration_ransac`], but it needs a larger share of right
/// matches. Refine the result with ICP.
///
/// 1. Match every source feature with the nearest target feature, and keep the
///    matches that are unambiguous and hold in both directions.
/// 2. Draw triples of matches and keep those with edges of the same length in both
///    clouds (the tuple test).
/// 3. Minimise the scaled Geman-McClure cost `sum mu r^2 / (mu + r^2)` of the
///    matches left. Each iteration weights a match by `(mu / (mu + r^2))^2`, fits
///    the rigid motion in closed form and shrinks `mu`: from the largest
///    residual, where all matches count, to the square of
///    `maximum_correspondence_distance`.
/// 4. Fit the motion again to all matches that agree with it.
///
/// A result is not a success by itself: check its `fitness`, as for
/// [`registration_ransac`]. Equal input gives equal results.
///
/// # Errors
///
/// `InvalidInput` for a distance that is not positive or a feature count that
/// differs from the point count, `RuntimeError` when fewer than 3 matches are left
/// after a step or when they lie on a line.
pub fn registration_fgr_based_on_feature_matching(
    source: &PointCloud,
    target: &PointCloud,
    source_features: &[FPFHFeature],
    target_features: &[FPFHFeature],
    option: FastGlobalRegistrationOption,
) -> Result<GlobalRegistrationResult> {
    let distance = option.maximum_correspondence_distance as f32;
    if !(distance > 0.0 && distance.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "FGR: the maximum correspondence distance must be positive, got {}",
            option.maximum_correspondence_distance
        )));
    }
    if source_features.len() != source.points.len() || target_features.len() != target.points.len()
    {
        return Err(Error::InvalidInput(format!(
            "FGR: {} and {} features for {} and {} points",
            source_features.len(),
            target_features.len(),
            source.points.len(),
            target.points.len()
        )));
    }
    let too_few = |why: &str| Err(Error::RuntimeError(format!("FGR: {why}")));

    // Without the ratio test, a target whose histograms are all alike gives every
    // source point the same nearest target.
    let ratio = option.tuple_scale.clamp(0.0, 1.0) as f32;
    let target_nn = FpfhNn::build(target_features);
    let finite = |p: &Point3<f32>| p.coords.iter().all(|v| v.is_finite());
    let matches: Vec<(usize, usize)> = source_features
        .par_iter()
        .enumerate()
        .filter_map(|(s, feature)| {
            let (t, best, second) = target_nn.nearest_two(&feature.histogram)?;
            // `second` is `f32::MAX` when the target has a single finite histogram.
            let clear = best <= ratio * second && best != second;
            (clear && finite(&source.points[s]) && finite(&target.points[t])).then_some((s, t))
        })
        .collect();
    let matches = mutual_matches(matches, source_features, target_features);
    if matches.len() < 3 {
        return too_few(
            "insufficient feature correspondences: the matches are ambiguous, which usually \
             means the FPFH features are not discriminative",
        );
    }

    // Not the matches with the closest features: on dense clouds these all lie on
    // the planes, where features are alike. The closest 1000 of 8 scans of a room
    // with 12000 points gave poses up to 176 degrees off.
    let used = tuple_test(source, target, &matches, option.maximum_tuple_count.max(3));
    if used.len() < 3 {
        return too_few("no three matches keep the distances between their points");
    }
    let Some(pose) = graduated_fit(source, target, &used, distance, option.iteration_number) else {
        return too_few("the matches lie on a line");
    };
    let Hypothesis { pose, agree } =
        Hypothesis::refined(source, target, &matches, pose.cast(), distance);
    let (fitness, inlier_rmse) = evaluate_registration(source, target, &pose, distance);
    Ok(GlobalRegistrationResult {
        transformation: pose,
        fitness,
        inlier_rmse,
        correspondences: agree,
    })
}

/// The edges of a triple of right matches differ by less than this factor
/// between the clouds. The value of Zhou et al. and Open3D.
const TUPLE_EDGE_RATIO: f32 = 0.95;
/// Triples drawn for each match, as in Open3D.
const TUPLE_TRIALS: usize = 100;

/// At most `limit` matches, each from a random triple that forms nearly congruent
/// triangles in the two clouds. In the order of `matches`.
fn tuple_test(
    source: &PointCloud,
    target: &PointCloud,
    matches: &[(usize, usize)],
    limit: usize,
) -> Vec<(usize, usize)> {
    let congruent = |triple: &[usize]| {
        (0..3).all(|i| {
            let ((s, t), (other_s, other_t)) = (matches[triple[i]], matches[triple[(i + 1) % 3]]);
            let a = (source.points[s] - source.points[other_s]).norm();
            let b = (target.points[t] - target.points[other_t]).norm();
            a > TUPLE_EDGE_RATIO * b && b > TUPLE_EDGE_RATIO * a
        })
    };
    let mut passed = vec![false; matches.len()];
    let mut count = 0;
    for trial in 0..TUPLE_TRIALS * matches.len() {
        let triple = draw(0, trial, matches.len(), 3);
        if !congruent(&triple) {
            continue;
        }
        let new = triple.iter().filter(|&&m| !passed[m]).count();
        if count + new > limit {
            break;
        }
        count += new;
        for m in triple {
            passed[m] = true;
        }
    }
    let passed = matches.iter().zip(passed).filter(|(_, passed)| *passed);
    passed.map(|(&pair, _)| pair).collect()
}

/// Graduated non-convexity on the matches, step 3 of
/// [`registration_fgr_based_on_feature_matching`]. `None` if they lie on a line.
fn graduated_fit(
    source: &PointCloud,
    target: &PointCloud,
    matches: &[(usize, usize)],
    distance: f32,
    iterations: usize,
) -> Option<Matrix4<f64>> {
    /// `mu` is divided by this in each iteration.
    const SHRINK: f64 = 1.4;
    let pairs = || {
        matches
            .iter()
            .map(|&(s, t)| (source.points[s], target.points[t]))
    };
    let residuals = |pose: &Matrix4<f64>| -> Vec<f64> {
        pairs()
            .map(|(s, t)| (pose.transform_point(&s.cast()) - t.cast::<f64>()).norm_squared())
            .collect()
    };
    let mut pose = fit_rigid(pairs().map(|(s, t)| (s, t, 1.0)))?;
    let mut squared = residuals(&pose);
    // Below the noise of the points nothing is gained by shrinking on.
    let least = f64::from(distance).powi(2);
    let mut mu = squared.iter().copied().fold(least, f64::max);
    for _ in 0..iterations {
        let weights = squared.iter().map(|r| (mu / (mu + r)).powi(2));
        let Some(next) = fit_rigid(pairs().zip(weights).map(|((s, t), w)| (s, t, w))) else {
            break;
        };
        let settled = mu == least && next == pose;
        pose = next;
        if settled {
            break;
        }
        squared = residuals(&pose);
        mu = (mu / SHRINK).max(least);
    }
    Some(pose)
}

/// Options for fast global registration.
///
/// Every field here is read. `maximum_iterations` used to sit alongside
/// `iteration_number` and was read by neither, so tightening it had no effect
/// whatsoever; it is gone rather than left looking like supported configuration.
#[derive(Debug, Clone)]
pub struct FastGlobalRegistrationOption {
    /// Points closer than this match, in the units of the clouds. The robust
    /// kernel is not sharpened below it.
    pub maximum_correspondence_distance: f64,
    /// The most iterations of the graduated optimisation. Fewer than about 30 may
    /// end it before wrong matches lost their weight.
    pub iteration_number: usize,
    /// Upper bound on how many correspondences the solver considers, taken at
    /// random from those that pass the tuple test. Fewer than 3 count as 3.
    pub maximum_tuple_count: usize,
    /// Lowe ratio threshold on the feature match: a match is kept only when the
    /// best distance is clearly better than the runner-up. Without it, a target
    /// set whose features are all alike collapses every source point onto the
    /// same target and the solver returns a transform built from that.
    pub tuple_scale: f64,
}

impl Default for FastGlobalRegistrationOption {
    fn default() -> Self {
        Self {
            maximum_correspondence_distance: 0.075,
            iteration_number: 64,
            maximum_tuple_count: 1000,
            tuple_scale: 0.95,
        }
    }
}

#[cfg(test)]
mod fgr_rejects_degenerate_matching {
    use super::*;

    fn feature(v: f32) -> FPFHFeature {
        FPFHFeature { histogram: [v; 33] }
    }

    fn cloud(n: usize) -> PointCloud {
        PointCloud {
            points: (0..n)
                .map(|i| nalgebra::Point3::new(i as f32, (i * i % 5) as f32, (i % 3) as f32))
                .collect(),
            colors: None,
            normals: None,
        }
    }

    /// Identical target features must produce an error, not a transform.
    ///
    /// With no ratio test, every source point's nearest target is the same one
    /// and the entire correspondence set collapses to `(i, 0)` - a physically
    /// impossible mapping that the graduated solver then turned into a result.
    /// The function returned `Ok` with `fitness = 0.6` from that set.
    #[test]
    fn identical_target_features_are_rejected() {
        let n = 8;
        let source = cloud(n);
        let target = cloud(n);
        // Every target feature identical: nothing is discriminative.
        let source_features: Vec<FPFHFeature> = (0..n).map(|i| feature(i as f32)).collect();
        let target_features: Vec<FPFHFeature> = (0..n).map(|_| feature(0.5)).collect();

        let r = registration_fgr_based_on_feature_matching(
            &source,
            &target,
            &source_features,
            &target_features,
            FastGlobalRegistrationOption::default(),
        );
        assert!(
            r.is_err(),
            "indistinguishable target features must be an error, not a transform: got {:?}",
            r.map(|v| (v.fitness, v.inlier_rmse))
        );
    }

    /// Distinct features must still register, so the guard is not a blanket reject.
    #[test]
    fn discriminative_features_still_register() {
        let n = 8;
        let source = cloud(n);
        let target = cloud(n);
        // Each feature distinct, so the best match is unambiguous.
        let source_features: Vec<FPFHFeature> = (0..n).map(|i| feature(i as f32)).collect();
        let target_features: Vec<FPFHFeature> = (0..n).map(|i| feature(i as f32)).collect();

        let r = registration_fgr_based_on_feature_matching(
            &source,
            &target,
            &source_features,
            &target_features,
            FastGlobalRegistrationOption::default(),
        );
        let r = r.expect("distinct features should register");
        assert_eq!((r.fitness, r.correspondences.len()), (1.0, n));
        assert!((r.transformation - Matrix4::identity()).norm() < 1e-5);
    }
}

#[cfg(test)]
mod fpfh_nn_matches_the_scan {
    use super::*;

    fn hist(seed: u32) -> FPFHFeature {
        let mut h = [0.0f32; 33];
        let mut s = seed;
        for bin in &mut h {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            *bin = (s >> 8) as f32 / (1u32 << 24) as f32;
        }
        FPFHFeature { histogram: h }
    }

    fn scan_one(query: &[f32; 33], targets: &[FPFHFeature]) -> (usize, f32) {
        let mut min_dist = f32::MAX;
        let mut min_idx = 0usize;
        for (j, target) in targets.iter().enumerate() {
            let dist = histogram_dist2(query, &target.histogram).sqrt();
            if dist < min_dist {
                min_dist = dist;
                min_idx = j;
            }
        }
        (min_idx, min_dist)
    }

    fn scan_two(query: &[f32; 33], targets: &[FPFHFeature]) -> Option<(usize, f32, f32)> {
        let mut best = f32::MAX;
        let mut second = f32::MAX;
        let mut best_idx = None;
        for (j, target) in targets.iter().enumerate() {
            let dist = histogram_dist2(query, &target.histogram).sqrt();
            if dist < best {
                second = best;
                best = dist;
                best_idx = Some(j);
            } else if dist < second {
                second = dist;
            }
        }
        best_idx.map(|idx| (idx, best, second))
    }

    #[test]
    fn nearest_histogram_keeps_the_lower_index_and_the_runner_up() {
        let mut targets: Vec<FPFHFeature> = (0..40).map(hist).collect();
        // Planted ties, including one that sorts onto the other side of a median.
        targets.push(targets[3].clone());
        targets.push(targets[7].clone());
        targets[15] = targets[2].clone();
        let tree = FpfhNn::build(&targets);
        for (i, query) in targets.iter().enumerate() {
            let (idx, dist) = tree.nearest(&query.histogram);
            let (want_idx, want_dist) = scan_one(&query.histogram, &targets);
            assert_eq!(idx, want_idx, "query {i}");
            assert_eq!(dist, want_dist, "query {i}");
            let got = tree.nearest_two(&query.histogram);
            let want = scan_two(&query.histogram, &targets);
            match (got, want) {
                (Some((gi, gb, gs)), Some((wi, wb, ws))) => {
                    assert_eq!(gi, wi, "query {i} index");
                    assert_eq!(gb, wb, "query {i} best");
                    assert_eq!(gs, ws, "query {i} second");
                }
                (None, None) => {}
                (a, b) => panic!("query {i}: tree {a:?} scan {b:?}"),
            }
        }
        // Queries that are none of the targets, one of them far from all.
        for query in (100..160).map(hist).chain([FPFHFeature {
            histogram: [100.0; 33],
        }]) {
            let query = query.histogram;
            assert_eq!(tree.nearest(&query), scan_one(&query, &targets));
            assert_eq!(tree.nearest_two(&query), scan_two(&query, &targets));
        }
        // A histogram that matches two targets exactly must name the lower index.
        let tied = targets[3].clone();
        let (idx, _) = tree.nearest(&tied.histogram);
        assert_eq!(idx, 3);
    }
}
