//! Query-to-pose estimation on top of a [`Database`].

use crate::database::{Database, DatabaseImage};
use crate::evaluate::{rotation_error_degrees, translation_error};
use crate::refine::{Match, Refined, Residual, refine};
use cv_calib3d::{UsacOptions, solve_pnp_usac};
use cv_core::{CameraIntrinsics, Descriptor, Descriptors, Distortion, KeyPoint, Matches, Pose};
use cv_features::matcher::{DescriptorKind, Matcher};
use cv_features::retrieval::{BowVector, descriptors_to_bytes};
use nalgebra::{Point2, Point3};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::ops::Range;

/// Tunable knobs for the localization pipeline.
#[derive(Debug, Clone, Copy)]
pub struct LocalizerConfig {
    /// Number of database images to consider, best retrieval score first.
    pub candidates: usize,
    /// How many of the best candidates are solved together. Their matches go
    /// into one PnP problem, so a query that shares a few landmarks with each of
    /// several images can still be localized. If the pool gives no pose, every
    /// candidate is tried alone. `1` skips the pool.
    pub pooled_views: usize,
    /// Lowe ratio-test threshold applied to descriptor matches.
    pub ratio: f32,
    /// Minimum number of 2D–3D correspondences (and RANSAC inliers) required
    /// to accept a pose. Only matches found by descriptor in the whole image count, not
    /// those found near where the pose projects them.
    pub min_matches: usize,
    /// In how many cells of an 8 x 6 grid over the image these inliers must be. The pose
    /// from a single poster or box in a corner of the image can be a metre off and still fit
    /// all of its points. On TUM fr3/office the three poses that were wrong by 0.4 to 0.7 m
    /// had 4 cells, and no right one had fewer than 5.
    pub min_cells: usize,
    /// Maximum RANSAC iterations for the PnP solver.
    pub ransac_iterations: usize,
    /// RANSAC inlier reprojection threshold in pixels.
    pub reprojection_threshold: f64,
    /// Search radius, in pixels, for matching again with the first pose: the
    /// landmarks of the pooled candidates are projected, and each looks for its
    /// keypoint near that place only. This finds the landmarks whose descriptor
    /// is ambiguous within the whole image. `0` skips the step.
    pub rematch_radius: f64,
}

impl Default for LocalizerConfig {
    fn default() -> Self {
        Self {
            candidates: 10,
            pooled_views: 10,
            ratio: 0.75,
            min_matches: 12,
            min_cells: 5,
            ransac_iterations: 5000,
            reprojection_threshold: 4.0,
            rematch_radius: 12.0,
        }
    }
}

/// The output of a successful [`Localizer::localize`] call.
#[derive(Debug, Clone)]
pub struct LocalizationResult {
    /// Recovered world-to-camera pose (`x_cam = R * X_world + t`).
    pub pose: Pose,
    /// Number of query keypoints whose landmark reprojects within the RANSAC
    /// threshold. A keypoint counts once, however many images it matched.
    pub inliers: usize,
    /// Number of 2D–3D correspondences behind the pose, from pooling and
    /// matching again.
    pub matches: usize,
    /// Candidate image ids considered, best retrieval score first.
    pub candidates: Vec<usize>,
    /// RMS reprojection error of the inliers, in pixels.
    pub reprojection_rmse: f64,
    /// The inliers, as (query keypoint, landmark) in ascending order.
    pub inlier_pairs: Vec<(usize, usize)>,
    /// Standard deviation of the camera centre in its least certain direction, in the unit
    /// of the map, as the scatter of the inliers implies. Errors that all landmarks share,
    /// such as those of the poses the map was made with, come on top.
    pub position_std: f64,
    /// The same for the orientation about its least certain axis, in degrees.
    pub rotation_std_deg: f64,
}

impl LocalizationResult {
    /// Whether the result carries at least one supporting inlier.
    ///
    /// [`Localizer::localize`] only ever returns a result with
    /// `inliers >= config.min_matches`, so a returned result is always
    /// successful by this definition; the predicate exists so callers can treat
    /// results uniformly whether they came from the localizer or from stored
    /// data.
    pub fn success(&self) -> bool {
        self.inliers > 0
    }
}

/// Estimates query poses against a landmark [`Database`].
pub struct Localizer<'a> {
    /// The database to localize against. Must have been built for BoW retrieval.
    pub database: &'a Database,
    /// Pipeline configuration.
    pub config: LocalizerConfig,
}

impl<'a> Localizer<'a> {
    /// Create a localizer with an explicit configuration.
    pub fn new(database: &'a Database, config: LocalizerConfig) -> Self {
        Self { database, config }
    }

    /// Localize a query image and return its camera pose.
    ///
    /// The pipeline is:
    ///
    /// 1. retrieve candidate database images;
    /// 2. match the query descriptors to each candidate (ratio test and mutual
    ///    check; Hamming distance for binary descriptors, L2 for 128-byte SIFT)
    ///    and lift the matches to 2D–3D correspondences via the candidate's
    ///    landmark indices;
    /// 3. PnP + RANSAC on the correspondences of the best
    ///    [`pooled_views`](LocalizerConfig::pooled_views) candidates together,
    ///    or failing that on one candidate after the other;
    /// 4. project the landmarks of those candidates with that pose, match each
    ///    again [nearby](LocalizerConfig::rematch_radius), and refine the pose on
    ///    all inliers. Landmarks whose depth is uncertain, because the images that see
    ///    them are close to each other, have less weight;
    /// 5. believe the pose only if enough of the matches from step 2 agree, in
    ///    [several parts](LocalizerConfig::min_cells) of the image, and no other pose
    ///    explains nearly as many of them.
    ///
    /// Returns `None` (never panics) when the query or database is empty, the
    /// intrinsics are not finite, the candidates yield too few correspondences
    /// (`< max(config.min_matches, 6)`) both together and alone, or the solver
    /// fails / produces too few inliers.
    pub fn localize(
        &self,
        query_keypoints: &[KeyPoint],
        query_descriptors: &Descriptors,
        intrinsics: &CameraIntrinsics,
    ) -> Option<LocalizationResult> {
        if query_descriptors.is_empty() || self.database.is_empty() {
            return None;
        }

        // Non-finite intrinsics are rejected here, where caller data enters.
        // They are not caught downstream: a NaN focal length survives
        // `try_inverse_matrix` and makes the DLT design matrix non-finite, and
        // nalgebra's `svd(true, true)` does not terminate on non-finite input
        // (every convergence comparison against NaN is false; the same hazard
        // is documented in `cv_calib3d::pnp` for non-finite correspondences,
        // which *are* guarded there). Measured: `localize` with `fx = NaN` and
        // 20 exact correspondences did not return in 45 s, while the identical
        // call with finite intrinsics returned a pose. The contract above says
        // `None`, never a panic; a call that never returns is worse than both.
        if !(intrinsics.fx.is_finite()
            && intrinsics.fy.is_finite()
            && intrinsics.cx.is_finite()
            && intrinsics.cy.is_finite())
        {
            return None;
        }

        let candidates = self.retrieve_candidates(query_descriptors, self.config.candidates);
        if candidates.is_empty() {
            return None;
        }

        let query = Query {
            keypoints: query_keypoints,
            descriptors: query_descriptors,
            intrinsics,
        };
        let matched = self.match_views(&candidates, &query);
        let all = distinct(&matched);
        let best = self
            .groups(candidates.len())
            .into_iter()
            .find_map(|group| {
                let estimate = self.solve(
                    distinct(&matched[group.clone()]),
                    &candidates[group],
                    &query,
                )?;
                self.is_certain(&estimate.refined.pose, &all, &query)
                    .then_some(estimate)
            })?;
        let Estimate {
            refined,
            correspondences,
            support,
        } = best;
        Some(LocalizationResult {
            pose: refined.pose,
            inliers: support.inliers,
            matches: correspondences.len(),
            candidates,
            reprojection_rmse: support.rmse,
            inlier_pairs: chosen(&correspondences, &support.mask)
                .map(|c| (c.keypoint, c.landmark))
                .collect(),
            position_std: refined.position_std,
            rotation_std_deg: refined.rotation_std_deg,
        })
    }

    /// The correspondences of the query with each of `views`.
    ///
    /// Hamming for binary descriptors, L2 for SIFT. A match has to be the best one in both
    /// directions: without that, several query keypoints may claim the same landmark.
    fn match_views(&self, views: &[usize], query: &Query<'_>) -> Vec<Vec<Correspondence>> {
        let matcher = Matcher::new(DescriptorKind::of(query.descriptors).match_type())
            .with_ratio_test(self.config.ratio)
            .with_cross_check();
        views
            .par_iter()
            .map(|&id| match self.database.image(id) {
                Some(image) if !image.descriptors.is_empty() => {
                    let matches = matcher.match_descriptors(query.descriptors, &image.descriptors);
                    self.correspondences(&matches, image, query.keypoints)
                }
                _ => Vec::new(),
            })
            .collect()
    }

    /// Which of `count` candidates to solve together: the best ones, then each alone.
    fn groups(&self, count: usize) -> Vec<Range<usize>> {
        let pool = self.config.pooled_views.clamp(1, count);
        let alone = (0..count).map(|i| i..i + 1);
        let mut groups: Vec<_> = std::iter::once(0..pool).chain(alone).collect();
        groups.dedup();
        groups
    }

    /// Pose from the correspondences of `views`, or `None` without enough
    /// support.
    fn solve(
        &self,
        correspondences: Vec<Correspondence>,
        views: &[usize],
        query: &Query<'_>,
    ) -> Option<Estimate> {
        if correspondences.len() < self.config.min_matches.max(6) {
            return None;
        }
        let pose = self.sample(&correspondences, self.config.ransac_iterations, query)?;
        if self.support(&pose, &correspondences, query).inliers < self.config.min_matches {
            return None;
        }
        let known = self.settle(&pose, correspondences, query)?;
        if self.config.rematch_radius <= 0.0 {
            return Some(known);
        }
        let mut more = self.rematch(&known.refined.pose, views, query);
        more.extend_from_slice(&known.correspondences);
        more.sort_unstable();
        more.dedup();
        match self.settle(&known.refined.pose, more, query) {
            Some(better) if better.support.inliers >= known.support.inliers => Some(better),
            _ => Some(known),
        }
    }

    /// The pose that most of the correspondences agree on.
    fn sample(
        &self,
        correspondences: &[Correspondence],
        max_iterations: usize,
        query: &Query<'_>,
    ) -> Option<Pose> {
        let landmarks = self.database.landmarks();
        let (object, image): (Vec<_>, Vec<_>) = correspondences
            .iter()
            .map(|c| {
                (
                    landmarks[c.landmark].position,
                    query.keypoints[c.keypoint].pt(),
                )
            })
            .unzip();
        let options = UsacOptions {
            max_iterations,
            confidence: 0.9999,
            ..UsacOptions::new(self.config.reprojection_threshold)
        };
        let fit = solve_pnp_usac(
            &object,
            &image,
            query.intrinsics,
            &Distortion::none(),
            &options,
        );
        // A pose that is not finite must never be returned as a successful localization.
        fit.ok().map(|fit| fit.model).filter(pose_is_finite)
    }

    /// Refine `pose` on the correspondences that agree with it. Which of them do depends on
    /// the pose, so both are settled in turn.
    fn settle(
        &self,
        pose: &Pose,
        correspondences: Vec<Correspondence>,
        query: &Query<'_>,
    ) -> Option<Estimate> {
        const TURNS: usize = 2;
        let limit = self.config.reprojection_threshold;
        let mut refined = Refined::unknown(*pose);
        for _ in 0..TURNS {
            let mask = self.support(&refined.pose, &correspondences, query).mask;
            let inliers: Vec<Match> = chosen(&correspondences, &mask)
                .map(|c| self.lift(c, query))
                .collect();
            refined = refine(&refined.pose, &inliers, query.intrinsics, limit)?;
        }
        let support = self.support(&refined.pose, &correspondences, query);
        (pose_is_finite(&refined.pose) && support.inliers > 0).then_some(Estimate {
            refined,
            correspondences,
            support,
        })
    }

    /// Whether the matches in the whole image speak for `pose` and for no other.
    fn is_certain(&self, pose: &Pose, all: &[Correspondence], query: &Query<'_>) -> bool {
        /// A pose that is turned by less, in degrees, and moved by so little that the place
        /// shifts by less than this in the image, is the same one.
        const SAME_POSE_DEG: f64 = 5.0;
        /// Another pose casts doubt with this share of the inliers.
        const RIVAL: f64 = 2.0 / 3.0;

        let support = self.support(pose, all, query);
        if support.inliers < self.config.min_matches
            || cells(chosen(all, &support.mask), query) < self.config.min_cells
        {
            return false;
        }
        let limit = 2.0 * self.config.reprojection_threshold;
        let rest: Vec<Correspondence> = all
            .iter()
            .filter(|c| {
                Residual::new(pose, &self.lift(c, query), query.intrinsics)
                    .is_none_or(|residual| residual.error.norm() > limit)
            })
            .copied()
            .collect();
        let needed = (support.inliers as f64 * RIVAL).ceil() as usize;
        if rest.len() < needed.max(6) {
            return true;
        }
        let share = needed as f64 / rest.len() as f64;
        // Enough samples of four to find a pose with as many inliers as that.
        let samples = (0.001_f64.ln() / (-share.powi(4)).ln_1p()).ceil() as usize;
        let samples = samples.clamp(50, self.config.ransac_iterations.max(50));
        let near =
            SAME_POSE_DEG.to_radians().tan() * self.median_depth(pose, chosen(all, &support.mask));
        self.sample(&rest, samples, query).is_none_or(|other| {
            let same = rotation_error_degrees(&other, pose) < SAME_POSE_DEG
                && translation_error(&other.inverse(), &pose.inverse()) < near;
            same || self.support(&other, all, query).inliers < needed
        })
    }

    /// How far the landmarks of some correspondences typically are from the camera.
    fn median_depth<'c>(
        &self,
        pose: &Pose,
        found: impl Iterator<Item = &'c Correspondence>,
    ) -> f64 {
        let landmarks = self.database.landmarks();
        let mut depths: Vec<f64> = found
            .map(|c| (pose.rotation * landmarks[c.landmark].position.coords + pose.translation).z)
            .collect();
        depths.sort_unstable_by(f64::total_cmp);
        depths.get(depths.len() / 2).copied().unwrap_or(0.0)
    }

    /// Which correspondences agree with `pose`. A keypoint keeps only the
    /// landmark that fits it best.
    fn support(&self, pose: &Pose, all: &[Correspondence], query: &Query<'_>) -> Support {
        let mut best: Vec<Option<(f64, usize)>> = vec![None; query.keypoints.len()];
        for (i, c) in all.iter().enumerate() {
            let Some(residual) = Residual::new(pose, &self.lift(c, query), query.intrinsics) else {
                continue;
            };
            let squared = residual.error.norm_squared();
            let slot = &mut best[c.keypoint];
            if squared <= self.config.reprojection_threshold.powi(2)
                && slot.is_none_or(|(other, _)| squared < other)
            {
                *slot = Some((squared, i));
            }
        }
        let mut mask = vec![false; all.len()];
        let (mut inliers, mut sum) = (0usize, 0.0);
        for (squared, i) in best.into_iter().flatten() {
            mask[i] = true;
            inliers += 1;
            sum += squared;
        }
        Support {
            mask,
            inliers,
            rmse: if inliers == 0 {
                f64::INFINITY
            } else {
                (sum / inliers as f64).sqrt()
            },
        }
    }

    /// Match the landmarks of `views` again, each only against the query
    /// keypoints near its projection.
    ///
    /// The place replaces most of what the ratio test has to rule out over the
    /// whole image, so a looser ratio and a bound on the distance suffice.
    fn rematch(&self, pose: &Pose, views: &[usize], query: &Query<'_>) -> Vec<Correspondence> {
        const RATIO: f32 = 0.9;
        let radius = self.config.rematch_radius;
        let kind = DescriptorKind::of(query.descriptors);
        let largest = largest_distance(kind, query.descriptors);

        // Every observation of a landmark in the views, grouped by landmark.
        let mut observations: Vec<(usize, &Descriptor)> = views
            .iter()
            .filter_map(|&id| self.database.image(id))
            .flat_map(|image| {
                let landmarks = image.landmarks.iter().zip(image.descriptors.iter());
                landmarks.filter_map(|(landmark, descriptor)| Some(((*landmark)?, descriptor)))
            })
            .collect();
        observations.sort_by_key(|&(landmark, _)| landmark);

        // Keypoints by square cell of one radius. Only looked up, never iterated.
        // The clamp leaves room for the neighbours of a cell.
        let cell = |v: f64| (v / radius).floor().clamp(-1e15, 1e15) as i64;
        let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        let count = query.keypoints.len().min(query.descriptors.len());
        for (i, keypoint) in query.keypoints[..count].iter().enumerate() {
            if keypoint.x.is_finite() && keypoint.y.is_finite() {
                let key = (cell(keypoint.x), cell(keypoint.y));
                grid.entry(key).or_default().push(i);
            }
        }

        // Per keypoint the landmark with the closest descriptor.
        let mut claims: Vec<Option<(f32, usize)>> = vec![None; count];
        for group in observations.chunk_by(|a, b| a.0 == b.0) {
            let landmark = group[0].0;
            let Some(place) = self
                .database
                .landmark(landmark)
                .and_then(|l| project(pose, &l.position, query.intrinsics))
            else {
                continue;
            };
            let (mut best, mut second) = ((f32::INFINITY, 0), f32::INFINITY);
            let (column, row) = (cell(place.x), cell(place.y));
            for key in (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (column + dx, row + dy))) {
                for &i in grid.get(&key).map_or(&[][..], Vec::as_slice) {
                    if (query.keypoints[i].pt() - place).norm_squared() > radius * radius {
                        continue;
                    }
                    let descriptor = &query.descriptors.descriptors[i];
                    let distance = group
                        .iter()
                        .map(|(_, observed)| descriptor_distance(kind, descriptor, observed))
                        .fold(f32::INFINITY, f32::min);
                    if distance < best.0 {
                        second = best.0;
                        best = (distance, i);
                    } else {
                        second = second.min(distance);
                    }
                }
            }
            let (distance, keypoint) = best;
            // Strict, so that two equal descriptors are ambiguous even at distance 0.
            if distance <= largest
                && distance < RATIO * second
                && claims[keypoint].is_none_or(|(other, _)| distance < other)
            {
                claims[keypoint] = Some((distance, landmark));
            }
        }
        claims
            .into_iter()
            .enumerate()
            .filter_map(|(keypoint, claim)| {
                let (_, landmark) = claim?;
                Some(Correspondence { keypoint, landmark })
            })
            .collect()
    }

    /// Retrieve up to `k` candidate image ids, best first.
    ///
    /// By cosine similarity: the plain inner product (`BowDatabase::query`)
    /// prefers images with repeated features. With SIFT it finds half as many
    /// places, and less than half as many queries get a pose.
    fn retrieve_candidates(&self, query: &Descriptors, k: usize) -> Vec<usize> {
        if k == 0 || self.database.is_empty() {
            return Vec::new();
        }

        if let (Some(bow), Some(vocabulary)) =
            (self.database.bow_index(), self.database.vocabulary())
        {
            let bytes = descriptors_to_bytes(query);
            let bow_query = BowVector::from_descriptors(vocabulary, &bytes);
            let hits = bow.search(&bow_query, k);
            if !hits.is_empty() {
                return hits.into_iter().map(|(id, _)| id).collect();
            }
        }

        self.database.rank_by_descriptor_matches(query, k)
    }

    /// Lift descriptor matches to (keypoint, landmark) correspondences.
    fn correspondences(
        &self,
        matches: &Matches,
        image: &DatabaseImage,
        query_keypoints: &[KeyPoint],
    ) -> Vec<Correspondence> {
        matches
            .matches
            .iter()
            .filter_map(|m| {
                let keypoint = usize::try_from(m.query_idx).ok()?;
                let train = usize::try_from(m.train_idx).ok()?;
                let landmark = (*image.landmarks.get(train)?)?;
                let seen = query_keypoints.get(keypoint)?;
                let place = self.database.landmark(landmark)?.position;
                let finite = seen.x.is_finite() && seen.y.is_finite();
                (finite && place.iter().all(|v| v.is_finite()))
                    .then_some(Correspondence { keypoint, landmark })
            })
            .collect()
    }

    fn lift(&self, c: &Correspondence, query: &Query<'_>) -> Match {
        Match {
            object: self.database.landmarks()[c.landmark].position,
            image: query.keypoints[c.keypoint].pt(),
            spread: self.database.landmark_spread(c.landmark),
        }
    }
}

/// What a caller of [`Localizer::localize`] passed in.
struct Query<'q> {
    keypoints: &'q [KeyPoint],
    descriptors: &'q Descriptors,
    intrinsics: &'q CameraIntrinsics,
}

/// A query keypoint and the landmark it is taken to show. Both indices are valid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Correspondence {
    keypoint: usize,
    landmark: usize,
}

/// A pose, the correspondences it was refined on, and those that agree with it.
struct Estimate {
    refined: Refined,
    correspondences: Vec<Correspondence>,
    support: Support,
}

/// The correspondences that agree with a pose.
struct Support {
    mask: Vec<bool>,
    inliers: usize,
    /// RMS reprojection error of the inliers, in pixels.
    rmse: f64,
}

/// All correspondences of several views. Views that share a landmark give the same one.
fn distinct(matched: &[Vec<Correspondence>]) -> Vec<Correspondence> {
    let mut all = matched.concat();
    all.sort_unstable();
    all.dedup();
    all
}

/// The correspondences that a mask marks.
fn chosen<'c>(
    all: &'c [Correspondence],
    mask: &'c [bool],
) -> impl Iterator<Item = &'c Correspondence> {
    all.iter().zip(mask).filter(|&(_, &ok)| ok).map(|(c, _)| c)
}

/// The number of cells of an 8 x 6 grid over the image that have a keypoint of these
/// correspondences. Without an image size in the intrinsics the grid spans the keypoints.
fn cells<'c>(found: impl Iterator<Item = &'c Correspondence>, query: &Query<'_>) -> usize {
    let extent = |size: u32, of: fn(&KeyPoint) -> f64| match size {
        0 => {
            let places = query.keypoints.iter().map(of);
            places.filter(|v| v.is_finite()).fold(1.0, f64::max)
        }
        size => f64::from(size),
    };
    let width = extent(query.intrinsics.width, |k| k.x);
    let height = extent(query.intrinsics.height, |k| k.y);
    let place = |c: &Correspondence| {
        let k = &query.keypoints[c.keypoint];
        let column = (8.0 * k.x / width).clamp(0.0, 7.0) as u8;
        (column, (6.0 * k.y / height).clamp(0.0, 5.0) as u8)
    };
    found.map(place).collect::<HashSet<_>>().len()
}

/// Where a world point appears, or `None` behind the camera or off a finite
/// place.
fn project(pose: &Pose, point: &Point3<f64>, intrinsics: &CameraIntrinsics) -> Option<Point2<f64>> {
    let camera_point = pose.rotation * point.coords + pose.translation;
    if camera_point[2] <= 1e-6 {
        return None;
    }
    let projected = intrinsics.project(&Point3::from(camera_point));
    (projected.x.is_finite() && projected.y.is_finite()).then_some(projected)
}

/// Hamming distance, or L2 distance for float descriptors.
fn descriptor_distance(kind: DescriptorKind, a: &Descriptor, b: &Descriptor) -> f32 {
    if a.data.len() != b.data.len() {
        return f32::INFINITY;
    }
    match kind {
        DescriptorKind::Binary => a.hamming_distance(b) as f32,
        DescriptorKind::Float => {
            let square = |(&x, &y): (&u8, &u8)| (i32::from(x) - i32::from(y)).pow(2);
            (a.data.iter().zip(&b.data).map(square).sum::<i32>() as f32).sqrt()
        }
    }
}

/// The largest distance at which two descriptors near the same place may still
/// show the same point: a quarter of the bits, as in
/// [`Database::rank_by_descriptor_matches`], or 300 for SIFT, whose descriptors
/// have length 512.
fn largest_distance(kind: DescriptorKind, query: &Descriptors) -> f32 {
    match kind {
        DescriptorKind::Binary => {
            let bytes = query.descriptors.first().map_or(0, |d| d.data.len());
            (bytes * 2) as f32
        }
        DescriptorKind::Float => 300.0,
    }
}

/// A pose whose rotation or translation is not finite.
///
/// Such a pose is not a pose: it cannot project a point, so it can neither be
/// refined nor returned. `Localizer::localize` documents that it returns `None`
/// rather than a confident wrong answer, and an all-NaN rotation is the least
/// confident answer possible while still looking like a `Some`.
fn pose_is_finite(pose: &Pose) -> bool {
    pose.translation.iter().all(|v| v.is_finite())
        && pose
            .rotation_matrix()
            .iter()
            .all(|component| component.is_finite())
}
