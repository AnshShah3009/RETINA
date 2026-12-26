//! Query-to-pose estimation on top of a [`Database`].

use crate::database::{Database, DatabaseImage};
use cv_calib3d::pnp::{solve_pnp_ransac, solve_pnp_refine};
use cv_core::{CameraIntrinsics, Descriptor, Descriptors, KeyPoint, Matches, Pose};
use cv_features::matcher::{DescriptorKind, Matcher};
use cv_features::retrieval::{BowVector, descriptors_to_bytes};
use nalgebra::{Point2, Point3};
use std::collections::HashMap;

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
    /// to accept a pose.
    pub min_matches: usize,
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
            ransac_iterations: 1000,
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
    ///    all inliers.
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

        // Hamming for binary descriptors, L2 for SIFT. A match has to be the best
        // one in both directions: without that, several query keypoints may claim
        // the same landmark.
        let matcher = Matcher::new(DescriptorKind::of(query_descriptors).match_type())
            .with_ratio_test(self.config.ratio)
            .with_cross_check();
        let match_view = |&image_id: &usize| -> Vec<Correspondence> {
            match self.database.image(image_id) {
                Some(image) if !image.descriptors.is_empty() => {
                    let matches = matcher.match_descriptors(query_descriptors, &image.descriptors);
                    self.correspondences(&matches, image, query_keypoints)
                }
                _ => Vec::new(),
            }
        };
        let query = Query {
            keypoints: query_keypoints,
            descriptors: query_descriptors,
            intrinsics,
        };

        let pool_size = self.config.pooled_views.clamp(1, candidates.len());
        let matched: Vec<Vec<Correspondence>> =
            candidates[..pool_size].iter().map(match_view).collect();
        if pool_size > 1 {
            // Images that share a landmark give the same correspondence.
            let mut pool = matched.concat();
            pool.sort_unstable();
            pool.dedup();
            if let Some(result) = self.solve(pool, &candidates[..pool_size], &candidates, &query) {
                return Some(result);
            }
        }
        for (i, image_id) in candidates.iter().enumerate() {
            let correspondences = match matched.get(i) {
                Some(known) => known.clone(),
                None => match_view(image_id),
            };
            let views = std::slice::from_ref(image_id);
            if let Some(result) = self.solve(correspondences, views, &candidates, &query) {
                return Some(result);
            }
        }
        None
    }

    /// Pose from the correspondences of `views`, or `None` without enough
    /// support.
    fn solve(
        &self,
        mut correspondences: Vec<Correspondence>,
        views: &[usize],
        candidates: &[usize],
        query: &Query<'_>,
    ) -> Option<LocalizationResult> {
        if correspondences.len() < self.config.min_matches.max(6) {
            return None;
        }
        let (object_points, image_points) = self.points(&correspondences, query);
        let (pose, inlier_mask) = solve_pnp_ransac(
            &object_points,
            &image_points,
            query.intrinsics,
            None,
            self.config.reprojection_threshold,
            self.config.ransac_iterations,
        )
        .ok()?;
        let mut pose = refine_pose(
            pose,
            &object_points,
            &image_points,
            &inlier_mask,
            query.intrinsics,
        );
        // The refinement is guarded, but the *solver's* own pose is caller
        // data too, and a non-finite one must never be returned as a
        // successful localization. Reaching this means the solve produced
        // something that is not a pose; the contract is a failure, not a
        // confident-looking `Some` whose rotation is all NaN.
        if !pose_is_finite(&pose) {
            return None;
        }
        let mut support = self.support(&pose, &correspondences, query);
        if support.inliers < self.config.min_matches {
            return None;
        }

        if self.config.rematch_radius > 0.0 {
            let mut more = self.rematch(&pose, views, query);
            more.extend_from_slice(&correspondences);
            more.sort_unstable();
            more.dedup();
            let (object_points, image_points) = self.points(&more, query);
            // The set of inliers depends on the pose: settle both.
            let mut refined = pose;
            for _ in 0..2 {
                let mask = self.support(&refined, &more, query).mask;
                refined = refine_pose(
                    refined,
                    &object_points,
                    &image_points,
                    &mask,
                    query.intrinsics,
                );
            }
            let refined_support = self.support(&refined, &more, query);
            if refined_support.inliers >= support.inliers {
                pose = refined;
                support = refined_support;
                correspondences = more;
            }
        }

        Some(LocalizationResult {
            pose,
            inliers: support.inliers,
            matches: correspondences.len(),
            candidates: candidates.to_vec(),
            reprojection_rmse: support.rmse,
        })
    }

    /// Which correspondences agree with `pose`. A keypoint keeps only the
    /// landmark that fits it best.
    fn support(&self, pose: &Pose, all: &[Correspondence], query: &Query<'_>) -> Support {
        let mut best: Vec<Option<(f64, usize)>> = vec![None; query.keypoints.len()];
        let (object_points, image_points) = self.points(all, query);
        for (i, (object, image)) in object_points.iter().zip(&image_points).enumerate() {
            let Some(projected) = project(pose, object, query.intrinsics) else {
                continue;
            };
            let squared = (projected - image).norm_squared();
            let slot = &mut best[all[i].keypoint];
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
                query_keypoints.get(keypoint)?;
                self.database.landmark(landmark)?;
                Some(Correspondence { keypoint, landmark })
            })
            .collect()
    }

    /// The 3D and 2D points of correspondences.
    fn points(
        &self,
        correspondences: &[Correspondence],
        query: &Query<'_>,
    ) -> (Vec<Point3<f64>>, Vec<Point2<f64>>) {
        let landmarks = self.database.landmarks();
        correspondences
            .iter()
            .map(|c| {
                (
                    landmarks[c.landmark].position,
                    query.keypoints[c.keypoint].pt(),
                )
            })
            .unzip()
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

/// The correspondences that agree with a pose.
struct Support {
    mask: Vec<bool>,
    inliers: usize,
    /// RMS reprojection error of the inliers, in pixels.
    rmse: f64,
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

/// Re-run PnP refinement over the inliers (no-op with fewer than 6 of them).
///
/// The refinement is only adopted when it is finite. A non-finite refinement is
/// not a better estimate than the pose it started from — it is the absence of
/// one — so falling back to the RANSAC pose keeps the result usable. This is
/// reachable on exactly-projectable data, where the minimal-sample pose is
/// already the true one: `cv_calib3d::pnp::solve_pnp_refine` parameterises the
/// pose by `Rotation3::scaled_axis`, which is `NaN` for a rotation matrix whose
/// trace rounds above 3.0 (an identity rotation stored with `1 + 4.4e-16` on its
/// diagonal is one), and it starts from that parameterisation. Measured with 20
/// exactly-projected correspondences at scene scale 3: the RANSAC pose's trace
/// was `3.0000000000000013`, `scaled_axis` returned `[NaN, NaN, NaN]`, and the
/// refinement returned an all-NaN rotation which this function used to adopt
/// verbatim — `localize` then reported `inliers: 20` with `reprojection_rmse:
/// NaN` and a pose that is not a rotation at all. The residual there is exactly
/// zero, so the unrefined pose already fits the inliers perfectly.
fn refine_pose(
    pose: Pose,
    object_points: &[Point3<f64>],
    image_points: &[Point2<f64>],
    inlier_mask: &[bool],
    intrinsics: &CameraIntrinsics,
) -> Pose {
    let (inlier_obj, inlier_img): (Vec<_>, Vec<_>) = object_points
        .iter()
        .zip(image_points.iter())
        .zip(inlier_mask.iter())
        .filter_map(|((obj, img), &inlier)| if inlier { Some((*obj, *img)) } else { None })
        .unzip();

    if inlier_obj.len() < 6 {
        return pose;
    }

    match solve_pnp_refine(&pose, &inlier_obj, &inlier_img, intrinsics, None, 25) {
        Ok(refined) if pose_is_finite(&refined) => refined,
        _ => pose,
    }
}
