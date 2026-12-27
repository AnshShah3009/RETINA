//! Incremental Structure-from-Motion.
//!
//! [`map_views`] turns a list of [`View`]s (keypoints + descriptors +
//! image size) and one shared set of [`CameraIntrinsics`] into a
//! [`Reconstruction`] — estimated camera poses and 3D points — **without ever
//! using a ground-truth pose**. Every other SfM entry point in this crate takes
//! poses as an input; this module is the piece that produces them. [`map_photos`] does
//! the same for photos of several cameras, and finds focal lengths and distortions that
//! are not known.
//!
//! # Pipeline
//!
//! 1. **Pair selection** ([`PairSelection`]). By default every view is paired
//!    with the next `window` views in time order. With
//!    [`PairSelection::SequentialWithRetrieval`] a bag-of-words widening adds,
//!    for every view, its `neighbours` most similar views, which is how a real
//!    system keeps non-adjacent (loop-closing) pairs in the covisibility graph.
//!    Views in no order need [`PairSelection::Exhaustive`], or
//!    [`PairSelection::Retrieval`] if there are too many for that.
//!
//! 2. **Pair verification.** Descriptors are matched (binary ones by Hamming
//!    distance, SIFT by L2) with Lowe's ratio test and a mutual-consistency
//!    (cross) check, and [`cv_calib3d::estimate_two_view_geometry`] fits an
//!    essential matrix (5-point solver), a homography and a rotation to the
//!    matches. A pair that a homography explains nearly as well is planar, or a
//!    rotation without baseline. Only the correspondences that fit the chosen
//!    model are kept, and every verified pair contributes them to track
//!    building.
//!
//! 3. **Track building.** A disjoint-set (union-find) over `(view, keypoint)`
//!    nodes merges the verified correspondences into tracks, enforcing at most
//!    one observation per view per track. This is the same shape the
//!    `cv-localization` TUM benchmark harness uses for its map builder.
//!
//! 4. **Initialization.** Seed pairs are chosen from the verified pairs that
//!    have the most inliers *and* the most points that survive triangulation
//!    (in front of both cameras, above a parallax floor, reprojecting tightly).
//!    The relative pose is the one pair verification found. Pairs with a depth
//!    relief come before planar ones; a rotation, or a plane that two motions
//!    explain equally well, never seeds a map.
//!    The first camera of the seed pair defines the world frame (its
//!    world-to-camera pose is the identity); the reconstruction is therefore
//!    monocular and **scale-free**, with the seed baseline fixed to unit length.
//!
//! 5. **Incremental registration.** Every view that sees enough landmarks is placed
//!    with [`cv_calib3d::solve_pnp_ransac`]. More landmarks are then searched for
//!    where that pose projects them. Where this gives no clear answer, the view is also
//!    placed by its verified pairs with registered views: each leaves only the distance
//!    open, which landmarks and matches with other views give. The confidence in a pose
//!    is the number of landmarks of known depth that agree with it, times the share of
//!    the matches with registered views that do. The view with the most is added, and
//!    the others are placed again in the grown map. After every registration, all
//!    tracks that now have at least two registered observations and no 3D point
//!    yet are triangulated from their widest-baseline registered pair and
//!    filtered by cheirality, parallax and reprojection error.
//!
//! 6. **Refinement.** After every successful incremental registration, a local
//!    bundle adjustment is run on the new camera, its most covisible registered
//!    neighbours, and their landmarks. All other cameras that see these landmarks
//!    take part with fixed poses. A global adjustment follows every `ba_every`
//!    registrations and at the end. Both use a robust kernel, and then drop the
//!    observations that still do not fit. Landmarks that only two views see have
//!    next to no influence on the cameras.
//!
//! 7. **Loops.** A new view is also matched with the registered views that are far from
//!    it in the sequence. Where the map agrees, the tracks are merged. Where several
//!    neighbouring views show the same drift, a pose graph spreads it over the map and
//!    a global adjustment follows. A correction that costs observations is undone.
//!
//! 8. **Revision.** Once no view can be added, every view is taken out of the map and
//!    placed again, now with views on all sides of it. It keeps the new pose if that is
//!    clearly the more confident one.
//!
//! 9. **Several seeds.** A map that has all views which verified pairs link to it, and
//!    explains the matches between them, is final. Otherwise further ones are grown, first
//!    from seeds outside of all that are there. Of a map with two sides that contradict the
//!    matches between them, only the larger side is kept. The map that explains most of the
//!    images is extended by the others where a view that both have, or the matches between
//!    their views, show how they lie to each other. Those for which nothing does are
//!    returned beside it. One or two views that are still missing are placed with wider
//!    limits.
//!
//! 10. **Output.** [`Reconstruction`] holds the cameras in ascending view order,
//!    the 3D points in creation order and each point's surviving observations.
//!    [`MappingReport`] says which views registered and, for the ones that did
//!    not, why.
//!
//! # Conventions
//!
//! A [`Pose`] maps points from the *local* (camera) frame to the *parent*
//! (world) frame: `p_parent = R * p_local + t`. The reconstruction stores
//! **world-to-camera** poses (`p_cam = R * p_world + t`), i.e. the inverse of
//! that, because that is the convention
//! [`crate::bundle_adjustment::SfMState`] and
//! [`cv_calib3d::solve_pnp_ransac`] use. The camera centre in world
//! coordinates is therefore `pose.inverse().translation`; see
//! [`Reconstruction::camera_centers`].
//!
//! # Determinism
//!
//! The output does not depend on hash-map iteration order or on any
//! unseeded randomness:
//!
//! * pairs, tracks, seed candidates and views are always processed in a fixed
//!   ascending index order;
//! * [`cv_calib3d::estimate_two_view_geometry`] is seeded with the indices of
//!   the pair and never uses `rand`;
//! * [`cv_calib3d::solve_pnp_ransac`] samples by iteration index already, so it
//!   is deterministic; and
//! * no `HashMap`/`HashSet` is iterated anywhere in this module.
//!
//! # Example
//!
//! ```rust,ignore
//! use cv_sfm::mapper::{map_views, MapperConfig, View};
//! # use cv_core::{CameraIntrinsics, Descriptors};
//! # fn views() -> Vec<View> { Vec::new() }
//! let mapping = map_views(&views(), &CameraIntrinsics::new(517.3, 516.5, 318.6, 255.3, 640, 480),
//!                         &MapperConfig::default());
//! for outcome in &mapping.report.outcomes {
//!     println!("view {} -> registered={} ({:?})", outcome.view, outcome.registered, outcome.failure);
//! }
//! ```

use cv_calib3d::{
    TwoViewConfig, TwoViewModel, estimate_two_view_geometry, solve_pnp_ransac, triangulate_points,
};
use cv_core::{CameraIntrinsics, Descriptors, KeyPoint, Pose};
use cv_features::matcher::{DescriptorKind, Matcher};
use nalgebra::{Matrix3, Matrix3x4, Point2, Point3, Vector3};
use rayon::prelude::*;

use cv_optimize::bundle_adjustment::{BundleOptions, BundleProblem, IntrinsicsRefinement};
use cv_optimize::robust_kernel::RobustKernel;

mod loops;
mod map_matching;
mod partners;
mod parts;
mod photos;
mod placement;
mod revision;
mod sides;
#[cfg(test)]
mod test_scene;
use loops::{
    LoopPairs, close_loops, crossing, fuse_observation, merge_observation_into_track, track_owners,
    verify_crossing,
};
use map_matching::MapMatcher;
use partners::{
    agreeing, confidence, explained, limits, other_motions, partners_of, place_by_pairs,
};
use parts::join;
pub use photos::{CameraRefinement, PhotoConfig, PhotoMapping, map_photos};
use revision::revise_views;
use sides::{add_unreached, is_refuted};

/// A single input view: its keypoints, their descriptors and the image size.
///
/// `keypoints` must be parallel to `descriptors` (descriptor `i` was computed at
/// keypoint `i`). Views are supplied in temporal order; the mapper relies on that
/// order for its default pair selection and for the deterministic tie-breaking.
#[derive(Debug, Clone)]
pub struct View {
    /// Keypoints, parallel to `descriptors`.
    pub keypoints: Vec<KeyPoint>,
    /// Descriptors, parallel to `keypoints`.
    pub descriptors: Descriptors,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
}

impl View {
    /// Build a view from its keypoints, descriptors and image size.
    pub fn new(
        keypoints: Vec<KeyPoint>,
        descriptors: Descriptors,
        width: u32,
        height: u32,
    ) -> Self {
        Self {
            keypoints,
            descriptors,
            width,
            height,
        }
    }

    /// Build a view from descriptors that carry their keypoints, as every
    /// detector in `cv-features` returns them.
    ///
    /// Binary descriptors (ORB, BRIEF, AKAZE, ...) are matched by Hamming
    /// distance and 128-byte SIFT descriptors by L2 distance; see
    /// [`DescriptorKind`]. All views of a map need the same detector.
    ///
    /// # Example
    ///
    /// ```
    /// use cv_core::{CpuTensor, TensorShape};
    /// use cv_features::Sift;
    /// use cv_hal::{compute::ComputeDevice, cpu::CpuBackend};
    /// use cv_sfm::View;
    ///
    /// // One bright square on black.
    /// let (w, h) = (96, 64);
    /// let inside = |i: usize| (24..40).contains(&(i / w)) && (40..56).contains(&(i % w));
    /// let pixels = (0..w * h).map(|i| if inside(i) { 220 } else { 0 }).collect();
    /// let image = CpuTensor::from_vec(pixels, TensorShape::new(1, h, w))?;
    ///
    /// let cpu = CpuBackend::new().expect("a CPU");
    /// let (_, descriptors) = Sift::new()
    ///     .detect_and_compute(&ComputeDevice::Cpu(&cpu), &image)
    ///     .expect("features");
    /// let view = View::from_descriptors(descriptors, w as u32, h as u32);
    /// assert!(!view.is_empty());
    /// # Ok::<(), cv_core::Error>(())
    /// ```
    pub fn from_descriptors(descriptors: Descriptors, width: u32, height: u32) -> Self {
        let keypoints = descriptors.iter().map(|d| d.keypoint).collect();
        Self::new(keypoints, descriptors, width, height)
    }

    /// Number of usable features (the minimum of the two parallel lists).
    pub fn len(&self) -> usize {
        self.descriptors.len().min(self.keypoints.len())
    }

    /// Whether the view carries no usable features.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// How candidate image pairs are chosen for verification.
#[derive(Debug, Clone, PartialEq)]
pub enum PairSelection {
    /// Temporal neighbours only: view `i` is paired with `i + 1 ..= i + window`.
    Sequential {
        /// Number of following views each view is paired with (at least 1).
        window: usize,
    },
    /// Temporal neighbours **plus** a bag-of-words widening, so non-adjacent
    /// views that look alike (loop closures) also enter the covisibility graph.
    SequentialWithRetrieval {
        /// Number of following views each view is paired with (at least 1).
        window: usize,
        /// Number of visual words the vocabulary is trained with (at least 1).
        vocab_size: usize,
        /// Number of most similar views added per view (at least 1).
        neighbours: usize,
        /// Deterministic seed for the vocabulary's k-means++ initialization.
        seed: u64,
    },
    /// Every view with every other. The time grows with the square of their number, so
    /// this is for up to a few hundred views in any order.
    Exhaustive,
    /// Every view with those that look most like it, by visual words: for many views in
    /// any order.
    Retrieval {
        /// Number of visual words the vocabulary is trained with (at least 1).
        vocab_size: usize,
        /// Number of most similar views each view is paired with (at least 1).
        neighbours: usize,
        /// Deterministic seed for the vocabulary's k-means++ initialization.
        seed: u64,
    },
}

impl PairSelection {
    /// Whether this strategy may propose a pair at all.
    ///
    /// Loop closure deliberately ignores the temporal window: a revisit is by
    /// definition not near in time, which is the entire point.
    pub fn may_link(&self, _a: usize, _b: usize) -> bool {
        true
    }
}

/// Every knob of [`map_views`].
///
/// The defaults suit ORB and other binary features. [`MapperConfig::for_sift`] suits SIFT,
/// which gives the more accurate maps. See the crate's `tum_sfm` example.
#[derive(Debug, Clone)]
pub struct MapperConfig {
    /// Lowe ratio-test threshold for descriptor matching.
    pub ratio: f32,
    /// Candidate-pair strategy.
    pub pair_selection: PairSelection,
    /// Minimum number of ratio-test + cross-check matches for a pair to be tried.
    pub min_pair_matches: usize,
    /// Inlier threshold of the essential-matrix RANSAC, in pixels (Sampson).
    pub f_ransac_threshold_px: f64,
    /// Match a query view's descriptors against the map's landmarks to find
    /// 2D-3D correspondences, instead of relying only on track membership.
    /// Without this, registration cannot reach past the verified pair graph.
    pub map_matching: bool,
    /// Link a newly registered view to the views that see the same place at another
    /// time, and take out of the map the drift that such a link shows.
    pub loop_closure: bool,
    /// Minimum index separation for two views to count as a revisit rather than
    /// ordinary sequential mapping.
    pub loop_closure_min_gap: usize,
    /// Do not take a loop as it is if its matches disagree with the map. Either they are
    /// wrong, or the map has drifted: it is then corrected, if neighbouring views find
    /// the same drift.
    pub loop_closure_gnc: bool,
    /// Largest median reprojection error, in pixels, of a loop that agrees with the map.
    pub loop_closure_max_px: f64,
    /// Lowe ratio applied when matching a query view against the map.
    ///
    /// Kept separate from `ratio` so the two can be tuned independently, but
    /// measured at 0.75: raising it to 0.90 quadrupled the correspondences
    /// (38 -> 591 per query on ETH3D courtyard) while inliers stayed at ~1, so
    /// the extra matches are noise. A looser ratio trades precision for volume
    /// that PnP cannot use.
    ///
    /// Map-level matching does not currently register views. The blockers were
    /// measured rather than assumed, and are not the ones first suspected:
    ///   * the descriptor is fine — view-to-view ORB matches on courtyard are
    ///     961 at a gap of 1 and still 322 at a gap of 9, which is plenty to
    ///     verify pairs, and 30+ pairs do verify;
    ///   * tracks are long enough — 2,149 of 6,950 have three or more views and
    ///     507 have five or more, so the input to triangulation is not thin;
    ///   * seeding is not being rejected — across 6,950 tracks the parallax,
    ///     reprojection and observation-count filters reject nothing.
    /// What remains is that the reconstructed map is small relative to the
    /// features it was built from (1,147 landmarks from six views holding
    /// ~48,000 features), and query-to-landmark matches against that small
    /// table do not survive the ratio test. Widening the pair graph further did
    /// not help (window 3, 6 and 10 all register 7/15). Closing this needs the
    /// map to carry far more landmarks per view, not more candidate matches.
    pub map_ratio: f32,
    /// Maximum essential-matrix RANSAC iterations (an adaptive bound may stop it
    /// earlier; that bound is a deterministic function of the data).
    pub f_ransac_iters: usize,
    /// Homography RANSAC transfer-error threshold, in pixels. The error has two
    /// components where the Sampson distance has one, so the default is 1.25
    /// times `f_ransac_threshold_px`: both then keep the same share of matches.
    pub h_ransac_threshold_px: f64,
    /// Maximum homography RANSAC iterations.
    pub h_ransac_iters: usize,
    /// Share of the essential matrix's inliers a homography has to explain for
    /// the pair to be classified as planar (or as a rotation). Such a pair keeps
    /// its matches, but seeds the map only if no other pair qualifies.
    pub max_homography_ratio: f64,
    /// Once a pair is verified, match its remaining keypoints along the epipolar lines.
    pub guided_matching: bool,
    /// Minimum inliers for a pair to count as verified, with those that guided matching
    /// adds.
    pub min_pair_inliers: usize,
    /// Minimum inliers for a pair to be considered as a seed.
    pub min_seed_inliers: usize,
    /// Minimum number of cleanly triangulating correspondences for a pair to be
    /// considered as a seed (the same score used to rank candidate seeds).
    pub min_seed_points: usize,
    /// Number of seeds after which one inside a map that was already grown is not tried
    /// any more.
    pub seed_candidates: usize,
    /// Number of candidate seeds for which the full incremental registration is
    /// attempted. Two-view initialization is ill-conditioned whenever the seed
    /// parallax is small, and a map can end before it reaches all views. So several
    /// seeds are tried until each map agrees with the matches between its views and has
    /// all views that verified pairs link to them. The one that explains most wins, and
    /// the others extend it where they can. `1` disables this.
    pub seed_hypotheses: usize,
    /// Try this pair of views first, in either order, whatever its rank. It has to be a
    /// verified pair with a relative pose. `None` lets the mapper choose. Useful for
    /// reproducing a run or for diagnosing initialization. With `seed_hypotheses: 1`
    /// the map is the one of this seed; otherwise that of another one can replace it.
    pub seed_pair: Option<(usize, usize)>,
    /// Minimum parallax, in degrees, for a triangulated point to be accepted.
    pub min_parallax_deg: f64,
    /// Maximum reprojection error, in pixels, for an accepted observation.
    pub max_reproj_px: f64,
    /// After every registration, give each landmark the sightings of its track that
    /// agree with it. Without that, a landmark keeps the views it was made from.
    pub retriangulate: bool,
    /// Minimum 2D-3D correspondences to attempt PnP on a view.
    pub min_pnp_correspondences: usize,
    /// PnP RANSAC reprojection threshold, in pixels.
    pub pnp_ransac_threshold_px: f64,
    /// PnP RANSAC iterations (`cv-calib3d` enforces a floor of 64).
    ///
    /// This is an upper limit. The search ends earlier once a better pose is unlikely, or
    /// one that would be accepted. With a share `w` of inliers, and three points for
    /// a sample, that is after `10 ln(0.0001) / ln(1 - w^3)` samples: 130 at `w = 0.8`
    /// and 690 at `w = 0.5`.
    pub pnp_ransac_iters: usize,
    /// Minimum PnP inliers for a registration to be accepted.
    pub min_pnp_inliers: usize,
    /// Minimum PnP inlier ratio (`inliers / correspondences`) for a registration
    /// to be accepted. See the acceptance site for why the ratio matters even
    /// when the absolute count is satisfied.
    pub min_pnp_inlier_ratio: f64,
    /// Run bundle adjustment every this many registrations (`0` disables it).
    pub ba_every: usize,
    /// Number of registered cameras in each local bundle-adjustment problem,
    /// including the newly registered camera. `0` disables local adjustment.
    pub local_ba_window: usize,
    /// Minimum number of shared landmarks between the new camera and a candidate
    /// neighbour for that neighbour to enter the local problem.
    pub local_ba_min_overlap: usize,
    /// Maximum number of landmarks in one local bundle adjustment, taken in
    /// descending order of how many selected cameras observe them.
    ///
    /// Bounds the cost so a local solve stays local as the map grows. Measured
    /// on TUM fr1_desk, 150 views: uncapped the local problem reached 841
    /// points and 174 ms per call; 300 points is ~75 ms but rotation error
    /// degrades 3.8 -> 9.3 degrees, and 600 gives 6.5 degrees. 800 preserves
    /// the uncapped accuracy (3.85 degrees) at 195 s instead of 212 s.
    pub local_ba_max_points: usize,
    /// Run one final bundle adjustment after the last registration.
    pub ba_final: bool,
    /// Bundle-adjustment iterations per call.
    pub ba_max_iterations: usize,
    /// Give observations that are far off less influence on an adjustment (Huber's
    /// kernel). `false` is plain least squares.
    pub ba_robust_kernel: bool,
}

impl MapperConfig {
    /// Settings for SIFT features, best with square-root descriptors
    /// ([`cv_features::sift::to_root_sift`]).
    ///
    /// These tell right from wrong matches better than binary descriptors do. A few of
    /// them are enough to link two views that see a place from opposite sides, and such
    /// links are what keeps a long map from drifting.
    pub fn for_sift() -> Self {
        Self {
            ratio: 0.8,
            min_pair_matches: 15,
            min_pair_inliers: 15,
            ..Self::default()
        }
    }
}

impl Default for MapperConfig {
    fn default() -> Self {
        Self {
            ratio: 0.75,
            pair_selection: PairSelection::Sequential { window: 3 },
            min_pair_matches: 20,
            f_ransac_threshold_px: 1.5,
            map_matching: true,
            loop_closure: true,
            loop_closure_min_gap: 10,
            loop_closure_gnc: true,
            loop_closure_max_px: 2.0,
            map_ratio: 0.75,
            f_ransac_iters: 500,
            h_ransac_threshold_px: 1.9,
            h_ransac_iters: 500,
            max_homography_ratio: 0.8,
            guided_matching: true,
            min_pair_inliers: 30,
            min_seed_inliers: 20,
            min_seed_points: 30,
            seed_candidates: 16,
            seed_hypotheses: 8,
            seed_pair: None,
            min_parallax_deg: 1.0,
            max_reproj_px: 4.0,
            retriangulate: true,
            min_pnp_correspondences: 12,
            pnp_ransac_threshold_px: 4.0,
            pnp_ransac_iters: 2000,
            min_pnp_inliers: 10,
            min_pnp_inlier_ratio: 0.25,
            ba_every: 10,
            local_ba_window: 6,
            local_ba_min_overlap: 10,
            local_ba_max_points: 800,
            ba_final: true,
            ba_max_iterations: 10,
            ba_robust_kernel: true,
        }
    }
}

/// Why a view could not be registered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegistrationFailure {
    /// The view never saw `min_pnp_correspondences` 3D points.
    InsufficientCorrespondences,
    /// The view is not connected to the reconstructed part of the scene at all.
    Unreachable,
    /// `solve_pnp_ransac` returned an error for the last correspondence set tried.
    PnpEstimationFailed,
    /// PnP returned a pose but with too few inliers.
    TooFewInliers,
}

impl RegistrationFailure {
    /// A short human-readable description, used by the report printers.
    pub fn description(self) -> &'static str {
        match self {
            RegistrationFailure::InsufficientCorrespondences => {
                "too few 2D-3D correspondences for PnP"
            }
            RegistrationFailure::Unreachable => "no 3D point visible in this view",
            RegistrationFailure::PnpEstimationFailed => "PnP RANSAC failed to return a pose",
            RegistrationFailure::TooFewInliers => "PnP pose had too few inliers",
        }
    }
}

/// What happened to one view.
#[derive(Debug, Clone)]
pub struct ViewOutcome {
    /// Index of the view in the input list.
    pub view: usize,
    /// Whether the view ended up registered.
    pub registered: bool,
    /// 2D-3D correspondences available at the last attempt (registration time for
    /// registered views).
    pub correspondences: usize,
    /// PnP inliers at the last attempt (`0` when no PnP was attempted).
    pub inliers: usize,
    /// Why the view failed, when it did.
    pub failure: Option<RegistrationFailure>,
}

/// The reconstructed scene.
///
/// Cameras are stored in **ascending view index** order and hold
/// *world-to-camera* poses. Points are in creation order (which is the ascending
/// track order of the triangulation pass, so it is deterministic). Every point
/// has at least two observations.
#[derive(Debug, Clone, Default)]
pub struct Reconstruction {
    /// `(view index, world-to-camera pose)`, ascending by view index.
    pub cameras: Vec<(usize, Pose)>,
    /// Triangulated 3D points.
    pub points: Vec<Point3<f64>>,
    /// `observations[p]` lists the `(view, keypoint)` observations of point `p`
    /// that survived the cheirality/parallax/reprojection filter, ascending by
    /// view.
    pub observations: Vec<Vec<(usize, usize)>>,
}

impl Reconstruction {
    /// Number of registered cameras.
    pub fn len(&self) -> usize {
        self.cameras.len()
    }

    /// Whether nothing was reconstructed.
    pub fn is_empty(&self) -> bool {
        self.cameras.is_empty()
    }

    /// View indices of the registered cameras, ascending.
    pub fn view_indices(&self) -> Vec<usize> {
        self.cameras.iter().map(|&(view, _)| view).collect()
    }

    /// Camera centres in world coordinates, parallel to [`Self::cameras`].
    pub fn camera_centers(&self) -> Vec<Vector3<f64>> {
        self.cameras
            .iter()
            .map(|(_, pose)| pose.inverse().translation)
            .collect()
    }

    /// Total number of 2D observations across all points.
    pub fn observation_count(&self) -> usize {
        self.observations.iter().map(Vec::len).sum()
    }
}

/// What the mapper did, and what it could not do.
#[derive(Debug, Clone)]
pub struct MappingReport {
    /// Views handed to the mapper.
    pub views_supplied: usize,
    /// Views that ended up registered in [`Mapping::reconstruction`].
    pub registered: usize,
    /// `registered / views_supplied` (`0.0` when no view was supplied).
    pub registration_rate: f64,
    /// Candidate pairs produced by the pair-selection strategy.
    pub pairs_selected: usize,
    /// Candidate pairs that passed matching and two-view verification.
    pub pairs_verified: usize,
    /// Verified pairs that a homography explains nearly as well as an essential
    /// matrix: planar ones, and rotations without a baseline. Their
    /// correspondences remain in track building; planar pairs are seed
    /// candidates of last resort, and rotations are none.
    pub pairs_planar: usize,
    /// Mean RMS Sampson error of the verified pairs' inliers, in pixels (`0.0`
    /// when no pair was verified). A sanity check on the covisibility graph.
    pub mean_pair_epipolar_rmse_px: f64,
    /// Per verified pair: essential and homography RANSAC results, normalized
    /// scores and the motion model that explains the pair. These diagnostics are
    /// populated for every pair that reached both model fits, including pairs
    /// that cannot be used as seeds.
    pub pair_model_diagnostics: Vec<PairModelDiagnostic>,
    /// Per candidate pair, in pair-selection order: `(view a, view b, descriptor
    /// matches, verified inliers)`. `None` inliers means the pair failed
    /// verification; a pair that produced too few matches reports them anyway, so
    /// the table explains where the covisibility graph came from.
    pub pair_diagnostics: Vec<(usize, usize, usize, Option<usize>)>,
    /// Per seed candidate: `(view a, view b, scoring correspondences)`. The score
    /// is the number of correspondences that triangulate cleanly in the
    /// candidate's own gauge; at most [`MapperConfig::seed_hypotheses`] of them
    /// are run.
    pub seed_diagnostics: Vec<(usize, usize, usize)>,
    /// The `(view, view)` seed pair, when one was found.
    pub seed: Option<(usize, usize)>,
    /// Seed hypotheses for which the full incremental registration was run.
    pub seed_hypotheses_tried: usize,
    /// Number of 3D points in the reconstruction.
    pub num_points: usize,
    /// Total number of observations attached to those points.
    pub num_observations: usize,
    /// `num_observations / num_points` (`0.0` when there are no points).
    pub mean_track_length: f64,
    /// Number of successful full-reconstruction `bundle_adjust` calls (rejected/failed
    /// calls are not counted).
    pub ba_runs: usize,
    /// Number of successful local `bundle_adjust` calls (rejected/failed calls are
    /// not counted).
    pub local_ba_runs: usize,
    /// Views that were linked by a loop to views further away in the sequence.
    pub loop_closures: usize,
    /// Per-view outcome, ascending by view index.
    pub outcomes: Vec<ViewOutcome>,
}

/// A reconstruction plus the report describing how it was obtained.
#[derive(Debug, Clone)]
pub struct Mapping {
    /// The reconstructed cameras and points: the map that explains most of the images.
    pub reconstruction: Reconstruction,
    /// Maps of views that it lacks, for which it was not certain how they lie to it. Each
    /// has a frame and a scale of its own, and at least three views that no map before it
    /// has. It can share views with them. A map that the matches of verified pairs
    /// contradict is left out.
    pub others: Vec<Reconstruction>,
    /// What was registered and why anything failed.
    pub report: MappingReport,
}

/// Emit a stage/progress line to stderr when `CV_SFM_PROGRESS` is set.
///
/// The mapping report is only available once the whole run finishes, so a stage
/// that is slow or stuck is invisible from the outside. This writes to stderr
/// (unbuffered) and is a no-op unless the variable is set, so it costs nothing
/// in normal use.
fn progress(args: std::fmt::Arguments<'_>) {
    if std::env::var_os("CV_SFM_PROGRESS").is_some() {
        eprintln!("[sfm] {args}");
    }
}

/// Run the incremental mapper.
///
/// See the [module documentation](self) for the algorithm and the pose
/// convention. The function never panics on empty or degenerate input: it
/// returns an empty [`Reconstruction`] and a report explaining that no seed
/// could be found.
///
/// Two-view initialization is only as good as the seed pair: with a small
/// parallax its relative pose can be badly wrong and no amount of downstream
/// work repairs it.
/// The mapper therefore grows a map from up to `seed_hypotheses` seeds, and stops early
/// once the maps have every view that verified pairs link to them, and explain the matches
/// between them. It keeps the one that explains most, and joins the others to it where it
/// is certain how they lie. Those where it is not are returned in [`Mapping::others`].
///
/// Features beyond [`View::len`], and those with a position that is not finite or that no
/// camera with these intrinsics can see, take no part.
pub fn map_views(views: &[View], intrinsics: &CameraIntrinsics, config: &MapperConfig) -> Mapping {
    map_matched_views(views, intrinsics, config, None)
}

/// The pairs of views to look at, in ascending order, with their [`descriptor_matches`].
type Matches = Vec<((usize, usize), Vec<(usize, usize)>)>;

/// [`map_views`], with the `matches` if they are known already.
fn map_matched_views(
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
    matches: Option<&Matches>,
) -> Mapping {
    let Some((usable, number)) = without_unusable_features(views, intrinsics) else {
        return map_usable_views(views, intrinsics, config, matches);
    };
    let matches = matches.map(|matches| renumbered(matches, &number));
    let mut mapping = map_usable_views(&usable, intrinsics, config, matches.as_ref());
    for map in std::iter::once(&mut mapping.reconstruction).chain(&mut mapping.others) {
        for (view, keypoint) in map.observations.iter_mut().flatten() {
            *keypoint = number[*view][*keypoint];
        }
    }
    mapping
}

/// Tangent of the largest angle between the optical axis and what a pinhole camera sees,
/// one millionth of a radian short of a right angle. The squares of far larger numbers
/// overflow in the solvers.
const MAX_TANGENT: f64 = 1e6;

/// The views without the features that nothing can be done with, and for each view the
/// numbers that the others had. `None` if all features can be used.
fn without_unusable_features(
    views: &[View],
    intrinsics: &CameraIntrinsics,
) -> Option<(Vec<View>, Vec<Vec<usize>>)> {
    let usable = |keypoint: &KeyPoint| {
        let x = (keypoint.x - intrinsics.cx) / intrinsics.fx;
        let y = (keypoint.y - intrinsics.cy) / intrinsics.fy;
        x.abs() <= MAX_TANGENT && y.abs() <= MAX_TANGENT
    };
    let whole = |view: &View| {
        view.keypoints.len() == view.descriptors.len() && view.keypoints.iter().all(usable)
    };
    if views.iter().all(whole) {
        return None;
    }
    let clean = |view: &View| {
        let kept: Vec<usize> = (0..view.len())
            .filter(|&i| usable(&view.keypoints[i]))
            .collect();
        let descriptor = |&i: &usize| view.descriptors.descriptors[i].clone();
        let descriptors = Descriptors {
            descriptors: kept.iter().map(descriptor).collect(),
        };
        let keypoints = kept.iter().map(|&i| view.keypoints[i]).collect();
        let view = View::new(keypoints, descriptors, view.width, view.height);
        (view, kept)
    };
    Some(views.iter().map(clean).unzip())
}

/// The matches of the features that are left, `number` tells for each which it was.
fn renumbered(matches: &Matches, number: &[Vec<usize>]) -> Matches {
    let new = |view: usize, old: usize| number[view].binary_search(&old).ok();
    let left = |&((a, b), ref matches): &((usize, usize), Vec<(usize, usize)>)| {
        let left = (matches.iter())
            .filter_map(|&(i, j)| Some((new(a, i)?, new(b, j)?)))
            .collect();
        ((a, b), left)
    };
    matches.iter().map(left).collect()
}

/// [`map_views`] for views whose keypoints and descriptors are parallel and usable.
fn map_usable_views(
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
    matches: Option<&Matches>,
) -> Mapping {
    let n = views.len();
    progress(format_args!("map_views: {n} views"));

    // ---- 1. Pair selection ----
    let pairs: Vec<(usize, usize)> = match matches {
        Some(matches) => matches.iter().map(|&(pair, _)| pair).collect(),
        None => select_pairs(views, config),
    };
    progress(format_args!("pair selection: {} pairs", pairs.len()));

    // ---- 2. Pairwise verification ----
    let done = std::sync::atomic::AtomicUsize::new(0);
    let outcomes: Vec<(usize, Option<VerifiedPair>)> = pairs
        .par_iter()
        .enumerate()
        .map(|(i, &(a, b))| {
            let outcome = match matches {
                Some(matches) => verify_matches(a, b, &matches[i].1, views, intrinsics, config),
                None => verify_pair(a, b, views, intrinsics, config),
            };
            let done = 1 + done.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if done.is_multiple_of(10) {
                progress(format_args!("verify: {done}/{} pairs", pairs.len()));
            }
            outcome
        })
        .collect();
    let pair_diagnostics: Vec<(usize, usize, usize, Option<usize>)> = pairs
        .iter()
        .zip(&outcomes)
        .map(|(&(a, b), (matches, pair))| (a, b, *matches, pair.as_ref().map(|p| p.inliers.len())))
        .collect();
    let verified: Vec<VerifiedPair> = outcomes.into_iter().filter_map(|(_, pair)| pair).collect();
    let pair_model_diagnostics: Vec<PairModelDiagnostic> =
        verified.iter().map(|pair| pair.model).collect();
    progress(format_args!("verify done: {} verified", verified.len()));

    // ---- 3. Tracks ----
    let tracks = build_tracks(views, &verified);
    progress(format_args!("tracks: {}", tracks.len()));

    // ---- 4. Seed candidates ----
    let (candidates, seed_diagnostics) = seed_candidates(&verified, views, intrinsics, config);
    progress(format_args!("seed candidates: {}", candidates.len()));

    let mut report = MappingReport {
        views_supplied: n,
        registered: 0,
        registration_rate: 0.0,
        pairs_selected: pairs.len(),
        pairs_verified: verified.len(),
        pairs_planar: verified.iter().filter(|pair| pair.model.planar).count(),
        mean_pair_epipolar_rmse_px: if verified.is_empty() {
            0.0
        } else {
            verified
                .iter()
                .map(|pair| pair.epipolar_rmse_px)
                .sum::<f64>()
                / verified.len() as f64
        },
        pair_diagnostics,
        pair_model_diagnostics,
        seed_diagnostics,
        seed: None,
        seed_hypotheses_tried: 0,
        num_points: 0,
        num_observations: 0,
        mean_track_length: 0.0,
        ba_runs: 0,
        local_ba_runs: 0,
        loop_closures: 0,
        outcomes: Vec::new(),
    };

    if candidates.is_empty() {
        // No usable seed: report every view as unreachable (nothing was built).
        let outcomes = (0..n)
            .map(|view| ViewOutcome {
                view,
                registered: false,
                correspondences: 0,
                inliers: 0,
                failure: Some(RegistrationFailure::Unreachable),
            })
            .collect();
        report.outcomes = outcomes;
        return Mapping {
            reconstruction: Reconstruction::default(),
            others: Vec::new(),
            report,
        };
    }

    // ---- 5. Grow a map from several seeds, and join them to the best ----
    let mut parts: Vec<Hypothesis> = Vec::new();
    let mut loop_pairs = LoopPairs::new();
    let mut seeds = candidates;
    let mut cut_off: Vec<Hypothesis> = Vec::new();
    while parts.len() < config.seed_hypotheses.max(1) {
        let Some(next) = next_seed(&seeds, &parts, &verified, config) else {
            break;
        };
        let seed = seeds.remove(next);
        report.seed_hypotheses_tried += 1;
        let start = start_from_seed(&seed, &tracks, views, intrinsics, config);
        let mut part =
            run_incremental(start, &verified, &mut loop_pairs, views, intrinsics, config);
        if revise_views(&mut part.est, &verified, views, intrinsics, config) > 0 {
            part = run_incremental(part, &verified, &mut loop_pairs, views, intrinsics, config);
        }
        cut_off.extend(part.keep_one_side(&verified, views, intrinsics, config));
        part.judge(&verified, views, intrinsics, config);
        parts.push(part);
        if same_views_twice(&parts) {
            break;
        }
    }
    add_unreached(&mut parts, cut_off, &verified, views, intrinsics, config);
    // The one that explains most of the images first; the sort keeps the first of equals.
    parts.sort_by_key(|part| std::cmp::Reverse(part.explained));
    let mut parts = parts.into_iter();
    let best = parts.next().map(|mut best| {
        let mut others: Vec<Hypothesis> = parts.filter(|part| part.settled).collect();
        let known = verified.iter().map(|pair| (pair.a, pair.b)).collect();
        // Whatever is joined can bring the next one into reach.
        let mut at = 0;
        while let Some(other) = others.get(at) {
            let mut joined = best.clone();
            verify_crossing(
                &best.est,
                &other.est,
                &known,
                &mut loop_pairs,
                views,
                intrinsics,
                config,
            );
            let crossing = crossing(&best.est, &other.est, &loop_pairs);
            let new = join(
                &mut joined.est,
                &other.est,
                &verified,
                &crossing,
                views,
                intrinsics,
                config,
            );
            if new.is_empty() {
                at += 1;
                continue;
            }
            for &view in &new {
                joined.outcomes[view].clone_from(&other.outcomes[view]);
            }
            if refine(&mut joined.est, views, intrinsics, config) {
                joined.ba_runs += 1;
            }
            joined = run_incremental(
                joined,
                &verified,
                &mut loop_pairs,
                views,
                intrinsics,
                config,
            );
            joined.judge(&verified, views, intrinsics, config);
            // A wrong join contradicts matches that agreed with the map before.
            if joined.settled || (!best.settled && joined.explained > best.explained) {
                best = joined;
                others.remove(at);
                at = 0;
            } else {
                at += 1;
            }
        }
        best.place_stragglers(&verified, views, intrinsics, config);
        let separate = separate(&best.est, others);
        (best, separate)
    });
    let Some((best, others)) = best else {
        report.outcomes = (0..n)
            .map(|view| ViewOutcome {
                view,
                registered: false,
                correspondences: 0,
                inliers: 0,
                failure: Some(RegistrationFailure::Unreachable),
            })
            .collect();
        return Mapping {
            reconstruction: Reconstruction::default(),
            others: Vec::new(),
            report,
        };
    };

    let Hypothesis {
        est,
        mut outcomes,
        ba_runs,
        local_ba_runs,
        loop_closures,
        seed,
        ..
    } = best;
    report.seed = Some((seed.a, seed.b));
    report.ba_runs = ba_runs;
    report.local_ba_runs = local_ba_runs;
    report.loop_closures = loop_closures;

    // ---- 6. Report remaining failures ----
    let mut final_corr = track_correspondences(&est);
    if config.map_matching && est.poses.len() < n {
        MapMatcher::new(views).match_map(&est, views, &mut final_corr, config);
    }
    for view in 0..n {
        if outcomes[view].is_none() {
            let count = final_corr[view].len();
            outcomes[view] = Some(ViewOutcome {
                view,
                registered: false,
                correspondences: count,
                inliers: 0,
                failure: Some(if count == 0 {
                    RegistrationFailure::Unreachable
                } else {
                    RegistrationFailure::InsufficientCorrespondences
                }),
            });
        }
    }

    // ---- 7. Build the deterministic output ----
    let reconstruction = est.into_reconstruction();

    report.registered = reconstruction.cameras.len();
    report.registration_rate = if n == 0 {
        0.0
    } else {
        report.registered as f64 / n as f64
    };
    report.num_points = reconstruction.points.len();
    report.num_observations = reconstruction.observation_count();
    report.mean_track_length = if reconstruction.points.is_empty() {
        0.0
    } else {
        report.num_observations as f64 / reconstruction.points.len() as f64
    };
    report.outcomes = finish_outcomes(outcomes, n);

    Mapping {
        reconstruction,
        others,
        report,
    }
}

/// The result of one seed hypothesis.
#[derive(Clone)]
struct Hypothesis {
    est: Est,
    outcomes: Vec<Option<ViewOutcome>>,
    ba_runs: usize,
    local_ba_runs: usize,
    loop_closures: usize,
    seed: SeedChoice,
    /// How many observations of landmarks and matches of verified pairs agree with it.
    explained: usize,
    /// Whether enough of the matches between its views do to rely on it, and it
    /// has no two sides that contradict each other.
    settled: bool,
}

/// Whether two seeds led to maps without the same few views. Another seed will not reach
/// these either. Where more is missing, it may cross the gap from the other side.
fn same_views_twice(parts: &[Hypothesis]) -> bool {
    let missing = |part: &Hypothesis| -> Vec<usize> {
        let cams = part.est.cam_of_view.iter().enumerate();
        cams.filter(|(_, cam)| cam.is_none())
            .map(|(v, _)| v)
            .collect()
    };
    let nearly_all: Vec<Vec<usize>> = parts
        .iter()
        .filter(|part| part.settled)
        .map(missing)
        .filter(|missing| missing.len() < MIN_SEPARATE_VIEWS)
        .collect();
    (1..nearly_all.len()).any(|i| nearly_all[..i].contains(&nearly_all[i]))
}

/// How much wider the limits of [`Hypothesis::place_stragglers`] are. COLMAP allows 12
/// pixels for every view.
const STRAGGLER_LIMITS: f64 = 3.0;

impl Hypothesis {
    /// Place the last few views with wider limits.
    ///
    /// While a camera turns fast, its shutter reads the bottom of an image from another
    /// direction than the top: at 65 degrees per second, by 2 degrees or 19 pixels. No
    /// pose then explains most of the matches to a pixel or two. The usual limits are
    /// right as long as other views are built on this one. If hardly any are left, a rough
    /// pose does no harm.
    fn place_stragglers(
        &mut self,
        verified: &[VerifiedPair],
        views: &[View],
        intrinsics: &CameraIntrinsics,
        config: &MapperConfig,
    ) {
        let est = &mut self.est;
        let mut missing: Vec<usize> = (0..views.len())
            .filter(|&v| est.cam_of_view[v].is_none())
            .collect();
        if missing.len() >= MIN_SEPARATE_VIEWS {
            return;
        }
        let wide = MapperConfig {
            pnp_ransac_threshold_px: STRAGGLER_LIMITS * config.pnp_ransac_threshold_px,
            f_ransac_threshold_px: STRAGGLER_LIMITS * config.f_ransac_threshold_px,
            max_reproj_px: STRAGGLER_LIMITS * config.max_reproj_px,
            ..config.clone()
        };
        // An image of another place finds something to agree with if the limits are wide, so
        // a pair has to link it to the map. One of two may do so only through the other.
        let is_linked = |est: &Est, view: usize| {
            let registered = |v: usize| est.cam_of_view[v].is_some();
            verified
                .iter()
                .any(|p| (p.a == view && registered(p.b)) || (p.b == view && registered(p.a)))
        };
        while let Some(next) = missing.iter().position(|&view| is_linked(est, view)) {
            let view = missing.remove(next);
            // Its neighbours were taken in the same turn, and lack the landmarks that did
            // not fit them. These do for this one view, but do not stay.
            let mut rough = est.clone();
            triangulate_new_tracks(&mut rough, views, intrinsics, &wide);
            let mut corr = track_correspondences(&rough);
            if config.map_matching {
                MapMatcher::new(views).match_map(&rough, views, &mut corr, config);
            }
            let entries = corr.swap_remove(view);
            let placed = place_view(&rough, view, &entries, verified, views, intrinsics, &wide);
            let Ok(mut placement) = placed else {
                continue;
            };
            placement
                .placed
                .retain(|&(landmark, _)| landmark < est.points.len());
            est.add_camera(view, placement.pose);
            attach_matches(est, view, &placement.placed);
            extend_tracks_for_view(est, view, verified, views, intrinsics, config);
            // What it sees within the usual limits. It adds no landmarks of its own.
            add_sightings(est, views, intrinsics, config);
            self.outcomes[view] = Some(ViewOutcome {
                view,
                registered: true,
                correspondences: entries.len(),
                inliers: placement.inliers,
                failure: None,
            });
        }
    }

    /// Count what agrees with the map as it is now.
    fn judge(
        &mut self,
        verified: &[VerifiedPair],
        views: &[View],
        intrinsics: &CameraIntrinsics,
        config: &MapperConfig,
    ) {
        let (agree, matches) = explained(&self.est, verified, views, intrinsics, config);
        self.explained = self.est.point_obs.iter().map(Vec::len).sum::<usize>() + agree;
        self.settled = agree as f64 >= SETTLED * matches as f64
            && !is_refuted(&self.est, verified, views, intrinsics, config);
    }
}

/// Share of the matches between its views that has to agree with a map to rely on it: to
/// try no other seed if it has all views, to join it to a better one, or to return it
/// beside that.
const SETTLED: f64 = 0.85;

/// Views that a map needs which no better one has to be returned beside them. Two views
/// are no more than a pair.
const MIN_SEPARATE_VIEWS: usize = 3;

/// Those of `others`, best first, that show what neither `best` nor one before them does.
fn separate(best: &Est, others: Vec<Hypothesis>) -> Vec<Reconstruction> {
    let mut covered: Vec<bool> = best.cam_of_view.iter().map(Option::is_some).collect();
    let mut kept = Vec::new();
    for other in others {
        let views = &other.est.views_of_cam;
        if views.iter().filter(|&&view| !covered[view]).count() < MIN_SEPARATE_VIEWS {
            continue;
        }
        for &view in views {
            covered[view] = true;
        }
        kept.push(other.est.into_reconstruction());
    }
    kept
}

/// The best seed that lies outside of all `parts`. If there is none, the best one left
/// that can still lead to more, as long as no more than [`MapperConfig::seed_candidates`]
/// were tried.
///
/// A seed inside a map that can be relied on leads to nothing new if no verified pair
/// links that map to a view it lacks: a blank image, or one of another place.
fn next_seed(
    seeds: &[SeedChoice],
    parts: &[Hypothesis],
    verified: &[VerifiedPair],
    config: &MapperConfig,
) -> Option<usize> {
    let has = |part: &Hypothesis, view: usize| part.est.cam_of_view[view].is_some();
    let covered = |view: usize| parts.iter().any(|part| has(part, view));
    let outside = seeds
        .iter()
        .position(|seed| !covered(seed.a) && !covered(seed.b));
    if outside.is_some() || parts.len() >= config.seed_candidates.max(1) {
        return outside;
    }
    let complete: Vec<&Hypothesis> = parts
        .iter()
        .filter(|part| part.settled)
        .filter(|part| verified.iter().all(|p| has(part, p.a) == has(part, p.b)))
        .collect();
    seeds
        .iter()
        .position(|seed| !complete.iter().any(|part| has(part, seed.a)))
}

/// The map of a seed pair. The world frame is its first camera.
fn start_from_seed(
    seed: &SeedChoice,
    tracks: &[Vec<(usize, usize)>],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> Hypothesis {
    let mut est = Est::new(views.len(), tracks.to_vec());
    est.add_camera(seed.a, Pose::identity());
    est.add_camera(seed.b, seed.pose_b);
    triangulate_new_tracks(&mut est, views, intrinsics, config);

    let mut outcomes = vec![None; views.len()];
    for view in [seed.a, seed.b] {
        outcomes[view] = Some(ViewOutcome {
            view,
            registered: true,
            correspondences: 0,
            inliers: 0,
            failure: None,
        });
    }
    Hypothesis {
        est,
        outcomes,
        ba_runs: 0,
        local_ba_runs: 0,
        loop_closures: 0,
        seed: *seed,
        explained: 0,
        settled: false,
    }
}

/// Register every view that becomes reachable from `map`, the one with the most support
/// first, and adjust the result.
fn run_incremental(
    map: Hypothesis,
    verified: &[VerifiedPair],
    loop_pairs: &mut LoopPairs,
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> Hypothesis {
    let n = views.len();
    let Hypothesis {
        mut est,
        mut outcomes,
        mut ba_runs,
        mut local_ba_runs,
        mut loop_closures,
        seed,
        ..
    } = map;

    // ---- Incremental registration ----
    // Every pass registers the view with the most support. A view with little is easily
    // placed wrongly, and everything that is built on it is then wrong too; by the time
    // it is the best one left, the map around it has usually grown. The loop ends when
    // no view can be placed.
    let mut since_ba = 0usize;
    let mut map_matcher = MapMatcher::new(views);
    loop {
        let mut corr = track_correspondences(&est);
        let mut waiting: Vec<usize> = (0..n).filter(|&v| est.cam_of_view[v].is_none()).collect();
        // Most correspondences first; the sort keeps the lowest view index first in a tie.
        waiting.sort_by_key(|&v| std::cmp::Reverse(corr[v].len()));
        progress(format_args!(
            "registration pass: {} views registered, {} waiting",
            est.poses.len(),
            waiting.len()
        ));
        let mut best: Option<(usize, Placement)> = None;
        let mut try_views = |some: &[usize], corr: &[Vec<(usize, usize)>]| {
            let attempts: Vec<_> = some
                .par_iter()
                .map(|&v| {
                    let entries = &corr[v];
                    let placed = place_view(&est, v, entries, verified, views, intrinsics, config);
                    (v, placed)
                })
                .collect();
            for (view, attempt) in attempts {
                match attempt {
                    Ok(placement) => {
                        let better =
                            |(_, b): &(usize, Placement)| placement.confidence > b.confidence;
                        if best.as_ref().is_none_or(better) {
                            best = Some((view, placement));
                        }
                    }
                    Err((failure, inliers)) => {
                        outcomes[view] = Some(ViewOutcome {
                            view,
                            registered: false,
                            correspondences: corr[view].len(),
                            inliers,
                            failure: Some(failure),
                        });
                    }
                }
            }
            best.as_ref()
                .is_some_and(|(_, b)| b.confidence >= SOLID_CONFIDENCE)
        };
        // The views the tracks link best, then the others, then those that only their
        // descriptors link to the map: only as far as is needed for a solid one.
        let (first, rest) = waiting.split_at(waiting.len().min(VIEWS_PER_PASS));
        if !try_views(first, &corr) && !try_views(rest, &corr) && config.map_matching {
            let matched = map_matcher.match_map(&est, views, &mut corr, config);
            try_views(&matched, &corr);
        }
        let Some((v, placement)) = best else {
            break;
        };
        est.add_camera(v, placement.pose);
        attach_matches(&mut est, v, &placement.placed);
        outcomes[v] = Some(ViewOutcome {
            view: v,
            registered: true,
            correspondences: corr[v].len(),
            inliers: placement.inliers,
            failure: None,
        });
        // A newly registered view makes its verified pairs usable, so their tracks may
        // now span two registered views. Without this the track graph is frozen at
        // whatever the seed's pair graph contained and the map can never grow beyond
        // it.
        extend_tracks_for_view(&mut est, v, verified, views, intrinsics, config);
        triangulate_new_tracks(&mut est, views, intrinsics, config);
        if config.retriangulate {
            add_sightings(&mut est, views, intrinsics, config);
        }
        since_ba += 1;
        if refine_local(&mut est, v, views, intrinsics, config) {
            local_ba_runs += 1;
        }
        // Once the view has landmarks of its own, they can be compared with those of the
        // place it has come back to.
        if close_loops(&mut est, v, verified, loop_pairs, views, intrinsics, config) > 0 {
            loop_closures += 1;
            // A fusion moves landmarks. The next view is to be registered against a map
            // that has settled.
            if refine(&mut est, views, intrinsics, config) {
                ba_runs += 1;
            }
        }
        if config.ba_every > 0 && since_ba >= config.ba_every {
            if refine(&mut est, views, intrinsics, config) {
                ba_runs += 1;
            }
            since_ba = 0;
        }
    }

    if config.ba_final
        && est.poses.len() >= 2
        && !est.points.is_empty()
        && refine(&mut est, views, intrinsics, config)
    {
        ba_runs += 1;
    }

    Hypothesis {
        est,
        outcomes,
        ba_runs,
        local_ba_runs,
        loop_closures,
        seed,
        explained: 0,
        settled: false,
    }
}

/// Fill in any still-missing outcome (defensive; the loops above cover all views).
fn finish_outcomes(mut outcomes: Vec<Option<ViewOutcome>>, n: usize) -> Vec<ViewOutcome> {
    for (view, slot) in outcomes.iter_mut().enumerate().take(n) {
        if slot.is_none() {
            *slot = Some(ViewOutcome {
                view,
                registered: false,
                correspondences: 0,
                inliers: 0,
                failure: Some(RegistrationFailure::Unreachable),
            });
        }
    }
    outcomes.into_iter().flatten().collect()
}

// ---------------------------------------------------------------------------
// Working state
// ---------------------------------------------------------------------------

/// Mutable reconstruction state.
///
/// Cameras are indexed by *registration order* (`cam_of_view` maps a view index
/// to that camera index); points are indexed by creation order. Both are plain
/// vectors, so nothing depends on hash-map iteration order.
#[derive(Clone)]
struct Est {
    /// World-to-camera pose per registered camera, in registration order.
    poses: Vec<Pose>,
    /// View index per registered camera, in registration order.
    views_of_cam: Vec<usize>,
    /// Camera index per view, or `None` while the view is unregistered.
    cam_of_view: Vec<Option<usize>>,
    /// 3D point per landmark.
    points: Vec<Point3<f64>>,
    /// Surviving observations per landmark, parallel to `points`.
    point_obs: Vec<Vec<(usize, usize)>>,
    /// Track index per landmark, parallel to `points`.
    point_tracks: Vec<usize>,
    /// Landmark index per track, or `None` while the track has no 3D point.
    track_point: Vec<Option<usize>>,
    /// All observations `(view, keypoint)` per track, ascending by view.
    track_obs: Vec<Vec<(usize, usize)>>,
}

impl Est {
    fn new(n_views: usize, track_obs: Vec<Vec<(usize, usize)>>) -> Self {
        let n_tracks = track_obs.len();
        Self {
            poses: Vec::new(),
            views_of_cam: Vec::new(),
            cam_of_view: vec![None; n_views],
            points: Vec::new(),
            point_obs: Vec::new(),
            point_tracks: Vec::new(),
            track_point: vec![None; n_tracks],
            track_obs,
        }
    }

    /// Register a camera for `view`; returns its camera index.
    fn add_camera(&mut self, view: usize, pose: Pose) -> usize {
        let cam = self.poses.len();
        self.poses.push(pose);
        self.views_of_cam.push(view);
        self.cam_of_view[view] = Some(cam);
        cam
    }

    /// The cameras in the order of their views, and the landmarks.
    fn into_reconstruction(self) -> Reconstruction {
        let mut cameras: Vec<(usize, Pose)> =
            self.views_of_cam.into_iter().zip(self.poses).collect();
        cameras.sort_by_key(|&(view, _)| view);
        Reconstruction {
            cameras,
            points: self.points,
            observations: self.point_obs,
        }
    }

    /// World-to-camera pose of `view`, if it is registered.
    fn pose_of(&self, view: usize) -> Option<Pose> {
        self.cam_of_view[view].map(|cam| self.poses[cam])
    }
}

/// For every unregistered view, the `(landmark, keypoint)` pairs that its tracks link
/// it to the map with.
fn track_correspondences(est: &Est) -> Vec<Vec<(usize, usize)>> {
    let mut corr: Vec<Vec<(usize, usize)>> = vec![Vec::new(); est.cam_of_view.len()];
    for (point, &track) in est.point_tracks.iter().enumerate() {
        for &(view, kp) in &est.track_obs[track] {
            if est.cam_of_view[view].is_none() {
                corr[view].push((point, kp));
            }
        }
    }
    corr
}

// ---------------------------------------------------------------------------
// Pair selection
// ---------------------------------------------------------------------------

/// Candidate view pairs, sorted ascending and de-duplicated.
fn select_pairs(views: &[View], config: &MapperConfig) -> Vec<(usize, usize)> {
    let n = views.len();
    let mut pairs: Vec<(usize, usize)> = Vec::new();

    let window = match &config.pair_selection {
        PairSelection::Sequential { window }
        | PairSelection::SequentialWithRetrieval { window, .. } => (*window).max(1),
        PairSelection::Exhaustive => n,
        PairSelection::Retrieval { .. } => 0,
    };

    for i in 0..n {
        for j in i + 1..(i + 1).saturating_add(window).min(n) {
            pairs.push((i, j));
        }
    }

    if let PairSelection::SequentialWithRetrieval {
        vocab_size,
        neighbours,
        seed,
        ..
    }
    | PairSelection::Retrieval {
        vocab_size,
        neighbours,
        seed,
    } = &config.pair_selection
    {
        pairs.extend(retrieval_pairs(views, *vocab_size, *neighbours, *seed));
    }

    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

/// Pairs added by the bag-of-words widening.
///
/// A vocabulary is trained on every view's descriptors, each view gets a TF-IDF
/// bag-of-words vector, and the `neighbours` most similar views (L1 similarity,
/// ties broken by ascending view index) are added as pairs on top of the
/// temporal ones.
fn retrieval_pairs(
    views: &[View],
    vocab_size: usize,
    neighbours: usize,
    seed: u64,
) -> Vec<(usize, usize)> {
    use cv_features::retrieval::{BowVector, Vocabulary, descriptors_to_bytes};

    let bytes: Vec<Vec<Vec<u8>>> = views
        .iter()
        .map(|view| descriptors_to_bytes(&view.descriptors))
        .collect();
    let pool: Vec<Vec<u8>> = bytes.iter().flatten().cloned().collect();
    if pool.is_empty() {
        return Vec::new();
    }
    let vocabulary = Vocabulary::train(&pool, vocab_size.max(1), 10, seed);
    let bows: Vec<BowVector> = bytes
        .iter()
        .map(|descriptors| {
            // `score_l1` is a similarity only for vectors of length 1; without
            // this, views of few common words are near to everything.
            let mut bow = BowVector::from_descriptors(&vocabulary, descriptors);
            bow.normalize_l1();
            bow
        })
        .collect();

    let mut out: Vec<(usize, usize)> = Vec::new();
    for (i, query) in bows.iter().enumerate() {
        let mut scored: Vec<(f32, usize)> = bows
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(j, candidate)| (BowVector::score_l1(query, candidate), j))
            .collect();
        // Highest similarity first, ascending index breaks ties.
        scored.sort_by(|x, y| {
            y.0.partial_cmp(&x.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(x.1.cmp(&y.1))
        });
        for &(_, j) in scored.iter().take(neighbours.max(1)) {
            out.push(if i < j { (i, j) } else { (j, i) });
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Pair verification
// ---------------------------------------------------------------------------

/// Diagnostic record for the two competing two-view models.
///
/// The scores are computed from the same set of descriptor matches and the same
/// pixel threshold. They are deliberately kept in the public report so a run
/// can explain why a pair was (or was not) considered planar.
#[derive(Debug, Clone, Copy)]
pub struct PairModelDiagnostic {
    /// Lower view index.
    pub a: usize,
    /// Higher view index.
    pub b: usize,
    /// Number of descriptor matches entering both fits.
    pub matches: usize,
    /// Number of essential-matrix inliers.
    pub fundamental_inliers: usize,
    /// Number of homography inliers. The search ends early once the pair cannot
    /// be planar, so this is a lower bound for [`TwoViewModel::General`].
    pub homography_inliers: usize,
    /// Number of inliers of a rotation without translation; 0 when the
    /// homography already ruled that out.
    pub rotation_inliers: usize,
    /// Normalized Sampson score of the essential model.
    pub essential_score: f64,
    /// Normalized transfer-error score of the homography model.
    pub homography_score: f64,
    /// `homography_score - essential_score` (zero when a fit was unavailable).
    pub score_margin: f64,
    /// The motion model that explains the pair.
    pub motion: TwoViewModel,
    /// Whether the pair is planar or a rotation, that is `motion` is not
    /// [`TwoViewModel::General`]. Seeding avoids such pairs.
    pub planar: bool,
}

/// A candidate pair whose two-view geometry survived RANSAC.
struct VerifiedPair {
    /// Lower view index.
    a: usize,
    /// Higher view index.
    b: usize,
    /// Inlier keypoint correspondences as `(keypoint in a, keypoint in b)`.
    inliers: Vec<(usize, usize)>,
    /// RMS Sampson error of the inliers under the fitted essential matrix, in
    /// pixels. Reported as a sanity metric for the covisibility graph.
    epipolar_rmse_px: f64,
    /// Pose of `b` in the frame of `a` (`x_b = R x_a + t`, `t` of length 1).
    /// `None` when the pair has no baseline or does not determine it.
    pose_b: Option<Pose>,
    /// Quite different poses that explain nearly as many of the inliers, see
    /// [`other_motions`].
    other_poses_b: Vec<Pose>,
    /// Homography-vs-essential model-selection decision for this pair.
    model: PairModelDiagnostic,
}

/// Inliers a pair needs before the search along the epipolar lines adds those that the
/// ratio test dropped. Only then does [`MapperConfig::min_pair_inliers`] apply.
const MIN_FIRST_INLIERS: usize = 15;

/// The features of two views that are most alike, and clearly more so than the next.
fn descriptor_matches(a: &View, b: &View, config: &MapperConfig) -> Vec<(usize, usize)> {
    Matcher::new(DescriptorKind::of(&a.descriptors).match_type())
        .with_ratio_test(config.ratio)
        .with_cross_check()
        .match_descriptors(&a.descriptors, &b.descriptors)
        .matches
        .iter()
        .filter_map(|m| Some((m.query_idx.try_into().ok()?, m.train_idx.try_into().ok()?)))
        .collect()
}

/// Match, ratio-test, cross-check and RANSAC-verify one pair.
///
/// Returns the number of descriptor matches (after the ratio test and
/// cross-check) together with the verified pair, or `None` when the pair failed.
fn verify_pair(
    a: usize,
    b: usize,
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> (usize, Option<VerifiedPair>) {
    if views[a].is_empty() || views[b].is_empty() {
        return (0, None);
    }
    let matches = descriptor_matches(&views[a], &views[b], config);
    verify_matches(a, b, &matches, views, intrinsics, config)
}

/// [`verify_pair`] with the descriptor matches of the pair.
fn verify_matches(
    a: usize,
    b: usize,
    matches: &[(usize, usize)],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> (usize, Option<VerifiedPair>) {
    let va = &views[a];
    let vb = &views[b];
    let match_count = matches.len();

    let min_required = config.min_pair_matches.max(8);
    if match_count < min_required {
        return (match_count, None);
    }

    let mut points_a: Vec<Point2<f64>> = Vec::with_capacity(match_count);
    let mut points_b: Vec<Point2<f64>> = Vec::with_capacity(match_count);
    let mut indices: Vec<(usize, usize)> = Vec::with_capacity(match_count);
    let lim_a = va.len();
    let lim_b = vb.len();
    for &(ai, bi) in matches {
        if ai >= lim_a || bi >= lim_b {
            continue;
        }
        let (point_a, point_b) = (va.keypoints[ai].pt(), vb.keypoints[bi].pt());
        // One bad keypoint must not cost the pair.
        if ![point_a.x, point_a.y, point_b.x, point_b.y]
            .iter()
            .all(|v| v.is_finite())
        {
            continue;
        }
        points_a.push(point_a);
        points_b.push(point_b);
        indices.push((ai, bi));
    }
    if points_a.len() < min_required {
        return (match_count, None);
    }

    let min_inliers = config.min_pair_inliers.max(8);
    let two_view = TwoViewConfig {
        epipolar_threshold_px: config.f_ransac_threshold_px,
        homography_threshold_px: config.h_ransac_threshold_px,
        essential_iterations: config.f_ransac_iters,
        homography_iterations: config.h_ransac_iters,
        min_inliers: min_inliers.min(MIN_FIRST_INLIERS),
        max_simpler_model_ratio: config.max_homography_ratio,
        seed: pair_seed(a, b),
        ..TwoViewConfig::default()
    };
    let Ok(Some(geometry)) =
        estimate_two_view_geometry(&points_a, &points_b, intrinsics, intrinsics, &two_view)
    else {
        return (match_count, None);
    };

    let mut inliers: Vec<(usize, usize)> = indices
        .iter()
        .zip(geometry.inliers.iter())
        .filter_map(|(&pair, &is_inlier)| if is_inlier { Some(pair) } else { None })
        .collect();

    let k_inv = intrinsics.inverse_matrix();
    let f = k_inv.transpose() * geometry.essential * k_inv;
    // The matches of a camera that only turns say nothing about its epipolar lines.
    if config.guided_matching && geometry.model != TwoViewModel::PureRotation {
        add_guided_matches(&mut inliers, &f, va, vb, config);
    }
    if inliers.len() < min_inliers {
        return (match_count, None);
    }

    // Diagnostic: RMS Sampson error of the inliers under the fitted model.
    let error_sum: f64 = inliers
        .iter()
        .map(|&(ka, kb)| sampson_sq(&f, &va.keypoints[ka].pt(), &vb.keypoints[kb].pt()))
        .sum();
    let epipolar_rmse_px = (error_sum / inliers.len() as f64).max(0.0).sqrt();

    // The scores below are diagnostics only. The model was selected on SUPPORT,
    // not on two differently-scaled residuals.
    //
    // An earlier rule compared the essential score (a mean of
    // 1 - err/threshold^2 computed on SAMPSON distance in NORMALISED camera
    // coordinates, where the threshold is pixels/focal) against the homography
    // score (the same mean on SYMMETRIC TRANSFER error in PIXELS). Different
    // error measures and different units, so the comparison was meaningless —
    // and empirically it was worse than meaningless: on ETH3D courtyard the
    // pair (5,6) has 931 essential inliers, more than almost any accepted
    // pair, and was rejected because the homography scored 0.42 against the
    // essential's 0.056. Rejecting the best-supported pair in the graph is what
    // split the reconstruction into two disconnected halves.
    let essential_score = essential_model_score(
        &geometry.essential,
        &points_a,
        &points_b,
        intrinsics,
        config.f_ransac_threshold_px,
    );
    let homography_score = geometry.homography.map_or(0.0, |h| {
        normalized_homography_score(&h, &points_a, &points_b, config.h_ransac_threshold_px)
    });
    let score_margin = homography_score - essential_score;
    let model = PairModelDiagnostic {
        a,
        b,
        matches: match_count,
        fundamental_inliers: geometry.essential_inliers,
        homography_inliers: geometry.homography_inliers,
        rotation_inliers: geometry.rotation_inliers,
        essential_score,
        homography_score,
        score_margin,
        motion: geometry.model,
        planar: geometry.model != TwoViewModel::General,
    };

    let pose_b = geometry
        .pose
        .filter(|pose| geometry.model != TwoViewModel::PureRotation && pose_is_finite(pose));
    let mut pair = VerifiedPair {
        a,
        b,
        inliers,
        epipolar_rmse_px,
        pose_b,
        other_poses_b: Vec::new(),
        model,
    };
    if let (Some(pose), Some(homography)) = (pose_b, geometry.homography) {
        pair.other_poses_b = other_motions(&pair, &pose, &homography, views, intrinsics, config);
    }
    (match_count, Some(pair))
}

/// How much closer than the next best keypoint on the same epipolar line a guided
/// match has to be.
const GUIDED_RATIO: f32 = 0.85;

/// Keypoints closer to each other than this, in pixels, are taken for the same corner:
/// ORB finds one on several levels of its pyramid.
const SAME_CORNER_PX: f64 = 4.0;

/// Match the keypoints that `matches` left over, among those near each other's epipolar
/// lines under the fundamental matrix `f`.
///
/// The ratio test compares a match with the next best in the whole image, and on
/// repetitive or weak texture most right matches fail it. Near an epipolar line there
/// are few others to be confused with. A guided match has to be the best in both
/// directions, pass a ratio test there, and be no further off than nine in ten of
/// `matches`.
fn add_guided_matches(
    matches: &mut Vec<(usize, usize)>,
    f: &Matrix3<f64>,
    va: &View,
    vb: &View,
    config: &MapperConfig,
) {
    let kind = DescriptorKind::of(&va.descriptors).match_type();
    let (da, db) = (&va.descriptors.descriptors, &vb.descriptors.descriptors);
    let mut known: Vec<f32> = matches
        .iter()
        .map(|&(a, b)| kind.distance(&da[a], &db[b]))
        .collect();
    if known.is_empty() {
        return;
    }
    known.sort_by(f32::total_cmp);
    let furthest = known[(known.len() - 1) * 9 / 10];

    let (mut used_a, mut used_b) = (vec![false; da.len()], vec![false; db.len()]);
    for &(a, b) in matches.iter() {
        used_a[a] = true;
        used_b[b] = true;
    }
    let limit = config.f_ransac_threshold_px * config.f_ransac_threshold_px;
    let free_b: Vec<(usize, Point2<f64>)> = (0..db.len())
        .filter(|&b| !used_b[b])
        .map(|b| (b, vb.keypoints[b].pt()))
        .collect();

    // For each keypoint of `a` its best partner, and of these the best for each of `b`.
    let mut best_for_b: Vec<Option<(f32, usize)>> = vec![None; db.len()];
    for a in (0..da.len()).filter(|&a| !used_a[a]) {
        let pa = va.keypoints[a].pt();
        let line = f * Vector3::new(pa.x, pa.y, 1.0);
        // The distance to this line is never less than the Sampson distance.
        let across = limit * 4.0 * (line.x * line.x + line.y * line.y);
        let mut found: Vec<(f32, usize)> = free_b
            .iter()
            .filter(|(_, pb)| (line.x * pb.x + line.y * pb.y + line.z).powi(2) <= across)
            .filter(|(_, pb)| sampson_sq(f, &pa, pb) <= limit)
            .map(|&(b, _)| (kind.distance(&da[a], &db[b]), b))
            .collect();
        found.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
        let Some(&(distance, b)) = found.first() else {
            continue;
        };
        let at = vb.keypoints[b].pt();
        let next = found[1..]
            .iter()
            .find(|(_, other)| (vb.keypoints[*other].pt() - at).norm() > SAME_CORNER_PX);
        if distance > furthest || next.is_some_and(|(d, _)| distance >= GUIDED_RATIO * d) {
            continue;
        }
        if best_for_b[b].is_none_or(|(d, _)| distance < d) {
            best_for_b[b] = Some((distance, a));
        }
    }
    matches.extend(
        best_for_b
            .iter()
            .enumerate()
            .filter_map(|(b, best)| best.map(|(_, a)| (a, b))),
    );
}

/// Deterministic RANSAC seed for a view pair.
fn pair_seed(a: usize, b: usize) -> u64 {
    (a as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add((b as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f))
}

fn transfer_error(model: &Matrix3<f64>, source: Point2<f64>, target: Point2<f64>) -> f64 {
    let predicted = model * Vector3::new(source.x, source.y, 1.0);
    if !predicted.iter().all(|value| value.is_finite()) || predicted[2].abs() <= 1e-12 {
        return f64::INFINITY;
    }
    let residual = Vector3::new(
        predicted[0] / predicted[2] - target.x,
        predicted[1] / predicted[2] - target.y,
        0.0,
    );
    residual.norm_squared()
}

/// Calculate the normalized essential score on calibrated pixel correspondences.
fn essential_model_score(
    essential: &Matrix3<f64>,
    points_a: &[Point2<f64>],
    points_b: &[Point2<f64>],
    intrinsics: &CameraIntrinsics,
    threshold_px: f64,
) -> f64 {
    let k_inv = intrinsics.inverse_matrix();
    let focal = 0.5 * (intrinsics.fx + intrinsics.fy).max(1e-12);
    let threshold = threshold_px / focal;
    if points_a.len() != points_b.len() || points_a.is_empty() {
        return 0.0;
    }
    let normalize = |point: Point2<f64>| {
        let p = k_inv * Vector3::new(point.x, point.y, 1.0);
        Point2::new(p[0] / p[2], p[1] / p[2])
    };
    let threshold_sq = threshold * threshold;
    let mut score = 0.0;
    for (a, b) in points_a.iter().zip(points_b.iter()) {
        let a = normalize(*a);
        let b = normalize(*b);
        let error = sampson_sq(essential, &a, &b);
        if error <= threshold_sq {
            score += 1.0 - error / threshold_sq;
        }
    }
    (score / points_a.len() as f64).clamp(0.0, 1.0)
}

/// Calculate the normalized homography score on pixel correspondences.
fn normalized_homography_score(
    model: &Matrix3<f64>,
    points_a: &[Point2<f64>],
    points_b: &[Point2<f64>],
    threshold_px: f64,
) -> f64 {
    if points_a.len() != points_b.len() || points_a.is_empty() {
        return 0.0;
    }
    let Some(inverse) = model.try_inverse() else {
        return 0.0;
    };
    let threshold_sq = threshold_px * threshold_px;
    if threshold_sq <= 0.0 || !threshold_sq.is_finite() {
        return 0.0;
    }
    let mut score = 0.0;
    for (a, b) in points_a.iter().zip(points_b.iter()) {
        let forward = transfer_error(model, *a, *b);
        let backward = transfer_error(&inverse, *b, *a);
        let error = 0.5 * (forward + backward);
        if error <= threshold_sq {
            score += 1.0 - error / threshold_sq;
        }
    }
    (score / points_a.len() as f64).clamp(0.0, 1.0)
}

/// Sampson distance, squared, of a correspondonce under `f`.
fn sampson_sq(f: &Matrix3<f64>, p1: &Point2<f64>, p2: &Point2<f64>) -> f64 {
    let x1 = Vector3::new(p1.x, p1.y, 1.0);
    let x2 = Vector3::new(p2.x, p2.y, 1.0);
    let fx1 = f * x1;
    let ftx2 = f.transpose() * x2;
    let numerator = x2.dot(&fx1);
    let denominator = fx1[0] * fx1[0] + fx1[1] * fx1[1] + ftx2[0] * ftx2[0] + ftx2[1] * ftx2[1];
    if denominator <= 1e-18 {
        f64::INFINITY
    } else {
        numerator * numerator / denominator
    }
}

// ---------------------------------------------------------------------------
// Tracks
// ---------------------------------------------------------------------------

/// Disjoint-set (union-find) with union by rank and path compression.
struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, x: usize) -> usize {
        let mut root = x;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        let mut current = x;
        while self.parent[current] != root {
            let next = self.parent[current];
            self.parent[current] = root;
            current = next;
        }
        root
    }

    fn union(&mut self, a: usize, b: usize) {
        let (mut ra, mut rb) = (self.find(a), self.find(b));
        if ra == rb {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb] = ra;
        if self.rank[ra] == self.rank[rb] {
            self.rank[ra] += 1;
        }
    }
}

/// Merge verified correspondences into tracks of `(view, keypoint)` observations.
///
/// Node id for `(view, keypoint)` is `offset[view] + keypoint`. Nodes are scanned
/// in ascending id order, so a track is created when its smallest node is first
/// seen and its observations come out ascending by view. Tracks with fewer than
/// two observations are dropped (they cannot be triangulated).
fn build_tracks(views: &[View], verified: &[VerifiedPair]) -> Vec<Vec<(usize, usize)>> {
    let total: usize = views.iter().map(View::len).sum();
    if total == 0 || verified.is_empty() {
        return Vec::new();
    }

    let mut offset = Vec::with_capacity(views.len() + 1);
    offset.push(0usize);
    for view in views {
        offset.push(offset[offset.len() - 1] + view.len());
    }

    let mut node_view = vec![0usize; total];
    let mut node_keypoint = vec![0usize; total];
    for (view_index, view) in views.iter().enumerate() {
        for keypoint in 0..view.len() {
            node_view[offset[view_index] + keypoint] = view_index;
            node_keypoint[offset[view_index] + keypoint] = keypoint;
        }
    }

    let mut uf = UnionFind::new(total);
    for pair in verified {
        for &(ka, kb) in &pair.inliers {
            uf.union(offset[pair.a] + ka, offset[pair.b] + kb);
        }
    }

    let mut track_of_root = vec![usize::MAX; total];
    let mut tracks: Vec<Vec<(usize, usize)>> = Vec::new();
    for node in 0..total {
        let root = uf.find(node);
        let track = if track_of_root[root] == usize::MAX {
            track_of_root[root] = tracks.len();
            tracks.push(Vec::new());
            tracks.len() - 1
        } else {
            track_of_root[root]
        };
        let view = node_view[node];
        // Nodes are visited in ascending order, so the first node of each view in
        // this track has the lowest keypoint index; later ones collapse into it.
        if tracks[track].last().map(|&(v, _)| v) == Some(view) {
            continue;
        }
        tracks[track].push((view, node_keypoint[node]));
    }

    tracks.retain(|track| track.len() >= 2);
    tracks
}

// ---------------------------------------------------------------------------
// Seed selection and initialization
// ---------------------------------------------------------------------------

/// The chosen seed pair and the recovered relative pose.
#[derive(Debug, Clone, Copy)]
struct SeedChoice {
    a: usize,
    b: usize,
    /// World-to-camera pose of `b` with the world frame set to camera `a`.
    pose_b: Pose,
    /// Points that triangulate well, each counted by its parallax up to
    /// [`SEED_PARALLAX_DEG`].
    score: f64,
}

/// Parallax at which a point says all it can about a seed pair, in degrees. With less,
/// the baseline is known less well in proportion.
const SEED_PARALLAX_DEG: f64 = 10.0;

/// Rank the verified pairs as seed candidates, best first.
///
/// Every verified pair with a relative pose and at least `min_seed_inliers`
/// inliers is scored by how
/// many of its correspondences triangulate into a finite point that is in front
/// of both cameras, has at least `min_parallax_deg` parallax and reprojects
/// within `max_reproj_px` in both. Candidates are ranked by that score.
///
/// Ranking by *matches* would be a trap here: the pairs with the most inliers are
/// the near-duplicate pairs with the smallest baseline, and those are exactly the
/// pairs whose essential-matrix decomposition is worst conditioned, because the
/// translation direction is only observable through parallax. Ranking by cleanly
/// triangulating geometry prefers pairs with real baseline. Candidates scoring at
/// least `min_seed_points` come first; if none reaches that bar the rest are
/// returned anyway, so the caller can decide. Planar pairs come after all others:
/// their pose rests on the homography alone.
///
/// Even so, the score is measured *in the candidate's own gauge*, so a wrong
/// relative pose can look self-consistent. That is why
/// [`map_views`] runs the full incremental registration for several candidates
/// and keeps the one that explains most.
fn seed_candidates(
    verified: &[VerifiedPair],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> (Vec<SeedChoice>, Vec<(usize, usize, usize)>) {
    let mut scored: Vec<(usize, SeedChoice)> = Vec::new();
    let mut diagnostics: Vec<(usize, usize, usize)> = Vec::new();
    let mut forced: Option<SeedChoice> = None;
    let requested = config.seed_pair.map(|(a, b)| (a.min(b), a.max(b)));
    for pair in verified {
        if pair.inliers.len() < config.min_seed_inliers {
            continue;
        }
        let Some((good, choice)) = seed_from_pair(pair, views, intrinsics, config) else {
            continue;
        };
        diagnostics.push((pair.a, pair.b, good));
        if requested == Some((pair.a, pair.b)) {
            forced = Some(choice);
        }
        if good > 0 {
            scored.push((good, choice));
        }
    }

    // A forced seed may be a pair below `min_seed_inliers`; build it anyway.
    if let Some(requested) = requested
        && forced.is_none()
        && let Some(pair) = verified
            .iter()
            .find(|pair| (pair.a, pair.b) == requested && pair.inliers.len() >= 8)
        && let Some((good, choice)) = seed_from_pair(pair, views, intrinsics, config)
    {
        diagnostics.push((pair.a, pair.b, good));
        forced = Some(choice);
    }

    let qualified: Vec<(usize, SeedChoice)> = scored
        .iter()
        .filter(|(good, _)| *good >= config.min_seed_points)
        .copied()
        .collect();
    let mut chosen = if qualified.is_empty() {
        scored
    } else {
        qualified
    };

    // Planar pairs last. Demoting them instead of dropping them matters: on a
    // shallow capture of a largely planar scene there may be no other pair —
    // measured on ETH3D courtyard, 13 of 13 verified pairs were flagged planar,
    // and excluding them left a 6-view map out of 23.
    let planar: std::collections::HashSet<(usize, usize)> = verified
        .iter()
        .filter(|pair| pair.model.planar)
        .map(|pair| (pair.a, pair.b))
        .collect();
    // Best first; then the tightest pair, then the lowest view indices, so that the
    // choice stays deterministic.
    chosen.sort_by(|(_, left), (_, right)| {
        let is_planar = |choice: &SeedChoice| planar.contains(&(choice.a, choice.b));
        is_planar(left)
            .cmp(&is_planar(right))
            .then_with(|| right.score.total_cmp(&left.score))
            .then_with(|| (left.b - left.a).cmp(&(right.b - right.a)))
            .then_with(|| left.a.cmp(&right.a))
    });
    let mut ordered: Vec<SeedChoice> = chosen.into_iter().map(|(_, choice)| choice).collect();

    if let Some(forced) = forced {
        // Put the requested seed first and drop the duplicate.
        ordered.retain(|choice| (choice.a, choice.b) != (forced.a, forced.b));
        ordered.insert(0, forced);
    }

    (ordered, diagnostics)
}

/// Score one verified pair as a seed, or `None` when it has no relative pose.
///
/// The score is the number of correspondences that triangulate into a finite
/// point in front of both cameras, with at least `min_parallax_deg` parallax and
/// at most `max_reproj_px` reprojection error in both. The score is measured *in
/// the pair's own gauge*, so a wrong relative pose can still score highly; see
/// [`map_views`].
fn seed_from_pair(
    pair: &VerifiedPair,
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> Option<(usize, SeedChoice)> {
    let pose_b = pair.pose_b?;
    let identity = Pose::identity();
    let projection_a = projection_matrix(&identity, intrinsics);
    let centre_a = identity.inverse().translation;

    let va = &views[pair.a];
    let vb = &views[pair.b];
    let points_a: Vec<Point2<f64>> = pair
        .inliers
        .iter()
        .map(|&(ka, _)| va.keypoints[ka].pt())
        .collect();
    let points_b: Vec<Point2<f64>> = pair
        .inliers
        .iter()
        .map(|&(_, kb)| vb.keypoints[kb].pt())
        .collect();

    let projection_b = projection_matrix(&pose_b, intrinsics);
    let centre_b = pose_b.inverse().translation;
    let triangulated =
        triangulate_points(&projection_a, &projection_b, &points_a, &points_b).ok()?;

    let mut good = 0usize;
    let mut score = 0.0;
    for (i, point) in triangulated.iter().enumerate() {
        if !point_is_finite(point) || point.z <= 0.0 {
            continue;
        }
        let in_b = pose_b.rotation * point.coords + pose_b.translation;
        if in_b[2] <= 0.0 {
            continue;
        }
        let parallax = parallax_deg(point, &centre_a, &centre_b);
        if parallax < config.min_parallax_deg {
            continue;
        }
        let reprojected_a = intrinsics.project(point);
        let reprojected_b = intrinsics.project(&Point3::from(in_b));
        let error_a = (reprojected_a - points_a[i]).norm();
        let error_b = (reprojected_b - points_b[i]).norm();
        if error_a <= config.max_reproj_px && error_b <= config.max_reproj_px {
            good += 1;
            score += (parallax / SEED_PARALLAX_DEG).min(1.0);
        }
    }

    Some((
        good,
        SeedChoice {
            a: pair.a,
            b: pair.b,
            pose_b,
            score,
        },
    ))
}

// ---------------------------------------------------------------------------
// Triangulation
// ---------------------------------------------------------------------------

/// A view that could be registered.
struct Placement {
    pose: Pose,
    /// Inliers among the correspondences PnP was given.
    inliers: usize,
    /// `(landmark, keypoint)` pairs that agree with the pose.
    placed: Vec<(usize, usize)>,
    /// How far the pose can be relied on, see [`confidence`].
    confidence: f64,
}

/// Find the pose of `view` from its correspondences with the map and its pairs with
/// registered views, or say why there is none and how many inliers there were.
fn place_view(
    est: &Est,
    view: usize,
    entries: &[(usize, usize)],
    verified: &[VerifiedPair],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> std::result::Result<Placement, (RegistrationFailure, usize)> {
    let partners = partners_of(est, view, verified, views, intrinsics);
    let limits = limits(intrinsics, config);
    let judged = |mut placement: Placement| {
        placement.confidence =
            confidence(est, &placement.pose, &placement.placed, &partners, limits);
        placement
    };
    let by_landmarks =
        place_by_landmarks(est, view, entries, views, intrinsics, config).map(judged);
    let clear = |p: &Placement| p.confidence >= SOLID_CONFIDENCE;
    let by_pairs = match by_landmarks.as_ref().is_ok_and(clear) {
        true => None,
        false => place_by_pairs(est, view, entries, &partners, views, intrinsics, config),
    };
    let placement = match (by_landmarks, by_pairs.map(judged)) {
        (Ok(a), Some(b)) if b.confidence > a.confidence => b,
        (Err(_), Some(b)) => b,
        (by_landmarks, _) => by_landmarks?,
    };
    // One that only turned between the images is no partner, but links the view to the map.
    let registered = |v: usize| est.cam_of_view[v].is_some();
    let linked = verified
        .iter()
        .any(|p| (p.a == view && registered(p.b)) || (p.b == view && registered(p.a)));
    let needed = if linked {
        MIN_CONFIDENCE
    } else {
        MIN_UNLINKED_CONFIDENCE
    };
    if placement.confidence < needed {
        return Err((RegistrationFailure::TooFewInliers, placement.inliers));
    }
    Ok(placement)
}

/// Find the pose of `view` from its correspondences with the map alone.
fn place_by_landmarks(
    est: &Est,
    view: usize,
    entries: &[(usize, usize)],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> std::result::Result<Placement, (RegistrationFailure, usize)> {
    if entries.len() < config.min_pnp_correspondences {
        return Err((RegistrationFailure::InsufficientCorrespondences, 0));
    }
    let object: Vec<Point3<f64>> = entries.iter().map(|&(p, _)| est.points[p]).collect();
    let image: Vec<Point2<f64>> = entries
        .iter()
        .map(|&(_, kp)| views[view].keypoints[kp].pt())
        .collect();
    let (pose, flags) = solve_pnp_ransac(
        &object,
        &image,
        intrinsics,
        None,
        config.pnp_ransac_threshold_px,
        pnp_samples(least_inliers(entries.len(), config), entries.len(), config),
    )
    .map_err(|_| (RegistrationFailure::PnpEstimationFailed, 0))?;
    let placed: Vec<(usize, usize)> = entries
        .iter()
        .zip(flags)
        .filter_map(|(&entry, ok)| ok.then_some(entry))
        .collect();
    let inliers = placed.len();
    // Both gates are needed. Measured on TUM fr1_desk: relaxing this to an absolute
    // inlier count alone (COLMAP-style) registered one more view, but that view's pose
    // was wrong (12 inliers of 73). The ratio is what rejects a confident-looking pose
    // built from mostly wrong correspondences.
    if inliers < least_inliers(entries.len(), config) || !pose_is_finite(&pose) {
        return Err((RegistrationFailure::TooFewInliers, inliers));
    }
    let (pose, placed) = guided_registration(est, view, pose, placed, views, intrinsics, config);
    Ok(Placement {
        pose,
        inliers,
        placed,
        confidence: 0.0,
    })
}

/// Inliers among `n` correspondences that a pose needs to be taken.
fn least_inliers(n: usize, config: &MapperConfig) -> usize {
    let share = (config.min_pnp_inlier_ratio * n as f64).ceil() as usize;
    share.max(config.min_pnp_inliers)
}

/// Samples that find a pose with at least `wanted` inliers among `n` correspondences, if
/// there is one, with room for noise. What is found after more of them would not be taken.
fn pnp_samples(wanted: usize, n: usize, config: &MapperConfig) -> usize {
    let clean = (wanted as f64 / n.max(1) as f64).min(1.0).powi(3);
    // Infinitely many for none.
    let needed = 10.0 * (1e-4_f64).ln() / (-clean).ln_1p();
    config.pnp_ransac_iters.min(needed.ceil() as usize)
}

/// How well the placed landmarks determine the pose of a view: their number, each
/// counted by the parallax it was triangulated with up to [`SUPPORT_PARALLAX_DEG`].
fn support(est: &Est, placed: &[(usize, usize)]) -> f64 {
    let centres: Vec<Vector3<f64>> = est.poses.iter().map(|p| p.inverse().translation).collect();
    placed
        .iter()
        .map(|&(landmark, _)| {
            let seen: Vec<&Vector3<f64>> = est.point_obs[landmark]
                .iter()
                .filter_map(|&(view, _)| Some(&centres[est.cam_of_view[view]?]))
                .collect();
            let widest = (1..seen.len())
                .flat_map(|i| (0..i).map(move |j| (i, j)))
                .map(|(i, j)| parallax_deg(&est.points[landmark], seen[i], seen[j]))
                .fold(0.0, f64::max);
            (widest / SUPPORT_PARALLAX_DEG).min(1.0)
        })
        .sum()
}

/// Parallax from which on the depth of a landmark is known well enough to place a view,
/// in degrees.
const SUPPORT_PARALLAX_DEG: f64 = 5.0;

/// Views that are placed at once, unless none of them gets [`SOLID_CONFIDENCE`].
const VIEWS_PER_PASS: usize = 8;

/// Confidence with which a view is registered without looking for a better one.
const SOLID_CONFIDENCE: f64 = 40.0;

/// Confidence that a pose needs. Below it, more poses are wrong than right.
const MIN_CONFIDENCE: f64 = 4.0;

/// Confidence that a pose needs if the view has no verified pair with a registered view:
/// what 30 landmarks give. Fewer can agree on a pose that is quite wrong, and all that is
/// registered next to such a view is wrong too.
const MIN_UNLINKED_CONFIDENCE: f64 = 18.0;

/// Search radii of [`guided_registration`] in pixels: around where a first pose
/// projects a landmark, and once that pose has been improved.
const GUIDED_RADII_PX: [f64; 2] = [20.0, 6.0];

/// Looks for landmarks in a view whose pose is roughly known.
///
/// Matching by descriptor alone needs a match to be much better than the next best in
/// the whole image, which few are after a fast turn. Near the place where the pose
/// projects a landmark there are only a handful of keypoints to choose from.
struct LandmarkSearch<'a> {
    est: &'a Est,
    views: &'a [View],
    view: usize,
    /// The landmarks of the views that see the same as this one.
    candidates: Vec<usize>,
    /// Descriptor distance up to which a match is taken for right.
    furthest: f32,
}

impl<'a> LandmarkSearch<'a> {
    /// `placed` are `(landmark, keypoint)` pairs that are known to be right. Without any
    /// there is nothing to go by.
    fn new(
        est: &'a Est,
        view: usize,
        placed: &[(usize, usize)],
        views: &'a [View],
    ) -> Option<Self> {
        let mut search = Self {
            est,
            views,
            view,
            candidates: Vec::new(),
            furthest: 0.0,
        };
        // What a right match looks like here, whatever kind of descriptor it is.
        let mut known: Vec<f32> = placed
            .iter()
            .filter_map(|&(l, k)| search.distance(l, k))
            .collect();
        if known.is_empty() {
            return None;
        }
        known.sort_by(f32::total_cmp);
        search.furthest = known[(known.len() - 1) * 9 / 10];

        // Any landmarks of other views could be hidden behind what is in front of the
        // camera.
        let mut near = vec![false; views.len()];
        for &(landmark, _) in placed {
            for &(view, _) in &est.point_obs[landmark] {
                near[view] = true;
            }
        }
        search.candidates = (0..est.points.len())
            .filter(|&l| est.point_obs[l].iter().any(|&(view, _)| near[view]))
            .collect();
        Some(search)
    }

    /// Descriptor distance of a keypoint from the landmark as any registered view saw it.
    fn distance(&self, landmark: usize, keypoint: usize) -> Option<f32> {
        let query = &self.views[self.view];
        let kind = DescriptorKind::of(&query.descriptors).match_type();
        let descriptor =
            |view: usize, keypoint: usize| self.views[view].descriptors.descriptors.get(keypoint);
        let query = descriptor(self.view, keypoint)?;
        self.est.point_obs[landmark]
            .iter()
            .filter_map(|&(view, keypoint)| Some(kind.distance(descriptor(view, keypoint)?, query)))
            .min_by(f32::total_cmp)
    }

    /// The `(landmark, keypoint)` pairs within `radius` pixels of where `pose` projects
    /// the landmark.
    fn near(&self, pose: &Pose, radius: f64, intrinsics: &CameraIntrinsics) -> Vec<(usize, usize)> {
        let query = &self.views[self.view];
        let bin = |p: &Point2<f64>| ((p.x / radius).floor() as i32, (p.y / radius).floor() as i32);
        let mut bins: std::collections::HashMap<(i32, i32), Vec<usize>> =
            std::collections::HashMap::new();
        for (keypoint, at) in query.keypoints.iter().enumerate() {
            bins.entry(bin(&at.pt())).or_default().push(keypoint);
        }
        // The closest landmark keeps the keypoint.
        let mut taken: std::collections::BTreeMap<usize, (f32, usize)> =
            std::collections::BTreeMap::new();
        for &landmark in &self.candidates {
            let Some(at) = project_world(pose, intrinsics, &self.est.points[landmark]) else {
                continue;
            };
            let (x, y) = bin(&at);
            let around = (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dx, dy)));
            let closest = around
                .filter_map(|(dx, dy)| bins.get(&(x.saturating_add(dx), y.saturating_add(dy))))
                .flatten()
                .filter(|&&k| (query.keypoints[k].pt() - at).norm() <= radius)
                .filter_map(|&k| Some((self.distance(landmark, k)?, k)))
                .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            if let Some((d, keypoint)) = closest.filter(|(d, _)| *d <= self.furthest) {
                let slot = taken.entry(keypoint).or_insert((d, landmark));
                if d < slot.0 {
                    *slot = (d, landmark);
                }
            }
        }
        taken.iter().map(|(&k, &(_, l))| (l, k)).collect()
    }
}

/// Look for more landmarks in a view whose pose is roughly known, and improve the pose
/// with them. Returns the pose and the `(landmark, keypoint)` pairs that agree with it.
fn guided_registration(
    est: &Est,
    view: usize,
    pose: Pose,
    placed: Vec<(usize, usize)>,
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> (Pose, Vec<(usize, usize)>) {
    let Some(search) = LandmarkSearch::new(est, view, &placed, views) else {
        return (pose, placed);
    };
    let mut best = (pose, placed);
    for radius in GUIDED_RADII_PX {
        let pairs = search.near(&best.0, radius, intrinsics);
        let object: Vec<Point3<f64>> = pairs.iter().map(|&(l, _)| est.points[l]).collect();
        let image: Vec<Point2<f64>> = pairs
            .iter()
            .map(|&(_, k)| views[view].keypoints[k].pt())
            .collect();
        let Ok((pose, inliers)) = solve_pnp_ransac(
            &object,
            &image,
            intrinsics,
            None,
            config.pnp_ransac_threshold_px,
            pnp_samples(best.1.len(), pairs.len(), config),
        ) else {
            break;
        };
        let agree: Vec<(usize, usize)> = pairs
            .into_iter()
            .zip(inliers)
            .filter_map(|(pair, ok)| ok.then_some(pair))
            .collect();
        if agree.len() < best.1.len() || !pose_is_finite(&pose) {
            break;
        }
        best = (pose, agree);
    }
    best
}

/// Put the keypoints of `view` that PnP placed on the tracks of their landmarks.
/// Those found by descriptor alone are on none yet, and the view would otherwise
/// stand in the map without anything to hold it.
fn attach_matches(est: &mut Est, view: usize, placed: &[(usize, usize)]) {
    let mut taken: std::collections::HashSet<usize> = est
        .track_obs
        .iter()
        .flatten()
        .filter(|(v, _)| *v == view)
        .map(|&(_, keypoint)| keypoint)
        .collect();
    for &(landmark, keypoint) in placed {
        let track = &mut est.track_obs[est.point_tracks[landmark]];
        let at = track.partition_point(|&(other, _)| other < view);
        let has_view = track.get(at).is_some_and(|&(other, _)| other == view);
        if !has_view && taken.insert(keypoint) {
            track.insert(at, (view, keypoint));
        }
    }
}

/// Add the observations a newly registered view contributes to the track graph.
///
/// Tracks are built once, from the verified pairs known at seed time. A view
/// registered later therefore brings none of its own tracks with it, and the
/// map cannot grow past the seed's pair graph. This walks the verified pairs
/// incident on `view` and, for each inlier match, attaches the partner
/// observation to the track that already holds this one (creating a track when
/// the partner has none yet).
fn extend_tracks_for_view(
    est: &mut Est,
    view: usize,
    verified: &[VerifiedPair],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) {
    let mut owner = track_owners(est);
    for pair in verified.iter().filter(|p| p.a == view || p.b == view) {
        for &(ka, kb) in &pair.inliers {
            // A track created here has no 3D point yet; `triangulate_new_tracks`
            // fills the per-landmark vectors in when it reaches two registered
            // views, which keeps them parallel to `points`.
            fuse_observation(
                est,
                &mut owner,
                (pair.a, ka),
                (pair.b, kb),
                views,
                intrinsics,
                config.max_reproj_px,
            );
        }
    }
    retire_landmarks(est);
}

/// Triangulate every track that has no 3D point yet and at least two registered
/// observations. Returns how many points were added.
fn triangulate_new_tracks(
    est: &mut Est,
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> usize {
    let mut added = 0usize;
    for track in 0..est.track_obs.len() {
        if est.track_point[track].is_some() {
            continue;
        }
        let registered: Vec<(usize, usize)> = est.track_obs[track]
            .iter()
            .copied()
            .filter(|&(view, _)| est.cam_of_view[view].is_some())
            .collect();
        if registered.len() < 2 {
            continue;
        }
        let Some((point, survivors)) =
            triangulate_track(&registered, est, views, intrinsics, config)
        else {
            continue;
        };

        let landmark = est.points.len();
        est.points.push(point);
        est.point_obs.push(survivors);
        est.point_tracks.push(track);
        est.track_point[track] = Some(landmark);
        added += 1;
    }
    added
}

/// Give every landmark the sightings of its track that agree with it, returning how
/// many were added.
///
/// The landmark stays where it is, for the next adjustment to move. Triangulating it
/// anew from two of its views, as this once did after every registration, throws the
/// adjustment by all of them away.
fn add_sightings(
    est: &mut Est,
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> usize {
    let mut added = 0;
    for landmark in 0..est.points.len() {
        let track = &est.track_obs[est.point_tracks[landmark]];
        if track.len() == est.point_obs[landmark].len() {
            continue;
        }
        for &(view, keypoint) in track {
            let seen = &mut est.point_obs[landmark];
            let at = seen.partition_point(|&(other, _)| other < view);
            if seen.get(at).is_some_and(|&(other, _)| other == view) {
                continue;
            }
            let Some(camera) = est.cam_of_view[view] else {
                continue;
            };
            let observed = views[view].keypoints[keypoint].pt();
            let agrees = project_world(&est.poses[camera], intrinsics, &est.points[landmark])
                .is_some_and(|p| (p - observed).norm() <= config.max_reproj_px);
            if agrees {
                seen.insert(at, (view, keypoint));
                added += 1;
            }
        }
    }
    added
}

/// Triangulate one track from a set of its registered observations.
///
/// The point is triangulated from the two registered views whose camera centres
/// are farthest apart (ties keep the earliest pair, because the scan order is
/// deterministic), then projected into every registered view of the track.
/// Observations that lie behind their camera or reproject more than
/// `max_reproj_px` away are dropped; a track needs at least two survivors to
/// yield a point.
fn triangulate_track(
    registered: &[(usize, usize)],
    est: &Est,
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> Option<(Point3<f64>, Vec<(usize, usize)>)> {
    if registered.len() < 2 {
        return None;
    }

    // Widest-baseline pair among the registered observations.
    let mut best_pair = (0usize, 1usize);
    let mut best_baseline = -1.0f64;
    for p in 0..registered.len() {
        let Some(centre_p) = est
            .pose_of(registered[p].0)
            .map(|pose| pose.inverse().translation)
        else {
            continue;
        };
        for q in p + 1..registered.len() {
            let Some(centre_q) = est
                .pose_of(registered[q].0)
                .map(|pose| pose.inverse().translation)
            else {
                continue;
            };
            let baseline = (centre_p - centre_q).norm();
            if baseline > best_baseline {
                best_baseline = baseline;
                best_pair = (p, q);
            }
        }
    }

    let (fa, ka) = registered[best_pair.0];
    let (fb, kb) = registered[best_pair.1];
    let pose_a = est.pose_of(fa)?;
    let pose_b = est.pose_of(fb)?;
    let projection_a = projection_matrix(&pose_a, intrinsics);
    let projection_b = projection_matrix(&pose_b, intrinsics);
    let point_a = views[fa].keypoints[ka].pt();
    let point_b = views[fb].keypoints[kb].pt();

    let triangulated =
        triangulate_points(&projection_a, &projection_b, &[point_a], &[point_b]).ok()?;
    let point = *triangulated.first()?;
    // Cheirality in camera A's frame. Testing `point.z` checked depth in the
    // *world* (= seed camera) frame, so once the trajectory turned more than
    // ~90 deg from the seed no point behind the seed's image plane was ever
    // triangulated: a 36-view orbit registered 19 views.
    let depth_in_a = pose_a.rotation * point.coords + pose_a.translation;
    if !point_is_finite(&point) || depth_in_a[2] <= 0.0 {
        return None;
    }
    let depth_in_b = pose_b.rotation * point.coords + pose_b.translation;
    if depth_in_b[2] <= 0.0 {
        return None;
    }
    let centre_a = pose_a.inverse().translation;
    let centre_b = pose_b.inverse().translation;
    if parallax_deg(&point, &centre_a, &centre_b) < config.min_parallax_deg {
        return None;
    }

    let mut survivors: Vec<(usize, usize)> = Vec::with_capacity(registered.len());
    for &(view, keypoint) in registered {
        let Some(pose) = est.pose_of(view) else {
            continue;
        };
        let Some(reprojected) = project_world(&pose, intrinsics, &point) else {
            continue;
        };
        let observed = views[view].keypoints[keypoint].pt();
        if (reprojected - observed).norm() <= config.max_reproj_px {
            survivors.push((view, keypoint));
        }
    }
    if survivors.len() < 2 {
        return None;
    }

    Some((point, survivors))
}

// ---------------------------------------------------------------------------
// Refinement
// ---------------------------------------------------------------------------

/// The deterministic camera and landmark subset used for local BA.
///
/// The indices refer to the mapper's `Est`, rather than to a sub-state. Keeping
/// those indices makes the writeback boundary explicit: cameras and landmarks
/// omitted here are never assigned to by local refinement.
struct LocalBaProblem {
    /// The new camera first, followed by its selected co-visible neighbours.
    cameras: Vec<usize>,
    /// Original `Est::points` indices observed by at least one selected camera.
    landmarks: Vec<usize>,
}

/// Construct the local BA problem for a newly registered view.
///
/// A co-visible camera shares at least `local_ba_min_overlap` surviving
/// landmarks with the new camera. Candidates are sorted by shared-landmark count
/// descending and camera index ascending, then the first
/// `local_ba_window - 1` are selected. All collections are vectors in
/// registration/landmark order, so selection does not depend on hash-map
/// iteration.
fn local_ba_problem(est: &Est, new_view: usize, config: &MapperConfig) -> Option<LocalBaProblem> {
    if config.local_ba_window < 2 {
        return None;
    }
    let new_camera = est.cam_of_view.get(new_view).copied().flatten()?;

    // Repeated observation pairs cannot occur in a valid track, so the inner loop
    // stays linear and follows fixed landmark/camera order.
    let mut shared_counts = vec![0usize; est.poses.len()];
    for observations in &est.point_obs {
        let mut shares_new = false;
        for &(view, _) in observations {
            let camera = est.cam_of_view[view]?;
            if camera == new_camera {
                shares_new = true;
            }
        }
        if !shares_new {
            continue;
        }
        for &(view, _) in observations {
            let camera = est.cam_of_view[view]?;
            if camera != new_camera {
                shared_counts[camera] += 1;
            }
        }
    }

    let mut neighbours: Vec<(usize, usize)> = shared_counts
        .iter()
        .enumerate()
        .filter_map(|(camera, &count)| {
            (count > 0 && camera != new_camera && count >= config.local_ba_min_overlap)
                .then_some((count, camera))
        })
        .collect();
    neighbours.sort_by(|left, right| right.0.cmp(&left.0).then(left.1.cmp(&right.1)));

    let mut cameras = Vec::with_capacity(config.local_ba_window.min(est.poses.len()));
    cameras.push(new_camera);
    cameras.extend(
        neighbours
            .into_iter()
            .take(config.local_ba_window - 1)
            .map(|(_, camera)| camera),
    );
    if cameras.len() < 2 {
        return None;
    }

    let mut camera_to_local = vec![None; est.poses.len()];
    for (local, &camera) in cameras.iter().enumerate() {
        camera_to_local[camera] = Some(local);
    }
    // Landmarks visible to the selected cameras, ranked by how many of those
    // cameras observe each one. Without a cap this set grows with the whole map,
    // so a "local" solve became progressively more expensive as the
    // reconstruction grew (measured: 400 points at the start of a 60-view run,
    // 841 by the end, 79 ms -> 174 ms per call, ~90 calls). A local bundle
    // adjustment is meant to be local: the landmarks that anchor the new view
    // to its neighbours are the ones the adjustment is for. Ties are broken by
    // ascending landmark index so the selection is deterministic.
    let mut ranked: Vec<(usize, usize)> = est
        .point_obs
        .iter()
        .enumerate()
        .filter_map(|(landmark, observations)| {
            let count = observations
                .iter()
                .filter(|&&(view, _)| {
                    est.cam_of_view
                        .get(view)
                        .copied()
                        .flatten()
                        .is_some_and(|camera| camera_to_local[camera].is_some())
                })
                .count();
            (count > 0).then_some((count, landmark))
        })
        .collect();
    ranked.sort_by(|left, right| right.0.cmp(&left.0).then(left.1.cmp(&right.1)));
    let landmarks: Vec<usize> = ranked
        .into_iter()
        .take(config.local_ba_max_points)
        .map(|(_, landmark)| landmark)
        .collect();

    (!landmarks.is_empty()).then_some(LocalBaProblem { cameras, landmarks })
}

/// Refine the local BA problem for `new_view` and write back only its subset.
///
/// The cameras outside the window that see its landmarks take part with their poses
/// held fixed. Without them nothing would tell a window that is too large, or a
/// little beside the rest of the map, from a right one.
fn refine_local(
    est: &mut Est,
    new_view: usize,
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> bool {
    let Some(problem) = local_ba_problem(est, new_view, config) else {
        return false;
    };
    let mut free = vec![false; est.poses.len()];
    for &camera in &problem.cameras {
        free[camera] = true;
    }
    adjust(
        est,
        &mut free,
        &problem.landmarks,
        views,
        intrinsics,
        config,
    )
}

/// Bundle adjustment of the whole map, except for the first camera, which is the
/// origin.
fn refine(
    est: &mut Est,
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> bool {
    if est.poses.len() < 2 || est.points.is_empty() {
        return false;
    }
    let mut free = vec![true; est.poses.len()];
    let landmarks: Vec<usize> = (0..est.points.len()).collect();
    adjust(est, &mut free, &landmarks, views, intrinsics, config)
}

/// Huber's threshold of the adjustments, in pixels: observations further off than
/// that lose influence.
const HUBER_PX: f64 = 1.5;

/// Weight of the observations of a landmark that only two views see. Any keypoint near
/// the epipolar line gives such a landmark a place, so a wrong match is not found out,
/// and many of them bend the map. This small, they follow the cameras, and only move
/// one that nothing else holds.
const TWO_VIEW_WEIGHT: f64 = 1e-3;

/// Adjust the `free` cameras and `landmarks` to all observations of these landmarks,
/// then drop the observations that are still more than
/// [`MapperConfig::max_reproj_px`] off, and with them the landmarks that fewer than
/// two views support.
///
/// If no camera that takes part is fixed, the one that was registered first is. The
/// scale is then held by the damping alone.
///
/// Returns `false`, and leaves the map as it was, if the solver fails.
fn adjust(
    est: &mut Est,
    free: &mut [bool],
    landmarks: &[usize],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> bool {
    let mut takes_part = vec![false; est.poses.len()];
    for &landmark in landmarks {
        for &(view, _) in &est.point_obs[landmark] {
            if let Some(camera) = est.cam_of_view[view] {
                takes_part[camera] = true;
            }
        }
    }
    let cameras: Vec<usize> = (0..est.poses.len()).filter(|&c| takes_part[c]).collect();
    let Some(&first) = cameras.first() else {
        return false;
    };
    if cameras.iter().all(|&c| free[c]) {
        free[first] = false;
    }

    let mut problem = BundleProblem::new(*intrinsics);
    let mut slot = vec![usize::MAX; est.poses.len()];
    for &camera in &cameras {
        slot[camera] = problem.add_camera(est.poses[camera], !free[camera]);
    }
    for &landmark in landmarks {
        let point = problem.add_point(est.points[landmark]);
        let weight = if est.point_obs[landmark].len() < 3 {
            TWO_VIEW_WEIGHT
        } else {
            1.0
        };
        for &(view, keypoint) in &est.point_obs[landmark] {
            if let Some(camera) = est.cam_of_view[view] {
                let pixel = views[view].keypoints[keypoint].pt();
                problem.add_observation(slot[camera], point, pixel);
                if let Some(added) = problem.observations.last_mut() {
                    added.weight = weight;
                }
            }
        }
    }
    let options = BundleOptions {
        max_iterations: config.ba_max_iterations,
        kernel: if config.ba_robust_kernel {
            RobustKernel::Huber(HUBER_PX)
        } else {
            RobustKernel::None
        },
        ..BundleOptions::default()
    };
    if problem.solve(&options).is_err()
        || !problem.cameras.iter().all(|c| pose_is_finite(&c.pose))
        || !problem.points.iter().all(point_is_finite)
    {
        return false;
    }

    for (&camera, adjusted) in cameras.iter().zip(&problem.cameras) {
        if free[camera] {
            est.poses[camera] = adjusted.pose;
        }
    }
    for (&landmark, point) in landmarks.iter().zip(&problem.points) {
        est.points[landmark] = *point;
        let cam_of_view = &est.cam_of_view;
        let poses = &est.poses;
        est.point_obs[landmark].retain(|&(view, keypoint)| {
            cam_of_view[view]
                .and_then(|camera| project_world(&poses[camera], intrinsics, point))
                .is_some_and(|at| {
                    (at - views[view].keypoints[keypoint].pt()).norm() <= config.max_reproj_px
                })
        });
    }
    if landmarks.iter().any(|&l| est.point_obs[l].len() < 2) {
        retire_landmarks(est);
    }
    true
}

/// Remove the landmarks that fewer than two views support. Their tracks stay, and
/// may be triangulated again.
fn retire_landmarks(est: &mut Est) {
    let mut kept = 0;
    for landmark in 0..est.points.len() {
        let track = est.point_tracks[landmark];
        if est.point_obs[landmark].len() < 2 {
            est.track_point[track] = None;
            continue;
        }
        est.track_point[track] = Some(kept);
        est.points[kept] = est.points[landmark];
        est.point_tracks[kept] = track;
        est.point_obs.swap(kept, landmark);
        kept += 1;
    }
    est.points.truncate(kept);
    est.point_tracks.truncate(kept);
    est.point_obs.truncate(kept);
}

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------

/// Pixel projection matrix `K * [R | t]` for a world-to-camera pose.
fn projection_matrix(pose_cw: &Pose, intrinsics: &CameraIntrinsics) -> Matrix3x4<f64> {
    let rt = pose_cw.matrix().fixed_view::<3, 4>(0, 0).into_owned();
    intrinsics.matrix() * rt
}

/// Project a world point through a world-to-camera pose, or `None` when it is
/// behind (or exactly on) the image plane.
fn project_world(
    pose_cw: &Pose,
    intrinsics: &CameraIntrinsics,
    point: &Point3<f64>,
) -> Option<Point2<f64>> {
    let camera = pose_cw.rotation * point.coords + pose_cw.translation;
    if camera[2] <= 1e-9 {
        return None;
    }
    Some(intrinsics.project(&Point3::from(camera)))
}

/// Parallax of a triangulated point as seen from two camera centres, in degrees.
fn parallax_deg(point: &Point3<f64>, centre_a: &Vector3<f64>, centre_b: &Vector3<f64>) -> f64 {
    let ray_a = point.coords - centre_a;
    let ray_b = point.coords - centre_b;
    let norm_a = ray_a.norm();
    let norm_b = ray_b.norm();
    if norm_a < 1e-12 || norm_b < 1e-12 {
        return 0.0;
    }
    let cosine = (ray_a.dot(&ray_b) / (norm_a * norm_b)).clamp(-1.0, 1.0);
    cosine.acos().to_degrees()
}

/// Whether every entry of the pose is finite.
fn pose_is_finite(pose: &Pose) -> bool {
    pose.translation.iter().all(|v| v.is_finite())
        && pose.rotation_matrix().iter().all(|v| v.is_finite())
}

/// Whether every coordinate of the point is finite.
fn point_is_finite(point: &Point3<f64>) -> bool {
    point.coords.iter().all(|v| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cv_core::Descriptor;

    /// View 1 shares a word with view 0, view 2 is a wall of one common word.
    /// The common word weighs little, so without normalisation the short vector
    /// of view 2 was nearer to view 0 (L1 distance 5.0) than view 1 (6.1).
    #[test]
    fn retrieval_prefers_a_view_that_shares_words() {
        let view = |words: &[(u8, usize)]| {
            let mut descriptors = Descriptors::new();
            for &(byte, count) in words {
                for _ in 0..count {
                    descriptors.push(Descriptor::new(vec![byte; 32], KeyPoint::new(0.0, 0.0)));
                }
            }
            let keypoints = descriptors.iter().map(|d| d.keypoint).collect();
            View::new(keypoints, descriptors, 640, 480)
        };
        let views = [
            view(&[(0x00, 4)]),
            view(&[(0x00, 1), (0xff, 3)]),
            view(&[(0x0f, 100)]),
        ];
        assert_eq!(retrieval_pairs(&views, 3, 1, 1)[0], (0, 1));
    }

    /// Build a synthetic scene: `n_views` cameras looking at a 3D point cloud,
    /// with each view's "descriptor" being a unique id per 3D point so that the
    /// matcher links the same point across views.
    ///
    /// Returns the views and the ground-truth camera-to-world poses.
    fn synthetic_scene(n_views: usize, n_points: usize) -> (Vec<View>, Vec<Pose>) {
        let intrinsics = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };

        // 3D points in a box in front of the cameras (world == camera 0 frame).
        let points: Vec<Point3<f64>> = (0..n_points)
            .map(|_| Point3::new(next() * 0.8, next() * 0.6, 1.5 + next() * 0.6))
            .collect();

        // Cameras move along +x in small steps, looking roughly forward.
        let mut views = Vec::with_capacity(n_views);
        let mut ground_truth = Vec::with_capacity(n_views);
        for view in 0..n_views {
            let t = 0.02 * view as f64;
            let rotation =
                nalgebra::UnitQuaternion::from_axis_angle(&Vector3::y_axis(), -0.01 * view as f64);
            let pose_wc = Pose::from_quat_translation(rotation, Vector3::new(t, 0.0, 0.0));
            let pose_cw = pose_wc.inverse();

            let mut keypoints = Vec::with_capacity(n_points);
            let mut descriptors = Descriptors::with_capacity(n_points);
            for (id, point) in points.iter().enumerate() {
                let camera = pose_cw.rotation * point.coords + pose_cw.translation;
                if camera[2] <= 1e-6 {
                    continue;
                }
                let projected = intrinsics.project(&Point3::from(camera));
                if projected.x < 0.0
                    || projected.y < 0.0
                    || projected.x >= 640.0
                    || projected.y >= 480.0
                {
                    continue;
                }
                // Descriptor bytes encode the point id, so descriptor distance is
                // zero exactly between observations of the same point.
                let mut data = vec![0u8; 32];
                data[0] = (id & 0xff) as u8;
                data[1] = ((id >> 8) & 0xff) as u8;
                keypoints.push(KeyPoint::new(projected.x, projected.y));
                descriptors.push(Descriptor::new(
                    data,
                    KeyPoint::new(projected.x, projected.y),
                ));
            }
            views.push(View::new(keypoints, descriptors, 640, 480));
            ground_truth.push(pose_wc);
        }
        (views, ground_truth)
    }

    /// Build exact descriptor matches for two fixed cameras. A descriptor stores
    /// its point id, so every point has exactly one zero-distance match in the
    /// other view and there is no random sampling or numerical noise in the test.
    fn exact_views(points: &[Point3<f64>], cameras: &[Pose]) -> Vec<View> {
        let intrinsics = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        cameras
            .iter()
            .map(|pose_cw| {
                let mut keypoints = Vec::with_capacity(points.len());
                let mut descriptors = Descriptors::with_capacity(points.len());
                for (id, point) in points.iter().enumerate() {
                    let camera = pose_cw.rotation * point.coords + pose_cw.translation;
                    assert!(camera[2] > 0.0, "synthetic point is behind its camera");
                    let projected = intrinsics.project(&Point3::from(camera));
                    assert!(
                        (0.0..640.0).contains(&projected.x) && (0.0..480.0).contains(&projected.y),
                        "synthetic point is outside the image: {projected:?}"
                    );
                    keypoints.push(KeyPoint::new(projected.x, projected.y));
                    let mut data = vec![0u8; 32];
                    data[0] = (id & 0xff) as u8;
                    data[1] = ((id >> 8) & 0xff) as u8;
                    descriptors.push(Descriptor::new(
                        data,
                        KeyPoint::new(projected.x, projected.y),
                    ));
                }
                View::new(keypoints, descriptors, 640, 480)
            })
            .collect()
    }

    fn model_selection_config() -> MapperConfig {
        MapperConfig {
            min_pair_matches: 8,
            min_pair_inliers: 8,
            f_ransac_threshold_px: 1.5,
            f_ransac_iters: 500,
            h_ransac_threshold_px: 1.9,
            h_ransac_iters: 500,
            ba_every: 0,
            ba_final: false,
            ..MapperConfig::default()
        }
    }

    #[test]
    fn planar_pair_is_degenerate_but_keeps_track_matches() {
        let intrinsics = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let cameras = [
            Pose::identity(),
            Pose::from_quat_translation(
                nalgebra::UnitQuaternion::identity(),
                Vector3::new(0.30, 0.0, 0.0),
            ),
        ];
        let points: Vec<Point3<f64>> = (0..8)
            .flat_map(|y| {
                (0..8).map(move |x| Point3::new(-1.4 + 0.4 * x as f64, -1.05 + 0.3 * y as f64, 4.0))
            })
            .collect();
        let views = exact_views(&points, &cameras);
        let config = model_selection_config();

        let pair = verify_pair(0, 1, &views, &intrinsics, &config)
            .1
            .expect("the exact planar pair passes verification");
        assert_eq!(pair.model.motion, TwoViewModel::Planar, "{:?}", pair.model);
        assert!(pair.model.planar);
        assert_eq!(pair.model.homography_inliers, points.len());

        // Model selection is seed-only: the same inliers remain in the covisibility
        // graph and can become a multi-view track.
        let tracks = build_tracks(&views, std::slice::from_ref(&pair));
        assert_eq!(tracks.len(), points.len());
        assert!(
            tracks
                .iter()
                .all(|track| track.len() == 2 && track[0].0 == 0 && track[1].0 == 1)
        );
        let (seeds, _) = seed_candidates(std::slice::from_ref(&pair), &views, &intrinsics, &config);
        // Two motions explain the plane alone; a seed is only acceptable with
        // the right one. (This used to expect no seed: the eight-point solver
        // has no unique answer here and its pose never triangulated well.)
        for seed in seeds {
            let direction = seed.pose_b.translation.normalize();
            assert!(
                direction.dot(&Vector3::x()) > 5f64.to_radians().cos(),
                "{direction:?}"
            );
        }
    }

    #[test]
    fn volumetric_pair_with_significant_baseline_is_not_degenerate() {
        let intrinsics = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let cameras = [
            Pose::identity(),
            Pose::from_quat_translation(
                nalgebra::UnitQuaternion::identity(),
                Vector3::new(0.70, 0.0, 0.0),
            ),
        ];
        // Depth 4-8 m: close enough that a 500 px focal length keeps every point
        // inside a 640x480 image in both views, with real depth variation so the
        // scene is not a homography. The 0.70 m baseline gives a ~10 degree
        // parallax at 4 m, well above the degenerate regime.
        let points: Vec<Point3<f64>> = [4.0, 6.0, 8.0]
            .into_iter()
            .flat_map(|z| {
                [-0.36, -0.12, 0.12, 0.36]
                    .into_iter()
                    .flat_map(move |x| [-0.24, 0.0, 0.24].map(move |y| Point3::new(x, y, z)))
            })
            .collect();
        let views = exact_views(&points, &cameras);
        let config = model_selection_config();

        let pair = verify_pair(0, 1, &views, &intrinsics, &config)
            .1
            .expect("the exact volumetric pair passes verification");
        assert!(
            !pair.model.planar,
            "volumetric diagnostic: {:?}",
            pair.model
        );
        assert!(
            pair.model.essential_score > pair.model.homography_score,
            "E should explain the volumetric data better: {:?}",
            pair.model
        );

        let mut views = views;
        views[1].keypoints[3].x = f64::NAN;
        let without_one = verify_pair(0, 1, &views, &intrinsics, &config)
            .1
            .expect("the other matches still verify the pair");
        assert_eq!(without_one.inliers.len(), pair.inliers.len() - 1);
    }

    #[test]
    fn empty_input_does_not_panic() {
        let intrinsics = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let mapping = map_views(&[], &intrinsics, &MapperConfig::default());
        assert!(mapping.reconstruction.is_empty());
        assert_eq!(mapping.report.registered, 0);
        assert_eq!(mapping.report.registration_rate, 0.0);
        assert!(mapping.report.outcomes.is_empty());
    }

    #[test]
    fn views_without_features_do_not_seed() {
        let intrinsics = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let views: Vec<View> = (0..4)
            .map(|_| View::new(Vec::new(), Descriptors::new(), 640, 480))
            .collect();
        let mapping = map_views(&views, &intrinsics, &MapperConfig::default());
        assert!(mapping.reconstruction.is_empty());
        assert!(mapping.report.seed.is_none());
        assert_eq!(mapping.report.registered, 0);
        assert_eq!(mapping.report.registration_rate, 0.0);
        assert_eq!(mapping.report.outcomes.len(), 4);
        assert!(
            mapping
                .report
                .outcomes
                .iter()
                .all(|outcome| outcome.failure == Some(RegistrationFailure::Unreachable))
        );
    }

    #[test]
    fn recovers_synthetic_trajectory_up_to_similarity() {
        let (views, ground_truth) = synthetic_scene(8, 120);
        let intrinsics = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let config = MapperConfig {
            min_pair_matches: 8,
            min_pair_inliers: 8,
            min_seed_inliers: 20,
            ba_every: 0,
            ba_final: false,
            ..MapperConfig::default()
        };
        let mapping = map_views(&views, &intrinsics, &config);

        assert!(
            mapping.report.registered >= views.len() - 1,
            "expected nearly every view to register, got {}/{}",
            mapping.report.registered,
            views.len()
        );
        assert!(!mapping.reconstruction.points.is_empty());
        assert!(mapping.report.mean_track_length >= 2.0);

        // Cameras come out ascending by view index.
        let indices = mapping.reconstruction.view_indices();
        assert!(indices.windows(2).all(|w| w[0] < w[1]));

        // The reconstruction is only defined up to a similarity; with exact
        // synthetic observations the Sim(3)-aligned camera-centre RMSE should be
        // negligible relative to the trajectory span.
        let centres = mapping.reconstruction.camera_centers();
        let span = centres
            .iter()
            .map(|c| (*c - centres[0]).norm())
            .fold(0.0f64, f64::max);
        assert!(span > 0.0, "camera centres should not all coincide");

        let unit = vec![nalgebra::UnitQuaternion::identity(); centres.len()];
        let est = cv_eval::Trajectory::from_positions_and_quaternions(&centres, &unit);
        let gt_centres: Vec<Vector3<f64>> = mapping
            .reconstruction
            .view_indices()
            .iter()
            .map(|&view| ground_truth[view].translation)
            .collect();
        let unit_gt = vec![nalgebra::UnitQuaternion::identity(); gt_centres.len()];
        let gt = cv_eval::Trajectory::from_positions_and_quaternions(&gt_centres, &unit_gt);
        let ate = est.ate(&gt, cv_eval::Alignment::Sim3);
        assert!(
            ate.rmse < 0.02 * span.max(1e-9),
            "Sim(3) camera-centre RMSE {} too large for trajectory span {}",
            ate.rmse,
            span
        );
    }

    #[test]
    fn matching_pair_selection_includes_only_expected_pairs() {
        let views: Vec<View> = (0..5)
            .map(|_| View::new(Vec::new(), Descriptors::new(), 10, 10))
            .collect();
        let config = MapperConfig {
            pair_selection: PairSelection::Sequential { window: 2 },
            ..MapperConfig::default()
        };
        let pairs = select_pairs(&views, &config);
        assert_eq!(
            pairs,
            vec![(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (2, 4), (3, 4)]
        );
    }

    /// Keypoints of one camera looking at `points`, for a world-to-camera pose.
    pub(super) fn project_view(
        points: &[Point3<f64>],
        pose_cw: &Pose,
        intrinsics: &CameraIntrinsics,
    ) -> Vec<KeyPoint> {
        points
            .iter()
            .map(|point| {
                let camera = pose_cw.rotation * point.coords + pose_cw.translation;
                let q = intrinsics.project(&Point3::from(camera));
                KeyPoint::new(q.x, q.y)
            })
            .collect()
    }

    pub(super) fn synthetic_pair(a: usize, b: usize, inliers: usize) -> VerifiedPair {
        VerifiedPair {
            a,
            b,
            inliers: (0..inliers).map(|i| (i, i)).collect(),
            epipolar_rmse_px: 0.0,
            pose_b: Some(Pose::new(Matrix3::identity(), -Vector3::x())),
            other_poses_b: Vec::new(),
            model: PairModelDiagnostic {
                a,
                b,
                matches: inliers,
                fundamental_inliers: inliers,
                homography_inliers: 0,
                rotation_inliers: 0,
                essential_score: 0.0,
                homography_score: 0.0,
                score_margin: 0.0,
                motion: TwoViewModel::General,
                planar: false,
            },
        }
    }

    /// The seed ranking is documented to prefer a pair that connects to the
    /// sequence over an anchored one, then local quality. The sort key is
    /// ascending on both, so it does the exact opposite: the pair spanning the
    /// whole index range with the weaker geometry comes back first, and that is
    /// the seed the mapper tries first (and, past `seed_hypotheses`, may be the
    /// only one it ever tries).
    #[test]
    fn a_connected_seed_outranks_an_anchored_one() {
        let intrinsics = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let points: Vec<Point3<f64>> = (0..40)
            .map(|i| {
                Point3::new(
                    -0.6 + 0.3 * (i % 4) as f64,
                    -0.45 + 0.3 * ((i / 4) % 4) as f64,
                    4.0 + 0.25 * (i / 16) as f64,
                )
            })
            .collect();
        let near = Pose::identity();
        let far = Pose::new(
            nalgebra::Matrix3::<f64>::identity(),
            Vector3::new(-0.5, 0.0, 0.0),
        );

        let mut views: Vec<View> = (0..12)
            .map(|_| View::new(Vec::new(), Descriptors::new(), 640, 480))
            .collect();
        // Anchored: views 0 and 11 span the whole index range.
        views[0] = View::new(
            project_view(&points, &near, &intrinsics),
            Descriptors::new(),
            640,
            480,
        );
        views[11] = View::new(
            project_view(&points, &far, &intrinsics),
            Descriptors::new(),
            640,
            480,
        );
        // Connected: views 5 and 6 sit inside the range, all 40 points.
        views[5] = View::new(
            project_view(&points, &near, &intrinsics),
            Descriptors::new(),
            640,
            480,
        );
        views[6] = View::new(
            project_view(&points, &far, &intrinsics),
            Descriptors::new(),
            640,
            480,
        );

        let verified = vec![synthetic_pair(0, 11, 40), synthetic_pair(5, 6, 40)];
        let config = MapperConfig {
            min_seed_inliers: 8,
            min_seed_points: 1,
            seed_candidates: 16,
            ..MapperConfig::default()
        };
        let (seeds, diagnostics) = seed_candidates(&verified, &views, &intrinsics, &config);
        assert_eq!(
            diagnostics.len(),
            2,
            "both pairs must be scorable: {diagnostics:?}"
        );
        assert_eq!(seeds.len(), 2, "both pairs must be candidates");
        let order: Vec<(usize, usize)> = seeds.iter().map(|s| (s.a, s.b)).collect();
        assert_eq!(
            order,
            vec![(5, 6), (0, 11)],
            "the connected, better-supported pair must rank first"
        );
    }

    #[test]
    fn local_ba_writes_back_only_the_selected_subset() {
        let intrinsics = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let poses = [
            Pose::identity(),
            Pose::from_quat_translation(
                nalgebra::UnitQuaternion::identity(),
                Vector3::new(0.05, 0.0, 0.0),
            ),
            Pose::from_quat_translation(
                nalgebra::UnitQuaternion::identity(),
                Vector3::new(-0.03, 0.01, 0.0),
            ),
            Pose::from_quat_translation(
                nalgebra::UnitQuaternion::identity(),
                Vector3::new(-0.07, 0.02, 0.0),
            ),
        ];
        let world_points = [
            Point3::new(-0.45, -0.20, 4.0),
            Point3::new(0.20, -0.10, 4.2),
            Point3::new(0.35, 0.22, 4.1),
            Point3::new(-0.20, 0.30, 4.3),
            // Seen only by camera 2, which is deliberately outside the window.
            Point3::new(0.80, 0.40, 4.0),
        ];

        let mut views = Vec::new();
        for pose in poses {
            let mut keypoints = Vec::with_capacity(world_points.len());
            for (point_index, point) in world_points.iter().enumerate() {
                let camera = pose.rotation * point.coords + pose.translation;
                let projected = intrinsics.project(&Point3::from(camera));
                if point_index == 4 {
                    // Only view 2 uses this point; other views receive a harmless
                    // placeholder so every observation has a valid keypoint index.
                    keypoints.push(KeyPoint::new(10.0, 10.0));
                } else {
                    keypoints.push(KeyPoint::new(projected.x, projected.y));
                }
            }
            views.push(View::new(keypoints, Descriptors::new(), 640, 480));
        }
        // A fifth view is present only to keep the state sized like a normal map;
        // it is unregistered and therefore cannot enter local BA.
        views.push(View::new(
            vec![KeyPoint::new(0.0, 0.0); world_points.len()],
            Descriptors::new(),
            640,
            480,
        ));

        let mut est = Est::new(views.len(), vec![Vec::new(); world_points.len()]);
        for (view, pose) in poses.into_iter().enumerate() {
            est.add_camera(view, pose);
        }
        est.points = world_points.to_vec();
        est.point_obs = vec![
            vec![(0, 0), (1, 0), (2, 0), (3, 0)],
            vec![(0, 1), (1, 1), (2, 1), (3, 1)],
            vec![(0, 2), (1, 2), (2, 2), (3, 2)],
            vec![(0, 3), (1, 3), (2, 3), (3, 3)],
            vec![(2, 4)],
        ];
        est.point_tracks = (0..world_points.len()).collect();
        est.track_point = (0..world_points.len()).map(Some).collect();

        let config = MapperConfig {
            local_ba_window: 3,
            local_ba_min_overlap: 2,
            ba_max_iterations: 1,
            ba_robust_kernel: false,
            ba_every: 0,
            ba_final: false,
            ..MapperConfig::default()
        };
        let problem = local_ba_problem(&est, 3, &config).expect("a co-visible local problem");
        let repeated = local_ba_problem(&est, 3, &config).expect("a repeated local problem");
        assert_eq!(problem.cameras, repeated.cameras);
        assert_eq!(problem.landmarks, repeated.landmarks);
        // Camera 2 ties with cameras 0 and 1, but the window is three cameras
        // and the ascending-index tie-break selects 0 then 1, leaving 2 outside.
        assert_eq!(problem.cameras, vec![3, 0, 1]);
        assert_eq!(problem.landmarks, vec![0, 1, 2, 3]);

        let outside_camera = est.cam_of_view[2].expect("camera 2 is registered");
        let outside_pose = est.poses[outside_camera];
        let outside_point = est.points[4];
        assert!(refine_local(&mut est, 3, &views, &intrinsics, &config));

        // These are the explicit writeback boundary checks: neither an omitted
        // camera nor a landmark outside the sub-problem is assigned to.
        assert_eq!(
            est.poses[outside_camera].translation,
            outside_pose.translation
        );
        assert_eq!(
            est.poses[outside_camera].rotation.into_inner(),
            outside_pose.rotation.into_inner()
        );
        assert_eq!(est.points[4], outside_point);

        // The full-state entry point remains available independently of local BA.
        assert!(refine(&mut est, &views, &intrinsics, &config));
        assert!(est.poses.iter().all(pose_is_finite));
        assert!(est.points.iter().all(point_is_finite));
    }

    #[test]
    fn sampson_error_is_zero_on_the_epipolar_constraint() {
        // F derived from a pure translation along x.
        let f = nalgebra::Matrix3::new(0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0);
        // p2 lies on the epipolar line of p1 when y is preserved.
        let error = sampson_sq(&f, &Point2::new(100.0, 100.0), &Point2::new(120.0, 100.0));
        assert!(error < 1e-12, "expected zero Sampson error, got {error}");
    }

    // ---- diagnostic: what the winning seed pair's baseline looks like ----

    /// A ground-truth relative pose, the track observations it implies and a
    /// view list holding the projected keypoints.
    fn two_view_case(
        a: usize,
        b: usize,
        _step: f64,
        t: f64,
        n_points: usize,
    ) -> (Vec<Vec<(usize, usize)>>, Vec<View>, CameraIntrinsics) {
        let intrinsics = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        // World == camera a's frame, so the ground-truth world-to-camera pose
        // of b is a pure translation.
        let pose_b = Pose::new(
            nalgebra::Matrix3::<f64>::identity(),
            nalgebra::Vector3::new(t, 0.0, 0.0),
        );
        let mut rng = 0x5eed_1234_abcd_0001u64;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let mut keypoints_a: Vec<KeyPoint> = Vec::new();
        let mut keypoints_b: Vec<KeyPoint> = Vec::new();
        for _ in 0..n_points {
            let p = Point3::new(
                0.55 + next() * 0.15,
                0.42 + next() * 0.15,
                1.4 + next() * 0.5,
            );
            let pa = intrinsics.project(&p);
            let in_b = pose_b.rotation * p.coords + pose_b.translation;
            let pb = intrinsics.project(&Point3::from(in_b));
            keypoints_a.push(KeyPoint::new(pa.x, pa.y));
            keypoints_b.push(KeyPoint::new(pb.x, pb.y));
        }
        let views = vec![
            View::new(keypoints_a, Descriptors::new(), 640, 480),
            View::new(keypoints_b, Descriptors::new(), 640, 480),
        ];
        let track: Vec<(usize, usize)> = (0..n_points).map(|i| (b.min(i % 2), a + i % 2)).collect();
        let tracks = vec![track];
        (tracks, views, intrinsics)
    }

    /// A view list of `n` views whose camera `i` sits at `i * step` metres on
    /// x, so the ground-truth baseline of pair (a, b) is `(b - a) * step`.
    fn chain_views(step: f64, n: usize, n_points: usize) -> (Vec<View>, CameraIntrinsics) {
        let intrinsics = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let mut rng = 0xfeed_7777_0000_0001u64;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let world: Vec<Point3<f64>> = (0..n_points)
            .map(|_| {
                Point3::new(
                    0.55 + next() * 0.15,
                    0.42 + next() * 0.15,
                    1.4 + next() * 0.5,
                )
            })
            .collect();
        let views = (0..n)
            .map(|i| {
                let pose = Pose::new(
                    nalgebra::Matrix3::<f64>::identity(),
                    nalgebra::Vector3::new(i as f64 * step, 0.0, 0.0),
                );
                let kps = world
                    .iter()
                    .map(|p| {
                        let c = pose.rotation * p.coords + pose.translation;
                        let q = intrinsics.project(&Point3::from(c));
                        KeyPoint::new(q.x, q.y)
                    })
                    .collect();
                View::new(kps, Descriptors::new(), 640, 480)
            })
            .collect();
        (views, intrinsics)
    }

    #[test]
    fn diag_seed_baseline_and_threshold_sensitivity() {
        // (1) How much parallax does a `t` metre baseline on a 1.5-2 m scene
        // produce, and where does `min_parallax_deg` start rejecting it?
        for (t, step) in [(0.0025, 0.0025), (0.01, 0.01), (0.05, 0.05), (0.2, 0.2)] {
            let (tracks, views, k) = two_view_case(0, 1, step, t, 200);
            let mut est = Est::new(views.len(), tracks.clone());
            est.add_camera(0, Pose::identity());
            est.add_camera(
                1,
                Pose::new(
                    nalgebra::Matrix3::<f64>::identity(),
                    nalgebra::Vector3::new(t, 0.0, 0.0),
                ),
            );
            let registered: Vec<(usize, usize)> = est.track_obs[0].clone();
            let total = est.track_obs[0].len();
            let mut best = f64::INFINITY;
            for threshold in [0.5f64, 1.0, 2.0, 4.0, 8.0] {
                let config = MapperConfig {
                    min_parallax_deg: threshold,
                    ..MapperConfig::default()
                };
                let ok = triangulate_track(&registered, &est, &views, &k, &config).is_some();
                if ok && threshold < best {
                    best = threshold;
                }
            }
            let centre_a = est.pose_of(0).unwrap().inverse().translation;
            let centre_b = est.pose_of(1).unwrap().inverse().translation;
            let sample = Point3::new(0.6, 0.45, 1.6);
            println!(
                "DIAG baseline {t:.4} m -> parallax of a sample point {:.4} deg; \
                 smallest passing min_parallax_deg = {best:.2}; tracked points {total}",
                parallax_deg(&sample, &centre_a, &centre_b)
            );
        }

        // (2) With a ground-truth pose available, how many tracks does the
        // shipped triangulation pass accept at each threshold?
        for min_parallax in [1.0f64, 2.0, 4.0] {
            let (views, k) = chain_views(0.05, 4, 400);
            let mut est = Est::new(views.len(), vec![Vec::new()]);
            for i in 0..4 {
                est.add_camera(
                    i,
                    Pose::new(
                        nalgebra::Matrix3::<f64>::identity(),
                        nalgebra::Vector3::new(i as f64 * 0.05, 0.0, 0.0),
                    ),
                );
            }
            for p in 0..400usize {
                let registered: Vec<(usize, usize)> = (0..4).map(|i| (i, p)).collect();
                let config = MapperConfig {
                    min_parallax_deg: min_parallax,
                    ..MapperConfig::default()
                };
                if triangulate_track(&registered, &est, &views, &k, &config).is_some() {
                    est.track_obs[0].push((0, p));
                }
            }
            println!(
                "DIAG ground-truth poses, 5 cm spacing, 0.05-0.15 m baselines: \
                 min_parallax_deg {min_parallax} -> {} of 400 points triangulated",
                est.track_obs[0].len()
            );
        }
    }

    /// A full orbit must register: triangulation's cheirality test has to
    /// use depth in the triangulating camera, not world z. With world z, no
    /// point behind the seed camera's image plane was ever triangulated, so
    /// every view facing the back half of the orbit failed to register
    /// (19/36 here).
    #[test]
    fn an_orbit_registers_views_facing_away_from_the_seed() {
        let intrinsics = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let mut rng = 0x0ddb_a11u64;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 11) as f64 / (1u64 << 53) as f64
        };
        // Points on a cylinder wall (radius 3) around the cameras.
        let points: Vec<Point3<f64>> = (0..1800)
            .map(|_| {
                let a = next() * std::f64::consts::TAU;
                Point3::new(3.0 * a.sin(), next() * 1.6 - 0.8, 3.0 * a.cos())
            })
            .collect();
        let n_views = 36;
        let mut views = Vec::new();
        for v in 0..n_views {
            let phi = v as f64 * std::f64::consts::TAU / n_views as f64;
            let rot = nalgebra::UnitQuaternion::from_axis_angle(&Vector3::y_axis(), phi);
            let centre = Vector3::new(0.4 * phi.sin(), 0.0, 0.4 * phi.cos());
            let pose_cw = Pose::from_quat_translation(rot, centre).inverse();
            let mut keypoints = Vec::new();
            let mut descriptors = Descriptors::with_capacity(points.len());
            for (id, point) in points.iter().enumerate() {
                let camera = pose_cw.rotation * point.coords + pose_cw.translation;
                if camera[2] <= 0.1 {
                    continue;
                }
                let px = intrinsics.project(&Point3::from(camera));
                if !(0.0..640.0).contains(&px.x) || !(0.0..480.0).contains(&px.y) {
                    continue;
                }
                let mut data = vec![0u8; 32];
                data[0] = (id & 0xff) as u8;
                data[1] = ((id >> 8) & 0xff) as u8;
                keypoints.push(KeyPoint::new(px.x, px.y));
                descriptors.push(Descriptor::new(data, KeyPoint::new(px.x, px.y)));
            }
            views.push(View::new(keypoints, descriptors, 640, 480));
        }
        let config = MapperConfig {
            seed_pair: Some((0, 1)),
            ..MapperConfig::default()
        };
        let mapping = map_views(&views, &intrinsics, &config);
        assert!(
            mapping.report.registered >= n_views - 2,
            "registered {}/{n_views}",
            mapping.report.registered
        );
    }

    /// Every keypoint belongs to at most one landmark, and a landmark's
    /// observations are ascending by view.
    ///
    /// Both are promises of the output type — `observations` documents the
    /// ascending order that `build_tracks` produces — and both are what a
    /// track-graph fusion can break, so they are checked on the finished map.
    fn assert_no_keypoint_is_shared(mapping: &Mapping) {
        let mut owner: std::collections::HashMap<(usize, usize), usize> =
            std::collections::HashMap::new();
        for (landmark, observations) in mapping.reconstruction.observations.iter().enumerate() {
            for (position, &(view, keypoint)) in observations.iter().enumerate() {
                if position > 0 {
                    assert!(
                        observations[position - 1].0 < view,
                        "landmark {landmark}: observations are not ascending by view: {:?}",
                        observations
                    );
                }
                if let Some(previous) = owner.insert((view, keypoint), landmark) {
                    assert_eq!(
                        previous, landmark,
                        "keypoint {keypoint} of view {view} is on landmarks {previous} and \
                         {landmark}; one observation cannot support two 3D points"
                    );
                }
            }
        }
    }

    /// A track holds at most one observation per view and keeps them ascending.
    fn assert_tracks_are_well_formed(est: &Est) {
        for (track, observations) in est.track_obs.iter().enumerate() {
            for (position, &(view, _)) in observations.iter().enumerate() {
                if position > 0 {
                    assert!(
                        observations[position - 1].0 < view,
                        "track {track} is not ascending by view: {observations:?}"
                    );
                }
            }
        }
    }

    /// Fusing a correspondence whose two nodes are already on **different**
    /// tracks must not leave one keypoint on both of them.
    ///
    /// `extend_tracks_for_view` and `close_loops` both fused by pushing the
    /// partner node onto whichever track held the other node. Neither asked
    /// whether that partner was already on a track of its own, so the keypoint
    /// ended up on two. Each track then produced its own landmark, and bundle
    /// adjustment fitted the one 2D measurement to two different 3D points and
    /// charged it twice. Measured on an 18-view synthetic orbit: 79 keypoints
    /// shared between two landmarks and 39 landmarks whose observations were not
    /// ascending by view. With the fix both numbers are 0.
    #[test]
    fn fusing_a_correspondence_never_puts_a_keypoint_on_two_tracks() {
        // Two disjoint two-view tracks. Keypoint 0 of view 0 is on track 0,
        // keypoint 0 of view 1 is on track 1.
        let mut est = Est::new(4, vec![vec![(0, 0), (2, 0)], vec![(1, 0), (3, 0)]]);
        let views: Vec<View> = (0..4)
            .map(|_| View::new(Vec::new(), Descriptors::new(), 640, 480))
            .collect();
        // Registering view 1 against view 0 turns up the correspondence
        // (view 0, kp 0) <-> (view 1, kp 0), which already sits on two tracks.
        let verified = vec![synthetic_pair(0, 1, 1)];

        let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        extend_tracks_for_view(&mut est, 1, &verified, &views, &k, &MapperConfig::default());
        assert_tracks_are_well_formed(&est);

        let mut owner: std::collections::HashMap<(usize, usize), usize> =
            std::collections::HashMap::new();
        for (track, observations) in est.track_obs.iter().enumerate() {
            for &node in observations {
                if let Some(previous) = owner.insert(node, track) {
                    panic!(
                        "{node:?} is on tracks {previous} and {track}; \
                         a keypoint is one observation of one 3D point"
                    );
                }
            }
        }
    }

    /// The same guarantee end to end, on the input that exposes it: a closed
    /// orbit, where `close_loops` runs and fuses verified pairs between views
    /// that are already registered — so both nodes normally have a track
    /// already, and the "both owned" branch is the common one there.
    ///
    /// Before the fix this mapping produced 79 keypoints on two landmarks each
    /// and 39 landmarks whose observations were not ascending by view.
    #[test]
    fn a_closed_orbit_shares_no_keypoint_between_two_landmarks() {
        let intrinsics = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let mut rng = 0x0ddb_a11u64;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 11) as f64 / (1u64 << 53) as f64
        };
        let points: Vec<Point3<f64>> = (0..900)
            .map(|_| {
                let a = next() * std::f64::consts::TAU;
                Point3::new(3.0 * a.sin(), next() * 1.4, 3.0 * a.cos())
            })
            .collect();
        // 20 views on a ring facing outward-in, so the last frames revisit what
        // the first ones saw and the sequence closes.
        let n_views = 20;
        let mut views = Vec::new();
        for v in 0..n_views {
            let phi = v as f64 * std::f64::consts::TAU / n_views as f64;
            let rot = nalgebra::UnitQuaternion::from_axis_angle(&Vector3::y_axis(), phi);
            let centre = Vector3::new(0.4 * phi.sin(), 0.0, 0.4 * phi.cos());
            let pose_cw = Pose::from_quat_translation(rot, centre).inverse();
            let mut keypoints = Vec::new();
            let mut descriptors = Descriptors::with_capacity(points.len());
            for (id, point) in points.iter().enumerate() {
                let camera = pose_cw.rotation * point.coords + pose_cw.translation;
                if camera[2] <= 0.1 {
                    continue;
                }
                let px = intrinsics.project(&Point3::from(camera));
                // Keep clear of the border so a keypoint is never ambiguous.
                if !(8.0..632.0).contains(&px.x) || !(8.0..472.0).contains(&px.y) {
                    continue;
                }
                let mut data = vec![0u8; 32];
                data[0] = (id & 0xff) as u8;
                data[1] = ((id >> 8) & 0xff) as u8;
                keypoints.push(KeyPoint::new(px.x, px.y));
                descriptors.push(Descriptor::new(data, KeyPoint::new(px.x, px.y)));
            }
            views.push(View::new(keypoints, descriptors, 640, 480));
        }
        let config = MapperConfig {
            loop_closure: true,
            loop_closure_min_gap: 2,
            ba_every: 0,
            ba_final: false,
            local_ba_window: 0,
            ..MapperConfig::default()
        };
        let mapping = map_views(&views, &intrinsics, &config);
        assert_eq!(
            mapping.report.registered, n_views,
            "the orbit must register every view"
        );
        assert!(
            mapping.report.loop_closures > 0,
            "the fixture only tests the loop fusion if a loop was actually closed"
        );
        assert_no_keypoint_is_shared(&mapping);
    }

    /// Cameras on a line, 0.25 apart, that all see the same 60 points, with the
    /// landmarks and the poses as they are in truth.
    pub(super) fn exact_map(n: usize) -> (Est, Vec<View>, CameraIntrinsics) {
        let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let points: Vec<Point3<f64>> = (0..60)
            .map(|i| {
                let (x, y) = ((i % 10) as f64, (i / 10) as f64);
                Point3::new(0.3 * x - 1.0, 0.3 * y - 0.8, 4.0 + 0.37 * (i % 7) as f64)
            })
            .collect();
        let poses: Vec<Pose> = (0..n)
            .map(|i| {
                Pose::from_quat_translation(
                    nalgebra::UnitQuaternion::identity(),
                    Vector3::new(-0.25 * i as f64, 0.0, 0.0),
                )
            })
            .collect();
        let views = poses
            .iter()
            .map(|pose| {
                View::new(
                    project_view(&points, pose, &k),
                    Descriptors::new(),
                    640,
                    480,
                )
            })
            .collect();
        let tracks: Vec<Vec<(usize, usize)>> = (0..points.len())
            .map(|p| (0..n).map(|view| (view, p)).collect())
            .collect();
        let mut est = Est::new(n, tracks.clone());
        for (view, pose) in poses.into_iter().enumerate() {
            est.add_camera(view, pose);
        }
        est.point_tracks = (0..points.len()).collect();
        est.track_point = (0..points.len()).map(Some).collect();
        est.point_obs = tracks;
        est.points = points;
        (est, views, k)
    }

    /// Two rays nearly always meet somewhere, so a landmark of two views fits well even if
    /// the matches behind it are wrong. It must not turn the cameras.
    #[test]
    fn landmarks_of_two_views_do_not_bend_the_map() {
        let (mut est, mut views, k) = exact_map(5);
        let truth = est.poses.clone();
        for p in 0..60 {
            // The last view is a little off all of these, always to the same side.
            let mut keypoints = Vec::new();
            for view in [3, 4] {
                let mut keypoint = views[view].keypoints[p];
                keypoint.y += 3.0 * (view as f64 - 3.0);
                keypoints.push((view, views[view].keypoints.len()));
                views[view].keypoints.push(keypoint);
            }
            est.point_tracks.push(est.track_obs.len());
            est.track_point.push(Some(est.points.len()));
            est.points.push(est.points[p]);
            est.point_obs.push(keypoints.clone());
            est.track_obs.push(keypoints);
        }
        assert!(refine(&mut est, &views, &k, &MapperConfig::default()));
        for (pose, truth) in est.poses.iter().zip(&truth) {
            let turn = (pose.rotation * truth.rotation.inverse()).angle();
            let shift = (pose.translation - truth.translation).norm();
            assert!(turn < 1e-4 && shift < 1e-3, "{turn} rad, {shift}");
        }
    }

    /// The window sees nothing wrong with standing a little beside the map; the
    /// cameras outside it do.
    #[test]
    fn local_ba_is_held_by_the_cameras_outside_its_window() {
        let (mut est, views, k) = exact_map(8);
        let truth = est.poses.clone();
        // All cameras share as much with the new one, so these are the window.
        for camera in [0, 1, 7] {
            est.poses[camera].translation += Vector3::new(0.03, -0.02, 0.05);
        }
        let config = MapperConfig {
            local_ba_window: 3,
            ba_max_iterations: 30,
            ..MapperConfig::default()
        };
        assert!(refine_local(&mut est, 7, &views, &k, &config));
        for (camera, pose) in truth.iter().enumerate() {
            let off = (est.poses[camera].translation - pose.translation).norm();
            assert!(off < 1e-4, "camera {camera} is {off} off");
        }
    }

    #[test]
    fn an_adjustment_drops_the_observations_that_are_wrong() {
        let (mut est, mut views, k) = exact_map(6);
        let truth = est.poses.clone();
        views[2].keypoints[7].x += 25.0;
        views[4].keypoints[31].y -= 40.0;
        assert!(refine(&mut est, &views, &k, &MapperConfig::default()));
        assert!(!est.point_obs[7].contains(&(2, 7)));
        assert!(!est.point_obs[31].contains(&(4, 31)));
        assert_eq!(
            est.point_obs.iter().map(Vec::len).sum::<usize>(),
            6 * 60 - 2
        );
        for (pose, truth) in est.poses.iter().zip(&truth) {
            let scale = est.poses[5].translation.norm() / truth.translation.norm().max(1e-9);
            assert!(scale.is_finite());
            assert!(pose.rotation.angle_to(&truth.rotation) < 1e-3);
        }
    }

    /// Seen from two views only, one of them wrongly: nothing is left of it, and the
    /// bookkeeping of the others stays right.
    #[test]
    fn matches_join_the_tracks_of_their_landmarks() {
        let (mut est, _, _) = exact_map(4);
        // View 3 knows its keypoint 5 already, and nothing else.
        for (track, observations) in est.track_obs.iter_mut().enumerate() {
            observations.retain(|&(view, _)| view < 3 || track == 5);
        }
        attach_matches(&mut est, 3, &[(8, 8), (5, 40), (11, 5)]);
        assert_eq!(est.track_obs[8], [(0, 8), (1, 8), (2, 8), (3, 8)]);
        // A second keypoint for one landmark, and a second landmark for one keypoint.
        assert_eq!(est.track_obs[11].len(), 3);
        assert_eq!(est.track_obs[5].last(), Some(&(3, 5)));
    }

    #[test]
    fn new_sightings_do_not_move_a_landmark() {
        let (mut est, mut views, k) = exact_map(4);
        for seen in &mut est.point_obs {
            seen.truncate(3);
        }
        views[3].keypoints[20].x += 30.0;
        let before = est.points.clone();
        let config = MapperConfig::default();
        assert_eq!(add_sightings(&mut est, &views, &k, &config), 59);
        assert_eq!(est.points, before);
        assert_eq!(est.point_obs[20].len(), 3);
        assert_eq!(est.point_obs[21], [(0, 21), (1, 21), (2, 21), (3, 21)]);
    }

    #[test]
    fn a_landmark_without_support_is_retired() {
        let (mut est, views, _) = exact_map(3);
        est.point_obs[10] = vec![(0, 10)];
        let last = est.points[59];
        retire_landmarks(&mut est);
        assert_eq!(est.points.len(), 59);
        assert_eq!(est.track_point[10], None);
        assert_eq!(est.points[58], last);
        for (landmark, &track) in est.point_tracks.iter().enumerate() {
            assert_eq!(est.track_point[track], Some(landmark));
        }
        let _ = views;
    }

    /// Two views almost in one place say little about the direction of their motion.
    #[test]
    fn a_seed_with_a_baseline_outranks_its_neighbours() {
        let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let points: Vec<Point3<f64>> = (0..40)
            .map(|i| {
                let (x, y) = ((i % 8) as f64, (i / 8) as f64);
                Point3::new(0.25 * x - 0.9, 0.25 * y - 0.5, 4.0 + 0.3 * (i % 5) as f64)
            })
            .collect();
        // 0.1 between neighbours at a distance of 4 to 5: about 1.3 degrees.
        let view = |i: usize| {
            let at = Vector3::new(-0.1 * i as f64, 0.0, 0.0);
            let pose = Pose::new(nalgebra::Matrix3::<f64>::identity(), at);
            View::new(
                project_view(&points, &pose, &k),
                Descriptors::new(),
                640,
                480,
            )
        };
        let views: Vec<View> = (0..12).map(view).collect();
        let pair = |a: usize, b: usize| {
            let mut pair = synthetic_pair(a, b, 40);
            let baseline = Vector3::new(-0.1 * (b - a) as f64, 0.0, 0.0);
            pair.pose_b = Some(Pose::new(nalgebra::Matrix3::<f64>::identity(), baseline));
            pair
        };
        let verified = vec![pair(4, 5), pair(5, 6), pair(4, 9), pair(6, 7)];
        let config = MapperConfig {
            min_seed_points: 1,
            ..MapperConfig::default()
        };
        let (seeds, _) = seed_candidates(&verified, &views, &k, &config);
        assert_eq!((seeds[0].a, seeds[0].b), (4, 9));
    }

    /// Two keypoints with the same descriptor fail the ratio test. The epipolar lines
    /// tell them apart, unless both lie on the same one.
    #[test]
    fn epipolar_lines_tell_equal_descriptors_apart() {
        let descriptor = |id: u8, x: f64, y: f64| {
            let mut data = vec![0u8; 32];
            data[id as usize] = 0xff;
            Descriptor::new(data, KeyPoint::new(x, y))
        };
        let view = |keypoints: &[(u8, f64, f64)]| {
            let mut descriptors = Descriptors::new();
            for &(id, x, y) in keypoints {
                descriptors.push(descriptor(id, x, y));
            }
            View::from_descriptors(descriptors, 640, 480)
        };
        // The camera moves along x, so epipolar lines are rows.
        let a = view(&[
            (0, 50.0, 40.0),
            (1, 100.0, 100.0),
            (1, 300.0, 200.0),
            (2, 90.0, 300.0),
        ]);
        let b = view(&[
            (0, 40.0, 40.0),
            (1, 280.0, 200.0),
            (1, 80.0, 100.0),
            (2, 70.0, 300.0),
            (2, 400.0, 300.0),
        ]);
        let f = Matrix3::new(0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0);
        let mut matches = vec![(0, 0)];
        add_guided_matches(&mut matches, &f, &a, &b, &MapperConfig::default());
        matches.sort_unstable();
        assert_eq!(matches, [(0, 0), (1, 2), (2, 1)]);
    }

    /// Views 0 and 1 of a scene of which `unlike` points look different in view 1, and
    /// of the others all but `clear` look like another one.
    fn hard_pair(clear: usize, unlike: usize) -> Vec<View> {
        let scene = test_scene::Scene::new(2);
        let mut views = scene.views;
        let n = scene.points.len();
        for (v, view) in views.iter_mut().enumerate() {
            let of = |i: usize| view.descriptors.descriptors[i].data.clone();
            let mut data: Vec<Vec<u8>> = (0..n).map(of).collect();
            for i in (clear..n - unlike).step_by(2) {
                data[i + 1] = data[i].clone();
            }
            for bytes in data.iter_mut().skip(n - unlike) {
                bytes
                    .iter_mut()
                    .for_each(|byte| *byte ^= if v == 1 { 0xff } else { 0 });
            }
            for (descriptor, data) in view.descriptors.descriptors.iter_mut().zip(data) {
                descriptor.data = data;
            }
        }
        views
    }

    /// Few matches are much better than the next best one. The epipolar lines that these
    /// give find the others.
    #[test]
    fn a_pair_is_judged_with_its_guided_matches() {
        let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let inliers = |views: &[View], guided_matching: bool| {
            let config = MapperConfig {
                guided_matching,
                ..MapperConfig::default()
            };
            verify_pair(0, 1, views, &k, &config)
                .1
                .map(|p| p.inliers.len())
        };
        let views = hard_pair(24, 0);
        assert_eq!(inliers(&views, false), None);
        assert!(inliers(&views, true).is_some_and(|n| n > 60));
        // Nothing else fits these lines, so the clear matches remain too few.
        assert_eq!(inliers(&hard_pair(24, 126), true), None);
    }

    #[test]
    fn seeds_outside_of_all_maps_come_first() {
        let seed = |a, b| SeedChoice {
            a,
            b,
            pose_b: Pose::identity(),
            score: 0.0,
        };
        let config = MapperConfig::default();
        let scene = test_scene::Scene::new(6);
        let part = Hypothesis {
            est: scene.map(&[0, 1, 2]),
            outcomes: Vec::new(),
            ba_runs: 0,
            local_ba_runs: 0,
            loop_closures: 0,
            seed: seed(0, 1),
            explained: 0,
            settled: true,
        };
        let seeds = [seed(1, 2), seed(2, 3), seed(3, 4)];
        let pairs = [scene.pair(1, 2), scene.pair(2, 3), scene.pair(3, 4)];
        let mut parts = [part];
        assert_eq!(next_seed(&seeds, &[], &pairs, &config), Some(0));
        assert_eq!(next_seed(&seeds, &parts, &pairs, &config), Some(2));
        assert_eq!(next_seed(&seeds[..2], &parts, &pairs, &config), Some(0));
        assert_eq!(next_seed(&[], &[], &pairs, &config), None);
        // Nothing links the map to views 3 and 4, so it cannot get better if it is good.
        let pairs = [scene.pair(0, 2), scene.pair(1, 2), scene.pair(3, 4)];
        assert_eq!(next_seed(&seeds[..1], &parts, &pairs, &config), None);
        parts[0].settled = false;
        assert_eq!(next_seed(&seeds[..1], &parts, &pairs, &config), Some(0));
    }

    #[test]
    fn two_maps_without_the_same_few_views_are_enough() {
        let scene = test_scene::Scene::new(6);
        let of = |views: &[usize], settled| test_scene::hypothesis(scene.map(views), settled);
        let without_5 = |settled| of(&[0, 1, 2, 3, 4], settled);
        let without_0 = of(&[1, 2, 3, 4, 5], true);
        assert!(!same_views_twice(&[without_5(true)]));
        assert!(!same_views_twice(&[without_5(true), without_0.clone()]));
        // One that contradicts the matches does not count.
        assert!(!same_views_twice(&[without_5(true), without_5(false)]));
        assert!(same_views_twice(&[
            without_5(true),
            without_0,
            without_5(true)
        ]));
        // What lacks more may be a map of its own, and another seed may reach it.
        let half = || of(&[0, 1, 2], true);
        assert!(!same_views_twice(&[half(), half()]));
    }

    /// The last camera turns by 3 degrees while its shutter reads the image, and sees few
    /// landmarks.
    #[test]
    fn the_last_view_may_have_been_taken_in_a_fast_turn() {
        let spread = |i: usize, step: f64| 2.0 * (i as f64 * step).fract() - 1.0;
        let points = (0..20).map(|i| {
            let depth = 5.0 + 1.5 * spread(i, 0.732_051);
            let (x, y) = (0.5 * spread(i, 0.618_034), 0.45 * spread(i, 0.414_214));
            Point3::new(x * depth + 0.5, y * depth, depth)
        });
        let mut scene = test_scene::Scene::of(points.collect(), test_scene::Scene::new(6).poses);
        take_while_turning(&mut scene, 5, 3.0);
        let verified = [scene.pair(3, 5), scene.pair(4, 5)];
        let config = MapperConfig::default();
        let map = |views: &[usize]| test_scene::hypothesis(scene.map(views), true);
        let mut part = map(&[0, 1, 2, 3, 4]);
        let entries = track_correspondences(&part.est).swap_remove(5);
        let usual = place_view(
            &part.est,
            5,
            &entries,
            &verified,
            &scene.views,
            &scene.k,
            &config,
        );
        assert!(usual.is_err());
        part.place_stragglers(&[], &scene.views, &scene.k, &config);
        assert_eq!(part.est.poses.len(), 5);
        part.place_stragglers(&verified, &scene.views, &scene.k, &config);
        // The landmarks are 5 m away.
        let error = scene.error(&part.est, 5);
        assert!(error < 0.08, "{error}");
        assert!(part.outcomes[5].as_ref().is_some_and(|o| o.registered));
        // It is part of the map: what it sees within the usual limits is there, and no more.
        let pose = part.est.pose_of(5).unwrap();
        let near = |i: &usize| {
            let at = scene.k.project(&pose.transform_point(&part.est.points[*i]));
            (at - scene.views[5].keypoints[*i].pt()).norm() <= config.max_reproj_px
        };
        let near: Vec<usize> = (0..scene.points.len()).filter(near).collect();
        let seen: Vec<usize> = (0..scene.points.len())
            .filter(|&i| part.est.point_obs[i].contains(&(5, i)))
            .collect();
        assert_eq!(seen, near);
        assert!(seen.len() >= 5, "{seen:?}");

        // Where more is missing, other views may yet be built on this one.
        let mut half = map(&[0, 1, 2]);
        half.place_stragglers(&verified, &scene.views, &scene.k, &config);
        assert_eq!(half.est.poses.len(), 3);
    }

    /// Turn a camera by `degrees` about its vertical axis while its shutter reads the image.
    fn take_while_turning(scene: &mut test_scene::Scene, view: usize, degrees: f64) {
        let turn = degrees.to_radians();
        for (keypoint, point) in scene.views[view].keypoints.iter_mut().zip(&scene.points) {
            let row = keypoint.y / 480.0 - 0.5;
            let at = nalgebra::Rotation3::from_axis_angle(&Vector3::y_axis(), turn * row);
            let pixel = scene
                .k
                .project(&(at * scene.poses[view].transform_point(point)));
            (keypoint.x, keypoint.y) = (pixel.x, pixel.y);
        }
    }

    /// The whole way through [`map_views`]. Two seeds lead to maps without the last view, so
    /// no third one is tried, and the view is placed at the end.
    #[test]
    fn a_view_that_no_seed_reaches_is_placed_at_the_end() {
        let mut scene = test_scene::Scene::new(6);
        scene.views[5].keypoints.truncate(32);
        scene.views[5].descriptors.descriptors.truncate(32);
        take_while_turning(&mut scene, 5, 25.0);
        let mapping = map_views(&scene.views, &scene.k, &MapperConfig::default());
        assert_eq!(mapping.report.seed_hypotheses_tried, 2);
        assert_eq!(mapping.reconstruction.cameras.len(), 6);
        assert!(mapping.report.outcomes[5].registered);
    }

    /// The neighbours of the last view lack the landmarks that did not fit them well.
    #[test]
    fn landmarks_for_the_last_view_may_be_rough() {
        let scene = test_scene::Scene::new(6);
        let config = MapperConfig::default();
        let mut part = test_scene::hypothesis(scene.map(&[0, 1, 2, 3, 4]), true);
        for observations in &mut part.est.point_obs[5..] {
            observations.clear();
        }
        retire_landmarks(&mut part.est);
        // The motion of this pair is unknown, so only landmarks can place the view.
        let mut pair = scene.pair(4, 5);
        pair.pose_b = None;
        part.place_stragglers(&[pair], &scene.views, &scene.k, &config);
        assert!(scene.error(&part.est, 5) < 1e-3);
        // They do not stay.
        assert_eq!(part.est.points.len(), 5);
        assert!(part.est.point_obs.iter().all(|seen| seen.len() == 6));
    }

    /// Whether the first or the last views are missing makes no difference.
    #[test]
    fn a_missing_view_may_be_linked_by_the_other_missing_one() {
        let scene = test_scene::Scene::new(6);
        let config = MapperConfig::default();
        for (known, pairs) in [
            ([2, 3, 4, 5], [(0, 1), (1, 2)]),
            ([0, 1, 2, 3], [(3, 4), (4, 5)]),
        ] {
            let mut part = test_scene::hypothesis(scene.map(&known), true);
            let verified = pairs.map(|(a, b)| scene.pair(a, b));
            part.place_stragglers(&verified, &scene.views, &scene.k, &config);
            for view in 0..6 {
                assert!(scene.error(&part.est, view) < 1e-3, "{known:?}: {view}");
            }
        }
    }

    #[test]
    fn pnp_samples_follow_the_inliers_that_are_needed() {
        let config = MapperConfig::default();
        // 10 ln(1e-4) / ln(1 - w^3) for w = 0.5.
        assert_eq!(pnp_samples(50, 100, &config), 690);
        assert_eq!(pnp_samples(25, 100, &config), config.pnp_ransac_iters);
        assert_eq!(pnp_samples(0, 100, &config), config.pnp_ransac_iters);
        assert!(pnp_samples(100, 100, &config) < 64);
    }

    /// Views of two places that have nothing in common, five of each.
    fn two_places() -> (Vec<View>, CameraIntrinsics) {
        let here = test_scene::Scene::new(5);
        let more = here.points.iter().chain(&here.points).copied().collect();
        let there = test_scene::Scene::of(more, here.poses.clone());
        let mut views = here.views;
        views.extend(there.views.into_iter().map(|view| {
            let descriptors = view.descriptors.descriptors[here.points.len()..].to_vec();
            View::from_descriptors(Descriptors { descriptors }, 640, 480)
        }));
        (views, here.k)
    }

    #[test]
    fn what_cannot_be_joined_is_returned_too() {
        let (views, k) = two_places();
        let mapping = map_views(&views, &k, &MapperConfig::default());
        let mut maps = vec![mapping.reconstruction.view_indices()];
        maps.extend(mapping.others.iter().map(Reconstruction::view_indices));
        maps.sort();
        assert_eq!(maps, [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]);
        assert!(mapping.others[0].points.len() > 100);
        assert_no_keypoint_is_shared(&mapping);
        assert_eq!(mapping.report.registered, 5);
    }

    #[test]
    fn a_complete_map_stands_alone() {
        let scene = test_scene::Scene::new(8);
        let mapping = map_views(&scene.views, &scene.k, &MapperConfig::default());
        assert_eq!(mapping.reconstruction.len(), 8);
        assert!(mapping.others.is_empty());
    }

    #[test]
    fn the_number_of_threads_does_not_change_the_map() {
        let scene = test_scene::Scene::new(8);
        let map = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| map_views(&scene.views, &scene.k, &MapperConfig::default()))
                .reconstruction
        };
        let (one, four) = (map(1), map(4));
        assert_eq!(one.cameras.len(), 8);
        for (a, b) in one.cameras.iter().zip(&four.cameras) {
            assert_eq!((a.0, a.1.matrix()), (b.0, b.1.matrix()));
        }
        assert_eq!(one.points, four.points);
    }

    /// Features of the views, to put scenes together that no camera path gives.
    struct Sketch {
        seen: Vec<Descriptors>,
        /// Points shown so far; each has a descriptor of its own.
        shown: usize,
        random: u64,
    }

    impl Sketch {
        fn new(views: usize) -> Self {
            Self {
                seen: vec![Descriptors::new(); views],
                shown: 0,
                random: 5,
            }
        }

        fn within(&mut self, low: f64, high: f64) -> f64 {
            self.random = self
                .random
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            low + (high - low) * (self.random >> 32) as f64 / f64::from(u32::MAX)
        }

        /// Show `n` new points to these views, each from the camera centre given with it.
        /// All cameras look along z.
        fn show(&mut self, n: usize, from: &[(usize, Vector3<f64>)]) {
            for _ in 0..n {
                let point = Point3::new(
                    self.within(-1.5, 1.5),
                    self.within(-1.1, 1.1),
                    self.within(4.0, 6.0),
                );
                let mut state = (self.shown as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let bytes: Vec<u8> = (0..32)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        (state >> 56) as u8
                    })
                    .collect();
                for &(view, centre) in from {
                    let p = point - centre;
                    let at = KeyPoint::new(500.0 * p.x / p.z + 320.0, 500.0 * p.y / p.z + 240.0);
                    self.seen[view].push(cv_core::Descriptor::new(bytes.clone(), at));
                }
                self.shown += 1;
            }
        }

        fn views(self) -> Vec<View> {
            let view = |seen| View::from_descriptors(seen, 640, 480);
            self.seen.into_iter().map(view).collect()
        }
    }

    /// Two places, seen by views 0 to 9 and 10 to 19. With `suggested`, 25 points that
    /// some views of both see say how the places lie to each other. With `contradicted`,
    /// the matches of neighbouring views from both, of something that moves, say no.
    fn places_with_a_doubtful_link(suggested: bool, contradicted: bool) -> Vec<View> {
        let centre = |view: usize| {
            let i = view as f64;
            Vector3::new(0.25 * (i % 10.0) - 1.1, 0.1 * i.sin(), 0.0)
        };
        let at = |views: &[usize]| -> Vec<(usize, Vector3<f64>)> {
            views.iter().map(|&view| (view, centre(view))).collect()
        };
        let mut sketch = Sketch::new(20);
        sketch.show(200, &at(&(0..10).collect::<Vec<_>>()));
        sketch.show(200, &at(&(10..20).collect::<Vec<_>>()));
        if suggested {
            sketch.show(25, &at(&[0, 1, 2, 3, 4, 15, 16, 17, 18, 19]));
            for a in 0..5 {
                for b in 15..20 {
                    sketch.show(12, &at(&[a, b]));
                }
            }
        }
        if contradicted {
            for a in 6..10_usize {
                for b in 10..14.min(a + 6) {
                    let side = if (a + b) % 2 == 0 { 1.0 } else { -1.0 };
                    let x = side * sketch.within(0.8, 1.2);
                    let step = Vector3::new(x, sketch.within(-0.6, 0.6), 0.0);
                    sketch.show(400, &[(a, Vector3::zeros()), (b, step)]);
                }
            }
        }
        sketch.views()
    }

    fn views_of_maps(mapping: &Mapping) -> Vec<Vec<usize>> {
        let mut maps = vec![mapping.reconstruction.view_indices()];
        maps.extend(mapping.others.iter().map(Reconstruction::view_indices));
        maps.sort();
        maps
    }

    #[test]
    fn a_map_whose_join_is_undone_is_returned_beside_the_best() {
        let config = MapperConfig {
            pair_selection: PairSelection::Sequential { window: 5 },
            ..MapperConfig::default()
        };
        let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let maps = |suggested, contradicted| {
            let views = places_with_a_doubtful_link(suggested, contradicted);
            views_of_maps(&map_views(&views, &k, &config))
        };
        let all: Vec<usize> = (0..20).collect();
        assert_eq!(maps(true, false), std::slice::from_ref(&all));
        assert_eq!(maps(true, true), [&all[..10], &all[10..]]);
    }

    /// What no verified pair links to a map cannot be reached from another seed in it.
    #[test]
    fn a_map_that_has_all_it_can_have_is_grown_once() {
        let mut scene = test_scene::Scene::new(8);
        let blank = View::new(Vec::new(), Descriptors::new(), 640, 480);
        scene.views.insert(4, blank);
        let mapping = map_views(&scene.views, &scene.k, &MapperConfig::default());
        assert_eq!(mapping.report.registered, 8);
        assert!(!mapping.report.outcomes[4].registered);
        assert_eq!(mapping.report.seed_hypotheses_tried, 1);

        let (views, k) = two_places();
        let mapping = map_views(&views, &k, &MapperConfig::default());
        assert_eq!(views_of_maps(&mapping).len(), 2);
        assert_eq!(mapping.report.seed_hypotheses_tried, 2);
    }

    /// Four views in a row, and one that only its descriptors link to their map.
    fn scene_with_a_far_view() -> test_scene::Scene {
        let mut scene = test_scene::Scene::new(8);
        for view in &mut scene.views[4..7] {
            *view = View::new(Vec::new(), Descriptors::new(), 640, 480);
        }
        scene
    }

    #[test]
    fn features_without_a_usable_position_cost_nothing_but_themselves() {
        let registered = [0, 1, 2, 3, 7];
        let whole = scene_with_a_far_view();
        let config = MapperConfig::default();
        let mapping = map_views(&whole.views, &whole.k, &config);
        assert_eq!(mapping.reconstruction.view_indices(), registered);

        for bad in [f64::NAN, f64::INFINITY, 1e300, -1e160, 1e30, 1e9, -1e8, 1e6] {
            let mut scene = scene_with_a_far_view();
            // One in the view that the map finds, and many in one of a pair.
            scene.views[7].keypoints[7].x = bad;
            for keypoint in &mut scene.views[1].keypoints[..30] {
                keypoint.y = bad;
            }
            let mapping = map_views(&scene.views, &scene.k, &config);
            let map = &mapping.reconstruction;
            assert_eq!(map.view_indices(), registered, "{bad}");
            assert_eq!(map.points.len(), 150, "{bad}");
            let mut seen_by_1 = 0;
            for observations in &map.observations {
                // Keypoints that belong together have the same number, in the views as given.
                assert!(observations.iter().all(|o| o.1 == observations[0].1));
                assert!(!observations.contains(&(7, 7)), "{bad}");
                assert!(!observations.iter().any(|o| o.0 == 1 && o.1 < 30), "{bad}");
                seen_by_1 += observations.iter().filter(|o| o.0 == 1).count();
            }
            assert_eq!(seen_by_1, 120, "{bad}");
        }
    }

    /// The maps beside the best one count the keypoints as the caller does, too.
    #[test]
    fn unusable_features_do_not_shift_the_numbers_of_any_map() {
        let (mut views, k) = two_places();
        let maps = |views: &[View]| {
            let mapping = map_views(views, &k, &MapperConfig::default());
            let mut maps = vec![mapping.reconstruction];
            maps.extend(mapping.others);
            maps.sort_by_key(Reconstruction::view_indices);
            maps
        };
        let whole = maps(&views);
        views[1].keypoints[0].x = f64::NAN;
        views[6].keypoints[0].x = f64::NAN;
        let maps = maps(&views);
        assert_eq!((whole.len(), maps.len()), (2, 2));
        for (map, whole) in maps.iter().zip(&whole) {
            assert_eq!(map.view_indices(), whole.view_indices());
            // Keypoints that belong together have the same number in this scene.
            assert!(
                map.observations
                    .iter()
                    .all(|seen| seen.iter().all(|o| o.1 == seen[0].1))
            );
            assert_eq!(map.observation_count(), whole.observation_count() - 1);
        }
    }

    #[test]
    fn lists_of_different_length_are_used_as_far_as_both_go() {
        let mut scene = scene_with_a_far_view();
        scene.views[1].keypoints.truncate(140);
        scene.views[7].keypoints.truncate(130);
        scene.views[2].descriptors.descriptors.truncate(120);
        let mapping = map_views(&scene.views, &scene.k, &MapperConfig::default());
        let map = &mapping.reconstruction;
        assert_eq!(map.view_indices(), [0, 1, 2, 3, 7]);
        let of = |view: usize| {
            map.observations
                .iter()
                .flatten()
                .filter(move |o| o.0 == view)
        };
        assert_eq!([1, 2, 7].map(|view| of(view).count()), [140, 120, 130]);
    }

    #[test]
    fn the_order_of_a_forced_seed_does_not_matter() {
        let scene = test_scene::Scene::new(6);
        let seed = |seed_pair| {
            let config = MapperConfig {
                seed_pair,
                ..MapperConfig::default()
            };
            map_views(&scene.views, &scene.k, &config).report.seed
        };
        assert_ne!(seed(None), Some((1, 3)));
        assert_eq!(seed(Some((1, 3))), Some((1, 3)));
        assert_eq!(seed(Some((3, 1))), Some((1, 3)));
    }

    #[test]
    fn the_widest_window_pairs_all_views() {
        let scene = test_scene::Scene::new(4);
        let config = MapperConfig {
            pair_selection: PairSelection::Sequential { window: usize::MAX },
            ..MapperConfig::default()
        };
        let pairs = select_pairs(&scene.views, &config);
        assert_eq!(pairs, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]);
    }
}
