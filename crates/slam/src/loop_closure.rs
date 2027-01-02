//! Loop closure: recognise a place the camera has been to before, measure the
//! drift since then, and take it out of the map.
//!
//! [`LoopCloser::process_keyframe`] does this after each new keyframe:
//!
//! 1. *Candidates*: the keyframes with the most similar bag of words
//!    ([`cv_features::retrieval`]), leaving out those that already share map
//!    points with the new one or with its neighbours.
//! 2. *Verification*: the new keyframe is located by PnP against the map
//!    points around the candidate, or the candidate against those around the
//!    new keyframe. Similar words are only a hint; a loop needs
//!    [`LoopCloser::min_inliers`] points that agree on one pose, in more than a
//!    strip at the border of the image. In a monocular map the ratio between
//!    the depths of the same corners in the old and the new part of the map is
//!    the drift in scale.
//! 3. *Pose graph*: the keyframes that share map points keep their relative
//!    poses as well as they can while the loop closes, over rigid motions or,
//!    for a monocular map, similarities ([`cv_optimize::pose_graph`]).
//! 4. *Map*: every point moves with the keyframe it was created in, and points
//!    that turn out to be the same corner are merged, so that the tracker and
//!    the local bundle adjustment see one surface where there were two. A
//!    monocular map then gets a bundle adjustment over all of it.
//!
//! If the place is in another part of the map, one that was made before tracking was
//! lost (see [`WorldMap`]), there is no drift to spread: the later part moves as a
//! whole to where the place says it is. The first keyframes of a part are compared with
//! the last ones before it, whatever they look like. Two parts that are joined there
//! are one path, and a loop that closes later takes out the drift of both.
//!
//! The candidate search with an inverted file and the grouping by shared points
//! follow Gálvez-López and Tardós, "Bags of Binary Words for Fast Place
//! Recognition in Image Sequences" (2012); the scale-aware pose graph follows
//! Strasdat, Montiel and Davison, "Scale Drift-Aware Large Scale Monocular
//! SLAM" (2010).
//!
//! [`crate::Slam`] closes loops by itself, in the background unless
//! [`crate::Slam::loops_in_background`] is off:
//!
//! ```
//! use cv_core::CameraIntrinsics;
//! use cv_runtime::orchestrator::{GroupPolicy, ResourceGroup};
//! use cv_slam::Slam;
//!
//! let group = ResourceGroup::new("slam", cv_hal::DeviceId(0), 1, None, GroupPolicy::default())?;
//! let intrinsics = CameraIntrinsics::new(300.0, 300.0, 160.0, 120.0, 320, 240);
//! let mut slam = Slam::new(group.into(), intrinsics);
//!
//! let frames: Vec<(image::GrayImage, Vec<f32>)> = Vec::new(); // from a camera
//! for (image, depth) in &frames {
//!     let (world_to_camera, _points) = slam.process_image_with_depth(image, depth)?;
//!     println!("{:?}", world_to_camera.inverse().translation);
//! }
//! slam.finish();
//! for loop_ in &slam.loop_closer.as_ref().unwrap().closures {
//!     println!("keyframe {} came back to {}", loop_.keyframe, loop_.matched);
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod background;
mod correction;

use crate::local_map::{self, Refined, keyframe_world_to_camera};
use crate::tracking::Tracker;
use crate::types::{KeyFrame, WorldMap};
use background::Job;
use correction::{Before, Closed, Correction};
use cv_calib3d::solve_pnp_ransac;
use cv_core::{CameraIntrinsics, Pose, hamming_distance};
use cv_features::retrieval::{BowDatabase, BowVector, Vocabulary};
use cv_optimize::bundle_adjustment::{BundleOptions, BundleProblem};
use cv_optimize::pose_graph::{PoseGraph, SimilarityGraph};
use cv_optimize::robust_kernel::RobustKernel;
use nalgebra::{
    Matrix2, Matrix2x3, Matrix2x6, Matrix6, Point2, Point3, SMatrix, Similarity3, Translation3,
    UnitQuaternion, Vector2, Vector3,
};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard, Weak};

/// Map points two keyframes must share to be neighbours: enough to have been
/// tracked from one to the other.
const MIN_SHARED: usize = 15;
/// Matches needed to try a pose, and points that have to agree on it in the end.
const MIN_MATCHES: usize = 15;
/// Matches that must agree on the first pose. Between places that have nothing in
/// common, chance gives up to 8. This pose only starts the search: a loop needs
/// [`LoopCloser::min_inliers`]. An RGB-D map has several times the points of a
/// monocular one, and more of them agree in a place that is right.
const MIN_COARSE_INLIERS: usize = 10;
const MIN_COARSE_INLIERS_WITH_DEPTH: usize = 15;
/// If fewer agree, but this many, the neighbours of the keyframe are matched as well.
const PROMISING: usize = 5;
/// Few matches are right after a large change of view. With one in six, this many
/// tries draw three right ones three times out of four, and the next keyframe tries
/// again.
const RANSAC_ITERATIONS: usize = 300;
/// Keyframes next to the candidate that are matched as well.
const MATCHED_NEIGHBOURS: usize = 5;
/// Search radius (pixels) around a point projected with the first pose.
const GUIDED_RADIUS: f64 = 8.0;
/// Reprojection error (pixels) of an inlier.
const INLIER_PX: f64 = 2.447;
/// How wide the inliers are spread in the image, at least: the standard deviation across
/// the narrowest direction, as the tangent of an angle. The first view into a known place
/// is a strip at the border of the image, which has many corners that agree on a wrong
/// pose. This is a strip 14 degrees wide; a few frames later the camera sees more.
const MIN_SPREAD: f64 = 0.07;
/// Two keyframes that find each other by different points have to find the same
/// rotation, up to this angle (radians, four degrees). Where they did not, the poses
/// were ten degrees off as often as not.
const MAX_DISAGREEMENT: f64 = 0.07;
/// Corners with a depth on both sides that are needed to measure the scale.
const MIN_SCALE_PAIRS: usize = 10;
/// The logarithm of the scale has to be known to 0.3. The map of a tracker about to get
/// lost has points in all depths, and that is the map another part has to be joined to.
const MIN_SCALE_INFORMATION: f64 = 1.0 / (0.3 * 0.3);
/// How well the depth of the view before and after a gap tells the scale: to 0.5.
const GUESSED_SCALE_INFORMATION: f64 = 1.0 / (0.5 * 0.5);
/// Vocabulary size, training sample and k-medians iterations.
const WORDS: usize = 256;
const TRAINING_DESCRIPTORS: usize = 2048;
const TRAINING_ITERATIONS: usize = 5;
/// Keyframes before the first vocabulary is trained. A loop needs more anyway.
const MIN_KEYFRAMES: usize = 8;
/// How many keyframes after a loss of tracking are compared with those before it, and
/// which ones: the last can be the blurred one that was too much for the tracker.
const GAP_KEYFRAMES: usize = 20;
const GAP_STEPS: [usize; 3] = [1, 4, 8];
/// Weight of the edges between neighbouring keyframes of a monocular map. The points
/// along the way are counted in every edge between two of the keyframes that see them,
/// some ten times over, and the drift of a map that lost its scale is far larger than
/// they promise.
const CHAIN_TRUST: f64 = 0.01;
const POSE_GRAPH_ITERATIONS: usize = 10;
/// The adjustment of the whole map ends when a step gains less than this part of the
/// cost. What remains then is far below the error of the map.
const REFINE_TOLERANCE: f64 = 1e-4;
/// Spread of the logarithm of the depth of a triangulated point.
pub(crate) const LOG_DEPTH_SIGMA: f64 = 0.05;
/// A point closer than this part of the median depth says nothing about a pose.
const NEAREST: f64 = 0.1;
/// Stiffness of a pose graph edge in a direction its points do not fix, as a
/// part of what they would give at best.
const MIN_STIFFNESS: f64 = 1e-3;

/// A loop that was found and closed.
#[derive(Debug, Clone)]
pub struct LoopClosure {
    /// The keyframe that came back, and the one it was recognised in.
    pub keyframe: u64,
    pub matched: u64,
    /// Map points that agree with the pose of `keyframe` seen from `matched`.
    pub inliers: usize,
    /// How far the newest keyframe of the map moved: old world coordinates to new ones.
    /// Its scale differs from one only if some of the map was made without depth.
    pub correction: Similarity3<f64>,
    /// Points of the newer part of the map that were merged into the older.
    pub merged_points: usize,
    /// Whether the two keyframes were in different parts of the map (see
    /// [`WorldMap`]), which are one now. Then there was no drift to correct, and the
    /// later part has moved as a whole.
    pub joined: bool,
}

impl LoopClosure {
    /// Where a world to camera pose near the newest keyframe has gone. Older
    /// poses moved less: follow the keyframe next to them instead.
    pub fn correct(&self, pose: &Pose) -> Pose {
        moved(pose, &self.correction)
    }
}

/// A world to camera pose after `motion` of the world around it.
pub(crate) fn moved(pose: &Pose, motion: &Similarity3<f64>) -> Pose {
    from_node(&(motion * to_node(pose)))
}

/// Finds and closes loops in the map a [`Tracker`] builds. See the
/// [module documentation](self).
///
/// [`crate::Slam`] has one and runs it in the background. With a tracker of your own, call
/// [`LoopCloser::process_keyframe`] after each tracked frame, and set
/// [`Tracker::track_local_map`]: without it the tracker matches the old part of
/// the map wherever it happens to project, which hides a small drift and leaves
/// the keyframes before it bent.
pub struct LoopCloser {
    /// Points that must agree on the pose of a returning keyframe, half as many
    /// again if nothing confirms it. Lower finds more loops and risks a wrong one,
    /// which ruins the map.
    pub min_inliers: usize,
    /// Candidates verified for each keyframe.
    pub max_candidates: usize,
    /// Steps of bundle adjustment over the whole map after a loop in a
    /// monocular map, where it gains most of the accuracy and takes most of the
    /// time (0.2 s for 140 keyframes). 0 leaves it at the pose graph.
    pub refine_iterations: usize,
    /// The loops closed so far.
    pub closures: Vec<LoopClosure>,
    /// `None` while `job` has it.
    search: Option<Search>,
    job: Option<Job>,
    workers: Option<Arc<rayon::ThreadPool>>,
}

/// What is known about the places of a map.
struct Search {
    links: Vec<Link>,
    /// Given by the caller, or trained on the keyframes themselves.
    index: Option<Index>,
    own_vocabulary: bool,
    /// Keyframes already looked at, and the first of them, which tells this
    /// map from another.
    seen: usize,
    first: Weak<RwLock<KeyFrame>>,
}

/// The public settings of a [`LoopCloser`], and the camera.
#[derive(Clone, Copy)]
struct Settings {
    k: CameraIntrinsics,
    min_inliers: usize,
    max_candidates: usize,
    refine_iterations: usize,
}

struct Index {
    database: BowDatabase,
    /// Keyframes there were when the vocabulary was trained.
    trained_on: usize,
}

/// An edge of the pose graph; what it measures is the present motion between
/// the two keyframes, except for a loop that is being closed.
#[derive(Clone, Copy)]
struct Link {
    from: usize,
    to: usize,
    /// Order: translation, rotation, logarithm of the scale. In the unit that the map had
    /// around `from` when [`KeyFrame::scale`] was `unit`.
    information: SMatrix<f64, 7, 7>,
    unit: f64,
}

impl Link {
    /// The information in the unit that the map has now.
    fn information_in(&self, map: &WorldMap) -> SMatrix<f64, 7, 7> {
        let now = read(&map.keyframes[self.from]).scale;
        in_units_of(self.unit / now, self.information)
    }
}

/// An edge of the pose graph with what was measured: `nodes[from]^-1 * nodes[to]`.
#[derive(Clone, Copy)]
struct Edge {
    from: usize,
    to: usize,
    measured: Similarity3<f64>,
    information: SMatrix<f64, 7, 7>,
}

/// What it takes to accept a place.
#[derive(Clone, Copy)]
struct Demands {
    min_inliers: usize,
    /// The unit of one of the two places is not the metre: the scale has to be found too.
    monocular: bool,
    /// The place is the one where tracking was lost a moment ago. It is worth more
    /// effort, its points may be bad, and a guess will do if they do not tell the scale.
    at_a_gap: bool,
}

/// A keyframe that was found in another place of the map.
struct Located {
    keyframe: usize,
    /// The keyframe of the place.
    around: usize,
    /// Camera of `keyframe` to the world, by the points of the place. Its scale is
    /// their unit of length in the unit that `keyframe` has now.
    pose: Similarity3<f64>,
    /// What the points say about the logarithm of that scale. Zero: nothing.
    scale_information: f64,
    /// (map point of the place, feature of `keyframe`).
    pairs: Vec<(usize, usize)>,
    /// All points of the place.
    points: Vec<usize>,
}

/// A loop that has not been closed yet.
struct Found {
    covisible: Covisibility,
    /// Neither place is metric.
    monocular: bool,
    place: Verified,
}

/// A verified candidate.
struct Verified {
    matched: usize,
    query: usize,
    /// One of the two, in the place of the other.
    found: Located,
}

impl Verified {
    /// The motion that takes the map around `query` to where the old part of the map
    /// says it is.
    fn onto_old(&self, map: &WorldMap) -> Similarity3<f64> {
        let node = to_node(&world_to_camera(map, self.found.keyframe));
        if self.found.keyframe == self.query {
            self.found.pose * node.inverse()
        } else {
            node * self.found.pose.inverse()
        }
    }
}

impl Default for LoopCloser {
    fn default() -> Self {
        Self::new()
    }
}

impl LoopCloser {
    /// A loop closer that trains its vocabulary on the keyframes of the map,
    /// again each time their number has doubled.
    pub fn new() -> Self {
        Self::with_search(Search::new(None))
    }

    /// With a vocabulary trained beforehand, which costs nothing at run time
    /// and gives the same words in every run.
    pub fn with_vocabulary(vocabulary: Vocabulary) -> Self {
        Self::with_search(Search::new(Some(vocabulary)))
    }

    fn with_search(search: Search) -> Self {
        Self {
            min_inliers: 40,
            max_candidates: 3,
            refine_iterations: 25,
            closures: Vec::new(),
            search: Some(search),
            job: None,
            workers: None,
        }
    }

    fn settings(&self, k: CameraIntrinsics) -> Settings {
        Settings {
            k,
            min_inliers: self.min_inliers,
            max_candidates: self.max_candidates,
            refine_iterations: self.refine_iterations,
        }
    }

    /// The search, unless a job has it, made ready for `map`.
    fn search_in(&mut self, map: &WorldMap) -> Option<&mut Search> {
        let search = self.search.as_mut()?;
        if !search.knows(map) {
            search.forget(map);
            self.closures.clear();
        }
        Some(search)
    }

    /// Look for a loop at the newest keyframe, and close it.
    ///
    /// Does nothing if there is no new keyframe since the last call. On success
    /// the poses of the keyframes, the map points and the pose and velocity of
    /// `tracker` have been corrected, and map point indices have changed.
    pub fn process_keyframe(
        &mut self,
        tracker: &mut Tracker,
        map: &mut WorldMap,
    ) -> Option<LoopClosure> {
        // Only [`crate::Slam`] leaves work in the background.
        let waited_for = self.wait(tracker, map);
        let settings = self.settings(tracker.intrinsics);
        let n = map.keyframes.len();
        let search = self.search_in(map).filter(|_| n > 0)?;
        if n == search.seen {
            return waited_for;
        }
        search.seen = n;
        let correction = search
            .find(&settings, map, n - 1)
            .and_then(|found| search.close(&settings, &mut map.copy(), &found, true));
        match correction {
            Some(correction) => self.apply(correction, tracker, map),
            None => waited_for,
        }
    }

    /// Take a correction over into the map, which may have grown since.
    fn apply(
        &mut self,
        correction: Correction,
        tracker: &mut Tracker,
        map: &mut WorldMap,
    ) -> Option<LoopClosure> {
        let k = tracker.intrinsics;
        let (motion, closure) = correction.apply(&k, map, tracker.keyframe);
        tracker.apply_correction(&motion, map);
        self.closures.extend(closure.clone());
        closure
    }
}

impl Search {
    fn new(vocabulary: Option<Vocabulary>) -> Self {
        Self {
            links: Vec::new(),
            own_vocabulary: vocabulary.is_none(),
            index: vocabulary.map(|v| Index::new(v, 0)),
            seen: 0,
            first: Weak::new(),
        }
    }

    /// Whether `map` is the one searched so far. It is not if it was replaced or cleared.
    fn knows(&self, map: &WorldMap) -> bool {
        map.keyframes.len() >= self.seen
            && match map.keyframes.first() {
                Some(first) => self.first.as_ptr() == Arc::as_ptr(first),
                None => self.seen == 0,
            }
    }

    /// Start anew with `map`.
    fn forget(&mut self, map: &WorldMap) {
        let vocabulary = self.index.take().map(|i| i.database.vocabulary().clone());
        *self = Self::new(vocabulary.filter(|_| !self.own_vocabulary));
        if let Some(first) = map.keyframes.first() {
            self.first = Arc::downgrade(first);
        }
    }

    /// Look for a place that keyframe `query` shares with an earlier time.
    fn find(&mut self, settings: &Settings, map: &WorldMap, query: usize) -> Option<Found> {
        self.update_index(map);
        if query + 1 < MIN_KEYFRAMES {
            return None;
        }
        let covisible = Covisibility::new(map);
        let here = map.part_of(query);
        let here_is_metric = map.is_metric(here);
        let is_metric = |keyframe: usize| match map.part_of(keyframe) {
            part if part == here => here_is_metric,
            part => map.is_metric(part),
        };
        let demands = Demands {
            min_inliers: settings.min_inliers,
            monocular: !here_is_metric,
            at_a_gap: false,
        };
        let at_a_gap = Demands {
            min_inliers: settings.min_inliers.div_ceil(2),
            at_a_gap: true,
            ..demands
        };
        let verify = |c, mut demands: Demands| {
            demands.monocular |= !is_metric(c);
            verify(&settings.k, map, &covisible, query, c, demands)
        };
        // The first of them that is right, whichever is done first.
        let place = before_the_gap(map, query)
            .into_par_iter()
            .find_map_first(|c| verify(c, at_a_gap))
            .or_else(|| {
                self.candidates(map, &covisible, query, settings.max_candidates)
                    .into_par_iter()
                    .find_map_first(|c| verify(c, demands))
            })?;
        Some(Found {
            monocular: !here_is_metric && !is_metric(place.matched),
            covisible,
            place,
        })
    }

    /// Correct `map` by a loop found in it, and adjust all of it if `refine` and most of it
    /// has no depth. What changed is returned, for the map that this one is a copy of.
    fn close(
        &mut self,
        settings: &Settings,
        map: &mut WorldMap,
        found: &Found,
        refine: bool,
    ) -> Option<Correction> {
        let k = &settings.k;
        let place = &found.place;
        let query = place.query;
        let before = Before::new(map);
        let joined = map.part_of(query) != map.part_of(place.matched);
        let closing = closing_edge(k, map, &place.found);
        let unit = read(&map.keyframes[closing.from]).scale;
        let mut motions = if joined {
            join_parts(map, place)
        } else {
            correct_map(k, map, &self.links, &closing, query, found.monocular)?
        };
        self.links.push(Link {
            from: closing.from,
            to: closing.to,
            information: closing.information,
            unit,
        });
        let around = found.covisible.points_around(map, place.matched);
        let links = merge_sides(k, map, &found.covisible, place);
        if refine
            && mostly_without_depth(map, query)
            && let Some(unit) = refine_map(k, map, query, settings.refine_iterations)
        {
            before.refined(map, &mut motions, &unit);
        }
        let closed = Closed::new(&before, links, around, place, joined);
        Some(Correction::new(before, map, motions, Some(closed)))
    }

    fn update_index(&mut self, map: &WorldMap) {
        let n = map.keyframes.len();
        let stale = self.index.as_ref().is_none_or(|i| n >= 2 * i.trained_on);
        if self.own_vocabulary && stale {
            if n < MIN_KEYFRAMES {
                return;
            }
            let total: usize = map
                .keyframes
                .iter()
                .map(|k| read(k).descriptors.len())
                .sum();
            let step = total.div_ceil(TRAINING_DESCRIPTORS).max(1);
            let mut sample = Vec::with_capacity(total / step + 1);
            let mut at = 0;
            for kf in &map.keyframes {
                for d in &read(kf).descriptors.descriptors {
                    if at % step == 0 {
                        sample.push(d.data.clone());
                    }
                    at += 1;
                }
            }
            if sample.is_empty() {
                return;
            }
            let words = WORDS.min(sample.len());
            let vocabulary = Vocabulary::train(&sample, words, TRAINING_ITERATIONS, 1);
            self.index = Some(Index::new(vocabulary, n));
        }
        let Some(index) = &mut self.index else { return };
        for i in index.database.len()..n {
            let kf = read(&map.keyframes[i]);
            let data: Vec<&[u8]> = slices(&kf.descriptors);
            let bow = BowVector::from_descriptors(index.database.vocabulary(), &data);
            index.database.add_vector(i, bow);
        }
        index.database.build();
    }

    /// Keyframes that look like `query` and are not connected to it, best
    /// first, no two of them neighbours.
    fn candidates(
        &self,
        map: &WorldMap,
        covisible: &Covisibility,
        query: usize,
        max: usize,
    ) -> Vec<usize> {
        let Some(index) = &self.index else {
            return Vec::new();
        };
        let mut connected: BTreeSet<usize> = covisible.row(map, query).keys().copied().collect();
        connected.insert(query);
        for i in covisible.neighbours(map, query) {
            connected.extend(covisible.neighbours(map, i));
        }
        let (_, bow) = &index.database.entries()[query];
        let similar = index.database.query(bow, index.database.len());
        let mut chosen: Vec<usize> = Vec::new();
        for (i, _) in similar {
            if chosen.len() == max {
                break;
            }
            if connected.contains(&i) {
                continue;
            }
            if chosen
                .iter()
                .all(|c| covisible.count(map, *c, i) < MIN_SHARED)
            {
                chosen.push(i);
            }
        }
        chosen
    }
}

impl Index {
    fn new(vocabulary: Vocabulary, trained_on: usize) -> Self {
        Self {
            database: BowDatabase::new(vocabulary),
            trained_on,
        }
    }
}

fn read<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(|e| e.into_inner())
}

fn write<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write().unwrap_or_else(|e| e.into_inner())
}

fn slices(descriptors: &cv_features::Descriptors) -> Vec<&[u8]> {
    descriptors
        .descriptors
        .iter()
        .map(|d| d.data.as_slice())
        .collect()
}

/// If `query` is one of the first keyframes of a part of the map: the last keyframes
/// of the part before it, which is not joined to it yet. The camera saw them a moment
/// ago, so they are worth a try whatever they look like, and fewer points are enough.
fn before_the_gap(map: &WorldMap, query: usize) -> Vec<usize> {
    let part = map.part_of(query);
    let first = (0..=query)
        .rev()
        .take_while(|&i| map.part_of(i) == part)
        .last()
        .unwrap_or(query);
    if query - first >= GAP_KEYFRAMES {
        return Vec::new();
    }
    GAP_STEPS
        .iter()
        .filter_map(|s| first.checked_sub(*s))
        .filter(|&i| map.part_of(i) != part)
        .collect()
}

fn world_to_camera(map: &WorldMap, keyframe: usize) -> Pose {
    keyframe_world_to_camera(&read(&map.keyframes[keyframe]).pose)
}

/// Camera to world as a node of the pose graph: `scale` is the length in the
/// world of one unit of the camera's own part of the map.
fn to_node(world_to_camera: &Pose) -> Similarity3<f64> {
    let c2w = world_to_camera.inverse();
    Similarity3::from_parts(Translation3::from(c2w.translation), c2w.rotation, 1.0)
}

/// Back to a rigid pose; the scale has no meaning for a camera.
fn from_node(node: &Similarity3<f64>) -> Pose {
    Pose::from_quat_translation(node.isometry.rotation, node.isometry.translation.vector).inverse()
}

/// How many map points each pair of keyframes shares, before the loop closes.
/// Counted for one keyframe at a time: most of the time there is no loop, and
/// the few keyframes around the newest one are enough to see that.
struct Covisibility {
    rows: Vec<OnceLock<BTreeMap<usize, usize>>>,
}

impl Covisibility {
    fn new(map: &WorldMap) -> Self {
        Self {
            rows: vec![OnceLock::new(); map.keyframes.len()],
        }
    }

    /// The keyframes that observe a point `a` observes, and how many of them.
    fn row(&self, map: &WorldMap, a: usize) -> &BTreeMap<usize, usize> {
        self.rows[a].get_or_init(|| {
            let mut row = BTreeMap::new();
            for id in read(&map.keyframes[a]).map_points.iter().flatten() {
                let Some(p) = map.points.get(*id as usize) else {
                    continue;
                };
                for &(b, _) in &read(p).observations {
                    let b = b as usize;
                    if b != a && b < self.rows.len() {
                        *row.entry(b).or_insert(0) += 1;
                    }
                }
            }
            row
        })
    }

    fn count(&self, map: &WorldMap, a: usize, b: usize) -> usize {
        self.row(map, a).get(&b).copied().unwrap_or(0)
    }

    fn neighbours(&self, map: &WorldMap, a: usize) -> impl Iterator<Item = usize> + '_ {
        self.row(map, a)
            .iter()
            .filter(|(_, n)| **n >= MIN_SHARED)
            .map(|(b, _)| *b)
    }

    /// `keyframe` and some of its neighbours, evenly from the one that shares the
    /// most points with it to the one that shares the fewest: the nearest ones show
    /// hardly anything else.
    fn views_around(&self, map: &WorldMap, keyframe: usize) -> Vec<usize> {
        let mut near: Vec<usize> = self.neighbours(map, keyframe).collect();
        near.sort_by_key(|&i| (std::cmp::Reverse(self.count(map, keyframe, i)), i));
        let step = near.len().div_ceil(MATCHED_NEIGHBOURS).max(1);
        std::iter::once(keyframe)
            .chain(near.into_iter().step_by(step))
            .collect()
    }

    /// The points `keyframe` and its neighbours observe, in map order.
    fn points_around(&self, map: &WorldMap, keyframe: usize) -> Vec<usize> {
        let mut ids: Vec<usize> = std::iter::once(keyframe)
            .chain(self.neighbours(map, keyframe))
            .flat_map(|i| {
                let kf = read(&map.keyframes[i]);
                kf.map_points
                    .iter()
                    .flatten()
                    .map(|id| *id as usize)
                    .collect::<Vec<_>>()
            })
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }
}

/// Find keyframe `query` in the part of the map around `candidate`, or the other way
/// round: which of the two has the better points depends on how the camera moved
/// there. A part of the map ends where the tracker ran out of points, so its last
/// keyframes can only be found in what comes later. Elsewhere the two have to agree, and
/// one without the other needs half as many points again.
fn verify(
    k: &CameraIntrinsics,
    map: &WorldMap,
    covisible: &Covisibility,
    query: usize,
    candidate: usize,
    demands: Demands,
) -> Option<Verified> {
    let (there, back) = rayon::join(
        || locate(k, map, covisible, query, candidate, demands),
        || locate(k, map, covisible, candidate, query, demands),
    );
    let mut demands = demands;
    if !demands.at_a_gap {
        if let (Some(there), Some(back)) = (&there, &back) {
            let turn = |l: &Located| {
                let around = to_node(&world_to_camera(map, l.around)).isometry.rotation;
                around.inverse() * l.pose.isometry.rotation
            };
            if (turn(there) * turn(back)).angle() > MAX_DISAGREEMENT {
                return None;
            }
        } else {
            demands.min_inliers += demands.min_inliers / 2;
        }
    }
    let accepted = |l: Located| Some(l).filter(|l| is_enough(k, map, l, demands));
    let found = there
        .and_then(accepted)
        .or_else(|| back.and_then(accepted))?;
    Some(Verified {
        matched: candidate,
        query,
        found,
    })
}

/// Whether what agrees on the place of a keyframe is enough for a loop.
fn is_enough(k: &CameraIntrinsics, map: &WorldMap, l: &Located, demands: Demands) -> bool {
    let kf = read(&map.keyframes[l.keyframe]);
    l.pairs.len() >= demands.min_inliers
        && spread(k, &kf.descriptors, &l.pairs) >= MIN_SPREAD
        && (l.scale_information > 0.0 || !demands.monocular)
}

/// The features of `keyframe` that look like a map point observed by one of
/// `around`, each with the most similar one: `(map point, feature)`.
///
/// Each keyframe of `around` is matched for itself. All their points together
/// would hold the same corner several times, which the ratio test takes for doubt.
fn matches_around(map: &WorldMap, keyframe: &KeyFrame, around: &[usize]) -> Vec<(usize, usize)> {
    let query = slices(&keyframe.descriptors);
    let mut best: Vec<Option<(u32, usize)>> = vec![None; query.len()];
    for &i in around {
        let old = read(&map.keyframes[i]);
        let with_point: Vec<(usize, &[u8])> = old
            .map_points
            .iter()
            .enumerate()
            .filter_map(|(f, p)| p.map(|_| (f, old.descriptors.descriptors[f].data.as_slice())))
            .collect();
        for (f, q) in local_map::match_descriptors(&query, &with_point) {
            let distance = hamming_distance(&old.descriptors.descriptors[f].data, query[q]);
            if let Some(point) = old.map_points[f]
                && best[q].is_none_or(|(d, _)| distance < d)
            {
                best[q] = Some((distance, point as usize));
            }
        }
    }
    let pair = |(q, b): (usize, Option<(u32, usize)>)| b.map(|(_, point)| (point, q));
    best.into_iter().enumerate().filter_map(pair).collect()
}

/// The pose of `keyframe`, which is near `pose`, by those of `points` that it sees, and
/// these as `(map point, feature)`. A point competes only with the features near its
/// projection.
fn find_near(
    k: &CameraIntrinsics,
    map: &WorldMap,
    keyframe: &KeyFrame,
    points: &[usize],
    pose: &Pose,
) -> (Pose, Vec<(usize, usize)>) {
    let features = &keyframe.descriptors;
    let pairs = local_map::match_by_projection(k, features, map, Some(points), pose, GUIDED_RADIUS);
    let seen = local_map::sightings(map, features, &keyframe.depths, &pairs);
    let Refined { pose, inliers, .. } = local_map::refine_pose(k, pose, None, &seen, INLIER_PX);
    let agree = pairs.into_iter().zip(inliers);
    (pose, agree.filter_map(|(p, ok)| ok.then_some(p)).collect())
}

/// The pose of `keyframe` by the points that the keyframes `around` observe, and how
/// many of the matches agree on it. `None` if there are too few matches.
fn coarse_pose(
    k: &CameraIntrinsics,
    map: &WorldMap,
    keyframe: &KeyFrame,
    around: &[usize],
) -> Option<(Pose, usize)> {
    let pairs = matches_around(map, keyframe, around);
    if pairs.len() < MIN_MATCHES {
        return None;
    }
    let (object, image) = correspondences(map, &keyframe.descriptors, &pairs);
    let (pose, inliers) =
        solve_pnp_ransac(&object, &image, k, None, 3.0, RANSAC_ITERATIONS).ok()?;
    Some((pose, inliers.iter().filter(|ok| **ok).count()))
}

/// Locate keyframe `keyframe` in the part of the map around `around`. This is what the
/// points say; whether to believe it is up to [`verify`].
fn locate(
    k: &CameraIntrinsics,
    map: &WorldMap,
    covisible: &Covisibility,
    keyframe: usize,
    around: usize,
    demands: Demands,
) -> Option<Located> {
    let kf = read(&map.keyframes[keyframe]);
    // Most candidates are wrong, and the keyframe alone is enough to see that. If it has
    // too few points to tell, or tells little, its neighbours are asked too.
    let least = if demands.monocular {
        MIN_COARSE_INLIERS
    } else {
        MIN_COARSE_INLIERS_WITH_DEPTH
    };
    let views = covisible.views_around(map, around);
    let mut coarse = coarse_pose(k, map, &kf, &views[..1]);
    let undecided = |n| (PROMISING..least).contains(&n);
    if demands.at_a_gap || coarse.is_none_or(|(_, n)| undecided(n)) {
        coarse = coarse_pose(k, map, &kf, &views);
    }
    let (coarse, _) = coarse.filter(|(_, n)| *n >= least)?;

    // With a pose, all the points around there can take part.
    let points = covisible.points_around(map, around);
    let (pose, pairs) = find_near(k, map, &kf, &points, &coarse);
    if pairs.len() < MIN_MATCHES {
        return None;
    }

    let mut scale = None;
    if demands.monocular {
        scale = measure_scale(map, &kf, &pose, &pairs);
        if scale.is_none() && demands.at_a_gap {
            scale = guess_scale(map, keyframe, &pose, &pairs);
        }
    }
    let (scale, scale_information) = scale.unwrap_or((1.0, 0.0));
    Some(Located {
        keyframe,
        around,
        pose: Similarity3::from_isometry(to_node(&pose).isometry, scale),
        scale_information,
        pairs,
        points,
    })
}

/// The unit of the place of `pairs` in that of `keyframe`, which is at `pose` there: how
/// much deeper the same corners are in its own part of the map. With it the information
/// about its logarithm. `None` if they do not tell.
fn measure_scale(
    map: &WorldMap,
    keyframe: &KeyFrame,
    pose: &Pose,
    pairs: &[(usize, usize)],
) -> Option<(f64, f64)> {
    let own = keyframe_world_to_camera(&keyframe.pose);
    let ratios: Vec<f64> = pairs
        .iter()
        .filter_map(|&(there, feature)| {
            let here = keyframe.map_points.get(feature).copied().flatten()? as usize;
            Some(depth_from(map, pose, there) / depth_from(map, &own, here))
        })
        .collect();
    let (scale, sigma, n) = common_ratio(ratios, MIN_SCALE_PAIRS)?;
    let information = n as f64 / sigma.max(LOG_DEPTH_SIGMA).powi(2);
    (information >= MIN_SCALE_INFORMATION).then_some((scale, information))
}

/// What most of at least `least` ratios of two lengths agree on, the standard deviation of
/// their logarithms if half of them may be anything, and how many ratios there are.
pub(crate) fn common_ratio(
    ratios: impl IntoIterator<Item = f64>,
    least: usize,
) -> Option<(f64, f64, usize)> {
    let possible = |ratio: &f64| ratio.is_finite() && *ratio > 0.0;
    let logs: Vec<f64> = (ratios.into_iter().filter(possible)).map(f64::ln).collect();
    if logs.len() < least {
        return None;
    }
    let middle = median(logs.clone())?;
    let sigma = 1.4826 * median(logs.iter().map(|l| (l - middle).abs()).collect())?;
    Some((middle.exp(), sigma, logs.len()))
}

/// The same, if the two parts of the map have hardly a corner in common: what a camera
/// sees a moment later is about as deep.
fn guess_scale(
    map: &WorldMap,
    keyframe: usize,
    pose: &Pose,
    pairs: &[(usize, usize)],
) -> Option<(f64, f64)> {
    let there = median(pairs.iter().map(|p| depth_from(map, pose, p.0)).collect())?;
    let here = local_map::keyframe_median_depth(map, keyframe)?;
    let scale = there / here;
    (scale.is_finite() && scale > 0.0).then_some((scale, GUESSED_SCALE_INFORMATION))
}

pub(crate) fn depth_from(map: &WorldMap, pose: &Pose, point: usize) -> f64 {
    pose.transform_point(&read(&map.points[point]).world_pos.cast())
        .z
}

fn median(mut values: Vec<f64>) -> Option<f64> {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied()
}

/// The standard deviation of the features in `pairs` across the direction in which they
/// are spread the least, as the tangent of an angle.
fn spread(
    k: &CameraIntrinsics,
    features: &cv_features::Descriptors,
    pairs: &[(usize, usize)],
) -> f64 {
    let at = |&(_, feature): &(usize, usize)| {
        let kp = features.descriptors[feature].keypoint;
        Vector2::new(kp.x / k.fx, kp.y / k.fy)
    };
    let n = pairs.len().max(1) as f64;
    let mean = pairs.iter().map(at).sum::<Vector2<f64>>() / n;
    let covariance = pairs
        .iter()
        .map(|p| (at(p) - mean) * (at(p) - mean).transpose())
        .sum::<Matrix2<f64>>()
        / n;
    covariance.symmetric_eigenvalues().min().max(0.0).sqrt()
}

fn correspondences(
    map: &WorldMap,
    descriptors: &cv_features::Descriptors,
    pairs: &[(usize, usize)],
) -> (Vec<Point3<f64>>, Vec<Point2<f64>>) {
    pairs
        .iter()
        .map(|&(point, feature)| {
            let kp = descriptors.descriptors[feature].keypoint;
            (
                read(&map.points[point]).world_pos.cast::<f64>(),
                Point2::new(kp.x, kp.y),
            )
        })
        .unzip()
}

/// How well one observation of a point at `p`, in the frame of the camera that
/// moves, ties that camera down: `J' J` of its pixel position by a small motion
/// (translation, rotation) of the camera, for an error of one pixel.
///
/// `depth` is that of the points around it. One that is much closer is a mistake, and
/// would outweigh all the others together.
fn observation_information(k: &CameraIntrinsics, p: &Vector3<f64>, depth: f64) -> Matrix6<f64> {
    if p.z <= NEAREST * depth {
        return Matrix6::zeros();
    }
    let (x, y, z) = (p.x, p.y, p.z);
    // The camera moves by t and turns by r, so the point moves by p x r - t.
    let by_point = Matrix2x3::new(k.fx, 0.0, -k.fx * x / z, 0.0, k.fy, -k.fy * y / z) / z;
    let mut j = Matrix2x6::zeros();
    j.fixed_columns_mut::<3>(0).copy_from(&-by_point);
    j.fixed_columns_mut::<3>(3)
        .copy_from(&(by_point * p.cross_matrix()));
    j.transpose() * j
}

/// The information of `n` observations that add up to `sum`. Few points, or
/// points in one corner of the image, leave some motion almost free; the pose
/// graph needs every direction to have some stiffness.
fn edge_information(
    k: &CameraIntrinsics,
    sum: &Matrix6<f64>,
    n: usize,
    depth: f64,
) -> SMatrix<f64, 7, 7> {
    let mut info = SMatrix::<f64, 7, 7>::zeros();
    info.fixed_view_mut::<6, 6>(0, 0).copy_from(sum);
    let n = n as f64;
    let floor = MIN_STIFFNESS * n * k.fx * k.fy;
    for i in 0..3 {
        info[(i, i)] += floor / (depth * depth);
        info[(i + 3, i + 3)] += floor;
    }
    info[(6, 6)] = n / (LOG_DEPTH_SIGMA * LOG_DEPTH_SIGMA);
    info
}

/// The information of an edge whose second keyframe gets a unit of its own, `scale` of
/// the present ones long: a small motion of it is measured in that unit.
fn in_units_of(scale: f64, mut information: SMatrix<f64, 7, 7>) -> SMatrix<f64, 7, 7> {
    for i in 0..3 {
        for j in 0..7 {
            information[(i, j)] *= scale;
            information[(j, i)] *= scale;
        }
    }
    information
}

/// What the recognised points say about how the two keyframes lie to each other. The
/// information is in the unit of the place where the keyframe was found.
fn closing_edge(k: &CameraIntrinsics, map: &WorldMap, found: &Located) -> Edge {
    let located = from_node(&found.pose);
    let depth = local_map::keyframe_median_depth(map, found.around).unwrap_or(1.0);
    let sum = found
        .pairs
        .iter()
        .map(|&(point, _)| {
            let p = located.transform_point(&read(&map.points[point]).world_pos.cast());
            observation_information(k, &p.coords, depth)
        })
        .sum();
    let mut information = edge_information(k, &sum, found.pairs.len(), depth);
    information[(6, 6)] = found.scale_information;
    Edge {
        from: found.around,
        to: found.keyframe,
        measured: to_node(&world_to_camera(map, found.around)).inverse() * found.pose,
        information,
    }
}

/// Move the later of two parts of the map to where `found` says it is, and make
/// them one. If only the later one is metric, the other gets its unit. Returns the
/// motion of each keyframe.
fn join_parts(map: &WorldMap, found: &Verified) -> Vec<Similarity3<f64>> {
    let onto = found.onto_old(map);
    let (here, there) = (map.part_of(found.query), map.part_of(found.matched));
    let (stays, moves, motion) = if there < here {
        (there, here, onto)
    } else {
        (here, there, onto.inverse())
    };
    let mut motions = vec![Similarity3::identity(); map.keyframes.len()];
    let mut carry_out = |part: usize, motion: &Similarity3<f64>| {
        for i in map.keyframes_of(part) {
            motions[i] = *motion;
        }
        move_part(map, part, stays, motion);
    };
    if map.is_metric(moves) && !map.is_metric(stays) {
        let unit = scaling_of(map, stays, 1.0 / motion.scaling());
        carry_out(stays, &unit);
        carry_out(moves, &(unit * motion));
    } else {
        carry_out(moves, &motion);
    }
    motions
}

/// The motion that makes everything in one part of the map `scale` times as long and
/// leaves its first keyframe where it is.
fn scaling_of(map: &WorldMap, part: usize, scale: f64) -> Similarity3<f64> {
    let first = (0..map.keyframes.len()).find(|&i| map.part_of(i) == part);
    let at = first.map_or(Vector3::zeros(), |i| {
        read(&map.keyframes[i]).pose.position.coords.cast()
    });
    let onto_itself = Translation3::from(at * (1.0 - scale));
    Similarity3::from_parts(onto_itself, UnitQuaternion::identity(), scale)
}

/// Give a part of the map another unit of length, of which the present one has `scale`.
/// Returns how its keyframes and points have moved.
pub(crate) fn change_unit(map: &mut WorldMap, part: usize, scale: f64) -> Similarity3<f64> {
    let motion = scaling_of(map, part, scale);
    move_part(map, part, part, &motion);
    for i in map.keyframes_of(part) {
        write(&map.keyframes[i]).scale *= scale;
    }
    map.unit_changes += 1;
    motion
}

/// Move everything in one part of the map, and make it belong to another.
fn move_part(map: &WorldMap, part: usize, to: usize, motion: &Similarity3<f64>) {
    let moving = map.keyframes_of(part);
    for p in &map.points {
        let mut p = write(p);
        if moving.binary_search(&(p.born_kf as usize)).is_ok() {
            p.world_pos = (motion * p.world_pos.cast::<f64>()).cast();
        }
    }
    for i in moving {
        let node = motion * to_node(&world_to_camera(map, i));
        let mut kf = write(&map.keyframes[i]);
        kf.pose = crate::tracking::keyframe_pose(&from_node(&node));
        kf.part = to;
    }
}

/// The keyframes that a correction in the part of `query` must not move: the first
/// one of that part, and all of the others.
fn held(map: &WorldMap, query: usize) -> Vec<bool> {
    let part = map.part_of(query);
    let mut first = true;
    (0..map.keyframes.len())
        .map(|i| map.part_of(i) != part || std::mem::take(&mut first))
        .collect()
}

/// Spread the disagreement over the keyframes, and move every point with the
/// keyframe that created it. Returns the motion of each keyframe.
///
/// An edge is as stiff in each direction as the points behind it make it. The
/// overlap at a loop is often a strip at the border of the image, which fixes
/// some directions well and others hardly at all.
fn correct_map(
    k: &CameraIntrinsics,
    map: &WorldMap,
    earlier: &[Link],
    closing: &Edge,
    query: usize,
    monocular: bool,
) -> Option<Vec<Similarity3<f64>>> {
    let nodes: Vec<Similarity3<f64>> = (0..map.keyframes.len())
        .map(|i| to_node(&world_to_camera(map, i)))
        .collect();
    let between = |a: usize, b: usize| nodes[a].inverse() * nodes[b];
    let mut edges = Vec::new();
    for i in 0..nodes.len() {
        let w2c = world_to_camera(map, i);
        let depth = local_map::keyframe_median_depth(map, i).unwrap_or(1.0);
        // The keyframes before this one, with the points both see.
        let mut shared: BTreeMap<usize, (Matrix6<f64>, usize)> = BTreeMap::new();
        for id in read(&map.keyframes[i]).map_points.iter().flatten() {
            let Some(p) = map.points.get(*id as usize) else {
                continue;
            };
            let p = read(p);
            let seen = w2c.transform_point(&p.world_pos.cast()).coords;
            let info = observation_information(k, &seen, depth);
            for &(j, _) in &p.observations {
                if (j as usize) < i {
                    let (sum, n) = shared.entry(j as usize).or_insert((Matrix6::zeros(), 0));
                    *sum += info;
                    *n += 1;
                }
            }
        }
        let mut add = |j: usize, (sum, n): &(Matrix6<f64>, usize)| {
            edges.push(Edge {
                from: j,
                to: i,
                measured: between(j, i),
                information: edge_information(k, sum, *n, depth),
            });
        };
        // Every neighbour; and whatever ties a keyframe without one.
        let mut alone = true;
        for (&j, edge) in shared.iter().filter(|(_, e)| e.1 >= MIN_SHARED) {
            add(j, edge);
            alone = false;
        }
        if alone && let Some((&j, edge)) = shared.iter().max_by_key(|(_, e)| e.1) {
            add(j, edge);
        }
    }
    edges.extend(earlier.iter().map(|link| Edge {
        from: link.from,
        to: link.to,
        measured: between(link.from, link.to),
        information: link.information_in(map),
    }));
    let trust = if monocular { CHAIN_TRUST } else { 1.0 };
    for edge in &mut edges {
        edge.information *= trust;
    }
    edges.push(Edge {
        information: in_units_of(closing.measured.scaling(), closing.information),
        ..*closing
    });

    let held = held(map, query);
    let corrected: Vec<Similarity3<f64>> = if monocular {
        let mut graph = SimilarityGraph::new();
        for (i, node) in nodes.iter().enumerate() {
            graph.add_node(i, *node);
        }
        for i in (0..nodes.len()).filter(|i| held[*i]) {
            graph.set_fixed(i);
        }
        for e in &edges {
            graph.add_edge(e.from, e.to, e.measured, e.information, RobustKernel::None);
        }
        graph.optimize(POSE_GRAPH_ITERATIONS).ok()?;
        (0..nodes.len()).map(|i| graph.nodes[&i]).collect()
    } else {
        let mut graph = PoseGraph::new();
        for (i, node) in nodes.iter().enumerate() {
            graph.add_node(i, node.isometry);
        }
        for i in (0..nodes.len()).filter(|i| held[*i]) {
            graph.set_fixed(i);
        }
        for e in edges {
            let info = e.information.fixed_view::<6, 6>(0, 0).into_owned();
            graph.add_edge(e.from, e.to, e.measured.isometry, info);
        }
        graph.optimize(POSE_GRAPH_ITERATIONS).ok()?;
        (0..nodes.len())
            .map(|i| Similarity3::from_isometry(graph.nodes[&i], 1.0))
            .collect()
    };

    let moves: Vec<Similarity3<f64>> = corrected
        .iter()
        .zip(&nodes)
        .map(|(new, old)| new * old.inverse())
        .collect();
    for (kf, node) in map.keyframes.iter().zip(&corrected) {
        write(kf).pose = crate::tracking::keyframe_pose(&from_node(node));
    }
    for p in &map.points {
        let mut p = write(p);
        if let Some(m) = moves.get(p.born_kf as usize) {
            p.world_pos = (m * p.world_pos.cast::<f64>()).cast();
        }
    }
    Some(moves)
}

/// A keyframe, and the `(map point, feature)` pairs that were linked in it.
type Links<P> = Vec<(usize, Vec<(P, usize)>)>;

/// Link the corners that both sides of the loop observe. Returns what was linked, with
/// the numbers the points had before.
fn merge_sides(
    k: &CameraIntrinsics,
    map: &mut WorldMap,
    covisible: &Covisibility,
    verified: &Verified,
) -> Links<usize> {
    let found = &verified.found;
    link(map, found.keyframe, &found.pairs);
    let mut links = vec![(found.keyframe, found.pairs.clone())];
    // The keyframes next to the two see the same place, and more of it. Each has to
    // agree on a pose with the points of the other side, like the first one.
    let sides = [
        (found.keyframe, found.points.clone()),
        (found.around, covisible.points_around(map, found.keyframe)),
    ];
    for (side, points) in sides {
        let near: Vec<usize> = std::iter::once(side)
            .chain(covisible.neighbours(map, side))
            .collect();
        for i in near {
            let alive: Vec<usize> = points
                .iter()
                .copied()
                .filter(|&p| !read(&map.points[p]).observations.is_empty())
                .collect();
            let pose = world_to_camera(map, i);
            let (_, pairs) = find_near(k, map, &read(&map.keyframes[i]), &alive, &pose);
            if pairs.len() >= MIN_MATCHES {
                link(map, i, &pairs);
                links.push((i, pairs));
            }
        }
    }
    // Zero: only the points that have been merged into another.
    local_map::cull_under_observed(map, 0);
    links
}

/// Make features of a keyframe observations of map points: `(map point, feature)`. A
/// feature that has another point shows that the two are one. The older one stays.
fn link(map: &mut WorldMap, keyframe: usize, pairs: &[(usize, usize)]) {
    let id = keyframe as u64;
    for &(point, feature) in pairs {
        let own = read(&map.keyframes[keyframe]).map_points[feature];
        let known = read(&map.points[point])
            .observations
            .iter()
            .any(|o| o.0 == id);
        match own.map(|own| own as usize) {
            Some(own) if own == point => {}
            // The keyframe sees both, so they are two corners.
            Some(_) if known => {}
            Some(own) => {
                let age = |i: usize| read(&map.points[i]).created_at;
                let (old, new) = if age(own) < age(point) {
                    (own, point)
                } else {
                    (point, own)
                };
                local_map::merge_into(map, old, new);
            }
            None if !known => {
                write(&map.points[point]).observations.push((id, feature));
                write(&map.keyframes[keyframe]).map_points[feature] = Some(point as u64);
            }
            None => {}
        }
    }
}

/// Adjust all keyframes and points in the part of the map around `query` to all
/// observations, with the first keyframe held in place. Returns by how much the scale of
/// each keyframe was corrected on top, or `None` if nothing changed.
///
/// The pose graph has only one measurement of the loop, from the first overlap;
/// here every corner that the two sides share now counts.
///
/// For maps [without depth](mostly_without_depth) only. The points of an RGB-D map have
/// their place from the depth image already, and adjusting them as well (with the depths as
/// measurements) made five of six test sequences worse and one better. If a few of the
/// points have a depth, they tell in the end how long the metre is now.
fn refine_map(
    k: &CameraIntrinsics,
    map: &WorldMap,
    query: usize,
    iterations: usize,
) -> Option<Vec<f64>> {
    if iterations == 0 {
        return None;
    }
    let mut problem = BundleProblem::new(*k);
    let before: Vec<Pose> = (0..map.keyframes.len())
        .map(|i| world_to_camera(map, i))
        .collect();
    let held = held(map, query);
    for (pose, held) in before.iter().zip(&held) {
        problem.add_camera(*pose, *held);
    }
    // A point seen once says nothing about the poses. It follows its keyframe.
    let mut adjusted = Vec::new();
    let mut following = Vec::new();
    let part = map.points_of(map.part_of(query));
    for i in part.unwrap_or_else(|| (0..map.points.len()).collect()) {
        let p = read(&map.points[i]);
        if p.observations.len() < 2 {
            following.push(i);
            continue;
        }
        let point = problem.add_point(p.world_pos.cast());
        adjusted.push(i);
        for &(kf_id, feature) in &p.observations {
            let Some(kf) = map.keyframes.get(kf_id as usize) else {
                continue;
            };
            let kf = read(kf);
            let Some(d) = kf.descriptors.descriptors.get(feature) else {
                continue;
            };
            let pixel = Point2::new(d.keypoint.x, d.keypoint.y);
            problem.add_observation(kf_id as usize, point, pixel);
        }
    }
    let options = BundleOptions {
        max_iterations: iterations,
        kernel: RobustKernel::Huber(INLIER_PX),
        cost_tolerance: REFINE_TOLERANCE,
        ..BundleOptions::default()
    };
    match problem.solve(&options) {
        Ok(report) if report.final_cost < report.initial_cost => {}
        _ => return None,
    }

    for ((kf, camera), held) in map.keyframes.iter().zip(&problem.cameras).zip(&held) {
        if !held {
            write(kf).pose = crate::tracking::keyframe_pose(&camera.pose);
        }
    }
    for (&i, x) in adjusted.iter().zip(&problem.points) {
        write(&map.points[i]).world_pos = x.cast();
    }
    for i in following {
        let mut p = write(&map.points[i]);
        let at = p.born_kf as usize;
        if let (Some(old), Some(new)) = (before.get(at), problem.cameras.get(at)) {
            let in_camera = old.transform_point(&p.world_pos.cast());
            p.world_pos = new.pose.inverse().transform_point(&in_camera).cast();
        }
    }

    let measured = |&i: &usize| {
        let p = read(&map.points[i]);
        let (metres, from) = (p.depth_m?, problem.cameras.get(p.born_kf as usize)?);
        drop(p);
        Some(f64::from(metres) / depth_from(map, &from.pose, i))
    };
    let mut metres = common_ratio(adjusted.iter().filter_map(measured), MIN_SCALE_PAIRS);
    if metres.is_none() && map.is_inertial(map.part_of(query)) {
        // The images do not hold the scale that the IMU gave. Steps between keyframes do.
        let keyframes = map.keyframes_of(map.part_of(query));
        let steps = keyframes.windows(2).filter_map(|pair| {
            let way = |poses: [&Pose; 2]| {
                let [a, b] = poses.map(|p| p.inverse().translation);
                (b - a).norm()
            };
            let was = way([&before[pair[0]], &before[pair[1]]]);
            let now = way([0, 1].map(|i| &problem.cameras[pair[i]].pose));
            (was > 0.0 && now > 0.0).then_some(was / now)
        });
        metres = common_ratio(steps, 1);
    }
    let mut unit = vec![1.0; map.keyframes.len()];
    if let Some((metres, ..)) = metres {
        let part = map.part_of(query);
        for i in map.keyframes_of(part) {
            unit[i] = metres;
        }
        move_part(map, part, part, &scaling_of(map, part, metres));
    }
    Some(unit)
}

/// Whether most points in the part of the map around `query` were triangulated, and not
/// measured by a depth image.
fn mostly_without_depth(map: &WorldMap, query: usize) -> bool {
    let part = map.points_of(map.part_of(query));
    let points = part.unwrap_or_else(|| (0..map.points.len()).collect());
    let without = |i: &&usize| read(&map.points[**i]).depth_m.is_none();
    2 * points.iter().filter(without).count() > points.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mapping::MapExt;
    use nalgebra::{Isometry3, Matrix3, SVector, Vector6};

    #[test]
    fn information_of_an_observation_matches_finite_differences() {
        let k = CameraIntrinsics::new(300.0, 280.0, 160.0, 120.0, 320, 240);
        let p = Point3::new(0.7, -0.4, 2.5);
        // Pixel of the point after the camera has moved by `e` in its own frame.
        let pixel = |e: Vector6<f64>| {
            let motion = Isometry3::from_parts(
                Translation3::new(e[0], e[1], e[2]),
                UnitQuaternion::from_scaled_axis(Vector3::new(e[3], e[4], e[5])),
            );
            let q = motion.inverse_transform_point(&p);
            Point2::new(k.fx * q.x / q.z, k.fy * q.y / q.z)
        };
        let h = 1e-6;
        let mut j = Matrix2x6::zeros();
        for c in 0..6 {
            let step = Vector6::ith(c, h);
            j.set_column(c, &((pixel(step) - pixel(-step)) / (2.0 * h)));
        }
        let expected = j.transpose() * j;
        let got = observation_information(&k, &p.coords, p.z);
        assert!((got - expected).norm() < 1e-6 * expected.norm());
        assert_eq!(
            observation_information(&k, &Vector3::new(0.0, 0.0, -1.0), 1.0),
            Matrix6::zeros()
        );
        // A false point right in front of the camera would outweigh everything.
        assert_eq!(
            observation_information(&k, &Vector3::new(0.0, 0.0, 0.1), 2.0),
            Matrix6::zeros()
        );
    }

    /// The pixels do not care in which unit the camera moved.
    #[test]
    fn information_follows_the_unit_of_the_keyframe() {
        let k = CameraIntrinsics::new(300.0, 280.0, 160.0, 120.0, 320, 240);
        let sum = observation_information(&k, &Vector3::new(0.7, -0.4, 2.5), 2.5);
        let information = edge_information(&k, &sum, 1, 2.5);
        let scale = 40.0;
        let own = SVector::<f64, 7>::from([0.01, -0.02, 0.03, 0.004, 0.005, -0.006, 0.1]);
        let mut present = own;
        present.fixed_rows_mut::<3>(0).scale_mut(scale);
        let cost = present.dot(&(information * present));
        let got = own.dot(&(in_units_of(scale, information) * own));
        assert!((got / cost - 1.0).abs() < 1e-12, "{got} {cost}");
    }

    /// Images alone do not tell the scale of a map. If a few of its points were measured, they
    /// tell it, however long the map has become since.
    #[test]
    fn adjusting_a_map_with_a_few_depths_ends_in_metres() {
        const TOO_LONG: f64 = 1.25;
        let k = CameraIntrinsics::new(300.0, 280.0, 160.0, 120.0, 320, 240);
        let descriptor = cv_core::Descriptor::new;
        let mut map = WorldMap::new();
        let point = |i: usize| {
            let (column, row) = ((i % 8) as f64, (i / 8) as f64);
            let z = 3.0 + 0.4 * ((3 * i) % 7) as f64;
            Point3::new((column - 3.5) * 0.4, (row - 2.0) * 0.4, z)
        };
        for i in 0..40 {
            let place = (point(i) * TOO_LONG).cast();
            let mut p = crate::MapPoint::new(i as u64, place, vec![0; 32]);
            // Seen from the first keyframe, at the origin.
            p.depth_m = (i % 3 == 0).then_some(point(i).z as f32);
            p.observations = (0..3).map(|kf| (kf, i)).collect();
            map.add_point(p);
            write(&map.points[i]).born_kf = 0;
        }
        let truth = |kf: u64| Vector3::new(-0.3 * kf as f64, 0.1 * kf as f64, 0.0);
        for id in 0..3 {
            let mut seen = cv_features::Descriptors::new();
            for i in 0..40 {
                let p = point(i) + truth(id);
                let (u, v) = (k.fx * p.x / p.z + k.cx, k.fy * p.y / p.z + k.cy);
                seen.push(descriptor(vec![0; 32], cv_core::KeyPoint::new(u, v)));
            }
            // The last two are a little off, so that there is something to adjust.
            let off = Vector3::new(0.0, 0.0, 0.01 * id as f64);
            let pose = Pose::new(Matrix3::identity(), truth(id) * TOO_LONG + off);
            let pose = crate::tracking::keyframe_pose(&pose);
            let mut kf = KeyFrame::new(id, pose, cv_core::KeyPoints::default(), seen);
            kf.map_points = (0..40).map(Some).collect();
            map.keyframes.push(Arc::new(RwLock::new(kf)));
        }

        let unit = refine_map(&k, &map, 2, 50).expect("nothing changed");
        assert!(
            unit.iter().all(|u| (u * TOO_LONG - 1.0).abs() < 0.02),
            "{unit:?}"
        );
        for id in 0..3 {
            let off = world_to_camera(&map, id as usize).translation - truth(id);
            assert!(off.norm() < 1e-3, "keyframe {id}: {off}");
        }
        let off = read(&map.points[39]).world_pos.cast::<f64>() - point(39);
        assert!(off.norm() < 5e-3, "{off}");
    }

    /// A loop that was closed counts as much after the map has got another unit as if it
    /// had been closed in that unit.
    #[test]
    fn a_link_follows_the_unit_of_the_map() {
        let k = CameraIntrinsics::new(300.0, 280.0, 160.0, 120.0, 320, 240);
        let information = |unit: f64| {
            let seen = Vector3::new(0.7, -0.4, 2.5) * unit;
            let depth = 2.5 * unit;
            edge_information(&k, &observation_information(&k, &seen, depth), 1, depth)
        };
        let pose = Pose::new(Matrix3::identity(), Vector3::new(1.0, 2.0, 3.0));
        let mut map = WorldMap::new();
        for id in 0..2 {
            let mut kf = KeyFrame::new(
                id,
                crate::tracking::keyframe_pose(&pose),
                cv_core::KeyPoints::default(),
                cv_features::Descriptors::new(),
            );
            kf.scale = 3.0;
            map.keyframes.push(Arc::new(RwLock::new(kf)));
        }
        let link = Link {
            from: 0,
            to: 1,
            information: information(1.0),
            unit: 3.0,
        };
        let scale = 0.04;
        let motion = change_unit(&mut map, 0, scale);
        assert_eq!(motion.scaling(), scale);
        assert_eq!(map.unit_changes, 1);
        // The first keyframe, at which this one is too, has stayed.
        let off = world_to_camera(&map, 1).translation - pose.translation;
        assert!(off.norm() < 1e-6, "{off}");
        let (got, expected) = (link.information_in(&map), information(scale));
        assert!((got - expected).norm() < 1e-9 * expected.norm());
    }
}
