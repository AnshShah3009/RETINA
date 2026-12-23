//! Loop closure: recognise a place the camera has been to before, measure the
//! drift since then, and take it out of the map.
//!
//! [`LoopCloser::process_keyframe`] does this after each new keyframe:
//!
//! 1. *Candidates*: the keyframes with the most similar bag of words
//!    ([`cv_features::retrieval`]), leaving out those that already share map
//!    points with the new one or with its neighbours.
//! 2. *Verification*: the new keyframe is located by PnP against the map
//!    points around the candidate. Similar words are only a hint; a loop needs
//!    [`LoopCloser::min_inliers`] points that agree on one pose. In a
//!    monocular map the ratio between the depths of the same corners in the
//!    old and the new part of the map is the drift in scale.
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
//! whole to where the place says it is.
//!
//! The candidate search with an inverted file and the grouping by shared points
//! follow Gálvez-López and Tardós, "Bags of Binary Words for Fast Place
//! Recognition in Image Sequences" (2012); the scale-aware pose graph follows
//! Strasdat, Montiel and Davison, "Scale Drift-Aware Large Scale Monocular
//! SLAM" (2010).
//!
//! [`crate::Slam`] closes loops by itself:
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
//! for loop_ in &slam.loop_closer.as_ref().unwrap().closures {
//!     println!("keyframe {} came back to {}", loop_.keyframe, loop_.matched);
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use crate::local_map::{self, keyframe_world_to_camera};
use crate::tracking::Tracker;
use crate::types::{KeyFrame, WorldMap};
use cv_calib3d::solve_pnp_ransac;
use cv_core::{CameraIntrinsics, Pose};
use cv_features::retrieval::{BowDatabase, BowVector, Vocabulary};
use cv_optimize::bundle_adjustment::{BundleOptions, BundleProblem};
use cv_optimize::pose_graph::{PoseGraph, SimilarityGraph};
use cv_optimize::robust_kernel::RobustKernel;
use nalgebra::{
    Matrix2x3, Matrix2x6, Matrix6, Point2, Point3, SMatrix, Similarity3, Translation3, Vector3,
};
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard, Weak};

/// Map points two keyframes must share to be neighbours: enough to have been
/// tracked from one to the other.
const MIN_SHARED: usize = 15;
/// Matches needed to try a pose, and inliers needed to go on with it.
const MIN_MATCHES: usize = 15;
/// Search radius (pixels) around a point projected with the first pose.
const GUIDED_RADIUS: f64 = 8.0;
/// Reprojection error (pixels) of an inlier.
const INLIER_PX: f64 = 2.447;
/// Corners with a depth on both sides that are needed to measure the scale.
const MIN_SCALE_PAIRS: usize = 10;
/// Vocabulary size, training sample and k-medians iterations.
const WORDS: usize = 256;
const TRAINING_DESCRIPTORS: usize = 2048;
const TRAINING_ITERATIONS: usize = 5;
/// Keyframes before the first vocabulary is trained. A loop needs more anyway.
const MIN_KEYFRAMES: usize = 8;
const POSE_GRAPH_ITERATIONS: usize = 30;
/// Spread of the logarithm of the depth of a triangulated point.
const LOG_DEPTH_SIGMA: f64 = 0.05;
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
    /// How far the newest keyframe moved: old world coordinates to new ones.
    /// Its scale differs from one only in a monocular map.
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
        from_node(&(self.correction * to_node(pose)))
    }
}

/// Finds and closes loops in the map a [`Tracker`] builds. See the
/// [module documentation](self).
///
/// [`crate::Slam`] runs one after every frame. With a tracker of your own, call
/// [`LoopCloser::process_keyframe`] after each tracked frame, and set
/// [`Tracker::track_local_map`]: without it the tracker matches the old part of
/// the map wherever it happens to project, which hides a small drift and leaves
/// the keyframes before it bent.
pub struct LoopCloser {
    /// Points that must agree on the pose of a returning keyframe. Lower finds
    /// more loops and risks a wrong one, which ruins the map.
    pub min_inliers: usize,
    /// Candidates verified for each keyframe.
    pub max_candidates: usize,
    /// Steps of bundle adjustment over the whole map after a loop in a
    /// monocular map, where it gains most of the accuracy and takes most of the
    /// time (0.2 s for 140 keyframes). 0 leaves it at the pose graph.
    pub refine_iterations: usize,
    /// The loops closed so far.
    pub closures: Vec<LoopClosure>,
    links: Vec<Link>,
    /// Given by the caller, or trained on the keyframes themselves.
    index: Option<Index>,
    own_vocabulary: bool,
    /// Keyframes already looked at, and the first of them, which tells this
    /// map from another.
    seen: usize,
    first: Weak<RwLock<KeyFrame>>,
}

struct Index {
    database: BowDatabase,
    /// Length of the word vector of each keyframe.
    norms: Vec<f32>,
    /// Keyframes there were when the vocabulary was trained.
    trained_on: usize,
}

/// An edge of the pose graph; what it measures is the present motion between
/// the two keyframes, except for a loop that is being closed.
#[derive(Clone, Copy)]
struct Link {
    from: usize,
    to: usize,
    /// Order: translation, rotation, logarithm of the scale.
    information: SMatrix<f64, 7, 7>,
}

/// A verified candidate.
struct Verified {
    matched: usize,
    /// Camera of the new keyframe to the world, by the old part of the map.
    pose: Similarity3<f64>,
    /// (map point, feature of the new keyframe).
    pairs: Vec<(usize, usize)>,
    /// The points around the candidate.
    around: Vec<usize>,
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
        Self {
            min_inliers: 40,
            max_candidates: 3,
            refine_iterations: 40,
            closures: Vec::new(),
            links: Vec::new(),
            index: None,
            own_vocabulary: true,
            seen: 0,
            first: Weak::new(),
        }
    }

    /// With a vocabulary trained beforehand, which costs nothing at run time
    /// and gives the same words in every run.
    pub fn with_vocabulary(vocabulary: Vocabulary) -> Self {
        Self {
            index: Some(Index::new(vocabulary, 0)),
            own_vocabulary: false,
            ..Self::new()
        }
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
        let n = map.keyframes.len();
        let first = map.keyframes.first()?;
        if n < self.seen || self.first.as_ptr() != std::sync::Arc::as_ptr(first) {
            // Another map, or this one was cleared.
            self.first = std::sync::Arc::downgrade(first);
            let vocabulary = self.index.take().map(|i| i.database.vocabulary().clone());
            self.index = vocabulary
                .filter(|_| !self.own_vocabulary)
                .map(|v| Index::new(v, 0));
            self.closures.clear();
            self.links.clear();
            self.seen = 0;
        }
        if n == self.seen {
            return None;
        }
        self.seen = n;
        self.update_index(map);
        if n < MIN_KEYFRAMES {
            return None;
        }
        let k = tracker.intrinsics;
        let query = n - 1;
        let covisible = Covisibility::new(map);
        let monocular = !map.points.iter().any(|p| read(p).depth_m.is_some());
        let found = self
            .candidates(map, &covisible, query)
            .into_iter()
            .find_map(|c| verify(&k, map, &covisible, query, c, monocular, self.min_inliers))?;

        let before = to_node(&world_to_camera(map, query));
        let joined = map.part_of(query) != map.part_of(found.matched);
        let (correction, link) = if joined {
            join_parts(&k, map, &found, query)
        } else {
            correct_map(&k, map, &self.links, &found, query, monocular)?
        };
        self.links.push(link);
        let merged_points = merge_sides(&k, map, &covisible, &found, query);

        let correction = if monocular && refine_map(&k, map, query, self.refine_iterations) {
            let refined = to_node(&world_to_camera(map, query)).isometry;
            Similarity3::from_isometry(refined, correction.scaling()) * before.inverse()
        } else {
            correction
        };

        let closure = LoopClosure {
            keyframe: query as u64,
            matched: found.matched as u64,
            inliers: found.pairs.len(),
            correction,
            merged_points,
            joined,
        };
        tracker.apply_correction(&closure, map);
        self.closures.push(closure.clone());
        Some(closure)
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
        for i in index.norms.len()..n {
            let kf = read(&map.keyframes[i]);
            let data: Vec<&[u8]> = slices(&kf.descriptors);
            let bow = BowVector::from_descriptors(index.database.vocabulary(), &data);
            index.norms.push(bow.norm_l2());
            index.database.add_vector(i, bow);
        }
        index.database.build();
    }

    /// Keyframes that look like `query` and are not connected to it, best
    /// first, no two of them neighbours.
    fn candidates(&self, map: &WorldMap, covisible: &Covisibility, query: usize) -> Vec<usize> {
        let Some(index) = &self.index else {
            return Vec::new();
        };
        let mut connected: BTreeSet<usize> = covisible.row(map, query).keys().copied().collect();
        connected.insert(query);
        for i in covisible.neighbours(map, query) {
            connected.extend(covisible.neighbours(map, i));
        }
        let (_, bow) = &index.database.entries()[query];
        let mut scored: Vec<(usize, f32)> = index
            .database
            .query(bow, index.norms.len())
            .into_iter()
            .filter(|(i, _)| !connected.contains(i) && index.norms[*i] > 0.0)
            .map(|(i, s)| (i, s / index.norms[i]))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut chosen: Vec<usize> = Vec::new();
        for (i, _) in scored {
            if chosen.len() == self.max_candidates {
                break;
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
            norms: Vec::new(),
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
    rows: Vec<OnceCell<BTreeMap<usize, usize>>>,
}

impl Covisibility {
    fn new(map: &WorldMap) -> Self {
        Self {
            rows: vec![OnceCell::new(); map.keyframes.len()],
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

/// Locate keyframe `query` in the part of the map around `candidate`.
fn verify(
    k: &CameraIntrinsics,
    map: &WorldMap,
    covisible: &Covisibility,
    query: usize,
    candidate: usize,
    monocular: bool,
    min_inliers: usize,
) -> Option<Verified> {
    let kf = read(&map.keyframes[query]);
    let coarse = {
        let old = read(&map.keyframes[candidate]);
        let with_point: Vec<(usize, &[u8])> = old
            .map_points
            .iter()
            .zip(&old.descriptors.descriptors)
            .filter_map(|(p, d)| p.map(|p| (p as usize, d.data.as_slice())))
            .collect();
        let pairs = local_map::match_descriptors(&slices(&kf.descriptors), &with_point);
        if pairs.len() < MIN_MATCHES {
            return None;
        }
        let (object, image) = correspondences(map, &kf.descriptors, &pairs);
        let (pose, inliers) = solve_pnp_ransac(&object, &image, k, None, 3.0, 200).ok()?;
        if inliers.iter().filter(|ok| **ok).count() < MIN_MATCHES {
            return None;
        }
        pose
    };

    // With a pose, the neighbours of the candidate can take part too, and a
    // point competes only with the features near its projection.
    let around = covisible.points_around(map, candidate);
    let pairs = local_map::match_by_projection(
        k,
        &kf.descriptors,
        map,
        Some(&around),
        &coarse,
        GUIDED_RADIUS,
    );
    let seen = local_map::sightings(map, &kf.descriptors, &kf.depths, &pairs);
    let (pose, inliers) = local_map::refine_pose(k, &coarse, &seen, INLIER_PX);
    let pairs: Vec<(usize, usize)> = pairs
        .into_iter()
        .zip(inliers)
        .filter_map(|(p, ok)| ok.then_some(p))
        .collect();
    if pairs.len() < min_inliers {
        return None;
    }

    let scale = if monocular {
        let now = keyframe_world_to_camera(&kf.pose);
        let depth = |pose: &Pose, point: usize| {
            pose.transform_point(&read(&map.points[point]).world_pos.cast())
                .z
        };
        let mut logs: Vec<f64> = pairs
            .iter()
            .filter_map(|&(old, feature)| {
                let new = kf.map_points.get(feature).copied().flatten()? as usize;
                let ratio = depth(&pose, old) / depth(&now, new);
                (ratio.is_finite() && ratio > 0.0).then(|| ratio.ln())
            })
            .collect();
        if logs.len() < MIN_SCALE_PAIRS {
            return None;
        }
        logs.sort_by(f64::total_cmp);
        let median = logs[logs.len() / 2];
        let close = logs.iter().filter(|l| (*l - median).abs() < 0.1).count();
        if 2 * close < logs.len() {
            return None;
        }
        median.exp()
    } else {
        1.0
    };
    Some(Verified {
        matched: candidate,
        pose: Similarity3::from_isometry(to_node(&pose).isometry, scale),
        pairs,
        around,
    })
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
fn observation_information(k: &CameraIntrinsics, p: &Vector3<f64>) -> Matrix6<f64> {
    if p.z <= 0.0 {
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

/// What the recognised points say about how `query` lies to the old keyframe.
fn closing_link(k: &CameraIntrinsics, map: &WorldMap, found: &Verified, query: usize) -> Link {
    let located = from_node(&found.pose);
    let sum = found
        .pairs
        .iter()
        .map(|&(point, _)| {
            let p = located.transform_point(&read(&map.points[point]).world_pos.cast());
            observation_information(k, &p.coords)
        })
        .sum();
    let depth = local_map::keyframe_median_depth(map, found.matched).unwrap_or(1.0);
    Link {
        from: found.matched,
        to: query,
        information: edge_information(k, &sum, found.pairs.len(), depth),
    }
}

/// Move the later of two parts of the map to where `found` says it is, and make
/// them one. Returns the motion of `query`.
fn join_parts(
    k: &CameraIntrinsics,
    map: &WorldMap,
    found: &Verified,
    query: usize,
) -> (Similarity3<f64>, Link) {
    let link = closing_link(k, map, found, query);
    let onto = found.pose * to_node(&world_to_camera(map, query)).inverse();
    let (here, there) = (map.part_of(query), map.part_of(found.matched));
    let (stays, moves, motion) = if there < here {
        (there, here, onto)
    } else {
        (here, there, onto.inverse())
    };
    let moving = map.keyframes_of(moves);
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
        kf.part = stays;
    }
    let of_query = if stays == here {
        Similarity3::identity()
    } else {
        motion
    };
    (of_query, link)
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
/// keyframe that created it. Returns the motion of `query`.
///
/// An edge is as stiff in each direction as the points behind it make it. The
/// overlap at a loop is often a strip at the border of the image, which fixes
/// some directions well and others hardly at all.
fn correct_map(
    k: &CameraIntrinsics,
    map: &WorldMap,
    earlier: &[Link],
    found: &Verified,
    query: usize,
    monocular: bool,
) -> Option<(Similarity3<f64>, Link)> {
    let nodes: Vec<Similarity3<f64>> = (0..map.keyframes.len())
        .map(|i| to_node(&world_to_camera(map, i)))
        .collect();
    let between = |a: usize, b: usize| nodes[a].inverse() * nodes[b];
    let mut edges = Vec::new();
    for i in 0..nodes.len() {
        let w2c = world_to_camera(map, i);
        // The keyframes before this one, with the points both see.
        let mut shared: BTreeMap<usize, (Matrix6<f64>, usize)> = BTreeMap::new();
        for id in read(&map.keyframes[i]).map_points.iter().flatten() {
            let Some(p) = map.points.get(*id as usize) else {
                continue;
            };
            let p = read(p);
            let info = observation_information(k, &w2c.transform_point(&p.world_pos.cast()).coords);
            for &(j, _) in &p.observations {
                if (j as usize) < i {
                    let (sum, n) = shared.entry(j as usize).or_insert((Matrix6::zeros(), 0));
                    *sum += info;
                    *n += 1;
                }
            }
        }
        let depth = local_map::keyframe_median_depth(map, i).unwrap_or(1.0);
        let mut add = |j: usize, (sum, n): &(Matrix6<f64>, usize)| {
            edges.push(Link {
                from: j,
                to: i,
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
    edges.extend_from_slice(earlier);
    let mut edges: Vec<(Link, Similarity3<f64>)> = edges
        .into_iter()
        .map(|e| (e, between(e.from, e.to)))
        .collect();

    let closing = closing_link(k, map, found, query);
    edges.push((closing, nodes[found.matched].inverse() * found.pose));

    let held = held(map, query);
    let corrected: Vec<Similarity3<f64>> = if monocular {
        let mut graph = SimilarityGraph::new();
        for (i, node) in nodes.iter().enumerate() {
            graph.add_node(i, *node);
        }
        for i in (0..nodes.len()).filter(|i| held[*i]) {
            graph.set_fixed(i);
        }
        for (e, z) in edges {
            graph.add_edge(e.from, e.to, z, e.information, RobustKernel::None);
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
        for (e, z) in edges {
            let info = e.information.fixed_view::<6, 6>(0, 0).into_owned();
            graph.add_edge(e.from, e.to, z.isometry, info);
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
    Some((moves[query], closing))
}

/// Link the corners that both sides of the loop observe, and return how many
/// points that merged.
fn merge_sides(
    k: &CameraIntrinsics,
    map: &mut WorldMap,
    covisible: &Covisibility,
    found: &Verified,
    query: usize,
) -> usize {
    let before = map.points.len();
    for &(old, feature) in &found.pairs {
        let new = read(&map.keyframes[query]).map_points[feature];
        match new {
            Some(new) => local_map::merge_into(map, old, new as usize),
            None if read(&map.points[old])
                .observations
                .iter()
                .all(|o| o.0 != query as u64) =>
            {
                write(&map.points[old])
                    .observations
                    .push((query as u64, feature));
                write(&map.keyframes[query]).map_points[feature] = Some(old as u64);
            }
            None => {}
        }
    }
    for i in std::iter::once(query).chain(covisible.neighbours(map, query)) {
        local_map::fuse_points(k, map, i, &found.around);
    }
    // Zero: only the points that have been merged into another.
    local_map::cull_under_observed(map, 0);
    before - map.points.len()
}

/// Adjust all keyframes and points in the part of the map around `query` to all
/// observations, with the first keyframe held in place. Returns whether anything changed.
///
/// The pose graph has only one measurement of the loop, from the first overlap;
/// here every corner that the two sides share now counts.
///
/// For monocular maps only. The points of an RGB-D map have their place from the
/// depth image already, and adjusting them as well (with the depths as
/// measurements) made five of six test sequences worse and one better.
fn refine_map(k: &CameraIntrinsics, map: &WorldMap, query: usize, iterations: usize) -> bool {
    if iterations == 0 {
        return false;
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
        ..BundleOptions::default()
    };
    match problem.solve(&options) {
        Ok(report) if report.final_cost < report.initial_cost => {}
        _ => return false,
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
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Isometry3, UnitQuaternion, Vector6};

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
        let got = observation_information(&k, &p.coords);
        assert!((got - expected).norm() < 1e-6 * expected.norm());
        assert_eq!(
            observation_information(&k, &Vector3::new(0.0, 0.0, -1.0)),
            Matrix6::zeros()
        );
    }
}
