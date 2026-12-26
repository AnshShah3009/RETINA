//! Loops: link the views that see a place again, and take out of the map the drift
//! that such a link shows.
//!
//! [`close_loops`] runs after each registration:
//!
//! 1. *Verification*: the new view is matched with every registered view that is not
//!    near it in the sequence.
//! 2. *Agreement*: if the landmarks of one view fall on the matched keypoints of the
//!    other, the map is right already. The tracks on both sides are merged.
//! 3. *Correction*: otherwise either the match is wrong or the map has drifted. The new
//!    view is located by PnP against the landmarks of the other side alone. This only
//!    counts if a neighbour of the view finds the same drift by itself. A pose graph
//!    over similarities then spreads the drift, the tracks are merged, and an adjustment
//!    of the whole map follows. The map is put back if it does not explain its
//!    observations as well as it did before.

use super::*;
use cv_optimize::pose_graph::SimilarityGraph;
use nalgebra::{Matrix2x3, Matrix2x6, Matrix6, SMatrix, Similarity3, Translation3};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// `(view, keypoint)`.
type Node = (usize, usize);

/// What [`verify_pair`] found for each pair of views looked at by [`close_loops`]. It
/// does not depend on the map, so all seed hypotheses share it.
pub(super) type LoopPairs = HashMap<(usize, usize), Option<VerifiedPair>>;

/// Landmarks two views have to share to count as neighbours.
const MIN_SHARED: usize = 15;

/// Landmarks of the other side that have to agree on where a view is, weighted by how
/// well their depth is known (see [`support`]).
const MIN_LOCATED_SUPPORT: f64 = 15.0;

/// Views of the other side that have to take part, with this many landmarks each.
const MIN_WITNESSES: (usize, usize) = (2, 8);

/// Keypoints with a landmark on both sides, whose depths give the drift in scale.
const MIN_SCALE_PAIRS: usize = 8;

/// How far the drift that two neighbouring views find may differ: angle in degrees,
/// distance as a share of the depth of the scene, and logarithm of the scale.
const SAME_DRIFT: (f64, f64, f64) = (4.0, 0.1, 0.15);

/// Smallest stiffness of an edge of the pose graph in any direction, as a share of
/// that of a rigid grid of points.
const MIN_STIFFNESS: f64 = 1e-3;

/// How well one landmark ties the scales of two views, as a standard deviation of the
/// logarithm of its depth.
const LOG_DEPTH_SIGMA: f64 = 0.05;

/// Reprojection error an observation may have after the first adjustment of a corrected
/// map, as a multiple of what it may have in the end.
const WIDE_GATE: f64 = 4.0;

const POSE_GRAPH_ITERATIONS: usize = 30;

/// Iterations of the adjustments of a corrected map. It starts further from its optimum
/// than a map that has only gained a view.
pub(super) const ADJUSTMENT_ITERATIONS: usize = 50;

/// Observations a correction may cost, as a share of all.
const MAX_LOST: f64 = 0.01;

/// Link the newly registered `view` to the views that see the same place and are more
/// than [`MapperConfig::loop_closure_min_gap`] away in the sequence. Returns how many of
/// them the map now agrees with.
///
/// Such a pair has to pass the same verification as a pair of neighbours. It then either
/// agrees with the map, or it is evidence of drift, see [`correct_drift`]. What is left
/// is ignored: a wrong loop bends the whole map, and no later stage can undo it.
pub(super) fn close_loops(
    est: &mut Est,
    view: usize,
    verified: &[VerifiedPair],
    seen_pairs: &mut LoopPairs,
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> usize {
    if !config.loop_closure {
        return 0;
    }
    let pairs: Vec<(usize, usize)> = (0..views.len())
        .filter(|&o| est.cam_of_view[o].is_some() && view.abs_diff(o) > config.loop_closure_min_gap)
        .map(|other| (other.min(view), other.max(view)))
        .filter(|&(lo, hi)| {
            !verified.iter().any(|p| p.a == lo && p.b == hi)
                && config.pair_selection.may_link(lo, hi)
        })
        .collect();
    let new: Vec<_> = pairs
        .par_iter()
        .filter(|pair| !seen_pairs.contains_key(*pair))
        .map(|&(lo, hi)| ((lo, hi), verify_pair(lo, hi, views, intrinsics, config).1))
        .collect();
    seen_pairs.extend(new);

    let loops: Vec<&VerifiedPair> = pairs
        .iter()
        .filter_map(|pair| seen_pairs.get(pair)?.as_ref())
        .filter(|pair| pair.inliers.len() >= config.min_pair_inliers.max(8))
        .collect();
    let agrees = |est: &Est, pair: &VerifiedPair| agrees(est, pair, views, intrinsics, config);
    if loops.iter().any(|pair| !agrees(est, pair)) {
        correct_drift(est, view, seen_pairs, views, intrinsics, config);
    }
    let agreeing: Vec<&VerifiedPair> = loops.into_iter().filter(|p| agrees(est, p)).collect();
    if !agreeing.is_empty() {
        let mut owner = track_owners(est);
        for pair in &agreeing {
            for &(ka, kb) in &pair.inliers {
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
    agreeing.len()
}

/// Match each view that only one of two maps has with those that only the other has,
/// unless that was done before. `known` are the pairs that all maps were made from.
pub(super) fn verify_crossing(
    one: &Est,
    other: &Est,
    known: &BTreeSet<(usize, usize)>,
    seen_pairs: &mut LoopPairs,
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) {
    if !config.loop_closure {
        return;
    }
    let new: Vec<_> = pairs_across(one, other)
        .filter(|pair| !known.contains(pair) && !seen_pairs.contains_key(pair))
        .collect();
    let new: Vec<_> = new
        .into_par_iter()
        .map(|(lo, hi)| ((lo, hi), verify_pair(lo, hi, views, intrinsics, config).1))
        .collect();
    seen_pairs.extend(new);
}

/// What [`verify_crossing`] found for two maps.
pub(super) fn crossing<'a>(
    one: &Est,
    other: &Est,
    seen_pairs: &'a LoopPairs,
) -> Vec<&'a VerifiedPair> {
    pairs_across(one, other)
        .filter_map(|pair| seen_pairs.get(&pair)?.as_ref())
        .collect()
}

/// The pairs `(lower view, higher view)` of a view that only one of the maps has and one
/// that only the other has.
fn pairs_across(one: &Est, other: &Est) -> impl Iterator<Item = (usize, usize)> {
    let only = |a: &Est, b: &Est| -> Vec<usize> {
        let mut views = a.views_of_cam.clone();
        views.retain(|&v| b.cam_of_view[v].is_none());
        views.sort_unstable();
        views
    };
    let (ours, theirs) = (only(one, other), only(other, one));
    ours.into_iter().flat_map(move |a| {
        let theirs = theirs.clone();
        theirs.into_iter().map(move |b| (a.min(b), a.max(b)))
    })
}

/// Whether the matches of a verified pair of views may be fused.
///
/// Two views that see the same landmarks already see the same place, however well the
/// other matches fit. [`fuse_observation`] then judges each match by itself.
fn agrees(
    est: &Est,
    pair: &VerifiedPair,
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> bool {
    loop_is_consistent(est, pair, views, intrinsics, config)
        || shared_landmarks(est, pair.a, pair.b) >= MIN_SHARED
}

/// Whether the map agrees with a verified pair of views.
///
/// A pair that passes descriptor matching and the essential-matrix RANSAC can still be
/// wrong: a repetitive facade yields many confident matches along the wrong epipolar
/// geometry. Or it is right and the map has drifted. Either way it must not be fused as
/// it is. The landmarks of the keypoints of one view are projected into the other and
/// compared with the keypoints they were matched to; the bulk of them has to agree.
fn loop_is_consistent(
    est: &Est,
    pair: &VerifiedPair,
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> bool {
    if !config.loop_closure_gnc {
        return true;
    }
    let (Some(pose_a), Some(pose_b)) = (est.pose_of(pair.a), est.pose_of(pair.b)) else {
        return true;
    };
    let (seen_a, seen_b) = (landmarks_of(est, pair.a), landmarks_of(est, pair.b));
    let error = |landmark: Option<&usize>, pose: &Pose, view: usize, keypoint: usize| {
        let seen_at = views[view].keypoints.get(keypoint)?.pt();
        // A landmark behind the camera is as far off as can be.
        let at = project_world(pose, intrinsics, &est.points[*landmark?]);
        Some(at.map_or(f64::INFINITY, |at| (at - seen_at).norm()))
    };
    let mut residuals: Vec<f64> = pair
        .inliers
        .iter()
        .flat_map(|&(ka, kb)| {
            [
                error(seen_a.get(&ka), &pose_b, pair.b, kb),
                error(seen_b.get(&kb), &pose_a, pair.a, ka),
            ]
        })
        .flatten()
        .collect();
    // Too little to reject a loop on: a view that is nearly all new content is not
    // suspicious, it is just new.
    if residuals.len() < 8 {
        return true;
    }
    residuals.sort_by(f64::total_cmp);
    residuals[residuals.len() / 2] <= config.loop_closure_max_px
}

/// The landmark of each keypoint of `view` that has one.
fn landmarks_of(est: &Est, view: usize) -> HashMap<usize, usize> {
    let mut seen = HashMap::new();
    for (landmark, observations) in est.point_obs.iter().enumerate() {
        if let Ok(at) = observations.binary_search_by_key(&view, |&(v, _)| v) {
            seen.insert(observations[at].1, landmark);
        }
    }
    seen
}

/// How many landmarks both views see.
fn shared_landmarks(est: &Est, a: usize, b: usize) -> usize {
    let sees = |observations: &[Node], view: usize| {
        observations
            .binary_search_by_key(&view, |&(v, _)| v)
            .is_ok()
    };
    let both = |o: &&Vec<Node>| sees(o, a) && sees(o, b);
    est.point_obs.iter().filter(both).count()
}

/// Track of each keypoint that is on one.
pub(super) fn track_owners(est: &Est) -> HashMap<Node, usize> {
    let mut owner = HashMap::new();
    for (track, observations) in est.track_obs.iter().enumerate() {
        for &node in observations {
            owner.insert(node, track);
        }
    }
    owner
}

/// Fuse one verified correspondence into the track graph.
///
/// `left` and `right` are the two `(view, keypoint)` observations that a verified match
/// asserts are the same 3D point. Afterwards both sit on one track: the track that
/// already holds one of them, the two tracks merged into one (see [`merge_tracks`]), or
/// a fresh track when neither is on the graph yet. `owner` is the node-to-track index
/// built by [`track_owners`]; it is kept up to date here so a caller can fuse a whole
/// correspondence set with it.
///
/// Returns `true` if the tracks changed. A landmark that was merged into another is left
/// without observations, for [`retire_landmarks`] to remove.
pub(super) fn fuse_observation(
    est: &mut Est,
    owner: &mut HashMap<Node, usize>,
    left: Node,
    right: Node,
    views: &[View],
    intrinsics: &CameraIntrinsics,
    max_px: f64,
) -> bool {
    match (owner.get(&left).copied(), owner.get(&right).copied()) {
        (Some(a), Some(b)) => a != b && merge_tracks(est, owner, a, b, views, intrinsics, max_px),
        (Some(track), None) => merge_observation_into_track(est, owner, track, right),
        (None, Some(track)) => merge_observation_into_track(est, owner, track, left),
        (None, None) => {
            // A new track with no 3D point yet; `triangulate_new_tracks` fills the
            // per-landmark vectors in once it reaches two registered views, which keeps
            // them parallel to `points`.
            if left.0 == right.0 {
                return false;
            }
            let track = est.track_obs.len();
            est.track_obs.push(vec![left.min(right), left.max(right)]);
            est.track_point.push(None);
            owner.insert(left, track);
            owner.insert(right, track);
            true
        }
    }
}

/// Put `node` on `track`, keeping the track's observations ascending by view.
///
/// A track is one 3D point, so it holds at most one observation per view: a view
/// that already contributes to it cannot contribute again, and `false` is
/// returned. Inserting in view order rather than appending matters because the
/// callers attach views from both ends, while [`Reconstruction::observations`]
/// documents ascending order and `build_tracks` produces it.
pub(super) fn merge_observation_into_track(
    est: &mut Est,
    owner: &mut HashMap<Node, usize>,
    track: usize,
    node: Node,
) -> bool {
    let observations = &mut est.track_obs[track];
    let position = observations.partition_point(|&(view, _)| view < node.0);
    if observations.get(position).is_some_and(|o| o.0 == node.0) {
        return false;
    }
    observations.insert(position, node);
    owner.insert(node, track);
    true
}

/// Make one track of two, and one landmark of theirs. Returns `false`, and changes
/// nothing, if they cannot be the same 3D point:
///
/// * one view sees them at two different places. Two keypoints on the same corner, which
///   ORB finds on several levels of its pyramid, are no contradiction; the one of the
///   track with more observations stays.
/// * the mean of the two landmarks, weighted by their observations, is more than `max_px`
///   from one of these observations.
///
/// The second condition is that of COLMAP's `IncrementalTriangulator::Merge`.
fn merge_tracks(
    est: &mut Est,
    owner: &mut HashMap<Node, usize>,
    a: usize,
    b: usize,
    views: &[View],
    intrinsics: &CameraIntrinsics,
    max_px: f64,
) -> bool {
    let weight = |track: usize| {
        let seen = est.track_point[track].map_or(0, |landmark| est.point_obs[landmark].len());
        (seen, est.track_obs[track].len())
    };
    let (into, from) = if weight(b) > weight(a) {
        (b, a)
    } else {
        (a, b)
    };
    let mut merged: BTreeMap<usize, usize> = est.track_obs[into].iter().copied().collect();
    for &(view, keypoint) in &est.track_obs[from] {
        let kept = *merged.entry(view).or_insert(keypoint);
        let at = |keypoint: usize| views[view].keypoints[keypoint].pt();
        if kept != keypoint && (at(kept) - at(keypoint)).norm() > SAME_CORNER_PX {
            return false;
        }
    }

    match (est.track_point[into], est.track_point[from]) {
        (Some(kept), Some(gone)) => {
            let (n, m) = (est.point_obs[kept].len(), est.point_obs[gone].len());
            let mean = (est.points[kept].coords * n as f64 + est.points[gone].coords * m as f64)
                / (n + m).max(1) as f64;
            let mean = Point3::from(mean);
            let fits = |&(view, keypoint): &Node| {
                est.pose_of(view)
                    .and_then(|pose| project_world(&pose, intrinsics, &mean))
                    .is_some_and(|at| (at - views[view].keypoints[keypoint].pt()).norm() <= max_px)
            };
            if !est.point_obs[kept]
                .iter()
                .chain(&est.point_obs[gone])
                .all(fits)
            {
                return false;
            }
            let gone = std::mem::take(&mut est.point_obs[gone]);
            let mut seen: BTreeMap<usize, usize> = est.point_obs[kept].iter().copied().collect();
            for (view, _) in gone {
                seen.insert(view, merged[&view]);
            }
            est.point_obs[kept] = seen.into_iter().collect();
            est.points[kept] = mean;
        }
        // The track with more observations of a landmark is the one that has it.
        (None, Some(_)) => return false,
        (_, None) => {}
    }

    for node in std::mem::take(&mut est.track_obs[from]) {
        owner.remove(&node);
    }
    for (&view, &keypoint) in &merged {
        owner.insert((view, keypoint), into);
    }
    est.track_obs[into] = merged.into_iter().collect();
    est.track_point[from] = None;
    true
}

/// Where the landmarks of another part of the map say a view is.
struct Located {
    view: usize,
    /// Camera to world, by the other part. The scale is the length in the world of one
    /// unit of the part `view` is in.
    pose: Similarity3<f64>,
    /// `(landmark, keypoint of the view)`.
    placed: Vec<(usize, usize)>,
}

/// The verified loops of `view` whose other end is one of the views `far`.
fn loops_to<'a>(
    loop_pairs: &'a LoopPairs,
    view: usize,
    far: &BTreeSet<usize>,
    config: &MapperConfig,
) -> Vec<&'a VerifiedPair> {
    far.iter()
        .filter_map(|&other| {
            loop_pairs
                .get(&(other.min(view), other.max(view)))?
                .as_ref()
        })
        .filter(|pair| pair.inliers.len() >= config.min_pair_inliers.max(8))
        .collect()
}

/// Take out the drift that the loops of `view` show, if they are to be trusted.
///
/// The view and its neighbours are located by their loops to one neighbourhood on the
/// other side. If they find the same drift, a pose graph spreads it and the tracks of
/// all of these loops are merged.
fn correct_drift(
    est: &mut Est,
    view: usize,
    loop_pairs: &LoopPairs,
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) {
    let links = Links::new(est, intrinsics);
    // The other side: the view with the best loop that contradicts the map, and its
    // neighbours.
    let registered: BTreeSet<usize> = est.views_of_cam.iter().copied().collect();
    let Some(matched) = loops_to(loop_pairs, view, &registered, config)
        .into_iter()
        .filter(|pair| !agrees(est, pair, views, intrinsics, config))
        .max_by_key(|p| (p.inliers.len(), std::cmp::Reverse((p.a, p.b))))
        .map(|p| if p.a == view { p.b } else { p.a })
    else {
        return;
    };
    let mut far: BTreeSet<usize> = links.neighbours(matched).collect();
    far.insert(matched);
    if far.contains(&view) {
        return;
    }
    let near: Vec<usize> = links
        .neighbours(view)
        .filter(|v| !far.contains(v))
        .collect();

    let locate = |view: usize| {
        let pairs = loops_to(loop_pairs, view, &far, config);
        locate(est, view, &pairs, views, intrinsics, config)
    };
    let Some(first) = locate(view) else {
        return;
    };
    let node = |view: usize| {
        est.pose_of(view)
            .map_or_else(Similarity3::identity, |p| to_node(&p))
    };
    let drift = first.pose * node(view).inverse();
    let depth = links.depth(view);
    let mut located: Vec<Located> = near.par_iter().filter_map(|&v| locate(v)).collect();
    let found = located.len();
    located.retain(|l| same_drift(&drift, &node(l.view), &l.pose, depth));
    // Most of the neighbours that find a drift have to find this one.
    if located.is_empty() || 2 * located.len() <= found {
        return;
    }
    located.insert(0, first);

    let before = est.clone();
    if !spread_drift(est, &located, matched, &links, intrinsics) {
        return;
    }

    // What placed the views is merged however far the pose graph has left it apart; the
    // adjustment brings it together, and has the last word on every observation.
    let mut owner = track_owners(est);
    let mut fuse = |est: &mut Est, left: Node, right: Node, max_px: f64| {
        fuse_observation(est, &mut owner, left, right, views, intrinsics, max_px)
    };
    for l in &located {
        for &(landmark, keypoint) in &l.placed {
            if let Some(&seen) = est.point_obs[landmark].first() {
                fuse(est, seen, (l.view, keypoint), f64::INFINITY);
            }
        }
    }
    let config = &MapperConfig {
        ba_max_iterations: config.ba_max_iterations.max(ADJUSTMENT_ITERATIONS),
        ..config.clone()
    };
    let wide = MapperConfig {
        max_reproj_px: WIDE_GATE * config.max_reproj_px,
        ..config.clone()
    };
    retire_landmarks(est);
    let mut adjusted = refine(est, views, intrinsics, &wide);
    for l in &located {
        for pair in loops_to(loop_pairs, l.view, &far, config) {
            for &(ka, kb) in &pair.inliers {
                fuse(est, (pair.a, ka), (pair.b, kb), config.max_reproj_px);
            }
        }
    }
    retire_landmarks(est);
    adjusted &= refine(est, views, intrinsics, config);
    triangulate_new_tracks(est, views, intrinsics, config);
    add_sightings(est, views, intrinsics, config);
    adjusted &= refine(est, views, intrinsics, config);

    if !(adjusted && keeps_observations(&before, est) && is_closed(est, &located, &far)) {
        *est = before;
    }
}

/// Whether a view that was at `now` and is `found` elsewhere has drifted like `drift` says.
/// `depth` is that of the scene, in the unit of `now`.
fn same_drift(
    drift: &Similarity3<f64>,
    now: &Similarity3<f64>,
    found: &Similarity3<f64>,
    depth: f64,
) -> bool {
    let off = (drift * now).inverse() * found;
    off.isometry.rotation.angle().to_degrees() <= SAME_DRIFT.0
        && off.isometry.translation.vector.norm() <= SAME_DRIFT.1 * depth
        && off.scaling().ln().abs() <= SAME_DRIFT.2
}

/// Whether the map `now` explains as much as the one `before`: nearly all observations
/// in total, and at least half of those of every view.
fn keeps_observations(before: &Est, now: &Est) -> bool {
    let count = |est: &Est| {
        let mut seen = vec![0usize; est.cam_of_view.len()];
        for &(view, _) in est.point_obs.iter().flatten() {
            seen[view] += 1;
        }
        seen
    };
    let (was, is) = (count(before), count(now));
    let total = |seen: &[usize]| seen.iter().sum::<usize>() as f64;
    total(&is) >= (1.0 - MAX_LOST) * total(&was)
        && was.iter().zip(&is).all(|(&was, &is)| 2 * is >= was)
}

/// Whether most of the keypoints that placed the views belong to landmarks that the
/// other side sees as well.
fn is_closed(est: &Est, located: &[Located], far: &BTreeSet<usize>) -> bool {
    located.iter().all(|l| {
        let seen = landmarks_of(est, l.view);
        let both = |keypoint: &usize| {
            seen.get(keypoint)
                .is_some_and(|&p| est.point_obs[p].iter().any(|(v, _)| far.contains(v)))
        };
        2 * l.placed.iter().filter(|(_, k)| both(k)).count() >= l.placed.len()
    })
}

/// Locate `view` by the landmarks that the views at the other end of `pairs` see.
fn locate(
    est: &Est,
    view: usize,
    pairs: &[&VerifiedPair],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> Option<Located> {
    let own = landmarks_of(est, view);
    // Which views say that a keypoint is a landmark.
    let mut votes: BTreeMap<usize, BTreeMap<usize, Vec<usize>>> = BTreeMap::new();
    for pair in pairs {
        let other = if pair.a == view { pair.b } else { pair.a };
        let theirs = landmarks_of(est, other);
        for &(ka, kb) in &pair.inliers {
            let (mine, its) = if pair.a == view { (ka, kb) } else { (kb, ka) };
            if let Some(&landmark) = theirs.get(&its).filter(|l| own.get(&mine) != Some(l)) {
                let landmarks = votes.entry(mine).or_default();
                landmarks.entry(landmark).or_default().push(other);
            }
        }
    }
    let mut entries = Vec::new();
    let mut voters = HashMap::new();
    for (keypoint, landmarks) in votes {
        let best = landmarks
            .into_iter()
            .max_by_key(|(l, by)| (by.len(), std::cmp::Reverse(*l)))?;
        entries.push((best.0, keypoint));
        voters.insert((best.0, keypoint), best.1);
    }
    if entries.len() < config.min_pnp_correspondences {
        return None;
    }
    // No search for further landmarks as in `place_view`: it would find those of this
    // side, and they say that the view is where it is.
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
    .ok()?;
    let placed: Vec<(usize, usize)> = entries
        .iter()
        .zip(flags)
        .filter_map(|(&entry, ok)| ok.then_some(entry))
        .collect();
    if placed.len() < least_inliers(entries.len(), config)
        || support(est, &placed) < MIN_LOCATED_SUPPORT
        || !pose_is_finite(&pose)
    {
        return None;
    }
    let mut by_view: BTreeMap<usize, usize> = BTreeMap::new();
    for other in placed.iter().filter_map(|e| voters.get(e)).flatten() {
        *by_view.entry(*other).or_insert(0) += 1;
    }
    let (min_views, min_each) = MIN_WITNESSES;
    if by_view.values().filter(|n| **n >= min_each).count() < min_views {
        return None;
    }

    let now = est.pose_of(view)?;
    let mut logs: Vec<f64> = placed
        .iter()
        .filter_map(|&(theirs, keypoint)| {
            let mine = *own.get(&keypoint).filter(|mine| **mine != theirs)?;
            let there = pose.transform_point(&est.points[theirs]).z;
            let ratio = there / now.transform_point(&est.points[mine]).z;
            (ratio.is_finite() && ratio > 0.0).then(|| ratio.ln())
        })
        .collect();
    if logs.len() < MIN_SCALE_PAIRS {
        return None;
    }
    logs.sort_by(f64::total_cmp);
    let median = logs[logs.len() / 2];
    if 2 * logs.iter().filter(|l| (*l - median).abs() < 0.1).count() < logs.len() {
        return None;
    }
    Some(Located {
        view,
        pose: Similarity3::from_isometry(to_node(&pose).isometry, median.exp()),
        placed,
    })
}

/// Camera to world as a node of the pose graph.
fn to_node(world_to_camera: &Pose) -> Similarity3<f64> {
    let pose = world_to_camera.inverse();
    Similarity3::from_parts(Translation3::from(pose.translation), pose.rotation, 1.0)
}

/// Back to a rigid pose; the scale has no meaning for a camera.
fn from_node(node: &Similarity3<f64>) -> Pose {
    Pose::from_quat_translation(node.isometry.rotation, node.isometry.translation.vector).inverse()
}

/// How well one observation of a point at `p`, in the frame of the camera, ties that
/// camera down: `J' J` of its pixel position by a small motion (translation, rotation)
/// of the camera.
fn observation_information(k: &CameraIntrinsics, p: &Vector3<f64>) -> Matrix6<f64> {
    if p.z <= 0.0 {
        return Matrix6::zeros();
    }
    // The camera moves by t and turns by r, so the point moves by p x r - t.
    let by_point = Matrix2x3::new(k.fx, 0.0, -k.fx * p.x / p.z, 0.0, k.fy, -k.fy * p.y / p.z) / p.z;
    let mut j = Matrix2x6::zeros();
    j.fixed_columns_mut::<3>(0).copy_from(&-by_point);
    j.fixed_columns_mut::<3>(3)
        .copy_from(&(by_point * p.cross_matrix()));
    j.transpose() * j
}

/// The landmarks that pairs of registered views share.
struct Links {
    /// By `(lower view, higher view)`: the information of the shared landmarks about
    /// the motion of the higher view, and their number.
    shared: BTreeMap<(usize, usize), (Matrix6<f64>, usize)>,
    /// Median depth of what each view sees.
    depths: Vec<f64>,
}

impl Links {
    fn new(est: &Est, k: &CameraIntrinsics) -> Self {
        let mut shared = BTreeMap::new();
        let mut depths = vec![Vec::new(); est.cam_of_view.len()];
        for (point, observations) in est.points.iter().zip(&est.point_obs) {
            for (at, &(view, _)) in observations.iter().enumerate() {
                let Some(pose) = est.pose_of(view) else {
                    continue;
                };
                let p = pose.transform_point(point).coords;
                depths[view].push(p.z);
                let information = observation_information(k, &p);
                for &(other, _) in &observations[..at] {
                    let link = shared.entry((other, view)).or_insert((Matrix6::zeros(), 0));
                    link.0 += information;
                    link.1 += 1;
                }
            }
        }
        let median = |mut depths: Vec<f64>| {
            depths.sort_by(f64::total_cmp);
            depths.get(depths.len() / 2).copied().unwrap_or(1.0)
        };
        Self {
            shared,
            depths: depths.into_iter().map(median).collect(),
        }
    }

    fn depth(&self, view: usize) -> f64 {
        self.depths[view]
    }

    fn neighbours(&self, view: usize) -> impl Iterator<Item = usize> + '_ {
        self.shared
            .iter()
            .filter(|(_, (_, n))| *n >= MIN_SHARED)
            .filter_map(move |(&(a, b), _)| match view {
                v if v == a => Some(b),
                v if v == b => Some(a),
                _ => None,
            })
    }
}

/// Stiffness of an edge with `n` landmarks whose information adds up to `sum`. Few
/// points, or points in one corner of the image, leave some motion almost free; the pose
/// graph needs every direction to have some stiffness.
fn edge_information(
    k: &CameraIntrinsics,
    sum: &Matrix6<f64>,
    n: usize,
    depth: f64,
) -> SMatrix<f64, 7, 7> {
    let mut information = SMatrix::<f64, 7, 7>::zeros();
    information.fixed_view_mut::<6, 6>(0, 0).copy_from(sum);
    let n = n as f64;
    let floor = MIN_STIFFNESS * n * k.fx * k.fy;
    for i in 0..3 {
        information[(i, i)] += floor / (depth * depth);
        information[(i + 3, i + 3)] += floor;
    }
    information[(6, 6)] = n / (LOG_DEPTH_SIGMA * LOG_DEPTH_SIGMA);
    information
}

/// The information of an edge to a view whose unit becomes `scale` of the present ones
/// long: a small motion of the view is measured in that unit.
fn in_units_of(scale: f64, mut information: SMatrix<f64, 7, 7>) -> SMatrix<f64, 7, 7> {
    for i in 0..3 {
        for j in 0..7 {
            information[(i, j)] *= scale;
            information[(j, i)] *= scale;
        }
    }
    information
}

/// Spread the disagreement between the map and the `located` views over the cameras, and
/// move every landmark with the first camera that saw it.
///
/// An edge is as stiff in each direction as the landmarks behind it make it. The approach
/// is that of Strasdat, Montiel and Davison, "Scale Drift-Aware Large Scale Monocular
/// SLAM" (2010), as in `cv_slam::loop_closure`.
fn spread_drift(
    est: &mut Est,
    located: &[Located],
    matched: usize,
    links: &Links,
    k: &CameraIntrinsics,
) -> bool {
    let nodes: Vec<Similarity3<f64>> = est.poses.iter().map(to_node).collect();
    let camera = |view: usize| est.cam_of_view[view];
    let mut graph = SimilarityGraph::new();
    for (i, node) in nodes.iter().enumerate() {
        graph.add_node(i, *node);
    }
    graph.set_fixed(0);

    // Every pair of neighbours, and whatever ties a view without one.
    let mut strongest: BTreeMap<usize, (usize, (usize, usize))> = BTreeMap::new();
    for (&pair, &(_, n)) in &links.shared {
        for view in [pair.0, pair.1] {
            let best = strongest.entry(view).or_insert((n, pair));
            if n > best.0 {
                *best = (n, pair);
            }
        }
    }
    let strongest: BTreeSet<(usize, usize)> = strongest.into_values().map(|(_, p)| p).collect();
    for (pair, (sum, n)) in &links.shared {
        if *n < MIN_SHARED && !strongest.contains(pair) {
            continue;
        }
        let (Some(from), Some(to)) = (camera(pair.0), camera(pair.1)) else {
            continue;
        };
        let information = edge_information(k, sum, *n, links.depth(pair.1));
        let now = nodes[from].inverse() * nodes[to];
        graph.add_edge(from, to, now, information, RobustKernel::None);
    }
    for l in located {
        let (Some(from), Some(to)) = (camera(matched), camera(l.view)) else {
            continue;
        };
        let pose = from_node(&l.pose);
        let sum: Matrix6<f64> = l
            .placed
            .iter()
            .map(|&(p, _)| observation_information(k, &pose.transform_point(&est.points[p]).coords))
            .sum();
        let information = edge_information(k, &sum, l.placed.len(), links.depth(matched));
        let there = nodes[from].inverse() * l.pose;
        let information = in_units_of(l.pose.scaling(), information);
        graph.add_edge(from, to, there, information, RobustKernel::None);
    }
    if graph.optimize(POSE_GRAPH_ITERATIONS).is_err() {
        return false;
    }

    let moves: Vec<Similarity3<f64>> = nodes
        .iter()
        .enumerate()
        .map(|(i, node)| graph.nodes[&i] * node.inverse())
        .collect();
    for (point, observations) in est.points.iter_mut().zip(&est.point_obs) {
        let first = observations
            .iter()
            .filter_map(|&(v, _)| est.cam_of_view[v])
            .min();
        if let Some(first) = first {
            *point = moves[first] * *point;
        }
    }
    for (i, pose) in est.poses.iter_mut().enumerate() {
        *pose = from_node(&graph.nodes[&i]);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::super::tests::{exact_map, project_view, synthetic_pair};
    use super::*;
    use nalgebra::UnitQuaternion;

    /// Views of the walk below, and the step between two of them.
    const VIEWS: usize = 40;
    const STEP: f64 = 1.0;

    /// A walk along a wall and back, with the map of it as it is in truth. A point gets
    /// a new track when it comes back into sight, so nothing but the turn ties the way
    /// back to the way there. The pattern of the wall repeats every six steps.
    ///
    /// Also returns the points each view sees; the keypoints are numbered like them.
    fn walk() -> (Est, Vec<View>, CameraIntrinsics, Vec<Vec<usize>>) {
        let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let points: Vec<Point3<f64>> = (0..15 * PERIOD)
            .map(|i| {
                let (at, turn) = (i % PERIOD, i / PERIOD);
                let hash = |a: usize| ((at * a + 7) % 101) as f64 / 101.0;
                let x = 6.0 * STEP * (turn as f64 + hash(37)) - 30.0;
                Point3::new(x, 3.0 * hash(53) - 1.5, 4.0 + 2.0 * hash(71))
            })
            .collect();
        let poses: Vec<Pose> = (0..VIEWS)
            .map(|i| {
                let (x, y) = if i < VIEWS / 2 {
                    (i as f64, 0.0)
                } else {
                    ((VIEWS - 1 - i) as f64, 0.3)
                };
                let centre = Vector3::new(STEP * x, y, 0.0);
                Pose::from_quat_translation(UnitQuaternion::identity(), -centre)
            })
            .collect();
        let views: Vec<View> = poses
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
        let sees: Vec<Vec<usize>> = views
            .iter()
            .map(|view| {
                let inside = |p: &usize| {
                    let at = view.keypoints[*p].pt();
                    (0.0..640.0).contains(&at.x) && (0.0..480.0).contains(&at.y)
                };
                (0..points.len()).filter(inside).collect()
            })
            .collect();

        let mut tracks: Vec<(usize, Vec<Node>)> = Vec::new();
        for p in 0..points.len() {
            let mut last = None;
            for v in (0..VIEWS).filter(|&v| sees[v].binary_search(&p).is_ok()) {
                if last.is_none_or(|last| last + 1 < v) {
                    tracks.push((p, Vec::new()));
                }
                last = Some(v);
                tracks.last_mut().expect("just added").1.push((v, p));
            }
        }
        tracks.retain(|(_, track)| track.len() > 1);
        let mut est = Est::new(VIEWS, tracks.iter().map(|(_, t)| t.clone()).collect());
        for (view, pose) in poses.into_iter().enumerate() {
            est.add_camera(view, pose);
        }
        est.points = tracks.iter().map(|&(p, _)| points[p]).collect();
        est.point_obs = est.track_obs.clone();
        est.point_tracks = (0..tracks.len()).collect();
        est.track_point = (0..tracks.len()).map(Some).collect();
        (est, views, k, sees)
    }

    /// Points in one stretch of the wall that repeats.
    const PERIOD: usize = 60;

    /// Let the map turn and shrink a little with every view, as one that is built view
    /// by view does.
    fn let_drift(est: &mut Est) {
        let turn = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 0.004);
        let step = Similarity3::from_parts(Translation3::new(0.0, 0.004, 0.01), turn, 0.985);
        let mut drift = vec![Similarity3::identity()];
        for i in 1..VIEWS {
            drift.push(drift[i - 1] * step);
        }
        for (pose, drift) in est.poses.iter_mut().zip(&drift) {
            *pose = from_node(&(drift * to_node(pose)));
        }
        for (point, seen) in est.points.iter_mut().zip(&est.point_obs) {
            *point = drift[seen[0].0] * *point;
        }
    }

    /// The matches of the points that views `a` and `b` see, `shift` points apart.
    fn matches(sees: &[Vec<usize>], a: usize, b: usize, shift: usize) -> Option<VerifiedPair> {
        let mut pair = synthetic_pair(a, b, 0);
        pair.inliers = sees[a]
            .iter()
            .map(|&p| (p, p + shift))
            .filter(|(_, q)| sees[b].binary_search(q).is_ok())
            .collect();
        (pair.inliers.len() >= 30).then_some(pair)
    }

    /// The largest distance of a view from where it is in truth, as seen from the first
    /// view, as a share of the way from there to the turn.
    fn drift(est: &Est) -> f64 {
        let truth = walk().0;
        let from_first = |est: &Est, view: usize| {
            let centre = est.poses[view].inverse().translation;
            est.poses[0].transform_point(&centre.into()).coords
        };
        let turn = VIEWS / 2 - 1;
        let share = |est: &Est, view: usize| from_first(est, view) / from_first(est, turn).norm();
        (0..VIEWS)
            .map(|view| (share(est, view) - share(&truth, view)).norm())
            .fold(0.0, f64::max)
    }

    fn assert_unchanged(est: &Est, before: &Est) {
        let matrices = |est: &Est| est.poses.iter().map(Pose::matrix).collect::<Vec<_>>();
        assert_eq!(matrices(est), matrices(before));
        assert_eq!(est.points, before.points);
        assert_eq!(est.track_obs, before.track_obs);
    }

    fn assert_sound(est: &Est) {
        assert_eq!(est.points.len(), est.point_obs.len());
        assert_eq!(est.points.len(), est.point_tracks.len());
        for (landmark, &track) in est.point_tracks.iter().enumerate() {
            assert_eq!(est.track_point[track], Some(landmark));
        }
        let mut seen = std::collections::HashSet::new();
        for track in &est.track_obs {
            assert!(track.windows(2).all(|w| w[0].0 < w[1].0), "{track:?}");
            assert!(track.iter().all(|node| seen.insert(*node)), "{track:?}");
        }
    }

    #[test]
    fn a_loop_takes_the_drift_out_of_the_map() {
        let (mut est, views, k, sees) = walk();
        let config = MapperConfig::default();
        let_drift(&mut est);
        let drifted = drift(&est);
        assert!(drifted > 0.05, "the fixture has to drift: {drifted}");

        let mut loops = LoopPairs::new();
        for a in 0..VIEWS {
            for b in a + config.loop_closure_min_gap + 1..VIEWS {
                loops.insert((a, b), matches(&sees, a, b, 0));
            }
        }
        let last = VIEWS - 1;
        let closed = close_loops(&mut est, last, &[], &mut loops, &views, &k, &config);
        assert!(closed > 0);
        assert_sound(&est);
        let left = drift(&est);
        assert!(left < 0.02 * drifted, "{drifted} before, {left} after");
        let seen_twice = |o: &&Vec<Node>| o[0].0 < 3 && o[o.len() - 1].0 > last - 3;
        assert!(est.point_obs.iter().filter(seen_twice).count() > 30);
    }

    /// The pixels do not care in which unit the camera moved.
    #[test]
    fn information_follows_the_unit_of_the_view() {
        let k = CameraIntrinsics::new(300.0, 280.0, 160.0, 120.0, 320, 240);
        let sum = observation_information(&k, &Vector3::new(0.7, -0.4, 2.5));
        let information = edge_information(&k, &sum, 1, 2.5);
        let scale = 40.0;
        let own = nalgebra::SVector::<f64, 7>::from([0.01, -0.02, 0.03, 0.004, 0.005, -0.006, 0.1]);
        let mut present = own;
        present.fixed_rows_mut::<3>(0).scale_mut(scale);
        let cost = present.dot(&(information * present));
        let got = own.dot(&(in_units_of(scale, information) * own));
        assert!((got / cost - 1.0).abs() < 1e-12, "{got} {cost}");
    }

    #[test]
    fn one_view_alone_does_not_move_the_map() {
        let (mut est, views, k, sees) = walk();
        let config = MapperConfig::default();
        let_drift(&mut est);
        let before = est.clone();
        let last = VIEWS - 1;
        let mut loops = LoopPairs::new();
        for a in 0..VIEWS {
            for b in a + config.loop_closure_min_gap + 1..VIEWS {
                let pair = matches(&sees, a, b, 0).filter(|_| b == last);
                loops.insert((a, b), pair);
            }
        }
        assert_eq!(
            close_loops(&mut est, last, &[], &mut loops, &views, &k, &config),
            0
        );
        assert_unchanged(&est, &before);
    }

    /// The wall looks the same twelve steps on, for every view and with exact geometry. Only
    /// what the map knows already tells that the loop is false.
    #[test]
    fn a_place_that_looks_the_same_does_not_bend_the_map() {
        let (mut est, views, k, sees) = walk();
        let config = MapperConfig::default();
        let last = VIEWS - 1;
        let mut loops = LoopPairs::new();
        for a in 0..VIEWS {
            for b in a + config.loop_closure_min_gap + 1..VIEWS {
                loops.insert((a, b), matches(&sees, a, b, 0).filter(|_| b < last - 3));
            }
        }
        // The way back is tied to the way there up to here.
        for view in VIEWS / 2..last - 3 {
            close_loops(&mut est, view, &[], &mut loops, &views, &k, &config);
        }
        let before = est.clone();
        for a in 0..VIEWS {
            for b in last - 3..VIEWS {
                loops.insert(
                    (a, b),
                    matches(&sees, b, a, 2 * PERIOD).map(|mut pair| {
                        pair.inliers.iter_mut().for_each(|i| *i = (i.1, i.0));
                        (pair.a, pair.b) = (a, b);
                        pair
                    }),
                );
            }
        }
        assert!(loops[&(12, last)].is_some());
        assert_eq!(
            close_loops(&mut est, last, &[], &mut loops, &views, &k, &config),
            0
        );
        assert_unchanged(&est, &before);
    }

    /// `exact_map` with the last two views of each track on tracks and landmarks of their
    /// own.
    fn split_map() -> (Est, Vec<View>, CameraIntrinsics) {
        let (mut est, views, k) = exact_map(5);
        for track in 0..est.track_obs.len() {
            let rest = est.track_obs[track].split_off(3);
            est.point_obs[track].truncate(3);
            est.track_point.push(Some(est.points.len()));
            est.point_tracks.push(est.track_obs.len());
            est.points.push(est.points[track]);
            est.point_obs.push(rest.clone());
            est.track_obs.push(rest);
        }
        (est, views, k)
    }

    #[test]
    fn a_match_merges_two_landmarks_that_are_one() {
        let (mut est, views, k) = split_map();
        let mut owner = track_owners(&est);
        for p in 0..60 {
            let (left, right) = ((1, p), (4, p));
            assert!(fuse_observation(
                &mut est, &mut owner, left, right, &views, &k, 4.0
            ));
            assert!(!fuse_observation(
                &mut est, &mut owner, left, right, &views, &k, 4.0
            ));
        }
        retire_landmarks(&mut est);
        assert_sound(&est);
        assert_eq!(owner, track_owners(&est));
        assert_eq!(est.points.len(), 60);
        assert!(est.point_obs.iter().all(|o| o.len() == 5));
    }

    /// Matches between views 1 and 4 of the split map, of which 15 are right and 25 wrong.
    fn few_right_matches() -> VerifiedPair {
        let mut pair = synthetic_pair(1, 4, 40);
        for (_, there) in &mut pair.inliers[15..] {
            *there = (*there + 17) % 60;
        }
        pair
    }

    fn close_loop_of_split_map(est: &mut Est, views: &[View], k: &CameraIntrinsics) -> usize {
        let config = MapperConfig {
            loop_closure_min_gap: 2,
            ..MapperConfig::default()
        };
        let mut loops = LoopPairs::new();
        for (a, b) in [(0, 3), (0, 4)] {
            loops.insert((a, b), None);
        }
        loops.insert((1, 4), Some(few_right_matches()));
        close_loops(est, 4, &[], &mut loops, views, k, &config)
    }

    #[test]
    fn a_view_that_faces_away_from_the_landmarks_disagrees() {
        let (mut est, views, k) = split_map();
        let pair = synthetic_pair(1, 4, 60);
        let config = MapperConfig::default();
        assert!(loop_is_consistent(&est, &pair, &views, &k, &config));
        let turn = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), std::f64::consts::PI);
        est.poses[4] = Pose::from_quat_translation(turn, est.poses[4].translation);
        // Only the landmarks of the other view tell.
        est.point_obs[60..].iter_mut().for_each(Vec::clear);
        retire_landmarks(&mut est);
        assert!(!loop_is_consistent(&est, &pair, &views, &k, &config));
    }

    #[test]
    fn mostly_wrong_matches_link_nothing() {
        let (mut est, views, k) = split_map();
        let before = est.clone();
        assert_eq!(close_loop_of_split_map(&mut est, &views, &k), 0);
        assert_unchanged(&est, &before);
    }

    #[test]
    fn views_of_one_place_are_linked_by_the_matches_that_fit() {
        let (mut est, views, k) = split_map();
        let mut owner = track_owners(&est);
        for p in 40..40 + MIN_SHARED {
            assert!(fuse_observation(
                &mut est,
                &mut owner,
                (1, p),
                (4, p),
                &views,
                &k,
                4.0
            ));
        }
        retire_landmarks(&mut est);
        assert_eq!(close_loop_of_split_map(&mut est, &views, &k), 1);
        assert_sound(&est);
        assert_eq!(shared_landmarks(&est, 1, 4), MIN_SHARED + 15);
        // Every landmark is still one point: its keypoints have the same number.
        assert!(
            est.point_obs
                .iter()
                .all(|o| o.iter().all(|n| n.1 == o[0].1))
        );
    }

    #[test]
    fn a_wrong_match_leaves_both_landmarks() {
        let (mut est, views, k) = split_map();
        let before = est.clone();
        let mut owner = track_owners(&est);
        // Two corners that are apart in space.
        assert!(!fuse_observation(
            &mut est,
            &mut owner,
            (1, 0),
            (4, 1),
            &views,
            &k,
            4.0
        ));
        // One that view 3 sees in another place than the match says.
        est.track_obs[0].push((3, 1));
        owner.insert((3, 1), 0);
        est.track_obs[61].retain(|o| *o != (3, 1));
        assert!(!fuse_observation(
            &mut est,
            &mut owner,
            (1, 0),
            (4, 0),
            &views,
            &k,
            4.0
        ));
        assert_eq!(est.points, before.points);
        assert_eq!(est.point_obs, before.point_obs);
    }

    #[test]
    fn neighbours_have_to_find_nearly_the_same_drift() {
        let at = |x, y, z, turn: f64, scale| {
            let turn = UnitQuaternion::from_euler_angles(turn, 0.4, -0.2);
            Similarity3::from_parts(Translation3::new(x, y, z), turn, scale)
        };
        let (drift, now) = (at(3.0, -1.0, 2.0, 0.1, 1.5), at(1.0, 2.0, 3.0, -0.7, 1.0));
        let depth = 5.0;
        // Off by so many degrees, so many depths, and this logarithm of the scale.
        let accepts = |degrees: f64, share: f64, log: f64| {
            let turn = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), degrees.to_radians());
            let shift = Translation3::new(0.0, share * depth, 0.0);
            let off = Similarity3::from_parts(shift, turn, log.exp());
            same_drift(&drift, &now, &(drift * now * off), depth)
        };
        assert!(accepts(0.0, 0.0, 0.0));
        assert!(accepts(3.9, 0.099, 0.149) && accepts(-3.9, -0.099, -0.149));
        assert!(!accepts(4.1, 0.0, 0.0) && !accepts(-4.1, 0.0, 0.0));
        assert!(!accepts(0.0, 0.101, 0.0) && !accepts(0.0, -0.101, 0.0));
        assert!(!accepts(0.0, 0.0, 0.151) && !accepts(0.0, 0.0, -0.151));
    }

    /// The last view and `astray` of the neighbours that are linked as well are where the
    /// others do not expect them. Most of those have to find the drift of the last view.
    #[test]
    fn a_drift_that_most_neighbours_do_not_find_is_left() {
        let config = MapperConfig::default();
        let last = VIEWS - 1;
        let close = |astray: &[usize]| {
            let (mut est, views, k, sees) = walk();
            let_drift(&mut est);
            for &view in astray {
                est.poses[view].translation.x += 1.0;
            }
            let mut loops = LoopPairs::new();
            for a in 0..VIEWS {
                for b in a + config.loop_closure_min_gap + 1..VIEWS {
                    let linked = b >= last - 3;
                    loops.insert((a, b), matches(&sees, a, b, 0).filter(|_| linked));
                }
            }
            let before = est.clone();
            let closed = close_loops(&mut est, last, &[], &mut loops, &views, &k, &config);
            (closed, est, before)
        };
        let (closed, est, _) = close(&[last - 3]);
        assert!(closed > 0);
        assert!(drift(&est) < 0.002, "{}", drift(&est));
        let (closed, est, before) = close(&[last - 3, last - 2]);
        assert_eq!(closed, 0);
        assert_unchanged(&est, &before);
    }

    #[test]
    fn two_views_of_the_other_side_have_to_locate_a_view() {
        let (est, views, k, sees) = walk();
        let config = MapperConfig::default();
        let last = VIEWS - 1;
        let first = matches(&sees, 0, last, 0).unwrap();
        // The second one with so many landmarks that the first one sees too.
        let by_two = |n: usize| {
            let mut second = matches(&sees, 1, last, 0).unwrap();
            second.inliers.retain(|m| first.inliers.contains(m));
            assert!(second.inliers.len() > n);
            second.inliers.truncate(n);
            locate(&est, last, &[&first, &second], &views, &k, &config)
        };
        assert!(locate(&est, last, &[&first], &views, &k, &config).is_none());
        assert!(by_two(MIN_WITNESSES.1 - 1).is_none());
        let located = by_two(MIN_WITNESSES.1).unwrap();
        let known = landmarks_of(&est, 0);
        let expected = first.inliers.iter().filter(|m| known.contains_key(&m.0));
        assert_eq!(located.placed.len(), expected.count());
        // The map is as in truth, so the view is where it was, and in the same unit.
        let off = to_node(&est.pose_of(last).unwrap()).inverse() * located.pose;
        assert!(off.isometry.translation.vector.norm() < 1e-6);
        assert!((off.scaling() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_correction_may_cost_few_observations() {
        let (before, _, _) = exact_map(5);
        let all = before.point_obs.iter().map(Vec::len).sum::<usize>();
        assert_eq!(all, 300);
        let without = |lost: usize| {
            let mut now = before.clone();
            for seen in &mut now.point_obs[..lost] {
                seen.pop();
            }
            keeps_observations(&before, &now)
        };
        assert!(without(0) && without(3));
        assert!(!without(4));
        // Two in 242 are few, but not if they are all that a view has.
        let mut before = before;
        for seen in &mut before.point_obs[2..] {
            seen.retain(|o| o.0 != 4);
        }
        let mut now = before.clone();
        now.point_obs[0].pop();
        assert!(keeps_observations(&before, &now));
        now.point_obs[1].pop();
        assert!(!keeps_observations(&before, &now));
    }

    #[test]
    fn a_loop_is_closed_once_half_of_its_landmarks_are_shared() {
        let (mut est, views, k) = split_map();
        let located = [Located {
            view: 4,
            pose: Similarity3::identity(),
            placed: (0..60).map(|p| (p, p)).collect(),
        }];
        let far = BTreeSet::from([0, 1]);
        let mut owner = track_owners(&est);
        for p in 0..30 {
            assert!(!is_closed(&est, &located, &far), "{p}");
            let (left, right) = ((1, p), (4, p));
            assert!(fuse_observation(
                &mut est, &mut owner, left, right, &views, &k, 4.0
            ));
        }
        assert!(is_closed(&est, &located, &far));
    }
}
