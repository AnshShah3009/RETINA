//! Joining two maps of parts of the scene.
//!
//! Growing stops where the next view sees too few landmarks. A map that was started on
//! the other side of such a place often reaches the same view from there. Its pose in
//! both maps gives everything between them but the scale, and the landmarks that it sees
//! in both give that.
//!
//! At a fast turn they often see no landmark in common there. Then only the scale is
//! missing, and all that one map sees of the landmarks of the other votes on it.
//!
//! Maps without a common view can still show the same place, from quite another side or
//! at another time. A single pair of such views has too few matches to go by. Those of
//! all pairs together tell how the maps lie to each other, as each match is a landmark in
//! both of them.

use super::loops::ADJUSTMENT_ITERATIONS;
use super::partners::{MIN_MARGIN, landmarks_on_line};
use super::placement::{Line, agreement};
use super::*;
use nalgebra::{SMatrix, SVector, Vector2};

/// `x -> scale * (rotation * x) + translation`.
#[derive(Debug, Clone, Copy)]
struct Similarity {
    scale: f64,
    rotation: nalgebra::UnitQuaternion<f64>,
    translation: Vector3<f64>,
}

impl Similarity {
    /// The one that puts a camera at `from` in one map where it is at `to` in the other.
    /// Both are world-to-camera poses.
    fn between(from: &Pose, to: &Pose, scale: f64) -> Self {
        let back = to.rotation.inverse();
        Self {
            scale,
            rotation: back * from.rotation,
            translation: back * (from.translation * scale - to.translation),
        }
    }

    fn point(&self, x: &Point3<f64>) -> Point3<f64> {
        Point3::from(self.rotation * x.coords * self.scale + self.translation)
    }

    /// A world-to-camera pose of the one map in the other.
    fn camera(&self, pose: &Pose) -> Pose {
        let rotation = pose.rotation * self.rotation.inverse();
        let translation = pose.translation * self.scale - rotation * self.translation;
        Pose::from_quat_translation(rotation, translation)
    }

    /// The other way around: a pose in the map that is mapped to.
    fn camera_back(&self, pose: &Pose) -> Pose {
        let rotation = pose.rotation * self.rotation;
        let translation = (pose.rotation * self.translation + pose.translation) / self.scale;
        Pose::from_quat_translation(rotation, translation)
    }

    /// Turned by the first three of `step`, shifted by the next three, and scaled by the
    /// exponential of the last.
    fn moved(&self, step: &SVector<f64, 7>) -> Self {
        let turn = Vector3::new(step[0], step[1], step[2]);
        let turn = nalgebra::UnitQuaternion::from_scaled_axis(turn);
        Self {
            scale: self.scale * step[6].exp(),
            rotation: turn * self.rotation,
            translation: self.translation + Vector3::new(step[3], step[4], step[5]),
        }
    }
}

/// How much two estimates of the scale may differ and still count as the same.
const SAME_SCALE: f64 = 1.1;

/// Share of the matches between the maps that have to agree with how they are joined, or
/// of the landmarks in both maps if there are no such matches.
const CONSISTENT: f64 = 0.6;

/// The scale that most of `ratios` agree on, how many do, and how many more that is than
/// for any other.
fn common_scale(ratios: &mut [f64]) -> Option<(f64, usize, usize)> {
    ratios.sort_by(f64::total_cmp);
    let around = |scale: f64| {
        let first = ratios.partition_point(|&r| r < scale / SAME_SCALE);
        let last = ratios.partition_point(|&r| r <= scale * SAME_SCALE);
        first..last
    };
    let best = ratios
        .iter()
        .map(|&r| around(r))
        .max_by_key(ExactSizeIterator::len)?;
    let scale = ratios[best.start + best.len() / 2];
    let elsewhere = ratios
        .iter()
        .filter(|&&r| (r / scale).max(scale / r) > SAME_SCALE * SAME_SCALE)
        .map(|&r| around(r).len())
        .max()
        .unwrap_or(0);
    Some((scale, best.len(), best.len() - elsewhere))
}

/// The landmarks in front of a camera of a map: where its pose projects them, how far
/// away they are, and which they are.
fn projected(
    est: &Est,
    pose: &Pose,
    intrinsics: &CameraIntrinsics,
) -> Vec<(Point2<f64>, f64, usize)> {
    let (width, height) = (f64::from(intrinsics.width), f64::from(intrinsics.height));
    (0..est.points.len())
        .filter_map(|landmark| {
            let at = project_world(pose, intrinsics, &est.points[landmark])?;
            let inside = (0.0..width).contains(&at.x) && (0.0..height).contains(&at.y);
            inside.then(|| (at, pose.transform_point(&est.points[landmark]).z, landmark))
        })
        .collect()
}

/// For the landmarks that a view would see at the same place in both maps, how many times
/// further away they are in `est` than in `other`.
///
/// Where a pose projects a landmark does not depend on the scale. So they need not be
/// among the few that the view itself was matched with.
fn depth_ratios(
    est: &Est,
    other: &Est,
    view: usize,
    furthest: f32,
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> Vec<f64> {
    let (Some(here), Some(there)) = (est.pose_of(view), other.pose_of(view)) else {
        return Vec::new();
    };
    let kind = DescriptorKind::of(&views[view].descriptors).match_type();
    let descriptors = |observations: &[(usize, usize)]| -> Vec<&cv_core::Descriptor> {
        observations
            .iter()
            .filter_map(|&(v, k)| views[v].descriptors.descriptors.get(k))
            .collect()
    };
    let theirs = projected(other, &there, intrinsics);
    projected(est, &here, intrinsics)
        .iter()
        .filter_map(|(at, depth, landmark)| {
            let own = descriptors(&est.point_obs[*landmark]);
            theirs
                .iter()
                .filter(|(p, _, _)| (p - at).norm() <= config.max_reproj_px)
                .filter_map(|&(_, far, l)| {
                    let distance = descriptors(&other.point_obs[l])
                        .iter()
                        .flat_map(|a| own.iter().map(|b| kind.distance(a, b)))
                        .min_by(f32::total_cmp)?;
                    Some((distance, depth / far))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .filter(|&(distance, _)| distance <= furthest)
                .map(|(_, ratio)| ratio)
        })
        .collect()
}

/// The verified pairs of a view that only `est` has and one that only `other` has.
fn across<'a>(est: &Est, other: &Est, verified: &'a [VerifiedPair]) -> Vec<&'a VerifiedPair> {
    let only =
        |a: &Est, b: &Est, v: usize| a.cam_of_view[v].is_some() && b.cam_of_view[v].is_none();
    verified
        .iter()
        .filter(|p| {
            (only(est, other, p.a) && only(other, est, p.b))
                || (only(est, other, p.b) && only(other, est, p.a))
        })
        .collect()
}

/// Descriptor distance up to which something that `view` sees is taken for right.
fn furthest_match(
    est: &Est,
    other: &Est,
    view: usize,
    verified: &[VerifiedPair],
    views: &[View],
    intrinsics: &CameraIntrinsics,
) -> f32 {
    partners_of(est, view, verified, views, intrinsics)
        .iter()
        .chain(&partners_of(other, view, verified, views, intrinsics))
        .map(|partner| partner.furthest)
        .fold(0.0, f32::max)
}

/// Where the map `other` lies in `est`, or `None` if that is not certain.
///
/// The views that both maps have propose it. Their landmarks have to agree on one scale,
/// clearly more than on any other. The verified pairs between a view that only `est` has
/// and one that only `other` has were used by neither map, so most of their matches have
/// to agree too. Without such a pair nothing else can tell a wrong scale, so most of the
/// landmarks have to agree on it.
fn placed_in(
    est: &Est,
    other: &Est,
    verified: &[VerifiedPair],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> Option<Similarity> {
    let limits = limits(intrinsics, config);
    let across = across(est, other, verified);
    let mut best: Option<(usize, Similarity)> = None;
    for view in 0..views.len() {
        let (Some(here), Some(there)) = (est.pose_of(view), other.pose_of(view)) else {
            continue;
        };
        let furthest = furthest_match(est, other, view, verified, views, intrinsics);
        let mut ratios = depth_ratios(est, other, view, furthest, views, intrinsics, config);
        let Some((scale, of_one_scale, margin)) = common_scale(&mut ratios) else {
            continue;
        };
        let similarity = Similarity::between(&there, &here, scale);
        let (mut agree, mut matches) = (0, 0);
        for pair in &across {
            let new = if est.cam_of_view[pair.a].is_some() {
                pair.b
            } else {
                pair.a
            };
            let partners = partners_of(est, new, std::slice::from_ref(pair), views, intrinsics);
            let Some(pose) = other.pose_of(new) else {
                continue;
            };
            agree += agreement(&similarity.camera(&pose), &partners, &[], limits).matches;
            matches += pair.inliers.len();
        }
        let (support, of) = if matches > 0 {
            (agree, matches)
        } else {
            (of_one_scale, ratios.len())
        };
        if margin < MIN_MARGIN || (support as f64) < CONSISTENT * of as f64 {
            continue;
        }
        if best.is_none_or(|(most, _)| agree + margin > most) {
            best = Some((agree + margin, similarity));
        }
    }
    best.map(|(_, similarity)| similarity)
}

/// Matches that have to agree on how two maps lie to each other, and the pairs of views
/// that have to contribute at least [`MIN_EACH`] of them.
const MIN_COMMON: usize = 15;
const MIN_PAIRS: usize = 2;
const MIN_EACH: usize = 4;

/// Share of the matches between two maps that has to agree. Less than [`CONSISTENT`], as
/// these pairs passed no other test than the epipolar one.
const MIN_COMMON_SHARE: f64 = 0.4;

/// Reprojection error of a landmark of one map in a view of the other, as a multiple of
/// what it may have within a map: both have drifted by themselves.
const COMMON_GATE: f64 = 3.0;

const COMMON_SAMPLES: u64 = 4000;

/// `(view, keypoint)`.
type Node = (usize, usize);

/// Where one map lies in the other, and the features of both that are the same.
type Join = (Similarity, Vec<(Node, Node)>);

/// A match between two maps: the landmark and the feature in each.
#[derive(Clone, Copy)]
struct Common {
    pair: usize,
    here: (usize, Node),
    there: (usize, Node),
}

/// Where the map `other` lies in `est` according to the matches of `crossing`, pairs of a
/// view that only `est` has and one that only `other` has. Also returns the features
/// that these matches say are the same.
fn placed_by_matches(
    est: &Est,
    other: &Est,
    crossing: &[&VerifiedPair],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> Option<Join> {
    let landmarks = |map: &Est| -> std::collections::HashMap<Node, usize> {
        let seen = map.point_obs.iter().enumerate();
        seen.flat_map(|(l, nodes)| nodes.iter().map(move |&node| (node, l)))
            .collect()
    };
    let (ours, theirs) = (landmarks(est), landmarks(other));
    let mut matches: Vec<Common> = Vec::new();
    for (pair, p) in crossing.iter().enumerate() {
        for &(ka, kb) in &p.inliers {
            let (a, b) = ((p.a, ka), (p.b, kb));
            let (here, there) = if est.cam_of_view[p.a].is_some() {
                (a, b)
            } else {
                (b, a)
            };
            if let (Some(&l), Some(&m)) = (ours.get(&here), theirs.get(&there)) {
                matches.push(Common {
                    pair,
                    here: (l, here),
                    there: (m, there),
                });
            }
        }
    }
    if matches.len() < MIN_COMMON {
        return None;
    }

    let limit = COMMON_GATE * config.max_reproj_px;
    let near = |pose: Pose, point: &Point3<f64>, (view, keypoint): Node| {
        project_world(&pose, intrinsics, point)
            .is_some_and(|at| (at - views[view].keypoints[keypoint].pt()).norm() <= limit)
    };
    let agrees = |s: &Similarity, m: &Common| {
        let (Some(here), Some(there)) = (est.pose_of(m.here.1.0), other.pose_of(m.there.1.0))
        else {
            return false;
        };
        near(here, &s.point(&other.points[m.there.0]), m.here.1)
            && near(s.camera(&there), &est.points[m.here.0], m.there.1)
    };
    let fit = |chosen: &[Common]| -> Option<Similarity> {
        let from: Vec<_> = chosen.iter().map(|m| other.points[m.there.0]).collect();
        let to: Vec<_> = chosen.iter().map(|m| est.points[m.here.0]).collect();
        let found = cv_calib3d::fit_similarity_3d(&from, &to, true).ok()?;
        let scale = found.scaling();
        (scale.is_finite() && scale > 0.0).then_some(Similarity {
            scale,
            rotation: found.isometry.rotation,
            translation: found.isometry.translation.vector,
        })
    };
    let agreeing = |s: &Similarity| -> Vec<Common> {
        matches.iter().copied().filter(|m| agrees(s, m)).collect()
    };
    let (_, _, mut similarity) = (0..COMMON_SAMPLES)
        .into_par_iter()
        .filter_map(|sample| {
            // Three different matches, by a step through all of them that has no order.
            let mut state = sample;
            let mut next = || {
                state = state
                    .wrapping_add(0x9e37_79b9_7f4a_7c15)
                    .wrapping_mul(0xbf58_476d_1ce4_e5b9);
                matches[((state >> 33) % matches.len() as u64) as usize]
            };
            let s = fit(&[next(), next(), next()])?;
            let count = matches.iter().filter(|m| agrees(&s, m)).count();
            Some((count, std::cmp::Reverse(sample), s))
        })
        .max_by_key(|&(count, sample, _)| (count, sample))?;
    let mut found = agreeing(&similarity);
    for _ in 0..3 {
        let better = fit(&found)?;
        let now = agreeing(&better);
        if now.len() < found.len() {
            break;
        }
        (similarity, found) = (better, now);
    }

    let mut by_pair = vec![0; crossing.len()];
    for m in &found {
        by_pair[m.pair] += 1;
    }
    let clear = found.len() >= MIN_COMMON
        && found.len() as f64 >= MIN_COMMON_SHARE * matches.len() as f64
        && by_pair.iter().filter(|&&n| n >= MIN_EACH).count() >= MIN_PAIRS;
    let same = found.iter().map(|m| (m.here.1, m.there.1)).collect();
    clear.then_some((similarity, same))
}

/// Shared views that are asked for a scale by [`placed_by_votes`]. Maps that share more
/// have been joined by [`placed_in`], or else do not fit.
const MAX_SHARED: usize = 2;

/// Scales of one shared view that are looked into.
const MAX_SCALES: usize = 12;

/// Scales that differ by less than this factor are one and the same answer.
const SCALE_SLACK: f64 = 1.3;

/// Scales that are looked into differ by at least this factor.
const SCALE_STEP: f64 = 1.12;

/// How many more sightings have to agree with one way to join the maps than with any other,
/// and how many times as many. Some agree with nearly any scale. On fr1/room the right ways
/// led by 16 to 75; of 72 maps that were turned to where nothing fits none led by more
/// than 9.
const MIN_LEAD: usize = 14;
const MIN_LEAD_FACTOR: f64 = 1.5;

/// Radii in pixels within which a landmark is searched for around where it should be,
/// while it becomes clearer how the maps lie.
const CROSSING_RADII_PX: [f64; 3] = [12.0, 12.0, 6.0];

/// A landmark of one map that a view which only the other has seems to see.
#[derive(Clone, Copy)]
struct Crossing {
    /// Whether the landmark is one of the map that is to be joined.
    theirs: bool,
    landmark: usize,
    /// The view and its feature.
    seen: Node,
}

/// Two maps that may show the same place.
struct Pairing<'a> {
    est: &'a Est,
    other: &'a Est,
    views: &'a [View],
    intrinsics: &'a CameraIntrinsics,
    config: &'a MapperConfig,
    /// Descriptor distance up to which a match is taken for right.
    furthest: f32,
}

impl Pairing<'_> {
    /// The map with the landmark, and the one with the view that sees it.
    fn sides(&self, theirs: bool) -> (&Est, &Est) {
        if theirs {
            (self.other, self.est)
        } else {
            (self.est, self.other)
        }
    }

    /// The views that see landmarks of the other map, each with its pose.
    fn onlookers(&self, theirs: bool) -> Vec<(usize, Pose)> {
        let (from, to) = self.sides(theirs);
        let poses = to
            .views_of_cam
            .iter()
            .copied()
            .zip(to.poses.iter().copied());
        poses
            .filter(|&(view, _)| from.cam_of_view[view].is_none())
            .collect()
    }

    /// What the views may see of the landmarks of the other map if the `shared` view is
    /// where both have it, whatever the scale is; and the scale that each asks for.
    fn at_any_scale(&self, shared: usize) -> Vec<(Crossing, f64)> {
        let all = vec![true; self.views.len()];
        let limit = COMMON_GATE * self.config.f_ransac_threshold_px;
        let mut found = Vec::new();
        for theirs in [false, true] {
            let (from, to) = self.sides(theirs);
            let (Some(here), Some(there)) = (from.pose_of(shared), to.pose_of(shared)) else {
                continue;
            };
            let onlookers = self.onlookers(theirs);
            found.par_extend(onlookers.par_iter().flat_map_iter(|(view, pose)| {
                let line = Line::scaled(&here, &pose.compose(&there.inverse()));
                let seen = landmarks_on_line(
                    from,
                    *view,
                    &line,
                    &all,
                    self.furthest,
                    limit,
                    self.views,
                    self.intrinsics,
                );
                seen.into_iter().filter_map(move |(landmark, keypoint)| {
                    let at = self.views[*view].keypoints[keypoint].pt();
                    let ray = self.intrinsics.unproject(at, 1.0).coords.xy();
                    let distance = line.distance_to(&(from.points[landmark], ray))?;
                    let crossing = Crossing {
                        theirs,
                        landmark,
                        seen: (*view, keypoint),
                    };
                    Some((crossing, if theirs { 1.0 / distance } else { distance }))
                })
            }));
        }
        found
    }

    /// From where a landmark is seen to where it should be, in pixels.
    fn error(&self, lies: &Similarity, crossing: &Crossing) -> Option<Vector2<f64>> {
        let (from, to) = self.sides(crossing.theirs);
        let (view, keypoint) = crossing.seen;
        let (point, pose) = (from.points[crossing.landmark], to.pose_of(view)?);
        let at = if crossing.theirs {
            project_world(&pose, self.intrinsics, &lies.point(&point))?
        } else {
            project_world(&lies.camera(&pose), self.intrinsics, &point)?
        };
        Some(at - self.views[view].keypoints[keypoint].pt())
    }

    fn agrees(&self, lies: &Similarity, crossing: &Crossing, limit_px: f64) -> bool {
        self.error(lies, crossing)
            .is_some_and(|error| error.norm() <= limit_px)
    }

    /// What the views see within `radius` pixels of where it should be.
    fn around(&self, lies: &Similarity, radius: f64) -> Vec<Crossing> {
        let mut found = Vec::new();
        for theirs in [false, true] {
            let est = self.sides(theirs).0;
            let onlookers = self.onlookers(theirs);
            found.par_extend(onlookers.par_iter().flat_map_iter(|&(view, pose)| {
                let search = LandmarkSearch {
                    est,
                    views: self.views,
                    view,
                    candidates: (0..est.points.len()).collect(),
                    furthest: self.furthest,
                };
                // Seen from the landmarks' map.
                let pose = if theirs {
                    lies.camera_back(&pose)
                } else {
                    lies.camera(&pose)
                };
                let near = search.near(&pose, radius, self.intrinsics);
                near.into_iter().map(move |(landmark, keypoint)| Crossing {
                    theirs,
                    landmark,
                    seen: (view, keypoint),
                })
            }));
        }
        found
    }

    /// Move the second map to where the crossings that agree within `limit_px` fit best.
    fn settle(&self, start: Similarity, crossings: &[Crossing], limit_px: f64) -> Similarity {
        let cost = |lies: &Similarity| -> f64 {
            let limit = limit_px * limit_px;
            crossings
                .iter()
                .map(|c| {
                    self.error(lies, c)
                        .map_or(limit, |e| e.norm_squared().min(limit))
                })
                .sum()
        };
        let mut best = start;
        let mut lowest = cost(&best);
        let mut damping = 1e-4;
        for _ in 0..20 {
            let mut jtj = SMatrix::<f64, 7, 7>::zeros();
            let mut jtr = SVector::<f64, 7>::zeros();
            for crossing in crossings {
                let Some(error) = self
                    .error(&best, crossing)
                    .filter(|error| error.norm() <= limit_px)
                else {
                    continue;
                };
                let mut j = SMatrix::<f64, 2, 7>::zeros();
                for i in 0..7 {
                    let mut step = SVector::<f64, 7>::zeros();
                    step[i] = 1e-6;
                    if let Some(moved) = self.error(&best.moved(&step), crossing) {
                        j.set_column(i, &((moved - error) / 1e-6));
                    }
                }
                jtj += j.tr_mul(&j);
                jtr += j.tr_mul(&error);
            }
            for i in 0..7 {
                jtj[(i, i)] = jtj[(i, i)] * (1.0 + damping) + 1e-9;
            }
            let Some(step) = jtj.cholesky().map(|c| c.solve(&-jtr)) else {
                break;
            };
            let candidate = best.moved(&step);
            let there = cost(&candidate);
            if there < lowest {
                let done = lowest - there < 1e-4 * lowest;
                (best, lowest) = (candidate, there);
                damping = (damping * 0.1).max(1e-9);
                if done {
                    break;
                }
            } else {
                damping *= 10.0;
                if damping > 1e6 {
                    break;
                }
            }
        }
        best
    }

    /// The ways to join the maps over the `shared` view, with what then agrees: the best
    /// first, and no two of about the same scale.
    fn over(&self, shared: usize) -> Vec<(Similarity, Vec<Crossing>)> {
        let (Some(here), Some(there)) = (self.est.pose_of(shared), self.other.pose_of(shared))
        else {
            return Vec::new();
        };
        let differ = |a: f64, b: f64, by: f64| (a / b).max(b / a) > by;
        let votes = self.at_any_scale(shared);
        let limit = CROSSING_RADII_PX[0];
        let mut scales: Vec<(usize, f64)> = votes
            .par_iter()
            .map(|&(_, scale)| {
                let lies = Similarity::between(&there, &here, scale);
                let agree = |(c, _): &&(Crossing, f64)| self.agrees(&lies, c, limit);
                (votes.iter().filter(agree).count(), scale)
            })
            .collect();
        scales.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.total_cmp(&b.1)));
        let mut chosen: Vec<f64> = Vec::new();
        for (_, scale) in scales {
            if chosen.len() < MAX_SCALES && chosen.iter().all(|&c| differ(c, scale, SCALE_STEP)) {
                chosen.push(scale);
            }
        }

        let crossings: Vec<Crossing> = votes.iter().map(|&(crossing, _)| crossing).collect();
        let mut found: Vec<(Similarity, Vec<Crossing>)> = chosen
            .into_iter()
            .map(|scale| {
                let start = Similarity::between(&there, &here, scale);
                let mut lies = self.settle(start, &crossings, limit);
                for radius in CROSSING_RADII_PX {
                    lies = self.settle(lies, &self.around(&lies, radius), radius);
                }
                let radius = CROSSING_RADII_PX[CROSSING_RADII_PX.len() - 1];
                (lies, self.around(&lies, radius))
            })
            .collect();
        found.sort_by_key(|(_, agree)| std::cmp::Reverse(agree.len()));
        let mut different: Vec<(Similarity, Vec<Crossing>)> = Vec::new();
        for (lies, agree) in found {
            if different
                .iter()
                .all(|(d, _)| differ(d.scale, lies.scale, SCALE_SLACK))
            {
                different.push((lies, agree));
            }
        }
        different
    }
}

/// Where the map `other` lies in `est`, from a view that both have but in which they see
/// hardly a landmark in common. Also returns the features that are the same.
///
/// The view leaves nothing open but the scale. Every landmark of the one map that a view of
/// the other seems to see gives one. A single pair of views may have two or three that are
/// right, which is far too few to verify it, but those of all of them agree.
///
/// This is for maps of which nothing else tells. If a verified pair crosses between them, or
/// they have landmarks in common, and [`placed_in`] was not convinced, they contradict each
/// other.
fn placed_by_votes(
    est: &Est,
    other: &Est,
    verified: &[VerifiedPair],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> Option<Join> {
    if !across(est, other, verified).is_empty() {
        return None;
    }
    let sees = |map: &Est, view: usize| {
        let of_view = |nodes: &&Vec<Node>| nodes.iter().any(|&(v, _)| v == view);
        map.point_obs.iter().filter(of_view).count()
    };
    let mut shared: Vec<(usize, usize)> = (0..views.len())
        .filter(|&v| est.cam_of_view[v].is_some() && other.cam_of_view[v].is_some())
        .map(|view| (sees(est, view).min(sees(other, view)), view))
        .collect();
    shared.sort_by_key(|&(landmarks, _)| std::cmp::Reverse(landmarks));

    let mut best: Option<(usize, Join)> = None;
    for &(_, view) in shared.iter().take(MAX_SHARED) {
        let furthest = furthest_match(est, other, view, verified, views, intrinsics);
        if depth_ratios(est, other, view, furthest, views, intrinsics, config).len() >= MIN_MARGIN {
            continue;
        }
        let pairing = Pairing {
            est,
            other,
            views,
            intrinsics,
            config,
            furthest,
        };
        let ways = pairing.over(view);
        let count = |way: usize| ways.get(way).map_or(0, |(_, agree)| agree.len());
        let lead = count(0) - count(1);
        if lead < MIN_LEAD || (count(0) as f64) < MIN_LEAD_FACTOR * count(1) as f64 {
            continue;
        }
        if best.as_ref().is_none_or(|&(l, _)| lead > l) {
            let (lies, agree) = &ways[0];
            let same = agree.iter().map(|crossing| {
                let of = pairing.sides(crossing.theirs).0;
                let own = of.point_obs[crossing.landmark][0];
                if crossing.theirs {
                    (crossing.seen, own)
                } else {
                    (own, crossing.seen)
                }
            });
            best = Some((lead, (*lies, same.collect())));
        }
    }
    best.map(|(_, join)| join)
}

/// Add the views and landmarks of `other` that `est` lacks. Returns the new views; none
/// if it is not certain how the maps lie to each other.
///
/// `crossing` are further pairs between a view that only `est` has and one that only
/// `other` has. They count where the maps share no view that tells.
pub(super) fn join(
    est: &mut Est,
    other: &Est,
    verified: &[VerifiedPair],
    crossing: &[&VerifiedPair],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> Vec<usize> {
    let new: Vec<usize> = other
        .views_of_cam
        .iter()
        .copied()
        .filter(|&view| est.cam_of_view[view].is_none())
        .collect();
    if new.is_empty() {
        return new;
    }
    let (similarity, same) = if let Some(found) =
        placed_in(est, other, verified, views, intrinsics, config)
    {
        (found, Vec::new())
    } else if let Some(found) = placed_by_matches(est, other, crossing, views, intrinsics, config) {
        found
    } else if let Some(found) = placed_by_votes(est, other, verified, views, intrinsics, config) {
        found
    } else {
        return Vec::new();
    };
    for &view in &new {
        if let Some(pose) = other.pose_of(view) {
            est.add_camera(view, similarity.camera(&pose));
        }
    }

    let mut owner = std::collections::HashMap::new();
    for (track, observations) in est.track_obs.iter().enumerate() {
        for &node in observations {
            owner.insert(node, track);
        }
    }
    for (point, observations) in other.points.iter().zip(&other.point_obs) {
        let known = observations.iter().filter_map(|node| owner.get(node)).min();
        let track = known.copied().unwrap_or_else(|| {
            est.track_obs.push(Vec::new());
            est.track_point.push(None);
            est.track_obs.len() - 1
        });
        for &node in observations {
            if !owner.contains_key(&node) {
                merge_observation_into_track(est, &mut owner, track, node);
            }
        }
        if est.track_point[track].is_some() {
            continue;
        }
        let point = similarity.point(point);
        let agrees = |&(view, keypoint): &(usize, usize)| {
            let seen = views[view].keypoints[keypoint].pt();
            est.pose_of(view)
                .and_then(|pose| project_world(&pose, intrinsics, &point))
                .is_some_and(|at| (at - seen).norm() <= config.max_reproj_px)
        };
        let seen: Vec<(usize, usize)> = est.track_obs[track]
            .iter()
            .copied()
            .filter(agrees)
            .collect();
        if seen.len() >= 2 {
            est.track_point[track] = Some(est.points.len());
            est.points.push(point);
            est.point_obs.push(seen);
            est.point_tracks.push(track);
        }
    }
    if !same.is_empty() {
        bring_together(est, &same, views, intrinsics, config);
    }
    for &view in &new {
        extend_tracks_for_view(est, view, verified, views, intrinsics, config);
    }
    triangulate_new_tracks(est, views, intrinsics, config);
    add_sightings(est, views, intrinsics, config);
    new
}

/// Make one landmark of each of the features that are the `same`, and let the map settle.
/// Both parts have drifted, so the landmarks are some way apart at first.
fn bring_together(
    est: &mut Est,
    same: &[(Node, Node)],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) {
    let mut owner = track_owners(est);
    for &(here, there) in same {
        fuse_observation(
            est,
            &mut owner,
            here,
            there,
            views,
            intrinsics,
            f64::INFINITY,
        );
    }
    retire_landmarks(est);
    let wide = MapperConfig {
        max_reproj_px: COMMON_GATE * config.max_reproj_px,
        ba_max_iterations: config.ba_max_iterations.max(ADJUSTMENT_ITERATIONS),
        ..config.clone()
    };
    refine(est, views, intrinsics, &wide);
}

#[cfg(test)]
mod tests {
    use super::super::test_scene::{Scene, matrices};
    use super::*;

    /// Maps of the views 0 to 3 and 3 to 6; the second in a frame and scale of its own.
    fn two_maps(scene: &Scene) -> (Est, Est) {
        let own = Similarity {
            scale: 2.5,
            rotation: nalgebra::UnitQuaternion::from_euler_angles(0.3, -0.2, 0.5),
            translation: Vector3::new(1.0, -2.0, 0.5),
        };
        let mut other = scene.map(&[3, 4, 5, 6]);
        for pose in &mut other.poses {
            *pose = own.camera(pose);
        }
        for point in &mut other.points {
            *point = own.point(point);
        }
        (scene.map(&[0, 1, 2, 3]), other)
    }

    /// These maps, but with no landmark in common: the first has the first `n` points, the
    /// second as many from number 75 on.
    fn maps_of_different_points(scene: &Scene, n: usize) -> (Est, Est) {
        let (mut est, mut other) = two_maps(scene);
        let keep = |map: &mut Est, some: std::ops::Range<usize>| {
            map.points = map.points[some.clone()].to_vec();
            map.point_obs = map.point_obs[some.clone()].to_vec();
            map.point_tracks = (0..some.len()).collect();
            map.track_point = (0..some.len()).map(Some).collect();
            map.track_obs = map.point_obs.clone();
        };
        keep(&mut est, 0..n);
        keep(&mut other, 75..75 + n);
        (est, other)
    }

    fn join_over_a_turn(scene: &Scene, est: &mut Est, other: &Est) -> Vec<usize> {
        let verified = [scene.pair(2, 3), scene.pair(3, 4)];
        let config = MapperConfig::default();
        join(est, other, &verified, &[], &scene.views, &scene.k, &config)
    }

    #[test]
    fn landmarks_seen_elsewhere_give_the_scale() {
        let scene = Scene::new(7);
        let (mut est, other) = maps_of_different_points(&scene, 75);
        assert_eq!(join_over_a_turn(&scene, &mut est, &other), [4, 5, 6]);
        for view in 0..7 {
            assert!(scene.error(&est, view) < 1e-3, "view {view}");
        }
        // The first map's landmarks are now seen by the views of the second.
        let seen = |nodes: &&Vec<Node>| nodes.iter().any(|n| n.0 >= 4 && n.1 < 75);
        assert!(est.point_obs.iter().filter(seen).count() >= 60);
    }

    /// At the end of a map a view is often a little off, and it is there that maps meet.
    #[test]
    fn the_shared_view_may_be_off() {
        let scene = Scene::new(7);
        let (mut est, other) = maps_of_different_points(&scene, 75);
        let shared = est.cam_of_view[3].unwrap();
        let turn = nalgebra::UnitQuaternion::from_euler_angles(0.008, -0.01, 0.005);
        est.poses[shared].rotation = turn * est.poses[shared].rotation;
        assert_eq!(join_over_a_turn(&scene, &mut est, &other), [4, 5, 6]);
        for view in 0..7 {
            assert!(scene.error(&est, view) < 0.01, "view {view}");
        }
    }

    #[test]
    fn few_landmarks_seen_elsewhere_give_no_scale() {
        let scene = Scene::new(7);
        let (mut est, other) = maps_of_different_points(&scene, 2);
        assert!(join_over_a_turn(&scene, &mut est, &other).is_empty());
    }

    #[test]
    fn a_similarity_maps_poses_both_ways() {
        let lies = Similarity {
            scale: 2.5,
            rotation: nalgebra::UnitQuaternion::from_euler_angles(0.3, -0.2, 0.5),
            translation: Vector3::new(1.0, -2.0, 0.5),
        };
        let pose = Scene::new(3).poses[2];
        let back = lies.camera_back(&lies.camera(&pose));
        assert!((back.matrix() - pose.matrix()).norm() < 1e-12);
    }

    #[test]
    fn maps_that_lie_otherwise_get_no_scale() {
        let scene = Scene::new(7);
        let (mut est, mut other) = maps_of_different_points(&scene, 75);
        // The shared view looks elsewhere, so all others do, seen from it.
        let turn = nalgebra::UnitQuaternion::from_euler_angles(0.3, 0.2, 0.0);
        let shared = other.cam_of_view[3].unwrap();
        let pose = other.poses[shared];
        other.poses[shared] =
            Pose::from_quat_translation(turn * pose.rotation, turn * pose.translation);
        assert!(join_over_a_turn(&scene, &mut est, &other).is_empty());
        assert_eq!(est.poses.len(), 4);
    }

    fn join_with(scene: &Scene, est: &mut Est, other: &Est, across: VerifiedPair) -> Vec<usize> {
        let verified = [scene.pair(2, 3), scene.pair(3, 4), across];
        join(
            est,
            other,
            &verified,
            &[],
            &scene.views,
            &scene.k,
            &MapperConfig::default(),
        )
    }

    #[test]
    fn a_shared_view_joins_two_maps() {
        let scene = Scene::new(7);
        let (mut est, other) = two_maps(&scene);
        let new = join_with(&scene, &mut est, &other, scene.pair(2, 4));
        assert_eq!(new, [4, 5, 6]);
        for view in 0..7 {
            assert!(scene.error(&est, view) < 1e-6, "view {view}");
        }
    }

    #[test]
    fn maps_that_agree_on_no_scale_stay_apart() {
        let scene = Scene::new(7);
        let (mut est, mut other) = two_maps(&scene);
        let centre = other.pose_of(3).unwrap().inverse().translation;
        for (i, point) in other.points.iter_mut().enumerate() {
            // Still seen at the same place, but anywhere between half and twice as far.
            let factor = 2f64.powf((i * 37 % 100) as f64 / 50.0 - 1.0);
            point.coords = centre + (point.coords - centre) * factor;
        }
        let before = matrices(&est.poses);
        let new = join_with(&scene, &mut est, &other, scene.pair(2, 4));
        assert!(new.is_empty());
        assert_eq!(matrices(&est.poses), before);
    }

    /// Landmarks of the second map as they are, except that only the first `n` of those
    /// that both maps see agree on a scale, a wrong one.
    fn join_on_few(n: usize) -> (Vec<usize>, usize) {
        let scene = Scene::new(7);
        let (mut est, mut other) = two_maps(&scene);
        let centre = other.pose_of(3).unwrap().inverse().translation;
        let shared = other.points.len();
        for (i, point) in other.points.iter_mut().enumerate() {
            let factor = if i < n {
                1.6
            } else {
                2f64.powf((i * 37 % 100) as f64 / 10.0 - 5.0)
            };
            point.coords = centre + (point.coords - centre) * factor;
        }
        let verified = [scene.pair(2, 3), scene.pair(3, 4)];
        let config = MapperConfig::default();
        let new = join(
            &mut est,
            &other,
            &verified,
            &[],
            &scene.views,
            &scene.k,
            &config,
        );
        (new, shared)
    }

    /// No verified pair crosses, so only the landmarks themselves can speak against it.
    #[test]
    fn a_scale_of_a_few_landmarks_joins_nothing() {
        let (new, shared) = join_on_few(30);
        assert!(shared > 100, "{shared}");
        assert!(new.is_empty(), "{new:?}");
        assert_eq!(join_on_few(shared).0, [4, 5, 6]);
    }

    #[test]
    fn maps_whose_matches_disagree_stay_apart() {
        let scene = Scene::new(7);
        let (mut est, other) = two_maps(&scene);
        let new = join_with(&scene, &mut est, &other, scene.wrong_pair(2, 4));
        assert!(new.is_empty());
    }

    /// The second map without the view that the first one has too.
    fn separate_maps(scene: &Scene) -> (Est, Est) {
        let (est, mut other) = two_maps(scene);
        let mut without = scene.map(&[4, 5, 6]);
        without.poses = other.poses.split_off(1);
        without.points = other.points;
        (est, without)
    }

    /// A pair with `right` right matches and `wrong` ones.
    fn weak_pair(scene: &Scene, a: usize, b: usize, right: usize, wrong: usize) -> VerifiedPair {
        let mut pair = scene.pair(a, b);
        let first = 20 * a;
        pair.inliers = (first..first + right)
            .map(|i| (i, i))
            .chain((0..wrong).map(|i| (100 + i, 140 - i)))
            .collect();
        pair
    }

    fn join_by(scene: &Scene, crossing: &[VerifiedPair]) -> (Est, Vec<usize>) {
        let (mut est, other) = separate_maps(scene);
        let crossing: Vec<&VerifiedPair> = crossing.iter().collect();
        let config = MapperConfig::default();
        let new = join(
            &mut est,
            &other,
            &[],
            &crossing,
            &scene.views,
            &scene.k,
            &config,
        );
        (est, new)
    }

    #[test]
    fn weak_pairs_together_join_maps_without_a_common_view() {
        let scene = Scene::new(7);
        let pairs = [
            weak_pair(&scene, 0, 5, 8, 6),
            weak_pair(&scene, 1, 6, 9, 5),
            weak_pair(&scene, 2, 4, 7, 6),
        ];
        let (est, new) = join_by(&scene, &pairs);
        assert_eq!(new, [4, 5, 6]);
        for view in 0..7 {
            assert!(scene.error(&est, view) < 1e-3, "view {view}");
        }
        // What matched is one landmark now.
        let both =
            |nodes: &Vec<Node>| nodes.iter().any(|n| n.0 < 4) && nodes.iter().any(|n| n.0 >= 4);
        assert!(est.point_obs.iter().filter(|nodes| both(nodes)).count() >= 24);
    }

    #[test]
    fn one_pair_alone_joins_nothing() {
        let scene = Scene::new(7);
        let (_, new) = join_by(&scene, &[weak_pair(&scene, 1, 5, 20, 0)]);
        assert!(new.is_empty(), "{new:?}");
    }

    #[test]
    fn few_right_matches_among_wrong_ones_join_nothing() {
        let scene = Scene::new(7);
        let pairs = [
            weak_pair(&scene, 0, 5, 8, 20),
            weak_pair(&scene, 1, 6, 8, 20),
        ];
        let (_, new) = join_by(&scene, &pairs);
        assert!(new.is_empty(), "{new:?}");
    }
}
