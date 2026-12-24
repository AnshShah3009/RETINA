//! Joining two maps of parts of the scene that share a view.
//!
//! Growing stops where the next view sees too few landmarks. A map that was started on
//! the other side of such a place often reaches the same view from there. Its pose in
//! both maps gives everything between them but the scale, and the landmarks that it sees
//! in both give that.

use super::partners::MIN_MARGIN;
use super::placement::agreement;
use super::*;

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
    let only =
        |a: &Est, b: &Est, v: usize| a.cam_of_view[v].is_some() && b.cam_of_view[v].is_none();
    let across: Vec<&VerifiedPair> = verified
        .iter()
        .filter(|p| {
            (only(est, other, p.a) && only(other, est, p.b))
                || (only(est, other, p.b) && only(other, est, p.a))
        })
        .collect();
    let mut best: Option<(usize, Similarity)> = None;
    for view in 0..views.len() {
        let (Some(here), Some(there)) = (est.pose_of(view), other.pose_of(view)) else {
            continue;
        };
        let furthest = partners_of(est, view, verified, views, intrinsics)
            .iter()
            .chain(&partners_of(other, view, verified, views, intrinsics))
            .map(|partner| partner.furthest)
            .fold(0.0, f32::max);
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

/// Add the views and landmarks of `other` that `est` lacks. Returns the new views; none
/// if it is not certain how the maps lie to each other.
pub(super) fn join(
    est: &mut Est,
    other: &Est,
    verified: &[VerifiedPair],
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
    let Some(similarity) = placed_in(est, other, verified, views, intrinsics, config) else {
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
    for &view in &new {
        extend_tracks_for_view(est, view, verified, views, intrinsics, config);
    }
    triangulate_new_tracks(est, views, intrinsics, config);
    add_sightings(est, views, intrinsics, config);
    new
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

    fn join_with(scene: &Scene, est: &mut Est, other: &Est, across: VerifiedPair) -> Vec<usize> {
        let verified = [scene.pair(2, 3), scene.pair(3, 4), across];
        join(
            est,
            other,
            &verified,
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
        let new = join(&mut est, &other, &verified, &scene.views, &scene.k, &config);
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
}
