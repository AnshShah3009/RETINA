//! What the verified pairs of a view with registered views say about its pose.
//!
//! PnP judges a pose by the landmarks that agree with it. At the edge of the map these
//! are few and often badly placed. The matches with registered views do not need
//! landmarks. They check a pose that was found by other means, and where PnP finds none
//! they give one themselves.

use super::placement::{
    Limits, Line, PairPlacement, Partner, Sighting, agreement, fit, place_on_line,
};
use super::*;
use cv_calib3d::decompose_homography;
use nalgebra::Vector2;

/// The pixel thresholds of `config` in normalised coordinates.
pub(super) fn limits(intrinsics: &CameraIntrinsics, config: &MapperConfig) -> Limits {
    let focal = 0.5 * (intrinsics.fx + intrinsics.fy);
    Limits {
        projection: config.pnp_ransac_threshold_px / focal,
        epipolar: config.f_ransac_threshold_px / focal,
    }
}

/// The registered views that `view` forms verified pairs with.
pub(super) fn partners_of(
    est: &Est,
    view: usize,
    verified: &[VerifiedPair],
    views: &[View],
    intrinsics: &CameraIntrinsics,
) -> Vec<Partner> {
    verified
        .iter()
        .filter(|pair| pair.model.motion != TwoViewModel::PureRotation)
        .filter_map(|pair| {
            let second = pair.b == view;
            let other = match second {
                true => pair.a,
                false if pair.a == view => pair.b,
                false => return None,
            };
            let pose = est.pose_of(other)?;
            let kind = DescriptorKind::of(&views[view].descriptors).match_type();
            let mut known: Vec<f32> = pair
                .inliers
                .iter()
                .map(|&(a, b)| {
                    let descriptors = |view: usize| &views[view].descriptors.descriptors;
                    kind.distance(&descriptors(pair.a)[a], &descriptors(pair.b)[b])
                })
                .collect();
            known.sort_by(f32::total_cmp);
            Some(Partner {
                view: other,
                furthest: known[(known.len() - 1) * 9 / 10],
                pose,
                relative: pair
                    .pose_b
                    .iter()
                    .chain(&pair.other_poses_b)
                    .map(|&pose| {
                        let mut pose = if second { pose } else { pose.inverse() };
                        pose.translation.normalize_mut();
                        pose
                    })
                    .collect(),
                matches: matched_points(pair, second, views, intrinsics),
            })
        })
        .collect()
}

/// How far a pose can be relied on: the [`support`] by the landmarks that were `placed`
/// with it, times the share of the matches with `partners` that agree with it.
///
/// A wrong pose always finds some landmarks to agree with, and a wrong pair always
/// agrees with itself.
pub(super) fn confidence(
    est: &Est,
    pose: &Pose,
    placed: &[(usize, usize)],
    partners: &[Partner],
    limits: Limits,
) -> f64 {
    let matches: usize = partners.iter().map(|p| p.matches.len()).sum();
    let agree = agreement(pose, partners, &[], limits).matches;
    let share = match matches {
        0 => UNCHECKED_SHARE,
        _ => agree as f64 / matches as f64,
    };
    (share + SHARE_FLOOR) * support(est, placed)
}

/// Added to the share of matches that agree, so that a right pose is not given up for
/// matches which a blurred image or a rolling shutter has shifted.
const SHARE_FLOOR: f64 = 0.1;

/// What counts as the share of matches that agree if there are none to ask.
const UNCHECKED_SHARE: f64 = 0.5;

/// How many of the matches of the verified pairs between registered views agree with
/// their poses, and how many there are.
pub(super) fn explained(
    est: &Est,
    verified: &[VerifiedPair],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> (usize, usize) {
    let limits = limits(intrinsics, config);
    let (mut agree, mut matches) = (0, 0);
    for pair in verified {
        let Some(pose) = est.pose_of(pair.b) else {
            continue;
        };
        let partner = partners_of(est, pair.b, std::slice::from_ref(pair), views, intrinsics);
        agree += agreement(&pose, &partner, &[], limits).matches;
        matches += partner.iter().map(|p| p.matches.len()).sum::<usize>();
    }
    (agree, matches)
}

/// How many more correspondences have to agree with where [`place_by_pairs`] puts a view
/// than with any other distance.
pub(super) const MIN_MARGIN: usize = 8;

/// Find the pose of `view` from its pairs with registered views, with the distance from
/// the landmarks it may see.
pub(super) fn place_by_pairs(
    est: &Est,
    view: usize,
    entries: &[(usize, usize)],
    partners: &[Partner],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> Option<Placement> {
    let limits = limits(intrinsics, config);
    let lines =
        (0..partners.len()).flat_map(|own| Line::all(&partners[own]).map(move |line| (own, line)));
    let best = lines
        .filter_map(|(own, line)| {
            let mut found = landmarks_on_line(
                est,
                view,
                &line,
                &around(est, partners[own].view),
                partners[own].furthest,
                config.f_ransac_threshold_px,
                views,
                intrinsics,
            );
            found.extend(entries);
            let sightings = sightings(est, view, &found, views, intrinsics);
            Some((
                place_on_line(partners, own, &line, &sightings, limits)?,
                found,
            ))
        })
        .reduce(|a, b| if b.0.margin > a.0.margin { b } else { a });
    let (
        PairPlacement {
            mut pose, margin, ..
        },
        found,
    ) = best?;
    if margin < MIN_MARGIN {
        return None;
    }
    let mut placed = agreeing(est, view, &pose, &found, views, intrinsics, config);
    let inliers = placed.len();
    let search = LandmarkSearch::new(est, view, &placed, views)?;
    for radius in GUIDED_RADII_PX {
        let found = search.near(&pose, radius, intrinsics);
        let sightings = sightings(est, view, &found, views, intrinsics);
        pose = fit(pose, partners, &sightings, limits);
        placed = agreeing(est, view, &pose, &found, views, intrinsics, config);
    }
    Some(Placement {
        pose,
        inliers,
        placed,
        confidence: 0.0,
    })
}

/// The `(landmark, keypoint)` pairs that agree with `pose` as the pose of `view`.
pub(super) fn agreeing(
    est: &Est,
    view: usize,
    pose: &Pose,
    entries: &[(usize, usize)],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> Vec<(usize, usize)> {
    let agrees = |&(landmark, keypoint): &(usize, usize)| {
        let seen = views[view].keypoints[keypoint].pt();
        project_world(pose, intrinsics, &est.points[landmark])
            .is_some_and(|at| (at - seen).norm() <= config.pnp_ransac_threshold_px)
    };
    entries.iter().copied().filter(agrees).collect()
}

/// Which views share landmarks with `view`.
fn around(est: &Est, view: usize) -> Vec<bool> {
    let mut near = vec![false; est.cam_of_view.len()];
    for observations in &est.point_obs {
        if observations.iter().any(|&(v, _)| v == view) {
            for &(v, _) in observations {
                near[v] = true;
            }
        }
    }
    near
}

/// Landmarks that `view` may see if it lies somewhere on `line`: the best match of each
/// within `limit_px` of where that puts it, no further off than `furthest`. Only those are
/// asked that one of the views `near` sees.
#[expect(clippy::too_many_arguments)]
pub(super) fn landmarks_on_line(
    est: &Est,
    view: usize,
    line: &Line,
    near: &[bool],
    furthest: f32,
    limit_px: f64,
    views: &[View],
    intrinsics: &CameraIntrinsics,
) -> Vec<(usize, usize)> {
    let kind = DescriptorKind::of(&views[view].descriptors).match_type();
    let descriptors = |view: usize| &views[view].descriptors.descriptors;
    let seen: Vec<Vector2<f64>> = views[view]
        .keypoints
        .iter()
        .map(|k| intrinsics.unproject(k.pt(), 1.0).coords.xy())
        .collect();
    let limit = limit_px / (0.5 * (intrinsics.fx + intrinsics.fy));
    let mut best_for: std::collections::BTreeMap<usize, (f32, usize)> =
        std::collections::BTreeMap::new();
    for landmark in 0..est.points.len() {
        let observations = &est.point_obs[landmark];
        if !observations.iter().any(|&(v, _)| near[v]) {
            continue;
        }
        let l = line.image_of(&est.points[landmark]);
        let l = l / l.xy().norm();
        let mut found: Vec<(f32, usize)> = seen
            .iter()
            .enumerate()
            .filter(|(_, x)| (l.x * x.x + l.y * x.y + l.z).abs() <= limit)
            .filter(|&(_, &x)| line.distance_to(&(est.points[landmark], x)).is_some())
            .filter_map(|(keypoint, _)| {
                let query = descriptors(view).get(keypoint)?;
                observations
                    .iter()
                    .filter_map(|&(v, k)| Some(kind.distance(descriptors(v).get(k)?, query)))
                    .min_by(f32::total_cmp)
                    .map(|d| (d, keypoint))
            })
            .collect();
        found.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let Some(&(distance, keypoint)) = found.first() else {
            continue;
        };
        let at = views[view].keypoints[keypoint].pt();
        let next = found[1..]
            .iter()
            .find(|&&(_, k)| (views[view].keypoints[k].pt() - at).norm() > SAME_CORNER_PX);
        if distance > furthest || next.is_some_and(|&(d, _)| distance >= GUIDED_RATIO * d) {
            continue;
        }
        let slot = best_for.entry(keypoint).or_insert((distance, landmark));
        if distance < slot.0 {
            *slot = (distance, landmark);
        }
    }
    best_for.iter().map(|(&k, &(_, l))| (l, k)).collect()
}

/// `(landmark, keypoint)` pairs of `view` as [`place_by_pairs`] takes them.
fn sightings(
    est: &Est,
    view: usize,
    entries: &[(usize, usize)],
    views: &[View],
    intrinsics: &CameraIntrinsics,
) -> Vec<Sighting> {
    entries
        .iter()
        .map(|&(landmark, keypoint)| {
            let seen = views[view].keypoints[keypoint].pt();
            (
                est.points[landmark],
                intrinsics.unproject(seen, 1.0).coords.xy(),
            )
        })
        .collect()
}

/// Share of the inliers of a pose that another one has to explain to stay in question.
const OTHER_MOTION_SHARE: f64 = 0.8;

/// Motions whose rotations differ by less than this, in degrees, are the same one.
const SAME_MOTION_DEG: f64 = 1.5;

/// Poses of `pair.b` other than `pose` that its matches allow nearly as well.
///
/// Where one plane fills much of both images, its homography stems from either of two
/// motions. The points off the plane decide between them, but with a short baseline and
/// some noise the wrong one can win by a few matches. The map can tell them apart.
pub(super) fn other_motions(
    pair: &VerifiedPair,
    pose: &Pose,
    homography: &Matrix3<f64>,
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> Vec<Pose> {
    let limits = limits(intrinsics, config);
    let first = [Partner {
        view: pair.a,
        furthest: 0.0,
        pose: Pose::identity(),
        relative: Vec::new(),
        matches: matched_points(pair, true, views, intrinsics),
    }];
    let agree = |pose: &Pose| agreement(pose, &first, &[], limits).matches as f64;
    let wanted = OTHER_MOTION_SHARE * agree(pose);
    let mut poses = vec![*pose];
    for motion in decompose_homography(homography, intrinsics).unwrap_or_default() {
        if motion.translation.norm() < 1e-9 {
            continue;
        }
        let start = Pose::new(motion.rotation, motion.translation.normalize());
        let mut found = fit(start, &first, &[], limits.times(2.0));
        found = fit(found, &first, &[], limits);
        found.translation.normalize_mut();
        let known = |p: &Pose| p.rotation.angle_to(&found.rotation).to_degrees() < SAME_MOTION_DEG;
        if pose_is_finite(&found) && agree(&found) >= wanted && !poses.iter().any(known) {
            poses.push(found);
        }
    }
    poses.split_off(1)
}

/// The inliers of a pair in normalised coordinates, `(in one view, in the other)`: the
/// one is `b` if `from_b`, else `a`.
fn matched_points(
    pair: &VerifiedPair,
    from_b: bool,
    views: &[View],
    intrinsics: &CameraIntrinsics,
) -> Vec<(Vector2<f64>, Vector2<f64>)> {
    let at = |view: usize, keypoint: usize| {
        let seen = views[view].keypoints[keypoint].pt();
        intrinsics.unproject(seen, 1.0).coords.xy()
    };
    pair.inliers
        .iter()
        .map(|&(a, b)| (at(pair.a, a), at(pair.b, b)))
        .map(|(a, b)| if from_b { (b, a) } else { (a, b) })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::test_scene::Scene;
    use super::*;

    fn place(
        scene: &Scene,
        est: &Est,
        entries: &[(usize, usize)],
        verified: &[VerifiedPair],
    ) -> std::result::Result<Placement, (RegistrationFailure, usize)> {
        let config = MapperConfig::default();
        place_view(est, 3, entries, verified, &scene.views, &scene.k, &config)
    }

    #[test]
    fn a_pair_places_a_view_with_too_few_landmarks_for_pnp() {
        let scene = Scene::new(4);
        let est = scene.map(&[0, 1, 2]);
        let entries: Vec<(usize, usize)> = (0..5).map(|i| (i, i)).collect();
        assert!(place(&scene, &est, &entries, &[]).is_err());
        let placement = place(&scene, &est, &entries, &[scene.pair(2, 3)]).unwrap();
        assert!(scene.distance(&placement.pose, 3) < 1e-3);
    }

    #[test]
    fn a_view_without_a_pair_needs_more_landmarks() {
        let scene = Scene::new(4);
        let est = scene.map(&[0, 1, 2]);
        let place = |n: usize, verified: &[VerifiedPair]| {
            // Only `n` of the landmarks are where a search would find them.
            let mut est = est.clone();
            for point in &mut est.points[n..] {
                point.coords += Vector3::new(9.0, 9.0, 0.0);
            }
            let entries: Vec<(usize, usize)> = (0..n).map(|i| (i, i)).collect();
            place(&scene, &est, &entries, verified)
        };
        assert!(place(20, &[]).is_err());
        assert!(place(20, &[scene.pair(2, 3)]).is_ok());
        assert!(place(60, &[]).is_ok());
    }

    #[test]
    fn a_wrong_pair_places_no_view() {
        let scene = Scene::new(4);
        let est = scene.map(&[0, 1, 2]);
        assert!(place(&scene, &est, &[], &[scene.wrong_pair(2, 3)]).is_err());
    }

    /// Landmarks that were triangulated from wrong matches can agree with each other on
    /// a wrong pose, and outnumber the right ones. The matches with registered views do not
    /// agree with them.
    #[test]
    fn matches_overrule_landmarks_that_agree_on_a_wrong_pose() {
        let scene = Scene::new(4);
        let mut est = scene.map(&[0, 1, 2]);
        let turn = nalgebra::UnitQuaternion::from_euler_angles(0.0, 0.15, 0.0);
        let wrong =
            Pose::from_quat_translation(turn, Vector3::new(0.5, 0.0, 0.0)).compose(&scene.poses[3]);
        let entries: Vec<(usize, usize)> = (0..50).map(|i| (i, i)).collect();
        for observations in &mut est.point_obs[80..] {
            observations.clear();
        }
        retire_landmarks(&mut est);
        for &(landmark, keypoint) in &entries {
            let seen = scene.views[3].keypoints[keypoint].pt();
            let depth = 4.0 + 0.04 * landmark as f64;
            est.points[landmark] = wrong
                .inverse()
                .transform_point(&scene.k.unproject(seen, depth));
        }
        let config = MapperConfig::default();
        let misled =
            place_by_landmarks(&est, 3, &entries, &scene.views, &scene.k, &config).unwrap();
        assert!(scene.distance(&misled.pose, 3) > 0.1);
        let placement = place(&scene, &est, &entries, &[scene.pair(2, 3)]).unwrap();
        assert!(scene.distance(&placement.pose, 3) < 1e-3);
    }

    /// The matrix that takes the image of the plane `normal . x = 1` in view 2 to view 3.
    fn homography(scene: &Scene, normal: Vector3<f64>) -> Matrix3<f64> {
        let motion = scene.poses[3].compose(&scene.poses[2].inverse());
        let h = motion.rotation_matrix() + motion.translation * normal.transpose();
        scene.k.matrix() * h * scene.k.inverse_matrix()
    }

    #[test]
    fn the_map_picks_the_motion_of_a_planar_pair() {
        // All points on a plane in the frame of view 2, and view 3 closer to them.
        let normal = Vector3::new(0.12, 0.08, 0.2);
        let mut plain = Scene::new(4);
        plain.poses[3] = plain.poses[2];
        plain.poses[3].translation += Vector3::new(0.2, 0.1, -0.8);
        let onto_plane = |p: &Point3<f64>| {
            let p = plain.poses[2].transform_point(p);
            plain.poses[2]
                .inverse()
                .transform_point(&(p / normal.dot(&p.coords)))
        };
        let points = plain.points.iter().map(onto_plane).collect();
        let scene = Scene::of(points, plain.poses);
        let h = homography(&scene, normal);
        let config = MapperConfig::default();
        let mut pair = scene.pair(2, 3);
        let right = pair.pose_b.unwrap();
        let others = |pair: &VerifiedPair, pose: &Pose| {
            other_motions(pair, pose, &h, &scene.views, &scene.k, &config)
        };
        let twins = others(&pair, &right);
        assert_eq!(twins.len(), 1);
        // The pair took the wrong one of the two.
        pair.pose_b = Some(twins[0]);
        pair.other_poses_b = others(&pair, &twins[0]);
        assert_eq!(pair.other_poses_b.len(), 1);
        let est = scene.map(&[0, 1, 2]);
        let entries: Vec<(usize, usize)> = (0..5).map(|i| (i, i)).collect();
        let placement = place(&scene, &est, &entries, &[pair]).unwrap();
        assert!(scene.distance(&placement.pose, 3) < 1e-3);
    }

    #[test]
    fn a_pair_with_depth_has_one_motion() {
        let scene = Scene::new(4);
        let pair = scene.pair(2, 3);
        let h = homography(&scene, Vector3::new(0.08, 0.05, 0.2));
        let config = MapperConfig::default();
        let pose = pair.pose_b.unwrap();
        assert!(other_motions(&pair, &pose, &h, &scene.views, &scene.k, &config).is_empty());
    }
}
