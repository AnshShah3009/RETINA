//! Placing registered views again.
//!
//! A view is registered with what the map holds at that time, which at the edge of the
//! map is little: often one neighbour and a few landmarks. Later there are views on its
//! other side as well. An adjustment cannot use them if the pose is far off, because it
//! drops what does not agree with it. So the view is taken out of the finished map and
//! placed anew, and the better of the two poses is kept.

use super::*;

/// How much more confidence the new pose needs than the old one.
const GAIN: f64 = 1.2;

impl Est {
    /// The map without what `view` contributed to it.
    fn without(&self, view: usize) -> Self {
        let mut est = self.clone();
        est.cam_of_view[view] = None;
        for observations in &mut est.point_obs {
            observations.retain(|&(v, _)| v != view);
        }
        retire_landmarks(&mut est);
        est
    }
}

/// A better pose for a registered view, with the map that it was found in.
struct Revision {
    view: usize,
    rest: Est,
    placement: Placement,
    gain: f64,
}

/// Place `view` again and compare with the pose it has.
fn revise(
    est: &Est,
    view: usize,
    verified: &[VerifiedPair],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> Option<Revision> {
    let pose = est.pose_of(view)?;
    let rest = est.without(view);
    let entries = track_correspondences(&rest).swap_remove(view);
    let placement = place_view(&rest, view, &entries, verified, views, intrinsics, config).ok()?;

    // The old pose with all that it explains, found in the same way.
    let partners = partners_of(&rest, view, verified, views, intrinsics);
    let agrees = agreeing(&rest, view, &pose, &entries, views, intrinsics, config);
    let found = match LandmarkSearch::new(&rest, view, &agrees, views) {
        Some(search) => search.near(&pose, GUIDED_RADII_PX[1], intrinsics),
        None => agrees,
    };
    let found = agreeing(&rest, view, &pose, &found, views, intrinsics, config);
    let old = confidence(&rest, &pose, &found, &partners, limits(intrinsics, config));
    (placement.confidence > GAIN * old).then_some(Revision {
        view,
        gain: placement.confidence - old,
        rest,
        placement,
    })
}

/// Give the views a better pose where the map knows one, the clearest first. Every view
/// has one turn. Returns how many got one.
pub(super) fn revise_views(
    est: &mut Est,
    verified: &[VerifiedPair],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> usize {
    let mut open = est.views_of_cam.clone();
    let mut revised = 0;
    while est.poses.len() > 2 {
        let found: Vec<Revision> = open
            .par_iter()
            .filter_map(|&view| revise(est, view, verified, views, intrinsics, config))
            .collect();
        let best = found
            .into_iter()
            .reduce(|a, b| if b.gain > a.gain { b } else { a });
        let Some(Revision {
            view,
            rest,
            placement,
            ..
        }) = best
        else {
            break;
        };
        open.retain(|&v| v != view);
        let camera = est.cam_of_view[view];
        *est = rest;
        est.cam_of_view[view] = camera;
        if let Some(camera) = camera {
            est.poses[camera] = placement.pose;
        }
        attach_matches(est, view, &placement.placed);
        triangulate_new_tracks(est, views, intrinsics, config);
        add_sightings(est, views, intrinsics, config);
        refine_local(est, view, views, intrinsics, config);
        revised += 1;
    }
    revised
}

#[cfg(test)]
mod tests {
    use super::super::test_scene::{Scene, matrices};
    use super::*;

    fn revise_all(scene: &Scene, est: &mut Est) -> usize {
        let verified: Vec<VerifiedPair> = (0..5).map(|a| scene.pair(a, a + 1)).collect();
        revise_views(
            est,
            &verified,
            &scene.views,
            &scene.k,
            &MapperConfig::default(),
        )
    }

    #[test]
    fn a_view_in_a_wrong_place_is_placed_again() {
        let scene = Scene::new(6);
        let mut est = scene.map(&[0, 1, 2, 3, 4, 5]);
        let turn = nalgebra::UnitQuaternion::from_euler_angles(0.0, 0.06, 0.03);
        est.poses[3] =
            Pose::from_quat_translation(turn, Vector3::new(0.1, 0.1, 0.0)).compose(&est.poses[3]);
        // An adjustment has dropped what did not agree with it.
        for observations in &mut est.point_obs {
            observations.retain(|&(view, _)| view != 3);
        }
        assert_eq!(revise_all(&scene, &mut est), 1);
        for view in 0..6 {
            assert!(scene.error(&est, view) < 1e-3, "view {view}");
        }
        assert!(est.point_obs[0].iter().any(|&(view, _)| view == 3));
    }

    #[test]
    fn views_in_the_right_place_stay_there() {
        let scene = Scene::new(6);
        let mut est = scene.map(&[0, 1, 2, 3, 4, 5]);
        let before = matrices(&est.poses);
        assert_eq!(revise_all(&scene, &mut est), 0);
        assert_eq!(matrices(&est.poses), before);
    }
}
