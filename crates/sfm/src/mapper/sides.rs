//! Maps with two sides that contradict each other.
//!
//! Where the camera turns fast, neighbouring images have little in common, and the first
//! view behind the turn can be placed wrongly. All that is built on it is then right in
//! itself, but lies wrongly to the rest of the map. There are so few matches over the turn
//! that they hardly count among all matches of the map. That none of them agrees shows
//! what has happened.

use super::partners::explained;
use super::*;

/// Share of the matches of a pair that agree with the map if its views lie rightly to
/// each other. On TUM fr1/room it is more than 0.6 for the best pair over a turn, and less
/// than 0.3 for all of them if the map is wrong there.
const HOLDS: f64 = 1.0 / 3.0;

/// Views that make a side. One or two may only have been taken in a fast turn.
const MIN_SIDE: usize = 3;

/// Pairs that have to contradict a map that was joined from two before the join is taken
/// back. It rests on the matches between many views, and one wrong pair does not refute it.
const MIN_AGAINST_JOIN: usize = 3;

/// Landmarks seen from both sides without which a single pair does refute a join.
const MIN_COMMON: usize = 8;

/// The sides of a map, each held together by pairs that agree with the map, and the number
/// of pairs between them. None of these agrees, or the two sides would be one.
fn sides(
    est: &Est,
    verified: &[VerifiedPair],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> (Vec<Vec<usize>>, usize) {
    let mut held = UnionFind::new(views.len());
    let mut against = Vec::new();
    for pair in verified {
        let one = std::slice::from_ref(pair);
        let (agree, matches) = explained(est, one, views, intrinsics, config);
        // One of the views may not be in the map.
        if matches == 0 {
            continue;
        }
        if agree as f64 >= HOLDS * matches as f64 {
            held.union(pair.a, pair.b);
        } else {
            against.push((pair.a, pair.b));
        }
    }
    let mut side_of = std::collections::BTreeMap::<usize, Vec<usize>>::new();
    for view in (0..views.len()).filter(|&view| est.cam_of_view[view].is_some()) {
        side_of.entry(held.find(view)).or_default().push(view);
    }
    side_of.retain(|_, side| side.len() >= MIN_SIDE);
    against.retain(|&(a, b)| {
        let (a, b) = (held.find(a), held.find(b));
        a != b && side_of.contains_key(&a) && side_of.contains_key(&b)
    });
    (side_of.into_values().collect(), against.len())
}

impl Est {
    /// Forget all views but those in `kept`, with what only they show.
    fn keep_views(&mut self, kept: &[usize]) {
        let stay = |view: usize| kept.contains(&view);
        let cameras: Vec<(usize, Pose)> = self
            .views_of_cam
            .iter()
            .copied()
            .zip(self.poses.iter().copied())
            .collect();
        self.poses.clear();
        self.views_of_cam.clear();
        self.cam_of_view.fill(None);
        for (view, pose) in cameras.into_iter().filter(|&(view, _)| stay(view)) {
            self.add_camera(view, pose);
        }
        for observations in &mut self.point_obs {
            observations.retain(|&(view, _)| stay(view));
        }
        retire_landmarks(self);
    }
}

impl Hypothesis {
    /// Keep the larger side of a map whose sides contradict each other. Another seed finds
    /// the other side, and all matches between two finished maps together say more about
    /// how they lie than those of a single view did. Returns the other sides as they were,
    /// for [`add_unreached`].
    pub(super) fn keep_one_side(
        &mut self,
        verified: &[VerifiedPair],
        views: &[View],
        intrinsics: &CameraIntrinsics,
        config: &MapperConfig,
    ) -> Vec<Self> {
        let (mut sides, against) = sides(&self.est, verified, views, intrinsics, config);
        if against == 0 {
            return Vec::new();
        }
        // The first of equals stays the first.
        sides.sort_by_key(|side| std::cmp::Reverse(side.len()));
        let others = sides.split_off(1);
        let others = others.iter().map(|side| self.only(side)).collect();
        *self = self.only(&sides[0]);
        if refine(&mut self.est, views, intrinsics, config) {
            self.ba_runs += 1;
        }
        others
    }

    /// The part of the map that the views in `kept` show.
    fn only(&self, kept: &[usize]) -> Self {
        let mut part = self.clone();
        part.est.keep_views(kept);
        for (view, outcome) in part.outcomes.iter_mut().enumerate() {
            if !kept.contains(&view) {
                *outcome = None;
            }
        }
        part
    }
}

/// Add those of the sides that were `cut_off` whose views no other seed has reached.
pub(super) fn add_unreached(
    parts: &mut Vec<Hypothesis>,
    cut_off: Vec<Hypothesis>,
    verified: &[VerifiedPair],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) {
    for mut side in cut_off {
        let reached = |view: usize| parts.iter().any(|p| p.est.cam_of_view[view].is_some());
        let new = side.est.views_of_cam.iter().filter(|&&view| !reached(view));
        if new.count() < MIN_SEPARATE_VIEWS {
            continue;
        }
        if refine(&mut side.est, views, intrinsics, config) {
            side.ba_runs += 1;
        }
        side.judge(verified, views, intrinsics, config);
        parts.push(side);
    }
}

/// Whether the matches refute a map that was joined from two.
pub(super) fn is_refuted(
    est: &Est,
    verified: &[VerifiedPair],
    views: &[View],
    intrinsics: &CameraIntrinsics,
    config: &MapperConfig,
) -> bool {
    let (sides, against) = sides(est, verified, views, intrinsics, config);
    let sees = |side: &&Vec<usize>, landmark: &[(usize, usize)]| {
        landmark.iter().any(|(view, _)| side.contains(view))
    };
    let common = est
        .point_obs
        .iter()
        .filter(|landmark| sides.iter().filter(|side| sees(side, landmark)).count() > 1);
    against >= MIN_AGAINST_JOIN || (against > 0 && common.count() < MIN_COMMON)
}

#[cfg(test)]
mod tests {
    use super::super::test_scene::{Scene, hypothesis};
    use super::*;

    const VIEWS: usize = 9;

    /// Pairs of each view with the next two.
    fn pairs(scene: &Scene) -> Vec<VerifiedPair> {
        (0..VIEWS)
            .flat_map(|a| [(a, a + 1), (a, a + 2)])
            .filter(|&(_, b)| b < VIEWS)
            .map(|(a, b)| scene.pair(a, b))
            .collect()
    }

    /// The true map, in which the views from `first` on were turned and shifted together.
    fn folded(scene: &Scene, first: usize) -> Est {
        let mut est = scene.map(&(0..VIEWS).collect::<Vec<_>>());
        let turn = nalgebra::UnitQuaternion::from_euler_angles(0.3, -0.5, 0.2);
        let fold = Pose::from_quat_translation(turn, Vector3::new(0.4, 0.3, -0.2));
        for pose in &mut est.poses[first..] {
            *pose = pose.compose(&fold);
        }
        est
    }

    /// The first and the last view of each side, and the pairs between them.
    fn found(scene: &Scene, est: &Est, verified: &[VerifiedPair]) -> (Vec<(usize, usize)>, usize) {
        let config = MapperConfig::default();
        let (sides, against) = sides(est, verified, &scene.views, &scene.k, &config);
        let ends = |side: &Vec<usize>| (side[0], side[side.len() - 1]);
        (sides.iter().map(ends).collect(), against)
    }

    #[test]
    fn a_wrong_turn_makes_two_sides() {
        let scene = Scene::new(VIEWS);
        let verified = pairs(&scene);
        let found = |first| found(&scene, &folded(&scene, first), &verified);
        assert_eq!(found(VIEWS), (vec![(0, 8)], 0));
        assert_eq!(found(3), (vec![(0, 2), (3, 8)], 3));
        // The last two views are no side of their own.
        assert_eq!(found(7), (vec![(0, 6)], 0));
    }

    #[test]
    fn a_view_that_is_not_in_the_map_holds_no_sides_together() {
        let scene = Scene::new(VIEWS);
        let mut est = folded(&scene, 5);
        est.keep_views(&[0, 1, 2, 3, 5, 6, 7, 8]);
        let expected = (vec![(0, 3), (5, 8)], 1);
        assert_eq!(found(&scene, &est, &pairs(&scene)), expected);
    }

    #[test]
    fn sides_without_a_pair_between_them_do_not_contradict_each_other() {
        let scene = Scene::new(VIEWS);
        let mut verified = pairs(&scene);
        verified.retain(|pair| (pair.a < 4) == (pair.b < 4));
        let folded = folded(&scene, 4);
        assert_eq!(found(&scene, &folded, &verified), (vec![(0, 3), (4, 8)], 0));
    }

    #[test]
    fn one_wrong_pair_does_not_refute_a_join_with_common_landmarks() {
        let scene = Scene::new(VIEWS);
        let mut verified = pairs(&scene);
        let mut est = folded(&scene, 4);
        let refuted = |est: &Est, verified: &[VerifiedPair]| {
            let config = MapperConfig::default();
            is_refuted(est, verified, &scene.views, &scene.k, &config)
        };
        assert!(refuted(&est, &verified));
        verified.retain(|pair| (pair.a < 4) == (pair.b < 4) || (pair.a, pair.b) == (3, 4));
        assert!(!refuted(&est, &verified));
        for (i, landmark) in est.point_obs.iter_mut().enumerate().skip(MIN_COMMON - 1) {
            landmark.retain(|&(view, _)| (view < 4) == (i % 2 == 0));
        }
        assert!(refuted(&est, &verified));
        verified.retain(|pair| (pair.a, pair.b) != (3, 4));
        assert!(!refuted(&est, &verified));
    }

    /// Among all matches of a map, the few over a turn do not count.
    #[test]
    fn a_folded_map_is_not_settled_though_most_matches_agree() {
        let scene = Scene::new(VIEWS);
        let mut verified = pairs(&scene);
        for pair in verified.iter_mut().filter(|p| (p.a < 4) != (p.b < 4)) {
            pair.inliers.truncate(20);
        }
        let config = MapperConfig::default();
        for (first, settled) in [(VIEWS, true), (4, false)] {
            let est = folded(&scene, first);
            let (agree, matches) = explained(&est, &verified, &scene.views, &scene.k, &config);
            assert!(
                agree as f64 >= SETTLED * matches as f64,
                "{agree} of {matches}"
            );
            let mut map = hypothesis(est, false);
            map.judge(&verified, &scene.views, &scene.k, &config);
            assert_eq!(map.settled, settled);
        }
    }

    #[test]
    fn the_larger_side_is_left_as_a_map() {
        let scene = Scene::new(VIEWS);
        let verified = pairs(&scene);
        let registered = |view| {
            Some(ViewOutcome {
                view,
                registered: true,
                correspondences: 0,
                inliers: 0,
                failure: None,
            })
        };
        let mut map = Hypothesis {
            outcomes: (0..VIEWS).map(registered).collect(),
            ..hypothesis(folded(&scene, 4), false)
        };
        let config = MapperConfig::default();
        map.judge(&verified, &scene.views, &scene.k, &config);
        assert!(!map.settled);

        // The landmarks are those of the larger side, as they are when it was built.
        let fold = scene.poses[8].inverse().compose(&map.est.poses[8]);
        for point in &mut map.est.points {
            *point = fold.inverse().transform_point(point);
        }
        let cut_off = map.keep_one_side(&verified, &scene.views, &scene.k, &config);
        assert_eq!(map.est.views_of_cam, [4, 5, 6, 7, 8]);
        for (cam, &view) in map.est.views_of_cam.iter().enumerate() {
            assert_eq!(map.est.cam_of_view[view], Some(cam));
            let undone = map.est.poses[cam].compose(&fold.inverse());
            assert!(scene.distance(&undone, view) < 1e-3);
        }
        assert!(
            map.est
                .point_obs
                .iter()
                .flatten()
                .all(|&(view, _)| view >= 4)
        );
        assert_eq!(map.est.points.len(), scene.points.len());
        let known: Vec<bool> = map.outcomes.iter().map(Option::is_some).collect();
        assert_eq!(known, (0..VIEWS).map(|view| view >= 4).collect::<Vec<_>>());
        map.judge(&verified, &scene.views, &scene.k, &config);
        assert!(map.settled);

        // The other side is not lost if no seed leads to it, and not there twice.
        assert_eq!(cut_off.len(), 1);
        assert_eq!(cut_off[0].est.views_of_cam, [0, 1, 2, 3]);
        let mut parts = vec![map];
        for _ in 0..2 {
            add_unreached(
                &mut parts,
                cut_off.clone(),
                &verified,
                &scene.views,
                &scene.k,
                &config,
            );
            assert_eq!(parts.len(), 2);
        }
        let known: Vec<bool> = parts[1].outcomes.iter().map(Option::is_some).collect();
        assert_eq!(known, (0..VIEWS).map(|view| view < 4).collect::<Vec<_>>());
    }
}
