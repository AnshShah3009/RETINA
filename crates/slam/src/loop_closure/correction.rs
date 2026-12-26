//! The outcome of closing a loop in a copy of the map, and how the map itself takes it
//! over after it has grown.

use super::{
    Links, LoopClosure, MIN_MATCHES, Verified, find_near, link, moved, read, to_node,
    world_to_camera, write,
};
use crate::local_map;
use crate::types::WorldMap;
use cv_core::CameraIntrinsics;
use nalgebra::{Point3, Similarity3};
use rayon::prelude::*;
use std::collections::HashMap;

/// The copy as it was.
pub(super) struct Before {
    pub nodes: Vec<Similarity3<f64>>,
    parts: Vec<usize>,
    /// Birth and place of every point.
    points: Vec<(u64, Point3<f32>)>,
}

impl Before {
    pub fn new(map: &WorldMap) -> Self {
        let keyframes = 0..map.keyframes.len();
        Self {
            nodes: keyframes
                .clone()
                .map(|i| to_node(&world_to_camera(map, i)))
                .collect(),
            parts: keyframes.map(|i| map.part_of(i)).collect(),
            points: map.points.iter().map(|p| born_at(&read(p))).collect(),
        }
    }

    /// Bring `motions` up to date after the keyframes of `map` have been adjusted, and its
    /// scale by `unit` on top.
    pub fn refined(&self, map: &WorldMap, motions: &mut [Similarity3<f64>], unit: &[f64]) {
        for (i, (motion, before)) in motions.iter_mut().zip(&self.nodes).enumerate() {
            let refined = to_node(&world_to_camera(map, i)).isometry;
            let scale = motion.scaling() * unit[i];
            *motion = Similarity3::from_isometry(refined, scale) * before.inverse();
        }
    }
}

fn born_at(p: &crate::types::MapPoint) -> (u64, Point3<f32>) {
    (p.created_at, p.world_pos)
}

/// A loop, for a map in which the points may have other numbers: they are named by their
/// birth ([`crate::MapPoint::created_at`]).
pub(super) struct Closed {
    links: Links<u64>,
    /// The points around the keyframe that was recognised.
    place: Vec<u64>,
    keyframe: usize,
    matched: usize,
    inliers: usize,
    joined: bool,
}

impl Closed {
    pub fn new(
        before: &Before,
        links: Links<usize>,
        place: Vec<usize>,
        found: &Verified,
        joined: bool,
    ) -> Self {
        let name = |point: usize| before.points[point].0;
        Self {
            links: links
                .into_iter()
                .map(|(kf, pairs)| (kf, pairs.into_iter().map(|(p, f)| (name(p), f)).collect()))
                .collect(),
            place: place.into_iter().map(name).collect(),
            keyframe: found.query,
            matched: found.matched,
            inliers: found.found.pairs.len(),
            joined,
        }
    }
}

/// What has changed in a copy of the map.
pub(super) struct Correction {
    /// Of each keyframe of the copy: its part before and after, and its motion from old
    /// world coordinates to new ones.
    keyframes: Vec<(usize, usize, Similarity3<f64>)>,
    /// Where each point was and went, by its birth, unless it was merged into another.
    points: HashMap<u64, (Point3<f32>, Point3<f32>)>,
    /// The loop, if that is what has changed it.
    closed: Option<Closed>,
}

impl Correction {
    pub fn new(
        before: Before,
        after: &WorldMap,
        motions: Vec<Similarity3<f64>>,
        closed: Option<Closed>,
    ) -> Self {
        let went: HashMap<u64, Point3<f32>> =
            after.points.iter().map(|p| born_at(&read(p))).collect();
        Self {
            points: before
                .points
                .iter()
                .filter_map(|&(born, was)| Some((born, (was, *went.get(&born)?))))
                .collect(),
            keyframes: motions
                .into_iter()
                .enumerate()
                .map(|(i, motion)| (before.parts[i], after.part_of(i), motion))
                .collect(),
            closed,
        }
    }

    /// How many keyframes the copy had.
    pub fn known_keyframes(&self) -> usize {
        self.keyframes.len()
    }

    /// Correct `map`, from which the copy was made. Returns the motion of the keyframe
    /// `current`, and the loop.
    ///
    /// What has been adjusted since keeps that on top of the correction. A keyframe that
    /// has been added follows the last one of its part that the copy had, and a new point
    /// the keyframe it was created in.
    pub fn apply(
        self,
        k: &CameraIntrinsics,
        map: &mut WorldMap,
        current: usize,
    ) -> (Similarity3<f64>, Option<LoopClosure>) {
        let known = self.keyframes.len();
        let mut motions = Vec::with_capacity(map.keyframes.len());
        for i in 0..map.keyframes.len() {
            let part = map.part_of(i);
            let leader = if i < known {
                Some(&self.keyframes[i])
            } else {
                self.keyframes.iter().rfind(|(was, ..)| *was == part)
            };
            let (part, motion) = match leader {
                Some(&(_, part, motion)) => (part, motion),
                None => (part, Similarity3::identity()),
            };
            let pose = moved(&world_to_camera(map, i), &motion);
            let mut kf = write(&map.keyframes[i]);
            kf.pose = crate::tracking::keyframe_pose(&pose);
            kf.part = part;
            kf.scale *= motion.scaling();
            motions.push(motion);
        }

        let mut now_at = HashMap::with_capacity(map.points.len());
        for (i, p) in map.points.iter().enumerate() {
            let mut p = write(p);
            now_at.insert(p.created_at, i);
            let Some(motion) = motions.get(p.born_kf as usize) else {
                continue;
            };
            p.world_pos = match self.points.get(&p.created_at) {
                Some((was, went)) => {
                    let since = (p.world_pos - was).cast::<f64>();
                    went + (motion * since).cast::<f32>()
                }
                None => (motion * p.world_pos.cast::<f64>()).cast(),
            };
        }

        let of = |motion: Option<&Similarity3<f64>>| motion.copied().unwrap_or_default();
        let newest = of(motions.last());
        let closure = self
            .closed
            .map(|closed| closed.link_in(k, map, &now_at, known, newest));
        (of(motions.get(current)), closure)
    }
}

impl Closed {
    /// Make the points that both sides of the loop see one, also for the keyframes that
    /// were added since. `now_at` has the numbers of the points in `map`, and `known`
    /// is the number of keyframes the copy had.
    fn link_in(
        self,
        k: &CameraIntrinsics,
        map: &mut WorldMap,
        now_at: &HashMap<u64, usize>,
        known: usize,
        motion: Similarity3<f64>,
    ) -> LoopClosure {
        let points = map.points.len();
        for (keyframe, pairs) in &self.links {
            let alive = |&(born, feature): &(u64, usize)| Some((*now_at.get(&born)?, feature));
            let pairs: Vec<(usize, usize)> = pairs.iter().filter_map(alive).collect();
            link(map, *keyframe, &pairs);
        }
        // Without this the camera goes on along the points it made while the loop was
        // being closed, and the next keyframe finds the same loop again.
        let place: Vec<usize> = self
            .place
            .iter()
            .filter_map(|born| now_at.get(born).copied())
            .filter(|&p| !read(&map.points[p]).observations.is_empty())
            .collect();
        let part = map.part_of(self.keyframe);
        let seen: Vec<(usize, Vec<(usize, usize)>)> = (known..map.keyframes.len())
            .into_par_iter()
            .filter(|&i| map.part_of(i) == part)
            .map(|i| {
                let pose = world_to_camera(map, i);
                (
                    i,
                    find_near(k, map, &read(&map.keyframes[i]), &place, &pose).1,
                )
            })
            .filter(|(_, pairs)| pairs.len() >= MIN_MATCHES)
            .collect();
        for (keyframe, pairs) in seen {
            link(map, keyframe, &pairs);
        }
        // Zero: only the points that have been merged into another.
        local_map::cull_under_observed(map, 0);
        LoopClosure {
            keyframe: self.keyframe as u64,
            matched: self.matched as u64,
            inliers: self.inliers,
            correction: motion,
            merged_points: points - map.points.len(),
            joined: self.joined,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracking::keyframe_pose;
    use crate::{FramePlace, KeyFrame};
    use cv_core::{Descriptors, KeyPoints, Pose};
    use nalgebra::{UnitQuaternion, Vector3};
    use std::sync::{Arc, RwLock};

    fn pose(turn: [f64; 3], translation: [f64; 3]) -> Pose {
        Pose::from_quat_translation(
            UnitQuaternion::from_scaled_axis(Vector3::from(turn)),
            Vector3::from(translation),
        )
    }

    /// Move all of `map`, which has one keyframe.
    fn correct(map: &mut WorldMap, motion: Similarity3<f64>) {
        let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let before = Before::new(map);
        Correction::new(before, map, vec![motion], None).apply(&k, map, 0);
    }

    /// A frame next to a keyframe goes where the similarity takes it, to the last digits
    /// that a keyframe has, whether it was tracked before an earlier loop or after it.
    #[test]
    fn a_frame_between_keyframes_gets_the_change_of_scale() {
        let mut map = WorldMap::new();
        let origin = keyframe_pose(&pose([0.2, -0.1, 0.4], [1.0, -2.0, 0.5]));
        let kf = KeyFrame::new(0, origin, KeyPoints::default(), Descriptors::new());
        map.keyframes.push(Arc::new(RwLock::new(kf)));

        let mut truth = pose([0.3, -0.15, 0.35], [0.4, -1.5, 0.9]);
        let mut frames = Vec::new();
        for scale in [2.5, 0.8] {
            frames.push(FramePlace::new(&map.keyframes[0], &truth));
            let turned = UnitQuaternion::from_scaled_axis(Vector3::new(0.0, 0.5, 0.1));
            let motion =
                Similarity3::from_parts(Vector3::new(3.0, 1.0, -2.0).into(), turned, scale);
            truth = moved(&truth, &motion);
            correct(&mut map, motion);
            for frame in &frames {
                let now = frame.now().expect("the keyframe is there").world_to_camera;
                let off = (now.matrix() - truth.matrix()).abs().max();
                assert!(off < 1e-5, "{off} off after a change of scale by {scale}");
            }
        }
    }

    /// The camera may be at an old keyframe, and goes where that one goes.
    #[test]
    fn the_camera_follows_the_keyframe_it_is_at() {
        let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let mut map = WorldMap::new();
        for id in 0..2 {
            let at = keyframe_pose(&pose([0.0; 3], [id as f64, 0.0, 0.0]));
            let kf = KeyFrame::new(id, at, KeyPoints::default(), Descriptors::new());
            map.keyframes.push(Arc::new(RwLock::new(kf)));
        }
        let motions: Vec<_> = [2.0, 3.0]
            .map(|x| Similarity3::from_parts(Vector3::x().scale(x).into(), Default::default(), x))
            .into();
        for (current, motion) in motions.iter().enumerate() {
            let correction = Correction::new(Before::new(&map), &map, motions.clone(), None);
            assert_eq!(correction.apply(&k, &mut map, current).0, *motion);
        }
    }
}
