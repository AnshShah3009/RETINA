pub use cv_calib3d::Lens;
use crate::inertial::KeyFrameImu;
use cv_core::{Descriptors, KeyPoints, TypedPose};
use nalgebra::Point3;
use rayon::prelude::*;
use std::sync::{Arc, RwLock};

/// A 3D point in the world map.
#[derive(Debug, Clone)]
pub struct MapPoint {
    /// Current index of this point in [`WorldMap::points`].
    ///
    /// Culling compacts the vector and rewrites `id`, and every keyframe slot
    /// that stored the old index. [`created_at`] does not change.
    pub id: u64,
    /// Birth order: how many points had been created when this one was. Not
    /// reused when points are removed, so it still identifies the initial map
    /// after culling has compacted `id`.
    pub created_at: u64,
    /// Keyframe id this point was created in (its newest observation at
    /// birth). Culling measures age from this, not from the oldest
    /// observation: a point triangulated against an early keyframe is new,
    /// and must be given later keyframes in which to be seen again.
    pub born_kf: u64,
    /// Metric depth (camera z, metres) in [`born_kf`] at creation, when the
    /// point was back-projected from a depth image or a stereo pair. `None` for a monocular
    /// point. Local bundle adjustment uses it as a residual so an RGB-D
    /// keyframe cannot slide along its rays.
    pub depth_m: Option<f32>,
    /// Confidence in `depth_m` for the bundle adjustment: 1 for a depth image,
    /// less for a stereo pair whose cameras are close together compared with
    /// the distance to the point.
    pub depth_weight: f32,
    pub world_pos: Point3<f32>,
    pub descriptor: Vec<u8>,
    /// Indices of keyframes observing this point
    pub observations: Vec<(u64, usize)>, // (keyframe_id, keypoint_idx)
}

impl MapPoint {
    pub fn new(id: u64, pos: Point3<f32>, descriptor: Vec<u8>) -> Self {
        Self {
            id,
            created_at: id,
            born_kf: 0,
            depth_m: None,
            depth_weight: 1.0,
            world_pos: pos,
            descriptor,
            observations: Vec::new(),
        }
    }
}

/// Depth measured at a feature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeatureDepth {
    /// Metres along the axis of the camera.
    pub z: f32,
    /// How well `z` is known: 1 if errors along the axis are as long as those
    /// that one pixel makes sideways, less if they are longer.
    pub weight: f32,
}

/// A keyframe in the SLAM system.
///
/// What its image showed never changes, so copies of a keyframe share it.
#[derive(Debug, Clone)]
pub struct KeyFrame {
    pub id: u64,
    /// The part of the map it belongs to, see [`WorldMap`].
    pub part: usize,
    pub pose: TypedPose,
    pub keypoints: Arc<KeyPoints>,
    pub descriptors: Arc<Descriptors>,
    /// Index into [`WorldMap::points`] of the map point at each keypoint, if
    /// any. Rewritten when culling compacts the map.
    pub map_points: Vec<Option<u64>>,
    /// Depth measured at each keypoint, if any. Empty without a depth image or
    /// a second camera.
    pub depths: Arc<Vec<Option<FeatureDepth>>>,
    /// How much longer everything around the keyframe has become since it was made: loops
    /// in a monocular map correct its scale too, and the first depth image its unit.
    pub(crate) scale: f64,
    /// Without an IMU, `None`.
    pub(crate) imu: Option<KeyFrameImu>,
}

impl KeyFrame {
    pub fn new(
        id: u64,
        pose: TypedPose,
        keypoints: impl Into<Arc<KeyPoints>>,
        descriptors: impl Into<Arc<Descriptors>>,
    ) -> Self {
        let (keypoints, descriptors) = (keypoints.into(), descriptors.into());
        let num_kps = keypoints.len();
        Self {
            id,
            part: 0,
            pose,
            keypoints,
            descriptors,
            map_points: vec![None; num_kps],
            depths: Arc::default(),
            scale: 1.0,
            imu: None,
        }
    }
}

/// A shared map containing points and keyframes.
///
/// It is in several parts if tracking was lost and began anew (see
/// [`crate::tracking::Tracker::restart_after`]). How the parts lie to each other,
/// and for a monocular map how their units compare, is not known, so positions can
/// only be compared within one. [`crate::LoopCloser`] joins two parts when it
/// recognises a place of one in the other.
///
/// The unit of length of a part is the metre as soon as one of its frames came with depth
/// (see [`crate::tracking::Tracker::process_frame_with_depth`]), or as an IMU has told how
/// long it is (see [`crate::Slam::set_imu`]). Until then it is the
/// distance between the first two keyframes of the part.
#[derive(Debug, Default)]
pub struct WorldMap {
    pub points: Vec<Arc<RwLock<MapPoint>>>,
    pub keyframes: Vec<Arc<RwLock<KeyFrame>>>,
    /// Flattened descriptors for every map point, in `points` order.
    ///
    /// Cached because the tracker needs a contiguous descriptor tensor on every
    /// frame and it was rebuilding one from the whole map each time - O(total map
    /// points) per frame, with a full `flat_map` clone of every descriptor.
    /// Cleared when a point is added or the map is compacted. An in-place
    /// descriptor edit does not change the length, so the cache is also checked
    /// against the bytes (see `mapping::descriptor_bytes`).
    pub(crate) descriptor_cache: Option<std::sync::Arc<Vec<u8>>>,
    /// Number of points the cache was built from, so a stale cache is detectable
    /// even after a push.
    pub(crate) descriptor_cache_len: usize,
    /// Monotonic birth counter. Not reduced when points are culled.
    pub(crate) next_point_id: u64,
    /// How many times a part was given another unit of length. What was found out about a
    /// copy of the map before that is in the wrong unit.
    pub(crate) unit_changes: u64,
}

impl WorldMap {
    pub fn new() -> Self {
        Self::default()
    }

    /// A map of its own with the same content. The images' features are shared.
    pub(crate) fn copy(&self) -> Self {
        fn copies<T: Clone + Send + Sync>(all: &[Arc<RwLock<T>>]) -> Vec<Arc<RwLock<T>>> {
            all.par_iter()
                .with_min_len(256)
                .map(|x| {
                    let x = x.read().unwrap_or_else(|e| e.into_inner());
                    Arc::new(RwLock::new(x.clone()))
                })
                .collect()
        }
        Self {
            points: copies(&self.points),
            keyframes: copies(&self.keyframes),
            descriptor_cache: None,
            descriptor_cache_len: 0,
            next_point_id: self.next_point_id,
            unit_changes: self.unit_changes,
        }
    }

    /// How many map points have been created, including ones culling has since
    /// removed.
    pub fn points_created(&self) -> u64 {
        self.next_point_id
    }

    /// The part of the map a keyframe belongs to.
    pub(crate) fn part_of(&self, keyframe: usize) -> usize {
        let kf = self.keyframes[keyframe].read();
        kf.unwrap_or_else(|e| e.into_inner()).part
    }

    /// The part the newest keyframe belongs to, 0 without any.
    pub(crate) fn part_of_newest(&self) -> usize {
        let newest = self.keyframes.len().checked_sub(1);
        newest.map_or(0, |i| self.part_of(i))
    }

    /// The part a point belongs to: that of the keyframe it was made in.
    pub(crate) fn part_of_point(&self, point: usize) -> usize {
        let p = self.points[point].read();
        let born = p.unwrap_or_else(|e| e.into_inner()).born_kf as usize;
        self.keyframes.get(born).map_or(0, |_| self.part_of(born))
    }

    /// Whether the unit of length of a part is the metre: some depth in it was measured, or
    /// an IMU told.
    pub(crate) fn is_metric(&self, part: usize) -> bool {
        self.is_inertial(part) || self.has_depth(part)
    }

    /// Whether the IMU has told the scale and the speeds of a part.
    pub(crate) fn is_inertial(&self, part: usize) -> bool {
        self.keyframes.iter().rev().any(|kf| {
            let kf = kf.read().unwrap_or_else(|e| e.into_inner());
            kf.part == part && kf.imu.as_ref().is_some_and(|imu| imu.motion.is_some())
        })
    }

    /// Whether some depth in a part was measured.
    pub(crate) fn has_depth(&self, part: usize) -> bool {
        let by_keyframe = |kf: &Arc<RwLock<KeyFrame>>| {
            let kf = kf.read().unwrap_or_else(|e| e.into_inner());
            kf.part == part && kf.depths.iter().any(Option::is_some)
        };
        let by_point = |i: usize| {
            let p = self.points[i].read().unwrap_or_else(|e| e.into_inner());
            let measured = p.depth_m.is_some();
            drop(p);
            measured && self.part_of_point(i) == part
        };
        self.keyframes.iter().any(by_keyframe) || (0..self.points.len()).any(by_point)
    }

    /// The keyframes of a part, oldest first.
    pub(crate) fn keyframes_of(&self, part: usize) -> Vec<usize> {
        (0..self.keyframes.len())
            .filter(|&i| self.part_of(i) == part)
            .collect()
    }

    /// The points of a part, or `None` if there is only one part.
    pub(crate) fn points_of(&self, part: usize) -> Option<Vec<usize>> {
        let parts: Vec<usize> = (0..self.keyframes.len()).map(|i| self.part_of(i)).collect();
        if parts.iter().all(|p| *p == part) {
            return None;
        }
        let born_in = |i: &usize| {
            let p = self.points[*i].read().unwrap_or_else(|e| e.into_inner());
            parts.get(p.born_kf as usize) == Some(&part)
        };
        Some((0..self.points.len()).filter(born_in).collect())
    }
}
