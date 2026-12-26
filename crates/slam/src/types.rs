use cv_calib3d::undistort_features;
use cv_core::{
    CameraIntrinsics, Descriptors, Distortion, ExtendedDistortion, FisheyeDistortion, KeyPoints,
    LensModel, TypedPose,
};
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
    /// in a monocular map correct its scale too.
    pub(crate) scale: f64,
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

    /// The part a point belongs to: that of the keyframe it was made in.
    pub(crate) fn part_of_point(&self, point: usize) -> usize {
        let p = self.points[point].read();
        let born = p.unwrap_or_else(|e| e.into_inner()).born_kf as usize;
        self.keyframes.get(born).map_or(0, |_| self.part_of(born))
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

/// The lens of a camera whose images have not been undistorted, see
/// [`Tracker::lens`](crate::tracking::Tracker::lens).
#[derive(Debug, Clone, Copy)]
pub enum Lens {
    /// OpenCV's model with up to 14 coefficients.
    Perspective(ExtendedDistortion),
    /// OpenCV's `fisheye` model.
    Fisheye(FisheyeDistortion),
}

impl Lens {
    /// [`cv_calib3d::undistort_features`] for this lens.
    ///
    /// # Errors
    /// If a focal length is zero.
    pub fn correct(
        &self,
        features: &mut Descriptors,
        k: &CameraIntrinsics,
    ) -> cv_core::Result<Vec<usize>> {
        match self {
            // The model with five coefficients has the faster inverse.
            Self::Perspective(lens) => match lens.as_brown_conrady() {
                Some(lens) => undistort_features(features, k, &lens),
                None => undistort_features(features, k, lens),
            },
            Self::Fisheye(lens) => undistort_features(features, k, lens),
        }
    }
}

impl From<Distortion> for Lens {
    fn from(lens: Distortion) -> Self {
        Self::Perspective(lens.into())
    }
}

impl From<ExtendedDistortion> for Lens {
    fn from(lens: ExtendedDistortion) -> Self {
        Self::Perspective(lens)
    }
}

impl From<FisheyeDistortion> for Lens {
    fn from(lens: FisheyeDistortion) -> Self {
        Self::Fisheye(lens)
    }
}
