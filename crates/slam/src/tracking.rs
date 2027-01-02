use crate::inertial::Inertial;
use crate::local_map::{Expected, Refined};
use crate::loop_closure;
use crate::mapping::MapExt;
use crate::stereo::{self, StereoRig};
use crate::types::{FeatureDepth, KeyFrame, Lens, MapPoint, WorldMap};
use crate::{depth_refine, local_ba, local_map};
use cv_calib3d::two_view::{TwoViewConfig, TwoViewModel, estimate_two_view_geometry};
use cv_calib3d::{solve_pnp_ransac, triangulate_points};
use cv_core::storage::CpuStorage;
use cv_core::{CameraIntrinsics, KeyPoints, Pose, Tensor, storage::Storage};
use cv_features::{Descriptors, Orb, detect_and_compute_ctx};
use cv_hal::compute::ComputeDevice;
use cv_hal::cpu::CpuBackend;
use cv_runtime::orchestrator::ResourceGroup;
use nalgebra::{Matrix3x4, Matrix6, Point2, Point3, Similarity3, Vector3};
use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

pub struct TrackingFrame<S: Storage<u8> + 'static> {
    pub image: Tensor<u8, S>,
    pub keypoints: KeyPoints,
    pub descriptors: Descriptors,
    /// Depth measured at each descriptor's keypoint; empty without any.
    pub depths: Vec<Option<FeatureDepth>>,
    pub pose: Pose,
}

/// Where the tracker is in its life cycle.
///
/// `process_frame` / `process_frame_with_depth` return `Err` for every frame
/// that does not yield a measured pose; this tells the caller *why* without
/// parsing the message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackingState {
    /// No map and no initialisation reference yet.
    NotInitialized,
    /// Monocular only: a reference frame is held, waiting for a frame with
    /// enough parallax to triangulate the initial map.
    Initializing,
    /// The last frame was tracked against the map.
    Tracking,
    /// The last frame could not be tracked against a non-empty map. The map is
    /// kept, and every following frame is matched against all of it again, so
    /// returning to a mapped view relocalises.
    Lost,
}

/// What the dense refinement of the last frame did; see
/// [`Tracker::process_frame_with_depth`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DepthRefinement {
    /// There was nothing to do: the resource group is not on a GPU, this frame or
    /// the one before it came without a depth image, or the images show the
    /// distortion of a lens ([`Tracker::lens`]).
    NotRun,
    /// The returned pose is the refined one.
    Applied {
        /// Pixels whose depths were aligned.
        pairs: usize,
        /// Directions of motion, out of six, that they determine. In the others
        /// the pose is that of the feature tracking; a single plane leaves three.
        directions: usize,
    },
    /// The returned pose is that of the feature tracking, for this reason.
    Failed(String),
}

/// Minimum PnP inliers for a frame to count as tracked.
const MIN_TRACKED_INLIERS: usize = 15;
/// Minimum keypoints with valid depth to bootstrap an RGB-D map.
const MIN_BOOTSTRAP_POINTS: usize = 30;
/// Minimum descriptor matches against the monocular reference frame. Fewer
/// means the reference no longer views the same scene, so it is replaced.
const MIN_INIT_MATCHES: usize = 50;
/// Minimum triangulated points for a monocular initialisation.
const MIN_INIT_POINTS: usize = 40;
/// Minimum median triangulation angle for a monocular initialisation.
const MIN_INIT_PARALLAX_DEG: f64 = 1.0;
/// An RGB-D keyframe is inserted when a tracked frame keeps fewer than this
/// fraction of the last keyframe's established map points (see
/// `KeyframeDistance::reference`)...
const KEYFRAME_TRACKED_RATIO: f64 = 0.6;
/// ...or has moved more than this fraction of the last keyframe's median scene
/// depth from it...
const KEYFRAME_BASELINE_RATIO: f64 = 0.1;
/// ...or has turned more than this many degrees away from it.
const KEYFRAME_ROTATION_DEG: f64 = 10.0;
/// So many of the keyframes that share the most points with a frame are asked, besides the
/// last one, whether they show the same already.
const KEYFRAMES_ASKED: usize = 5;
/// A monocular keyframe is inserted when the camera has moved more than this
/// fraction of the median depth...
const MONO_KEYFRAME_BASELINE_RATIO: f64 = 0.08;
/// ...or when the tracked set falls below this fraction of the last keyframe's map
/// points. That needs parallax to triangulate from, and so this baseline at least...
const MONO_KEYFRAME_TRACKED_RATIO: f64 = 0.8;
const MONO_KEYFRAME_MIN_BASELINE_RATIO: f64 = 0.02;
/// ...unless it falls below this one. In a fast turn the old points leave the view
/// before there is any parallax to the last keyframe, but there may be to an older
/// one, and the next keyframe can use the corners of this one.
const MONO_KEYFRAME_FEW_TRACKED_RATIO: f64 = 0.6;
/// Keyframes before the newest one that a monocular keyframe is triangulated
/// against. In a fast turn there is one every other frame, and only the older ones
/// are far enough away to tell the depth of anything.
const MONO_TRIANGULATION_NEIGHBOURS: usize = 20;
/// Search radius (pixels) around a map point projected with the
/// constant-velocity prediction.
const PREDICTED_SEARCH_RADIUS: f64 = 20.0;
/// The same when that finds too little: the camera has changed its motion, or
/// a frame is missing.
const WIDE_SEARCH_RADIUS: f64 = 60.0;
/// A coarse pose is taken without looking further if this fraction of its matches
/// agree with it. On TUM fr1/desk a wider search then found over 10 % more points in one
/// of 789 frames, and below it in 56 of 419.
const SURE_AGREEMENT: f64 = 0.4;
/// A camera with an IMU has moved if it is this part of the depth of the scene, or this many
/// degrees, from the last keyframe.
const MIN_MOVED_RATIO: f64 = 0.005;
const MIN_MOVED_DEG: f64 = 1.0;
/// A pose that an IMU predicted is taken as the coarse one if so many points agree with the
/// pose refined from it, as a part of those that the last frame saw.
const SURE_PREDICTION: f64 = 0.7;
/// RANSAC samples for a coarse pose, and for a second attempt if that is not sure. When
/// one match in ten is right, one sample in 1000 has three right ones.
const COARSE_SAMPLES: usize = 100;
const UNSURE_SAMPLES: usize = 1000;
/// How far a camera is from where it would be at a constant speed, as standard deviations
/// about and along each axis: this many radians and this part of the depth of the scene...
const SURPRISING_TURN: f64 = 0.006;
const SURPRISING_WAY: f64 = 0.0025;
/// ...and this part of its last step. For TUM fr1/room, a hand-held camera about 2 m from most
/// things, the ground truth gives 0.5 degrees and 1.6 mm for the three axes together (root
/// mean square). The way has more room than that.
const SURPRISING_CHANGE: f64 = 0.25;
/// Search radius (pixels) around a map point projected with the coarse pose.
const REFINE_SEARCH_RADIUS: f64 = 5.0;
/// Default [`Tracker::local_ba_window`].
const LOCAL_BA_WINDOW: usize = 10;
/// How many times as many keyframes are optimised without depth, where they are closer
/// together and nothing but the older ones holds the scale.
const MONO_LOCAL_BA_FACTOR: usize = 2;
/// Levenberg-Marquardt iterations per local bundle adjustment.
const LOCAL_BA_ITERATIONS: usize = 15;
/// The first depth image of a map tells its unit of length if so many of the tracked
/// points have a depth...
const MIN_UNIT_POINTS: usize = 10;
/// ...and most of them agree on the unit about so well (standard deviation of its logarithm)...
const MAX_UNIT_SPREAD: f64 = 0.25;
/// ...and there are enough of them to tell it this well (standard error of its logarithm). The
/// part of the map keeps that error for good.
const MAX_UNIT_ERROR: f64 = 0.02;
/// Reprojection error (pixels) of a tracked map point in the final pose.
const TRACK_INLIER_PX: f64 = 2.0;

pub struct Tracker {
    pub group: Arc<ResourceGroup>,
    pub current_frame: Option<TrackingFrame<CpuStorage<u8>>>,
    pub last_frame: Option<TrackingFrame<CpuStorage<u8>>>,
    pub intrinsics: CameraIntrinsics,
    pub detector: Orb,
    /// The depth of `current_frame`, if it came with a depth image.
    pub last_depth: Option<Tensor<f32, CpuStorage<f32>>>,
    /// Outcome of the dense refinement of the last frame.
    pub depth_refinement: DepthRefinement,
    pub state: TrackingState,
    /// Monocular initialisation reference (world origin once initialised).
    pub init_reference: Option<TrackingFrame<CpuStorage<u8>>>,
    /// Motion between the last two tracked frames (`T_cur · T_prev⁻¹`), the
    /// constant-velocity prediction for the next one. `None` until two
    /// consecutive frames are tracked, and after tracking is lost.
    pub velocity: Option<Pose>,
    /// Keyframes optimised by the local bundle adjustment that runs after each
    /// new keyframe, and twice as many without depth; 0 disables it.
    ///
    /// Monocular adjustment minimises reprojection error, then removes the
    /// scale gauge. RGB-D adjustment adds the creating keyframe's depth as a
    /// residual (see [`MapPoint::depth_m`]), which is what keeps the metric
    /// scale: reprojection alone moved keyframes 0.4–0.6 m off their depth
    /// points on the 20-frame sweep.
    pub local_ba_window: usize,
    /// Match each frame only against the part of the map around the camera:
    /// the points seen by the keyframes that see what the last frame tracked.
    /// Off by default, so that the whole map is searched.
    ///
    /// [`crate::LoopCloser`] needs it. A camera that returns to where it
    /// started otherwise picks up the old points as soon as their projection,
    /// off by the drift, lands near enough. The pose jumps back, and nothing
    /// is left to tell that the keyframes in between are wrong. After tracking
    /// is lost the whole map is searched either way.
    pub track_local_map: bool,
    /// Standard deviation in metres of a depth image at a distance of one metre.
    /// It grows with the square of the distance, as for any camera that measures
    /// depth by triangulation. The default, 0.025, is one pixel of a Kinect (its
    /// projector is 7.5 cm from the camera), more than its nominal noise but what
    /// tracks best: the depth is also a little beside and before the colour image.
    pub depth_noise: f64,
    /// Start another part of the map (see [`WorldMap`]) when this many frames in a row
    /// have no pose. Without depth it may take a few more until there is enough
    /// parallax. The default, `None`, waits until the camera is back in the map:
    /// nothing in the tracker can join the parts, that is up to
    /// [`crate::LoopCloser`].
    ///
    /// A new part starts at the last known pose, which is the best guess there is.
    pub restart_after: Option<usize>,
    /// The lens, if the images show its distortion. [`Tracker::intrinsics`] are then
    /// those of the calibration that found it, and depth images must be registered to
    /// the images as they are. The features are corrected, not the images, so poses
    /// and map are as if there were no lens. The default is `None`.
    ///
    /// Images of a stereo pair have been rectified, which removes the lens. The dense
    /// refinement on a GPU ([`Tracker::depth_refinement`]) does not know lenses and is
    /// left out.
    pub lens: Option<Lens>,
    /// A keyframe of the place where the camera is, by its index in the map: the newest one,
    /// unless the camera has come back to where it needs no new one.
    pub(crate) keyframe: usize,
    /// See [`crate::Slam::set_imu`].
    pub(crate) inertial: Option<Inertial>,
    /// Frames without a pose since the last one with.
    lost_frames: usize,
    /// The map points of the last tracked frame.
    tracked_points: Vec<Arc<RwLock<MapPoint>>>,
}

/// Result of matching a frame against the map.
struct MapTrack {
    pose: Pose,
    /// See [`Refined::information`].
    information: Matrix6<f64>,
    /// The part of the map the frame is in.
    part: usize,
    /// Map-point index of every PnP inlier.
    map_indices: Vec<usize>,
    /// Query descriptor index of every PnP inlier, parallel to `map_indices`.
    query_indices: Vec<usize>,
}

/// A pose that is roughly right, from RANSAC.
struct Coarse {
    pose: Pose,
    /// The fraction of the matches that agree with it.
    agreement: f64,
}

/// The map points a frame sees around a coarse pose, and the pose refined on them, where
/// those within [`TRACK_INLIER_PX`] of it are the inliers.
struct Fit {
    refined: Refined,
    /// `(map index, descriptor index)`.
    pairs: Vec<(usize, usize)>,
}

impl Fit {
    fn count(&self) -> usize {
        self.refined.inliers.iter().filter(|ok| **ok).count()
    }
}

impl Tracker {
    pub fn new(group: Arc<ResourceGroup>, intrinsics: CameraIntrinsics) -> Self {
        Self {
            group,
            current_frame: None,
            last_frame: None,
            intrinsics,
            detector: Orb::default().with_n_features(1000).with_even_spread(7),
            last_depth: None,
            depth_refinement: DepthRefinement::NotRun,
            state: TrackingState::NotInitialized,
            init_reference: None,
            velocity: None,
            local_ba_window: LOCAL_BA_WINDOW,
            track_local_map: false,
            depth_noise: 0.025,
            restart_after: None,
            lens: None,
            keyframe: 0,
            inertial: None,
            lost_frames: 0,
            tracked_points: Vec::new(),
        }
    }

    /// Track one monocular frame.
    ///
    /// * Empty map: two-view initialisation. The first frame is stored as the
    ///   reference (and becomes the world origin) and `Err` is returned; a later
    ///   frame with enough parallax initialises the map by two-view geometry,
    ///   pose recovery and triangulation, and returns its pose. Monocular scale
    ///   is arbitrary: the initialisation baseline has length 1.
    /// * Non-empty map: tracked against the map (see `track_against_map`).
    ///   When the frame has moved far enough from the last keyframe, or tracks
    ///   too few of its points, it becomes a keyframe: new map points are
    ///   triangulated against the previous keyframes from features not yet in
    ///   the map, then a local bundle adjustment refines the newest keyframes
    ///   and their points (see [`Tracker::local_ba_window`]), and the frame's
    ///   adjusted pose is returned. Two map points that project onto the same
    ///   feature are merged, and a point that still has only its creating
    ///   observations two keyframes later is removed. RGB-D keeps every depth
    ///   point: one measurement already places it, and merging neighbours
    ///   there made the trajectory drift.
    ///
    /// Returns `Err` for every frame without a measured pose (initialising,
    /// tracking lost); [`Tracker::state`] says which.
    pub fn process_frame<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &mut self,
        image: &Tensor<u8, S>,
        map: &mut WorldMap,
    ) -> Result<(Pose, Vec<usize>), String> {
        self.track(image, None, map)
    }

    fn track<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &mut self,
        image: &Tensor<u8, S>,
        depth: Option<Depth>,
        map: &mut WorldMap,
    ) -> Result<(Pose, Vec<usize>), String> {
        if let Some(inertial) = &mut self.inertial {
            inertial.start_frame();
        }
        let tracked = self.track_frame(image, depth, map);
        if let Some(inertial) = &mut self.inertial {
            inertial.finish_frame(tracked.is_ok(), map);
        }
        tracked
    }

    fn track_frame<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &mut self,
        image: &Tensor<u8, S>,
        mut depth: Option<Depth>,
        map: &mut WorldMap,
    ) -> Result<(Pose, Vec<usize>), String> {
        self.depth_refinement = DepthRefinement::NotRun;
        // The device must be chosen to match where the *data* is, not just what
        // the resource group happens to be bound to. See
        // `device_for_u8_tensor` for why.
        let device = device_for_u8_tensor::<S>(image, &self.group)?;

        let (keypoints, descriptors) =
            detect_and_compute_ctx(&self.detector, &device, &self.group, image);

        // Convert to CPU for long-term storage and frame-to-frame matching if needed
        let cpu_img_tensor = convert_to_cpu(&device, image)
            .map_err(|e| format!("Failed to convert image to CPU: {}", e))?;

        let mut frame = TrackingFrame {
            image: cpu_img_tensor,
            keypoints,
            descriptors,
            depths: Vec::new(),
            pose: Pose::default(),
        };
        if let Some(depth) = &depth {
            frame.depths = depth.at_features(&self.intrinsics, &frame)?;
        }
        // The depth was read where the feature is in the image. From here on only the
        // direction it lies in matters.
        if let Some(lens) = &self.lens {
            let kept = lens
                .correct(&mut frame.descriptors, &self.intrinsics)
                .map_err(|e| e.to_string())?;
            if !frame.depths.is_empty() {
                frame.depths = kept.iter().map(|&i| frame.depths[i]).collect();
            }
            let corrected = frame.descriptors.iter().map(|d| d.keypoint).collect();
            frame.keypoints.keypoints = corrected;
        }

        if map.points.is_empty() {
            return self.start_map(&device, frame, depth.is_some(), map);
        }

        // The part of the map the camera was in.
        let part = map.part_of_newest();
        // Metres mean nothing in a map that was begun without depth.
        let unusable = depth.is_some() && !map.is_metric(part);
        let set_aside = unusable.then(|| std::mem::take(&mut frame.depths));
        let tracked = self.track_against_map(&device, &frame, map);
        if let Some(depths) = set_aside {
            frame.depths = depths;
        }
        let mut tracked = match tracked {
            Ok(t) => t,
            Err(reason) => {
                // Tracking loss is reported, not papered over. This used to
                // return `Ok(last pose)`, indistinguishable from a measurement.
                // The previous good frame stays in `current_frame`.
                self.state = TrackingState::Lost;
                self.velocity = None;
                self.lost_frames += 1;
                let mut then = String::new();
                if self.restart_after.is_some_and(|n| self.lost_frames > n) {
                    match self.start_map(&device, frame, depth.is_some(), map) {
                        Ok(started) => return Ok(started),
                        Err(e) => then = format!(" No new map either: {e}"),
                    }
                    // The old map is still tried first.
                    self.state = TrackingState::Lost;
                }
                return Err(format!(
                    "Tracking lost: {reason}. The map is kept and the next frame is \
                     matched against all of it again.{then}"
                ));
            }
        };
        self.lost_frames = 0;
        self.init_reference = None;
        if tracked.part != part {
            // Its pose cannot be compared with that of this frame.
            self.current_frame = None;
        }
        self.tell_inertial(&tracked, part, map);
        let mut unit_is_new = false;
        if depth.is_some() && !map.is_metric(tracked.part) {
            if let Some(metres) = metres_per_unit(&frame, &tracked, map) {
                let motion = loop_closure::change_unit(map, tracked.part, metres);
                tracked.pose = loop_closure::moved(&tracked.pose, &motion);
                self.move_frames(&motion);
                unit_is_new = true;
            } else {
                frame.depths.clear();
                depth = None;
            }
        }
        frame.pose = tracked.pose;
        let was_tracking = self.state == TrackingState::Tracking;
        self.state = TrackingState::Tracking;
        self.velocity = match (&self.current_frame, was_tracking) {
            (Some(prev), true) => Some(frame.pose.compose(&prev.pose.inverse())),
            _ => None,
        };

        // The keyframe keeps the depth, which is how the map remembers its unit.
        let known = same_view(&tracked, map, depth.is_none())
            .filter(|_| !unit_is_new && !self.is_time_for_keyframe(&tracked, map));
        self.keyframe = known.unwrap_or(map.keyframes.len());
        if known.is_none() {
            match depth {
                Some(_) => {
                    let fresh = depth_points(&self.intrinsics, &frame, &tracked.query_indices);
                    add_keyframe(&frame, &tracked, fresh, map);
                }
                None => {
                    // Monocular: the keyframe links what it tracked, then new
                    // points are triangulated against its predecessors from
                    // features neither has mapped yet.
                    add_keyframe(&frame, &tracked, Vec::new(), map);
                    local_map::triangulate_new_points(
                        &self.intrinsics,
                        map,
                        MONO_TRIANGULATION_NEIGHBOURS,
                    );
                }
            }
            let ba_window = match depth {
                Some(_) => self.local_ba_window,
                None => MONO_LOCAL_BA_FACTOR * self.local_ba_window,
            };
            let newest = map.keyframes.len() - 1;
            if let Some(inertial) = &mut self.inertial {
                inertial.add_to(map, newest, false);
            }
            if ba_window > 0 && self.adjust(map, ba_window) {
                if let Some(motion) = self.initialize_inertial(map, ba_window) {
                    self.move_frames(&motion);
                }
                if let Some(inertial) = &mut self.inertial {
                    inertial.adjusted(map, newest);
                }
                // The new keyframe is this frame: report its adjusted pose.
                if let Some(kf) = map.keyframes.last() {
                    let kf = kf.read().unwrap_or_else(|e| e.into_inner());
                    frame.pose = local_map::keyframe_world_to_camera(&kf.pose);
                }
                self.velocity = match (&self.current_frame, was_tracking) {
                    (Some(prev), true) => Some(frame.pose.compose(&prev.pose.inverse())),
                    _ => None,
                };
            }
            // After the pose is settled: fusion uses the refined points, and
            // culling removes the observations the adjustment just rejected.
            // Compaction renumbers every point, so the inlier list (indices
            // into the map as it was) is translated by birth id.
            let births = birth_ids(map, &tracked.map_indices);
            if depth.is_none() {
                let nearby = self.track_local_map.then(|| {
                    let seen: Vec<_> = tracked
                        .map_indices
                        .iter()
                        .map(|&i| Arc::clone(&map.points[i]))
                        .collect();
                    local_map::local_points(map, &seen)
                });
                let nearby = nearby.or_else(|| map.points_of(tracked.part));
                maintain_map(&self.intrinsics, map, nearby.as_deref());
            }
            let result = (frame.pose, live_indices(map, &births));
            self.remember_points(map, &result.1);
            self.push_frame(frame);
            return Ok(result);
        }

        self.remember_points(map, &tracked.map_indices);
        let result = (frame.pose, tracked.map_indices);
        self.push_frame(frame);
        Ok(result)
    }

    /// Start a map, or another part of one.
    fn start_map(
        &mut self,
        device: &ComputeDevice,
        frame: TrackingFrame<CpuStorage<u8>>,
        with_depth: bool,
        map: &mut WorldMap,
    ) -> Result<(Pose, Vec<usize>), String> {
        let started = if with_depth {
            self.bootstrap_from_depth(frame, map)
        } else {
            self.initialize_monocular(device, frame, map)
        };
        if started.is_ok() {
            self.lost_frames = 0;
            self.keyframe = map.keyframes.len() - 1;
        }
        started
    }

    /// The pose a map starts at: the origin, or where the camera was seen last.
    fn start_pose(&self, map: &WorldMap) -> Pose {
        match &self.current_frame {
            Some(last) if !map.keyframes.is_empty() => last.pose,
            _ => Pose::identity(),
        }
    }

    /// Adjust the newest keyframes, with what the IMU measured between them.
    fn adjust(&self, map: &mut WorldMap, window: usize) -> bool {
        let rig = self.inertial.as_ref().map(|inertial| &inertial.rig);
        let k = &self.intrinsics;
        local_ba::adjust(k, map, window, 1, LOCAL_BA_ITERATIONS, rig).is_some()
    }

    /// Find scale, gravity and speeds if it is time for that, and adjust the newest keyframes
    /// with them. Returns how the world has moved.
    ///
    /// Adjusting all of them took up to 10 s for 110 keyframes of TUM-VI, and gained nothing:
    /// 0.5 and 0.9 cm of error in two recordings either way.
    fn initialize_inertial(
        &mut self,
        map: &mut WorldMap,
        window: usize,
    ) -> Option<Similarity3<f64>> {
        let motion = self.inertial.as_mut()?.initialize(map)?;
        self.adjust(map, window);
        Some(motion)
    }

    /// Let the filter know what the image told.
    fn tell_inertial(&mut self, tracked: &MapTrack, part: usize, map: &WorldMap) {
        let Some(inertial) = &mut self.inertial else {
            return;
        };
        if tracked.part != part {
            let around = local_map::keyframes_that_see(map, &tracked.map_indices, 1);
            let around = around.first().copied().unwrap_or(0);
            inertial.moved_to(map, around, &tracked.pose);
            return;
        }
        let newest = map.keyframes.len().checked_sub(1);
        let distance = newest.and_then(|i| local_map::keyframe_median_depth(map, i));
        inertial.measured(&tracked.pose, &tracked.information, distance.unwrap_or(1.0));
    }

    /// Whether the last keyframe is so long ago that the IMU needs another one. A camera
    /// that stands still does not.
    fn is_time_for_keyframe(&self, tracked: &MapTrack, map: &WorldMap) -> bool {
        let Some(newest) = map.keyframes.len().checked_sub(1) else {
            return false;
        };
        let moved = || {
            local_map::distance_to_keyframe(map, newest, &tracked.pose).is_none_or(|d| {
                d.baseline_ratio > MIN_MOVED_RATIO || d.rotation_deg > MIN_MOVED_DEG
            })
        };
        let wants = |inertial: &Inertial| inertial.wants_keyframe(map, newest);
        self.inertial.as_ref().is_some_and(wants) && moved()
    }

    /// Where the next frame should be: what the IMU says, as long as it can be trusted, or
    /// else, while tracking, a motion at constant speed.
    fn predicted_pose(&self) -> Option<Pose> {
        if let Some(expected) = self.inertial.as_ref().and_then(Inertial::expected) {
            return Some(*expected.pose());
        }
        if self.state != TrackingState::Tracking {
            return None;
        }
        let last = self.current_frame.as_ref()?.pose;
        let steady = match &self.velocity {
            Some(v) => v.compose(&last),
            None => last,
        };
        let inertial = self.inertial.as_ref();
        let turned = inertial.and_then(|inertial| inertial.turned(&last, &steady));
        Some(turned.unwrap_or(steady))
    }

    /// How far the camera can be from [`Self::predicted_pose`]. Not without depth: there it
    /// did not help on TUM fr1/desk and fr3/office (2.9 and 2.6 cm instead of 2.4 and 2.3).
    fn expected_pose(
        &self,
        frame: &TrackingFrame<CpuStorage<u8>>,
        map: &WorldMap,
        predicted: &Pose,
    ) -> Option<Expected> {
        if let Some(expected) = self.inertial.as_ref().and_then(Inertial::expected) {
            return Some(expected);
        }
        let velocity = self.velocity.filter(|_| !frame.depths.is_empty())?;
        let last = self.current_frame.as_ref()?.pose;
        let newest = map.keyframes.len().checked_sub(1);
        let depth = newest.and_then(|i| local_map::keyframe_median_depth(map, i));
        let way = SURPRISING_WAY * depth.unwrap_or(1.0);
        let step = predicted.inverse().translation - last.inverse().translation;
        let turn = velocity.rotation.angle();
        Some(Expected::with_sigmas(
            *predicted,
            SURPRISING_TURN.hypot(SURPRISING_CHANGE * turn),
            way.hypot(SURPRISING_CHANGE * step.norm()),
        ))
    }

    /// The points to match a frame against, or `None` for the whole map.
    fn local_points(&self, map: &WorldMap) -> Option<Vec<usize>> {
        (self.track_local_map && self.state == TrackingState::Tracking)
            .then(|| local_map::local_points(map, &self.tracked_points))
            .filter(|ids| !ids.is_empty())
    }

    /// Remember which points the frame that was just tracked sees.
    fn remember_points(&mut self, map: &WorldMap, indices: &[usize]) {
        self.tracked_points.clear();
        self.tracked_points
            .extend(indices.iter().filter_map(|&i| map.points.get(i).cloned()));
    }

    /// Follow [`Self::keyframe`] after a loop has moved it.
    pub(crate) fn apply_correction(&mut self, motion: &Similarity3<f64>, map: &WorldMap) {
        self.move_frames(motion);
        if let Some(kf) = map.keyframes.get(self.keyframe) {
            let kf = kf.read().unwrap_or_else(|e| e.into_inner());
            let seen: Vec<usize> = kf
                .map_points
                .iter()
                .flatten()
                .map(|i| *i as usize)
                .collect();
            self.remember_points(map, &seen);
        }
    }

    /// Take the last frames along when the map around them moves.
    fn move_frames(&mut self, motion: &Similarity3<f64>) {
        let frames = [&mut self.current_frame, &mut self.last_frame];
        for frame in frames.into_iter().flatten() {
            frame.pose = loop_closure::moved(&frame.pose, motion);
        }
        if let Some(v) = &mut self.velocity {
            v.translation *= motion.scaling();
        }
        if let Some(inertial) = &mut self.inertial {
            inertial.moved_by(motion);
        }
    }

    fn push_frame(&mut self, frame: TrackingFrame<CpuStorage<u8>>) {
        self.last_frame = self.current_frame.take();
        self.current_frame = Some(frame);
        self.last_depth = None;
    }

    /// Locate the frame against the map.
    ///
    /// 1. Coarse pose: while tracking, map points are projected with the
    ///    constant-velocity prediction and matched within
    ///    [`PREDICTED_SEARCH_RADIUS`], then PnP-RANSAC. If that is not sure,
    ///    also within [`WIDE_SEARCH_RADIUS`], and the points of the last frame
    ///    by descriptor alone; see [`Self::track_near_prediction`]. Without a
    ///    prediction (after initialisation or loss), or if all of that fails,
    ///    every map point is matched by descriptor alone (relocalisation).
    /// 2. Fine pose: every map point is projected again with the coarse pose
    ///    and matched within [`REFINE_SEARCH_RADIUS`]; the pose is refined on
    ///    those matches, keeping those within [`TRACK_INLIER_PX`] (see
    ///    [`fine_pose`]).
    ///
    /// Step 2 is what lets the tracked set follow a growing map: a global
    /// descriptor match with a ratio test drops every point that has a
    /// near-duplicate in the map, and keyframes that overlap create many.
    fn track_against_map(
        &self,
        device: &ComputeDevice,
        frame: &TrackingFrame<CpuStorage<u8>>,
        map: &mut WorldMap,
    ) -> Result<MapTrack, String> {
        if frame.descriptors.is_empty() {
            return Err("no features detected in the frame".to_string());
        }
        let mut part = map.part_of_newest();
        let local = self.local_points(map).or_else(|| map.points_of(part));
        let near = self
            .predicted_pose()
            .and_then(|p| self.track_near_prediction(frame, map, part, local.as_deref(), &p));
        let fit = match near {
            Some(fit) => fit,
            None => {
                // This pose can be anywhere in the map.
                let (coarse, found) = self.coarse_by_descriptors(device, frame, map)?;
                part = found;
                self.fit(
                    frame,
                    map,
                    part,
                    map.points_of(part).as_deref(),
                    &coarse,
                    None,
                )
            }
        };
        let Fit {
            refined:
                Refined {
                    pose,
                    inliers,
                    information,
                    ..
                },
            pairs,
        } = fit;
        let (mut map_indices, mut query_indices) = (Vec::new(), Vec::new());
        for (&(mi, qi), &ok) in pairs.iter().zip(&inliers) {
            if ok {
                map_indices.push(mi);
                query_indices.push(qi);
            }
        }
        if map_indices.len() < MIN_TRACKED_INLIERS {
            return Err(format!(
                "{} map points within {TRACK_INLIER_PX} px of the refined pose, among {} \
                 projection matches (need {MIN_TRACKED_INLIERS})",
                map_indices.len(),
                pairs.len(),
            ));
        }
        Ok(MapTrack {
            pose,
            information,
            part,
            map_indices,
            query_indices,
        })
    }

    /// The pose near the predicted one, or near the last frame, that sees most of the
    /// map. `None` if there is none with [`MIN_TRACKED_INLIERS`].
    ///
    /// When the camera turned further than the search window reaches, only wrong matches
    /// are in the window, and [`MIN_TRACKED_INLIERS`] of a few hundred agree with some
    /// wrong pose. So a coarse pose is only taken at its word if many of its matches
    /// agree. Otherwise all searches are made, and [`Refined::score`] decides between them
    /// and the prediction itself.
    ///
    /// Before a wall far away, or one with a pattern, poses that are a step and a turn
    /// apart see about as many points. There the motion so far decides, if there is depth. A
    /// frame that sees enough does without it: on TUM fr1/room, holding every frame back
    /// made the error of the trajectory larger (4.5 instead of 4.0 cm).
    fn track_near_prediction(
        &self,
        frame: &TrackingFrame<CpuStorage<u8>>,
        map: &WorldMap,
        part: usize,
        local: Option<&[usize]>,
        predicted: &Pose,
    ) -> Option<Fit> {
        let searches: [&(dyn Fn() -> Option<Coarse> + Sync); 3] = [
            &|| self.coarse_by_projection(frame, map, local, predicted, PREDICTED_SEARCH_RADIUS),
            &|| self.coarse_by_projection(frame, map, local, predicted, WIDE_SEARCH_RADIUS),
            &|| self.coarse_by_last_points(frame),
        ];
        let expected = self.expected_pose(frame, map, predicted);
        // What an IMU measured is always worth something, a guess is not.
        let measured = self.inertial.as_ref().and_then(Inertial::expected);
        if measured.is_some() {
            // And it is mostly so close that no search is needed.
            let fit = self.fit(frame, map, part, local, predicted, measured.as_ref());
            let known = self.tracked_points.len().max(2 * MIN_TRACKED_INLIERS) as f64;
            if fit.count() as f64 >= SURE_PREDICTION * known {
                return Some(fit);
            }
        }
        let first = searches[0]();
        if let Some(coarse) = first.as_ref().filter(|c| c.agreement >= SURE_AGREEMENT) {
            let fit = self.fit(frame, map, part, local, &coarse.pose, measured.as_ref());
            return Some(fit).filter(|fit| fit.count() >= MIN_TRACKED_INLIERS);
        }
        let fit = |pose: &Pose| self.fit(frame, map, part, local, pose, expected.as_ref());
        let with_fit = |coarse: Option<Coarse>| coarse.map(|c| fit(&c.pose));
        let (as_before, ((first, second), third)) = rayon::join(
            || fit(predicted),
            || {
                rayon::join(
                    || rayon::join(|| with_fit(first), || with_fit(searches[1]())),
                    || with_fit(searches[2]()),
                )
            },
        );
        let found = [first, second, third];
        if found.iter().all(Option::is_none) {
            return None;
        }
        // A surprise can cost more than a few points are worth, so a pose without enough
        // of them must not take part. Of equal ones the first is taken.
        std::iter::once(as_before)
            .chain(found.into_iter().flatten())
            .filter(|fit| fit.count() >= MIN_TRACKED_INLIERS)
            .reduce(|best, fit| {
                if fit.refined.score > best.refined.score {
                    fit
                } else {
                    best
                }
            })
    }

    /// Match the map points around their projection with `coarse`, and refine the pose
    /// on those matches (see [`fine_pose`]). `part` is the part of the map they are in.
    fn fit(
        &self,
        frame: &TrackingFrame<CpuStorage<u8>>,
        map: &WorldMap,
        part: usize,
        local: Option<&[usize]>,
        coarse: &Pose,
        expected: Option<&Expected>,
    ) -> Fit {
        let k = &self.intrinsics;
        let pairs = local_map::match_by_projection(
            k,
            &frame.descriptors,
            map,
            local,
            coarse,
            REFINE_SEARCH_RADIUS,
        );
        let refined = if pairs.len() >= MIN_TRACKED_INLIERS {
            fine_pose(k, frame, map, part, coarse, expected, &pairs)
        } else {
            Refined {
                pose: *coarse,
                information: Matrix6::zeros(),
                inliers: vec![false; pairs.len()],
                score: 0.0,
            }
        };
        Fit { refined, pairs }
    }

    /// Coarse pose from map points matched around their predicted projection.
    fn coarse_by_projection(
        &self,
        frame: &TrackingFrame<CpuStorage<u8>>,
        map: &WorldMap,
        local: Option<&[usize]>,
        predicted: &Pose,
        radius: f64,
    ) -> Option<Coarse> {
        let pairs = local_map::match_by_projection(
            &self.intrinsics,
            &frame.descriptors,
            map,
            local,
            predicted,
            radius,
        );
        let (object, image) = correspondences(frame, map, &pairs);
        if object.len() < 2 * MIN_TRACKED_INLIERS {
            return None;
        }
        coarse_pose(&self.intrinsics, &object, &image)
    }

    /// Coarse pose from the points of the last tracked frame, matched by
    /// descriptor alone. They are few and all different, so this still works
    /// after a jump that leaves the points outside any search window.
    fn coarse_by_last_points(&self, frame: &TrackingFrame<CpuStorage<u8>>) -> Option<Coarse> {
        let points: Vec<_> = self
            .tracked_points
            .iter()
            .map(|p| p.read().unwrap_or_else(|e| e.into_inner()))
            .collect();
        let known: Vec<(usize, &[u8])> = points
            .iter()
            .enumerate()
            .map(|(i, p)| (i, p.descriptor.as_slice()))
            .collect();
        let query: Vec<&[u8]> = frame
            .descriptors
            .descriptors
            .iter()
            .map(|d| d.data.as_slice())
            .collect();
        let (object, image): (Vec<_>, Vec<_>) = local_map::match_descriptors(&query, &known)
            .into_iter()
            .map(|(p, q)| {
                let kp = frame.descriptors.descriptors[q].keypoint;
                (points[p].world_pos.cast::<f64>(), Point2::new(kp.x, kp.y))
            })
            .unzip();
        if object.len() < MIN_TRACKED_INLIERS {
            return None;
        }
        coarse_pose(&self.intrinsics, &object, &image)
    }

    /// Coarse pose from every map point matched by descriptor alone (no pose
    /// prior): relocalisation, and the first frame after initialisation. Also returns
    /// the part of the map it is in.
    fn coarse_by_descriptors(
        &self,
        device: &ComputeDevice,
        frame: &TrackingFrame<CpuStorage<u8>>,
        map: &mut WorldMap,
    ) -> Result<(Pose, usize), String> {
        // Cached on the map. This used to rebuild the whole map's descriptor
        // tensor on every frame - a `flat_map` clone of every descriptor in
        // the map, O(total map points) per frame - and the map only ever
        // grows, so the cost was paid in full on every subsequent frame.
        let n_points = map.points.len();
        let map_desc_bytes = map.descriptor_bytes();
        let map_desc_tensor: Tensor<u8, CpuStorage<u8>> = Tensor::from_vec(
            (*map_desc_bytes).clone(),
            cv_core::TensorShape::new(1, n_points, 32),
        )
        .map_err(|e| e.to_string())?;
        let query_desc_tensor = descriptor_tensor(&frame.descriptors)?;

        // Use accelerated matching via the device
        let matches = device
            .match_descriptors(&query_desc_tensor, &map_desc_tensor, 0.7)
            .map_err(|e| e.to_string())?;

        if matches.len() < 10 {
            return Err(format!(
                "{} descriptor matches against {} map points (need 10)",
                matches.len(),
                n_points
            ));
        }

        let mut object_pts = Vec::new();
        let mut points = Vec::new();
        let mut image_pts = Vec::new();
        for m in &matches.matches {
            if let Ok(p) = map.points[m.train_idx as usize].read() {
                points.push(m.train_idx as usize);
                object_pts.push(Point3::new(
                    p.world_pos.x as f64,
                    p.world_pos.y as f64,
                    p.world_pos.z as f64,
                ));
                // The descriptor's own keypoint: the detector's keypoint and
                // descriptor arrays are not parallel (descriptors whose patch
                // leaves the image are dropped).
                let kp = &frame.descriptors.descriptors[m.query_idx as usize].keypoint;
                image_pts.push(Point2::new(kp.x, kp.y));
            }
        }

        let (pose, inliers) =
            solve_pnp_ransac(&object_pts, &image_pts, &self.intrinsics, None, 2.0, 100)
                .map_err(|e| format!("PnP failed: {e}"))?;

        // `inliers` is parallel to `object_pts` (one flag per successfully
        // read point), NOT to `matches`.
        let n_inliers = inliers.iter().filter(|&&ok| ok).count();
        if n_inliers < MIN_TRACKED_INLIERS {
            return Err(format!(
                "PnP found {} inliers among {} matches (need {})",
                n_inliers,
                object_pts.len(),
                MIN_TRACKED_INLIERS
            ));
        }
        // Points of two parts agree on a pose only by accident.
        let mut votes: BTreeMap<usize, usize> = BTreeMap::new();
        for (&point, _) in points.iter().zip(&inliers).filter(|(_, ok)| **ok) {
            *votes.entry(map.part_of_point(point)).or_insert(0) += 1;
        }
        let part = votes.into_iter().max_by_key(|(_, n)| *n);
        Ok((pose, part.map_or(0, |(part, _)| part)))
    }

    /// Bootstrap from depth: the first frame defines the world, and every keypoint with valid depth is back-projected into a map point.
    fn bootstrap_from_depth(
        &mut self,
        mut frame: TrackingFrame<CpuStorage<u8>>,
        map: &mut WorldMap,
    ) -> Result<(Pose, Vec<usize>), String> {
        frame.pose = self.start_pose(map);
        let empty = MapTrack {
            pose: frame.pose,
            information: Matrix6::zeros(),
            part: next_part(map),
            map_indices: Vec::new(),
            query_indices: Vec::new(),
        };
        let candidates = depth_points(&self.intrinsics, &frame, &empty.query_indices);
        if candidates.len() < MIN_BOOTSTRAP_POINTS {
            self.state = TrackingState::NotInitialized;
            return Err(format!(
                "Bootstrap from depth failed: only {} keypoints (of {} descriptors) have valid \
                 depth, need {}.",
                candidates.len(),
                frame.descriptors.len(),
                MIN_BOOTSTRAP_POINTS
            ));
        }
        let created = add_keyframe(&frame, &empty, candidates, map);
        if let Some(inertial) = &mut self.inertial {
            inertial.start_part();
            inertial.add_to(map, map.keyframes.len() - 1, false);
        }
        self.state = TrackingState::Tracking;
        self.init_reference = None;
        // The last one is in another part of the map, if there is one.
        self.current_frame = None;
        let pose = frame.pose;
        self.remember_points(map, &created);
        self.push_frame(frame);
        Ok((pose, created))
    }

    /// Keep a frame to start a map from.
    fn hold_reference(&mut self, frame: TrackingFrame<CpuStorage<u8>>) {
        self.init_reference = Some(frame);
        if let Some(inertial) = &mut self.inertial {
            inertial.hold_reference();
        }
    }

    /// Monocular two-view initialisation.
    fn initialize_monocular(
        &mut self,
        device: &ComputeDevice,
        mut frame: TrackingFrame<CpuStorage<u8>>,
        map: &mut WorldMap,
    ) -> Result<(Pose, Vec<usize>), String> {
        let start = self.start_pose(map);
        let Some(mut reference) = self.init_reference.take() else {
            let n = frame.descriptors.len();
            self.hold_reference(frame);
            self.state = TrackingState::Initializing;
            return Err(format!(
                "Monocular initialisation: no pose yet. This frame ({n} features) is held \
                 as the reference; the map is built from the first later frame that sees \
                 the same scene from a translated viewpoint (rotation alone gives no \
                 parallax). Frames with depth can use process_frame_with_depth instead."
            ));
        };

        match two_view_init(device, &self.intrinsics, &reference, &frame) {
            Ok(init) => {
                reference.pose = start;
                frame.pose = init.pose.compose(&start);
                let second = map.keyframes.len() + 1;
                let mut created = insert_two_view_map(&reference, &frame, &init, map);
                if let Some(inertial) = &mut self.inertial {
                    inertial.start_part();
                    inertial.add_to(map, second - 1, true);
                    inertial.add_to(map, second, false);
                }
                // The init matched features by descriptor alone; with both
                // poses known, an epipolar-guided search finds more.
                created.extend(local_map::triangulate_new_points(&self.intrinsics, map, 1));
                if self.local_ba_window > 0 {
                    local_ba::local_bundle_adjust(&self.intrinsics, map, 2, 1, LOCAL_BA_ITERATIONS);
                    let kf = map.keyframes[second]
                        .read()
                        .unwrap_or_else(|e| e.into_inner());
                    frame.pose = local_map::keyframe_world_to_camera(&kf.pose);
                }
                // Two keyframes is not old enough to cull a point for lack of
                // reobservation; this removes points fusion emptied.
                let births = birth_ids(map, &created);
                let part = map.points_of(map.part_of(second));
                maintain_map(&self.intrinsics, map, part.as_deref());
                created = live_indices(map, &births);
                self.state = TrackingState::Tracking;
                let pose = frame.pose;
                self.velocity = Some(pose.compose(&start.inverse()));
                self.current_frame = Some(reference);
                self.remember_points(map, &created);
                self.push_frame(frame);
                Ok((pose, created))
            }
            Err(InitFailure { reason, replace }) => {
                self.state = TrackingState::Initializing;
                let kept = if replace {
                    self.hold_reference(frame);
                    "this frame replaces the reference"
                } else {
                    self.init_reference = Some(reference);
                    "the reference is kept so parallax can accumulate"
                };
                Err(format!(
                    "Monocular initialisation: no pose yet ({reason}); {kept}."
                ))
            }
        }
    }

    /// Track one frame of a rectified stereo pair. The left camera is the one
    /// that is tracked; [`Tracker::intrinsics`] are those of both.
    ///
    /// The features of the left image are matched along the rows of the right
    /// one, wherever the map needs new points, and get a metric depth from the
    /// disparity. From there on a frame goes the way of an RGB-D frame
    /// ([`Tracker::process_frame_with_depth`]), except that the local bundle
    /// adjustment trusts these depths less the further away they are.
    pub fn process_stereo_frame<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &mut self,
        left: &Tensor<u8, S>,
        right: &Tensor<u8, S>,
        rig: &StereoRig,
        map: &mut WorldMap,
    ) -> Result<(Pose, Vec<usize>), String> {
        if !(rig.baseline.is_finite() && rig.baseline > 0.0) {
            return Err(format!(
                "the stereo baseline must be positive, not {}",
                rig.baseline
            ));
        }
        if self.lens.is_some() {
            return Err("a stereo pair must be rectified, which leaves no lens to correct".into());
        }
        if left.shape != right.shape {
            return Err(format!(
                "the left image is {:?} but the right one is {:?}",
                left.shape.hw(),
                right.shape.hw()
            ));
        }
        let device = device_for_u8_tensor::<S>(right, &self.group)?;
        let right = convert_to_cpu(&device, right)
            .map_err(|e| format!("Failed to convert image to CPU: {e}"))?;
        self.track(left, Some(Depth::Stereo(&right, rig)), map)
    }

    /// Track one RGB-D frame. `depth` is metric depth (camera z) with the same
    /// height and width as `image`; non-finite or non-positive values are
    /// treated as missing.
    ///
    /// * Empty map: the frame is the world origin; keypoints with valid depth
    ///   are back-projected into map points and the frame becomes a keyframe.
    /// * Non-empty map: tracked against the map (see `track_against_map`); a
    ///   keyframe with new depth points is inserted when too few of the last
    ///   keyframe's established points remain tracked or the camera has moved
    ///   or turned far enough from it (see `needs_keyframe`). The same local
    ///   bundle adjustment as the monocular path then runs, with each new
    ///   point's depth as an extra residual so the keyframe cannot slide off
    ///   the measurement that placed it.
    /// * Map begun without depth: the points this frame tracks tell how many
    ///   metres its unit of length is. This part of the map becomes metric, with
    ///   its first keyframe where it was, and the frame a keyframe. If too few
    ///   points have a depth to tell the unit to about 2%, or they do not agree, the
    ///   depth is left out and the next frame with depth is asked.
    ///
    /// If the resource group is on a GPU, one dense ICP step then aligns the depth
    /// with that of the previous frame and refines the returned pose relative to
    /// that frame's. [`Tracker::depth_refinement`] says how it went. The map and
    /// the pose the next frame starts from are those of the feature tracking.
    pub fn process_frame_with_depth<
        S: Storage<u8> + cv_core::StorageFactory<u8> + 'static,
        D: Storage<f32> + cv_core::StorageFactory<f32> + 'static,
    >(
        &mut self,
        image: &Tensor<u8, S>,
        depth: &Tensor<f32, D>,
        map: &mut WorldMap,
    ) -> Result<(Pose, Vec<usize>), String> {
        use cv_hal::storage::GpuStorage;
        use cv_hal::tensor_ext::TensorToCpu;

        let depth_cpu = if let Some(gpu_storage) =
            depth.storage.as_any().downcast_ref::<GpuStorage<f32>>()
        {
            let input_gpu = Tensor {
                storage: gpu_storage.clone(),
                shape: depth.shape,
                dtype: depth.dtype,
                _phantom: std::marker::PhantomData,
            };
            let device = self
                .group
                .device()
                .map_err(|e| format!("Failed to get compute device: {}", e))?;
            let gpu_ctx = match device {
                ComputeDevice::Gpu(g) => g,
                _ => return Err("GPU depth tensor but the group has no GPU device".into()),
            };
            input_gpu
                .to_cpu_ctx(gpu_ctx)
                .map_err(|e| format!("Depth GPU download failed: {}", e))?
        } else if let Some(cpu_storage) = depth.storage.as_any().downcast_ref::<CpuStorage<f32>>() {
            Tensor {
                storage: cpu_storage.clone(),
                shape: depth.shape,
                dtype: depth.dtype,
                _phantom: std::marker::PhantomData,
            }
        } else {
            return Err(format!(
                "Unsupported depth storage type: {}",
                depth.storage.data_type_name()
            ));
        };
        if depth_cpu.shape.hw() != image.shape.hw() {
            return Err(format!(
                "depth is {:?} but the image is {:?}; they must be registered at the same \
                 resolution",
                depth_cpu.shape.hw(),
                image.shape.hw()
            ));
        }

        // Taken before `track` replaces it, and put back if this frame is lost:
        // the last good frame then stays the current one.
        let last_depth = self.last_depth.take();
        let (mut pose, tracked_indices) =
            match self.track(image, Some(Depth::Image(&depth_cpu, self.depth_noise)), map) {
                Ok(tracked) => tracked,
                Err(e) => {
                    self.last_depth = last_depth;
                    return Err(e);
                }
            };

        // A failed refinement leaves the pose of the sparse tracking. The depths of the
        // frame are gone if they are not in the unit of the map.
        let depth_used = (self.current_frame.as_ref()).is_some_and(|f| !f.depths.is_empty());
        if let (true, Some(last_depth), Some(last_frame), None) =
            (depth_used, &last_depth, &self.last_frame, &self.lens)
        {
            self.depth_refinement =
                match self.refine_pose_with_icp(&pose, &last_frame.pose, last_depth, &depth_cpu) {
                    Ok(None) => DepthRefinement::NotRun,
                    Ok(Some((refined, step))) => {
                        pose = refined;
                        DepthRefinement::Applied {
                            pairs: step.pairs,
                            directions: step.directions,
                        }
                    }
                    Err(e) => DepthRefinement::Failed(e),
                };
        }

        // Store current depth for next frame
        self.last_depth = Some(depth_cpu);

        Ok((pose, tracked_indices))
    }

    /// `pose` after one dense ICP step against the previous frame. `None` if the
    /// group is not on a GPU.
    fn refine_pose_with_icp(
        &self,
        pose: &Pose,
        prev_pose: &Pose,
        prev_depth: &Tensor<f32, cv_core::storage::CpuStorage<f32>>,
        curr_depth: &Tensor<f32, cv_core::storage::CpuStorage<f32>>,
    ) -> Result<Option<(Pose, depth_refine::Step)>, String> {
        use cv_hal::tensor_ext::TensorToGpu;

        let device = self
            .group
            .device()
            .map_err(|e| format!("Failed to get compute device: {}", e))?;

        let gpu_ctx = match device {
            ComputeDevice::Gpu(g) => g,
            ComputeDevice::Cpu(_) | ComputeDevice::Mlx(_) => return Ok(None),
        };

        // Convert depth tensors to GPU
        let prev_depth_gpu = prev_depth
            .to_gpu_ctx(gpu_ctx)
            .map_err(|e| format!("Previous depth GPU upload failed: {}", e))?;
        let curr_depth_gpu = curr_depth
            .to_gpu_ctx(gpu_ctx)
            .map_err(|e| format!("Current depth GPU upload failed: {}", e))?;

        // Build intrinsics array [fx, fy, cx, cy]
        let intrinsics = [
            self.intrinsics.fx as f32,
            self.intrinsics.fy as f32,
            self.intrinsics.cx as f32,
            self.intrinsics.cy as f32,
        ];

        // The kernel moves its source points into the target frame. The current
        // frame is the source and the previous one the target, so the estimate
        // it needs is the RELATIVE transform
        //   T_rel = T_prev · T_curr⁻¹   (curr-cam coords -> prev-cam coords),
        // not the absolute world->camera pose.
        let t_rel = prev_pose.matrix() * pose.inverse().matrix();
        let (jtj, jtr) = cv_hal::gpu_kernels::icp::dense_step(
            gpu_ctx,
            &curr_depth_gpu,
            &prev_depth_gpu,
            &intrinsics,
            &t_rel.cast(),
            depth_refine::MAX_PAIR_DISTANCE as f32,
            depth_refine::MAX_PAIR_ANGLE_DEG.to_radians() as f32,
        )
        .map_err(|e| format!("ICP step failed: {}", e))?;

        let step = depth_refine::solve(&jtj.cast(), &jtr.cast(), curr_depth.shape.len())?;
        let refined = apply_icp_increment(&t_rel, prev_pose, &step.translation, &step.omega);
        Ok(Some((refined, step)))
    }
}

/// A frame's descriptors as the `(1, n, 32)` tensor the matcher takes.
fn descriptor_tensor(descriptors: &Descriptors) -> Result<Tensor<u8, CpuStorage<u8>>, String> {
    let mut flat = Vec::with_capacity(descriptors.len() * 32);
    for d in &descriptors.descriptors {
        let len = d.data.len().min(32);
        flat.extend_from_slice(&d.data[..len]);
        flat.resize(flat.len() + (32 - len), 0);
    }
    Tensor::from_vec(flat, cv_core::TensorShape::new(1, descriptors.len(), 32))
        .map_err(|e| e.to_string())
}

/// Keyframe pose as stored on [`KeyFrame`]: camera -> world (`position` is the
/// camera centre), from the tracker's world -> camera `pose`.
pub(crate) fn keyframe_pose(pose: &Pose) -> cv_core::TypedPose {
    let c2w = pose.inverse();
    cv_core::TypedPose::new(
        Point3::from(c2w.translation.cast::<f32>()),
        c2w.rotation_matrix().cast::<f32>(),
        cv_core::FrameConvention::opencv(),
    )
}

/// World points and pixel observations of `(map index, descriptor index)`
/// pairs, in order.
fn correspondences(
    frame: &TrackingFrame<CpuStorage<u8>>,
    map: &WorldMap,
    pairs: &[(usize, usize)],
) -> (Vec<Point3<f64>>, Vec<Point2<f64>>) {
    pairs
        .iter()
        .map(|&(mi, qi)| {
            let p = map.points[mi].read().unwrap_or_else(|e| e.into_inner());
            let kp = frame.descriptors.descriptors[qi].keypoint;
            (p.world_pos.cast::<f64>(), Point2::new(kp.x, kp.y))
        })
        .unzip()
}

/// RANSAC over matches of which many may be wrong.
fn coarse_pose(
    k: &CameraIntrinsics,
    object: &[Point3<f64>],
    image: &[Point2<f64>],
) -> Option<Coarse> {
    let solve = |samples| {
        let (pose, inliers) = solve_pnp_ransac(object, image, k, None, 3.0, samples).ok()?;
        let agree = inliers.iter().filter(|ok| **ok).count();
        (agree >= MIN_TRACKED_INLIERS).then(|| Coarse {
            pose,
            agreement: agree as f64 / object.len() as f64,
        })
    };
    solve(COARSE_SAMPLES)
        .filter(|c| c.agreement >= SURE_AGREEMENT)
        .or_else(|| solve(UNSURE_SAMPLES))
}

/// Birth ids of `indices`, so the list can be translated after culling
/// compacts the map. A point culling removes simply disappears from the result.
fn birth_ids(map: &WorldMap, indices: &[usize]) -> Vec<u64> {
    indices
        .iter()
        .filter_map(|&i| {
            map.points
                .get(i)
                .map(|p| p.read().unwrap_or_else(|e| e.into_inner()).created_at)
        })
        .collect()
}

fn live_indices(map: &WorldMap, births: &[u64]) -> Vec<usize> {
    let mut at = std::collections::HashMap::with_capacity(map.points.len());
    for (i, p) in map.points.iter().enumerate() {
        let born = p.read().unwrap_or_else(|e| e.into_inner()).created_at;
        at.insert(born, i);
    }
    births.iter().filter_map(|b| at.get(b).copied()).collect()
}

/// Fuse duplicates into the newest keyframe and drop points that were never
/// seen again.
///
/// Monocular map maintenance after a new keyframe.
///
/// Points that project onto the same feature are merged, and a point that
/// still has only its creating observations (a triangulated pair; it must be
/// seen from one more keyframe) two keyframes later is removed, unless its depth
/// was measured. RGB-D does neither, and comes here only with a frame that has no
/// depth image. A depth point is already metric, and on the 20-frame sweep
/// merging neighbours moved the camera from 2.9 cm / 0.39° to 4.8 cm / 0.65°.
/// See [`local_map::fuse_keyframe`] and [`local_map::cull_under_observed`].
///
/// `nearby` limits fusion to those map indices; `None` is the whole map.
fn maintain_map(k: &CameraIntrinsics, map: &mut WorldMap, nearby: Option<&[usize]>) {
    if let Some(idx) = map.keyframes.len().checked_sub(1) {
        match nearby {
            Some(points) => local_map::fuse_points(k, map, idx, points),
            None => local_map::fuse_keyframe(k, map, idx),
        };
    }
    local_map::cull_under_observed(map, 3);
}

/// The pose of `frame`, in this part of the map, that agrees best with its
/// `(map index, descriptor index)` pairs, and which of them agree.
///
/// Without depth, how well the depth of a map point is known counts too, and so do the
/// features that no point accounts for: in a fast turn few of the old points are left,
/// in a corner of the image, and the new view has none yet.
fn fine_pose(
    k: &CameraIntrinsics,
    frame: &TrackingFrame<CpuStorage<u8>>,
    map: &WorldMap,
    part: usize,
    coarse: &Pose,
    expected: Option<&Expected>,
    pairs: &[(usize, usize)],
) -> Refined {
    let mut seen = local_map::sightings(map, &frame.descriptors, &frame.depths, pairs);
    if !frame.depths.is_empty() {
        return local_map::refine_pose(k, coarse, expected, &seen, TRACK_INLIER_PX);
    }
    for (sighting, &(point, _)) in seen.iter_mut().zip(pairs) {
        sighting.spread = local_map::point_spread(k, map, point);
    }
    let refined = local_map::refine_pose(k, coarse, expected, &seen, TRACK_INLIER_PX);
    let inliers = &refined.inliers;
    if inliers.iter().filter(|ok| **ok).count() < MIN_TRACKED_INLIERS {
        return refined;
    }
    let mut mapped = vec![false; frame.descriptors.len()];
    for (&(_, feature), _) in pairs.iter().zip(inliers).filter(|(_, ok)| **ok) {
        mapped[feature] = true;
    }
    let pose = &refined.pose;
    let rays = local_map::unmapped_rays(k, map, &frame.descriptors, &mapped, pose, part);
    local_map::refine_pose_with_rays(k, pose, expected, &seen, &rays, TRACK_INLIER_PX)
}

/// How many metres long the unit of the map around a tracked frame is, by the depths of
/// the frame.
fn metres_per_unit(
    frame: &TrackingFrame<CpuStorage<u8>>,
    tracked: &MapTrack,
    map: &WorldMap,
) -> Option<f64> {
    let pairs = tracked.map_indices.iter().zip(&tracked.query_indices);
    let ratio = |(&point, &feature): (&usize, &usize)| {
        let metres = f64::from(frame.depths.get(feature).copied().flatten()?.z);
        Some(metres / loop_closure::depth_from(map, &tracked.pose, point))
    };
    let (metres, spread, n) = loop_closure::common_ratio(pairs.filter_map(ratio), MIN_UNIT_POINTS)?;
    // Of the median of n numbers with a normal distribution. A few that agree by accident
    // are not better than a depth can be.
    let variance =
        std::f64::consts::FRAC_PI_2 * spread.max(loop_closure::LOG_DEPTH_SIGMA).powi(2) / n as f64;
    (spread <= MAX_UNIT_SPREAD && variance.sqrt() <= MAX_UNIT_ERROR).then_some(metres)
}

/// The keyframe that shows the same as a tracked frame: the last one, or else one of the
/// [`KEYFRAMES_ASKED`] that share the most points with it. Without one, the frame should
/// become a keyframe.
///
/// This used to ask the last one only, so that a camera moving to and fro before a
/// mapped scene left keyframes for ever, and every frame took longer than the one before.
fn same_view(tracked: &MapTrack, map: &WorldMap, monocular: bool) -> Option<usize> {
    let last = map.keyframes.len().checked_sub(1)?;
    // The camera was found in another part of the map than it was in.
    if map.part_of(last) != tracked.part {
        return None;
    }
    let shows_it = |kf: &usize| !is_far_from(*kf, tracked, map, monocular);
    Some(last).filter(shows_it).or_else(|| {
        local_map::keyframes_that_see(map, &tracked.map_indices, KEYFRAMES_ASKED)
            .into_iter()
            .find(shows_it)
    })
}

/// Whether a tracked frame shows too much that keyframe `keyframe` does not.
///
/// RGB-D: when it keeps fewer than [`KEYFRAME_TRACKED_RATIO`] of the
/// established map points the keyframe observes, or has moved [`KEYFRAME_BASELINE_RATIO`] of the
/// scene depth or turned [`KEYFRAME_ROTATION_DEG`] away from it. This used to
/// be the tracked-ratio test alone, against a tracked set that a global
/// descriptor match kept small (~20-25% of a keyframe's points), so every
/// frame became a keyframe (20 of 20 on the 20-frame sweep; now 5).
///
/// Monocular: the same idea with a stricter ratio and baseline (a keyframe is
/// also where the map grows, so it must come before the tracked set thins
/// out). Closer than [`MONO_KEYFRAME_MIN_BASELINE_RATIO`] only if most points are
/// gone: without parallax nothing can be triangulated against the keyframe.
fn is_far_from(keyframe: usize, tracked: &MapTrack, map: &WorldMap, monocular: bool) -> bool {
    let (pose, n_tracked) = (&tracked.pose, tracked.map_indices.len());
    let Some(d) = local_map::distance_to_keyframe(map, keyframe, pose) else {
        return !monocular;
    };
    let tracked = n_tracked as f64;
    let reference = d.reference as f64;
    if monocular {
        d.baseline_ratio > MONO_KEYFRAME_BASELINE_RATIO
            || tracked < MONO_KEYFRAME_FEW_TRACKED_RATIO * reference
            || (d.baseline_ratio >= MONO_KEYFRAME_MIN_BASELINE_RATIO
                && tracked < MONO_KEYFRAME_TRACKED_RATIO * reference)
    } else {
        tracked < KEYFRAME_TRACKED_RATIO * reference
            || d.baseline_ratio > KEYFRAME_BASELINE_RATIO
            || d.rotation_deg > KEYFRAME_ROTATION_DEG
    }
}

/// Where the depth of a frame's features comes from.
#[derive(Clone, Copy)]
enum Depth<'a> {
    /// A depth image and [`Tracker::depth_noise`].
    Image(&'a Tensor<f32, CpuStorage<f32>>, f64),
    /// The right image of a rectified pair.
    Stereo(&'a Tensor<u8, CpuStorage<u8>>, &'a StereoRig),
}

impl Depth<'_> {
    /// The depth at each descriptor's keypoint.
    fn at_features(
        &self,
        k: &CameraIntrinsics,
        frame: &TrackingFrame<CpuStorage<u8>>,
    ) -> Result<Vec<Option<FeatureDepth>>, String> {
        match self {
            Self::Image(depth, noise) => image_depths(k, frame, depth, *noise),
            Self::Stereo(right, rig) => stereo_depths(k, frame, right, rig),
        }
    }
}

/// [`Depth::at_features`] by matching the left image with the right one.
fn stereo_depths(
    k: &CameraIntrinsics,
    frame: &TrackingFrame<CpuStorage<u8>>,
    right: &Tensor<u8, CpuStorage<u8>>,
    rig: &StereoRig,
) -> Result<Vec<Option<FeatureDepth>>, String> {
    fn view(t: &Tensor<u8, CpuStorage<u8>>) -> Result<stereo::Image<'_>, String> {
        let (height, width) = t.shape.hw();
        match t.storage.as_slice() {
            Some(data) if data.len() == width * height => Ok(stereo::Image {
                data,
                width,
                height,
            }),
            _ => Err("a stereo image must be grey and readable by the CPU".to_string()),
        }
    }
    let (left, right) = (view(&frame.image)?, view(right)?);
    let at = |d: &cv_features::Descriptor| {
        let (u, v) = (d.keypoint.x, d.keypoint.y);
        let disparity = stereo::disparity(&left, &right, u, v, rig.max_disparity)?;
        let z = k.fx * rig.baseline / disparity;
        Some(FeatureDepth {
            z: z as f32,
            weight: rig.depth_weight(z) as f32,
        })
    };
    Ok(frame.descriptors.descriptors.iter().map(at).collect())
}

/// [`Depth::at_features`] from a depth image.
///
/// Depth is read at the nearest pixel. A keypoint whose 3x3 neighbourhood spans
/// a depth discontinuity (range above 10% of its depth) is rejected: corners on
/// an occlusion boundary would otherwise take the depth of either surface.
fn image_depths(
    k: &CameraIntrinsics,
    frame: &TrackingFrame<CpuStorage<u8>>,
    depth: &Tensor<f32, CpuStorage<f32>>,
    noise: f64,
) -> Result<Vec<Option<FeatureDepth>>, String> {
    let (h, w) = depth.shape.hw();
    let data = depth
        .storage
        .as_slice()
        .ok_or_else(|| "depth tensor is not host-readable".to_string())?;
    let valid = |z: f32| z.is_finite() && z > 0.0;
    let at = |d: &cv_features::Descriptor| {
        let (ui, vi) = (d.keypoint.x.round() as i64, d.keypoint.y.round() as i64);
        if ui < 1 || vi < 1 || ui >= w as i64 - 1 || vi >= h as i64 - 1 {
            return None;
        }
        let z = data[vi as usize * w + ui as usize];
        if !valid(z) {
            return None;
        }
        let (mut lo, mut hi) = (z, z);
        for dy in -1..=1i64 {
            for dx in -1..=1i64 {
                let zn = data[(vi + dy) as usize * w + (ui + dx) as usize];
                if !valid(zn) {
                    return None;
                }
                lo = lo.min(zn);
                hi = hi.max(zn);
            }
        }
        if hi - lo > 0.1 * z {
            return None;
        }
        // Metres of one pixel at this depth, over the noise of the depth.
        let weight = (z as f64 / k.fx) / (noise * (z as f64).powi(2));
        Some(FeatureDepth {
            z,
            weight: weight as f32,
        })
    };
    Ok(frame.descriptors.descriptors.iter().map(at).collect())
}

/// Back-project every descriptor's keypoint that has a depth, except those in
/// `skip`. Returns `(descriptor index, camera point)`.
fn depth_points(
    k: &CameraIntrinsics,
    frame: &TrackingFrame<CpuStorage<u8>>,
    skip: &[usize],
) -> Vec<(usize, Point3<f64>)> {
    let mut skipped = vec![false; frame.depths.len()];
    for &i in skip {
        if let Some(s) = skipped.get_mut(i) {
            *s = true;
        }
    }
    let point = |(i, depth): (usize, &Option<FeatureDepth>)| {
        let z = f64::from(depth.filter(|_| !skipped[i])?.z);
        let kp = &frame.descriptors.descriptors[i].keypoint;
        let (x, y) = ((kp.x - k.cx) / k.fx, (kp.y - k.cy) / k.fy);
        Some((i, Point3::new(x * z, y * z, z)))
    };
    frame.depths.iter().enumerate().filter_map(point).collect()
}

/// Make `frame` a keyframe: link the tracked map points and add `new_points`
/// (camera coordinates, keyed by descriptor index) to the map. Returns the map
/// indices of the created points.
///
/// The points take over the depth of the frame, if it has any. Monocular
/// initialisation also passes points here, but those are triangulated in the
/// reference camera and their z is not a measurement: the scale is arbitrary,
/// and stamping it made local bundle adjustment pin that gauge.
/// Not used by any keyframe yet.
fn next_part(map: &WorldMap) -> usize {
    let parts = (0..map.keyframes.len()).map(|i| map.part_of(i) + 1);
    parts.max().unwrap_or(0)
}

fn add_keyframe(
    frame: &TrackingFrame<CpuStorage<u8>>,
    tracked: &MapTrack,
    new_points: Vec<(usize, Point3<f64>)>,
    map: &mut WorldMap,
) -> Vec<usize> {
    let kf_id = map.keyframes.len() as u64;
    // Keypoints taken from the descriptors so that keyframe indices are
    // descriptor indices.
    let keypoints = KeyPoints {
        keypoints: frame
            .descriptors
            .descriptors
            .iter()
            .map(|d| d.keypoint)
            .collect(),
    };
    let mut kf = KeyFrame::new(
        kf_id,
        keyframe_pose(&frame.pose),
        keypoints,
        frame.descriptors.clone(),
    );
    kf.part = tracked.part;
    kf.depths = Arc::new(frame.depths.clone());

    for (&mi, &qi) in tracked.map_indices.iter().zip(&tracked.query_indices) {
        let mut p = map.points[mi].write().unwrap_or_else(|p| p.into_inner());
        p.observations.push((kf_id, qi));
        kf.map_points[qi] = Some(p.id);
    }

    let c2w = frame.pose.inverse();
    let mut created = Vec::with_capacity(new_points.len());
    for (qi, p_cam) in new_points {
        let idx = map.points.len();
        let world = c2w.transform_point(&p_cam);
        let mut mp = MapPoint::new(
            idx as u64,
            world.cast::<f32>(),
            frame.descriptors.descriptors[qi].data.clone(),
        );
        mp.observations.push((kf_id, qi));
        if let Some(depth) = frame.depths.get(qi).copied().flatten() {
            mp.depth_m = Some(depth.z);
            mp.depth_weight = depth.weight;
        }
        map.add_point(mp);
        kf.map_points[qi] = Some(idx as u64);
        created.push(idx);
    }
    map.keyframes.push(Arc::new(RwLock::new(kf)));
    created
}

/// Why a monocular initialisation attempt failed, and whether the reference
/// frame should be replaced (it no longer sees the scene) or kept (the scene
/// is shared but parallax is still insufficient).
struct InitFailure {
    reason: String,
    replace: bool,
}

struct TwoViewInit {
    /// World (= reference camera) -> current camera. Baseline length 1.
    pose: Pose,
    /// (reference descriptor index, current descriptor index, world point).
    points: Vec<(usize, usize, Point3<f64>)>,
}

/// Two-view initialisation: match, relative pose, triangulation, and per-point
/// checks (positive depth in both views, reprojection error, triangulation angle).
/// There is no pose, and so no map, when the camera has only turned, or when the
/// matches are on one plane and do not tell which of its two motions is the right one.
fn two_view_init(
    device: &ComputeDevice,
    k: &CameraIntrinsics,
    reference: &TrackingFrame<CpuStorage<u8>>,
    frame: &TrackingFrame<CpuStorage<u8>>,
) -> Result<TwoViewInit, InitFailure> {
    let fail = |reason: String, replace: bool| InitFailure { reason, replace };
    if reference.descriptors.is_empty() || frame.descriptors.is_empty() {
        return Err(fail("no features to match".into(), true));
    }
    let query = descriptor_tensor(&frame.descriptors).map_err(|e| fail(e, true))?;
    let train = descriptor_tensor(&reference.descriptors).map_err(|e| fail(e, true))?;
    let matches = device
        .match_descriptors(&query, &train, 0.7)
        .map_err(|e| fail(e.to_string(), true))?;
    if matches.len() < MIN_INIT_MATCHES {
        return Err(fail(
            format!(
                "{} matches with the reference, need {}",
                matches.len(),
                MIN_INIT_MATCHES
            ),
            true,
        ));
    }

    let kp = |f: &TrackingFrame<CpuStorage<u8>>, i: i32| {
        let p = f.descriptors.descriptors[i as usize].keypoint;
        Point2::new(p.x, p.y)
    };
    let pts_ref: Vec<Point2<f64>> = matches
        .matches
        .iter()
        .map(|m| kp(reference, m.train_idx))
        .collect();
    let pts_cur: Vec<Point2<f64>> = matches
        .matches
        .iter()
        .map(|m| kp(frame, m.query_idx))
        .collect();

    let config = TwoViewConfig {
        min_inliers: MIN_INIT_POINTS,
        ..TwoViewConfig::default()
    };
    let geometry = estimate_two_view_geometry(&pts_ref, &pts_cur, k, k, &config)
        .map_err(|e| fail(format!("two-view geometry: {e}"), false))?
        .ok_or_else(|| {
            fail(
                format!("no motion explains {MIN_INIT_POINTS} of the matches"),
                false,
            )
        })?;
    if geometry.model == TwoViewModel::PureRotation {
        return Err(fail("the camera has only turned".into(), false));
    }
    let Some(pose) = geometry.pose else {
        return Err(fail(
            "the matches lie on a plane, which two motions explain".into(),
            false,
        ));
    };
    let idx: Vec<usize> = (0..pts_ref.len())
        .filter(|&i| geometry.inliers[i])
        .collect();
    let in_ref: Vec<Point2<f64>> = idx.iter().map(|&i| pts_ref[i]).collect();
    let in_cur: Vec<Point2<f64>> = idx.iter().map(|&i| pts_cur[i]).collect();

    let normalize = |p: &Point2<f64>| Point2::new((p.x - k.cx) / k.fx, (p.y - k.cy) / k.fy);
    let n_ref: Vec<Point2<f64>> = in_ref.iter().map(normalize).collect();
    let n_cur: Vec<Point2<f64>> = in_cur.iter().map(normalize).collect();
    let r = pose.rotation_matrix();
    let p1 = Matrix3x4::identity();
    let mut p2 = Matrix3x4::zeros();
    p2.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
    p2.fixed_view_mut::<3, 1>(0, 3).copy_from(&pose.translation);
    let tri = triangulate_points(&p1, &p2, &n_ref, &n_cur)
        .map_err(|e| fail(format!("triangulation: {e}"), false))?;

    let c2: Vector3<f64> = -(r.transpose() * pose.translation);
    let reproj = |pc: &Vector3<f64>, obs: &Point2<f64>| {
        let u = k.fx * pc.x / pc.z + k.cx;
        let v = k.fy * pc.y / pc.z + k.cy;
        ((u - obs.x).powi(2) + (v - obs.y).powi(2)).sqrt()
    };
    let mut points = Vec::new();
    let mut angles = Vec::new();
    for (j, x) in tri.iter().enumerate() {
        if !(x.x.is_finite() && x.y.is_finite() && x.z.is_finite()) {
            continue;
        }
        let x1 = x.coords;
        let x2 = r * x1 + pose.translation;
        if x1.z <= 0.0 || x2.z <= 0.0 {
            continue;
        }
        if reproj(&x1, &in_ref[j]) > 2.0 || reproj(&x2, &in_cur[j]) > 2.0 {
            continue;
        }
        let a = x1;
        let b = x1 - c2;
        let angle = (a.dot(&b) / (a.norm() * b.norm()))
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        if angle < 0.2 {
            continue;
        }
        let m = &matches.matches[idx[j]];
        points.push((m.train_idx as usize, m.query_idx as usize, *x));
        angles.push(angle);
    }
    if points.len() < MIN_INIT_POINTS {
        return Err(fail(
            format!(
                "{} points triangulated cleanly, need {}",
                points.len(),
                MIN_INIT_POINTS
            ),
            false,
        ));
    }
    angles.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = angles[angles.len() / 2];
    if median < MIN_INIT_PARALLAX_DEG {
        return Err(fail(
            format!(
                "insufficient parallax: median triangulation angle {median:.2} deg, need \
                 {MIN_INIT_PARALLAX_DEG} deg"
            ),
            false,
        ));
    }
    Ok(TwoViewInit { pose, points })
}

/// Insert the two initialisation keyframes and their triangulated points.
fn insert_two_view_map(
    reference: &TrackingFrame<CpuStorage<u8>>,
    frame: &TrackingFrame<CpuStorage<u8>>,
    init: &TwoViewInit,
    map: &mut WorldMap,
) -> Vec<usize> {
    let none = MapTrack {
        pose: reference.pose,
        information: Matrix6::zeros(),
        part: next_part(map),
        map_indices: Vec::new(),
        query_indices: Vec::new(),
    };
    // Points are in the camera frame of the reference keyframe.
    //
    // The descriptor matcher works query by query, so two current-frame
    // features can both name the same reference feature. A feature is one 3D
    // point and the reference keyframe has one slot per feature, so a second
    // landmark there could never be linked: its observation would point at a
    // slot naming the first. Keep the first correspondence for each reference
    // feature and drop the rest; the query feature of a dropped pair is then
    // simply not mapped by the initialisation.
    let mut taken = vec![false; reference.descriptors.descriptors.len()];
    let mut ref_points: Vec<(usize, Point3<f64>)> = Vec::with_capacity(init.points.len());
    let mut query_indices: Vec<usize> = Vec::with_capacity(init.points.len());
    for &(ri, qi, x) in &init.points {
        if taken.get(ri).copied().unwrap_or(true) {
            continue;
        }
        taken[ri] = true;
        ref_points.push((ri, x));
        query_indices.push(qi);
    }
    let created = add_keyframe(reference, &none, ref_points, map);
    // Current keyframe observes the same points.
    let tracked = MapTrack {
        pose: frame.pose,
        information: Matrix6::zeros(),
        part: none.part,
        map_indices: created.clone(),
        query_indices,
    };
    add_keyframe(frame, &tracked, Vec::new(), map);
    created
}

/// Apply a solved ICP increment to the relative transform and return the new
/// absolute (world -> camera) pose of the current frame.
///
/// `t_rel` is `T_prev · T_curr⁻¹` (current-camera coordinates -> previous-camera
/// coordinates), the transform the dense ICP kernel linearises. Factored out of
/// `refine_pose_with_icp` because that path needs a GPU, while the composition
/// is pure arithmetic that has to be testable everywhere.
pub(crate) fn apply_icp_increment(
    t_rel: &nalgebra::Matrix4<f64>,
    prev_pose: &Pose,
    translation: &nalgebra::Vector3<f64>,
    omega: &nalgebra::Vector3<f64>,
) -> Pose {
    // Create rotation matrix from axis-angle (small angle)
    let angle = omega.norm();
    let rot_update = if angle > 1e-6 {
        let axis = omega / angle;
        nalgebra::Rotation3::from_axis_angle(&nalgebra::Unit::new_normalize(axis), angle)
    } else {
        nalgebra::Rotation3::identity()
    };

    // The solver linearizes a LEFT increment on T_rel:
    //   T_rel' = exp(ξ̂) · T_rel,  ξ = [translation(3), omega(3)]
    // i.e. R ← ΔR·R and t ← ΔR·t + v. The increment matrix is therefore
    // exp(ξ̂) = [ΔR | v]: its translation is `v` alone. The `ΔR·t` term comes
    // out of the matrix product below. A previous revision also put `ΔR·t`
    // into the increment's translation, so it was added twice - a zero
    // update doubled the relative translation.
    let mut delta_mat = nalgebra::Matrix4::<f64>::identity();
    delta_mat
        .fixed_view_mut::<3, 3>(0, 0)
        .copy_from(&rot_update.into_inner());
    delta_mat
        .fixed_view_mut::<3, 1>(0, 3)
        .copy_from(translation);

    let t_rel_new = delta_mat * t_rel;

    // Write back the new absolute pose: T_curr' = (T_rel')⁻¹ · T_prev.
    let t_prev = prev_pose.matrix();
    let t_curr_new = t_rel_new.try_inverse().unwrap_or(*t_rel) * t_prev;
    Pose::new(
        t_curr_new.fixed_view::<3, 3>(0, 0).into_owned(),
        t_curr_new.fixed_view::<3, 1>(0, 3).into_owned(),
    )
}

#[cfg(test)]
mod icp_increment_tests {
    use super::*;
    use nalgebra::{Matrix4, UnitQuaternion, Vector3};

    fn max_abs(m: &Matrix4<f64>) -> f64 {
        m.iter().fold(0.0f64, |a, v| a.max(v.abs()))
    }

    fn poses() -> (Pose, Pose) {
        let prev = Pose::from_quat_translation(
            UnitQuaternion::from_euler_angles(0.1, -0.2, 0.05),
            Vector3::new(0.3, -0.1, 0.8),
        );
        let curr = Pose::from_quat_translation(
            UnitQuaternion::from_euler_angles(0.12, -0.17, 0.02),
            Vector3::new(0.5, 0.05, 0.6),
        );
        (prev, curr)
    }

    /// A zero ICP update must leave the pose exactly where it was.
    #[test]
    fn zero_increment_is_the_identity() {
        let (prev, curr) = poses();
        let t_rel = prev.matrix() * curr.inverse().matrix();
        let out = apply_icp_increment(&t_rel, &prev, &Vector3::zeros(), &Vector3::zeros());
        let err = max_abs(&(out.matrix() - curr.matrix()));
        assert!(
            err < 1e-12,
            "zero ICP increment moved the pose by {err:.6}: expected {:?}, got {:?}",
            curr.translation,
            out.translation
        );
    }

    /// A non-zero increment must be applied exactly as the left update
    /// `T_rel' = [ΔR | v] · T_rel` that the solver linearises.
    #[test]
    fn nonzero_increment_is_a_left_update_on_t_rel() {
        let (prev, curr) = poses();
        let t_rel = prev.matrix() * curr.inverse().matrix();
        let v = Vector3::new(0.01, -0.02, 0.005);
        let w = Vector3::new(0.003, 0.002, -0.004);
        let out = apply_icp_increment(&t_rel, &prev, &v, &w);

        let rot = nalgebra::Rotation3::from_scaled_axis(w);
        let mut delta = Matrix4::identity();
        delta.fixed_view_mut::<3, 3>(0, 0).copy_from(rot.matrix());
        delta.fixed_view_mut::<3, 1>(0, 3).copy_from(&v);
        let expected = (delta * t_rel).try_inverse().unwrap() * prev.matrix();
        let err = max_abs(&(out.matrix() - expected));
        assert!(err < 1e-12, "left update mismatch {err:.3e}");
    }
}

/// Pick the [`ComputeDevice`] the tracker should run on, given where the input
/// tensor's storage actually lives.
///
/// # Why this exists
///
/// `ResourceGroup::device()` resolves whatever device the group is *bound* to.
/// That has nothing to do with where the caller's tensor is stored, and the two
/// can disagree in the most common configuration there is.
///
/// `ResourceGroup::device` -> `get_device_by_id` -> `GpuContext::global()`, and
/// `GLOBAL_CONTEXT` is a process-wide `OnceLock`. Any other code in the same
/// process that initialises it - `cv_runtime::registry()` does, and so does
/// nearly every GPU test in the workspace - makes `global()` succeed *for
/// everyone*. So on a machine with a GPU:
///
/// * a `CpuStorage` image (what `Tensor::from_vec` produces, what `Slam`
///   hands to the tracker, what every image decoder produces) reached
///   `ComputeDevice::Gpu`, and
/// * `GpuContext::match_descriptors` rejects `CpuStorage` outright, so every
///   frame failed with `Invalid input: GpuContext requires GpuStorage tensors`.
///
/// Because the context is global, that made the tracker **order-dependent**:
/// whether it saw a GPU depended on which tests happened to run first in the
/// process, which is why the same test passed under `cargo nextest` (one binary
/// per process) and failed under `cargo test` on the first run but not later
/// ones.
///
/// # Why the CPU storage selects the CPU device, rather than being uploaded
///
/// Uploading (`to_gpu`) is the other option and it is the tempting one, because
/// the group's device is presumably what the caller asked to use. It is
/// rejected here for three reasons:
///
/// 1. **The tracker needs the pixels back on the host regardless.** One line
///    after detection, `convert_to_cpu` downloads the frame anyway, to hold in
///    `TrackingFrame::image` for frame-to-frame matching. So an upload here is
///    not avoided, only reordered - and is paid on *every* frame.
/// 2. **The hot kernel is not the GPU's.** The tracker always builds both
///    descriptor tensors with `Tensor::from_vec`, i.e. on the host: the query set
///    from the detector's output, and the map set from `WorldMap`'s cached
///    CPU buffer. Those are always `CpuStorage`, so the GPU matcher can never be
///    used without uploading *both* per frame. Accelerating that is a real
///    optimisation and a real API change; it is not a decision to make silently
///    inside a storage-dispatch branch.
/// 3. **It changes behaviour for every caller.** Choosing "upload" means a
///    caller who passes CPU tensors silently gets GPU semantics (extra
///    transfers, GPU-allocator pressure, different rounding in the detector),
///    and on a machine where the GPU is contended or the upload fails partway the
///    frame fails for a reason unrelated to tracking.
///
/// The alternative, if acceleration is ever wanted: keep the device selection
/// here but add an explicit, opt-in upload of *both* descriptor tensors plus the
/// image, fall back to the CPU matcher when either upload fails, and measure that
/// GPU matching actually beats the CPU one for realistic map sizes first. That is
/// a deliberate perf change with a fallback, not a default.
///
/// GPU-resident input still takes the GPU path: the choice follows the data.
fn device_for_u8_tensor<S: Storage<u8> + 'static>(
    image: &Tensor<u8, S>,
    group: &ResourceGroup,
) -> Result<ComputeDevice<'static>, String> {
    use cv_core::storage::CpuStorage;
    use cv_hal::storage::GpuStorage;

    if image
        .storage
        .as_any()
        .downcast_ref::<GpuStorage<u8>>()
        .is_some()
    {
        return group
            .device()
            .map_err(|e| format!("Failed to get compute device: {}", e));
    }

    // CPU-resident data: the kernels below read host slices directly, so the CPU
    // device is both the correct and the cheaper choice. This is also what makes
    // the tracker independent of `GLOBAL_CONTEXT`, and therefore order
    // independent.
    if image
        .storage
        .as_any()
        .downcast_ref::<CpuStorage<u8>>()
        .is_some()
    {
        return cpu_device();
    }

    Err(format!(
        "Unsupported storage type for tracking: {}",
        image.storage.data_type_name()
    ))
}

/// The process-wide CPU compute device.
///
/// `ComputeDevice::Cpu` borrows a `&'a CpuBackend` that has to outlive the
/// returned device, so the backend is kept in a `static` for the same reason
/// `cv_hal::compute` keeps its own in a `OnceLock`.
fn cpu_device() -> Result<ComputeDevice<'static>, String> {
    use std::sync::OnceLock;
    static CPU_BACKEND: OnceLock<CpuBackend> = OnceLock::new();
    if let Some(b) = CPU_BACKEND.get() {
        return Ok(ComputeDevice::Cpu(b));
    }
    let created = CpuBackend::new().ok_or_else(|| "CPU backend unavailable".to_string())?;
    let _ = CPU_BACKEND.set(created);
    // `set` only fails if another thread won the race, in which case the
    // winner's backend is equally valid - use whichever one is installed.
    let backend = CPU_BACKEND
        .get()
        .expect("set above, or another thread set it first");
    Ok(ComputeDevice::Cpu(backend))
}

fn convert_to_cpu<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
    device: &ComputeDevice,
    tensor: &Tensor<u8, S>,
) -> std::result::Result<Tensor<u8, cv_core::storage::CpuStorage<u8>>, String> {
    use cv_core::storage::CpuStorage;
    use cv_hal::storage::GpuStorage;
    use cv_hal::tensor_ext::TensorToCpu;

    if let Some(gpu_storage) = tensor.storage.as_any().downcast_ref::<GpuStorage<u8>>() {
        let input_gpu = Tensor {
            storage: gpu_storage.clone(),
            shape: tensor.shape,
            dtype: tensor.dtype,
            _phantom: std::marker::PhantomData,
        };
        let gpu_ctx = match device {
            ComputeDevice::Gpu(g) => g,
            _ => return Err("GpuStorage requires GPU context".into()),
        };
        input_gpu
            .to_cpu_ctx(gpu_ctx)
            .map_err(|e| format!("GPU download failed: {}", e))
    } else if let Some(cpu_storage) = tensor.storage.as_any().downcast_ref::<CpuStorage<u8>>() {
        let input_cpu = Tensor {
            storage: cpu_storage.clone(),
            shape: tensor.shape,
            dtype: tensor.dtype,
            _phantom: std::marker::PhantomData,
        };
        Ok(input_cpu.clone())
    } else {
        Err("Unsupported storage type".into())
    }
}

#[cfg(test)]
mod two_view_map_tests {
    use super::*;
    use cv_core::{Descriptor, KeyPoint};
    use nalgebra::{Point3, UnitQuaternion};

    fn frame(descriptors: &[(f64, f64, u8)]) -> TrackingFrame<CpuStorage<u8>> {
        let mut descs = Descriptors::new();
        for &(x, y, byte) in descriptors {
            descs.push(Descriptor::new(vec![byte; 32], KeyPoint::new(x, y)));
        }
        let keypoints = KeyPoints {
            keypoints: descs.descriptors.iter().map(|d| d.keypoint).collect(),
        };
        TrackingFrame {
            image: Tensor::from_vec(vec![0u8; 4 * 4], cv_core::TensorShape::new(1, 4, 4))
                .expect("image tensor"),
            keypoints,
            descriptors: descs,
            depths: Vec::new(),
            pose: Pose::default(),
        }
    }

    /// Every observation a point lists must be named by that keyframe's own
    /// slot for the feature. This is the two-sided link the map maintenance
    /// (fusion, culling) walks from either direction.
    fn assert_links(map: &WorldMap) {
        for (i, point) in map.points.iter().enumerate() {
            let point = point.read().unwrap_or_else(|e| e.into_inner());
            assert_eq!(point.id, i as u64, "point {i} has a stale id");
            for &(kf_id, kp_idx) in &point.observations {
                let kf = map.keyframes[kf_id as usize]
                    .read()
                    .unwrap_or_else(|e| e.into_inner());
                assert_eq!(
                    kf.map_points[kp_idx],
                    Some(i as u64),
                    "point {i} lists observation (keyframe {kf_id}, feature {kp_idx}), but \
                     that keyframe slot names {:?}",
                    kf.map_points[kp_idx]
                );
            }
        }
    }

    /// The map keeps the unit that its first depth image tells, so few points that agree only
    /// roughly are not asked. As many as this one image has are.
    #[test]
    fn the_unit_is_told_by_enough_points_only() {
        const METRES: f64 = 3.0;
        // Points 2 units away whose measured depths are up to 17% off, evenly spread.
        let unit = |n: usize| {
            let mut map = WorldMap::new();
            let mut frame = frame(&vec![(0.0, 0.0, 0); n]);
            for i in 0..n {
                let off = 0.17 * ((2 * i + 1) as f64 / n as f64 - 1.0);
                map.add_point(MapPoint::new(
                    i as u64,
                    Point3::new(0.0, 0.0, 2.0),
                    vec![0; 32],
                ));
                frame.depths.push(Some(FeatureDepth {
                    z: (2.0 * METRES * off.exp()) as f32,
                    weight: 1.0,
                }));
            }
            let tracked = MapTrack {
                pose: Pose::identity(),
                information: Matrix6::zeros(),
                part: 0,
                map_indices: (0..n).collect(),
                query_indices: (0..n).collect(),
            };
            metres_per_unit(&frame, &tracked, &map)
        };
        // The logarithms have a standard deviation of 0.126 by their median distance from
        // the median, so the median of n has an error of 1.25 * 0.126 / sqrt(n).
        assert_eq!(unit(12), None);
        assert_eq!(unit(55), None);
        let found = unit(70).expect("1.9%");
        assert!((found / METRES - 1.0).abs() < 0.02, "{found}");
    }

    /// One reference feature can only be one landmark.
    ///
    /// The descriptor matcher works query by query: two current-frame
    /// descriptors whose best match is the same reference descriptor both come
    /// back as matches. `two_view_init` keeps every inlier pair, so
    /// `TwoViewInit::points` can name the same reference feature twice. The
    /// reference keyframe has one slot per feature, so inserting both puts a
    /// second landmark in the map that the keyframe cannot link: its
    /// observation points at a slot naming the other point.
    #[test]
    fn two_matches_to_one_reference_feature_make_one_landmark() {
        let reference = frame(&[(50.0, 50.0, 7), (60.0, 50.0, 9)]);
        let current = frame(&[(50.0, 50.0, 7), (51.0, 50.0, 7)]);
        let init = TwoViewInit {
            pose: Pose::identity(),
            // Two correspondences claim reference feature 0; they differ only
            // in which current-frame feature they were triangulated with.
            points: vec![
                (0, 0, Point3::new(0.0, 0.0, 5.0)),
                (0, 1, Point3::new(0.10, 0.0, 5.0)),
            ],
        };
        let mut map = WorldMap::new();
        let created = insert_two_view_map(&reference, &current, &init, &mut map);

        assert_eq!(
            map.points.len(),
            1,
            "one reference feature must produce one map point, got {} (created {created:?})",
            map.points.len()
        );
        assert_eq!(created.len(), map.points.len());
        assert_eq!(
            map.keyframes[0]
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .map_points
                .iter()
                .filter(|s| s.is_some())
                .count(),
            1,
            "the reference keyframe must link its feature to exactly one point"
        );
        assert_links(&map);
    }

    /// The initialisation from `points` seen from the origin and from a camera that
    /// turned by `turn` and went to `centre`, with half a pixel of noise. Each point has
    /// its own descriptor.
    fn init_from(
        points: &[Vector3<f64>],
        turn: Vector3<f64>,
        centre: Vector3<f64>,
    ) -> (Pose, Result<TwoViewInit, InitFailure>) {
        let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let r = UnitQuaternion::from_scaled_axis(turn);
        let pose = Pose::from_quat_translation(r, -(r * centre));
        let mut state = 1u64;
        let mut random = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 33
        };
        let descriptors: Vec<Vec<u8>> = (0..points.len())
            .map(|_| (0..32).map(|_| random() as u8).collect())
            .collect();
        let mut seen_from = |pose: &Pose| {
            let mut frame = frame(&[]);
            for (x, data) in points.iter().zip(&descriptors) {
                let c = pose.rotation * x + pose.translation;
                let mut noise = || {
                    (0..12)
                        .map(|_| random() as f64 / 2f64.powi(31))
                        .sum::<f64>()
                };
                let (du, dv) = (0.5 * (noise() - 6.0), 0.5 * (noise() - 6.0));
                let at = KeyPoint::new(k.fx * c.x / c.z + k.cx + du, k.fy * c.y / c.z + k.cy + dv);
                frame.descriptors.push(Descriptor::new(data.clone(), at));
            }
            frame
        };
        let (reference, current) = (seen_from(&Pose::identity()), seen_from(&pose));
        let device = cpu_device().expect("a CPU");
        (pose, two_view_init(&device, &k, &reference, &current))
    }

    /// `n` points on a slanted wall three metres away.
    fn wall(n: usize) -> Vec<Vector3<f64>> {
        let place = |i: usize, step: f64| (i as f64 * step) % 1.0 - 0.5;
        (0..n)
            .map(|i| {
                let (x, y) = (3.0 * place(i, 0.618_034), 2.2 * place(i, 0.754_878));
                Vector3::new(x, y, 3.0 + 0.4 * x)
            })
            .collect()
    }

    /// The motion of a camera in front of a wall comes out right, or not at all: the
    /// wall alone has a second one.
    #[test]
    fn a_map_does_not_start_with_the_wrong_motion_of_a_wall() {
        let mut started = 0;
        for i in 0..12 {
            let angle = i as f64 * std::f64::consts::TAU / 12.0;
            let mut points = wall(150);
            // On every other one there is something in front of the wall.
            if i % 2 == 0 {
                points.extend(wall(20).iter().map(|x| x * 0.7));
            }
            let (truth, init) = init_from(
                &points,
                Vector3::new(0.02, -0.06, 0.01),
                0.4 * Vector3::new(angle.cos(), angle.sin(), 0.2),
            );
            let Ok(init) = init else {
                continue;
            };
            started += 1;
            let off = init.pose.translation.angle(&truth.translation).to_degrees();
            assert!(off < 10.0, "{i}: the direction is {off:.1} degrees off");
        }
        assert!(started >= 6, "{started} of 12 started");
    }

    #[test]
    fn a_map_does_not_start_from_a_turn() {
        for i in 0..6 {
            let points: Vec<_> = wall(200)
                .iter()
                .enumerate()
                .map(|(j, x)| x * (0.5 + (j as f64 * 0.37) % 1.0))
                .collect();
            let turn = Vector3::new(0.02 * i as f64, 0.1, 0.0);
            let (_, init) = init_from(&points, turn, Vector3::zeros());
            assert!(
                init.is_err(),
                "{i}: a map from a camera that has only turned"
            );
        }
    }
}

#[cfg(test)]
mod prediction_tests {
    use super::*;
    use cv_core::{Descriptor, KeyPoint};

    /// A map, and what a frame at `truth` sees of it, tracked by a camera that stood still
    /// at the origin.
    struct Scene {
        /// State of a xorshift generator.
        random: u64,
        k: CameraIntrinsics,
        map: WorldMap,
        seen: Descriptors,
        depths: Vec<Option<FeatureDepth>>,
    }

    impl Scene {
        fn new() -> Self {
            Self {
                random: 7,
                k: CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480),
                map: WorldMap::new(),
                seen: Descriptors::new(),
                depths: Vec::new(),
            }
        }

        fn bits(&mut self) -> u64 {
            self.random ^= self.random << 13;
            self.random ^= self.random >> 7;
            self.random ^= self.random << 17;
            self.random
        }

        /// Between -1 and 1.
        fn number(&mut self) -> f64 {
            (self.bits() >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        }

        /// `n` map points that the frame sees where a camera at `pose` would, moved by up
        /// to `scatter` pixels.
        fn add(&mut self, n: usize, pose: &Pose, scatter: f64) {
            for _ in 0..n {
                let z = 2.0 + self.number();
                let at = Vector3::new(z * 0.5 * self.number(), z * 0.35 * self.number(), z);
                let descriptor: Vec<u8> = (0..4).flat_map(|_| self.bits().to_le_bytes()).collect();
                let uv = local_map::project(&self.k, pose, &at).expect("in front");
                let (dx, dy) = (scatter * self.number(), scatter * self.number());
                let seen = KeyPoint::new(uv.x + dx, uv.y + dy);
                self.seen.push(Descriptor::new(descriptor.clone(), seen));
                let z = (pose.rotation * at + pose.translation).z as f32;
                self.depths.push(Some(FeatureDepth { z, weight: 0.04 }));
                let id = self.map.points.len() as u64;
                let point = MapPoint::new(id, at.cast::<f32>().into(), descriptor);
                self.map.points.push(Arc::new(RwLock::new(point)));
            }
        }

        /// `last`: the points the last frame was tracked with.
        fn track(mut self, last: std::ops::Range<usize>) -> Result<MapTrack, String> {
            let group = ResourceGroup::new(
                "prediction",
                cv_hal::DeviceId(0),
                1,
                None,
                cv_runtime::orchestrator::GroupPolicy::default(),
            )
            .expect("resource group");
            let mut tracker = Tracker::new(Arc::new(group), self.k);
            let frame = |descriptors: Descriptors, depths| TrackingFrame {
                image: Tensor::from_vec(vec![0u8; 16], cv_core::TensorShape::new(1, 4, 4))
                    .expect("image tensor"),
                keypoints: KeyPoints {
                    keypoints: descriptors.descriptors.iter().map(|d| d.keypoint).collect(),
                },
                descriptors,
                depths,
                pose: Pose::identity(),
            };
            tracker.state = TrackingState::Tracking;
            tracker.current_frame = Some(frame(Descriptors::new(), Vec::new()));
            tracker.velocity = Some(Pose::identity());
            tracker.tracked_points = self.map.points[last].to_vec();
            let device = cpu_device()?;
            tracker.track_against_map(&device, &frame(self.seen, self.depths), &mut self.map)
        }
    }

    fn pose(yaw_deg: f64, x: f64) -> Pose {
        let turn = nalgebra::Rotation3::from_euler_angles(0.0, yaw_deg.to_radians(), 0.0);
        Pose::new(*turn.matrix(), Vector3::new(x, 0.0, 0.0))
    }

    fn assert_near(found: &Pose, truth: &Pose) {
        let off = found.compose(&truth.inverse());
        let (metres, degrees) = (off.translation.norm(), off.rotation.angle().to_degrees());
        assert!(
            metres < 0.005 && degrees < 0.1,
            "{metres:.3} m and {degrees:.2} degrees off"
        );
    }

    /// The camera turned by 45 pixels. Nothing right is within 20 pixels of the
    /// prediction, but 20 wrong matches there agree with each other.
    #[test]
    fn a_few_matches_that_agree_near_the_prediction_do_not_hide_a_fast_turn() {
        let truth = pose(5.0, 0.02);
        let mut scene = Scene::new();
        scene.add(80, &truth, 0.0);
        scene.add(20, &pose(0.5, 0.0), 0.0);
        scene.add(50, &Pose::identity(), 14.0);
        let tracked = scene.track(80..150).expect("tracked");
        assert_near(&tracked.pose, &truth);
        assert!(tracked.map_indices.len() >= 80);
    }

    /// The points of the last frame agree with a pose far from the prediction, all of
    /// them. `near` points agree with a pose near it, but they are few of the matches
    /// there.
    fn track_between(near: usize, far: usize, depth: bool) -> MapTrack {
        let mut scene = Scene::new();
        scene.add(near, &pose(0.5, 0.01), 0.0);
        scene.add(far, &pose(5.0, 0.0), 0.0);
        scene.add(2 * near, &Pose::identity(), 14.0);
        if !depth {
            scene.depths.clear();
        }
        scene.track(near..near + far).expect("tracked")
    }

    #[test]
    fn a_weak_pose_near_the_prediction_is_kept_if_no_other_sees_more() {
        for depth in [false, true] {
            assert_near(&track_between(40, 25, depth).pose, &pose(0.5, 0.01));
        }
    }

    /// The camera was shaken: 40 degrees in one frame. It sees 18 points, each of which has
    /// a twin behind the camera, so the search in the whole map cannot tell them apart.
    #[test]
    fn a_pose_with_enough_points_beats_none_however_surprising_it_is() {
        for depth in [false, true] {
            let truth = pose(40.0, 0.0);
            let mut scene = Scene::new();
            scene.add(18, &truth, 0.0);
            for i in 0..18 {
                let twin = scene.map.points[i]
                    .read()
                    .expect("point")
                    .descriptor
                    .clone();
                let behind = Point3::new(0.0, 0.0, -5.0);
                let twin = MapPoint::new(18 + i as u64, behind, twin);
                scene.map.points.push(Arc::new(RwLock::new(twin)));
            }
            if !depth {
                scene.depths.clear();
            }
            assert_near(&scene.track(0..18).expect("tracked").pose, &truth);
        }
    }

    /// Without depth the motion so far does not count, and a tenth more is enough.
    #[test]
    fn a_pose_far_from_the_prediction_must_see_clearly_more_with_depth() {
        assert_near(&track_between(40, 44, true).pose, &pose(0.5, 0.01));
        assert_near(&track_between(40, 44, false).pose, &pose(5.0, 0.0));
        for depth in [false, true] {
            assert_near(&track_between(40, 60, depth).pose, &pose(5.0, 0.0));
        }
    }
}
