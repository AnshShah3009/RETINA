#![forbid(unsafe_code)]
pub(crate) mod depth_refine;
pub(crate) mod inertial;
pub mod local_ba;
pub(crate) mod local_map;
pub mod loop_closure;
pub mod mapping;
pub mod pose_graph;
pub(crate) mod stereo;
pub mod tracking;
pub mod types;

pub use cv_video::kalman;
pub use cv_video::kalman::{
    DynamicKalmanFilter, ExtendedKalmanFilter, KalmanFilter, KalmanFilterState,
};
pub use inertial::{ImuRig, InertialState};
pub use loop_closure::{LoopCloser, LoopClosure};
pub use stereo::StereoRig;
pub use types::{KeyFrame, Lens, MapPoint, WorldMap};

use crate::tracking::Tracker;
use cv_core::{CameraIntrinsics, Pose, Tensor, storage::CpuStorage};
use cv_optimize::imu::ImuReading;
use std::sync::{Arc, RwLock, RwLockReadGuard, Weak};

/// Frames without a pose after which [`Slam`] starts another part of the map: a third
/// of a second. A blurred turn is over by then.
const RESTART_AFTER: usize = 10;

/// Tracking, mapping and loop closure in one: feed it frames, and it returns
/// the pose of each and keeps the map.
///
/// When the camera comes back to a place it has mapped, the drift since then is
/// taken out of the map and out of the pose that is returned. Earlier poses are
/// not sent again: [`Slam::trajectory`] has all of them as the map now has them,
/// and [`LoopCloser::closures`] tells what has been closed.
///
/// A camera that loses its way for more than a moment goes on in a new part of the
/// map, which is joined to the old one as soon as it sees a place of that again.
/// Until then their positions have nothing to do with each other: see
/// [`Place::part`] and [`Tracker::restart_after`].
pub struct Slam {
    pub map: WorldMap,
    pub tracker: Tracker,
    pub intrinsics: CameraIntrinsics,
    /// `None` turns loop closure off. Then clear
    /// [`Tracker::track_local_map`] too, so that a returning camera at least
    /// finds the old points by their projection.
    pub loop_closer: Option<LoopCloser>,
    /// Look for loops and close them on other threads, so that no frame waits for it. The
    /// map is corrected some frames after the one that came back, always the same number
    /// for the same images. On by default. Off, a loop is closed before the frame that
    /// completes it returns, which can take seconds in a large map without depth.
    pub loops_in_background: bool,
    /// Every frame so far, `None` if it got no pose.
    frames: Vec<Option<FramePlace>>,
}

/// Where a frame of [`Slam::trajectory`] was.
#[derive(Debug, Clone, Copy)]
pub struct Place {
    pub world_to_camera: Pose,
    /// Poses can only be compared if they are in the same part of the map, see
    /// [`WorldMap`]. It is 0 throughout if the camera was never lost for long.
    pub part: usize,
}

/// Where a frame was, seen from a keyframe of the same place. The keyframe
/// moves when the map is adjusted, and takes the frame along.
struct FramePlace {
    keyframe: Weak<RwLock<KeyFrame>>,
    /// Keyframe camera to frame camera, in the unit of length that the map had around
    /// the keyframe when that was made, see [`KeyFrame::scale`].
    from_keyframe: Pose,
}

impl FramePlace {
    fn new(keyframe: &Arc<RwLock<KeyFrame>>, world_to_camera: &Pose) -> Self {
        let kf = read(keyframe);
        let origin = local_map::keyframe_world_to_camera(&kf.pose);
        let mut from_keyframe = world_to_camera.compose(&origin.inverse());
        from_keyframe.translation /= kf.scale;
        Self {
            keyframe: Arc::downgrade(keyframe),
            from_keyframe,
        }
    }

    /// Where it is in the map as it is now, `None` if its keyframe is gone.
    fn now(&self) -> Option<Place> {
        let kf = self.keyframe.upgrade()?;
        let kf = read(&kf);
        let mut from_keyframe = self.from_keyframe;
        from_keyframe.translation *= kf.scale;
        Some(Place {
            world_to_camera: from_keyframe.compose(&local_map::keyframe_world_to_camera(&kf.pose)),
            part: kf.part,
        })
    }
}

fn read(keyframe: &RwLock<KeyFrame>) -> RwLockReadGuard<'_, KeyFrame> {
    keyframe.read().unwrap_or_else(|e| e.into_inner())
}

impl Slam {
    pub fn new(
        group: std::sync::Arc<cv_runtime::ResourceGroup>,
        intrinsics: CameraIntrinsics,
    ) -> Self {
        let mut tracker = Tracker::new(group, intrinsics);
        tracker.track_local_map = true;
        tracker.restart_after = Some(RESTART_AFTER);
        Self {
            map: WorldMap::default(),
            tracker,
            intrinsics,
            loop_closer: Some(LoopCloser::new()),
            loops_in_background: true,
            frames: Vec::new(),
        }
    }

    /// Use an IMU that is fixed to the camera, from the next frame on. Before each frame,
    /// [`Slam::feed_imu`] takes what it measured.
    ///
    /// It predicts where the camera goes, so a fast turn or a moment without a view is
    /// survived more often. After two seconds or more of motion with changing speed the map of
    /// a single camera gets the metre as its unit of length: then the poses so far move, see
    /// [`Slam::trajectory`], and [`Slam::inertial_state`] is no longer `None`.
    ///
    /// ```
    /// use cv_core::{CameraIntrinsics, Pose};
    /// use cv_optimize::imu::{ImuNoise, ImuReading};
    /// use cv_runtime::orchestrator::{GroupPolicy, ResourceGroup};
    /// use cv_slam::{ImuRig, Slam};
    ///
    /// let group = ResourceGroup::new("slam", cv_hal::DeviceId(0), 1, None, GroupPolicy::default())?;
    /// let intrinsics = CameraIntrinsics::new(300.0, 300.0, 160.0, 120.0, 320, 240);
    /// let mut slam = Slam::new(group.into(), intrinsics);
    /// // From a calibration, and from the data sheet.
    /// slam.set_imu(ImuRig::new(Pose::identity(), ImuNoise::default()));
    ///
    /// let frames: Vec<(f64, image::GrayImage, Vec<ImuReading>)> = Vec::new(); // from the sensors
    /// for (time, image, readings) in &frames {
    ///     slam.feed_imu(readings, *time)?;
    ///     if slam.process_image(image).is_ok() {
    ///         if let Some(state) = slam.inertial_state() {
    ///             println!("{:.2} m/s", state.velocity.norm());
    ///         }
    ///     }
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn set_imu(&mut self, rig: ImuRig) {
        self.tracker.inertial = Some(inertial::Inertial::new(rig));
    }

    /// What the IMU measured up to the next frame, which is taken at `time` in seconds, on
    /// the same clock.
    ///
    /// The readings have to go on from those before, and reach to `time`; the last one may
    /// be later. Some may be given twice. A frame for which this is not called interrupts the
    /// chain of measurements, and the speeds are found anew after it.
    ///
    /// # Errors
    /// Without [`Slam::set_imu`], if the readings are not finite or not in order of time, or
    /// if `time` is not later than that of the last frame.
    pub fn feed_imu(&mut self, readings: &[ImuReading], time: f64) -> Result<(), String> {
        let inertial = self.tracker.inertial.as_mut();
        inertial
            .ok_or("call Slam::set_imu before feed_imu")?
            .feed(readings, time)
    }

    /// Pose, speed, biases and gravity at the last frame, in metres and seconds. `None` until
    /// there was enough motion to find them.
    ///
    /// For up to two seconds without a pose from the images, this goes on with the IMU alone.
    pub fn inertial_state(&self) -> Option<InertialState> {
        self.tracker.inertial.as_ref()?.state()
    }

    /// Where every frame so far was, in order, with all that has been learned
    /// since: the adjustment of the keyframes and the loops closed after it. A
    /// frame without a pose is `None`, and so are the frames of a map that has been
    /// cleared.
    ///
    /// The poses returned at the time are what a robot can act on; this is the
    /// better record of the path, and what trajectory benchmarks score. After the last
    /// frame, call [`Slam::finish`] first: a loop may still be closing.
    pub fn trajectory(&self) -> Vec<Option<Place>> {
        let place = |frame: &Option<FramePlace>| frame.as_ref().and_then(FramePlace::now);
        self.frames.iter().map(place).collect()
    }

    /// Wait for the work in the background and take it over into the map. Without it,
    /// the last loops may be missing. More frames can follow.
    pub fn finish(&mut self) {
        let Some(closer) = &mut self.loop_closer else {
            return;
        };
        if self.loops_in_background {
            closer.finish(&mut self.tracker, &mut self.map);
        } else {
            // It may have been turned off a moment ago.
            closer.wait(&mut self.tracker, &mut self.map);
        }
    }

    /// Correct the map before the next frame if a loop has been closed in the background.
    fn start_frame(&mut self) {
        let Some(closer) = &mut self.loop_closer else {
            return;
        };
        if self.loops_in_background {
            closer.step(&mut self.tracker, &mut self.map);
        } else {
            // One that is still there from before the background was turned off.
            closer.wait(&mut self.tracker, &mut self.map);
        }
    }

    /// Close a loop if there is one, and note where the frame was.
    fn finish_frame(
        &mut self,
        tracked: Result<(Pose, Vec<usize>), String>,
    ) -> Result<(Pose, Vec<usize>), String> {
        let tracked = tracked.map(|tracked| self.close_loop(tracked));
        let place = tracked.as_ref().ok().and_then(|(pose, _)| {
            let keyframe = self.map.keyframes.get(self.tracker.keyframe)?;
            Some(FramePlace::new(keyframe, pose))
        });
        self.frames.push(place);
        // Clear pooled buffers to avoid accumulation
        cv_hal::buffer_utils::global_pool().clear();
        tracked
    }

    /// Look for a loop if the frame became a keyframe, and correct the pose
    /// and the tracked points of the frame if one was closed.
    fn close_loop(&mut self, tracked: (Pose, Vec<usize>)) -> (Pose, Vec<usize>) {
        let Some(closer) = &mut self.loop_closer else {
            return tracked;
        };
        if self.loops_in_background {
            closer.start(&self.tracker, &self.map);
            return tracked;
        }
        let (pose, indices) = tracked;
        // Closing merges points and renumbers the rest; the features they were
        // tracked by stay.
        let features = self.map.keyframes.last().map(|kf| {
            let kf = kf.read().unwrap_or_else(|e| e.into_inner());
            let seen: std::collections::HashSet<u64> = indices.iter().map(|i| *i as u64).collect();
            let hit = |p: &Option<u64>| p.is_some_and(|p| seen.contains(&p));
            (0..kf.map_points.len())
                .filter(|&f| hit(&kf.map_points[f]))
                .collect::<Vec<_>>()
        });
        let Some(closure) = closer.process_keyframe(&mut self.tracker, &mut self.map) else {
            return (pose, indices);
        };
        let kf = self.map.keyframes[closure.keyframe as usize]
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let indices = features
            .unwrap_or_default()
            .into_iter()
            .filter_map(|f| kf.map_points[f].map(|p| p as usize))
            .collect();
        (closure.correct(&pose), indices)
    }

    /// Track one monocular frame. See [`Tracker::process_frame`]: the first
    /// frame returns `Err` while it is held as the initialisation reference;
    /// the map is built from a later frame with enough parallax.
    pub fn process_image(
        &mut self,
        image: &image::GrayImage,
    ) -> Result<(Pose, Vec<usize>), String> {
        let shape = cv_core::TensorShape::new(1, image.height() as usize, image.width() as usize);
        let tensor: Tensor<u8, CpuStorage<u8>> =
            Tensor::from_vec(image.to_vec(), shape).map_err(|e| e.to_string())?;

        // Front-end tracking
        self.start_frame();
        let res = self.tracker.process_frame(&tensor, &mut self.map);
        self.finish_frame(res)
    }

    /// Track one RGB-D frame. `depth` is row-major metric depth (camera z),
    /// one value per pixel of `image`; non-finite or non-positive values are
    /// missing. The first frame bootstraps the map. See
    /// [`Tracker::process_frame_with_depth`].
    pub fn process_image_with_depth(
        &mut self,
        image: &image::GrayImage,
        depth: &[f32],
    ) -> Result<(Pose, Vec<usize>), String> {
        let (h, w) = (image.height() as usize, image.width() as usize);
        if depth.len() != h * w {
            return Err(format!(
                "depth has {} values, the {w}x{h} image needs {}",
                depth.len(),
                h * w
            ));
        }
        let shape = cv_core::TensorShape::new(1, h, w);
        let tensor: Tensor<u8, CpuStorage<u8>> =
            Tensor::from_vec(image.to_vec(), shape).map_err(|e| e.to_string())?;
        let depth: Tensor<f32, CpuStorage<f32>> =
            Tensor::from_vec(depth.to_vec(), shape).map_err(|e| e.to_string())?;

        self.start_frame();
        let res = self
            .tracker
            .process_frame_with_depth(&tensor, &depth, &mut self.map);
        self.finish_frame(res)
    }

    /// Track one rectified stereo pair. The first one bootstraps a metric map.
    /// See [`Tracker::process_stereo_frame`].
    pub fn process_stereo_images(
        &mut self,
        left: &image::GrayImage,
        right: &image::GrayImage,
        rig: &StereoRig,
    ) -> Result<(Pose, Vec<usize>), String> {
        let tensor = |image: &image::GrayImage| -> Result<Tensor<u8, CpuStorage<u8>>, String> {
            let (h, w) = (image.height() as usize, image.width() as usize);
            Tensor::from_vec(image.to_vec(), cv_core::TensorShape::new(1, h, w))
                .map_err(|e| e.to_string())
        };
        let (left, right) = (tensor(left)?, tensor(right)?);
        self.start_frame();
        let res = self
            .tracker
            .process_stereo_frame(&left, &right, rig, &mut self.map);
        self.finish_frame(res)
    }
}
