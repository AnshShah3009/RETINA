//! An IMU beside the camera.
//!
//! Three things come from it, in the order in which they become possible:
//!
//! 1. The gyroscope tells how the camera has turned since the last frame, from the first
//!    frame on.
//! 2. After some seconds of motion [`initialize_imu`] finds where down is, how fast the
//!    camera moves, the biases, and for a single camera how many metres the unit of the map
//!    is. From then on a filter ([`Motion`]) predicts the pose of each frame, with its
//!    uncertainty, and goes on alone for a moment when the images show nothing.
//! 3. The local bundle adjustment ties each keyframe to the one before it by what was
//!    measured in between ([`Link`]). That holds the scale and the direction of gravity.
//!
//! Velocity and gravity are kept with each keyframe, along the axes of its camera. So they
//! stay right when a loop turns or moves a part of the map, and the two copies of it that
//! the loop closer works with need no care.

use crate::local_map::{Expected, keyframe_median_depth, keyframe_world_to_camera};
use crate::loop_closure;
use crate::types::WorldMap;
use cv_core::Pose;
use cv_optimize::imu::{
    ImuBias, ImuConstraint, ImuInitConfig, ImuNoise, ImuReading, ImuState, PreintegratedImu,
    initialize_imu,
};
use nalgebra::{Isometry3, Matrix3, Matrix6, SMatrix, SVector, Similarity3, Vector3, Vector6};
use std::sync::Arc;

pub(crate) type Matrix15 = SMatrix<f64, 15, 15>;

/// Readings further apart than this, in seconds, are a fault and not a slow sensor.
const MAX_SILENCE: f64 = 0.1;
/// The image may be this much later than the last reading.
const MAX_LATE: f64 = 0.02;
/// Seconds between two keyframes after which their link is worth nothing.
const MAX_LINK: f64 = 10.0;
/// Seconds without a measured pose that the filter bridges. The error of a good IMU grows
/// to some centimetres in one second, and with the third power of the time.
const MAX_BLIND: f64 = 2.0;
/// Seconds between keyframes while the camera moves, before the first estimate and after.
const KEYFRAME_EVERY_BEFORE: f64 = 0.25;
const KEYFRAME_EVERY: f64 = 0.5;
/// Keyframes and seconds that the first estimate takes, with one camera and with depth.
const MIN_START_KEYFRAMES: usize = 8;
const MIN_START: f64 = 2.0;
const MIN_START_WITH_DEPTH: f64 = 1.0;
/// Seconds between two poses that an estimate uses, at least. A small error of a position
/// looks like a large acceleration if the next one follows soon, and then the scale comes out
/// too small: by 10 % in a piece of TUM-VI room3, where every image became a keyframe.
const MIN_START_STEP: f64 = 0.2;
/// Relative standard deviation of the scale that the first estimate may have. The later ones
/// make it better.
const MAX_SCALE_SIGMA: f64 = 0.05;
/// Standard deviation of the position of a keyframe, as a part of its distance to the scene.
/// Much less, and the noise of the positions counts as motion, which makes the map too small.
const POSITION_SIGMA: f64 = 0.002;
/// Seconds of motion after which everything is estimated again. Without that the scale of
/// TUM-VI room3 was 4.6 % off after 35 s, and 0.6 % with it.
const AGAIN_AFTER: [f64; 9] = [5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 40.0, 60.0, 80.0];
/// That ends once the scale is known this well, as a relative standard deviation. In fast
/// motion it is after 15 s. The slow flight of EuRoC V1_01 takes 60 s; after 20 s its scale was
/// 4 to 5 % off.
const SURE_SCALE_SIGMA: f64 = 0.007;
/// The estimate takes the IMU as this many times noisier than it is. Errors of a real one that
/// are not noise, like a wrong scale factor, count more when seconds are added up. With the
/// noise alone the estimates on EuRoC and TUM-VI were wrong by 9 of their standard deviations,
/// and with this by 2.5; the early ones were also nearer to the truth.
const START_NOISE: f64 = 10.0;
/// Error of a pose from the images that its features do not know of: radians, and metres
/// per metre of distance to the scene.
const POSE_FLOOR_TURN: f64 = 5e-4;
const POSE_FLOOR_WAY: f64 = 5e-4;
/// A frame whose pose is this many standard deviations from the prediction (for six degrees
/// of freedom together) starts the filter anew.
const SURPRISE: f64 = 30.0;
/// A bias that moved this far needs the samples integrated again (rad/s, m/s²).
const NEW_GYRO_BIAS: f64 = 0.002;
const NEW_ACCEL_BIAS: f64 = 0.02;

/// How an IMU is fixed to the camera, and how good it is.
#[derive(Debug, Clone, Copy)]
pub struct ImuRig {
    /// Pose of the camera in the frame of the IMU (`T_BS` of EuRoC, `T_imu_cam` of Kalibr
    /// inverted as needed): takes points from the camera to the IMU.
    pub body_from_camera: Pose,
    pub noise: ImuNoise,
    /// Length of gravity in m/s².
    pub gravity: f64,
}

impl ImuRig {
    pub fn new(body_from_camera: Pose, noise: ImuNoise) -> Self {
        Self {
            body_from_camera,
            noise,
            gravity: 9.81,
        }
    }

    fn body_from_camera(&self) -> Isometry3<f64> {
        self.body_from_camera.into()
    }

    /// World from body for a world to camera pose.
    pub(crate) fn body(&self, world_to_camera: &Pose) -> Isometry3<f64> {
        let camera: Isometry3<f64> = (*world_to_camera).into();
        (self.body_from_camera() * camera).inverse()
    }

    /// The inverse of [`Self::body`].
    pub(crate) fn world_to_camera(&self, body: &Isometry3<f64>) -> Pose {
        (body * self.body_from_camera()).inverse().into()
    }

    /// How a step `(w, v)` of the camera, `R <- exp(w) R` and `t <- t + v`, moves the body
    /// as [`ImuState::retract`] has it.
    pub(crate) fn step_of_body(&self, world_to_camera: &Pose) -> Matrix6<f64> {
        let (r, arm) = self.turn_and_arm();
        let lever = (arm - world_to_camera.translation).cross_matrix();
        let mut out = Matrix6::zeros();
        out.fixed_view_mut::<3, 3>(0, 0).copy_from(&(r * lever));
        out.fixed_view_mut::<3, 3>(0, 3).copy_from(&-r);
        out.fixed_view_mut::<3, 3>(3, 0).copy_from(&-r);
        out
    }

    /// How a step of the body moves the camera by a turn and a way along its own axes, as
    /// [`Expected`] has it.
    fn step_of_camera(&self) -> Matrix6<f64> {
        let (r, arm) = self.turn_and_arm();
        let back = r.transpose();
        let mut out = Matrix6::zeros();
        out.fixed_view_mut::<3, 3>(0, 3).copy_from(&-back);
        out.fixed_view_mut::<3, 3>(3, 0).copy_from(&-back);
        out.fixed_view_mut::<3, 3>(3, 3)
            .copy_from(&-(arm.cross_matrix() * back));
        out
    }

    /// Rotation from camera to body, and the place of the body seen from the camera.
    fn turn_and_arm(&self) -> (Matrix3<f64>, Vector3<f64>) {
        let camera_from_body = self.body_from_camera.inverse();
        (
            self.body_from_camera.rotation_matrix(),
            camera_from_body.translation,
        )
    }
}

/// What the IMU has found out, see [`crate::Slam::inertial_state`].
#[derive(Debug, Clone, Copy)]
pub struct InertialState {
    /// Time of the last frame in seconds.
    pub time: f64,
    /// Pose of the camera then. If the frame got no pose from its image, this is where the
    /// IMU says it was.
    pub world_to_camera: Pose,
    /// Velocity of the IMU in the world, m/s.
    pub velocity: Vector3<f64>,
    pub bias: ImuBias,
    /// Acceleration of a falling body in the world, m/s²: down.
    pub gravity: Vector3<f64>,
}

/// What the IMU adds to a keyframe.
#[derive(Debug, Clone)]
pub(crate) struct KeyFrameImu {
    pub time: f64,
    /// What was measured since the keyframe before this one in the map, if it is known.
    pub since_last: Option<Arc<PreintegratedImu>>,
    pub bias: ImuBias,
    /// Not known before the first estimate.
    pub motion: Option<KeyFrameMotion>,
}

/// Along the axes of the camera, in metres and seconds.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KeyFrameMotion {
    pub velocity: Vector3<f64>,
    pub gravity: Vector3<f64>,
}

/// Two keyframes and the samples between them.
pub(crate) struct Link {
    /// Index of the second one. The first is the one before it.
    pub keyframe: usize,
    pub imu: Arc<PreintegratedImu>,
}

/// State of the IMU at a keyframe, if it is known.
pub(crate) fn state_of(rig: &ImuRig, map: &WorldMap, keyframe: usize) -> Option<ImuState> {
    let kf = map.keyframes.get(keyframe)?.read();
    let kf = kf.unwrap_or_else(|e| e.into_inner());
    let imu = kf.imu.as_ref()?;
    let pose = keyframe_world_to_camera(&kf.pose);
    Some(ImuState {
        pose: rig.body(&pose),
        velocity: pose.rotation.inverse() * imu.motion?.velocity,
        bias: imu.bias,
    })
}

/// Gravity in the world, as a keyframe has it.
pub(crate) fn gravity_at(map: &WorldMap, keyframe: usize) -> Option<Vector3<f64>> {
    let kf = map.keyframes.get(keyframe)?.read();
    let kf = kf.unwrap_or_else(|e| e.into_inner());
    let pose = keyframe_world_to_camera(&kf.pose);
    Some(pose.rotation.inverse() * kf.imu.as_ref()?.motion?.gravity)
}

/// Write down the state of a keyframe whose pose has been set already.
pub(crate) fn set_state(map: &WorldMap, keyframe: usize, state: &ImuState, gravity: &Vector3<f64>) {
    let kf = map.keyframes[keyframe].write();
    let mut kf = kf.unwrap_or_else(|e| e.into_inner());
    let turn = keyframe_world_to_camera(&kf.pose).rotation;
    if let Some(imu) = &mut kf.imu {
        imu.bias = state.bias;
        imu.motion = Some(KeyFrameMotion {
            velocity: turn * state.velocity,
            gravity: turn * gravity,
        });
    }
}

/// What was measured between a keyframe and the one before it, if both are in the same part
/// of the map.
pub(crate) fn link_to(map: &WorldMap, keyframe: usize) -> Option<Link> {
    if keyframe == 0 || map.part_of(keyframe) != map.part_of(keyframe - 1) {
        return None;
    }
    let kf = map.keyframes[keyframe].read();
    let kf = kf.unwrap_or_else(|e| e.into_inner());
    let imu = kf.imu.as_ref()?.since_last.clone()?;
    Some(Link { keyframe, imu })
}

impl Link {
    /// The samples integrated with the bias of the first keyframe, if that has moved too far
    /// for a correction of first order.
    pub fn with_bias(mut self, map: &WorldMap, bias: &ImuBias) -> Self {
        let old = self.imu.bias();
        if (old.gyro - bias.gyro).norm() > NEW_GYRO_BIAS
            || (old.accel - bias.accel).norm() > NEW_ACCEL_BIAS
        {
            self.imu = Arc::new(self.imu.with_bias(*bias));
            let kf = map.keyframes[self.keyframe].write();
            let mut kf = kf.unwrap_or_else(|e| e.into_inner());
            if let Some(imu) = &mut kf.imu {
                imu.since_last = Some(Arc::clone(&self.imu));
            }
        }
        self
    }
}

/// Filter of pose, velocity and biases from frame to frame.
#[derive(Debug, Clone)]
struct Motion {
    time: f64,
    state: ImuState,
    /// Of the steps of [`ImuState::retract`].
    covariance: Matrix15,
    gravity: Vector3<f64>,
    /// When the last pose was measured.
    seen: f64,
}

fn median(values: impl Iterator<Item = f64>) -> Option<f64> {
    let mut values: Vec<f64> = values.collect();
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied()
}

fn diagonal(way: f64, turn: f64, velocity: f64, gyro: f64, accel: f64) -> Matrix15 {
    let sigma = [way, turn, velocity, gyro, accel];
    Matrix15::from_diagonal(&SVector::from_fn(|i, _| sigma[i / 3].powi(2)))
}

impl Motion {
    fn after(&self, imu: &PreintegratedImu, time: f64) -> Option<Self> {
        let constraint = ImuConstraint::new(imu, self.gravity).ok()?;
        let state = constraint.predict(&self.state);
        let linear = constraint.linearize(&self.state, &state);
        let back = linear.second.try_inverse()?;
        let moved =
            linear.first * self.covariance * linear.first.transpose() + Matrix15::identity();
        Some(Self {
            time,
            state,
            covariance: symmetric(back * moved * back.transpose()),
            gravity: self.gravity,
            seen: self.seen,
        })
    }

    fn expected(&self, rig: &ImuRig) -> Option<Expected> {
        let to_camera = rig.step_of_camera();
        let pose = self.covariance.fixed_view::<6, 6>(0, 0).into_owned();
        let covariance = symmetric6(to_camera * pose * to_camera.transpose());
        let whiten = covariance.cholesky()?.l().try_inverse()?;
        Some(Expected::new(rig.world_to_camera(&self.state.pose), whiten))
    }

    /// Take over a pose that was found with [`Self::expected`] as a prior. `information` is
    /// what the image alone says about it. `None` if it contradicts the prediction.
    fn measured(
        &self,
        rig: &ImuRig,
        pose: &Pose,
        information: &Matrix6<f64>,
        distance: f64,
    ) -> Option<Self> {
        let prior = self.covariance.fixed_view::<6, 6>(0, 0).into_owned();
        let weight = prior.cholesky()?.inverse();
        let off = self.state.pose.inverse() * rig.body(pose);
        let (way, turn) = (off.translation.vector, off.rotation.scaled_axis());
        let step = Vector6::new(way.x, way.y, way.z, turn.x, turn.y, turn.z);
        if step.dot(&(weight * step)) > SURPRISE * SURPRISE {
            return None;
        }
        // The image: its covariance along the axes of the camera, then of the body.
        let mut image = information.cholesky()?.inverse();
        for i in 0..6 {
            let floor = [POSE_FLOOR_TURN, POSE_FLOOR_WAY * distance][i / 3];
            image[(i, i)] += floor * floor;
        }
        let to_body = rig.step_of_camera().try_inverse()?;
        let image = symmetric6(to_body * image * to_body.transpose());
        let now = (image.cholesky()?.inverse() + weight).cholesky()?.inverse();
        let gain = self.covariance.fixed_view::<15, 6>(0, 0) * weight;
        let covariance = self.covariance - gain * (prior - now) * gain.transpose();
        Some(Self {
            state: self.state.retract(&(gain * step)),
            covariance: symmetric(covariance),
            seen: self.time,
            ..self.clone()
        })
    }
}

fn symmetric(m: Matrix15) -> Matrix15 {
    (m + m.transpose()) * 0.5
}

fn symmetric6(m: Matrix6<f64>) -> Matrix6<f64> {
    (m + m.transpose()) * 0.5
}

/// The part of the [`Tracker`](crate::tracking::Tracker) that knows the IMU.
pub(crate) struct Inertial {
    pub rig: ImuRig,
    /// From the oldest time still needed on.
    readings: Vec<ImuReading>,
    /// Time of the frame that comes next, or is being tracked.
    now: Option<f64>,
    /// Time and bias of the last frame with a pose.
    last: Option<f64>,
    /// Time of the frame that waits for a second one to start a map.
    reference: Option<f64>,
    bias: ImuBias,
    /// At the last frame.
    motion: Option<Motion>,
    /// How many of [`AGAIN_AFTER`] are done in this part of the map.
    repeated: usize,
}

impl Inertial {
    pub fn new(rig: ImuRig) -> Self {
        Self {
            rig,
            readings: Vec::new(),
            now: None,
            last: None,
            reference: None,
            bias: ImuBias::default(),
            motion: None,
            repeated: 0,
        }
    }

    /// Readings up to the next frame, which was taken at `time`.
    pub fn feed(&mut self, readings: &[ImuReading], time: f64) -> Result<(), String> {
        let newest = self.readings.last().map_or(f64::NEG_INFINITY, |r| r.time);
        let fresh = readings.iter().filter(|r| r.time > newest);
        let before = self.readings.len();
        self.readings.extend(fresh);
        let usable = |r: &ImuReading| {
            let values = r.gyro.iter().chain(r.accel.iter());
            r.time.is_finite() && values.copied().all(f64::is_finite)
        };
        let from = before.saturating_sub(1);
        let in_order = |r: &[ImuReading]| r.windows(2).all(|w| w[0].time < w[1].time);
        if !self.readings[from..].iter().all(usable) || !in_order(&self.readings[from..]) {
            self.readings.truncate(before);
            return Err("the IMU readings must be finite and in order of time".into());
        }
        if !time.is_finite() || self.now.or(self.last).is_some_and(|last| time <= last) {
            return Err(format!("the time of the image, {time} s, must increase"));
        }
        self.now = Some(time);
        Ok(())
    }

    /// The present frame waits for a second one to start a map.
    pub fn hold_reference(&mut self) {
        self.reference = self.now;
    }

    /// Another part of the map begins, whose scale is not known.
    pub fn start_part(&mut self) {
        self.motion = None;
        self.repeated = 0;
    }

    /// Begin a frame. One without a time breaks the chain of measurements.
    pub fn start_frame(&mut self) {
        let predicted = self.now.and_then(|now| {
            let motion = self.motion.as_ref()?;
            let blind = now - motion.seen > MAX_BLIND;
            let imu = (!blind).then(|| self.between(motion.time, now))??;
            motion.after(&imu, now)
        });
        self.motion = predicted;
        if self.now.is_none() {
            self.readings.clear();
            self.last = None;
            self.reference = None;
        }
    }

    /// End a frame. `newest` is the newest keyframe.
    pub fn finish_frame(&mut self, tracked: bool, map: &WorldMap) {
        let now = self.now.take();
        if tracked {
            self.last = now;
        }
        let keyframe = map.keyframes.last().and_then(|kf| {
            let kf = kf.read().unwrap_or_else(|e| e.into_inner());
            Some(kf.imu.as_ref()?.time)
        });
        let motion = self.motion.as_ref().map(|m| m.time);
        let needed = [keyframe, self.last, self.reference, motion, now]
            .into_iter()
            .flatten()
            .filter(|t| now.is_none_or(|now| now - t <= MAX_LINK))
            .fold(f64::INFINITY, f64::min);
        let keep = self.readings.partition_point(|r| r.time <= needed);
        self.readings.drain(..keep.saturating_sub(1));
    }

    fn between(&self, start: f64, end: f64) -> Option<PreintegratedImu> {
        let to = self.readings.partition_point(|r| r.time < end);
        let from = self.readings.partition_point(|r| r.time <= start).max(1) - 1;
        let mut log = self
            .readings
            .get(from..(to + 1).min(self.readings.len()))?
            .to_vec();
        let last = *log.last()?;
        if last.time < end && end - last.time <= MAX_LATE {
            log.push(ImuReading { time: end, ..last });
        }
        if log.windows(2).any(|w| w[1].time - w[0].time > MAX_SILENCE) {
            return None;
        }
        PreintegratedImu::between(self.rig.noise, self.bias, &log, start, end).ok()
    }

    /// Where the present frame should be.
    pub fn expected(&self) -> Option<Expected> {
        self.motion.as_ref()?.expected(&self.rig)
    }

    /// The prediction of a constant speed, `steady`, with the turn that the gyroscope
    /// measured since the pose `last`.
    pub fn turned(&self, last: &Pose, steady: &Pose) -> Option<Pose> {
        let imu = self.between(self.last?, self.now?)?;
        let body = self.rig.body(last).rotation * imu.delta().rotation;
        let camera = self.rig.body_from_camera.rotation.inverse() * body.inverse();
        let centre = steady.inverse().translation;
        Some(Pose::from_quat_translation(camera, -(camera * centre)))
    }

    /// Take over the pose that the image gave. `information` is for a turn and a way along
    /// the axes of the camera, and `distance` that to the scene.
    pub fn measured(&mut self, pose: &Pose, information: &Matrix6<f64>, distance: f64) {
        let Some(motion) = &self.motion else { return };
        let next = motion.measured(&self.rig, pose, information, distance);
        self.motion = Some(next.unwrap_or_else(|| {
            let mut motion = motion.clone();
            motion.state.pose = self.rig.body(pose);
            motion.covariance = diagonal(0.01, 0.01, 1.0, 0.005, 0.1);
            motion.seen = motion.time;
            motion
        }));
    }

    /// The camera was found in another part of the map, around a keyframe.
    pub fn moved_to(&mut self, map: &WorldMap, keyframe: usize, pose: &Pose) {
        self.motion = self.now.and_then(|time| {
            Some(Motion {
                time,
                state: ImuState {
                    pose: self.rig.body(pose),
                    velocity: Vector3::zeros(),
                    bias: self.bias,
                },
                covariance: diagonal(0.01, 0.01, 1.0, 0.005, 0.1),
                gravity: gravity_at(map, keyframe)?,
                seen: time,
            })
        });
        self.last = None;
    }

    /// The world around the camera has moved.
    pub fn moved_by(&mut self, motion: &Similarity3<f64>) {
        let Some(m) = &mut self.motion else { return };
        let camera = loop_closure::moved(&self.rig.world_to_camera(&m.state.pose), motion);
        m.state.pose = self.rig.body(&camera);
        m.state.velocity = motion.isometry.rotation * m.state.velocity;
        m.gravity = motion.isometry.rotation * m.gravity;
    }

    /// Whether it is time for a keyframe, if the camera has moved since `newest`.
    pub fn wants_keyframe(&self, map: &WorldMap, newest: usize) -> bool {
        let kf = map.keyframes[newest].read();
        let kf = kf.unwrap_or_else(|e| e.into_inner());
        let every = match self.motion {
            Some(_) => KEYFRAME_EVERY,
            None => KEYFRAME_EVERY_BEFORE,
        };
        matches!((&kf.imu, self.now), (Some(imu), Some(now)) if now - imu.time >= every)
    }

    /// Note at a new keyframe what was measured since the last one. Its time is that of the
    /// present frame, or of the reference if it is the first of two.
    pub fn add_to(&mut self, map: &WorldMap, keyframe: usize, is_reference: bool) {
        let time = if is_reference {
            self.reference.take()
        } else {
            self.now
        };
        let Some(time) = time else { return };
        let before = keyframe.checked_sub(1).and_then(|i| {
            let kf = map.keyframes[i].read().unwrap_or_else(|e| e.into_inner());
            (kf.part == map.part_of(keyframe)).then(|| kf.imu.as_ref().map(|imu| imu.time))?
        });
        let since_last = before
            .filter(|before| (0.0..=MAX_LINK).contains(&(time - before)))
            .and_then(|before| self.between(before, time));
        {
            let kf = map.keyframes[keyframe].write();
            let mut kf = kf.unwrap_or_else(|e| e.into_inner());
            kf.imu = Some(KeyFrameImu {
                time,
                since_last: since_last.map(Arc::new),
                bias: self.bias,
                motion: None,
            });
        }
        if let Some(m) = &self.motion {
            set_state(map, keyframe, &m.state, &m.gravity);
        }
    }

    /// Go on from a keyframe of the present frame after it was adjusted.
    pub fn adjusted(&mut self, map: &WorldMap, keyframe: usize) {
        let Some(state) = state_of(&self.rig, map, keyframe) else {
            return;
        };
        self.bias = state.bias;
        if let Some(motion) = &mut self.motion {
            motion.state = state;
        }
    }

    /// Estimate everything from the images and the IMU, for the first time or again. Returns
    /// how the part of the map around the newest keyframe has moved if that succeeds.
    pub fn initialize(&mut self, map: &mut WorldMap) -> Option<Similarity3<f64>> {
        let newest = map.keyframes.len().checked_sub(1)?;
        let part = map.part_of(newest);
        let known = gravity_at(map, newest).is_some();
        if known && self.repeated >= AGAIN_AFTER.len() {
            return None;
        }
        let with_depth = map.has_depth(part);
        let mut links: Vec<Link> = Vec::new();
        while let Some(link) = link_to(map, newest - links.len()) {
            links.push(link);
        }
        links.reverse();
        let span: f64 = links.iter().map(|l| l.imu.duration()).sum();
        let enough = match (known, with_depth) {
            (true, _) => AGAIN_AFTER[self.repeated],
            (false, true) => MIN_START_WITH_DEPTH,
            (false, false) => MIN_START,
        };
        if span < enough {
            return None;
        }
        let first = newest - links.len();
        let pose_of = |i: usize| {
            let kf = map.keyframes[i].read().unwrap_or_else(|e| e.into_inner());
            keyframe_world_to_camera(&kf.pose)
        };
        // In a fast motion there is a keyframe every few hundredths of a second.
        let mut chosen = vec![first];
        let mut imu: Vec<PreintegratedImu> = Vec::new();
        for link in &links {
            match imu.last_mut() {
                Some(last) if last.duration() < MIN_START_STEP => {
                    *last = last.followed_by(&link.imu);
                    chosen.pop();
                }
                _ => imu.push(link.imu.with_bias(self.bias)),
            }
            chosen.push(link.keyframe);
        }
        let cameras: Vec<Isometry3<f64>> = chosen
            .iter()
            .map(|&i| pose_of(i).inverse().into())
            .collect();
        if cameras.len() <= MIN_START_KEYFRAMES {
            return None;
        }
        let distance = median((first..=newest).filter_map(|i| keyframe_median_depth(map, i)))?;
        let config = ImuInitConfig {
            body_from_camera: self.rig.body_from_camera(),
            gravity: self.rig.gravity,
            estimate_scale: !with_depth,
            position_sigma: Some(POSITION_SIGMA * distance),
            ..ImuInitConfig::default()
        };
        if known {
            // Once is enough, whatever comes out.
            self.repeated += 1;
        }
        let noise = ImuNoise {
            gyro: START_NOISE * self.rig.noise.gyro,
            accel: START_NOISE * self.rig.noise.accel,
            ..self.rig.noise
        };
        let noisier = imu.iter().map(|imu| imu.with_noise(noise));
        let imu: Vec<_> = noisier.collect::<Result<_, _>>().ok()?;
        let found = initialize_imu(&cameras, &imu, &config).ok()?;
        if found.scale_sigma > MAX_SCALE_SIGMA {
            return None;
        }
        if known && found.scale_sigma < SURE_SCALE_SIGMA {
            self.repeated = AGAIN_AFTER.len();
        }
        let motion = loop_closure::change_unit(map, part, found.scale);
        let mut velocity = found.velocities[0];
        for keyframe in first..=newest {
            if let Ok(k) = chosen.binary_search(&keyframe) {
                velocity = found.velocities[k];
            }
            let kf = map.keyframes[keyframe].read();
            let pose = keyframe_world_to_camera(&kf.unwrap_or_else(|e| e.into_inner()).pose);
            let state = ImuState {
                pose: self.rig.body(&pose),
                velocity,
                bias: found.bias,
            };
            set_state(map, keyframe, &state, &found.gravity);
            // The one after it goes on from there, unless it was chosen itself.
            if let Some(link) = links.get(keyframe - first) {
                let imu = link.imu.with_bias(found.bias);
                let (_, next) = imu.predict(&state.pose, &velocity, &found.bias, &found.gravity);
                velocity = next;
            }
        }
        self.bias = found.bias;
        let time = self.now?;
        self.motion = Some(Motion {
            time,
            state: state_of(&self.rig, map, newest)?,
            covariance: diagonal(0.003, 0.002, 0.05, 0.002, 0.05),
            gravity: found.gravity,
            seen: time,
        });
        Some(motion)
    }

    /// What is known at the last frame.
    pub fn state(&self) -> Option<InertialState> {
        let m = self.motion.as_ref()?;
        Some(InertialState {
            time: m.time,
            world_to_camera: self.rig.world_to_camera(&m.state.pose),
            velocity: m.state.velocity,
            bias: m.state.bias,
            gravity: m.gravity,
        })
    }
}
