//! A camera with an IMU in the rendered scene.
//!
//! The camera swings to and fro before the scene. The IMU sits beside it, turned, and has
//! biases and noise. A single camera then has to find the metre, gravity and its speed, and
//! must not lose its way when the images are black for a moment.

mod common;

use common::{Aabb, H, W, intrinsics, render_with};
use cv_core::{CpuTensor, Pose, storage::Storage};
use cv_optimize::imu::{ImuBias, ImuNoise, ImuReading};
use cv_slam::{ImuRig, Slam};
use image::GrayImage;
use nalgebra::{Rotation3, UnitQuaternion, Vector3};
use rayon::prelude::*;

const IMAGES_PER_SECOND: f64 = 20.0;
const READINGS_PER_SECOND: f64 = 200.0;
/// Falling means along +y, where the cameras of this scene have down.
const GRAVITY: Vector3<f64> = Vector3::new(0.0, 9.81, 0.0);

fn scene() -> Vec<Aabb> {
    let b = |min: [f64; 3], max: [f64; 3], seed| Aabb {
        min: Vector3::from(min),
        max: Vector3::from(max),
        seed,
    };
    vec![
        b([-8.0, -6.0, 5.0], [8.0, 6.0, 5.3], 1),
        b([-8.0, 1.0, -1.0], [8.0, 1.3, 5.0], 2),
        b([-1.0, -0.7, 2.6], [0.1, 0.6, 3.4], 3),
        b([0.6, -1.3, 3.4], [1.7, 0.3, 4.2], 4),
    ]
}

fn bias() -> ImuBias {
    ImuBias::new(
        Vector3::new(0.02, -0.03, 0.01),
        Vector3::new(0.05, -0.04, 0.06),
    )
}

fn body_from_camera() -> Pose {
    Pose::from_quat_translation(
        UnitQuaternion::from_euler_angles(0.1, -0.2, 1.5),
        Vector3::new(0.05, -0.03, 0.02),
    )
}

/// World from camera.
fn camera(t: f64) -> Pose {
    let centre = Vector3::new(
        0.5 * (1.7 * t).sin(),
        0.2 * (2.3 * t).sin(),
        0.25 * (1.3 * t).sin(),
    );
    let turn = Rotation3::from_euler_angles(
        0.06 * (1.9 * t).sin(),
        -0.12 * (1.7 * t).sin(),
        0.1 * (1.1 * t).sin(),
    );
    Pose::from_rotation_translation(&turn, &centre)
}

/// World from IMU.
fn body(t: f64) -> Pose {
    camera(t).compose(&body_from_camera().inverse())
}

fn velocity(t: f64) -> Vector3<f64> {
    let h = 1e-4;
    (body(t + h).translation - body(t - h).translation) / (2.0 * h)
}

/// What an IMU with the default noise measures up to time `end`.
fn readings(end: f64) -> Vec<ImuReading> {
    let noise = ImuNoise::default();
    let mut state = 7u64;
    let mut normal = || {
        // The sum of 12 uniform numbers.
        let sum: f64 = (0..12)
            .map(|_| {
                state = state
                    .wrapping_mul(0x5851_f42d_4c95_7f2d)
                    .wrapping_add(0x1405_7b7e_f767_814f);
                (state >> 33) as f64 / (1u64 << 31) as f64
            })
            .sum();
        sum - 6.0
    };
    let root = READINGS_PER_SECOND.sqrt();
    (0..=(end * READINGS_PER_SECOND) as usize)
        .map(|i| {
            let time = i as f64 / READINGS_PER_SECOND;
            let h = 1e-3;
            let (before, now, after) = (body(time - h), body(time), body(time + h));
            let turn = before.rotation.inverse() * after.rotation;
            let accel = (after.translation - 2.0 * now.translation + before.translation) / (h * h);
            let mut shake = |sigma: f64| Vector3::from_fn(|_, _| normal()) * sigma * root;
            ImuReading {
                time,
                gyro: turn.scaled_axis() / (2.0 * h) + bias().gyro + shake(noise.gyro),
                accel: now.rotation.inverse() * (accel - GRAVITY)
                    + bias().accel
                    + shake(noise.accel),
            }
        })
        .collect()
}

fn image_of(tensor: &CpuTensor<u8>) -> GrayImage {
    let data = tensor.storage.as_slice().unwrap().to_vec();
    GrayImage::from_raw(W as u32, H as u32, data).unwrap()
}

struct Frame {
    time: f64,
    image: GrayImage,
    depth: Vec<f32>,
}

fn frames(seconds: f64) -> Vec<Frame> {
    let scene = scene();
    (0..(seconds * IMAGES_PER_SECOND) as usize)
        .into_par_iter()
        .map(|i| {
            let time = i as f64 / IMAGES_PER_SECOND;
            let (image, depth) = render_with(&scene, &camera(time).inverse(), 2);
            Frame {
                time,
                image: image_of(&image),
                depth: depth.storage.as_slice().unwrap().to_vec(),
            }
        })
        .collect()
}

fn slam() -> Slam {
    let group = cv_runtime::orchestrator::ResourceGroup::new(
        "slam-imu",
        cv_hal::DeviceId(0),
        1,
        None,
        cv_runtime::orchestrator::GroupPolicy::default(),
    )
    .unwrap();
    let mut slam = Slam::new(group.into(), intrinsics());
    slam.loop_closer = None;
    slam.set_imu(ImuRig::new(body_from_camera(), ImuNoise::default()));
    slam
}

/// Feed what was measured since the frame before.
fn feed(slam: &mut Slam, log: &[ImuReading], time: f64) {
    let from = log.partition_point(|r| r.time < time - 0.3);
    let to = log.partition_point(|r| r.time <= time + 1e-9);
    slam.feed_imu(&log[from..to], time).unwrap();
}

/// How far the way from the first pose to the last is off, in parts of it, and the largest
/// distance from the truth, if the world is that of the first pose.
fn check_metres(slam: &Slam, frames: &[Frame]) -> f64 {
    let places = slam.trajectory();
    let known: Vec<(f64, Pose)> = places
        .iter()
        .zip(frames)
        .filter_map(|(p, f)| Some((f.time, p.as_ref()?.world_to_camera.inverse())))
        .collect();
    let (t0, first) = known[0];
    let onto = camera(t0).compose(&first.inverse());
    known
        .iter()
        .map(|(t, pose)| (onto.compose(pose).translation - camera(*t).translation).norm())
        .fold(0.0, f64::max)
}

#[test]
fn a_single_camera_learns_the_metre_gravity_and_its_speed() {
    let frames = frames(6.0);
    let log = readings(6.0);
    let mut slam = slam();
    let mut known_since = None;
    for frame in &frames {
        feed(&mut slam, &log, frame.time);
        let _ = slam.process_image(&frame.image);
        if slam.inertial_state().is_some() {
            known_since.get_or_insert(frame.time);
        }
    }
    let state = slam
        .inertial_state()
        .expect("six seconds of motion are enough");
    let last = frames.last().unwrap().time;
    let onto = camera(last).compose(&state.world_to_camera);
    let speed = (onto.rotation * state.velocity - velocity(last)).norm();
    let tilt = (onto.rotation * state.gravity).angle(&GRAVITY).to_degrees();
    let off = check_metres(&slam, &frames);
    println!(
        "known since {known_since:?}, speed off {speed:.4} m/s, tilt {tilt:.3} deg, largest \
         error {off:.4} m, bias {:?}",
        state.bias
    );
    assert!(known_since.unwrap() < 4.0);
    assert!(speed < 0.03, "speed off by {speed} m/s");
    assert!(tilt < 0.5, "gravity off by {tilt} degrees");
    assert!(off < 0.03, "a camera is off by {off} m");
    assert!((state.bias.gyro - bias().gyro).norm() < 0.003);
}

#[test]
fn black_images_for_a_moment_do_not_stop_it() {
    let frames = frames(6.0);
    let log = readings(6.0);
    let mut slam = slam();
    let black = GrayImage::new(W as u32, H as u32);
    // 0.6 s, in which the camera goes half the way from one side to the other.
    let hidden = |t: f64| (4.5..5.1).contains(&t);
    for frame in &frames {
        feed(&mut slam, &log, frame.time);
        let image = if hidden(frame.time) {
            &black
        } else {
            &frame.image
        };
        let tracked = slam.process_image_with_depth(image, &frame.depth);
        if hidden(frame.time) {
            assert!(tracked.is_err());
            let guess = slam
                .inertial_state()
                .expect("the IMU goes on")
                .world_to_camera;
            let first = slam.trajectory()[0].unwrap().world_to_camera;
            let truth = camera(frame.time).inverse().compose(&camera(0.0));
            let off = (guess.compose(&first.inverse()).inverse().translation
                - truth.inverse().translation)
                .norm();
            assert!(
                off < 0.05,
                "at {} s the guess is off by {off} m",
                frame.time
            );
        } else {
            tracked.unwrap_or_else(|e| panic!("at {} s: {e}", frame.time));
        }
    }
    let off = check_metres(&slam, &frames);
    println!("largest error {off:.4} m");
    assert!(off < 0.03);
}

#[test]
fn bad_readings_are_refused_and_a_missing_call_only_interrupts() {
    let frames = frames(0.3);
    let log = readings(0.3);
    let mut slam = slam();
    feed(&mut slam, &log, 0.0);
    slam.process_image_with_depth(&frames[0].image, &frames[0].depth)
        .unwrap();
    let mut broken = log[1..8].to_vec();
    broken[3].accel.x = f64::NAN;
    assert!(slam.feed_imu(&broken, 0.05).is_err());
    broken[3] = broken[6];
    assert!(slam.feed_imu(&broken, 0.05).is_err());
    assert!(slam.feed_imu(&log[1..8], 0.0).is_err());
    slam.process_image_with_depth(&frames[1].image, &frames[1].depth)
        .unwrap();
    feed(&mut slam, &log, frames[2].time);
    slam.process_image_with_depth(&frames[2].image, &frames[2].depth)
        .unwrap();

    slam.tracker = cv_slam::tracking::Tracker::new(slam.tracker.group.clone(), intrinsics());
    assert!(slam.feed_imu(&log, 1.0).is_err());
}
