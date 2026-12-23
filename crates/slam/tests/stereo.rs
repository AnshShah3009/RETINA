//! Tracking a rectified stereo pair: depth without a depth image, and with it
//! the metric scale that one camera cannot see.

mod common;

use common::{Aabb, F, H, W, camera_pose, intrinsics, render_with, rotation_error_deg, tracker};
use cv_core::{CpuTensor, Pose, Tensor, TensorShape};
use cv_slam::tracking::TrackingState;
use cv_slam::{Slam, StereoRig, WorldMap};
use nalgebra::Vector3;

const BASELINE: f64 = 0.115;

/// A back wall, a floor and two boxes.
fn scene() -> Vec<Aabb> {
    [
        ([-3.0, -2.0, 3.0], [7.0, 2.0, 3.3]),
        ([-3.0, 0.9, 0.5], [7.0, 1.2, 3.3]),
        ([-0.9, -0.5, 1.9], [-0.2, 0.3, 2.3]),
        ([0.5, -0.3, 1.6], [1.0, 0.5, 2.0]),
    ]
    .iter()
    .zip(1..)
    .map(|((min, max), seed)| Aabb {
        min: Vector3::from(*min),
        max: Vector3::from(*max),
        seed,
    })
    .collect()
}

/// Left image, right image and true depth of the left one.
fn pair(pose: &Pose) -> (CpuTensor<u8>, CpuTensor<u8>, CpuTensor<f32>) {
    let scene = scene();
    // The right camera is one baseline along the x axis of the left one.
    let mut right = *pose;
    right.translation.x -= BASELINE;
    std::thread::scope(|s| {
        let other = s.spawn(|| render_with(&scene, &right, 10).0);
        let (left, depth) = render_with(&scene, pose, 10);
        (left, other.join().unwrap(), depth)
    })
}

fn grey(t: &CpuTensor<u8>) -> image::GrayImage {
    image::GrayImage::from_raw(W as u32, H as u32, t.as_slice().unwrap().to_vec()).unwrap()
}

#[test]
fn the_first_pair_makes_a_metric_map() {
    let (left, right, depth) = pair(&camera_pose(Vector3::zeros(), 0.0, 0.0));
    let mut slam = Slam::new(tracker().group, intrinsics());
    let (pose, points) = slam
        .process_stereo_images(&grey(&left), &grey(&right), &StereoRig::new(BASELINE))
        .unwrap();
    assert_eq!(pose.translation, Vector3::zeros());
    assert_eq!(points.len(), slam.map.points.len());
    assert!(points.len() > 250, "{} points", points.len());

    // Compared with the depth of the pixel, as a disparity.
    let depth = depth.as_slice().unwrap();
    let mut errors: Vec<f64> = Vec::new();
    for p in &slam.map.points {
        let p = p.read().unwrap();
        let q = p.world_pos.cast::<f64>();
        let u = F * q.x / q.z + W as f64 / 2.0;
        let v = F * q.y / q.z + H as f64 / 2.0;
        let z = depth[v.round() as usize * W + u.round() as usize] as f64;
        errors.push((F * BASELINE / q.z - F * BASELINE / z).abs());
    }
    errors.sort_by(f64::total_cmp);
    let part = |f: f64| errors[(f * errors.len() as f64) as usize];
    // 0.03 and 0.14 when this was written. Of the strongest corners alone,
    // half are within 0.01 and 90% within 0.07, but they leave parts of the image empty.
    assert!(part(0.5) < 0.04, "median {} px", part(0.5));
    assert!(part(0.9) < 0.2, "9 of 10 within {} px", part(0.9));
}

/// The sweep of `slam_bootstrap.rs`: 3 m to the right while turning, so that
/// the map has to grow. Nothing but the baseline tells how long that is.
#[test]
fn a_stereo_sweep_has_metric_scale() {
    const N: usize = 20;
    let rig = StereoRig::new(BASELINE);
    let mut tracker = tracker();
    let mut map = WorldMap::new();
    let mut squares = 0.0;
    let mut end = (0.0, 0.0);
    for i in 0..N {
        let k = i as f64;
        let gt = camera_pose(
            Vector3::new(0.16 * k, -0.01 * k, 0.03 * k),
            (0.6 * k).to_radians(),
            (0.2 * k).to_radians(),
        );
        let (left, right, _) = pair(&gt);
        let (pose, _) = tracker
            .process_stereo_frame(&left, &right, &rig, &mut map)
            .unwrap_or_else(|e| panic!("frame {i}: {e}"));
        assert_eq!(tracker.state, TrackingState::Tracking, "frame {i}");
        let (at, truth) = (pose.inverse().translation, gt.inverse().translation);
        let (off, turned) = ((at - truth).norm(), rotation_error_deg(&pose, &gt));
        assert!(off < 0.08, "frame {i}: {off} m");
        assert!(turned < 1.5, "frame {i}: {turned} degrees");
        squares += off * off;
        end = (at.norm(), truth.norm());
    }
    // 2.1 cm when this was written; an RGB-D camera ends up with as much.
    let rms = (squares / N as f64).sqrt();
    assert!(rms < 0.03, "{rms} m");
    assert!(
        (end.0 / end.1 - 1.0).abs() < 0.015,
        "scale {}",
        end.0 / end.1
    );
    assert!(
        (3..=12).contains(&map.keyframes.len()),
        "{} keyframes",
        map.keyframes.len()
    );
}

#[test]
fn a_pair_that_cannot_be_used_is_an_error() {
    let (left, right, _) = pair(&camera_pose(Vector3::zeros(), 0.0, 0.0));
    let mut tracker = tracker();
    let mut map = WorldMap::new();
    for baseline in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        let rig = StereoRig::new(baseline);
        let e = tracker.process_stereo_frame(&left, &right, &rig, &mut map);
        assert!(e.unwrap_err().contains("baseline"));
    }
    let rig = StereoRig::new(BASELINE);
    let small = Tensor::from_vec(vec![0u8; 64 * 64], TensorShape::new(1, 64, 64)).unwrap();
    let e = tracker.process_stereo_frame(&left, &small, &rig, &mut map);
    assert!(e.unwrap_err().contains("right"));
    // The same image twice: no disparity, so no depth.
    let e = tracker.process_stereo_frame(&left, &left, &rig, &mut map);
    assert!(e.unwrap_err().contains("only 0 keypoints"));
    assert!(map.points.is_empty());

    // And then a good one.
    tracker
        .process_stereo_frame(&left, &right, &rig, &mut map)
        .unwrap();
}
