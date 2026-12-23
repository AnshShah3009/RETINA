//! Tracking with images that show the distortion of the lens.

mod common;

use common::{Aabb, camera_pose, render_through, rotation_error_deg, tracker};
use cv_core::{Distortion, FisheyeDistortion, LensModel};
use cv_slam::tracking::TrackingState;
use cv_slam::{Lens, StereoRig, WorldMap};
use nalgebra::Vector3;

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

/// Root mean square distance and largest rotation from the truth over a sweep to the
/// right, for a tracker that is told `known` about the lens.
fn sweep(lens: &(impl LensModel + Sync), known: Option<Lens>) -> (f64, f64) {
    const N: usize = 12;
    let scene = scene();
    let mut tracker = tracker();
    tracker.lens = known;
    let mut map = WorldMap::new();
    let (mut squares, mut turned) = (0.0, 0.0f64);
    for i in 0..N {
        let k = i as f64;
        let gt = camera_pose(
            Vector3::new(0.16 * k, -0.01 * k, 0.03 * k),
            (0.6 * k).to_radians(),
            (0.2 * k).to_radians(),
        );
        let (image, depth) = render_through(&scene, &gt, 3, lens);
        let (pose, _) = tracker
            .process_frame_with_depth(&image, &depth, &mut map)
            .unwrap_or_else(|e| panic!("frame {i}: {e}"));
        assert_eq!(tracker.state, TrackingState::Tracking, "frame {i}");
        squares += (pose.inverse().translation - gt.inverse().translation).norm_squared();
        turned = turned.max(rotation_error_deg(&pose, &gt));
    }
    ((squares / N as f64).sqrt(), turned)
}

#[test]
fn a_known_lens_does_not_bend_the_path() {
    // The corners of the image are 15 pixels from where they should be.
    let lens = Distortion::new(-0.25, 0.05, 0.001, -0.001, 0.0);
    let (known, turned) = sweep(&lens, Some(lens.into()));
    let (ignored, _) = sweep(&lens, None);
    println!("known {known:.4} m {turned:.3} deg, ignored {ignored:.4} m");
    assert!(known < 0.03, "{known} m");
    assert!(turned < 1.0, "{turned} degrees");
    assert!(ignored > 2.0 * known, "{ignored} m without the lens");
}

#[test]
fn a_fisheye_lens_is_a_lens_too() {
    let lens = FisheyeDistortion::new(0.02, -0.005, 0.0, 0.0);
    let (known, turned) = sweep(&lens, Some(lens.into()));
    println!("known {known:.4} m {turned:.3} deg");
    assert!(known < 0.03, "{known} m");
    assert!(turned < 1.0, "{turned} degrees");
}

/// Rows only match in images that have been rectified, and those have no lens left.
#[test]
fn a_stereo_pair_must_not_have_a_lens() {
    let lens = Distortion::new(-0.25, 0.0, 0.0, 0.0, 0.0);
    let (image, _) = render_through(&scene(), &camera_pose(Vector3::zeros(), 0.0, 0.0), 1, &lens);
    let mut tracker = tracker();
    tracker.lens = Some(lens.into());
    let refused = tracker
        .process_stereo_frame(&image, &image, &StereoRig::new(0.1), &mut WorldMap::new())
        .unwrap_err();
    assert!(refused.contains("rectified"), "{refused}");
}
