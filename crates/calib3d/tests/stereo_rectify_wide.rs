//! Rigs whose shared principal point lies outside the rectified images.
//!
//! The expected numbers come from `cv2.stereoRectify` 5.1 without lenses, on 640x480 images,
//! with `CALIB_ZERO_DISPARITY`.

use cv_calib3d::{StereoRectification, StereoRectifyOptions, stereo_rectify};
use cv_core::{CameraIntrinsics, Distortion, Pose, Rect};
use nalgebra::{Matrix3x4, Rotation3, Vector3};

fn rectify(
    cx: f64,
    turn: [f64; 3],
    t: [f64; 3],
    alpha: Option<f64>,
) -> cv_core::Result<StereoRectification> {
    let k = CameraIntrinsics::new(500.0, 500.0, cx, 240.0, 640, 480);
    let rotation = Rotation3::from_scaled_axis(Vector3::from(turn)).into_inner();
    let camera = (&k, &Distortion::none());
    let options = StereoRectifyOptions {
        alpha,
        ..Default::default()
    };
    stereo_rectify(
        camera,
        camera,
        &Pose::new(rotation, Vector3::from(t)),
        &options,
    )
}

fn assert_camera(p: &Matrix3x4<f64>, [f, cx, cy]: [f64; 3]) {
    let got = [p[(0, 0)], p[(0, 2)], p[(1, 2)]];
    for (got_one, want) in got.iter().zip([f, cx, cy]) {
        assert!((got_one - want).abs() < 0.1, "{got:?}");
    }
}

/// OpenCV 5.1 rounds the rectangles, which can move each side by a pixel.
fn assert_valid(valid: &Rect, want: [f64; 4]) {
    let got = [valid.x, valid.y, valid.w, valid.h];
    for (a, b) in got.iter().zip(want) {
        assert!((f64::from(*a) - b).abs() <= 1.5, "{got:?}, not {want:?}");
    }
}

const UP: ([f64; 3], [f64; 3]) = ([-0.3, 0.0, 0.0], [0.0, -0.2, -0.05]);
const ASIDE: ([f64; 3], [f64; 3]) = ([0.0, std::f64::consts::FRAC_PI_3, 0.0], [-0.5, 0.0, 0.2]);

#[test]
fn the_scale_of_the_cameras_needs_no_axis_inside_the_image() {
    let up = rectify(320.0, UP.0, UP.1, None).unwrap();
    assert_camera(&up.matrices.p1, [500.0, 320.080, -41.224]);
    let aside = rectify(320.0, ASIDE.0, ASIDE.1, None).unwrap();
    assert_camera(&aside.matrices.p1, [500.0, 100.645, 240.213]);
    // OpenCV's rectangles: (31, 8, 578, 472) and (26, 0, 588, 373).
    assert_valid(&up.valid[0], [31.0, 8.0, 578.0, 472.0]);
    assert_valid(&up.valid[1], [26.0, 0.0, 588.0, 373.0]);
}

/// Images cut out of larger ones have their principal point anywhere.
#[test]
fn parallel_cameras_with_cropped_images_keep_their_matrix() {
    for alpha in [None, Some(0.0), Some(0.5), Some(1.0)] {
        let found = rectify(700.0, [0.0; 3], [-0.2, 0.0, 0.0], alpha).unwrap();
        assert_camera(&found.matrices.p1, [500.0, 700.0, 240.0]);
    }
}

/// Columns 700 and 710 are shared as 705. The left image is full from f = 500 * 66 / 61 = 541 on
/// at the right, but the right one only up to 500 * 66 / 71 = 465, and at the left both need
/// f >= 705 / 1.4 = 503.6. That one leaves the fewest columns empty: 705 - 0.142 * 503.6 = 633.5.
#[test]
fn different_crops_get_the_smallest_scale_that_fills_the_near_side() {
    let camera = |cx| CameraIntrinsics::new(500.0, 500.0, cx, 240.0, 640, 480);
    let rectify = |alpha| {
        stereo_rectify(
            (&camera(700.0), &Distortion::none()),
            (&camera(710.0), &Distortion::none()),
            &Pose::new(nalgebra::Matrix3::identity(), Vector3::new(-0.2, 0.0, 0.0)),
            &StereoRectifyOptions {
                alpha: Some(alpha),
                ..Default::default()
            },
        )
        .unwrap()
    };
    let filled = rectify(0.0);
    assert_camera(&filled.matrices.p1, [705.0 / 1.4, 705.0, 240.0]);
    assert_valid(&filled.valid[0], [0.0, 0.0, 640.0, 480.0]);
    assert_valid(&filled.valid[1], [0.0, 0.0, 634.0, 480.0]);
    // The left side of the right image, 710 columns from its axis, touches the border.
    assert_camera(&rectify(1.0).matrices.p1, [705.0 / 1.42, 705.0, 240.0]);
}

/// Without a scale that fills both images a part of one is empty, and `valid` says so.
#[test]
fn both_images_are_filled_as_far_as_possible() {
    let up = rectify(320.0, UP.0, UP.1, Some(0.0)).unwrap();
    assert_camera(&up.matrices.p1, [629.199, 320.080, -41.224]);
    // OpenCV's rectangles: (0, 21, 640, 459) and (0, 0, 640, 479).
    assert_valid(&up.valid[0], [0.0, 21.0, 640.0, 459.0]);
    assert_valid(&up.valid[1], [0.0, 0.0, 640.0, 479.0]);

    // The left camera sees only what is right of the axis. OpenCV: (379, 0, 261, 480).
    let aside = rectify(320.0, ASIDE.0, ASIDE.1, Some(0.0)).unwrap();
    assert_camera(&aside.matrices.p1, [2839.255, 100.645, 240.213]);
    assert_valid(&aside.valid[0], [379.0, 0.0, 261.0, 480.0]);
    assert_valid(&aside.valid[1], [0.0, 0.0, 640.0, 480.0]);
}

/// The lower camera sees nothing on the axis, so no scale brings all of its image to one side
/// of it. OpenCV returns f = -200.7 and empty rectangles.
#[test]
fn a_scale_that_does_not_exist_is_an_error() {
    assert!(rectify(320.0, UP.0, UP.1, Some(1.0)).is_err());
    assert!(rectify(320.0, UP.0, UP.1, Some(0.5)).is_err());
}
