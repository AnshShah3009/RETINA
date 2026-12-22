//! The colour, depth and joint bilateral filters against OpenCV's rules.
//!
//! * `cv2.bilateralFilter` (OpenCV 4.13) returns a copy of the input when
//!   either sigma is `<= 0`, on `CV_8UC3` and `CV_32FC1` alike.
//! * Every 3-channel OpenCV bilateral (`bilateralFilter`, and
//!   `ximgproc::jointBilateralFilter` for the guidance) measures colour by the
//!   L1 distance `|d0| + |d1| + |d2|`.

use cv_imgproc::bilateral::{
    BilateralFilterParams, bilateral_filter_depth, bilateral_filter_rgb, joint_bilateral_filter,
};

const W: usize = 19;
const H: usize = 14;

/// LCG texture (`s = s*1664525 + 1013904223`, byte = `s >> 24`).
fn bytes(mut s: u32, n: usize) -> Vec<u8> {
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 24) as u8
        })
        .collect()
}

fn depth() -> Vec<f32> {
    bytes(3, W * H)
        .iter()
        .map(|&b| 1.0 + b as f32 / 256.0)
        .collect()
}

#[test]
fn non_positive_sigma_returns_a_copy() {
    let rgb = bytes(7, W * H * 3);
    let depth = depth();
    for (kernel_size, sigma_range, sigma_space) in [
        (7, 0.0f32, 3.0f32),
        (5, -0.5, 3.0),
        (0, 0.2, 0.0),
        (5, 0.2, -1.0),
        (0, 0.0, 0.0),
    ] {
        let params = BilateralFilterParams {
            kernel_size,
            sigma_space,
            sigma_range,
        };
        let (w, h) = (W as u32, H as u32);
        assert_eq!(
            bilateral_filter_rgb(&rgb, w, h, params.clone()),
            rgb,
            "rgb, {params:?}"
        );
        assert_eq!(
            bilateral_filter_depth(&depth, w, h, params.clone()),
            depth,
            "depth, {params:?}"
        );
        assert_eq!(
            joint_bilateral_filter(&depth, &rgb, w, h, params.clone()),
            depth,
            "joint, {params:?}"
        );
    }
}

/// One centre and one neighbour in a 2x1 image: the reflect-101 disc of radius
/// 1 holds the centre three times (itself, above, below) and the neighbour
/// twice (left, right), so the output is known in closed form.
///
/// A guidance step of (30, 40, 20) is 90 by L1 and 53.85 by L2.
#[test]
fn joint_filter_measures_guidance_by_l1() {
    let sigma_space = 1.5f64;
    let sigma_color = 0.25f64 * 255.0;
    let depth = [1.0f32, 3.0];
    let guidance = [100u8, 100, 100, 130, 140, 120];
    let out = joint_bilateral_filter(
        &depth,
        &guidance,
        2,
        1,
        BilateralFilterParams {
            kernel_size: 3,
            sigma_space: sigma_space as f32,
            sigma_range: 0.25,
        },
    );
    let space = (-0.5 / (sigma_space * sigma_space)).exp();
    let range = (-0.5 * (90.0 / sigma_color).powi(2)).exp();
    let (centre, neighbour) = (1.0 + 2.0 * space, 2.0 * space * range);
    let expect = [
        (centre + 3.0 * neighbour) / (centre + neighbour),
        (3.0 * centre + neighbour) / (centre + neighbour),
    ];
    for (got, want) in out.iter().zip(expect) {
        assert!(
            (*got as f64 - want).abs() < 1e-5,
            "got {out:?}, want {expect:?}"
        );
    }
}
