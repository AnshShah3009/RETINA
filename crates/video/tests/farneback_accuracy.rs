//! The dense flow of weakly textured images, and of content near the border.
//!
//! OpenCV's equations pull the flow towards zero where there is little
//! texture. Its mean errors on the three motions here are 0.77, 0.46 and 2.30
//! pixels.

use cv_video::Farneback;
use image::GrayImage;
use std::f64::consts::TAU;

const SIZE: (u32, u32) = (320, 240);

/// Waves of 35 to 45 pixels, with grey levels that change by a few per pixel.
fn scene(x: f64, y: f64) -> f64 {
    let wave = |a: f64, b: f64, phase: f64| (1.7 * TAU * (x * a + y * b) + phase).sin();
    128.0
        + 25.0 * wave(1.0 / 61.0, 1.0 / 170.0, 0.3)
        + 25.0 * wave(-1.0 / 190.0, 1.0 / 67.0, 1.1)
        + 20.0 * wave(1.0 / 107.0, -1.0 / 93.0, 2.0)
}

/// Mean error of the flow in a frame at least `inner.0` and less than `inner.1`
/// pixels from the border.
fn mean_error(motion: impl Fn(f64, f64) -> (f64, f64), inner: (u32, u32)) -> f64 {
    let (w, h) = SIZE;
    // The next frame shows the scene; the first shows where its content came from.
    let next = GrayImage::from_fn(w, h, |x, y| {
        image::Luma([scene(f64::from(x), f64::from(y)).round() as u8])
    });
    let first = GrayImage::from_fn(w, h, |x, y| {
        let (u, v) = motion(f64::from(x), f64::from(y));
        image::Luma([scene(f64::from(x) + u, f64::from(y) + v).round() as u8])
    });
    let flow = Farneback::new().compute(&first, &next).unwrap();
    let (mut sum, mut count) = (0.0, 0.0);
    for y in 0..h {
        for x in 0..w {
            let depth = x.min(y).min(w - 1 - x).min(h - 1 - y);
            if (inner.0..inner.1).contains(&depth) {
                let (u, v) = motion(f64::from(x), f64::from(y));
                let (got_u, got_v) = flow.get_motion(x, y);
                sum += (f64::from(got_u) - u).hypot(f64::from(got_v) - v);
                count += 1.0;
            }
        }
    }
    sum / count
}

#[test]
fn weak_texture_does_not_pull_the_flow_to_zero() {
    let error = mean_error(|_, _| (4.0, -2.0), (30, 120));
    assert!(error < 0.005, "a shift of (4, -2): {error}");
    let error = mean_error(|x, y| ((y - 120.0) * -0.03, (x - 160.0) * 0.03), (30, 120));
    assert!(error < 0.16, "a rotation: {error}");
}

#[test]
fn content_that_leaves_the_frame_does_not_spoil_the_border() {
    let error = mean_error(|_, _| (6.0, 3.0), (0, 20));
    assert!(error < 0.4, "{error}");
}

#[test]
fn small_and_empty_frames() {
    for (w, h) in [(0, 0), (1, 1), (1, 9), (7, 1), (2, 2), (5, 40)] {
        let frame = GrayImage::from_fn(w, h, |x, y| image::Luma([(x * 31 + y * 17) as u8]));
        let flow = Farneback::new().compute(&frame, &frame).unwrap();
        assert_eq!((flow.width, flow.height), (w, h));
        let still = flow.u.iter().chain(&flow.v).all(|v| v.abs() < 1e-3);
        assert!(still, "{w}x{h}: {:?} {:?}", flow.u, flow.v);
    }
}
