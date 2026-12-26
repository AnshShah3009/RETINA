//! `convert_rgb_to_gray` rounded down, so it was half a grey level too dark.

use cv_core::image::convert_rgb_to_gray;
use image::{Rgb, RgbImage};

/// Values of `cv2.cvtColor(..., COLOR_RGB2GRAY)`.
#[test]
fn gray_values_are_rounded_like_opencv() {
    for (rgb, want) in [
        ([255, 255, 255], 255),
        ([0, 3, 0], 2),
        ([10, 20, 30], 18),
        ([255, 0, 0], 76),
        ([0, 255, 0], 150),
        ([0, 0, 255], 29),
        ([200, 100, 51], 124),
        ([13, 200, 77], 130),
        // Close to a half, where f32 arithmetic with these weights errs.
        ([0, 245, 6], 145),
        ([0, 22, 49], 18),
    ] {
        let image = RgbImage::from_pixel(2, 2, Rgb(rgb));
        let gray = convert_rgb_to_gray(&image);
        assert!(gray.pixels().all(|p| p[0] == want), "{rgb:?}: {gray:?}");
    }
}
