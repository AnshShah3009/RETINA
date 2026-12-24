//! `SgmMatcher` where part of the disparity range lies outside the right image.
//!
//! A disparity whose window leaves the image was given a cost of zero, the
//! best there is, so every pixel within `max_disparity` columns of the left
//! border was reported as a valid match at the far end of the range.
//! `cv2.StereoSGBM` marks those columns invalid. On 160 columns it reports
//! 32..=159 for disparities 0..=31, and 0..=127 for -32..=-1.

use cv_calib3d::stereo_matching::{SgmMatcher, StereoMatcher};
use image::{GrayImage, Luma};

const W: u32 = 160;
const H: u32 = 60;

/// Random texture seen by two cameras, `left(x) = right(x - disparity)`.
fn pair(disparity: i32) -> (GrayImage, GrayImage) {
    let texel = |x: i64, y: u32| {
        let mut h = ((x + 1000) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (y as u64 + 1).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
        h = (h ^ (h >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        (h >> 56) as u8
    };
    (
        GrayImage::from_fn(W, H, |x, y| Luma([texel(x as i64, y)])),
        GrayImage::from_fn(W, H, |x, y| Luma([texel(x as i64 + disparity as i64, y)])),
    )
}

/// Checks that columns `first..=last` hold `disparity` and all others are
/// invalid. In the corners most of the window lies outside the image, so a few
/// pixels there may be invalid too.
fn check(disparity: i32, range: (i32, i32), first: u32, last: u32) {
    let (left, right) = pair(disparity);
    let map = SgmMatcher::new()
        .with_disparity_range(range.0, range.1)
        .compute(&left, &right)
        .unwrap();
    let (mut fabricated, mut wrong, mut missing) = (0, 0, 0);
    for y in 0..H {
        for x in 0..W {
            let d = map.get(x, y);
            if x < first || x > last {
                fabricated += usize::from(!d.is_nan());
            } else if d.is_nan() {
                missing += 1;
            } else if (d - disparity as f32).abs() > 0.5 {
                wrong += 1;
            }
        }
    }
    assert_eq!(
        (fabricated, wrong),
        (0, 0),
        "disparity {disparity} in {range:?}: matches reported outside the testable columns, \
         and wrong matches inside them"
    );
    assert!(missing <= 3, "{missing} pixels without a match");
}

#[test]
fn columns_the_range_cannot_reach_are_invalid() {
    check(10, (0, 31), 31, W - 1);
    check(-10, (-32, -1), 0, W - 33);
}

/// An image narrower than the range has no testable column.
#[test]
fn an_image_narrower_than_the_range_is_all_invalid() {
    for (w, h) in [(20, 20), (2, 2)] {
        let img = GrayImage::from_pixel(w, h, Luma([90]));
        let map = SgmMatcher::new().compute(&img, &img).unwrap();
        for y in 0..h {
            for x in 0..w {
                assert!(map.get(x, y).is_nan(), "({x}, {y}) of {w}x{h}");
            }
        }
    }
}
