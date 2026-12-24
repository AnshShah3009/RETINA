//! `SgmMatcher` on rendered scenes with a known disparity.
//!
//! The first version compared 3x3 blocks by their absolute differences and
//! reported whole pixels without any check. On the Middlebury 2014 training
//! set 49 of 100 pixels were wrong by more than one pixel. Now 9 are, but the
//! parameters were chosen on that set. On 27 scenes from 2005 and 2006 it is
//! 4.6 of 100, against 6.3 for the best mode of `cv2.StereoSGBM`.

use cv_calib3d::stereo_matching::{DisparityMap, SgmMatcher, StereoMatcher};
use image::{GrayImage, Luma};

const W: u32 = 240;
const H: u32 = 120;

/// A smooth random texture with details of about four pixels.
fn texture(x: f64, y: f64) -> f64 {
    let node = |x: i64, y: i64| {
        let mut h = ((x + 1000) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ ((y + 1000) as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
        h = (h ^ (h >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        (h >> 56) as f64
    };
    let (x, y) = (x / 4.0, y / 4.0);
    let (x0, y0) = (x.floor(), y.floor());
    let ease = |t: f64| t * t * (3.0 - 2.0 * t);
    let (a, b) = (ease(x - x0), ease(y - y0));
    let (i, j) = (x0 as i64, y0 as i64);
    let top = node(i, j) * (1.0 - a) + node(i + 1, j) * a;
    let bottom = node(i, j + 1) * (1.0 - a) + node(i + 1, j + 1) * a;
    top * (1.0 - b) + bottom * b
}

/// Two cameras looking at a wall with the given disparity.
fn wall(disparity: f64) -> (GrayImage, GrayImage) {
    let view = |shift: f64| {
        GrayImage::from_fn(W, H, |x, y| {
            Luma([texture(f64::from(x) + shift, f64::from(y)).round() as u8])
        })
    };
    (view(0.0), view(disparity))
}

fn matcher() -> SgmMatcher {
    SgmMatcher::new().with_disparity_range(0, 31)
}

/// The median and the share of valid pixels in the columns that can match.
fn summary(map: &DisparityMap) -> (f32, f64) {
    let all = (W - 31) * H;
    let mut valid: Vec<f32> = map.data.iter().copied().filter(|d| !d.is_nan()).collect();
    valid.sort_by(f32::total_cmp);
    (valid[valid.len() / 2], valid.len() as f64 / f64::from(all))
}

/// The fraction leans toward whole pixels, as it does for `cv2.StereoSGBM`.
#[test]
fn disparities_have_a_fraction() {
    for disparity in [7.0, 7.25, 7.5, 7.7] {
        let (left, right) = wall(disparity);
        let map = matcher().compute(&left, &right).unwrap();
        let (median, valid) = summary(&map);
        assert!(
            (f64::from(median) - disparity).abs() < 0.24 && valid > 0.95,
            "{disparity}: median {median}, valid {valid}"
        );
    }
}

/// One camera gets half the light, and its image is compressed.
#[test]
fn the_cameras_need_not_agree_on_brightness() {
    let (left, mut right) = wall(9.0);
    for p in right.pixels_mut() {
        p[0] = 20 + p[0] / 2;
    }
    let map = matcher().compute(&left, &right).unwrap();
    let (median, valid) = summary(&map);
    assert!(
        (median - 9.0).abs() < 0.1 && valid > 0.95,
        "{median}, {valid}"
    );
}

/// A box in front of a wall. The strip to its left is hidden from the right
/// camera, so there is nothing to find.
#[test]
fn what_one_camera_cannot_see_has_no_disparity() {
    let (near, far) = (20.0, 6.0);
    let inside = |x: f64, y: u32| (100.0..170.0).contains(&x) && (30..90).contains(&y);
    let left = GrayImage::from_fn(W, H, |x, y| {
        let (x, v) = (f64::from(x), f64::from(y));
        let at_box = texture(x + 5000.0, v);
        Luma([if inside(x, y) { at_box } else { texture(x, v) } as u8])
    });
    let right = GrayImage::from_fn(W, H, |x, y| {
        let (x, v) = (f64::from(x), f64::from(y));
        let at_box = texture(x + near + 5000.0, v);
        Luma([if inside(x + near, y) {
            at_box
        } else {
            texture(x + far, v)
        } as u8])
    });
    let map = matcher().compute(&left, &right).unwrap();
    let share = |columns: std::ops::Range<u32>, wanted: &dyn Fn(f32) -> bool| {
        let n = columns.len() * 40;
        let hits = columns
            .flat_map(|x| (40..80).map(move |y| (x, y)))
            .filter(|&(x, y)| wanted(map.get(x, y)))
            .count();
        hits as f64 / n as f64
    };
    let close = |to: f64| move |d: f32| (f64::from(d) - to).abs() <= 0.5;
    assert!(share(104..166, &close(near)) > 0.95, "the box");
    assert!(share(40..80, &close(far)) > 0.95, "the wall");
    // 14 columns are hidden; the window blurs both of its ends.
    let made_up = share(88..98, &|d| {
        !d.is_nan() && !close(far)(d) && !close(near)(d)
    });
    let kept = share(88..98, &|d| !d.is_nan());
    assert!(made_up < 0.05 && kept < 0.3, "{made_up} {kept}");
}

/// Without texture every disparity is as good as the next one.
#[test]
fn an_even_surface_has_no_disparity() {
    let image = GrayImage::from_pixel(W, H, Luma([90]));
    let map = matcher().compute(&image, &image).unwrap();
    assert!(map.data.iter().all(|d| d.is_nan()));
}

#[test]
fn penalties_that_do_not_fit_are_an_error() {
    let (left, right) = wall(3.0);
    for (p1, p2) in [(20, 10), (1, 4001)] {
        let matcher = matcher().with_penalties(p1, p2);
        assert!(matcher.compute(&left, &right).is_err(), "{p1}, {p2}");
    }
    let most = matcher().with_penalties(4000, 4000);
    assert!(most.compute(&left, &right).is_ok());
}
