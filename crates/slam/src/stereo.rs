//! Depth of single features from a rectified stereo pair.
//!
//! The tracker needs depth at a few hundred features, not a disparity image. The
//! neighbourhood of each feature is compared with every position in its range on
//! the same row of the right image, by the sum of absolute differences after
//! removing the mean of each window, so that a difference in exposure does not
//! matter. A match counts if no other position is nearly as good and if the
//! search from right to left comes back to the feature. Least squares between
//! neighbouring columns gives the fraction of a pixel.

/// A calibrated stereo pair whose images have been rectified: the same corner
/// is on the same row of both, and further left in the right one. Both cameras
/// have the intrinsics of the tracker.
///
/// ```
/// use cv_slam::StereoRig;
///
/// let rig = StereoRig::new(0.12);
/// // With a focal length of 300 pixels, 15 pixels of disparity are 2.4 m.
/// assert!((300.0 * rig.baseline / 15.0 - 2.4).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StereoRig {
    /// Distance between the two cameras, in metres. It sets the unit of the map.
    pub baseline: f64,
    /// Largest disparity searched, in pixels. The nearest depth that can be
    /// measured is `fx * baseline / max_disparity`.
    pub max_disparity: usize,
}

impl StereoRig {
    /// A rig that searches 128 pixels of disparity.
    pub fn new(baseline: f64) -> Self {
        Self {
            baseline,
            max_disparity: 128,
        }
    }

    /// Weight of a depth in the bundle adjustment. There a depth image counts as
    /// wrong by one pixel's worth, `z / fx`; a disparity that is wrong by
    /// [`DISPARITY_SIGMA`] is worth `DISPARITY_SIGMA * z / baseline` times that.
    pub(crate) fn depth_weight(&self, z: f64) -> f64 {
        (self.baseline / (DISPARITY_SIGMA * z)).min(1.0)
    }
}

/// Standard deviation of a disparity in pixels. On the 20 frames of
/// `tests/stereo.rs` the camera centres are off by 2.1 cm (root mean square)
/// with 0.17 to 0.25, and by 3.4 cm with 0.5 or 2.5 cm with 0.1.
const DISPARITY_SIGMA: f64 = 0.2;
/// Half the width of the window that is compared.
const RADIUS: usize = 5;
const AREA: usize = (2 * RADIUS + 1) * (2 * RADIUS + 1);
/// Below this disparity (pixels) an error of a tenth of a pixel is 5% of the
/// depth or more.
const MIN_DISPARITY: f64 = 2.0;
/// The next best position must differ this many times as much as the best.
const UNIQUENESS: f32 = 1.2;
/// Largest difference that may remain, as a part of how much the window varies.
/// More than this is left when the window covers two depths.
const MAX_DIFFERENCE: f32 = 0.3;
/// Smallest mean deviation of a window from its mean, in grey levels.
const MIN_CONTRAST: f32 = 2.0;

/// One image of the pair, row by row.
pub(crate) struct Image<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
}

/// Grey levels without their mean, in units of `1 / SCALE`. Integers, because
/// the compiler may add those in any order, and so many at a time.
type Window = [i16; AREA];
const SCALE: i16 = 16;

impl Image<'_> {
    /// The window around `(x, y)`, which must lie in the image.
    fn window(&self, x: usize, y: usize) -> Window {
        let mut w = [0; AREA];
        for (row, out) in w.chunks_exact_mut(2 * RADIUS + 1).enumerate() {
            let at = (y + row - RADIUS) * self.width + x - RADIUS;
            for (o, v) in out.iter_mut().zip(&self.data[at..=at + 2 * RADIUS]) {
                *o = i16::from(*v) * SCALE;
            }
        }
        let sum: i32 = w.iter().map(|v| i32::from(*v)).sum();
        let mean = (sum / AREA as i32) as i16;
        w.iter_mut().for_each(|v| *v -= mean);
        w
    }
}

fn difference(a: &Window, b: &Window) -> u32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| u32::from(a.abs_diff(*b)))
        .sum()
}

/// The position on row `y` of `image`, among the columns `from..=to`, whose
/// window looks most like `window`, or `None` if the choice is not clear.
fn search(image: &Image, window: &Window, y: usize, from: usize, to: usize) -> Option<usize> {
    let costs: Vec<u32> = (from..=to)
        .map(|x| difference(window, &image.window(x, y)))
        .collect();
    let (best, cost) = costs
        .iter()
        .enumerate()
        .min_by_key(|(_, c)| **c)
        .map(|(i, c)| (i, *c))?;
    let other = costs
        .iter()
        .enumerate()
        .filter(|(i, _)| i.abs_diff(best) > 1)
        .map(|(_, c)| *c)
        .min();
    other
        .is_none_or(|o| cost as f32 * UNIQUENESS < o as f32)
        .then_some(from + best)
}

/// The column of `right` that `window` is at, less than a pixel from `start`,
/// and what still differs there.
///
/// Between two columns the image is interpolated linearly, so the best position
/// there has a closed form. Both sides of `start` are tried: at a sharp edge the
/// gradient on one side says nothing about the other.
fn refine(right: &Image, window: &Window, start: usize, y: usize) -> Option<(f64, f32)> {
    let window = window.map(f32::from);
    let mut best: Option<(f64, f32)> = None;
    for column in [start - 1, start] {
        if column < RADIUS || column + 1 + RADIUS >= right.width {
            continue;
        }
        let a = right.window(column, y).map(f32::from);
        let b = right.window(column + 1, y).map(f32::from);
        let (mut up, mut down) = (0.0, 0.0);
        for i in 0..AREA {
            up += (b[i] - a[i]) * (window[i] - a[i]);
            down += (b[i] - a[i]) * (b[i] - a[i]);
        }
        if down <= 0.0 {
            continue;
        }
        let t = (up / down).clamp(0.0, 1.0);
        let rest = (0..AREA)
            .map(|i| (window[i] - a[i] - t * (b[i] - a[i])).abs())
            .sum();
        if best.is_none_or(|(_, r)| rest < r) {
            best = Some((column as f64 + f64::from(t), rest));
        }
    }
    best
}

/// Disparity of the point at `(x, y)` in the left image, in pixels.
pub(crate) fn disparity(
    left: &Image,
    right: &Image,
    x: f64,
    y: f64,
    max_disparity: usize,
) -> Option<f64> {
    let inside = |v: f64, size: usize| {
        let v = v.round();
        (v >= RADIUS as f64 && v + RADIUS as f64 + 1.0 <= size as f64).then_some(v as usize)
    };
    let (x, y) = (inside(x, left.width)?, inside(y, left.height)?);
    let window = left.window(x, y);
    let variation = window.iter().map(|v| f32::from(v.abs())).sum::<f32>();
    if variation < MIN_CONTRAST * f32::from(SCALE) * AREA as f32 {
        return None;
    }

    let lowest = x.saturating_sub(max_disparity).max(RADIUS);
    let found = search(right, &window, y, lowest, x)?;
    let there = right.window(found, y);
    let highest = (found + max_disparity).min(left.width - 1 - RADIUS);
    let back = search(left, &there, y, found, highest)?;
    if back.abs_diff(x) > 1 {
        return None;
    }
    let (there, rest) = refine(right, &window, found, y)?;
    let disparity = x as f64 - there;
    (disparity >= MIN_DISPARITY && rest <= MAX_DIFFERENCE * variation).then_some(disparity)
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 160;
    const H: usize = 40;

    /// Smooth random texture at any position along a row.
    fn texture(x: f64, y: usize) -> f64 {
        let y = y as f64;
        128.0
            + 40.0 * (0.61 * x + 1.3 * (0.37 * y).sin()).sin()
            + 30.0 * (0.23 * x - 0.41 * y).cos()
            + 20.0 * (0.047 * x * (1.0 + 0.01 * y) + 0.9 * y).sin()
    }

    fn image(f: impl Fn(usize, usize) -> f64) -> Vec<u8> {
        (0..W * H)
            .map(|i| f(i % W, i / W).round().clamp(0.0, 255.0) as u8)
            .collect()
    }

    fn find(left: &[u8], right: &[u8], x: f64, y: f64, max: usize) -> Option<f64> {
        let view = |data| Image {
            data,
            width: W,
            height: H,
        };
        disparity(&view(left), &view(right), x, y, max)
    }

    #[test]
    fn finds_a_fraction_of_a_pixel_under_another_exposure() {
        let left = image(|x, y| texture(x as f64, y));
        for d in [2.3, 7.0, 13.4, 21.75] {
            let right = image(|x, y| texture(x as f64 + d, y) - 25.0);
            for x in [60.0, 83.0, 110.4] {
                let got = find(&left, &right, x, 20.0, 40).expect("a match");
                assert!((got - d).abs() < 0.03, "{got} for {d} at {x}");
            }
        }
    }

    #[test]
    fn rejects_what_it_cannot_tell() {
        let left = image(|x, y| texture(x as f64, y));
        let shifted = |d: f64| image(move |x, y| texture(x as f64 + d, y));
        // Too far away, too close for the range, and outside the right image.
        assert_eq!(find(&left, &shifted(1.0), 80.0, 20.0, 40), None);
        assert_eq!(find(&left, &shifted(30.0), 80.0, 20.0, 20), None);
        assert_eq!(find(&left, &shifted(30.0), 20.0, 20.0, 40), None);
        // No texture, and a texture that repeats every 8 pixels.
        let flat = image(|_, _| 90.0);
        assert_eq!(find(&flat, &flat, 80.0, 20.0, 40), None);
        let fence = image(|x, _| if x % 8 < 4 { 60.0 } else { 180.0 });
        assert_eq!(find(&fence, &fence, 80.0, 20.0, 40), None);
        // Too near the border for a window, outside, and not a position.
        for (x, y) in [(3.0, 20.0), (80.0, 38.0), (-9.0, 20.0), (400.0, 20.0)] {
            assert_eq!(find(&left, &shifted(7.0), x, y, 40), None);
        }
        assert_eq!(find(&left, &shifted(7.0), f64::NAN, 20.0, 40), None);
        assert_eq!(find(&left, &shifted(7.0), f64::INFINITY, 20.0, 40), None);
    }
}
