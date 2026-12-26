//! Pyramidal Lucas-Kanade tracking of single points, the algorithm of Bouguet behind
//! OpenCV's `calcOpticalFlowPyrLK`.

use fearless_simd::{Level, Simd, dispatch, f32x8, prelude::*};
use nalgebra::{Matrix2, Vector2};
use rayon::prelude::*;

/// One level of a pyramid: `width * height` samples, row by row.
#[derive(Clone, Copy)]
pub struct Plane<'a> {
    width: usize,
    height: usize,
    samples: &'a [f32],
}

impl<'a> Plane<'a> {
    /// `None` if there are fewer samples than pixels, or none.
    pub fn new(width: usize, height: usize, samples: &'a [f32]) -> Option<Self> {
        let pixels = width.checked_mul(height).filter(|&n| n > 0)?;
        Some(Self {
            width,
            height,
            samples: samples.get(..pixels)?,
        })
    }

    fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }
}

/// How points are tracked.
#[derive(Clone, Copy, Debug)]
pub struct Tracking {
    /// Side of the window around a point that is compared.
    pub window_size: usize,
    /// Most steps on every level.
    pub max_iterations: usize,
    /// A level is done when a step is shorter, in pixels.
    pub epsilon: f32,
}

/// Where the points of the previous frame are in the next one, `None` for those that are
/// lost: outside of one of the frames, or without texture around them.
///
/// Both pyramids start with the frame itself, and pixel `i` of a level is pixel `2 i` of
/// the level before.
///
/// # Panics
/// If the two pyramids differ in their number of levels or in the size of a level, or
/// have no levels.
pub fn track(
    prev: &[Plane<'_>],
    next: &[Plane<'_>],
    points: &[[f32; 2]],
    tracking: &Tracking,
) -> Vec<Option<[f32; 2]>> {
    assert!(!prev.is_empty(), "a pyramid without levels");
    let sizes = |pyramid: &[Plane<'_>]| pyramid.iter().map(Plane::size).collect::<Vec<_>>();
    assert_eq!(sizes(prev), sizes(next), "pyramids of different sizes");
    let level = Level::new();
    points
        .par_iter()
        .map_init(Patches::default, |patches, &point| {
            dispatch!(level, simd => tracking.track_point(simd, prev, next, point, patches))
        })
        .collect()
}

impl Tracking {
    /// Bouguet's pyramidal LK for one feature on prebuilt pyramids.
    ///
    /// At level `L` the feature sits at `p / 2^L`. The template window of the
    /// previous frame (intensity and gradients) is sampled **bilinearly** around
    /// that fractional point; the next frame is sampled bilinearly at
    /// `p / 2^L + g + v`, where `g` is the guess carried from the coarser level
    /// and `v` the in-level residual. Each solve updates `v`; the guess passes
    /// down as `g = 2 (g + v)`.
    ///
    /// Only the pixels of the window that lie in both images count, so a point
    /// near the border keeps its coarse levels. A window had to fit completely
    /// once: 40 pixels from the border the 21 pixel window left the third level,
    /// and with it the large motions were lost without notice.
    ///
    /// The template used to be sampled at the integer `floor(p) + d` while the
    /// next frame was sampled at the fractional `p + flow + d`, so the
    /// fractional part of the point was lost: tracking against an identical
    /// frame moved (60.5, 60.5) and (60.75, 60.25) to (60, 60).
    #[inline(always)]
    fn track_point<S: Simd>(
        &self,
        simd: S,
        prev: &[Plane<'_>],
        next: &[Plane<'_>],
        point: [f32; 2],
        patches: &mut Patches,
    ) -> Option<[f32; 2]> {
        let (px, py) = (f64::from(point[0]), f64::from(point[1]));
        let (w, h) = (prev[0].width as f64, prev[0].height as f64);
        // Also false for NaN.
        let inside = |x: f64, y: f64| x >= 0.0 && x < w && y >= 0.0 && y < h;
        if !inside(px, py) {
            return None;
        }

        let mut g = Vector2::<f64>::zeros();
        for level in (0..prev.len()).rev() {
            let scale = 1.0 / (1u64 << level) as f64;
            let at = Vector2::new(px, py) * scale;
            match self.track_level(simd, &prev[level], &next[level], at, g, patches) {
                Some(found) => g = found,
                None if level == 0 => return None,
                None => {}
            }
            if level > 0 {
                g *= 2.0;
            }
        }

        let (x, y) = (px + g[0], py + g[1]);
        inside(x, y).then_some([x as f32, y as f32])
    }

    /// The motion of the feature at `at` on one level, starting from the motion `g`.
    /// `None` if the two images share too little texture around it.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn track_level<S: Simd>(
        &self,
        simd: S,
        prev: &Plane<'_>,
        next: &Plane<'_>,
        at: Vector2<f64>,
        g: Vector2<f64>,
        patches: &mut Patches,
    ) -> Option<Vector2<f64>> {
        let r = (self.window_size / 2) as i64;
        let least = ((2 * r + 1).pow(2) as usize / LEAST_SHARE).max(1);
        // The outermost pixels have no central difference.
        let window = Window::around(at, r, prev.size(), 1);
        if window.area() < least {
            return None;
        }
        patches.sample(simd, prev, at, &window);

        let mut used = window;
        let mut inverse = patches.structure_inverse(simd, &window, &used)?;
        let mut motion = g;
        let mut last = Vector2::<f64>::zeros();
        for iteration in 0..self.max_iterations {
            let there = at + motion;
            let seen = window.intersection(&Window::around(there, r, next.size(), 0));
            if seen.area() < least {
                return None;
            }
            if seen != used {
                inverse = patches.structure_inverse(simd, &window, &seen)?;
                used = seen;
            }
            let delta = inverse * patches.mismatch(simd, &window, next, there, &used);
            motion += delta;
            if delta.norm_squared() < f64::from(self.epsilon).powi(2) {
                break;
            }
            // OpenCV's oscillation guard: a step that undoes the previous one
            // means the minimum lies between them.
            if iteration > 0 && (delta + last).amax() < 0.01 {
                motion -= delta * 0.5;
                break;
            }
            last = delta;
        }
        Some(motion)
    }
}

/// A point is tracked by at least one in this many pixels of its window. In a corner
/// of the image a quarter of the window is left.
const LEAST_SHARE: usize = 5;

/// Offsets from a point, ends included, of the pixels of its window that count.
#[derive(Clone, Copy, PartialEq)]
struct Window {
    x: (i64, i64),
    y: (i64, i64),
}

impl Window {
    /// The pixels at most `r` from `at` whose samples need nothing but pixels that are
    /// `margin` or more away from the border.
    fn around(at: Vector2<f64>, r: i64, (w, h): (usize, usize), margin: i64) -> Self {
        let range = |c: f64, n: usize| {
            // Saturates, so that a motion out of all bounds gives an empty window.
            let first = c.floor() as i64;
            let low = margin.saturating_sub(first).max(-r);
            (low, (n as i64 - 2 - margin).saturating_sub(first).min(r))
        };
        Self {
            x: range(at.x, w),
            y: range(at.y, h),
        }
    }

    fn intersection(&self, other: &Self) -> Self {
        let both = |a: (i64, i64), b: (i64, i64)| (a.0.max(b.0), a.1.min(b.1));
        Self {
            x: both(self.x, other.x),
            y: both(self.y, other.y),
        }
    }

    fn columns(&self) -> usize {
        (self.x.1 - self.x.0 + 1).max(0) as usize
    }

    fn area(&self) -> usize {
        self.columns() * (self.y.1 - self.y.0 + 1).max(0) as usize
    }

    /// Where the rows of `part` start in a patch that was sampled for this window.
    #[inline(always)]
    fn starts(&self, part: &Self) -> std::iter::StepBy<std::ops::Range<usize>> {
        let (stride, left) = (self.columns(), (part.x.0 - self.x.0) as usize);
        let top = (part.y.0 - self.y.0) as usize;
        let rows = (part.y.1 - part.y.0 + 1) as usize;
        (top * stride + left..(top + rows) * stride).step_by(stride)
    }
}

const LANES: usize = 8;

/// The blocks of [`LANES`] columns that cover a row: where each starts, and how many of
/// its columns the block before it had already. A row of less than one block is one
/// block that reaches beyond it.
#[inline(always)]
fn blocks(columns: usize) -> impl Iterator<Item = (usize, usize)> {
    let last = columns.saturating_sub(LANES);
    (0..columns).step_by(LANES).map(
        #[inline(always)]
        move |start| (start.min(last), start.saturating_sub(last)),
    )
}

/// A block of a row, with zeros beyond its end.
#[inline(always)]
fn load<S: Simd>(simd: S, row: &[f32], start: usize) -> f32x8<S> {
    if let Some(block) = row.get(start..start + LANES) {
        return f32x8::from_slice(simd, block);
    }
    let mut block = [0.0; LANES];
    block[..row.len()].copy_from_slice(row);
    f32x8::from_slice(simd, &block)
}

#[inline(always)]
fn store<S: Simd>(block: f32x8<S>, row: &mut [f32], start: usize) {
    if let Some(row) = row.get_mut(start..start + LANES) {
        return block.store_slice(row);
    }
    let mut values = [0.0; LANES];
    block.store_slice(&mut values);
    let columns = row.len();
    row.copy_from_slice(&values[..columns]);
}

/// 0 for the first `seen` lanes of a block, 1 for the others.
#[inline(always)]
fn unseen<S: Simd>(simd: S, seen: usize) -> f32x8<S> {
    const STEP: [f32; 2 * LANES] = {
        let mut step = [0.0; 2 * LANES];
        let mut lane = LANES;
        while lane < 2 * LANES {
            step[lane] = 1.0;
            lane += 1;
        }
        step
    };
    f32x8::from_slice(simd, &STEP[LANES - seen..2 * LANES - seen])
}

/// Bilinear samples around a point at whole pixel offsets, which therefore all have
/// the same four weights.
struct Bilinear<'a> {
    level: &'a Plane<'a>,
    x: i64,
    y: i64,
    weights: [f32; 4],
}

impl<'a> Bilinear<'a> {
    #[inline(always)]
    fn new(level: &'a Plane<'a>, at: Vector2<f64>) -> Self {
        let (x, y) = (at.x.floor(), at.y.floor());
        let (ax, ay) = ((at.x - x) as f32, (at.y - y) as f32);
        Self {
            level,
            x: x as i64,
            y: y as i64,
            weights: [
                (1.0 - ax) * (1.0 - ay),
                ax * (1.0 - ay),
                (1.0 - ax) * ay,
                ax * ay,
            ],
        }
    }

    /// The four pixels that belong to each weight, for the row `dy` of a window.
    #[inline(always)]
    fn row(&self, dy: i64, window: &Window) -> [&'a [f32]; 4] {
        let (w, columns) = (self.level.width, window.columns());
        let first = (self.y + dy) as usize * w + (self.x + window.x.0) as usize;
        let above = &self.level.samples[first..=first + columns];
        let below = &self.level.samples[first + w..=first + w + columns];
        [
            &above[..columns],
            &above[1..],
            &below[..columns],
            &below[1..],
        ]
    }

    #[inline(always)]
    fn block<S: Simd>(&self, simd: S, [a, b, c, d]: [&[f32]; 4], start: usize) -> f32x8<S> {
        load(simd, a, start) * self.weights[0]
            + load(simd, b, start) * self.weights[1]
            + load(simd, c, start) * self.weights[2]
            + load(simd, d, start) * self.weights[3]
    }
}

/// Samples of the window of a point in the previous frame. Kept to reuse the memory.
#[derive(Default)]
struct Patches {
    /// The window with one more pixel on every side.
    wide: Vec<f32>,
    image: Vec<f32>,
    gx: Vec<f32>,
    gy: Vec<f32>,
}

impl Patches {
    /// Sample the image, and its gradients with Scharr's filter as in OpenCV: a
    /// central difference, smoothed across.
    #[inline(always)]
    fn sample<S: Simd>(&mut self, simd: S, level: &Plane<'_>, at: Vector2<f64>, window: &Window) {
        let wide = Window {
            x: (window.x.0 - 1, window.x.1 + 1),
            y: (window.y.0 - 1, window.y.1 + 1),
        };
        let bilinear = Bilinear::new(level, at);
        let stride = wide.columns();
        self.wide.resize(wide.area(), 0.0);
        for (dy, out) in (wide.y.0..).zip(self.wide.chunks_exact_mut(stride)) {
            let row = bilinear.row(dy, &wide);
            for (start, _) in blocks(stride) {
                store(bilinear.block(simd, row, start), out, start);
            }
        }

        let columns = window.columns();
        for patch in [&mut self.image, &mut self.gx, &mut self.gy] {
            patch.resize(window.area(), 0.0);
        }
        let gradients = self.gx.chunks_exact_mut(columns);
        let gradients = gradients.zip(self.gy.chunks_exact_mut(columns));
        let rows = self.image.chunks_exact_mut(columns).zip(gradients);
        for ((image, (gx, gy)), wide) in rows.zip(self.wide.windows(3 * stride).step_by(stride)) {
            let (up, rest) = wide.split_at(stride);
            let (middle, down) = rest.split_at(stride);
            image.copy_from_slice(&middle[1..][..columns]);
            for (start, _) in blocks(columns) {
                let falling = load(simd, &down[2..], start) - load(simd, &up[..columns], start);
                let rising = load(simd, &up[2..], start) - load(simd, &down[..columns], start);
                let across =
                    load(simd, &middle[2..], start) - load(simd, &middle[..columns], start);
                let along = load(simd, &down[1..][..columns], start)
                    - load(simd, &up[1..][..columns], start);
                let (near, far) = (10.0 / 32.0, 3.0 / 32.0);
                store(across * near + (falling + rising) * far, gx, start);
                store(along * near + (falling - rising) * far, gy, start);
            }
        }
    }

    /// The inverse of the structure tensor over the pixels `part` of the window, `None`
    /// where the gradients have no two directions.
    #[inline(always)]
    fn structure_inverse<S: Simd>(
        &self,
        simd: S,
        window: &Window,
        part: &Window,
    ) -> Option<Matrix2<f64>> {
        let columns = part.columns();
        let [mut xx, mut xy, mut yy] = [f32x8::splat(simd, 0.0); 3];
        for row in window.starts(part) {
            let (gx, gy) = (&self.gx[row..][..columns], &self.gy[row..][..columns]);
            for (start, seen) in blocks(columns) {
                let (x, y) = (load(simd, gx, start), load(simd, gy, start));
                let new = unseen(simd, seen);
                xx += x * x * new;
                xy += x * y * new;
                yy += y * y * new;
            }
        }
        let (xx, xy, yy) = (xx.reduce_sum(), xy.reduce_sum(), yy.reduce_sum());
        let (mut xx, mut xy, mut yy) = (f64::from(xx), f64::from(xy), f64::from(yy));
        // Along an edge the determinant is the difference of two large numbers, and
        // the rounding of `f32` sums would pass for texture.
        if xx * yy - xy * xy < 1e-2 * xx * yy {
            [xx, xy, yy] = [0.0; 3];
            for row in window.starts(part) {
                let (gx, gy) = (&self.gx[row..][..columns], &self.gy[row..][..columns]);
                for (&x, &y) in gx.iter().zip(gy) {
                    let (x, y) = (f64::from(x), f64::from(y));
                    xx += x * x;
                    xy += x * y;
                    yy += y * y;
                }
            }
        }
        // The smaller eigenvalue.
        let least = (xx + yy - ((xx - yy).powi(2) + 4.0 * xy * xy).sqrt()) / 2.0;
        if least.is_nan() || least < 1e-4 {
            return None;
        }
        Matrix2::new(xx, xy, xy, yy).try_inverse()
    }

    /// The gradients times what the previous frame has more than the next, summed over
    /// the pixels `part` of the window. The point is `at` in the next frame.
    #[inline(always)]
    fn mismatch<S: Simd>(
        &self,
        simd: S,
        window: &Window,
        next: &Plane<'_>,
        at: Vector2<f64>,
        part: &Window,
    ) -> Vector2<f64> {
        let bilinear = Bilinear::new(next, at);
        let columns = part.columns();
        let [mut sum_x, mut sum_y] = [f32x8::splat(simd, 0.0); 2];
        for (dy, row) in (part.y.0..).zip(window.starts(part)) {
            let moved = bilinear.row(dy, part);
            let (gx, gy) = (&self.gx[row..][..columns], &self.gy[row..][..columns]);
            let image = &self.image[row..][..columns];
            for (start, seen) in blocks(columns) {
                let less = load(simd, image, start) - bilinear.block(simd, moved, start);
                let less = less * unseen(simd, seen);
                sum_x += load(simd, gx, start) * less;
                sum_y += load(simd, gy, start) * less;
            }
        }
        Vector2::new(sum_x.reduce_sum().into(), sum_y.reduce_sum().into())
    }
}
