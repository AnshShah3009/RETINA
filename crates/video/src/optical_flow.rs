//! Optical Flow Algorithms
//!
//! Implements various optical flow estimation methods:
//! - Lucas-Kanade: Sparse optical flow for corner tracking
//! - Farneback: Dense optical flow using polynomial expansion

mod farneback;

pub use farneback::Farneback;

use crate::{MotionField, Result};
use cv_core::KeyPoint;
use fearless_simd::{Level, Simd, dispatch, f32x8, prelude::*};
use image::GrayImage;
use nalgebra::{Matrix2, Vector2};
use rayon::prelude::*;

/// Lucas-Kanade optical flow tracker
///
/// Sparse optical flow that tracks feature points between frames
pub struct LucasKanade {
    pub window_size: usize,
    pub max_iterations: usize,
    pub epsilon: f32,
    pub pyramid_levels: usize,
}

impl Default for LucasKanade {
    fn default() -> Self {
        Self {
            window_size: 21,
            max_iterations: 30,
            epsilon: 0.01,
            pyramid_levels: 3,
        }
    }
}

impl LucasKanade {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_window_size(mut self, size: usize) -> Self {
        self.window_size = size;
        self
    }

    pub fn with_pyramid_levels(mut self, levels: usize) -> Self {
        self.pyramid_levels = levels;
        self
    }

    /// Track a single point using pyramidal iterative Lucas-Kanade (Bouguet's
    /// algorithm, as in OpenCV's `calcOpticalFlowPyrLK`).
    ///
    /// Builds Gaussian image pyramids for both frames and performs coarse-to-fine
    /// tracking with iterative refinement at each pyramid level. To track many
    /// points use [`Self::track_points`], which builds the pyramids once.
    ///
    /// Returns `None` when the frames are not the same size. Level `L` of the
    /// pyramid is `frame / 2^L`, so frames of different sizes give two pyramids
    /// that are *different scalings* of the scene: the coordinate `p / 2^L`
    /// names one point in the previous frame and a different point in the next,
    /// and the answer is meaningless rather than merely imprecise. Frames of
    /// unequal size reach this from a capture whose resolution changes
    /// mid-stream (`cv-videoio`'s PNG-sequence backend reads every image in a
    /// directory, whatever its size), so the mismatch is declined the same way
    /// any other untrackable feature is.
    pub fn track_point(
        &self,
        prev_frame: &GrayImage,
        next_frame: &GrayImage,
        point: (f32, f32),
    ) -> Option<(f32, f32)> {
        if !frames_match(prev_frame, next_frame) {
            return None;
        }
        self.track_points(prev_frame, next_frame, &[point])[0]
    }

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
    fn track_in_pyramids<S: Simd>(
        &self,
        simd: S,
        prev_pyr: &[LkLevel],
        next_pyr: &[LkLevel],
        point: (f32, f32),
        patches: &mut Patches,
    ) -> Option<(f32, f32)> {
        let (px, py) = (f64::from(point.0), f64::from(point.1));
        let (w, h) = (prev_pyr[0].w as f64, prev_pyr[0].h as f64);
        // Also false for NaN.
        let inside = |x: f64, y: f64| x >= 0.0 && x < w && y >= 0.0 && y < h;
        if !inside(px, py) {
            return None;
        }

        let mut g = Vector2::<f64>::zeros();
        for level in (0..prev_pyr.len()).rev() {
            let scale = 1.0 / (1u64 << level) as f64;
            let at = Vector2::new(px, py) * scale;
            match self.track_level(simd, &prev_pyr[level], &next_pyr[level], at, g, patches) {
                Some(found) => g = found,
                None if level == 0 => return None,
                None => {}
            }
            if level > 0 {
                g *= 2.0;
            }
        }

        let (x, y) = (px + g[0], py + g[1]);
        inside(x, y).then_some((x as f32, y as f32))
    }

    /// The motion of the feature at `at` on one level, starting from the motion `g`.
    /// `None` if the two images share too little texture around it.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn track_level<S: Simd>(
        &self,
        simd: S,
        prev: &LkLevel,
        next: &LkLevel,
        at: Vector2<f64>,
        g: Vector2<f64>,
        patches: &mut Patches,
    ) -> Option<Vector2<f64>> {
        let r = (self.window_size / 2) as i64;
        let least = ((2 * r + 1).pow(2) as usize / LEAST_SHARE).max(1);
        // The outermost pixels have no central difference.
        let window = Window::around(at, r, (prev.w, prev.h), 1);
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
            let seen = window.intersection(&Window::around(there, r, (next.w, next.h), 0));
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

    /// Single-pass (non-iterative, non-pyramidal) Lucas-Kanade tracking.
    ///
    /// This is the original simple implementation kept as a fallback.
    /// It computes a single gradient solve with no pyramid and no iteration.
    ///
    /// Returns `None` when the frames are not the same size: the solve indexes
    /// the next frame at the previous frame's coordinates, so a smaller next
    /// frame was read out of bounds (a panic), and a larger one was compared
    /// against unrelated pixels.
    pub fn track_point_single_pass(
        &self,
        prev_frame: &GrayImage,
        next_frame: &GrayImage,
        point: (f32, f32),
    ) -> Option<(f32, f32)> {
        if !frames_match(prev_frame, next_frame) {
            return None;
        }
        let (x, y) = point;
        let half_window = (self.window_size / 2) as i32;

        // Check if point is within valid region
        if x < half_window as f32
            || x >= (prev_frame.width() as i32 - half_window) as f32
            || y < half_window as f32
            || y >= (prev_frame.height() as i32 - half_window) as f32
        {
            return None;
        }

        // Compute spatial gradients in prev_frame
        let mut a: Matrix2<f64> = Matrix2::zeros();
        let mut b: Vector2<f64> = Vector2::zeros();

        for dy in -half_window..=half_window {
            for dx in -half_window..=half_window {
                let px = (x as i32 + dx) as u32;
                let py = (y as i32 + dy) as u32;

                // Compute gradients using central differences
                let ix = compute_gradient_x(prev_frame, px, py);
                let iy = compute_gradient_y(prev_frame, px, py);
                let it = compute_temporal_gradient(prev_frame, next_frame, px, py);

                // Build system: [ix^2   ix*iy] [u] = [-ix*it]
                //               [ix*iy  iy^2 ] [v]   [-iy*it]
                a[(0, 0)] += (ix * ix) as f64;
                a[(0, 1)] += (ix * iy) as f64;
                a[(1, 0)] += (ix * iy) as f64;
                a[(1, 1)] += (iy * iy) as f64;

                b[0] += -(ix * it) as f64;
                b[1] += -(iy * it) as f64;
            }
        }

        // Solve for optical flow: A * [u, v]^T = b
        let a_inv = a.try_inverse()?;
        let flow = a_inv * b;

        Some((x + flow[0] as f32, y + flow[1] as f32))
    }

    /// Track multiple points.
    ///
    /// Both pyramids are built once for the whole batch, not once per point.
    pub fn track_points(
        &self,
        prev_frame: &GrayImage,
        next_frame: &GrayImage,
        points: &[(f32, f32)],
    ) -> Vec<Option<(f32, f32)>> {
        if points.is_empty() {
            return Vec::new();
        }
        // Declined for the same reason as `track_point`: the two pyramids are
        // different scalings of the scene, so no point has a meaning across
        // them.
        if !frames_match(prev_frame, next_frame) {
            return vec![None; points.len()];
        }
        let prev_pyr = build_lk_pyramid(prev_frame, self.pyramid_levels);
        let next_pyr = build_lk_pyramid(next_frame, self.pyramid_levels);
        let level = Level::new();
        points
            .par_iter()
            .map_init(Patches::default, |patches, &p| {
                dispatch!(level, simd => {
                 self.track_in_pyramids(simd, &prev_pyr, &next_pyr, p, patches)
                })
            })
            .collect()
    }

    /// Track keypoints (pyramids built once per call, as in [`Self::track_points`]).
    pub fn track_keypoints(
        &self,
        prev_frame: &GrayImage,
        next_frame: &GrayImage,
        keypoints: &[KeyPoint],
    ) -> Vec<Option<KeyPoint>> {
        let points: Vec<(f32, f32)> = keypoints
            .iter()
            .map(|kp| (kp.x as f32, kp.y as f32))
            .collect();
        self.track_points(prev_frame, next_frame, &points)
            .into_iter()
            .zip(keypoints)
            .map(|(t, kp)| {
                t.map(|(x, y)| {
                    KeyPoint::new(x as f64, y as f64)
                        .with_size(kp.size)
                        .with_angle(kp.angle)
                })
            })
            .collect()
    }
}

/// Compute x gradient using central differences
fn compute_gradient_x(img: &GrayImage, x: u32, y: u32) -> f32 {
    let width = img.width();
    let xp = (x + 1).min(width - 1);
    let xm = x.saturating_sub(1);

    (img.get_pixel(xp, y)[0] as f32 - img.get_pixel(xm, y)[0] as f32) / 2.0
}

/// Compute y gradient using central differences
fn compute_gradient_y(img: &GrayImage, x: u32, y: u32) -> f32 {
    let height = img.height();
    let yp = (y + 1).min(height - 1);
    let ym = y.saturating_sub(1);

    (img.get_pixel(x, yp)[0] as f32 - img.get_pixel(x, ym)[0] as f32) / 2.0
}

/// Compute temporal gradient (frame difference)
fn compute_temporal_gradient(prev: &GrayImage, next: &GrayImage, x: u32, y: u32) -> f32 {
    next.get_pixel(x, y)[0] as f32 - prev.get_pixel(x, y)[0] as f32
}

/// One pyramid level in f32.
struct LkLevel {
    w: usize,
    h: usize,
    img: Vec<f32>,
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
    level: &'a LkLevel,
    x: i64,
    y: i64,
    weights: [f32; 4],
}

impl<'a> Bilinear<'a> {
    #[inline(always)]
    fn new(level: &'a LkLevel, at: Vector2<f64>) -> Self {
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
        let (w, columns) = (self.level.w, window.columns());
        let first = (self.y + dy) as usize * w + (self.x + window.x.0) as usize;
        let above = &self.level.img[first..=first + columns];
        let below = &self.level.img[first + w..=first + w + columns];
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
    fn sample<S: Simd>(&mut self, simd: S, level: &LkLevel, at: Vector2<f64>, window: &Window) {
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
        let (xx, xy, yy) = (f64::from(xx), f64::from(xy), f64::from(yy));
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
        next: &LkLevel,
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

/// OpenCV-style `pyrDown`: 5-tap binomial `[1 4 6 4 1] / 16` blur with
/// reflect-101 border, keeping even pixels, size `ceil(w/2) x ceil(h/2)`.
/// Pixel `i` of level `L+1` is pixel `2i` of level `L`, so a point `p` at level
/// 0 is exactly `p / 2^L` at level `L`. Kept in f32 to avoid requantising.
pub(crate) fn pyr_down(src: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    const K: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    // Sample `2 * i - 2 + k` of `n`.
    let tap = |i: usize, k: usize, n: usize| -> usize {
        let j = (2 * i + k).abs_diff(2);
        if j < n {
            j
        } else {
            (2 * (n - 1)).saturating_sub(j)
        }
    };
    let nw = w.div_ceil(2);
    let nh = h.div_ceil(2);
    if nw == 0 || nh == 0 {
        return (Vec::new(), nw, nh);
    }
    // Horizontal pass at even columns only.
    let mut tmp = vec![0.0f32; nw * h];
    tmp.par_chunks_mut(nw)
        .zip(src.par_chunks(w))
        .for_each(|(out, src)| {
            for (out, s) in out[1..].iter_mut().zip(src.windows(5).step_by(2)) {
                *out = K[0] * s[0] + K[1] * s[1] + K[2] * s[2] + K[3] * s[3] + K[4] * s[4];
            }
            // The columns whose window leaves the row.
            for ox in [0, nw.saturating_sub(2), nw - 1] {
                out[ox] = (0..5).fold(0.0, |acc, k| acc + K[k] * src[tap(ox, k, w)]);
            }
        });
    let mut out = vec![0.0f32; nw * nh];
    out.par_chunks_mut(nw).enumerate().for_each(|(oy, out)| {
        for (k, wk) in K.iter().enumerate() {
            let row = &tmp[tap(oy, k, h) * nw..][..nw];
            for (out, v) in out.iter_mut().zip(row) {
                *out += wk * v;
            }
        }
    });
    (out, nw, nh)
}

/// Whether two frames describe a scene at the same scale.
///
/// Sparse LK correlates a window of the previous frame with the next frame at
/// the *same* coordinates, and every pyramid level is a division of the frame
/// by `2^L`. Frames of different sizes therefore give pyramids that are
/// different scalings of the scene: the coordinate `p / 2^L` names one point in
/// the previous frame and another in the next. `Farneback::compute` rejects such
/// a pair with `DimensionMismatch`; sparse LK reports the feature as
/// untrackable, which is the same outcome as any other unusable feature.
///
/// This is reachable from a real capture: `cv-videoio`'s PNG-sequence backend
/// reads every image in a directory, so a directory holding two recordings at
/// different resolutions yields a stream whose frame size changes mid-stream.
fn frames_match(prev_frame: &GrayImage, next_frame: &GrayImage) -> bool {
    prev_frame.dimensions() == next_frame.dimensions()
}

/// Build an f32 Gaussian pyramid, level 0 = finest.
fn build_lk_pyramid(img: &GrayImage, levels: usize) -> Vec<LkLevel> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let base: Vec<f32> = img.as_raw().iter().map(|&v| v as f32).collect();
    let mut pyr = vec![LkLevel { w, h, img: base }];
    for _ in 1..levels.max(1) {
        let last = pyr.last().unwrap();
        let (img, nw, nh) = pyr_down(&last.img, last.w, last.h);
        pyr.push(LkLevel { w: nw, h: nh, img });
    }
    pyr
}

/// Convenience function for sparse optical flow
pub fn calc_optical_flow_lk(
    prev_frame: &GrayImage,
    next_frame: &GrayImage,
    points: &[(f32, f32)],
) -> Vec<Option<(f32, f32)>> {
    let lk = LucasKanade::new();
    lk.track_points(prev_frame, next_frame, points)
}

/// Convenience function for dense optical flow
pub fn calc_optical_flow_farneback(
    prev_frame: &GrayImage,
    next_frame: &GrayImage,
) -> Result<MotionField> {
    let fb = Farneback::new();
    fb.compute(prev_frame, next_frame)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn create_moving_square(prev_pos: (u32, u32), next_pos: (u32, u32)) -> (GrayImage, GrayImage) {
        let width = 100u32;
        let height = 100u32;
        let square_size = 20u32;

        let mut prev = GrayImage::new(width, height);
        let mut next = GrayImage::new(width, height);

        // Fill with black
        for y in 0..height {
            for x in 0..width {
                prev.put_pixel(x, y, Luma([0]));
                next.put_pixel(x, y, Luma([0]));
            }
        }

        // Draw square
        for y in 0..square_size {
            for x in 0..square_size {
                let px = (prev_pos.0 + x).min(width - 1);
                let py = (prev_pos.1 + y).min(height - 1);
                prev.put_pixel(px, py, Luma([255]));

                let nx = (next_pos.0 + x).min(width - 1);
                let ny = (next_pos.1 + y).min(height - 1);
                next.put_pixel(nx, ny, Luma([255]));
            }
        }

        (prev, next)
    }

    /// The pyramid step as it was before it ran on rows.
    fn pyr_down_by_pixel(src: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
        const K: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
        let reflect = |i: isize, n: usize| -> usize {
            if n == 1 {
                return 0;
            }
            let n = n as isize;
            let mut i = i;
            if i < 0 {
                i = -i;
            }
            if i >= n {
                i = 2 * (n - 1) - i;
            }
            i.clamp(0, n - 1) as usize
        };
        let nw = w.div_ceil(2);
        let nh = h.div_ceil(2);
        // Horizontal pass at even columns only.
        let mut tmp = vec![0.0f32; nw * h];
        for y in 0..h {
            for ox in 0..nw {
                let cx = (2 * ox) as isize;
                let mut acc = 0.0;
                for (k, wk) in K.iter().enumerate() {
                    acc += wk * src[y * w + reflect(cx + k as isize - 2, w)];
                }
                tmp[y * nw + ox] = acc;
            }
        }
        let mut out = vec![0.0f32; nw * nh];
        for oy in 0..nh {
            let cy = (2 * oy) as isize;
            for x in 0..nw {
                let mut acc = 0.0;
                for (k, wk) in K.iter().enumerate() {
                    acc += wk * tmp[reflect(cy + k as isize - 2, h) * nw + x];
                }
                out[oy * nw + x] = acc;
            }
        }
        (out, nw, nh)
    }

    #[test]
    fn pyr_down_by_rows_gives_the_same_bits() {
        for w in 1..12 {
            for h in 1..9 {
                let src: Vec<f32> = (0..w * h).map(|i| (i * i % 97) as f32 * 0.37).collect();
                assert_eq!(
                    pyr_down(&src, w, h),
                    pyr_down_by_pixel(&src, w, h),
                    "{w}x{h}"
                );
            }
        }
    }

    #[test]
    fn test_lucas_kanade() {
        let (prev, next) = create_moving_square((40, 40), (50, 40));

        // Track a point on the square
        let points = vec![(50.0, 50.0)];
        let lk = LucasKanade::new();

        let tracked = lk.track_points(&prev, &next, &points);

        assert!(tracked[0].is_some(), "Should track the point successfully");
        let (x, y) = tracked[0].unwrap();

        // Just verify tracking works and produces a result
        // Exact motion estimation depends on many factors
        println!("Tracked point from (50, 50) to ({:.1}, {:.1})", x, y);
    }

    #[test]
    fn test_farneback() {
        let (prev, next) = create_moving_square((40, 40), (50, 40));

        let fb = Farneback::new().with_pyramid_levels(2).with_window_size(11);

        let flow = fb.compute(&prev, &next).unwrap();

        // Check flow in the square region
        let (u, v) = flow.get_motion(50, 50);
        println!("Flow at center: u={}, v={}", u, v);

        // Should detect rightward motion
        assert!(u > 0.0, "Expected positive horizontal flow");
    }

    /// Farneback must estimate the *magnitude* of the motion, not merely its
    /// sign.
    ///
    /// The existing `test_farneback` only asserts `u > 0.0`, which passes for a
    /// field of almost any size in the right direction. This one shifts a textured
    /// image by a known amount and checks the estimate against it.
    #[test]
    fn probe_farneback_magnitude() {
        let shift = 10.0;
        let (prev, next) = shifted_pair(160, 120, shift, 0.0);
        let fb = Farneback::new().with_pyramid_levels(3).with_window_size(11);
        let flow = fb.compute(&prev, &next).unwrap();
        for y in 30..90u32 {
            for x in 30..120u32 {
                let (u, v) = flow.get_motion(x, y);
                let error = (f64::from(u) - shift).hypot(f64::from(v));
                assert!(
                    error < 0.1,
                    "({u}, {v}) at ({x}, {y}) for a shift of {shift} px"
                );
            }
        }
    }

    /// Textured frame pair where `next(x, y) = prev(x - shift, y)`.
    fn translated_texture(w: u32, h: u32, shift: i32) -> (GrayImage, GrayImage) {
        let mut prev = GrayImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let v = (x.wrapping_mul(37).wrapping_add(y.wrapping_mul(91)) % 255) as u8;
                prev.put_pixel(x, y, Luma([v]));
            }
        }
        let mut next = GrayImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let sx = x as i32 - shift;
                let v = if sx >= 0 && (sx as u32) < w {
                    prev.get_pixel(sx as u32, y)[0]
                } else {
                    0
                };
                next.put_pixel(x, y, Luma([v]));
            }
        }
        (prev, next)
    }

    fn mean_horizontal(flow: &crate::MotionField) -> f64 {
        let mut sum = 0.0f64;
        let mut n = 0u64;
        for y in 30..70u32 {
            for x in 40..90u32 {
                sum += flow.get_motion(x, y).0 as f64;
                n += 1;
            }
        }
        sum / n as f64
    }

    fn farneback_mean_u(
        prev: &GrayImage,
        next: &GrayImage,
        iterations: usize,
        pyramid_levels: usize,
    ) -> f64 {
        let mut fb = Farneback::new();
        fb.iterations = iterations;
        fb.pyramid_levels = pyramid_levels;
        mean_horizontal(&fb.compute(prev, next).unwrap())
    }

    /// Later iterations must see a residual. Sampling both polynomial expansions
    /// at the same pixel makes every iteration recompute the full displacement
    /// and `flow += d` scales it: 3 iterations is then exactly 3× one iteration,
    /// and a 1 px shift comes back near 3 px.
    #[test]
    fn farneback_iterations_refine_residual_not_scale_flow() {
        let (prev, next) = translated_texture(120, 100, 10);
        let u1 = farneback_mean_u(&prev, &next, 1, 3);
        let u3 = farneback_mean_u(&prev, &next, 3, 3);
        assert!(
            (u3 - 3.0 * u1).abs() > 0.5,
            "3 iterations ({u3:.3}) is an exact multiple of 1 iteration ({u1:.3}); \
             iterations scaled the displacement instead of refining a residual"
        );

        let (prev, next) = translated_texture(120, 100, 1);
        let u = farneback_mean_u(&prev, &next, 3, 1);
        assert!(
            (u - 1.0).abs() < 0.75,
            "1 px shift reported as {u:.3}, not near 1 px"
        );
        assert!(
            (u - 3.0).abs() > 1.0,
            "1 px shift reported as {u:.3}, which is the 3-iteration scaling"
        );
    }

    #[test]
    fn test_optical_flow_lk_accuracy() {
        // Create a textured patch and shift it by (5, 0) pixels.
        // Track a point in the center and verify displacement is ~5px.
        let width = 120u32;
        let height = 120u32;
        let shift = 5i32;

        // Build a checkerboard-like texture so gradients are well-defined.
        let mut prev = GrayImage::new(width, height);
        let mut next = GrayImage::new(width, height);

        for y in 0..height {
            for x in 0..width {
                // 8x8 checkerboard pattern
                let cx = (x / 8) % 2;
                let cy = (y / 8) % 2;
                let val = if cx ^ cy == 1 { 200u8 } else { 55u8 };
                prev.put_pixel(x, y, Luma([val]));
            }
        }

        // Shift entire texture rightward by `shift` pixels
        for y in 0..height {
            for x in 0..width {
                let sx = (x as i32 - shift).clamp(0, width as i32 - 1) as u32;
                let val = prev.get_pixel(sx, y)[0];
                next.put_pixel(x, y, Luma([val]));
            }
        }

        let lk = LucasKanade::new()
            .with_window_size(21)
            .with_pyramid_levels(3);
        let point = (60.0f32, 60.0f32);
        let tracked = lk.track_point(&prev, &next, point);

        assert!(tracked.is_some(), "LK should successfully track the point");
        let (nx, _ny) = tracked.unwrap();
        let dx = nx - point.0;
        println!(
            "LK tracked ({:.1},{:.1}) -> ({:.1},{:.1}), dx={:.2}",
            point.0, point.1, nx, _ny, dx
        );
        assert!(
            (dx - shift as f32).abs() < 2.0,
            "Tracked horizontal displacement {:.2} should be within 2px of {}",
            dx,
            shift
        );
    }

    #[test]
    fn test_farneback_flow_magnitude() {
        // Shift a square rightward by 10px and verify the Farneback dense
        // flow field detects positive horizontal motion. We sample the
        // overlapping interior of the square in both frames and check that
        // mean flow is positive and that the max flow magnitude exceeds 1px.
        let shift = 10u32;
        let (prev, next) = create_moving_square((30, 40), (30 + shift, 40));

        let fb = Farneback::new().with_pyramid_levels(2).with_window_size(11);
        let flow = fb.compute(&prev, &next).unwrap();

        // Sample a strip in the overlap region of the two square positions
        let mut sum_u = 0.0f64;
        let mut count = 0u32;
        for y in 45..55 {
            for x in (30 + shift)..50 {
                let (u, _v) = flow.get_motion(x, y);
                sum_u += u as f64;
                count += 1;
            }
        }
        let mean_u = sum_u / count as f64;

        // Collect magnitudes only for pixels that have finite, moderate flow
        let mag = flow.magnitude();
        let valid_mags: Vec<f32> = mag
            .iter()
            .copied()
            .filter(|m| m.is_finite() && *m < 1e6)
            .collect();
        let max_valid_mag = valid_mags.iter().cloned().fold(0.0f32, f32::max);

        println!(
            "Farneback mean horizontal flow in shifted region: {:.2}, max valid magnitude: {:.2}",
            mean_u, max_valid_mag
        );
        // The dense flow should detect positive horizontal motion in the shifted region
        assert!(
            mean_u > 0.0,
            "Mean horizontal flow {:.2} in shifted region should be positive",
            mean_u,
        );
        // The maximum valid flow magnitude should be substantial (> 1px)
        assert!(
            max_valid_mag > 1.0,
            "Max valid flow magnitude {:.2} should be > 1.0 for a {}-px shift",
            max_valid_mag,
            shift
        );
    }

    // -----------------------------------------------------------------------
    // GAPS g-i2: sub-pixel accuracy of pyramidal LK (Bouguet / OpenCV
    // calcOpticalFlowPyrLK). The template must be sampled at the feature's
    // fractional position, not at floor(x).
    // -----------------------------------------------------------------------

    /// Smooth band-limited texture (wavelengths 29-53 px), evaluated
    /// analytically so a sub-pixel shift is exact up to u8 quantisation.
    fn smooth_texture(x: f64, y: f64) -> f64 {
        use std::f64::consts::TAU;
        128.0
            + 45.0 * (TAU * (x / 37.0 + y / 53.0)).sin()
            + 40.0 * (TAU * (x / 43.0 - y / 29.0)).cos()
            + 30.0 * (TAU * (x / 31.0 + y / 47.0) + 1.0).sin()
    }

    /// `prev(x, y) = f(x, y)`, `next(x, y) = f(x - dx, y - dy)`.
    fn shifted_pair(w: u32, h: u32, dx: f64, dy: f64) -> (GrayImage, GrayImage) {
        let prev = GrayImage::from_fn(w, h, |x, y| {
            Luma([smooth_texture(x as f64, y as f64).round() as u8])
        });
        let next = GrayImage::from_fn(w, h, |x, y| {
            Luma([smooth_texture(x as f64 - dx, y as f64 - dy).round() as u8])
        });
        (prev, next)
    }

    #[test]
    fn lk_identical_frames_keep_subpixel_points() {
        let (img, _) = shifted_pair(128, 128, 0.0, 0.0);
        for levels in [1usize, 3] {
            let lk = LucasKanade::new().with_pyramid_levels(levels);
            for pt in [(60.5f32, 60.5f32), (60.75, 60.25), (63.3, 58.9)] {
                let (x, y) = lk.track_point(&img, &img, pt).expect("trackable");
                assert!(
                    (x - pt.0).abs() < 1e-3 && (y - pt.1).abs() < 1e-3,
                    "{levels} level(s): identical frames moved {pt:?} to ({x}, {y})"
                );
            }
        }
    }

    #[test]
    fn lk_subpixel_shift_converges_monotonically() {
        let truth = (2.3f64, -1.7f64);
        let (prev, next) = shifted_pair(128, 128, truth.0, truth.1);
        let pt = (64.0f32, 64.0f32);
        let mut errs = Vec::new();
        for iters in [1usize, 2, 3, 5, 10, 20] {
            let mut lk = LucasKanade::new().with_pyramid_levels(1);
            lk.max_iterations = iters;
            let (x, y) = lk.track_point(&prev, &next, pt).expect("trackable");
            let f = (x as f64 - pt.0 as f64, y as f64 - pt.1 as f64);
            let e = ((f.0 - truth.0).powi(2) + (f.1 - truth.1).powi(2)).sqrt();
            println!("iters {iters:>2}: flow ({:.4}, {:.4}) err {e:.4}", f.0, f.1);
            errs.push((iters, f, e));
        }
        for w in errs.windows(2) {
            assert!(
                w[1].2 <= w[0].2 + 1e-3,
                "error grew with budget: {} iters {:.4} -> {} iters {:.4}",
                w[0].0,
                w[0].2,
                w[1].0,
                w[1].2
            );
        }
        for (iters, f, e) in &errs {
            if *iters >= 5 {
                assert!(
                    *e < 0.02,
                    "{iters} iters: flow {f:?} is {e:.4} px from {truth:?}"
                );
            }
        }
        let (f10, f20) = (errs[4].1, errs[5].1);
        assert!((f10.0 - f20.0).abs() < 1e-3 && (f10.1 - f20.1).abs() < 1e-3);
    }

    #[test]
    fn lk_pyramid_recovers_large_subpixel_shift() {
        let truth = (9.6f64, -4.3f64);
        let (prev, next) = shifted_pair(192, 160, truth.0, truth.1);
        let lk = LucasKanade::new().with_pyramid_levels(3);
        let pts = [(96.0f32, 80.0f32), (90.4, 77.7)];
        let tracked = lk.track_points(&prev, &next, &pts);
        for (pt, t) in pts.iter().zip(&tracked) {
            let (x, y) = t.expect("trackable");
            let f = (x as f64 - pt.0 as f64, y as f64 - pt.1 as f64);
            let e = ((f.0 - truth.0).powi(2) + (f.1 - truth.1).powi(2)).sqrt();
            println!("pyramid {pt:?}: flow ({:.4}, {:.4}) err {e:.4}", f.0, f.1);
            assert!(
                e < 0.02,
                "pyramid track of {pt:?}: flow {f:?}, truth {truth:?}"
            );
            // Batch and single-point paths must agree exactly.
            assert_eq!(Some((x, y)), lk.track_point(&prev, &next, *pt));
        }
    }
}
