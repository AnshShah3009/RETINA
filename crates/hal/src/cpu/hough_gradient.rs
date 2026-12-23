//! OpenCV-exact gradient Hough transform for circles, and the steps of it that
//! the GPU kernel ([`crate::gpu_kernels::hough_circles`]) shares.
//!
//! `cv::HoughCircles` with `HOUGH_GRADIENT` (OpenCV 5.x,
//! `modules/imgproc/src/hough.cpp`, `HoughCirclesGradient`):
//!
//! 1. Canny with an L1 magnitude, on 3x3 Sobel gradients with
//!    BORDER_REPLICATE.
//! 2. Every edge pixel votes for the cells along its gradient, both ways, from
//!    the least to the greatest radius, in 10-bit fixed point. The cells of the
//!    first column and row take votes but are never centres.
//! 3. A centre is a cell with more votes than the threshold that is a maximum
//!    of its row and its column.
//! 4. The distances of the edge pixels from a centre are counted in tenths of a
//!    cell. The radius is the stretch of ten bins that has most of them for its
//!    length, and the circle stays if they exceed the threshold.
//! 5. Circles are sorted by those counts, and one that is too close to a
//!    stronger one goes.
//!
//! Centres lie in the middle of a cell, so a circle around pixel (30, 40) comes
//! back at (30.5, 40.5). The results are those of `cv2.HoughCircles` bit for
//! bit, which takes `f32` arithmetic in the order that OpenCV has it.

use crate::Result;
use crate::context::HoughCirclesParams;
use crate::cpu::canny_opencv::{canny_states, canny_thresholds, quantize_u8, sobel3_replicate};
use cv_core::{Float, HoughCircle};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering};

/// Bins per cell for the distances from a centre (`nBinsPerDr`).
const BINS_PER_CELL: i32 = 10;

/// Longest side of an image, so that positions in 1024ths fit an `i32`.
const MAX_SIDE: usize = 1 << 18;

/// Marks a candidate pixel above the upper Canny threshold.
pub(crate) const STRONG: u32 = 1 << 31;

/// Circles in a row-major 8-bit image of `w * h` pixels, exactly as
/// `cv2.HoughCircles(src, HOUGH_GRADIENT, ..)` returns them, with the votes that
/// `HoughCirclesWithAccumulator` adds. The strongest comes first.
///
/// # Errors
///
/// `src` is not `w * h` long, a side is longer than 262,144 pixels, or `dp` or
/// `min_dist` is not positive.
///
/// # Example
///
/// ```
/// use cv_hal::context::HoughCirclesParams;
/// use cv_hal::cpu::hough_gradient::hough_circles_u8;
///
/// // A disk of radius 14 around (30, 40).
/// let inside = |i: usize| ((i % 64) as i32 - 30).pow(2) + ((i / 64) as i32 - 40).pow(2) <= 196;
/// let image: Vec<u8> = (0..64 * 64).map(|i| if inside(i) { 255 } else { 0 }).collect();
/// let params = HoughCirclesParams {
///     acc_threshold: 12,
///     min_radius: 5,
///     max_radius: 30,
///     ..Default::default()
/// };
/// let circles = hough_circles_u8(&image, 64, 64, &params)?;
/// assert_eq!(circles.len(), 1);
/// assert_eq!((circles[0].cx, circles[0].cy, circles[0].r), (30.5, 40.5, 14.7));
/// # Ok::<(), cv_hal::Error>(())
/// ```
pub fn hough_circles_u8(
    src: &[u8],
    w: usize,
    h: usize,
    params: &HoughCirclesParams,
) -> Result<Vec<HoughCircle>> {
    find(src, &[], w, h, params)
}

/// [`hough_circles_u8`] for float images, whose values are rounded and
/// saturated to 0..=255. A pixel with an infinite or NaN value next to it, or
/// its own, is no edge and casts no vote.
///
/// # Errors
///
/// As for [`hough_circles_u8`].
pub fn hough_circles<T: Float>(
    src: &[T],
    w: usize,
    h: usize,
    params: &HoughCirclesParams,
) -> Result<Vec<HoughCircle>> {
    let mut bytes = vec![0u8; src.len()];
    (bytes.par_chunks_mut(4096).zip(src.par_chunks(4096))).for_each(|(bytes, part)| {
        for (b, v) in bytes.iter_mut().zip(part) {
            *b = quantize_u8(Float::to_f32(*v));
        }
    });
    // Hardly any image has one, and looking for the first is faster.
    let is_finite = |v: &T| Float::to_f32(*v).is_finite();
    let not_finite: Vec<usize> = if src.par_chunks(4096).all(|part| part.iter().all(is_finite)) {
        Vec::new()
    } else {
        (0..src.len()).filter(|&i| !is_finite(&src[i])).collect()
    };
    find(&bytes, &not_finite, w, h, params)
}

fn find(
    src: &[u8],
    not_finite: &[usize],
    w: usize,
    h: usize,
    params: &HoughCirclesParams,
) -> Result<Vec<HoughCircle>> {
    if w.checked_mul(h) != Some(src.len()) {
        return Err(crate::Error::InvalidInput(format!(
            "hough_circles: {} pixels are not {w} x {h}",
            src.len()
        )));
    }
    let Some(plan) = Plan::new(params, w, h)? else {
        return Ok(Vec::new());
    };

    let (mut dx, mut dy) = sobel3_replicate(src, w, h);
    for &i in not_finite {
        let (x, y) = (i % w, i / w);
        for y in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            for x in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                (dx[y * w + x], dy[y * w + x]) = (0, 0);
            }
        }
    }
    let states = canny_states(&dx, &dy, w, h, plan.canny.0, plan.canny.1, false);
    let candidates: Vec<Candidate> = states
        .par_chunks(w)
        .enumerate()
        .flat_map_iter(|(y, row)| {
            let (dx, dy) = (&dx, &dy);
            let marked = row.iter().enumerate().filter(|&(_, &state)| state > 0);
            marked.map(move |(x, &state)| {
                let i = y * w + x;
                let strong = if state == 2 { STRONG } else { 0 };
                let gradient = (dx[i] as u32 & 0xffff) | ((dy[i] as u32) << 16);
                [i as u32 | strong, gradient]
            })
        })
        .collect();

    let edges = Edges::new(candidates, &plan);
    let centres = plan.centres(&plan.votes(&edges.rays));
    let circles = centres
        .par_iter()
        .map_init(
            || vec![0u32; plan.num_bins],
            |bins, &cell| plan.support(&edges, plan.middle(cell), bins),
        )
        .collect();
    Ok(plan.strongest(circles))
}

/// A pixel that non-maximum suppression kept: its index, with the [`STRONG`]
/// bit, and its gradient, x in the low 16 bits and y in the high ones.
pub(crate) type Candidate = [u32; 2];

/// The edge pixels, sorted by row.
pub(crate) struct Edges {
    /// Positions, as whole numbers.
    pub(crate) places: Vec<[f32; 2]>,
    /// Where they vote: position in the grid of centres and step per pixel of
    /// radius, `[x, y, step x, step y]` in 1024ths of a cell.
    pub(crate) rays: Vec<[i32; 4]>,
    /// First edge of every row, and at the end their number.
    rows: Vec<u32>,
}

impl Edges {
    /// The strong candidates and the weak ones that touch them, directly or
    /// through others. This is [`super::canny_opencv::canny_hysteresis`] for a
    /// list instead of a map.
    pub(crate) fn new(mut candidates: Vec<Candidate>, plan: &Plan) -> Self {
        let (w, h) = (plan.w, plan.h);
        // Number of the candidate at a pixel, counted from 1.
        let mut at = vec![0u32; w * h];
        let mut stack = Vec::new();
        for (i, &[pixel, _]) in candidates.iter().enumerate() {
            at[(pixel & !STRONG) as usize] = i as u32 + 1;
            if pixel & STRONG != 0 {
                stack.push(pixel & !STRONG);
            }
        }
        while let Some(pixel) = stack.pop() {
            let (x, y) = (pixel as usize % w, pixel as usize / w);
            for y in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for x in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let i = at[y * w + x] as usize;
                    if i > 0 && candidates[i - 1][0] & STRONG == 0 {
                        stack.push(candidates[i - 1][0]);
                        candidates[i - 1][0] |= STRONG;
                    }
                }
            }
        }
        candidates.retain(|c| c[0] & STRONG != 0);

        let row_of = |c: &Candidate| (c[0] & !STRONG) as usize / w;
        let mut rows = vec![0u32; h + 1];
        for c in &candidates {
            rows[row_of(c) + 1] += 1;
        }
        for y in 0..h {
            rows[y + 1] += rows[y];
        }
        let mut next = rows.clone();
        let mut places = vec![[0.0; 2]; candidates.len()];
        let mut rays = vec![[0; 4]; candidates.len()];
        for c in &candidates {
            let y = row_of(c);
            let x = (c[0] & !STRONG) as usize % w;
            let i = next[y] as usize;
            next[y] += 1;
            places[i] = [x as f32, y as f32];
            rays[i] = plan.ray(places[i], c[1]);
        }
        Self { places, rays, rows }
    }

    /// The edges in the rows that a circle around `y` can reach.
    pub(crate) fn near(&self, y: f32, plan: &Plan) -> std::ops::Range<usize> {
        let first = (y - plan.max_radius as f32 - 1.0).max(0.0) as usize;
        let last = (y + plan.max_radius as f32 + 2.0) as usize;
        let row = |y: usize| self.rows[y.min(plan.h)] as usize;
        row(first)..row(last)
    }
}

/// Parameters of one search, after the rules that OpenCV has for them.
pub(crate) struct Plan {
    w: usize,
    h: usize,
    /// Pixels per cell and cells per pixel.
    dp: f32,
    idp: f32,
    /// Cells of the grid that centres are counted in.
    pub(crate) cols: usize,
    pub(crate) rows: usize,
    pub(crate) min_radius: i32,
    pub(crate) max_radius: i32,
    pub(crate) num_bins: usize,
    pub(crate) threshold: u32,
    min_dist: f32,
    /// Lower and upper threshold, in the form of [`canny_thresholds`].
    pub(crate) canny: (i64, i64),
}

impl Plan {
    /// `None` if there cannot be a circle.
    pub(crate) fn new(params: &HoughCirclesParams, w: usize, h: usize) -> Result<Option<Self>> {
        for (name, value) in [("dp", params.dp), ("min_dist", params.min_dist)] {
            if value.is_nan() || value <= 0.0 {
                return Err(crate::Error::InvalidInput(format!(
                    "hough_circles: {name} must be positive, not {value}"
                )));
            }
        }
        // Pixel indices leave a bit free.
        if w.max(h) > MAX_SIDE || w * h >= STRONG as usize {
            return Err(crate::Error::NotSupported(format!(
                "hough_circles: an image of {w} x {h} is too large"
            )));
        }
        let dp = params.dp.max(1.0);
        let idp = 1.0 / dp;
        let cols = (w as f32 * idp).ceil() as usize;
        let rows = (h as f32 * idp).ceil() as usize;

        // From here on every ray has left the image.
        let reach = 2 * (w + h) as u32 + 16;
        let min_radius = params.min_radius;
        let max_radius = match params.max_radius {
            0 => w.max(h) as u32,
            max if max <= min_radius => min_radius.saturating_add(2),
            max => max,
        }
        .min(reach);
        if min_radius > max_radius || cols < 2 || rows < 2 {
            return Ok(None);
        }
        let num_bins = (max_radius - min_radius) as f32 / dp * BINS_PER_CELL as f32;

        // `cv::HoughCircles` halves the threshold as an integer.
        let high = params.canny_threshold;
        let low = (high / 2).max(1);
        Ok(Some(Self {
            w,
            h,
            dp,
            idp,
            cols,
            rows,
            min_radius: min_radius as i32,
            max_radius: max_radius as i32,
            num_bins: num_bins.round_ties_even() as usize,
            threshold: params.acc_threshold,
            min_dist: params.min_dist,
            canny: canny_thresholds(low.into(), high.into(), false),
        }))
    }

    fn ray(&self, [x, y]: [f32; 2], gradient: u32) -> [i32; 4] {
        let fixed = |v: f32| v.round_ties_even() as i32;
        let (gx, gy) = (gradient as i16 as f32, (gradient >> 16) as i16 as f32);
        let size = (gx * gx + gy * gy).sqrt();
        [
            fixed(x * self.idp * 1024.0),
            fixed(y * self.idp * 1024.0),
            fixed(gx * self.idp * 1024.0 / size),
            fixed(gy * self.idp * 1024.0 / size),
        ]
    }

    /// Votes for every cell.
    fn votes(&self, rays: &[[i32; 4]]) -> Vec<u32> {
        let votes: Vec<AtomicU32> = (0..self.cols * self.rows)
            .into_par_iter()
            .map(|_| AtomicU32::new(0))
            .collect();
        rays.par_iter()
            .with_min_len(256)
            .for_each(|&[x, y, sx, sy]| {
                for (sx, sy) in [(sx, sy), (-sx, -sy)] {
                    let mut at = (x + self.min_radius * sx, y + self.min_radius * sy);
                    for _ in self.min_radius..=self.max_radius {
                        let (col, row) = ((at.0 >> 10) as u32, (at.1 >> 10) as u32);
                        if col as usize >= self.cols || row as usize >= self.rows {
                            break;
                        }
                        votes[row as usize * self.cols + col as usize]
                            .fetch_add(1, Ordering::Relaxed);
                        at = (at.0 + sx, at.1 + sy);
                    }
                }
            });
        votes.into_iter().map(AtomicU32::into_inner).collect()
    }

    /// Cells that can be centres.
    fn centres(&self, votes: &[u32]) -> Vec<u32> {
        let cols = self.cols;
        let at = |i: usize| votes.get(i).copied().unwrap_or(0);
        (1..self.rows)
            .into_par_iter()
            .flat_map_iter(|y| {
                (y * cols + 1..(y + 1) * cols).filter(move |&i| {
                    let own = votes[i];
                    let right = if (i + 1) % cols == 0 { 0 } else { at(i + 1) };
                    own > self.threshold
                        && own > at(i - 1)
                        && own >= right
                        && own > at(i - cols)
                        && own >= at(i + cols)
                })
            })
            .map(|i| i as u32)
            .collect()
    }

    /// Middle of a cell in pixels.
    pub(crate) fn middle(&self, cell: u32) -> [f32; 2] {
        let (x, y) = (cell as usize % self.cols, cell as usize / self.cols);
        [(x as f32 + 0.5) * self.dp, (y as f32 + 0.5) * self.dp]
    }

    /// Bin of a squared distance between the least and the greatest radius.
    fn bin(&self, square: f32) -> usize {
        // Adding and subtracting this rounds half to even; `round_ties_even` is
        // a library call on the x86-64 baseline.
        const ROUND: f32 = 12_582_912.0;
        let bin = (square.sqrt() - self.min_radius as f32) / self.dp * BINS_PER_CELL as f32;
        let bin = (bin + ROUND) - ROUND;
        (bin.max(0.0) as usize).min(self.num_bins.saturating_sub(1))
    }

    /// Bins per pixel, rounded.
    pub(crate) fn bins_per_pixel(&self) -> f32 {
        BINS_PER_CELL as f32 / self.dp
    }

    /// Least squared distance in every bin, so that a GPU can find the bin
    /// without the exact square root and division of the CPU. 0 for the first.
    pub(crate) fn bin_starts(&self) -> Vec<f32> {
        (0..self.num_bins)
            .map(|bin| {
                // The bin grows with the distance, and so do the bits of a
                // positive float.
                let near = (bin as f32 - 0.5) / BINS_PER_CELL as f32 * self.dp;
                let near = (near + self.min_radius as f32).max(0.0).powi(2).to_bits();
                let is_past = |bits: u32| self.bin(f32::from_bits(bits)) >= bin;
                let (mut low, mut high) = (near.saturating_sub(64), near + 64);
                if is_past(low) || !is_past(high) {
                    (low, high) = (0, f32::MAX.to_bits());
                }
                if is_past(low) {
                    return 0.0;
                }
                while high - low > 1 {
                    let middle = low + (high - low) / 2;
                    if is_past(middle) {
                        high = middle;
                    } else {
                        low = middle;
                    }
                }
                f32::from_bits(high)
            })
            .collect()
    }

    /// Radius of a circle whose last bin is `last`.
    pub(crate) fn radius(&self, last: usize) -> f32 {
        let before = (last as i32 - BINS_PER_CELL).max(-1);
        (last as i32 + before) as f32 / 2.0 / BINS_PER_CELL as f32 * self.dp
            + self.min_radius as f32
    }

    /// Best radius around `[x, y]`, with the number of edge pixels it has. Zeros
    /// `bins` before use.
    fn support(&self, edges: &Edges, [x, y]: [f32; 2], bins: &mut [u32]) -> HoughCircle {
        if bins.is_empty() {
            return HoughCircle::new(x, y, 0.0, 0);
        }
        bins.fill(0);
        let least = (self.min_radius as f32).powi(2);
        let most = (self.max_radius as f32).powi(2);
        for row in edges.places[edges.near(y, self)].chunk_by(|a, b| a[1] == b[1]) {
            let dy = y - row[0][1];
            // The part of the row within the circle, and a pixel more.
            let reach = (most - dy * dy).max(0.0).sqrt() + 1.0;
            let from = row.partition_point(|e| e[0] < x - reach);
            for &[ex, _] in row[from..].iter().take_while(|e| e[0] <= x + reach) {
                let dx = x - ex;
                let square = dx * dx + dy * dy;
                if least <= square && square <= most {
                    bins[self.bin(square)] += 1;
                }
            }
        }

        let (mut score, mut radius) = (0, 0.0);
        let mut last = bins.len() - 1;
        while last > 0 {
            if bins[last] == 0 {
                last -= 1;
                continue;
            }
            let from = (last + 1).saturating_sub(BINS_PER_CELL as usize);
            let count: u32 = bins[from..=last].iter().sum();
            let r = self.radius(last);
            if count as f32 * radius >= score as f32 * r
                || (radius < f32::EPSILON && count >= score)
            {
                (score, radius) = (count, r);
            }
            // The bin before the stretch is left out, as in OpenCV.
            last = from.saturating_sub(2);
        }
        HoughCircle::new(x, y, radius, score)
    }

    /// The circles with enough votes, sorted, without those too close to a
    /// stronger one.
    pub(crate) fn strongest(&self, mut circles: Vec<HoughCircle>) -> Vec<HoughCircle> {
        circles.retain(|c| c.score > self.threshold);
        circles.par_sort_unstable_by(|a, b| {
            (b.score.cmp(&a.score))
                .then(b.r.total_cmp(&a.r))
                .then(a.cx.total_cmp(&b.cx))
                .then(a.cy.total_cmp(&b.cy))
        });
        // OpenCV compares each circle with all that it keeps. Those near enough
        // are in the same tile or one next to it, with some room for rounding.
        let side = (self.min_dist * 1.01).max(8.0);
        let tile = |v: f32| (v / side) as usize;
        let across = tile(self.w as f32 + self.dp) + 3;
        let mut tiles = vec![Vec::new(); across * (tile(self.h as f32 + self.dp) + 3)];
        let least = self.min_dist * self.min_dist;
        let mut kept: Vec<HoughCircle> = Vec::new();
        for c in circles {
            let is_near = |&k: &u32| {
                let k = &kept[k as usize];
                let (dx, dy) = (c.cx - k.cx, c.cy - k.cy);
                dx * dx + dy * dy < least
            };
            // The first tile of a row stays empty, so that there is one before.
            let own = (tile(c.cy) + 1) * across + tile(c.cx) + 1;
            let mut around = [own - across, own, own + across].into_iter();
            if around.any(|t| tiles[t - 1..=t + 1].iter().flatten().any(is_near)) {
                continue;
            }
            tiles[own].push(kept.len() as u32);
            kept.push(c);
        }
        kept
    }
}
