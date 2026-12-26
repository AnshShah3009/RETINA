//! Farnebäck's dense optical flow: every neighbourhood is described by a
//! quadratic polynomial, and the motion is what turns the polynomials of one
//! frame into those of the other.
//!
//! The filters, the pyramid and the window are those of OpenCV's
//! `calcOpticalFlowFarneback`. The equations differ in two places:
//!
//! - OpenCV adds 1e-3 to the determinant of the 2x2 system, which pulls the
//!   flow towards zero wherever the image has little texture: on frames of an
//!   office moved by 4 pixels its mean error is 2 pixels. Here the system is
//!   pulled towards the estimate it started from ([`DAMPING`]).
//! - A pixel whose content left the frame says nothing about its motion.
//!   OpenCV compares it with a flat next frame; here it is left out.

use crate::{MotionField, Result};
use cv_core::Error;
use fearless_simd::{Level, dispatch};
use image::GrayImage;
use rayon::prelude::*;

/// A level of the pyramid is at least this wide and high.
const LEAST_LEVEL_SIDE: f64 = 32.0;

/// Added to both diagonal elements of the averaged equations, with the
/// estimate so far as the solution of the added part. In squared grey levels
/// per squared pixel: well above what the rounding of 8-bit images causes,
/// well below what visible texture does.
const DAMPING: f32 = 3e-3;

/// Weights of the outermost pixels, whose polynomials rest on repeated border
/// pixels.
const BORDER_WEIGHTS: [f32; 5] = [0.14, 0.14, 0.4472, 0.4472, 0.4472];

/// Rows that share a running sum over the window. A fixed number, so that the
/// result does not depend on the number of threads.
const BAND: usize = 64;

/// Farneback dense optical flow
///
/// Estimates motion at every pixel using polynomial expansion
pub struct Farneback {
    /// Size of a pyramid level relative to the one before, in (0, 1).
    pub pyramid_scale: f32,
    /// Most levels of the pyramid, the frame itself included. Levels with a
    /// side below 32 pixels are left out.
    pub pyramid_levels: usize,
    /// Side of the window that the equations are averaged over.
    pub window_size: usize,
    /// Steps on every level.
    pub iterations: usize,
    /// How far the neighbourhood of a polynomial reaches in every direction,
    /// 5 or 7 as a rule. As in OpenCV, it covers `2 * poly_n + 1` pixels.
    pub poly_n: usize,
    /// Standard deviation of the weights in that neighbourhood, 1.1 for a
    /// `poly_n` of 5 and 1.5 for one of 7 as a rule.
    pub poly_sigma: f32,
}

impl Default for Farneback {
    fn default() -> Self {
        Self {
            pyramid_scale: 0.5,
            pyramid_levels: 3,
            window_size: 15,
            iterations: 3,
            poly_n: 5,
            poly_sigma: 1.2,
        }
    }
}

impl Farneback {
    pub fn new() -> Self {
        Self::default()
    }

    /// Check the parameters.
    ///
    /// `pyramid_scale` must lie in `(0, 1)`: 0 leaves nothing of a level, and
    /// 1 or more does not make it smaller. `poly_sigma` must be at least 0.2;
    /// below, the centre has all the weight and no polynomial can be fitted.
    /// `pyramid_levels`, `window_size` and `iterations` must not be 0, and
    /// `poly_n` must be odd and at least 3.
    pub fn validate(&self) -> Result<()> {
        if !(self.pyramid_scale > 0.0 && self.pyramid_scale < 1.0) {
            return Err(Error::InvalidInput(format!(
                "Farneback: pyramid_scale must be finite and in (0, 1), got {}",
                self.pyramid_scale
            )));
        }
        for (name, value) in [
            ("pyramid_levels", self.pyramid_levels),
            ("window_size", self.window_size),
            ("iterations", self.iterations),
        ] {
            if value == 0 {
                return Err(Error::InvalidInput(format!(
                    "Farneback: {name} must be greater than 0"
                )));
            }
        }
        if self.poly_n < 3 || self.poly_n.is_multiple_of(2) {
            return Err(Error::InvalidInput(format!(
                "Farneback: poly_n must be odd and >= 3, got {}",
                self.poly_n
            )));
        }
        if !(self.poly_sigma.is_finite() && self.poly_sigma >= 0.2) {
            return Err(Error::InvalidInput(format!(
                "Farneback: poly_sigma must be finite and at least 0.2, got {}",
                self.poly_sigma
            )));
        }
        Ok(())
    }

    pub fn with_pyramid_levels(mut self, levels: usize) -> Self {
        self.pyramid_levels = levels;
        self
    }

    pub fn with_window_size(mut self, size: usize) -> Self {
        self.window_size = size;
        self
    }

    /// Compute dense optical flow.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] when the parameters are degenerate (see
    /// [`Farneback::validate`]) or [`Error::DimensionMismatch`] when the frames
    /// differ in size.
    pub fn compute(&self, prev_frame: &GrayImage, next_frame: &GrayImage) -> Result<MotionField> {
        self.validate()?;
        if prev_frame.dimensions() != next_frame.dimensions() {
            return Err(Error::DimensionMismatch(
                "Frames must have the same dimensions".to_string(),
            ));
        }
        let (width, height) = prev_frame.dimensions();
        let mut field = MotionField::new(width, height);
        if width == 0 || height == 0 {
            return Ok(field);
        }

        let full = (width as usize, height as usize);
        let frames = [prev_frame, next_frame].map(|frame| {
            let values = frame.as_raw().iter().map(|&v| [f32::from(v)]);
            values.collect::<Vec<_>>()
        });
        let fit = PolynomialFit::new(self.poly_n, f64::from(self.poly_sigma));

        let mut coarser: Option<(Vec<[f32; 2]>, Size)> = None;
        for scale in self.level_scales(full).into_iter().rev() {
            let side = |n: usize| ((n as f64 * scale).round_ties_even() as usize).max(1);
            let size = (side(full.0), side(full.1));
            let [first, second] = frames.each_ref().map(|frame| {
                let blurred = separable(frame, full, &half_blur(scale), mirrored);
                fit.expand(&resize(&blurred, full, size), size)
            });
            let mut flow = match coarser.take() {
                None => vec![[0.0; 2]; size.0 * size.1],
                Some((flow, from)) => {
                    let mut flow = resize(&flow, from, size);
                    for motion in &mut flow {
                        *motion = motion.map(|v| v / self.pyramid_scale);
                    }
                    flow
                }
            };
            for _ in 0..self.iterations {
                let equations = equations(&first, &second, &flow, size);
                average_and_solve(&equations, size, self.window_size / 2, &mut flow);
            }
            coarser = Some((flow, size));
        }

        let (flow, _) = coarser.expect("the frame itself is always a level");
        for ((u, v), motion) in field.u.iter_mut().zip(&mut field.v).zip(flow) {
            [*u, *v] = motion;
        }
        Ok(field)
    }

    /// The scale of every level, from the frame itself to the coarsest.
    fn level_scales(&self, (width, height): Size) -> Vec<f64> {
        let shorter = width.min(height) as f64;
        let smaller = std::iter::successors(Some(1.0), |scale| {
            let scale = scale * f64::from(self.pyramid_scale);
            (shorter * scale >= LEAST_LEVEL_SIDE).then_some(scale)
        });
        smaller.take(self.pyramid_levels).collect()
    }
}

/// Width and height.
type Size = (usize, usize);

/// Repeat the outermost pixel.
fn repeated(i: isize, n: usize) -> usize {
    i.clamp(0, n as isize - 1) as usize
}

/// Mirror at the centre of the outermost pixel.
fn mirrored(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let i = i.rem_euclid(period as isize) as usize;
    i.min(period - i)
}

/// The blur before a level is taken from the frame, from its centre outwards.
fn half_blur(scale: f64) -> Vec<f32> {
    let sigma = (1.0 / scale - 1.0) * 0.5;
    if sigma <= 0.0 {
        return vec![0.5, 0.25];
    }
    let radius = (((sigma * 5.0).round_ties_even() as usize) | 1).max(3) / 2;
    half_gaussian(radius, sigma).map(|v| v as f32).collect()
}

/// Weights of a normalised Gaussian at 0, 1, ... `radius`.
fn half_gaussian(radius: usize, sigma: f64) -> impl Iterator<Item = f64> {
    let weight = move |i: usize| (-((i * i) as f64) / (2.0 * sigma * sigma)).exp();
    let sum = 1.0 + 2.0 * (1..=radius).map(weight).sum::<f64>();
    (0..=radius).map(move |i| weight(i) / sum)
}

/// `out[i] = sum over k of weights[k] * (after[k][i] + before[k][i])`, with a
/// minus for an `ODD` kernel. The pair 0 is the centre twice and counts half.
#[inline(always)]
fn weighted_pairs<const ODD: bool>(out: &mut [f32], pairs: &[(&[f32], &[f32])], weights: &[f32]) {
    const BLOCK: usize = 32;
    let n = out.len();
    let term = |after: f32, before: f32| if ODD { after - before } else { after + before };
    let weight = |k: usize| if k == 0 { 0.5 * weights[0] } else { weights[k] };
    for start in (0..n / BLOCK * BLOCK).step_by(BLOCK) {
        let mut sums = [0.0f32; BLOCK];
        for (k, (after, before)) in pairs.iter().enumerate() {
            let after: &[f32; BLOCK] = after[start..start + BLOCK].try_into().unwrap();
            let before: &[f32; BLOCK] = before[start..start + BLOCK].try_into().unwrap();
            let weight = weight(k);
            for i in 0..BLOCK {
                sums[i] += weight * term(after[i], before[i]);
            }
        }
        out[start..start + BLOCK].copy_from_slice(&sums);
    }
    for i in n / BLOCK * BLOCK..n {
        let terms = pairs.iter().enumerate();
        out[i] = terms
            .map(|(k, (after, before))| weight(k) * term(after[i], before[i]))
            .sum();
    }
}

/// The rows of `image` at distance `k` below and above row `y`, for every `k`.
fn rows_around<const C: usize>(
    image: &[[f32; C]],
    (w, h): Size,
    y: usize,
    radius: usize,
    border: fn(isize, usize) -> usize,
) -> Vec<(&[f32], &[f32])> {
    let row = |y: isize| image[border(y, h) * w..][..w].as_flattened();
    let (y, radius) = (y as isize, radius as isize);
    (0..=radius).map(|k| (row(y + k), row(y - k))).collect()
}

/// A padded row shifted by `k` pixels to the left and right, for every `k`.
fn shifts<const C: usize>(padded: &[[f32; C]], radius: usize) -> Vec<(&[f32], &[f32])> {
    let n = padded.len() - 2 * radius;
    let from = |i: usize| padded[i..i + n].as_flattened();
    (0..=radius)
        .map(|k| (from(radius + k), from(radius - k)))
        .collect()
}

/// Fill the `radius` pixels on both sides of a padded row.
fn pad<const C: usize>(padded: &mut [[f32; C]], radius: usize, border: fn(isize, usize) -> usize) {
    let n = padded.len() - 2 * radius;
    for k in 1..=radius {
        padded[radius - k] = padded[radius + border(-(k as isize), n)];
        padded[radius + n - 1 + k] = padded[radius + border((n - 1 + k) as isize, n)];
    }
}

/// Filter columns and rows with a symmetric kernel, given from its centre
/// outwards.
fn separable<const C: usize>(
    image: &[[f32; C]],
    size: Size,
    kernel: &[f32],
    border: fn(isize, usize) -> usize,
) -> Vec<[f32; C]> {
    let (w, radius) = (size.0, kernel.len() - 1);
    let mut out = vec![[0.0; C]; image.len()];
    let rows = out.par_chunks_mut(w).enumerate();
    rows.for_each_init(
        || vec![[0.0; C]; w + 2 * radius],
        |padded, (y, out)| {
            let around = rows_around(image, size, y, radius, border);
            let middle = padded[radius..radius + w].as_flattened_mut();
            dispatch!(Level::new(), _simd => weighted_pairs::<false>(middle, &around, kernel));
            pad(padded, radius, border);
            let (shifts, out) = (shifts(padded, radius), out.as_flattened_mut());
            dispatch!(Level::new(), _simd => weighted_pairs::<false>(out, &shifts, kernel));
        },
    );
    out
}

/// Resize with bilinear interpolation, pixels being areas: `INTER_LINEAR`.
fn resize<const C: usize>(image: &[[f32; C]], from: Size, to: Size) -> Vec<[f32; C]> {
    if from == to {
        return image.to_vec();
    }
    // Both source pixels, and the weight of the second.
    let places = |from: usize, to: usize| {
        let step = from as f64 / to as f64;
        let place = move |i: usize| {
            let at = ((i as f64 + 0.5) * step - 0.5).clamp(0.0, (from - 1) as f64);
            let first = at as usize;
            (first, (first + 1).min(from - 1), (at - first as f64) as f32)
        };
        (0..to).map(place).collect::<Vec<_>>()
    };
    let (columns, rows) = (places(from.0, to.0), places(from.1, to.1));
    let blend = |a: [f32; C], b: [f32; C], t: f32| -> [f32; C] {
        std::array::from_fn(|c| a[c] + (b[c] - a[c]) * t)
    };
    let mut out = vec![[0.0; C]; to.0 * to.1];
    out.par_chunks_mut(to.0)
        .zip(&rows)
        .for_each(|(out, &(top, bottom, v))| {
            let [top, bottom] = [top, bottom].map(|y| &image[y * from.0..][..from.0]);
            for (out, &(left, right, u)) in out.iter_mut().zip(&columns) {
                *out = blend(
                    blend(top[left], top[right], u),
                    blend(bottom[left], bottom[right], u),
                    v,
                );
            }
        });
    out
}

/// The polynomial `c[0] x + c[1] y + c[2] x^2 + c[3] y^2 + c[4] x y` around a
/// pixel. Its constant part says nothing about motion.
type Polynomial = [f32; 5];

/// Weighted least-squares fit of a [`Polynomial`] around every pixel.
///
/// With separable weights, `x`, `y`, `x y`, `x^2 - m` and `y^2 - m` (`m` the
/// weighted mean of `x^2`) are orthogonal, so every coefficient is one
/// separable filter.
struct PolynomialFit {
    /// The weights, and their products with `x` and `x^2`, from 0 outwards.
    weights: [Vec<f32>; 3],
    second_moment: f32,
    /// Factors of the linear, the squared and the mixed coefficients.
    factors: [f32; 3],
}

impl PolynomialFit {
    fn new(radius: usize, sigma: f64) -> Self {
        let weights: Vec<f64> = half_gaussian(radius, sigma).collect();
        let moment = |power: i32| {
            let terms = weights.iter().enumerate();
            2.0 * terms.map(|(x, w)| w * (x as f64).powi(power)).sum::<f64>()
        };
        let (second, fourth) = (moment(2), moment(4));
        let times = |power: i32| {
            let terms = weights.iter().enumerate();
            terms
                .map(|(x, w)| (w * (x as f64).powi(power)) as f32)
                .collect()
        };
        Self {
            weights: [times(0), times(1), times(2)],
            second_moment: second as f32,
            factors: [
                1.0 / second,
                1.0 / (fourth - second * second),
                1.0 / (second * second),
            ]
            .map(|v| v as f32),
        }
    }

    fn expand(&self, image: &[[f32; 1]], size: Size) -> Vec<Polynomial> {
        let (w, radius) = (size.0, self.weights[0].len() - 1);
        let mut out = vec![[0.0; 5]; image.len()];
        let rows = out.par_chunks_mut(w).enumerate();
        rows.for_each_init(
            || {
                (
                    [(); 3].map(|()| vec![[0.0; 1]; w + 2 * radius]),
                    [(); 6].map(|()| vec![0.0; w]),
                )
            },
            |(columns, sums), (y, out)| {
                let around = rows_around(image, size, y, radius, repeated);
                dispatch!(Level::new(), _simd => self.expand_row(&around, columns, sums, out));
            },
        );
        out
    }

    #[inline(always)]
    fn expand_row(
        &self,
        around: &[(&[f32], &[f32])],
        columns: &mut [Vec<[f32; 1]>; 3],
        sums: &mut [Vec<f32>; 6],
        out: &mut [Polynomial],
    ) {
        let [even, odd, square] = &self.weights;
        let (w, radius) = (out.len(), even.len() - 1);
        let [plain, by_y, by_yy] = columns;
        let middle = radius..radius + w;
        weighted_pairs::<false>(plain[middle.clone()].as_flattened_mut(), around, even);
        weighted_pairs::<true>(by_y[middle.clone()].as_flattened_mut(), around, odd);
        weighted_pairs::<false>(by_yy[middle].as_flattened_mut(), around, square);
        for column in [&mut *plain, &mut *by_y, &mut *by_yy] {
            pad(column, radius, repeated);
        }
        let [plain, by_y, by_yy] = [plain, by_y, by_yy].map(|column| shifts(column, radius));
        let [mean, x, y, xx, yy, xy] = sums;
        weighted_pairs::<false>(mean, &plain, even);
        weighted_pairs::<true>(x, &plain, odd);
        weighted_pairs::<false>(y, &by_y, even);
        weighted_pairs::<false>(xx, &plain, square);
        weighted_pairs::<false>(yy, &by_yy, even);
        weighted_pairs::<true>(xy, &by_y, odd);

        let [linear, squared, mixed] = self.factors;
        for (i, out) in out.iter_mut().enumerate() {
            let flat = self.second_moment * mean[i];
            *out = [
                linear * x[i],
                linear * y[i],
                squared * (xx[i] - flat),
                squared * (yy[i] - flat),
                mixed * xy[i],
            ];
        }
    }
}

/// The normal equations `G d = h` of the motion `d` of one pixel:
/// `[G_xx, G_xy, G_yy, h_x, h_y]`.
type Equations = [f32; 5];

/// What every pixel says about its motion when its polynomial is compared with
/// that of the next frame at the place the estimate points to.
fn equations(
    first: &[Polynomial],
    second: &[Polynomial],
    flow: &[[f32; 2]],
    (w, h): Size,
) -> Vec<Equations> {
    let weight = |i: usize, n: usize| {
        let at = |distance: usize| BORDER_WEIGHTS.get(distance).copied().unwrap_or(1.0);
        at(i) * at(n - 1 - i)
    };
    let across: Vec<f32> = (0..w).map(|x| weight(x, w)).collect();
    let mut out = vec![[0.0; 5]; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
        let row = y * w..(y + 1) * w;
        let pixels = out.iter_mut().zip(&first[row.clone()]).zip(&flow[row]);
        for (x, ((out, a), &[u, v])) in pixels.enumerate() {
            let (to_x, to_y) = (x as f32 + u, y as f32 + v);
            let inside =
                to_x >= 0.0 && to_y >= 0.0 && to_x < (w - 1) as f32 && to_y < (h - 1) as f32;
            if !inside {
                continue;
            }
            let (left, top) = (to_x as usize, to_y as usize);
            let (s, t) = (to_x - left as f32, to_y - top as f32);
            let corner = top * w + left;
            let (upper, lower) = (
                &second[corner..corner + 2],
                &second[corner + w..corner + w + 2],
            );
            let shares = [(1.0 - s) * (1.0 - t), s * (1.0 - t), (1.0 - s) * t, s * t];
            let b: Polynomial = std::array::from_fn(|c| {
                shares[0] * upper[0][c]
                    + shares[1] * upper[1][c]
                    + shares[2] * lower[0][c]
                    + shares[3] * lower[1][c]
            });

            let share = across[x] * weight(y, h);
            let xx = share * 0.5 * (a[2] + b[2]);
            let yy = share * 0.5 * (a[3] + b[3]);
            let xy = share * 0.25 * (a[4] + b[4]);
            let along_x = share * 0.5 * (a[0] - b[0]) + xx * u + xy * v;
            let along_y = share * 0.5 * (a[1] - b[1]) + xy * u + yy * v;
            *out = [
                xx * xx + xy * xy,
                xy * (xx + yy),
                yy * yy + xy * xy,
                xx * along_x + xy * along_y,
                xy * along_x + yy * along_y,
            ];
        }
    });
    out
}

/// Average the equations over the window around every pixel and solve them,
/// pulled towards the `flow` so far by [`DAMPING`].
fn average_and_solve(equations: &[Equations], (w, h): Size, radius: usize, flow: &mut [[f32; 2]]) {
    let share = 1.0 / ((2 * radius + 1) as f64).powi(2);
    let row = |y: isize| &equations[repeated(y, h) * w..][..w];
    let radius = radius as isize;
    flow.par_chunks_mut(w * BAND).enumerate().for_each(|(band, flow)| {
        let start = (band * BAND) as isize;
        // Sums over the rows of the window, one for every column.
        let mut columns = vec![[0.0f64; 5]; w];
        for y in start - radius..=start + radius {
            dispatch!(Level::new(), _simd => add(&mut columns, row(y), None));
        }
        for (y, flow) in (start..).zip(flow.chunks_mut(w)) {
            if y > start {
                let left = row(y - radius - 1);
                dispatch!(Level::new(), _simd => add(&mut columns, row(y + radius), Some(left)));
            }
            let mut window = [0.0f64; 5];
            for x in -radius..=radius {
                let column = &columns[repeated(x, w)];
                window.iter_mut().zip(column).for_each(|(sum, v)| *sum += v);
            }
            for (x, motion) in flow.iter_mut().enumerate() {
                *motion = solve(window.map(|v| (v * share) as f32), *motion);
                let x = x as isize;
                let enters = &columns[repeated(x + radius + 1, w)];
                let leaves = &columns[repeated(x - radius, w)];
                for c in 0..5 {
                    window[c] += enters[c] - leaves[c];
                }
            }
        }
    });
}

/// Move the window over the rows by one.
#[inline(always)]
fn add(sums: &mut [[f64; 5]], enters: &[Equations], leaves: Option<&[Equations]>) {
    let (sums, enters) = (sums.as_flattened_mut(), enters.as_flattened());
    match leaves {
        None => sums
            .iter_mut()
            .zip(enters)
            .for_each(|(sum, &v)| *sum += f64::from(v)),
        Some(leaves) => {
            let changes = enters.iter().zip(leaves.as_flattened());
            for (sum, (&enters, &leaves)) in sums.iter_mut().zip(changes) {
                *sum += f64::from(enters) - f64::from(leaves);
            }
        }
    }
}

#[inline(always)]
fn solve([xx, xy, yy, hx, hy]: Equations, [u, v]: [f32; 2]) -> [f32; 2] {
    let (xx, yy) = (xx + DAMPING, yy + DAMPING);
    let (hx, hy) = (hx + DAMPING * u, hy + DAMPING * v);
    let scale = 1.0 / (xx * yy - xy * xy);
    [(yy * hx - xy * hy) * scale, (xx * hy - xy * hx) * scale]
}
