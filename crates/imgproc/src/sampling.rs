//! Images sampled between their pixels: the inner loop of the warps.
//!
//! An output row is computed [`LANES`] pixels at a time: their source
//! coordinates, the pixels around those (without border checks when all of
//! them lie inside the source), then the interpolation.
//!
//! Code that handles vectors must be inlined into `dispatch!`, which is where
//! the instruction set is enabled. So it stays in functions marked
//! `inline(always)`: a closure over vectors, or passing one to a function such
//! as `array::map`, costs a call per vector operation.

use crate::channels::{Image, border_value, map_coord};
use crate::sample::Rows;
use crate::{BorderMode, Interpolation, Sample};
use fearless_simd::{Level, Simd, dispatch, f32x8, i32x8, prelude::*, u32x8};
use image::Pixel;
use rayon::prelude::*;

/// Pixels computed together.
pub(crate) const LANES: usize = 8;

/// Coordinates beyond this are as far outside any image as this one.
const FAR: f32 = 1e9;

/// How [`sample_image`] reads its source.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sampling<T> {
    pub(crate) interpolation: Interpolation,
    pub(crate) border: BorderMode<T>,
}

/// Where each output pixel lies in the source.
pub(crate) trait Coordinates: Copy + Sync {
    /// Source `x` and `y` of the output pixels from column `x` of row `y`.
    /// Lanes beyond the end of the row are not used.
    fn lanes<S: Simd>(&self, simd: S, x: usize, y: usize) -> [f32x8<S>; 2];
}

/// An image of `C` channels to read `N x N` pixels at a time.
#[derive(Clone, Copy)]
struct Source<'a, T, const N: usize, const C: usize> {
    /// The pixels from row `j` on.
    rows: [&'a [T]; N],
    width: usize,
    height: usize,
    /// Columns and rows where `N` pixels fit before the end.
    ends: [f32; 2],
    border: BorderMode<T>,
}

impl<'a, T: Copy + Default, const N: usize, const C: usize> Source<'a, T, N, C> {
    /// `samples` are the pixels of a `width x height` image of `C` channels.
    fn new(samples: &'a [T], (width, height): (u32, u32), border: BorderMode<T>) -> Self {
        let (width, height) = (width as usize, height as usize);
        // An `f32` holds the coordinates of such an image, an `i32` its
        // indices. Larger ones are read as if all pixels were at a border.
        let indexable = width.max(height) <= 1 << 24 && samples.len() <= i32::MAX as usize;
        let ends = if indexable {
            [width, height].map(|len| (len + 1).saturating_sub(N) as f32)
        } else {
            [0.0; 2]
        };
        let stride = width * C;
        Source {
            rows: std::array::from_fn(|j| samples.get(j * stride..).unwrap_or_default()),
            width,
            height,
            ends,
            border,
        }
    }

    /// The pixel at column `x`, row `y`, which may lie outside.
    fn pixel(&self, x: isize, y: isize) -> [T; C] {
        let column = map_coord(x, self.width, self.border);
        let row = map_coord(y, self.height, self.border);
        match (column, row) {
            (Some(x), Some(y)) => self.rows[0].as_chunks().0[y * self.width + x],
            _ => [border_value(self.border); C],
        }
    }

    /// Index of the first sample of each pixel `(x, y)`, if the `N x N` pixels
    /// from there all lie inside. The coordinates are integers, or NaN.
    #[inline(always)]
    fn inside<S: Simd>(&self, x: f32x8<S>, y: f32x8<S>) -> Option<[u32; LANES]> {
        let columns = x.simd_ge(0.0) & x.simd_lt(self.ends[0]);
        let rows = y.simd_ge(0.0) & y.simd_lt(self.ends[1]);
        if !(columns & rows).all_true() {
            return None;
        }
        let (x, y): (i32x8<S>, i32x8<S>) = (x.to_int(), y.to_int());
        let first = (y * self.width as i32 + x) * C as i32;
        Some(first.cast_unsigned().to_array())
    }

    /// Whether the `N x N` pixels from each `(x, y)` all have the value of a
    /// constant border, because the lanes lie beyond the same side.
    #[inline(always)]
    fn all_border<S: Simd>(&self, x: i32x8<S>, y: i32x8<S>) -> bool {
        let before = -(N as i32);
        matches!(self.border, BorderMode::Constant(_))
            && (x.simd_le(before).all_true()
                || x.simd_ge(self.width as i32).all_true()
                || y.simd_le(before).all_true()
                || y.simd_ge(self.height as i32).all_true())
    }
}

/// `v` as a coordinate that fits an `i32`. NaN is outside the image too.
#[inline(always)]
fn limit<S: Simd>(simd: S, v: f32x8<S>) -> f32x8<S> {
    let above = v.simd_gt(-FAR);
    above.select(v, f32x8::splat(simd, -FAR)).min(FAR)
}

/// The `N x N` pixels around each lane, `N` even and at most `ROWS`, of at most 4
/// channels.
pub trait Windows<T> {
    fn new() -> Self;

    /// Set the windows, given the pixels of each lane and row.
    fn set<'a, S: Simd, const N: usize, const C: usize>(
        &mut self,
        simd: S,
        row: impl Fn(usize, usize) -> &'a [[T; C]; N],
    ) where
        T: 'a;

    /// Channel `c` of the pixel in row `j`, column `i` of each window.
    fn get<S: Simd, const N: usize, const C: usize>(&self, simd: S, at: [usize; 3]) -> f32x8<S>;
}

const ROWS: usize = 8;

/// Set the windows whose pixels all lie inside.
#[inline(always)]
fn fill<S: Simd, T: Rows, const N: usize, const C: usize>(
    simd: S,
    windows: &mut T::Windows,
    source: &Source<T, N, C>,
    first: [u32; LANES],
) {
    windows.set::<S, N, C>(
        simd,
        #[inline(always)]
        |lane, j| pixels(&source.rows[j][first[lane] as usize..]),
    );
}

/// The first `N` pixels.
#[inline(always)]
fn pixels<T, const N: usize, const C: usize>(samples: &[T]) -> &[[T; C]; N] {
    let pixels = samples.as_chunks().0;
    pixels.first_chunk().expect("the window lies inside")
}

#[inline(never)]
fn fill_at_border<S: Simd, T: Rows + Default, const N: usize, const C: usize>(
    simd: S,
    windows: &mut T::Windows,
    source: &Source<T, N, C>,
    x: [i32; LANES],
    y: [i32; LANES],
) {
    let pixel = |lane: usize, j: usize, i: usize| {
        source.pixel(x[lane] as isize + i as isize, y[lane] as isize + j as isize)
    };
    let pixels: [[[[T; C]; N]; N]; LANES] = std::array::from_fn(|lane| {
        std::array::from_fn(|j| std::array::from_fn(|i| pixel(lane, j, i)))
    });
    windows.set::<S, N, C>(simd, |lane, j| &pixels[lane][j]);
}

/// The windows of integers, packed: those of row `j` fill the words `[j][0]`,
/// `[j][1]`... Two rows of two bytes share a word.
///
/// Each vector of words is put together in a register. A processor waits when it
/// loads a vector from memory that was just written word by word.
pub struct WordWindows([[[u32; LANES]; 2 * ROWS]; ROWS]);

/// Store the words `word(lane)`.
#[inline(always)]
fn store_words<S: Simd>(simd: S, out: &mut [u32; LANES], word: impl Fn(usize) -> u32) {
    // `array::from_fn` would stay a call per vector here.
    let mut words = [0; LANES];
    for (lane, out) in words.iter_mut().enumerate() {
        *out = word(lane);
    }
    u32x8::load_array(simd, words).store_array(out);
}

impl Windows<u8> for WordWindows {
    #[inline(always)]
    fn new() -> Self {
        WordWindows([[[0; LANES]; 2 * ROWS]; ROWS])
    }

    #[inline(always)]
    fn set<'a, S: Simd, const N: usize, const C: usize>(
        &mut self,
        simd: S,
        row: impl Fn(usize, usize) -> &'a [[u8; C]; N],
    ) {
        #[inline(always)]
        fn half<const C: usize>(row: &[[u8; C]], at: usize) -> u32 {
            let row = row.as_flattened();
            u32::from(u16::from_le_bytes([row[at], row[at + 1]]))
        }
        if N * C == 2 {
            store_words(
                simd,
                &mut self.0[0][0],
                #[inline(always)]
                |lane| half(row(lane, 0), 0) | half(row(lane, 1), 0) << 16,
            );
            return;
        }
        for (j, words) in self.0[..N].iter_mut().enumerate() {
            for (k, words) in words[..N * C / 4].iter_mut().enumerate() {
                store_words(
                    simd,
                    words,
                    #[inline(always)]
                    |lane| {
                        let row = row(lane, j).as_flattened();
                        u32::from_le_bytes([
                            row[4 * k],
                            row[4 * k + 1],
                            row[4 * k + 2],
                            row[4 * k + 3],
                        ])
                    },
                );
            }
            if N * C % 4 == 2 {
                store_words(
                    simd,
                    &mut words[N * C / 4],
                    #[inline(always)]
                    |lane| half(row(lane, j), N * C - 2),
                );
            }
        }
    }

    #[inline(always)]
    fn get<S: Simd, const N: usize, const C: usize>(
        &self,
        simd: S,
        [j, i, c]: [usize; 3],
    ) -> f32x8<S> {
        let (j, byte) = match N * C {
            2 => (0, j * 2 + i),
            _ => (j, i * C + c),
        };
        let word = u32x8::load_array_ref(simd, &self.0[j][byte / 4]);
        ((word >> (byte % 4 * 8) as u32) & 0xff).to_float()
    }
}

impl Windows<u16> for WordWindows {
    #[inline(always)]
    fn new() -> Self {
        WordWindows([[[0; LANES]; 2 * ROWS]; ROWS])
    }

    #[inline(always)]
    fn set<'a, S: Simd, const N: usize, const C: usize>(
        &mut self,
        simd: S,
        row: impl Fn(usize, usize) -> &'a [[u16; C]; N],
    ) {
        for (j, words) in self.0[..N].iter_mut().enumerate() {
            for (k, words) in words[..N * C / 2].iter_mut().enumerate() {
                store_words(
                    simd,
                    words,
                    #[inline(always)]
                    |lane| {
                        let row = row(lane, j).as_flattened();
                        u32::from(row[2 * k]) | u32::from(row[2 * k + 1]) << 16
                    },
                );
            }
        }
    }

    #[inline(always)]
    fn get<S: Simd, const N: usize, const C: usize>(
        &self,
        simd: S,
        [j, i, c]: [usize; 3],
    ) -> f32x8<S> {
        let half = i * C + c;
        let word = u32x8::load_array_ref(simd, &self.0[j][half / 2]);
        ((word >> (half % 2 * 16) as u32) & 0xffff).to_float()
    }
}

/// The windows of `f32`: sample `k` of row `j` in `[j][k]`.
pub struct FloatWindows([[[f32; LANES]; 4 * ROWS]; ROWS]);

impl Windows<f32> for FloatWindows {
    #[inline(always)]
    fn new() -> Self {
        FloatWindows([[[0.0; LANES]; 4 * ROWS]; ROWS])
    }

    #[inline(always)]
    fn set<'a, S: Simd, const N: usize, const C: usize>(
        &mut self,
        simd: S,
        row: impl Fn(usize, usize) -> &'a [[f32; C]; N],
    ) {
        for (j, samples) in self.0[..N].iter_mut().enumerate() {
            let pairs = samples[..N * C].as_chunks_mut::<2>().0;
            for (k, [even, odd]) in pairs.iter_mut().enumerate() {
                // Two neighbours are one load: 8 loads for 16 samples.
                let mut halves = [[[0.0; 2]; LANES / 2]; 2];
                for (lane, pair) in halves.as_flattened_mut().iter_mut().enumerate() {
                    let row = row(lane, j).as_flattened();
                    *pair = [row[2 * k], row[2 * k + 1]];
                }
                let low = f32x8::from_slice(simd, halves[0].as_flattened());
                let high = f32x8::from_slice(simd, halves[1].as_flattened());
                low.unzip_low(high).store_array(even);
                low.unzip_high(high).store_array(odd);
            }
        }
    }

    #[inline(always)]
    fn get<S: Simd, const N: usize, const C: usize>(
        &self,
        simd: S,
        [j, i, c]: [usize; 3],
    ) -> f32x8<S> {
        f32x8::load_array_ref(simd, &self.0[j][i * C + c])
    }
}

/// An interpolation between `N x N` pixels, `N` even.
trait Kernel<const N: usize> {
    type Weights<S: Simd>: Copy;
    /// What an axis needs, given the fractions of its coordinates.
    fn weights<S: Simd>(simd: S, fraction: f32x8<S>) -> Self::Weights<S>;
    /// Channel `c` of `C`.
    fn mix<S: Simd, T, W: Windows<T>, const C: usize>(
        simd: S,
        windows: &W,
        c: usize,
        wx: Self::Weights<S>,
        wy: Self::Weights<S>,
    ) -> f32x8<S>;
}

#[derive(Clone, Copy)]
struct Linear;

impl Kernel<2> for Linear {
    type Weights<S: Simd> = f32x8<S>;

    #[inline(always)]
    fn weights<S: Simd>(_: S, fraction: f32x8<S>) -> f32x8<S> {
        fraction
    }

    #[inline(always)]
    fn mix<S: Simd, T, W: Windows<T>, const C: usize>(
        simd: S,
        windows: &W,
        c: usize,
        fx: f32x8<S>,
        fy: f32x8<S>,
    ) -> f32x8<S> {
        let v00 = windows.get::<S, 2, C>(simd, [0, 0, c]);
        let v10 = windows.get::<S, 2, C>(simd, [0, 1, c]);
        let v01 = windows.get::<S, 2, C>(simd, [1, 0, c]);
        let v11 = windows.get::<S, 2, C>(simd, [1, 1, c]);
        let v0 = v00 * (1.0 - fx) + v10 * fx;
        let v1 = v01 * (1.0 - fx) + v11 * fx;
        v0 * (1.0 - fy) + v1 * fy
    }
}

/// Weighted sum of channel `c` of `N x N` pixels.
#[inline(always)]
fn weighted<S: Simd, T, W: Windows<T>, const N: usize, const C: usize>(
    simd: S,
    windows: &W,
    c: usize,
    wx: [f32x8<S>; N],
    wy: [f32x8<S>; N],
) -> f32x8<S> {
    let mut sum = f32x8::splat(simd, 0.0);
    for (j, &wy) in wy.iter().enumerate() {
        for (i, &wx) in wx.iter().enumerate() {
            sum += wx * wy * windows.get::<S, N, C>(simd, [j, i, c]);
        }
    }
    sum
}

/// Keys parameter of [`crate::kernels::cubic_kernel`].
const A: f32 = -0.75;

/// [`crate::kernels::cubic_kernel`] of distances of at most 1.
#[inline(always)]
fn cubic_near<S: Simd>(x: f32x8<S>) -> f32x8<S> {
    (A + 2.0) * x * x * x - (A + 3.0) * x * x + 1.0
}

/// [`crate::kernels::cubic_kernel`] of distances from 1 to 2.
#[inline(always)]
fn cubic_far<S: Simd>(x: f32x8<S>) -> f32x8<S> {
    A * x * x * x - 5.0 * A * x * x + 8.0 * A * x - 4.0 * A
}

#[derive(Clone, Copy)]
struct Cubic;

impl Kernel<4> for Cubic {
    type Weights<S: Simd> = [f32x8<S>; 4];

    #[inline(always)]
    fn weights<S: Simd>(_: S, t: f32x8<S>) -> [f32x8<S>; 4] {
        [
            cubic_far(t + 1.0),
            cubic_near(t),
            cubic_near(1.0 - t),
            cubic_far(2.0 - t),
        ]
    }

    #[inline(always)]
    fn mix<S: Simd, T, W: Windows<T>, const C: usize>(
        simd: S,
        windows: &W,
        c: usize,
        wx: [f32x8<S>; 4],
        wy: [f32x8<S>; 4],
    ) -> f32x8<S> {
        weighted::<S, T, W, 4, C>(simd, windows, c, wx, wy)
    }
}

#[derive(Clone, Copy)]
struct Lanczos;

impl Kernel<8> for Lanczos {
    type Weights<S: Simd> = [f32x8<S>; 8];

    /// 8 taps per axis: floor(c) - 3 ..= floor(c) + 4 (the `INTER_LANCZOS4`
    /// window), normalized to unit sum.
    ///
    /// The weight at the distance `d = k - 3 - t` is `sin(pi d) sin(pi d / 4) / d^2`
    /// up to a factor. `sin(pi d)` is `sin(pi t)` for every tap but for its sign,
    /// and `sin(pi d / 4)` follows from the sine and cosine of `pi t / 4`.
    #[inline(always)]
    fn weights<S: Simd>(simd: S, t: f32x8<S>) -> [f32x8<S>; 8] {
        use std::f32::consts::{FRAC_1_SQRT_2 as H, FRAC_PI_4};
        // (-1)^k times the sine and the cosine of (k - 3) pi / 4.
        const SIN: [f32; 8] = [-H, 1.0, -H, 0.0, H, -1.0, H, 0.0];
        const COS: [f32; 8] = [-H, 0.0, H, -1.0, H, 0.0, -H, 1.0];
        let zero = f32x8::splat(simd, 0.0);
        // Both series are exact to an `f32` up to pi / 4.
        let a = t * FRAC_PI_4;
        let q = a * a;
        let sin = a
            * (1.0
                + q * (-1.0 / 6.0
                    + q * (1.0 / 120.0 + q * (-1.0 / 5040.0 + q * (1.0 / 362_880.0)))));
        let cos = 1.0 + q * (-0.5 + q * (1.0 / 24.0 + q * (-1.0 / 720.0 + q * (1.0 / 40320.0))));
        let mut weights = [zero; 8];
        let mut sum = zero;
        for (k, weight) in weights.iter_mut().enumerate() {
            let d = t + (3.0 - k as f32);
            *weight = (cos * SIN[k] - sin * COS[k]) / (d * d);
            sum += *weight;
        }
        // At a pixel the weights are 0/0. So close to it, they are 0 or 1.
        let at_pixel = t.simd_lt(1e-6);
        for (k, weight) in weights.iter_mut().enumerate() {
            let there = f32x8::splat(simd, if k == 3 { 1.0 } else { 0.0 });
            *weight = at_pixel.select(there, *weight / sum);
        }
        weights
    }

    #[inline(always)]
    fn mix<S: Simd, T, W: Windows<T>, const C: usize>(
        simd: S,
        windows: &W,
        c: usize,
        wx: [f32x8<S>; 8],
        wy: [f32x8<S>; 8],
    ) -> f32x8<S> {
        weighted::<S, T, W, 8, C>(simd, windows, c, wx, wy)
    }
}

/// Computes output pixels from their source coordinates.
trait Sampler<T: Rows, const C: usize>: Copy + Sync {
    fn sample<S: Simd>(
        &self,
        simd: S,
        windows: &mut T::Windows,
        x: f32x8<S>,
        y: f32x8<S>,
        out: &mut [[T; C]; LANES],
    );
}

#[derive(Clone, Copy)]
struct Nearest<'a, T, const C: usize>(Source<'a, T, 1, C>);

impl<T: Sample, const C: usize> Sampler<T, C> for Nearest<'_, T, C> {
    #[inline(always)]
    fn sample<S: Simd>(
        &self,
        simd: S,
        _: &mut T::Windows,
        x: f32x8<S>,
        y: f32x8<S>,
        out: &mut [[T; C]; LANES],
    ) {
        let source = &self.0;
        // Halves to even, as `v_round` in OpenCV 5.1's warp_kernels.simd.hpp.
        let (x, y) = (x.round_ties_even(), y.round_ties_even());
        if let Some(first) = source.inside(x, y) {
            for (out, first) in out.iter_mut().zip(first) {
                let first = first as usize;
                out.copy_from_slice(&source.rows[0][first..first + C]);
            }
            return;
        }
        let x: i32x8<S> = limit(simd, x).to_int();
        let y: i32x8<S> = limit(simd, y).to_int();
        if source.all_border(x, y) {
            *out = [[border_value(source.border); C]; LANES];
        } else {
            let (x, y) = (x.to_array(), y.to_array());
            for (out, (x, y)) in out.iter_mut().zip(x.into_iter().zip(y)) {
                *out = source.pixel(x as isize, y as isize);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Interpolated<'a, T, K, const N: usize, const C: usize>(Source<'a, T, N, C>, K);

impl<T: Sample, K: Kernel<N> + Copy + Sync, const N: usize, const C: usize> Sampler<T, C>
    for Interpolated<'_, T, K, N, C>
{
    #[inline(always)]
    fn sample<S: Simd>(
        &self,
        simd: S,
        windows: &mut T::Windows,
        x: f32x8<S>,
        y: f32x8<S>,
        out: &mut [[T; C]; LANES],
    ) {
        let source = &self.0;
        // Pixels before the coordinate, on each axis.
        let before = N as i32 / 2 - 1;
        let (left, top) = (x.floor(), y.floor());
        let mut fractions = [x - left, y - top];
        let first = source.inside(left - before as f32, top - before as f32);
        if let Some(first) = first {
            fill(simd, windows, source, first);
        } else {
            let (x, y) = (limit(simd, x), limit(simd, y));
            let (left, top) = (x.floor(), y.floor());
            fractions = [x - left, y - top];
            let left = left.to_int::<i32x8<S>>() - before;
            let top = top.to_int::<i32x8<S>>() - before;
            if source.all_border(left, top) {
                *out = [[border_value(source.border); C]; LANES];
                return;
            }
            fill_at_border(simd, windows, source, left.to_array(), top.to_array());
        }
        let wx = K::weights(simd, fractions[0]);
        let wy = K::weights(simd, fractions[1]);

        let mut channels = [f32x8::splat(simd, 0.0); C];
        for (c, channel) in channels.iter_mut().enumerate() {
            *channel = K::mix::<S, T, T::Windows, C>(simd, windows, c, wx, wy);
        }
        T::store(simd, channels, out);
    }
}

/// The `width x height` image whose pixel `(x, y)` is `src` at the source
/// coordinates of `(x, y)`. No size is zero.
pub(crate) fn sample_image<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    width: u32,
    height: u32,
    sampling: Sampling<P::Subpixel>,
    coordinates: impl Coordinates,
) -> Image<P> {
    sample_image_at(Level::new(), src, width, height, sampling, coordinates)
}

fn sample_image_at<P: Pixel<Subpixel: Sample>>(
    level: Level,
    src: &Image<P>,
    width: u32,
    height: u32,
    sampling: Sampling<P::Subpixel>,
    coordinates: impl Coordinates,
) -> Image<P> {
    let mut dst = Image::<P>::new(width, height);
    let (samples, size) = (src.as_raw(), src.dimensions());
    let row_len = width as usize * usize::from(P::CHANNEL_COUNT);
    let (raw, at) = (&mut dst, coordinates);
    match P::CHANNEL_COUNT {
        1 => sample_rows::<_, 1>(level, samples, size, raw, row_len, sampling, at),
        2 => sample_rows::<_, 2>(level, samples, size, raw, row_len, sampling, at),
        3 => sample_rows::<_, 3>(level, samples, size, raw, row_len, sampling, at),
        4 => sample_rows::<_, 4>(level, samples, size, raw, row_len, sampling, at),
        // No type of the `image` crate has more: such pixels are sampled one
        // channel at a time.
        n => {
            let n = usize::from(n);
            let mut out = vec![P::Subpixel::default(); width as usize * height as usize];
            for c in 0..n {
                let plane: Vec<_> = src.iter().skip(c).step_by(n).copied().collect();
                let row_len = width as usize;
                sample_rows::<_, 1>(level, &plane, size, &mut out, row_len, sampling, at);
                for (out, &v) in raw.iter_mut().skip(c).step_by(n).zip(&out) {
                    *out = v;
                }
            }
        }
    }
    dst
}

/// [`sample_image`] of `C` channels, with rows of `row_len` samples.
fn sample_rows<T: Sample, const C: usize>(
    level: Level,
    src: &[T],
    size: (u32, u32),
    dst: &mut [T],
    row_len: usize,
    sampling: Sampling<T>,
    coordinates: impl Coordinates,
) {
    fn fill_with<T: Sample, const C: usize>(
        level: Level,
        dst: &mut [T],
        row_len: usize,
        coordinates: impl Coordinates,
        sampler: impl Sampler<T, C>,
    ) {
        dst.par_chunks_mut(row_len)
            .enumerate()
            .for_each(|(y, row)| {
                let row = row.as_chunks_mut().0;
                dispatch!(level, simd => fill_row(simd, row, y, coordinates, sampler));
            });
    }

    let border = sampling.border;
    match sampling.interpolation {
        Interpolation::Nearest => {
            let sampler = Nearest(Source::<_, 1, C>::new(src, size, border));
            fill_with(level, dst, row_len, coordinates, sampler);
        }
        // Area averaging is a resize of a rectangle, not a sample at one
        // coordinate. A warp asks for a point, so this is bilinear.
        Interpolation::Linear | Interpolation::Area => {
            let sampler = Interpolated(Source::<_, 2, C>::new(src, size, border), Linear);
            fill_with(level, dst, row_len, coordinates, sampler);
        }
        Interpolation::Cubic => {
            let sampler = Interpolated(Source::<_, 4, C>::new(src, size, border), Cubic);
            fill_with(level, dst, row_len, coordinates, sampler);
        }
        Interpolation::Lanczos => {
            let sampler = Interpolated(Source::<_, 8, C>::new(src, size, border), Lanczos);
            fill_with(level, dst, row_len, coordinates, sampler);
        }
    }
}

#[inline(always)]
fn fill_row<S: Simd, T: Sample, const C: usize>(
    simd: S,
    row: &mut [[T; C]],
    y: usize,
    coordinates: impl Coordinates,
    sampler: impl Sampler<T, C>,
) {
    let mut windows = T::Windows::new();
    for (i, out) in row.chunks_mut(LANES).enumerate() {
        let [x, y] = coordinates.lanes(simd, i * LANES, y);
        if let Some(out) = out.as_mut_array() {
            sampler.sample(simd, &mut windows, x, y, out);
        } else {
            let mut pixels = [[T::default(); C]; LANES];
            sampler.sample(simd, &mut windows, x, y, &mut pixels);
            out.copy_from_slice(&pixels[..out.len()]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{cubic_kernel, lanczos_kernel};
    use image::{Luma, LumaA, Rgb, Rgba};

    /// One pixel, computed on its own.
    fn reference<T: Sample, const C: usize>(
        source: &Source<T, 1, C>,
        sampling: Sampling<T>,
        x: f32,
        y: f32,
    ) -> [T; C] {
        let limit = |v: f32| if v.is_nan() { -FAR } else { v.clamp(-FAR, FAR) };
        let (x, y) = (limit(x), limit(y));
        let (left, top) = (x.floor(), y.floor());
        let (fx, fy) = (x - left, y - top);
        let pixel = |i: isize, j: isize| {
            source
                .pixel(left as isize + i, top as isize + j)
                .map(Into::<f32>::into)
        };
        let weighted = |wx: &[f32], wy: &[f32]| {
            let first = 1 - wx.len() as isize / 2;
            let mut sum = [0.0; C];
            for (j, wy) in (first..).zip(wy) {
                for (i, wx) in (first..).zip(wx) {
                    for (sum, v) in sum.iter_mut().zip(pixel(i, j)) {
                        *sum += wx * wy * v;
                    }
                }
            }
            sum
        };
        let value = match sampling.interpolation {
            Interpolation::Nearest => {
                let index = |v: f32| v.round_ties_even() as isize;
                return source.pixel(index(x), index(y));
            }
            Interpolation::Linear | Interpolation::Area => {
                let row = |j| {
                    let (a, b) = (pixel(0, j), pixel(1, j));
                    std::array::from_fn::<_, C, _>(|c| a[c] * (1.0 - fx) + b[c] * fx)
                };
                let (a, b) = (row(0), row(1));
                std::array::from_fn(|c| a[c] * (1.0 - fy) + b[c] * fy)
            }
            Interpolation::Cubic => {
                let weights = |t: f32| [t + 1.0, t, 1.0 - t, 2.0 - t].map(cubic_kernel);
                weighted(&weights(fx), &weights(fy))
            }
            Interpolation::Lanczos => {
                let weights = |t: f32| {
                    let w: [f32; 8] = std::array::from_fn(|k| lanczos_kernel(k as f32 - 3.0 - t));
                    let sum = w.iter().sum::<f32>();
                    w.map(|w| w / sum)
                };
                weighted(&weights(fx), &weights(fy))
            }
        };
        value.map(T::round)
    }

    #[derive(Clone, Copy)]
    struct Points<'a>(&'a [[f32; 2]], usize);

    impl Coordinates for Points<'_> {
        fn lanes<S: Simd>(&self, simd: S, x: usize, y: usize) -> [f32x8<S>; 2] {
            [0, 1].map(|axis| {
                f32x8::from_fn(simd, |i| {
                    let point = self.0.get(y * self.1 + x + i);
                    point.map_or(f32::NAN, |point| point[axis])
                })
            })
        }
    }

    fn noise() -> impl Iterator<Item = u32> {
        std::iter::successors(Some(1u32), |s| {
            Some(s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223))
        })
        .map(|s| s >> 8)
    }

    fn check<P: Pixel<Subpixel: Sample>, const C: usize>(
        width: u32,
        height: u32,
        value: impl Fn(u32) -> P::Subpixel,
    ) {
        let samples = noise().take((width * height) as usize * C);
        let src = Image::<P>::from_raw(width, height, samples.map(&value).collect()).unwrap();
        let largest = src
            .iter()
            .map(|&v| Into::<f32>::into(v).abs())
            .fold(0.0, f32::max);
        // Rows of 8 near each other, as in a warp, then points anywhere, on
        // pixels and half-way between them too.
        let (columns, rows) = (43, 40);
        let mut random = noise().skip(9).map(|v| (v & 0xffff) as f32 / 65536.0);
        let mut points = Vec::new();
        let mut near = [0.0; 2];
        for i in 0..columns * rows {
            let mut next = || random.next().unwrap();
            let mut point = [next(), next()];
            if i % 8 == 0 || i > columns * rows / 2 {
                near = [
                    next() * (width + 24) as f32 - 12.0,
                    next() * (height + 24) as f32 - 12.0,
                ];
            }
            let step = if i % 5 == 0 { 0.5 } else { 1.0 / 65536.0 };
            for (v, near) in point.iter_mut().zip(near) {
                *v = ((*v + near) / step).floor() * step;
            }
            points.push(point);
        }
        let odd = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 1e20, -1e9];
        for (point, v) in points.iter_mut().skip(100).zip(odd) {
            point[0] = v;
        }
        for (point, v) in points.iter_mut().skip(103).zip(odd) {
            point[1] = v;
        }
        let points = Points(&points, columns);

        for border in [
            BorderMode::Constant(P::Subpixel::default()),
            BorderMode::Constant(value(77)),
            BorderMode::Replicate,
            BorderMode::Reflect,
            BorderMode::Reflect101,
            BorderMode::Wrap,
        ] {
            for interpolation in [
                Interpolation::Nearest,
                Interpolation::Linear,
                Interpolation::Cubic,
                Interpolation::Lanczos,
            ] {
                let sampling = Sampling {
                    interpolation,
                    border,
                };
                let source = Source::<_, 1, C>::new(src.as_raw(), src.dimensions(), border);
                let want = points.0.iter();
                let want = want.map(|&[x, y]| reference(&source, sampling, x, y));
                let want: Vec<[P::Subpixel; C]> = want.collect();
                for level in [Level::new(), Level::baseline()] {
                    let size = (columns as u32, rows as u32);
                    let got = sample_image_at(level, &src, size.0, size.1, sampling, points);
                    let got = got.as_raw().as_chunks::<C>().0;
                    // Floats differ in the last bits where all pixels are the
                    // border's constant, which is not interpolated. Lanczos
                    // weights are not computed as here.
                    let float = P::Subpixel::round(0.5).into() == 0.5;
                    let near = |a: P::Subpixel, b: P::Subpixel| {
                        let (a, b): (f32, f32) = (a.into(), b.into());
                        let slack = match (float, interpolation) {
                            (true, _) => 3e-6 * largest,
                            (false, Interpolation::Lanczos) => 1.0,
                            (false, _) => 0.0,
                        };
                        (a - b).abs() <= slack
                    };
                    let bad =
                        (0..want.len()).find(|&i| !(0..C).all(|c| near(got[i][c], want[i][c])));
                    let bad = bad.map(|i| (points.0[i], got[i], want[i]));
                    assert_eq!(bad, None, "{width}x{height} {sampling:?} {level:?}");
                }
            }
        }
    }

    #[test]
    fn rows_equal_single_pixels() {
        for (width, height) in [(37, 29), (1, 1), (3, 5), (64, 2)] {
            check::<Luma<u8>, 1>(width, height, |v| v as u8);
            check::<LumaA<u8>, 2>(width, height, |v| v as u8);
            check::<Rgb<u8>, 3>(width, height, |v| v as u8);
            check::<Rgba<u8>, 4>(width, height, |v| v as u8);
            check::<Luma<u16>, 1>(width, height, |v| v as u16);
            check::<Rgb<u16>, 3>(width, height, |v| v as u16);
            check::<Luma<f32>, 1>(width, height, |v| v as f32 - 9e6);
            check::<Rgba<f32>, 4>(width, height, |v| v as f32 * 1e-9);
        }
    }

    /// `image` has no type of five channels, but its trait is open.
    #[derive(Clone, Copy, Debug, PartialEq)]
    #[repr(transparent)]
    struct Five([u8; 5]);

    impl Pixel for Five {
        type Subpixel = u8;
        const CHANNEL_COUNT: u8 = 5;
        const COLOR_MODEL: &'static str = "FIVE";
        fn channels(&self) -> &[u8] {
            &self.0
        }
        fn channels_mut(&mut self) -> &mut [u8] {
            &mut self.0
        }
        fn channels4(&self) -> (u8, u8, u8, u8) {
            unreachable!()
        }
        fn from_channels(_: u8, _: u8, _: u8, _: u8) -> Self {
            unreachable!()
        }
        fn from_slice(_: &[u8]) -> &Self {
            unreachable!()
        }
        fn from_slice_mut(_: &mut [u8]) -> &mut Self {
            unreachable!()
        }
        fn to_rgb(&self) -> Rgb<u8> {
            unreachable!()
        }
        fn to_rgba(&self) -> Rgba<u8> {
            unreachable!()
        }
        fn to_luma(&self) -> Luma<u8> {
            unreachable!()
        }
        fn to_luma_alpha(&self) -> LumaA<u8> {
            unreachable!()
        }
        fn map<F: FnMut(u8) -> u8>(&self, f: F) -> Self {
            Five(self.0.map(f))
        }
        fn apply<F: FnMut(u8) -> u8>(&mut self, _: F) {
            unreachable!()
        }
        fn map_with_alpha<F: FnMut(u8) -> u8, G: FnMut(u8) -> u8>(&self, _: F, _: G) -> Self {
            unreachable!()
        }
        fn apply_with_alpha<F: FnMut(u8) -> u8, G: FnMut(u8) -> u8>(&mut self, _: F, _: G) {
            unreachable!()
        }
        fn map2<F: FnMut(u8, u8) -> u8>(&self, _: &Self, _: F) -> Self {
            unreachable!()
        }
        fn apply2<F: FnMut(u8, u8) -> u8>(&mut self, _: &Self, _: F) {
            unreachable!()
        }
        fn invert(&mut self) {
            unreachable!()
        }
        fn blend(&mut self, _: &Self) {
            unreachable!()
        }
    }

    #[test]
    fn any_number_of_channels() {
        check::<Five, 5>(37, 29, |v| v as u8);
    }
}
