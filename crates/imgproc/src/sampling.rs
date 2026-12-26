//! `u8` images sampled between their pixels: the inner loop of the warps.
//!
//! An output row is computed [`LANES`] pixels at a time: their source
//! coordinates, the pixels around those (without border checks when all of
//! them lie inside the source), then the interpolation.
//!
//! Code that handles vectors must be inlined into `dispatch!`, which is where
//! the instruction set is enabled. So it stays in functions marked
//! `inline(always)`: a closure over vectors, or passing one to a function such
//! as `array::map`, costs a call per vector operation.

use crate::channels::{Image8, border_value, map_coord};
use crate::kernels::lanczos_kernel;
use crate::{BorderMode, Interpolation};
use fearless_simd::{Level, Simd, dispatch, f32x8, i32x8, prelude::*, u32x8};
use image::{Luma, Pixel};
use rayon::prelude::*;

/// Pixels computed together.
pub(crate) const LANES: usize = 8;

/// Coordinates beyond this are as far outside any image as this one.
const FAR: f32 = 1e9;

/// How [`sample_image`] reads its source.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sampling {
    pub(crate) interpolation: Interpolation,
    pub(crate) border: BorderMode,
}

/// Where each output pixel lies in the source.
pub(crate) trait Coordinates: Copy + Sync {
    /// Source `x` and `y` of the output pixels from column `x` of row `y`.
    /// Lanes beyond the end of the row are not used.
    fn lanes<S: Simd>(&self, simd: S, x: usize, y: usize) -> [f32x8<S>; 2];
}

/// An image of `C` channels to read `N x N` pixels at a time.
#[derive(Clone, Copy)]
struct Source<'a, const N: usize, const C: usize> {
    /// The pixels from row `j` on.
    rows: [&'a [u8]; N],
    width: usize,
    height: usize,
    /// Columns and rows where `N` pixels fit before the end.
    ends: [f32; 2],
    border: BorderMode,
}

impl<'a, const N: usize, const C: usize> Source<'a, N, C> {
    /// The image has `C` channels.
    fn new<P: Pixel<Subpixel = u8>>(image: &'a Image8<P>, border: BorderMode) -> Self {
        let (width, height) = (image.width() as usize, image.height() as usize);
        // An `f32` holds the coordinates of such an image, an `i32` its
        // indices. Larger ones are read as if all pixels were at a border.
        let indexable = width.max(height) <= 1 << 24 && image.as_raw().len() <= i32::MAX as usize;
        let ends = if indexable {
            [width, height].map(|len| (len + 1).saturating_sub(N) as f32)
        } else {
            [0.0; 2]
        };
        let bytes = image.as_raw();
        let stride = width * C;
        Source {
            rows: std::array::from_fn(|j| bytes.get(j * stride..).unwrap_or_default()),
            width,
            height,
            ends,
            border,
        }
    }

    /// The pixel at column `x`, row `y`, which may lie outside.
    fn pixel(&self, x: isize, y: isize) -> [u8; C] {
        let column = map_coord(x, self.width, self.border);
        let row = map_coord(y, self.height, self.border);
        match (column, row) {
            (Some(x), Some(y)) => self.rows[0].as_chunks().0[y * self.width + x],
            _ => [border_value(self.border); C],
        }
    }

    /// Index of the first byte of each pixel `(x, y)`, if the `N x N` pixels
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

/// The `N x N` pixels around each lane, `N` even and at most `ROWS`, of at
/// most 4 channels. The bytes of row `j` fill the words `[j][0]`, `[j][1]`...
/// Two rows of two bytes share a word.
struct Windows([[[u32; LANES]; ROWS]; ROWS]);

const ROWS: usize = 8;

impl Windows {
    /// Set the windows, given `N * C` bytes per lane and row.
    #[inline(always)]
    fn set<'a, const N: usize, const C: usize>(&mut self, row: impl Fn(usize, usize) -> &'a [u8]) {
        let half = |row: &[u8], at: usize| u32::from(u16::from_le_bytes([row[at], row[at + 1]]));
        if N * C == 2 {
            for (lane, out) in self.0[0][0].iter_mut().enumerate() {
                *out = half(row(lane, 0), 0) | half(row(lane, 1), 0) << 16;
            }
            return;
        }
        for (j, words) in self.0[..N].iter_mut().enumerate() {
            for lane in 0..LANES {
                let row = row(lane, j);
                for (out, &word) in words.iter_mut().zip(row.as_chunks::<4>().0) {
                    out[lane] = u32::from_le_bytes(word);
                }
                if N * C % 4 == 2 {
                    words[N * C / 4][lane] = half(row, N * C - 2);
                }
            }
        }
    }

    #[inline(always)]
    fn fill<const N: usize, const C: usize>(&mut self, source: &Source<N, C>, first: [u32; LANES]) {
        self.set::<N, C>(
            #[inline(always)]
            |lane, j| {
                let first = first[lane] as usize;
                &source.rows[j][first..first + N * C]
            },
        );
    }

    #[inline(never)]
    fn fill_at_border<const N: usize, const C: usize>(
        &mut self,
        source: &Source<N, C>,
        x: [i32; LANES],
        y: [i32; LANES],
    ) {
        let pixel = |lane: usize, j: usize, i: usize| {
            source.pixel(x[lane] as isize + i as isize, y[lane] as isize + j as isize)
        };
        let windows: [[[[u8; C]; N]; N]; LANES] = std::array::from_fn(|lane| {
            std::array::from_fn(|j| std::array::from_fn(|i| pixel(lane, j, i)))
        });
        self.set::<N, C>(|lane, j| windows[lane][j].as_flattened());
    }

    /// Channel `c` of the pixel in row `j`, column `i` of each window.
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

/// An interpolation between `N x N` pixels, `N` even.
trait Kernel<const N: usize> {
    type Weights<S: Simd>: Copy;
    /// What an axis needs, given the fractions of its coordinates.
    fn weights<S: Simd>(simd: S, fraction: f32x8<S>) -> Self::Weights<S>;
    /// Channel `c` of `C`.
    fn mix<S: Simd, const C: usize>(
        simd: S,
        windows: &Windows,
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
    fn mix<S: Simd, const C: usize>(
        simd: S,
        windows: &Windows,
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
fn weighted<S: Simd, const N: usize, const C: usize>(
    simd: S,
    windows: &Windows,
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
    fn mix<S: Simd, const C: usize>(
        simd: S,
        windows: &Windows,
        c: usize,
        wx: [f32x8<S>; 4],
        wy: [f32x8<S>; 4],
    ) -> f32x8<S> {
        weighted::<S, 4, C>(simd, windows, c, wx, wy)
    }
}

#[derive(Clone, Copy)]
struct Lanczos;

impl Kernel<8> for Lanczos {
    type Weights<S: Simd> = [f32x8<S>; 8];

    /// 8 taps per axis: floor(c) - 3 ..= floor(c) + 4 (the `INTER_LANCZOS4`
    /// window), normalized to unit sum.
    #[inline(always)]
    fn weights<S: Simd>(simd: S, fraction: f32x8<S>) -> [f32x8<S>; 8] {
        let mut lanes = [[0.0; LANES]; 8];
        for (lane, t) in fraction.to_array().into_iter().enumerate() {
            let mut w: [f32; 8] = std::array::from_fn(|k| lanczos_kernel(k as f32 - 3.0 - t));
            let sum = w.iter().sum::<f32>();
            if sum != 0.0 {
                for w in &mut w {
                    *w /= sum;
                }
            }
            for (lanes, w) in lanes.iter_mut().zip(w) {
                lanes[lane] = w;
            }
        }
        let mut weights = [f32x8::splat(simd, 0.0); 8];
        for (weights, lanes) in weights.iter_mut().zip(&lanes) {
            *weights = f32x8::load_array_ref(simd, lanes);
        }
        weights
    }

    #[inline(always)]
    fn mix<S: Simd, const C: usize>(
        simd: S,
        windows: &Windows,
        c: usize,
        wx: [f32x8<S>; 8],
        wy: [f32x8<S>; 8],
    ) -> f32x8<S> {
        weighted::<S, 8, C>(simd, windows, c, wx, wy)
    }
}

/// Computes output pixels from their source coordinates.
trait Sampler<const C: usize>: Copy + Sync {
    fn sample<S: Simd>(
        &self,
        simd: S,
        windows: &mut Windows,
        x: f32x8<S>,
        y: f32x8<S>,
        out: &mut [[u8; C]; LANES],
    );
}

#[derive(Clone, Copy)]
struct Nearest<'a, const C: usize>(Source<'a, 1, C>);

impl<const C: usize> Sampler<C> for Nearest<'_, C> {
    #[inline(always)]
    fn sample<S: Simd>(
        &self,
        simd: S,
        _: &mut Windows,
        x: f32x8<S>,
        y: f32x8<S>,
        out: &mut [[u8; C]; LANES],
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
struct Interpolated<'a, K, const N: usize, const C: usize>(Source<'a, N, C>, K);

impl<K: Kernel<N> + Copy + Sync, const N: usize, const C: usize> Sampler<C>
    for Interpolated<'_, K, N, C>
{
    #[inline(always)]
    fn sample<S: Simd>(
        &self,
        simd: S,
        windows: &mut Windows,
        x: f32x8<S>,
        y: f32x8<S>,
        out: &mut [[u8; C]; LANES],
    ) {
        let source = &self.0;
        // Pixels before the coordinate, on each axis.
        let before = N as i32 / 2 - 1;
        let (left, top) = (x.floor(), y.floor());
        let mut fractions = [x - left, y - top];
        let first = source.inside(left - before as f32, top - before as f32);
        if let Some(first) = first {
            windows.fill::<N, C>(source, first);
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
            windows.fill_at_border::<N, C>(source, left.to_array(), top.to_array());
        }
        let wx = K::weights(simd, fractions[0]);
        let wy = K::weights(simd, fractions[1]);

        let mut words = u32x8::splat(simd, 0);
        for c in 0..C {
            let channel = K::mix::<S, C>(simd, windows, c, wx, wy);
            // Halves to even and saturated, as OpenCV stores a float.
            let channel = channel.max(0.0).min(255.0).round_ties_even();
            words |= channel.to_int::<u32x8<S>>() << (8 * c) as u32;
        }
        if C == 1 {
            let halves = words.narrow(words);
            let bytes = halves.narrow(halves);
            out.as_flattened_mut()
                .copy_from_slice(&bytes.as_slice()[..LANES]);
        } else {
            for (out, word) in out.iter_mut().zip(words.to_array()) {
                out.copy_from_slice(&word.to_le_bytes()[..C]);
            }
        }
    }
}

/// The `width x height` image whose pixel `(x, y)` is `src` at the source
/// coordinates of `(x, y)`. No size is zero.
pub(crate) fn sample_image<P: Pixel<Subpixel = u8>>(
    src: &Image8<P>,
    width: u32,
    height: u32,
    sampling: Sampling,
    coordinates: impl Coordinates,
) -> Image8<P> {
    sample_image_at(Level::new(), src, width, height, sampling, coordinates)
}

fn sample_image_at<P: Pixel<Subpixel = u8>>(
    level: Level,
    src: &Image8<P>,
    width: u32,
    height: u32,
    sampling: Sampling,
    coordinates: impl Coordinates,
) -> Image8<P> {
    fn fill<const C: usize, P: Pixel<Subpixel = u8>>(
        level: Level,
        src: &Image8<P>,
        dst: &mut Image8<P>,
        sampling: Sampling,
        coordinates: impl Coordinates,
    ) {
        let border = sampling.border;
        match sampling.interpolation {
            Interpolation::Nearest => {
                fill_with(
                    level,
                    dst,
                    coordinates,
                    Nearest(Source::<1, C>::new(src, border)),
                );
            }
            // Area averaging is a resize of a rectangle, not a sample at one
            // coordinate. A warp asks for a point, so this is bilinear.
            Interpolation::Linear | Interpolation::Area => {
                fill_with(
                    level,
                    dst,
                    coordinates,
                    Interpolated(Source::<2, C>::new(src, border), Linear),
                );
            }
            Interpolation::Cubic => {
                fill_with(
                    level,
                    dst,
                    coordinates,
                    Interpolated(Source::<4, C>::new(src, border), Cubic),
                );
            }
            Interpolation::Lanczos => {
                fill_with(
                    level,
                    dst,
                    coordinates,
                    Interpolated(Source::<8, C>::new(src, border), Lanczos),
                );
            }
        }
    }

    fn fill_with<const C: usize, P: Pixel<Subpixel = u8>>(
        level: Level,
        dst: &mut Image8<P>,
        coordinates: impl Coordinates,
        sampler: impl Sampler<C>,
    ) {
        let row_len = dst.width() as usize * C;
        dst.as_mut()
            .par_chunks_mut(row_len)
            .enumerate()
            .for_each(|(y, row)| {
                let row = row.as_chunks_mut().0;
                dispatch!(level, simd => fill_row(simd, row, y, coordinates, sampler));
            });
    }

    let mut dst = Image8::new(width, height);
    match P::CHANNEL_COUNT {
        1 => fill::<1, P>(level, src, &mut dst, sampling, coordinates),
        2 => fill::<2, P>(level, src, &mut dst, sampling, coordinates),
        3 => fill::<3, P>(level, src, &mut dst, sampling, coordinates),
        4 => fill::<4, P>(level, src, &mut dst, sampling, coordinates),
        // No type of the `image` crate has more: such pixels are sampled one
        // channel at a time.
        n => {
            for c in 0..usize::from(n) {
                let plane = src.iter().skip(c).step_by(n.into()).copied().collect();
                let plane = Image8::<Luma<u8>>::from_raw(src.width(), src.height(), plane)
                    .expect("one byte per pixel");
                let plane = sample_image_at(level, &plane, width, height, sampling, coordinates);
                for (out, &v) in dst.iter_mut().skip(c).step_by(n.into()).zip(plane.iter()) {
                    *out = v;
                }
            }
        }
    }
    dst
}

#[inline(always)]
fn fill_row<S: Simd, const C: usize>(
    simd: S,
    row: &mut [[u8; C]],
    y: usize,
    coordinates: impl Coordinates,
    sampler: impl Sampler<C>,
) {
    let mut windows = Windows([[[0; LANES]; ROWS]; ROWS]);
    for (i, out) in row.chunks_mut(LANES).enumerate() {
        let [x, y] = coordinates.lanes(simd, i * LANES, y);
        if let Some(out) = out.as_mut_array() {
            sampler.sample(simd, &mut windows, x, y, out);
        } else {
            let mut pixels = [[0; C]; LANES];
            sampler.sample(simd, &mut windows, x, y, &mut pixels);
            out.copy_from_slice(&pixels[..out.len()]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channels::round_to_u8;
    use crate::kernels::cubic_kernel;
    use image::{LumaA, Rgb, Rgba};

    /// One pixel, computed on its own.
    fn reference<const C: usize>(
        source: &Source<1, C>,
        sampling: Sampling,
        x: f32,
        y: f32,
    ) -> [u8; C] {
        let limit = |v: f32| if v.is_nan() { -FAR } else { v.clamp(-FAR, FAR) };
        let (x, y) = (limit(x), limit(y));
        let (left, top) = (x.floor(), y.floor());
        let (fx, fy) = (x - left, y - top);
        let pixel = |i: isize, j: isize| {
            source
                .pixel(left as isize + i, top as isize + j)
                .map(f32::from)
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
        value.map(round_to_u8)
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

    fn check<P: Pixel<Subpixel = u8>, const C: usize>(width: u32, height: u32) {
        let bytes = noise().take((width * height) as usize * C);
        let src = Image8::<P>::from_raw(width, height, bytes.map(|v| v as u8).collect()).unwrap();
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
            BorderMode::Constant(0),
            BorderMode::Constant(77),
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
                let source = Source::<1, C>::new(&src, border);
                let want = points.0.iter();
                let want = want.map(|&[x, y]| reference(&source, sampling, x, y));
                let want: Vec<[u8; C]> = want.collect();
                for level in [Level::new(), Level::baseline()] {
                    let size = (columns as u32, rows as u32);
                    let got = sample_image_at(level, &src, size.0, size.1, sampling, points);
                    let got = got.as_raw().as_chunks::<C>().0;
                    let bad = (0..want.len()).find(|&i| got[i] != want[i]);
                    let bad = bad.map(|i| (points.0[i], got[i], want[i]));
                    assert_eq!(bad, None, "{width}x{height} {sampling:?} {level:?}");
                }
            }
        }
    }

    #[test]
    fn rows_equal_single_pixels() {
        for (width, height) in [(37, 29), (1, 1), (3, 5), (64, 2)] {
            check::<Luma<u8>, 1>(width, height);
            check::<LumaA<u8>, 2>(width, height);
            check::<Rgb<u8>, 3>(width, height);
            check::<Rgba<u8>, 4>(width, height);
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
        check::<Five, 5>(37, 29);
    }
}
