//! Sums of products of a template with every window of a byte image.
//!
//! The sums are whole numbers and come out exact, both from the direct loop
//! and from Fourier transforms: with 64-bit floats, their rounding stays far
//! below one half, even for images of a hundred megapixels.

use crate::phase_correlation::optimal_size;
use fearless_simd::{Level, dispatch, i16x16, i32x8, prelude::*};
use rayon::prelude::*;
use rustfft::num_complex::Complex64;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

/// A row-major image of bytes.
#[derive(Clone, Copy)]
pub(crate) struct GrayView<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
}

/// `sum over (i, j) of image(x + i, y + j) * template(i, j)` for every position
/// at which the template lies inside the image, row-major. The template must
/// not be empty, nor larger than the image.
pub(crate) fn cross_correlation(image: GrayView, template: GrayView) -> Vec<u64> {
    let tiling = Tiling::new(image, template);
    if tiling.cost() < direct_cost(image, template) {
        by_fourier(image, template, tiling)
    } else {
        directly(image, template)
    }
}

// ---- directly ---------------------------------------------------------------

/// Positions computed at a time.
const LANES: usize = 16;
/// Pairs of products that 32 bits can add up: each is at most `2 * 255^2`.
const MOST_PAIRS: usize = 1 << 14;

fn directly(image: GrayView, template: GrayView) -> Vec<u64> {
    let columns = image.width - template.width + 1;
    let rows = image.height - template.height + 1;
    // 16-bit rows, with room to load a vector past the end.
    let stride = image.width + LANES + 1;
    let mut wide = vec![0i16; stride * image.height];
    let lines = wide.chunks_mut(stride).zip(image.data.chunks(image.width));
    for (wide, line) in lines {
        for (wide, &v) in wide.iter_mut().zip(line) {
            *wide = i16::from(v);
        }
    }
    // Neighbours in a row of the template, as the halves of one number.
    let pairs: Vec<i32> = template
        .data
        .chunks(template.width)
        .flat_map(|row| row.chunks(2))
        .map(|pair| i32::from(pair[0]) | (i32::from(*pair.get(1).unwrap_or(&0)) << 16))
        .collect();
    let mut out = vec![0; columns * rows];
    out.par_chunks_mut(columns)
        .enumerate()
        .for_each(|(y, out)| {
            let pairs_across = template.width.div_ceil(2);
            correlate_row(&wide[y * stride..], stride, &pairs, pairs_across, out);
        });
    out
}

/// Add the sums for the windows whose top row is the first of `image` to `out`.
fn correlate_row(image: &[i16], stride: usize, pairs: &[i32], across: usize, out: &mut [u64]) {
    // Pieces of the template that 32 bits can sum up.
    let width = across.min(MOST_PAIRS);
    let height = (MOST_PAIRS / width).max(1);
    for (k, rows) in pairs.chunks(height * across).enumerate() {
        let image = &image[k * height * stride..];
        for left in (0..across).step_by(width) {
            let width = width.min(across - left);
            dispatch!(Level::new(), simd => {
                for (x, out) in out.chunks_mut(LANES).enumerate() {
                    let window = &image[2 * left + LANES * x..];
                    let mut low = i32x8::splat(simd, 0);
                    let mut high = low;
                    for (j, row) in rows.chunks_exact(across).enumerate() {
                        let line = &window[j * stride..][..2 * width + LANES - 1];
                        let both = line.windows(LANES + 1).step_by(2);
                        for (&pair, both) in row[left..][..width].iter().zip(both) {
                            let pair = i32x8::splat(simd, pair).bitcast::<i16x16<_>>();
                            let first = i16x16::from_slice(simd, &both[..LANES]);
                            let second = i16x16::from_slice(simd, &both[1..]);
                            let (a, b) = first.interleave(second);
                            low += a.pairwise_dot_product(pair);
                            high += b.pairwise_dot_product(pair);
                        }
                    }
                    let sums = [<[i32; 8]>::from(low), <[i32; 8]>::from(high)];
                    for (out, sum) in out.iter_mut().zip(sums.as_flattened()) {
                        *out += u64::from(*sum as u32);
                    }
                }
            });
        }
    }
}

// ---- by Fourier transforms --------------------------------------------------

/// Time of one point of a transform, per bit of the size, relative to one pair
/// of template pixels at [`LANES`] positions in the direct loop. Measured.
const FOURIER_COST: f64 = 0.45;

/// Time of the direct loop, in pairs of template pixels at [`LANES`] positions
/// on one thread.
fn direct_cost(image: GrayView, template: GrayView) -> f64 {
    let columns = image.width - template.width + 1;
    let rows = image.height - template.height + 1;
    let pairs = template.width.div_ceil(2) * template.height;
    let rows_per_thread = rows.div_ceil(rayon::current_num_threads());
    rows_per_thread as f64 * columns.div_ceil(LANES) as f64 * pairs as f64
}

/// How the positions are split into tiles, each with a transform of its own.
#[derive(Clone, Copy, Debug)]
struct Tiling {
    /// Size of the transforms.
    width: usize,
    height: usize,
    /// Positions a tile covers; those after them wrap around.
    columns: usize,
    rows: usize,
    /// Tiles side by side, and one below the other.
    across: usize,
    down: usize,
}

impl Tiling {
    /// The cheapest one.
    fn new(image: GrayView, template: GrayView) -> Self {
        let mut best: Option<(f64, Tiling)> = None;
        for height in transform_sizes(image.height, template.height) {
            for width in transform_sizes(image.width, template.width) {
                let (columns, rows) = (width - template.width + 1, height - template.height + 1);
                let tiling = Tiling {
                    width,
                    height,
                    columns,
                    rows,
                    across: (image.width - template.width + 1).div_ceil(columns),
                    down: (image.height - template.height + 1).div_ceil(rows),
                };
                let cost = tiling.cost();
                if best.is_none_or(|(least, _)| cost < least) {
                    best = Some((cost, tiling));
                }
            }
        }
        best.expect("there is always the size of the image").1
    }

    /// Two real tiles share a complex transform.
    fn pairs(&self) -> usize {
        (self.across * self.down).div_ceil(2)
    }

    /// Time in the unit of [`direct_cost`]: the template forth, every pair
    /// of tiles forth and back.
    fn cost(&self) -> f64 {
        let transforms = 1 + 2 * self.pairs().div_ceil(rayon::current_num_threads());
        let points = (self.width * self.height) as f64;
        transforms as f64 * points * points.log2() * FOURIER_COST
    }
}

/// Sizes from a little more than the template to all of the image.
fn transform_sizes(image: usize, template: usize) -> impl Iterator<Item = usize> {
    let mut span = Some((template / 4).max(16));
    std::iter::from_fn(move || {
        let size = template + span?;
        span = (size < image).then_some(span? * 5 / 4);
        Some(optimal_size(size.min(image)))
    })
}

fn by_fourier(image: GrayView, template: GrayView, tiling: Tiling) -> Vec<u64> {
    let plan = Plan::new(tiling.width, tiling.height);
    let mut buffers = plan.buffers();
    plan.load(&mut buffers.lines, template, (0, 0), |z, v| z.re = v);
    plan.forward(&mut buffers, template.height);
    let scale = 1.0 / (tiling.width * tiling.height) as f64;
    let spectrum: Vec<Complex64> = buffers.columns.iter().map(|z| z.conj() * scale).collect();
    drop(buffers);

    // Tiles 2k and 2k + 1 are the real and the imaginary part of pair k, and
    // stay so: the template is real.
    let origin = |tile: usize| {
        let (x, y) = (tile % tiling.across, tile / tiling.across);
        (x * tiling.columns, y * tiling.rows)
    };
    let pairs: Vec<Vec<Complex64>> = (0..tiling.pairs())
        .into_par_iter()
        .map_init(
            || plan.buffers(),
            |buffers, pair| {
                buffers.lines.fill(Complex64::ZERO);
                plan.load(&mut buffers.lines, image, origin(2 * pair), |z, v| z.re = v);
                if 2 * pair + 1 < tiling.across * tiling.down {
                    let second = origin(2 * pair + 1);
                    plan.load(&mut buffers.lines, image, second, |z, v| z.im = v);
                }
                plan.forward(buffers, tiling.height);
                for (z, factor) in buffers.columns.iter_mut().zip(&spectrum) {
                    *z *= factor;
                }
                plan.backward(buffers, tiling.rows);
                buffers.lines[..tiling.rows * tiling.width].to_vec()
            },
        )
        .collect();

    let columns = image.width - template.width + 1;
    let mut out = vec![0; columns * (image.height - template.height + 1)];
    out.par_chunks_mut(columns)
        .enumerate()
        .for_each(|(y, out)| {
            for (x, out) in out.chunks_mut(tiling.columns).enumerate() {
                let tile = y / tiling.rows * tiling.across + x;
                let line = &pairs[tile / 2][y % tiling.rows * tiling.width..];
                for (out, z) in out.iter_mut().zip(line) {
                    let v = if tile % 2 == 0 { z.re } else { z.im };
                    // Rounded, and negative rounding noise is 0.
                    *out = (v + 0.5) as u64;
                }
            }
        });
    out
}

/// Two-dimensional transforms of one size.
struct Plan {
    width: usize,
    height: usize,
    /// Along the lines and down the columns, forward and back.
    along: [Arc<dyn Fft<f64>>; 2],
    down: [Arc<dyn Fft<f64>>; 2],
}

struct Buffers {
    /// `height` lines of `width` points.
    lines: Vec<Complex64>,
    /// The same, column after column.
    columns: Vec<Complex64>,
    scratch: Vec<Complex64>,
}

impl Plan {
    fn new(width: usize, height: usize) -> Self {
        let mut planner = FftPlanner::new();
        let mut both = |n| [planner.plan_fft_forward(n), planner.plan_fft_inverse(n)];
        Plan {
            width,
            height,
            along: both(width),
            down: both(height),
        }
    }

    fn buffers(&self) -> Buffers {
        let scratch = self.along.iter().chain(&self.down);
        let scratch = scratch.map(|fft| fft.get_inplace_scratch_len()).max();
        Buffers {
            lines: vec![Complex64::ZERO; self.width * self.height],
            columns: vec![Complex64::ZERO; self.width * self.height],
            scratch: vec![Complex64::ZERO; scratch.unwrap_or(0)],
        }
    }

    /// Put the part of an image that starts at `(x, y)` into the lines.
    fn load(
        &self,
        lines: &mut [Complex64],
        image: GrayView,
        (x, y): (usize, usize),
        set: impl Fn(&mut Complex64, f64),
    ) {
        let rows = image.data.chunks(image.width).skip(y);
        for (line, row) in lines.chunks_mut(self.width).zip(rows) {
            for (z, &v) in line.iter_mut().zip(&row[x..]) {
                set(z, f64::from(v));
            }
        }
    }

    /// Lines to columns, where only the first `filled` lines are not zero.
    fn forward(&self, buffers: &mut Buffers, filled: usize) {
        let (width, height) = (self.width, self.height);
        let lines = &mut buffers.lines[..filled * width];
        self.along[0].process_with_scratch(lines, &mut buffers.scratch);
        buffers.columns.fill(Complex64::ZERO);
        transpose(lines, width, &mut buffers.columns, height, filled, width);
        self.down[0].process_with_scratch(&mut buffers.columns, &mut buffers.scratch);
    }

    /// Columns to lines, of which only the first `wanted` are computed.
    fn backward(&self, buffers: &mut Buffers, wanted: usize) {
        let (width, height) = (self.width, self.height);
        self.down[1].process_with_scratch(&mut buffers.columns, &mut buffers.scratch);
        let lines = &mut buffers.lines[..wanted * width];
        transpose(&buffers.columns, height, lines, width, width, wanted);
        self.along[1].process_with_scratch(lines, &mut buffers.scratch);
    }
}

/// Lines moved at a time, so that they stay in the cache.
const BLOCK: usize = 16;

/// `to(y, x) = from(x, y)` for the first `rows` rows and `columns` columns of
/// `from`. The strides are the lengths of whole rows.
fn transpose(
    from: &[Complex64],
    from_stride: usize,
    to: &mut [Complex64],
    to_stride: usize,
    rows: usize,
    columns: usize,
) {
    for first in (0..rows).step_by(BLOCK) {
        for x in 0..columns {
            for y in first..(first + BLOCK).min(rows) {
                to[x * to_stride + y] = from[y * from_stride + x];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(count: usize, seed: u32) -> Vec<u8> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as u8
            })
            .collect()
    }

    fn by_definition(image: GrayView, template: GrayView) -> Vec<u64> {
        let mut sums = Vec::new();
        for y in 0..=image.height - template.height {
            for x in 0..=image.width - template.width {
                let product = |k: usize| {
                    let (i, j) = (k % template.width, k / template.width);
                    let v = image.data[(y + j) * image.width + x + i];
                    u64::from(v) * u64::from(template.data[k])
                };
                sums.push((0..template.data.len()).map(product).sum());
            }
        }
        sums
    }

    fn check(
        size: (usize, usize),
        template: (usize, usize),
        bytes: impl Fn(usize, u32) -> Vec<u8>,
    ) {
        let (image, part) = (bytes(size.0 * size.1, 1), bytes(template.0 * template.1, 2));
        let image = GrayView {
            data: &image,
            width: size.0,
            height: size.1,
        };
        let part = GrayView {
            data: &part,
            width: template.0,
            height: template.1,
        };
        let want = by_definition(image, part);
        assert!(directly(image, part) == want, "direct {template:?}");
        assert!(cross_correlation(image, part) == want, "{template:?}");
        for height in transform_sizes(image.height, part.height) {
            for width in transform_sizes(image.width, part.width).step_by(2) {
                let (columns, rows) = (width - part.width + 1, height - part.height + 1);
                let tiling = Tiling {
                    width,
                    height,
                    columns,
                    rows,
                    across: (image.width - part.width + 1).div_ceil(columns),
                    down: (image.height - part.height + 1).div_ceil(rows),
                };
                assert!(
                    by_fourier(image, part, tiling) == want,
                    "{template:?} {tiling:?}"
                );
            }
        }
    }

    #[test]
    fn both_ways_give_the_exact_sums() {
        for template in [
            (1, 1),
            (7, 5),
            (16, 3),
            (33, 17),
            (1, 40),
            (90, 1),
            (97, 61),
        ] {
            check((97, 61), template, noise);
        }
        check((1, 1), (1, 1), noise);
        check((500, 3), (17, 2), noise);
    }

    /// The largest sums there are, in more blocks than 32 bits can count.
    #[test]
    fn white_images_do_not_overflow() {
        let white = |count, _| vec![255; count];
        check((530, 340), (529, 338), white);
        check((140_001, 2), (140_000, 2), white);
    }
}
