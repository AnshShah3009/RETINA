//! Gaussian pyramids: `[1 4 6 4 1] / 16` per axis, in exact sums of integers.

use crate::channels::{Image, map_coord};
use crate::sample::{Rows, Weighted};
use crate::{BorderMode, Sample};
use fearless_simd::{Level, dispatch};
use image::Pixel;
use rayon::prelude::*;

type Sum<S> = <S as Rows>::Weighted;

/// Gaussian pyramid down-step, `cv2.pyrDown(src)`.
///
/// Output is `((w + 1) / 2, (h + 1) / 2)`. Each output pixel `(x, y)` is the
/// 5x5 `[1 4 6 4 1]^T [1 4 6 4 1] / 256` filter at source `(2x, 2y)`,
/// BORDER_REFLECT_101, exact and rounded half up for integers as in OpenCV.
/// Any pixel type of a [`Sample`] works.
pub fn pyr_down<P: Pixel<Subpixel: Sample>>(src: &Image<P>) -> Image<P> {
    let mut dst = Image::<P>::new(src.width().div_ceil(2), src.height().div_ceil(2));
    step::<P, Down>(src, &mut dst);
    dst
}

/// Gaussian pyramid up-step, `cv2.pyrUp(src)`.
///
/// Output is `(2w, 2h)`: zero-insertion upsampling filtered with
/// `[1 4 6 4 1] / 16` per axis (scaled by 4), i.e. even outputs
/// `(s[i-1] + 6 s[i] + s[i+1]) / 8` and odd outputs `(s[i] + s[i+1]) / 2`
/// per axis, rounded half up for integers. As in OpenCV, the missing neighbour
/// is reflected at the start (`s[-1] = s[1]`) and repeated at the end
/// (`s[n] = s[n-1]`). Any pixel type of a [`Sample`] works.
pub fn pyr_up<P: Pixel<Subpixel: Sample>>(src: &Image<P>) -> Image<P> {
    let mut dst = Image::<P>::new(src.width() * 2, src.height() * 2);
    step::<P, Up>(src, &mut dst);
    dst
}

/// Gaussian pyramid: `levels` images, each `pyr_down` of the previous,
/// stopping early once a level is 1 pixel wide or tall.
pub fn build_pyramid<P: Pixel<Subpixel: Sample>>(src: &Image<P>, levels: u32) -> Vec<Image<P>> {
    let mut pyramid = vec![src.clone()];

    for _ in 1..levels {
        let prev = pyramid.last().unwrap();
        if prev.width() < 2 || prev.height() < 2 {
            break;
        }
        pyramid.push(pyr_down(prev));
    }

    pyramid
}

/// One direction: both axes use the same taps.
trait Step {
    /// Source pixels a row needs before its first and after its last one.
    const PADDING: [usize; 2];

    /// The index for `i`, which lies up to [`Self::PADDING`] outside `0..n`.
    fn index(i: isize, n: usize) -> usize;

    /// Output row `y` of sources with `height` rows of samples: weighted sums.
    fn columns<S: Sample>(src: &[S], height: usize, y: usize, sums: &mut [Sum<S>]);

    /// An output row, given a padded row of sums with `C` channels.
    fn row<S: Sample, const C: usize>(sums: &[Sum<S>], out: &mut [S]);
}

struct Down;

impl Step for Down {
    // The filter reads 2 pixels after the row; `row` takes them in pairs.
    const PADDING: [usize; 2] = [2, 3];

    fn index(i: isize, n: usize) -> usize {
        map_coord(i, n, BorderMode::<u8>::Reflect101).unwrap_or(0)
    }

    fn columns<S: Sample>(src: &[S], height: usize, y: usize, sums: &mut [Sum<S>]) {
        let rows = [-2, -1, 0, 1, 2].map(|k| Self::index(2 * y as isize + k, height));
        let n = sums.len();
        let [a, b, m, d, e] = rows.map(|y| &src[y * n..][..n]);
        let [four, six] = [4, 6].map(Sum::<S>::from_weight);
        dispatch!(Level::new(), _simd => {
            for i in 0..n {
                let ends = a[i].weighted() + e[i].weighted();
                let next = b[i].weighted() + d[i].weighted();
                sums[i] = ends + next * four + m[i].weighted() * six;
            }
        });
    }

    fn row<S: Sample, const C: usize>(sums: &[Sum<S>], out: &mut [S]) {
        let [four, six] = [4, 6].map(Sum::<S>::from_weight);
        let out = out.as_chunks_mut::<C>().0;
        let sums = sums.as_chunks::<C>().0;
        let n = out.len();
        // Even and odd pixels in pairs: 2 before, the middle, 2 after.
        let [before, middle, after] = [0, 2, 4].map(|at| &sums[at..].as_chunks::<2>().0[..n]);
        dispatch!(Level::new(), _simd => {
            for i in 0..n {
                let (before, middle, after) = (&before[i], &middle[i], &after[i]);
                for c in 0..C {
                    let ends = before[0][c] + after[0][c];
                    let next = before[1][c] + middle[1][c];
                    out[i][c] = S::from_weighted::<8>(ends + next * four + middle[0][c] * six);
                }
            }
        });
    }
}

struct Up;

impl Step for Up {
    const PADDING: [usize; 2] = [1, 1];

    /// `borderInterpolate(2 i, 2 n, REFLECT_101) / 2`.
    fn index(i: isize, n: usize) -> usize {
        i.unsigned_abs().min(n - 1)
    }

    fn columns<S: Sample>(src: &[S], height: usize, y: usize, sums: &mut [Sum<S>]) {
        let rows = [-1, 0, 1].map(|k| Self::index((y / 2) as isize + k, height));
        let [a, m, b] = rows.map(|y| &src[y * sums.len()..][..sums.len()]);
        let [four, six] = [4, 6].map(Sum::<S>::from_weight);
        dispatch!(Level::new(), _simd => {
            if y % 2 == 0 {
                for (i, sum) in sums.iter_mut().enumerate() {
                    *sum = a[i].weighted() + b[i].weighted() + m[i].weighted() * six;
                }
            } else {
                for (i, sum) in sums.iter_mut().enumerate() {
                    *sum = (m[i].weighted() + b[i].weighted()) * four;
                }
            }
        });
    }

    fn row<S: Sample, const C: usize>(sums: &[Sum<S>], out: &mut [S]) {
        let [four, six] = [4, 6].map(Sum::<S>::from_weight);
        let out = out.as_chunks_mut::<C>().0.as_chunks_mut::<2>().0;
        let sums = sums.as_chunks::<C>().0;
        let n = out.len();
        let (a, m, b) = (&sums[..n], &sums[1..][..n], &sums[2..][..n]);
        dispatch!(Level::new(), _simd => {
            for i in 0..n {
                for c in 0..C {
                    let [a, m, b] = [a[i][c], m[i][c], b[i][c]];
                    out[i][0][c] = S::from_weighted::<6>(a + b + m * six);
                    out[i][1][c] = S::from_weighted::<6>((m + b) * four);
                }
            }
        });
    }
}

fn step<P: Pixel<Subpixel: Sample>, D: Step>(src: &Image<P>, dst: &mut Image<P>) {
    let [from, to] = [&*src, &*dst].map(|image| (image.width() as usize, image.height() as usize));
    if from.0 == 0 || from.1 == 0 {
        return;
    }
    let (samples, out) = (src.as_raw(), &mut **dst);
    match P::CHANNEL_COUNT {
        1 => filter::<_, D, 1>(samples, from, out, to.0),
        2 => filter::<_, D, 2>(samples, from, out, to.0),
        3 => filter::<_, D, 3>(samples, from, out, to.0),
        4 => filter::<_, D, 4>(samples, from, out, to.0),
        // No type of the `image` crate has more: one channel at a time.
        n => {
            let n = usize::from(n);
            for c in 0..n {
                let plane: Vec<_> = samples.iter().skip(c).step_by(n).copied().collect();
                let mut filtered = vec![P::Subpixel::default(); to.0 * to.1];
                filter::<_, D, 1>(&plane, from, &mut filtered, to.0);
                for (out, v) in out.iter_mut().skip(c).step_by(n).zip(filtered) {
                    *out = v;
                }
            }
        }
    }
}

fn filter<S: Sample, D: Step, const C: usize>(
    src: &[S],
    (width, height): (usize, usize),
    out: &mut [S],
    out_width: usize,
) {
    let [before, after] = D::PADDING;
    let inside = before * C..(before + width) * C;
    // Each pixel of the padding, and the pixel it repeats.
    let padding: Vec<[usize; 2]> = (0..before)
        .chain(before + width..before + width + after)
        .map(|x| {
            let from = D::index(x as isize - before as isize, width);
            [x * C, (before + from) * C]
        })
        .collect();
    out.par_chunks_mut(out_width * C)
        .enumerate()
        // Threads cost more than so few rows of a small image.
        .with_min_len(8)
        .for_each_init(
            || vec![Sum::<S>::default(); (before + width + after) * C],
            |sums, (y, out)| {
                D::columns(src, height, y, &mut sums[inside.clone()]);
                for &[x, from] in &padding {
                    sums.copy_within(from..from + C, x);
                }
                D::row::<S, C>(sums, out);
            },
        );
}
