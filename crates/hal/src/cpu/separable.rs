//! Row and column passes of a separable filter with a replicate border, shared
//! by `gaussian_blur` and `convolve_separable` (Sobel).
//!
//! Output `x` is `((0 + s[0] * k[0]) + s[1] * k[1]) + ..`, with `s[i]` the
//! sample at `x + i - k.len() / 2`, clamped to the edge. Both passes evaluate
//! exactly that sum in that order and only change which outputs are in flight
//! together, so the result is bit-identical to a loop over the taps per pixel:
//!
//! * a row is done in blocks of [`LANES`] outputs, and only the few outputs
//!   whose window crosses the edge clamp their indices;
//! * a column pass adds one whole source row per tap to the output row, which
//!   reads memory in order instead of striding down a column per pixel.

use cv_core::Float;
use rayon::prelude::*;

/// Outputs computed together in the row pass.
const LANES: usize = 16;

/// `x + i - r` clamped to `0..len`, for `len >= 1`.
#[inline]
fn clamped(x: usize, i: usize, r: usize, len: usize) -> usize {
    (x + i).saturating_sub(r).min(len - 1)
}

/// One output row of the horizontal pass.
// The indexed block loop unrolls at every opt-level; the zipped one does not.
#[allow(clippy::needless_range_loop)]
fn filter_row<T: Float>(src: &[T], dst: &mut [T], k: &[T]) {
    let (w, n) = (src.len(), k.len());
    if w == 0 || n == 0 {
        dst.fill(T::ZERO);
        return;
    }
    let r = n / 2;
    // Outputs `lo..hi` have their whole window inside the row.
    let lo = r.min(w);
    let hi = (w + r + 1).saturating_sub(n).clamp(lo, w);
    for x in (0..lo).chain(hi..w) {
        let mut sum = T::ZERO;
        for (i, &tap) in k.iter().enumerate() {
            sum += src[clamped(x, i, r, w)] * tap;
        }
        dst[x] = sum;
    }

    // `lo - r` is 0 whenever `lo..hi` is not empty.
    let mut start = 0;
    let mut blocks = dst[lo..hi].chunks_exact_mut(LANES);
    for out in &mut blocks {
        let mut acc = [T::ZERO; LANES];
        for (i, &tap) in k.iter().enumerate() {
            let s = &src[start + i..][..LANES];
            for j in 0..LANES {
                acc[j] += s[j] * tap;
            }
        }
        out.copy_from_slice(&acc);
        start += LANES;
    }
    for out in blocks.into_remainder() {
        let mut sum = T::ZERO;
        for (&v, &tap) in src[start..start + n].iter().zip(k) {
            sum += v * tap;
        }
        *out = sum;
        start += 1;
    }
}

/// Horizontal pass over every row of length `w >= 1` in `src`.
pub(crate) fn filter_rows<T: Float>(src: &[T], dst: &mut [T], w: usize, k: &[T]) {
    dst.par_chunks_mut(w)
        .zip(src.par_chunks(w))
        .for_each(|(out, row)| filter_row(row, out, k));
}

/// Vertical pass over the `h x w` planes of `src`, `w, h >= 1`. The border is
/// each plane's own first and last row.
pub(crate) fn filter_columns<T: Float>(src: &[T], dst: &mut [T], w: usize, h: usize, k: &[T]) {
    let r = k.len() / 2;
    dst.par_chunks_mut(w).enumerate().for_each(|(row, out)| {
        let (plane, y) = (row / h, row % h);
        out.fill(T::ZERO);
        for (i, &tap) in k.iter().enumerate() {
            let at = (plane * h + clamped(y, i, r, h)) * w;
            for (o, &v) in out.iter_mut().zip(&src[at..at + w]) {
                *o += v * tap;
            }
        }
    });
}
