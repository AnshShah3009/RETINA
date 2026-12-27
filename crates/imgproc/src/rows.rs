//! Loops over whole rows, compiled for the instruction set of the machine:
//! what the filters and morphology spend their time in.
//!
//! Vectors must be inlined into `dispatch!`; see `sampling.rs`.

use crate::sample::Rows;
use fearless_simd::{Level, dispatch, f32x8, prelude::*, u8x32, u16x16, u32x8};
use std::ops::{AddAssign, Mul, SubAssign};

/// `out[i] = row[i]`.
pub(crate) fn to_f32(row: &[u8], out: &mut [f32]) {
    dispatch!(Level::new(), simd => {
        let (rows, row_tail) = row.as_chunks::<32>();
        let (outs, out_tail) = out.as_chunks_mut::<32>();
        for (out, row) in outs.iter_mut().zip(rows) {
            let (low, high) = u8x32::load_array_ref(simd, row).widen();
            let ((a, b), (c, d)) = (low.widen(), high.widen());
            for (out, v) in out.as_chunks_mut::<8>().0.iter_mut().zip([a, b, c, d]) {
                v.to_float::<f32x8<_>>().store_array(out);
            }
        }
        for (out, &v) in out_tail.iter_mut().zip(row_tail) {
            *out = f32::from(v);
        }
    });
}

/// `out[i] = rows[0][i] * weights[0] + rows[1][i] * weights[1] + ...`, added
/// in that order.
pub(crate) fn weighted_sum(out: &mut [f32], rows: &[&[f32]], weights: &[f32]) {
    // A block stays in the first-level cache while the rows are added to it.
    const BLOCK: usize = 2048;
    for (i, out) in out.chunks_mut(BLOCK).enumerate() {
        out.fill(0.0);
        for (row, &w) in rows.iter().zip(weights) {
            let row = &row[i * BLOCK..][..out.len()];
            dispatch!(Level::new(), _simd => {
                for (out, &v) in out.iter_mut().zip(row) {
                    *out += v * w;
                }
            });
        }
    }
}

/// `out[i] = row[i] * scale + delta`, halves to even and saturated, as OpenCV
/// stores a float in a byte. NaN gives 0.
pub(crate) fn round_to_bytes(row: &[f32], scale: f32, delta: f32, out: &mut [u8]) {
    dispatch!(Level::new(), simd => {
        let (rows, row_tail) = row.as_chunks::<32>();
        let (outs, out_tail) = out.as_chunks_mut::<32>();
        for (out, row) in outs.iter_mut().zip(rows) {
            let mut words = [u32x8::splat(simd, 0); 4];
            for (word, row) in words.iter_mut().zip(row.as_chunks::<8>().0) {
                let v = f32x8::load_array_ref(simd, row) * scale + delta;
                *word = v.max_precise(0.0).min(255.0).round_ties_even().to_int();
            }
            let [a, b, c, d] = words;
            a.narrow(b).narrow(c.narrow(d)).store_array(out);
        }
        for (out, &v) in out_tail.iter_mut().zip(row_tail) {
            *out = crate::channels::round_to_u8(v * scale + delta);
        }
    });
}

/// `out[i]` is the largest of `rows[..][i]`, or the smallest; without rows, 0
/// or 255.
pub(crate) fn extremum(out: &mut [u8], rows: &[&[u8]], is_max: bool) {
    let len = out.len();
    let start = if is_max { 0 } else { 255 };
    dispatch!(Level::new(), simd => {
        let (chunks, tail) = out.as_chunks_mut::<32>();
        for (i, out) in chunks.iter_mut().enumerate() {
            let mut best = u8x32::splat(simd, start);
            for row in rows {
                let v = u8x32::from_slice(simd, &row[i * 32..][..32]);
                best = if is_max { best.max(v) } else { best.min(v) };
            }
            best.store_array(out);
        }
        for (i, out) in (len - tail.len()..len).zip(tail) {
            let values = rows.iter().map(|row| row[i]);
            *out = if is_max { values.max() } else { values.min() }.unwrap_or(start);
        }
    });
}

/// `out[i]` is the largest of `rows[..][i]`, or the smallest, for any type.
pub(crate) fn extremum_of<T: Rows>(out: &mut [T], rows: &[&[T]], is_max: bool) {
    let Some((first, rows)) = rows.split_first() else {
        return out.fill(if is_max { T::LEAST } else { T::GREATEST });
    };
    // A block stays in the first-level cache while the rows are combined.
    const BLOCK: usize = 2048;
    for (i, out) in out.chunks_mut(BLOCK).enumerate() {
        out.copy_from_slice(&first[i * BLOCK..][..out.len()]);
        for row in rows {
            let row = &row[i * BLOCK..][..out.len()];
            dispatch!(Level::new(), _simd => {
                if is_max {
                    for (out, &v) in out.iter_mut().zip(row) {
                        *out = out.larger(v);
                    }
                } else {
                    for (out, &v) in out.iter_mut().zip(row) {
                        *out = out.smaller(v);
                    }
                }
            });
        }
    }
}

/// Samples the box filter computes together: the lengths of its rows are
/// multiples of it.
pub(crate) const BOX_LANES: usize = 32;

/// Move the window of a box filter down by a row. `padded` is the new row,
/// whose window of sample `i` is `padded[i]`, `padded[i + step]`..., `size` of
/// them. `last` holds the window sums of the row that leaves, then of the new
/// one; `sums` the sums of the whole windows.
pub(crate) fn slide_box(
    padded: &[u8],
    size: usize,
    step: usize,
    last: &mut [u16],
    sums: &mut [u16],
) {
    dispatch!(Level::new(), simd => {
        let last = last.as_chunks_mut::<BOX_LANES>().0;
        let sums = sums.as_chunks_mut::<BOX_LANES>().0;
        for (i, (last, sums)) in last.iter_mut().zip(sums).enumerate() {
            let mut row = [u16x16::splat(simd, 0); 2];
            for k in 0..size {
                let v = u8x32::from_slice(simd, &padded[i * BOX_LANES + k * step..][..32]);
                let (low, high) = v.widen();
                row[0] += low;
                row[1] += high;
            }
            let last = last.as_chunks_mut::<16>().0.iter_mut();
            let sums = sums.as_chunks_mut::<16>().0.iter_mut();
            for ((last, sums), row) in last.zip(sums).zip(row) {
                let leaving = u16x16::load_array_ref(simd, last);
                (u16x16::load_array_ref(simd, sums) + row - leaving).store_array(sums);
                row.store_array(last);
            }
        }
    });
}

/// Divides sums of `n` bytes by `n`, halves up, for `n` from 2 to 121.
pub(crate) struct Divisor {
    half: u16,
    factor: u16,
    shift: u32,
}

impl Divisor {
    pub(crate) fn new(n: u32) -> Self {
        // The largest factor below 2^16; the test tries every sum.
        let shift = 16 + (n - 1).ilog2();
        Divisor {
            half: (n / 2) as u16,
            factor: (1u32 << shift).div_ceil(n) as u16,
            shift,
        }
    }

    /// The lengths are multiples of [`BOX_LANES`].
    pub(crate) fn divide(&self, sums: &[u16], out: &mut [u8]) {
        dispatch!(Level::new(), simd => {
            let factor = u16x16::splat(simd, self.factor);
            let sums = sums.as_chunks::<BOX_LANES>().0;
            for (out, sums) in out.as_chunks_mut::<BOX_LANES>().0.iter_mut().zip(sums) {
                let mut quotients = [u16x16::splat(simd, 0); 2];
                for (quotient, sums) in quotients.iter_mut().zip(sums.as_chunks::<16>().0) {
                    let sums = u16x16::load_array_ref(simd, sums) + self.half;
                    let (low, high) = sums.widening_mul(factor);
                    *quotient = (low >> self.shift).narrow(high >> self.shift);
                }
                quotients[0].narrow(quotients[1]).store_array(out);
            }
        });
    }
}

/// The largest total weight of the bytes a `u32` can sum and divide as a
/// [`WindowSum`].
pub(crate) const MAX_U32_WEIGHT: u64 = 1 << 24;

/// Sums over the samples `V` that a filter or a resize averages, and their
/// division by the total weight.
pub trait WindowSum<V>:
    Copy + Default + Send + Sync + From<u32> + From<V> + AddAssign + SubAssign + Mul<Output = Self>
{
    /// `out[i] = sums[i] / weight`, rounded to the nearest; ties go up, or to
    /// even. The sums are at most `weight` times the largest sample. Floats are
    /// not rounded.
    fn divide(sums: &[Self], weight: u64, ties_even: bool, out: &mut [V]);

    /// `sums[i] += row[i] * weight`.
    fn accumulate(sums: &mut [Self], row: &[V], weight: u32)
    where
        V: Copy,
    {
        let weight = <Self as From<u32>>::from(weight);
        dispatch!(Level::new(), _simd => {
            for (sum, &v) in sums.iter_mut().zip(row) {
                *sum += <Self as From<V>>::from(v) * weight;
            }
        });
    }
}

impl WindowSum<u8> for u64 {
    fn divide(sums: &[u64], weight: u64, ties_even: bool, out: &mut [u8]) {
        for (out, &sum) in out.iter_mut().zip(sums) {
            *out = divide_one(sum, weight, ties_even);
        }
    }
}

impl WindowSum<u16> for f64 {
    /// The sums are integers below 2^52. A quotient of such numbers that is not
    /// an integer is not rounded to one.
    fn divide(sums: &[f64], weight: u64, ties_even: bool, out: &mut [u16]) {
        let (n, half) = (weight as f64, (weight / 2) as f64);
        let ties_even = ties_even && weight.is_multiple_of(2);
        dispatch!(Level::new(), _simd => {
            for (out, &sum) in out.iter_mut().zip(sums) {
                let quotient = ((sum + half) / n).floor();
                let tie = ties_even & (quotient * n == sum + half);
                let quotient = quotient as i32;
                *out = (quotient - (i32::from(tie) & quotient & 1)) as u16;
            }
        });
    }
}

impl WindowSum<f32> for f64 {
    fn divide(sums: &[f64], weight: u64, _: bool, out: &mut [f32]) {
        let n = weight as f64;
        dispatch!(Level::new(), _simd => {
            for (out, &sum) in out.iter_mut().zip(sums) {
                *out = (sum / n) as f32;
            }
        });
    }
}

impl WindowSum<u8> for u32 {
    fn divide(sums: &[u32], weight: u64, ties_even: bool, out: &mut [u8]) {
        debug_assert!(weight <= MAX_U32_WEIGHT);
        let n = weight as u32;
        let ties_even = ties_even && n.is_multiple_of(2);
        dispatch!(Level::new(), simd => {
            let (chunks, tail) = sums.as_chunks::<32>();
            let (outs, out_tail) = out.as_chunks_mut::<32>();
            for (out, sums) in outs.iter_mut().zip(chunks) {
                let mut words = [u32x8::splat(simd, 0); 4];
                for (word, sums) in words.iter_mut().zip(sums.as_chunks::<8>().0) {
                    let sums = u32x8::load_array_ref(simd, sums) + n / 2;
                    // The estimate is off by less than 6e-5, so it gives the
                    // quotient or one less.
                    let estimate = sums.to_float::<f32x8<_>>() * (1.0 / n as f32) - 1e-4;
                    let mut quotient: u32x8<_> = estimate.max(0.0).to_int();
                    let mut rest = sums - quotient * n;
                    let one = u32x8::splat(simd, 1);
                    let zero = u32x8::splat(simd, 0);
                    let more = rest.simd_ge(n);
                    quotient += more.select(one, zero);
                    if ties_even {
                        rest -= more.select(u32x8::splat(simd, n), zero);
                        quotient -= rest.simd_eq(0).select(quotient & 1, zero);
                    }
                    *word = quotient;
                }
                let [a, b, c, d] = words;
                a.narrow(b).narrow(c.narrow(d)).store_array(out);
            }
            for (out, &sum) in out_tail.iter_mut().zip(tail) {
                *out = divide_one(u64::from(sum), weight, ties_even);
            }
        });
    }
}

fn divide_one(sum: u64, weight: u64, ties_even: bool) -> u8 {
    let sum = sum + weight / 2;
    let quotient = sum / weight;
    let tie = weight.is_multiple_of(2) && sum.is_multiple_of(weight);
    (quotient - u64::from(ties_even && tie && quotient % 2 == 1)) as u8
}

/// `out[i] = row[i]`, halves up and saturated.
pub(crate) fn round_half_up_to_bytes(row: &[f32], out: &mut [u8]) {
    dispatch!(Level::new(), simd => {
        let (rows, row_tail) = row.as_chunks::<32>();
        let (outs, out_tail) = out.as_chunks_mut::<32>();
        for (out, row) in outs.iter_mut().zip(rows) {
            let mut words = [u32x8::splat(simd, 0); 4];
            for (word, row) in words.iter_mut().zip(row.as_chunks::<8>().0) {
                let v = f32x8::load_array_ref(simd, row) + 0.5;
                *word = v.max(0.0).min(255.0).to_int();
            }
            let [a, b, c, d] = words;
            a.narrow(b).narrow(c.narrow(d)).store_array(out);
        }
        for (out, &v) in out_tail.iter_mut().zip(row_tail) {
            *out = (v + 0.5) as u8;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sums next to every multiple and every tie, against integer division.
    #[test]
    fn window_sums_are_divided_exactly() {
        for n in [
            1, 2, 3, 4, 6, 9, 36, 256, 257, 324, 961, 65025, 65536, 160_801, 2_073_600, 16_777_213,
            16_777_215, 16_777_216,
        ] {
            let near = |v: u64| [v.saturating_sub(1), v, v + 1];
            let mut sums: Vec<u64> = (0..=255)
                .flat_map(|q| [near(q * n), near(q * n + n / 2)])
                .flatten()
                .filter(|&s| s <= 255 * n)
                .collect();
            sums.extend([0; 5]);
            let narrow: Vec<u32> = sums.iter().map(|&s| s as u32).collect();
            for ties_even in [false, true] {
                let want: Vec<u8> = sums
                    .iter()
                    .map(|&s| match (s / n, (2 * (s % n)).cmp(&n)) {
                        (q, std::cmp::Ordering::Less) => q as u8,
                        (q, std::cmp::Ordering::Equal) if ties_even => (q + q % 2) as u8,
                        (q, _) => (q + 1) as u8,
                    })
                    .collect();
                let mut out = vec![0; sums.len()];
                u32::divide(&narrow, n, ties_even, &mut out);
                assert_eq!(out, want, "u32 / {n}, to even: {ties_even}");
                out.fill(0);
                u64::divide(&sums, n, ties_even, &mut out);
                assert_eq!(out, want, "u64 / {n}, to even: {ties_even}");
            }
        }
    }

    #[test]
    fn halves_are_rounded_up() {
        let values = [-1.0, -0.4, 0.49, 0.5, 1.5, 2.5, 254.4, 254.5, 255.9, 1e9];
        let want = [0, 0, 0, 1, 2, 3, 254, 255, 255, 255];
        let row: Vec<f32> = values.into_iter().cycle().take(47).collect();
        let mut out = [9; 47];
        round_half_up_to_bytes(&row, &mut out);
        assert!((0..47).all(|i| out[i] == want[i % 10]), "{out:?}");
    }

    #[test]
    fn division_is_exact() {
        for n in (2..=11).map(|size| size * size) {
            let mut sums: Vec<u16> = (0..=255 * n).map(|s| s as u16).collect();
            sums.resize(sums.len().next_multiple_of(BOX_LANES), 0);
            let mut out = vec![0; sums.len()];
            Divisor::new(n).divide(&sums, &mut out);
            for (&sum, &out) in sums.iter().zip(&out) {
                assert_eq!(u32::from(out), (u32::from(sum) + n / 2) / n, "{sum} / {n}");
            }
        }
    }

    /// Rows of every length below 100 against the plain loops.
    #[test]
    fn rows_of_any_length() {
        let byte = |i: usize| (i * 151 + i / 7 * 40) as u8;
        for len in 0..100 {
            let bytes: Vec<u8> = (0..len + 40).map(byte).collect();
            let mut floats = vec![-1.0; len];
            to_f32(&bytes[..len], &mut floats);
            assert!(floats.iter().zip(&bytes).all(|(&f, &b)| f == f32::from(b)));

            let floats: Vec<f32> = bytes.iter().map(|&b| f32::from(b) * 1.37 - 40.0).collect();
            let weights = [0.31, -0.2, 0.77];
            let taps = [&floats[..len], &floats[11..][..len], &floats[40..][..len]];
            let mut sums = vec![0.0; len];
            weighted_sum(&mut sums, &taps, &weights);
            let want = |i: usize| (0..3).fold(0.0, |sum, k| sum + taps[k][i] * weights[k]);
            assert!((0..len).all(|i| sums[i] == want(i)));

            if len > 40 {
                sums[3] = f32::NAN;
                sums[len - 1] = f32::NAN;
                (sums[4], sums[5]) = (f32::INFINITY, f32::NEG_INFINITY);
                (sums[6], sums[7]) = (1.0, 5.0); // 2.5 and 6.5: to even
            }
            let mut out = vec![9; len];
            round_to_bytes(&sums, 1.0, 1.5, &mut out);
            let want = |v: &f32| (v + 1.5).round_ties_even().clamp(0.0, 255.0) as u8;
            assert_eq!(out, sums.iter().map(want).collect::<Vec<_>>());

            let taps = [&bytes[..len], &bytes[11..][..len], &bytes[40..][..len]];
            for is_max in [true, false] {
                extremum(&mut out, &taps, is_max);
                let want = |i: usize| {
                    let v = taps.map(|tap| tap[i]);
                    if is_max {
                        v.into_iter().max()
                    } else {
                        v.into_iter().min()
                    }
                };
                assert!((0..len).all(|i| Some(out[i]) == want(i)));
            }
        }
    }
}
