//! The channel types the filters, warps and resizes work on.

use crate::rows;
use crate::sampling::{FloatWindows, LANES, WordWindows};
use fearless_simd::{Level, Simd, dispatch, f32x8, prelude::*, u32x8};

/// Channel types of the images that filters, warps and resizes take: `u8`,
/// `u16` and `f32`.
///
/// Results are rounded and saturated to `u8` and `u16` as OpenCV does. `f32`
/// images are neither rounded nor limited to a range, so derivatives keep their
/// sign.
///
/// ```
/// use cv_imgproc::{BorderMode, gaussian_blur, sobel_ex};
/// use image::{ImageBuffer, Luma};
///
/// let depth = ImageBuffer::from_fn(8, 8, |x, _| Luma([1000 * x as u16]));
/// assert_eq!(gaussian_blur(&depth, 1.0).get_pixel(4, 4), &Luma([4000]));
///
/// let falling = ImageBuffer::from_fn(8, 8, |x, _| Luma([-0.5 * x as f32]));
/// let dx = sobel_ex(&falling, 1, 0, 3, 0.125, 0.0, BorderMode::Reflect101)?;
/// assert_eq!(dx.get_pixel(4, 4), &Luma([-0.5]));
/// # Ok::<(), cv_core::Error>(())
/// ```
pub trait Sample:
    image::Primitive + Default + std::fmt::Debug + Send + Sync + Into<f32> + Rows
{
}
impl Sample for u8 {}
impl Sample for u16 {}
impl Sample for f32 {}

/// What differs between the channel types. Public in name only: the module is
/// private, so nobody else can implement [`Sample`].
pub trait Rows: Copy + Sized + 'static {
    /// Sums for a total weight up to [`rows::MAX_U32_WEIGHT`].
    type NarrowSum: rows::WindowSum<Self>;
    type WideSum: rows::WindowSum<Self>;
    type Windows: crate::sampling::Windows<Self>;
    /// Sums for a total weight up to 256, exact for integers.
    type Weighted: Weighted;

    /// What every other value replaces in a dilation, and in an erosion.
    const LEAST: Self;
    const GREATEST: Self;

    /// `out[i] = row[i]`.
    fn to_f32(row: &[Self], out: &mut [f32]);
    /// `out[i] = row[i] * scale + delta` as OpenCV stores a float: halves to
    /// even and saturated, NaN as 0.
    fn from_f32(row: &[f32], scale: f32, delta: f32, out: &mut [Self]);
    /// One value of [`Self::from_f32`].
    fn round(v: f32) -> Self;
    /// Taps of a Gaussian whose size is not given: OpenCV's for 16-bit and float
    /// images, 4 sigma on each side.
    fn gaussian_size(sigma: f32) -> usize {
        (f64::from(sigma) * 8.0 + 1.0).round_ties_even() as usize | 1
    }
    fn weighted(self) -> Self::Weighted;
    /// `sum / 2^BITS`, halves up.
    fn from_weighted<const BITS: u32>(sum: Self::Weighted) -> Self;
    /// `out[i] = row[i]`, rounded as OpenCV's `resize` does.
    fn from_resized(row: &[f32], out: &mut [Self]);
    /// The larger, or the smaller. A number wins over NaN.
    fn larger(self, other: Self) -> Self;
    fn smaller(self, other: Self) -> Self;
    /// `self - other`, 0 where the type has no negative numbers.
    fn minus(self, other: Self) -> Self;
    /// `out[i]` is the largest of `rows[..][i]`, or the smallest.
    fn extremum(out: &mut [Self], rows: &[&[Self]], is_max: bool) {
        rows::extremum_of(out, rows, is_max);
    }
    /// Store interpolated channels, rounded as in [`Self::from_f32`].
    fn store<S: Simd, const C: usize>(
        simd: S,
        channels: [f32x8<S>; C],
        out: &mut [[Self; C]; LANES],
    );
    /// The samples if they are bytes, for what is faster on them.
    fn bytes(_: &[Self]) -> Option<&[u8]> {
        None
    }
    fn bytes_mut(_: &mut [Self]) -> Option<&mut [u8]> {
        None
    }
    /// Whether the sums of a running window stay right: not next to an infinity
    /// or NaN.
    fn all_finite(_: &[Self]) -> bool {
        true
    }
}

/// See [`Rows::Weighted`].
pub trait Weighted:
    Copy + Default + Send + Sync + std::ops::Add<Output = Self> + std::ops::Mul<Output = Self>
{
    fn from_weight(weight: u8) -> Self;
}

macro_rules! weighted {
    ($($sum:ty)*) => {$(
        impl Weighted for $sum {
            fn from_weight(weight: u8) -> Self {
                weight.into()
            }
        }
    )*};
}
weighted!(u16 u32 f32);

impl Rows for u8 {
    type NarrowSum = u32;
    type WideSum = u64;
    type Windows = WordWindows;
    type Weighted = u16;
    const LEAST: u8 = 0;
    const GREATEST: u8 = 255;

    fn to_f32(row: &[u8], out: &mut [f32]) {
        rows::to_f32(row, out);
    }
    fn from_f32(row: &[f32], scale: f32, delta: f32, out: &mut [u8]) {
        rows::round_to_bytes(row, scale, delta, out);
    }
    #[inline(always)]
    fn round(v: f32) -> u8 {
        crate::channels::round_to_u8(v)
    }
    fn gaussian_size(sigma: f32) -> usize {
        (sigma * 6.0).ceil() as usize | 1
    }
    #[inline(always)]
    fn weighted(self) -> u16 {
        self.into()
    }
    #[inline(always)]
    fn from_weighted<const BITS: u32>(sum: u16) -> u8 {
        ((sum + (1 << (BITS - 1))) >> BITS) as u8
    }
    fn from_resized(row: &[f32], out: &mut [u8]) {
        rows::round_half_up_to_bytes(row, out);
    }
    #[inline(always)]
    fn larger(self, other: u8) -> u8 {
        self.max(other)
    }
    #[inline(always)]
    fn smaller(self, other: u8) -> u8 {
        self.min(other)
    }
    #[inline(always)]
    fn minus(self, other: u8) -> u8 {
        self.saturating_sub(other)
    }
    fn extremum(out: &mut [u8], rows: &[&[u8]], is_max: bool) {
        rows::extremum(out, rows, is_max);
    }
    #[inline(always)]
    fn store<S: Simd, const C: usize>(
        simd: S,
        channels: [f32x8<S>; C],
        out: &mut [[u8; C]; LANES],
    ) {
        let mut words = u32x8::splat(simd, 0);
        for (c, channel) in channels.into_iter().enumerate() {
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
    fn bytes(samples: &[u8]) -> Option<&[u8]> {
        Some(samples)
    }
    fn bytes_mut(samples: &mut [u8]) -> Option<&mut [u8]> {
        Some(samples)
    }
}

impl Rows for u16 {
    // Sums of integers are exact in it, and it divides faster than `u64`.
    type NarrowSum = f64;
    type WideSum = f64;
    type Windows = WordWindows;
    type Weighted = u32;
    const LEAST: u16 = 0;
    const GREATEST: u16 = u16::MAX;

    fn to_f32(row: &[u16], out: &mut [f32]) {
        dispatch!(Level::new(), _simd => {
            for (out, &v) in out.iter_mut().zip(row) {
                *out = f32::from(v);
            }
        });
    }
    fn from_f32(row: &[f32], scale: f32, delta: f32, out: &mut [u16]) {
        dispatch!(Level::new(), _simd => {
            for (out, &v) in out.iter_mut().zip(row) {
                *out = Self::round(v * scale + delta);
            }
        });
    }
    #[inline(always)]
    fn round(v: f32) -> u16 {
        // NaN becomes 0 here, so that the conversion has no special cases.
        let v = if v > 0.0 { v } else { 0.0 };
        v.min(65535.0).round_ties_even() as i32 as u16
    }
    #[inline(always)]
    fn weighted(self) -> u32 {
        self.into()
    }
    #[inline(always)]
    fn from_weighted<const BITS: u32>(sum: u32) -> u16 {
        ((sum + (1 << (BITS - 1))) >> BITS) as u16
    }
    fn from_resized(row: &[f32], out: &mut [u16]) {
        Self::from_f32(row, 1.0, 0.0, out);
    }
    #[inline(always)]
    fn larger(self, other: u16) -> u16 {
        self.max(other)
    }
    #[inline(always)]
    fn smaller(self, other: u16) -> u16 {
        self.min(other)
    }
    #[inline(always)]
    fn minus(self, other: u16) -> u16 {
        self.saturating_sub(other)
    }
    #[inline(always)]
    fn store<S: Simd, const C: usize>(_: S, channels: [f32x8<S>; C], out: &mut [[u16; C]; LANES]) {
        for (c, channel) in channels.into_iter().enumerate() {
            let channel = channel.max(0.0).min(65535.0).round_ties_even();
            let words = channel.to_int::<u32x8<S>>().to_array();
            for (out, word) in out.iter_mut().zip(words) {
                out[c] = word as u16;
            }
        }
    }
}

impl Rows for f32 {
    type NarrowSum = f64;
    type WideSum = f64;
    type Windows = FloatWindows;
    type Weighted = f32;
    const LEAST: f32 = f32::NEG_INFINITY;
    const GREATEST: f32 = f32::INFINITY;

    fn to_f32(row: &[f32], out: &mut [f32]) {
        out.copy_from_slice(row);
    }
    fn from_f32(row: &[f32], scale: f32, delta: f32, out: &mut [f32]) {
        dispatch!(Level::new(), _simd => {
            for (out, &v) in out.iter_mut().zip(row) {
                *out = v * scale + delta;
            }
        });
    }
    #[inline(always)]
    fn round(v: f32) -> f32 {
        v
    }
    #[inline(always)]
    fn weighted(self) -> f32 {
        self
    }
    #[inline(always)]
    fn from_weighted<const BITS: u32>(sum: f32) -> f32 {
        sum / (1u32 << BITS) as f32
    }
    fn from_resized(row: &[f32], out: &mut [f32]) {
        out.copy_from_slice(row);
    }
    #[inline(always)]
    fn larger(self, other: f32) -> f32 {
        self.max(other)
    }
    #[inline(always)]
    fn smaller(self, other: f32) -> f32 {
        self.min(other)
    }
    #[inline(always)]
    fn minus(self, other: f32) -> f32 {
        self - other
    }
    #[inline(always)]
    fn store<S: Simd, const C: usize>(_: S, channels: [f32x8<S>; C], out: &mut [[f32; C]; LANES]) {
        for (c, channel) in channels.into_iter().enumerate() {
            for (out, v) in out.iter_mut().zip(channel.to_array()) {
                out[c] = v;
            }
        }
    }
    fn all_finite(samples: &[f32]) -> bool {
        samples.iter().all(|v| v.is_finite())
    }
}
