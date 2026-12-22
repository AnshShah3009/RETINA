//! RGB/BGR to and from HSV, HLS, Lab, Luv, YCrCb, YUV and XYZ, with the
//! numbers `cv2.cvtColor` produces.
//!
//! The formulas, fixed-point constants and lookup tables follow OpenCV 4.13's
//! `color_hsv.simd.hpp`, `color_lab.cpp` and `color_yuv.simd.hpp` (Apache-2.0).
//! The 8-bit conversions are checked against `cv2` on all 2^24 colours, see
//! `tests/color_space_opencv_parity.rs`.

use crate::Result;
use rayon::prelude::*;
use std::sync::LazyLock;
use wide::{f32x8, i16x8, i32x4, i32x8};

/// Order of the red and blue channels in an interleaved colour buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ChannelOrder {
    /// Red first, the order of [`image::RgbImage`].
    #[default]
    Rgb,
    /// Blue first, the order OpenCV loads images in.
    Bgr,
}

/// A three-channel colour representation that [`rgb_to_model`] and
/// [`model_to_rgb`] convert to and from.
///
/// `f32` input and output is in OpenCV's `CV_32F` ranges: RGB, S, V, L (of
/// HLS), Y, Cr, Cb, X and Z are nominally `0..=1`, hue is in degrees
/// `0..=360`, and Lab and Luv have `L` in `0..=100` with signed `a`, `b`, `u`
/// and `v`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorModel {
    /// Hue, saturation, value (`COLOR_RGB2HSV`). 8-bit hue is degrees / 2, so
    /// it stays below 180.
    Hsv,
    /// [`ColorModel::Hsv`] with 8-bit hue spread over the whole byte
    /// (`COLOR_RGB2HSV_FULL`). The same as `Hsv` for `f32`.
    HsvFull,
    /// Hue, lightness, saturation (`COLOR_RGB2HLS`), 8-bit hue as in `Hsv`.
    Hls,
    /// [`ColorModel::Hls`] with 8-bit hue spread over the whole byte
    /// (`COLOR_RGB2HLS_FULL`). The same as `Hls` for `f32`.
    HlsFull,
    /// CIE L\*a\*b\* of sRGB with the D65 white point (`COLOR_RGB2Lab`). 8-bit
    /// channels are `L * 255 / 100`, `a + 128`, `b + 128`.
    Lab,
    /// CIE L\*u\*v\* of sRGB with the D65 white point (`COLOR_RGB2Luv`). 8-bit
    /// channels are `L * 255 / 100`, `(u + 134) * 255 / 354`,
    /// `(v + 140) * 255 / 262`.
    Luv,
    /// Full-range BT.601 luma, red difference, blue difference, **in that
    /// order** (`COLOR_RGB2YCrCb`).
    YCrCb,
    /// Analog-scaled BT.601 YUV (`COLOR_RGB2YUV`). Decoder output (NV12, I420,
    /// YUYV) is not this: use [`crate::yuv420_to_rgb`] or
    /// [`crate::yuv422_to_rgb`].
    Yuv,
    /// CIE XYZ of RGB taken as linear, D65 white point (`COLOR_RGB2XYZ`).
    Xyz,
}

/// Channel type of [`rgb_to_model`] and [`model_to_rgb`]: `u8` or `f32`.
pub trait ColorSample: Copy + Send + Sync + private::Convert {}
impl ColorSample for u8 {}
impl ColorSample for f32 {}

mod private {
    use super::{ChannelOrder, ColorModel};

    pub trait Convert: Sized {
        fn forward(src: &[Self], dst: &mut [Self], to: ColorModel, order: ChannelOrder);
        fn backward(src: &[Self], dst: &mut [Self], from: ColorModel, order: ChannelOrder);
    }
}

/// Convert interleaved RGB (or BGR) pixels to `to`, as `cv2.cvtColor` does.
///
/// `src` and `dst` hold three channels per pixel and must have the same
/// length; any number of pixels is accepted, including none. 8-bit results are
/// the bytes OpenCV 4.13 returns. (Its Intel IPP path rounds
/// [`ColorModel::HlsFull`] differently; this follows OpenCV's own code.) `f32`
/// results agree with OpenCV to a few units in the last place.
///
/// # Errors
///
/// [`cv_core::Error::DimensionMismatch`] if the lengths differ or are not a
/// multiple of 3.
///
/// # Example
///
/// Select the red pixels of an image by hue:
///
/// ```
/// use cv_imgproc::{ChannelOrder, ColorModel, rgb_to_model};
///
/// let rgb = image::RgbImage::from_raw(2, 1, vec![200, 10, 10, 10, 10, 200]).unwrap();
/// let mut hsv = vec![0u8; rgb.as_raw().len()];
/// rgb_to_model(rgb.as_raw(), &mut hsv, ColorModel::Hsv, ChannelOrder::Rgb)?;
/// assert_eq!(hsv, [0, 242, 200, 120, 242, 200]);
/// let red: Vec<bool> = hsv.chunks_exact(3).map(|p| p[0] < 10 && p[1] > 100).collect();
/// assert_eq!(red, [true, false]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn rgb_to_model<T: ColorSample>(
    src: &[T],
    dst: &mut [T],
    to: ColorModel,
    order: ChannelOrder,
) -> Result<()> {
    check_lengths(src.len(), dst.len())?;
    T::forward(src, dst, to, order);
    Ok(())
}

/// Convert interleaved `from` pixels back to RGB (or BGR), as `cv2.cvtColor`
/// does. The inverse of [`rgb_to_model`], with the same rules.
///
/// OpenCV 4.13 truncates 8-bit [`ColorModel::Hsv`] results in its vector loop
/// but rounds them in the last few pixels of a row, so its output depends on
/// the position in the row. This function truncates everywhere, which is what
/// OpenCV returns for all but those pixels. (The IPP paths of `HsvFull` and
/// `HlsFull` round differently again.)
///
/// # Errors
///
/// [`cv_core::Error::DimensionMismatch`] if the lengths differ or are not a
/// multiple of 3.
///
/// # Example
///
/// ```
/// use cv_imgproc::{ChannelOrder, ColorModel, model_to_rgb, rgb_to_model};
///
/// let rgb = [0.25f32, 0.5, 0.75];
/// let (mut lab, mut back) = ([0.0f32; 3], [0.0f32; 3]);
/// rgb_to_model(&rgb, &mut lab, ColorModel::Lab, ChannelOrder::Rgb)?;
/// model_to_rgb(&lab, &mut back, ColorModel::Lab, ChannelOrder::Rgb)?;
/// assert!((back[1] - 0.5).abs() < 1e-2);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn model_to_rgb<T: ColorSample>(
    src: &[T],
    dst: &mut [T],
    from: ColorModel,
    order: ChannelOrder,
) -> Result<()> {
    check_lengths(src.len(), dst.len())?;
    T::backward(src, dst, from, order);
    Ok(())
}

fn check_lengths(src: usize, dst: usize) -> Result<()> {
    if src != dst || !src.is_multiple_of(3) {
        return Err(cv_core::Error::DimensionMismatch(format!(
            "colour conversion needs two buffers of 3 channels per pixel and equal length, \
             got {src} and {dst} samples"
        )));
    }
    Ok(())
}

/// Pixels handled by one parallel task. A multiple of [`LANES`].
const CHUNK: usize = 4096;
/// Pixels handled by one step of a vector kernel.
const LANES: usize = 8;

/// The buffers of one conversion and where red is on each side. Kernels
/// always see red first.
struct Runner<'a, T> {
    src: &'a [T],
    dst: &'a mut [T],
    src_order: ChannelOrder,
    dst_order: ChannelOrder,
}

/// Position of red and of blue in a pixel.
pub(crate) fn red_blue(order: ChannelOrder) -> (usize, usize) {
    match order {
        ChannelOrder::Rgb => (0, 2),
        ChannelOrder::Bgr => (2, 0),
    }
}

impl<T: Copy + Send + Sync + Default> Runner<'_, T> {
    /// Run a kernel that converts one pixel at a time.
    fn scalar(self, f: impl Fn([T; 3]) -> [T; 3] + Sync) {
        let (sr, sb) = red_blue(self.src_order);
        let (dr, db) = red_blue(self.dst_order);
        self.dst
            .par_chunks_mut(CHUNK * 3)
            .zip(self.src.par_chunks(CHUNK * 3))
            .for_each(|(dst, src)| {
                let (dst, src) = (dst.as_chunks_mut::<3>().0, src.as_chunks::<3>().0);
                for (d, s) in dst.iter_mut().zip(src) {
                    let out = f([s[sr], s[1], s[sb]]);
                    d[dr] = out[0];
                    d[1] = out[1];
                    d[db] = out[2];
                }
            });
    }

    /// Run a kernel that converts [`LANES`] pixels at a time. A shorter end
    /// of the buffer is padded with zeros, so it gives the same results.
    fn vector(
        self,
        load: impl Fn(T) -> f32 + Sync,
        store: impl Fn(f32x8) -> [T; LANES] + Sync,
        f: impl Fn([f32x8; 3]) -> [f32x8; 3] + Sync,
    ) {
        let (sr, sb) = red_blue(self.src_order);
        let (dr, db) = red_blue(self.dst_order);
        let block = |src: &[[T; 3]; LANES], dst: &mut [[T; 3]; LANES]| {
            let lane = |c: usize| {
                let mut lane = [0.0f32; LANES];
                for (l, px) in lane.iter_mut().zip(src) {
                    *l = load(px[c]);
                }
                f32x8::from(lane)
            };
            let [r, g, b] = f([lane(sr), lane(1), lane(sb)]).map(&store);
            for (i, px) in dst.iter_mut().enumerate() {
                px[dr] = r[i];
                px[1] = g[i];
                px[db] = b[i];
            }
        };
        self.dst
            .par_chunks_mut(CHUNK * 3)
            .zip(self.src.par_chunks(CHUNK * 3))
            .for_each(|(dst, src)| {
                let (dst, dst_rest) = dst.as_chunks_mut::<3>().0.as_chunks_mut::<LANES>();
                let (src, src_rest) = src.as_chunks::<3>().0.as_chunks::<LANES>();
                for (d, s) in dst.iter_mut().zip(src) {
                    block(s, d);
                }
                if !src_rest.is_empty() {
                    let mut s = [[T::default(); 3]; LANES];
                    let mut d = s;
                    s[..src_rest.len()].copy_from_slice(src_rest);
                    block(&s, &mut d);
                    dst_rest.copy_from_slice(&d[..src_rest.len()]);
                }
            });
    }
}

impl Runner<'_, u8> {
    /// [`Runner::vector`] on `0.0..=255.0`, rounding halves to even.
    fn bytes(self, f: impl Fn([f32x8; 3]) -> [f32x8; 3] + Sync) {
        self.vector(f32::from, |v| store_bytes(v.fast_round_int()), f);
    }

    /// [`Runner::bytes`] cutting off the fraction.
    fn bytes_truncated(self, f: impl Fn([f32x8; 3]) -> [f32x8; 3] + Sync) {
        self.vector(f32::from, |v| store_bytes(v.fast_trunc_int()), f);
    }
}

impl Runner<'_, f32> {
    fn floats(self, f: impl Fn([f32x8; 3]) -> [f32x8; 3] + Sync) {
        self.vector(|v| v, |v| v.to_array(), f);
    }
}

/// Saturate to bytes.
#[inline(always)]
pub(crate) fn store_bytes(v: i32x8) -> [u8; LANES] {
    let v = i16x8::from_i32x8_saturate(v);
    let v = v.max(i16x8::ZERO).min(i16x8::splat(255));
    v.to_array().map(|v| v as u8)
}

impl private::Convert for u8 {
    fn forward(src: &[u8], dst: &mut [u8], to: ColorModel, order: ChannelOrder) {
        let run = Runner {
            src,
            dst,
            src_order: order,
            dst_order: ChannelOrder::Rgb,
        };
        match to {
            ColorModel::Hsv => run.bytes(rgb_to_hsv_u8(180)),
            ColorModel::HsvFull => run.bytes(rgb_to_hsv_u8(256)),
            ColorModel::Hls => run.bytes(rgb_to_hls_u8(180.0 / 360.0)),
            ColorModel::HlsFull => run.bytes(rgb_to_hls_u8(256.0 / 360.0)),
            ColorModel::Lab => run.scalar(rgb_to_lab_u8()),
            ColorModel::Luv => run.scalar(rgb_to_luv_u8()),
            ColorModel::YCrCb => run.bytes(|p| rgb_to_luma_chroma_u8(p, 11682.0, 9241.0)),
            ColorModel::Yuv => run.bytes(|p| {
                let [y, v, u] = rgb_to_luma_chroma_u8(p, 14369.0, 8061.0);
                [y, u, v]
            }),
            ColorModel::Xyz => run.bytes(|p| matrix_u8(&RGB_TO_XYZ_Q12, p)),
        }
    }

    fn backward(src: &[u8], dst: &mut [u8], from: ColorModel, order: ChannelOrder) {
        let run = Runner {
            src,
            dst,
            src_order: ChannelOrder::Rgb,
            dst_order: order,
        };
        match from {
            // Truncated, not rounded: see `model_to_rgb`.
            ColorModel::Hsv => run.bytes_truncated(hsv_to_rgb_u8(6.0 / 180.0)),
            ColorModel::HsvFull => run.bytes_truncated(hsv_to_rgb_u8(6.0 / 255.0)),
            ColorModel::Hls => run.bytes(hls_to_rgb_u8(6.0 / 180.0)),
            ColorModel::HlsFull => run.bytes(hls_to_rgb_u8(6.0 / 255.0)),
            ColorModel::Lab => run.scalar(lab_to_rgb_u8()),
            ColorModel::Luv => run.scalar(luv_to_rgb_u8()),
            ColorModel::YCrCb => run.bytes(|[y, cr, cb]| {
                luma_chroma_to_rgb_u8([y, cr, cb], [22987.0, -11698.0, -5636.0, 29049.0])
            }),
            ColorModel::Yuv => run.bytes(|[y, u, v]| {
                luma_chroma_to_rgb_u8([y, v, u], [18678.0, -9519.0, -6472.0, 33292.0])
            }),
            ColorModel::Xyz => run.bytes(|p| matrix_u8(&XYZ_TO_RGB_Q12, p)),
        }
    }
}

impl private::Convert for f32 {
    fn forward(src: &[f32], dst: &mut [f32], to: ColorModel, order: ChannelOrder) {
        let run = Runner {
            src,
            dst,
            src_order: order,
            dst_order: ChannelOrder::Rgb,
        };
        match to {
            ColorModel::Hsv | ColorModel::HsvFull => run.floats(rgb_to_hsv_f32),
            ColorModel::Hls | ColorModel::HlsFull => run.floats(|p| rgb_to_hls(p, 1.0)),
            ColorModel::Lab => run.scalar(rgb_to_lab_f32()),
            ColorModel::Luv => run.scalar(rgb_to_luv_f32()),
            ColorModel::YCrCb => run.floats(|p| rgb_to_luma_chroma_f32(p, 0.713, 0.564)),
            ColorModel::Yuv => run.floats(|p| {
                let [y, v, u] = rgb_to_luma_chroma_f32(p, 0.877, 0.492);
                [y, u, v]
            }),
            ColorModel::Xyz => run.floats(|p| matrix_lanes(&RGB_TO_XYZ, p)),
        }
    }

    fn backward(src: &[f32], dst: &mut [f32], from: ColorModel, order: ChannelOrder) {
        let run = Runner {
            src,
            dst,
            src_order: ChannelOrder::Rgb,
            dst_order: order,
        };
        match from {
            ColorModel::Hsv | ColorModel::HsvFull => run.floats(|p| hsv_to_rgb(p, 6.0 / 360.0)),
            ColorModel::Hls | ColorModel::HlsFull => run.floats(|p| hls_to_rgb(p, 6.0 / 360.0)),
            ColorModel::Lab => run.scalar(lab_to_rgb_f32()),
            ColorModel::Luv => run.scalar(luv_to_rgb_f32()),
            ColorModel::YCrCb => run.floats(|[y, cr, cb]| {
                luma_chroma_to_rgb_f32([y, cr, cb], [1.403, -0.714, -0.344, 1.773])
            }),
            ColorModel::Yuv => run.floats(|[y, u, v]| {
                luma_chroma_to_rgb_f32([y, v, u], [1.140, -0.581, -0.395, 2.032])
            }),
            ColorModel::Xyz => run.floats(|p| matrix_lanes(&XYZ_TO_RGB, p)),
        }
    }
}

/// `CV_DESCALE`: divide by `2^shift`, halves rounded up.
#[inline(always)]
fn descale(v: i32, shift: u32) -> i32 {
    (v + (1 << (shift - 1))) >> shift
}

#[inline(always)]
fn sat_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline(always)]
fn splat(v: f32) -> f32x8 {
    f32x8::splat(v)
}

/// `a * b + c` rounded once, as OpenCV's AVX2 build computes it. The product
/// is exact in `f64`, so only the sum rounds before the conversion. Needed
/// where 8-bit results must not depend on it; a libm `fma` call per pixel
/// would cost far more.
#[inline(always)]
fn fused(a: f32x8, b: f32x8, c: f32x8) -> f32x8 {
    let (a, b, c) = (a.to_array(), b.to_array(), c.to_array());
    f32x8::from(std::array::from_fn(|i| {
        (f64::from(a[i]) * f64::from(b[i]) + f64::from(c[i])) as f32
    }))
}

/// [`descale`] on lanes holding integers below 2^24 in size, which `f32`
/// represents exactly.
#[inline(always)]
fn descale_lanes(v: f32x8, shift: i32) -> f32x8 {
    let v = (v + splat((1 << (shift - 1)) as f32)).fast_trunc_int() >> shift;
    f32x8::from_i32x8(v)
}

// ---------------------------------------------------------------- HSV

fn rgb_to_hsv_u8(hue_range: i32) -> impl Fn([f32x8; 3]) -> [f32x8; 3] {
    const SHIFT: i32 = 12;
    // OpenCV reads the reciprocals from tables of `range * 2^12 / n`, rounded
    // to integers and 0 for n = 0. For byte-sized n the f32 quotient rounds to
    // the same integers.
    let reciprocal = |range: f32, n: f32x8| {
        let q = f32x8::from_i32x8((splat(range) / n.fast_max(splat(1.0))).fast_round_int());
        q & n.simd_gt(splat(0.0))
    };
    let hue_range = hue_range as f32;
    move |[r, g, b]| {
        let (max, min) = max_min([r, g, b]);
        let diff = max - min;
        let s = descale_lanes(diff * reciprocal((255 << SHIFT) as f32, max), SHIFT);
        let (red, green) = (max.simd_eq(r), max.simd_eq(g));
        let h = red.select(
            g - b,
            green.select(b - r + diff * splat(2.0), r - g + diff * splat(4.0)),
        );
        let h = h * reciprocal(hue_range * 4096.0 / 6.0, diff);
        // Lanes are truncated towards zero; the offset keeps them positive.
        let h = descale_lanes(h + splat((256 << SHIFT) as f32), SHIFT) - splat(256.0);
        let h = h + (splat(hue_range) & h.simd_lt(splat(0.0)));
        [h, s, max]
    }
}

#[inline(always)]
fn max_min([r, g, b]: [f32x8; 3]) -> (f32x8, f32x8) {
    (r.fast_max(g).fast_max(b), r.fast_min(g).fast_min(b))
}

/// Hue in degrees, given the largest channel and `60 / (max - min)`.
#[inline(always)]
fn hue_degrees([r, g, b]: [f32x8; 3], max: f32x8, scale: f32x8) -> f32x8 {
    let red = max.simd_eq(r);
    let green = max.simd_eq(g);
    let diff = red.select(g - b, green.select(b - r, r - g));
    let wrap = g.simd_lt(b) & splat(360.0);
    let offset = red.select(wrap, green.select(splat(120.0), splat(240.0)));
    fused(diff, scale, offset)
}

#[inline(always)]
fn rgb_to_hsv_f32(rgb: [f32x8; 3]) -> [f32x8; 3] {
    let (max, min) = max_min(rgb);
    let eps = splat(f32::EPSILON);
    let diff = max - min;
    let s = diff / (max.abs() + eps);
    [hue_degrees(rgb, max, splat(60.0) / (diff + eps)), s, max]
}

/// Given the largest, smallest and in-between channel of each colour, put
/// them in the order the sextant `0..6` of its hue asks for.
#[inline(always)]
fn place_by_sextant(sextant: f32x8, max: f32x8, min: f32x8, mid: f32x8) -> [f32x8; 3] {
    // Which sextants have the channel at its maximum and at its minimum.
    let pick = |hi: [f32; 2], lo: [f32; 2]| {
        let is = |k: [f32; 2]| sextant.simd_eq(splat(k[0])) | sextant.simd_eq(splat(k[1]));
        is(hi).select(max, is(lo).select(min, mid))
    };
    [
        pick([0.0, 5.0], [2.0, 3.0]),
        pick([1.0, 2.0], [4.0, 5.0]),
        pick([3.0, 4.0], [0.0, 1.0]),
    ]
}

/// Sextant of the hue circle (`0..6`), the position inside it, and whether
/// the in-between channel falls there (odd sextants) or rises.
#[inline(always)]
fn sextant(h: f32x8) -> (f32x8, f32x8, f32x8) {
    let whole = h.floor();
    let turns = (whole * splat(1.0 / 6.0)).floor();
    let sextant = whole - turns * splat(6.0);
    let falling = (sextant * splat(0.5)).floor() * splat(2.0);
    (sextant, h - whole, falling.simd_ne(sextant))
}

#[inline(always)]
fn hsv_to_rgb([h, s, v]: [f32x8; 3], sextants_per_unit: f32) -> [f32x8; 3] {
    let one = splat(1.0);
    let (sextant, f, falling) = sextant(h * splat(sextants_per_unit));
    let min = v * (one - s);
    let mid = v * fused(-s, falling.select(f, one - f), one);
    place_by_sextant(sextant, v, min, mid)
}

fn hsv_to_rgb_u8(sextants_per_unit: f32) -> impl Fn([f32x8; 3]) -> [f32x8; 3] {
    move |[h, s, v]| {
        let inv = splat(1.0 / 255.0);
        hsv_to_rgb([h, s * inv, v * inv], sextants_per_unit).map(|c| c * splat(255.0))
    }
}

// ---------------------------------------------------------------- HLS

#[inline(always)]
fn rgb_to_hls(rgb: [f32x8; 3], hue_scale: f32) -> [f32x8; 3] {
    let (max, min) = max_min(rgb);
    let (half, two) = (splat(0.5), splat(2.0));
    let diff = max - min;
    let sum = max + min;
    let l = sum * half;
    let s = diff / l.simd_lt(half).select(sum, two - sum);
    let h = hue_degrees(rgb, max, splat(60.0) / diff) * splat(hue_scale);
    let coloured = diff.simd_gt(splat(f32::EPSILON));
    [h & coloured, l, s & coloured]
}

fn rgb_to_hls_u8(hue_scale: f32) -> impl Fn([f32x8; 3]) -> [f32x8; 3] {
    move |rgb| {
        let [h, l, s] = rgb_to_hls(rgb.map(|c| c * splat(1.0 / 255.0)), hue_scale);
        [h, l * splat(255.0), s * splat(255.0)]
    }
}

#[inline(always)]
fn hls_to_rgb([h, l, s]: [f32x8; 3], sextants_per_unit: f32) -> [f32x8; 3] {
    let ls = l * s;
    let chroma = l.simd_le(splat(0.5)).select(ls, s - ls);
    let (sextant, f, falling) = sextant(h * splat(sextants_per_unit));
    let (max, min) = (l + chroma, l - chroma);
    let mid = fused(
        falling.select(-chroma, chroma),
        f + f,
        falling.select(max, min),
    );
    place_by_sextant(sextant, max, min, mid)
}

fn hls_to_rgb_u8(sextants_per_unit: f32) -> impl Fn([f32x8; 3]) -> [f32x8; 3] {
    move |[h, l, s]| {
        let inv = splat(1.0 / 255.0);
        hls_to_rgb([h, l * inv, s * inv], sextants_per_unit).map(|c| c * splat(255.0))
    }
}

// ---------------------------------------------------------------- YCrCb, YUV

/// Bits of the 8-bit luma and chroma weights. Every sum below stays under
/// 2^24, so `f32` lanes hold it exactly.
const YUV_SHIFT: i32 = 14;

/// Luma and the red and blue differences with the given weights, centred on
/// 128.
#[inline(always)]
fn rgb_to_luma_chroma_u8([r, g, b]: [f32x8; 3], red_weight: f32, blue_weight: f32) -> [f32x8; 3] {
    let y = r * splat(4899.0) + g * splat(9617.0) + b * splat(1868.0);
    let y = descale_lanes(y, YUV_SHIFT);
    let half = splat((128 << YUV_SHIFT) as f32);
    let difference =
        |c: f32x8, weight: f32| descale_lanes((c - y) * splat(weight) + half, YUV_SHIFT);
    [y, difference(r, red_weight), difference(b, blue_weight)]
}

/// Inverse with the weights red difference to red, red difference to green,
/// blue difference to green, blue difference to blue.
#[inline(always)]
fn luma_chroma_to_rgb_u8([y, red, blue]: [f32x8; 3], k: [f32; 4]) -> [f32x8; 3] {
    let half = splat(128.0);
    let (red, blue) = (red - half, blue - half);
    // Lanes are truncated towards zero; the offset keeps them positive.
    let offset = splat((256 << YUV_SHIFT) as f32);
    let add = |v: f32x8| y + descale_lanes(v + offset, YUV_SHIFT) - splat(256.0);
    [
        add(red * splat(k[0])),
        add(red * splat(k[1]) + blue * splat(k[2])),
        add(blue * splat(k[3])),
    ]
}

#[inline(always)]
fn rgb_to_luma_chroma_f32([r, g, b]: [f32x8; 3], red_weight: f32, blue_weight: f32) -> [f32x8; 3] {
    let y = r * splat(0.299) + g * splat(0.587) + b * splat(0.114);
    let half = splat(0.5);
    [
        y,
        (r - y) * splat(red_weight) + half,
        (b - y) * splat(blue_weight) + half,
    ]
}

#[inline(always)]
fn luma_chroma_to_rgb_f32([y, red, blue]: [f32x8; 3], k: [f32; 4]) -> [f32x8; 3] {
    let half = splat(0.5);
    let (red, blue) = (red - half, blue - half);
    [
        y + red * splat(k[0]),
        y + blue * splat(k[2]) + red * splat(k[1]),
        y + blue * splat(k[3]),
    ]
}

// ---------------------------------------------------------------- XYZ

/// Linear sRGB to XYZ, D65.
const RGB_TO_XYZ: [[f64; 3]; 3] = [
    [0.412453, 0.357580, 0.180423],
    [0.212671, 0.715160, 0.072169],
    [0.019334, 0.119193, 0.950227],
];
const XYZ_TO_RGB: [[f64; 3]; 3] = [
    [3.240479, -1.53715, -0.498535],
    [-0.969256, 1.875991, 0.041556],
    [0.055648, -0.204043, 1.057311],
];
/// OpenCV's 12-bit versions of the two matrices.
const RGB_TO_XYZ_Q12: [[i32; 3]; 3] = [[1689, 1465, 739], [871, 2929, 296], [79, 488, 3892]];
const XYZ_TO_RGB_Q12: [[i32; 3]; 3] =
    [[13273, -6296, -2042], [-3970, 7684, 170], [228, -836, 4331]];
/// D65 white point.
const WHITE: [f64; 3] = [0.950456, 1.0, 1.088754];

#[inline(always)]
fn dot(row: &[i32; 3], p: [i32; 3]) -> i32 {
    row[0] * p[0] + row[1] * p[1] + row[2] * p[2]
}

#[inline(always)]
fn dot_f32(row: &[f32; 3], p: [f32; 3]) -> f32 {
    row[0] * p[0] + row[1] * p[1] + row[2] * p[2]
}

#[inline(always)]
fn matrix_lanes(m: &[[f64; 3]; 3], [a, b, c]: [f32x8; 3]) -> [f32x8; 3] {
    m.map(|row| a * splat(row[0] as f32) + b * splat(row[1] as f32) + c * splat(row[2] as f32))
}

#[inline(always)]
fn matrix_u8(m: &[[i32; 3]; 3], [a, b, c]: [f32x8; 3]) -> [f32x8; 3] {
    // Lanes are truncated towards zero; the offset keeps them positive.
    let offset = splat((1024 << LAB_SHIFT) as f32);
    m.map(|row| {
        let sum = a * splat(row[0] as f32) + b * splat(row[1] as f32) + c * splat(row[2] as f32);
        descale_lanes(sum + offset, LAB_SHIFT as i32) - splat(1024.0)
    })
}

#[inline(always)]
fn matrix_f32(m: &[[f32; 3]; 3], p: [f32; 3]) -> [f32; 3] {
    [dot_f32(&m[0], p), dot_f32(&m[1], p), dot_f32(&m[2], p)]
}

// ---------------------------------------------------------------- Lab, Luv

/// Steps of the float gamma and cube-root splines.
const SPLINE_STEPS: usize = 1024;
/// Splines cover `0..=1.5` for the cube root.
const CBRT_SCALE: f32 = (SPLINE_STEPS * 2) as f32 / 3.0;
const GAMMA_SCALE: f32 = SPLINE_STEPS as f32;

const LAB_SHIFT: u32 = 12;
/// Linear light has 3 extra bits in the 8-bit tables.
const GAMMA_SHIFT: u32 = 3;
const LAB_SHIFT2: u32 = LAB_SHIFT + GAMMA_SHIFT;
/// Entries of the inverse-gamma table; its input is 12-bit linear light.
const INV_GAMMA_STEPS: usize = 4096;
/// 14-bit fixed point used by the 8-bit inverse conversions and the colour
/// cube.
const BASE: i32 = 1 << 14;
/// Offset of the smallest index into `f_inverse`.
const F_INVERSE_MIN: i32 = -8145;

/// Points per axis of the Lab and Luv colour cubes.
const CUBE_DIM: usize = 33;
/// Bits of the position inside one cell of the cube.
const CELL_SHIFT: u32 = 4;

/// Lower and upper ends of 8-bit `u` and `v`.
const U_RANGE: (f32, f32) = (-134.0, 220.0);
const V_RANGE: (f32, f32) = (-140.0, 122.0);

type Spline = Vec<[f32; 4]>;

struct Tables {
    gamma: Spline,
    inv_gamma: Spline,
    cbrt: Spline,
}

static SPLINES: LazyLock<Tables> = LazyLock::new(|| {
    let sample = |scale: f32, f: &dyn Fn(f32) -> f32| -> Spline {
        let step = 1.0 / scale;
        build_spline(
            &(0..=SPLINE_STEPS)
                .map(|i| f(step * i as f32))
                .collect::<Vec<_>>(),
        )
    };
    Tables {
        gamma: sample(GAMMA_SCALE, &srgb_to_linear),
        inv_gamma: sample(GAMMA_SCALE, &linear_to_srgb),
        cbrt: sample(CBRT_SCALE, &lab_f),
    }
});

fn srgb_to_linear(x: f32) -> f32 {
    let x = f64::from(x);
    if x <= 0.04045 {
        (x / 12.92) as f32
    } else {
        ((x + 0.055) / 1.055).powf(2.4) as f32
    }
}

fn linear_to_srgb(x: f32) -> f32 {
    let x = f64::from(x);
    if x <= 0.0031308 {
        (x * 12.92) as f32
    } else {
        (x.powf(1.0 / 2.4) * 1.055 - 0.055) as f32
    }
}

/// `(6 / 29)^3`, where the cube root of Lab's `f` becomes a line.
const LAB_THRESHOLD: f32 = 216.0 / 24389.0;

/// The `f` of CIE Lab: a cube root with a linear toe.
fn lab_f(x: f32) -> f32 {
    if x > LAB_THRESHOLD {
        cube_root(x)
    } else {
        x.mul_add(841.0 / 108.0, 16.0 / 116.0)
    }
}

/// Cube root of a positive normal number with the rounding of OpenCV's
/// `softfloat` version: Ken Turkowski's rational approximation, truncated to
/// `f32`. The nearest `f32` instead moves a few entries of the tables below
/// by one and, through them, 8-bit Lab for 17,645 of the 2^24 colours.
fn cube_root(x: f32) -> f32 {
    // x = fraction * 8^exponent with the fraction in 0.125..1.
    let mut fraction = f64::from(x);
    let mut scale = 1.0;
    while fraction >= 1.0 {
        fraction /= 8.0;
        scale *= 2.0;
    }
    while fraction < 0.125 {
        fraction *= 8.0;
        scale /= 2.0;
    }
    let horner = |c: [f64; 5]| c.iter().fold(0.0, |acc, &c| acc * fraction + c);
    let root = horner([
        45.254_833_975_680_3,
        192.279_836_835_506_1,
        119.165_482_428_558_16,
        13.432_501_390_862_4,
        0.163_616_122_658_575_4,
    ]) / horner([
        14.808_840_932_191_35,
        151.971_405_104_405_06,
        168.525_441_410_156_83,
        33.990_594_135_021_56,
        1.0,
    ]);
    let root = root * scale;
    let nearest = root as f32;
    if f64::from(nearest) > root {
        nearest.next_down()
    } else {
        nearest
    }
}

/// Natural cubic spline through `f`, one `[value, slope, ...]` per interval.
fn build_spline(f: &[f32]) -> Spline {
    let n = f.len() - 1;
    let mut tab = vec![[0.0f32; 4]; n];
    for i in 1..n {
        let t = (f[i + 1] - f[i] * 2.0 + f[i - 1]) * 3.0;
        let l = 1.0 / (4.0 - tab[i - 1][0]);
        tab[i][0] = l;
        tab[i][1] = (t - tab[i - 1][1]) * l;
    }
    let mut next = 0.0f32;
    for i in (0..n).rev() {
        let c = tab[i][1] - tab[i][0] * next;
        let b = f[i + 1] - f[i] - (next + c * 2.0) / 3.0;
        tab[i] = [f[i], b, c, (next - c) / 3.0];
        next = c;
    }
    tab
}

/// Evaluate a spline at `x` steps. Outside the table the end polynomials
/// continue.
#[inline(always)]
fn spline(tab: &[[f32; 4]], x: f32) -> f32 {
    let i = (x as usize).min(SPLINE_STEPS - 1);
    let t = &tab[i];
    let x = x - i as f32;
    ((t[3] * x + t[2]) * x + t[1]) * x + t[0]
}

/// Clamp to `0..=1`; NaN becomes 1, as in OpenCV's scalar code.
#[inline(always)]
fn clip(v: f32) -> f32 {
    if v < 0.0 {
        0.0
    } else if v <= 1.0 {
        v
    } else {
        1.0
    }
}

#[inline(always)]
fn encode_srgb(rgb: [f32; 3], inv_gamma: &[[f32; 4]]) -> [f32; 3] {
    rgb.map(|v| spline(inv_gamma, clip(v) * GAMMA_SCALE))
}

/// 8-bit value to 11-bit linear light.
static GAMMA_U8: LazyLock<[u16; 256]> = LazyLock::new(|| {
    std::array::from_fn(|i| (2040.0 * srgb_to_linear(i as f32 / 255.0)).round_ties_even() as u16)
});

/// 12-bit linear light to 8-bit sRGB.
static INV_GAMMA_U8: LazyLock<Vec<u8>> = LazyLock::new(|| {
    (0..INV_GAMMA_STEPS)
        .map(|i| (255.0 * linear_to_srgb(i as f32 / 4096.0)).round_ties_even() as u8)
        .collect()
});

/// Lab's `f` in 15-bit fixed point, indexed by 11-bit light up to 1.5.
static CBRT_Q15: LazyLock<Vec<u16>> = LazyLock::new(|| {
    (0..256 * 3 / 2 * (1 << GAMMA_SHIFT))
        .map(|i| {
            let x = (1.0f32 / 2040.0) * i as f32;
            ((1 << LAB_SHIFT2) as f32 * lab_f(x)).round_ties_even() as u16
        })
        .collect()
});

/// `(Y, f(Y))` in units of `1 / BASE` for every 8-bit `L`.
static L_TO_Y: LazyLock<[(i32, i32); 256]> = LazyLock::new(|| {
    let base = BASE as f32;
    std::array::from_fn(|i| {
        let i = i as i32;
        let (y, fy);
        if i <= 20 {
            y = (i * BASE * 20 * 9) as f32 / (17 * 29 * 29 * 29) as f32;
            fy = base * (16.0f32 / 116.0 + (i * 5) as f32 / (3 * 17 * 29) as f32);
        } else {
            fy = (i * 100 * BASE) as f32 / (255 * 116) as f32 + (16 * BASE) as f32 / 116.0;
            y = fy * fy * fy / (BASE * BASE) as f32;
        }
        (y.round_ties_even() as i32, fy.round_ties_even() as i32)
    })
});

/// Inverse of Lab's `f` in units of `1 / BASE`, from [`F_INVERSE_MIN`].
static F_INVERSE: LazyLock<Vec<i32>> = LazyLock::new(|| {
    (F_INVERSE_MIN..BASE * 9 / 4 + F_INVERSE_MIN)
        .map(|i| {
            if i <= 3390 {
                i * 108 / 841 - BASE * 16 / 116 * 108 / 841
            } else {
                i * i / BASE * i / BASE
            }
        })
        .collect()
});

fn rgb_to_lab_u8() -> impl Fn([u8; 3]) -> [u8; 3] {
    let (gamma, cbrt) = (&*GAMMA_U8, CBRT_Q15.as_slice());
    let m: [[i32; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            (f64::from(1 << LAB_SHIFT) * RGB_TO_XYZ[i][j] / WHITE[i]).round_ties_even() as i32
        })
    });
    move |rgb| {
        const L_SCALE: i32 = (116 * 255 + 50) / 100;
        const L_OFFSET: i32 = -((16 * 255 * (1 << LAB_SHIFT2) + 50) / 100);
        let p = rgb.map(|c| i32::from(gamma[c as usize]));
        let f = |row: &[i32; 3]| i32::from(cbrt[descale(dot(row, p), LAB_SHIFT) as usize]);
        let (fx, fy, fz) = (f(&m[0]), f(&m[1]), f(&m[2]));
        let l = descale(L_SCALE * fy + L_OFFSET, LAB_SHIFT2);
        let a = descale(500 * (fx - fy) + (128 << LAB_SHIFT2), LAB_SHIFT2);
        let b = descale(200 * (fy - fz) + (128 << LAB_SHIFT2), LAB_SHIFT2);
        [sat_u8(l), sat_u8(a), sat_u8(b)]
    }
}

fn lab_to_rgb_u8() -> impl Fn([u8; 3]) -> [u8; 3] {
    let (l_to_y, f_inverse, inv_gamma) = (&*L_TO_Y, F_INVERSE.as_slice(), INV_GAMMA_U8.as_slice());
    let m: [[i32; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            (f64::from(1 << LAB_SHIFT) * XYZ_TO_RGB[i][j] * WHITE[j]).round_ties_even() as i32
        })
    });
    move |[l, a, b]| {
        let (y, fy) = l_to_y[l as usize];
        // a / 500 and b / 200 in units of 1 / BASE.
        let da = ((5 * i32::from(a) * 53687 + (1 << 7)) >> 13) - 128 * BASE / 500;
        let db = ((i32::from(b) * 41943 + (1 << 4)) >> 9) - 128 * BASE / 200 + 1;
        let x = f_inverse[(fy + da - F_INVERSE_MIN) as usize];
        let z = f_inverse[(fy - db - F_INVERSE_MIN) as usize];
        linear_to_rgb_u8(&m, [x, y, z], inv_gamma)
    }
}

/// XYZ in units of `1 / BASE` through a 12-bit matrix to 8-bit sRGB.
#[inline(always)]
fn linear_to_rgb_u8(m: &[[i32; 3]; 3], xyz: [i32; 3], inv_gamma: &[u8]) -> [u8; 3] {
    let channel = |row: &[i32; 3]| {
        let v = descale(dot(row, xyz), LAB_SHIFT + 2);
        inv_gamma[v.clamp(0, INV_GAMMA_STEPS as i32 - 1) as usize]
    };
    [channel(&m[0]), channel(&m[1]), channel(&m[2])]
}

/// `4 * 13 * Xn / d` and `9 * 13 * Yn / d` with `d = Xn + 15 Yn + 3 Zn`: the
/// chromaticity of the white point as the Luv formulas use it.
fn luv_white() -> (f32, f32) {
    let d = 1.0 / (WHITE[0] + WHITE[1] * 15.0 + WHITE[2] * 3.0) as f32;
    (d * 52.0 * WHITE[0] as f32, d * 117.0 * WHITE[1] as f32)
}

/// A colour space sampled on a 33x33x33 grid over sRGB, 14-bit, red changing
/// fastest. Each entry pairs a grid point with its neighbour in red:
/// `[L, L', a, a', b, b', 0, 0]`.
type Cube = Vec<[i16; 8]>;

struct Cubes {
    lab: Cube,
    luv: Cube,
}

static CUBES: LazyLock<Cubes> = LazyLock::new(|| {
    let base = BASE as f32;
    let fixed = |v: [f32; 3]| v.map(|v| v.round_ties_even() as i16);
    let axis: [f32; CUBE_DIM] =
        std::array::from_fn(|i| srgb_to_linear(i as f32 / (CUBE_DIM - 1) as f32));
    let scaled: [[f32; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| (RGB_TO_XYZ[i][j] * (1.0 / WHITE[i])) as f32)
    });
    let plain = RGB_TO_XYZ.map(|row| row.map(|v| v as f32));
    let (un, vn) = luv_white();
    // Summed blue first, as OpenCV does; f32 rounding depends on the order.
    let xyz = |m: &[[f32; 3]; 3], r: f32, g: f32, b: f32| -> [f32; 3] {
        m.map(|c| b * c[2] + g * c[1] + r * c[0])
    };
    let (mut lab, mut luv) = (Vec::new(), Vec::new());
    for &b in &axis {
        for &g in &axis {
            for &r in &axis {
                let [x, y, z] = xyz(&scaled, r, g, b);
                let (fx, fy, fz) = (lab_f(x), lab_f(y), lab_f(z));
                let l = if y > LAB_THRESHOLD {
                    116.0 * fy - 16.0
                } else {
                    24389.0 / 27.0 * y
                };
                lab.push(fixed([
                    base * l / 100.0,
                    base * (500.0 * (fx - fy) + 128.0) / 256.0,
                    base * (200.0 * (fy - fz) + 128.0) / 256.0,
                ]));

                let [x, y, z] = xyz(&plain, r, g, b);
                let l = lab_f(y) * 116.0 - 16.0;
                let d = 52.0 / (x + 15.0 * y + 3.0 * z).max(f32::EPSILON);
                let u = l * (x * d - un);
                let v = l * (2.25 * y * d - vn);
                luv.push(fixed([
                    base * l / 100.0,
                    base * (u - U_RANGE.0) / (U_RANGE.1 - U_RANGE.0),
                    base * (v - V_RANGE.0) / (V_RANGE.1 - V_RANGE.0),
                ]));
            }
        }
    }
    let pair = |points: Vec<[i16; 3]>| -> Cube {
        (0..points.len())
            .map(|i| {
                let a = points[i];
                // The last point has no neighbour and is only read with weight 0.
                let b = if (i + 1) % CUBE_DIM == 0 {
                    a
                } else {
                    points[i + 1]
                };
                [a[0], b[0], a[1], b[1], a[2], b[2], 0, 0]
            })
            .collect()
    };
    Cubes {
        lab: pair(lab),
        luv: pair(luv),
    }
});

/// Trilinear interpolation in a colour cube. Coordinates are `0..=BASE`.
#[inline(always)]
fn cube_lookup(cube: &[[i16; 8]], rgb: [i32; 3]) -> [i32; 3] {
    const CELL_BITS: u32 = 14 - 5;
    const ONE: i32 = 1 << CELL_SHIFT;
    let cell = rgb.map(|v| (v >> CELL_BITS) as usize);
    let [fr, fg, fb] = rgb.map(|v| (v >> (CELL_BITS - CELL_SHIFT)) & (ONE - 1));
    // The far corner is clamped at the last grid point, where its weight is 0.
    let dg = if cell[1] + 1 < CUBE_DIM { CUBE_DIM } else { 0 };
    let db = if cell[2] + 1 < CUBE_DIM {
        CUBE_DIM * CUBE_DIM
    } else {
        0
    };
    let o = cell[0] + (cell[1] + cell[2] * CUBE_DIM) * CUBE_DIM;
    // Weights of the eight corners are at most 16^3 and sum to 16^3.
    let edge = |o: usize, weight: i32| {
        let (near, far) = (((ONE - fr) * weight) as i16, (fr * weight) as i16);
        let weights = i16x8::from([near, far, near, far, near, far, 0, 0]);
        i16x8::from(cube[o]).dot(weights)
    };
    let sum = edge(o, (ONE - fg) * (ONE - fb))
        + edge(o + dg, fg * (ONE - fb))
        + edge(o + db, (ONE - fg) * fb)
        + edge(o + dg + db, fg * fb);
    let sum = (sum + i32x4::splat(1 << (3 * CELL_SHIFT - 1))) >> (3 * CELL_SHIFT) as i32;
    let [l, a, b, _] = sum.to_array();
    [l, a, b]
}

fn rgb_to_luv_u8() -> impl Fn([u8; 3]) -> [u8; 3] {
    let cube = CUBES.luv.as_slice();
    move |rgb| cube_lookup(cube, rgb.map(|c| i32::from(c) * (BASE / 256))).map(|v| sat_u8(v >> 6))
}

fn rgb_to_lab_f32() -> impl Fn([f32; 3]) -> [f32; 3] {
    let cube = CUBES.lab.as_slice();
    move |rgb| {
        let base = BASE as f32;
        let [l, a, b] = cube_lookup(cube, rgb.map(|c| (clip(c) * base).round_ties_even() as i32));
        [
            l as f32 * (100.0 / base),
            a as f32 * (256.0 / base) - 128.0,
            b as f32 * (256.0 / base) - 128.0,
        ]
    }
}

fn lab_to_rgb_f32() -> impl Fn([f32; 3]) -> [f32; 3] {
    let inv_gamma = SPLINES.inv_gamma.as_slice();
    let m: [[f32; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| (XYZ_TO_RGB[i][j] * WHITE[j]) as f32));
    move |[l, a, b]| {
        const TOE: f32 = 16.0 / 116.0;
        let (y, fy);
        if l <= 8.0 {
            y = l * (1.0 / 903.3);
            fy = 7.787 * y + TOE;
        } else {
            fy = (l + 16.0) * (1.0 / 116.0);
            y = fy * fy * fy;
        }
        let inverse = |f: f32| {
            if f <= 6.0 / 29.0 {
                (f - TOE) * (1.0 / 7.787)
            } else {
                f * f * f
            }
        };
        let x = inverse(a * (1.0 / 500.0) + fy);
        let z = inverse(b * (-1.0 / 200.0) + fy);
        encode_srgb(matrix_f32(&m, [x, y, z]), inv_gamma)
    }
}

fn rgb_to_luv_f32() -> impl Fn([f32; 3]) -> [f32; 3] {
    let (gamma, cbrt) = (SPLINES.gamma.as_slice(), SPLINES.cbrt.as_slice());
    let m = RGB_TO_XYZ.map(|row| row.map(|v| v as f32));
    let (un, vn) = luv_white();
    move |rgb| {
        let rgb = rgb.map(|c| spline(gamma, clip(c) * GAMMA_SCALE));
        let [x, y, z] = matrix_f32(&m, rgb);
        let l = spline(cbrt, y * CBRT_SCALE) * 116.0 - 16.0;
        let d = 52.0 / (x + 15.0 * y + 3.0 * z).max(f32::EPSILON);
        [l, l * (x * d - un), l * (2.25 * y * d - vn)]
    }
}

fn luv_to_rgb_f32() -> impl Fn([f32; 3]) -> [f32; 3] {
    let inv_gamma = SPLINES.inv_gamma.as_slice();
    let m = XYZ_TO_RGB.map(|row| row.map(|v| v as f32));
    let (un, vn) = luv_white();
    move |[l, u, v]| {
        let y = if l >= 8.0 {
            let f = (l + 16.0) * (1.0 / 116.0);
            f * f * f
        } else {
            l * (1.0 / 903.296_3)
        };
        let up = 3.0 * (l * un + u);
        let vp = (0.25 / (l * vn + v)).clamp(-0.25, 0.25);
        // X / Y and Z / Y; the common factor Y is applied last.
        let x = 3.0 * up * vp;
        let z = (l * 156.0 - up) * vp - 5.0;
        let rgb = matrix_f32(&m, [x, 1.0, z]).map(|c| c * y);
        encode_srgb(rgb, inv_gamma)
    }
}

/// `u` and `v` denominators for every 8-bit `(L, u)` and `(L, v)`.
struct LuvInverse {
    up: Vec<i32>,
    vp: Vec<i32>,
}

static LUV_INVERSE: LazyLock<LuvInverse> = LazyLock::new(|| {
    let (un, vn) = luv_white();
    let table = |f: &dyn Fn(f32, f32) -> f32| -> Vec<i32> {
        (0..256 * 256)
            .map(|i| f((i / 256 * 100) as f32 / 255.0, (i % 256) as f32).round_ties_even() as i32)
            .collect()
    };
    LuvInverse {
        up: table(&|l, u| {
            let u = u * (U_RANGE.1 - U_RANGE.0) / 255.0 + U_RANGE.0;
            9.0 * (u + l * un) * (BASE / 1024) as f32
        }),
        vp: table(&|l, v| {
            let v = v * (V_RANGE.1 - V_RANGE.0) / 255.0 + V_RANGE.0;
            (0.25 / (v + l * vn)).clamp(-0.25, 0.25) * (BASE * 1024) as f32
        }),
    }
});

fn luv_to_rgb_u8() -> impl Fn([u8; 3]) -> [u8; 3] {
    let (l_to_y, inverse, inv_gamma) = (&*L_TO_Y, &*LUV_INVERSE, INV_GAMMA_U8.as_slice());
    let (up, vp) = (inverse.up.as_slice(), inverse.vp.as_slice());
    let m: [[i32; 3]; 3] =
        XYZ_TO_RGB.map(|row| row.map(|v| (f64::from(1 << LAB_SHIFT) * v).round_ties_even() as i32));
    move |[l, u, v]| {
        const B: i64 = BASE as i64;
        let y = l_to_y[l as usize].0;
        let row = l as usize * 256;
        let up = i64::from(up[row + u as usize]);
        let vp = i64::from(vp[row + v as usize]);
        let xv = up * vp;
        let x = i64::from(y) * (xv / B) / B;
        let vpl = 12 * 13 * 100 * (B / 1024) * vp * i64::from(l);
        let zp = (vpl - xv * (255 / 3)) / B - 5 * 255 * B;
        let zm = (i64::from(y) * zp / B) as i32;
        let z = zm / 256 + zm / 65536;
        let xyz = [(x as i32).clamp(0, 2 * BASE), y, z.clamp(0, 2 * BASE)];
        linear_to_rgb_u8(&m, xyz, inv_gamma)
    }
}
