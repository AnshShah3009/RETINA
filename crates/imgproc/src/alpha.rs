//! Porter-Duff compositing of images with an alpha channel, and straight to
//! premultiplied alpha and back.
//!
//! The arithmetic follows OpenCV 5's `imgproc/src/alpha_composite.cpp` and the
//! `RGBA2mRGBA` conversions of `color_rgb.simd.hpp` (Apache-2.0), byte for
//! byte.

use crate::Result;
use crate::color_space::{LANES, load_words, store_words};
use fearless_simd::{Level, Simd, dispatch, f32x8, prelude::*, u8x32, u16x16, u32x8};
use rayon::prelude::*;

/// How [`alpha_composite`] combines an overlay with a background: the
/// operators of Porter and Duff.
///
/// The result is `overlay * f + background * g`, with weights that depend on
/// the alpha of the other image: `a` is the overlay's, `b` the background's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AlphaOperator {
    /// Nothing: `f = 0`, `g = 0`.
    Clear,
    /// The overlay alone: `f = 1`, `g = 0`.
    Source,
    /// The background alone: `f = 0`, `g = 1`.
    Dest,
    /// The overlay on top of the background: `f = 1`, `g = 1 - a`.
    #[default]
    Over,
    /// The overlay below the background: `f = 1 - b`, `g = 1`.
    DestOver,
    /// The overlay where the background is: `f = b`, `g = 0`.
    In,
    /// The background where the overlay is: `f = 0`, `g = a`.
    DestIn,
    /// The overlay where the background is not: `f = 1 - b`, `g = 0`.
    Out,
    /// The background where the overlay is not: `f = 0`, `g = 1 - a`.
    DestOut,
    /// The overlay on top, within the background's shape: `f = b`,
    /// `g = 1 - a`.
    Atop,
    /// The background on top, within the overlay's shape: `f = 1 - b`,
    /// `g = a`.
    DestAtop,
    /// Where only one of them is: `f = 1 - b`, `g = 1 - a`.
    Xor,
    /// The sum, saturated: `f = 1`, `g = 1`.
    Plus,
}

/// The weight `(alpha & mask) ^ flip` of a pixel, 255 for one.
#[derive(Clone, Copy)]
struct Weight {
    mask: u8,
    flip: u8,
}

impl AlphaOperator {
    /// The weights of the overlay and of the background.
    fn weights(self) -> [Weight; 2] {
        const ZERO: Weight = Weight { mask: 0, flip: 0 };
        const ONE: Weight = Weight { mask: 0, flip: 255 };
        const ALPHA: Weight = Weight { mask: 255, flip: 0 };
        const REST: Weight = Weight {
            mask: 255,
            flip: 255,
        };
        match self {
            Self::Clear => [ZERO, ZERO],
            Self::Source => [ONE, ZERO],
            Self::Dest => [ZERO, ONE],
            Self::Over => [ONE, REST],
            Self::DestOver => [REST, ONE],
            Self::In => [ALPHA, ZERO],
            Self::DestIn => [ZERO, ALPHA],
            Self::Out => [REST, ZERO],
            Self::DestOut => [ZERO, REST],
            Self::Atop => [ALPHA, REST],
            Self::DestAtop => [REST, ALPHA],
            Self::Xor => [REST, REST],
            Self::Plus => [ONE, ONE],
        }
    }
}

/// Composite an RGBA image with a background, as `cv2.alphaComposite` does.
///
/// `overlay` has four channels, alpha last; the order of the colours does not
/// matter as long as both images have the same. `background` has the same
/// number of pixels with four channels, or with three when it is opaque. `dst`
/// has the size of `background`.
///
/// With `premultiplied` false the colours are straight, as image files store
/// them, and so is the result. With `premultiplied` true the colours of all
/// images are already multiplied by their alpha ([`premultiply_alpha`]), which
/// saves the conversions.
///
/// Without an alpha channel in `dst` the premultiplied colour is stored: what
/// an operator leaves transparent, such as [`AlphaOperator::Clear`] or
/// [`AlphaOperator::DestOut`], gets black.
///
/// # Errors
///
/// [`cv_core::Error::DimensionMismatch`] unless the buffers hold the same
/// number of pixels as described.
///
/// # Example
///
/// Draw a half transparent red pixel and a transparent one on a white picture:
///
/// ```
/// use cv_imgproc::{AlphaOperator, alpha_composite};
///
/// let overlay = [255, 0, 0, 128, 9, 9, 9, 0];
/// let mut dst = [0u8; 6];
/// alpha_composite(&overlay, &[255; 6], &mut dst, AlphaOperator::Over, false)?;
/// assert_eq!(dst, [255, 127, 127, 255, 255, 255]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn alpha_composite(
    overlay: &[u8],
    background: &[u8],
    dst: &mut [u8],
    operator: AlphaOperator,
    premultiplied: bool,
) -> Result<()> {
    let pixels = overlay.len() / 4;
    let of_channels = |n: usize| background.len() == pixels * n;
    if !overlay.len().is_multiple_of(4)
        || background.len() != dst.len()
        || !(of_channels(3) || of_channels(4))
    {
        return Err(cv_core::Error::DimensionMismatch(format!(
            "cannot composite {} samples of 4 channels with {} into {}",
            overlay.len(),
            background.len(),
            dst.len()
        )));
    }
    let weights = operator.weights();
    if of_channels(4) {
        composite::<4>(overlay, background, dst, weights, !premultiplied);
    } else {
        composite::<3>(overlay, background, dst, weights, !premultiplied);
    }
    Ok(())
}

/// Multiply the colours of interleaved RGBA or BGRA pixels by their alpha, in
/// place (`COLOR_RGBA2mRGBA`).
///
/// # Errors
///
/// [`cv_core::Error::DimensionMismatch`] unless the length is a multiple of 4.
///
/// # Example
///
/// ```
/// let mut pixels = [200, 100, 0, 128];
/// cv_imgproc::premultiply_alpha(&mut pixels)?;
/// assert_eq!(pixels, [100, 50, 0, 128]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn premultiply_alpha(pixels: &mut [u8]) -> Result<()> {
    convert_in_place(pixels, true)
}

/// Divide the colours of interleaved RGBA or BGRA pixels by their alpha, in
/// place (`COLOR_mRGBA2RGBA`). Transparent pixels become black, and colours
/// above their alpha are cut off at 255.
///
/// # Errors
///
/// [`cv_core::Error::DimensionMismatch`] unless the length is a multiple of 4.
///
/// # Example
///
/// ```
/// let mut pixels = [100, 50, 0, 128, 10, 20, 30, 0];
/// cv_imgproc::unpremultiply_alpha(&mut pixels)?;
/// assert_eq!(pixels, [199, 100, 0, 128, 0, 0, 0, 0]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn unpremultiply_alpha(pixels: &mut [u8]) -> Result<()> {
    convert_in_place(pixels, false)
}

/// Pixels a thread converts at a time.
const CHUNK: usize = 1 << 14;

/// [`LANES`] pixels of `C` channels in a vector of four, an alpha of 255
/// added.
trait Pixels: Sized {
    fn load<S: Simd>(&self, simd: S) -> u8x32<S>;
    fn store<S: Simd>(&mut self, v: u8x32<S>);
}

impl Pixels for [[u8; 4]; LANES] {
    #[inline(always)]
    fn load<S: Simd>(&self, simd: S) -> u8x32<S> {
        u8x32::from_slice(simd, self.as_flattened())
    }

    #[inline(always)]
    fn store<S: Simd>(&mut self, v: u8x32<S>) {
        v.store_slice(self.as_flattened_mut());
    }
}

impl Pixels for [[u8; 3]; LANES] {
    #[inline(always)]
    fn load<S: Simd>(&self, simd: S) -> u8x32<S> {
        (load_words(simd, self) | 0xff00_0000).to_bytes()
    }

    #[inline(always)]
    fn store<S: Simd>(&mut self, v: u8x32<S>) {
        store_words(v.simd, u32x8::from_bytes(v), self);
    }
}

fn composite<const C: usize>(
    overlay: &[u8],
    background: &[u8],
    dst: &mut [u8],
    weights: [Weight; 2],
    straight: bool,
) where
    [[u8; C]; LANES]: Pixels,
{
    dst.par_chunks_mut(CHUNK * C)
        .zip(overlay.par_chunks(CHUNK * 4))
        .zip(background.par_chunks(CHUNK * C))
        .for_each(|((dst, over), back)| {
            let (dst, dst_rest) = dst.as_chunks_mut::<C>().0.as_chunks_mut::<LANES>();
            let (over, over_rest) = over.as_chunks::<4>().0.as_chunks::<LANES>();
            let (back, back_rest) = back.as_chunks::<C>().0.as_chunks::<LANES>();
            // The end of the buffer, filled up with zeros.
            let mut over_end = [[0; 4]; LANES];
            let mut back_end = [[0; C]; LANES];
            let mut dst_end = [[0; C]; LANES];
            over_end[..over_rest.len()].copy_from_slice(over_rest);
            back_end[..back_rest.len()].copy_from_slice(back_rest);
            dispatch!(Level::new(), simd => {
                for ((dst, over), back) in dst.iter_mut().zip(over).zip(back) {
                    dst.store(block(over.load(simd), back.load(simd), weights, straight, C));
                }
                let (over, back) = (over_end.load(simd), back_end.load(simd));
                dst_end.store(block(over, back, weights, straight, C));
            });
            dst_rest.copy_from_slice(&dst_end[..dst_rest.len()]);
        });
}

fn convert_in_place(pixels: &mut [u8], premultiplied: bool) -> Result<()> {
    if !pixels.len().is_multiple_of(4) {
        return Err(cv_core::Error::DimensionMismatch(format!(
            "{} samples are no pixels of 4 channels",
            pixels.len()
        )));
    }
    pixels.par_chunks_mut(CHUNK * 4).for_each(|pixels| {
        let (blocks, rest) = pixels.as_chunks_mut::<4>().0.as_chunks_mut::<LANES>();
        let mut end = [[0; 4]; LANES];
        end[..rest.len()].copy_from_slice(rest);
        dispatch!(Level::new(), simd => {
            for block in blocks.iter_mut().chain([&mut end]) {
                let v = block.load(simd);
                block.store(if premultiplied { premultiply(v) } else { unpremultiply(v) });
            }
        });
        rest.copy_from_slice(&end[..rest.len()]);
    });
    Ok(())
}

/// Composites [`LANES`] pixels of four channels. A background of three
/// `channels` was loaded with an alpha of 255, and its result stays
/// premultiplied.
#[inline(always)]
fn block<S: Simd>(
    mut over: u8x32<S>,
    mut back: u8x32<S>,
    [f, g]: [Weight; 2],
    straight: bool,
    channels: usize,
) -> u8x32<S> {
    if straight {
        over = premultiply(over);
        if channels == 4 {
            back = premultiply(back);
        }
    }
    let f = (alpha(back) & f.mask) ^ f.flip;
    let g = (alpha(over) & g.mask) ^ g.flip;
    let (over_low, over_high) = weigh(over, f);
    let (back_low, back_high) = weigh(back, g);
    let sum = (over_low + back_low).saturating_narrow(over_high + back_high);
    if straight && channels == 4 {
        unpremultiply(sum)
    } else {
        sum
    }
}

/// The alpha of every pixel in all of its channels.
#[inline(always)]
fn alpha<S: Simd>(v: u8x32<S>) -> u8x32<S> {
    #[rustfmt::skip]
    const ALPHA: [u8; 32] = [
        3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15,
        3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15,
    ];
    v.swizzle_dyn_within_blocks(u8x32::load_array_ref(v.simd, &ALPHA))
}

/// `(v * weight + 128) / 255` for every byte.
#[inline(always)]
fn weigh<S: Simd>(v: u8x32<S>, weight: u8x32<S>) -> (u16x16<S>, u16x16<S>) {
    let (low, high) = v.widening_mul(weight);
    let (low, high) = (low + 128, high + 128);
    ((low + (low >> 8) + 1) >> 8, (high + (high >> 8) + 1) >> 8)
}

/// Set in the alpha of every pixel.
#[inline(always)]
fn alpha_bytes<S: Simd>(simd: S) -> u8x32<S> {
    u32x8::splat(simd, 0xff00_0000).to_bytes()
}

#[inline(always)]
fn premultiply<S: Simd>(v: u8x32<S>) -> u8x32<S> {
    // Alpha itself has the weight one.
    let (low, high) = weigh(v, alpha(v) | alpha_bytes(v.simd));
    low.narrow(high)
}

/// `(v * 255 + alpha / 2) / alpha`, and 0 where alpha is. The numerator is
/// below 2^16, so the `f32` quotient never rounds up to the next integer.
#[inline(always)]
fn unpremultiply<S: Simd>(v: u8x32<S>) -> u8x32<S> {
    let words = u32x8::from_bytes(v);
    let alpha = words >> 24;
    let divisor: f32x8<S> = alpha.max(1).to_float();
    let half = alpha >> 1;
    let seen = !alpha.simd_eq(0);
    let mut out = words & 0xff00_0000;
    for shift in [0, 8, 16] {
        let colour = ((words >> shift) & 0xff) * 255 + half;
        let quotient = (colour.to_float::<f32x8<S>>() / divisor).min(255.0);
        out |= seen.select(quotient.to_int::<u32x8<S>>(), u32x8::splat(v.simd, 0)) << shift;
    }
    out.to_bytes()
}
