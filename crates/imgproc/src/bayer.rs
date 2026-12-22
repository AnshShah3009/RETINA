//! Bilinear demosaicing of Bayer mosaics, equal to `cv2.cvtColor` with the
//! `COLOR_Bayer*2BGR` codes.

use crate::Result;
use crate::color_space::{ChannelOrder, red_blue};
use rayon::prelude::*;

/// Colours of the top left 2x2 pixels of a mosaic, in reading order.
///
/// OpenCV's short names describe another corner of the pattern: what is
/// [`BayerPattern::Rggb`] here is `COLOR_BayerBG2BGR` there, with the alias
/// `COLOR_BayerRGGB2BGR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BayerPattern {
    /// Red, green / green, blue.
    Rggb,
    /// Green, red / blue, green.
    Grbg,
    /// Green, blue / red, green.
    Gbrg,
    /// Blue, green / green, red.
    Bggr,
}

/// Sample type of [`demosaic_bilinear`]: `u8` or `u16` (10, 12, 14 and 16-bit
/// sensors).
pub trait BayerSample: Copy + Send + Sync + Default + Into<u32> + private::Narrow {}
impl BayerSample for u8 {}
impl BayerSample for u16 {}

mod private {
    pub trait Narrow {
        /// The value of an average, which always fits.
        fn narrow(v: u32) -> Self;
    }
    impl Narrow for u8 {
        #[inline(always)]
        fn narrow(v: u32) -> u8 {
            v as u8
        }
    }
    impl Narrow for u16 {
        #[inline(always)]
        fn narrow(v: u32) -> u16 {
            v as u16
        }
    }
}

/// Reconstruct interleaved RGB or BGR from a Bayer mosaic by averaging the
/// nearest samples of each missing colour, halves rounded up.
///
/// As in OpenCV, the outermost rows and columns repeat their inner
/// neighbours, and an image with a side of 1 or 2 pixels, which has no inner
/// pixels, comes out black.
///
/// # Errors
///
/// [`cv_core::Error::DimensionMismatch`] if `src` is not `width * height` or
/// `dst` not `width * height * 3` samples long.
///
/// # Example
///
/// ```
/// use cv_imgproc::{BayerPattern, ChannelOrder, demosaic_bilinear};
///
/// // A uniformly orange scene behind an RGGB filter.
/// let mosaic: Vec<u8> = (0..36)
///     .map(|i| match (i / 6 % 2, i % 6 % 2) {
///         (0, 0) => 200,
///         (1, 1) => 20,
///         _ => 100,
///     })
///     .collect();
/// let mut rgb = vec![0u8; 36 * 3];
/// demosaic_bilinear(&mosaic, &mut rgb, 6, 6, BayerPattern::Rggb, ChannelOrder::Rgb)?;
/// assert!(rgb.chunks(3).all(|px| px == [200, 100, 20]));
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn demosaic_bilinear<T: BayerSample>(
    src: &[T],
    dst: &mut [T],
    width: usize,
    height: usize,
    pattern: BayerPattern,
    order: ChannelOrder,
) -> Result<()> {
    let pixels = width.checked_mul(height);
    if pixels != Some(src.len()) || src.len().checked_mul(3) != Some(dst.len()) {
        return Err(cv_core::Error::DimensionMismatch(format!(
            "a {width}x{height} mosaic does not fit {} mosaic and {} colour samples",
            src.len(),
            dst.len()
        )));
    }
    if width <= 2 || height <= 2 {
        dst.fill(T::default());
        return Ok(());
    }
    // Position of the red samples modulo 2.
    let (red_x, red_y) = match pattern {
        BayerPattern::Rggb => (0, 0),
        BayerPattern::Grbg => (1, 0),
        BayerPattern::Gbrg => (0, 1),
        BayerPattern::Bggr => (1, 1),
    };
    let stride = width * 3;
    let (red, blue) = red_blue(order);
    dst.par_chunks_mut(stride)
        .enumerate()
        .skip(1)
        .take(height - 2)
        .for_each(|(y, out)| {
            let row = |y: usize| &src[y * width..][..width];
            let rows = [row(y - 1), row(y), row(y + 1)];
            // The colour that shares this row with green, and the other one.
            let red_row = y % 2 == red_y;
            let (own, other) = if red_row { (red, blue) } else { (blue, red) };
            let own_x = if red_row { red_x } else { 1 - red_x };
            demosaic_row(rows, out, own_x, own, other);
            out.copy_within(3..6, 0);
            out.copy_within(stride - 6..stride - 3, stride - 3);
        });
    dst.copy_within(stride..2 * stride, 0);
    dst.copy_within(
        (height - 2) * stride..(height - 1) * stride,
        (height - 1) * stride,
    );
    Ok(())
}

/// Fill the inner pixels of one row. `own` is the channel sampled in this row
/// at columns of parity `own_x`, `other` the one in the rows above and below.
fn demosaic_row<T: BayerSample>(
    [up, mid, down]: [&[T]; 3],
    out: &mut [T],
    own_x: usize,
    own: usize,
    other: usize,
) {
    let mean2 = |a: T, b: T| T::narrow((a.into() + b.into() + 1) >> 1);
    let mean4 =
        |a: T, b: T, c: T, d: T| T::narrow((a.into() + b.into() + c.into() + d.into() + 2) >> 2);
    let windows = up.windows(3).zip(mid.windows(3)).zip(down.windows(3));
    let pixels = out.as_chunks_mut::<3>().0[1..].iter_mut();
    for (x, (px, ((up, mid), down))) in pixels.zip(windows).enumerate() {
        // `x` counts from the second column.
        if x % 2 != own_x {
            px[own] = mid[1];
            px[1] = mean4(up[1], mid[0], mid[2], down[1]);
            px[other] = mean4(up[0], up[2], down[0], down[2]);
        } else {
            px[own] = mean2(mid[0], mid[2]);
            px[1] = mid[1];
            px[other] = mean2(up[1], down[1]);
        }
    }
}
