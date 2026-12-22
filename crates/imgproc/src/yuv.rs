//! 8-bit video-range YUV frames (NV12, NV21, I420, YV12, YUYV, UYVY, YVYU) to
//! and from RGB/BGR, with the bytes `cv2.cvtColor` produces.
//!
//! This is what cameras and video decoders deliver: BT.601 with luma in
//! `16..=235` and chroma in `16..=240`. The fixed-point constants are those of
//! OpenCV 4.13's `color_yuv.simd.hpp` (Apache-2.0).

use crate::Result;
use crate::color_space::{ChannelOrder, red_blue, store_bytes};
use rayon::prelude::*;
use wide::i32x8;

/// Layout of a 4:2:0 frame: a full-size luma plane, then chroma at half the
/// width and half the height, `width * height * 3 / 2` bytes together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Yuv420Layout {
    /// One chroma plane of `U V` pairs, the usual output of hardware decoders.
    Nv12,
    /// One chroma plane of `V U` pairs, the Android camera default.
    Nv21,
    /// The U plane, then the V plane (also called IYUV or yuv420p).
    I420,
    /// The V plane, then the U plane.
    Yv12,
}

/// Byte order of a 4:2:2 frame: four bytes for every two pixels,
/// `width * height * 2` bytes together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Yuv422Layout {
    /// `Y0 U Y1 V` (also called YUY2), the usual output of webcams.
    Yuyv,
    /// `U Y0 V Y1`.
    Uyvy,
    /// `Y0 V Y1 U`.
    Yvyu,
}

impl Yuv422Layout {
    /// Offsets of the first luma byte, U and V in a group of four.
    fn offsets(self) -> (usize, usize, usize) {
        match self {
            Yuv422Layout::Yuyv => (0, 1, 3),
            Yuv422Layout::Uyvy => (1, 0, 2),
            Yuv422Layout::Yvyu => (0, 3, 1),
        }
    }
}

/// Decode a 4:2:0 frame to interleaved RGB or BGR
/// (`COLOR_YUV2RGB_NV12` and its relatives).
///
/// `src` holds the planes one after the other without padding between rows.
///
/// # Errors
///
/// [`cv_core::Error::DimensionMismatch`] if `width` or `height` is odd, or if
/// `src` is not `width * height * 3 / 2` or `dst` not `width * height * 3`
/// bytes long.
///
/// # Example
///
/// ```
/// use cv_imgproc::{ChannelOrder, Yuv420Layout, yuv420_to_rgb};
///
/// // A 2x2 red frame: four luma bytes, then one U V pair.
/// let nv12 = [81, 81, 81, 81, 90, 240];
/// let mut rgb = [0u8; 12];
/// yuv420_to_rgb(&nv12, &mut rgb, 2, 2, Yuv420Layout::Nv12, ChannelOrder::Rgb)?;
/// assert_eq!(rgb[..3], [254, 0, 0]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn yuv420_to_rgb(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    layout: Yuv420Layout,
    order: ChannelOrder,
) -> Result<()> {
    check_frame(width, height, true, src.len(), dst.len(), (3, 2))?;
    if src.is_empty() {
        return Ok(());
    }
    let (luma, chroma) = src.split_at(width * height);
    let half = width / 2;
    let (first, second) = chroma.split_at(chroma.len() / 2);
    dst.par_chunks_mut(width * 3 * 2)
        .zip(luma.par_chunks(width * 2))
        .enumerate()
        .for_each_init(
            || (vec![0u8; half], vec![0u8; half]),
            |(u_buf, v_buf), (row, (dst, luma))| {
                let mut split_pairs = |u_at: usize| {
                    let pairs = chroma[row * width..][..width].as_chunks::<2>().0;
                    for ((u, v), pair) in u_buf.iter_mut().zip(v_buf.iter_mut()).zip(pairs) {
                        *u = pair[u_at];
                        *v = pair[1 - u_at];
                    }
                };
                let plane_row = row * half..(row + 1) * half;
                let (u, v): (&[u8], &[u8]) = match layout {
                    Yuv420Layout::Nv12 => {
                        split_pairs(0);
                        (u_buf, v_buf)
                    }
                    Yuv420Layout::Nv21 => {
                        split_pairs(1);
                        (u_buf, v_buf)
                    }
                    Yuv420Layout::I420 => (&first[plane_row.clone()], &second[plane_row]),
                    Yuv420Layout::Yv12 => (&second[plane_row.clone()], &first[plane_row]),
                };
                for (dst, luma) in dst.chunks_mut(width * 3).zip(luma.chunks(width)) {
                    decode_row(luma, u, v, dst, order);
                }
            },
        );
    Ok(())
}

/// Encode interleaved RGB or BGR as a 4:2:0 frame (`COLOR_RGB2YUV_I420`,
/// `COLOR_RGB2YUV_YV12`, and the NV12 and NV21 orders of the same samples).
///
/// As in OpenCV, the chroma of each 2x2 block is that of its top left pixel,
/// not an average.
///
/// # Errors
///
/// [`cv_core::Error::DimensionMismatch`] if `width` or `height` is odd, or if
/// `src` is not `width * height * 3` or `dst` not `width * height * 3 / 2`
/// bytes long.
///
/// # Example
///
/// ```
/// use cv_imgproc::{ChannelOrder, Yuv420Layout, rgb_to_yuv420};
///
/// let red = [255u8, 0, 0].repeat(4);
/// let mut i420 = [0u8; 6];
/// rgb_to_yuv420(&red, &mut i420, 2, 2, Yuv420Layout::I420, ChannelOrder::Rgb)?;
/// assert_eq!(i420, [82, 82, 82, 82, 90, 240]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn rgb_to_yuv420(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    layout: Yuv420Layout,
    order: ChannelOrder,
) -> Result<()> {
    check_frame(width, height, true, dst.len(), src.len(), (3, 2))?;
    if src.is_empty() {
        return Ok(());
    }
    let (r, b) = red_blue(order);
    let (luma, chroma) = dst.split_at_mut(width * height);
    luma.par_chunks_mut(width)
        .zip(src.par_chunks(width * 3))
        .for_each(|(luma, src)| {
            for (y, px) in luma.iter_mut().zip(src.as_chunks::<3>().0) {
                *y = encode_luma(px[r], px[1], px[b]);
            }
        });
    let top_left = |row: usize| {
        src[row * 2 * width * 3..][..width * 3]
            .chunks_exact(6)
            .map(move |px| encode_chroma(px[r], px[1], px[b]))
    };
    let half = width / 2;
    let pairs = |chroma: &mut [u8], first: usize| {
        chroma
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(row, out)| {
                for (pair, uv) in out.as_chunks_mut::<2>().0.iter_mut().zip(top_left(row)) {
                    *pair = [uv[first], uv[1 - first]];
                }
            });
    };
    let planes = |chroma: &mut [u8], first: usize| {
        let (one, two) = chroma.split_at_mut(half * (height / 2));
        one.par_chunks_mut(half)
            .zip(two.par_chunks_mut(half))
            .enumerate()
            .for_each(|(row, (one, two))| {
                for ((one, two), uv) in one.iter_mut().zip(two).zip(top_left(row)) {
                    *one = uv[first];
                    *two = uv[1 - first];
                }
            });
    };
    match layout {
        Yuv420Layout::Nv12 => pairs(chroma, 0),
        Yuv420Layout::Nv21 => pairs(chroma, 1),
        Yuv420Layout::I420 => planes(chroma, 0),
        Yuv420Layout::Yv12 => planes(chroma, 1),
    }
    Ok(())
}

/// Decode a 4:2:2 frame to interleaved RGB or BGR (`COLOR_YUV2RGB_YUYV` and
/// its relatives).
///
/// # Errors
///
/// [`cv_core::Error::DimensionMismatch`] if `width` is odd, or if `src` is not
/// `width * height * 2` or `dst` not `width * height * 3` bytes long.
///
/// # Example
///
/// ```
/// use cv_imgproc::{ChannelOrder, Yuv422Layout, yuv422_to_rgb};
///
/// let yuyv = [235, 128, 16, 128];
/// let mut rgb = [0u8; 6];
/// yuv422_to_rgb(&yuyv, &mut rgb, 2, 1, Yuv422Layout::Yuyv, ChannelOrder::Rgb)?;
/// assert_eq!(rgb, [255, 255, 255, 0, 0, 0]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn yuv422_to_rgb(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    layout: Yuv422Layout,
    order: ChannelOrder,
) -> Result<()> {
    check_frame(width, height, false, src.len(), dst.len(), (2, 1))?;
    if src.is_empty() {
        return Ok(());
    }
    let (y, u, v) = layout.offsets();
    dst.par_chunks_mut(width * 3)
        .zip(src.par_chunks(width * 2))
        .for_each_init(
            || (vec![0u8; width], vec![0u8; width / 2], vec![0u8; width / 2]),
            |(y_buf, u_buf, v_buf), (dst, src)| {
                let lumas = y_buf.as_chunks_mut::<2>().0;
                let chromas = u_buf.iter_mut().zip(v_buf.iter_mut());
                for ((group, luma), chroma) in src.as_chunks::<4>().0.iter().zip(lumas).zip(chromas)
                {
                    *luma = [group[y], group[y + 2]];
                    *chroma.0 = group[u];
                    *chroma.1 = group[v];
                }
                decode_row(y_buf, u_buf, v_buf, dst, order);
            },
        );
    Ok(())
}

/// Encode interleaved RGB or BGR as a 4:2:2 frame (`COLOR_RGB2YUV_YUYV` and
/// its relatives). The chroma of two pixels is averaged.
///
/// # Errors
///
/// [`cv_core::Error::DimensionMismatch`] if `width` is odd, or if `src` is not
/// `width * height * 3` or `dst` not `width * height * 2` bytes long.
///
/// # Example
///
/// ```
/// use cv_imgproc::{ChannelOrder, Yuv422Layout, rgb_to_yuv422};
///
/// let mut yuyv = [0u8; 4];
/// let white_black = [255, 255, 255, 0, 0, 0];
/// rgb_to_yuv422(&white_black, &mut yuyv, 2, 1, Yuv422Layout::Yuyv, ChannelOrder::Rgb)?;
/// assert_eq!(yuyv, [235, 128, 16, 128]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn rgb_to_yuv422(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    layout: Yuv422Layout,
    order: ChannelOrder,
) -> Result<()> {
    check_frame(width, height, false, dst.len(), src.len(), (2, 1))?;
    if src.is_empty() {
        return Ok(());
    }
    let (r, b) = red_blue(order);
    let (y, u, v) = layout.offsets();
    dst.par_chunks_mut(width * 2)
        .zip(src.par_chunks(width * 3))
        .for_each(|(dst, src)| {
            let groups = dst.as_chunks_mut::<4>().0.iter_mut();
            for (group, px) in groups.zip(src.as_chunks::<6>().0) {
                let first = [px[r], px[1], px[b]].map(i32::from);
                let second = [px[r + 3], px[4], px[b + 3]].map(i32::from);
                // 14-bit weights; chroma weights are halved for the sum of
                // two pixels.
                let round = |v: i32| (v + (1 << 13)) >> 14;
                let luma =
                    |[r, g, b]: [i32; 3]| round(4211 * r + 8258 * g + 1606 * b + (16 << 14)) as u8;
                group[y] = luma(first);
                group[y + 2] = luma(second);
                let (r, g, b) = (
                    first[0] + second[0],
                    first[1] + second[1],
                    first[2] + second[2],
                );
                let chroma = |v: i32| round(v + (128 << 14)).clamp(0, 255) as u8;
                group[u] = chroma(-1212 * r - 2384 * g + 3596 * b);
                group[v] = chroma(3596 * r - 3015 * g - 582 * b);
            }
        });
    Ok(())
}

/// Check the sides are even where chroma is subsampled and the buffers hold
/// `yuv.0 / yuv.1` and 3 bytes per pixel.
fn check_frame(
    width: usize,
    height: usize,
    even_height: bool,
    yuv_len: usize,
    rgb_len: usize,
    yuv: (usize, usize),
) -> Result<()> {
    if !width.is_multiple_of(2) || (even_height && !height.is_multiple_of(2)) {
        return Err(cv_core::Error::DimensionMismatch(format!(
            "subsampled chroma needs an even size, got {width}x{height}"
        )));
    }
    let rgb = width.checked_mul(height).and_then(|n| n.checked_mul(3));
    if rgb != Some(rgb_len) || rgb_len / 3 * yuv.0 / yuv.1 != yuv_len {
        return Err(cv_core::Error::DimensionMismatch(format!(
            "a {width}x{height} frame does not fit {yuv_len} YUV and {rgb_len} RGB bytes"
        )));
    }
    Ok(())
}

/// Bits of the 4:2:0 encoder and of the decoder.
const SHIFT: i32 = 20;
const ROUND: i32 = 1 << (SHIFT - 1);

/// One row of luma with half as many U and V samples to RGB.
fn decode_row(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8], order: ChannelOrder) {
    let (r, b) = red_blue(order);
    let block = |y: &[u8; 8], u: &[u8; 4], v: &[u8; 4], dst: &mut [[u8; 3]; 8]| {
        // Scalar products: baseline x86-64 has no vector multiply for i32.
        let twice = |f: &dyn Fn(i32, i32) -> i32| {
            let c: [i32; 4] =
                std::array::from_fn(|i| f(i32::from(u[i]) - 128, i32::from(v[i]) - 128));
            i32x8::from([c[0], c[0], c[1], c[1], c[2], c[2], c[3], c[3]])
        };
        let y = i32x8::from(y.map(|y| (i32::from(y) - 16).max(0) * 1_220_542 + ROUND));
        let red = store_bytes((y + twice(&|_, v| 1_673_527 * v)) >> SHIFT);
        let green = store_bytes((y + twice(&|u, v| -852_492 * v - 409_993 * u)) >> SHIFT);
        let blue = store_bytes((y + twice(&|u, _| 2_116_026 * u)) >> SHIFT);
        for (i, px) in dst.iter_mut().enumerate() {
            px[r] = red[i];
            px[1] = green[i];
            px[b] = blue[i];
        }
    };
    let (y, y_rest) = y.as_chunks::<8>();
    let (u, u_rest) = u.as_chunks::<4>();
    let (v, v_rest) = v.as_chunks::<4>();
    let (dst, dst_rest) = dst.as_chunks_mut::<3>().0.as_chunks_mut::<8>();
    for (((y, u), v), dst) in y.iter().zip(u).zip(v).zip(dst) {
        block(y, u, v, dst);
    }
    if !y_rest.is_empty() {
        let (mut y, mut u, mut v, mut out) = ([0; 8], [0; 4], [0; 4], [[0; 3]; 8]);
        y[..y_rest.len()].copy_from_slice(y_rest);
        u[..u_rest.len()].copy_from_slice(u_rest);
        v[..v_rest.len()].copy_from_slice(v_rest);
        block(&y, &u, &v, &mut out);
        dst_rest.copy_from_slice(&out[..y_rest.len()]);
    }
}

#[inline(always)]
fn encode_luma(r: u8, g: u8, b: u8) -> u8 {
    let (r, g, b) = (i32::from(r), i32::from(g), i32::from(b));
    // At most 235, so nothing saturates.
    ((269_484 * r + 528_482 * g + 102_760 * b + ROUND + (16 << SHIFT)) >> SHIFT) as u8
}

/// `[U, V]`.
#[inline(always)]
fn encode_chroma(r: u8, g: u8, b: u8) -> [u8; 2] {
    let (r, g, b) = (i32::from(r), i32::from(g), i32::from(b));
    let finish = |v: i32| ((v + ROUND + (128 << SHIFT)) >> SHIFT).clamp(0, 255) as u8;
    [
        finish(-155_188 * r - 305_135 * g + 460_324 * b),
        finish(460_324 * r - 385_875 * g - 74_448 * b),
    ]
}
