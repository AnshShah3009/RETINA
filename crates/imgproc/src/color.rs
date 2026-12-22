use crate::color_space::load_words;
use fearless_simd::{Level, dispatch, i16x16, prelude::*, u32x8};
use image::{GrayImage, RgbImage};
use rayon::ThreadPool;
use rayon::prelude::*;

pub fn convert_gray_to_rgb(gray: &GrayImage) -> RgbImage {
    convert_gray_to_rgb_in_pool(gray, None)
}

pub fn convert_gray_to_rgb_in_pool(gray: &GrayImage, pool: Option<&ThreadPool>) -> RgbImage {
    let run = || {
        let (w, h) = gray.dimensions();
        let count = (w * h) as usize;
        let mut rgb_data = vec![0u8; count * 3];
        let gray_data = gray.as_raw();

        rgb_data
            .par_chunks_mut(3)
            .zip(gray_data.par_iter())
            .for_each(|(rgb_pixel, &g)| {
                rgb_pixel[0] = g;
                rgb_pixel[1] = g;
                rgb_pixel[2] = g;
            });

        RgbImage::from_raw(w, h, rgb_data).unwrap()
    };

    if let Some(p) = pool {
        p.install(run)
    } else {
        run()
    }
}

/// OpenCV's 8-bit colour-to-grey weights: `0.299`, `0.587`, `0.114` in 15-bit
/// fixed point (`cvtColor` `RGB2GRAY` / `BGR2GRAY` for `CV_8U`).
const R2Y: u32 = 9798;
const G2Y: u32 = 19235;
const B2Y: u32 = 3735;
const GRAY_SHIFT: u32 = 15;

#[inline(always)]
fn gray_fixed(weights: [u32; 3], pixel: [u8; 3]) -> u8 {
    // At most 255 * 32768 + 2^14 before the shift, so u32 cannot overflow and
    // the result is at most 255.
    let [a, b, c] = pixel.map(u32::from);
    let sum = a * weights[0] + b * weights[1] + c * weights[2];
    ((sum + (1 << (GRAY_SHIFT - 1))) >> GRAY_SHIFT) as u8
}

/// Interleaved RGB `u8` to grey, exactly `cv2.cvtColor(.., COLOR_RGB2GRAY)`:
/// `(9798 R + 19235 G + 3735 B + 2^14) >> 15`.
///
/// OpenCV 4.13 uses these 15-bit weights; on all 2^24 colours this matches it
/// with no mismatch. The f32 `0.299 R + 0.587 G + 0.114 B` with half-away
/// rounding that `convert_rgb_to_gray` used before was one grey level off on
/// 21,247 of them (0.127%). See `tests/rgb_to_gray_opencv_parity.rs`.
///
/// # Panics
///
/// If `rgb.len() != 3 * gray.len()`.
pub fn rgb_to_gray_u8(rgb: &[u8], gray: &mut [u8]) {
    assert_eq!(rgb.len(), gray.len() * 3, "rgb_to_gray_u8: length mismatch");
    to_gray_u8(rgb, gray, [R2Y, G2Y, B2Y]);
}

/// Grey from pixels whose channels have the given 15-bit weights.
fn to_gray_u8(pixels: &[u8], gray: &mut [u8], weights: [u32; 3]) {
    let [a, b, c] = weights;
    // Pairs of 16-bit factors. The last one adds half of 2^15 for rounding.
    let first = a | b << 16;
    let last = c | 1 << (GRAY_SHIFT - 1) << 16;
    dispatch!(Level::new(), simd => {
        let first = u32x8::splat(simd, first).bitcast::<i16x16<_>>();
        let last = u32x8::splat(simd, last).bitcast::<i16x16<_>>();
        let (blocks, rest) = pixels.as_chunks::<3>().0.as_chunks::<32>();
        let (outs, out_rest) = gray.as_chunks_mut::<32>();
        for (out, block) in outs.iter_mut().zip(blocks) {
            let mut sums = [u32x8::splat(simd, 0); 4];
            for (sum, pixels) in sums.iter_mut().zip(block.as_chunks().0) {
                let words = load_words(simd, pixels);
                let ab = (words & 0xff) | ((words & 0xff00) << 8);
                let c = ((words >> 16) & 0xff) | (1 << 16);
                let ab = ab.bitcast::<i16x16<_>>().pairwise_dot_product(first);
                let c = c.bitcast::<i16x16<_>>().pairwise_dot_product(last);
                *sum = (ab + c).cast_unsigned() >> GRAY_SHIFT;
            }
            let [a, b, c, d] = sums;
            a.narrow(b).narrow(c.narrow(d)).store_array(out);
        }
        for (out, &[x, y, z]) in out_rest.iter_mut().zip(rest) {
            *out = gray_fixed(weights, [x, y, z]);
        }
    });
}

/// Interleaved BGR `u8` to grey, exactly `cv2.cvtColor(.., COLOR_BGR2GRAY)`
/// (the weights of [`rgb_to_gray_u8`] with the channel order swapped).
///
/// # Panics
///
/// If `bgr.len() != 3 * gray.len()`.
pub fn bgr_to_gray_u8(bgr: &[u8], gray: &mut [u8]) {
    assert_eq!(bgr.len(), gray.len() * 3, "bgr_to_gray_u8: length mismatch");
    to_gray_u8(bgr, gray, [B2Y, G2Y, R2Y]);
}

/// RGB to grey with OpenCV's 8-bit weights; see [`rgb_to_gray_u8`].
pub fn convert_rgb_to_gray(rgb: &RgbImage) -> GrayImage {
    convert_rgb_to_gray_in_pool(rgb, None)
}

pub fn convert_rgb_to_gray_in_pool(rgb: &RgbImage, pool: Option<&ThreadPool>) -> GrayImage {
    let run = || {
        let (w, h) = rgb.dimensions();
        let count = (w * h) as usize;
        let mut gray_data = vec![0u8; count];
        let rgb_data = rgb.as_raw();

        gray_data
            .par_chunks_mut(4096)
            .zip(rgb_data.par_chunks(4096 * 3))
            .for_each(|(g_chunk, rgb_chunk)| {
                rgb_to_gray_u8(rgb_chunk, g_chunk);
            });

        GrayImage::from_raw(w, h, gray_data).unwrap()
    };

    if let Some(p) = pool {
        p.install(run)
    } else {
        run()
    }
}

pub fn to_gray(img: &RgbImage) -> GrayImage {
    convert_rgb_to_gray(img)
}

pub fn to_rgb(img: &GrayImage) -> RgbImage {
    convert_gray_to_rgb(img)
}

/// Add an alpha channel to interleaved RGB or BGR pixels (`COLOR_RGB2RGBA`,
/// where OpenCV uses the opaque `alpha`: 255 for `u8`, 1 for `f32`).
///
/// # Errors
///
/// [`cv_core::Error::DimensionMismatch`] unless `src` has 3 and `dst` 4
/// samples per pixel for the same number of pixels.
///
/// # Example
///
/// ```
/// let mut rgba = [0u8; 8];
/// cv_imgproc::add_alpha(&[1, 2, 3, 4, 5, 6], &mut rgba, 255)?;
/// assert_eq!(rgba, [1, 2, 3, 255, 4, 5, 6, 255]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn add_alpha<T: Copy + Send + Sync>(src: &[T], dst: &mut [T], alpha: T) -> crate::Result<()> {
    check_alpha_lengths(src.len(), dst.len())?;
    dst.par_chunks_mut(4096 * 4)
        .zip(src.par_chunks(4096 * 3))
        .for_each(|(dst, src)| {
            for (d, s) in dst.as_chunks_mut().0.iter_mut().zip(src.as_chunks().0) {
                let &[r, g, b] = s;
                *d = [r, g, b, alpha];
            }
        });
    Ok(())
}

/// Remove the alpha channel from interleaved RGBA or BGRA pixels
/// (`COLOR_RGBA2RGB`). Colours are copied, not blended.
///
/// # Errors
///
/// [`cv_core::Error::DimensionMismatch`] unless `src` has 4 and `dst` 3
/// samples per pixel for the same number of pixels.
///
/// # Example
///
/// ```
/// let mut rgb = [0u8; 6];
/// cv_imgproc::drop_alpha(&[1, 2, 3, 0, 4, 5, 6, 255], &mut rgb)?;
/// assert_eq!(rgb, [1, 2, 3, 4, 5, 6]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn drop_alpha<T: Copy + Send + Sync>(src: &[T], dst: &mut [T]) -> crate::Result<()> {
    check_alpha_lengths(dst.len(), src.len())?;
    dst.par_chunks_mut(4096 * 3)
        .zip(src.par_chunks(4096 * 4))
        .for_each(|(dst, src)| {
            for (d, s) in dst.as_chunks_mut().0.iter_mut().zip(src.as_chunks().0) {
                let &[r, g, b, _] = s;
                *d = [r, g, b];
            }
        });
    Ok(())
}

/// Exchange the red and blue channels in place: RGB to BGR and back, or RGBA
/// to BGRA with `channels` 4.
///
/// # Errors
///
/// [`cv_core::Error::DimensionMismatch`] unless `channels` is 3 or 4 and
/// divides the length of `pixels`.
///
/// # Example
///
/// ```
/// let mut pixels = [1u8, 2, 3, 4, 5, 6];
/// cv_imgproc::swap_red_blue(&mut pixels, 3)?;
/// assert_eq!(pixels, [3, 2, 1, 6, 5, 4]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn swap_red_blue<T: Send>(pixels: &mut [T], channels: usize) -> crate::Result<()> {
    if !matches!(channels, 3 | 4) || !pixels.len().is_multiple_of(channels) {
        return Err(cv_core::Error::DimensionMismatch(format!(
            "cannot swap red and blue of {} samples in {channels} channels",
            pixels.len()
        )));
    }
    pixels.par_chunks_mut(4096 * channels).for_each(|chunk| {
        for px in chunk.chunks_exact_mut(channels) {
            px.swap(0, 2);
        }
    });
    Ok(())
}

fn check_alpha_lengths(colour: usize, with_alpha: usize) -> crate::Result<()> {
    if colour.is_multiple_of(3) && with_alpha.is_multiple_of(4) && colour / 3 == with_alpha / 4 {
        return Ok(());
    }
    Err(cv_core::Error::DimensionMismatch(format!(
        "{colour} samples of 3 channels and {with_alpha} of 4 are not the same number of pixels"
    )))
}

pub fn adjust_brightness(src: &GrayImage, factor: f32) -> GrayImage {
    adjust_brightness_in_pool(src, factor, None)
}

pub fn adjust_brightness_in_pool(
    src: &GrayImage,
    factor: f32,
    pool: Option<&ThreadPool>,
) -> GrayImage {
    let run = || {
        let mut output = src.clone();
        output.as_mut().par_iter_mut().for_each(|p| {
            *p = (*p as f32 * factor).round_ties_even().clamp(0.0, 255.0) as u8;
        });
        output
    };

    if let Some(p) = pool {
        p.install(run)
    } else {
        run()
    }
}

pub fn adjust_contrast(src: &GrayImage, factor: f32) -> GrayImage {
    adjust_contrast_in_pool(src, factor, None)
}

pub fn adjust_contrast_in_pool(
    src: &GrayImage,
    factor: f32,
    pool: Option<&ThreadPool>,
) -> GrayImage {
    let run = || {
        let mut output = src.clone();
        let mean = compute_mean_intensity(src);
        output.as_mut().par_iter_mut().for_each(|p| {
            *p = ((*p as f32 - mean) * factor + mean)
                .round_ties_even()
                .clamp(0.0, 255.0) as u8;
        });
        output
    };

    if let Some(p) = pool {
        p.install(run)
    } else {
        run()
    }
}

pub fn compute_mean_intensity(src: &GrayImage) -> f32 {
    let raw = src.as_raw();
    if raw.is_empty() {
        return 0.0;
    }
    let sum: u64 = raw.par_iter().map(|&p| p as u64).sum();
    (sum as f32) / (raw.len() as f32)
}

pub fn invert(src: &GrayImage) -> GrayImage {
    invert_in_pool(src, None)
}

pub fn invert_in_pool(src: &GrayImage, pool: Option<&ThreadPool>) -> GrayImage {
    let run = || {
        let mut output = src.clone();
        output.as_mut().par_iter_mut().for_each(|p| {
            *p = 255 - *p;
        });
        output
    };

    if let Some(p) = pool {
        p.install(run)
    } else {
        run()
    }
}

pub fn equalize_histogram(src: &GrayImage) -> GrayImage {
    equalize_histogram_in_pool(src, None)
}

pub fn equalize_histogram_in_pool(src: &GrayImage, pool: Option<&ThreadPool>) -> GrayImage {
    let run = || {
        let raw = src.as_raw();
        if raw.is_empty() {
            return src.clone();
        }

        // Compute histogram in parallel
        let hist = raw
            .par_chunks(4096)
            .fold(
                || [0u32; 256],
                |mut local_hist, chunk| {
                    for &val in chunk {
                        local_hist[val as usize] += 1;
                    }
                    local_hist
                },
            )
            .reduce(
                || [0u32; 256],
                |mut h1, h2| {
                    for i in 0..256 {
                        h1[i] += h2[i];
                    }
                    h1
                },
            );

        let Some(lut) = crate::histogram::equalize_hist_lut(&hist, raw.len() as u64) else {
            // Single-valued image: cv2.equalizeHist leaves it unchanged.
            return src.clone();
        };

        // Apply LUT in parallel
        let mut output = src.clone();
        output.as_mut().par_iter_mut().for_each(|p| {
            *p = lut[*p as usize];
        });
        output
    };

    if let Some(p) = pool {
        p.install(run)
    } else {
        run()
    }
}
