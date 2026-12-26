use crate::threshold::ThresholdType;
use image::GrayImage;
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalThresholdMethod {
    Niblack,
    Sauvola,
}

/// Validate the parameters that would otherwise silently corrupt the result.
///
/// * `block_size` must be at least 1 and odd (OpenCV requires an odd window size);
///   `block_size == 0` would make `half_block == 0` and every neighbourhood a
///   single pixel.
/// * `r` is the Sauvola dynamic range of the standard deviation. It is only
///   meaningful for [`LocalThresholdMethod::Sauvola`], where the threshold is
///   `mean * (1 + k * (std_dev / r - 1))`. With `r == 0` the term `std_dev / r`
///   is `0/0` or `x/0`, i.e. `NaN`/`+inf`, which makes the threshold `+inf`
///   and turns every pixel of the output into background (an all-black image).
///
/// # Returns
/// `Err` with a message naming the offending parameter when validation fails.
pub fn validate_local_threshold_params(
    method: LocalThresholdMethod,
    block_size: u32,
    r: f32,
) -> crate::Result<()> {
    if block_size == 0 {
        return Err(crate::ImgprocError::InvalidInput(
            "local_threshold: block_size must be greater than 0".into(),
        ));
    }
    if matches!(method, LocalThresholdMethod::Sauvola) && !(r.is_finite() && r > 0.0) {
        return Err(crate::ImgprocError::InvalidInput(format!(
            "local_threshold: Sauvola requires a finite r > 0 (dynamic range of the standard \
             deviation), got r = {}. r == 0 makes `std_dev / r` infinite, so every pixel is \
             thresholded away (all-black output)",
            r
        )));
    }
    Ok(())
}

/// Adaptive (local) thresholding.
///
/// # Arguments
/// * `src` - Source grayscale image.
/// * `max_value` - Maximum value written for "above threshold" pixels.
/// * `method` - [`LocalThresholdMethod::Niblack`] or [`LocalThresholdMethod::Sauvola`].
/// * `typ` - [`ThresholdType::Binary`] or [`ThresholdType::BinaryInv`].
/// * `block_size` - Side length of the neighbourhood, must be non-zero.
/// * `k` - Bias factor multiplying the local spread.
/// * `r` - Sauvola dynamic range; must be finite and `> 0` for Sauvola.
///
/// The neighbourhood sum and sum of squares come from integral images, so the
/// cost is one pass over the image plus a constant-time lookup per pixel.
/// Out-of-range window pixels are still omitted, the same clipped rectangle
/// the old nested loops summed. Sums and spread are computed from whole
/// numbers, so a flat window has a standard deviation of exactly 0. A window
/// larger than the image is the whole image.
///
/// # Errors
/// Returns [`crate::ImgprocError::InvalidInput`] when `block_size == 0`, or when
/// `method` is Sauvola and `r` is not finite and positive (which previously
/// produced an all-black image instead of an error).
pub fn local_threshold(
    src: &GrayImage,
    max_value: u8,
    method: LocalThresholdMethod,
    typ: ThresholdType,
    block_size: u32,
    k: f32,
    r: f32,
) -> crate::Result<GrayImage> {
    validate_local_threshold_params(method, block_size, r)?;

    let width = src.width();
    let height = src.height();
    let mut dst = GrayImage::new(width, height);
    if width == 0 || height == 0 {
        return Ok(dst);
    }

    let half_block = (block_size / 2) as usize;
    let (w, h) = (width as usize, height as usize);
    let (k, r) = (f64::from(k), f64::from(r));
    let (sum_ii, sq_ii) = integral_sum_and_squares(src.as_raw(), w, h);
    let stride = w + 1;

    dst.as_mut()
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let y0 = y.saturating_sub(half_block);
            let y1 = y.saturating_add(half_block + 1).min(h);
            for (x, out) in row.iter_mut().enumerate() {
                let x0 = x.saturating_sub(half_block);
                let x1 = x.saturating_add(half_block + 1).min(w);
                let sum = rect(&sum_ii, stride, x0, y0, x1, y1);
                let sum_sq = rect(&sq_ii, stride, x0, y0, x1, y1);
                let count = ((x1 - x0) * (y1 - y0)) as u64;

                let mean = sum as f64 / count as f64;
                let std_dev = scaled_variance(sum, sum_sq, count).sqrt() / count as f64;

                let thresh = match method {
                    LocalThresholdMethod::Niblack => mean + k * std_dev,
                    LocalThresholdMethod::Sauvola => mean * (1.0 + k * (std_dev / r - 1.0)),
                };

                let src_val = f64::from(src.as_raw()[y * w + x]);
                *out = match typ {
                    ThresholdType::Binary => {
                        if src_val > thresh {
                            max_value
                        } else {
                            0
                        }
                    }
                    ThresholdType::BinaryInv => {
                        if src_val > thresh {
                            0
                        } else {
                            max_value
                        }
                    }
                    _ => 0,
                };
            }
        });

    Ok(dst)
}

/// The variance of `count` whole numbers times `count^2`, from their sum and
/// the sum of their squares. Exact but for the last conversion.
fn scaled_variance(sum: u64, sum_sq: u64, count: u64) -> f64 {
    if count < 1 << 24 {
        // 255^2 * 2^48 is less than 2^64.
        (sum_sq * count - sum * sum) as f64
    } else {
        let [sum, sum_sq, count] = [sum, sum_sq, count].map(u128::from);
        (sum_sq * count - sum * sum) as f64
    }
}

/// Integrals of the pixel values and of their squares.
/// Index `(y, x)` is the sum of `src[0..y][0..x]`.
pub(crate) fn integral_sum_and_squares(src: &[u8], w: usize, h: usize) -> (Vec<u64>, Vec<u64>) {
    let stride = w + 1;
    let mut sum = vec![0u64; stride * (h + 1)];
    let mut sum_sq = vec![0u64; stride * (h + 1)];
    for y in 0..h {
        let mut row_sum = 0;
        let mut row_sq = 0;
        let src_row = &src[y * w..(y + 1) * w];
        for x in 0..w {
            let v = u64::from(src_row[x]);
            row_sum += v;
            row_sq += v * v;
            let here = (y + 1) * stride + (x + 1);
            let above = y * stride + (x + 1);
            sum[here] = sum[above] + row_sum;
            sum_sq[here] = sum_sq[above] + row_sq;
        }
    }
    (sum, sum_sq)
}

/// The sum over the columns `x0..x1` of the rows `y0..y1`.
pub(crate) fn rect(ii: &[u64], stride: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> u64 {
    (ii[y1 * stride + x1] + ii[y0 * stride + x0]) - (ii[y0 * stride + x1] + ii[y1 * stride + x0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    /// The definition: mean and spread of the clipped window at every pixel,
    /// in f64, with the squared deviations summed directly.
    fn sliding_window(
        src: &GrayImage,
        max_value: u8,
        method: LocalThresholdMethod,
        typ: ThresholdType,
        block_size: u32,
        k: f32,
        r: f32,
    ) -> GrayImage {
        let width = src.width();
        let height = src.height();
        let mut dst = GrayImage::new(width, height);
        let half = (block_size / 2) as i32;
        for y in 0..height {
            for x in 0..width {
                let mut window = Vec::new();
                for dy in -half..=half {
                    let sy = y as i32 + dy;
                    if sy < 0 || sy >= height as i32 {
                        continue;
                    }
                    for dx in -half..=half {
                        let sx = x as i32 + dx;
                        if sx < 0 || sx >= width as i32 {
                            continue;
                        }
                        window.push(f64::from(src.get_pixel(sx as u32, sy as u32)[0]));
                    }
                }
                let count = window.len() as f64;
                let mean = window.iter().sum::<f64>() / count;
                let deviation = |v: &f64| (v - mean) * (v - mean);
                let std_dev = (window.iter().map(deviation).sum::<f64>() / count).sqrt();
                let (k, r) = (f64::from(k), f64::from(r));
                let thresh = match method {
                    LocalThresholdMethod::Niblack => mean + k * std_dev,
                    LocalThresholdMethod::Sauvola => mean * (1.0 + k * (std_dev / r - 1.0)),
                };
                let src_val = f64::from(src.get_pixel(x, y)[0]);
                let bit = src_val > thresh;
                let on = match typ {
                    ThresholdType::BinaryInv => !bit,
                    _ => bit,
                };
                dst.put_pixel(x, y, Luma([if on { max_value } else { 0 }]));
            }
        }
        dst
    }

    fn noise(w: u32, h: u32, seed: u64) -> GrayImage {
        let mut s = seed;
        let mut img = GrayImage::new(w, h);
        for p in img.pixels_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *p = Luma([(s >> 33) as u8]);
        }
        img
    }

    #[test]
    fn integral_matches_the_sliding_window() {
        let img = noise(48, 36, 7);
        for (method, r) in [
            (LocalThresholdMethod::Niblack, 0.0),
            (LocalThresholdMethod::Sauvola, 128.0),
        ] {
            for block in [3u32, 11, 15, 31, 101] {
                let got = local_threshold(&img, 255, method, ThresholdType::Binary, block, 0.2, r)
                    .unwrap();
                let old = sliding_window(&img, 255, method, ThresholdType::Binary, block, 0.2, r);
                assert_eq!(got.as_raw(), old.as_raw(), "{method:?} block {block}");
            }
        }
    }

    /// Mean 255 and spread 0 give a threshold of 255, which 255 does not pass.
    /// In f32 the variance came out as 0.004 to 0.008 wherever the pixel count
    /// of the window rounded badly.
    #[test]
    fn a_flat_image_has_no_spread() {
        for value in [100u8, 251, 255] {
            let img = GrayImage::from_pixel(200, 200, Luma([value]));
            for block in [25u32, 51, 101] {
                let out = local_threshold(
                    &img,
                    255,
                    LocalThresholdMethod::Niblack,
                    ThresholdType::Binary,
                    block,
                    -0.2,
                    0.0,
                )
                .unwrap();
                let white = out.as_raw().iter().filter(|&&v| v != 0).count();
                assert_eq!(white, 0, "value {value} block {block}");
            }
        }
    }

    /// The largest window takes in the whole image at every pixel.
    #[test]
    fn a_window_larger_than_any_image_is_the_global_one() {
        let img = noise(10, 8, 3);
        let threshold = |block| {
            let (method, typ) = (LocalThresholdMethod::Niblack, ThresholdType::Binary);
            local_threshold(&img, 255, method, typ, block, -0.2, 0.0).unwrap()
        };
        assert_eq!(threshold(u32::MAX).as_raw(), threshold(21).as_raw());
        let n = img.as_raw().len() as f64;
        let mean = img.as_raw().iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let spread = |v: &u8| (f64::from(*v) - mean).powi(2);
        let std_dev = (img.as_raw().iter().map(spread).sum::<f64>() / n).sqrt();
        for (&v, &out) in img.as_raw().iter().zip(threshold(u32::MAX).as_raw()) {
            assert_eq!(out == 255, f64::from(v) > mean - 0.2 * std_dev);
        }
    }

    #[test]
    #[ignore]
    fn time_against_the_sliding_window() {
        let img = noise(640, 480, 1);
        let t0 = std::time::Instant::now();
        let _ = local_threshold(
            &img,
            255,
            LocalThresholdMethod::Sauvola,
            ThresholdType::Binary,
            31,
            0.2,
            128.0,
        )
        .unwrap();
        let neu = t0.elapsed();
        let t1 = std::time::Instant::now();
        // Same per-pixel loops as the old body, still parallel across rows,
        // so the comparison is the window sum and not the loss of rayon.
        let mut old_img = GrayImage::new(640, 480);
        old_img
            .as_mut()
            .par_chunks_mut(640)
            .enumerate()
            .for_each(|(y, row)| {
                for x in 0..640u32 {
                    let mut sum = 0.0f32;
                    let mut sum_sq = 0.0f32;
                    let mut count = 0i32;
                    for dy in -15i32..=15 {
                        let sy = y as i32 + dy;
                        if !(0..480).contains(&sy) {
                            continue;
                        }
                        for dx in -15i32..=15 {
                            let sx = x as i32 + dx;
                            if !(0..640).contains(&sx) {
                                continue;
                            }
                            let val = img.get_pixel(sx as u32, sy as u32)[0] as f32;
                            sum += val;
                            sum_sq += val * val;
                            count += 1;
                        }
                    }
                    let mean = sum / count as f32;
                    let variance = (sum_sq / count as f32) - (mean * mean);
                    let std_dev = variance.max(0.0).sqrt();
                    let thresh = mean * (1.0 + 0.2 * (std_dev / 128.0 - 1.0));
                    row[x as usize] = if img.get_pixel(x, y as u32)[0] as f32 > thresh {
                        255
                    } else {
                        0
                    };
                }
            });
        let old = t1.elapsed();
        let _ = old_img;
        eprintln!("640x480 block 31: sliding {old:?} -> integral {neu:?}");
    }
}
