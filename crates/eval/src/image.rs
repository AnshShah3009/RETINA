//! Image similarity: PSNR, SSIM and MS-SSIM.
//!
//! These compare a rendered, denoised or compressed image with the original.
//! Images are flat slices of `u8`, `f32` or `f64` samples in row order with the
//! channels interleaved, and a shape `[height, width, channels]`.
//!
//! [`ssim`] follows Wang et al., *Image Quality Assessment: From Error
//! Visibility to Structural Similarity* (2004), with their Gaussian window of
//! 11 x 11 and a standard deviation of 1.5. Implementations differ only in what
//! they do at the border, which [`SsimBorder`] selects; the score of a small
//! image depends on it. [`ms_ssim`] follows Wang et al., *Multi-scale
//! Structural Similarity for Image Quality Assessment* (2003).
//!
//! # Example
//!
//! ```
//! use cv_eval::image::{SsimOptions, psnr, ssim};
//!
//! let original: Vec<u8> = (0..32 * 32).map(|i| (i % 32 * 8) as u8).collect();
//! let darker: Vec<u8> = original.iter().map(|&v| v.saturating_sub(4)).collect();
//!
//! assert!((psnr(&original, &darker, 255.0)? - 36.2).abs() < 0.1);
//! let score = ssim(&original, &darker, [32, 32, 1], &SsimOptions::new(255.0))?;
//! assert!(score > 0.98 && score < 1.0);
//! # Ok::<(), cv_core::Error>(())
//! ```

use cv_core::{Error, Result};
use rayon::prelude::*;

/// Half the width of the Gaussian window: 11 samples.
const RADIUS: usize = 5;
const SIGMA: f64 = 1.5;

/// Weights of the five scales in [`ms_ssim`], finest first.
const SCALE_WEIGHTS: [f64; 5] = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333];

/// What the SSIM window sees beyond the edge of the image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SsimBorder {
    /// Only windows that lie inside the image count, as in the paper and in
    /// scikit-image. The image must be at least 11 x 11.
    #[default]
    Crop,
    /// The image is mirrored about its outermost samples, as in OpenCV's
    /// `QualitySSIM`.
    Reflect101,
    /// The image is black outside. This is the variant in the training loss of
    /// 3D Gaussian splatting and in the scores its papers report.
    Zero,
}

/// Settings of [`ssim`] and [`ms_ssim`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SsimOptions {
    /// Largest possible sample: 255 for 8-bit images, 1 for unit-range floats.
    pub data_range: f64,
    /// Treatment of the image border.
    pub border: SsimBorder,
}

impl SsimOptions {
    /// Options for images with samples from 0 to `data_range`.
    pub fn new(data_range: f64) -> Self {
        Self {
            data_range,
            border: SsimBorder::default(),
        }
    }

    /// The same options with another border.
    pub fn with_border(self, border: SsimBorder) -> Self {
        Self { border, ..self }
    }

    /// The constants `C1 = (0.01 L)^2` and `C2 = (0.03 L)^2`.
    fn constants(&self) -> (f64, f64) {
        (
            (0.01 * self.data_range).powi(2),
            (0.03 * self.data_range).powi(2),
        )
    }
}

/// Peak signal-to-noise ratio in decibels, `10 log10(data_range^2 / MSE)`, with
/// the mean squared error taken over all samples of all channels.
///
/// Equal images give infinity (`cv2.PSNR` returns about 361 there).
///
/// # Errors
/// If the images are empty or differ in length, or `data_range` is not a
/// positive number.
///
/// # Example
/// ```
/// // Every sample is off by 0.1: MSE = 0.01, so 20 dB.
/// let noise = cv_eval::image::psnr(&[0.5f64; 12], &[0.6; 12], 1.0)?;
/// assert!((noise - 20.0).abs() < 1e-9);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn psnr<T: Copy + Into<f64>>(a: &[T], b: &[T], data_range: f64) -> Result<f64> {
    check_range(data_range)?;
    if a.is_empty() || a.len() != b.len() {
        return Err(Error::InvalidInput(format!(
            "PSNR needs two images of the same size, got {} and {} samples",
            a.len(),
            b.len()
        )));
    }
    let squared: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (x.into() - y.into()).powi(2))
        .sum();
    Ok(10.0 * (data_range * data_range * a.len() as f64 / squared).log10())
}

/// Structural similarity: 1 for equal images, near 0 for unrelated ones.
///
/// The mean over all positions of the window and all channels. Variances are
/// those of the weighted samples, without the `n / (n - 1)` correction.
///
/// # Errors
/// If `shape` does not fit the images, `data_range` is not a positive number, or
/// the image is too small for the border: 11 samples a side for
/// [`SsimBorder::Crop`], 6 for [`SsimBorder::Reflect101`].
///
/// # Example
/// ```
/// use cv_eval::image::{SsimBorder, SsimOptions, ssim};
///
/// // Two flat images: only the brightness term is left,
/// // (2 * 0.4 * 0.6 + 1e-4) / (0.4^2 + 0.6^2 + 1e-4).
/// let options = SsimOptions::new(1.0).with_border(SsimBorder::Reflect101);
/// let score = ssim(&[0.4f64; 256], &[0.6; 256], [16, 16, 1], &options)?;
/// assert!((score - 0.4801 / 0.5201).abs() < 1e-9);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn ssim<T: Copy + Into<f64>>(
    a: &[T],
    b: &[T],
    shape: [usize; 3],
    options: &SsimOptions,
) -> Result<f64> {
    let [a, b] = check_pair(a, b, shape, options)?;
    let size = [shape[0], shape[1]];
    let scores: f64 = (0..shape[2])
        .map(|c| {
            let channel = |image: &[f64]| plane(image, c, shape[2]);
            Moments::new(&channel(&a), &channel(&b), size, options.border)
                .mean_terms(options)
                .0
        })
        .sum();
    Ok(scores / shape[2] as f64)
}

/// [`ssim`] and its derivative with respect to every sample of `a`, for use in a
/// training loss.
///
/// # Errors
/// The same as [`ssim`].
///
/// # Example
/// ```
/// use cv_eval::image::{SsimOptions, ssim, ssim_with_gradient};
///
/// let b: Vec<f64> = (0..256).map(|i| 0.5 + 0.3 * (i as f64).sin()).collect();
/// let mut a = vec![0.5; 256];
/// let options = SsimOptions::new(1.0);
/// let (before, gradient) = ssim_with_gradient(&a, &b, [16, 16, 1], &options)?;
/// a.iter_mut().zip(&gradient).for_each(|(v, g)| *v += 0.01 * g);
/// assert!(ssim(&a, &b, [16, 16, 1], &options)? > before);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn ssim_with_gradient<T: Copy + Into<f64>>(
    a: &[T],
    b: &[T],
    shape: [usize; 3],
    options: &SsimOptions,
) -> Result<(f64, Vec<f64>)> {
    let [a, b] = check_pair(a, b, shape, options)?;
    let [height, width, channels] = shape;
    let (c1, c2) = options.constants();
    let mut gradient = vec![0.0; a.len()];
    let mut score = 0.0;
    for c in 0..channels {
        let (pa, pb) = (plane(&a, c, channels), plane(&b, c, channels));
        let m = Moments::new(&pa, &pb, [height, width], options.border);
        let counted = m.counted();
        let scale = 1.0 / (counted.0.len() * counted.1.len() * channels) as f64;

        // The score as a function of the three filtered images that depend on
        // `a`: its mean, its mean square and its mean product with `b`.
        let mut by_mean = vec![0.0; pa.len()];
        let mut by_square = vec![0.0; pa.len()];
        let mut by_product = vec![0.0; pa.len()];
        for y in counted.0 {
            for i in counted.1.clone().map(|x| y * width + x) {
                let (ma, mb) = (m.mean_a[i], m.mean_b[i]);
                let [l1, l2, s1, s2] = m.terms(i, c1, c2);
                let s = l1 * s1 / (l2 * s2);
                score += s * scale;
                let d = 2.0 * scale / (l2 * s2);
                by_product[i] = d * l1;
                by_square[i] = -s * scale / s2;
                by_mean[i] = d * mb * (s1 - l1) + 2.0 * s * scale * ma * (1.0 / s2 - 1.0 / l2);
            }
        }
        let [by_mean, by_square, by_product] = [by_mean, by_square, by_product]
            .map(|g| filter(&g, [height, width], options.border, Direction::Transposed));
        for i in 0..pa.len() {
            gradient[i * channels + c] =
                by_mean[i] + 2.0 * pa[i] * by_square[i] + pb[i] * by_product[i];
        }
    }
    Ok((score, gradient))
}

/// Multi-scale structural similarity over five scales, each half the size of
/// the one before.
///
/// Contrast and structure are compared at every scale and the brightness only
/// at the coarsest, so the score depends less on the viewing distance than
/// [`ssim`]. It is computed per channel and averaged. A channel whose structure
/// is on average inverted at some scale scores 0. An odd last row or column is
/// left out when halving.
///
/// # Errors
/// The same as [`ssim`], and the image must be large enough for the window at
/// the coarsest scale: 176 samples a side for [`SsimBorder::Crop`], 96 for
/// [`SsimBorder::Reflect101`], 16 for [`SsimBorder::Zero`].
///
/// # Example
/// ```
/// use cv_eval::image::{SsimOptions, ms_ssim};
///
/// let image: Vec<f32> = (0..200 * 180).map(|i| (i % 7) as f32 / 7.0).collect();
/// let score = ms_ssim(&image, &image, [180, 200, 1], &SsimOptions::new(1.0))?;
/// assert!((score - 1.0).abs() < 1e-9);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn ms_ssim<T: Copy + Into<f64>>(
    a: &[T],
    b: &[T],
    shape: [usize; 3],
    options: &SsimOptions,
) -> Result<f64> {
    let [a, b] = check_pair(a, b, shape, options)?;
    let shrink = 1 << (SCALE_WEIGHTS.len() - 1);
    let needed = shrink * min_side(options.border);
    if shape[0].min(shape[1]) < needed {
        return Err(Error::InvalidInput(format!(
            "MS-SSIM halves the image four times and needs at least {needed} samples a side, \
             got {}x{}",
            shape[1], shape[0]
        )));
    }
    let score: f64 = (0..shape[2])
        .map(|c| {
            let (mut pa, mut pb) = (plane(&a, c, shape[2]), plane(&b, c, shape[2]));
            let mut size = [shape[0], shape[1]];
            let mut product = 1.0f64;
            for (scale, weight) in SCALE_WEIGHTS.iter().enumerate() {
                let (full, structure) =
                    Moments::new(&pa, &pb, size, options.border).mean_terms(options);
                let last = scale + 1 == SCALE_WEIGHTS.len();
                let term = if last { full } else { structure };
                // Not `max(0.0)`, which would turn NaN into the score 0.
                product *= if term < 0.0 { 0.0 } else { term.powf(*weight) };
                if !last {
                    pa = halve(&pa, size);
                    pb = halve(&pb, size);
                    size = size.map(|s| s / 2);
                }
            }
            product
        })
        .sum();
    Ok(score / shape[2] as f64)
}

fn check_range(data_range: f64) -> Result<()> {
    if data_range > 0.0 && data_range.is_finite() {
        return Ok(());
    }
    Err(Error::InvalidInput(format!(
        "data_range is {data_range}, not a positive number"
    )))
}

/// Smallest image side for which `border` is defined.
fn min_side(border: SsimBorder) -> usize {
    match border {
        SsimBorder::Crop => 2 * RADIUS + 1,
        SsimBorder::Reflect101 => RADIUS + 1,
        SsimBorder::Zero => 1,
    }
}

fn check_pair<T: Copy + Into<f64>>(
    a: &[T],
    b: &[T],
    shape: [usize; 3],
    options: &SsimOptions,
) -> Result<[Vec<f64>; 2]> {
    check_range(options.data_range)?;
    let [height, width, channels] = shape;
    let samples = height
        .checked_mul(width)
        .and_then(|n| n.checked_mul(channels));
    if samples != Some(a.len()) || a.len() != b.len() || channels == 0 {
        return Err(Error::InvalidInput(format!(
            "images of {} and {} samples do not have the shape {height}x{width}x{channels}",
            a.len(),
            b.len()
        )));
    }
    let needed = min_side(options.border);
    if height.min(width) < needed {
        return Err(Error::InvalidInput(format!(
            "SSIM with {:?} borders needs at least {needed} samples a side, got {width}x{height}",
            options.border
        )));
    }
    let convert = |image: &[T]| image.iter().map(|&v| v.into()).collect();
    Ok([convert(a), convert(b)])
}

/// One channel of an interleaved image.
fn plane(image: &[f64], channel: usize, channels: usize) -> Vec<f64> {
    image
        .iter()
        .skip(channel)
        .step_by(channels)
        .copied()
        .collect()
}

/// Mean of every 2 x 2 block; an odd last row or column is dropped.
fn halve(image: &[f64], [height, width]: [usize; 2]) -> Vec<f64> {
    let mut out = Vec::with_capacity((height / 2) * (width / 2));
    for rows in image.chunks_exact(2 * width).take(height / 2) {
        let (top, bottom) = rows.split_at(width);
        for (t, b) in top.as_chunks::<2>().0.iter().zip(bottom.as_chunks::<2>().0) {
            out.push((t[0] + t[1] + b[0] + b[1]) / 4.0);
        }
    }
    out
}

/// Window means, variances and covariance of two images at every sample.
struct Moments {
    size: [usize; 2],
    border: SsimBorder,
    mean_a: Vec<f64>,
    mean_b: Vec<f64>,
    var_a: Vec<f64>,
    var_b: Vec<f64>,
    cov: Vec<f64>,
}

impl Moments {
    fn new(a: &[f64], b: &[f64], size: [usize; 2], border: SsimBorder) -> Self {
        let mean = |image: &[f64]| filter(image, size, border, Direction::Forward);
        let product = |x: &[f64], y: &[f64]| -> Vec<f64> {
            mean(&x.iter().zip(y).map(|(x, y)| x * y).collect::<Vec<_>>())
        };
        let ((mean_a, mean_b), (mut var_a, (mut var_b, mut cov))) = rayon::join(
            || rayon::join(|| mean(a), || mean(b)),
            || {
                rayon::join(
                    || product(a, a),
                    || rayon::join(|| product(b, b), || product(a, b)),
                )
            },
        );
        for (i, (&ma, &mb)) in mean_a.iter().zip(&mean_b).enumerate() {
            var_a[i] -= ma * ma;
            var_b[i] -= mb * mb;
            cov[i] -= ma * mb;
        }
        Self {
            size,
            border,
            mean_a,
            mean_b,
            var_a,
            var_b,
            cov,
        }
    }

    /// The rows and columns whose score counts.
    fn counted(&self) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
        let margin = match self.border {
            SsimBorder::Crop => RADIUS,
            _ => 0,
        };
        (margin..self.size[0] - margin, margin..self.size[1] - margin)
    }

    /// Numerator and denominator of the brightness term, then of the contrast
    /// and structure term.
    #[inline]
    fn terms(&self, i: usize, c1: f64, c2: f64) -> [f64; 4] {
        let (ma, mb) = (self.mean_a[i], self.mean_b[i]);
        [
            2.0 * ma * mb + c1,
            ma * ma + mb * mb + c1,
            2.0 * self.cov[i] + c2,
            self.var_a[i] + self.var_b[i] + c2,
        ]
    }

    /// Mean of the whole score, and of its contrast and structure term alone.
    fn mean_terms(&self, options: &SsimOptions) -> (f64, f64) {
        let (c1, c2) = options.constants();
        let (rows, columns) = self.counted();
        let count = (rows.len() * columns.len()) as f64;
        let (mut full, mut structure) = (0.0, 0.0);
        for y in rows {
            for i in columns.clone().map(|x| y * self.size[1] + x) {
                let [l1, l2, s1, s2] = self.terms(i, c1, c2);
                full += l1 * s1 / (l2 * s2);
                structure += s1 / s2;
            }
        }
        (full / count, structure / count)
    }
}

#[derive(Clone, Copy)]
enum Direction {
    Forward,
    /// The adjoint: spreads each value over its window, for gradients.
    Transposed,
}

fn window() -> [f64; 2 * RADIUS + 1] {
    let weight = |i: usize| (-(i as f64 - RADIUS as f64).powi(2) / (2.0 * SIGMA * SIGMA)).exp();
    let sum: f64 = (0..=2 * RADIUS).map(weight).sum();
    std::array::from_fn(|i| weight(i) / sum)
}

/// The Gaussian window applied along the rows, then along the columns. With
/// [`SsimBorder::Crop`] the margin is filtered with zeros outside.
fn filter(
    image: &[f64],
    [height, width]: [usize; 2],
    border: SsimBorder,
    direction: Direction,
) -> Vec<f64> {
    let rows_done = filter_lines(image, width, border, direction);
    let columns = transpose(&rows_done, width);
    transpose(&filter_lines(&columns, height, border, direction), height)
}

/// Filters every line of `len` samples.
fn filter_lines(image: &[f64], len: usize, border: SsimBorder, direction: Direction) -> Vec<f64> {
    let weights = window();
    // The sample that position `i` of the padded line repeats.
    let source = |i: usize| -> Option<usize> {
        match i.checked_sub(RADIUS) {
            Some(i) if i < len => Some(i),
            _ if border != SsimBorder::Reflect101 => None,
            Some(i) => Some(2 * (len - 1) - i),
            None => Some(RADIUS - i),
        }
    };
    let mut out = vec![0.0; image.len()];
    out.par_chunks_mut(len)
        .zip(image.par_chunks(len))
        .with_min_len(16)
        .for_each_init(
            || vec![0.0; len + 2 * RADIUS],
            |padded, (out, line)| match direction {
                Direction::Forward => {
                    for (i, p) in padded.iter_mut().enumerate() {
                        *p = source(i).map_or(0.0, |x| line[x]);
                    }
                    for (k, weight) in weights.iter().enumerate() {
                        let shifted = &padded[k..];
                        out.iter_mut()
                            .zip(shifted)
                            .for_each(|(o, p)| *o += weight * p);
                    }
                }
                Direction::Transposed => {
                    padded.fill(0.0);
                    for (k, weight) in weights.iter().enumerate() {
                        let shifted = &mut padded[k..];
                        shifted
                            .iter_mut()
                            .zip(line)
                            .for_each(|(p, v)| *p += weight * v);
                    }
                    for (i, p) in padded.iter().enumerate() {
                        if let Some(x) = source(i) {
                            out[x] += p;
                        }
                    }
                }
            },
        );
    out
}

fn transpose(image: &[f64], width: usize) -> Vec<f64> {
    let height = image.len() / width;
    let mut out = vec![0.0; image.len()];
    out.par_chunks_mut(height)
        .enumerate()
        .with_min_len(16)
        .for_each(|(x, column)| {
            for (o, row) in column.iter_mut().zip(image.chunks_exact(width)) {
                *o = row[x];
            }
        });
    out
}
