//! Shared 1-D Sobel / Gaussian gradient helpers for the corner detectors.
//!
//! `harris.rs` and `gftt.rs` previously carried byte-identical private copies of
//! these helpers; they now both use this module. `cv-imgproc/src/edges.rs` has a
//! similarly-shaped `sobel_kernels_1d`, but with a different scalar type (f32),
//! kernel-size type (usize) and a fallible `Option` return, so it is left as-is
//! rather than forced through an f64 signature.

use image::GrayImage;
use rayon::prelude::*;

/// Return 1-D Sobel kernel pair (derivative, smoothing) for the given aperture size.
fn sobel_kernels_1d(ksize: i32) -> (Vec<f64>, Vec<f64>) {
    match ksize {
        3 => (vec![-1.0, 0.0, 1.0], vec![1.0, 2.0, 1.0]),
        5 => (
            vec![-1.0, -2.0, 0.0, 2.0, 1.0],
            vec![1.0, 4.0, 6.0, 4.0, 1.0],
        ),
        7 => (
            vec![-1.0, -4.0, -5.0, 0.0, 5.0, 4.0, 1.0],
            vec![1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0],
        ),
        _ => (vec![-1.0, 0.0, 1.0], vec![1.0, 2.0, 1.0]),
    }
}

/// Build a normalised 1-D Gaussian kernel of the given (odd) size and sigma.
fn gaussian_kernel_1d(size: usize, sigma: f64) -> Vec<f64> {
    let center = (size / 2) as isize;
    let mut kernel = Vec::with_capacity(size);
    let mut sum = 0.0f64;
    for i in 0..size {
        let x = (i as isize - center) as f64;
        let v = (-x * x / (2.0 * sigma * sigma)).exp();
        kernel.push(v);
        sum += v;
    }
    if sum != 0.0 {
        for v in &mut kernel {
            *v /= sum;
        }
    }
    kernel
}

/// Correlate every row with an odd kernel, replicating the border pixels.
///
/// Each output is `0 + src[x - half] * kernel[0] + ...`, added in that order.
fn convolve_rows<T: Copy + Sync>(
    src: &[T],
    width: usize,
    kernel: &[f64],
    to_f64: impl Fn(T) -> f64 + Sync,
) -> Vec<f64> {
    let half = kernel.len() / 2;
    let mut out = vec![0.0f64; src.len()];
    if width == 0 {
        return out;
    }
    out.par_chunks_exact_mut(width)
        .zip(src.par_chunks_exact(width))
        .for_each_init(
            || vec![0.0f64; width + 2 * half],
            |padded, (out, row)| {
                padded[..half].fill(to_f64(row[0]));
                padded[half + width..].fill(to_f64(row[width - 1]));
                for (p, &v) in padded[half..].iter_mut().zip(row) {
                    *p = to_f64(v);
                }
                for (k, &c) in kernel.iter().enumerate() {
                    for (o, &v) in out.iter_mut().zip(&padded[k..]) {
                        *o += v * c;
                    }
                }
            },
        );
    out
}

/// [`convolve_rows`] along the columns.
fn convolve_cols(src: &[f64], width: usize, kernel: &[f64]) -> Vec<f64> {
    let half = kernel.len() / 2;
    let mut out = vec![0.0f64; src.len()];
    if width == 0 {
        return out;
    }
    let height = src.len() / width;
    out.par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(y, out)| {
            for (k, &c) in kernel.iter().enumerate() {
                let sy = (y + k).saturating_sub(half).min(height - 1);
                for (o, &v) in out.iter_mut().zip(&src[sy * width..][..width]) {
                    *o += v * c;
                }
            }
        });
    out
}

/// Compute Sobel gradients Ix, Iy for every pixel using separable 1-D kernels.
///
/// Returns two `Vec<f64>` of length width*height, stored in row-major order.
fn compute_sobel_gradients(image: &GrayImage, ksize: i32) -> (Vec<f64>, Vec<f64>) {
    let w = image.width() as usize;
    let pixels = &image.as_raw()[..w * image.height() as usize];
    let (deriv, smooth) = sobel_kernels_1d(ksize);

    // Ix: derivative in x, smoothing in y  => horiz pass uses deriv, vert pass uses smooth
    // Iy: smoothing in x, derivative in y  => horiz pass uses smooth, vert pass uses deriv
    let ix = convolve_cols(&convolve_rows(pixels, w, &deriv, f64::from), w, &smooth);
    let iy = convolve_cols(&convolve_rows(pixels, w, &smooth, f64::from), w, &deriv);
    (ix, iy)
}

/// Apply separable 1-D Gaussian blur to an f64 buffer (row-major, width x height).
fn gaussian_blur_f64(buf: &[f64], width: usize, height: usize, kernel: &[f64]) -> Vec<f64> {
    let rows = convolve_rows(&buf[..width * height], width, kernel, |v| v);
    convolve_cols(&rows, width, kernel)
}

/// The entries of the 2x2 gradient matrix at every pixel, row-major.
pub(crate) struct GradientMatrix {
    pub xx: Vec<f64>,
    pub yy: Vec<f64>,
    pub xy: Vec<f64>,
}

impl GradientMatrix {
    /// Products of the Sobel gradients of aperture `ksize`, weighted by a
    /// Gaussian window of side `block_size` (made odd, at least 3).
    pub fn new(image: &GrayImage, block_size: i32, ksize: i32) -> Self {
        let (width, height) = (image.width() as usize, image.height() as usize);
        let (ix, iy) = compute_sobel_gradients(image, ksize);
        let side = (block_size.max(3) | 1) as usize;
        let window = gaussian_kernel_1d(side, side as f64 * 0.5);
        let smooth_product = |a: &[f64], b: &[f64]| {
            let product: Vec<f64> = a.par_iter().zip(b).map(|(a, b)| a * b).collect();
            gaussian_blur_f64(&product, width, height, &window)
        };
        Self {
            xx: smooth_product(&ix, &ix),
            yy: smooth_product(&iy, &iy),
            xy: smooth_product(&ix, &iy),
        }
    }

    /// `f(xx, yy, xy)` at every pixel.
    pub fn response(&self, f: impl Fn(f64, f64, f64) -> f64 + Sync) -> Vec<f64> {
        self.xx
            .par_iter()
            .zip(&self.yy)
            .zip(&self.xy)
            .map(|((&xx, &yy), &xy)| f(xx, yy, xy))
            .collect()
    }
}

/// How the pixel at `i` of a row-major image compares with its 8 neighbours.
/// The caller keeps `i` off the border.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Peak {
    /// A neighbour is greater.
    No,
    /// No neighbour is greater, but one that comes later in raster order is
    /// equal.
    Tied,
    /// No neighbour is greater, and this is the last of the equal ones.
    Yes,
}

/// An ideal corner between two pixels gives equal responses on both sides, so
/// a test for "greater than every neighbour" would drop both. Of a tied group
/// only the last pixel is a [`Peak::Yes`]; OpenCV's `goodFeaturesToTrack`
/// prefers that one too.
pub(crate) fn peak_at(values: &[f64], width: usize, i: usize) -> Peak {
    let v = values[i];
    let row = |start: usize| &values[start..start + 3];
    let (above, below) = (row(i - width - 1), row(i + width - 1));
    let greater = |n: &f64| *n > v;
    if above.iter().any(greater) || below.iter().any(greater) {
        return Peak::No;
    }
    if values[i - 1] > v || values[i + 1] > v {
        return Peak::No;
    }
    if values[i + 1] == v || below.contains(&v) {
        return Peak::Tied;
    }
    Peak::Yes
}

#[cfg(test)]
mod tests {
    use super::*;

    // The per-pixel loops the row passes replaced.

    /// Clamp-border pixel fetch helper.
    fn pixel_at(image: &GrayImage, x: i32, y: i32) -> f64 {
        let cx = x.clamp(0, image.width() as i32 - 1) as u32;
        let cy = y.clamp(0, image.height() as i32 - 1) as u32;
        image.get_pixel(cx, cy)[0] as f64
    }

    /// Compute Sobel gradients Ix, Iy for every pixel using separable 1-D kernels.
    ///
    /// Returns two `Vec<f64>` of length width*height, stored in row-major order.
    fn sobel_per_pixel(image: &GrayImage, ksize: i32) -> (Vec<f64>, Vec<f64>) {
        let w = image.width() as i32;
        let h = image.height() as i32;
        let n = (w * h) as usize;

        let (deriv, smooth) = sobel_kernels_1d(ksize);
        let half = (deriv.len() / 2) as i32;

        // Ix: derivative in x, smoothing in y  => horiz pass uses deriv, vert pass uses smooth
        // Iy: smoothing in x, derivative in y  => horiz pass uses smooth, vert pass uses deriv

        // Horizontal pass for Ix (deriv in x)
        let mut tmp_ix = vec![0.0f64; n];
        for y in 0..h {
            for x in 0..w {
                let mut sum = 0.0;
                for k in -(half)..=(half) {
                    sum += pixel_at(image, x + k, y) * deriv[(k + half) as usize];
                }
                tmp_ix[(y * w + x) as usize] = sum;
            }
        }

        // Vertical pass for Ix (smooth in y)
        let mut ix = vec![0.0f64; n];
        for y in 0..h {
            for x in 0..w {
                let mut sum = 0.0;
                for k in -(half)..=(half) {
                    let sy = (y + k).clamp(0, h - 1);
                    sum += tmp_ix[(sy * w + x) as usize] * smooth[(k + half) as usize];
                }
                ix[(y * w + x) as usize] = sum;
            }
        }

        // Horizontal pass for Iy (smooth in x)
        let mut tmp_iy = vec![0.0f64; n];
        for y in 0..h {
            for x in 0..w {
                let mut sum = 0.0;
                for k in -(half)..=(half) {
                    sum += pixel_at(image, x + k, y) * smooth[(k + half) as usize];
                }
                tmp_iy[(y * w + x) as usize] = sum;
            }
        }

        // Vertical pass for Iy (deriv in y)
        let mut iy = vec![0.0f64; n];
        for y in 0..h {
            for x in 0..w {
                let mut sum = 0.0;
                for k in -(half)..=(half) {
                    let sy = (y + k).clamp(0, h - 1);
                    sum += tmp_iy[(sy * w + x) as usize] * deriv[(k + half) as usize];
                }
                iy[(y * w + x) as usize] = sum;
            }
        }

        (ix, iy)
    }

    /// Apply separable 1-D Gaussian blur to an f64 buffer (row-major, width x height).
    fn blur_per_pixel(buf: &[f64], width: usize, height: usize, kernel: &[f64]) -> Vec<f64> {
        let half = (kernel.len() / 2) as isize;
        let n = width * height;

        // Horizontal pass
        let mut tmp = vec![0.0f64; n];
        for y in 0..height {
            for x in 0..width {
                let mut sum = 0.0;
                for k in -half..=half {
                    let sx = (x as isize + k).clamp(0, width as isize - 1) as usize;
                    sum += buf[y * width + sx] * kernel[(k + half) as usize];
                }
                tmp[y * width + x] = sum;
            }
        }

        // Vertical pass
        let mut out = vec![0.0f64; n];
        for y in 0..height {
            for x in 0..width {
                let mut sum = 0.0;
                for k in -half..=half {
                    let sy = (y as isize + k).clamp(0, height as isize - 1) as usize;
                    sum += tmp[sy * width + x] * kernel[(k + half) as usize];
                }
                out[y * width + x] = sum;
            }
        }

        out
    }

    fn noise(w: u32, h: u32) -> GrayImage {
        let mut state = 0x9e37_79b9u32;
        GrayImage::from_fn(w, h, |_, _| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            image::Luma([state as u8])
        })
    }

    #[test]
    fn row_passes_equal_the_per_pixel_loops_bit_for_bit() {
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (w, h) in [
            (0, 0),
            (0, 4),
            (4, 0),
            (1, 1),
            (2, 1),
            (1, 5),
            (3, 2),
            (6, 7),
            (61, 40),
        ] {
            let img = noise(w, h);
            for ksize in [3, 5, 7] {
                let (ix, iy) = compute_sobel_gradients(&img, ksize);
                let (rx, ry) = sobel_per_pixel(&img, ksize);
                assert!(
                    bits(&ix) == bits(&rx) && bits(&iy) == bits(&ry),
                    "{w}x{h} {ksize}"
                );
                let kernel = gaussian_kernel_1d(ksize as usize + 2, 1.3);
                assert_eq!(
                    bits(&gaussian_blur_f64(&ix, w as usize, h as usize, &kernel)),
                    bits(&blur_per_pixel(&ix, w as usize, h as usize, &kernel)),
                    "{w}x{h} {ksize}"
                );
            }
        }
    }
}
