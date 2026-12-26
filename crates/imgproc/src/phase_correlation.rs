//! The shift between two images from the phases of their spectra.
//!
//! Follows OpenCV 5's `imgproc/src/phasecorr.cpp` (Apache-2.0).

use crate::Result;
use rayon::prelude::*;
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

/// What [`phase_correlate`] found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhaseShift {
    /// How far to the right the second image shows what the first one does,
    /// in pixels.
    pub dx: f64,
    /// The same downwards.
    pub dy: f64,
    /// The part of the correlation within two pixels of the peak: near 1 for
    /// a clean shift, near 0 when the images have nothing in common, and `dx`
    /// and `dy` no meaning.
    pub response: f64,
}

/// Find by how much `second` is shifted against `first`, to a fraction of a
/// pixel, as `cv2.phaseCorrelate` does.
///
/// Both images are row-major, `width * height` samples of one channel. What
/// leaves the image at one side counts as coming back at the other, so weight
/// the images with a `window` that falls to zero at the borders, such as
/// [`hanning_window`], unless they really repeat. Shifts beyond half the image
/// cannot be told from smaller ones the other way.
///
/// Sizes with prime factors above 5 are padded with zeros, as in OpenCV. The
/// centre of an odd size follows OpenCV's 5.x branch: release 5.1.0 is half a
/// pixel off there.
///
/// # Errors
///
/// [`cv_core::Error::DimensionMismatch`] if a buffer does not have
/// `width * height` samples; [`cv_core::Error::InvalidInput`] for an image
/// without pixels, or with values that are not finite.
///
/// # Example
///
/// ```
/// use cv_imgproc::{hanning_window, phase_correlate};
///
/// // A smooth spot, three pixels further right and two higher the second time.
/// let spot = |cx: f32, cy: f32| -> Vec<f32> {
///     (0..64 * 48)
///         .map(|i| ((i % 64) as f32 - cx, (i / 64) as f32 - cy))
///         .map(|(x, y)| (-(x * x + y * y) / 8.0).exp())
///         .collect()
/// };
/// let window = hanning_window(64, 48)?;
/// let shift = phase_correlate(&spot(30.0, 25.0), &spot(33.0, 23.0), 64, 48, Some(&window))?;
/// assert!((shift.dx - 3.0).abs() < 0.1 && (shift.dy + 2.0).abs() < 0.1);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn phase_correlate(
    first: &[f32],
    second: &[f32],
    width: usize,
    height: usize,
    window: Option<&[f32]>,
) -> Result<PhaseShift> {
    let samples = width.checked_mul(height);
    let sizes = [
        first.len(),
        second.len(),
        window.map_or(first.len(), <[f32]>::len),
    ];
    if sizes.iter().any(|&n| Some(n) != samples) {
        return Err(cv_core::Error::DimensionMismatch(format!(
            "images and window of {sizes:?} samples are not {width}x{height}"
        )));
    }
    if first.is_empty() {
        return Err(cv_core::Error::InvalidInput(
            "phase correlation of empty images".into(),
        ));
    }

    let plan = Plan::new(width, height);
    let mut spectrum = plan.forward(first, window);
    let other = plan.forward(second, window);
    // The cross-power spectrum, divided by its magnitude.
    spectrum
        .par_chunks_mut(plan.rows)
        .zip(other.par_chunks(plan.rows))
        .for_each(|(a, b)| {
            for (a, b) in a.iter_mut().zip(b) {
                let product = *a * b.conj();
                let (re, im) = (f64::from(product.re), f64::from(product.im));
                let square = re * re + im * im;
                let scale = square.sqrt() / (square + f64::from(f32::EPSILON));
                *a = product * scale as f32;
            }
        });
    drop(other);
    let correlation = plan.inverse(spectrum);
    plan.locate(&correlation)
}

/// A window that falls from 1 in the middle to 0 at the borders, for
/// [`phase_correlate`]: `cv2.createHanningWindow`, which takes the square root
/// of the product of two Hann windows.
///
/// # Errors
///
/// [`cv_core::Error::InvalidInput`] unless both sides are at least 2.
///
/// # Example
///
/// ```
/// let window = cv_imgproc::hanning_window(3, 3)?;
/// assert_eq!(window, [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn hanning_window(width: usize, height: usize) -> Result<Vec<f32>> {
    if width < 2 || height < 2 {
        return Err(cv_core::Error::InvalidInput(format!(
            "a Hann window needs two samples a side, not {width}x{height}"
        )));
    }
    let hann = |n: usize| -> Vec<f64> {
        let step = 2.0 * std::f64::consts::PI / (n - 1) as f64;
        (0..n)
            .map(|i| 0.5 * (1.0 - (step * i as f64).cos()))
            .collect()
    };
    let (across, down) = (hann(width), hann(height));
    Ok(down
        .iter()
        .flat_map(|&y| across.iter().map(move |&x| ((x * y) as f32).sqrt()))
        .collect())
}

/// The least size from `n` on without prime factors above 5
/// (`getOptimalDFTSize`).
pub(crate) fn optimal_size(n: usize) -> usize {
    (n..)
        .find(|&size| {
            let mut rest = size;
            for factor in [2, 3, 5] {
                while rest.is_multiple_of(factor) {
                    rest /= factor;
                }
            }
            rest == 1
        })
        .unwrap_or(n)
}

/// Rows or columns moved between the row-major and the column-major buffer at
/// a time. Even, because two real rows share a transform.
const BLOCK: usize = 16;

/// Fourier transforms of real images of one size.
///
/// A spectrum holds the columns `0..=cols / 2`, one after the other; the rest
/// are their mirror images.
struct Plan {
    width: usize,
    height: usize,
    /// Padded width.
    cols: usize,
    /// Padded height.
    rows: usize,
    /// Columns of a spectrum.
    half: usize,
}

impl Plan {
    fn new(width: usize, height: usize) -> Self {
        let (cols, rows) = (optimal_size(width), optimal_size(height));
        Self {
            width,
            height,
            cols,
            rows,
            half: cols / 2 + 1,
        }
    }

    /// Spectrum of an image times a window.
    fn forward(&self, image: &[f32], window: Option<&[f32]>) -> Vec<Complex32> {
        let zero = Complex32::ZERO;
        let mut planner = FftPlanner::new();
        let (along, down) = (
            planner.plan_fft_forward(self.cols),
            planner.plan_fft_forward(self.rows),
        );
        let (width, half) = (self.width, self.half);
        // The spectra of two real rows come from one complex transform.
        let mut lines = vec![zero; self.height.next_multiple_of(2) * half];
        lines
            .par_chunks_mut(2 * half)
            .zip(image.par_chunks(2 * width))
            .enumerate()
            .for_each_init(
                || (vec![zero; self.cols], scratch(&along)),
                |(line, scratch), (pair, (out, rows))| {
                    line.fill(zero);
                    let (first, second) = rows.split_at(width);
                    for (z, &v) in line.iter_mut().zip(first) {
                        z.re = v;
                    }
                    for (z, &v) in line.iter_mut().zip(second) {
                        z.im = v;
                    }
                    if let Some(window) = window {
                        let (first, second) = window[2 * pair * width..].split_at(width);
                        for (z, &w) in line.iter_mut().zip(first) {
                            z.re *= w;
                        }
                        for (z, &w) in line.iter_mut().zip(second) {
                            z.im *= w;
                        }
                    }
                    along.process_with_scratch(line, scratch);
                    let (first, second) = out.split_at_mut(half);
                    let mirrored = line[..1].iter().chain(line.iter().rev());
                    let bins = line.iter().zip(mirrored);
                    for ((a, b), (z, m)) in first.iter_mut().zip(second).zip(bins) {
                        let (sum, difference) = (z + m.conj(), z - m.conj());
                        *a = sum * 0.5;
                        *b = Complex32::new(difference.im, -difference.re) * 0.5;
                    }
                },
            );
        let mut spectrum = vec![zero; half * self.rows];
        spectrum
            .par_chunks_mut(BLOCK * self.rows)
            .enumerate()
            .for_each_init(
                || scratch(&down),
                |scratch, (block, columns)| {
                    for (y, line) in lines.chunks_exact(half).take(self.height).enumerate() {
                        let line = &line[block * BLOCK..];
                        for (column, &v) in columns.chunks_exact_mut(self.rows).zip(line) {
                            column[y] = v;
                        }
                    }
                    down.process_with_scratch(columns, scratch);
                },
            );
        spectrum
    }

    /// The image of a spectrum, times the number of its pixels.
    fn inverse(&self, mut spectrum: Vec<Complex32>) -> Vec<f32> {
        let zero = Complex32::ZERO;
        let mut planner = FftPlanner::new();
        let (along, down) = (
            planner.plan_fft_inverse(self.cols),
            planner.plan_fft_inverse(self.rows),
        );
        let (cols, rows) = (self.cols, self.rows);
        spectrum.par_chunks_mut(BLOCK * rows).for_each_init(
            || scratch(&down),
            |scratch, columns| down.process_with_scratch(columns, scratch),
        );
        let mut image = vec![0.0; cols * rows];
        image
            .par_chunks_mut(BLOCK * cols)
            .enumerate()
            .for_each_init(
                || (vec![zero; BLOCK * cols], scratch(&along)),
                |(lines, scratch), (block, out)| {
                    // Two rows go into the real and the imaginary part of one.
                    let first = block * BLOCK;
                    let lines = &mut lines[..out.len().div_ceil(2 * cols) * cols];
                    for (x, column) in spectrum.chunks_exact(rows).enumerate() {
                        let column = &column[first..rows.min(first + BLOCK)];
                        for (line, pair) in lines.chunks_exact_mut(cols).zip(column.chunks(2)) {
                            let (a, b) = (pair[0], pair.get(1).copied().unwrap_or(zero));
                            line[x] = Complex32::new(a.re - b.im, a.im + b.re);
                            if x > 0 {
                                line[cols - x] = Complex32::new(a.re + b.im, b.re - a.im);
                            }
                        }
                    }
                    along.process_with_scratch(lines, scratch);
                    for (out, line) in out.chunks_mut(2 * cols).zip(lines.chunks_exact(cols)) {
                        let (first, second) = out.split_at_mut(cols);
                        for (v, z) in first.iter_mut().zip(line) {
                            *v = z.re;
                        }
                        for (v, z) in second.iter_mut().zip(line) {
                            *v = z.im;
                        }
                    }
                },
            );
        image
    }

    /// The shift of the peak, the centroid of the 5x5 samples around it.
    fn locate(&self, correlation: &[f32]) -> Result<PhaseShift> {
        let (cols, rows) = (self.cols, self.rows);
        // Columns and rows are counted from the middle, where no shift is: a
        // window at the edge is cut off, and the first of equal peaks wins.
        let middle = (cols / 2, rows / 2);
        let line = |y: usize| &correlation[(y + rows - middle.1) % rows * cols..][..cols];
        let (peak, x, y) = (0..rows)
            .into_par_iter()
            .map(|y| {
                let (right, left) = line(y).split_at(cols - middle.0);
                let mut best = (f32::NEG_INFINITY, 0);
                for (x, &v) in left.iter().chain(right).enumerate() {
                    if v > best.0 {
                        best = (v, x);
                    }
                }
                (best.0, best.1, y)
            })
            .reduce(
                || (f32::NEG_INFINITY, 0, usize::MAX),
                |a, b| {
                    if b.0 > a.0 || (b.0 == a.0 && b.2 < a.2) {
                        b
                    } else {
                        a
                    }
                },
            );
        if !peak.is_finite() {
            return Err(cv_core::Error::InvalidInput(
                "phase correlation of values that are not finite".into(),
            ));
        }
        let (mut sum, mut sum_x, mut sum_y) = (0.0, 0.0, 0.0);
        for y in y.saturating_sub(2)..rows.min(y + 3) {
            for x in x.saturating_sub(2)..cols.min(x + 3) {
                let v = f64::from(line(y)[(x + cols - middle.0) % cols]);
                sum += v;
                sum_x += x as f64 * v;
                sum_y += y as f64 * v;
            }
        }
        let guarded = sum + f64::EPSILON;
        Ok(PhaseShift {
            dx: middle.0 as f64 - sum_x / guarded,
            dy: middle.1 as f64 - sum_y / guarded,
            response: sum / (cols * rows) as f64,
        })
    }
}

fn scratch(fft: &Arc<dyn Fft<f32>>) -> Vec<Complex32> {
    vec![Complex32::ZERO; fft.get_inplace_scratch_len()]
}
