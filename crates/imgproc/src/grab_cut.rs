//! GrabCut: a foreground cut out by colour models and a graph cut.

use crate::Result;
use crate::grid_cut::{Links, STEPS, source_side};
use cv_core::{CpuTensor, Error, Float};
use nalgebra::{Matrix3, Vector3};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rayon::prelude::*;

/// Mode for [`grab_cut`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrabCutMode {
    /// Initialize the mask from a bounding rectangle.
    InitWithRect,
    /// Initialise from the provided mask (caller sets PR_FGD / PR_BGD etc.).
    InitWithMask,
    /// Run additional iterations on an already-initialised mask. The colour
    /// models are not kept between calls, so this learns them from the mask,
    /// as `InitWithMask` does.
    Eval,
}

/// GrabCut mask values.
pub const GC_BGD: u8 = 0;
pub const GC_FGD: u8 = 1;
pub const GC_PR_BGD: u8 = 2;
pub const GC_PR_FGD: u8 = 3;

/// Gaussians per side.
const COMPONENTS: usize = 5;
/// Cost of separating two neighbours of the same colour.
const GAMMA: f64 = 50.0;
/// Cost of giving a certain pixel to the other side: more than all its links.
const LAMBDA: f64 = 9.0 * GAMMA;
/// Rounds of k-means for the first models.
const KMEANS_ROUNDS: usize = 10;
/// Pixels summed up as one piece, so that the order of the additions, and with
/// it the result, does not depend on the number of threads.
const PIECE: usize = 1 << 14;

type Colour = Vector3<f64>;

/// Cut the foreground out of a colour image, `cv2.grabCut`: the method of
/// Rother, Kolmogorov and Blake, "GrabCut: Interactive Foreground Extraction
/// using Iterated Graph Cuts" (2004).
///
/// Each side of the mask gets a mixture of five Gaussians over the colours.
/// Every iteration learns the two mixtures from the mask, then relabels the
/// probable pixels by a minimum cut that weighs how well a pixel fits the
/// mixtures against borders that do not follow an edge of the image. Pixels
/// marked `GC_BGD` or `GC_FGD` never change.
///
/// The first mixtures come from k-means with a fixed seed: the result is
/// reproducible, but not pixel for pixel the one of OpenCV, whose k-means
/// starts elsewhere.
///
/// # Arguments
/// * `image` - 3-channel colour image (CHW), with values up to 255. An image
///   without a value above 1 is taken to range from 0 to 1.
/// * `mask`  - 1-channel `u8` tensor (same H x W). Values: 0=BGD, 1=FGD, 2=PR_BGD, 3=PR_FGD.
/// * `rect`  - Bounding rectangle `(x, y, w, h)`, required when `mode == InitWithRect`;
///   what leaves the image is cut off. Everything outside becomes `GC_BGD`.
/// * `iter_count` - Number of iterations. With 0, only the mask is initialised.
/// * `mode`  - Initialisation mode.
///
/// # Errors
/// [`Error::DimensionMismatch`] if the mask does not have the size of the image;
/// [`Error::InvalidInput`] if the image does not have three channels or has values
/// that are not finite, the rectangle is missing, the mask holds a value above 3,
/// or it has no foreground or no background pixels to learn from.
///
/// # Example
///
/// ```
/// use cv_core::{CpuTensor, TensorShape};
/// use cv_imgproc::segmentation::{GC_PR_FGD, GrabCutMode, grab_cut};
///
/// // A bright square in the middle of a dark image, and a rectangle around it.
/// let square = |i: usize| (8..16).contains(&(i % 24)) && (8..16).contains(&(i / 24 % 24));
/// let data = (0..3 * 24 * 24).map(|i| if square(i) { 220.0 } else { 40.0 }).collect();
/// let image: CpuTensor<f32> = CpuTensor::from_vec(data, TensorShape::new(3, 24, 24))?;
/// let mut mask = CpuTensor::from_vec(vec![0; 24 * 24], TensorShape::new(1, 24, 24))?;
///
/// let rect = Some((3, 3, 18, 18));
/// grab_cut(&image, &mut mask, rect, 5, GrabCutMode::InitWithRect)?;
/// let object = mask.as_slice()?.iter().filter(|&&v| v == GC_PR_FGD).count();
/// assert_eq!(object, 8 * 8);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn grab_cut<T: Float>(
    image: &CpuTensor<T>,
    mask: &mut CpuTensor<u8>,
    rect: Option<(u32, u32, u32, u32)>,
    iter_count: u32,
    mode: GrabCutMode,
) -> Result<()> {
    let (c, h, w) = image.shape.chw();
    if c != 3 {
        return Err(Error::InvalidInput(
            "GrabCut requires a 3-channel image".into(),
        ));
    }
    if mask.shape.channels != 1 || mask.shape.height != h || mask.shape.width != w {
        return Err(Error::DimensionMismatch(
            "Mask dimensions must match image spatial dimensions (1, H, W)".into(),
        ));
    }
    let colours = colours(image.as_slice()?, w * h)?;
    let mask = mask.as_mut_slice()?;
    if mode == GrabCutMode::InitWithRect {
        let rect = rect
            .ok_or_else(|| Error::InvalidInput("rect is required for InitWithRect mode".into()))?;
        fill_rectangle(mask, w, rect);
    }
    if let Some(v) = mask.iter().find(|&&v| v > GC_PR_FGD) {
        return Err(Error::InvalidInput(format!(
            "GrabCut mask holds {v}, which is none of its values 0 to 3"
        )));
    }

    let first = |foreground: bool| {
        let samples: Vec<Colour> = colours
            .iter()
            .zip(&*mask)
            .filter(|&(_, &v)| is_foreground(v) == foreground)
            .map(|(colour, _)| *colour)
            .collect();
        Mixture::from_kmeans(&samples).ok_or_else(|| {
            let side = if foreground {
                "foreground"
            } else {
                "background"
            };
            Error::InvalidInput(format!("GrabCut mask has no {side} pixels"))
        })
    };
    let mut models = [first(false)?, first(true)?];
    let links = links(&colours, w);
    for _ in 0..iter_count {
        let parts: Vec<u8> = colours
            .par_iter()
            .zip(&*mask)
            .map(|(colour, &v)| models[usize::from(is_foreground(v))].best_part(colour))
            .collect();
        let learn = |foreground: bool| {
            Mixture::learn(&colours, |i| {
                (is_foreground(mask[i]) == foreground).then_some(usize::from(parts[i]))
            })
        };
        // A side that has lost its last pixel cannot win any back.
        let (Some(background), Some(foreground)) = (learn(false), learn(true)) else {
            break;
        };
        models = [background, foreground];
        let terminals: Vec<f32> = colours
            .par_iter()
            .zip(&*mask)
            .map(|(colour, &v)| match v {
                GC_BGD => -LAMBDA as f32,
                GC_FGD => LAMBDA as f32,
                _ => (models[0].cost(colour) - models[1].cost(colour)) as f32,
            })
            .collect();
        for (v, inside) in mask.iter_mut().zip(source_side(w, &links, &terminals)) {
            if *v >= GC_PR_BGD {
                *v = if inside { GC_PR_FGD } else { GC_PR_BGD };
            }
        }
    }
    Ok(())
}

fn is_foreground(v: u8) -> bool {
    v == GC_FGD || v == GC_PR_FGD
}

fn fill_rectangle(mask: &mut [u8], width: usize, (x, y, w, h): (u32, u32, u32, u32)) {
    let columns = x as usize..(x as usize).saturating_add(w as usize);
    let rows = y as usize..(y as usize).saturating_add(h as usize);
    for (i, v) in mask.iter_mut().enumerate() {
        let inside = columns.contains(&(i % width)) && rows.contains(&(i / width));
        *v = if inside { GC_PR_FGD } else { GC_BGD };
    }
}

/// The colour of each pixel, scaled so that the values reach at most 255 and
/// the noise added to a singular covariance suits them.
fn colours<T: Float>(planes: &[T], pixels: usize) -> Result<Vec<Colour>> {
    let peak = planes
        .par_iter()
        .map(|&v| v.to_f64().abs())
        .reduce(|| 0.0, |a, b| if a >= b || a.is_nan() { a } else { b });
    if !peak.is_finite() {
        return Err(Error::InvalidInput(
            "GrabCut image has values that are not finite".into(),
        ));
    }
    let scale = match peak {
        p if p <= 1.0 => 255.0,
        p if p <= 255.0 => 1.0,
        p => 255.0 / p,
    };
    Ok((0..pixels)
        .into_par_iter()
        .map(|i| Colour::from_fn(|c, _| planes[c * pixels + i].to_f64() * scale))
        .collect())
}

/// The cost of a border between neighbours, `GAMMA * exp(-beta * d^2)` with the
/// distance `d` of their colours, and less by `sqrt(2)` on a diagonal. `beta`
/// adapts it to the contrast of the image: it is one over twice the mean `d^2`.
fn links(colours: &[Colour], width: usize) -> Vec<Links> {
    let height = colours.len() / width.max(1);
    let neighbour = |i: usize, direction: usize| {
        let (dx, dy) = STEPS[direction];
        let x = (i % width).wrapping_add_signed(dx);
        let y = (i / width).wrapping_add_signed(dy);
        (x < width && y < height).then(|| &colours[y * width + x])
    };
    let distance = |i: usize, direction: usize| {
        neighbour(i, direction).map(|other| (colours[i] - other).norm_squared())
    };
    let sums: Vec<(f64, usize)> = pieces(colours.len())
        .map(|piece| {
            piece
                .flat_map(|i| (0..4).filter_map(move |d| distance(i, d)))
                .fold((0.0, 0), |(sum, count), d| (sum + d, count + 1))
        })
        .collect();
    let (sum, count) = sums
        .iter()
        .fold((0.0, 0), |(s, n), (sum, count)| (s + sum, n + count));
    let beta = if sum > 0.0 {
        count as f64 / (2.0 * sum)
    } else {
        0.0
    };
    (0..colours.len())
        .into_par_iter()
        .map(|i| {
            std::array::from_fn(|direction| {
                let length = [1.0, std::f64::consts::SQRT_2][direction % 2];
                distance(i, direction).map_or(0.0, |d| (GAMMA / length * (-beta * d).exp()) as f32)
            })
        })
        .collect()
}

/// The numbers below `count` in pieces of fixed size.
fn pieces(count: usize) -> impl IndexedParallelIterator<Item = std::ops::Range<usize>> {
    (0..count.div_ceil(PIECE))
        .into_par_iter()
        .map(move |k| k * PIECE..((k + 1) * PIECE).min(count))
}

/// Number, sum, and sum of the outer products of some colours.
#[derive(Clone, Copy, Default)]
struct Sums {
    count: f64,
    sum: Colour,
    products: Matrix3<f64>,
}

/// The [`Sums`] of each part, over the colours that `part_of` puts into one.
fn sums(colours: &[Colour], part_of: impl Fn(usize) -> Option<usize> + Sync) -> [Sums; COMPONENTS] {
    let partial: Vec<[Sums; COMPONENTS]> = pieces(colours.len())
        .map(|piece| {
            let mut sums = [Sums::default(); COMPONENTS];
            for i in piece {
                if let Some(part) = part_of(i) {
                    let (colour, sums) = (&colours[i], &mut sums[part]);
                    sums.count += 1.0;
                    sums.sum += colour;
                    sums.products += colour * colour.transpose();
                }
            }
            sums
        })
        .collect();
    let mut total = [Sums::default(); COMPONENTS];
    for piece in &partial {
        for (total, part) in total.iter_mut().zip(piece) {
            total.count += part.count;
            total.sum += part.sum;
            total.products += part.products;
        }
    }
    total
}

struct Gaussian {
    /// Logarithm of the weight over the square root of the determinant.
    log_scale: f64,
    mean: Colour,
    inverse: Matrix3<f64>,
}

impl Gaussian {
    /// `total` is the number of colours in all parts.
    fn new(sums: &Sums, total: f64) -> Self {
        let mean = sums.sum / sums.count;
        let covariance = sums.products / sums.count - mean * mean.transpose();
        let spread = covariance.trace().abs() / 3.0;
        // A part of one colour, or of colours on a line or plane, is given
        // some noise in all directions, as in OpenCV.
        let mut noise = 0.0;
        loop {
            let noisy = covariance + Matrix3::identity() * noise;
            if let Some(cholesky) = noisy.cholesky()
                && cholesky.determinant() > (1e-13 * spread.powi(3)).max(5e-7)
            {
                let weight = sums.count / total;
                return Gaussian {
                    log_scale: weight.ln() - 0.5 * cholesky.determinant().ln(),
                    mean,
                    inverse: cholesky.inverse(),
                };
            }
            noise = if noise == 0.0 { 0.01 } else { noise * 10.0 };
        }
    }

    /// Logarithm of the weighted density, without the constant that all
    /// Gaussians share.
    fn log_density(&self, colour: &Colour) -> f64 {
        let d = colour - self.mean;
        self.log_scale - 0.5 * d.dot(&(self.inverse * d))
    }
}

/// The colours of one side. There is at least one part.
struct Mixture {
    parts: Vec<Gaussian>,
}

impl Mixture {
    /// Learn from the colours that `part_of` puts into a part. `None` if there
    /// are none.
    fn learn(colours: &[Colour], part_of: impl Fn(usize) -> Option<usize> + Sync) -> Option<Self> {
        let sums = sums(colours, part_of);
        let total: f64 = sums.iter().map(|s| s.count).sum();
        let parts: Vec<Gaussian> = sums
            .iter()
            .filter(|s| s.count > 0.0)
            .map(|s| Gaussian::new(s, total))
            .collect();
        (!parts.is_empty()).then_some(Mixture { parts })
    }

    /// Learn from clusters of the samples.
    fn from_kmeans(samples: &[Colour]) -> Option<Self> {
        let mut centres = spread_centres(samples);
        let mut nearest = vec![0u8; samples.len()];
        for _ in 0..KMEANS_ROUNDS {
            nearest = samples
                .par_iter()
                .map(|sample| closest(sample, &centres).0 as u8)
                .collect();
            let sums = sums(samples, |i| Some(usize::from(nearest[i])));
            let before = centres.clone();
            for (centre, sums) in centres.iter_mut().zip(&sums) {
                if sums.count > 0.0 {
                    *centre = sums.sum / sums.count;
                }
            }
            if centres == before {
                break;
            }
        }
        Self::learn(samples, |i| Some(usize::from(nearest[i])))
    }

    /// The part a colour most likely comes from.
    fn best_part(&self, colour: &Colour) -> u8 {
        let mut best = (0, f64::NEG_INFINITY);
        for (k, part) in self.parts.iter().enumerate() {
            let density = part.log_density(colour);
            if density > best.1 {
                best = (k as u8, density);
            }
        }
        best.0
    }

    /// Minus the logarithm of the density. Relative to the largest term, so
    /// that it stays finite where every density underflows.
    fn cost(&self, colour: &Colour) -> f64 {
        let mut logs = [f64::NEG_INFINITY; COMPONENTS];
        for (log, part) in logs.iter_mut().zip(&self.parts) {
            *log = part.log_density(colour);
        }
        let largest = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = logs.iter().map(|log| (log - largest).exp()).sum();
        -(largest + sum.ln())
    }
}

/// Number and squared distance of the closest centre.
fn closest(sample: &Colour, centres: &[Colour]) -> (usize, f64) {
    let mut best = (0, f64::INFINITY);
    for (k, centre) in centres.iter().enumerate() {
        let distance = (sample - centre).norm_squared();
        if distance < best.1 {
            best = (k, distance);
        }
    }
    best
}

/// Up to [`COMPONENTS`] different samples, drawn as in k-means++: with a
/// probability that grows with the squared distance to those drawn before.
fn spread_centres(samples: &[Colour]) -> Vec<Colour> {
    let mut rng = StdRng::seed_from_u64(0);
    let mut centres = Vec::with_capacity(COMPONENTS);
    // Every sample is as good as any other for the first.
    let mut distances = vec![1.0; samples.len()];
    while centres.len() < COMPONENTS {
        let total: f64 = distances.iter().sum();
        let mut left = rng.random::<f64>() * total;
        let drawn = distances.iter().position(|&d| {
            left -= d;
            d > 0.0 && left <= 0.0
        });
        // Rounding may leave a rest after the last sample.
        let Some(drawn) = drawn.or_else(|| distances.iter().rposition(|&d| d > 0.0)) else {
            break;
        };
        let centre = samples[drawn];
        let first = centres.is_empty();
        centres.push(centre);
        distances
            .par_iter_mut()
            .zip(samples)
            .for_each(|(d, sample)| {
                let distance = (sample - centre).norm_squared();
                *d = if first { distance } else { d.min(distance) };
            });
    }
    centres
}
