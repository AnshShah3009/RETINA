use image::GrayImage;
use rayon::prelude::*;
use std::f32::consts::PI;

/// Largest value of a block histogram before the second normalisation
/// (`HOGDescriptor::L2HysThreshold`).
const L2_HYS_THRESHOLD: f32 = 0.2;

/// Parameters for HOG (Histogram of Oriented Gradients) descriptor computation.
pub struct HogParams {
    /// Width/height in pixels of each HOG cell.
    pub cell_size: usize,
    /// Number of cells per block edge (block is `block_size × block_size` cells).
    pub block_size: usize,
    /// Number of orientation bins per cell histogram (unsigned gradients, 0–180°).
    pub n_bins: usize,
    /// Take gradients of the square root of the grey values (OpenCV's
    /// `gammaCorrection`).
    pub gamma_correction: bool,
}

impl Default for HogParams {
    /// The parameters of a default `cv::HOGDescriptor`.
    fn default() -> Self {
        Self {
            cell_size: 8,
            block_size: 2, // 2x2 cells
            n_bins: 9,
            gamma_correction: true,
        }
    }
}

/// Compute the HOG descriptor for a grayscale image, as OpenCV's
/// `HOGDescriptor::compute` for one window over all complete cells.
///
/// That is a `HOGDescriptor` whose `winSize` is the image size rounded down to
/// whole cells and whose `blockStride` is one cell, with OpenCV's other
/// defaults. The gradient of a pixel votes with its magnitude for the two
/// nearest orientation bins of the (up to four) nearest cells of each block
/// that covers it, weighted by a Gaussian around the block's centre. Each block
/// is normalised by L2-Hys: to unit length, cut at 0.2, to unit length again.
///
/// The order is OpenCV's too: blocks column by column, the cells of a block
/// column by column, then the bins. A linear SVM trained for `HOGDescriptor`
/// (its default people detector takes a 64x128 window and the default
/// parameters) can be applied to the result.
///
/// Empty when the image holds no complete block, or a size in `params` is 0.
///
/// ```
/// use cv_objdetect::hog::{HogParams, compute_hog};
///
/// let window = image::GrayImage::from_fn(64, 128, |x, y| image::Luma([(2 * x + y / 2) as u8]));
/// let descriptor = compute_hog(&window, &HogParams::default());
/// // 7 x 15 blocks of 2 x 2 cells with 9 bins.
/// assert_eq!(descriptor.len(), 3780);
/// ```
pub fn compute_hog(image: &GrayImage, params: &HogParams) -> Vec<f32> {
    let &HogParams {
        cell_size,
        block_size,
        n_bins,
        gamma_correction,
    } = params;
    if cell_size == 0 || block_size == 0 || n_bins == 0 {
        return Vec::new();
    }
    let width = image.width() as usize;
    let cells_x = width / cell_size;
    let cells_y = image.height() as usize / cell_size;
    if block_size > cells_x || block_size > cells_y {
        return Vec::new();
    }
    let blocks_x = cells_x - block_size + 1;
    let blocks_y = cells_y - block_size + 1;
    let block_len = block_size * block_size * n_bins;

    let votes = gradient_votes(image, n_bins, gamma_correction);
    let shares = block_shares(cell_size, block_size, n_bins, width);
    let mut descriptor = vec![0.0f32; blocks_x * blocks_y * block_len];
    descriptor
        .par_chunks_mut(blocks_y * block_len)
        .enumerate()
        .for_each(|(bx, column)| {
            for (by, block) in column.chunks_mut(block_len).enumerate() {
                let votes = &votes[(by * width + bx) * cell_size..];
                for share in &shares {
                    let vote = &votes[share.pixel];
                    for (bin, magnitude) in vote.bins.into_iter().zip(vote.magnitudes) {
                        block[share.cell + bin as usize] += share.weight * magnitude;
                    }
                }
                normalize_l2_hys(block);
            }
        });
    descriptor
}

/// The gradient of one pixel, split between the two nearest orientation bins.
#[derive(Clone, Default)]
struct Vote {
    bins: [u32; 2],
    magnitudes: [f32; 2],
}

/// `HOGDescriptor::computeGradient`: central differences with a border that
/// mirrors the image without repeating its edge (`BORDER_REFLECT_101`). Bin
/// `b` is centred on `(b + 0.5) * 180 / n_bins` degrees.
fn gradient_votes(image: &GrayImage, n_bins: usize, gamma_correction: bool) -> Vec<Vote> {
    let (width, height) = (image.width() as usize, image.height() as usize);
    let level: Vec<f32> = (0..=255u8)
        .map(|v| {
            let v = f32::from(v);
            if gamma_correction { v.sqrt() } else { v }
        })
        .collect();
    let level = |v: u8| level[usize::from(v)];
    let row = |y: usize| &image.as_raw()[y * width..(y + 1) * width];
    let mut votes = vec![Vote::default(); width * height];
    votes
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, votes)| {
            let (above, below) = mirrored_neighbours(y, height);
            let (above, here, below) = (row(above), row(y), row(below));
            for (x, vote) in votes.iter_mut().enumerate() {
                let (left, right) = mirrored_neighbours(x, width);
                let gx = level(here[right]) - level(here[left]);
                let gy = level(below[x]) - level(above[x]);
                let magnitude = (gx * gx + gy * gy).sqrt();
                // Opposite gradients differ by `n_bins` here, so they share
                // their bins.
                let position = gy.atan2(gx) * (n_bins as f32 / PI) - 0.5;
                let bin = position.floor();
                let share = position - bin;
                let bin = (bin as i64).rem_euclid(n_bins as i64) as usize;
                vote.bins = [bin as u32, ((bin + 1) % n_bins) as u32];
                vote.magnitudes = [magnitude * (1.0 - share), magnitude * share];
            }
        });
    votes
}

/// The indices before and after `i`, mirrored at the ends of `0..len`.
fn mirrored_neighbours(i: usize, len: usize) -> (usize, usize) {
    let last = len - 1;
    let before = if i == 0 { 1.min(last) } else { i - 1 };
    let after = if i == last {
        last.saturating_sub(1)
    } else {
        i + 1
    };
    (before, after)
}

/// What a pixel of a block gives to one cell of it.
struct Share {
    /// Offset in the image from the block's first pixel.
    pixel: usize,
    /// Offset of the cell's histogram in the block.
    cell: usize,
    weight: f32,
}

/// The shares of all pixels of a block, the same for every block: the Gaussian
/// weight times the bilinear weights of the nearest cells inside the block.
fn block_shares(cell_size: usize, block_size: usize, n_bins: usize, width: usize) -> Vec<Share> {
    let side = cell_size * block_size;
    let sigma = side as f32 / 4.0;
    // Along one axis: pixel, cell and weight.
    let axis: Vec<(usize, usize, f32)> = (0..side)
        .flat_map(|i| {
            let from_centre = i as f32 - side as f32 / 2.0;
            let gauss = (-from_centre * from_centre / (2.0 * sigma * sigma)).exp();
            let position = (i as f32 + 0.5) / cell_size as f32 - 0.5;
            let first = position.floor();
            let share = position - first;
            [(first, 1.0 - share), (first + 1.0, share)]
                .into_iter()
                .filter(|&(cell, _)| cell >= 0.0 && cell < block_size as f32)
                .map(move |(cell, weight)| (i, cell as usize, gauss * weight))
        })
        .collect();
    axis.iter()
        .flat_map(|&(y, cell_y, weight_y)| {
            axis.iter().map(move |&(x, cell_x, weight_x)| Share {
                pixel: y * width + x,
                cell: (cell_x * block_size + cell_y) * n_bins,
                weight: weight_x * weight_y,
            })
        })
        .collect()
}

/// `HOGCache::normalizeBlockHistogram`, with OpenCV's regularisation: a block
/// without gradients stays 0.
fn normalize_l2_hys(block: &mut [f32]) {
    let norm = |block: &[f32]| block.iter().map(|v| v * v).sum::<f32>().sqrt();
    let scale = 1.0 / (norm(block) + 0.1 * block.len() as f32);
    for v in block.iter_mut() {
        *v = (*v * scale).min(L2_HYS_THRESHOLD);
    }
    let scale = 1.0 / (norm(block) + 1e-3);
    for v in block.iter_mut() {
        *v *= scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn create_test_image() -> GrayImage {
        let mut img = GrayImage::new(64, 128);
        for y in 0..128 {
            for x in 0..64 {
                let val = ((x / 8 + y / 8) % 2 * 255) as u8;
                img.put_pixel(x, y, Luma([val]));
            }
        }
        img
    }

    fn create_uniform_image() -> GrayImage {
        GrayImage::from_pixel(64, 128, Luma([128]))
    }

    #[test]
    fn test_hog_params_default() {
        let params = HogParams::default();
        assert_eq!(params.cell_size, 8);
        assert_eq!(params.block_size, 2);
        assert_eq!(params.n_bins, 9);
    }

    #[test]
    fn test_compute_hog_basic() {
        let img = create_test_image();
        let params = HogParams::default();
        let descriptor = compute_hog(&img, &params);

        assert!(!descriptor.is_empty());
    }

    #[test]
    fn test_compute_hog_descriptor_size() {
        let img = create_test_image();
        let params = HogParams::default();
        let descriptor = compute_hog(&img, &params);

        let n_cells_x = 64 / 8;
        let n_cells_y = 128 / 8;
        let n_blocks_x = n_cells_x - 2 + 1;
        let n_blocks_y = n_cells_y - 2 + 1;
        let block_dim = 2 * 2 * 9;
        let expected_size = n_blocks_x * n_blocks_y * block_dim;

        assert_eq!(descriptor.len(), expected_size);
    }

    #[test]
    fn test_compute_hog_uniform_image() {
        let img = create_uniform_image();
        let params = HogParams::default();
        let descriptor = compute_hog(&img, &params);

        assert!(!descriptor.is_empty());
        let has_nonzero: bool = descriptor.iter().any(|&v| v > 0.0);
        assert!(!has_nonzero, "Uniform image should produce zero gradients");
    }

    #[test]
    fn test_compute_hog_custom_params() {
        let img = create_test_image();
        let params = HogParams {
            cell_size: 16,
            block_size: 3,
            n_bins: 12,
            ..Default::default()
        };
        let descriptor = compute_hog(&img, &params);

        // 2 x 6 blocks of 3 x 3 cells.
        assert_eq!(descriptor.len(), 2 * 6 * 9 * 12);
    }

    fn vertical_edge(left: u8, right: u8) -> GrayImage {
        let (width, height) = (8u32, 8u32);
        let mut img = GrayImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let v = if x < width / 2 { left } else { right };
                img.put_pixel(x, y, Luma([v]));
            }
        }
        img
    }

    /// `atan2(0, -1)` is 180°, the same unsigned orientation as 0°: an edge and
    /// its negative have the same descriptor. 0° lies halfway between the
    /// centres of the first bin (10°) and the last one (170°).
    #[test]
    fn opposite_gradients_have_the_same_descriptor() {
        let params = HogParams {
            block_size: 1,
            gamma_correction: false,
            ..Default::default()
        };
        let right = compute_hog(&vertical_edge(0, 255), &params);
        let left = compute_hog(&vertical_edge(255, 0), &params);
        for (r, l) in right.iter().zip(&left) {
            assert!((r - l).abs() < 1e-5, "{right:?} against {left:?}");
        }
        // Two equal bins, both cut at 0.2 and scaled to unit length again.
        for bin in [0, 8] {
            assert!((right[bin] - 0.5f32.sqrt()).abs() < 3e-3, "{right:?}");
        }
        assert!(right[1..8].iter().all(|&v| v < 1e-5), "{right:?}");
    }

    /// A 4×16 image with cell size 8 has no cell column.
    #[test]
    fn image_narrower_than_a_cell_returns_empty_descriptor() {
        let img = GrayImage::new(4, 16);
        let descriptor = compute_hog(&img, &HogParams::default());
        assert!(descriptor.is_empty());
    }
}
