//! Haar Cascade Face Detection
//!
//! Implementation of the Viola-Jones object detection framework
//! using Haar-like features and boosted cascades.

use cv_core::{Error, Rect, Result};
use image::GrayImage;

/// Squared integral image for variance normalization (uses u64 to avoid overflow).
struct SquaredIntegralImage {
    data: Vec<u64>,
    width: usize, // integral image width (src_width + 1)
}

/// Haar Cascade Classifier for object detection
///
/// Implements the Viola-Jones cascade classifier using Haar-like features.
/// A cascade of decision trees enables fast detection by rejecting non-object
/// regions early in the pipeline.
///
/// # Algorithm Overview
///
/// The cascade evaluates a series of stages, each containing a set of boosted
/// Haar features. Detection succeeds only if a window passes all stages.
/// Multi-scale detection is performed by evaluating at different scales.
///
/// # Usage
///
/// ```no_run
/// # use cv_objdetect::haar_cascade::HaarCascade;
/// # use image::GrayImage;
/// let cascade = HaarCascade { stages: vec![], size: (24, 24) };
/// let image = GrayImage::new(640, 480);
/// let detections = cascade.detect(&image, 1.1, 3)?;
/// # Ok::<(), cv_core::Error>(())
/// ```
pub struct HaarCascade {
    /// Cascade stages, evaluated in sequence
    pub stages: Vec<CascadeStage>,
    /// Expected input window size (width, height) for this cascade
    pub size: (u32, u32),
}

/// A single stage in the Haar cascade classifier
///
/// Each stage contains a set of weighted Haar features that are summed to
/// produce a stage response. The window is rejected if this response falls
/// below the stage threshold.
pub struct CascadeStage {
    /// Decision threshold for this stage
    pub threshold: f32,
    /// Haar features evaluated in this stage
    pub features: Vec<HaarFeature>,
}

/// A single Haar-like feature with multiple weighted rectangular regions
///
/// Haar features compute weighted sums of pixel values over axis-aligned
/// rectangles. They approximate local image gradients and are fast to
/// evaluate using integral images.
///
/// # Structure
///
/// A Haar feature consists of:
/// - Multiple weighted rectangular regions (positive and negative weights)
/// - A decision threshold for splitting responses
/// - Left and right values (branch weights in the boosted tree)
pub struct HaarFeature {
    /// Rectangles and their weights (positive/negative contributions)
    pub rects: Vec<(Rect, f32)>, // (rectangle, weight)
    /// Feature response threshold for decision splitting
    pub threshold: f32,
    /// Weight if feature response is below threshold
    pub left_val: f32,
    /// Weight if feature response is above or equal to threshold
    pub right_val: f32,
}

impl HaarCascade {
    /// Detect objects in image using Haar cascade classifier
    ///
    /// Performs multi-scale sliding window detection by evaluating the cascade
    /// classifier at different image scales. Fast rejections occur at early stages
    /// to avoid evaluating expensive later stages.
    ///
    /// # Algorithm Details
    ///
    /// 1. **Integral Image**: Pre-computed for O(1) rectangle sum queries
    /// 2. **Multi-scale Evaluation**: Slides a detection window at increasing scales
    /// 3. **Cascade Evaluation**: Each window evaluated through all stages
    /// 4. **Early Rejection**: Windows failing any stage are immediately rejected
    ///
    /// # Arguments
    ///
    /// * `image` - Input grayscale image (any dimensions)
    ///   - Image should be large enough to contain target objects
    ///   - Recommend minimum dimension ≥ cascade size
    ///
    /// * `scale_factor` - Multiplicative scale increase per iteration (typically 1.05-1.4)
    ///   - Smaller values (1.05) → slower but more detections
    ///   - Larger values (1.4) → faster but may miss detections
    ///   - Typical recommended: 1.1
    ///   - Must be greater than 1, as in OpenCV
    ///
    /// * `_min_neighbors` - Minimum neighbors for grouping (reserved for future use)
    ///   - Currently unused; kept for API compatibility
    ///   - Future versions may implement non-maximal suppression
    ///
    /// # Returns
    ///
    /// * `Ok(Vec<Rect>)` - Detected object bounding rectangles in image coordinates
    ///   - Each rectangle represents one detection
    ///   - Coordinates: (x, y) = top-left, (w, h) = width/height
    ///   - May contain overlapping detections (no grouping applied yet)
    ///
    /// * `Err(Error)` - If computation fails
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` if `scale_factor` is not greater than 1.
    ///
    /// Returns `MemoryError` if:
    /// - Integral image tensor allocation fails
    /// - Tensor data access fails
    ///
    /// # Computational Complexity
    ///
    /// - Integral Image: O(H × W)
    /// - Detection: O(H × W × log_scale(H,W) × S × F)
    ///   - S = number of stages
    ///   - F = average features per stage
    /// - Total: Fast in practice due to early rejections
    ///
    /// # Notes
    ///
    /// - Windows are evaluated on integer pixel boundaries
    /// - Step size increases with scale to reduce redundant evaluations
    /// - No grouping/suppression of overlapping detections
    /// - Cascade trained on specific object class (e.g., frontal faces)
    pub fn detect(
        &self,
        image: &GrayImage,
        scale_factor: f32,
        _min_neighbors: u32,
    ) -> Result<Vec<Rect>> {
        // Any other factor never leaves the first scale.
        if !(scale_factor > 1.0) {
            return Err(Error::InvalidInput(format!(
                "haar cascade scale_factor must be greater than 1, got {scale_factor}"
            )));
        }

        // 1. Compute integral image and squared integral image
        let integral = compute_integral_image(image)?;
        let sq_integral = compute_squared_integral_image(image);

        let mut detections = Vec::new();
        let (img_w, img_h) = image.dimensions();

        let mut scale = 1.0f32;
        while (scale * self.size.0 as f32) <= img_w as f32
            && (scale * self.size.1 as f32) <= img_h as f32
        {
            let win_w = (self.size.0 as f32 * scale) as u32;
            let win_h = (self.size.1 as f32 * scale) as u32;
            let step = (scale * 2.0).max(1.0) as u32;

            // The last valid position is `img - win`, where the window's
            // right/bottom edge is flush with the image edge. An exclusive
            // `0..img - win` never evaluates it, so an object ending exactly
            // at the frame border is invisible. The loop condition above
            // guarantees `win <= img`, so the inclusive bound is non-negative.
            for y in (0..=img_h - win_h).step_by(step as usize) {
                for x in (0..=img_w - win_w).step_by(step as usize) {
                    if self.evaluate_window(&integral, &sq_integral, x, y, win_w, win_h, scale)? {
                        detections.push(Rect::new(x as f32, y as f32, win_w as f32, win_h as f32));
                    }
                }
            }
            scale *= scale_factor;
        }

        // 2. Group detections (min_neighbors) - simplified
        Ok(detections)
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_window(
        &self,
        integral: &IntegralImage,
        sq_integral: &SquaredIntegralImage,
        x: u32,
        y: u32,
        win_w: u32,
        win_h: u32,
        scale: f32,
    ) -> Result<bool> {
        // Compute window variance for normalization
        let area = (win_w * win_h) as f64;
        let win_sum = get_rect_sum(integral, x, y, win_w, win_h)? as f64;
        let win_sq_sum = sq_integral.get_rect_sum(x, y, win_w, win_h) as f64;
        let mean = win_sum / area;
        let variance = (win_sq_sum / area - mean * mean).max(0.0);
        let std_dev = variance.sqrt().max(1.0);

        for stage in &self.stages {
            let mut stage_sum = 0.0f32;
            for feature in &stage.features {
                let feature_sum = feature.evaluate(integral, x, y, scale)?;
                // Normalize feature response by window variance
                let normalized = feature_sum / std_dev as f32;
                // Viola-Jones compares the variance-normalized response
                // against the trained threshold directly; an extra scale^2
                // factor made every decision scale-dependent. `evaluate`
                // already gives the response of the unscaled window.
                stage_sum += if normalized < feature.threshold {
                    feature.left_val
                } else {
                    feature.right_val
                };
            }
            if stage_sum < stage.threshold {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

impl HaarFeature {
    /// Response at window `(ox, oy)` in the units of the unscaled window.
    ///
    /// The thresholds were trained at scale 1, where a rectangle covers
    /// `r.w * r.h` pixels. A scaled rectangle covers `scale^2` times as many,
    /// and not exactly, because its sides are cut to whole pixels. Each sum is
    /// therefore brought back to the trained area. That is OpenCV's
    /// `weight / area` scaling, and it keeps a feature whose weights cancel at
    /// zero on a flat patch at every scale.
    fn evaluate(&self, integral: &IntegralImage, ox: u32, oy: u32, scale: f32) -> Result<f32> {
        let mut sum = 0.0f32;
        for (r, weight) in &self.rects {
            let rx = ox + (r.x * scale) as u32;
            let ry = oy + (r.y * scale) as u32;
            let rw = (r.w * scale) as u32;
            let rh = (r.h * scale) as u32;

            let area = rw as f32 * rh as f32;
            if area == 0.0 {
                continue;
            }
            let to_trained_area = (r.w * r.h) / area;
            sum += get_rect_sum(integral, rx, ry, rw, rh)? as f32 * weight * to_trained_area;
        }
        Ok(sum)
    }
}

/// Compute 2D cumulative sum (integral) image for O(1) rectangular region queries
///
/// The integral image `I(x,y)` equals the sum of all pixels in rectangle from
/// (0,0) to (x,y). Any rectangular region sum can then be computed in O(1) time
/// using three lookups: `I(x1,y1) + I(x0,y0) - I(x1,y0) - I(x0,y1)`.
///
/// # Arguments
///
/// * `src` - Input grayscale image
///
/// # Returns
///
/// * `Ok(Tensor<u64>)` - Integral image with dimensions (1, h+1, w+1)
///   - Extra row/column at index 0 for boundary handling
/// * `Err(MemoryError)` - If tensor allocation fails
///
/// # Algorithm
///
/// Uses 2D prefix sum: `I[y][x] = I[y-1][x] + I[y][x-1] - I[y-1][x-1] + pixel[y][x]`
fn compute_integral_image(src: &GrayImage) -> Result<IntegralImage> {
    let (w, h) = src.dimensions();
    // u64: pixel sums reach 255*W*H, overflowing u32 past ~17 Mpx.
    let mut integral = vec![0u64; (w as usize + 1) * (h as usize + 1)];
    let src_raw = src.as_raw();

    for y in 0..h as usize {
        let mut row_sum = 0u64;
        for x in 0..w as usize {
            row_sum += src_raw[y * w as usize + x] as u64;
            let idx = (y + 1) * (w as usize + 1) + (x + 1);
            integral[idx] = integral[idx - (w as usize + 1)] + row_sum;
        }
    }

    // Plain struct: cv_core's DataType has no u64 variant, so the integral
    // image cannot live in a Tensor (same pattern as SquaredIntegralImage).
    Ok(IntegralImage {
        data: integral,
        width: w as usize + 1,
    })
}

struct IntegralImage {
    data: Vec<u64>,
    width: usize, // src_width + 1
}

impl IntegralImage {
    fn get_rect_sum(&self, x: u32, y: u32, w: u32, h: u32) -> Result<u64> {
        let x0 = x as usize;
        let y0 = y as usize;
        let x1 = (x + w) as usize;
        let y1 = (y + h) as usize;
        let iw = self.width;
        Ok(self.data[y1 * iw + x1] + self.data[y0 * iw + x0]
            - self.data[y1 * iw + x0]
            - self.data[y0 * iw + x1])
    }
}

/// Compute squared integral image for variance normalization
fn compute_squared_integral_image(src: &GrayImage) -> SquaredIntegralImage {
    let (w, h) = src.dimensions();
    let iw = w as usize + 1;
    let mut data = vec![0u64; iw * (h as usize + 1)];
    let src_raw = src.as_raw();

    for y in 0..h as usize {
        let mut row_sum = 0u64;
        for x in 0..w as usize {
            let val = src_raw[y * w as usize + x] as u64;
            row_sum += val * val;
            let idx = (y + 1) * iw + (x + 1);
            data[idx] = data[idx - iw] + row_sum;
        }
    }

    SquaredIntegralImage { data, width: iw }
}

impl SquaredIntegralImage {
    fn get_rect_sum(&self, x: u32, y: u32, w: u32, h: u32) -> u64 {
        let x0 = x as usize;
        let y0 = y as usize;
        let x1 = (x + w) as usize;
        let y1 = (y + h) as usize;
        let iw = self.width;
        self.data[y1 * iw + x1] + self.data[y0 * iw + x0]
            - self.data[y1 * iw + x0]
            - self.data[y0 * iw + x1]
    }
}

/// Compute sum of pixels in axis-aligned rectangle using integral image
///
/// Efficiently computes rectangular region sum in O(1) time using
/// precomputed integral image with four lookups.
///
/// # Arguments
///
/// * `integral` - Precomputed integral image
/// * `x`, `y` - Top-left corner in original image coordinates
/// * `w`, `h` - Rectangle width and height
///
/// # Returns
///
/// Sum of all pixel values in the specified rectangle
fn get_rect_sum(integral: &IntegralImage, x: u32, y: u32, w: u32, h: u32) -> Result<u64> {
    integral.get_rect_sum(x, y, w, h)
}
#[cfg(test)]
mod haar_test;
