//! Haar Cascade Face Detection
//!
//! Implementation of the Viola-Jones object detection framework
//! using Haar-like features and boosted cascades.

use cv_core::{Error, Rect, Result};
use image::GrayImage;
use rayon::prelude::*;

mod group;
pub use group::group_rectangles;

/// `GROUP_EPS` of OpenCV's `detectMultiScale`.
const GROUP_EPS: f32 = 0.2;
/// Windows whose grey values vary less than this (standard deviation) are
/// rejected without being evaluated, as in OpenCV.
const MIN_STD_DEV: f64 = 10.0;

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
    /// Decision threshold for this stage. (OpenCV lowers the `stageThreshold`
    /// of a cascade file by 1e-5 when it loads it.)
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
/// - Multiple weighted rectangular regions (positive and negative weights),
///   in pixels of the unscaled window, which they must not leave
/// - A decision threshold for splitting responses
/// - Left and right values (branch weights in the boosted tree)
pub struct HaarFeature {
    /// Rectangles and their weights (positive/negative contributions)
    pub rects: Vec<(Rect, f32)>, // (rectangle, weight)
    /// Feature response threshold for decision splitting, in OpenCV's units:
    /// the `internalNodes` threshold of a cascade file. The response is the
    /// weighted sum of the pixels divided by `area * std`, the pixel count and
    /// the standard deviation of the window without its outermost pixels.
    pub threshold: f32,
    /// Weight if feature response is below threshold
    pub left_val: f32,
    /// Weight if feature response is above or equal to threshold
    pub right_val: f32,
}

impl HaarCascade {
    /// Detect objects in image using Haar cascade classifier
    ///
    /// Slides the window over the image at growing scales and evaluates the
    /// stages at each position until one rejects it, then merges the
    /// overlapping hits. As in OpenCV's `detectMultiScale`, windows with
    /// hardly any contrast (a standard deviation of 10 grey levels or less)
    /// are rejected.
    ///
    /// Where OpenCV shrinks the image, this enlarges the rectangles, so the
    /// windows found differ slightly between the two at scales above 1.
    /// OpenCV also skips the position after one that the first stage rejected;
    /// here every position is evaluated.
    ///
    /// # Arguments
    ///
    /// * `image` - Input grayscale image (any dimensions)
    /// * `scale_factor` - Multiplicative scale increase per iteration
    ///   (typically 1.05-1.4), greater than 1 as in OpenCV. Smaller values are
    ///   slower but miss less.
    /// * `min_neighbors` - Hits on one object cluster around it. Each cluster
    ///   ([`group_rectangles`]) is reported once, if it has more than this
    ///   many hits. OpenCV's default is 3. With 0 the single hits are returned.
    ///
    /// # Returns
    ///
    /// The bounding rectangles of the objects, in image coordinates.
    ///
    /// # Errors
    ///
    /// `InvalidInput` if `scale_factor` is not greater than 1, if the window is
    /// smaller than 3x3 pixels, or if a rectangle of a feature leaves it.
    pub fn detect(
        &self,
        image: &GrayImage,
        scale_factor: f32,
        min_neighbors: u32,
    ) -> Result<Vec<Rect>> {
        // Any other factor never leaves the first scale.
        if !(scale_factor > 1.0) {
            return Err(Error::InvalidInput(format!(
                "haar cascade scale_factor must be greater than 1, got {scale_factor}"
            )));
        }
        self.validate()?;

        let sums = IntegralImage::new(image, u64::from);
        let squares = IntegralImage::new(image, |v| u64::from(v) * u64::from(v));

        let mut hits = Vec::new();
        let (img_w, img_h) = image.dimensions();

        let mut scale = 1.0f32;
        while (scale * self.size.0 as f32) <= img_w as f32
            && (scale * self.size.1 as f32) <= img_h as f32
        {
            let window = ScaledWindow::new(self, scale);
            let step = (scale * 2.0) as u32;

            // The last valid position is `img - win`, where the window's
            // right/bottom edge is flush with the image edge. An exclusive
            // `0..img - win` never evaluates it, so an object ending exactly
            // at the frame border is invisible. The loop condition above
            // guarantees `win <= img`, so the inclusive bound is non-negative.
            let (win_w, win_h) = window.size;
            let rows = (img_h - win_h) / step + 1;
            let found: Vec<Rect> = (0..rows)
                .into_par_iter()
                .flat_map_iter(|row| {
                    let (window, sums, squares) = (&window, &sums, &squares);
                    let y = row * step;
                    (0..=img_w - win_w)
                        .step_by(step as usize)
                        .filter(move |&x| self.accepts(window, sums, squares, x, y))
                        .map(move |x| Rect::new(x as f32, y as f32, win_w as f32, win_h as f32))
                })
                .collect();
            hits.extend(found);
            scale *= scale_factor;
        }

        Ok(group_rectangles(&hits, min_neighbors as usize, GROUP_EPS)
            .into_iter()
            .map(|(rect, _)| rect)
            .collect())
    }

    fn validate(&self) -> Result<()> {
        let (w, h) = self.size;
        if w < 3 || h < 3 {
            return Err(Error::InvalidInput(format!(
                "haar cascade window must be at least 3x3 pixels, got {w}x{h}"
            )));
        }
        let mut rects = self
            .stages
            .iter()
            .flat_map(|stage| &stage.features)
            .flat_map(|feature| &feature.rects);
        let inside = |start: f32, length: f32, size: u32| {
            start >= 0.0 && length >= 0.0 && start + length <= size as f32
        };
        match rects.find(|(r, _)| !(inside(r.x, r.w, w) && inside(r.y, r.h, h))) {
            Some((r, _)) => Err(Error::InvalidInput(format!(
                "haar cascade feature rectangle {r:?} leaves the {w}x{h} window"
            ))),
            None => Ok(()),
        }
    }

    /// Whether the window at `(x, y)` passes every stage.
    fn accepts(
        &self,
        window: &ScaledWindow,
        sums: &IntegralImage,
        squares: &IntegralImage,
        x: u32,
        y: u32,
    ) -> bool {
        let pixels = f64::from(window.inner.w * window.inner.h);
        let mean = window.inner.sum(sums, x, y) as f64 / pixels;
        let variance = window.inner.sum(squares, x, y) as f64 / pixels - mean * mean;
        if variance <= MIN_STD_DEV * MIN_STD_DEV {
            return false;
        }
        // Responses are in units of the unscaled window, and so is the area.
        let area = f64::from((self.size.0 - 2) * (self.size.1 - 2));
        let to_response = 1.0 / (area * variance.sqrt());

        let mut rects = window.rects.as_slice();
        self.stages.iter().all(|stage| {
            let mut stage_sum = 0.0f32;
            for feature in &stage.features {
                let (own, rest) = rects.split_at(feature.rects.len());
                rects = rest;
                let response = feature_sum(own, sums, x, y) * to_response;
                stage_sum += if response < f64::from(feature.threshold) {
                    feature.left_val
                } else {
                    feature.right_val
                };
            }
            stage_sum >= stage.threshold
        })
    }
}

/// The weighted sum of a feature's rectangles in the window at `(x, y)`.
fn feature_sum(rects: &[(PixelRect, f64)], sums: &IntegralImage, x: u32, y: u32) -> f64 {
    rects
        .iter()
        .map(|(r, weight)| r.sum(sums, x, y) as f64 * weight)
        .sum()
}

/// The cascade's window and rectangles at one scale, in whole pixels.
struct ScaledWindow {
    size: (u32, u32),
    /// The window without its outermost pixels, for the contrast.
    inner: PixelRect,
    /// The rectangles of all features, in the order of the stages, with their
    /// weights.
    ///
    /// The thresholds were trained at scale 1, where a rectangle covers
    /// `r.w * r.h` pixels. A scaled rectangle covers `scale^2` times as many,
    /// and not exactly, because its sides are cut to whole pixels. Each weight
    /// therefore brings the sum back to the trained area. That is OpenCV's
    /// `weight / area` scaling, and it keeps a feature whose weights cancel at
    /// zero on a flat patch at every scale.
    rects: Vec<(PixelRect, f64)>,
}

impl ScaledWindow {
    fn new(cascade: &HaarCascade, scale: f32) -> Self {
        let size = (
            (cascade.size.0 as f32 * scale) as u32,
            (cascade.size.1 as f32 * scale) as u32,
        );
        // Rounding must not push a rectangle out of the window.
        let cut = |x: f32, y: f32, w: f32, h: f32| {
            let (x, y) = (
                ((x * scale) as u32).min(size.0),
                ((y * scale) as u32).min(size.1),
            );
            PixelRect {
                x,
                y,
                w: ((w * scale) as u32).min(size.0 - x),
                h: ((h * scale) as u32).min(size.1 - y),
            }
        };
        let rects = cascade
            .stages
            .iter()
            .flat_map(|stage| &stage.features)
            .flat_map(|feature| &feature.rects)
            .map(|(r, weight)| {
                let scaled = cut(r.x, r.y, r.w, r.h);
                let pixels = f64::from(scaled.w) * f64::from(scaled.h);
                let trained = f64::from(r.w) * f64::from(r.h);
                let to_trained_area = if pixels > 0.0 { trained / pixels } else { 0.0 };
                (scaled, f64::from(*weight) * to_trained_area)
            })
            .collect();
        let inner = cut(
            1.0,
            1.0,
            (cascade.size.0 - 2) as f32,
            (cascade.size.1 - 2) as f32,
        );
        Self { size, inner, rects }
    }
}

/// A rectangle of whole pixels, relative to a window.
struct PixelRect {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

impl PixelRect {
    /// Sum over the rectangle in the window at `(x, y)`, in O(1).
    fn sum(&self, integral: &IntegralImage, x: u32, y: u32) -> u64 {
        integral.rect_sum(x + self.x, y + self.y, self.w, self.h)
    }
}

/// Integral image `I` with an extra zero row and column: `I(x, y)` is the sum
/// of all values above and to the left of `(x, y)`. `u64`, because sums of
/// pixels overflow `u32` past about 17 megapixels.
struct IntegralImage {
    data: Vec<u64>,
    width: usize, // src_width + 1
}

impl IntegralImage {
    fn new(src: &GrayImage, value: impl Fn(u8) -> u64) -> Self {
        let (w, h) = (src.width() as usize, src.height() as usize);
        let width = w + 1;
        let mut data = vec![0u64; width * (h + 1)];
        for (y, row) in src.as_raw().chunks_exact(w.max(1)).enumerate() {
            let (above, below) = data.split_at_mut((y + 1) * width);
            let above = &above[y * width..];
            let mut row_sum = 0;
            for (x, &v) in row.iter().enumerate() {
                row_sum += value(v);
                below[x + 1] = above[x + 1] + row_sum;
            }
        }
        Self { data, width }
    }

    fn rect_sum(&self, x: u32, y: u32, w: u32, h: u32) -> u64 {
        let (x0, y0) = (x as usize, y as usize);
        let (x1, y1) = (x0 + w as usize, y0 + h as usize);
        let at = |x: usize, y: usize| self.data[y * self.width + x];
        at(x1, y1) + at(x0, y0) - at(x0, y1) - at(x1, y0)
    }
}

#[cfg(test)]
mod haar_test;
