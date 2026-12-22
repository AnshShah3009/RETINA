//! Images to network input: the counterpart of `cv2.dnn.blobFromImages`.
//!
//! The result is bit-identical to OpenCV 4.13 for 8-bit images in all three
//! resize modes. That includes `cv::resize`'s fixed-point bilinear arithmetic,
//! which `cv_imgproc::resize` does not reproduce (it computes in floating
//! point and lands within one grey level), and which is why this module has its
//! own resampler. It also resizes, crops, pads, splits the planes and
//! normalises in one pass over the output rows.

use crate::tensor::NamedTensor;
use cv_core::{Error, Result};
use image::DynamicImage;
use rayon::prelude::*;
use std::borrow::Cow;

/// Which planes the network expects, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlaneOrder {
    /// Red, green, blue: what most PyTorch and TensorFlow models are trained on.
    #[default]
    Rgb,
    /// Blue, green, red: Caffe models and models trained on `cv2.imread` output.
    Bgr,
    /// One luma plane, with OpenCV's BT.601 weights.
    Gray,
}

impl PlaneOrder {
    /// Number of planes.
    pub fn channels(self) -> usize {
        match self {
            Self::Rgb | Self::Bgr => 3,
            Self::Gray => 1,
        }
    }
}

/// How an image is brought to the network's input size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResizeMode {
    /// Stretch to the size and ignore the aspect ratio (OpenCV `crop=False`).
    #[default]
    Stretch,
    /// Scale until the size is covered, then cut the centre out (OpenCV
    /// `crop=True`). The usual choice for classifiers.
    CenterCrop,
    /// Scale until the image fits, centre it, and fill the borders (OpenCV
    /// `DNN_PMODE_LETTERBOX`). The usual choice for detectors.
    Letterbox {
        /// Border value per plane, in the order of the output planes and before
        /// normalisation. YOLO models use 114. Grey input uses the first value.
        fill: [u8; 3],
    },
}

/// How to turn 8-bit images into network input.
///
/// Every value is `(pixel - mean) * scale / std`, with pixels from 0 to 255.
/// `mean` and `std` follow the order of the output planes. The defaults leave
/// pixels alone, like those of `cv2.dnn.blobFromImage`.
///
/// ```
/// use cv_dnn::{BlobParams, ResizeMode};
///
/// // A YOLO detector: RGB from 0 to 1, padded with grey.
/// let yolo = BlobParams {
///     scale: 1.0 / 255.0,
///     resize: ResizeMode::Letterbox { fill: [114; 3] },
///     ..BlobParams::new(640, 640)
/// };
/// // A torchvision classifier.
/// let resnet = BlobParams::imagenet(224, 224);
/// # let _ = (yolo, resnet);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlobParams {
    /// Width and height of the result. `None` keeps the image size, which must
    /// then be the same for the whole batch.
    pub size: Option<(u32, u32)>,
    /// Which planes to write.
    pub order: PlaneOrder,
    /// How to reach `size`.
    pub resize: ResizeMode,
    /// Subtracted from each plane, in pixel units (0 to 255).
    pub mean: [f64; 3],
    /// Multiplies every plane after the mean is subtracted.
    pub scale: f64,
    /// Divides each plane, in units of the scaled pixels.
    pub std: [f64; 3],
}

impl Default for BlobParams {
    fn default() -> Self {
        Self {
            size: None,
            order: PlaneOrder::Rgb,
            resize: ResizeMode::Stretch,
            mean: [0.0; 3],
            scale: 1.0,
            std: [1.0; 3],
        }
    }
}

impl BlobParams {
    /// RGB planes of `width` x `height` with untouched pixel values.
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            size: Some((width, height)),
            ..Self::default()
        }
    }

    /// The torchvision ImageNet recipe: RGB, centre crop, pixels scaled to
    /// 0..1, then the ImageNet mean and standard deviation.
    pub fn imagenet(width: u32, height: u32) -> Self {
        Self {
            resize: ResizeMode::CenterCrop,
            mean: [0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0],
            scale: 1.0 / 255.0,
            std: [0.229, 0.224, 0.225],
            ..Self::new(width, height)
        }
    }

    /// Where an image of `width` x `height` ends up in the network input.
    ///
    /// Use it to bring detections back to the image.
    ///
    /// ```
    /// use cv_dnn::{BlobParams, ResizeMode};
    ///
    /// let params = BlobParams {
    ///     resize: ResizeMode::Letterbox { fill: [114; 3] },
    ///     ..BlobParams::new(640, 640)
    /// };
    /// // 1280x720 becomes 640x360 with 140 rows of padding above it.
    /// let placement = params.placement(1280, 720)?;
    /// assert_eq!(placement.to_image(320.0, 140.0), (640.0, 0.0));
    /// # Ok::<(), cv_dnn::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// `InvalidInput` when a side of the image or of the target is zero, or
    /// when either is too large to address.
    pub fn placement(&self, width: u32, height: u32) -> Result<Placement> {
        let plan = Plan::new(width, height, self)?;
        Ok(Placement {
            scale_x: 1.0 / plan.step_x,
            scale_y: 1.0 / plan.step_y,
            offset_x: plan.left as f64 - plan.crop_x as f64,
            offset_y: plan.top as f64 - plan.crop_y as f64,
        })
    }

    /// The normalised value of every pixel value, per plane.
    fn lookup(&self) -> Result<Lookup> {
        let mut out = [[0.0; 256]; 3];
        for (c, table) in out.iter_mut().enumerate() {
            let (mean, factor) = (self.mean[c] as f32, (self.scale / self.std[c]) as f32);
            if !mean.is_finite() || !factor.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "plane {c}: mean {}, scale {} and std {} do not give a finite result",
                    self.mean[c], self.scale, self.std[c]
                )));
            }
            *table = std::array::from_fn(|v| (v as f32 - mean) * factor);
        }
        Ok(out)
    }
}

/// `lookup[plane][pixel]` is the network's value for a pixel.
type Lookup = [[f32; 256]; 3];

/// The mapping from image to network input coordinates:
/// `network = image * scale + offset`.
///
/// Coordinates are continuous: 0 is the outer edge of the first pixel and the
/// image width is the outer edge of the last one, as in detection boxes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placement {
    pub scale_x: f64,
    pub scale_y: f64,
    pub offset_x: f64,
    pub offset_y: f64,
}

impl Placement {
    /// Map a point of the network input back to the image. Points on the
    /// letterbox border map outside the image.
    pub fn to_image(&self, x: f64, y: f64) -> (f64, f64) {
        (
            (x - self.offset_x) / self.scale_x,
            (y - self.offset_y) / self.scale_y,
        )
    }
}

/// Turn a batch of images into one `[batch, channels, height, width]` f32
/// tensor, like `cv2.dnn.blobFromImages`.
///
/// The tensor has no name; [`crate::DnnNet::run`] accepts it for a model with a
/// single input, and [`NamedTensor::with_name`] names it for the others. Images
/// with more than 8 bits per channel are reduced to 8, and alpha is dropped.
///
/// ```
/// use cv_dnn::{BlobParams, blob_from_images};
/// use image::{DynamicImage, Rgb, RgbImage};
///
/// let red = DynamicImage::from(RgbImage::from_pixel(8, 6, Rgb([255, 0, 0])));
/// let params = BlobParams { scale: 1.0 / 255.0, ..BlobParams::new(4, 4) };
/// let blob = blob_from_images(&[red.clone(), red], &params)?;
///
/// assert_eq!(blob.shape(), [2, 3, 4, 4]);
/// let values = blob.as_slice::<f32>().unwrap();
/// assert_eq!((values[0], values[16]), (1.0, 0.0)); // red plane, green plane
/// # Ok::<(), cv_dnn::Error>(())
/// ```
///
/// # Errors
///
/// `InvalidInput` for an empty batch, an image or target with a zero side, a
/// mean or scale that is not finite, a zero `std`, and a batch of different
/// image sizes when [`BlobParams::size`] is `None`.
pub fn blob_from_images(images: &[DynamicImage], params: &BlobParams) -> Result<NamedTensor> {
    blob_with(images, params, &params.lookup()?)
}

/// [`blob_from_images`] with the normalisation given as a table.
pub(crate) fn blob_with(
    images: &[DynamicImage],
    params: &BlobParams,
    lookup: &Lookup,
) -> Result<NamedTensor> {
    let first = images
        .first()
        .ok_or_else(|| Error::InvalidInput("a batch needs at least one image".into()))?;
    let plans = images
        .iter()
        .map(|img| Plan::new(img.width(), img.height(), params))
        .collect::<Result<Vec<_>>>()?;
    let (width, height) = (plans[0].out_w, plans[0].out_h);
    if let Some(i) = plans
        .iter()
        .position(|p| (p.out_w, p.out_h) != (width, height))
    {
        return Err(Error::InvalidInput(format!(
            "image {i} is {}x{} but image 0 is {}x{}; set BlobParams::size to batch images of \
             different sizes",
            images[i].width(),
            images[i].height(),
            first.width(),
            first.height()
        )));
    }

    let channels = params.order.channels();
    let shape = [images.len(), channels, height, width];
    let total = shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| Error::InvalidInput(format!("a blob of shape {shape:?} is too large")))?;
    let mut data = vec![0.0f32; total];
    data.par_chunks_mut(total / images.len())
        .zip(images)
        .zip(&plans)
        .for_each(|((out, img), plan)| match params.order {
            PlaneOrder::Gray => plan.render(&gray_pixels(img), [0], lookup, out),
            PlaneOrder::Rgb => plan.render(&rgb_pixels(img), [0, 1, 2], lookup, out),
            PlaneOrder::Bgr => plan.render(&rgb_pixels(img), [2, 1, 0], lookup, out),
        });
    NamedTensor::new("", shape, data)
}

fn rgb_pixels(img: &DynamicImage) -> Cow<'_, [u8]> {
    match img {
        DynamicImage::ImageRgb8(rgb) => Cow::Borrowed(pixels(rgb)),
        other => Cow::Owned(other.to_rgb8().into_raw()),
    }
}

fn gray_pixels(img: &DynamicImage) -> Cow<'_, [u8]> {
    match img {
        DynamicImage::ImageLuma8(gray) => Cow::Borrowed(pixels(gray)),
        other => {
            let rgb = rgb_pixels(other);
            let mut gray = vec![0u8; rgb.len() / 3];
            cv_imgproc::color::rgb_to_gray_u8(&rgb, &mut gray);
            Cow::Owned(gray)
        }
    }
}

/// The samples an image's size implies. `image` lets the backing buffer be
/// longer than that.
fn pixels<P: image::Pixel<Subpixel = u8>>(img: &image::ImageBuffer<P, Vec<u8>>) -> &[u8] {
    let len = img.width() as usize * img.height() as usize * P::CHANNEL_COUNT as usize;
    &img.as_raw()[..len]
}

/// Geometry of one image: scale it by `1 / step`, cut `[crop, crop + inner)`
/// out of that, and put the piece at `(left, top)` of the output.
struct Plan {
    src_w: usize,
    out_w: usize,
    out_h: usize,
    /// Source pixels per output pixel.
    step_x: f64,
    step_y: f64,
    crop_x: usize,
    crop_y: usize,
    inner_w: usize,
    inner_h: usize,
    left: usize,
    top: usize,
    fill: [u8; 3],
    /// Bilinear tables, or `None` when the image already has the right size.
    tables: Option<(Axis, Axis)>,
}

impl Plan {
    fn new(width: u32, height: u32, params: &BlobParams) -> Result<Self> {
        let (out_w, out_h) = params.size.unwrap_or((width, height));
        let max = i32::MAX as u32;
        if [width, height, out_w, out_h]
            .iter()
            .any(|&d| d == 0 || d > max)
        {
            return Err(Error::InvalidInput(format!(
                "cannot turn a {width}x{height} image into a {out_w}x{out_h} network input"
            )));
        }
        let mut plan = Self {
            src_w: width as usize,
            out_w: out_w as usize,
            out_h: out_h as usize,
            step_x: 1.0,
            step_y: 1.0,
            crop_x: 0,
            crop_y: 0,
            inner_w: out_w as usize,
            inner_h: out_h as usize,
            left: 0,
            top: 0,
            fill: [0; 3],
            tables: None,
        };
        if (width, height) == (out_w, out_h) {
            return Ok(plan);
        }

        // OpenCV computes the common factor in f32 and passes sizes and scales
        // on as below; following it to the letter is what makes the result
        // bit-identical (`resize` and `blobFromImagesWithParamsImpl`).
        let fit_x = out_w as f32 / width as f32;
        let fit_y = out_h as f32 / height as f32;
        match params.resize {
            ResizeMode::Stretch => {
                plan.step_x = 1.0 / (f64::from(out_w) / f64::from(width));
                plan.step_y = 1.0 / (f64::from(out_h) / f64::from(height));
            }
            ResizeMode::CenterCrop => {
                let factor = f64::from(fit_x.max(fit_y));
                let scaled = |len: u32, out: usize| {
                    ((f64::from(len) * factor).round_ties_even() as usize).max(out)
                };
                plan.crop_x = (scaled(width, plan.out_w) - plan.out_w) / 2;
                plan.crop_y = (scaled(height, plan.out_h) - plan.out_h) / 2;
                plan.step_x = 1.0 / factor;
                plan.step_y = 1.0 / factor;
            }
            ResizeMode::Letterbox { fill } => {
                let factor = fit_x.min(fit_y);
                // OpenCV raises when a very thin image shrinks to nothing;
                // keep one row or column of it instead.
                let scaled = |len: u32, out: usize| ((len as f32 * factor) as usize).clamp(1, out);
                plan.inner_w = scaled(width, plan.out_w);
                plan.inner_h = scaled(height, plan.out_h);
                plan.left = (plan.out_w - plan.inner_w) / 2;
                plan.top = (plan.out_h - plan.inner_h) / 2;
                plan.step_x = 1.0 / (plan.inner_w as f64 / f64::from(width));
                plan.step_y = 1.0 / (plan.inner_h as f64 / f64::from(height));
                plan.fill = fill;
            }
        }
        if (plan.inner_w, plan.inner_h) != (width as usize, height as usize) {
            plan.tables = Some((
                Axis::new(width as usize, plan.crop_x, plan.inner_w, plan.step_x, true),
                Axis::new(
                    height as usize,
                    plan.crop_y,
                    plan.inner_h,
                    plan.step_y,
                    false,
                ),
            ));
        }
        Ok(plan)
    }

    /// Write the normalised planes of one image. `src` is packed with `C`
    /// channels; output plane `c` takes source channel `channel_of[c]`.
    fn render<const C: usize>(
        &self,
        src: &[u8],
        channel_of: [usize; C],
        lookup: &Lookup,
        out: &mut [f32],
    ) {
        let (src, _) = src.as_chunks::<C>();
        // Work is split into bands of rows. Small inputs stay on one thread.
        const MIN_BAND_PIXELS: usize = 1 << 14;
        let band_rows = (self.out_h.div_ceil(4 * rayon::current_num_threads()))
            .max(MIN_BAND_PIXELS.div_ceil(self.out_w));
        let mut planes = out.chunks_mut(self.out_w * self.out_h);
        let mut bands: [_; C] = std::array::from_fn(|_| {
            planes
                .next()
                .unwrap_or_default()
                .chunks_mut(self.out_w * band_rows)
        });
        let bands: Vec<[&mut [f32]; C]> = (0..self.out_h.div_ceil(band_rows))
            .map(|_| std::array::from_fn(|c| bands[c].next().unwrap_or_default()))
            .collect();

        bands.into_par_iter().enumerate().for_each(|(b, mut band)| {
            let mut fill = [0u8; C];
            for (c, f) in fill.iter_mut().enumerate() {
                // `fill` is given per output plane; the row is in source order.
                *f = channel_of
                    .iter()
                    .position(|&source| source == c)
                    .map_or(0, |plane| self.fill[plane]);
            }
            let mut row = vec![fill; self.out_w];
            let mut resampler = Resampler::new(self, src);
            let rows = band[0].len() / self.out_w;
            for r in 0..rows {
                let y = b * band_rows + r;
                match y.checked_sub(self.top).filter(|&y| y < self.inner_h) {
                    Some(inner) => {
                        resampler.row(inner, &mut row[self.left..self.left + self.inner_w])
                    }
                    None => row.fill(fill),
                }
                for (c, plane) in band.iter_mut().enumerate() {
                    let table = &lookup[c];
                    let source = channel_of[c];
                    let plane = &mut plane[r * self.out_w..(r + 1) * self.out_w];
                    for (o, px) in plane.iter_mut().zip(&row) {
                        *o = table[usize::from(px[source])];
                    }
                }
            }
        });
    }
}

/// One axis of `cv::resize(INTER_LINEAR)` on 8-bit data: for each output
/// position, two source indices and two weights that add up to 2048.
struct Axis {
    taps: Vec<(u32, u32, i16, i16)>,
}

impl Axis {
    /// `start..start + len` are the wanted positions of the scaled axis.
    ///
    /// OpenCV treats the borders of the two axes differently. Beyond the first
    /// and last source column it puts the whole weight on one tap. Beyond the
    /// first and last row it keeps both weights and reads the same row twice,
    /// which truncates twice and can end up one lower.
    fn new(src_len: usize, start: usize, len: usize, step: f64, clamp_weight: bool) -> Self {
        let last = src_len as i64 - 1;
        let taps = (start..start + len)
            .map(|d| {
                let pos = ((d as f64 + 0.5) * step - 0.5) as f32;
                let base = pos.floor();
                let index = base as i64;
                let mut frac = pos - base;
                if clamp_weight && (index < 0 || index >= last) {
                    frac = 0.0;
                }
                let weight = |w: f32| (w * 2048.0).round_ties_even() as i16;
                (
                    index.clamp(0, last) as u32,
                    (index + 1).clamp(0, last) as u32,
                    weight(1.0 - frac),
                    weight(frac),
                )
            })
            .collect();
        Self { taps }
    }
}

/// Produces the rows of the scaled image, keeping the two source rows it last
/// scaled horizontally.
struct Resampler<'a, const C: usize> {
    plan: &'a Plan,
    src: &'a [[u8; C]],
    lines: [Vec<[i16; C]>; 2],
    cached: [Option<u32>; 2],
}

impl<'a, const C: usize> Resampler<'a, C> {
    fn new(plan: &'a Plan, src: &'a [[u8; C]]) -> Self {
        Self {
            plan,
            src,
            lines: [vec![[0; C]; plan.inner_w], vec![[0; C]; plan.inner_w]],
            cached: [None; 2],
        }
    }

    fn source_row(&self, y: usize) -> &'a [[u8; C]] {
        &self.src[y * self.plan.src_w..(y + 1) * self.plan.src_w]
    }

    fn row(&mut self, y: usize, out: &mut [[u8; C]]) {
        let Some((columns, rows)) = &self.plan.tables else {
            out.copy_from_slice(self.source_row(y));
            return;
        };
        if self.plan.step_x == 2.0 && self.plan.step_y == 2.0 {
            // OpenCV replaces an exact halving by the mean of 2x2 pixels.
            let y = 2 * (y + self.plan.crop_y);
            let x = 2 * self.plan.crop_x;
            let (upper, _) = self.source_row(y)[x..].as_chunks::<2>();
            let (lower, _) = self.source_row(y + 1)[x..].as_chunks::<2>();
            for ((o, u), l) in out.iter_mut().zip(upper).zip(lower) {
                for c in 0..C {
                    let sum = u32::from(u[0][c])
                        + u32::from(u[1][c])
                        + u32::from(l[0][c])
                        + u32::from(l[1][c]);
                    o[c] = ((sum + 2) >> 2) as u8;
                }
            }
            return;
        }

        let (y0, y1, w0, w1) = rows.taps[y];
        // Moving down one source row turns the lower line into the upper one.
        if self.cached[0] != Some(y0) && self.cached[1] == Some(y0) {
            self.lines.swap(0, 1);
            self.cached.swap(0, 1);
        }
        for (slot, wanted) in [y0, y1].into_iter().enumerate() {
            if self.cached[slot] != Some(wanted) {
                let source = self.source_row(wanted as usize);
                for (o, &(x0, x1, a, b)) in self.lines[slot].iter_mut().zip(&columns.taps) {
                    let (p, q) = (source[x0 as usize], source[x1 as usize]);
                    for c in 0..C {
                        let v = i32::from(p[c]) * i32::from(a) + i32::from(q[c]) * i32::from(b);
                        // At most 255 * 2048 / 16, which fits.
                        o[c] = (v >> 4) as i16;
                    }
                }
                self.cached[slot] = Some(wanted);
            }
        }
        let high = |v: i16, w: i16| ((i32::from(v) * i32::from(w)) >> 16) as i16;
        let [upper, lower] = &self.lines;
        for ((o, u), l) in out
            .as_flattened_mut()
            .iter_mut()
            .zip(upper.as_flattened())
            .zip(lower.as_flattened())
        {
            *o = ((high(*u, w0) + high(*l, w1) + 2) >> 2).min(255) as u8;
        }
    }
}
