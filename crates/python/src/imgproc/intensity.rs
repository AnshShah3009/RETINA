//! Thresholds, histograms, color conversion and template matching.

use cv_hal::context::TemplateMatchMethod;
use cv_imgproc::{AdaptiveMethod, LocalThresholdMethod, ThresholdType};
use numpy::{PyArray1, PyArray2, PyArrayDyn, PyArrayMethods};
use pyo3::prelude::*;

use crate::errors::Error;
use crate::helpers::{
    Gray, Picture, array1, array2, choice, gray_to_py, positive, read_rgb, require, rgb_to_py, run,
    sample, size, value_error,
};
use crate::runtime::runner;
use crate::with_pixel;

type Image<'py> = Bound<'py, PyArrayDyn<u8>>;

const THRESHOLDS: &[(&str, ThresholdType)] = &[
    ("binary", ThresholdType::Binary),
    ("binary_inv", ThresholdType::BinaryInv),
    ("trunc", ThresholdType::Trunc),
    ("tozero", ThresholdType::ToZero),
    ("tozero_inv", ThresholdType::ToZeroInv),
];

/// The kinds that thresholds with a local mean support.
const BINARY_THRESHOLDS: &[(&str, ThresholdType)] = &[
    ("binary", ThresholdType::Binary),
    ("binary_inv", ThresholdType::BinaryInv),
];

/// Compare every pixel with a fixed value, `cv2.threshold`.
///
/// Args:
///     image: (H, W), (H, W, 1) or (H, W, 3) uint8, uint16 or float32.
///     thresh: threshold, a whole number for integer images.
///     max_value: the value for "binary" and "binary_inv".
///     kind: "binary" sets pixels above thresh to max_value and others to 0, "binary_inv" the
///         reverse, "trunc" lowers pixels to thresh, "tozero" keeps only pixels above it,
///         "tozero_inv" only the others.
///
/// Returns:
///     The image, same shape and dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> imgproc.threshold(np.array([[10, 100, 200]], np.uint8), 100)
///     array([[  0,   0, 255]], dtype=uint8)
#[pyfunction]
#[pyo3(signature = (image, thresh, max_value=255.0, kind="binary"))]
fn threshold<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    thresh: f64,
    max_value: f64,
    kind: &str,
) -> PyResult<Bound<'py, PyAny>> {
    with_pixel!("image", image, |P| {
        let kind = choice("kind", kind, THRESHOLDS)?;
        let thresh = sample("thresh", thresh)?;
        let max_value = sample("max_value", max_value)?;
        Picture::<P>::read("image", image)?.filter(py, "threshold", |src| {
            Ok(cv_imgproc::threshold(src, thresh, max_value, kind))
        })
    })
}

/// Threshold an image at the value that best separates two groups of gray levels.
///
/// `cv2.threshold` with `THRESH_OTSU`.
///
/// Args:
///     image: (H, W) or (H, W, 1) uint8.
///     max_value, kind: see `threshold`.
///
/// Returns:
///     (thresh, image): the value that was chosen, int, and the image.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> thresh, binary = imgproc.threshold_otsu(np.array([[10, 12, 200, 210]], np.uint8))
///     >>> 12 <= thresh < 200, binary
///     (True, array([[  0,   0, 255, 255]], dtype=uint8))
#[pyfunction]
#[pyo3(signature = (image, max_value=255, kind="binary"))]
fn threshold_otsu<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    max_value: u8,
    kind: &str,
) -> PyResult<(u8, Image<'py>)> {
    let kind = choice("kind", kind, THRESHOLDS)?;
    let image = Gray::read("image", image)?;
    let (thresh, out) = run(py, "threshold_otsu", || {
        Ok(cv_imgproc::threshold_otsu(&image.image, max_value, kind))
    })?;
    Ok((thresh, image.write(py, out)?))
}

/// Compare every pixel with the mean around it, `cv2.adaptiveThreshold`.
///
/// Args:
///     image: (H, W) or (H, W, 1) uint8.
///     max_value: the value for pixels that pass.
///     method: "mean" or "gaussian" weights.
///     kind: "binary" or "binary_inv".
///     block_size: side of the window, odd and at least 3.
///     c: pixels pass when they are above mean - c.
///
/// Returns:
///     The image, same shape and dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> ramp = np.tile(np.arange(0, 200, 4, np.uint8), (50, 1))
///     >>> ramp[25, 25] += 50
///     >>> binary = imgproc.adaptive_threshold(ramp, block_size=11, c=-10)
///     >>> np.argwhere(binary).tolist()
///     [[25, 25]]
#[pyfunction]
#[pyo3(signature = (image, max_value=255, method="mean", kind="binary", block_size=11, c=2.0))]
#[allow(clippy::too_many_arguments)]
fn adaptive_threshold<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    max_value: u8,
    method: &str,
    kind: &str,
    block_size: u32,
    c: f32,
) -> PyResult<Image<'py>> {
    let method = choice(
        "method",
        method,
        &[
            ("mean", AdaptiveMethod::MeanC),
            ("gaussian", AdaptiveMethod::GaussianC),
        ],
    )?;
    let kind = choice("kind", kind, BINARY_THRESHOLDS)?;
    require(
        "block_size",
        block_size,
        (3..=65535).contains(&block_size) && block_size % 2 == 1,
        "an odd number from 3 to 65535",
    )?;
    require("c", c, c.is_finite(), "a finite number")?;
    Gray::read("image", image)?.filter(py, "adaptive_threshold", |src| {
        Ok(cv_imgproc::adaptive_threshold(
            src, max_value, method, kind, block_size, c,
        ))
    })
}

/// Compare every pixel with the mean and spread around it, for uneven lighting.
///
/// Args:
///     image: (H, W) or (H, W, 1) uint8.
///     method: "sauvola", mean * (1 + k * (std / r - 1)), or "niblack", mean + k * std.
///     block_size: side of the window; it is cut off at the image border.
///     k: weight of the spread, about 0.2 to 0.5 for "sauvola" and -0.2 for "niblack".
///     r: largest expected standard deviation, only used by "sauvola".
///     max_value, kind: see `adaptive_threshold`.
///
/// Returns:
///     The image, same shape and dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> page = np.full((20, 20), 200, np.uint8)
///     >>> page[8:12, 8:12] = 40
///     >>> ink = imgproc.local_threshold(page, "sauvola", 15) == 0
///     >>> int(ink.sum())
///     16
#[pyfunction]
#[pyo3(signature = (
    image, method="sauvola", block_size=25, k=0.2, r=128.0, max_value=255, kind="binary"
))]
#[allow(clippy::too_many_arguments)]
fn local_threshold<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    method: &str,
    block_size: u32,
    k: f32,
    r: f32,
    max_value: u8,
    kind: &str,
) -> PyResult<Image<'py>> {
    let method = choice(
        "method",
        method,
        &[
            ("sauvola", LocalThresholdMethod::Sauvola),
            ("niblack", LocalThresholdMethod::Niblack),
        ],
    )?;
    let kind = choice("kind", kind, BINARY_THRESHOLDS)?;
    require("k", k, k.is_finite(), "a finite number")?;
    Gray::read("image", image)?.filter(py, "local_threshold", |src| {
        Ok(cv_imgproc::local_threshold(
            src, max_value, method, kind, block_size, k, r,
        )?)
    })
}

/// Count how often each gray level occurs.
///
/// Args:
///     image: (H, W) or (H, W, 1) uint8.
///
/// Returns:
///     (256,) uint32.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> int(imgproc.histogram(np.full((4, 5), 7, np.uint8))[7])
///     20
#[pyfunction]
fn histogram<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let image = Gray::read("image", image)?.image;
    let counts = run(py, "histogram", || {
        Ok(cv_imgproc::compute_histogram(&image).to_vec())
    })?;
    Ok(array1(py, counts))
}

/// Spread the gray levels evenly over 0 to 255, `cv2.equalizeHist`.
///
/// Args:
///     image: (H, W) or (H, W, 1) uint8.
///
/// Returns:
///     The image, same shape and dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> imgproc.equalize_hist(np.array([[100, 101, 102]], np.uint8))
///     array([[  0, 128, 255]], dtype=uint8)
#[pyfunction]
fn equalize_hist<'py>(py: Python<'py>, image: &Bound<'py, PyAny>) -> PyResult<Image<'py>> {
    Gray::read("image", image)?.filter(py, "equalize_hist", |src| {
        Ok(cv_imgproc::histogram_equalization(src))
    })
}

/// Equalize each tile of an image with limited contrast, `cv2.createCLAHE(...).apply`.
///
/// Args:
///     image: (H, W) or (H, W, 1) uint8.
///     clip_limit: how far a gray level may be stretched; about 2 to 4.
///     tile_grid: number of tiles (across, down).
///
/// Returns:
///     The image, same shape and dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> flat = np.random.default_rng(0).integers(100, 110, (64, 64), np.uint8)
///     >>> bool(imgproc.clahe(flat).std() > flat.std())
///     True
#[pyfunction]
#[pyo3(signature = (image, clip_limit=2.0, tile_grid=(8, 8)))]
fn clahe<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    clip_limit: f32,
    tile_grid: (u32, u32),
) -> PyResult<Image<'py>> {
    let image = Gray::read("image", image)?;
    positive("clip_limit", clip_limit)?;
    let tile_grid = size("tile_grid", tile_grid)?;
    let (w, h) = image.image.dimensions();
    if tile_grid.0 > w || tile_grid.1 > h {
        return Err(value_error(
            "tile_grid",
            format!("expected at most one tile per pixel of the {w} x {h} image"),
        ));
    }
    image.filter(py, "clahe", |src| {
        Ok(cv_imgproc::clahe(src, clip_limit, tile_grid))
    })
}

#[derive(Clone, Copy)]
enum ColorCode {
    GrayToRgb,
    RgbToGray,
    BgrToGray,
}

const COLOR_CODES: &[(&str, ColorCode)] = &[
    ("gray2rgb", ColorCode::GrayToRgb),
    ("gray2bgr", ColorCode::GrayToRgb),
    ("rgb2gray", ColorCode::RgbToGray),
    ("bgr2gray", ColorCode::BgrToGray),
];

/// Convert an image to another color space, `cv2.cvtColor`.
///
/// Args:
///     image: uint8, (H, W, 3) for "rgb2gray" and "bgr2gray", (H, W) for "gray2rgb" and
///         "gray2bgr".
///     code: one of the names above.
///
/// Returns:
///     uint8, (H, W) or (H, W, 3).
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> red = np.array([[[255, 0, 0]]], np.uint8)
///     >>> imgproc.cvt_color(red, "rgb2gray")
///     array([[76]], dtype=uint8)
#[pyfunction]
fn cvt_color<'py>(py: Python<'py>, image: &Bound<'py, PyAny>, code: &str) -> PyResult<Image<'py>> {
    let code = choice("code", code, COLOR_CODES)?;
    let to_gray = match code {
        ColorCode::GrayToRgb => {
            let gray = Gray::read("image", image)?.image;
            let rgb = run(py, "cvt_color", || {
                Ok(cv_imgproc::convert_gray_to_rgb(&gray))
            })?;
            return rgb_to_py(py, rgb);
        }
        ColorCode::RgbToGray => cv_imgproc::rgb_to_gray_u8,
        ColorCode::BgrToGray => cv_imgproc::bgr_to_gray_u8,
    };
    let color = read_rgb("image", image)?;
    let gray = run(py, "cvt_color", || {
        let mut gray = image::GrayImage::new(color.width(), color.height());
        to_gray(color.as_raw(), &mut gray);
        Ok(gray)
    })?;
    Ok(gray_to_py(py, gray)?.to_dyn().clone())
}

const TEMPLATE_METHODS: &[(&str, TemplateMatchMethod)] = &[
    ("sqdiff", TemplateMatchMethod::SqDiff),
    ("sqdiff_normed", TemplateMatchMethod::SqDiffNormed),
    ("ccorr", TemplateMatchMethod::Ccorr),
    ("ccorr_normed", TemplateMatchMethod::CcorrNormed),
    ("ccoeff", TemplateMatchMethod::Ccoeff),
    ("ccoeff_normed", TemplateMatchMethod::CcoeffNormed),
];

/// Compare a small image with every place in a larger one, `cv2.matchTemplate`.
///
/// Args:
///     image: (H, W) uint8.
///     template: (TH, TW) uint8, not larger than the image.
///     method: "sqdiff", "sqdiff_normed", "ccorr", "ccorr_normed", "ccoeff" or
///         "ccoeff_normed". The best match is the minimum for the first two and the maximum
///         for the others.
///
/// Returns:
///     (H - TH + 1, W - TW + 1) float32, one score per position of the top left corner.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> image = np.random.default_rng(0).integers(0, 256, (40, 50), np.uint8)
///     >>> scores = imgproc.match_template(image, image[10:18, 20:30])
///     >>> [int(i) for i in np.unravel_index(scores.argmax(), scores.shape)]
///     [10, 20]
#[pyfunction]
#[pyo3(signature = (image, template, method="ccoeff_normed"))]
fn match_template<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    template: &Bound<'py, PyAny>,
    method: &str,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let image = Gray::read("image", image)?.image;
    let template = Gray::read("template", template)?.image;
    let method = choice("method", method, TEMPLATE_METHODS)?;
    if template.width() > image.width() || template.height() > image.height() {
        return Err(value_error(
            "template",
            "expected a template that is not larger than the image",
        ));
    }
    let scores = run(py, "match_template", || {
        let scores = cv_imgproc::match_template_ctx(&image, &template, method, &runner()?);
        if scores.data.is_empty() {
            return Err(Error::Runtime("match_template: no result".into()));
        }
        Ok(scores)
    })?;
    array2(py, scores.data, scores.width as usize)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::functions!(
        m,
        threshold,
        threshold_otsu,
        adaptive_threshold,
        local_threshold,
        histogram,
        equalize_hist,
        clahe,
        cvt_color,
        match_template,
    );
    Ok(())
}
