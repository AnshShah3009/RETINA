//! Smoothing, derivatives, edges and morphology.

use cv_hal::context::MorphologyType;
use cv_imgproc::{BorderMode, Kernel, MorphShape, Sample};
use image::{ImageBuffer, Pixel};
use num_traits::{Bounded, NumCast};
use numpy::{PyArray2, PyArrayDyn};
use pyo3::prelude::*;

use super::border_mode;
use crate::errors::Result;
use crate::helpers::{
    Gray, Picture, array2, choice, fits_in_memory, read, require, run, size, value_error,
};
use crate::runtime::{self, runner, runner_if};
use crate::with_pixel;

type Image<'py> = Bound<'py, PyArrayDyn<u8>>;
type Buffer<P> = ImageBuffer<P, Vec<<P as Pixel>::Subpixel>>;

/// Longest side of a kernel. The one that `gaussian_blur` makes for its largest
/// sigma fits; anything far beyond an image would only take memory and time.
const MAX_SIDE: usize = 65535;

/// Check that a kernel side is odd; OpenCV's smoothing filters need a centre.
fn odd(name: &str, n: usize) -> PyResult<usize> {
    require(name, n, n % 2 == 1, "an odd number")?;
    require(name, n, n <= MAX_SIDE, "at most 65535")
}

/// Run a separable filter on the CPU, the only place it exists.
fn separable<P: Pixel<Subpixel: Sample>>(
    image: &Buffer<P>,
    kx: &[f32],
    ky: &[f32],
    border: BorderMode<P::Subpixel>,
) -> Result<Buffer<P>> {
    let mut out = Buffer::<P>::new(image.width(), image.height());
    cv_imgproc::separable_convolve_into_ctx(image, &mut out, kx, ky, border, &runner_if(false)?);
    Ok(out)
}

/// Replace every pixel by the mean of the window around it, `cv2.blur`.
///
/// Args:
///     image: (H, W), (H, W, 1) or (H, W, 3) uint8, uint16 or float32.
///     ksize: (width, height) of the window, both odd.
///     border: what is outside the image: "reflect101", "reflect", "replicate", "wrap" or
///         "constant".
///     border_value: the value outside for "constant".
///
/// Returns:
///     The blurred image, same shape and dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> image = np.zeros((5, 5), np.uint8)
///     >>> image[2, 2] = 90
///     >>> imgproc.blur(image, (3, 3))[1]
///     array([ 0, 10, 10, 10,  0], dtype=uint8)
#[pyfunction]
#[pyo3(signature = (image, ksize, border="reflect101", border_value=0.0))]
fn blur<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    ksize: (usize, usize),
    border: &str,
    border_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    with_pixel!("image", image, |P| {
        let image = Picture::<P>::read("image", image)?;
        let border = border_mode(border, border_value)?;
        let (kw, kh) = (odd("ksize", ksize.0)?, odd("ksize", ksize.1)?);
        image.filter(py, "blur", |src| {
            if kw == kh {
                return Ok(cv_imgproc::box_blur_with_border_ctx(
                    src,
                    kw,
                    border,
                    &runner()?,
                ));
            }
            let mean = |n: usize| vec![1.0 / n as f32; n];
            separable(src, &mean(kw), &mean(kh), border)
        })
    })
}

/// Smooth an image with a Gaussian, `cv2.GaussianBlur`.
///
/// Args:
///     image: (H, W), (H, W, 1) or (H, W, 3) uint8, uint16 or float32.
///     ksize: (width, height) of the kernel, both odd; (0, 0) derives it from sigma_x:
///         as OpenCV does for uint16 and float32, and as ceil(6 * sigma_x) | 1 for uint8,
///         which can be one step smaller than OpenCV's choice.
///     sigma_x: standard deviation in pixels; 0 derives it from ksize as OpenCV does.
///     sigma_y: the same vertically; 0 means equal to sigma_x.
///     border, border_value: see `blur`.
///
/// Returns:
///     The blurred image, same shape and dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> image = np.zeros((5, 5), np.uint8)
///     >>> image[2, 2] = 160
///     >>> imgproc.gaussian_blur(image, (3, 3))[2]
///     array([ 0, 20, 40, 20,  0], dtype=uint8)
#[pyfunction]
#[pyo3(signature = (image, ksize, sigma_x=0.0, sigma_y=0.0, border="reflect101", border_value=0.0))]
#[allow(clippy::too_many_arguments)]
fn gaussian_blur<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    ksize: (usize, usize),
    sigma_x: f32,
    sigma_y: f32,
    border: &str,
    border_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    with_pixel!("image", image, |P| {
        let image = Picture::<P>::read("image", image)?;
        let border = border_mode(border, border_value)?;
        for (name, sigma) in [("sigma_x", sigma_x), ("sigma_y", sigma_y)] {
            // Beyond this the kernel is far wider than any image it could be used on.
            require(name, sigma, (0.0..=1e4).contains(&sigma), "0 to 10000")?;
        }
        let sigma_y = if sigma_y == 0.0 { sigma_x } else { sigma_y };
        if ksize == (0, 0) && sigma_x == sigma_y {
            require(
                "sigma_x",
                sigma_x,
                sigma_x > 0.0,
                "a positive number when ksize is (0, 0)",
            )?;
            let out = image.filter(py, "gaussian_blur", |src| {
                Ok(cv_imgproc::gaussian_blur_ctx(
                    src,
                    sigma_x,
                    border,
                    &runner()?,
                ))
            });
            return out.map(Bound::into_any);
        }
        let taps = |n: usize, sigma: f32| -> PyResult<usize> {
            match n {
                0 if sigma > 0.0 => Ok(cv_imgproc::gaussian_size::<<P as Pixel>::Subpixel>(sigma)),
                0 => Err(value_error(
                    "ksize",
                    "expected a positive size when sigma is 0",
                )),
                n => odd("ksize", n),
            }
        };
        let (kw, kh) = (taps(ksize.0, sigma_x)?, taps(ksize.1, sigma_y)?);
        image.filter(py, "gaussian_blur", |src| {
            separable(
                src,
                &cv_imgproc::gaussian_kernel_1d(sigma_x, kw),
                &cv_imgproc::gaussian_kernel_1d(sigma_y, kh),
                border,
            )
        })
    })
}

/// Replace every pixel by the median of the square around it, `cv2.medianBlur`.
///
/// It removes single wrong pixels and keeps edges. Outside the image the edge repeats.
///
/// Args:
///     image: (H, W), (H, W, 1) or (H, W, 3) uint8, uint16 or float32.
///     ksize: side of the square, odd; at most 5 for uint16 and float32.
///
/// Returns:
///     The filtered image, same shape and dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> depth = np.full((5, 5), 1.5, np.float32)
///     >>> depth[2, 2] = np.nan
///     >>> bool((imgproc.median_blur(depth, 3) == 1.5).all())
///     True
#[pyfunction]
fn median_blur<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    ksize: usize,
) -> PyResult<Bound<'py, PyAny>> {
    odd("ksize", ksize)?;
    with_pixel!("image", image, |P| {
        Picture::<P>::read("image", image)?.filter(py, "median_blur", |src| {
            Ok(cv_imgproc::median_blur(src, ksize)?)
        })
    })
}

/// Smooth an image but keep its edges, `cv2.bilateralFilter`.
///
/// Args:
///     image: (H, W) or (H, W, 1) uint8.
///     d: diameter of the neighbourhood, up to 2001; 0 derives it from sigma_space.
///     sigma_color: difference in gray level at which a neighbour counts as another surface.
///     sigma_space: standard deviation in pixels of the spatial weight.
///
/// Returns:
///     The filtered image, same shape and dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> step = np.repeat(np.uint8([[10, 200]]), 4, axis=1).repeat(4, axis=0)
///     >>> bool((imgproc.bilateral_filter(step, 5, 10, 2) == step).all())
///     True
#[pyfunction]
fn bilateral_filter<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    d: u16,
    sigma_color: f32,
    sigma_space: f32,
) -> PyResult<Image<'py>> {
    crate::helpers::positive("sigma_color", sigma_color)?;
    crate::helpers::positive("sigma_space", sigma_space)?;
    // The list of neighbours grows with the square of the diameter.
    require("d", d, d <= 2001, "at most 2001")?;
    let ok = d > 0 || sigma_space <= 666.0;
    require("sigma_space", sigma_space, ok, "at most 666 when d is 0")?;
    Gray::read("image", image)?.filter(py, "bilateral_filter", |src| {
        Ok(cv_imgproc::bilateral_filter_gray(
            src,
            d.into(),
            sigma_color,
            sigma_space,
        ))
    })
}

/// Correlate an image with a kernel, `cv2.filter2D` with depth -1.
///
/// Args:
///     image: (H, W), (H, W, 1) or (H, W, 3) uint8, uint16 or float32.
///     kernel: (KH, KW) float32, both sides odd; its centre is the anchor.
///     border, border_value: see `blur`.
///
/// Returns:
///     The result, same shape and dtype; rounded and clipped to the range of integers.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> image = np.arange(9, dtype=np.uint8).reshape(3, 3)
///     >>> shift = np.array([[0, 0, 1]], np.float32)
///     >>> imgproc.filter2d(image, shift, border="constant")
///     array([[1, 2, 0],
///            [4, 5, 0],
///            [7, 8, 0]], dtype=uint8)
#[pyfunction]
#[pyo3(signature = (image, kernel, border="reflect101", border_value=0.0))]
fn filter2d<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    kernel: &Bound<'py, PyAny>,
    border: &str,
    border_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    with_pixel!("image", image, |P| {
        let image = Picture::<P>::read("image", image)?;
        let kernel = read::<f32>("kernel", kernel, "(KH, KW)")?;
        let (kh, kw) = (
            odd("kernel", kernel.shape[0])?,
            odd("kernel", kernel.shape[1])?,
        );
        let border = border_mode(border, border_value)?;
        image.filter(py, "filter2d", |src| {
            let kernel = Kernel::new(kernel.data, kw, kh);
            Ok(cv_imgproc::convolve_ctx(src, &kernel, border, &runner()?))
        })
    })
}

/// Correlate the rows with one kernel and the columns with another, `cv2.sepFilter2D`.
///
/// Args:
///     image: (H, W), (H, W, 1) or (H, W, 3) uint8, uint16 or float32.
///     kernel_x, kernel_y: (KW,) and (KH,) float32, odd lengths.
///     border, border_value: see `blur`.
///
/// Returns:
///     The result, same shape and dtype; rounded and clipped to the range of integers.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> image = np.full((4, 4), 100, np.uint8)
///     >>> half = np.array([0.25, 0.5, 0.25], np.float32)
///     >>> int(imgproc.sep_filter2d(image, half, half)[0, 0])
///     100
#[pyfunction]
#[pyo3(signature = (image, kernel_x, kernel_y, border="reflect101", border_value=0.0))]
fn sep_filter2d<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    kernel_x: &Bound<'py, PyAny>,
    kernel_y: &Bound<'py, PyAny>,
    border: &str,
    border_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    with_pixel!("image", image, |P| {
        let image = Picture::<P>::read("image", image)?;
        let kx = read::<f32>("kernel_x", kernel_x, "(KW,)")?.data;
        let ky = read::<f32>("kernel_y", kernel_y, "(KH,)")?.data;
        odd("kernel_x", kx.len())?;
        odd("kernel_y", ky.len())?;
        let border = border_mode(border, border_value)?;
        image.filter(py, "sep_filter2d", |src| separable(src, &kx, &ky, border))
    })
}

/// Compute a derivative with a Sobel kernel, `cv2.Sobel` with depth -1.
///
/// Args:
///     image: (H, W), (H, W, 1) or (H, W, 3) uint8, uint16 or float32.
///     dx, dy: order of the derivative in x and in y, not both 0 and each below ksize.
///     ksize: 3, 5 or 7.
///     scale, delta: the result is derivative * scale + delta.
///     border, border_value: see `blur`.
///
/// Returns:
///     The derivative, same shape and dtype. Integers cannot hold negative ones, which become
///     0: use float32, or delta=128 and a scale.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> ramp = np.tile(np.arange(0, 60, 10, np.uint8), (4, 1))
///     >>> int(imgproc.sobel(ramp, 1, 0)[2, 2])
///     80
#[pyfunction]
#[pyo3(signature = (
    image, dx, dy, ksize=3, scale=1.0, delta=0.0, border="reflect101", border_value=0.0
))]
#[allow(clippy::too_many_arguments)]
fn sobel<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    dx: i32,
    dy: i32,
    ksize: usize,
    scale: f32,
    delta: f32,
    border: &str,
    border_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    with_pixel!("image", image, |P| {
        let border = border_mode(border, border_value)?;
        Picture::<P>::read("image", image)?.filter(py, "sobel", |src| {
            Ok(cv_imgproc::sobel_ex_ctx(
                src,
                dx,
                dy,
                ksize,
                scale,
                delta,
                border,
                &runner()?,
            )?)
        })
    })
}

/// Compute a first derivative with the 3 x 3 Scharr kernel, `cv2.Scharr` with depth -1.
///
/// Args:
///     image: (H, W), (H, W, 1) or (H, W, 3) uint8, uint16 or float32.
///     dx, dy: (1, 0) or (0, 1).
///     scale, delta: the result is derivative * scale + delta.
///     border, border_value: see `blur`.
///
/// Returns:
///     The derivative, same shape and dtype. Negative ones become 0 in integers.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> ramp = np.tile(np.arange(6, dtype=np.uint8), (4, 1))
///     >>> int(imgproc.scharr(ramp, 1, 0)[2, 2])
///     32
#[pyfunction]
#[pyo3(signature = (image, dx, dy, scale=1.0, delta=0.0, border="reflect101", border_value=0.0))]
#[allow(clippy::too_many_arguments)]
fn scharr<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    dx: i32,
    dy: i32,
    scale: f32,
    delta: f32,
    border: &str,
    border_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    with_pixel!("image", image, |P| {
        let image = Picture::<P>::read("image", image)?;
        let border = border_mode(border, border_value)?;
        if !matches!((dx, dy), (1, 0) | (0, 1)) {
            return Err(value_error(
                "(dx, dy)",
                format!("expected (1, 0) or (0, 1), got ({dx}, {dy})"),
            ));
        }
        image.filter(py, "scharr", |src| {
            Ok(cv_imgproc::scharr_ex_ctx(
                src,
                dx,
                dy,
                scale,
                delta,
                border,
                &runner()?,
            )?)
        })
    })
}

/// Compute the sum of the second derivatives, `cv2.Laplacian` with depth -1 and ksize 1.
///
/// Args:
///     image: (H, W), (H, W, 1) or (H, W, 3) uint8, uint16 or float32.
///     border, border_value: see `blur`.
///
/// Returns:
///     The sum, same shape and dtype. Negative values become 0 in integers.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> image = np.full((3, 3), 20, np.uint8)
///     >>> image[1, 1] = 0
///     >>> int(imgproc.laplacian(image)[1, 1])
///     80
#[pyfunction]
#[pyo3(signature = (image, border="reflect101", border_value=0.0))]
fn laplacian<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    border: &str,
    border_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    with_pixel!("image", image, |P| {
        let border = border_mode(border, border_value)?;
        Picture::<P>::read("image", image)?.filter(py, "laplacian", |src| {
            Ok(cv_imgproc::laplacian_with_border_ctx(
                src,
                border,
                &runner()?,
            ))
        })
    })
}

/// Find edges, `cv2.Canny` with aperture 3.
///
/// Args:
///     image: (H, W) or (H, W, 1) uint8.
///     low, high: gradient thresholds: edges start above high and continue above low.
///     l2_gradient: measure gradients by their length instead of |dx| + |dy|.
///
/// Returns:
///     uint8, same shape: 255 on edges, 0 elsewhere.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> image = np.zeros((9, 9), np.uint8)
///     >>> image[:, 5:] = 200
///     >>> imgproc.canny(image, 100, 200)[4]
///     array([  0,   0,   0,   0, 255,   0,   0,   0,   0], dtype=uint8)
#[pyfunction]
#[pyo3(signature = (image, low, high, l2_gradient=false))]
fn canny<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    low: f32,
    high: f32,
    l2_gradient: bool,
) -> PyResult<Image<'py>> {
    let image = Gray::read("image", image)?;
    for (name, value) in [("low", low), ("high", high)] {
        require(name, value, value >= 0.0, "a number that is not negative")?;
    }
    let options = cv_imgproc::CannyOptions {
        l2_gradient,
        blur_sigma: None,
    };
    image.filter(py, "canny", |src| {
        Ok(cv_imgproc::canny_with_options_ctx(
            src,
            low,
            high,
            &options,
            &runner()?,
        ))
    })
}

// ── Morphology ───────────────────────────────────────────────────────────────

/// Offsets from the anchor, the centre of the kernel, to its cells that are set.
type Offsets = Vec<(i32, i32)>;

/// Read a structuring element; 3 x 3 ones when there is none, as in OpenCV.
fn read_element(kernel: Option<&Bound<'_, PyAny>>) -> PyResult<Offsets> {
    let Some(kernel) = kernel else {
        return Ok(cv_imgproc::create_morph_kernel(MorphShape::Rectangle, 3, 3));
    };
    let input = read::<u8>("kernel", kernel, "(KH, KW)")?;
    let (kh, kw) = (input.shape[0] as i32, input.shape[1] as i32);
    let offsets: Offsets = (0..kh)
        .flat_map(|y| (0..kw).map(move |x| (x, y)))
        .zip(&input.data)
        .filter(|&(_, &on)| on != 0)
        .map(|((x, y), _)| (x - kw / 2, y - kh / 2))
        .collect();
    if offsets.is_empty() {
        return Err(value_error(
            "kernel",
            "expected at least one cell that is not 0",
        ));
    }
    Ok(offsets)
}

/// Erode or dilate, ignoring what is outside the image, as OpenCV does by default.
fn morph<P: Pixel<Subpixel: Sample>>(
    src: &Buffer<P>,
    typ: MorphologyType,
    element: &[(i32, i32)],
    iterations: u32,
) -> Result<Buffer<P>> {
    // Every number wins over NaN, which integers do not have.
    let ignored = NumCast::from(f64::NAN).unwrap_or(match typ {
        MorphologyType::Erode => P::Subpixel::max_value(),
        _ => P::Subpixel::min_value(),
    });
    Ok(cv_imgproc::morphology_ctx(
        src,
        typ,
        element,
        iterations,
        BorderMode::Constant(ignored),
        &*runtime::group()?,
    ))
}

const ELEMENT_SHAPES: &[(&str, MorphShape)] = &[
    ("rect", MorphShape::Rectangle),
    ("ellipse", MorphShape::Ellipse),
    ("cross", MorphShape::Cross),
];

/// Make a kernel for morphology, `cv2.getStructuringElement`.
///
/// Args:
///     shape: "rect", "ellipse" or "cross".
///     ksize: (width, height).
///
/// Returns:
///     (height, width) uint8 of 0 and 1.
///
/// Example:
///     >>> from cv_native import imgproc
///     >>> imgproc.structuring_element("cross", (3, 3))
///     array([[0, 1, 0],
///            [1, 1, 1],
///            [0, 1, 0]], dtype=uint8)
#[pyfunction]
fn structuring_element<'py>(
    py: Python<'py>,
    shape: &str,
    ksize: (u32, u32),
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let shape = choice("shape", shape, ELEMENT_SHAPES)?;
    let (w, h) = size("ksize", ksize)?;
    // The result, and a list of offsets that doubles when it is full.
    let offset = size_of::<(i32, i32)>();
    fits_in_memory("ksize", w as usize * h as usize, 1 + 3 * offset)?;
    let mut cells = vec![0u8; w as usize * h as usize];
    for (dx, dy) in cv_imgproc::create_morph_kernel(shape, w, h) {
        let (x, y) = (dx + w as i32 / 2, dy + h as i32 / 2);
        cells[y as usize * w as usize + x as usize] = 1;
    }
    array2(py, cells, w as usize)
}

/// Replace every pixel by the minimum under the kernel, `cv2.erode`.
///
/// Args:
///     image: (H, W), (H, W, 1) or (H, W, 3) uint8, uint16 or float32.
///     kernel: (KH, KW) uint8, cells that are not 0 are used; 3 x 3 ones when omitted.
///     iterations: how many times to erode.
///
/// Returns:
///     The eroded image, same shape and dtype. Pixels outside the image are ignored.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> image = np.zeros((5, 5), np.uint8)
///     >>> image[1:4, 1:4] = 255
///     >>> int(np.count_nonzero(imgproc.erode(image)))
///     1
#[pyfunction]
#[pyo3(signature = (image, kernel=None, iterations=1))]
fn erode<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    kernel: Option<&Bound<'py, PyAny>>,
    iterations: u32,
) -> PyResult<Bound<'py, PyAny>> {
    with_pixel!("image", image, |P| {
        let element = read_element(kernel)?;
        Picture::<P>::read("image", image)?.filter(py, "erode", |src| {
            morph(src, MorphologyType::Erode, &element, iterations)
        })
    })
}

/// Replace every pixel by the maximum under the kernel, `cv2.dilate`.
///
/// Args:
///     image: (H, W), (H, W, 1) or (H, W, 3) uint8, uint16 or float32.
///     kernel: (KH, KW) uint8, cells that are not 0 are used; 3 x 3 ones when omitted.
///     iterations: how many times to dilate.
///
/// Returns:
///     The dilated image, same shape and dtype. Pixels outside the image are ignored.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> image = np.zeros((5, 5), np.uint8)
///     >>> image[2, 2] = 255
///     >>> int(np.count_nonzero(imgproc.dilate(image)))
///     9
#[pyfunction]
#[pyo3(signature = (image, kernel=None, iterations=1))]
fn dilate<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    kernel: Option<&Bound<'py, PyAny>>,
    iterations: u32,
) -> PyResult<Bound<'py, PyAny>> {
    with_pixel!("image", image, |P| {
        let element = read_element(kernel)?;
        Picture::<P>::read("image", image)?.filter(py, "dilate", |src| {
            morph(src, MorphologyType::Dilate, &element, iterations)
        })
    })
}

#[derive(Clone, Copy)]
enum MorphOp {
    Open,
    Close,
    Gradient,
    TopHat,
    BlackHat,
}

const MORPH_OPS: &[(&str, MorphOp)] = &[
    ("open", MorphOp::Open),
    ("close", MorphOp::Close),
    ("gradient", MorphOp::Gradient),
    ("tophat", MorphOp::TopHat),
    ("blackhat", MorphOp::BlackHat),
];

/// Combine erosion and dilation, `cv2.morphologyEx`.
///
/// Args:
///     image: (H, W), (H, W, 1) or (H, W, 3) uint8, uint16 or float32.
///     op: "open" removes small bright spots, "close" small dark ones. "gradient" is dilated
///         minus eroded, "tophat" what opening removes, "blackhat" what closing adds.
///     kernel: (KH, KW) uint8; 3 x 3 ones when omitted.
///     iterations: how many times to erode and to dilate.
///
/// Returns:
///     The result, same shape and dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> speck = np.zeros((5, 5), np.uint8)
///     >>> speck[2, 2] = 255
///     >>> int(imgproc.morphology_ex(speck, "open").max())
///     0
#[pyfunction]
#[pyo3(signature = (image, op, kernel=None, iterations=1))]
fn morphology_ex<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    op: &str,
    kernel: Option<&Bound<'py, PyAny>>,
    iterations: u32,
) -> PyResult<Bound<'py, PyAny>> {
    with_pixel!("image", image, |P| {
        let element = read_element(kernel)?;
        let op = choice("op", op, MORPH_OPS)?;
        Picture::<P>::read("image", image)?.filter(py, "morphology_ex", |src| {
            let erode =
                |image: &Buffer<P>| morph(image, MorphologyType::Erode, &element, iterations);
            let dilate =
                |image: &Buffer<P>| morph(image, MorphologyType::Dilate, &element, iterations);
            Ok(match op {
                MorphOp::Open => dilate(&erode(src)?)?,
                MorphOp::Close => erode(&dilate(src)?)?,
                MorphOp::Gradient => minus(dilate(src)?, &erode(src)?),
                MorphOp::TopHat => minus(src.clone(), &dilate(&erode(src)?)?),
                MorphOp::BlackHat => minus(erode(&dilate(src)?)?, src),
            })
        })
    })
}

/// `a - b`, where no sample of `b` is larger.
fn minus<P: Pixel>(mut a: Buffer<P>, b: &Buffer<P>) -> Buffer<P> {
    for (a, b) in a.iter_mut().zip(b.iter()) {
        *a = *a - *b;
    }
    a
}

/// Thin the white shapes of a binary image to lines one pixel wide.
///
/// Args:
///     image: (H, W) or (H, W, 1) uint8; pixels that are not 0 are white.
///
/// Returns:
///     uint8, same shape: 255 on the lines, 0 elsewhere.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> bar = np.zeros((9, 20), np.uint8)
///     >>> bar[2:7, 2:18] = 255
///     >>> int(np.count_nonzero(imgproc.skeletonize(bar)[:, 10]))
///     1
#[pyfunction]
fn skeletonize<'py>(py: Python<'py>, image: &Bound<'py, PyAny>) -> PyResult<Image<'py>> {
    let image = Gray::read("image", image)?;
    let out = run(py, "skeletonize", || Ok(cv_imgproc::skeleton(&image.image)))?;
    image.write(py, out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::functions!(
        m,
        blur,
        gaussian_blur,
        median_blur,
        bilateral_filter,
        filter2d,
        sep_filter2d,
        sobel,
        scharr,
        laplacian,
        canny,
        structuring_element,
        erode,
        dilate,
        morphology_ex,
        skeletonize,
    );
    Ok(())
}
