//! Resizing, warping and image pyramids.

use nalgebra::{Matrix3, Point2};
use numpy::PyArray2;
use pyo3::prelude::*;

use super::{INTERPOLATIONS, border_mode};
use crate::errors::Result;
use crate::helpers::{
    Picture, PixelKind, choice, fits_in_memory, image_size, positive, read, rows, size, value_error,
};
use crate::runtime::{group, runner, runner_if};
use crate::with_pixel;

/// Change the size of an image, `cv2.resize`.
///
/// Args:
///     image: (H, W), (H, W, 1) or (H, W, 3) uint8, uint16 or float32.
///     size: (width, height) of the result.
///     interpolation: "linear", "nearest", "cubic", "lanczos4" or "area", best
///         for shrinking; it differs from OpenCV when one side shrinks and the other grows.
///
/// Returns:
///     The resized image, same number of dimensions and dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> imgproc.resize(np.zeros((480, 640, 3), np.uint8), (320, 240)).shape
///     (240, 320, 3)
#[pyfunction]
#[pyo3(signature = (image, size, interpolation="linear"))]
fn resize<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    size: (u32, u32),
    interpolation: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let interpolation = choice("interpolation", interpolation, INTERPOLATIONS)?;
    let (w, h) = crate::helpers::size("size", size)?;
    let kind = PixelKind::of("image", image)?;
    // "linear" computes in float32.
    let samples = w as usize * h as usize * if kind.rgb { 3 } else { 1 };
    fits_in_memory("size", samples, kind.sample_bytes + size_of::<f32>())?;
    with_pixel!("image", image, |P| {
        Picture::<P>::read("image", image)?.filter(py, "resize", |src| {
            Ok(cv_imgproc::resize_ctx(src, w, h, interpolation, &*group()?))
        })
    })
}

/// Warps run on the CPU: the GPU kernel does not blend the pixels at the edge of
/// the image with a constant border, so its result has a different outline.
fn warp_runner() -> Result<cv_runtime::RuntimeRunner> {
    runner_if(false)
}

/// Refuse a transform that cannot be inverted, because warping needs the inverse.
fn invertible(m: &Matrix3<f64>) -> PyResult<Matrix3<f32>> {
    let narrow: Matrix3<f32> = m.cast();
    if m.try_inverse().is_none() || narrow.try_inverse().is_none() {
        return Err(value_error("matrix", "expected an invertible transform"));
    }
    Ok(narrow)
}

/// Move the pixels of an image with an affine transform, `cv2.warpAffine`.
///
/// Args:
///     image: (H, W), (H, W, 1) or (H, W, 3) uint8, uint16 or float32.
///     matrix: (2, 3) float64 that maps source to result coordinates (x, y).
///     size: (width, height) of the result.
///     interpolation: "linear", "nearest", "cubic" or "lanczos4".
///     border: what is outside the image: "constant", "replicate", "reflect", "reflect101" or
///         "wrap".
///     border_value: the value outside for "constant".
///
/// Returns:
///     The warped image, same number of dimensions and dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> image = np.array([[1, 2, 3], [4, 5, 6]], np.uint8)
///     >>> imgproc.warp_affine(image, np.array([[1.0, 0, 1], [0, 1, 0]]), (3, 2))
///     array([[0, 1, 2],
///            [0, 4, 5]], dtype=uint8)
#[pyfunction]
#[pyo3(signature = (
    image, matrix, size, interpolation="linear", border="constant", border_value=0.0
))]
#[allow(clippy::too_many_arguments)]
fn warp_affine<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    matrix: &Bound<'py, PyAny>,
    size: (u32, u32),
    interpolation: &str,
    border: &str,
    border_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    with_pixel!("image", image, |P| {
        let image = Picture::<P>::read("image", image)?;
        let m = crate::helpers::matrix::<2, 3>("matrix", matrix)?;
        let m = invertible(
            &m.insert_row(2, 0.0)
                .map_with_location(|r, c, v| if (r, c) == (2, 2) { 1.0 } else { v }),
        )?;
        let (w, h) = crate::helpers::size("size", size)?;
        fits_in_memory("size", w as usize * h as usize, size_of::<P>())?;
        let interpolation = choice("interpolation", interpolation, INTERPOLATIONS)?;
        let border = border_mode(border, border_value)?;
        let m = [0, 1].map(|r| [m[(r, 0)], m[(r, 1)], m[(r, 2)]]);
        image.filter(py, "warp_affine", |src| {
            Ok(cv_imgproc::warp_affine_ex_ctx(
                src,
                m,
                w,
                h,
                interpolation,
                border,
                &warp_runner()?,
            ))
        })
    })
}

/// Move the pixels of an image with a homography, `cv2.warpPerspective`.
///
/// Args:
///     image: (H, W), (H, W, 1) or (H, W, 3) uint8, uint16 or float32.
///     matrix: (3, 3) float64 that maps source to result coordinates (x, y, 1).
///     size: (width, height) of the result.
///     interpolation, border, border_value: see `warp_affine`.
///
/// Returns:
///     The warped image, same number of dimensions and dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> image = np.arange(12, dtype=np.uint8).reshape(3, 4)
///     >>> bool((imgproc.warp_perspective(image, np.eye(3), (4, 3)) == image).all())
///     True
#[pyfunction]
#[pyo3(signature = (
    image, matrix, size, interpolation="linear", border="constant", border_value=0.0
))]
#[allow(clippy::too_many_arguments)]
fn warp_perspective<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    matrix: &Bound<'py, PyAny>,
    size: (u32, u32),
    interpolation: &str,
    border: &str,
    border_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    with_pixel!("image", image, |P| {
        let image = Picture::<P>::read("image", image)?;
        let m = invertible(&crate::helpers::matrix::<3, 3>("matrix", matrix)?)?;
        let (w, h) = crate::helpers::size("size", size)?;
        fits_in_memory("size", w as usize * h as usize, size_of::<P>())?;
        let interpolation = choice("interpolation", interpolation, INTERPOLATIONS)?;
        let border = border_mode(border, border_value)?;
        image.filter(py, "warp_perspective", |src| {
            Ok(cv_imgproc::warp_perspective_ex_ctx(
                src,
                &m,
                w,
                h,
                interpolation,
                border,
                &warp_runner()?,
            ))
        })
    })
}

/// Look every pixel of the result up at a given place in the image, `cv2.remap`.
///
/// Args:
///     image: (H, W), (H, W, 1) or (H, W, 3) uint8, uint16 or float32.
///     map_x, map_y: (H2, W2) float32, the source coordinates of each result pixel.
///     interpolation, border, border_value: see `warp_affine`.
///
/// Returns:
///     An image of (H2, W2) pixels, same number of dimensions and dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> image = np.array([[1, 2, 3]], np.uint8)
///     >>> x = np.array([[2, 1, 0]], np.float32)
///     >>> imgproc.remap(image, x, np.zeros_like(x))
///     array([[3, 2, 1]], dtype=uint8)
#[pyfunction]
#[pyo3(signature = (
    image, map_x, map_y, interpolation="linear", border="constant", border_value=0.0
))]
#[allow(clippy::too_many_arguments)]
fn remap<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    map_x: &Bound<'py, PyAny>,
    map_y: &Bound<'py, PyAny>,
    interpolation: &str,
    border: &str,
    border_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    with_pixel!("image", image, |P| {
        let image = Picture::<P>::read("image", image)?;
        let map_x = read::<f32>("map_x", map_x, "(H, W)")?;
        let (h, w) = image_size("map_x", &map_x.shape)?;
        let map_y = read::<f32>("map_y", map_y, &format!("({h}, {w})"))?;
        let interpolation = choice("interpolation", interpolation, INTERPOLATIONS)?;
        let border = border_mode(border, border_value)?;
        image.filter(py, "remap", |src| {
            Ok(cv_imgproc::remap_ex_ctx(
                src,
                &map_x.data,
                &map_y.data,
                w,
                h,
                interpolation,
                border,
                &runner()?,
            ))
        })
    })
}

/// Make the matrix that turns an image around a point, `cv2.getRotationMatrix2D`.
///
/// Args:
///     center: (x, y) of the point that stays in place.
///     angle: degrees, counter-clockwise.
///     scale: size factor.
///
/// Returns:
///     (2, 3) float64 for `warp_affine`.
///
/// Example:
///     >>> from cv_native import imgproc
///     >>> imgproc.rotation_matrix_2d((10, 20), 90).round(6)
///     array([[  0.,   1., -10.],
///            [ -1.,   0.,  30.]])
#[pyfunction]
#[pyo3(signature = (center, angle, scale=1.0))]
fn rotation_matrix_2d(
    py: Python<'_>,
    center: (f32, f32),
    angle: f64,
    scale: f64,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    positive("scale", scale)?;
    let center = Point2::new(center.0, center.1);
    rows(py, cv_imgproc::get_rotation_matrix_2d(center, angle, scale))
}

/// Halve an image after smoothing it, `cv2.pyrDown`.
///
/// Args:
///     image: (H, W), (H, W, 1) or (H, W, 3) uint8, uint16 or float32.
///
/// Returns:
///     The image with sides (H + 1) // 2 and (W + 1) // 2, same dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> imgproc.pyr_down(np.zeros((5, 8), np.uint8)).shape
///     (3, 4)
#[pyfunction]
fn pyr_down<'py>(py: Python<'py>, image: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    with_pixel!("image", image, |P| {
        Picture::<P>::read("image", image)?
            .filter(py, "pyr_down", |src| Ok(cv_imgproc::pyr_down(src)))
    })
}

/// Double an image and smooth it, `cv2.pyrUp`.
///
/// Args:
///     image: (H, W), (H, W, 1) or (H, W, 3) uint8, uint16 or float32.
///
/// Returns:
///     The image with sides 2 H and 2 W, same dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> imgproc.pyr_up(np.zeros((5, 8), np.uint8)).shape
///     (10, 16)
#[pyfunction]
fn pyr_up<'py>(py: Python<'py>, image: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    with_pixel!("image", image, |P| {
        let image = Picture::<P>::read("image", image)?;
        // The result must stay addressable, four times the pixels.
        let (w, h) = image.image.dimensions();
        size("image", (w.saturating_mul(2), h.saturating_mul(2)))?;
        image.filter(py, "pyr_up", |src| Ok(cv_imgproc::pyr_up(src)))
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::functions!(
        m,
        resize,
        warp_affine,
        warp_perspective,
        remap,
        rotation_matrix_2d,
        pyr_down,
        pyr_up,
    );
    Ok(())
}
