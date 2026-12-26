//! `cv_native.photo`: inpainting, denoising, tone mapping and stitching (cv-photo).

mod stitching;

use cv_core::tensor::CpuTensor;
use numpy::PyArrayDyn;
use pyo3::prelude::*;

use crate::helpers::{read_tensor, require, run, tensor_to_py};

type FloatImage<'py> = Bound<'py, PyArrayDyn<f32>>;

const IMAGE: &str = "(H, W) or (H, W, C)";

/// Number of dimensions of an array argument that was already read.
fn ndim(obj: &Bound<'_, PyAny>) -> PyResult<usize> {
    obj.getattr("ndim")?.extract()
}

fn image_and_mask(
    image: &Bound<'_, PyAny>,
    mask: &Bound<'_, PyAny>,
) -> PyResult<(CpuTensor<f32>, CpuTensor<u8>)> {
    let image = read_tensor::<f32>("image", image, IMAGE)?;
    let (h, w) = image.shape.hw();
    let mask = read_tensor::<u8>("mask", mask, &format!("({h}, {w})"))?;
    Ok((image, mask))
}

/// Fill in missing pixels with Telea's fast marching method, `cv2.INPAINT_TELEA`.
///
/// Args:
///     image: (H, W) or (H, W, C) float32.
///     mask: (H, W) uint8; pixels that are not 0 are filled in.
///     radius: size of the neighbourhood that each pixel is computed from.
///
/// Returns:
///     The filled image, same shape and dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import photo
///     >>> image, mask = np.full((9, 9), 0.5, np.float32), np.zeros((9, 9), np.uint8)
///     >>> image[4, 4], mask[4, 4] = 0.0, 255
///     >>> float(photo.inpaint_telea(image, mask, radius=3.0)[4, 4])
///     0.5
#[pyfunction]
#[pyo3(signature = (image, mask, radius=3.0))]
fn inpaint_telea<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    mask: &Bound<'py, PyAny>,
    radius: f32,
) -> PyResult<FloatImage<'py>> {
    let (tensor, mask) = image_and_mask(image, mask)?;
    require(
        "radius",
        radius,
        radius > 0.0 && radius.is_finite(),
        "a positive number",
    )?;
    let out = run(py, "inpaint_telea", || {
        Ok(cv_photo::inpaint_telea(&tensor, &mask, radius)?)
    })?;
    tensor_to_py(py, &out, ndim(image)?)
}

/// Fill in missing pixels by diffusion along the edges, `cv2.INPAINT_NS`.
///
/// Args:
///     image: (H, W) or (H, W, C) float32, at least 3 x 3 pixels.
///     mask: (H, W) uint8; pixels that are not 0 are filled in.
///     iterations: number of diffusion steps.
///
/// Returns:
///     The filled image, same shape and dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import photo
///     >>> image, mask = np.full((9, 9), 0.5, np.float32), np.zeros((9, 9), np.uint8)
///     >>> image[4, 4], mask[4, 4] = 0.0, 255
///     >>> round(float(photo.inpaint_ns(image, mask)[4, 4]), 3)
///     0.5
#[pyfunction]
#[pyo3(signature = (image, mask, iterations=100))]
fn inpaint_ns<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    mask: &Bound<'py, PyAny>,
    iterations: u32,
) -> PyResult<FloatImage<'py>> {
    let (tensor, mask) = image_and_mask(image, mask)?;
    let out = run(py, "inpaint_ns", || {
        // The Rust function documents its radius as unused.
        Ok(cv_photo::inpaint_ns(&tensor, &mask, 0.0, iterations)?)
    })?;
    tensor_to_py(py, &out, ndim(image)?)
}

/// Compress an HDR image to [0, 1] with Reinhard's global operator, L / (1 + L).
///
/// The luminance L is scaled first so that its geometric mean becomes 0.18. This is not the
/// operator of `cv2.createTonemapReinhard`, which adapts to each pixel.
///
/// Args:
///     hdr: radiance, (H, W) or (H, W, 3) float64, channels in RGB order.
///     gamma: gamma of the display; 1 keeps the result linear.
///
/// Returns:
///     The image, same shape, float32 in [0, 1].
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import photo
///     >>> hdr = np.array([[0.01, 1.0, 100.0]])
///     >>> ldr = photo.tonemap_reinhard(hdr, gamma=2.2)
///     >>> ldr.dtype.name, bool(0 < ldr.min() < ldr.max() <= 1)
///     ('float32', True)
#[pyfunction]
#[pyo3(signature = (hdr, gamma=2.2))]
fn tonemap_reinhard<'py>(
    py: Python<'py>,
    hdr: &Bound<'py, PyAny>,
    gamma: f64,
) -> PyResult<FloatImage<'py>> {
    let tensor = read_tensor::<f64>("hdr", hdr, "(H, W) or (H, W, 3)")?;
    require(
        "gamma",
        gamma,
        gamma > 0.0 && gamma.is_finite(),
        "a positive number",
    )?;
    let out = run(py, "tonemap_reinhard", || {
        Ok(cv_photo::tonemap_reinhard(&tensor, gamma)?)
    })?;
    tensor_to_py(py, &out, ndim(hdr)?)
}

/// Remove noise with non-local means, `cv2.fastNlMeansDenoising`.
///
/// Args:
///     image: (H, W) float32.
///     h: filter strength, in the units of the image; more removes more noise and more detail.
///     template_window: side of the patches that are compared, odd.
///     search_window: side of the area that is searched for similar patches, odd.
///
/// Returns:
///     The denoised image, same shape and dtype.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import photo
///     >>> noisy = np.random.default_rng(0).normal(0.5, 0.1, (32, 32)).astype(np.float32)
///     >>> bool(photo.fast_nl_means_denoising(noisy, h=0.2).std() < noisy.std())
///     True
#[pyfunction]
#[pyo3(signature = (image, h, template_window=7, search_window=21))]
fn fast_nl_means_denoising<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    h: f32,
    template_window: usize,
    search_window: usize,
) -> PyResult<FloatImage<'py>> {
    let tensor = read_tensor::<f32>("image", image, "(H, W)")?;
    require("h", h, h > 0.0 && h.is_finite(), "a positive number")?;
    for (name, window) in [
        ("template_window", template_window),
        ("search_window", search_window),
    ] {
        require(name, window, window % 2 == 1, "an odd number")?;
    }
    let out = run(py, "fast_nl_means_denoising", || {
        Ok(cv_photo::fast_nl_means_denoising(
            &tensor,
            h,
            template_window,
            search_window,
        )?)
    })?;
    tensor_to_py(py, &out, 2)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::functions!(
        m,
        inpaint_telea,
        inpaint_ns,
        tonemap_reinhard,
        fast_nl_means_denoising,
    );
    m.add_class::<stitching::PyStitcher>()?;
    m.add_class::<stitching::PyStitchAlignment>()?;
    m.add_class::<stitching::PyPanorama>()?;
    Ok(())
}
