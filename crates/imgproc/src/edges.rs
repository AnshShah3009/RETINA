use cv_core::{Tensor, storage::Storage};
use cv_hal::compute::ComputeDevice;
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};
use cv_runtime::orchestrator::RuntimeRunner;
use image::{GrayImage, Pixel};
use rayon::prelude::*;
use tracing::{info, warn};

use crate::Sample;
use crate::channels::{
    Image, RowPadding, border_value, from_planes, map_coord, round_to_u8, to_planes,
};
use crate::convolve::{
    BorderMode, Kernel, convolve_with_border_into_ctx, gaussian_blur_with_border_into_ctx,
    hal_border, separable_convolve_linear_into_ctx,
};
use crate::sample::Rows;

/// OpenCV's `getSobelKernels` for one axis: the `ksize`-tap binomial
/// smoothing kernel differentiated `order` times, i.e. the coefficients of
/// `(1 + t)^(ksize - 1 - order) * (t - 1)^order`.
///
/// `order` must be below `ksize`.
fn sobel_kernel_1d(order: usize, ksize: usize) -> Vec<f32> {
    debug_assert!(order < ksize);
    let mut k = vec![0i32; ksize];
    k[0] = 1;
    for step in 0..ksize - 1 {
        // Multiply by (1 + t), or by (t - 1) for the last `order` steps.
        let sign = if step < ksize - 1 - order { 1 } else { -1 };
        for i in (0..ksize).rev() {
            k[i] = sign * k[i] + if i > 0 { k[i - 1] } else { 0 };
        }
    }
    k.into_iter().map(|v| v as f32).collect()
}

fn scharr_kernels_1d() -> (Vec<f32>, Vec<f32>) {
    (vec![-1.0, 0.0, 1.0], vec![3.0, 10.0, 3.0])
}

/// The `ksize` values [`sobel_ex`] can build separable Sobel kernels for.
pub const SOBEL_SUPPORTED_KSIZES: &[usize] = &[3, 5, 7];

/// Validate a Sobel kernel size.
///
/// Returns `Err` for any size that has no separable 1-D Sobel derivative /
/// smoothing kernel pair. Previously an unsupported size silently fell back to
/// the 3x3 pair, so `ksize = 4` produced bit-identical output to `ksize = 3`
/// with no error and no warning.
pub fn validate_sobel_ksize(ksize: usize) -> crate::Result<()> {
    if SOBEL_SUPPORTED_KSIZES.contains(&ksize) {
        Ok(())
    } else {
        Err(crate::ImgprocError::InvalidInput(format!(
            "sobel_ex: unsupported ksize = {}; supported sizes are {:?}. \
             An unsupported size is no longer silently treated as 3",
            ksize, SOBEL_SUPPORTED_KSIZES
        )))
    }
}

/// Validate a Sobel derivative order pair as `cv::getSobelKernels` does:
/// neither order negative, at least one positive, both below `ksize`.
fn validate_sobel_order(dx: i32, dy: i32, ksize: usize) -> crate::Result<(usize, usize)> {
    match (usize::try_from(dx), usize::try_from(dy)) {
        (Ok(ox), Ok(oy)) if ox + oy > 0 && ox < ksize && oy < ksize => Ok((ox, oy)),
        _ => Err(crate::ImgprocError::InvalidInput(format!(
            "sobel_ex: invalid derivative order dx = {dx}, dy = {dy} for ksize = {ksize}; \
             each must be in 0..ksize and at least one positive"
        ))),
    }
}

/// Compute a Sobel derivative image with an explicit kernel size,
/// `cv2.Sobel(src, -1, dx, dy, ksize, scale, delta, border)`.
///
/// `dx` and `dy` are derivative orders and `ksize` must be one of
/// [`SOBEL_SUPPORTED_KSIZES`] (3, 5, 7). The output is
/// `gradient * scale + delta` in the type of `src`; the transform is applied to
/// the signed gradient before that is rounded and saturated, so
/// `scale = 0.25, delta = 128` keeps both signs of a 3x3 first derivative in
/// `u8`. An `f32` image keeps them as they are.
///
/// # Errors
/// Returns [`crate::ImgprocError::InvalidInput`] if `ksize` is not supported,
/// instead of silently substituting the 3x3 kernel, or if an order is
/// negative, not below `ksize`, or both are zero (OpenCV raises there too).
#[allow(clippy::too_many_arguments)]
pub fn sobel_ex<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    dx: i32,
    dy: i32,
    ksize: usize,
    scale: f32,
    delta: f32,
    border: BorderMode<P::Subpixel>,
) -> crate::Result<Image<P>> {
    validate_sobel_ksize(ksize)?;
    match cv_runtime::best_runner().map(|(r, _)| r) {
        Ok(runner) => sobel_ex_ctx(src, dx, dy, ksize, scale, delta, border, &runner),
        Err(_) => {
            warn!("GPU not available for sobel, falling back to CPU");
            sobel_ex_ctx(
                src,
                dx,
                dy,
                ksize,
                scale,
                delta,
                border,
                &cv_runtime::RuntimeRunner::Sync(cv_hal::DeviceId(0)),
            )
        }
    }
}

/// Compute a Sobel derivative image with an explicit kernel size and an
/// explicit execution group.
///
/// # Errors
/// Returns [`crate::ImgprocError::InvalidInput`] if `ksize` is not one of
/// [`SOBEL_SUPPORTED_KSIZES`] or the derivative orders are invalid; see
/// [`sobel_ex`].
#[allow(clippy::too_many_arguments)]
pub fn sobel_ex_ctx<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    dx: i32,
    dy: i32,
    ksize: usize,
    scale: f32,
    delta: f32,
    border: BorderMode<P::Subpixel>,
    group: &RuntimeRunner,
) -> crate::Result<Image<P>> {
    validate_sobel_ksize(ksize)?;
    let (order_x, order_y) = validate_sobel_order(dx, dy, ksize)?;
    if let Ok(ComputeDevice::Gpu(gpu)) = group.device() {
        // NOTE: GPU Sobel shader (sobel.wgsl) expects packed u8-in-u32 input but the Rust
        // host side uploads f32 tensors. The GPU path only works for ksize==3 single-axis
        // Sobel because `sobel_gpu()` converts to f32 before dispatch and converts back
        // after readback.  A full fix requires either (a) rewriting the WGSL shader to
        // accept f32 storage buffers, or (b) packing u8 pixels into u32 on the host before
        // upload.  Until then, all other cases fall through to the CPU separable path.
        if ksize == 3
            && P::CHANNEL_COUNT == 1
            && ((dx == 1 && dy == 0) || (dx == 0 && dy == 1))
            && let Ok(result) = sobel_gpu(gpu, src, ksize, scale, delta, border)
        {
            info!(
                "GPU sobel_ex: executed on GPU ({}x{})",
                src.width(),
                src.height()
            );
            let (gx, gy) = result;
            let target = if dx == 1 { gx } else { gy };
            return Ok(target);
        }
    }

    let mut out = Image::<P>::new(src.width(), src.height());
    let kx = sobel_kernel_1d(order_x, ksize);
    let ky = sobel_kernel_1d(order_y, ksize);

    // Use separable convolution for performance
    separable_convolve_linear_into_ctx(src, &mut out, &kx, &ky, scale, delta, border, group);
    Ok(out)
}

fn sobel_gpu<P: Pixel<Subpixel: Sample>>(
    gpu: &cv_hal::gpu::GpuContext,
    src: &Image<P>,
    ksize: usize,
    scale: f32,
    delta: f32,
    border: BorderMode<P::Subpixel>,
) -> cv_hal::Result<(Image<P>, Image<P>)> {
    use cv_hal::context::ComputeContext;
    let input_gpu = to_planes::<_, f32>(src.as_raw(), src.dimensions())?.to_gpu_ctx(gpu)?;

    let (gx_gpu, gy_gpu) = gpu.sobel_with_border(&input_gpu, 1, 1, ksize, hal_border(border))?;

    let gx_cpu: Tensor<f32, cv_core::CpuStorage<f32>> = gx_gpu.to_cpu()?;
    let gy_cpu: Tensor<f32, cv_core::CpuStorage<f32>> = gy_gpu.to_cpu()?;

    let image = |planes: &[f32]| {
        from_planes(planes, src.width(), src.height(), |v: f32| {
            P::Subpixel::round(v * scale + delta)
        })
    };
    let gx = image(gx_cpu.storage.as_slice().unwrap())?;
    let gy = image(gy_cpu.storage.as_slice().unwrap())?;

    Ok((gx, gy))
}

/// Scharr derivative, `cv2.Scharr(src, -1, dx, dy, scale, delta, border)`.
///
/// Like [`sobel_ex`], `scale` and `delta` are applied to the signed gradient
/// before it is stored in the type of `src`.
///
/// # Errors
/// Returns [`crate::ImgprocError::InvalidInput`] unless `(dx, dy)` is `(1, 0)`
/// or `(0, 1)`, the only derivatives the kernel has.
pub fn scharr_ex<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    dx: i32,
    dy: i32,
    scale: f32,
    delta: f32,
    border: BorderMode<P::Subpixel>,
) -> crate::Result<Image<P>> {
    match cv_runtime::best_runner().map(|(r, _)| r) {
        Ok(runner) => scharr_ex_ctx(src, dx, dy, scale, delta, border, &runner),
        Err(_) => {
            // Fallback: compute on CPU
            scharr_ex_ctx(
                src,
                dx,
                dy,
                scale,
                delta,
                border,
                &cv_runtime::RuntimeRunner::Sync(cv_hal::DeviceId(0)),
            )
        }
    }
}

/// [`scharr_ex`] on an explicit runner.
///
/// # Errors
/// See [`scharr_ex`].
pub fn scharr_ex_ctx<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    dx: i32,
    dy: i32,
    scale: f32,
    delta: f32,
    border: BorderMode<P::Subpixel>,
    group: &RuntimeRunner,
) -> crate::Result<Image<P>> {
    let (deriv, smooth) = scharr_kernels_1d();
    let (kx, ky) = match (dx, dy) {
        (1, 0) => (deriv, smooth),
        (0, 1) => (smooth, deriv),
        _ => {
            return Err(crate::ImgprocError::InvalidInput(format!(
                "scharr_ex: invalid derivative order dx = {dx}, dy = {dy}; \
                 one of them must be 1 and the other 0"
            )));
        }
    };
    let mut out = Image::<P>::new(src.width(), src.height());
    separable_convolve_linear_into_ctx(src, &mut out, &kx, &ky, scale, delta, border, group);
    Ok(out)
}

pub fn sobel_with_border<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    border: BorderMode<P::Subpixel>,
) -> (Image<P>, Image<P>) {
    let runner = cv_runtime::default_runner().unwrap_or_else(|_| {
        // Fallback: use CPU registry if available
        cv_runtime::registry()
            .ok()
            .map(|reg| cv_runtime::RuntimeRunner::Sync(reg.default_cpu().id()))
            .unwrap_or_else(|| cv_runtime::RuntimeRunner::Sync(cv_hal::DeviceId(0)))
    });
    let gx = sobel_ex_ctx(src, 1, 0, 3, 1.0, 0.0, border, &runner).expect("ksize=3 is supported");
    let gy = sobel_ex_ctx(src, 0, 1, 3, 1.0, 0.0, border, &runner).expect("ksize=3 is supported");
    (gx, gy)
}

/// 3x3 Sobel `(dx, dy)` pair with OpenCV's default border,
/// [`BorderMode::Reflect101`] (it used to be `Replicate`). Use
/// [`sobel_with_border`] for any other border.
///
/// The images have the type of `src`, so in `u8` and `u16` negative derivatives,
/// the edges from bright to dark, are 0. Use [`sobel_i16`] for signed ones and [`gradient_magnitude`]
/// for the strength of all edges.
pub fn sobel<P: Pixel<Subpixel: Sample>>(src: &Image<P>) -> (Image<P>, Image<P>) {
    sobel_with_border(src, BorderMode::Reflect101)
}

pub fn scharr_with_border<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    border: BorderMode<P::Subpixel>,
) -> (Image<P>, Image<P>) {
    let runner = cv_runtime::default_runner().unwrap_or_else(|_| {
        // Fallback: use CPU registry if available
        cv_runtime::registry()
            .ok()
            .map(|reg| cv_runtime::RuntimeRunner::Sync(reg.default_cpu().id()))
            .unwrap_or_else(|| cv_runtime::RuntimeRunner::Sync(cv_hal::DeviceId(0)))
    });
    let gx = scharr_ex_ctx(src, 1, 0, 1.0, 0.0, border, &runner).expect("a first derivative");
    let gy = scharr_ex_ctx(src, 0, 1, 1.0, 0.0, border, &runner).expect("a first derivative");
    (gx, gy)
}

/// Scharr `(dx, dy)` pair with OpenCV's default border,
/// [`BorderMode::Reflect101`] (it used to be `Replicate`). Use
/// [`scharr_with_border`] for any other border.
pub fn scharr<P: Pixel<Subpixel: Sample>>(src: &Image<P>) -> (Image<P>, Image<P>) {
    scharr_with_border(src, BorderMode::Reflect101)
}

/// Signed 3x3 Sobel derivatives, `cv2.Sobel(src, CV_16S, 1, 0)` and
/// `cv2.Sobel(src, CV_16S, 0, 1)`, row by row; from -1020 to 1020.
///
/// ```
/// use cv_imgproc::{BorderMode, sobel_i16};
/// use image::{GrayImage, Luma};
///
/// // A step from bright to dark.
/// let img = GrayImage::from_fn(4, 3, |x, _| Luma([if x < 2 { 50 } else { 0 }]));
/// let (gx, gy) = sobel_i16(&img, BorderMode::Reflect101);
/// assert_eq!(gx[..4], [0, -200, -200, 0]);
/// assert!(gy.iter().all(|&v| v == 0));
/// ```
pub fn sobel_i16(src: &GrayImage, border: BorderMode) -> (Vec<i16>, Vec<i16>) {
    let (width, height) = (src.width() as usize, src.height() as usize);
    let mut gx = vec![0i16; width * height];
    let mut gy = vec![0i16; width * height];
    if width == 0 || height == 0 {
        return (gx, gy);
    }
    let padding = RowPadding::new(width, 1, 1, 1, border);
    let stride = padding.row_len();
    let mut padded = vec![0i16; stride * height];
    padded
        .par_chunks_mut(stride)
        .zip(src.par_chunks(width))
        .for_each(|(out, row)| {
            padding.pad(row, out, |row, out| {
                for (out, &v) in out.iter_mut().zip(row) {
                    *out = i16::from(v);
                }
            });
        });
    let outside = vec![i16::from(border_value(border)); stride];
    let row = |y: isize| match map_coord(y, height, border) {
        Some(y) => &padded[y * stride..][..stride],
        None => &outside,
    };
    gx.par_chunks_mut(width)
        .zip(gy.par_chunks_mut(width))
        .enumerate()
        .for_each(|(y, (gx, gy))| {
            let y = y as isize;
            let above = row(y - 1).windows(3);
            let below = row(y + 1).windows(3);
            let rows = above.zip(row(y).windows(3)).zip(below);
            for ((gx, gy), ((a, b), c)) in gx.iter_mut().zip(gy).zip(rows) {
                *gx = a[2] - a[0] + 2 * (b[2] - b[0]) + c[2] - c[0];
                *gy = c[0] - a[0] + 2 * (c[1] - a[1]) + c[2] - a[2];
            }
        });
    (gx, gy)
}

/// Length of the 3x3 Sobel gradient of `src`, rounded and saturated to `u8`:
/// `cv2.magnitude` of the two derivatives. Edges count alike whether they go
/// from dark to bright or back.
///
/// ```
/// use cv_imgproc::{BorderMode, gradient_magnitude};
/// use image::{GrayImage, Luma};
///
/// let img = GrayImage::from_fn(4, 3, |x, _| Luma([if x < 2 { 50 } else { 0 }]));
/// let strength = gradient_magnitude(&img, BorderMode::Reflect101);
/// assert_eq!(strength.as_raw()[..4], [0, 200, 200, 0]);
/// ```
pub fn gradient_magnitude(src: &GrayImage, border: BorderMode) -> GrayImage {
    let (gx, gy) = sobel_i16(src, border);
    let mut out = GrayImage::new(src.width(), src.height());
    out.par_iter_mut()
        .zip(gx.par_iter().zip(&gy))
        .with_min_len(4096)
        .for_each(|(out, (&gx, &gy))| {
            let (gx, gy) = (f32::from(gx), f32::from(gy));
            *out = round_to_u8((gx * gx + gy * gy).sqrt());
        });
    out
}

/// `sqrt(gx^2 + gy^2)` of two images.
#[deprecated(
    note = "the `u8` derivatives of `sobel` have lost every edge from bright to dark; \
            use `gradient_magnitude` on the source image"
)]
pub fn sobel_magnitude(gx: &GrayImage, gy: &GrayImage) -> GrayImage {
    let runner = cv_runtime::default_runner().unwrap_or_else(|_| {
        // Fallback: use CPU registry if available
        cv_runtime::registry()
            .ok()
            .map(|reg| cv_runtime::RuntimeRunner::Sync(reg.default_cpu().id()))
            .unwrap_or_else(|| cv_runtime::RuntimeRunner::Sync(cv_hal::DeviceId(0)))
    });
    #[allow(deprecated)]
    sobel_magnitude_ctx(gx, gy, &runner)
}

/// [`sobel_magnitude`] on an explicit runner.
#[deprecated(note = "see `sobel_magnitude`; use `gradient_magnitude` on the source image")]
pub fn sobel_magnitude_ctx(gx: &GrayImage, gy: &GrayImage, group: &RuntimeRunner) -> GrayImage {
    group.run(|| {
        let width = gx.width();
        let height = gx.height();
        let count = (width * height) as usize;
        let mut output = vec![0u8; count];

        output
            .par_iter_mut()
            .zip(gx.as_raw().par_iter())
            .zip(gy.as_raw().par_iter())
            .for_each(|((out, &gx_val), &gy_val)| {
                let gx_f = gx_val as f32;
                let gy_f = gy_val as f32;
                let mag = (gx_f * gx_f + gy_f * gy_f).sqrt();
                *out = mag.round_ties_even().min(255.0) as u8;
            });

        GrayImage::from_raw(width, height, output).unwrap_or_else(|| GrayImage::new(width, height))
    })
}

/// `cv2.Laplacian(src, -1, ksize=1)`: the 4-neighbour kernel
/// `[0 1 0; 1 -4 1; 0 1 0]`, in the type of `src`, with OpenCV's default border
/// [`BorderMode::Reflect101`] (it used to be `Replicate`). Use
/// [`laplacian_with_border`] for any other border.
pub fn laplacian<P: Pixel<Subpixel: Sample>>(src: &Image<P>) -> Image<P> {
    laplacian_with_border(src, BorderMode::Reflect101)
}

/// [`laplacian`] with an explicit border.
pub fn laplacian_with_border<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    border: BorderMode<P::Subpixel>,
) -> Image<P> {
    let runner = cv_runtime::default_runner().unwrap_or_else(|_| {
        // Fallback: use CPU registry if available
        cv_runtime::registry()
            .ok()
            .map(|reg| cv_runtime::RuntimeRunner::Sync(reg.default_cpu().id()))
            .unwrap_or_else(|| cv_runtime::RuntimeRunner::Sync(cv_hal::DeviceId(0)))
    });
    laplacian_with_border_ctx(src, border, &runner)
}

/// [`laplacian`] on an explicit runner (reflect-101 border).
pub fn laplacian_ctx<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    group: &RuntimeRunner,
) -> Image<P> {
    laplacian_with_border_ctx(src, BorderMode::Reflect101, group)
}

/// [`laplacian_with_border`] on an explicit runner.
pub fn laplacian_with_border_ctx<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    border: BorderMode<P::Subpixel>,
    group: &RuntimeRunner,
) -> Image<P> {
    let kernel = Kernel::from_slice(&[0.0, 1.0, 0.0, 1.0, -4.0, 1.0, 0.0, 1.0, 0.0], 3, 3);
    let mut out = Image::<P>::new(src.width(), src.height());
    convolve_with_border_into_ctx(src, &mut out, &kernel, border, group);
    out
}

/// Options for [`canny_with_options`].
///
/// The default reproduces `cv2.Canny(img, low, high)`: aperture 3,
/// `L2gradient = false`, no smoothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CannyOptions {
    /// Use `sqrt(dx² + dy²)` instead of `|dx| + |dy|` (OpenCV's
    /// `L2gradient`). Thresholds stay in gradient units either way.
    pub l2_gradient: bool,
    /// Gaussian pre-blur (σ, BORDER_REFLECT_101) before the gradient.
    /// OpenCV's Canny does not smooth; `None` matches it.
    pub blur_sigma: Option<f32>,
}

/// OpenCV's Canny on an 8-bit image: Sobel 3x3 (BORDER_REPLICATE), integer
/// L1 or squared-L2 magnitude, NMS strict towards left/up (`>`) and
/// non-strict towards right/down (`>=`), strict on both diagonal neighbours,
/// thresholds strict, 8-connected hysteresis. Pixels outside the image have
/// magnitude 0. The implementation lives in cv-hal
/// (`cv_hal::cpu::canny_opencv`) so the GPU kernel shares its thresholds and
/// hysteresis.
fn canny_cpu(src: &GrayImage, low: f64, high: f64, l2: bool) -> GrayImage {
    let (w, h) = (src.width() as usize, src.height() as usize);
    let out = cv_hal::cpu::canny_opencv::canny_u8(src.as_raw(), w, h, low, high, l2);
    GrayImage::from_raw(src.width(), src.height(), out)
        .unwrap_or_else(|| GrayImage::new(src.width(), src.height()))
}

/// Canny edge detector, `cv2.Canny(src, low_threshold, high_threshold)`.
///
/// No smoothing is applied (OpenCV does not smooth either); blur the input
/// first, or use [`canny_with_options`] with `blur_sigma`, if it is noisy.
/// The gradient is a 3x3 Sobel and the magnitude is L1 (`|dx| + |dy|`).
/// Output is 0/255.
pub fn canny(src: &GrayImage, low_threshold: u8, high_threshold: u8) -> GrayImage {
    canny_with_options(
        src,
        low_threshold as f32,
        high_threshold as f32,
        &CannyOptions::default(),
    )
}

/// Canny with f32 thresholds (may exceed 255: the L1 Sobel magnitude goes up
/// to 2040) and [`CannyOptions`]. `CannyOptions::default()` matches
/// `cv2.Canny(src, low, high)`; `l2_gradient: true` matches
/// `cv2.Canny(src, low, high, L2gradient=True)`. `low > high` are swapped, as
/// in OpenCV.
pub fn canny_with_options(
    src: &GrayImage,
    low_threshold: f32,
    high_threshold: f32,
    options: &CannyOptions,
) -> GrayImage {
    let runner = cv_runtime::default_runner().unwrap_or_else(|_| {
        warn!("GPU not available for canny, falling back to CPU");
        cv_runtime::registry()
            .ok()
            .map(|reg| cv_runtime::RuntimeRunner::Sync(reg.default_cpu().id()))
            .unwrap_or_else(|| cv_runtime::RuntimeRunner::Sync(cv_hal::DeviceId(0)))
    });
    canny_with_options_ctx(src, low_threshold, high_threshold, options, &runner)
}

/// [`canny`] on a given runner.
pub fn canny_ctx(
    src: &GrayImage,
    low_threshold: u8,
    high_threshold: u8,
    group: &RuntimeRunner,
) -> GrayImage {
    canny_with_options_ctx(
        src,
        low_threshold as f32,
        high_threshold as f32,
        &CannyOptions::default(),
        group,
    )
}

/// [`canny_with_options`] on a given runner.
///
/// On a GPU runner the `canny.wgsl` kernel runs Sobel, NMS and the double
/// threshold (integer arithmetic, bit-exact with the CPU path and with
/// OpenCV, L1 or L2); hysteresis runs on the host. The optional pre-blur
/// always uses the CPU Gaussian, because the GPU Gaussian ignores the border
/// mode (BORDER_REFLECT_101 here) and would change the edges. On any GPU
/// error the CPU path runs instead.
pub fn canny_with_options_ctx(
    src: &GrayImage,
    low_threshold: f32,
    high_threshold: f32,
    options: &CannyOptions,
    group: &RuntimeRunner,
) -> GrayImage {
    if src.width() == 0 || src.height() == 0 {
        return GrayImage::new(src.width(), src.height());
    }

    let blurred;
    let input = match options.blur_sigma {
        Some(sigma) if sigma > 0.0 => {
            blurred = gaussian_blur_with_border_into_ctx(src, sigma, BorderMode::Reflect101, group);
            &blurred
        }
        _ => src,
    };

    if let Ok(ComputeDevice::Gpu(gpu)) = group.device() {
        match canny_gpu(
            gpu,
            input,
            low_threshold,
            high_threshold,
            options.l2_gradient,
        ) {
            Ok(res) => {
                info!(
                    "GPU canny: executed on GPU ({}x{})",
                    src.width(),
                    src.height()
                );
                return res;
            }
            Err(e) => warn!("GPU canny failed ({e}), falling back to CPU"),
        }
    }

    group.run(|| {
        canny_cpu(
            input,
            low_threshold as f64,
            high_threshold as f64,
            options.l2_gradient,
        )
    })
}

fn canny_gpu(
    gpu: &cv_hal::gpu::GpuContext,
    src: &GrayImage,
    low: f32,
    high: f32,
    l2: bool,
) -> cv_hal::Result<GrayImage> {
    let (w, h) = (src.width() as usize, src.height() as usize);
    let out =
        cv_hal::gpu_kernels::canny::canny_u8(gpu, src.as_raw(), w, h, low as f64, high as f64, l2)?;
    GrayImage::from_raw(src.width(), src.height(), out)
        .ok_or_else(|| cv_hal::Error::MemoryError("Failed to create image from mask".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    #[test]
    fn sobel_constant_image_is_zero() {
        let mut img = GrayImage::new(16, 16);
        for y in 0..16 {
            for x in 0..16 {
                img.put_pixel(x, y, Luma([100]));
            }
        }
        let (gx, gy) = sobel_with_border(&img, BorderMode::Reflect101);
        assert!(gx.as_raw().iter().all(|&v| v == 0));
        assert!(gy.as_raw().iter().all(|&v| v == 0));
    }

    #[test]
    fn sobel_vertical_edge() {
        let mut img = GrayImage::new(16, 16);
        // Left half: black, right half: white
        for y in 0..16 {
            for x in 0..16 {
                let val = if x < 8 { 0u8 } else { 255u8 };
                img.put_pixel(x, y, Luma([val]));
            }
        }
        let (gx, _gy) = sobel(&img);
        // X-gradient should be high at vertical edges
        assert!(gx.get_pixel(8, 8)[0] > 100);
    }

    #[test]
    fn sobel_horizontal_edge() {
        let mut img = GrayImage::new(16, 16);
        // Top half: black, bottom half: white
        for y in 0..16 {
            for x in 0..16 {
                let val = if y < 8 { 0u8 } else { 255u8 };
                img.put_pixel(x, y, Luma([val]));
            }
        }
        let (_gx, gy) = sobel(&img);
        // Y-gradient should be high at horizontal edges
        assert!(gy.get_pixel(8, 8)[0] > 100);
    }

    #[test]
    fn laplacian_constant_image() {
        let mut img = GrayImage::new(16, 16);
        for y in 0..16 {
            for x in 0..16 {
                img.put_pixel(x, y, Luma([128]));
            }
        }
        let lap = laplacian(&img);

        // Laplacian of constant image should be zero
        assert!(lap.as_raw().iter().all(|&v| v < 10));
    }

    #[test]
    fn laplacian_edge_detection() {
        let mut img = GrayImage::new(20, 20);
        // Create a white square in the center
        for y in 5..15 {
            for x in 5..15 {
                img.put_pixel(x, y, Luma([255]));
            }
        }
        let lap = laplacian(&img);

        // Laplacian should respond to edges
        // Should detect some variation at the boundary
        assert!(lap.as_raw().iter().any(|&v| v > 0));
    }

    #[test]
    fn scharr_output_dimensions() {
        let mut img = GrayImage::new(32, 24);
        for y in 0..24 {
            for x in 0..32 {
                img.put_pixel(x, y, Luma([128]));
            }
        }
        let (gx, gy) = scharr(&img);

        assert_eq!(gx.width(), 32);
        assert_eq!(gx.height(), 24);
        assert_eq!(gy.width(), 32);
        assert_eq!(gy.height(), 24);
    }

    #[test]
    fn canny_basic() {
        let mut img = GrayImage::new(32, 32);
        // Create a white square
        for y in 8..24 {
            for x in 8..24 {
                img.put_pixel(x, y, Luma([255]));
            }
        }
        let edges = canny(&img, 50u8, 150u8);

        assert_eq!(edges.width(), 32);
        assert_eq!(edges.height(), 32);
        // Should detect some edges
        assert!(edges.as_raw().iter().any(|&v| v > 0));
    }

    #[test]
    fn canny_uniform_image() {
        let img = GrayImage::new(32, 32);
        let edges = canny(&img, 50u8, 150u8);

        // Uniform image should have no edges
        assert!(edges.as_raw().iter().all(|&v| v == 0));
    }

    #[test]
    fn canny_threshold_effect() {
        let mut img = GrayImage::new(32, 32);
        for y in 8..24 {
            for x in 8..24 {
                img.put_pixel(x, y, Luma([255]));
            }
        }

        let edges_low = canny(&img, 10u8, 50u8);
        let edges_high = canny(&img, 100u8, 200u8);

        // Lower threshold should detect more edges
        let low_count = edges_low.as_raw().iter().filter(|&&v| v > 0).count();
        let high_count = edges_high.as_raw().iter().filter(|&&v| v > 0).count();
        assert!(low_count >= high_count);
    }

    #[test]
    fn test_canny_finds_step_edge() {
        // 64x64 image: left half = 0, right half = 255
        let mut img = GrayImage::new(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                let val = if x < 32 { 0u8 } else { 255u8 };
                img.put_pixel(x, y, Luma([val]));
            }
        }

        let edges = canny(&img, 50, 150);

        // Check that edges are detected near columns 31-32 (the boundary)
        // Count edge pixels in columns 30-33 vs. the rest of the image
        let mut edge_count_near_boundary = 0u32;
        let mut edge_count_elsewhere = 0u32;
        // Only check interior rows
        for y in 5..59 {
            for x in 0..64 {
                if edges.get_pixel(x, y)[0] > 0 {
                    if (30..=33).contains(&x) {
                        edge_count_near_boundary += 1;
                    } else {
                        edge_count_elsewhere += 1;
                    }
                }
            }
        }

        assert!(
            edge_count_near_boundary > 0,
            "Canny should detect edges near the step boundary (columns 31-32)"
        );
        // The vast majority of edge pixels should be at the boundary
        assert!(
            edge_count_near_boundary > edge_count_elsewhere,
            "Most edges should be at the boundary: boundary={}, elsewhere={}",
            edge_count_near_boundary,
            edge_count_elsewhere
        );
    }

    #[test]
    fn canny_various_sizes() {
        for size in &[16, 32, 48, 64] {
            let mut img = GrayImage::new(*size, *size);
            for y in 0..*size {
                for x in 0..*size {
                    let val = if (x + y) % 2 == 0 { 0u8 } else { 255u8 };
                    img.put_pixel(x, y, Luma([val]));
                }
            }
            let edges = canny(&img, 50u8, 150u8);

            assert_eq!(edges.width(), *size);
            assert_eq!(edges.height(), *size);
        }
    }
}
