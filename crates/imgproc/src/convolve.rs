use crate::channels::{
    Image8, RowPadding, border_value, from_planes, map_coord, round_to_u8, to_planes,
};
use crate::rows::{
    BOX_LANES, Divisor, MAX_U32_WEIGHT, WindowSum, round_to_bytes, slide_box, to_f32, weighted_sum,
};
use cv_core::{Tensor, TensorShape};
use cv_hal::compute::ComputeDevice;
use cv_hal::context::BorderMode as HalBorderMode;
use cv_hal::gpu::GpuContext;
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};
use cv_runtime::orchestrator::{RuntimeRunner, scheduler};
use image::Pixel;
use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct Kernel {
    pub data: Vec<f32>,
    pub width: usize,
    pub height: usize,
}

impl Kernel {
    pub fn new(data: Vec<f32>, width: usize, height: usize) -> Self {
        assert_eq!(data.len(), width * height);
        Self {
            data,
            width,
            height,
        }
    }

    pub fn from_slice(data: &[f32], width: usize, height: usize) -> Self {
        Self::new(data.to_vec(), width, height)
    }

    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    pub fn center(&self) -> (isize, isize) {
        ((self.width / 2) as isize, (self.height / 2) as isize)
    }

    pub fn get(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.width + x]
    }

    pub fn normalize(&mut self) {
        let sum: f32 = self.data.iter().sum();
        if sum != 0.0 {
            for v in &mut self.data {
                *v /= sum;
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BorderMode {
    Constant(u8),
    Replicate,
    Reflect,
    Reflect101,
    Wrap,
}

pub fn box_kernel(size: usize) -> Kernel {
    let value = 1.0 / (size * size) as f32;
    Kernel::new(vec![value; size * size], size, size)
}

/// OpenCV's fixed kernels for `getGaussianKernel(size, sigma <= 0)` with
/// `size <= 9` (`small_gaussian_tab` in `smooth.dispatch.cpp`).
fn small_gaussian_table(size: usize) -> Option<&'static [f32]> {
    match size {
        1 => Some(&[1.0]),
        3 => Some(&[0.25, 0.5, 0.25]),
        5 => Some(&[0.0625, 0.25, 0.375, 0.25, 0.0625]),
        7 => Some(&[
            0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125,
        ]),
        9 => Some(&[
            0.015625, 0.05078125, 0.1171875, 0.19921875, 0.234375, 0.19921875, 0.1171875,
            0.05078125, 0.015625,
        ]),
        _ => None,
    }
}

/// OpenCV's sigma for a kernel `size` when the given sigma is not positive:
/// `0.3 * ((size - 1) * 0.5 - 1) + 0.8`.
fn sigma_from_size(size: usize) -> f32 {
    (0.3 * ((size as f64 - 1.0) * 0.5 - 1.0) + 0.8) as f32
}

/// 2-D Gaussian kernel of `size x size` taps, normalised to sum to 1.
///
/// A `sigma` that is not positive (zero, negative or NaN) is derived from
/// `size` as `cv::getGaussianKernel` does: OpenCV's fixed tables for sizes
/// 1-9 (the kernel is then their outer product), otherwise
/// `0.3 * ((size - 1) * 0.5 - 1) + 0.8`. It used to divide by `sigma² = 0`
/// and return NaN taps.
pub fn gaussian_kernel(sigma: f32, size: usize) -> Kernel {
    if !(sigma > 0.0) {
        if let Some(t) = small_gaussian_table(size) {
            let data = t
                .iter()
                .flat_map(|&a| t.iter().map(move |&b| a * b))
                .collect();
            return Kernel::new(data, size, size);
        }
        return gaussian_kernel(sigma_from_size(size), size);
    }
    let mut data = Vec::with_capacity(size * size);
    let center = size / 2;
    // Not 0, which would make the centre tap 0 / 0.
    let sigma2 = (sigma * sigma).max(f32::MIN_POSITIVE);
    let mut sum = 0.0f32;

    for y in 0..size {
        for x in 0..size {
            let dx = (x as isize - center as isize).abs() as f32;
            let dy = (y as isize - center as isize).abs() as f32;
            let v = (-(dx * dx + dy * dy) / (2.0 * sigma2)).exp();
            data.push(v);
            sum += v;
        }
    }

    // Normalise, then force the f32 sum to be exactly 1.
    //
    // Dividing by `sum` alone is not enough: the f32 *taps* are accurate to ~6e-9
    // (measured, summed in f64), but summing 169 of them in f32 accumulates
    // rounding and lands off 1. Measured for a 13-tap sigma-2.0 kernel:
    //
    // f64 sum of the f32 taps : 0.999999994139216142   (5.9e-9 - the taps)
    // f32 sum of the f32 taps : 1.000000357627868650   (3.6e-7 - the summation)
    //
    // The consequence is not academic. A **normalised blur of a constant image must
    // return that constant**, and at sigma 2.0 this returned `127` where OpenCV
    // returns `128` - for **100% of pixels**, because `128 * 0.99999964` truncates to
    // `127`. Any detector thresholding a blurred image sees a uniform brightness
    // shift. Verified against `cv2.filter2D` on a constant 128 image:
    //
    // cv2  reflect101 / replicate : 128   (kernel sums to exactly 1)
    // rust                       : 127   (kernel sums to 0.99999964)
    //
    // Correcting the **last** tap costs one subtraction and lands on the smallest
    // tap in the kernel, so the filter shape is perturbed negligibly: at sigma 2.0
    // / size 13 that is the 4.5e-6 corner, against a peak near 1. Accumulating the
    // normalisation in f64 first is *also* not sufficient - measured, the error is
    // the same 3.6e-7, because it is the summation of the narrowed taps, not the
    // accumulation of the weights, that carries it.
    //
    // After this the sum is exactly 1.0 for every sigma and size measured
    // (0.75/1.5/2.0/3.0 at size 5, and size 13).
    let inv = 1.0f32 / sum;
    for v in &mut data {
        *v *= inv;
    }
    let last = data.len() - 1;
    let head: f32 = data[..last].iter().sum();
    data[last] = 1.0 - head;

    Kernel::new(data, size, size)
}

/// 1-D Gaussian kernel of `size` (odd) taps, normalised to sum to 1.
///
/// A `sigma` that is not positive (zero, negative or NaN) is derived from
/// `size` exactly as `cv::getGaussianKernel(size, sigma)` does: OpenCV's fixed
/// tables for sizes 1, 3, 5, 7 and 9, otherwise
/// `sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8`. This is what
/// `cv2.GaussianBlur(img, (size, size), 0)` blurs with. It used to divide by
/// `sigma² = 0` and return NaN taps.
pub fn gaussian_kernel_1d(sigma: f32, size: usize) -> Vec<f32> {
    assert!(size % 2 == 1, "gaussian kernel size must be odd");
    if !(sigma > 0.0) {
        if let Some(t) = small_gaussian_table(size) {
            return t.to_vec();
        }
        return gaussian_kernel_1d(sigma_from_size(size), size);
    }
    let mut kernel = Vec::with_capacity(size);
    let center = (size / 2) as isize;
    // Not 0, which would make the centre tap 0 / 0.
    let sigma2 = (sigma * sigma).max(f32::MIN_POSITIVE);
    let mut sum = 0.0f32;

    for i in 0..size {
        let x = (i as isize - center) as f32;
        let v = (-(x * x) / (2.0 * sigma2)).exp();
        kernel.push(v);
        sum += v;
    }

    if sum != 0.0 {
        // Same correction as the 2-D case above, and for the same reason: dividing
        // by `sum` leaves the f32 taps summing to 1 +/- a few ulp, which a constant
        // image does not survive after truncation. Measured on a 13-tap sigma-2.0
        // 1-D kernel: `1 - sum = 5.960e-8` after division, `0` after this.
        let inv = 1.0f32 / sum;
        for v in &mut kernel {
            *v *= inv;
        }
        let last = kernel.len() - 1;
        let head: f32 = kernel[..last].iter().sum();
        kernel[last] = 1.0 - head;
    }

    kernel
}

pub fn sobel_kernel() -> (Kernel, Kernel) {
    let gx = Kernel::from_slice(&[-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0], 3, 3);
    let gy = Kernel::from_slice(&[-1.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0], 3, 3);
    (gx, gy)
}

pub fn laplacian_kernel() -> Kernel {
    Kernel::from_slice(&[0.0, 1.0, 0.0, 1.0, -4.0, 1.0, 0.0, 1.0, 0.0], 3, 3)
}

/// 2-D correlation with `kernel` (OpenCV's `filter2D`), padding with
/// OpenCV's default border, [`BorderMode::Reflect101`].
///
/// This used to pad with `Replicate`, so every pixel within the kernel radius
/// of an edge differed from `cv2.filter2D`. Use [`convolve_with_border`] for
/// any other border.
pub fn convolve<P: Pixel<Subpixel = u8>>(image: &Image8<P>, kernel: &Kernel) -> Image8<P> {
    convolve_with_border(image, kernel, BorderMode::Reflect101)
}

pub fn convolve_with_border<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    kernel: &Kernel,
    border: BorderMode,
) -> Image8<P> {
    let runner = cv_runtime::best_runner()
        .map(|(r, _)| r)
        .unwrap_or_else(|_| {
            // Fallback: use CPU registry if available
            cv_runtime::registry()
                .ok()
                .map(|reg| cv_runtime::RuntimeRunner::Sync(reg.default_cpu().id()))
                .unwrap_or_else(|| cv_runtime::RuntimeRunner::Sync(cv_hal::DeviceId(0)))
        });
    convolve_ctx(image, kernel, border, &runner)
}

pub fn convolve_ctx<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    kernel: &Kernel,
    border: BorderMode,
    group: &RuntimeRunner,
) -> Image8<P> {
    let mut output = Image8::new(image.width(), image.height());
    convolve_into_ctx(image, &mut output, kernel, border, group);
    output
}

pub fn convolve_into_ctx<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    output: &mut Image8<P>,
    kernel: &Kernel,
    border: BorderMode,
    group: &RuntimeRunner,
) {
    if let Ok(ComputeDevice::Gpu(gpu)) = group.device()
        && let Ok(result) = convolve_gpu(gpu, image, kernel, border)
    {
        *output = result;
        return;
    }

    convolve_with_border_into_ctx(image, output, kernel, border, group);
}

pub fn convolve_with_border_into<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    output: &mut Image8<P>,
    kernel: &Kernel,
    border: BorderMode,
) {
    let runner = cv_runtime::default_runner().unwrap_or_else(|_| {
        // Fallback: use CPU registry if available
        cv_runtime::registry()
            .ok()
            .map(|reg| cv_runtime::RuntimeRunner::Sync(reg.default_cpu().id()))
            .unwrap_or_else(|| cv_runtime::RuntimeRunner::Sync(cv_hal::DeviceId(0)))
    });
    convolve_into_ctx(image, output, kernel, border, &runner);
}

pub fn gaussian_blur_with_border<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    sigma: f32,
    border: BorderMode,
) -> Image8<P> {
    match cv_runtime::best_runner().map(|(r, _)| r) {
        Ok(runner) => gaussian_blur_ctx(image, sigma, border, &runner),
        Err(_) => {
            // Fallback: compute on CPU
            gaussian_blur_ctx(
                image,
                sigma,
                border,
                &cv_runtime::RuntimeRunner::Sync(cv_hal::DeviceId(0)),
            )
        }
    }
}

pub fn gaussian_blur_ctx<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    sigma: f32,
    border: BorderMode,
    group: &RuntimeRunner,
) -> Image8<P> {
    if !(sigma > 0.0) {
        // See `gaussian_blur`: no kernel size to derive one from.
        return image.clone();
    }
    if let Ok(ComputeDevice::Gpu(gpu)) = group.device()
        && let Ok(result) = gaussian_blur_gpu(gpu, image, sigma, border)
    {
        return result;
    }
    gaussian_blur_with_border_into_ctx(image, sigma, border, group)
}

fn gaussian_blur_gpu<P: Pixel<Subpixel = u8>>(
    gpu: &GpuContext,
    image: &Image8<P>,
    sigma: f32,
    border: BorderMode,
) -> cv_hal::Result<Image8<P>> {
    use cv_core::storage::Storage;

    let size = ((sigma * 6.0).ceil() as usize) | 1;

    let input_gpu = to_planes::<P, f32>(image)?.to_gpu_ctx(gpu)?;

    // Use the HAL's separable gaussian_blur shader for ~3.5x speedup over convolve_2d
    let output_gpu = cv_hal::gpu_kernels::convolve::gaussian_blur_with_border(
        gpu,
        &input_gpu,
        sigma,
        size,
        hal_border(border),
    )?;
    let output_cpu: Tensor<f32, cv_core::CpuStorage<f32>> = output_gpu.to_cpu()?;

    from_planes(
        output_cpu.storage.as_slice().unwrap(),
        image.width(),
        image.height(),
        round_to_u8,
    )
}

pub(crate) fn hal_border(border: BorderMode) -> HalBorderMode<f32> {
    match border {
        BorderMode::Constant(v) => HalBorderMode::Constant(v as f32),
        BorderMode::Replicate => HalBorderMode::Replicate,
        BorderMode::Reflect => HalBorderMode::Reflect,
        BorderMode::Reflect101 => HalBorderMode::Reflect101,
        BorderMode::Wrap => HalBorderMode::Wrap,
    }
}

fn convolve_gpu<P: Pixel<Subpixel = u8>>(
    gpu: &GpuContext,
    image: &Image8<P>,
    kernel: &Kernel,
    border: BorderMode,
) -> cv_hal::Result<Image8<P>> {
    use cv_core::storage::Storage;
    use cv_hal::context::ComputeContext;

    let input_gpu = to_planes::<P, f32>(image)?.to_gpu_ctx(gpu)?;

    let kernel_tensor = cv_core::CpuTensor::from_vec(
        kernel.data.clone(),
        TensorShape::new(1, kernel.height, kernel.width),
    )
    .map_err(|e| cv_hal::Error::RuntimeError(e.to_string()))?;
    let kernel_gpu = kernel_tensor.to_gpu_ctx(gpu)?;

    let output_gpu = gpu.convolve_2d(&input_gpu, &kernel_gpu, hal_border(border))?;
    let output_cpu: Tensor<f32, cv_core::CpuStorage<f32>> = output_gpu.to_cpu()?;

    from_planes(
        output_cpu.storage.as_slice().unwrap(),
        image.width(),
        image.height(),
        round_to_u8,
    )
}

pub fn convolve_with_border_into_ctx<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    output: &mut Image8<P>,
    kernel: &Kernel,
    border: BorderMode,
    group: &RuntimeRunner,
) {
    let (_, ky_center) = kernel.center();
    if output.dimensions() != image.dimensions() {
        *output = Image8::new(image.width(), image.height());
    }
    let width = image.width() as usize;
    let height = image.height() as usize;
    if width == 0 || height == 0 {
        return;
    }
    let channels = usize::from(P::CHANNEL_COUNT);
    let row_len = width * channels;
    let input = image.as_raw();
    let output: &mut [u8] = output;
    let fill = border_value(border);
    let padding = RowPadding::new(
        width,
        channels,
        kernel.width / 2,
        kernel.width.div_ceil(2),
        border,
    );
    let stride = padding.row_len();

    group.run(|| {
        let mut padded = vec![0.0f32; stride * height];
        padded
            .par_chunks_mut(stride)
            .zip(input.par_chunks(row_len))
            .for_each(|(out, row)| padding.pad(row, out, to_f32));
        let outside = vec![f32::from(fill); stride];

        output.par_chunks_mut(row_len).enumerate().for_each_init(
            || vec![0.0f32; row_len],
            |sum, (y, out)| {
                let mut taps = Vec::with_capacity(kernel.data.len());
                for ky in 0..kernel.height {
                    let row = match map_coord((y + ky) as isize - ky_center, height, border) {
                        Some(y) => &padded[y * stride..][..stride],
                        None => &outside,
                    };
                    taps.extend((0..kernel.width).map(|kx| &row[kx * channels..][..row_len]));
                }
                weighted_sum(sum, &taps, &kernel.data);
                round_to_bytes(sum, 1.0, 0.0, out);
            },
        );
    });
}

pub fn separable_convolve<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    kernel_1d: &[f32],
    border: BorderMode,
) -> Image8<P> {
    let mut out = Image8::new(image.width(), image.height());
    separable_convolve_into(image, &mut out, kernel_1d, border);
    out
}

pub fn separable_convolve_into<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    out: &mut Image8<P>,
    kernel_1d: &[f32],
    border: BorderMode,
) {
    match cv_runtime::default_runner() {
        Ok(runner) => {
            separable_convolve_into_ctx(image, out, kernel_1d, kernel_1d, border, &runner)
        }
        Err(_) => {
            // Fallback: compute on CPU
            separable_convolve_into_ctx(
                image,
                out,
                kernel_1d,
                kernel_1d,
                border,
                &cv_runtime::RuntimeRunner::Sync(cv_hal::DeviceId(0)),
            );
        }
    }
}

pub fn separable_convolve_into_ctx<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    out: &mut Image8<P>,
    kx: &[f32],
    ky: &[f32],
    border: BorderMode,
    group: &RuntimeRunner,
) {
    separable_convolve_linear_into_ctx(image, out, kx, ky, 1.0, 0.0, border, group);
}

/// [`separable_convolve_into_ctx`] storing `sum * scale + delta`, applied to
/// the signed filter response before it is rounded and saturated to `u8`
/// (`cv2.sepFilter2D`'s `delta`, and `cv2.Sobel`'s `scale` and `delta`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn separable_convolve_linear_into_ctx<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    out: &mut Image8<P>,
    kx: &[f32],
    ky: &[f32],
    scale: f32,
    delta: f32,
    border: BorderMode,
    group: &RuntimeRunner,
) {
    assert!(kx.len() % 2 == 1, "kx size must be odd");
    assert!(ky.len() % 2 == 1, "ky size must be odd");

    if out.width() != image.width() || out.height() != image.height() {
        *out = Image8::new(image.width(), image.height());
    }

    let width = image.width() as usize;
    let height = image.height() as usize;
    if width == 0 || height == 0 {
        return;
    }
    let channels = usize::from(P::CHANNEL_COUNT);
    let row_len = width * channels;
    let ry = (ky.len() / 2) as isize;
    let src = image.as_raw();

    // Value the *whole* row takes when it lies outside the image under a
    // `Constant` border. The vertical pass convolves rows of the horizontal
    // result, so an out-of-range row must be the horizontal convolution of a
    // row filled with `v`, i.e. `v * Σkx` - not `v`. Substituting the raw
    // constant made the separable path disagree with the 2-D
    // `convolve_with_border` by a factor of `Σkx`: zero for a derivative
    // kernel (`[-1, 0, 1]`), larger for an unnormalised smoothing kernel
    // (`[1, 2, 1]` -> `4v`). It agreed only for kernels that sum to exactly 1.
    let constant_row_value = match border {
        BorderMode::Constant(v) => v as f32 * kx.iter().sum::<f32>(),
        _ => 0.0,
    };

    let mut tmp: Vec<f32> = vec![0.0f32; row_len * height];

    // Horizontal Pass (using kx)
    let padding = RowPadding::new(width, channels, kx.len() / 2, kx.len() / 2, border);
    group.run(|| {
        tmp.par_chunks_mut(row_len)
            .zip(src.par_chunks(row_len))
            .for_each_init(
                || vec![0.0f32; padding.row_len()],
                |padded, (out, row)| {
                    padding.pad(row, padded, to_f32);
                    let taps: Vec<&[f32]> = (0..kx.len())
                        .map(|k| &padded[k * channels..][..row_len])
                        .collect();
                    weighted_sum(out, &taps, kx);
                },
            );
    });

    // Vertical Pass (using ky)
    let outside = vec![constant_row_value; row_len];
    let out: &mut [u8] = out;
    group.run(|| {
        out.par_chunks_mut(row_len).enumerate().for_each_init(
            || vec![0.0f32; row_len],
            |sum, (y, out)| {
                let taps: Vec<&[f32]> = (y as isize - ry..=y as isize + ry)
                    .map(|y| match map_coord(y, height, border) {
                        Some(y) => &tmp[y * row_len..][..row_len],
                        None => &outside[..],
                    })
                    .collect();
                weighted_sum(sum, &taps, ky);
                round_to_bytes(sum, scale, delta, out);
            },
        );
    });
}

pub fn gaussian_blur_with_border_into_ctx<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    sigma: f32,
    border: BorderMode,
    group: &RuntimeRunner,
) -> Image8<P> {
    let mut out = Image8::new(image.width(), image.height());
    gaussian_blur_with_border_into_ctx_into(image, &mut out, sigma, border, group);
    out
}

pub fn gaussian_blur_with_border_into<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    out: &mut Image8<P>,
    sigma: f32,
    border: BorderMode,
) {
    if let Ok(s) = scheduler()
        && let Ok(group) = s.get_default_group()
    {
        let runner = RuntimeRunner::Group(group);
        gaussian_blur_ctx_into(image, out, sigma, border, &runner);
    }
}

pub fn gaussian_blur_ctx_into<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    out: &mut Image8<P>,
    sigma: f32,
    border: BorderMode,
    group: &RuntimeRunner,
) {
    gaussian_blur_with_border_into_ctx_into(image, out, sigma, border, group);
}

fn gaussian_blur_with_border_into_ctx_into<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    out: &mut Image8<P>,
    sigma: f32,
    border: BorderMode,
    group: &RuntimeRunner,
) {
    if !(sigma > 0.0) {
        // See `gaussian_blur`: no kernel size to derive one from.
        if out.dimensions() != image.dimensions() {
            *out = image.clone();
        } else {
            out.copy_from_slice(image.as_raw());
        }
        return;
    }
    let size = ((sigma * 6.0).ceil() as usize) | 1;
    let kernel_1d = gaussian_kernel_1d(sigma, size);
    separable_convolve_into_ctx(image, out, &kernel_1d, &kernel_1d, border, group);
}

/// Gaussian blur with OpenCV's default border, [`BorderMode::Reflect101`]
/// (it used to be `Replicate`). Use [`gaussian_blur_with_border`] for any
/// other border.
///
/// The kernel has `ceil(6 sigma) | 1` taps. A `sigma` that is not positive
/// (zero, negative or NaN) returns the image unchanged: with no kernel size
/// to derive a sigma from, `cv2.GaussianBlur(img, (0, 0), 0)` raises, and the
/// unchanged image is what OpenCV returns for the 1x1 kernel. For OpenCV's
/// sigma-from-size rule, build the kernel with
/// `gaussian_kernel_1d(0.0, size)`.
///
/// Any `u8` pixel type works; each channel is blurred on its own.
///
/// ```
/// use cv_imgproc::gaussian_blur;
/// use image::{Rgb, RgbImage};
///
/// let mut img = RgbImage::new(9, 9);
/// img.put_pixel(4, 4, Rgb([255, 0, 100]));
/// let blurred = gaussian_blur(&img, 1.0);
/// let [r, g, b] = blurred.get_pixel(4, 4).0;
/// assert!(r > b && b > 0 && g == 0);
/// ```
pub fn gaussian_blur<P: Pixel<Subpixel = u8>>(image: &Image8<P>, sigma: f32) -> Image8<P> {
    gaussian_blur_with_border(image, sigma, BorderMode::Reflect101)
}

/// Normalised `size x size` box filter (`cv2.blur`) with OpenCV's default
/// border, [`BorderMode::Reflect101`] (it used to be `Replicate`). Use
/// [`box_blur_with_border`] for any other border.
pub fn box_blur<P: Pixel<Subpixel = u8>>(image: &Image8<P>, size: usize) -> Image8<P> {
    box_blur_with_border(image, size, BorderMode::Reflect101)
}

/// [`box_blur`] with an explicit border.
pub fn box_blur_with_border<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    size: usize,
    border: BorderMode,
) -> Image8<P> {
    let runner = cv_runtime::best_runner()
        .map(|(r, _)| r)
        .unwrap_or_else(|_| {
            cv_runtime::registry()
                .ok()
                .map(|reg| cv_runtime::RuntimeRunner::Sync(reg.default_cpu().id()))
                .unwrap_or_else(|| cv_runtime::RuntimeRunner::Sync(cv_hal::DeviceId(0)))
        });
    box_blur_with_border_ctx(image, size, border, &runner)
}

/// `box_blur` on an explicit runner, with OpenCV's default border
/// ([`BorderMode::Reflect101`]).
pub fn box_blur_ctx<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    size: usize,
    group: &RuntimeRunner,
) -> Image8<P> {
    box_blur_with_border_ctx(image, size, BorderMode::Reflect101, group)
}

/// `box_blur_with_border` on an explicit runner.
///
/// GPU runners take the generic `convolve_2d` shader, which sums `f32`
/// products of [`box_kernel`]; the CPU path is exact and takes the same time
/// for every size: see [`box_blur_cpu_with_border_into`].
pub fn box_blur_with_border_ctx<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    size: usize,
    border: BorderMode,
    group: &RuntimeRunner,
) -> Image8<P> {
    if let Ok(ComputeDevice::Gpu(_)) = group.device() {
        return convolve_ctx(image, &box_kernel(size), border, group);
    }
    let mut out = Image8::new(image.width(), image.height());
    box_blur_cpu_on(image, &mut out, size, border, group);
    out
}

/// Replicate-border box filter. Kept with its original border; see
/// [`box_blur_cpu_with_border_into`] for the general form.
pub fn box_blur_cpu_into<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    out: &mut Image8<P>,
    size: usize,
) {
    box_blur_cpu_with_border_into(image, out, size, BorderMode::Replicate);
}

/// Box filter with any [`BorderMode`] in O(1) per pixel: each output is the
/// exact mean of the `size * size` pixels under the box, from running integer
/// sums, rounded to the nearest.
///
/// Only even sizes have ties. As in `cv2.blur`, they go up for sizes up to 16
/// and to even for larger ones. (For sizes 2, 4, 8 and 16 OpenCV also rounds
/// up some means below the tie, such as 0.25 for size 2; this does not.)
///
/// The time does not depend on `size`, but the memory of a padded row does.
/// `size` 0 gives a black image.
pub fn box_blur_cpu_with_border_into<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    out: &mut Image8<P>,
    size: usize,
    border: BorderMode,
) {
    let runner = RuntimeRunner::Sync(cv_hal::DeviceId(0));
    box_blur_cpu_on(image, out, size, border, &runner);
}

fn box_blur_cpu_on<P: Pixel<Subpixel = u8>>(
    image: &Image8<P>,
    out: &mut Image8<P>,
    size: usize,
    border: BorderMode,
    group: &RuntimeRunner,
) {
    if out.dimensions() != image.dimensions() {
        *out = Image8::new(image.width(), image.height());
    }
    let width = image.width() as usize;
    let height = image.height() as usize;
    if width == 0 || height == 0 {
        return;
    }
    let channels = usize::from(P::CHANNEL_COUNT);
    // The buffer of an image may be longer than its pixels.
    let len = width * height * channels;
    let (src, out): (&[u8], &mut [u8]) = (image, out);
    let (src, out) = (&src[..len], &mut out[..len]);
    match size {
        0 => out.fill(0),
        1 => out.copy_from_slice(src),
        2..=BOX_BLUR_MAX_SMALL_SIZE => {
            group.run(|| box_blur_small(src, out, width, height, channels, size, border));
        }
        _ if (size as u64).saturating_pow(2) <= MAX_U32_WEIGHT => {
            group.run(|| box_blur_rows::<u32>(src, out, width, height, channels, size, border));
        }
        _ => {
            group.run(|| box_blur_rows::<u64>(src, out, width, height, channels, size, border));
        }
    }
}

/// Largest box whose window sums, of `u16`, [`Divisor`] divides exactly.
const BOX_BLUR_MAX_SMALL_SIZE: usize = 11;

/// Largest box whose ties go up, as OpenCV's do.
const BOX_BLUR_MAX_HALF_UP_SIZE: usize = 16;

/// [`box_blur_rows`] for `size` from 2 to [`BOX_BLUR_MAX_SMALL_SIZE`].
fn box_blur_small(
    src: &[u8],
    out: &mut [u8],
    width: usize,
    height: usize,
    channels: usize,
    size: usize,
    border: BorderMode,
) {
    let row_len = width * channels;
    let lo = -((size / 2) as isize);
    let hi = lo + size as isize - 1;
    let fill = border_value(border);
    let padding = RowPadding::new(width, channels, size / 2, (size - 1) / 2, border);
    let n = size * size;
    let divisor = Divisor::new(n as u32);
    let sums_len = row_len.next_multiple_of(BOX_LANES);

    // Each band starts with the sums of `size - 1` rows, then slides down.
    const BAND: usize = 64;
    out.par_chunks_mut(row_len * BAND)
        .enumerate()
        .for_each(|(band, out_band)| {
            let y0 = band * BAND;
            // Samples behind the padded row only reach lanes that are cut off.
            let mut padded = vec![0u8; padding.row_len() + BOX_LANES];
            let mut last = vec![0u16; sums_len * size];
            let mut sums = vec![0u16; sums_len];
            let mut mean = vec![0u8; sums_len];
            let mut slots = (0..size).cycle();
            let mut slide_to = |row: isize, sums: &mut [u16]| {
                match map_coord(row, height, border) {
                    Some(y) => padding.pad(
                        &src[y * row_len..][..row_len],
                        &mut padded[..padding.row_len()],
                        |row, out| out.copy_from_slice(row),
                    ),
                    None => padded.fill(fill),
                }
                let slot = slots.next().unwrap_or_default();
                let last = &mut last[slot * sums_len..][..sums_len];
                slide_box(&padded, size, channels, last, sums);
            };
            for k in lo..hi {
                slide_to(y0 as isize + k, &mut sums);
            }
            for (y, out) in (y0..).zip(out_band.chunks_mut(row_len)) {
                slide_to(y as isize + hi, &mut sums);
                divisor.divide(&sums, &mut mean);
                out.copy_from_slice(&mean[..row_len]);
            }
        });
}

/// The running sums of [`box_blur_cpu_with_border_into`] for an image that is
/// not empty. `T` holds `255 * size^2` and half of `size^2` more.
fn box_blur_rows<T: WindowSum>(
    src: &[u8],
    out: &mut [u8],
    width: usize,
    height: usize,
    channels: usize,
    size: usize,
    border: BorderMode,
) {
    let row_len = width * channels;
    let lo = -((size / 2) as isize);
    let hi = lo + size as isize - 1;
    let padding = RowPadding::new(width, channels, size / 2, (size - 1) / 2, border);

    // Horizontal window sums.
    let mut hsum = vec![T::default(); row_len * height];
    hsum.par_chunks_mut(row_len)
        .zip(src.par_chunks(row_len))
        .for_each_init(
            || vec![0u8; padding.row_len()],
            |padded, (sums, row)| {
                padding.pad(row, padded, |row, out| out.copy_from_slice(row));
                for c in 0..channels {
                    let samples = padded.iter().skip(c).step_by(channels);
                    let samples = samples.map(|&v| T::from(u32::from(v)));
                    let leaving = samples.clone();
                    let mut entering = samples;
                    let mut sum = T::default();
                    for v in entering.by_ref().take(size - 1) {
                        sum += v;
                    }
                    let sums = sums.iter_mut().skip(c).step_by(channels);
                    for ((out, new), old) in sums.zip(entering).zip(leaving) {
                        sum += new;
                        *out = sum;
                        sum -= old;
                    }
                }
            },
        );
    // Window sum of an out-of-image row under a `Constant` border.
    let outside = T::from(u32::from(border_value(border))) * T::from(size as u32);
    let outside = vec![outside; row_len];
    let hrow_at = |y: isize| match map_coord(y, height, border) {
        Some(y) => &hsum[y * row_len..][..row_len],
        None => &outside,
    };

    // Vertical running sums over bands of rows. A band starts with the sum of
    // up to `min(size, height)` different rows, so large boxes get few bands.
    let band_rows = size.clamp(32, height.div_ceil(8).max(32));
    let weight = (size * size) as u64;
    let ties_even = size > BOX_BLUR_MAX_HALF_UP_SIZE;
    out.par_chunks_mut(row_len * band_rows)
        .enumerate()
        .for_each(|(band, out_band)| {
            let y0 = (band * band_rows) as isize;
            let mut sums = vec![T::default(); row_len];
            for (row, times) in repeated_rows(y0 + lo..=y0 + hi, height, border) {
                let row = row.map_or(&outside[..], |y| &hsum[y * row_len..][..row_len]);
                let times = T::from(times);
                for (sum, &v) in sums.iter_mut().zip(row) {
                    *sum += v * times;
                }
            }
            for (y, out) in (y0..).zip(out_band.chunks_mut(row_len)) {
                if y > y0 {
                    let (entering, leaving) = (hrow_at(y + hi), hrow_at(y - 1 + lo));
                    for ((sum, &new), &old) in sums.iter_mut().zip(entering).zip(leaving) {
                        *sum += new;
                        *sum -= old;
                    }
                }
                T::divide(&sums, weight, ties_even, out);
            }
        });
}

/// The different rows of the image that `rows` read, `None` for the border's
/// constant, and how often.
fn repeated_rows(
    rows: std::ops::RangeInclusive<isize>,
    height: usize,
    border: BorderMode,
) -> impl Iterator<Item = (Option<usize>, u32)> {
    let mut times = vec![0; height];
    let mut outside = 0;
    for y in rows {
        *map_coord(y, height, border).map_or(&mut outside, |y| &mut times[y]) += 1;
    }
    let inside = times.into_iter().enumerate().map(|(y, n)| (Some(y), n));
    inside.chain([(None, outside)]).filter(|&(_, n)| n > 0)
}

pub fn sharpen<P: Pixel<Subpixel = u8>>(image: &Image8<P>, amount: f32) -> Image8<P> {
    let mut kernel = laplacian_kernel();
    for v in &mut kernel.data {
        *v *= -amount;
    }
    let center = kernel.width / 2;
    // The scaled Laplacian already contributes `4 * amount` at the centre, so
    // adding 1.0 yields the standard unsharp kernel (centre `1 + 4 * amount`,
    // neighbours `-amount`) with unit DC gain. Adding `1.0 + amount` instead
    // made the DC gain `1 + amount`, brightening the whole image.
    kernel.data[center * kernel.width + center] += 1.0;
    convolve(image, &kernel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};

    #[test]
    fn gaussian_kernel_1d_is_normalized() {
        let k = gaussian_kernel_1d(1.2, 7);
        let sum: f32 = k.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);
    }

    #[test]
    fn gaussian_blur_preserves_size() {
        let mut img = GrayImage::new(32, 24);
        img.put_pixel(10, 10, Luma([255]));

        let out = gaussian_blur_with_border(&img, 1.0, BorderMode::Reflect101);
        assert_eq!(out.width(), img.width());
        assert_eq!(out.height(), img.height());
    }

    #[test]
    fn sharpen_has_unit_dc_gain() {
        // Regression: the kernel centre carried an extra `amount`, giving DC
        // gain `1 + amount` and brightening flat regions.
        let img = GrayImage::from_pixel(6, 6, Luma([100]));
        for amount in [0.0f32, 0.5, 1.0, 2.0] {
            let out = sharpen(&img, amount);
            assert!(
                out.as_raw().iter().all(|&p| p == 100),
                "sharpen(amount = {amount}) brightened a flat image"
            );
        }

        // Sharpening an edge must still amplify the local contrast.
        let mut edge = GrayImage::new(6, 6);
        for y in 0..6 {
            for x in 0..6 {
                edge.put_pixel(x, y, Luma([if x < 3 { 100 } else { 120 }]));
            }
        }
        let sharpened = sharpen(&edge, 1.0);
        let dark_side = sharpened.get_pixel(2, 3)[0];
        let bright_side = sharpened.get_pixel(3, 3)[0];
        assert!(dark_side < 100, "expected undershoot beside the edge");
        assert!(bright_side > 120, "expected overshoot beside the edge");
    }
}
