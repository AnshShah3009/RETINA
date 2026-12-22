use crate::channels::{Image8, border_value, from_planes, map_coord, round_to_u8, to_planes};
use crate::convolve::hal_border;
use crate::{BorderMode, Interpolation};
use cv_core::{CpuTensor, Tensor, TensorShape, storage::Storage};
use cv_hal::compute::ComputeDevice;
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};
use cv_runtime::orchestrator::RuntimeRunner;
use image::{GrayImage, Pixel};
use nalgebra::{Matrix3, Point2};
use rayon::prelude::*;

use crate::kernels::{cubic_kernel, lanczos_kernel};

pub fn get_pixel_bilinear(img: &GrayImage, x: f32, y: f32) -> f32 {
    let [v] = Source::new(img, BorderMode::Constant(0)).bilinear(far(x), far(y));
    v
}

/// How `INTER_NEAREST` turns a source coordinate into a pixel index. OpenCV
/// is not consistent between its own warps, so each entry point names its
/// rule:
///
/// * `warpAffine` computes `(X0 + adelta) >> AB_BITS` with a `+0.5` round
///   delta, i.e. `floor(x + 0.5)`: halves round up, `-0.5` goes to 0;
/// * `warpPerspective` and `remap` use `saturate_cast<int>` / `cvRound`, which
///   rounds halves to even: `0.5 -> 0`, `1.5 -> 2`, `2.5 -> 2`.
///
/// `f32::round` (halves away from zero) matched neither: `2.5 -> 3` against
/// cv2's 2 in `remap`/`warpPerspective`, and `-0.5 -> -1` (a border pixel)
/// against cv2's 0 in `warpAffine`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NearestRule {
    HalfUp,
    HalfEven,
}

impl NearestRule {
    #[inline(always)]
    fn index(self, v: f32) -> isize {
        match self {
            NearestRule::HalfUp => floor(v + 0.5).0,
            NearestRule::HalfEven => {
                // `v.round_ties_even()`, a library call on SSE2.
                let (below, floor) = floor(v);
                let rest = v - floor;
                below + isize::from((rest > 0.5) | ((rest == 0.5) & (below & 1 == 1)))
            }
        }
    }
}

/// Coordinates beyond this are as far outside any image as this one.
const FAR: f32 = 1e9;

/// Limit a coordinate to [`FAR`]. NaN is outside the image too.
#[inline(always)]
fn far(v: f32) -> f32 {
    let v = if v > -FAR { v } else { -FAR };
    if v < FAR { v } else { FAR }
}

/// `v.floor()`, as an index too. `|v|` is at most about [`FAR`], so `i32`
/// holds it; `f32::floor` is a library call on targets such as SSE2.
#[inline(always)]
fn floor(v: f32) -> (isize, f32) {
    let truncated = v as i32;
    let floor = truncated - i32::from(truncated as f32 > v);
    (floor as isize, floor as f32)
}

/// An image of `C` channels to sample between its pixels.
struct Source<'a, const C: usize> {
    pixels: &'a [[u8; C]],
    width: usize,
    height: usize,
    border: BorderMode,
}

impl<'a, const C: usize> Source<'a, C> {
    /// The image has `C` channels.
    fn new<P: Pixel<Subpixel = u8>>(image: &'a Image8<P>, border: BorderMode) -> Self {
        Source {
            pixels: image.as_raw().as_chunks().0,
            width: image.width() as usize,
            height: image.height() as usize,
            border,
        }
    }

    /// The `N x N` pixels from column `x`, row `y`, as `[row][column]`.
    #[inline(always)]
    fn window<const N: usize>(&self, x: isize, y: isize) -> [[[u8; C]; N]; N] {
        // A negative index is a huge `usize`.
        let (left, top) = (x as usize, y as usize);
        let inside = |at: usize, len: usize| at < (len + 1).saturating_sub(N);
        if !(inside(left, self.width) & inside(top, self.height)) {
            return self.border_window(x, y);
        }
        let mut window = [[[0; C]; N]; N];
        for (j, out) in window.iter_mut().enumerate() {
            let first = (top + j) * self.width + left;
            *out = *self.pixels[first..].first_chunk().unwrap();
        }
        window
    }

    #[inline(never)]
    fn border_window<const N: usize>(&self, x: isize, y: isize) -> [[[u8; C]; N]; N] {
        let columns: [_; N] =
            std::array::from_fn(|i| map_coord(x + i as isize, self.width, self.border));
        std::array::from_fn(|j| {
            let row = map_coord(y + j as isize, self.height, self.border);
            columns.map(|column| match (column, row) {
                (Some(x), Some(y)) => self.pixels[y * self.width + x],
                _ => [border_value(self.border); C],
            })
        })
    }

    #[inline(always)]
    fn nearest(&self, x: f32, y: f32, rule: NearestRule) -> [u8; C] {
        let [[pixel]] = self.window(rule.index(x), rule.index(y));
        pixel
    }

    #[inline(always)]
    fn bilinear(&self, x: f32, y: f32) -> [f32; C] {
        let ((x0, xf), (y0, yf)) = (floor(x), floor(y));
        let (fx, fy) = (x - xf, y - yf);
        let [[v00, v10], [v01, v11]] = self.window(x0, y0);
        std::array::from_fn(|c| {
            let v0 = f32::from(v00[c]) * (1.0 - fx) + f32::from(v10[c]) * fx;
            let v1 = f32::from(v01[c]) * (1.0 - fx) + f32::from(v11[c]) * fx;
            v0 * (1.0 - fy) + v1 * fy
        })
    }

    /// Weighted sum of the `N x N` pixels from column `x`, row `y`.
    #[inline(always)]
    fn weighted<const N: usize>(&self, x: isize, y: isize, wx: [f32; N], wy: [f32; N]) -> [f32; C] {
        let mut sum = [0.0; C];
        for (row, wy) in self.window::<N>(x, y).iter().zip(wy) {
            for (pixel, wx) in row.iter().zip(wx) {
                let w = wx * wy;
                for (sum, &v) in sum.iter_mut().zip(pixel) {
                    *sum += w * f32::from(v);
                }
            }
        }
        sum
    }

    fn cubic(&self, x: f32, y: f32) -> [f32; C] {
        let ((x0, xf), (y0, yf)) = (floor(x), floor(y));
        let weights = |t: f32| {
            [
                cubic_kernel(t + 1.0),
                cubic_kernel(t),
                cubic_kernel(1.0 - t),
                cubic_kernel(2.0 - t),
            ]
        };
        self.weighted(x0 - 1, y0 - 1, weights(x - xf), weights(y - yf))
    }

    fn lanczos(&self, x: f32, y: f32) -> [f32; C] {
        let ((x0, xf), (y0, yf)) = (floor(x), floor(y));
        // 8 taps per axis: floor(c) - 3 ..= floor(c) + 4 (the `INTER_LANCZOS4`
        // window), normalized to unit sum.
        let weights = |t: f32| {
            let mut w: [f32; 8] = std::array::from_fn(|k| lanczos_kernel(k as f32 - 3.0 - t));
            let sum = w.iter().sum::<f32>();
            if sum != 0.0 {
                for w in &mut w {
                    *w /= sum;
                }
            }
            w
        };
        self.weighted(x0 - 3, y0 - 3, weights(x - xf), weights(y - yf))
    }
}

/// How [`sample_image`] reads its source.
#[derive(Clone, Copy)]
struct Sampling {
    interpolation: Interpolation,
    nearest: NearestRule,
    border: BorderMode,
}

/// The `width x height` image whose pixel `(x, y)` is `src` at
/// `source_of(x, y)`. No size is zero.
fn sample_image<P: Pixel<Subpixel = u8>>(
    src: &Image8<P>,
    width: u32,
    height: u32,
    sampling: Sampling,
    source_of: impl Fn(u32, u32) -> (f32, f32) + Sync,
) -> Image8<P> {
    fn fill<const C: usize, P: Pixel<Subpixel = u8>>(
        src: &Image8<P>,
        dst: &mut Image8<P>,
        sampling: Sampling,
        source_of: impl Fn(u32, u32) -> (f32, f32) + Sync,
    ) {
        let source = &Source::<C>::new(src, sampling.border);
        let rounded = |v: [f32; C]| v.map(round_to_u8);
        // One loop per kind of sample, not a choice per pixel.
        match (sampling.interpolation, sampling.nearest) {
            (Interpolation::Nearest, NearestRule::HalfUp) => {
                fill_with(dst, source_of, |x, y| {
                    source.nearest(x, y, NearestRule::HalfUp)
                });
            }
            (Interpolation::Nearest, NearestRule::HalfEven) => {
                fill_with(dst, source_of, |x, y| {
                    source.nearest(x, y, NearestRule::HalfEven)
                });
            }
            // Area averaging is a resize of a rectangle, not a sample at one
            // coordinate. A warp asks for a point, so this is bilinear.
            (Interpolation::Linear | Interpolation::Area, _) => {
                fill_with(dst, source_of, |x, y| rounded(source.bilinear(x, y)));
            }
            (Interpolation::Cubic, _) => {
                fill_with(dst, source_of, |x, y| rounded(source.cubic(x, y)));
            }
            (Interpolation::Lanczos, _) => {
                fill_with(dst, source_of, |x, y| rounded(source.lanczos(x, y)));
            }
        }
    }

    fn fill_with<const C: usize, P: Pixel<Subpixel = u8>>(
        dst: &mut Image8<P>,
        source_of: impl Fn(u32, u32) -> (f32, f32) + Sync,
        sample: impl Fn(f32, f32) -> [u8; C] + Sync,
    ) {
        let row_len = dst.width() as usize * C;
        dst.as_mut()
            .par_chunks_mut(row_len)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, out) in row.as_chunks_mut().0.iter_mut().enumerate() {
                    let (sx, sy) = source_of(x as u32, y as u32);
                    *out = sample(far(sx), far(sy));
                }
            });
    }

    let mut dst = Image8::new(width, height);
    match P::CHANNEL_COUNT {
        1 => fill::<1, P>(src, &mut dst, sampling, source_of),
        2 => fill::<2, P>(src, &mut dst, sampling, source_of),
        3 => fill::<3, P>(src, &mut dst, sampling, source_of),
        4 => fill::<4, P>(src, &mut dst, sampling, source_of),
        n => unimplemented!("warping images of {n} channels"),
    }
    dst
}

pub fn warp_perspective_ex<P: Pixel<Subpixel = u8>>(
    src: &Image8<P>,
    matrix: &Matrix3<f32>,
    width: u32,
    height: u32,
    interpolation: Interpolation,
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
    warp_perspective_ex_ctx(src, matrix, width, height, interpolation, border, &runner)
}

/// Output for a warp/remap whose source or destination is empty: an empty
/// image for an empty destination, otherwise the destination filled with the
/// border constant (every sample falls outside an empty source).
fn degenerate_warp_output<P: Pixel<Subpixel = u8>>(
    src: &Image8<P>,
    width: u32,
    height: u32,
    border: BorderMode,
) -> Option<Image8<P>> {
    if width == 0 || height == 0 {
        return Some(Image8::new(width, height));
    }
    if src.width() == 0 || src.height() == 0 {
        let fill = border_value(border);
        let area = width as usize * height as usize * usize::from(P::CHANNEL_COUNT);
        return Image8::from_raw(width, height, vec![fill; area]);
    }
    None
}

pub fn warp_perspective_ex_ctx<P: Pixel<Subpixel = u8>>(
    src: &Image8<P>,
    matrix: &Matrix3<f32>,
    width: u32,
    height: u32,
    interpolation: Interpolation,
    border: BorderMode,
    group: &RuntimeRunner,
) -> Image8<P> {
    warp_forward_matrix(
        src,
        matrix,
        width,
        height,
        interpolation,
        border,
        group,
        NearestRule::HalfEven,
    )
}

#[allow(clippy::too_many_arguments)]
fn warp_forward_matrix<P: Pixel<Subpixel = u8>>(
    src: &Image8<P>,
    matrix: &Matrix3<f32>,
    width: u32,
    height: u32,
    interpolation: Interpolation,
    border: BorderMode,
    group: &RuntimeRunner,
    nearest: NearestRule,
) -> Image8<P> {
    // Both public warp entry points take an OpenCV-style forward (src -> dst)
    // transform. The sampling below is an inverse map (dst -> src), so invert
    // the caller's matrix once here. `warp_affine_ex_ctx` delegates to this
    // function and therefore passes its forward matrix uninverted.
    let inv = matrix.try_inverse().unwrap_or(*matrix);
    if let Some(out) = degenerate_warp_output(src, width, height, border) {
        return out;
    }

    // Check for GPU acceleration
    if let Ok(ComputeDevice::Gpu(gpu)) = group.device()
        && interpolation == Interpolation::Linear
        && border == BorderMode::Constant(0)
        && let Ok(result) = warp_gpu(
            gpu,
            src,
            &inv,
            width,
            height,
            cv_hal::context::WarpType::Perspective,
        )
    {
        return result;
    }

    let sampling = Sampling {
        interpolation,
        nearest,
        border,
    };
    sample_image(src, width, height, sampling, |x, y| {
        let p = transform_point(&inv, &Point2::new(x as f32, y as f32));
        (p.x, p.y)
    })
}

fn warp_gpu<P: Pixel<Subpixel = u8>>(
    gpu: &cv_hal::gpu::GpuContext,
    src: &Image8<P>,
    matrix: &Matrix3<f32>,
    width: u32,
    height: u32,
    typ: cv_hal::context::WarpType,
) -> cv_hal::Result<Image8<P>> {
    use cv_hal::context::ComputeContext;

    let input_gpu = to_planes::<P, f32>(src)?.to_gpu_ctx(gpu)?;

    // Matrix to 3x3 array
    let mut mat_data = [[0.0f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            mat_data[r][c] = matrix[(r, c)];
        }
    }

    let res_gpu = gpu.warp(
        &input_gpu,
        &mat_data,
        (width as usize, height as usize),
        typ,
    )?;

    let res_cpu: Tensor<f32, cv_core::CpuStorage<f32>> = res_gpu.to_cpu()?;
    from_planes(
        res_cpu.storage.as_slice().unwrap(),
        width,
        height,
        round_to_u8,
    )
}

pub fn warp_perspective<P: Pixel<Subpixel = u8>>(
    src: &Image8<P>,
    matrix: &Matrix3<f32>,
    width: u32,
    height: u32,
) -> Image8<P> {
    warp_perspective_ex(
        src,
        matrix,
        width,
        height,
        Interpolation::Linear,
        BorderMode::Constant(0),
    )
}

/// `cv2.warpAffine` with its defaults: `matrix_2x3` maps source to destination
/// pixels, bilinear sampling, black outside the source. Any `u8` pixel type of
/// 1 to 4 channels works. [`warp_affine_ex`] takes the interpolation and the
/// border.
///
/// ```
/// use cv_imgproc::warp_affine;
/// use image::{Rgb, RgbImage};
///
/// let mut img = RgbImage::new(8, 8);
/// img.put_pixel(2, 3, Rgb([10, 20, 30]));
/// let moved = warp_affine(&img, [[1.0, 0.0, 4.0], [0.0, 1.0, 1.0]], 8, 8);
/// assert_eq!(moved.get_pixel(6, 4), &Rgb([10, 20, 30]));
/// ```
pub fn warp_affine<P: Pixel<Subpixel = u8>>(
    src: &Image8<P>,
    matrix_2x3: [[f32; 3]; 2],
    width: u32,
    height: u32,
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
    warp_affine_ctx(src, matrix_2x3, width, height, &runner)
}

pub fn warp_affine_ctx<P: Pixel<Subpixel = u8>>(
    src: &Image8<P>,
    matrix_2x3: [[f32; 3]; 2],
    width: u32,
    height: u32,
    group: &RuntimeRunner,
) -> Image8<P> {
    warp_affine_ex_ctx(
        src,
        matrix_2x3,
        width,
        height,
        Interpolation::Linear,
        BorderMode::Constant(0),
        group,
    )
}

pub fn warp_affine_ex<P: Pixel<Subpixel = u8>>(
    src: &Image8<P>,
    matrix_2x3: [[f32; 3]; 2],
    width: u32,
    height: u32,
    interpolation: Interpolation,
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
    warp_affine_ex_ctx(
        src,
        matrix_2x3,
        width,
        height,
        interpolation,
        border,
        &runner,
    )
}

pub fn warp_affine_ex_ctx<P: Pixel<Subpixel = u8>>(
    src: &Image8<P>,
    matrix_2x3: [[f32; 3]; 2],
    width: u32,
    height: u32,
    interpolation: Interpolation,
    border: BorderMode,
    group: &RuntimeRunner,
) -> Image8<P> {
    let matrix = Matrix3::new(
        matrix_2x3[0][0],
        matrix_2x3[0][1],
        matrix_2x3[0][2],
        matrix_2x3[1][0],
        matrix_2x3[1][1],
        matrix_2x3[1][2],
        0.0,
        0.0,
        1.0,
    );

    // Same convention as warp_perspective_ex_ctx: the caller's matrix is a
    // forward (src -> dst) transform and the samplers need dst -> src.
    let inv = matrix.try_inverse().unwrap_or(matrix);

    // Check for GPU acceleration
    if let Ok(ComputeDevice::Gpu(gpu)) = group.device()
        && interpolation == Interpolation::Linear
        && border == BorderMode::Constant(0)
        && let Ok(result) = warp_gpu(
            gpu,
            src,
            &inv,
            width,
            height,
            cv_hal::context::WarpType::Affine,
        )
    {
        return result;
    }

    // `warp_forward_matrix` inverts the forward matrix itself.
    warp_forward_matrix(
        src,
        &matrix,
        width,
        height,
        interpolation,
        border,
        group,
        NearestRule::HalfUp,
    )
}

pub fn remap_ex<P: Pixel<Subpixel = u8>>(
    src: &Image8<P>,
    map_x: &[f32],
    map_y: &[f32],
    width: u32,
    height: u32,
    interpolation: Interpolation,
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
    remap_ex_ctx(
        src,
        map_x,
        map_y,
        width,
        height,
        interpolation,
        border,
        &runner,
    )
}

pub fn remap_ex_ctx<P: Pixel<Subpixel = u8>>(
    src: &Image8<P>,
    map_x: &[f32],
    map_y: &[f32],
    width: u32,
    height: u32,
    interpolation: Interpolation,
    border: BorderMode,
    group: &cv_runtime::orchestrator::RuntimeRunner,
) -> Image8<P> {
    // The loops below index `map_x[..width*height]`; validate up front exactly
    // like `remap` does instead of panicking on a short map mid-iteration.
    assert_eq!(
        map_x.len(),
        (width * height) as usize,
        "map_x size must equal width*height"
    );
    assert_eq!(
        map_y.len(),
        (width * height) as usize,
        "map_y size must equal width*height"
    );
    if let Some(out) = degenerate_warp_output(src, width, height, border) {
        return out;
    }

    // Check for GPU acceleration
    if let Ok(ComputeDevice::Gpu(gpu)) = group.device()
        && let Ok(result) = remap_gpu(gpu, src, map_x, map_y, width, height, interpolation, border)
    {
        return result;
    }

    remap_cpu(src, map_x, map_y, width, height, interpolation, border)
}

/// The maps hold `width * height` coordinates and no size is zero.
fn remap_cpu<P: Pixel<Subpixel = u8>>(
    src: &Image8<P>,
    map_x: &[f32],
    map_y: &[f32],
    width: u32,
    height: u32,
    interpolation: Interpolation,
    border: BorderMode,
) -> Image8<P> {
    let sampling = Sampling {
        interpolation,
        nearest: NearestRule::HalfEven,
        border,
    };
    sample_image(src, width, height, sampling, |x, y| {
        let i = (y * width + x) as usize;
        (map_x[i], map_y[i])
    })
}

fn remap_gpu<P: Pixel<Subpixel = u8>>(
    gpu: &cv_hal::gpu::GpuContext,
    src: &Image8<P>,
    map_x: &[f32],
    map_y: &[f32],
    width: u32,
    height: u32,
    interpolation: Interpolation,
    border: BorderMode,
) -> cv_hal::Result<Image8<P>> {
    use cv_hal::context::ComputeContext;
    use cv_hal::storage::GpuStorage;
    use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};

    let map_x_tensor = cv_core::CpuTensor::from_vec(
        map_x.to_vec(),
        cv_core::TensorShape::new(1, height as usize, width as usize),
    )
    .map_err(|e| cv_hal::Error::RuntimeError(e.to_string()))?;

    let map_y_tensor = cv_core::CpuTensor::from_vec(
        map_y.to_vec(),
        cv_core::TensorShape::new(1, height as usize, width as usize),
    )
    .map_err(|e| cv_hal::Error::RuntimeError(e.to_string()))?;

    let mx_gpu = map_x_tensor.to_gpu_ctx(gpu)?;
    let my_gpu = map_y_tensor.to_gpu_ctx(gpu)?;

    let interp = match interpolation {
        Interpolation::Nearest => cv_hal::context::Interpolation::Nearest,
        Interpolation::Linear | Interpolation::Area => cv_hal::context::Interpolation::Linear,
        Interpolation::Cubic => cv_hal::context::Interpolation::Cubic,
        Interpolation::Lanczos => cv_hal::context::Interpolation::Lanczos,
    };

    // The GPU kernel takes one plane at a time.
    let planes = to_planes::<P, f32>(src)?;
    let (_, h, w) = planes.shape.chw();
    let mut result = Vec::with_capacity(map_x.len() * usize::from(P::CHANNEL_COUNT));
    for plane in planes.storage.as_slice().unwrap().chunks_exact(h * w) {
        let plane = CpuTensor::<f32>::from_vec(plane.to_vec(), TensorShape::new(1, h, w))
            .map_err(|e| cv_hal::Error::RuntimeError(e.to_string()))?
            .to_gpu_ctx(gpu)?;
        let warped = gpu.remap::<f32, GpuStorage<f32>, GpuStorage<f32>>(
            &plane,
            &mx_gpu,
            &my_gpu,
            interp,
            hal_border(border),
        )?;
        let warped: CpuTensor<f32> = warped.to_cpu_ctx(gpu)?;
        result.extend_from_slice(
            warped
                .storage
                .as_slice()
                .ok_or_else(|| cv_hal::Error::MemoryError("Failed to get CPU slice".into()))?,
        );
    }
    from_planes(&result, width, height, round_to_u8)
}

pub fn remap<P: Pixel<Subpixel = u8>>(
    src: &Image8<P>,
    map_x: &[f32],
    map_y: &[f32],
    width: u32,
    height: u32,
    interpolation: Interpolation,
    border: BorderMode,
) -> Image8<P> {
    assert_eq!(
        map_x.len(),
        (width * height) as usize,
        "map_x size must equal width*height"
    );
    assert_eq!(
        map_y.len(),
        (width * height) as usize,
        "map_y size must equal width*height"
    );
    if let Some(out) = degenerate_warp_output(src, width, height, border) {
        return out;
    }

    remap_cpu(src, map_x, map_y, width, height, interpolation, border)
}

pub fn remap_identity<P: Pixel<Subpixel = u8>>(
    src: &Image8<P>,
    interpolation: Interpolation,
    border: BorderMode,
) -> Image8<P> {
    let mut map_x = vec![0.0f32; (src.width() * src.height()) as usize];
    let mut map_y = vec![0.0f32; (src.width() * src.height()) as usize];

    for y in 0..src.height() {
        for x in 0..src.width() {
            let idx = (y * src.width() + x) as usize;
            map_x[idx] = x as f32;
            map_y[idx] = y as f32;
        }
    }

    remap(
        src,
        &map_x,
        &map_y,
        src.width(),
        src.height(),
        interpolation,
        border,
    )
}

fn transform_point(matrix: &Matrix3<f32>, pt: &Point2<f32>) -> Point2<f32> {
    let x = pt.x;
    let y = pt.y;

    let w = matrix[(2, 0)] * x + matrix[(2, 1)] * y + matrix[(2, 2)];

    if w.abs() > 1e-10 {
        Point2::new(
            (matrix[(0, 0)] * x + matrix[(0, 1)] * y + matrix[(0, 2)]) / w,
            (matrix[(1, 0)] * x + matrix[(1, 1)] * y + matrix[(1, 2)]) / w,
        )
    } else {
        Point2::new(
            matrix[(0, 0)] * x + matrix[(0, 1)] * y + matrix[(0, 2)],
            matrix[(1, 0)] * x + matrix[(1, 1)] * y + matrix[(1, 2)],
        )
    }
}

/// Rotation about `center` by `angle` **radians** (positive is
/// counter-clockwise on screen, y down) with uniform `scale`, as a 3x3
/// homogeneous matrix.
///
/// The sign convention and layout are OpenCV's `getRotationMatrix2D`, but the
/// unit is not: OpenCV takes degrees. `get_rotation_matrix(c, a.to_radians(),
/// s)` equals `cv2.getRotationMatrix2D(c, a, s)` (in f32); use
/// [`get_rotation_matrix_2d`] for the drop-in degrees form.
pub fn get_rotation_matrix(center: Point2<f32>, angle: f32, scale: f32) -> Matrix3<f32> {
    let cos_a = angle.cos();
    let sin_a = angle.sin();

    // OpenCV getRotationMatrix2D convention (α = s·cosθ, β = s·sinθ):
    //   tx = (1−α)·cx − β·cy,  ty = β·cx + (1−α)·cy
    // so that the fixed point maps to itself. A previous revision had both
    // cross terms' signs flipped, rotating about a different point entirely.
    let alpha = scale * cos_a;
    let beta = scale * sin_a;
    let tx = (1.0 - alpha) * center.x - beta * center.y;
    let ty = beta * center.x + (1.0 - alpha) * center.y;

    Matrix3::new(alpha, beta, tx, -beta, alpha, ty, 0.0, 0.0, 1.0)
}

/// `cv2.getRotationMatrix2D(center, angle, scale)`: rotation about `center` by
/// `angle_degrees` (positive is counter-clockwise on screen, y down) with
/// uniform `scale`, as OpenCV's 2x3 `f64` affine matrix
///
/// ```text
/// [  α  β  (1-α)·cx - β·cy ]      α = scale·cos(angle)
/// [ -β  α  β·cx + (1-α)·cy ]      β = scale·sin(angle)
/// ```
///
/// computed in f64 exactly as OpenCV does (`angle * π / 180`, then `cos`,
/// `sin`). [`warp_affine`] takes the matrix as `[[f32; 3]; 2]`; narrow each
/// entry with `as f32`.
pub fn get_rotation_matrix_2d(
    center: Point2<f32>,
    angle_degrees: f64,
    scale: f64,
) -> [[f64; 3]; 2] {
    let angle = angle_degrees * (std::f64::consts::PI / 180.0);
    let alpha = angle.cos() * scale;
    let beta = angle.sin() * scale;
    let (cx, cy) = (center.x as f64, center.y as f64);
    [
        [alpha, beta, (1.0 - alpha) * cx - beta * cy],
        [-beta, alpha, beta * cx + (1.0 - alpha) * cy],
    ]
}

pub fn get_translation_matrix(dx: f32, dy: f32) -> Matrix3<f32> {
    Matrix3::new(1.0, 0.0, dx, 0.0, 1.0, dy, 0.0, 0.0, 1.0)
}

pub fn get_scaling_matrix(sx: f32, sy: f32) -> Matrix3<f32> {
    Matrix3::new(sx, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    #[test]
    fn nearest_rules_equal_the_library_rounding() {
        let mut values: Vec<f32> = (-400..=400).map(|i| i as f32 / 16.0).collect();
        values.extend([
            1e6 + 0.5,
            1e6 + 1.5,
            8_388_609.0,
            FAR,
            -FAR,
            -0.0,
            1e-20,
            -1e-20,
        ]);
        values.extend(values.clone().iter().map(|v| v.next_up()));
        values.extend(values.clone().iter().map(|v| v.next_down()));
        for v in values {
            let half_even = v.round_ties_even() as isize;
            assert_eq!(NearestRule::HalfEven.index(v), half_even, "{v}");
            let half_up = (v + 0.5).floor() as isize;
            assert_eq!(NearestRule::HalfUp.index(v), half_up, "{v}");
        }
    }

    #[test]
    fn remap_identity_keeps_pixels() {
        let mut img = GrayImage::new(6, 4);
        img.put_pixel(2, 1, Luma([200]));
        img.put_pixel(4, 3, Luma([123]));

        let out = remap_identity(&img, Interpolation::Nearest, BorderMode::Replicate);
        assert_eq!(out.get_pixel(2, 1)[0], 200);
        assert_eq!(out.get_pixel(4, 3)[0], 123);
    }

    #[test]
    fn warp_affine_translation_moves_point() {
        let mut img = GrayImage::new(8, 8);
        img.put_pixel(2, 2, Luma([255]));

        // dst(x,y) = src(x-2, y-1)
        let m = [[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]];
        let out = warp_affine_ex(
            &img,
            m,
            8,
            8,
            Interpolation::Nearest,
            BorderMode::Constant(0),
        );
        assert_eq!(out.get_pixel(4, 3)[0], 255);
    }

    #[test]
    fn warp_perspective_identity_preserves_point() {
        let mut img = GrayImage::new(7, 7);
        img.put_pixel(5, 4, Luma([180]));
        let i = Matrix3::identity();
        let out = warp_perspective(&img, &i, 7, 7);
        assert_eq!(out.get_pixel(5, 4)[0], 180);
    }

    #[test]
    fn warp_perspective_uses_forward_homography() {
        // Non-symmetric forward homography mapping src(2, 2) onto dst(4, 3)
        // exactly (the perspective denominator is 2*0.01 + 2*(-0.01) + 1 = 1).
        // A previous revision passed the caller's matrix straight to the
        // dst -> src sampler, so the caller's forward transform had to be
        // inverted by hand (warp_affine did invert it, giving the two public
        // entry points opposite conventions).
        let mut img = GrayImage::new(8, 8);
        img.put_pixel(2, 2, Luma([255]));

        let m = Matrix3::new(1.0, 0.0, 2.0, 0.0, 1.0, 1.0, 0.01, -0.01, 1.0);
        let out = warp_perspective_ex(
            &img,
            &m,
            8,
            8,
            Interpolation::Nearest,
            BorderMode::Constant(0),
        );

        assert_eq!(
            out.get_pixel(4, 3)[0],
            255,
            "forward map must move (2,2) to (4,3)"
        );
        // The pixel at the inverse-mapped location must stay untouched.
        assert_eq!(out.get_pixel(2, 2)[0], 0);

        // A pure translation must behave identically through both entry points.
        let t = Matrix3::new(1.0, 0.0, 2.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0);
        let persp = warp_perspective_ex(
            &img,
            &t,
            8,
            8,
            Interpolation::Nearest,
            BorderMode::Constant(0),
        );
        let affine = warp_affine_ex(
            &img,
            [[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]],
            8,
            8,
            Interpolation::Nearest,
            BorderMode::Constant(0),
        );
        assert_eq!(persp.as_raw(), affine.as_raw());
        assert_eq!(persp.get_pixel(4, 3)[0], 255);
    }

    #[test]
    fn cubic_and_lanczos_sampling_differ_from_bilinear() {
        // A unit impulse at x=1 sampled half a pixel off: bilinear averages the
        // two neighbours, whereas the cubic and Lanczos kernels spread the
        // impulse over their wider support. A previous revision silently ran
        // every interpolation variant through the bilinear sampler.
        let mut img = GrayImage::new(8, 1);
        img.put_pixel(1, 0, Luma([255]));

        let width = 8u32;
        let map_x: Vec<f32> = (0..width).map(|x| x as f32 + 0.5).collect();
        let map_y: Vec<f32> = vec![0.0; width as usize];

        let sample = |interpolation: Interpolation| {
            remap_ex(
                &img,
                &map_x,
                &map_y,
                width,
                1,
                interpolation,
                BorderMode::Replicate,
            )
        };

        let linear = sample(Interpolation::Linear);
        let cubic = sample(Interpolation::Cubic);
        let lanczos = sample(Interpolation::Lanczos);

        // The linear sample at x = 1.5 lands on 127.5; quantisation rounds to
        // nearest (ties-even, `cvRound` semantics) rather than truncating.
        assert_eq!(linear.get_pixel(1, 0)[0], 128);
        assert_ne!(cubic.get_pixel(1, 0)[0], linear.get_pixel(1, 0)[0]);
        assert_ne!(lanczos.get_pixel(1, 0)[0], linear.get_pixel(1, 0)[0]);
        // Cubic and Lanczos are interpolating kernels with different support.
        assert_ne!(cubic.as_raw(), lanczos.as_raw());
    }

    #[test]
    #[should_panic(expected = "map_x size must equal width*height")]
    fn remap_ex_rejects_short_map() {
        let img = GrayImage::new(4, 4);
        let map_x = vec![0.0f32; 3];
        let map_y = vec![0.0f32; 16];
        let _ = remap_ex(
            &img,
            &map_x,
            &map_y,
            4,
            4,
            Interpolation::Linear,
            BorderMode::Replicate,
        );
    }
}
