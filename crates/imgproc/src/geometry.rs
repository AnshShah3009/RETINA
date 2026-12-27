use crate::channels::{Image, border_value, from_planes, to_planes};
use crate::convolve::hal_border;
use crate::sample::Rows;
use crate::sampling::{Coordinates, LANES, Sampling, sample_image};
use crate::{BorderMode, Interpolation, Sample};
use cv_core::{CpuTensor, Tensor, TensorShape, storage::Storage};
use cv_hal::compute::ComputeDevice;
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};
use cv_runtime::orchestrator::RuntimeRunner;
use fearless_simd::{Simd, f32x8, i32x8, prelude::*};
use image::{GrayImage, Pixel};
use nalgebra::{Matrix3, Point2};

/// The grey level at `(x, y)`, bilinear between pixels and 0 outside.
pub fn get_pixel_bilinear(img: &GrayImage, x: f32, y: f32) -> f32 {
    if !(x.is_finite() && y.is_finite()) {
        return 0.0;
    }
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let pixel = |dx: f32, dy: f32| {
        let (x, y) = ((x0 + dx) as i64, (y0 + dy) as i64);
        match (u32::try_from(x), u32::try_from(y)) {
            (Ok(x), Ok(y)) => img.get_pixel_checked(x, y).map_or(0.0, |p| f32::from(p[0])),
            _ => 0.0,
        }
    };
    let row = |dy| pixel(0.0, dy) * (1.0 - fx) + pixel(1.0, dy) * fx;
    row(0.0) * (1.0 - fy) + row(1.0) * fy
}

/// Destination to source coordinates by a matrix.
#[derive(Clone, Copy)]
struct Projection {
    m: Matrix3<f32>,
    /// The third row is not `0 0 1`.
    perspective: bool,
}

impl Projection {
    fn new(m: Matrix3<f32>) -> Self {
        let perspective = (m[(2, 0)], m[(2, 1)], m[(2, 2)]) != (0.0, 0.0, 1.0);
        Projection { m, perspective }
    }
}

impl Coordinates for Projection {
    #[inline(always)]
    fn lanes<S: Simd>(&self, simd: S, x: usize, y: usize) -> [f32x8<S>; 2] {
        let ramp = i32x8::load_array(simd, [0, 1, 2, 3, 4, 5, 6, 7]);
        let x: f32x8<S> = (ramp + x as i32).to_float();
        let (y, m) = (y as f32, &self.m);
        let sx = x * m[(0, 0)] + m[(0, 1)] * y + m[(0, 2)];
        let sy = x * m[(1, 0)] + m[(1, 1)] * y + m[(1, 2)];
        if !self.perspective {
            return [sx, sy];
        }
        let w = x * m[(2, 0)] + m[(2, 1)] * y + m[(2, 2)];
        // A point at infinity keeps its undivided coordinates.
        let finite = w.abs().simd_gt(1e-10);
        let w = finite.select(w, f32x8::splat(simd, 1.0));
        [sx / w, sy / w]
    }
}

/// Source coordinates given per pixel.
#[derive(Clone, Copy)]
struct Maps<'a> {
    x: &'a [f32],
    y: &'a [f32],
    width: usize,
}

impl Coordinates for Maps<'_> {
    #[inline(always)]
    fn lanes<S: Simd>(&self, simd: S, x: usize, y: usize) -> [f32x8<S>; 2] {
        let first = y * self.width + x;
        let x = lanes_from(&self.x[first..]);
        let y = lanes_from(&self.y[first..]);
        [f32x8::load_array(simd, x), f32x8::load_array(simd, y)]
    }
}

/// The first values, zeros after the end.
#[inline(always)]
fn lanes_from(values: &[f32]) -> [f32; LANES] {
    values.first_chunk().copied().unwrap_or_else(|| {
        let mut lanes = [0.0; LANES];
        lanes[..values.len()].copy_from_slice(values);
        lanes
    })
}

pub fn warp_perspective_ex<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    matrix: &Matrix3<f32>,
    width: u32,
    height: u32,
    interpolation: Interpolation,
    border: BorderMode<P::Subpixel>,
) -> Image<P> {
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
fn degenerate_warp_output<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    width: u32,
    height: u32,
    border: BorderMode<P::Subpixel>,
) -> Option<Image<P>> {
    if width == 0 || height == 0 {
        return Some(Image::new(width, height));
    }
    if src.width() == 0 || src.height() == 0 {
        let fill = border_value(border);
        let area = width as usize * height as usize * usize::from(P::CHANNEL_COUNT);
        return Image::from_raw(width, height, vec![fill; area]);
    }
    None
}

/// [`warp_perspective`] with a choice of interpolation and border, on an
/// explicit runner.
///
/// A `matrix` without an inverse has no source pixels to offer: the image is
/// then filled with the constant of the border, as in `cv2.warpPerspective`,
/// and with the source pixel `(0, 0)` under any other border, where the
/// result of OpenCV is arbitrary.
pub fn warp_perspective_ex_ctx<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    matrix: &Matrix3<f32>,
    width: u32,
    height: u32,
    interpolation: Interpolation,
    border: BorderMode<P::Subpixel>,
    group: &RuntimeRunner,
) -> Image<P> {
    let inverse = invert(matrix).unwrap_or_else(|| match border {
        BorderMode::Constant(_) => constant_map(-100.0),
        _ => constant_map(0.0),
    });
    let typ = cv_hal::context::WarpType::Perspective;
    warp_by_inverse(
        src,
        &inverse,
        (width, height),
        interpolation,
        border,
        typ,
        group,
    )
}

/// The inverse, computed in `f64` as in OpenCV. In `f32` the determinant of a
/// matrix with small entries underflows, as if it had no inverse.
fn invert(matrix: &Matrix3<f32>) -> Option<Matrix3<f32>> {
    matrix.cast::<f64>().try_inverse().map(|m| m.cast())
}

/// The matrix that maps every point to `(c, c)`.
fn constant_map(c: f32) -> Matrix3<f32> {
    Matrix3::new(0.0, 0.0, c, 0.0, 0.0, c, 0.0, 0.0, 1.0)
}

/// Both warps take an OpenCV-style forward (source to destination) matrix;
/// the samplers need its `inverse`.
fn warp_by_inverse<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    inverse: &Matrix3<f32>,
    (width, height): (u32, u32),
    interpolation: Interpolation,
    border: BorderMode<P::Subpixel>,
    typ: cv_hal::context::WarpType,
    group: &RuntimeRunner,
) -> Image<P> {
    if let Some(out) = degenerate_warp_output(src, width, height, border) {
        return out;
    }

    // Check for GPU acceleration
    if let Ok(ComputeDevice::Gpu(gpu)) = group.device()
        && interpolation == Interpolation::Linear
        && border == BorderMode::Constant(P::Subpixel::default())
        && let Ok(result) = warp_gpu(gpu, src, inverse, width, height, typ)
    {
        return result;
    }

    let sampling = Sampling {
        interpolation,
        border,
    };
    sample_image(src, width, height, sampling, Projection::new(*inverse))
}

fn warp_gpu<P: Pixel<Subpixel: Sample>>(
    gpu: &cv_hal::gpu::GpuContext,
    src: &Image<P>,
    matrix: &Matrix3<f32>,
    width: u32,
    height: u32,
    typ: cv_hal::context::WarpType,
) -> cv_hal::Result<Image<P>> {
    use cv_hal::context::ComputeContext;

    let input_gpu = to_planes::<_, f32>(src.as_raw(), src.dimensions())?.to_gpu_ctx(gpu)?;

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
        P::Subpixel::round,
    )
}

pub fn warp_perspective<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    matrix: &Matrix3<f32>,
    width: u32,
    height: u32,
) -> Image<P> {
    warp_perspective_ex(
        src,
        matrix,
        width,
        height,
        Interpolation::Linear,
        BorderMode::Constant(P::Subpixel::default()),
    )
}

/// `cv2.warpAffine` with its defaults: `matrix_2x3` maps source to destination
/// pixels, bilinear sampling, black outside the source. Any pixel type of
/// a [`Sample`](crate::Sample) works. [`warp_affine_ex`] takes the interpolation and the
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
pub fn warp_affine<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    matrix_2x3: [[f32; 3]; 2],
    width: u32,
    height: u32,
) -> Image<P> {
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

pub fn warp_affine_ctx<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    matrix_2x3: [[f32; 3]; 2],
    width: u32,
    height: u32,
    group: &RuntimeRunner,
) -> Image<P> {
    warp_affine_ex_ctx(
        src,
        matrix_2x3,
        width,
        height,
        Interpolation::Linear,
        BorderMode::Constant(P::Subpixel::default()),
        group,
    )
}

pub fn warp_affine_ex<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    matrix_2x3: [[f32; 3]; 2],
    width: u32,
    height: u32,
    interpolation: Interpolation,
    border: BorderMode<P::Subpixel>,
) -> Image<P> {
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

/// [`warp_affine_ex`] on an explicit runner.
///
/// With a matrix that cannot be inverted, every output pixel is the source
/// pixel `(0, 0)`, as in `cv2.warpAffine`.
pub fn warp_affine_ex_ctx<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    matrix_2x3: [[f32; 3]; 2],
    width: u32,
    height: u32,
    interpolation: Interpolation,
    border: BorderMode<P::Subpixel>,
    group: &RuntimeRunner,
) -> Image<P> {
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

    let inverse = invert(&matrix).unwrap_or_else(|| constant_map(0.0));
    let typ = cv_hal::context::WarpType::Affine;
    warp_by_inverse(
        src,
        &inverse,
        (width, height),
        interpolation,
        border,
        typ,
        group,
    )
}

pub fn remap_ex<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    map_x: &[f32],
    map_y: &[f32],
    width: u32,
    height: u32,
    interpolation: Interpolation,
    border: BorderMode<P::Subpixel>,
) -> Image<P> {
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

pub fn remap_ex_ctx<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    map_x: &[f32],
    map_y: &[f32],
    width: u32,
    height: u32,
    interpolation: Interpolation,
    border: BorderMode<P::Subpixel>,
    group: &cv_runtime::orchestrator::RuntimeRunner,
) -> Image<P> {
    // The loops below index `map_x[..width*height]`; validate up front exactly
    // like `remap` does instead of panicking on a short map mid-iteration.
    assert_eq!(
        map_x.len(),
        width as usize * height as usize,
        "map_x size must equal width*height"
    );
    assert_eq!(
        map_y.len(),
        width as usize * height as usize,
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
fn remap_cpu<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    map_x: &[f32],
    map_y: &[f32],
    width: u32,
    height: u32,
    interpolation: Interpolation,
    border: BorderMode<P::Subpixel>,
) -> Image<P> {
    let sampling = Sampling {
        interpolation,
        border,
    };
    let maps = Maps {
        x: map_x,
        y: map_y,
        width: width as usize,
    };
    sample_image(src, width, height, sampling, maps)
}

fn remap_gpu<P: Pixel<Subpixel: Sample>>(
    gpu: &cv_hal::gpu::GpuContext,
    src: &Image<P>,
    map_x: &[f32],
    map_y: &[f32],
    width: u32,
    height: u32,
    interpolation: Interpolation,
    border: BorderMode<P::Subpixel>,
) -> cv_hal::Result<Image<P>> {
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
    let planes = to_planes::<_, f32>(src.as_raw(), src.dimensions())?;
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
    from_planes(&result, width, height, P::Subpixel::round)
}

pub fn remap<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    map_x: &[f32],
    map_y: &[f32],
    width: u32,
    height: u32,
    interpolation: Interpolation,
    border: BorderMode<P::Subpixel>,
) -> Image<P> {
    assert_eq!(
        map_x.len(),
        width as usize * height as usize,
        "map_x size must equal width*height"
    );
    assert_eq!(
        map_y.len(),
        width as usize * height as usize,
        "map_y size must equal width*height"
    );
    if let Some(out) = degenerate_warp_output(src, width, height, border) {
        return out;
    }

    remap_cpu(src, map_x, map_y, width, height, interpolation, border)
}

pub fn remap_identity<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    interpolation: Interpolation,
    border: BorderMode<P::Subpixel>,
) -> Image<P> {
    let pixels = || (0..src.height()).flat_map(|y| (0..src.width()).map(move |x| (x, y)));
    let map_x: Vec<f32> = pixels().map(|(x, _)| x as f32).collect();
    let map_y: Vec<f32> = pixels().map(|(_, y)| y as f32).collect();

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
    fn pixel_between_pixels() {
        let img = GrayImage::from_raw(2, 2, vec![10, 20, 30, 60]).unwrap();
        let at = |x, y| get_pixel_bilinear(&img, x, y);
        assert_eq!(at(0.5, 0.5), 30.0);
        assert_eq!(
            (at(1.0, 1.0), at(1.5, 1.0), at(-0.5, 0.0)),
            (60.0, 30.0, 5.0)
        );
        assert_eq!(
            (at(2.0, 0.0), at(f32::NAN, 0.0), at(0.0, 1e30)),
            (0.0, 0.0, 0.0)
        );
        assert_eq!(get_pixel_bilinear(&GrayImage::new(0, 0), 0.0, 0.0), 0.0);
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
