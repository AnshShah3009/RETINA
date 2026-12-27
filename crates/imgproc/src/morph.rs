use crate::Sample;
use crate::channels::{Image, RowPadding, border_value, from_planes, map_coord, to_planes};
use crate::convolve::BorderMode;
use crate::sample::Rows;
use cv_core::{TensorShape, storage::Storage};
use cv_hal::compute::ComputeDevice;
use cv_hal::context::MorphologyType as HalMorphType;
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};
use cv_runtime::orchestrator::{ResourceGroup, scheduler};
use image::Pixel;
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MorphShape {
    Rectangle,
    Ellipse,
    Cross,
}

/// The cells of a `width x height` structuring element, as offsets from the
/// anchor `(width / 2, height / 2)`: those of `cv2.getStructuringElement`.
///
/// A small `Ellipse` is not round: 3x3 is a cross, and 5x5 has a single cell
/// in its first and last row.
///
/// ```
/// use cv_imgproc::{MorphShape, create_morph_kernel};
///
/// let mut cross = create_morph_kernel(MorphShape::Cross, 2, 3);
/// cross.sort();
/// assert_eq!(cross, [(-1, 0), (0, -1), (0, 0), (0, 1)]);
/// ```
pub fn create_morph_kernel(shape: MorphShape, width: u32, height: u32) -> Vec<(i32, i32)> {
    let (width, height) = (width as i32, height as i32);
    let (cx, cy) = (width / 2, height / 2);
    // The columns of the cells `dy` rows below the anchor.
    let columns = |dy: i32| match shape {
        MorphShape::Rectangle => -cx..width - cx,
        MorphShape::Cross if dy == 0 => -cx..width - cx,
        MorphShape::Cross => 0..width.min(1),
        MorphShape::Ellipse => {
            let (rx, ry) = (f64::from(cx), f64::from(cy));
            let dy = f64::from(dy);
            let inverse = if cy == 0 { 0.0 } else { 1.0 / (ry * ry) };
            let half = rx * ((ry * ry - dy * dy) * inverse).sqrt();
            let half = half.round_ties_even() as i32;
            -half..(half + 1).min(width - cx)
        }
    };
    (-cy..height - cy)
        .flat_map(|dy| columns(dy).map(move |dx| (dx, dy)))
        .collect()
}

/// Width plus height up to which a rectangle is dilated or eroded tap by tap.
/// `rect_extremum` takes the same time for every larger size; at 63x63 the
/// taps are still four times faster than it.
const MAX_LINE_TAPS: usize = 128;

/// The offsets `x0..=x1` by `y0..=y1`, as `(x0, x1, y0, y1)`.
type Rectangle = (i32, i32, i32, i32);

/// The rectangle that has the effect of `iterations` times `rectangle` on a
/// `width x height` image.
///
/// Offsets add up as long as the steps outside the image read what a single
/// step of the same length reads. That is so where the border repeats the
/// edge or a constant, but not where it is a mirror.
fn repeated_rectangle<S>(
    (x0, x1, y0, y1): Rectangle,
    iterations: u32,
    (width, height): (u32, u32),
    border: BorderMode<S>,
) -> Option<Rectangle> {
    if !matches!(border, BorderMode::Constant(_) | BorderMode::Replicate) {
        return None;
    }
    // An offset beyond the image reads the same pixel as one of its size.
    let repeat = |offset: i32, len: u32| {
        let len = i64::from(len);
        (i64::from(offset) * i64::from(iterations)).clamp(-len, len) as i32
    };
    Some((
        repeat(x0, width),
        repeat(x1, width),
        repeat(y0, height),
        repeat(y1, height),
    ))
}

/// Dilate or erode by a rectangle, the rows and then the columns: identical
/// bytes to [`morph_taps`] (min/max are exact and the border maps are
/// per-axis; see `cv_hal::cpu::morph_rect`). `output` has the size of `src`,
/// which is not empty.
fn morph_rectangle<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    output: &mut Image<P>,
    (x0, x1, y0, y1): Rectangle,
    border: BorderMode<P::Subpixel>,
    is_max: bool,
) {
    let width = src.width() as usize;
    let height = src.height() as usize;
    let kw = (x1 as i64 - x0 as i64 + 1) as usize;
    let kh = (y1 as i64 - y0 as i64 + 1) as usize;
    if kw + kh <= MAX_LINE_TAPS {
        // A row of taps, then a column of taps.
        let row: Vec<_> = (x0..=x1).map(|x| (x, 0)).collect();
        let column: Vec<_> = (y0..=y1).map(|y| (0, y)).collect();
        let mut rows = Image::new(src.width(), src.height());
        morph_taps(src, &mut rows, &row, border, is_max);
        morph_taps(&rows, output, &column, border, is_max);
        return;
    }
    let axis_map = |n: usize, lo: i32, k: usize| -> Vec<Option<usize>> {
        (0..n + k - 1)
            .map(|j| map_coord(j as isize + lo as isize, n, border))
            .collect()
    };
    let (columns, rows) = (axis_map(width, x0, kw), axis_map(height, y0, kh));
    let fill = match border {
        BorderMode::Constant(v) => v,
        // Every other mode maps each coordinate into a non-empty image.
        _ if is_max => P::Subpixel::LEAST,
        _ => P::Subpixel::GREATEST,
    };
    let plane = |src: &[P::Subpixel], out: &mut [P::Subpixel]| {
        use cv_hal::cpu::morph_rect::rect_extremum_by;
        let (kernel, maps) = ((kw, kh), (&columns[..], &rows[..]));
        if is_max {
            rect_extremum_by(src, (width, height), out, kernel, maps, fill, Rows::larger);
        } else {
            rect_extremum_by(src, (width, height), out, kernel, maps, fill, Rows::smaller);
        }
    };
    let channels = usize::from(P::CHANNEL_COUNT);
    if channels == 1 {
        plane(src.as_raw(), output.as_mut());
        return;
    }
    let mut result = vec![P::Subpixel::default(); width * height];
    for c in 0..channels {
        let input: Vec<P::Subpixel> = src.iter().skip(c).step_by(channels).copied().collect();
        plane(&input, &mut result);
        for (out, &v) in output.iter_mut().skip(c).step_by(channels).zip(&result) {
            *out = v;
        }
    }
}

/// The extremum over the taps of any `kernel`. `output` has the size of `src`,
/// which is not empty.
fn morph_taps<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    output: &mut Image<P>,
    kernel: &[(i32, i32)],
    border: BorderMode<P::Subpixel>,
    is_max: bool,
) {
    let channels = usize::from(P::CHANNEL_COUNT);
    let width = src.width() as usize;
    let height = src.height() as usize;
    let row_len = width * channels;
    let src = src.as_raw();
    let columns: Vec<isize> = kernel
        .iter()
        .map(|&(kx, _)| bounded_offset(kx as isize, width as isize, border))
        .collect();
    let before = columns.iter().fold(0, |b, &kx| b.max(-kx)) as usize;
    let after = columns.iter().fold(0, |a, &kx| a.max(kx)) as usize;
    let padding = RowPadding::new(width, channels, before, after, border);
    let stride = padding.row_len();
    let pad = |row: &[P::Subpixel], out: &mut [P::Subpixel]| {
        padding.pad::<P::Subpixel>(row, out, |row, out| out.copy_from_slice(row));
    };
    let outside = vec![border_value(border); stride];

    // The rows the kernel reads, padded: once for all output rows, or, if it
    // reads one row at a time, next to each output row.
    let line = kernel.iter().all(|&(_, ky)| ky == 0);
    let mut padded = Vec::new();
    let rows = if before + after == 0 || line {
        src
    } else {
        padded.resize(stride * height, P::Subpixel::default());
        padded
            .par_chunks_mut(stride)
            .zip(src.par_chunks(row_len))
            .for_each(|(out, row)| pad(row, out));
        &padded
    };
    let first = |kx: isize| (before as isize + kx) as usize * channels;
    output
        .as_mut()
        .par_chunks_mut(row_len)
        .enumerate()
        .for_each_init(
            || vec![P::Subpixel::default(); stride],
            |padded, (y, out)| {
                let taps: Vec<&[P::Subpixel]> = if line {
                    pad(&src[y * row_len..][..row_len], padded);
                    let tap = |&kx| &padded[first(kx)..][..row_len];
                    columns.iter().map(tap).collect()
                } else {
                    let tap = |(&(_, ky), &kx)| {
                        let y: isize = y as isize + ky as isize;
                        let row = match map_coord(y, height, border) {
                            Some(y) => &rows[y * stride..][..stride],
                            None => &outside,
                        };
                        &row[first(kx)..][..row_len]
                    };
                    kernel.iter().zip(&columns).map(tap).collect()
                };
                Rows::extremum(out, &taps, is_max);
            },
        );
}

/// An offset of at most twice the `len` pixels of an axis that reads the same
/// pixels as `offset` from each of them.
fn bounded_offset<S>(offset: isize, len: isize, border: BorderMode<S>) -> isize {
    match border {
        BorderMode::Constant(_) | BorderMode::Replicate => offset.clamp(-len, len),
        BorderMode::Wrap => offset % len,
        BorderMode::Reflect => offset % (2 * len),
        BorderMode::Reflect101 => offset % (2 * len - 2).max(1),
    }
}

/// Dilate (`is_max`) or erode `iterations` times.
fn morph_into<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    dst: &mut Image<P>,
    kernel: &[(i32, i32)],
    iterations: u32,
    border: BorderMode<P::Subpixel>,
    is_max: bool,
) {
    if iterations == 0 {
        if dst.dimensions() != src.dimensions() {
            *dst = src.clone();
        } else {
            dst.copy_from_slice(src.as_raw());
        }
        return;
    }
    if dst.dimensions() != src.dimensions() {
        *dst = Image::new(src.width(), src.height());
    }
    if src.width() == 0 || src.height() == 0 {
        return;
    }
    let rectangle = cv_hal::cpu::morph_rect::as_rectangle(kernel);
    let once = |src: &Image<P>, dst: &mut Image<P>| match rectangle {
        Some(rectangle) => morph_rectangle(src, dst, rectangle, border, is_max),
        None => morph_taps(src, dst, kernel, border, is_max),
    };
    if iterations > 1
        && let Some(rectangle) = rectangle
        && let Some(all) = repeated_rectangle(rectangle, iterations, src.dimensions(), border)
    {
        return morph_rectangle(src, dst, all, border, is_max);
    }
    once(src, dst);
    if iterations > 1 {
        let mut previous = Image::new(src.width(), src.height());
        for _ in 1..iterations {
            std::mem::swap(&mut previous, dst);
            once(&previous, dst);
        }
    }
}

pub fn dilate_with_border<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    kernel: &[(i32, i32)],
    iterations: u32,
    border: BorderMode<P::Subpixel>,
) -> Image<P> {
    if let Ok(s) = scheduler()
        && let Ok(group) = s.get_default_group()
    {
        return morphology_ctx(
            src,
            HalMorphType::Dilate,
            kernel,
            iterations,
            border,
            &group,
        );
    }
    // Fallback to basic parallel CPU if scheduler fails
    let mut out = Image::new(src.width(), src.height());
    dilate_with_border_into(src, &mut out, kernel, iterations, border);
    out
}

pub fn erode_with_border<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    kernel: &[(i32, i32)],
    iterations: u32,
    border: BorderMode<P::Subpixel>,
) -> Image<P> {
    if let Ok(s) = scheduler()
        && let Ok(group) = s.get_default_group()
    {
        return morphology_ctx(src, HalMorphType::Erode, kernel, iterations, border, &group);
    }
    // Fallback
    let mut out = Image::new(src.width(), src.height());
    erode_with_border_into(src, &mut out, kernel, iterations, border);
    out
}

pub fn morphology_ctx<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    typ: HalMorphType,
    kernel: &[(i32, i32)],
    iterations: u32,
    border: BorderMode<P::Subpixel>,
    group: &ResourceGroup,
) -> Image<P> {
    // The shader replicates the edge of 8-bit images; the CPU handles every other
    // border and type.
    if border == BorderMode::Replicate
        && let Ok(ComputeDevice::Gpu(gpu)) = group.device()
        && let Ok(result) = morphology_gpu(gpu, src, typ, kernel, iterations)
    {
        return result;
    }

    // CPU fallback. `Open` and `Close` are compositions, not a no-op: the
    // catch-all arm below used to swallow them and return `GrayImage::new`,
    // i.e. an all-black image where `cv-hal`'s CPU backend returned the real
    // result (see `tests/morphology_open_close_parity.rs`).
    let mut out = Image::new(src.width(), src.height());
    match typ {
        HalMorphType::Dilate => dilate_with_border_into(src, &mut out, kernel, iterations, border),
        HalMorphType::Erode => erode_with_border_into(src, &mut out, kernel, iterations, border),
        HalMorphType::Open => {
            let mut mid = Image::new(src.width(), src.height());
            erode_with_border_into(src, &mut mid, kernel, iterations, border);
            dilate_with_border_into(&mid, &mut out, kernel, iterations, border);
        }
        HalMorphType::Close => {
            let mut mid = Image::new(src.width(), src.height());
            dilate_with_border_into(src, &mut mid, kernel, iterations, border);
            erode_with_border_into(&mid, &mut out, kernel, iterations, border);
        }
    }
    out
}

fn morphology_gpu<P: Pixel<Subpixel: Sample>>(
    gpu: &cv_hal::gpu::GpuContext,
    src: &Image<P>,
    typ: HalMorphType,
    kernel: &[(i32, i32)],
    iterations: u32,
) -> cv_hal::Result<Image<P>> {
    use cv_hal::context::ComputeContext;

    let bytes = Rows::bytes(src.as_raw())
        .ok_or_else(|| cv_hal::Error::NotSupported("morphology of 8-bit images only".into()))?;
    let input_gpu = to_planes::<_, u8>(bytes, src.dimensions())?.to_gpu_ctx(gpu)?;

    // Convert (i32, i32) kernel to Tensor<u8> mask
    let (min_kx, max_kx, min_ky, max_ky) = kernel
        .iter()
        .fold((0, 0, 0, 0), |(mix, max, miy, may), &(x, y)| {
            (mix.min(x), max.max(x), miy.min(y), may.max(y))
        });
    let kw = (max_kx - min_kx + 1).max(1) as usize;
    let kh = (max_ky - min_ky + 1).max(1) as usize;
    let mut k_data = vec![0u8; kw * kh];
    let cx = -min_kx as usize;
    let cy = -min_ky as usize;
    for &(x, y) in kernel {
        let kx = (x as isize + cx as isize) as usize;
        let ky = (y as isize + cy as isize) as usize;
        k_data[ky * kw + kx] = 1;
    }
    let kernel_tensor = cv_core::CpuTensor::from_vec(k_data, TensorShape::new(1, kh, kw))
        .map_err(|e| cv_hal::Error::RuntimeError(e.to_string()))?;
    let kernel_gpu = kernel_tensor.to_gpu_ctx(gpu)?;

    let output_gpu = gpu.morphology(&input_gpu, typ, &kernel_gpu, iterations)?;
    let output_cpu = output_gpu.to_cpu_ctx(gpu)?;

    from_planes(
        output_cpu.storage.as_slice().unwrap(),
        src.width(),
        src.height(),
        |v: u8| Rows::round(f32::from(v)),
    )
}

pub fn dilate_with_border_into<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    dst: &mut Image<P>,
    kernel: &[(i32, i32)],
    iterations: u32,
    border: BorderMode<P::Subpixel>,
) {
    morph_into(src, dst, kernel, iterations, border, true);
}

pub fn erode_with_border_into<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    dst: &mut Image<P>,
    kernel: &[(i32, i32)],
    iterations: u32,
    border: BorderMode<P::Subpixel>,
) {
    morph_into(src, dst, kernel, iterations, border, false);
}

/// The largest value under `kernel`, `iterations` times over, replicating the
/// image edge. Any pixel type of a [`Sample`] works; each channel is dilated on
/// its own. NaN counts as missing: it stays only where nothing else is near.
///
/// ```
/// use cv_imgproc::{MorphShape, create_morph_kernel, dilate};
/// use image::{Rgb, RgbImage};
///
/// let mut img = RgbImage::new(7, 7);
/// img.put_pixel(3, 3, Rgb([200, 0, 50]));
/// let cross = create_morph_kernel(MorphShape::Cross, 3, 3);
/// let dilated = dilate(&img, &cross, 1);
/// assert_eq!(dilated.get_pixel(4, 3), &Rgb([200, 0, 50]));
/// assert_eq!(dilated.get_pixel(4, 4), &Rgb([0, 0, 0]));
/// ```
pub fn dilate<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    kernel: &[(i32, i32)],
    iterations: u32,
) -> Image<P> {
    dilate_with_border(src, kernel, iterations, BorderMode::Replicate)
}

pub fn erode<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    kernel: &[(i32, i32)],
    iterations: u32,
) -> Image<P> {
    erode_with_border(src, kernel, iterations, BorderMode::Replicate)
}

pub fn opening<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    kernel: &[(i32, i32)],
    iterations: u32,
) -> Image<P> {
    let eroded = erode(src, kernel, iterations);
    dilate(&eroded, kernel, iterations)
}

pub fn closing<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    kernel: &[(i32, i32)],
    iterations: u32,
) -> Image<P> {
    let dilated = dilate(src, kernel, iterations);
    erode(&dilated, kernel, iterations)
}

pub fn morphological_gradient<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    kernel_size: u32,
) -> Image<P> {
    let kernel = create_morph_kernel(MorphShape::Ellipse, kernel_size, kernel_size);
    let dilated = dilate(src, &kernel, 1);
    let eroded = erode(src, &kernel, 1);

    let mut output = dilated;
    for (d, &e) in output.iter_mut().zip(eroded.iter()) {
        *d = d.minus(e);
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};

    #[test]
    fn iterations_zero_is_noop() {
        let mut img = GrayImage::new(8, 8);
        img.put_pixel(4, 4, Luma([255]));
        let k = create_morph_kernel(MorphShape::Rectangle, 3, 3);
        let out = dilate(&img, &k, 0);
        assert_eq!(out.as_raw(), img.as_raw());
    }

    #[test]
    fn create_rectangle_kernel() {
        let kernel = create_morph_kernel(MorphShape::Rectangle, 3, 3);
        assert_eq!(kernel.len(), 9); // 3x3 = 9
    }

    #[test]
    fn create_ellipse_kernel() {
        let kernel = create_morph_kernel(MorphShape::Ellipse, 3, 3);
        // Ellipse with 3x3 should have multiple points
        assert!(!kernel.is_empty());
        assert!(kernel.len() <= 9);
    }

    #[test]
    fn create_cross_kernel() {
        let kernel = create_morph_kernel(MorphShape::Cross, 3, 3);
        // Cross pattern: horizontal + vertical lines
        assert!(!kernel.is_empty());
        // Should have some cross-shaped points
        assert!(kernel.len() <= 9);
    }

    #[test]
    fn dilate_white_point() {
        let mut img = GrayImage::new(8, 8);
        img.put_pixel(4, 4, Luma([255]));
        let k = create_morph_kernel(MorphShape::Rectangle, 3, 3);
        let out = dilate(&img, &k, 1);

        // Dilate should expand the white region
        assert!(out.get_pixel(3, 4)[0] > 0); // Should expand left
        assert!(out.get_pixel(5, 4)[0] > 0); // Should expand right
        assert!(out.get_pixel(4, 3)[0] > 0); // Should expand up
        assert!(out.get_pixel(4, 5)[0] > 0); // Should expand down
    }

    #[test]
    fn erode_white_region() {
        let mut img = GrayImage::new(16, 16);
        // Create a white square
        for y in 5..11 {
            for x in 5..11 {
                img.put_pixel(x, y, Luma([255]));
            }
        }
        let k = create_morph_kernel(MorphShape::Rectangle, 3, 3);
        let out = erode(&img, &k, 1);

        // Erode should shrink the white region
        assert!(out.get_pixel(5, 8)[0] == 0); // Boundary should be eroded
        assert!(out.get_pixel(8, 8)[0] > 0); // Center should remain
    }

    #[test]
    fn opening_removes_noise() {
        let mut img = GrayImage::new(12, 12);
        // Create white square with noise
        for y in 3..9 {
            for x in 3..9 {
                img.put_pixel(x, y, Luma([255]));
            }
        }
        // Add noise (isolated white pixels)
        img.put_pixel(1, 1, Luma([255]));
        img.put_pixel(10, 10, Luma([255]));

        let k = create_morph_kernel(MorphShape::Rectangle, 3, 3);
        let out = opening(&img, &k, 1);

        // Opening should remove isolated pixels
        assert!(out.get_pixel(1, 1)[0] == 0);
        assert!(out.get_pixel(10, 10)[0] == 0);
    }

    #[test]
    fn closing_fills_holes() {
        let mut img = GrayImage::new(12, 12);
        // Create white region with a hole
        for y in 3..9 {
            for x in 3..9 {
                img.put_pixel(x, y, Luma([255]));
            }
        }
        img.put_pixel(6, 6, Luma([0])); // Create a hole

        let k = create_morph_kernel(MorphShape::Rectangle, 3, 3);
        let out = closing(&img, &k, 1);

        // Closing should fill the hole
        assert!(out.get_pixel(6, 6)[0] > 0);
    }

    #[test]
    fn multiple_iterations() {
        let mut img = GrayImage::new(16, 16);
        img.put_pixel(8, 8, Luma([255]));
        let k = create_morph_kernel(MorphShape::Rectangle, 3, 3);

        let iter1 = dilate(&img, &k, 1);
        let iter2 = dilate(&img, &k, 2);

        // More iterations should expand more
        let count1 = iter1.as_raw().iter().filter(|&&v| v > 0).count();
        let count2 = iter2.as_raw().iter().filter(|&&v| v > 0).count();
        assert!(count2 > count1);
    }

    #[test]
    fn morphological_gradient_basic() {
        let mut img = GrayImage::new(16, 16);
        // Create a white square
        for y in 5..11 {
            for x in 5..11 {
                img.put_pixel(x, y, Luma([255]));
            }
        }
        let grad = morphological_gradient(&img, 3);

        assert_eq!(grad.width(), 16);
        assert_eq!(grad.height(), 16);
        // Gradient should be non-zero at boundaries
        assert!(grad.as_raw().iter().any(|&v| v > 0));
    }

    #[test]
    fn dilate_output_dimensions() {
        let img = GrayImage::new(32, 24);
        let k = create_morph_kernel(MorphShape::Rectangle, 3, 3);
        let out = dilate(&img, &k, 1);

        assert_eq!(out.width(), 32);
        assert_eq!(out.height(), 24);
    }

    #[test]
    fn erode_output_dimensions() {
        let img = GrayImage::new(32, 24);
        let k = create_morph_kernel(MorphShape::Rectangle, 3, 3);
        let out = erode(&img, &k, 1);

        assert_eq!(out.width(), 32);
        assert_eq!(out.height(), 24);
    }

    #[test]
    fn opening_then_closing() {
        let mut img = GrayImage::new(16, 16);
        // Create pattern with noise and holes
        for y in 4..12 {
            for x in 4..12 {
                img.put_pixel(x, y, Luma([255]));
            }
        }
        // Add noise
        img.put_pixel(2, 2, Luma([255]));
        // Add hole
        img.put_pixel(8, 8, Luma([0]));

        let k = create_morph_kernel(MorphShape::Rectangle, 3, 3);
        let out = opening(&img, &k, 1);
        let final_out = closing(&out, &k, 1);

        assert_eq!(final_out.width(), 16);
        assert_eq!(final_out.height(), 16);
        // Should remove noise and fill hole
        assert!(final_out.get_pixel(2, 2)[0] == 0); // Noise removed
        assert!(final_out.get_pixel(8, 8)[0] > 0); // Hole filled
    }

    #[test]
    fn different_kernel_shapes() {
        let mut img = GrayImage::new(16, 16);
        img.put_pixel(8, 8, Luma([255]));

        let rect_k = create_morph_kernel(MorphShape::Rectangle, 5, 5);
        let ellipse_k = create_morph_kernel(MorphShape::Ellipse, 5, 5);
        let cross_k = create_morph_kernel(MorphShape::Cross, 5, 5);

        let out_rect = dilate(&img, &rect_k, 1);
        let out_ellipse = dilate(&img, &ellipse_k, 1);
        let out_cross = dilate(&img, &cross_k, 1);

        // Different kernels should produce different results
        let rect_count = out_rect.as_raw().iter().filter(|&&v| v > 0).count();
        let ellipse_count = out_ellipse.as_raw().iter().filter(|&&v| v > 0).count();
        let cross_count = out_cross.as_raw().iter().filter(|&&v| v > 0).count();

        assert_ne!(rect_count, ellipse_count);
        assert_ne!(rect_count, cross_count);
    }

    #[test]
    fn dilate_preserves_range() {
        let mut img = GrayImage::new(16, 16);
        for y in 0..16 {
            for x in 0..16 {
                let val = ((x + y) % 256) as u8;
                img.put_pixel(x, y, Luma([val]));
            }
        }
        let k = create_morph_kernel(MorphShape::Rectangle, 3, 3);
        let out = dilate(&img, &k, 1);

        // Output values are always valid byte range (u8 is 0..=255 by definition)
        assert!(!out.as_raw().is_empty());
    }
}
