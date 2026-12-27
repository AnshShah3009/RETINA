use cv_hal::compute::ComputeDevice;
use cv_runtime::orchestrator::ResourceGroup;
use fearless_simd::{Level, dispatch, f32x8, prelude::*};
use image::{Pixel, RgbImage};
use rayon::prelude::*;

use crate::channels::{Image, RowPadding, from_planes, to_planes};
use crate::kernels::{cubic_kernel, lanczos_kernel};
use crate::rows::{MAX_U32_WEIGHT, WindowSum, weighted_sum};
use crate::sample::Rows;
use crate::{BorderMode, Sample};

/// Resampling filter.
///
/// `Linear` is half-pixel bilinear, the same mapping as OpenCV `INTER_LINEAR`
/// (see `resize_sampling_convention`). It point-samples, so a 2× shrink
/// discards three of every four source pixels and aliases. That is OpenCV's
/// choice for `INTER_LINEAR` too. [`Interpolation::Area`] averages the source
/// rectangle each output pixel covers, which is the decimation filter.
/// Changing `Linear` would alter every caller that upscales with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interpolation {
    Nearest,
    Linear,
    Cubic,
    Lanczos,
    /// Pixel-area average of the source rectangle each output pixel covers,
    /// matching OpenCV `INTER_AREA`. An integer shrink is a box filter, so a
    /// checkerboard does not survive as stripes. A zoom uses the same area
    /// weights: an integer zoom lands inside one source pixel, and a
    /// fractional zoom blends every source pixel the rectangle overlaps.
    Area,
}

/// Resize `src` to `width x height`. Any pixel type of a [`Sample`] works.
///
/// An empty `src` (zero width or height) with a non-empty target returns a
/// black image of the target size. `cv::resize` raises there
/// (`!ssize.empty()`), and the HAL's `ComputeContext::resize` returns
/// `InvalidInput`; this image-in, image-out API (like `warp_affine` and
/// `resize_rgb`) has no error to return, so the black image is its
/// documented answer. An empty target returns an empty image.
///
/// ```
/// use cv_imgproc::{Interpolation, resize};
/// use image::{ImageBuffer, Luma};
///
/// let depth = ImageBuffer::from_raw(2, 1, vec![1000u16, 3000]).unwrap();
/// let depth: ImageBuffer<Luma<u16>, _> = resize(&depth, 4, 1, Interpolation::Linear);
/// assert_eq!(depth.into_raw(), [1000, 1500, 2500, 3000]);
/// ```
pub fn resize<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    width: u32,
    height: u32,
    interpolation: Interpolation,
) -> Image<P> {
    // Attempt to get a default group, fallback to CPU only if scheduler fails (unlikely in initialized app)
    // For now, we can create a temporary CPU-only group or panic if init failed.
    // Better: use scheduler if available.
    if let Ok(s) = cv_runtime::orchestrator::scheduler()
        && let Ok(group) = s.get_default_group()
    {
        return resize_ctx(src, width, height, interpolation, &group);
    }
    // Fallback: minimal CPU run
    let mut dst = Image::<P>::new(width, height);
    resize_cpu(src, &mut dst, interpolation);
    dst
}

/// Resize to the size of `dst`, which is black, on the CPU. An empty source
/// leaves it black.
fn resize_cpu<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    dst: &mut Image<P>,
    interpolation: Interpolation,
) {
    let sizes = Sizes {
        src: src.dimensions(),
        dst: dst.dimensions(),
    };
    let channels = usize::from(P::CHANNEL_COUNT);
    resize_channels(src.as_raw(), dst, channels, sizes, interpolation);
}

fn resize_channels<S: Sample>(
    src: &[S],
    dst: &mut [S],
    channels: usize,
    sizes: Sizes,
    interpolation: Interpolation,
) {
    let (src_area, area) = (
        sizes.src.0 as usize * sizes.src.1 as usize,
        sizes.dst.0 as usize * sizes.dst.1 as usize,
    );
    if src_area == 0 || area == 0 {
        return;
    }
    match channels {
        1 => resize_samples::<_, 1>(src, dst, sizes, interpolation),
        2 => resize_samples::<_, 2>(src, dst, sizes, interpolation),
        3 => resize_samples::<_, 3>(src, dst, sizes, interpolation),
        4 => resize_samples::<_, 4>(src, dst, sizes, interpolation),
        // No type of the `image` crate has more: one channel at a time.
        n => {
            let mut resized = vec![S::default(); area];
            for c in 0..n {
                let plane: Vec<_> = src.iter().skip(c).step_by(n).copied().collect();
                resize_samples::<_, 1>(&plane, &mut resized, sizes, interpolation);
                for (out, &v) in dst.iter_mut().skip(c).step_by(n).zip(&resized) {
                    *out = v;
                }
            }
        }
    }
}

/// The `(width, height)` of a source and of the image it becomes.
#[derive(Clone, Copy)]
struct Sizes {
    src: (u32, u32),
    dst: (u32, u32),
}

fn resize_samples<S: Sample, const C: usize>(
    src: &[S],
    dst: &mut [S],
    sizes: Sizes,
    interpolation: Interpolation,
) {
    match interpolation {
        Interpolation::Nearest => resize_nearest::<S, C>(src, dst, sizes),
        Interpolation::Linear => resample::<S, 2, C>(src, dst, sizes, linear_taps),
        Interpolation::Cubic => resample::<S, 4, C>(src, dst, sizes, cubic_taps),
        Interpolation::Lanczos => resample::<S, 8, C>(src, dst, sizes, lanczos_taps),
        Interpolation::Area => resize_area::<S, C>(src, dst, sizes),
    }
}

pub fn resize_ctx<P: Pixel<Subpixel: Sample>>(
    src: &Image<P>,
    width: u32,
    height: u32,
    interpolation: Interpolation,
    group: &ResourceGroup,
) -> Image<P> {
    if width == 0 || height == 0 || src.width() == 0 || src.height() == 0 {
        return Image::<P>::new(width, height);
    }

    // The GPU has bilinear resizing of one channel only.
    if interpolation == Interpolation::Linear
        && P::CHANNEL_COUNT == 1
        && let Ok(ComputeDevice::Gpu(gpu)) = group.device()
        && let Ok(result) = resize_gpu(gpu, src, width, height)
    {
        return result;
    }

    let mut dst = Image::<P>::new(width, height);
    let sizes = Sizes {
        src: src.dimensions(),
        dst: (width, height),
    };
    let channels = usize::from(P::CHANNEL_COUNT);
    let (samples, out): (&[P::Subpixel], &mut [P::Subpixel]) = (src, &mut dst);
    group.run(|| resize_channels(samples, out, channels, sizes, interpolation));
    dst
}

fn resize_gpu<P: Pixel<Subpixel: Sample>>(
    gpu: &cv_hal::gpu::GpuContext,
    src: &Image<P>,
    width: u32,
    height: u32,
) -> cv_hal::Result<Image<P>> {
    use cv_core::{Tensor, storage::Storage};
    use cv_hal::context::ComputeContext;
    use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};

    let input_gpu = to_planes::<_, f32>(src.as_raw(), src.dimensions())?.to_gpu_ctx(gpu)?;

    let output_gpu = gpu.resize(&input_gpu, (width as usize, height as usize))?;
    let output_cpu: Tensor<f32, cv_core::CpuStorage<f32>> = output_gpu.to_cpu_ctx(gpu)?;

    let planes = output_cpu
        .storage
        .as_slice()
        .ok_or_else(|| cv_hal::Error::MemoryError("Download failed".into()))?;
    from_planes(planes, width, height, P::Subpixel::round)
}

/// The part of each source pixel, along one axis, that the output pixels
/// cover, in units of `1 / dst` after the common factor of the lengths is
/// removed.
struct Coverage {
    /// First source pixel of each output pixel, and its first weight; the last
    /// entry ends the weights.
    starts: Vec<(usize, usize)>,
    weights: Vec<u32>,
    /// The sum of the weights of each output pixel.
    total: u32,
    /// Every output pixel covers `total` whole source pixels.
    whole: bool,
}

impl Coverage {
    fn new(src: u32, dst: u32) -> Self {
        let (mut a, mut b) = (src, dst);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let (total, unit) = (src / a, u64::from(dst / a));
        let mut starts = Vec::with_capacity(dst as usize + 1);
        let mut weights = Vec::with_capacity(dst as usize + src as usize);
        for x in 0..u64::from(dst) {
            // Output pixel `x` covers `start..end`, source pixel `i` covers
            // `i * unit..(i + 1) * unit`.
            let (start, end) = (x * u64::from(total), (x + 1) * u64::from(total));
            starts.push(((start / unit) as usize, weights.len()));
            let sources = start / unit..end.div_ceil(unit);
            weights.extend(sources.map(|i| (end.min((i + 1) * unit) - start.max(i * unit)) as u32));
        }
        starts.push((src as usize, weights.len()));
        Coverage {
            starts,
            weights,
            total,
            whole: unit == 1,
        }
    }

    /// Source pixels of output pixel `i`, and their weights.
    fn of(&self, i: usize) -> (usize, &[u32]) {
        let (first, from) = self.starts[i];
        (first, &self.weights[from..self.starts[i + 1].1])
    }
}

/// Average of the source rectangle each output pixel covers.
///
/// An output pixel `(x, y)` owns `[x, x+1) * src_w/dst_w` by
/// `[y, y+1) * src_h/dst_h` in source coordinates. Every source pixel that
/// overlaps that rectangle contributes its value times the overlap area.
/// On a 2x shrink that is exactly the four source pixels, so a checkerboard
/// becomes the mean instead of one of the two colours.
///
/// The overlaps are integers, so the means are exact and an exact half goes
/// up as in OpenCV: `[0, 255]` to 3 pixels has 127.5 in the middle, which is
/// 128. Means of `f32` are not rounded.
fn resize_area<S: Sample, const C: usize>(src: &[S], dst: &mut [S], sizes: Sizes) {
    let columns = Coverage::new(sizes.src.0, sizes.dst.0);
    let rows = Coverage::new(sizes.src.1, sizes.dst.1);
    if u64::from(columns.total) * u64::from(rows.total) <= MAX_U32_WEIGHT {
        average_area::<S, S::NarrowSum, C>(src, dst, &columns, &rows);
    } else {
        average_area::<S, S::WideSum, C>(src, dst, &columns, &rows);
    }
}

fn average_area<S: Sample, T: WindowSum<S>, const C: usize>(
    src: &[S],
    dst: &mut [S],
    columns: &Coverage,
    rows: &Coverage,
) {
    let src_row = columns.starts[columns.starts.len() - 1].0 * C;
    let dst_row = (columns.starts.len() - 1) * C;
    let weight = u64::from(columns.total) * u64::from(rows.total);
    dst.par_chunks_mut(dst_row).enumerate().for_each_init(
        || (vec![T::default(); src_row], vec![T::default(); dst_row]),
        |(sums, areas), (y, out)| {
            let (first, weights) = rows.of(y);
            sums.fill(T::default());
            for (row, &weight) in src[first * src_row..].chunks_exact(src_row).zip(weights) {
                T::accumulate(sums, row, weight);
            }
            let sums = sums.as_chunks::<C>().0;
            let pixels = areas.as_chunks_mut::<C>().0;
            match columns.total as usize {
                2 if columns.whole => sum_groups::<S, T, 2, C>(sums, pixels),
                3 if columns.whole => sum_groups::<S, T, 3, C>(sums, pixels),
                4 if columns.whole => sum_groups::<S, T, 4, C>(sums, pixels),
                _ => {
                    for (x, area) in pixels.iter_mut().enumerate() {
                        let (first, weights) = columns.of(x);
                        *area = [T::default(); C];
                        for (pixel, &weight) in sums[first..].iter().zip(weights) {
                            let weight = <T as From<u32>>::from(weight);
                            for (area, &sum) in area.iter_mut().zip(pixel) {
                                *area += sum * weight;
                            }
                        }
                    }
                }
            }
            T::divide(areas, weight, false, out);
        },
    );
}

/// Each of `areas` is the sum of the next `N` of `pixels`.
fn sum_groups<S, T: WindowSum<S>, const N: usize, const C: usize>(
    pixels: &[[T; C]],
    areas: &mut [[T; C]],
) {
    dispatch!(Level::new(), _simd => {
        for (area, group) in areas.iter_mut().zip(pixels.as_chunks::<N>().0) {
            let mut sum = group[0];
            for pixel in &group[1..] {
                for c in 0..C {
                    sum[c] += pixel[c];
                }
            }
            *area = sum;
        }
    });
}

/// Source index of each output index under OpenCV's `INTER_NEAREST`:
/// `floor(x * (1 / (dst / src)))` in `f64`.
///
/// Compared with cv2 5.1 for every source length up to 255 and 303 output
/// lengths. The rounding decides the ties: `x * src / dst` and the same
/// formula in `f32` pick a neighbour in some of them. Nearest is not
/// half-pixel; only the interpolating modes are.
fn nearest_indices(src: u32, dst: u32) -> impl Iterator<Item = usize> {
    let scale = 1.0 / (f64::from(dst) / f64::from(src));
    (0..dst).map(move |x| ((f64::from(x) * scale) as u32).min(src - 1) as usize)
}

fn resize_nearest<S: Sample, const C: usize>(src: &[S], dst: &mut [S], sizes: Sizes) {
    let columns: Vec<usize> = nearest_indices(sizes.src.0, sizes.dst.0).collect();
    let rows: Vec<usize> = nearest_indices(sizes.src.1, sizes.dst.1).collect();
    let src_row = sizes.src.0 as usize * C;
    dst.par_chunks_mut(columns.len() * C)
        .zip(rows)
        .for_each(|(out, y)| {
            let pixels = src[y * src_row..][..src_row].as_chunks::<C>().0;
            for (out, &x) in out.as_chunks_mut::<C>().0.iter_mut().zip(&columns) {
                *out = pixels[x];
            }
        });
}

pub fn resize_rgb(
    src: &RgbImage,
    width: u32,
    height: u32,
    interpolation: Interpolation,
) -> RgbImage {
    let mut dst = RgbImage::new(width, height);
    resize_cpu(src, &mut dst, interpolation);
    dst
}

/// The source index of the first of `N` neighbouring taps, and their weights.
/// Taps outside the source replicate its edge.
type Taps<const N: usize> = (isize, [f32; N]);

/// Half-pixel source coordinate, `(x + 0.5) * src / dst - 0.5`, the mapping of
/// OpenCV's interpolating modes, as a whole number and the fraction above it.
///
/// The division is one of integers: an `f32` position in column 6000 is off by up
/// to 1/2000 of a pixel, which is 30 units of a 16-bit image.
fn half_pixel(x: u32, src: u32, dst: u32) -> (isize, f32) {
    let (x, src, dst) = (i64::from(x), i64::from(src), i64::from(dst));
    let numerator = (2 * x + 1) * src - dst;
    let fraction = numerator.rem_euclid(2 * dst) as f32 / (2 * dst) as f32;
    (numerator.div_euclid(2 * dst) as isize, fraction)
}

fn linear_taps(x: u32, src: u32, dst: u32) -> Taps<2> {
    let (first, d) = half_pixel(x, src, dst);
    if first < 0 {
        return (0, [1.0, 0.0]);
    }
    (first, [1.0 - d, d])
}

fn cubic_taps(x: u32, src: u32, dst: u32) -> Taps<4> {
    let (first, t) = half_pixel(x, src, dst);
    (first - 1, cubic_weights(t))
}

fn lanczos_taps(x: u32, src: u32, dst: u32) -> Taps<8> {
    let (first, t) = half_pixel(x, src, dst);
    (first - 3, lanczos_weights(t))
}

/// Cubic weights for the taps from 1 before to 2 after, given the fraction (sums
/// to 1).
fn cubic_weights(t: f32) -> [f32; 4] {
    [t + 1.0, t, 1.0 - t, 2.0 - t].map(cubic_kernel)
}

/// Lanczos-4 weights for the taps from 3 before to 4 after, given the fraction
/// (OpenCV's `INTER_LANCZOS4` window), normalized so that they sum to 1.
fn lanczos_weights(t: f32) -> [f32; 8] {
    let weights: [f32; 8] = std::array::from_fn(|i| lanczos_kernel(i as f32 - 3.0 - t));
    let sum: f32 = weights.iter().sum();
    if sum != 0.0 {
        weights.map(|w| w / sum)
    } else {
        weights
    }
}

/// Separable resampling with `N` taps per axis: source rows are resampled to
/// the output width when an output row first needs them, and output rows are
/// weighted sums of those, rounded as OpenCV does for the type.
fn resample<S: Sample, const N: usize, const C: usize>(
    src: &[S],
    dst: &mut [S],
    sizes: Sizes,
    taps: fn(u32, u32, u32) -> Taps<N>,
) {
    let ((src_w, src_h), (dst_w, dst_h)) = (sizes.src, sizes.dst);
    let src_row = src_w as usize * C;
    let row_len = dst_w as usize * C;
    let padding = RowPadding::new(src_w as usize, C, N, N, BorderMode::Replicate);
    // `N` taps from here still end inside the padded row, whatever the
    // rounding of the coordinates.
    let last = src_w as isize + N as isize;
    let mut columns: Vec<(usize, [f32; N])> = (0..dst_w)
        .map(|x| {
            let (first, weights) = taps(x, src_w, dst_w);
            ((first + N as isize).clamp(0, last) as usize, weights)
        })
        .collect();
    // The pixels beyond the row are cut off.
    columns.resize(columns.len().next_multiple_of(LANES), (0, [0.0; N]));
    let cached_len = columns.len() * C;

    // Neighbouring output rows share source rows: each band keeps the last `N`.
    let band_rows = 8 * N;
    dst.par_chunks_mut(row_len * band_rows)
        .enumerate()
        .for_each(|(band, out)| {
            let mut padded = vec![0.0f32; padding.row_len()];
            let mut cache = vec![0.0f32; cached_len * N];
            let mut cached = [None; N];
            let mut sums = vec![0.0f32; row_len];
            for (y, out) in ((band * band_rows) as u32..).zip(out.chunks_mut(row_len)) {
                let (first, weights) = taps(y, src_h, dst_h);
                // `N` neighbours differ modulo `N`, so none evicts another.
                let rows: [usize; N] = std::array::from_fn(|k| {
                    (first + k as isize).clamp(0, src_h as isize - 1) as usize
                });
                for row in rows {
                    if cached[row % N].replace(row) != Some(row) {
                        padding.pad(&src[row * src_row..][..src_row], &mut padded, Rows::to_f32);
                        let out = &mut cache[row % N * cached_len..][..cached_len];
                        resample_row::<N, C>(&padded, &columns, out);
                    }
                }
                let rows = rows.map(|row| &cache[row % N * cached_len..][..row_len]);
                weighted_sum(&mut sums, &rows, &weights);
                S::from_resized(&sums, out);
            }
        });
}

/// Output pixels [`resample_row`] computes together.
const LANES: usize = 8;

/// `columns` holds the first padded pixel of each output pixel, and weights;
/// their number is a multiple of [`LANES`].
#[allow(clippy::needless_range_loop)] // It transposes: every index has two uses.
fn resample_row<const N: usize, const C: usize>(
    padded: &[f32],
    columns: &[(usize, [f32; N])],
    out: &mut [f32],
) {
    let pixels = padded.as_chunks::<C>().0;
    let out = out.as_chunks_mut::<C>().0.as_chunks_mut::<LANES>().0;
    dispatch!(Level::new(), simd => {
        for (out, columns) in out.iter_mut().zip(columns.as_chunks::<LANES>().0) {
            // Tap by tap: its weights, and the values of each channel.
            let mut weights = [[0.0; LANES]; N];
            let mut values = [[[0.0; LANES]; N]; C];
            for i in 0..LANES {
                let (first, taps) = &columns[i];
                let pixels = &pixels[*first..][..N];
                for k in 0..N {
                    weights[k][i] = taps[k];
                    for c in 0..C {
                        values[c][k][i] = pixels[k][c];
                    }
                }
            }
            for c in 0..C {
                let mut sum = f32x8::splat(simd, 0.0);
                for k in 0..N {
                    sum += f32x8::load_array(simd, values[c][k]) * f32x8::load_array(simd, weights[k]);
                }
                let sum = sum.to_array();
                for i in 0..LANES {
                    out[i][c] = sum[i];
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma, Rgb};

    #[test]
    fn kernels_are_normalized_and_interpolating() {
        for f in [0.0f32, 0.25, 0.5, 0.75, 0.999] {
            let c = cubic_weights(f);
            assert_eq!(c.len(), 4);
            assert!((c.iter().sum::<f32>() - 1.0).abs() < 1e-5, "cubic @ {f}");

            let l = lanczos_weights(f);
            assert_eq!(l.len(), 8);
            assert!((l.iter().sum::<f32>() - 1.0).abs() < 1e-5, "lanczos @ {f}");
        }

        // At a sample both kernels collapse onto the sample.
        for (i, &w) in cubic_weights(0.0).iter().enumerate() {
            let expected = if i == 1 { 1.0 } else { 0.0 };
            assert!((w - expected).abs() < 1e-5);
        }
        for (i, &w) in lanczos_weights(0.0).iter().enumerate() {
            let expected = if i == 3 { 1.0 } else { 0.0 };
            assert!((w - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn resize_dispatches_nearest() {
        // 2x1 image: nearest must keep the exact source levels, while the
        // bilinear path mixes them. Previously every variant returned the
        // bilinear result.
        let mut img = GrayImage::new(2, 1);
        img.put_pixel(0, 0, Luma([0]));
        img.put_pixel(1, 0, Luma([255]));

        let nearest = resize(&img, 4, 1, Interpolation::Nearest);
        assert_eq!(nearest.as_raw(), &[0, 0, 255, 255]);

        let linear = resize(&img, 4, 1, Interpolation::Linear);
        assert_ne!(nearest.as_raw(), linear.as_raw());
    }

    #[test]
    fn resize_rgb_dispatches_nearest() {
        let mut img = RgbImage::new(2, 1);
        img.put_pixel(0, 0, Rgb([0, 10, 20]));
        img.put_pixel(1, 0, Rgb([200, 210, 220]));

        let nearest = resize_rgb(&img, 4, 1, Interpolation::Nearest);
        assert_eq!(
            nearest.as_raw().as_slice(),
            &[0, 10, 20, 0, 10, 20, 200, 210, 220, 200, 210, 220]
        );

        let linear = resize_rgb(&img, 4, 1, Interpolation::Linear);
        assert_ne!(nearest.as_raw(), linear.as_raw());
    }

    /// A one-pixel spike must be averaged across the pixels it shares an
    /// output with. Bilinear samples the spike and reports 255.
    #[test]
    fn area_downscale_averages_what_linear_aliases() {
        let mut img = GrayImage::new(3, 1);
        img.put_pixel(0, 0, Luma([0]));
        img.put_pixel(1, 0, Luma([255]));
        img.put_pixel(2, 0, Luma([0]));
        assert_eq!(resize(&img, 1, 1, Interpolation::Area).as_raw(), &[85]);
        assert_eq!(resize(&img, 1, 1, Interpolation::Linear).as_raw(), &[255]);

        let mut block = GrayImage::new(2, 2);
        block.put_pixel(0, 0, Luma([10]));
        block.put_pixel(1, 0, Luma([20]));
        block.put_pixel(0, 1, Luma([30]));
        block.put_pixel(1, 1, Luma([40]));
        assert_eq!(resize(&block, 1, 1, Interpolation::Area).as_raw(), &[25]);
        // A zoom puts each output pixel inside one source pixel.
        assert_eq!(
            resize(&block, 4, 4, Interpolation::Area).as_raw(),
            resize(&block, 4, 4, Interpolation::Nearest).as_raw()
        );

        let mut rgb = RgbImage::new(2, 2);
        rgb.put_pixel(0, 0, Rgb([0, 0, 0]));
        rgb.put_pixel(1, 0, Rgb([10, 20, 30]));
        rgb.put_pixel(0, 1, Rgb([40, 50, 60]));
        rgb.put_pixel(1, 1, Rgb([70, 80, 90]));
        assert_eq!(
            resize_rgb(&rgb, 1, 1, Interpolation::Area).as_raw(),
            &[30, 38, 45]
        );
    }

    /// OpenCV 4.13 `INTER_AREA` area-weights a fractional zoom. The centre
    /// sample is an exact half (127.5) and must round to 128; an f64 weight
    /// that lands an ulp low (`127.49999999999999`) rounds to 127.
    #[test]
    fn area_resize_fractional_upscale_rounds_half_up() {
        let img = GrayImage::from_raw(2, 1, vec![0, 255]).unwrap();
        assert_eq!(
            resize(&img, 3, 1, Interpolation::Area).as_raw(),
            &[0, 128, 255]
        );

        let mut board = GrayImage::new(2, 2);
        board.put_pixel(0, 0, Luma([0]));
        board.put_pixel(1, 0, Luma([255]));
        board.put_pixel(0, 1, Luma([255]));
        board.put_pixel(1, 1, Luma([0]));
        assert_eq!(
            resize(&board, 3, 3, Interpolation::Area).as_raw(),
            &[
                0, 128, 255, //
                128, 128, 128, //
                255, 128, 0,
            ]
        );
    }

    #[test]
    fn cubic_and_lanczos_reproduce_a_linear_ramp() {
        // Both kernels are interpolating, so a ramp resampled with them must
        // stay within the rounding error of the bilinear result.
        let ramp = GrayImage::from_fn(6, 6, |x, _| Luma([(x * 25) as u8]));
        let linear = resize(&ramp, 15, 15, Interpolation::Linear);

        for interp in [Interpolation::Cubic, Interpolation::Lanczos] {
            let out = resize(&ramp, 15, 15, interp);
            assert_eq!(out.dimensions(), (15, 15));
            for (a, b) in out.as_raw().iter().zip(linear.as_raw()) {
                assert!(
                    (*a as i32 - *b as i32).abs() <= 3,
                    "{interp:?} deviates from the ramp: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn single_pixel_source_is_replicated() {
        // Regression: a 1x1 source hit the `src_width <= 0.0` guard and came
        // back as an all-zero (black) image.
        let img = GrayImage::from_pixel(1, 1, Luma([7]));
        for interp in [
            Interpolation::Nearest,
            Interpolation::Linear,
            Interpolation::Cubic,
            Interpolation::Lanczos,
        ] {
            let out = resize(&img, 4, 3, interp);
            assert_eq!(out.dimensions(), (4, 3));
            assert!(
                out.as_raw().iter().all(|&p| p == 7),
                "{interp:?} did not replicate the single sample"
            );
        }

        let rgb = RgbImage::from_pixel(1, 1, Rgb([9, 8, 7]));
        let out_rgb = resize_rgb(&rgb, 3, 3, Interpolation::Linear);
        assert!(out_rgb.pixels().all(|p| p.0 == [9, 8, 7]));
    }

    #[test]
    fn single_row_source_is_replicated_along_that_axis() {
        // A 1xN source has src_height == 0: the destination must reuse the
        // only row instead of returning black.
        let img = GrayImage::from_fn(4, 1, |x, _| Luma([(x * 20) as u8]));
        let up = resize(&img, 4, 3, Interpolation::Linear);
        assert_eq!(up.dimensions(), (4, 3));
        for y in 0..3 {
            assert_eq!(up.get_pixel(3, y)[0], img.get_pixel(3, 0)[0]);
        }
    }

    /// The definition of half-pixel bilinear sampling, one pixel at a time.
    fn reference_resize_linear(src: &GrayImage, width: u32, height: u32) -> GrayImage {
        let mut dst = GrayImage::new(width, height);
        let src_width = src.width() as f32;
        let src_height = src.height() as f32;
        let dst_width = width.max(1) as f32;
        let dst_height = height.max(1) as f32;
        if src.width() == 0 || src.height() == 0 {
            return dst;
        }
        for y in 0..height {
            for x in 0..width {
                let fx = ((x as f32 + 0.5) * src_width / dst_width - 0.5).max(0.0);
                let fy = ((y as f32 + 0.5) * src_height / dst_height - 0.5).max(0.0);
                let x0 = fx as u32;
                let y0 = fy as u32;
                let x1 = (x0 + 1).min(src.width() - 1);
                let y1 = (y0 + 1).min(src.height() - 1);
                let dx = fx - x0 as f32;
                let dy = fy - y0 as f32;
                let v00 = src.get_pixel(x0, y0)[0] as f32;
                let v10 = src.get_pixel(x1, y0)[0] as f32;
                let v01 = src.get_pixel(x0, y1)[0] as f32;
                let v11 = src.get_pixel(x1, y1)[0] as f32;
                let v0 = v00 * (1.0 - dx) + v10 * dx;
                let v1 = v01 * (1.0 - dx) + v11 * dx;
                let v = v0 * (1.0 - dy) + v1 * dy;
                dst.put_pixel(x, y, Luma([(v + 0.5).clamp(0.0, 255.0) as u8]));
            }
        }
        dst
    }

    #[test]
    fn linear_resize_matches_reference() {
        // Deterministic textured source.
        let src = GrayImage::from_fn(37, 29, |x, y| Luma([((x * 7 + y * 13) % 256) as u8]));

        let mut max_diff = 0i32;
        for &(w, h) in &[
            (37u32, 29u32),
            (74, 15),
            (19, 58),
            (64, 64),
            (1, 1),
            (5, 3),
            (100, 7),
        ] {
            let new = resize(&src, w, h, Interpolation::Linear);
            let reference = reference_resize_linear(&src, w, h);
            assert_eq!(new.dimensions(), reference.dimensions());
            for (a, b) in new.as_raw().iter().zip(reference.as_raw()) {
                max_diff = max_diff.max((*a as i32 - *b as i32).abs());
            }
        }
        assert_eq!(
            max_diff, 0,
            "bilinear resize differs from the reference by up to {max_diff}"
        );
    }
}
