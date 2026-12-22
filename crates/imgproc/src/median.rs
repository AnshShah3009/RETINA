//! Median filter, equal to `cv2.medianBlur`.

use crate::Result;
use image::{ImageBuffer, Pixel};
use private::{Filter, Shape};
use rayon::prelude::*;
use wide::{bytemuck::cast, f32x8, i16x8, i32x8, u8x16, u16x8};

/// Channel types [`median_blur`] accepts: `u8`, `u16` and `f32`.
pub trait MedianSample: image::Primitive + Send + Sync + private::Filter {}
impl MedianSample for u8 {}
impl MedianSample for u16 {}
impl MedianSample for f32 {}

/// Replace every channel of every pixel by the median of the `size x size`
/// pixels around it (`cv2.medianBlur`). Removes salt-and-pepper noise and
/// outliers in depth maps while keeping edges.
///
/// Pixels outside the image repeat the nearest edge pixel. The result is the
/// exact median, so it equals OpenCV's byte for byte. Images can have any
/// number of channels, each filtered on its own.
///
/// Sizes 3 and 5 use a sorting network; larger ones, for `u8` only, use the
/// histogram method of Perreault and Hebert (2007), whose time per pixel does
/// not depend on `size`. In `f32` images NaN orders after every number, so it
/// is replaced unless at least half of the neighbourhood is NaN.
///
/// # Errors
///
/// [`cv_core::Error::InvalidInput`] if `size` is even or zero, or larger than
/// 5 for `u16` or `f32` images.
///
/// # Example
///
/// ```
/// use image::{GrayImage, Luma};
///
/// let mut img = GrayImage::from_pixel(8, 8, Luma([90]));
/// img.put_pixel(3, 4, Luma([255]));
/// let clean = cv_imgproc::median_blur(&img, 3)?;
/// assert!(clean.pixels().all(|p| p[0] == 90));
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn median_blur<P>(
    src: &ImageBuffer<P, Vec<P::Subpixel>>,
    size: usize,
) -> Result<ImageBuffer<P, Vec<P::Subpixel>>>
where
    P: Pixel,
    P::Subpixel: MedianSample,
{
    if size.is_multiple_of(2) {
        return Err(cv_core::Error::InvalidInput(format!(
            "median size must be odd, got {size}"
        )));
    }
    if size > P::Subpixel::MAX_SIZE {
        return Err(cv_core::Error::InvalidInput(format!(
            "median size {size} is only supported for u8 images; use 3 or 5"
        )));
    }
    let mut dst = src.clone();
    if size > 1 && src.width() > 0 && src.height() > 0 {
        let shape = Shape {
            width: src.width() as usize,
            height: src.height() as usize,
            channels: usize::from(P::CHANNEL_COUNT),
        };
        P::Subpixel::median(src.as_raw(), &mut dst, shape, size);
    }
    Ok(dst)
}

mod private {
    use super::*;

    /// Size of an interleaved image.
    #[derive(Clone, Copy)]
    pub struct Shape {
        pub width: usize,
        pub height: usize,
        pub channels: usize,
    }

    pub trait Filter: Sized {
        const MAX_SIZE: usize;
        /// `size` is odd and at least 3; the image is not empty.
        fn median(src: &[Self], dst: &mut [Self], shape: Shape, size: usize);
    }

    impl Filter for u8 {
        const MAX_SIZE: usize = usize::MAX;
        fn median(src: &[u8], dst: &mut [u8], shape: Shape, size: usize) {
            match size {
                3 | 5 => network_median::<u8x16>(src, dst, shape, size),
                // The window holds at most 65025 pixels.
                7..=255 => histogram_median::<SmallCounts>(src, dst, shape, size / 2),
                _ => histogram_median::<LargeCounts>(src, dst, shape, size / 2),
            }
        }
    }

    impl Filter for u16 {
        const MAX_SIZE: usize = 5;
        fn median(src: &[u16], dst: &mut [u16], shape: Shape, size: usize) {
            network_median::<U16Lanes>(src, dst, shape, size);
        }
    }

    impl Filter for f32 {
        const MAX_SIZE: usize = 5;
        fn median(src: &[f32], dst: &mut [f32], shape: Shape, size: usize) {
            network_median::<F32Lanes>(src, dst, shape, size);
        }
    }
}

// ---------------------------------------------------------- sorting networks

/// Samples a sorting network handles at once.
trait Lanes: Copy {
    type Sample: Copy + Default + Send + Sync;
    const COUNT: usize;
    /// Reads the first `COUNT` samples.
    fn load(src: &[Self::Sample]) -> Self;
    /// Writes at most `COUNT` samples.
    fn store(self, dst: &mut [Self::Sample]);
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
}

impl Lanes for u8x16 {
    type Sample = u8;
    const COUNT: usize = 16;
    #[inline(always)]
    fn load(src: &[u8]) -> Self {
        u8x16::from(*src.first_chunk::<16>().unwrap())
    }
    #[inline(always)]
    fn store(self, dst: &mut [u8]) {
        store_array(self.to_array(), dst);
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        u8x16::min(self, other)
    }
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        u8x16::max(self, other)
    }
}

/// `u16` samples shifted into the `i16` range, whose minimum and maximum are
/// single instructions on every target.
#[derive(Clone, Copy)]
struct U16Lanes(i16x8);

impl Lanes for U16Lanes {
    type Sample = u16;
    const COUNT: usize = 8;
    #[inline(always)]
    fn load(src: &[u16]) -> Self {
        let v = u16x8::from(*src.first_chunk::<8>().unwrap());
        U16Lanes(cast(v ^ u16x8::splat(0x8000)))
    }
    #[inline(always)]
    fn store(self, dst: &mut [u16]) {
        store_array(
            (cast::<_, u16x8>(self.0) ^ u16x8::splat(0x8000)).to_array(),
            dst,
        );
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        U16Lanes(self.0.min(other.0))
    }
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        U16Lanes(self.0.max(other.0))
    }
}

/// `f32` samples as integers in the order of [`f32::total_cmp`]. NaN then
/// sorts like any other value instead of getting lost in a comparison.
#[derive(Clone, Copy)]
struct F32Lanes(i32x8);

/// Exchange float bits and their order-preserving integers.
#[inline(always)]
fn total_order(bits: i32x8) -> i32x8 {
    bits ^ ((bits >> 31) & i32x8::splat(i32::MAX))
}

impl Lanes for F32Lanes {
    type Sample = f32;
    const COUNT: usize = 8;
    #[inline(always)]
    fn load(src: &[f32]) -> Self {
        let v = f32x8::from(*src.first_chunk::<8>().unwrap());
        F32Lanes(total_order(cast(v)))
    }
    #[inline(always)]
    fn store(self, dst: &mut [f32]) {
        store_array(cast::<_, f32x8>(total_order(self.0)).to_array(), dst);
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        F32Lanes(self.0.min(other.0))
    }
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        F32Lanes(self.0.max(other.0))
    }
}

#[inline(always)]
fn store_array<T: Copy, const N: usize>(v: [T; N], dst: &mut [T]) {
    match dst.first_chunk_mut::<N>() {
        Some(whole) => *whole = v,
        None => dst.copy_from_slice(&v[..dst.len()]),
    }
}

/// Compare-exchange steps on an array of [`Lanes`], written out so that the
/// compiler keeps the values in registers.
macro_rules! exchange {
    ($v:ident $(($a:literal $b:literal))*) => {
        $( ($v[$a], $v[$b]) = ($v[$a].min($v[$b]), $v[$a].max($v[$b])); )*
    };
}

/// Median by the steps of Paeth, Graphics Gems, 1990.
#[rustfmt::skip]
#[inline(always)]
fn median_of_9<L: Lanes>(mut v: [L; 9]) -> L {
    exchange!(v
        (1 2) (4 5) (7 8) (0 1) (3 4) (6 7) (1 2) (4 5) (7 8) (0 3)
        (5 8) (4 7) (3 6) (1 4) (2 5) (4 7) (4 2) (6 4) (4 2)
    );
    v[4]
}

/// Median by the steps of OpenCV's `median_blur.simd.hpp` (Apache-2.0).
#[rustfmt::skip]
#[inline(always)]
fn median_of_25<L: Lanes>(mut v: [L; 25]) -> L {
    exchange!(v
        (1 2) (0 1) (1 2) (4 5) (3 4) (4 5) (0 3) (2 5) (2 3) (1 4)
        (1 2) (3 4) (7 8) (6 7) (7 8) (10 11) (9 10) (10 11) (6 9) (8 11)
        (8 9) (7 10) (7 8) (9 10) (0 6) (4 10) (4 6) (2 8) (2 4) (6 8)
        (1 7) (5 11) (5 7) (3 9) (3 5) (7 9) (1 2) (3 4) (5 6) (7 8)
        (9 10) (13 14) (12 13) (13 14) (16 17) (15 16) (16 17) (12 15) (14 17) (14 15)
        (13 16) (13 14) (15 16) (19 20) (18 19) (19 20) (21 22) (23 24) (21 23) (22 24)
        (22 23) (18 21) (20 23) (20 21) (19 22) (22 24) (19 20) (21 22) (23 24) (12 18)
        (16 22) (16 18) (14 20) (20 24) (14 16) (18 20) (22 24) (13 19) (17 23) (17 19)
        (15 21) (15 17) (19 21) (13 14) (15 16) (17 18) (19 20) (21 22) (23 24) (0 12)
        (8 20) (8 12) (4 16) (16 24) (12 16) (2 14) (10 22) (10 14) (6 18) (6 10)
        (10 12) (1 13) (9 21) (9 13) (5 17) (13 17) (3 15) (11 23) (11 15) (7 19)
        (7 11) (11 13) (11 12)
    );
    v[12]
}

fn network_median<L: Lanes>(src: &[L::Sample], dst: &mut [L::Sample], shape: Shape, size: usize) {
    match size {
        3 => run_network::<L, 3, 9>(src, dst, shape, median_of_9),
        _ => run_network::<L, 5, 25>(src, dst, shape, median_of_25),
    }
}

/// `N` is the kernel side, `N2` its square.
fn run_network<L: Lanes, const N: usize, const N2: usize>(
    src: &[L::Sample],
    dst: &mut [L::Sample],
    shape: Shape,
    median: impl Fn([L; N2]) -> L + Sync,
) {
    let Shape {
        width,
        height,
        channels,
    } = shape;
    let r = N / 2;
    let row_len = width * channels;
    // Rows with the border repeated on both sides, and room for a load that
    // starts at the last sample.
    let stride = row_len + 2 * r * channels + L::COUNT;
    let mut padded = vec![L::Sample::default(); stride * height];
    padded
        .par_chunks_mut(stride)
        .zip(src.par_chunks(row_len))
        .for_each(|(out, row)| {
            for x in 0..width + 2 * r {
                let from = x.saturating_sub(r).min(width - 1) * channels;
                if x >= r && x < r + width {
                    continue;
                }
                out[x * channels..][..channels].copy_from_slice(&row[from..][..channels]);
            }
            out[r * channels..][..row_len].copy_from_slice(row);
        });
    dst.par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(y, out)| {
            let rows: [&[L::Sample]; N] = std::array::from_fn(|k| {
                let y = (y + k).saturating_sub(r).min(height - 1);
                &padded[y * stride..][..stride]
            });
            for (block, out) in out.chunks_mut(L::COUNT).enumerate() {
                let x = block * L::COUNT;
                let window = std::array::from_fn(|k| L::load(&rows[k / N][x + k % N * channels..]));
                median(window).store(out);
            }
        });
}

// ---------------------------------------------------------- histograms

/// Histogram of 16 bins of a column of pixels.
type ColumnCounts = [u16; 16];

/// Histogram of 16 bins of the whole window.
trait WindowCounts: Copy + Send + Sync {
    const ZERO: Self;
    fn add(&mut self, column: &ColumnCounts);
    fn subtract(&mut self, column: &ColumnCounts);
    /// The bin holding the element with `rank` smaller elements, and how many
    /// elements the bins before it hold.
    fn find(&self, rank: u32) -> (usize, u32);
}

/// For windows of up to 65535 pixels.
#[derive(Clone, Copy)]
struct SmallCounts([u16x8; 2]);

/// For any window.
#[derive(Clone, Copy)]
struct LargeCounts([u32; 16]);

#[inline(always)]
fn halves(column: &ColumnCounts) -> [u16x8; 2] {
    let (halves, _) = column.as_chunks::<8>();
    [u16x8::from(halves[0]), u16x8::from(halves[1])]
}

#[inline(always)]
fn find_bin(counts: impl IntoIterator<Item = u32>, rank: u32) -> (usize, u32) {
    let mut below = 0;
    for (bin, count) in counts.into_iter().enumerate() {
        if below + count > rank {
            return (bin, below);
        }
        below += count;
    }
    unreachable!("the window holds more than `rank` pixels")
}

impl WindowCounts for SmallCounts {
    const ZERO: Self = SmallCounts([u16x8::ZERO; 2]);
    #[inline(always)]
    fn add(&mut self, column: &ColumnCounts) {
        let [a, b] = halves(column);
        self.0[0] += a;
        self.0[1] += b;
    }
    #[inline(always)]
    fn subtract(&mut self, column: &ColumnCounts) {
        let [a, b] = halves(column);
        self.0[0] -= a;
        self.0[1] -= b;
    }
    #[inline(always)]
    fn find(&self, rank: u32) -> (usize, u32) {
        let counts = [self.0[0].to_array(), self.0[1].to_array()];
        find_bin(counts.as_flattened().iter().map(|&c| u32::from(c)), rank)
    }
}

impl WindowCounts for LargeCounts {
    const ZERO: Self = LargeCounts([0; 16]);
    fn add(&mut self, column: &ColumnCounts) {
        for (sum, &c) in self.0.iter_mut().zip(column) {
            *sum += u32::from(c);
        }
    }
    fn subtract(&mut self, column: &ColumnCounts) {
        for (sum, &c) in self.0.iter_mut().zip(column) {
            *sum -= u32::from(c);
        }
    }
    fn find(&self, rank: u32) -> (usize, u32) {
        find_bin(self.0, rank)
    }
}

/// Columns of a tile, so that the column histograms (544 bytes each) of the
/// smaller kernels stay in the second-level cache.
const TILE: usize = 512;

/// Median of `u8` images by S. Perreault and P. Hebert, "Median Filtering in
/// Constant Time", IEEE Trans. Image Processing 16(9), 2007.
///
/// Every column keeps a histogram of its `2r + 1` pixels around the current
/// row: 16 coarse bins for the upper half of the byte and 16 fine bins for
/// each. Moving down changes two pixels per column, moving right adds one
/// column histogram to the window and removes another. A fine histogram of the
/// window is only brought up to date when the median falls into its bin.
fn histogram_median<W: WindowCounts>(src: &[u8], dst: &mut [u8], shape: Shape, r: usize) {
    let row_len = shape.width * shape.channels;
    // Every band fills its column histograms once, which costs `2r + 1` rows.
    let band = shape
        .height
        .div_ceil(rayon::current_num_threads())
        .max(2 * r + 1);
    dst.par_chunks_mut(band * row_len)
        .enumerate()
        .for_each(|(i, out)| {
            let mut columns = Columns::default();
            for channel in 0..shape.channels {
                for x0 in (0..shape.width).step_by(TILE) {
                    let plane = Plane {
                        src,
                        shape,
                        channel,
                    };
                    filter_tile::<W>(plane, out, i * band, x0, r, &mut columns);
                }
            }
        });
}

#[derive(Clone, Copy)]
struct Plane<'a> {
    src: &'a [u8],
    shape: Shape,
    channel: usize,
}

/// Histograms of the columns `first..first + count`.
#[derive(Default)]
struct Columns {
    first: usize,
    count: usize,
    coarse: Vec<ColumnCounts>,
    /// `fine[bin * count + column]`.
    fine: Vec<ColumnCounts>,
}

impl Columns {
    fn reset(&mut self, first: usize, count: usize) {
        self.first = first;
        self.count = count;
        self.coarse.clear();
        self.coarse.resize(count, [0; 16]);
        self.fine.clear();
        self.fine.resize(16 * count, [0; 16]);
    }

    /// Count the pixels of a row, `by` 1 to add and `u16::MAX` to remove.
    fn update(&mut self, plane: Plane, y: isize, by: u16) {
        let Shape {
            width,
            height,
            channels,
        } = plane.shape;
        let y = y.clamp(0, height as isize - 1) as usize;
        let row = &plane.src[y * width * channels..][..width * channels];
        let row = row[self.first * channels + plane.channel..]
            .iter()
            .step_by(channels);
        for (column, (&v, coarse)) in row.zip(&mut self.coarse).enumerate() {
            let (high, low) = (usize::from(v >> 4), usize::from(v & 15));
            coarse[high] = coarse[high].wrapping_add(by);
            let fine = &mut self.fine[high * self.count + column][low];
            *fine = fine.wrapping_add(by);
        }
    }
}

/// Filter one channel of the columns from `x0` to the end of the tile, for
/// the rows of `out`, which start at `y0`.
fn filter_tile<W: WindowCounts>(
    plane: Plane,
    out: &mut [u8],
    y0: usize,
    x0: usize,
    r: usize,
    columns: &mut Columns,
) {
    let Shape {
        width, channels, ..
    } = plane.shape;
    let x1 = (x0 + TILE).min(width);
    let first = x0.saturating_sub(r);
    let last = (x1 - 1 + r).min(width - 1);
    columns.reset(first, last - first + 1);
    let (r, y0) = (r as isize, y0 as isize);
    for y in y0 - r..=y0 + r {
        columns.update(plane, y, 1);
    }
    let rank = ((2 * r + 1) * (2 * r + 1) / 2) as u32;
    let column_at = |x: isize| (x.clamp(0, width as isize - 1) as usize) - first;

    for (dy, out) in out.chunks_exact_mut(width * channels).enumerate() {
        if dy > 0 {
            let y = y0 + dy as isize;
            columns.update(plane, y - r - 1, u16::MAX);
            columns.update(plane, y + r, 1);
        }
        let mut coarse = W::ZERO;
        for x in x0 as isize - r..=x0 as isize + r {
            coarse.add(&columns.coarse[column_at(x)]);
        }
        let mut fine = [W::ZERO; 16];
        // Pixel each fine histogram was last brought up to date for.
        let mut valid_at = [isize::MIN; 16];
        let out = out[x0 * channels + plane.channel..].iter_mut();
        for (x, out) in (x0..x1).zip(out.step_by(channels)) {
            let x = x as isize;
            if x > x0 as isize {
                coarse.add(&columns.coarse[column_at(x + r)]);
                coarse.subtract(&columns.coarse[column_at(x - r - 1)]);
            }
            let (high, below) = coarse.find(rank);
            let segment = &columns.fine[high * columns.count..][..columns.count];
            let window = &mut fine[high];
            // Sliding costs two columns a step, starting over `2r + 1`.
            if x.saturating_sub(valid_at[high]) > r {
                *window = W::ZERO;
                for x in x - r..=x + r {
                    window.add(&segment[column_at(x)]);
                }
            } else {
                for x in valid_at[high] + 1..=x {
                    window.add(&segment[column_at(x + r)]);
                    window.subtract(&segment[column_at(x - r - 1)]);
                }
            }
            valid_at[high] = x;
            let (low, _) = window.find(rank - below);
            *out = (high << 4 | low) as u8;
        }
    }
}
