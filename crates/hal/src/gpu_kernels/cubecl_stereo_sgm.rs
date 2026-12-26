//! Semi-global stereo matching in CubeCL.
//!
//! The counterpart of [`stereo_sgm`](mod@crate::gpu_kernels::stereo_sgm), with
//! the same steps and, bit for bit, the disparities of the CPU matcher in
//! cv-calib3d (`SgmMatcher`) before its median and speckle filters:
//!
//! 1. the census of both images, 32 bits for every pixel;
//! 2. the costs of the eight paths, added up: first along the rows, then down
//!    and up the columns and both diagonals;
//! 3. the best disparity of a pixel, its fraction, and whether it is unique;
//! 4. the agreement with the best matches of the right image.
//!
//! A cube follows one line of the image, there and back, and a unit carries
//! four disparities.
//!
//! The sums need two bytes for every pixel and disparity, so the image is
//! matched in parts of whole bands. The matching costs are worked out from the
//! census wherever a path needs them.
//!
//! Most of the time goes into reading and writing the sums: on an RTX 5070 Ti
//! Laptop, `bands_kernel` moves them at about the bandwidth of the memory. Two
//! changes did not help there: plane operations instead of shared memory for
//! what the units exchange, and holding the costs of the way down a band in
//! shared memory, so that the sums are touched once and not twice. Fewer cubes
//! run at a time then, and `bands_kernel` took about 60 % longer.

use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use crate::context::StereoSgmParams;
use crate::gpu_kernels::cubecl_advanced::AdvancedContext;
use crate::gpu_kernels::cubecl_launch::{self as launch, Grid, Kernel};
use crate::gpu_kernels::cubecl_proto as proto;

use proto::{MAX_CUBES_PER_DIM, f32_storage, u32_storage};

/// Memory for the sums, if a single band does not need more.
const BUDGET: u64 = 256 << 20;

/// Most disparities, four to a unit of the largest portable cube.
const MAX_DISPARITIES: u32 = 1024;

/// Edge of the tile of a cube that goes over the image pixel by pixel.
const TILE: u32 = 8;

const BAND: i32 = StereoSgmParams::BAND_ROWS as i32;
const LEAD: i32 = StereoSgmParams::LEAD_ROWS as i32;

/// Above every cost, for disparities outside the range.
const FAR: i32 = 1 << 14;

/// Above every sum.
const NO_SUM: u32 = 0x7fff;

/// Words between the census of the left image and that of the right one. The
/// last unit reads up to three disparities beyond the range, and so may read
/// that far before the right image.
const GAP: i32 = 3;

/// The bits of the disparity of a pixel without a match.
const NAN_BITS: u32 = 0x7fc0_0000;

/// The images, and the part of the left one whose sums are in memory.
#[derive(CubeType, CubeLaunch, Clone, Copy)]
struct Part {
    width: i32,
    height: i32,
    /// The columns that can be compared at every disparity.
    first_column: i32,
    columns: i32,
    /// The first row starts a band.
    first_row: i32,
    rows: i32,
}

/// The disparities, and the penalty for a change by one.
#[derive(CubeType, CubeLaunch, Clone, Copy)]
struct Search {
    count: i32,
    min_disparity: i32,
    p1: i32,
}

mod sgm {
    use super::*;

    type Quad<T> = Vector<T, Const<4>>;
    /// The sums of four disparities, two to a word.
    type Sums = Vector<u32, Const<2>>;

    #[cube]
    fn grey(pixels: &Tensor<u32>, at: i32) -> i32 {
        ((pixels[(at / 4) as usize] >> ((at % 4) as u32 * 8)) & 0xff) as i32
    }

    /// Four numbers in a row.
    #[cube]
    fn count_from(first: i32) -> Quad<i32> {
        let mut quad = Quad::<i32>::empty();
        #[unroll]
        for i in 0..4usize {
            quad.insert(i, first + comptime!(i as i32));
        }
        quad
    }

    #[cube]
    fn lowest<T: Int>(quad: Quad<T>) -> T {
        min(
            min(quad.extract(0usize), quad.extract(1usize)),
            min(quad.extract(2usize), quad.extract(3usize)),
        )
    }

    /// Every second pixel of a 9x7 window: is it darker? Beyond the border the
    /// outermost pixels repeat.
    #[cube]
    fn census(pixels: &Tensor<u32>, x: i32, y: i32, width: i32, height: i32) -> u32 {
        let middle = grey(pixels, y * width + x);
        let mut bits = 0u32;
        for dy in -3i32..4 {
            let row = clamp(y + dy, 0, height - 1) * width;
            for k in 0i32..4 + ((dy + 3) % 2 == 0) as i32 {
                let dx = 2 * k - 4 + (dy + 3) % 2;
                let darker = grey(pixels, row + clamp(x + dx, 0, width - 1)) < middle;
                bits = (bits << 1) | darker as u32;
            }
        }
        bits
    }

    /// The census of both images, with a [`GAP`] between them. Also clears
    /// `winners`.
    #[cube(launch_unchecked)]
    pub fn census_kernel(
        grid: Grid,
        left: &Tensor<u32>,
        right: &Tensor<u32>,
        out: &mut Tensor<u32>,
        winners: &Tensor<Atomic<u32>>,
        width: i32,
        height: i32,
    ) {
        let x = grid.unit_x() as i32;
        let y = grid.unit_y() as i32;
        if x >= width || y >= height {
            terminate!();
        }
        let at = y * width + x;
        out[at as usize] = census(left, x, y, width, height);
        out[(width * height + GAP + at) as usize] = census(right, x, y, width, height);
        winners[at as usize].store(0u32);
    }

    /// Where a path goes: the pixel at position 0, and the step to the next.
    #[derive(CubeType, Clone, Copy)]
    struct Line {
        x: i32,
        y: i32,
        dx: i32,
        dy: i32,
        /// The positions whose costs are added to the sums.
        from: i32,
        to: i32,
    }

    /// Follows a line over the positions `low..high`.
    ///
    /// The units find the costs of their neighbours at the last pixel in
    /// `path`, and the lowest of all in `least`. With `replace` the sums start
    /// here.
    #[cube]
    fn follow(
        pixels: &Tensor<u32>,
        census: &Tensor<u32>,
        jumps: &Tensor<i32>,
        sums: &mut Tensor<Sums>,
        path: &mut Shared<[Quad<i32>]>,
        least: &Shared<[Atomic<i32>]>,
        part: &Part,
        search: &Search,
        line: &Line,
        low: i32,
        high: i32,
        #[comptime] quads: usize,
        #[comptime] backwards: bool,
        #[comptime] replace: bool,
    ) {
        let entries = comptime!(quads + 2);
        let lane = UNIT_POS as usize;
        // Without a pixel before it, the first cost is the matching cost alone.
        let mut same = Quad::<i32>::new(0i32);
        let mut before = 0usize;
        let mut slot = 0usize;
        path[lane + 1] = same;
        if lane == 0 {
            // A step outside the range is never the best.
            #[unroll]
            for i in 0..2usize {
                path[i * entries] = Quad::new(FAR);
                path[i * entries + entries - 1] = Quad::new(FAR);
            }
            least[0].store(0i32);
            least[1].store(i32::MAX);
        }
        sync_cube();

        let d = count_from(lane as i32 * 4);
        let inside = d.less_than(&Quad::new(search.count));
        let right_image = part.width * part.height + GAP - search.min_disparity;
        let mut last_grey = 0i32;
        for i in low..high {
            let t = if comptime!(backwards) {
                high - 1 - (i - low)
            } else {
                i
            };
            let x = line.x + line.dx * t;
            let y = line.y + line.dy * t;
            let pixel = y * part.width + x;
            let level = grey(pixels, pixel);
            let change = select(i == low, 0i32, (level - last_grey).abs());
            last_grey = level;
            let jump = jumps[change as usize];

            let matched = right_image + pixel - lane as i32 * 4;
            let mut right = Quad::<u32>::empty();
            #[unroll]
            for k in 0..4usize {
                right.insert(k, census[(matched - comptime!(k as i32)) as usize]);
            }
            let differing = (Quad::new(census[pixel as usize]) ^ right).count_ones();
            let cost = select_many(inside, Quad::<i32>::cast_from(differing), Quad::new(FAR));

            let mut lower = Quad::<i32>::empty();
            let mut upper = Quad::<i32>::empty();
            lower.insert(0usize, path[before * entries + lane].extract(3usize));
            upper.insert(3usize, path[before * entries + lane + 2].extract(0usize));
            #[unroll]
            for k in 0..3usize {
                lower.insert(k + 1, same.extract(k));
                upper.insert(k, same.extract(k + 1));
            }
            let near = min(same, min(lower, upper) + Quad::new(search.p1));
            same = cost + min(near - Quad::new(least[slot].load()), Quad::new(jump));

            before = 1 - before;
            path[before * entries + lane + 1] = same;
            // The slot after this one is made ready for the next pixel.
            slot = select(slot == 2, 0usize, slot + 1);
            least[slot].fetch_min(lowest(same));
            if lane == 0 {
                least[select(slot == 2, 0usize, slot + 1)].store(i32::MAX);
            }

            if t >= line.from && t < line.to {
                let row = (y - part.first_row) * part.columns;
                let sum = (row + x - part.first_column) as usize * quads + lane;
                // A sum stays below 2^15. What the disparities outside the range
                // carry over only reaches others outside it.
                let mut more = Sums::empty();
                #[unroll]
                for k in 0..2usize {
                    let low = same.extract(2 * k) as u32;
                    let high = same.extract(2 * k + 1) as u32;
                    more.insert(k, low + (high << 16));
                }
                if comptime!(replace) {
                    sums[sum] = more;
                } else {
                    sums[sum] += more;
                }
            }
            sync_cube();
        }
    }

    /// Both paths along a row, a cube for each row. They come first and start
    /// the sums.
    #[cube(launch_unchecked)]
    pub fn rows_kernel(
        grid: Grid,
        pixels: &Tensor<u32>,
        census: &Tensor<u32>,
        jumps: &Tensor<i32>,
        sums: &mut Tensor<Sums>,
        part: Part,
        search: Search,
        #[comptime] quads: usize,
    ) {
        let mut path = Shared::<[Quad<i32>]>::new_slice(comptime!(2 * (quads + 2)));
        let least = Shared::<[Atomic<i32>]>::new_slice(3usize);
        let end = part.columns;
        let line = Line {
            x: part.first_column,
            y: part.first_row + grid.cube_x() as i32,
            dx: 1i32,
            dy: 0i32,
            from: 0i32,
            to: end,
        };
        follow(
            pixels, census, jumps, sums, &mut path, &least, &part, &search, &line, 0i32, end,
            quads, false, true,
        );
        follow(
            pixels, census, jumps, sums, &mut path, &least, &part, &search, &line, 0i32, end,
            quads, true, false,
        );
    }

    /// The path down a line of a band and the one up, a cube for each. A line
    /// moves by `slope` columns from one row to the next.
    #[cube(launch_unchecked)]
    pub fn bands_kernel(
        grid: Grid,
        pixels: &Tensor<u32>,
        census: &Tensor<u32>,
        jumps: &Tensor<i32>,
        sums: &mut Tensor<Sums>,
        part: Part,
        search: Search,
        slope: i32,
        #[comptime] quads: usize,
    ) {
        let mut path = Shared::<[Quad<i32>]>::new_slice(comptime!(2 * (quads + 2)));
        let least = Shared::<[Atomic<i32>]>::new_slice(3usize);
        let top = part.first_row + grid.cube_y() as i32 * BAND;
        let to_bottom = part.height - top;
        let inner = min(BAND, to_bottom);

        // The column in row `top`, and the positions at which the line is inside.
        let mut column = grid.cube_x() as i32;
        let mut valid_from = (-LEAD).runtime();
        let mut valid_to = inner + LEAD;
        if slope > 0 {
            column -= BAND - 1;
            valid_from = -column;
            valid_to = part.columns - column;
        } else if slope < 0 {
            valid_from = column - part.columns + 1;
            valid_to = column + 1;
        }
        let line = Line {
            x: part.first_column + column,
            y: top,
            dx: slope,
            dy: 1i32,
            from: 0i32,
            to: inner,
        };

        let low = max(-min(LEAD, top), valid_from);
        let high = min(inner, valid_to);
        follow(
            pixels, census, jumps, sums, &mut path, &least, &part, &search, &line, low, high,
            quads, false, false,
        );
        let low = max(0, valid_from);
        let high = min(min(inner + LEAD, to_bottom), valid_to);
        follow(
            pixels, census, jumps, sums, &mut path, &least, &part, &search, &line, low, high,
            quads, true, false,
        );
    }

    #[cube]
    fn unpack(sums: Sums) -> Quad<u32> {
        let mut quad = Quad::<u32>::empty();
        #[unroll]
        for k in 0..2usize {
            quad.insert(2 * k, sums.extract(k) & 0xffff);
            quad.insert(2 * k + 1, sums.extract(k) >> 16);
        }
        quad
    }

    #[cube]
    fn sum_of(sums: &Tensor<Sums>, first: usize, d: u32) -> i32 {
        let pair = sums[first + (d / 4) as usize];
        let word = select(d % 4 < 2, pair.extract(0usize), pair.extract(1usize));
        ((word >> (d % 2 * 16)) & 0xffff) as i32
    }

    /// `n / m` as the CPU rounds it, for `0 <= n <= m / 2 < 2^16`. The division
    /// of WGSL may be off by a few units in the last place.
    #[cube]
    fn quotient(n: u32, m: u32) -> f32 {
        let mut bits = 0u32;
        if n != 0 {
            bits = u32::reinterpret(n as f32 / m as f32);
            // bits stands for whole * 2^-scale, with 24 <= scale < 48.
            let whole = (bits & 0x7f_ffff) | 0x80_0000;
            let scale = 150 - (bits >> 23);
            // Small, so it does not matter that both products wrap around.
            let mut rest = (((n << 16) << (scale - 16)) - whole * m) as i32;
            let step = m as i32;
            let half = step / 2;
            while rest > half {
                bits += 1;
                rest -= step;
            }
            while rest < -half {
                bits -= 1;
                rest += step;
            }
        }
        f32::reinterpret(bits)
    }

    /// The best disparity of every pixel, NaN if another one is nearly as good.
    ///
    /// `winners` gets, for every pixel of the right image, the complement of its
    /// lowest sum and of the left column that has it; 0 stands for no match.
    #[cube(launch_unchecked)]
    pub fn select_kernel(
        grid: Grid,
        sums: &Tensor<Sums>,
        winners: &Tensor<Atomic<u32>>,
        disparities: &mut Tensor<u32>,
        part: Part,
        search: Search,
        keep: i32,
        #[comptime] quads: usize,
    ) {
        let column = grid.unit_x() as i32;
        let row = grid.unit_y() as i32;
        if column >= part.columns || row >= part.rows {
            terminate!();
        }
        let first = (row * part.columns + column) as usize * quads;
        let count = Quad::new(search.count);

        // The first of the lowest sums: its sum above, its place below.
        let mut keys = Quad::<u32>::new(u32::MAX);
        for quad in 0..quads {
            let d = count_from(quad as i32 * 4);
            let key = (unpack(sums[first + quad]) << Quad::new(16u32)) | Quad::cast_from(d);
            keys = min(
                keys,
                select_many(d.less_than(&count), key, Quad::new(u32::MAX)),
            );
        }
        let key = lowest(keys);
        let least = (key >> 16) as i32;
        let best = (key & 0xffff) as i32;

        // Another match nearly as good, that is not the neighbour.
        let mut others = Quad::<u32>::new(NO_SUM);
        for quad in 0..quads {
            let d = count_from(quad as i32 * 4);
            let apart = d
                .less_than(&Quad::new(best - 1))
                .or(d.greater_than(&Quad::new(best + 1)))
                .vec_and(d.less_than(&count));
            let sum = unpack(sums[first + quad]);
            others = min(others, select_many(apart, sum, Quad::new(NO_SUM)));
        }
        let rival = lowest(others) as i32;

        let x = part.first_column + column;
        let row = (part.first_row + row) * part.width;
        let d = search.min_disparity + best;
        winners[(row + x - d) as usize].fetch_max(!((key & 0xffff_0000) | x as u32));

        let mut found = NAN_BITS.runtime();
        if rival * keep > least * 100 {
            // Two lines of equal slope, the shape of a cost that counts
            // differences.
            let mut offset = 0.0f32;
            if best > 0 && best + 1 < search.count {
                let a = sum_of(sums, first, best as u32 - 1);
                let c = sum_of(sums, first, best as u32 + 1);
                let steepest = max(a, c) - least;
                if steepest > 0 {
                    offset = quotient(u32::cast_from((a - c).abs()), 2 * steepest as u32);
                    offset = select(a < c, -offset, offset);
                }
            }
            found = u32::reinterpret(d as f32 + offset);
        }
        disparities[(row + x) as usize] = found;
    }

    /// Whether the match at disparity `d` points back.
    #[cube]
    fn agrees(
        winners: &Tensor<Atomic<u32>>,
        row: i32,
        x: i32,
        d: i32,
        width: i32,
        tolerance: u32,
    ) -> bool {
        let matched = x - d;
        let mut agrees = true;
        if matched >= 0 && matched < width {
            let winner = winners[(row + matched) as usize].load();
            if winner != 0 {
                let other = (!winner & 0xffff) as i32 - matched;
                agrees = u32::cast_from((other - d).abs()) <= tolerance;
            }
        }
        agrees
    }

    /// Discards the disparities that the right image does not confirm, and
    /// those of the columns that were not tested.
    #[cube(launch_unchecked)]
    pub fn check_kernel(
        grid: Grid,
        winners: &Tensor<Atomic<u32>>,
        disparities: &mut Tensor<u32>,
        part: Part,
        tolerance: u32,
    ) {
        let x = grid.unit_x() as i32;
        let row = grid.unit_y() as i32;
        if x >= part.width || row >= part.rows {
            terminate!();
        }
        let row = (part.first_row + row) * part.width;
        let at = (row + x) as usize;
        if x < part.first_column || x >= part.first_column + part.columns {
            disparities[at] = NAN_BITS;
            terminate!();
        }
        let bits = disparities[at];
        if bits != NAN_BITS {
            // Both whole pixels around the match must point back.
            let d = f32::reinterpret(bits);
            let below = agrees(winners, row, x, d.floor() as i32, part.width, tolerance);
            let above = agrees(winners, row, x, d.ceil() as i32, part.width, tolerance);
            if !below && !above {
                disparities[at] = NAN_BITS;
            }
        }
    }
}

/// `[height, width]` grey levels on the device, for [`stereo_sgm`].
///
/// ```no_run
/// use cv_hal::context::StereoSgmParams;
/// use cv_hal::gpu_kernels::cubecl_advanced::AdvancedContext;
/// use cv_hal::gpu_kernels::cubecl_proto as proto;
/// use cv_hal::gpu_kernels::cubecl_stereo_sgm::{gray_image, stereo_sgm};
///
/// # fn main() -> cv_hal::Result<()> {
/// let ctx = AdvancedContext::from_device(&proto::default_device()?);
/// let image = gray_image(ctx.client(), &[127; 640 * 480], 480, 640)?;
/// let params = StereoSgmParams {
///     min_disparity: 0,
///     max_disparity: 63,
///     p1: 12,
///     p2: 60,
///     uniqueness_ratio: 5,
///     max_left_right_difference: Some(1),
/// };
/// let map = stereo_sgm(&ctx, &image, &image, &params)?;
/// let disparities = proto::tensor_to_slice(ctx.client(), &map)?;
/// # Ok(())
/// # }
/// ```
pub fn gray_image(
    client: &Client,
    pixels: &[u8],
    height: usize,
    width: usize,
) -> crate::Result<TensorHandle> {
    if height.checked_mul(width) != Some(pixels.len()) {
        return Err(crate::Error::InvalidInput(format!(
            "gray_image: {height}x{width} pixels expected, got {}",
            pixels.len()
        )));
    }
    // The kernels read whole words.
    let mut bytes = Vec::with_capacity(pixels.len().next_multiple_of(4));
    bytes.extend_from_slice(pixels);
    bytes.resize(pixels.len().next_multiple_of(4), 0);
    let handle = client.create(Bytes::from_bytes_vec(bytes));
    Ok(TensorHandle::new_contiguous(
        vec![height, width],
        handle,
        u8_storage(),
    ))
}

fn u8_storage() -> ElemType {
    ElemType::UInt(cubecl::ir::UIntKind::U8)
}

/// Height and width of an image as [`gray_image`] makes it.
fn expect_image(tensor: &TensorHandle, what: &str) -> crate::Result<(usize, usize)> {
    let (shape, strides) = (tensor.shape(), tensor.strides());
    if tensor.dtype != u8_storage() || shape.len() != 2 {
        return Err(crate::Error::InvalidInput(format!(
            "stereo_sgm: the {what} image must be [height, width] and u8, got {shape:?} and {:?}",
            tensor.dtype
        )));
    }
    let (height, width) = (shape[0], shape[1]);
    let words = (height * width).div_ceil(4) as u64;
    let packed = (height <= 1 || strides[0] == width) && (width <= 1 || strides[1] == 1);
    if !packed || tensor.handle.size() < 4 * words {
        return Err(crate::Error::InvalidInput(format!(
            "stereo_sgm: the {what} image must be packed, and padded to whole words"
        )));
    }
    Ok((height, width))
}

/// The disparities of the left image of a rectified pair, NaN where there is no
/// trusted match: `[height, width]` and `f32`.
///
/// * `left`, `right`: images from [`gray_image`]
///
/// As [`crate::context::ComputeContext::stereo_sgm`], with the same bits as the
/// hand-written shader and the CPU matcher.
///
/// # Errors
///
/// `InvalidInput` for images that differ in size or penalties out of range,
/// `NotSupported` for more than 1024 disparities or too long an image, and
/// `MemoryError` for a buffer beyond the limits of the device.
pub fn stereo_sgm(
    ctx: &AdvancedContext,
    left: &TensorHandle,
    right: &TensorHandle,
    params: &StereoSgmParams,
) -> crate::Result<TensorHandle> {
    params.validate()?;
    let client = ctx.client();
    let (height, width) = expect_image(left, "left")?;
    if expect_image(right, "right")? != (height, width) {
        return Err(crate::Error::InvalidInput(format!(
            "stereo_sgm: the images {:?} and {:?} differ in size",
            left.shape(),
            right.shape()
        )));
    }
    if height * width == 0 {
        return Ok(proto::empty(client, vec![height, width], f32_storage()));
    }
    match Plan::new(client, params, height, width)? {
        Some(plan) => Ok(plan.run(client, left, right)),
        // No column can be matched.
        None => {
            let nothing = vec![f32::NAN; height * width];
            proto::tensor_from_slice(client, &nothing, vec![height, width])
        }
    }
}

/// What fits the device, for images with something to match.
struct Plan {
    height: usize,
    width: usize,
    columns: std::ops::Range<usize>,
    count: u32,
    params: StereoSgmParams,
    /// Units along the disparities, each with four of them.
    quads: usize,
    /// Rows that are summed together, a multiple of a band.
    rows_at_once: usize,
}

impl Plan {
    fn new(
        client: &Client,
        params: &StereoSgmParams,
        height: usize,
        width: usize,
    ) -> crate::Result<Option<Self>> {
        let columns = params.testable_columns(width);
        let Some(count) = params.num_disparities().filter(|_| !columns.is_empty()) else {
            return Ok(None);
        };
        // The lines of a band and the tiles of an image must fit a launch, and
        // a column 16 bits.
        let hardware = &client.properties().hardware;
        let most = MAX_CUBES_PER_DIM as usize;
        let lanes = hardware.max_units_per_cube.min(hardware.max_cube_dim.0);
        if count > MAX_DISPARITIES.min(lanes.saturating_mul(4))
            || width + StereoSgmParams::BAND_ROWS > most
            || height.div_ceil(TILE as usize) > most
        {
            return Err(crate::Error::NotSupported(format!(
                "stereo_sgm: {width} x {height} pixels and {count} disparities"
            )));
        }
        let quads = count.div_ceil(4);
        let largest = client.properties().memory.max_page_size;
        let band_bytes = (StereoSgmParams::BAND_ROWS * columns.len()) as u64 * u64::from(quads) * 8;
        // The census of both images, and the sums of a band.
        let needed = (8 * (width * height + GAP as usize) as u64).max(band_bytes);
        if needed > largest || i32::try_from(2 * width * height + GAP as usize).is_err() {
            return Err(crate::Error::MemoryError(format!(
                "stereo_sgm: {width} x {height} pixels and {count} disparities need a \
                 buffer of {needed} bytes"
            )));
        }
        let bands = (BUDGET.min(largest) / band_bytes).max(1) as usize;
        let band = StereoSgmParams::BAND_ROWS;
        Ok(Some(Self {
            height,
            width,
            columns,
            count,
            params: *params,
            quads: quads as usize,
            rows_at_once: (bands * band).min(most / band * band).min(height),
        }))
    }

    fn run(&self, client: &Client, left: &TensorHandle, right: &TensorHandle) -> TensorHandle {
        let pixels = self.height * self.width;
        let (width, height) = (self.width as i32, self.height as i32);
        let quads = self.quads;
        let words = |len: usize| proto::empty(client, vec![len], u32_storage());
        // Bound as words, whatever they stand for.
        let as_words = |tensor: &TensorHandle, len: usize| {
            TensorHandle::new_contiguous(vec![len], tensor.handle.clone(), u32_storage())
        };
        let [left, right] = [left, right].map(|image| as_words(image, pixels.div_ceil(4)));
        let output = proto::empty(client, vec![self.height, self.width], f32_storage());
        let disparities = as_words(&output, pixels);
        let census = words(2 * pixels + GAP as usize);
        let winners = words(pixels);
        let sums = words(self.rows_at_once * self.columns.len() * quads * 2);
        let jumps = self.params.jumps().map(i32::from);
        let jumps = TensorHandle::new_contiguous(
            vec![jumps.len()],
            client.create(Bytes::from_elems(jumps.to_vec())),
            ElemType::Int(cubecl::ir::IntKind::I32),
        );
        let search = || {
            SearchLaunch::new(
                self.count as i32,
                self.params.min_disparity,
                self.params.p1 as i32,
            )
        };
        let tiles = |columns: usize, rows: usize| {
            let [x, y] = [columns, rows].map(|n| (n as u32).div_ceil(TILE));
            CubeCount::new_2d(x, y)
        };
        let tile = CubeDim::new_2d(TILE, TILE);
        let line = CubeDim::new_1d(quads as u32);
        let variant = quads as u64;

        launch::run(
            client,
            Kernel::new("sgm::census_kernel"),
            1,
            tiles(self.width, self.height),
            |cubes, grid| unsafe {
                sgm::census_kernel::launch_unchecked(
                    client,
                    cubes,
                    tile,
                    grid,
                    left.clone().into_arg(),
                    right.clone().into_arg(),
                    census.clone().into_arg(),
                    winners.clone().into_arg(),
                    width,
                    height,
                )
            },
        );

        for first_row in (0..self.height).step_by(self.rows_at_once) {
            let rows = self.rows_at_once.min(self.height - first_row);
            let part = || {
                PartLaunch::new(
                    width,
                    height,
                    self.columns.start as i32,
                    self.columns.len() as i32,
                    first_row as i32,
                    rows as i32,
                )
            };
            launch::run(
                client,
                Kernel::new("sgm::rows_kernel").variant(variant),
                2 * self.columns.len(),
                CubeCount::new_1d(rows as u32),
                |cubes, grid| unsafe {
                    sgm::rows_kernel::launch_unchecked(
                        client,
                        cubes,
                        line,
                        grid,
                        left.clone().into_arg(),
                        census.clone().into_arg(),
                        jumps.clone().into_arg(),
                        sums.clone().into_arg(),
                        part(),
                        search(),
                        quads,
                    )
                },
            );
            for slope in [0i32, 1, -1] {
                // A sloping line can enter at any row of the band.
                let entries = slope.unsigned_abs() as usize * (StereoSgmParams::BAND_ROWS - 1);
                let bands = rows.div_ceil(StereoSgmParams::BAND_ROWS);
                launch::run(
                    client,
                    Kernel::new("sgm::bands_kernel").variant(variant),
                    2 * (BAND + LEAD) as usize,
                    CubeCount::new_2d((self.columns.len() + entries) as u32, bands as u32),
                    |cubes, grid| unsafe {
                        sgm::bands_kernel::launch_unchecked(
                            client,
                            cubes,
                            line,
                            grid,
                            left.clone().into_arg(),
                            census.clone().into_arg(),
                            jumps.clone().into_arg(),
                            sums.clone().into_arg(),
                            part(),
                            search(),
                            slope,
                            quads,
                        )
                    },
                );
            }
            launch::run(
                client,
                Kernel::new("sgm::select_kernel").variant(variant),
                quads,
                tiles(self.columns.len(), rows),
                |cubes, grid| unsafe {
                    sgm::select_kernel::launch_unchecked(
                        client,
                        cubes,
                        tile,
                        grid,
                        sums.clone().into_arg(),
                        winners.clone().into_arg(),
                        disparities.clone().into_arg(),
                        part(),
                        search(),
                        self.params.kept_percent(),
                        quads,
                    )
                },
            );
            launch::run(
                client,
                Kernel::new("sgm::check_kernel"),
                1,
                tiles(self.width, rows),
                |cubes, grid| unsafe {
                    sgm::check_kernel::launch_unchecked(
                        client,
                        cubes,
                        tile,
                        grid,
                        winners.clone().into_arg(),
                        disparities.clone().into_arg(),
                        part(),
                        // A difference of `u32::MAX` never occurs.
                        self.params.max_left_right_difference.unwrap_or(u32::MAX),
                    )
                },
            );
        }
        output
    }
}
