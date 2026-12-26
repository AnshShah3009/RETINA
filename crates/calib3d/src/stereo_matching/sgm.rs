//! Semi-global matching (Hirschmüller, 2008).
//!
//! The cost of a match is the number of bits in which the census transforms of
//! the two pixels differ. A census compares a pixel with its neighbours, so a
//! difference in brightness or contrast between the cameras does not matter.
//! Eight paths carry the costs across the image; then come the checks that
//! `cv2.StereoSGBM` also makes: a unique minimum, agreement between the two
//! images, and no small islands.

use super::{DisparityMap, StereoMatcher, StereoMatcherCtx};
use crate::Result;
use cv_core::{CpuTensor, Error, TensorShape};
use cv_hal::GpuTensor;
use cv_hal::compute::ComputeDevice;
use cv_hal::context::{ComputeContext, StereoSgmParams};
use cv_hal::gpu::GpuContext;
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};
use cv_runtime::orchestrator::RuntimeRunner;
use image::GrayImage;
use rayon::prelude::*;
use std::sync::Mutex;

/// Rows whose costs are held in memory together. A constant, so the result
/// does not depend on the number of threads.
const BAND: usize = StereoSgmParams::BAND_ROWS;
/// Rows beyond a band in which the vertical and diagonal paths settle.
const LEAD: usize = StereoSgmParams::LEAD_ROWS;
/// Memory for the cost volumes of the bands that run at the same time.
const BUDGET: usize = 512 << 20;
/// Pixels times disparities from which on a GPU is faster than the CPU. At this
/// size it took 2 ms, transfers included, and four threads took 8 ms.
const WORTH_THE_GPU: u64 = 4_000_000;

/// Semi-global stereo matcher for rectified images.
///
/// A pixel without a trusted match is NaN in the result. That includes the
/// columns next to the border that cannot be compared at every disparity of
/// the range, as in OpenCV: the first `max_disparity` columns, and with a
/// negative range the last `-min_disparity`.
///
/// If the runner is a GPU, that finds the disparities of all but small images.
/// The filters run on the CPU, and the result has the same bits on either.
#[derive(Debug, Clone, PartialEq)]
pub struct SgmMatcher {
    pub min_disparity: i32,
    /// The last disparity that is tried.
    pub max_disparity: i32,
    /// Penalty for a change by one between neighbours, in differing census
    /// bits (a pixel has 32).
    pub p1: u32,
    /// Penalty for a larger change, at least `p1` and at most 4000. An edge in
    /// the left image lowers it, down to `p1`.
    pub p2: u32,
    /// By how many percent the second-best match must be worse than the best.
    pub uniqueness_ratio: u32,
    /// Largest allowed difference between the disparities found from the left
    /// and from the right image. `None` skips this check.
    pub max_left_right_difference: Option<u32>,
    /// Islands of at most this many pixels are removed; 0 keeps them.
    pub speckle_size: usize,
    /// Largest step in disparity between the pixels of one island.
    pub speckle_range: f32,
}

impl Default for SgmMatcher {
    fn default() -> Self {
        Self {
            min_disparity: 0,
            max_disparity: 64,
            p1: 12,
            p2: 60,
            uniqueness_ratio: 5,
            max_left_right_difference: Some(1),
            speckle_size: 100,
            speckle_range: 1.0,
        }
    }
}

impl StereoMatcher for SgmMatcher {
    fn compute(&self, left: &GrayImage, right: &GrayImage) -> Result<DisparityMap> {
        let runner = cv_runtime::best_runner()
            .map(|(r, _)| r)
            .unwrap_or_else(|_| RuntimeRunner::Sync(cv_hal::DeviceId(0)));
        self.compute_ctx(left, right, &runner)
    }
}

impl StereoMatcherCtx for SgmMatcher {
    fn compute_ctx(
        &self,
        left: &GrayImage,
        right: &GrayImage,
        group: &RuntimeRunner,
    ) -> Result<DisparityMap> {
        if left.dimensions() != right.dimensions() {
            return Err(Error::DimensionMismatch(
                "Left and right images must have the same dimensions".to_string(),
            ));
        }
        let params = self.params();
        params.validate().map_err(|e| match e {
            cv_hal::Error::InvalidInput(what) => Error::InvalidInput(what),
            e => Error::InvalidInput(e.to_string()),
        })?;
        let mut map = DisparityMap::new(
            left.width(),
            left.height(),
            self.min_disparity,
            self.max_disparity,
        );
        let columns = params.testable_columns(left.width() as usize);
        if self.max_disparity < self.min_disparity || columns.is_empty() || left.height() == 0 {
            return Ok(map);
        }
        let volume = columns.len() as u64
            * u64::from(left.height())
            * u64::from(params.num_disparities().unwrap_or(0));
        let on_gpu = match group.device() {
            Ok(ComputeDevice::Gpu(gpu)) if volume >= WORTH_THE_GPU => {
                match_on_gpu(gpu, &params, left, right).ok()
            }
            _ => None,
        };
        group.run(|| {
            match on_gpu {
                Some(data) => map.data = data,
                None => Matching::new(self, left, right, columns).run(&mut map.data),
            }
            median3(&mut map);
            super::filter_speckles(&mut map, self.speckle_size, self.speckle_range);
        });
        Ok(map)
    }
}

impl SgmMatcher {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_disparity_range(mut self, min: i32, max: i32) -> Self {
        self.min_disparity = min;
        self.max_disparity = max;
        self
    }

    pub fn with_penalties(mut self, p1: u32, p2: u32) -> Self {
        self.p1 = p1;
        self.p2 = p2;
        self
    }

    fn params(&self) -> StereoSgmParams {
        StereoSgmParams {
            min_disparity: self.min_disparity,
            max_disparity: self.max_disparity,
            p1: self.p1,
            p2: self.p2,
            uniqueness_ratio: self.uniqueness_ratio,
            max_left_right_difference: self.max_left_right_difference,
        }
    }
}

/// What [`Matching::run`] writes, from a GPU.
fn match_on_gpu(
    gpu: &GpuContext,
    params: &StereoSgmParams,
    left: &GrayImage,
    right: &GrayImage,
) -> cv_hal::Result<Vec<f32>> {
    let upload = |image: &GrayImage| {
        let shape = TensorShape::new(1, image.height() as usize, image.width() as usize);
        CpuTensor::from_vec(image.as_raw().clone(), shape)?.to_gpu_ctx(gpu)
    };
    let map: GpuTensor<f32> = gpu.stereo_sgm(&upload(left)?, &upload(right)?, params)?;
    Ok(map.to_cpu_ctx(gpu)?.as_slice()?.to_vec())
}

/// One pair of images with everything that the bands share.
struct Matching<'a> {
    options: &'a SgmMatcher,
    left: &'a GrayImage,
    columns: std::ops::Range<usize>,
    /// Number of disparities.
    count: usize,
    census_left: Vec<u32>,
    /// Every row back to front, so rising disparities lie side by side.
    census_right: Vec<u32>,
    /// `p2` by the difference in brightness between neighbours on a path.
    p2: [i16; 256],
}

/// The costs of the paths at one row, `count + 2` for every column: the first
/// and the last stay at [`FAR`], so a step outside the range is never the best.
struct Paths {
    costs: Vec<i16>,
    /// The smallest cost of every column.
    least: Vec<i16>,
}

/// What a thread needs to match a band.
struct Buffers {
    /// Matching costs and sums over the paths of the rows of the band.
    costs: Vec<u8>,
    sums: Vec<i16>,
    /// The same for one row outside it, where the sums do not matter.
    spare: (Vec<u8>, Vec<i16>),
    /// The paths from the row above or below.
    paths: [Paths; 3],
    winners: Winners,
}

impl Buffers {
    fn new(matching: &Matching) -> Self {
        let (columns, count) = (matching.columns.len(), matching.count);
        let row = columns * count;
        let paths = || Paths::new(columns, count);
        Self {
            costs: vec![0; BAND * row],
            sums: vec![0; BAND * row],
            spare: (vec![0; row], vec![0; row]),
            paths: [paths(), paths(), paths()],
            winners: Winners::new(matching.left.width() as usize),
        }
    }
}

const FAR: i16 = 1 << 14;

impl Paths {
    fn new(columns: usize, count: usize) -> Self {
        Self {
            costs: vec![FAR; columns * (count + 2)],
            least: vec![0; columns],
        }
    }
}

impl<'a> Matching<'a> {
    fn new(
        options: &'a SgmMatcher,
        left: &'a GrayImage,
        right: &GrayImage,
        columns: std::ops::Range<usize>,
    ) -> Self {
        let mut census_right = census(right);
        census_right
            .par_chunks_mut(right.width() as usize)
            .for_each(|row| row.reverse());
        Self {
            options,
            left,
            columns,
            count: (options.max_disparity - options.min_disparity) as usize + 1,
            census_left: census(left),
            census_right,
            p2: options.params().jumps(),
        }
    }

    fn run(&self, out: &mut [f32]) {
        let width = self.left.width() as usize;
        let volume = BAND * self.columns.len() * self.count * 3;
        let together = (BUDGET / volume).max(1);
        // Fresh memory is expensive when many threads ask for it, so the bands
        // hand theirs on.
        let spare = Mutex::new(Vec::new());
        for (part, rows) in out.chunks_mut(together * BAND * width).enumerate() {
            rows.par_chunks_mut(BAND * width)
                .enumerate()
                .for_each(|(i, rows)| {
                    let taken = spare.lock().ok().and_then(|mut spare| spare.pop());
                    let mut buffers = taken.unwrap_or_else(|| Buffers::new(self));
                    self.band((part * together + i) * BAND, rows, &mut buffers);
                    if let Ok(mut spare) = spare.lock() {
                        spare.push(buffers);
                    }
                });
        }
    }

    /// The matching costs of row `y`: for every column all disparities.
    fn costs(&self, y: usize, out: &mut [u8]) {
        let width = self.left.width() as usize;
        let left = &self.census_left[y * width..][..width];
        let right = &self.census_right[y * width..][..width];
        for (x, out) in self.columns.clone().zip(out.chunks_exact_mut(self.count)) {
            // Column `x - d` of the right image, for the smallest `d`.
            let first = (width - 1 - x) as i64 + i64::from(self.options.min_disparity);
            let candidates = &right[first as usize..][..self.count];
            for (out, candidate) in out.iter_mut().zip(candidates) {
                *out = (left[x] ^ candidate).count_ones() as u8;
            }
        }
    }

    /// Matches the rows of `out`, of which the first is `y0`.
    fn band(&self, y0: usize, out: &mut [f32], buffers: &mut Buffers) {
        let width = self.left.width() as usize;
        let height = self.left.height() as usize;
        let y1 = y0 + out.len() / width;
        let row = self.columns.len() * self.count;
        let Buffers {
            costs,
            sums,
            spare,
            paths,
            winners,
        } = buffers;
        sums.fill(0);

        // Down, with both paths along the row.
        let start = y0.saturating_sub(LEAD);
        for y in start..y1 {
            let (costs, sums) = if y < y0 {
                spare.1.fill(0);
                (&mut spare.0[..], &mut spare.1[..])
            } else {
                let at = (y - y0) * row;
                (&mut costs[at..][..row], &mut sums[at..][..row])
            };
            self.costs(y, costs);
            let above = (y > start).then(|| y - 1);
            self.across(y, above, costs, paths, sums);
            if y >= y0 {
                self.along(y, costs, sums);
            }
        }

        // Up; a row is complete once these three paths have passed it.
        let end = (y1 + LEAD).min(height);
        for y in (y0..end).rev() {
            let below = (y + 1 < end).then(|| y + 1);
            if y >= y1 {
                self.costs(y, &mut spare.0);
                spare.1.fill(0);
                let (costs, sums) = (&spare.0, &mut spare.1);
                self.across(y, below, costs, paths, sums);
            } else {
                let at = (y - y0) * row;
                let sums = &mut sums[at..][..row];
                self.across(y, below, &costs[at..][..row], paths, sums);
                self.select(sums, winners, &mut out[(y - y0) * width..][..width]);
            }
        }
    }

    /// Carries the three paths that come from the row `from` on to row `y`.
    ///
    /// A path is overwritten in place: the ones from the left go through the
    /// columns backwards, so what they need is still there.
    fn across(
        &self,
        y: usize,
        from: Option<usize>,
        costs: &[u8],
        paths: &mut [Paths; 3],
        sums: &mut [i16],
    ) {
        let width = self.left.width() as usize;
        let row = |y: usize| &self.left.as_raw()[y * width..][..width][self.columns.clone()];
        let (count, n) = (self.count, self.count + 2);
        let pixels = row(y);
        let columns = pixels.len();
        let mut same = vec![FAR; n];
        for (path, Paths { costs: all, least }) in paths.iter_mut().enumerate() {
            for i in 0..columns {
                let x = if path == 0 { columns - 1 - i } else { i };
                let costs = &costs[x * count..][..count];
                let sums = &mut sums[x * count..][..count];
                // From the left, straight, from the right.
                let source = (x + path).checked_sub(1).filter(|&s| s < columns);
                let Some((from, source)) = from.zip(source) else {
                    least[x] = begin(costs, &mut all[x * n..][..n], sums);
                    continue;
                };
                let step = pixels[x].abs_diff(row(from)[source]);
                let first = x.min(source) * n;
                let (before, out) = match path {
                    0 => all[first..][..2 * n].split_at_mut(n),
                    1 => {
                        let out = &mut all[first..][..n];
                        same.copy_from_slice(out);
                        (&mut same[..], out)
                    }
                    _ => {
                        let (out, before) = all[first..][..2 * n].split_at_mut(n);
                        (before, out)
                    }
                };
                least[x] = self.extend((before, least[source]), step, costs, out, sums);
            }
        }
    }

    /// The two paths along row `y`.
    fn along(&self, y: usize, costs: &[u8], sums: &mut [i16]) {
        let width = self.left.width() as usize;
        let pixels = &self.left.as_raw()[y * width..][..width][self.columns.clone()];
        let (count, columns) = (self.count, pixels.len());
        let mut before = vec![FAR; count + 2];
        let mut now = before.clone();
        for backwards in [false, true] {
            let mut last = None;
            for i in 0..columns {
                let x = if backwards { columns - 1 - i } else { i };
                let costs = &costs[x * count..][..count];
                let sums = &mut sums[x * count..][..count];
                let least = match last {
                    Some((source, least)) => {
                        let step = pixels[x].abs_diff(pixels[source]);
                        self.extend((&before, least), step, costs, &mut now, sums)
                    }
                    None => begin(costs, &mut now, sums),
                };
                last = Some((x, least));
                std::mem::swap(&mut before, &mut now);
            }
        }
    }

    /// Carries a path on by one pixel and adds it to the sums. Returns its
    /// smallest cost.
    #[inline(always)]
    fn extend(
        &self,
        (before, least): (&[i16], i16),
        step: u8,
        costs: &[u8],
        out: &mut [i16],
        sums: &mut [i16],
    ) -> i16 {
        let n = costs.len();
        let (p1, jump) = (self.options.p1 as i16, self.p2[usize::from(step)]);
        let (lower, same, upper) = (&before[..n], &before[1..][..n], &before[2..][..n]);
        let (out, sums) = (&mut out[1..][..n], &mut sums[..n]);
        let mut smallest = i16::MAX;
        for i in 0..n {
            let change = lower[i].min(upper[i]) + p1;
            let best = (same[i] - least).min(change - least).min(jump);
            let cost = i16::from(costs[i]) + best;
            out[i] = cost;
            sums[i] += cost;
            smallest = smallest.min(cost);
        }
        smallest
    }

    /// Picks the disparities of one row from the sums over all paths.
    fn select(&self, sums: &[i16], winners: &mut Winners, out: &mut [f32]) {
        let min = self.options.min_disparity;
        let keep = self.options.params().kept_percent();
        winners.cost.fill(i16::MAX);
        for (x, sums) in self.columns.clone().zip(sums.chunks_exact(self.count)) {
            let least = smallest(sums);
            let best = position(sums, least);
            let d = min + best as i32;

            let matched = (x as i32 - d) as usize;
            if least < winners.cost[matched] {
                winners.cost[matched] = least;
                winners.disparity[matched] = d;
            }

            // Another match nearly as good, that is not the neighbour.
            let limit = i32::from(least) * 100;
            let rivals = |part: &[i16]| i32::from(smallest(part)) * keep <= limit;
            out[x] = if rivals(&sums[..best.saturating_sub(1)])
                || rivals(sums.get(best + 2..).unwrap_or(&[]))
            {
                f32::NAN
            } else {
                d as f32 + offset(sums, best)
            };
        }
        let Some(tolerance) = self.options.max_left_right_difference else {
            return;
        };
        for x in self.columns.clone() {
            // Both whole pixels around the match must point back.
            let (low, high) = (out[x].floor(), out[x].ceil());
            let agrees = |d: f32| {
                let matched = x as i32 - d as i32;
                winners.cost.get(matched as usize).is_none_or(|&cost| {
                    cost == i16::MAX
                        || (winners.disparity[matched as usize] - d as i32).unsigned_abs()
                            <= tolerance
                })
            };
            if !out[x].is_nan() && !agrees(low) && !agrees(high) {
                out[x] = f32::NAN;
            }
        }
    }
}

/// The best match of every column of the right image.
struct Winners {
    cost: Vec<i16>,
    disparity: Vec<i32>,
}

impl Winners {
    fn new(width: usize) -> Self {
        Self {
            cost: vec![i16::MAX; width],
            disparity: vec![0; width],
        }
    }
}

fn smallest(sums: &[i16]) -> i16 {
    sums.iter().fold(i16::MAX, |a, &b| a.min(b))
}

/// The first place of `value`, which is in `sums`.
fn position(sums: &[i16], value: i16) -> usize {
    const N: usize = 16;
    let part = sums
        .chunks(N)
        .position(|part| part.iter().fold(false, |a, &s| a | (s == value)))
        .unwrap_or(0)
        * N;
    part + sums[part..].iter().position(|&s| s == value).unwrap_or(0)
}

/// Starts a path.
fn begin(costs: &[u8], out: &mut [i16], sums: &mut [i16]) -> i16 {
    let mut smallest = i16::MAX;
    for ((&cost, out), sum) in costs.iter().zip(&mut out[1..]).zip(sums) {
        *out = i16::from(cost);
        *sum += i16::from(cost);
        smallest = smallest.min(i16::from(cost));
    }
    smallest
}

/// Where between whole disparities the minimum lies.
fn offset(sums: &[i16], best: usize) -> f32 {
    if best == 0 || best + 1 >= sums.len() {
        return 0.0;
    }
    let [a, b, c] = [sums[best - 1], sums[best], sums[best + 1]].map(f32::from);
    // Two lines of equal slope, the shape of a cost that counts differences.
    let slope = (a - b).max(c - b);
    if slope > 0.0 {
        0.5 * (a - c) / slope
    } else {
        0.0
    }
}

/// One bit for every second neighbour, like the fields of a chessboard, in a
/// window of 9x7 pixels: is it darker? Beyond the border the outermost pixels
/// repeat.
fn census(image: &GrayImage) -> Vec<u32> {
    const X: usize = 4;
    const Y: i64 = 3;
    let (width, height) = (image.width() as usize, image.height() as usize);
    let row_at = |y: i64| {
        let y = y.clamp(0, height as i64 - 1) as usize;
        let row = &image.as_raw()[y * width..][..width];
        let mut padded = vec![row[0]; width + 2 * X];
        padded[X..][..width].copy_from_slice(row);
        padded[X + width..].fill(row[width - 1]);
        padded
    };
    let mut out = vec![0u32; width * height];
    out.par_chunks_mut(width).enumerate().for_each(|(y, out)| {
        let rows: Vec<Vec<u8>> = (-Y..=Y).map(|dy| row_at(y as i64 + dy)).collect();
        let center = &rows[Y as usize][X..][..width];
        let neighbours: Vec<&[u8]> = rows
            .iter()
            .enumerate()
            .flat_map(|(dy, row)| (0..=2 * X).map(move |dx| (dy, dx, row)))
            .filter(|&(dy, dx, _)| (dy + dx) % 2 == 0)
            .map(|(_, dx, row)| &row[dx..][..width])
            .collect();
        let mut bits = vec![0u8; width];
        for eight in neighbours.chunks(8) {
            bits.fill(0);
            for neighbour in eight {
                for ((bits, &n), &c) in bits.iter_mut().zip(*neighbour).zip(center) {
                    *bits = (*bits << 1) | u8::from(n < c);
                }
            }
            for (out, &bits) in out.iter_mut().zip(&bits) {
                *out = (*out << 8) | u32::from(bits);
            }
        }
    });
    out
}

/// Replaces every disparity with the median of the 3x3 around it, in which a
/// pixel without a disparity counts like the one in the middle.
fn median3(map: &mut DisparityMap) {
    const LANES: usize = 8;
    let (width, height) = (map.width as usize, map.height as usize);
    if width < 3 || height < 3 {
        return;
    }
    let from = map.data.clone();
    let inner = &mut map.data[width..(height - 1) * width];
    inner
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, out)| {
            let rows: [&[f32]; 3] = std::array::from_fn(|dy| &from[(y + dy) * width..][..width]);
            for (i, out) in out[1..width - 1].chunks_mut(LANES).enumerate() {
                let x = i * LANES;
                let n = out.len();
                let middle = &rows[1][x + 1..][..n];
                let mut v = [[0.0f32; LANES]; 9];
                for (k, v) in v.iter_mut().enumerate() {
                    let around = &rows[k / 3][x + k % 3..][..n];
                    for ((v, &d), &m) in v.iter_mut().zip(around).zip(middle) {
                        *v = if d.is_nan() { m } else { d };
                    }
                }
                // Comparisons that leave the median in place 4 (Paeth, 1990).
                for (a, b) in [
                    (1, 2),
                    (4, 5),
                    (7, 8),
                    (0, 1),
                    (3, 4),
                    (6, 7),
                    (1, 2),
                    (4, 5),
                    (7, 8),
                    (0, 3),
                    (5, 8),
                    (4, 7),
                    (3, 6),
                    (1, 4),
                    (2, 5),
                    (4, 7),
                    (4, 2),
                    (6, 4),
                    (4, 2),
                ] {
                    let (low, high) = (v[a], v[b]);
                    for l in 0..LANES {
                        let swap = high[l] < low[l];
                        v[a][l] = if swap { high[l] } else { low[l] };
                        v[b][l] = if swap { low[l] } else { high[l] };
                    }
                }
                // All nine are NaN where the middle is.
                out.copy_from_slice(&v[4][..n]);
            }
        });
}

/// Compute stereo matching using Semi-Global Matching
pub fn stereo_sgm(left: &GrayImage, right: &GrayImage, max_disparity: i32) -> Result<DisparityMap> {
    SgmMatcher::new()
        .with_disparity_range(0, max_disparity)
        .compute(left, right)
}

#[cfg(test)]
mod gpu_tests;
