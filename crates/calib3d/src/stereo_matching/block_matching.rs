#![allow(deprecated)]

use super::{DisparityMap, StereoMatcher, StereoMatcherCtx};
use crate::Result;
use cv_core::{Error, Tensor, storage::Storage};
use cv_hal::compute::ComputeDevice;
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};
use cv_runtime::orchestrator::RuntimeRunner;
use image::GrayImage;
use rayon::prelude::*;
use wide::*;

/// Block matching stereo matcher.
///
/// A pixel without a match is NaN in the result.
pub struct BlockMatcher {
    pub block_size: usize,
    pub min_disparity: i32,
    pub max_disparity: i32,
    pub metric: MatchingMetric,
    /// How much worse than the best disparity every other one has to be, as a
    /// part of the best cost: 0.15 is `uniquenessRatio` 15 of `cv::StereoBM`.
    /// The two next to the best one do not count, as a match between two whole
    /// pixels fits both. The cost of [`MatchingMetric::NCC`] is one minus the
    /// correlation. With 0 every pixel gets its best disparity.
    pub uniqueness_ratio: f32,
}

#[derive(Clone, Copy)]
pub enum MatchingMetric {
    SAD, // Sum of Absolute Differences
    SSD, // Sum of Squared Differences
    NCC, // Normalized Cross-Correlation
}

/// The best match of a pixel, whose disparities are added from low to high.
#[derive(Clone, Copy)]
struct Best<T> {
    cost: T,
    disparity: i32,
    /// The lowest cost of the disparities that are not next to the best one.
    rival: T,
    /// The lowest cost without the disparity added last.
    before: T,
}

impl<T: Copy + PartialOrd> Best<T> {
    /// No match yet; `none` is above every cost.
    fn new(none: T) -> Self {
        Self {
            cost: none,
            disparity: 0,
            rival: none,
            before: none,
        }
    }

    /// The first of equal costs stays the best.
    #[inline]
    fn add(&mut self, cost: T, disparity: i32) {
        let before = self.cost;
        if cost < self.cost {
            self.rival = self.before;
            self.cost = cost;
            self.disparity = disparity;
        } else if disparity - self.disparity > 1 && cost < self.rival {
            self.rival = cost;
        }
        self.before = before;
    }
}

impl Default for BlockMatcher {
    fn default() -> Self {
        Self {
            block_size: 11,
            min_disparity: 0,
            max_disparity: 64,
            metric: MatchingMetric::SAD,
            uniqueness_ratio: 0.15,
        }
    }
}

impl StereoMatcher for BlockMatcher {
    fn compute(&self, left: &GrayImage, right: &GrayImage) -> Result<DisparityMap> {
        let runner = cv_runtime::best_runner()
            .map(|(r, _)| r)
            .unwrap_or_else(|_| {
                // Fallback to CPU registry on error
                cv_runtime::orchestrator::RuntimeRunner::Sync(cv_hal::DeviceId(0))
            });
        self.compute_ctx(left, right, &runner)
    }
}

impl StereoMatcherCtx for BlockMatcher {
    fn compute_ctx(
        &self,
        left: &GrayImage,
        right: &GrayImage,
        group: &RuntimeRunner,
    ) -> Result<DisparityMap> {
        if left.width() != right.width() || left.height() != right.height() {
            return Err(Error::DimensionMismatch(
                "Left and right images must have the same dimensions".to_string(),
            ));
        }

        let width = left.width() as i32;
        let height = left.height() as i32;
        let width_usize = left.width() as usize;
        let half_block = (self.block_size / 2) as i32;

        // Check for GPU acceleration
        if let Ok(ComputeDevice::Gpu(gpu)) = group.device()
            && let Ok(res) = self.compute_gpu(gpu, left, right)
        {
            return Ok(res);
        }

        let left_data = left.as_raw();
        let right_data = right.as_raw();

        let mut disparity = DisparityMap::new(
            left.width(),
            left.height(),
            self.min_disparity,
            self.max_disparity,
        );

        // SAD / SSD over a full window is a box filter of the per-disparity
        // cost image. A column running sum slid along the row reproduces the
        // dense walk. u8 sums of an 11×11 block fit in f32 exactly, so the
        // costs — and the low-to-high, first-on-tie winner — stay identical.
        // Larger windows keep the dense walk.
        let window = 2 * (self.block_size / 2) + 1;
        let squared = matches!(self.metric, MatchingMetric::SSD);
        if matches!(self.metric, MatchingMetric::SAD | MatchingMetric::SSD)
            && box_sum_exact_in_f32(window, squared)
        {
            group.run(|| {
                self.fill_disparity_running_box(
                    left_data,
                    right_data,
                    width_usize,
                    left.height() as usize,
                    self.block_size / 2,
                    &mut disparity.data,
                );
            });
            return Ok(disparity);
        }

        // NCC means are box sums of the two images. The cross term stays a
        // direct walk. Empty integrals mean "use the dense mean".
        let integral_means =
            matches!(self.metric, MatchingMetric::NCC) && box_sum_exact_in_f32(window, false);
        let (sat_l, sat_r) = if integral_means {
            (
                integral_image(left_data, width_usize, left.height() as usize),
                integral_image(right_data, width_usize, left.height() as usize),
            )
        } else {
            (Vec::new(), Vec::new())
        };

        // Compute disparity map row-wise in parallel.
        group.run(|| {
            disparity
                .data
                .par_chunks_mut(width_usize)
                .enumerate()
                .for_each(|(y_usize, row)| {
                    let y = y_usize as i32;
                    if y < half_block || y >= height - half_block {
                        return;
                    }
                    for x in half_block..width - half_block {
                        row[x as usize] = self.find_best_disparity(
                            left_data,
                            right_data,
                            width_usize,
                            x,
                            y,
                            half_block,
                            &sat_l,
                            &sat_r,
                        );
                    }
                });
        });

        Ok(disparity)
    }
}

impl BlockMatcher {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_block_size(mut self, size: usize) -> Self {
        self.block_size = size;
        self
    }

    pub fn with_disparity_range(mut self, min: i32, max: i32) -> Self {
        self.min_disparity = min;
        self.max_disparity = max;
        self
    }

    pub fn with_metric(mut self, metric: MatchingMetric) -> Self {
        self.metric = metric;
        self
    }

    /// The match on `gpu`, or `NotSupported` when the kernel would not give
    /// the CPU's answer.
    ///
    /// The kernel sums absolute differences and keeps the cheapest disparity.
    /// It has no other metric and no uniqueness test, and an even `block_size`
    /// gives it a window one narrower than the CPU's.
    fn compute_gpu(
        &self,
        gpu: &cv_hal::gpu::GpuContext,
        left: &GrayImage,
        right: &GrayImage,
    ) -> cv_hal::Result<DisparityMap> {
        use cv_hal::context::{ComputeContext, StereoMatchMethod, StereoMatchParams};

        let window = 2 * (self.block_size / 2) + 1;
        if !matches!(self.metric, MatchingMetric::SAD)
            || self.uniqueness_ratio > 0.0
            || !box_sum_exact_in_f32(window, false)
        {
            return Err(cv_hal::Error::NotSupported(
                "GPU block matching has only SAD, without a uniqueness test".into(),
            ));
        }
        let (width, height) = (left.width() as usize, left.height() as usize);
        if width < window || height < window {
            return Err(cv_hal::Error::NotSupported(
                "GPU block matching needs an image as large as the window".into(),
            ));
        }

        // Whole grey levels, which the kernel adds up exactly. `to_f32_ctx`
        // divides by 255; its sums rounded, and equal costs then came apart.
        let upload = |image: &GrayImage| {
            cv_core::CpuTensor::from_vec(
                image.as_raw().iter().map(|&v| f32::from(v)).collect(),
                cv_core::TensorShape::new(1, height, width),
            )
            .map_err(|e| cv_hal::Error::RuntimeError(e.to_string()))?
            .to_gpu_ctx(gpu)
        };
        let l_f32 = upload(left)?;
        let r_f32 = upload(right)?;

        let params = StereoMatchParams {
            method: StereoMatchMethod::BlockMatching,
            min_disparity: self.min_disparity,
            // A count, and `max_disparity` is part of the range.
            num_disparities: self
                .max_disparity
                .saturating_sub(self.min_disparity)
                .saturating_add(1),
            block_size: window,
        };

        let res_gpu: Tensor<f32, cv_hal::storage::GpuStorage<f32>> =
            gpu.stereo_match(&l_f32, &r_f32, &params)?;
        let res_cpu = res_gpu.to_cpu_ctx(gpu)?;

        let mut data = res_cpu
            .storage
            .as_slice()
            .ok_or_else(|| cv_hal::Error::MemoryError("Failed to get CPU slice".into()))?
            .to_vec();
        // The kernel writes -1, which can also be a disparity, where it had
        // nothing to compare: in the frame that the window does not cover and
        // in columns whose matches all lie outside the right image.
        let half = window / 2;
        let last = (width - 1 - half) as i64;
        let matched = |x: usize| {
            let (x, half) = (x as i64, half as i64);
            let first = (x - last).max(i64::from(self.min_disparity));
            (half..=last).contains(&x) && first <= (x - half).min(i64::from(self.max_disparity))
        };
        for (y, row) in data.chunks_exact_mut(width).enumerate() {
            if y < half || y >= height - half {
                row.fill(f32::NAN);
                continue;
            }
            for (x, d) in row.iter_mut().enumerate() {
                if !matched(x) {
                    *d = f32::NAN;
                }
            }
        }

        Ok(DisparityMap {
            data,
            width: left.width(),
            height: left.height(),
            min_disparity: self.min_disparity,
            max_disparity: self.max_disparity,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn find_best_disparity(
        &self,
        left_data: &[u8],
        right_data: &[u8],
        width: usize,
        x: i32,
        y: i32,
        half_block: i32,
        sat_l: &[u64],
        sat_r: &[u64],
    ) -> f32 {
        // Clamp disparity search so all right-image accesses stay in-bounds.
        let min_valid = (x + half_block - (width as i32 - 1)).max(self.min_disparity);
        let max_valid = (x - half_block).min(self.max_disparity);
        if min_valid > max_valid {
            return f32::NAN;
        }

        let mut best = Best::new(f32::INFINITY);
        for d in min_valid..=max_valid {
            let cost = self.compute_matching_cost(
                left_data, right_data, width, x, y, d, half_block, sat_l, sat_r,
            );
            best.add(cost, d);
        }
        if self.is_unique(best.cost, best.rival) {
            best.disparity as f32
        } else {
            f32::NAN
        }
    }

    /// Whether the best cost is low enough next to the lowest one that is not
    /// of a neighbouring disparity.
    fn is_unique(&self, best: f32, second: f32) -> bool {
        // Correlations are negative costs, down to -1 up to rounding.
        const ROUNDING: f32 = 1e-6;
        let offset = match self.metric {
            MatchingMetric::NCC => 1.0 + ROUNDING,
            MatchingMetric::SAD | MatchingMetric::SSD => 0.0,
        };
        let (best, second) = (best + offset, second + offset);
        let ambiguous =
            self.uniqueness_ratio > 0.0 && second <= best * (1.0 + self.uniqueness_ratio);
        !ambiguous
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_matching_cost(
        &self,
        left_data: &[u8],
        right_data: &[u8],
        width: usize,
        x: i32,
        y: i32,
        disparity: i32,
        half_block: i32,
        sat_l: &[u64],
        sat_r: &[u64],
    ) -> f32 {
        match self.metric {
            MatchingMetric::SAD => {
                self.compute_sad_simd(left_data, right_data, width, x, y, disparity, half_block)
            }
            MatchingMetric::SSD => {
                self.compute_ssd_simd(left_data, right_data, width, x, y, disparity, half_block)
            }
            MatchingMetric::NCC => {
                // Means are box sums. When the integral is exact in f32 it
                // matches the dense accumulation; the cross term stays a walk.
                let (mean_l, mean_r) = if !sat_l.is_empty() {
                    let span = (half_block * 2 + 1) as usize;
                    let y0 = (y - half_block) as usize;
                    let x0 = (x - half_block) as usize;
                    let rx0 = (x - half_block - disparity) as usize;
                    let stride = width + 1;
                    let sum_l = rect_sum(sat_l, stride, x0, y0, x0 + span, y0 + span) as f32;
                    let sum_r = rect_sum(sat_r, stride, rx0, y0, rx0 + span, y0 + span) as f32;
                    let count = (span * span) as f32;
                    (sum_l / count, sum_r / count)
                } else {
                    let mut sum_l = 0.0f32;
                    let mut sum_r = 0.0f32;
                    let mut count = 0usize;

                    for dy in -half_block..=half_block {
                        let ly = (y + dy) as usize;
                        for dx in -half_block..=half_block {
                            let lx = (x + dx) as usize;
                            let rx = (x + dx - disparity) as usize;
                            sum_l += left_data[ly * width + lx] as f32;
                            sum_r += right_data[ly * width + rx] as f32;
                            count += 1;
                        }
                    }

                    (sum_l / count as f32, sum_r / count as f32)
                };

                // Second pass: compute ZNCC
                let mut cross = 0.0f32;
                let mut var_l = 0.0f32;
                let mut var_r = 0.0f32;

                for dy in -half_block..=half_block {
                    let ly = (y + dy) as usize;
                    for dx in -half_block..=half_block {
                        let lx = (x + dx) as usize;
                        let rx = (x + dx - disparity) as usize;
                        let dl = left_data[ly * width + lx] as f32 - mean_l;
                        let dr = right_data[ly * width + rx] as f32 - mean_r;
                        cross += dl * dr;
                        var_l += dl * dl;
                        var_r += dr * dr;
                    }
                }

                let denom = (var_l * var_r).sqrt();
                let ncc = if denom > 1e-10 { cross / denom } else { 0.0 };
                // Negate because the framework minimizes cost, but NCC should be maximized
                -ncc
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_sad_simd(
        &self,
        left_data: &[u8],
        right_data: &[u8],
        width: usize,
        x: i32,
        y: i32,
        disparity: i32,
        half_block: i32,
    ) -> f32 {
        let mut total_sad = f32x8::ZERO;
        let mut count = 0usize;

        for dy in -half_block..=half_block {
            let ly = (y + dy) as usize;
            let mut dx = -half_block;

            while dx <= half_block - 7 {
                let lx = (x + dx) as usize;
                let rx = (x + dx - disparity) as usize;

                let l_vals = f32x8::from([
                    left_data[ly * width + lx] as f32,
                    left_data[ly * width + lx + 1] as f32,
                    left_data[ly * width + lx + 2] as f32,
                    left_data[ly * width + lx + 3] as f32,
                    left_data[ly * width + lx + 4] as f32,
                    left_data[ly * width + lx + 5] as f32,
                    left_data[ly * width + lx + 6] as f32,
                    left_data[ly * width + lx + 7] as f32,
                ]);

                let r_vals = f32x8::from([
                    right_data[ly * width + rx] as f32,
                    right_data[ly * width + rx + 1] as f32,
                    right_data[ly * width + rx + 2] as f32,
                    right_data[ly * width + rx + 3] as f32,
                    right_data[ly * width + rx + 4] as f32,
                    right_data[ly * width + rx + 5] as f32,
                    right_data[ly * width + rx + 6] as f32,
                    right_data[ly * width + rx + 7] as f32,
                ]);

                total_sad += (l_vals - r_vals).abs();
                dx += 8;
                count += 8;
            }

            // Remainder
            for rem_dx in dx..=half_block {
                let lx = (x + rem_dx) as usize;
                let rx = (x + rem_dx - disparity) as usize;
                let diff =
                    (left_data[ly * width + lx] as f32 - right_data[ly * width + rx] as f32).abs();
                total_sad += f32x8::from([diff, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
                count += 1;
            }
        }

        total_sad.reduce_add() / count as f32
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_ssd_simd(
        &self,
        left_data: &[u8],
        right_data: &[u8],
        width: usize,
        x: i32,
        y: i32,
        disparity: i32,
        half_block: i32,
    ) -> f32 {
        let mut total_ssd = f32x8::ZERO;
        let mut count = 0usize;

        for dy in -half_block..=half_block {
            let ly = (y + dy) as usize;
            let mut dx = -half_block;

            while dx <= half_block - 7 {
                let lx = (x + dx) as usize;
                let rx = (x + dx - disparity) as usize;

                let l_vals = f32x8::from([
                    left_data[ly * width + lx] as f32,
                    left_data[ly * width + lx + 1] as f32,
                    left_data[ly * width + lx + 2] as f32,
                    left_data[ly * width + lx + 3] as f32,
                    left_data[ly * width + lx + 4] as f32,
                    left_data[ly * width + lx + 5] as f32,
                    left_data[ly * width + lx + 6] as f32,
                    left_data[ly * width + lx + 7] as f32,
                ]);

                let r_vals = f32x8::from([
                    right_data[ly * width + rx] as f32,
                    right_data[ly * width + rx + 1] as f32,
                    right_data[ly * width + rx + 2] as f32,
                    right_data[ly * width + rx + 3] as f32,
                    right_data[ly * width + rx + 4] as f32,
                    right_data[ly * width + rx + 5] as f32,
                    right_data[ly * width + rx + 6] as f32,
                    right_data[ly * width + rx + 7] as f32,
                ]);

                let diff = l_vals - r_vals;
                total_ssd += diff * diff;
                dx += 8;
                count += 8;
            }

            // Remainder
            for rem_dx in dx..=half_block {
                let lx = (x + rem_dx) as usize;
                let rx = (x + rem_dx - disparity) as usize;
                let diff = left_data[ly * width + lx] as f32 - right_data[ly * width + rx] as f32;
                total_ssd += f32x8::from([diff * diff, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
                count += 1;
            }
        }

        total_ssd.reduce_add() / count as f32
    }

    /// SAD or SSD via a per-disparity column running sum and a row running sum.
    ///
    /// Disparities run low to high and a tie keeps the first, matching the
    /// dense loop. The caller only uses this when every block sum is an exact
    /// f32 integer, so the averaged costs — and the uniqueness test — match.
    fn fill_disparity_running_box(
        &self,
        left: &[u8],
        right: &[u8],
        w: usize,
        h: usize,
        half: usize,
        out: &mut [f32],
    ) {
        let window = 2 * half + 1;
        let count = (window * window) as f32;
        let squared = matches!(self.metric, MatchingMetric::SSD);
        let min_d = self.min_disparity;
        let max_d = self.max_disparity;
        if h < window || w < window {
            return;
        }
        if min_d > max_d {
            return;
        }

        let nd = (max_d as i64 - min_d as i64 + 1) as usize;
        let (y_lo, y_hi) = (half, h - half);
        let (x_lo, x_hi) = (half as i64, (w - half) as i64);

        const BAND: usize = 16;
        out[y_lo * w..y_hi * w]
            .par_chunks_mut(w * BAND)
            .enumerate()
            .for_each(|(band, out_band)| {
                let y0 = y_lo + band * BAND;
                let rows = out_band.len() / w;
                // The caller has checked that a block sum fits in 24 bits.
                let mut colsum = vec![0u32; nd * w];
                let mut best = vec![Best::new(u32::MAX); w];
                for dy in 0..rows {
                    let y = y0 + dy;
                    let out_row = &mut out_band[dy * w..(dy + 1) * w];
                    best.fill(Best::new(u32::MAX));
                    for di in 0..nd {
                        let disp = min_d as i64 + di as i64;
                        // Columns where both c and c - disp lie inside the image.
                        let c_lo = disp.clamp(0, w as i64) as usize;
                        let c_hi = (w as i64 + disp).clamp(c_lo as i64, w as i64) as usize;
                        if c_lo == c_hi {
                            continue;
                        }
                        let r_lo = (c_lo as i64 - disp) as usize;
                        let cs = &mut colsum[di * w..(di + 1) * w];
                        if dy == 0 {
                            cs[c_lo..c_hi].fill(0);
                            for r in y - half..y - half + window {
                                let lrow = &left[r * w..(r + 1) * w];
                                let rrow = &right[r * w..(r + 1) * w];
                                for i in 0..(c_hi - c_lo) {
                                    cs[c_lo + i] +=
                                        pair_cost(lrow[c_lo + i], rrow[r_lo + i], squared);
                                }
                            }
                        } else {
                            let add = y - half + window - 1;
                            let sub = y - half - 1;
                            let la = &left[add * w..(add + 1) * w];
                            let ra = &right[add * w..(add + 1) * w];
                            let ls = &left[sub * w..(sub + 1) * w];
                            let rs = &right[sub * w..(sub + 1) * w];
                            for i in 0..(c_hi - c_lo) {
                                cs[c_lo + i] = cs[c_lo + i]
                                    + pair_cost(la[c_lo + i], ra[r_lo + i], squared)
                                    - pair_cost(ls[c_lo + i], rs[r_lo + i], squared);
                            }
                        }
                        // Pixels whose full window stays inside both images.
                        let xa = x_lo.max(x_lo + disp);
                        let xb = x_hi.min(x_hi + disp);
                        if xa >= xb {
                            continue;
                        }
                        let (xa, xb) = (xa as usize, xb as usize);
                        let mut s: u32 = cs[xa - half..xa - half + window].iter().sum();
                        for x in xa..xb {
                            if x > xa {
                                s += cs[x - half + window - 1];
                                s -= cs[x - half - 1];
                            }
                            best[x].add(s, disp as i32);
                        }
                    }
                    let mean = |sum: u32| match sum {
                        u32::MAX => f32::INFINITY,
                        sum => sum as f32 / count,
                    };
                    for x in half..w - half {
                        let best = &best[x];
                        let matched = best.cost != u32::MAX
                            && self.is_unique(mean(best.cost), mean(best.rival));
                        out_row[x] = if matched {
                            best.disparity as f32
                        } else {
                            f32::NAN
                        };
                    }
                }
            });
    }
}

/// Every integer in `[0, 2^24]` is exact in f32. A u8 block sum at or below
/// that limit matches the dense f32 accumulation, so the argmin does too.
fn box_sum_exact_in_f32(window: usize, squared: bool) -> bool {
    let per = if squared { 255u64 * 255 } else { 255 };
    (window as u64)
        .checked_mul(window as u64)
        .and_then(|n| n.checked_mul(per))
        .is_some_and(|worst| worst <= (1u64 << 24))
}

fn pair_cost(a: u8, b: u8, squared: bool) -> u32 {
    let d = u32::from(a.abs_diff(b));
    if squared { d * d } else { d }
}

/// Inclusive-exclusive box sums from a summed-area table built with a row
/// running sum and a column running sum. `stride` is `width + 1`.
fn integral_image(data: &[u8], w: usize, h: usize) -> Vec<u64> {
    let stride = w + 1;
    let mut sat = vec![0u64; stride * (h + 1)];
    for y in 0..h {
        let mut row = 0u64;
        for x in 0..w {
            row += u64::from(data[y * w + x]);
            sat[(y + 1) * stride + (x + 1)] = sat[y * stride + (x + 1)] + row;
        }
    }
    sat
}

fn rect_sum(sat: &[u64], stride: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> u64 {
    sat[y1 * stride + x1] + sat[y0 * stride + x0] - sat[y0 * stride + x1] - sat[y1 * stride + x0]
}

/// Compute stereo matching using block matching
pub fn stereo_block_match(
    left: &GrayImage,
    right: &GrayImage,
    block_size: usize,
    max_disparity: i32,
) -> Result<DisparityMap> {
    let matcher = BlockMatcher::new()
        .with_block_size(block_size)
        .with_disparity_range(0, max_disparity);

    matcher.compute(left, right)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn create_test_stereo_pair() -> (GrayImage, GrayImage) {
        let width = 100u32;
        let height = 100u32;

        // Create left image with a pattern
        let mut left = GrayImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let val = ((x / 10) * 25) as u8;
                left.put_pixel(x, y, Luma([val]));
            }
        }

        // Create right image with horizontal shift (disparity)
        let mut right = GrayImage::new(width, height);
        let disparity = 10i32;

        for y in 0..height {
            for x in 0..width {
                let src_x = x.saturating_sub(disparity as u32);
                let val = ((src_x / 10) * 25) as u8;
                right.put_pixel(x, y, Luma([val]));
            }
        }

        (left, right)
    }

    /// Scalar SAD with the same window, disparity order, and uniqueness rule
    /// as `BlockMatcher`. Even `block_size` still uses `block_size / 2` as the
    /// half-window, so the scored window is `2 * (block_size / 2) + 1`.
    fn naive_sad(
        left: &GrayImage,
        right: &GrayImage,
        block_size: usize,
        min_d: i32,
        max_d: i32,
        uniqueness_ratio: f32,
    ) -> Vec<f32> {
        let width = left.width() as i32;
        let height = left.height() as i32;
        let half = (block_size / 2) as i32;
        let left_data = left.as_raw();
        let right_data = right.as_raw();
        let stride = left.width() as usize;
        let mut out = vec![f32::NAN; (width * height) as usize];

        for y in 0..height {
            if y < half || y >= height - half {
                continue;
            }
            for x in half..width - half {
                let min_valid = (x + half - (width - 1)).max(min_d);
                let max_valid = (x - half).min(max_d);
                let idx = (y as usize) * stride + x as usize;
                if min_valid > max_valid {
                    continue;
                }
                let mut costs = Vec::new();
                for d in min_valid..=max_valid {
                    let mut sum = 0.0f32;
                    let mut count = 0usize;
                    for dy in -half..=half {
                        let ly = (y + dy) as usize;
                        for dx in -half..=half {
                            let lx = (x + dx) as usize;
                            let rx = (x + dx - d) as usize;
                            sum += (left_data[ly * stride + lx] as f32
                                - right_data[ly * stride + rx] as f32)
                                .abs();
                            count += 1;
                        }
                    }
                    costs.push((d, sum / count as f32));
                }
                let lower = |a: (i32, f32), b: (i32, f32)| if b.1 < a.1 { b } else { a };
                let (best_d, best_cost) = costs.iter().copied().reduce(lower).unwrap();
                let rivals = costs.iter().filter(|(d, _)| (d - best_d).abs() > 1);
                let second = rivals.map(|&(_, cost)| cost).fold(f32::INFINITY, f32::min);
                out[idx] =
                    if uniqueness_ratio > 0.0 && second <= best_cost * (1.0 + uniqueness_ratio) {
                        f32::NAN
                    } else {
                        best_d as f32
                    };
            }
        }
        out
    }

    #[test]
    fn block_matching_matches_naive_sad_even_and_odd_blocks() {
        let width = 16u32;
        let height = 12u32;
        let mut left = GrayImage::new(width, height);
        let mut right = GrayImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let v = ((x * 17 + y * 13) % 64) as u8 * 3;
                left.put_pixel(x, y, Luma([v]));
                let sx = x.saturating_sub(2);
                let rv = ((sx * 17 + y * 13) % 64) as u8 * 3;
                right.put_pixel(x, y, Luma([rv]));
            }
        }

        for block_size in [4usize, 5] {
            let matcher = BlockMatcher::new()
                .with_block_size(block_size)
                .with_disparity_range(0, 6)
                .with_metric(MatchingMetric::SAD);
            let got = matcher.compute(&left, &right).unwrap();
            let expect = naive_sad(&left, &right, block_size, 0, 6, matcher.uniqueness_ratio);
            assert_eq!(got.data.len(), expect.len());
            for (i, (&g, &e)) in got.data.iter().zip(expect.iter()).enumerate() {
                assert!(
                    (g.is_nan() && e.is_nan()) || g == e,
                    "block {block_size} pixel {i}: matcher {g} != naive {e}"
                );
            }
        }
    }

    #[test]
    fn test_block_matcher() {
        let (left, right) = create_test_stereo_pair();

        let matcher = BlockMatcher::new()
            .with_block_size(5)
            .with_disparity_range(0, 20);

        let disparity = matcher.compute(&left, &right).unwrap();

        assert_eq!(disparity.width, left.width());
        assert_eq!(disparity.height, left.height());

        // Check that we have some valid disparities
        let valid_count = disparity.data.iter().filter(|&&d| d >= 0.0).count();

        assert!(valid_count > 0, "Should have some valid disparities");
        println!("Found {} valid disparities", valid_count);
    }

    fn on_cpu(matcher: &BlockMatcher, left: &GrayImage, right: &GrayImage) -> DisparityMap {
        let cpu = RuntimeRunner::Sync(cv_hal::DeviceId(0));
        matcher.compute_ctx(left, right, &cpu).unwrap()
    }

    /// Few grey levels, so that equal costs, new best ones and rivals come in every order.
    #[test]
    fn rivals_are_those_of_the_naive_search() {
        let noise = |salt: u32| {
            GrayImage::from_fn(40, 14, |x, y| {
                let mut h = x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663) ^ salt;
                h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
                Luma([((h ^ (h >> 16)) % 4) as u8 * 20])
            })
        };
        let (left, right) = (noise(1), noise(2));
        for (low, high) in [(0, 12), (-9, 5), (-7, -7), (3, 4), (-60, 60)] {
            for ratio in [0.0, 0.01, 0.1, 0.4] {
                let mut matcher = BlockMatcher::new()
                    .with_block_size(3)
                    .with_disparity_range(low, high);
                matcher.uniqueness_ratio = ratio;
                let got = on_cpu(&matcher, &left, &right).data;
                let expect = naive_sad(&left, &right, 3, low, high, ratio);
                for (i, (a, b)) in got.iter().zip(&expect).enumerate() {
                    assert!(
                        a == b || (a.is_nan() && b.is_nan()),
                        "{low}..={high}, ratio {ratio}, pixel {i}: {a}, not {b}"
                    );
                }
            }
        }
    }

    /// Halfway between two disparities both fit equally well, which says nothing against
    /// either. `cv2.StereoBM` with `uniquenessRatio` 15 keeps 99.9 % of such pixels.
    #[test]
    fn the_neighbour_of_the_best_disparity_is_no_rival() {
        let texture = |x: f64, y: f64| {
            128.0
                + 40.0 * (0.23 * x + 0.11 * y).sin()
                + 40.0 * (0.17 * x - 0.19 * y + 1.0).sin()
                + 30.0 * (0.31 * x + 0.05 * y + 2.0).sin()
        };
        let shifted = |by: f64| {
            GrayImage::from_fn(160, 60, |x, y| {
                Luma([(texture(f64::from(x) + by, f64::from(y)) + 0.5) as u8])
            })
        };
        let (left, right) = (shifted(0.0), shifted(7.5));
        for metric in [
            MatchingMetric::SAD,
            MatchingMetric::SSD,
            MatchingMetric::NCC,
        ] {
            let matcher = BlockMatcher::new()
                .with_disparity_range(0, 16)
                .with_metric(metric);
            let map = on_cpu(&matcher, &left, &right);
            let pixels = || (5..55).flat_map(|y| (21..155).map(move |x| (x, y)));
            let right = pixels().filter(|&(x, y)| [7.0, 8.0].contains(&map.get(x, y)));
            let share = right.count() as f64 / pixels().count() as f64;
            assert!(share >= 0.95, "only {share} matched");
        }
    }

    /// On a flat area and in a pattern that repeats every 8 pixels several disparities fit
    /// perfectly, and with a cost of zero no ratio tells them apart.
    #[test]
    fn equally_good_disparities_are_no_match() {
        let flat = GrayImage::from_pixel(80, 40, Luma([100]));
        let repeating = GrayImage::from_fn(80, 40, |x, y| {
            let along = f64::from(x % 8) * std::f64::consts::TAU / 8.0;
            Luma([(128.0 + 100.0 * along.sin() + 20.0 * (0.4 * f64::from(y)).sin()) as u8])
        });
        for metric in [
            MatchingMetric::SAD,
            MatchingMetric::SSD,
            MatchingMetric::NCC,
        ] {
            let mut matcher = BlockMatcher::new()
                .with_block_size(5)
                .with_disparity_range(0, 20)
                .with_metric(metric);
            for image in [&flat, &repeating] {
                // Disparities up to x - 2 can be tested, and 10 allows for 0 and 8.
                let map = on_cpu(&matcher, image, image);
                for (x, y) in (2..38).flat_map(|y| (10..78).map(move |x| (x, y))) {
                    assert!(map.get(x, y).is_nan(), "({x}, {y}): {}", map.get(x, y));
                }
            }
            // Without the test the first of the best ones wins.
            matcher.uniqueness_ratio = 0.0;
            let map = on_cpu(&matcher, &repeating, &repeating);
            assert_eq!(map.get(40, 20), 0.0);
        }
    }
}
