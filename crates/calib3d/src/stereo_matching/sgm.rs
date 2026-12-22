#![allow(deprecated)]

use super::{DisparityMap, StereoMatcher, StereoMatcherCtx};
use crate::Result;
use cv_core::{Error, Tensor, storage::Storage};
use cv_hal::compute::ComputeDevice;
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};
use cv_runtime::orchestrator::RuntimeRunner;
use image::GrayImage;
use rayon::prelude::*;

/// Half-width of the SAD window used by the CPU SGM path. Pixels within this
/// many rows/columns of the image border have no full matching window, so the
/// cost volume is left at zero there and they must be reported as invalid
/// (NaN) rather than as a bogus `min_disparity`.
const SGM_WINDOW_HALF: usize = 1;

/// SGM stereo matcher
pub struct SgmMatcher {
    pub min_disparity: i32,
    pub max_disparity: i32,
    pub p1: u32,                // Penalty for disparity change of 1
    pub p2: u32,                // Penalty for larger disparity changes
    pub paths: Vec<(i32, i32)>, // Aggregation directions
}

impl Default for SgmMatcher {
    fn default() -> Self {
        // 8 directions: horizontal, vertical, and 4 diagonals
        let paths = vec![
            (1, 0),   // Right
            (-1, 0),  // Left
            (0, 1),   // Down
            (0, -1),  // Up
            (1, 1),   // Down-right
            (-1, 1),  // Down-left
            (1, -1),  // Up-right
            (-1, -1), // Up-left
        ];

        Self {
            min_disparity: 0,
            max_disparity: 64,
            p1: 10,
            p2: 120,
            paths,
        }
    }
}

impl StereoMatcher for SgmMatcher {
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

impl StereoMatcherCtx for SgmMatcher {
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

        let width = left.width() as usize;
        let height = left.height() as usize;
        let num_disparities = (self.max_disparity - self.min_disparity + 1) as usize;

        // Check for GPU acceleration
        if let Ok(ComputeDevice::Gpu(gpu)) = group.device()
            && let Ok(res) = self.compute_gpu(gpu, left, right)
        {
            return Ok(res);
        }

        // Only these columns can test every disparity in the range; the rest
        // stay invalid.
        let columns = self.testable_columns(width);
        if columns.is_empty() || height <= 2 * SGM_WINDOW_HALF {
            return Ok(DisparityMap::new(
                left.width(),
                left.height(),
                self.min_disparity,
                self.max_disparity,
            ));
        }

        // Step 1: Compute pixel-wise matching costs (Census or SAD)
        let cost_volume = self.compute_matching_costs(left, right);

        // Step 2: Aggregate costs along multiple paths
        let aggregated_costs =
            self.aggregate_costs(&cost_volume, width, height, num_disparities, &columns);

        // Step 3: Winner-take-all to select disparities
        let mut disparity = DisparityMap::new(
            left.width(),
            left.height(),
            self.min_disparity,
            self.max_disparity,
        );

        group.run(|| {
            disparity
                .data
                .par_chunks_mut(width)
                .enumerate()
                .for_each(|(y, row)| {
                    for (x, px) in row.iter_mut().enumerate() {
                        // Border pixels lack a full matching window: their cost
                        // volume stays zero, so winner-take-all would report
                        // `min_disparity` as a valid disparity. Leave them NaN
                        // (invalid), matching DisparityMap::new's convention.
                        if !columns.contains(&x)
                            || y < SGM_WINDOW_HALF
                            || y + SGM_WINDOW_HALF >= height
                        {
                            *px = f32::NAN;
                            continue;
                        }
                        let best_d = self.find_best_disparity(
                            &aggregated_costs,
                            x,
                            y,
                            width,
                            num_disparities,
                        );
                        *px = best_d as f32;
                    }
                });
        });

        Ok(disparity)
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

    /// Columns whose matching window stays inside the right image at every
    /// disparity of the range, the ones `cv2.StereoSGBM` reports too. Next to
    /// the border the far end of the range has nothing to compare with, and
    /// the cost of comparing nothing is zero, the best there is.
    fn testable_columns(&self, width: usize) -> std::ops::Range<usize> {
        let half = SGM_WINDOW_HALF as i64;
        let first = half + i64::from(self.max_disparity).max(0);
        let end = width as i64 - half + i64::from(self.min_disparity).min(0);
        first as usize..end.max(first) as usize
    }

    fn compute_gpu(
        &self,
        gpu: &cv_hal::gpu::GpuContext,
        left: &GrayImage,
        right: &GrayImage,
    ) -> cv_hal::Result<DisparityMap> {
        use cv_hal::context::{ComputeContext, StereoMatchMethod, StereoMatchParams};
        use cv_hal::tensor_ext::TensorCast;

        let l_tensor = cv_core::CpuTensor::from_vec(
            left.as_raw().to_vec(),
            cv_core::TensorShape::new(1, left.height() as usize, left.width() as usize),
        )
        .map_err(|e| cv_hal::Error::RuntimeError(e.to_string()))?;
        let r_tensor = cv_core::CpuTensor::from_vec(
            right.as_raw().to_vec(),
            cv_core::TensorShape::new(1, right.height() as usize, right.width() as usize),
        )
        .map_err(|e| cv_hal::Error::RuntimeError(e.to_string()))?;

        let l_gpu = l_tensor.to_gpu_ctx(gpu)?;
        let r_gpu = r_tensor.to_gpu_ctx(gpu)?;

        let l_f32 = l_gpu.to_f32_ctx(gpu)?;
        let r_f32 = r_gpu.to_f32_ctx(gpu)?;

        let params = StereoMatchParams {
            method: StereoMatchMethod::SemiGlobalMatching,
            min_disparity: self.min_disparity,
            // HAL treats num_disparities as a COUNT over the inclusive range
            // (matching the CPU path's min..=max iteration).
            num_disparities: self.max_disparity - self.min_disparity + 1,
            block_size: 1, // SGM is pixel-wise usually
        };

        let res_gpu: Tensor<f32, cv_hal::storage::GpuStorage<f32>> =
            gpu.stereo_match(&l_f32, &r_f32, &params)?;
        let res_cpu = res_gpu.to_cpu_ctx(gpu)?;

        Ok(DisparityMap {
            data: res_cpu.storage.as_slice().unwrap().to_vec(),
            width: left.width(),
            height: left.height(),
            min_disparity: self.min_disparity,
            max_disparity: self.max_disparity,
        })
    }

    fn compute_matching_costs(&self, left: &GrayImage, right: &GrayImage) -> Vec<u32> {
        let width = left.width() as usize;
        let height = left.height() as usize;
        let num_disparities = (self.max_disparity - self.min_disparity + 1) as usize;
        let left_data = left.as_raw();
        let right_data = right.as_raw();

        let mut costs = vec![0u32; width * height * num_disparities];

        // Use simple SAD (Sum of Absolute Differences) over a small window
        let half_window = SGM_WINDOW_HALF;

        let row_stride = width * num_disparities;
        costs
            .par_chunks_mut(row_stride)
            .enumerate()
            .for_each(|(y, row_costs)| {
                if y < half_window || y >= height - half_window {
                    return;
                }

                for x in half_window..width - half_window {
                    for (d_idx, d) in (self.min_disparity..=self.max_disparity).enumerate() {
                        let mut cost = 0u32;

                        for dy in -(half_window as i32)..=half_window as i32 {
                            let ly = (y as i32 + dy) as usize;
                            for dx in -(half_window as i32)..=half_window as i32 {
                                let lx_i32 = x as i32 + dx;
                                let rx_i32 = lx_i32 - d;
                                if rx_i32 < 0 || rx_i32 >= width as i32 {
                                    continue;
                                }

                                let lx = lx_i32 as usize;
                                let rx = rx_i32 as usize;
                                let left_val = left_data[ly * width + lx] as i32;
                                let right_val = right_data[ly * width + rx] as i32;
                                cost += (left_val - right_val).unsigned_abs();
                            }
                        }

                        row_costs[x * num_disparities + d_idx] = cost;
                    }
                }
            });

        costs
    }

    fn aggregate_costs(
        &self,
        cost_volume: &[u32],
        width: usize,
        height: usize,
        num_disparities: usize,
        columns: &std::ops::Range<usize>,
    ) -> Vec<u32> {
        let mut aggregated = vec![0u32; width * height * num_disparities];
        // Reused scratch buffer to avoid per-direction allocation churn.
        let mut path_costs = vec![0u32; width * height * num_disparities];

        // For each aggregation direction
        for &(dx, dy) in &self.paths {
            self.aggregate_along_path(
                cost_volume,
                &mut aggregated,
                &mut path_costs,
                width,
                height,
                num_disparities,
                columns,
                dx,
                dy,
            );
        }

        aggregated
    }

    #[allow(clippy::too_many_arguments)]
    fn aggregate_along_path(
        &self,
        cost_volume: &[u32],
        aggregated: &mut [u32],
        path_costs: &mut [u32],
        width: usize,
        height: usize,
        num_disparities: usize,
        columns: &std::ops::Range<usize>,
        dx: i32,
        dy: i32,
    ) {
        // Paths start at the edge of the testable columns, so the meaningless
        // costs beyond it never reach a pixel inside.
        let (first, end) = (columns.start as i32, columns.end as i32);
        let (x_start, x_end, x_step) = if dx >= 0 {
            (first, end, 1i32)
        } else {
            (end - 1, first - 1, -1i32)
        };
        let (y_start, y_end, y_step) = if dy >= 0 {
            (0i32, height as i32, 1i32)
        } else {
            (height as i32 - 1, -1i32, -1i32)
        };

        let mut y = y_start;
        while y != y_end {
            let mut x = x_start;
            while x != x_end {
                let px = x - dx;
                let py = y - dy;
                let idx_base = (y as usize * width + x as usize) * num_disparities;

                if px >= first && px < end && py >= 0 && py < height as i32 {
                    let prev_idx = (py as usize * width + px as usize) * num_disparities;
                    let mut prev_min = u32::MAX;
                    for pd in 0..num_disparities {
                        prev_min = prev_min.min(path_costs[prev_idx + pd]);
                    }
                    if prev_min == u32::MAX {
                        prev_min = 0;
                    }
                    let p2_base = prev_min.saturating_add(self.p2);

                    for d in 0..num_disparities {
                        let cd = cost_volume[idx_base + d];
                        let l0 = path_costs[prev_idx + d];
                        let l1 = if d > 0 {
                            path_costs[prev_idx + d - 1].saturating_add(self.p1)
                        } else {
                            u32::MAX
                        };
                        let l2 = if d + 1 < num_disparities {
                            path_costs[prev_idx + d + 1].saturating_add(self.p1)
                        } else {
                            u32::MAX
                        };
                        let best_prev = l0.min(l1).min(l2).min(p2_base);
                        let lr = cd.saturating_add(best_prev.saturating_sub(prev_min));
                        path_costs[idx_base + d] = lr;
                        aggregated[idx_base + d] = aggregated[idx_base + d].saturating_add(lr);
                    }
                } else {
                    for d in 0..num_disparities {
                        let cd = cost_volume[idx_base + d];
                        path_costs[idx_base + d] = cd;
                        aggregated[idx_base + d] = aggregated[idx_base + d].saturating_add(cd);
                    }
                }

                x += x_step;
            }
            y += y_step;
        }
    }

    fn find_best_disparity(
        &self,
        aggregated_costs: &[u32],
        x: usize,
        y: usize,
        width: usize,
        num_disparities: usize,
    ) -> i32 {
        let idx_base = (y * width + x) * num_disparities;

        let mut best_d = 0;
        let mut min_cost = u32::MAX;

        for d in 0..num_disparities {
            let cost = aggregated_costs[idx_base + d];
            if cost < min_cost {
                min_cost = cost;
                best_d = d;
            }
        }

        self.min_disparity + best_d as i32
    }
}

/// Compute stereo matching using Semi-Global Matching
pub fn stereo_sgm(left: &GrayImage, right: &GrayImage, max_disparity: i32) -> Result<DisparityMap> {
    let matcher = SgmMatcher::new().with_disparity_range(0, max_disparity);

    matcher.compute(left, right)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn create_test_stereo_pair() -> (GrayImage, GrayImage) {
        let width = 64u32;
        let height = 64u32;

        let mut left = GrayImage::new(width, height);
        let mut right = GrayImage::new(width, height);

        // Create vertical stripes with disparity
        for y in 0..height {
            for x in 0..width {
                let pattern = ((x / 8) % 2) * 200;
                left.put_pixel(x, y, Luma([pattern as u8]));

                // Shift pattern by 5 pixels for right image
                let shifted_x = x.saturating_sub(5);
                let right_pattern = ((shifted_x / 8) % 2) * 200;
                right.put_pixel(x, y, Luma([right_pattern as u8]));
            }
        }

        (left, right)
    }

    #[test]
    fn test_sgm_matcher() {
        let (left, right) = create_test_stereo_pair();

        let matcher = SgmMatcher::new()
            .with_disparity_range(0, 16)
            .with_penalties(5, 60);

        let disparity = matcher.compute(&left, &right).unwrap();

        assert_eq!(disparity.width, left.width());
        assert_eq!(disparity.height, left.height());

        println!(
            "SGM computed disparity map: {}x{}",
            disparity.width, disparity.height
        );

        // Check that disparities are within expected range
        let valid_count = disparity
            .data
            .iter()
            .filter(|&&d| (0.0..=16.0).contains(&d))
            .count();

        assert!(valid_count > 0, "Should have valid disparities");
    }

    #[test]
    fn test_sgm_border_pixels_are_invalid() {
        let (left, right) = create_test_stereo_pair();
        let matcher = SgmMatcher::new().with_disparity_range(0, 16);

        // Force the CPU path explicitly: the border masking lives there.
        let cpu_id = cv_runtime::registry()
            .expect("device registry")
            .default_cpu()
            .id();
        let runner = cv_runtime::orchestrator::RuntimeRunner::Sync(cpu_id);
        let d = matcher.compute_ctx(&left, &right, &runner).unwrap();

        let w = d.width as usize;
        let h = d.height as usize;
        // Border pixels lack a full matching window and must be NaN, never the
        // bogus `min_disparity` that a zero cost volume would report.
        for x in 0..w {
            assert!(d.data[x].is_nan(), "top border x={} not NaN", x);
            assert!(
                d.data[(h - 1) * w + x].is_nan(),
                "bottom border x={} not NaN",
                x
            );
        }
        for y in 0..h {
            assert!(d.data[y * w].is_nan(), "left border y={} not NaN", y);
            assert!(
                d.data[y * w + w - 1].is_nan(),
                "right border y={} not NaN",
                y
            );
        }
        // Pixels that can test every disparity up to 16 remain valid.
        assert!(d.data[w + 17].is_finite(), "interior pixel should be valid");
    }

    #[test]
    fn test_sgm_disparity_accuracy() {
        // Create a synthetic stereo pair by shifting an image horizontally by
        // exactly 5 pixels. SGM should recover disparity ~5 for most pixels.
        let width = 80u32;
        let height = 80u32;
        let true_disparity = 5i32;

        let mut left = GrayImage::new(width, height);
        let mut right = GrayImage::new(width, height);

        // Use a random-ish texture to give the matcher plenty of signal.
        // Simple pseudo-random via a linear congruential generator.
        let mut rng: u32 = 42;
        for y in 0..height {
            for x in 0..width {
                rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
                let val = ((rng >> 16) % 256) as u8;
                left.put_pixel(x, y, Luma([val]));
            }
        }

        // Right image is the left image shifted right by `true_disparity` pixels.
        // disparity = left_x - right_x, so if a feature at left_x appears at
        // right_x = left_x - true_disparity in the right image, then:
        // right(x, y) = left(x + true_disparity, y)
        for y in 0..height {
            for x in 0..width {
                let sx = x as i32 + true_disparity;
                let val = if sx >= 0 && sx < width as i32 {
                    left.get_pixel(sx as u32, y)[0]
                } else {
                    0
                };
                right.put_pixel(x, y, Luma([val]));
            }
        }

        let matcher = SgmMatcher::new()
            .with_disparity_range(0, 16)
            .with_penalties(10, 120);

        let disparity_map = matcher.compute(&left, &right).unwrap();

        // Check interior pixels (excluding borders where the matching window
        // and the shift itself create boundary artifacts).
        let margin = 10usize;
        let mut correct = 0usize;
        let mut total = 0usize;

        for y in margin..(height as usize - margin) {
            for x in margin..(width as usize - margin) {
                let d = disparity_map.data[y * width as usize + x];
                total += 1;
                if (d - true_disparity as f32).abs() <= 1.0 {
                    correct += 1;
                }
            }
        }

        let accuracy = correct as f64 / total as f64;
        assert!(
            accuracy > 0.7,
            "SGM disparity accuracy too low: {:.1}% of interior pixels within 1 of true disparity {}",
            accuracy * 100.0,
            true_disparity
        );
    }
}
