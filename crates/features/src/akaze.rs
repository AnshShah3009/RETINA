//! AKAZE (Accelerated-KAZE) feature detector and descriptor
//!
//! AKAZE is a fast multi-scale feature detector and descriptor that uses
//! non-linear diffusion scale-space.

#![allow(deprecated)]

use crate::Result;
use crate::descriptor::{Descriptor, Descriptors};
use cv_core::{CpuTensor, Error, KeyPoint, KeyPoints, Tensor, storage::Storage};
use cv_hal::compute::ComputeDevice;
use cv_hal::context::ComputeContext;
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};
use rayon::prelude::*;

/// AKAZE feature detection and extraction parameters
///
/// Configuration for the AKAZE algorithm controlling scale-space parameters and
/// the non-linear diffusion method for scale-space construction.
///
/// # Parameters
///
/// * `n_octaves` - Number of octaves (pyramid levels) in the scale space
/// * `n_sublevels` - Number of sub-levels within each octave
/// * `threshold` - Detector response threshold for keypoint selection
/// * `diffusivity` - Type of non-linear diffusion to apply
///
/// # Default Values
///
/// The default parameters use 4 octaves, 4 sublevels per octave, a threshold of 0.001,
/// and Perona-Malik type 2 diffusivity, providing a good balance between computational
/// cost and feature detection quality.
#[derive(Debug, Clone)]
pub struct AkazeParams {
    /// Number of octaves (scale-space levels)
    pub n_octaves: usize,
    /// Number of sublevels within each octave
    pub n_sublevels: usize,
    /// Detector response threshold for selecting keypoints
    pub threshold: f32,
    /// Type of non-linear diffusivity for scale-space construction
    pub diffusivity: DiffusivityType,
}

// Re-export DiffusivityType from cv_hal so downstream consumers can use cv_features::DiffusivityType
pub use cv_hal::context::DiffusivityType;

impl Default for AkazeParams {
    fn default() -> Self {
        Self {
            n_octaves: 4,
            n_sublevels: 4,
            threshold: 0.001,
            diffusivity: DiffusivityType::PeronaMalik2,
        }
    }
}

/// AKAZE (Accelerated-KAZE) feature detector
///
/// Provides fast multi-scale feature detection and descriptor extraction using
/// accelerated non-linear diffusion for scale-space construction.
///
/// # Algorithm Overview
///
/// AKAZE builds a non-linear diffusion scale-space where each octave is constructed
/// by applying iterative nonlinear diffusion filters. Features are detected as
/// extrema in the determinant of the Hessian matrix across scales.
///
/// # Example
///
/// ```no_run
/// # use cv_features::akaze::{Akaze, AkazeParams};
/// # use cv_hal::cpu::CpuBackend;
/// # use cv_hal::compute::ComputeDevice;
/// # use cv_core::TensorShape;
/// # let cpu = CpuBackend::new().unwrap();
/// # let device = ComputeDevice::Cpu(&cpu);
/// let params = AkazeParams::default();
/// let akaze = Akaze::new(params);
/// // akaze.detect_ctx(&device, &image_tensor);
/// ```
pub struct Akaze {
    params: AkazeParams,
}

impl Akaze {
    /// Create a new AKAZE detector with the given parameters
    ///
    /// # Arguments
    ///
    /// * `params` - Configuration parameters controlling scale-space and detection behavior
    ///
    /// # Returns
    ///
    /// A new AKAZE detector instance ready for feature detection
    pub fn new(params: AkazeParams) -> Self {
        Self { params }
    }

    /// Detect keypoints without computing descriptors
    ///
    /// Efficiently detects AKAZE keypoints by building a non-linear diffusion scale-space
    /// and finding local extrema in the Hessian determinant.
    ///
    /// # Arguments
    ///
    /// * `ctx` - Compute device (CPU or GPU) to execute detection on
    /// * `image` - Input grayscale image tensor (u8 format, values 0-255)
    ///
    /// # Returns
    ///
    /// * `Ok(KeyPoints)` - Detected keypoints with position, scale, and response
    /// * `Err(FeatureError)` - If scale-space construction or extrema finding fails
    ///
    /// # Errors
    ///
    /// May return errors if:
    /// - GPU operations fail (memory allocation, transfer, computation)
    /// - Tensor operations fail (shape mismatch, memory access)
    /// - Image dimensions are invalid
    pub fn detect_ctx<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &self,
        ctx: &ComputeDevice,
        image: &Tensor<u8, S>,
    ) -> Result<KeyPoints>
    where
        Tensor<u8, S>: TensorToGpu<u8> + TensorToCpu<u8>,
    {
        let evolution = self.create_scale_space(ctx, image)?;
        let keypoints = self.find_extrema(&evolution)?;
        Ok(KeyPoints { keypoints })
    }

    /// Detect keypoints and compute M-SURF descriptors
    ///
    /// Full AKAZE pipeline that detects keypoints and extracts M-SURF (Modified SURF)
    /// descriptors for each detected feature.
    ///
    /// # Arguments
    ///
    /// * `ctx` - Compute device (CPU or GPU) for execution
    /// * `image` - Input grayscale image (u8, 0-255 value range)
    ///
    /// # Returns
    ///
    /// * `Ok((KeyPoints, Descriptors))` - Detected keypoints and their 64-bit M-SURF descriptors
    /// * `Err(FeatureError)` - If detection, scale-space, or descriptor computation fails
    ///
    /// # Errors
    ///
    /// May fail with same errors as [`detect_ctx`] plus:
    /// - Descriptor computation failures (accessing image derivatives, normalization)
    ///
    /// # Output Format
    ///
    /// Each descriptor is 64 bytes (8 4D vectors: dx, dy, |dx|, |dy| for 4x4 regions),
    /// normalized to zero mean and unit variance.
    pub fn detect_and_compute_ctx<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &self,
        ctx: &ComputeDevice,
        image: &Tensor<u8, S>,
    ) -> Result<(KeyPoints, Descriptors)>
    where
        Tensor<u8, S>: TensorToGpu<u8> + TensorToCpu<u8>,
    {
        let evolution = self.create_scale_space(ctx, image)?;
        let keypoints = self.find_extrema(&evolution)?;
        let descriptors = self.compute_descriptors(&evolution, &keypoints)?;
        Ok((KeyPoints { keypoints }, descriptors))
    }

    fn create_scale_space<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &self,
        ctx: &ComputeDevice,
        image: &Tensor<u8, S>,
    ) -> Result<Vec<EvolutionLevel>>
    where
        Tensor<u8, S>: TensorToGpu<u8> + TensorToCpu<u8>,
    {
        let mut evolution = Vec::new();
        let mut t = 0.0f32;

        match ctx {
            ComputeDevice::Gpu(gpu) => {
                let img_cpu = image.to_cpu().map_err(|e| {
                    Error::AlgorithmError(format!("Failed to transfer input to CPU: {}", e))
                })?;
                let img_h_w = img_cpu.shape;
                let data: Vec<f32> = img_cpu
                    .storage
                    .as_slice()
                    .unwrap()
                    .iter()
                    .map(|&v| v as f32 / 255.0)
                    .collect();
                let img_f32 = CpuTensor::from_vec(data, img_h_w).unwrap();

                // The GPU context only accepts GPU tensors, so upload before the
                // blur: passing the host tensor made every GPU call fail.
                let img_gpu = <Tensor<f32, _> as TensorToGpu<f32>>::to_gpu_ctx(&img_f32, gpu)
                    .map_err(|e| {
                        Error::AlgorithmError(format!("Failed to transfer tensor to GPU: {}", e))
                    })?;
                let mut current_gpu_f32 = gpu.gaussian_blur(&img_gpu, 1.0, 5).map_err(|e| {
                    Error::AlgorithmError(format!("Gaussian blur failed on GPU: {}", e))
                })?;
                let k = ctx.akaze_contrast_k(&current_gpu_f32).unwrap_or(0.03);

                for o in 0..self.params.n_octaves {
                    for s in 0..self.params.n_sublevels {
                        let sigma = (2.0f32)
                            .powf((o as f32) + (s as f32) / (self.params.n_sublevels as f32));
                        let esigma = sigma * sigma / 2.0;
                        let dt = esigma - t;

                        if dt > 0.0 {
                            for step_tau in fed_steps(dt) {
                                current_gpu_f32 = gpu
                                    .akaze_diffusion(
                                        &current_gpu_f32,
                                        k,
                                        step_tau,
                                        self.params.diffusivity,
                                    )
                                    .map_err(|e| {
                                        Error::AlgorithmError(format!(
                                            "Diffusion failed on GPU: {}",
                                            e
                                        ))
                                    })?;
                            }
                            t = esigma;
                        }

                        let (lx, ly, ldet) =
                            gpu.akaze_derivatives(&current_gpu_f32).map_err(|e| {
                                Error::AlgorithmError(format!("Derivatives failed on GPU: {}", e))
                            })?;

                        evolution.push(EvolutionLevel {
                            image: current_gpu_f32.to_cpu_ctx(gpu).map_err(|e| {
                                Error::AlgorithmError(format!(
                                    "Failed to transfer image to CPU: {}",
                                    e
                                ))
                            })?,
                            lx: lx.to_cpu_ctx(gpu).map_err(|e| {
                                Error::AlgorithmError(format!(
                                    "Failed to transfer lx to CPU: {}",
                                    e
                                ))
                            })?,
                            ly: ly.to_cpu_ctx(gpu).map_err(|e| {
                                Error::AlgorithmError(format!(
                                    "Failed to transfer ly to CPU: {}",
                                    e
                                ))
                            })?,
                            ldet: ldet.to_cpu_ctx(gpu).map_err(|e| {
                                Error::AlgorithmError(format!(
                                    "Failed to transfer ldet to CPU: {}",
                                    e
                                ))
                            })?,
                            sigma,
                            octave: o,
                        });
                    }
                }
            }
            ComputeDevice::Cpu(cpu) => {
                let cpu_u8 = image.to_cpu().map_err(|e| {
                    Error::AlgorithmError(format!("Failed to download image to CPU: {}", e))
                })?;
                let img_h_w = cpu_u8.shape;
                let data: Vec<f32> = cpu_u8
                    .storage
                    .as_slice()
                    .unwrap()
                    .iter()
                    .map(|&v| v as f32 / 255.0)
                    .collect();
                let img_f32 = CpuTensor::from_vec(data, img_h_w).unwrap();

                let cpu_f32 = cpu
                    .gaussian_blur(&img_f32, 1.0, 5)
                    .map_err(|e| Error::AlgorithmError(format!("Gaussian blur failed: {}", e)))?;
                let slice = cpu_f32
                    .as_slice()
                    .map_err(|e| Error::AlgorithmError(format!("Failed to get slice: {}", e)))?;
                let data: Vec<f32> = slice.to_vec();
                let mut current_f32 = CpuTensor::from_vec(data, cpu_f32.shape).map_err(|e| {
                    Error::AlgorithmError(format!("Failed to create tensor: {}", e))
                })?;

                let k = cpu.akaze_contrast_k(&current_f32).unwrap_or(0.03);

                for o in 0..self.params.n_octaves {
                    for s in 0..self.params.n_sublevels {
                        let sigma = (2.0f32)
                            .powf((o as f32) + (s as f32) / (self.params.n_sublevels as f32));
                        let esigma = sigma * sigma / 2.0;
                        let dt = esigma - t;

                        if dt > 0.0 {
                            for step_tau in fed_steps(dt) {
                                current_f32 = cpu
                                    .akaze_diffusion(
                                        &current_f32,
                                        k,
                                        step_tau,
                                        self.params.diffusivity,
                                    )
                                    .map_err(|e| {
                                        Error::AlgorithmError(format!("Diffusion failed: {}", e))
                                    })?;
                            }
                            t = esigma;
                        }

                        let (lx, ly, ldet) = cpu.akaze_derivatives(&current_f32).map_err(|e| {
                            Error::AlgorithmError(format!("Derivatives failed: {}", e))
                        })?;

                        evolution.push(EvolutionLevel {
                            image: current_f32.clone(),
                            lx,
                            ly,
                            ldet,
                            sigma,
                            octave: o,
                        });
                    }
                }
            }
            ComputeDevice::Mlx(_) => {
                // MLX backend not supported for AKAZE; fall back to CPU implementation.
                let cpu_backend = cv_hal::cpu::CpuBackend::new().ok_or_else(|| {
                    Error::AlgorithmError("CPU fallback failed: could not create CpuBackend".into())
                })?;
                return self.create_scale_space(&ComputeDevice::Cpu(&cpu_backend), image);
            }
        }

        Ok(evolution)
    }

    fn find_extrema(&self, evolution: &[EvolutionLevel]) -> Result<Vec<KeyPoint>> {
        let mut keypoints = Vec::new();
        let threshold = self.params.threshold;

        for (level_idx, curr) in evolution.iter().enumerate() {
            let level_idx = level_idx as i32;
            let (h, w) = curr.ldet.shape.hw();
            let det_slice = curr
                .ldet
                .as_slice()
                .map_err(|e| Error::AlgorithmError(format!("Failed to get det slice: {}", e)))?;

            let mut level_kps: Vec<KeyPoint> = (1..h.saturating_sub(1))
                .into_par_iter()
                .flat_map(|y| {
                    let mut row_kps = Vec::new();
                    for x in 1..w.saturating_sub(1) {
                        let val = det_slice[y * w + x];
                        if val > threshold {
                            let mut is_max = true;
                            for dy in -1..=1 {
                                for dx in -1..=1 {
                                    if dx == 0 && dy == 0 {
                                        continue;
                                    }
                                    // Use strict > to match OpenCV convention:
                                    // a pixel is a local maximum if no neighbor
                                    // is strictly greater than it.
                                    if det_slice
                                        [(y as i32 + dy) as usize * w + (x as i32 + dx) as usize]
                                        > val
                                    {
                                        is_max = false;
                                        break;
                                    }
                                }
                                if !is_max {
                                    break;
                                }
                            }

                            if is_max {
                                row_kps.push(
                                    KeyPoint::new(x as f64, y as f64)
                                        .with_size(curr.sigma as f64 * 2.0)
                                        .with_response(val as f64)
                                        .with_octave(curr.octave as i32)
                                        // Remember WHICH evolution level produced
                                        // this keypoint: deriving it from size
                                        // later truncates log2 and collapses all
                                        // sublevels onto one blur scale.
                                        .with_class_id(level_idx),
                                );
                            }
                        }
                    }
                    row_kps
                })
                .collect();

            keypoints.append(&mut level_kps);
        }

        Ok(keypoints)
    }

    fn compute_descriptors(
        &self,
        evolution: &[EvolutionLevel],
        keypoints: &[KeyPoint],
    ) -> Result<Descriptors> {
        let mut descriptors = Vec::with_capacity(keypoints.len());

        for kp in keypoints {
            // Use the level index recorded at detection time; the old
            // size.log2() reconstruction collapsed every sublevel of an
            // octave onto a single (wrong) blur scale.
            let level_idx = kp.class_id.min(evolution.len() as i32 - 1).max(0) as usize;
            let level = &evolution[level_idx];

            if let Some(desc) = self.compute_msurf_descriptor(level, kp)? {
                descriptors.push(desc);
            }
        }

        Ok(Descriptors { descriptors })
    }

    fn compute_msurf_descriptor(
        &self,
        level: &EvolutionLevel,
        kp: &KeyPoint,
    ) -> Result<Option<Descriptor>> {
        let (h, w) = level.image.shape.hw();
        let lx_slice = level
            .lx
            .as_slice()
            .map_err(|e| Error::AlgorithmError(format!("Failed to get lx slice: {}", e)))?;
        let ly_slice = level
            .ly
            .as_slice()
            .map_err(|e| Error::AlgorithmError(format!("Failed to get ly slice: {}", e)))?;

        let mut desc = vec![0u8; 64];
        let mut float_desc = [0.0f32; 64];

        let x_center = kp.x as f32;
        let y_center = kp.y as f32;
        let s = kp.size as f32;

        for i in 0..4 {
            for j in 0..4 {
                let mut sum_dx = 0.0;
                let mut sum_dy = 0.0;
                let mut sum_abs_dx = 0.0;
                let mut sum_abs_dy = 0.0;

                for x_sample in 0..5 {
                    for y_sample in 0..5 {
                        let rx = x_center + (i as f32 - 2.0 + x_sample as f32 * 0.2) * s;
                        let ry = y_center + (j as f32 - 2.0 + y_sample as f32 * 0.2) * s;

                        if rx >= 0.0 && rx < (w - 1) as f32 && ry >= 0.0 && ry < (h - 1) as f32 {
                            let idx = ry as usize * w + rx as usize;
                            let dx = lx_slice[idx];
                            let dy = ly_slice[idx];
                            sum_dx += dx;
                            sum_dy += dy;
                            sum_abs_dx += dx.abs();
                            sum_abs_dy += dy.abs();
                        }
                    }
                }

                let base = (i * 4 + j) * 4;
                float_desc[base] = sum_dx;
                float_desc[base + 1] = sum_dy;
                float_desc[base + 2] = sum_abs_dx;
                float_desc[base + 3] = sum_abs_dy;
            }
        }

        let mut norm_sq = 0.0;
        for &v in &float_desc {
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt() + 1e-7;
        for i in 0..64 {
            desc[i] = ((float_desc[i] / norm) * 128.0 + 128.0).clamp(0.0, 255.0) as u8;
        }

        Ok(Some(Descriptor::new(desc, *kp)))
    }
}

/// Step sizes that carry the diffusion forward by `time`: Fast Explicit
/// Diffusion (Grewenig et al. 2010, OpenCV's `fed_tau_by_process_time`).
///
/// An explicit step is stable up to `tau = 0.25`. A FED cycle of `n` steps
/// `0.125 / cos^2(pi (2j + 1) / (4n + 2))` contains longer ones, but is stable as
/// a whole and covers `0.25 (n^2 + n) / 3`. The same number of *equal* steps,
/// which is what this used before, is not: the steps reached 2.4 here, the
/// coarse levels oscillated and gained extrema instead of losing them.
///
/// The guarantee assumes one diffusivity per cycle. Ours is recomputed at every
/// step, so cycles are kept short (at most 8 steps) and start with their longest
/// step, whose ringing the shorter ones then damp.
fn fed_steps(time: f32) -> Vec<f32> {
    const TAU_MAX: f64 = 0.25;
    const MAX_CYCLE_STEPS: usize = 8;
    let cycle_time = |n: usize| TAU_MAX * (n * n + n) as f64 / 3.0;

    let time = time as f64;
    let cycles = (time / cycle_time(MAX_CYCLE_STEPS)).ceil().max(1.0) as usize;
    let time = time / cycles as f64;
    let n = (1..MAX_CYCLE_STEPS)
        .find(|&n| cycle_time(n) >= time)
        .unwrap_or(MAX_CYCLE_STEPS);
    let shrink = time / cycle_time(n);
    let cycle: Vec<f32> = (0..n)
        .rev()
        .map(|j| {
            let c = (std::f64::consts::PI * (2 * j + 1) as f64 / (4 * n + 2) as f64).cos();
            (shrink * TAU_MAX / (2.0 * c * c)) as f32
        })
        .collect();
    cycle.repeat(cycles)
}

/// Single evolution level in the AKAZE non-linear diffusion scale-space
///
/// Represents the state at one scale in the image pyramid, storing the current
/// image and its spatial derivatives needed for keypoint detection.
struct EvolutionLevel {
    /// Image at this evolution level (f32 format, normalized to [0,1])
    pub image: CpuTensor<f32>,
    /// Partial derivative in x direction (Sobel Lx)
    pub lx: CpuTensor<f32>,
    /// Partial derivative in y direction (Sobel Ly)
    pub ly: CpuTensor<f32>,
    /// Determinant of Hessian matrix at this level
    pub ldet: CpuTensor<f32>,
    /// Effective scale (sigma) parameter for this level
    pub sigma: f32,
    /// Octave (pyramid level) index
    pub octave: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use cv_core::{TensorShape, storage::CpuStorage};
    use cv_hal::cpu::CpuBackend;

    fn create_test_image() -> Tensor<u8, CpuStorage<u8>> {
        let size = 128usize;
        let mut data = vec![0u8; size * size];
        for y in 0..size {
            for x in 0..size {
                if ((x / 16) + (y / 16)) % 2 == 0 {
                    data[y * size + x] = 255;
                }
            }
        }
        Tensor::from_vec(data, TensorShape::new(1, size, size)).unwrap()
    }

    /// Rectangles with sharp edges and mild noise, which have the high frequencies that an unstable diffusion step amplifies.
    fn rectangles(w: usize, h: usize) -> Tensor<u8, CpuStorage<u8>> {
        let mut state = 5u64;
        let mut next = move |m: u64| -> usize {
            state = (state * 1_103_515_245 + 12_345) & 0x7fff_ffff;
            ((state >> 16) % m) as usize
        };
        let mut data = vec![128u8; w * h];
        for _ in 0..80 {
            let (x, y) = (next(w as u64), next(h as u64));
            let (rw, rh) = (next(30) + 4, next(30) + 4);
            let v = next(256) as u8;
            for row in data.chunks_mut(w).skip(y).take(rh) {
                row[x..(x + rw).min(w)].fill(v);
            }
        }
        for p in &mut data {
            *p = (*p as usize + next(7)).saturating_sub(3).min(255) as u8;
        }
        Tensor::from_vec(data, TensorShape::new(1, h, w)).unwrap()
    }

    #[test]
    fn fed_steps_cover_the_requested_time() {
        for time in [0.01f32, 0.2, 0.25, 0.5, 1.7, 6.0, 6.1, 53.0] {
            let steps = fed_steps(time);
            let sum: f32 = steps.iter().sum();
            assert!((sum - time).abs() < 1e-5 * time, "{time}: {steps:?}");
        }
        // One cycle of three steps, from OpenCV's formula with tau_max = 0.25.
        let expect = [0.663_992_64, 0.204_495_48, 0.131_511_89];
        for (a, b) in fed_steps(1.0).iter().zip(expect) {
            assert!((a - b).abs() < 1e-6, "{a} against {b}");
        }
        assert_eq!(fed_steps(1.0).len(), 3);
    }

    /// Diffusion only smooths: no level may leave the range of the one before,
    /// and each must be the solution at its evolution time. The reference
    /// integrates the same equation with explicit steps of 0.05, a fifth of the
    /// stability limit.
    #[test]
    fn scale_space_is_stable_and_converged() {
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        let akaze = Akaze::new(AkazeParams::default());
        let levels = akaze
            .create_scale_space(&device, &rectangles(160, 120))
            .unwrap();
        let range = |t: &CpuTensor<f32>| {
            let s = t.as_slice().unwrap();
            let lo = s.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            (lo, hi)
        };

        // Level 0 is at time 0.5; restart the reference from it.
        let k = {
            // The contrast is measured on the blurred input, before level 0.
            let img = rectangles(160, 120);
            let data = img.storage.as_slice().unwrap();
            let data = data.iter().map(|&v| v as f32 / 255.0).collect();
            let img = CpuTensor::from_vec(data, img.shape).unwrap();
            let blurred = cpu.gaussian_blur(&img, 1.0, 5).unwrap();
            cpu.akaze_contrast_k(&blurred).unwrap()
        };
        let mut reference = levels[0].image.clone();
        for pair in levels.windows(2) {
            let (before, after) = (&pair[0], &pair[1]);
            let time = (after.sigma * after.sigma - before.sigma * before.sigma) / 2.0;
            let steps = (time / 0.05).ceil() as usize;
            for _ in 0..steps {
                reference = cpu
                    .akaze_diffusion(
                        &reference,
                        k,
                        time / steps as f32,
                        DiffusivityType::PeronaMalik2,
                    )
                    .unwrap();
            }
            let (lo, hi) = range(&before.image);
            let (new_lo, new_hi) = range(&after.image);
            assert!(
                new_lo >= lo - 1e-4 && new_hi <= hi + 1e-4,
                "sigma {}: range [{new_lo}, {new_hi}] left [{lo}, {hi}]",
                after.sigma
            );
            let (a, b) = (
                after.image.as_slice().unwrap(),
                reference.as_slice().unwrap(),
            );
            let mse = a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / a.len() as f32;
            assert!(
                mse.sqrt() < 0.002,
                "sigma {}: {} rms from the converged solution",
                after.sigma,
                mse.sqrt()
            );
        }
    }

    /// Grey levels are scaled to `[0, 1]`, so the default threshold means what it
    /// means in OpenCV: `cv2.AKAZE_create()` finds nothing in +-3 grey levels of
    /// noise. On the raw 0..255 values the Hessian determinant is 65025 times
    /// larger, and every noise pixel passed.
    #[test]
    fn sensor_noise_is_not_a_feature() {
        let mut state = 9u64;
        let data: Vec<u8> = (0..200 * 200)
            .map(|_| {
                state = (state * 1_103_515_245 + 12_345) & 0x7fff_ffff;
                125 + ((state >> 16) % 7) as u8
            })
            .collect();
        let noise: Tensor<u8, CpuStorage<u8>> =
            Tensor::from_vec(data, TensorShape::new(1, 200, 200)).unwrap();
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        let kps = Akaze::new(AkazeParams::default())
            .detect_ctx(&device, &noise)
            .unwrap();
        assert_eq!(kps.len(), 0);
    }

    /// An image without interior pixels has no extrema; `1..h - 1` underflowed.
    #[test]
    fn an_empty_image_has_no_keypoints() {
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        for (w, h) in [(0, 0), (5, 0), (1, 1), (2, 7)] {
            let image: Tensor<u8, CpuStorage<u8>> =
                Tensor::from_vec(vec![9; w * h], TensorShape::new(1, h, w)).unwrap();
            let kps = Akaze::new(AkazeParams::default())
                .detect_ctx(&device, &image)
                .unwrap();
            assert!(kps.is_empty(), "{w}x{h}");
        }
    }

    #[test]
    fn test_akaze_detect() {
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        let tensor = create_test_image();
        let akaze = Akaze::new(AkazeParams::default());
        let kps = akaze
            .detect_ctx(&device, &tensor)
            .expect("detect_ctx failed");
        assert!(!kps.is_empty());
    }
}
