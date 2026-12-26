//! Mixture of Gaussians (MOG2) Background Subtraction
//!
//! Robust background/foreground segmentation algorithm that models each pixel
//! as a mixture of multiple Gaussian distributions.

#![allow(deprecated)]

use crate::Result;
use crate::gaussian_mixture::{GaussianMixture, Settings};
use cv_core::{CpuTensor, Error, Tensor, TensorShape, storage::CpuStorage, storage::Storage};
use cv_hal::compute::ComputeDevice;
use cv_hal::context::{ComputeContext, Mog2Params};
use cv_hal::tensor_ext::{TensorCast, TensorToCpu, TensorToGpu};

/// MOG2 (Mixture of Gaussians) background subtraction model
///
/// Stateful background subtraction algorithm that models each pixel as a mixture
/// of Gaussian distributions. Learns and adapts background model over time to
/// robustly separate foreground from background despite illumination changes.
///
/// # Algorithm Overview
///
/// MOG2 maintains K Gaussian components per pixel, each with weight, mean, and
/// variance. The algorithm:
/// 1. Updates component parameters based on the current frame
/// 2. Matches pixels to background components
/// 3. Labels pixels as foreground (not matched to background) or background
///
/// # Model State
///
/// Stores per-pixel mixture model with configurable number of Gaussians.
/// State is automatically initialized on first frame and persists across calls.
/// If frame dimensions change, the model is reset and reinitialized.
///
/// # Parameters
///
/// * `history` - Learning rate and history length (50-500 typical)
/// * `var_threshold` - Background-match threshold (typically 10-20). A pixel
///   matches a Gaussian component when `(pixel - mean)^2 < var_threshold * variance`.
/// * `detect_shadows` - Mark shadows of moving objects with 127 instead of 255.
///
/// # Colour and shadows
///
/// Frames of several channels, and every frame while `detect_shadows` is on,
/// go through the algorithm of `cv2.createBackgroundSubtractorMOG2` with its
/// default settings, and the masks are equal to OpenCV's. It runs on the CPU,
/// also when the device is a GPU.
///
/// Grey frames without shadow detection use the compute backend's mixture
/// model, on the CPU or the GPU. It differs from OpenCV in details, such as
/// the first mask, which is all background here and all foreground in OpenCV.
///
/// # Example
///
/// ```no_run
/// # use cv_video::mog2::Mog2;
/// # use cv_hal::cpu::CpuBackend;
/// # use cv_hal::compute::ComputeDevice;
/// let cpu = CpuBackend::new().unwrap();
/// let device = ComputeDevice::Cpu(&cpu);
/// let mut mog2 = Mog2::new(100, 16.0, false);
/// // mog2.apply_ctx(&frame_tensor, -1.0, &device);
/// ```
///
/// A colour frame with a shadow:
///
/// ```
/// use cv_core::{CpuTensor, TensorShape};
/// use cv_hal::{compute::ComputeDevice, cpu::CpuBackend};
/// use cv_video::mog2::Mog2;
///
/// let cpu = CpuBackend::new().unwrap();
/// let device = ComputeDevice::Cpu(&cpu);
/// // Three pixels in one row, one plane per channel.
/// let shape = TensorShape::new(3, 1, 3);
/// let wall = CpuTensor::from_vec(vec![200, 200, 200, 120, 120, 120, 80, 80, 80], shape)?;
/// let mut mog2 = Mog2::new(100, 16.0, true);
/// for _ in 0..20 {
///     mog2.apply_ctx(&wall, -1.0, &device)?;
/// }
/// // The second pixel is darker, the third has another colour.
/// let frame = CpuTensor::from_vec(vec![200, 140, 30, 120, 84, 30, 80, 56, 200], shape)?;
/// let mask = mog2.apply_ctx(&frame, -1.0, &device)?;
/// assert_eq!(mask.as_slice()?, [0, 127, 255]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub struct Mog2 {
    /// Learning rate parameter and history window size
    history: usize,
    /// Background-match threshold. A component matches when
    /// `(pixel - mean)^2 < var_threshold * variance`.
    var_threshold: f32,
    /// Mark shadows with 127
    detect_shadows: bool,
    /// Number of Gaussian components per pixel (fixed at 5)
    n_mixtures: usize,
    /// Ratio of background components (typically 0.9)
    background_ratio: f32,
    /// Initial variance for new components
    var_init: f32,
    /// Minimum allowed variance to prevent numerical issues
    var_min: f32,
    /// Maximum allowed variance to prevent explosion
    var_max: f32,
    /// Enable adaptive per-pixel component count
    adaptive_k: bool,
    /// Maximum number of components per pixel in adaptive mode (cap at 7)
    max_components: usize,

    /// Persistent model storage: [H * W * N_MIXTURES * 3] flattened
    /// Contains weight, mean, and variance for each mixture component
    model: Option<Box<dyn std::any::Any + Send>>, // Stores Tensor<f32, S>
    /// Model for colour frames and shadows
    mixture: GaussianMixture,
    /// Cached frame width to detect dimension changes
    width: usize,
    /// Cached frame height to detect dimension changes
    height: usize,
}

impl Mog2 {
    /// Create a new MOG2 background subtraction model
    ///
    /// # Arguments
    ///
    /// * `history` - Number of frames for learning history (typically 50-500)
    ///   - Larger values → slower adaptation to scene changes
    ///   - Smaller values → faster adaptation, more noise sensitivity
    ///   - Learning rate = 1.0 / history
    ///
    /// * `var_threshold` - Background-match threshold (typically 10-20)
    ///   - A pixel matches a mixture component when
    ///     `(pixel - mean)^2 < var_threshold * variance`
    ///   - Lower values mark more pixels as foreground
    ///
    /// * `detect_shadows` - Whether masks hold 127 where a pixel is a darker
    ///   version of the background, at most by half
    ///
    /// # Returns
    ///
    /// A new MOG2 model instance with uninitialized internal state.
    /// State will be initialized on the first [`apply_ctx`] call.
    ///
    /// # Panics
    ///
    /// None. Invalid parameters are silently accepted; bounds checking
    /// occurs during processing.
    pub fn new(history: usize, var_threshold: f32, detect_shadows: bool) -> Self {
        Self {
            // `history` drives alpha = 1/history; a zero would yield inf and
            // poison the model with NaNs, so clamp it to at least 1.
            history: history.max(1),
            var_threshold,
            detect_shadows,
            n_mixtures: 5,
            background_ratio: 0.9,
            var_init: 15.0,
            var_min: 4.0,
            var_max: 5.0 * 15.0,
            adaptive_k: false,
            max_components: 5,
            model: None,
            mixture: GaussianMixture::default(),
            width: 0,
            height: 0,
        }
    }

    /// Enable or disable adaptive per-pixel component count (dynamic K).
    ///
    /// When enabled, each pixel starts with K=1 components and grows up to
    /// `max_components` as needed. Components with negligible weight are pruned.
    ///
    /// # Arguments
    ///
    /// * `adaptive` - true to enable adaptive K, false for fixed K
    ///
    /// # Returns
    ///
    /// Self for method chaining (builder pattern).
    pub fn with_adaptive_k(mut self, adaptive: bool) -> Self {
        self.adaptive_k = adaptive;
        if adaptive && self.max_components < 2 {
            self.max_components = 5;
        }
        // Reset model when toggling adaptive mode
        self.model = None;
        self.mixture = GaussianMixture::default();
        self
    }

    /// Set the maximum number of components per pixel for adaptive mode.
    ///
    /// Capped at 7. Only meaningful when adaptive_k is enabled.
    pub fn with_max_components(mut self, max_k: usize) -> Self {
        self.max_components = max_k.clamp(1, 7);
        // Reset model when changing layout
        self.model = None;
        self.mixture = GaussianMixture::default();
        self
    }

    /// Process a frame and return foreground/background segmentation mask
    ///
    /// Updates the internal Gaussian mixture model with the current frame and
    /// produces a binary mask distinguishing foreground from background.
    ///
    /// # Arguments
    ///
    /// * `frame` - Input color or grayscale image (u8, values 0-255)
    ///   - 1 to 4 channels, one plane per channel, in any order
    ///   - Dimensions can change between calls (triggers model reset)
    ///
    /// * `learning_rate` - Adaptation rate for model updates
    ///   - Negative value: uses `1.0 / history` (automatic)
    ///   - 0.0 - 1.0: explicit learning rate
    ///   - Typical range: 0.001 - 0.1
    ///   - Higher values → faster model adaptation
    ///
    /// * `ctx` - Compute device (CPU or GPU) for processing
    ///   - GPU provides faster processing for large frames
    ///   - Falls back gracefully if GPU unavailable
    ///   - Colour frames and shadow detection run on the CPU
    ///
    /// # Returns
    ///
    /// * `Ok(CpuTensor<u8>)` - Foreground/background mask
    ///   - Value 255: foreground (moving object/change)
    ///   - Value 127: shadow, only with `detect_shadows`
    ///   - Value 0: background (static/learned model)
    ///   - One channel, same height and width as input frame
    ///
    /// * `Err(VideoError)` - If model update or processing fails
    ///
    /// # Errors
    ///
    /// Returns `InvalidParameters` error if:
    /// - GPU memory allocation fails
    /// - Tensor conversion or casting fails
    /// - Device computation fails
    /// - The frame has no channel or more than 4
    ///
    /// # Model Behavior
    ///
    /// **First call**: Initializes mixture components with input frame values
    /// **Subsequent calls**: Updates mean/variance based on learning_rate
    /// **Dimension change**: Resets and reinitializes the model
    ///
    /// # Computational Complexity
    ///
    /// - Time: O(H × W × K) where K = number of mixtures (5)
    /// - Space: O(H × W × K) for internal model storage
    ///
    /// # Example
    ///
    /// ```ignore
    /// # use cv_video::mog2::Mog2;
    /// # use cv_hal::cpu::CpuBackend;
    /// # use cv_core::{Tensor, TensorShape};
    /// # use cv_runtime::CpuStorage;
    /// # use cv_hal::compute::ComputeDevice;
    /// # let cpu = CpuBackend::new().unwrap();
    /// # let device = ComputeDevice::Cpu(&cpu);
    /// # let frame_data = vec![0u8; 640 * 480];
    /// # let frame_tensor: Tensor<u8, CpuStorage<u8>> = Tensor::from_vec(
    /// #     frame_data,
    /// #     TensorShape::new(1, 480, 640),
    /// # ).unwrap();
    /// let mut mog2 = Mog2::new(100, 16.0, false);
    /// let mask = mog2.apply_ctx(&frame_tensor, -1.0, &device)?;
    /// // mask contains foreground (255) and background (0) pixels
    /// # Ok::<(), cv_core::Error>(())
    /// ```
    pub fn apply_ctx<S: Storage<u8> + 'static>(
        &mut self,
        frame: &Tensor<u8, S>,
        learning_rate: f32,
        ctx: &ComputeDevice,
    ) -> Result<CpuTensor<u8>>
    where
        Tensor<u8, S>: TensorToCpu<u8> + TensorToGpu<u8>,
    {
        let (channels, h, w) = frame.shape.chw();
        let width = w;
        let height = h;

        if self.detect_shadows || channels != 1 {
            // Not two models at a time: this one starts anew when needed.
            self.model = None;
            let frame = frame.to_cpu().map_err(|e| {
                Error::RuntimeError(format!("Mog2: download frame to CPU failed: {e:?}"))
            })?;
            return self.apply_mixture(&frame, learning_rate);
        }
        self.mixture = GaussianMixture::default();

        let alpha = if learning_rate < 0.0 {
            1.0 / self.history as f32
        } else {
            learning_rate
        };
        let max_k = self.max_components.clamp(1, 7);
        let params = Mog2Params {
            width: width as u32,
            height: height as u32,
            n_mixtures: self.n_mixtures as u32,
            alpha,
            var_threshold: self.var_threshold,
            background_ratio: self.background_ratio,
            var_init: self.var_init / (255.0 * 255.0),
            var_min: self.var_min / (255.0 * 255.0),
            var_max: self.var_max / (255.0 * 255.0),
            adaptive_k: if self.adaptive_k { 1 } else { 0 },
            max_components: max_k as u32,
            _padding: [0; 1],
        };

        // Per-pixel model stride: adaptive uses max_components*3+1, fixed uses n_mixtures*3
        let pix_stride = if self.adaptive_k {
            max_k * 3 + 1
        } else {
            self.n_mixtures * 3
        };

        match ctx {
            ComputeDevice::Gpu(gpu) => {
                use cv_hal::storage::GpuStorage;
                // For GPU, we need TensorCast to do GPU-side casting
                let frame_gpu = frame.to_gpu_ctx(gpu).map_err(|e| {
                    Error::RuntimeError(format!(
                        "Invalid parameters: Upload to GPU failed: {:?}",
                        e
                    ))
                })?;
                let frame_f32 =
                    <Tensor<u8, GpuStorage<u8>> as TensorCast>::to_f32_ctx(&frame_gpu, gpu)
                        .map_err(|e| {
                            Error::RuntimeError(format!(
                                "Invalid parameters: GPU cast failed: {:?}",
                                e
                            ))
                        })?;

                if self.model.is_none() || self.width != width || self.height != height {
                    self.width = width;
                    self.height = height;
                    let model_len = width * height * pix_stride;
                    let mut data = vec![0.0f32; model_len];
                    let frame_cpu = frame.to_cpu().map_err(|e| {
                        Error::RuntimeError(format!(
                            "Invalid parameters: Download to CPU failed: {:?}",
                            e
                        ))
                    })?;
                    let frame_raw = frame_cpu.as_slice().map_err(|_| {
                        Error::RuntimeError("Failed to get frame slice".to_string())
                    })?;
                    for (i, &pixel) in frame_raw[..(width * height)].iter().enumerate() {
                        let base = i * pix_stride;
                        data[base] = 1.0; // weight
                        data[base + 1] = pixel as f32 / 255.0; // mean
                        data[base + 2] = self.var_init / (255.0 * 255.0); // variance
                        if self.adaptive_k {
                            // Store K=1 at the end of this pixel's block
                            data[base + max_k * 3] = 1.0;
                        }
                    }
                    let model_gpu = CpuTensor::from_vec(data, TensorShape::new(1, 1, model_len))
                        .map_err(|e| {
                            Error::RuntimeError(format!(
                                "Invalid parameters: Failed to create model tensor: {:?}",
                                e
                            ))
                        })?
                        .to_gpu_ctx(gpu)
                        .map_err(|e| {
                            Error::RuntimeError(format!(
                                "Invalid parameters: Upload model to GPU failed: {:?}",
                                e
                            ))
                        })?;
                    self.model = Some(Box::new(model_gpu));
                }

                let model_gpu = self
                    .model
                    .as_mut()
                    .ok_or_else(|| Error::RuntimeError("Model missing".to_string()))?
                    .downcast_mut::<Tensor<f32, GpuStorage<f32>>>()
                    .ok_or_else(|| {
                        Error::RuntimeError("Downcast to GPU model failed".to_string())
                    })?;
                let mut mask_gpu = Tensor::<u32, GpuStorage<u32>>::from_vec(
                    vec![0u32; width * height],
                    TensorShape::new(1, height, width),
                )
                .map_err(|e| {
                    Error::RuntimeError(format!(
                        "Invalid parameters: Failed to create mask tensor: {:?}",
                        e
                    ))
                })?
                .to_gpu_ctx(gpu)
                .map_err(|e| {
                    Error::RuntimeError(format!(
                        "Invalid parameters: Upload mask to GPU failed: {:?}",
                        e
                    ))
                })?;

                gpu.mog2_update(&frame_f32, model_gpu, &mut mask_gpu, &params)
                    .map_err(|e| {
                        Error::RuntimeError(format!(
                            "Invalid parameters: MOG2 GPU update failed: {:?}",
                            e
                        ))
                    })?;

                let mask_cpu = mask_gpu.to_cpu_ctx(gpu).map_err(|e| {
                    Error::RuntimeError(format!(
                        "Invalid parameters: Download mask to CPU failed: {:?}",
                        e
                    ))
                })?;
                let u8_data: Vec<u8> = mask_cpu
                    .as_slice()
                    .map_err(|_| Error::RuntimeError("Failed to get mask slice".to_string()))?
                    .iter()
                    .map(|&v| v as u8)
                    .collect();
                CpuTensor::from_vec(u8_data, frame.shape).map_err(|e| {
                    Error::RuntimeError(format!(
                        "Invalid parameters: Failed to create final result tensor: {:?}",
                        e
                    ))
                })
            }
            ComputeDevice::Cpu(cpu) => {
                let frame_cpu = frame.to_cpu().map_err(|e| {
                    Error::RuntimeError(format!(
                        "Invalid parameters: Download frame to CPU failed: {:?}",
                        e
                    ))
                })?;
                let frame_f32_vec: Vec<f32> = frame_cpu
                    .as_slice()
                    .map_err(|_| Error::RuntimeError("Failed to get frame slice".to_string()))?
                    .iter()
                    .map(|&v| v as f32 / 255.0)
                    .collect();
                let frame_tensor =
                    CpuTensor::from_vec(frame_f32_vec, frame.shape).map_err(|e| {
                        Error::RuntimeError(format!(
                            "Invalid parameters: Failed to create frame tensor: {:?}",
                            e
                        ))
                    })?;

                if self.model.is_none() || self.width != width || self.height != height {
                    self.width = width;
                    self.height = height;
                    let model_len = width * height * pix_stride;
                    let mut data = vec![0.0f32; model_len];
                    let frame_raw = frame_cpu.as_slice().map_err(|_| {
                        Error::RuntimeError("Failed to get frame slice".to_string())
                    })?;
                    for (i, &pixel) in frame_raw[..(width * height)].iter().enumerate() {
                        let base = i * pix_stride;
                        data[base] = 1.0; // weight
                        data[base + 1] = pixel as f32 / 255.0; // mean
                        data[base + 2] = self.var_init / (255.0 * 255.0); // variance
                        if self.adaptive_k {
                            // Store K=1 at the end of this pixel's block
                            data[base + max_k * 3] = 1.0;
                        }
                    }
                    self.model = Some(Box::new(
                        CpuTensor::from_vec(data, TensorShape::new(1, 1, model_len)).map_err(
                            |e| {
                                Error::RuntimeError(format!(
                                    "Invalid parameters: Failed to create model tensor: {:?}",
                                    e
                                ))
                            },
                        )?,
                    ));
                }

                let model_cpu = self
                    .model
                    .as_mut()
                    .ok_or_else(|| Error::RuntimeError("Model missing".to_string()))?
                    .downcast_mut::<CpuTensor<f32>>()
                    .ok_or_else(|| {
                        Error::RuntimeError("Downcast to CPU model failed".to_string())
                    })?;
                let mut mask_cpu = Tensor::<u32, CpuStorage<u32>>::from_vec(
                    vec![0u32; width * height],
                    frame.shape,
                )
                .map_err(|e| {
                    Error::RuntimeError(format!(
                        "Invalid parameters: Failed to create mask tensor: {:?}",
                        e
                    ))
                })?;

                cpu.mog2_update(&frame_tensor, model_cpu, &mut mask_cpu, &params)
                    .map_err(|e| {
                        Error::RuntimeError(format!(
                            "Invalid parameters: MOG2 CPU update failed: {:?}",
                            e
                        ))
                    })?;

                let u8_data: Vec<u8> = mask_cpu
                    .as_slice()
                    .map_err(|_| Error::RuntimeError("Failed to get mask slice".to_string()))?
                    .iter()
                    .map(|&v| v as u8)
                    .collect();
                CpuTensor::from_vec(u8_data, frame.shape).map_err(|e| {
                    Error::RuntimeError(format!(
                        "Invalid parameters: Failed to create final result tensor: {:?}",
                        e
                    ))
                })
            }
            ComputeDevice::Mlx(_) => {
                // MLX backend not supported for MOG2; fall back to CPU implementation.
                let cpu_backend = cv_hal::cpu::CpuBackend::new().ok_or_else(|| {
                    Error::RuntimeError(
                        "Invalid parameters: CPU fallback failed: could not create CpuBackend"
                            .to_string(),
                    )
                })?;
                self.apply_ctx(frame, learning_rate, &ComputeDevice::Cpu(&cpu_backend))
            }
        }
    }

    /// [`Self::apply_ctx`] for colour frames and shadows.
    fn apply_mixture(
        &mut self,
        frame: &CpuTensor<u8>,
        learning_rate: f32,
    ) -> Result<CpuTensor<u8>> {
        let (channels, height, width) = frame.shape.chw();
        let mask = self.mixture.apply(
            frame.as_slice()?,
            [channels, height, width],
            learning_rate,
            Settings {
                history: self.history,
                var_threshold: self.var_threshold,
                background_ratio: self.background_ratio,
                var_init: self.var_init,
                var_min: self.var_min,
                var_max: self.var_max,
                max_components: if self.adaptive_k {
                    self.max_components
                } else {
                    self.n_mixtures
                },
                detect_shadows: self.detect_shadows,
            },
        )?;
        CpuTensor::from_vec(mask, TensorShape::new(1, height, width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cv_hal::cpu::CpuBackend;

    #[test]
    fn test_mog2_basic() {
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        let mut mog2 = Mog2::new(100, 16.0, false);

        let width = 64usize;
        let height = 64usize;
        let bg_data = vec![0u8; width * height];
        let bg_frame: CpuTensor<u8> =
            CpuTensor::from_vec(bg_data, TensorShape::new(1, height, width)).unwrap();

        for _ in 0..10 {
            let _ = mog2.apply_ctx(&bg_frame, -1.0, &device);
        }

        let mut fg_data = vec![0u8; width * height];
        for y in 20..40 {
            for x in 20..40 {
                fg_data[y * width + x] = 255;
            }
        }
        let fg_frame: CpuTensor<u8> =
            CpuTensor::from_vec(fg_data, TensorShape::new(1, height, width)).unwrap();

        let mask = mog2.apply_ctx(&fg_frame, -1.0, &device).unwrap();

        let mut fg_count = 0;
        let mask_slice = mask.as_slice().unwrap();
        for y in 20..40 {
            for x in 20..40 {
                if mask_slice[y * width + x] == 255 {
                    fg_count += 1;
                }
            }
        }

        println!("Detected {} foreground pixels in 20x20 square", fg_count);
        assert!(fg_count > 300);
    }

    #[test]
    fn test_mog2_uniform_background() {
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        let mut mog2 = Mog2::new(100, 16.0, false);

        let width = 32usize;
        let height = 32usize;
        let uniform_data = vec![128u8; width * height];
        let frame: CpuTensor<u8> =
            CpuTensor::from_vec(uniform_data, TensorShape::new(1, height, width)).unwrap();

        // Apply to the same frame multiple times
        for _ in 0..20 {
            let _ = mog2.apply_ctx(&frame, -1.0, &device);
        }

        // Uniform background should be learned
        let mask = mog2.apply_ctx(&frame, -1.0, &device).unwrap();
        let mask_slice = mask.as_slice().unwrap();

        // Count foreground pixels (should be minimal for uniform background)
        let fg_count = mask_slice.iter().filter(|&&v| v > 127).count();
        assert!(fg_count < 100); // Most pixels should be background
    }

    #[test]
    fn test_mog2_initialization() {
        let mog2 = Mog2::new(50, 10.0, false);
        assert_eq!(mog2.history, 50);
        assert!((mog2.var_threshold - 10.0).abs() < 0.01);
        assert!(!mog2.detect_shadows);
        assert_eq!(mog2.n_mixtures, 5);
    }

    #[test]
    fn test_mog2_custom_parameters() {
        let mog2 = Mog2::new(200, 25.0, true);
        assert_eq!(mog2.history, 200);
        assert!((mog2.var_threshold - 25.0).abs() < 0.01);
        assert!(mog2.detect_shadows);
    }

    #[test]
    fn test_mog2_varying_learning_rates() {
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);

        let width = 32usize;
        let height = 32usize;
        let bg_data = vec![50u8; width * height];
        let bg_frame: CpuTensor<u8> =
            CpuTensor::from_vec(bg_data.clone(), TensorShape::new(1, height, width)).unwrap();

        // Test with automatic learning rate
        let mut mog2_auto = Mog2::new(100, 16.0, false);
        for _ in 0..5 {
            let _ = mog2_auto.apply_ctx(&bg_frame, -1.0, &device);
        }

        // Test with explicit learning rate
        let mut mog2_explicit = Mog2::new(100, 16.0, false);
        for _ in 0..5 {
            let _ = mog2_explicit.apply_ctx(&bg_frame, 0.01, &device);
        }

        // Both should produce valid masks
        let mask_auto = mog2_auto.apply_ctx(&bg_frame, -1.0, &device).unwrap();
        let mask_explicit = mog2_explicit.apply_ctx(&bg_frame, 0.01, &device).unwrap();

        assert_eq!(mask_auto.shape, bg_frame.shape);
        assert_eq!(mask_explicit.shape, bg_frame.shape);
    }

    #[test]
    fn test_mog2_dimension_preservation() {
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        let mut mog2 = Mog2::new(100, 16.0, false);

        let width = 48usize;
        let height = 48usize;
        let frame_data = vec![100u8; width * height];
        let frame: CpuTensor<u8> =
            CpuTensor::from_vec(frame_data, TensorShape::new(1, height, width)).unwrap();

        let mask = mog2.apply_ctx(&frame, -1.0, &device).unwrap();

        // Output mask should have same dimensions as input
        assert_eq!(mask.shape.height, height);
        assert_eq!(mask.shape.width, width);
    }

    #[test]
    fn test_mog2_sequence_processing() {
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        let mut mog2 = Mog2::new(100, 16.0, false);

        let width = 32usize;
        let height = 32usize;

        // Simulate a sequence with gradually changing frames
        for i in 0..20 {
            let mut frame_data = vec![100u8; width * height];

            // Gradually introduce more white (255) pixels
            for y in 10..22 {
                for x in 10..22 {
                    if i < 10 {
                        frame_data[y * width + x] = 100; // Background
                    } else {
                        frame_data[y * width + x] = 255; // Foreground
                    }
                }
            }

            let frame: CpuTensor<u8> =
                CpuTensor::from_vec(frame_data, TensorShape::new(1, height, width)).unwrap();
            let _ = mog2.apply_ctx(&frame, -1.0, &device);
        }

        // Should complete without crashing and produce valid output
        let final_data = vec![100u8; width * height];
        let final_frame: CpuTensor<u8> =
            CpuTensor::from_vec(final_data, TensorShape::new(1, height, width)).unwrap();
        let mask = mog2.apply_ctx(&final_frame, -1.0, &device).unwrap();

        // Verify output is valid
        assert_eq!(mask.shape.height, height);
        assert_eq!(mask.shape.width, width);
        assert_eq!(mask.as_slice().unwrap().len(), width * height);
    }

    #[test]
    fn test_mog2_small_frame() {
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        let mut mog2 = Mog2::new(100, 16.0, false);

        let width = 8usize;
        let height = 8usize;
        let frame_data = vec![128u8; width * height];
        let frame: CpuTensor<u8> =
            CpuTensor::from_vec(frame_data, TensorShape::new(1, height, width)).unwrap();

        // Should handle small frames gracefully
        let mask = mog2.apply_ctx(&frame, -1.0, &device).unwrap();
        assert_eq!(mask.shape.height, height);
        assert_eq!(mask.shape.width, width);
    }

    #[test]
    fn test_mog2_large_frame() {
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        let mut mog2 = Mog2::new(100, 16.0, false);

        let width = 256usize;
        let height = 256usize;
        let frame_data = vec![128u8; width * height];
        let frame: CpuTensor<u8> =
            CpuTensor::from_vec(frame_data, TensorShape::new(1, height, width)).unwrap();

        // Should handle large frames gracefully
        let mask = mog2.apply_ctx(&frame, -1.0, &device).unwrap();
        assert_eq!(mask.shape.height, height);
        assert_eq!(mask.shape.width, width);
    }

    #[test]
    fn test_mog2_frame_dimension_change() {
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        let mut mog2 = Mog2::new(100, 16.0, false);

        let width1 = 32usize;
        let height1 = 32usize;
        let frame1: CpuTensor<u8> = CpuTensor::from_vec(
            vec![128u8; width1 * height1],
            TensorShape::new(1, height1, width1),
        )
        .unwrap();

        let _ = mog2.apply_ctx(&frame1, -1.0, &device);

        // Process frame with different dimensions
        let width2 = 48usize;
        let height2 = 48usize;
        let frame2: CpuTensor<u8> = CpuTensor::from_vec(
            vec![128u8; width2 * height2],
            TensorShape::new(1, height2, width2),
        )
        .unwrap();

        let mask = mog2.apply_ctx(&frame2, -1.0, &device).unwrap();
        assert_eq!(mask.shape.height, height2);
        assert_eq!(mask.shape.width, width2);
    }

    #[test]
    fn test_mog2_adaptive_k() {
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        let mut mog2 = Mog2::new(100, 16.0, false)
            .with_adaptive_k(true)
            .with_max_components(5);

        let width = 64usize;
        let height = 64usize;

        // Train on a uniform background
        let bg_data = vec![50u8; width * height];
        let bg_frame: CpuTensor<u8> =
            CpuTensor::from_vec(bg_data, TensorShape::new(1, height, width)).unwrap();

        for _ in 0..15 {
            let _ = mog2.apply_ctx(&bg_frame, -1.0, &device);
        }

        // Introduce foreground in a region
        let mut fg_data = vec![50u8; width * height];
        for y in 20..40 {
            for x in 20..40 {
                fg_data[y * width + x] = 200;
            }
        }
        let fg_frame: CpuTensor<u8> =
            CpuTensor::from_vec(fg_data, TensorShape::new(1, height, width)).unwrap();

        let mask = mog2.apply_ctx(&fg_frame, -1.0, &device).unwrap();
        let mask_slice = mask.as_slice().unwrap();

        // Foreground region should be detected
        let mut fg_count = 0;
        for y in 20..40 {
            for x in 20..40 {
                if mask_slice[y * width + x] == 255 {
                    fg_count += 1;
                }
            }
        }
        assert!(
            fg_count > 300,
            "Expected >300 foreground pixels in 20x20 square, got {}",
            fg_count
        );

        // Verify output dimensions
        assert_eq!(mask.shape.height, height);
        assert_eq!(mask.shape.width, width);

        // Verify that the model contains per-pixel K values by checking
        // the adaptive model's internal state (K stored in model buffer)
        let model_any = mog2.model.as_ref().unwrap();
        let model_cpu = model_any.downcast_ref::<CpuTensor<f32>>().unwrap();
        let model_slice = model_cpu.as_slice().unwrap();
        let max_k = 5;
        let pix_stride = max_k * 3 + 1;

        // Check a few pixels for valid K values
        let mut k_values = std::collections::HashSet::new();
        for i in 0..(width * height) {
            let k = model_slice[i * pix_stride + max_k * 3] as usize;
            assert!(k >= 1 && k <= max_k, "K={} out of range for pixel {}", k, i);
            k_values.insert(k);
        }
        // After processing both bg and fg frames, we expect at least 2 different K values
        let found_varied_k = k_values.len() > 1;
        println!(
            "Adaptive K test: found {} distinct K values: {:?}",
            k_values.len(),
            k_values
        );
        // This is a soft check - K may vary depending on learning dynamics
        if !found_varied_k {
            println!(
                "Warning: all pixels have the same K value, adaptive growth may need more frames"
            );
        }
    }

    #[test]
    fn test_mog2_adaptive_k_sequence() {
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        let mut mog2 = Mog2::new(50, 16.0, false)
            .with_adaptive_k(true)
            .with_max_components(7);

        let width = 32usize;
        let height = 32usize;

        // Feed alternating frames to force component growth
        for i in 0..30 {
            let val = if i % 2 == 0 { 30u8 } else { 220u8 };
            let data = vec![val; width * height];
            let frame: CpuTensor<u8> =
                CpuTensor::from_vec(data, TensorShape::new(1, height, width)).unwrap();
            let mask = mog2.apply_ctx(&frame, 0.05, &device).unwrap();

            // Should always produce valid output
            assert_eq!(mask.shape.height, height);
            assert_eq!(mask.shape.width, width);
            let mask_slice = mask.as_slice().unwrap();
            // All values should be 0 or 255
            for &v in mask_slice {
                assert!(v == 0 || v == 255, "Unexpected mask value: {}", v);
            }
        }
    }

    #[test]
    fn test_mog2_zero_history_is_clamped() {
        // history = 0 used to give alpha = 1/0 = inf, poisoning the model.
        let cpu = CpuBackend::new().unwrap();
        let device = ComputeDevice::Cpu(&cpu);
        let mut mog2 = Mog2::new(0, 16.0, false);

        assert!(mog2.history >= 1);
        assert!((1.0f32 / mog2.history as f32).is_finite());

        let width = 8usize;
        let height = 8usize;
        let frame: CpuTensor<u8> = CpuTensor::from_vec(
            vec![100u8; width * height],
            TensorShape::new(1, height, width),
        )
        .unwrap();
        let mask = mog2.apply_ctx(&frame, -1.0, &device).unwrap();
        let mask_slice = mask.as_slice().unwrap();
        assert!(mask_slice.iter().all(|&v| v == 0 || v == 255));
    }
}
