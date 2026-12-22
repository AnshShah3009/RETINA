use crate::context::{
    BorderMode, ColorConversion, ComputeContext, MorphologyType, StereoMatchParams,
    TemplateMatchMethod, ThresholdType, WarpType,
};
use crate::{BackendType, Capability, ComputeBackend, DeviceId, QueueId, QueueType, Result};
use cv_core::{Float, Tensor, TensorShape, storage::Storage};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering};
use wide::*;

pub(crate) mod bilinear;
pub mod border;
pub mod canny_opencv;
pub mod hough_standard;
pub mod morph_rect;
pub mod simd;
pub mod stereo_sad;
pub mod template_match;
pub mod utils;

static NEXT_CPU_ID: AtomicU32 = AtomicU32::new(0);

#[derive(Clone, Debug)]
pub struct CpuBackend {
    device_id: DeviceId,
    num_threads: usize,
    simd_available: bool,
}

impl CpuBackend {
    pub fn new() -> Option<Self> {
        let num_threads = std::env::var("RUSTCV_CPU_THREADS")
            .ok()
            .and_then(|v| match v.parse() {
                Ok(n) => Some(n),
                Err(e) => {
                    tracing::warn!(
                        "RUSTCV_CPU_THREADS '{}' is invalid ({}), using default {}",
                        v,
                        e,
                        rayon::current_num_threads()
                    );
                    None
                }
            })
            .unwrap_or_else(rayon::current_num_threads);

        let device_id = DeviceId(NEXT_CPU_ID.fetch_add(1, Ordering::Relaxed));

        Some(Self {
            device_id,
            num_threads,
            simd_available: true,
        })
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn is_available() -> bool {
        true
    }
}

/// A zero-filled tensor of `shape`: what an operation returns for an empty
/// input whose output shape is known. It has no elements when `shape` has
/// none (a zero width, height or channel count), which is the usual case.
fn zeros_tensor<T: Float + 'static, S: cv_core::StorageFactory<T>>(
    shape: TensorShape,
    dtype: cv_core::DataType,
) -> Result<Tensor<T, S>> {
    Ok(Tensor {
        storage: S::new(shape.len(), T::ZERO).map_err(crate::Error::MemoryError)?,
        shape,
        dtype,
        _phantom: std::marker::PhantomData,
    })
}

/// OpenCV's `getGaussianKernel` tables for `sigma <= 0`. Every tap is a
/// multiple of 1/256, so all the float types hold them exactly.
fn opencv_small_gaussian(size: usize) -> Option<&'static [f32]> {
    match size {
        1 => Some(&[1.0]),
        3 => Some(&[0.25, 0.5, 0.25]),
        5 => Some(&[0.0625, 0.25, 0.375, 0.25, 0.0625]),
        7 => Some(&[
            0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125,
        ]),
        9 => Some(&[
            0.015625, 0.05078125, 0.1171875, 0.19921875, 0.234375, 0.19921875, 0.1171875,
            0.05078125, 0.015625,
        ]),
        _ => None,
    }
}

/// 1-D Gaussian kernel of `size` taps, normalised to sum to 1.
///
/// A `sigma` that is not positive (zero, negative or NaN) is taken from `size`
/// as `cv::getGaussianKernel` does: OpenCV's fixed tables for sizes 1, 3, 5, 7
/// and 9, otherwise `sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8`.
#[allow(clippy::needless_range_loop)]
pub fn gaussian_kernel_1d<T: Float>(sigma: T, size: usize) -> Vec<T> {
    let mut kernel = vec![T::ZERO; size];
    let radius = size / 2;
    let mut sum = T::ZERO;
    let two = T::from_f32(2.0);
    let sigma_eff = if sigma > T::ZERO {
        sigma
    } else if let Some(table) = opencv_small_gaussian(size) {
        return table.iter().map(|&v| T::from_f32(v)).collect();
    } else {
        // Dividing by sigma == 0 would make every tap NaN.
        T::from_f64(0.3 * ((size as f64 - 1.0) * 0.5 - 1.0) + 0.8)
    };
    for i in 0..size {
        let x = T::from_f32(i as f32 - radius as f32);
        kernel[i] = (-(x * x) / (two * sigma_eff * sigma_eff)).exp();
        sum += kernel[i];
    }
    for i in 0..size {
        kernel[i] /= sum;
    }
    kernel
}

impl ComputeBackend for CpuBackend {
    fn backend_type(&self) -> BackendType {
        BackendType::Cpu
    }

    fn name(&self) -> &str {
        "CPU"
    }

    fn device_id(&self) -> DeviceId {
        self.device_id
    }

    fn supports(&self, capability: Capability) -> bool {
        match capability {
            Capability::Compute => true,
            Capability::Simd => self.simd_available,
            Capability::TensorCore => false,
            Capability::RayTracing => false,
        }
    }

    fn queue(&self, _queue_type: QueueType) -> QueueId {
        QueueId(0)
    }

    fn preferred_queue(&self) -> QueueType {
        QueueType::Compute
    }
}

impl CpuBackend {
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn convolve_separable<T: Float + bytemuck::Pod + std::fmt::Debug>(
        &self,
        src: &[T],
        dst: &mut [T],
        w: usize,
        h: usize,
        kx: &[T],
        ky: &[T],
    ) -> Result<()> {
        // Nothing to filter. The pooled byte buffer below would be empty, and
        // an empty `Vec<u8>` is not aligned for `T`, so the cast would panic.
        if w == 0 || h == 0 {
            return Ok(());
        }
        let rx = kx.len() / 2;
        let ry = ky.len() / 2;

        let pool = cv_core::BufferPool::global();
        let required_bytes = w * h * std::mem::size_of::<T>();
        let mut intermediate_vec = pool.get(required_bytes);

        if intermediate_vec.capacity() < required_bytes {
            return Err(crate::Error::MemoryError(format!(
                "Buffer pool returned insufficient buffer for separable convolution (capacity {} < required {})",
                intermediate_vec.capacity(),
                required_bytes
            )));
        }

        intermediate_vec.resize(required_bytes, 0);
        let intermediate: &mut [T] =
            bytemuck::cast_slice_mut(&mut intermediate_vec[..required_bytes]);

        // Horizontal pass
        intermediate
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row_inter)| {
                let row_src = &src[y * w..(y + 1) * w];
                for x in 0..w {
                    let mut sum = T::ZERO;
                    for i in 0..kx.len() {
                        let sx = (x as isize + i as isize - rx as isize).clamp(0, w as isize - 1)
                            as usize;
                        sum += row_src[sx] * kx[i];
                    }
                    row_inter[x] = sum;
                }
            });

        // Vertical pass
        dst.par_chunks_mut(w).enumerate().for_each(|(y, row_dst)| {
            for x in 0..w {
                let mut sum = T::ZERO;
                for j in 0..ky.len() {
                    let sy =
                        (y as isize + j as isize - ry as isize).clamp(0, h as isize - 1) as usize;
                    sum += intermediate[sy * w + x] * ky[j];
                }
                row_dst[x] = sum;
            }
        });

        pool.return_buffer(intermediate_vec);
        Ok(())
    }
}

include!("compute_context_impl.rs");
