//! GPU descriptor and stereo matching against the CPU backend, on the inputs
//! where the two used to disagree. Both are exact integer computations here,
//! so the results must be identical.

use cv_core::{CpuTensor, DataType, FeatureMatch, Tensor, TensorShape, storage::Storage};
use cv_hal::context::{ComputeContext, StereoMatchMethod, StereoMatchParams};
use cv_hal::cpu::CpuBackend;
use cv_hal::gpu::GpuContext;
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};

fn gpu() -> Option<GpuContext> {
    GpuContext::new().ok()
}

fn tensor<T: Clone + Copy + std::fmt::Debug>(
    data: Vec<T>,
    h: usize,
    w: usize,
    dtype: DataType,
) -> CpuTensor<T> {
    Tensor {
        storage: cv_core::storage::CpuStorage::from_vec(data).unwrap(),
        shape: TensorShape::new(1, h, w),
        dtype,
        _phantom: std::marker::PhantomData,
    }
}

/// Deterministic bytes (xorshift).
fn noise(seed: u32, n: usize) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as u8
        })
        .collect()
}

fn matches(
    ctx: &GpuContext,
    q: &[u8],
    t: &[u8],
    bytes: usize,
    ratio: f32,
) -> [Vec<FeatureMatch>; 2] {
    let q = tensor(q.to_vec(), q.len() / bytes, bytes, DataType::U8);
    let t = tensor(t.to_vec(), t.len() / bytes, bytes, DataType::U8);
    let on_cpu = CpuBackend::new().unwrap().match_descriptors(&q, &t, ratio);
    let (q, t) = (q.to_gpu_ctx(ctx).unwrap(), t.to_gpu_ctx(ctx).unwrap());
    let on_gpu = ctx.match_descriptors(&q, &t, ratio);
    [on_cpu.unwrap().matches, on_gpu.unwrap().matches]
}

/// Descriptors are packed without padding. The shader took `size / 4` whole
/// words per descriptor, so it dropped the last bytes and read every
/// descriptor after the first from the wrong offset. AKAZE has 61 bytes.
#[test]
fn descriptors_of_any_byte_length_match_as_on_the_cpu() {
    let Some(ctx) = gpu() else { return };
    for bytes in [1, 2, 3, 4, 5, 7, 32, 61, 64] {
        let query = noise(7, 9 * bytes);
        // The queries in reverse order with one bit flipped, between noise.
        let mut train = noise(11, 5 * bytes);
        for d in query.chunks(bytes).rev() {
            train.extend_from_slice(d);
            *train.last_mut().unwrap() ^= 1;
        }
        train.extend(noise(13, 4 * bytes));
        let [cpu, gpu] = matches(&ctx, &query, &train, bytes, 0.9);
        assert_eq!(gpu, cpu, "{bytes} bytes");
        if bytes >= 32 {
            assert_eq!(cpu.len(), 9);
        }
    }
}

/// Two train descriptors equal to the query are ambiguous, one is not.
#[test]
fn ambiguous_descriptors_are_dropped_as_on_the_cpu() {
    let Some(ctx) = gpu() else { return };
    let q = [1u8, 2, 3, 4];
    let far = [0xffu8; 4];
    let twice = [q, far, q].concat();
    let once = [far, q].concat();
    for (train, found) in [(&twice[..], 0), (&once[..], 1), (&q[..], 1), (&far[..], 1)] {
        // Ratio 0 keeps an exact match and a query with a single candidate.
        for ratio in [0.0, 0.8, 1.0] {
            let [cpu, gpu] = matches(&ctx, &q, train, 4, ratio);
            assert_eq!(gpu, cpu, "train {train:?}, ratio {ratio}");
            assert_eq!(cpu.len(), found, "train {train:?}, ratio {ratio}");
        }
    }
}

/// A pixel for which every candidate falls outside the right image has no
/// match (-1). The GPU returned `min_disparity` for it, which reads as a
/// measured disparity, and compared clamped windows for candidates past the
/// right edge (negative disparities) that the CPU skips.
#[test]
fn stereo_reports_untestable_pixels_as_on_the_cpu() {
    let Some(ctx) = gpu() else { return };
    let (h, w) = (9usize, 24usize);
    let left: Vec<f32> = noise(3, h * w).iter().map(|&v| v as f32).collect();
    for shift in [10i32, 3, -3] {
        let right: Vec<f32> = (0..h * w)
            .map(|i| {
                let x = (i % w) as i32 + shift;
                if (0..w as i32).contains(&x) {
                    left[i / w * w + x as usize]
                } else {
                    0.0
                }
            })
            .collect();
        let l = tensor(left.clone(), h, w, DataType::F32);
        let r = tensor(right, h, w, DataType::F32);
        for (min_disparity, num_disparities) in [(0, 16), (8, 8), (-6, 12), (-12, 4)] {
            let params = StereoMatchParams {
                method: StereoMatchMethod::BlockMatching,
                min_disparity,
                num_disparities,
                block_size: 5,
            };
            let cpu: CpuTensor<f32> = CpuBackend::new()
                .unwrap()
                .stereo_match(&l, &r, &params)
                .unwrap();
            let gpu: cv_hal::GpuTensor<f32> = ctx
                .stereo_match(
                    &l.to_gpu_ctx(&ctx).unwrap(),
                    &r.to_gpu_ctx(&ctx).unwrap(),
                    &params,
                )
                .unwrap();
            let gpu = gpu.to_cpu_ctx(&ctx).unwrap();
            assert_eq!(
                gpu.storage.as_slice().unwrap(),
                cpu.storage.as_slice().unwrap(),
                "shift {shift}, disparities from {min_disparity}, {num_disparities} of them"
            );
        }
    }
}

/// The window has `block_size` samples a side, also when that is even, and no
/// disparities to try means no match. The GPU used one row and one column more
/// than the CPU for an even size, and took a negative count for four billion.
#[test]
fn stereo_even_blocks_and_empty_ranges_as_on_the_cpu() {
    let Some(ctx) = gpu() else { return };
    let (h, w) = (11usize, 40usize);
    let image = |seed| {
        let data = noise(seed, h * w).iter().map(|&v| v as f32).collect();
        tensor(data, h, w, DataType::F32)
    };
    let (l, r) = (image(5), image(6));
    let on_gpu = (l.to_gpu_ctx(&ctx).unwrap(), r.to_gpu_ctx(&ctx).unwrap());
    for (block_size, num_disparities) in [(1, 9), (2, 9), (4, 9), (6, 9), (5, 0), (5, -3), (12, 9)]
    {
        let params = StereoMatchParams {
            method: StereoMatchMethod::BlockMatching,
            min_disparity: -2,
            num_disparities,
            block_size,
        };
        let cpu: CpuTensor<f32> = CpuBackend::new()
            .unwrap()
            .stereo_match(&l, &r, &params)
            .unwrap();
        let gpu: cv_hal::GpuTensor<f32> = ctx.stereo_match(&on_gpu.0, &on_gpu.1, &params).unwrap();
        assert_eq!(
            gpu.to_cpu_ctx(&ctx).unwrap().storage.as_slice().unwrap(),
            cpu.storage.as_slice().unwrap(),
            "block {block_size}, {num_disparities} disparities"
        );
    }
}

/// No backend has a semi-global matcher. Both used to run block matching for
/// it, so `SgmMatcher` in cv-calib3d gave a different result with a GPU.
#[test]
fn semi_global_matching_is_refused() {
    let image = tensor(vec![1.0; 64], 8, 8, DataType::F32);
    let params = StereoMatchParams {
        method: StereoMatchMethod::SemiGlobalMatching,
        min_disparity: 0,
        num_disparities: 4,
        block_size: 1,
    };
    let cpu: cv_hal::Result<CpuTensor<f32>> = CpuBackend::new()
        .unwrap()
        .stereo_match(&image, &image, &params);
    assert!(matches!(cpu, Err(cv_hal::Error::NotSupported(_))));
    let Some(ctx) = gpu() else { return };
    let image = image.to_gpu_ctx(&ctx).unwrap();
    let gpu: cv_hal::Result<cv_hal::GpuTensor<f32>> = ctx.stereo_match(&image, &image, &params);
    assert!(matches!(gpu, Err(cv_hal::Error::NotSupported(_))));
}
