//! GPU descriptor matching against the CPU backend, on the inputs
//! where the two used to disagree. It is an exact integer computation, so
//! the results must be identical.

use cv_core::{CpuTensor, DataType, FeatureMatch, Tensor, TensorShape};
use cv_hal::context::ComputeContext;
use cv_hal::cpu::CpuBackend;
use cv_hal::gpu::GpuContext;
use cv_hal::tensor_ext::TensorToGpu;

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
