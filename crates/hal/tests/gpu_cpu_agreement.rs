//! Inputs on which the GPU backend and the CPU backend used to disagree, or on
//! which either of them indexed outside its input.

use cv_core::storage::CpuStorage;
use cv_core::{Polygon, Tensor, TensorShape};
use cv_hal::context::ComputeContext;
use cv_hal::cpu::CpuBackend;
use cv_hal::gpu::GpuContext;
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};

type T32 = Tensor<f32, CpuStorage<f32>>;

const NAN: f32 = f32::NAN;
const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn tensor<T: Copy + std::fmt::Debug + 'static>(
    data: Vec<T>,
    (channels, height, width): (usize, usize, usize),
) -> Tensor<T, CpuStorage<T>> {
    Tensor::from_vec(data, TensorShape::new(channels, height, width)).unwrap()
}

/// The GPU volume holds the running mean the CPU one does: past the weight cap
/// the sum was divided by the capped weight, so every further frame added
/// `sample / 50`. A NaN depth is a missing measurement and changes nothing.
#[test]
fn tsdf_integration_agrees_past_the_weight_cap_and_on_nan_depth() {
    let Ok(gpu) = GpuContext::new() else { return };
    let cpu = CpuBackend::new().unwrap();
    let (nx, ny, nz) = (4, 4, 8);
    let intrinsics = [64.0, 64.0, 0.0, 0.0];
    let empty: T32 = tensor(vec![0.0; nx * ny * nz * 2], (2 * nz, ny, nx));

    let mut on_cpu = empty.clone();
    let mut on_gpu = empty.to_gpu_ctx(&gpu).unwrap();
    for frame in 0..80 {
        // The last frame has no valid pixel.
        let depth = if frame == 79 { NAN } else { 0.42 };
        let image: T32 = tensor(vec![depth; 64 * 64], (1, 64, 64));
        cpu.tsdf_integrate(&image, &IDENTITY, &intrinsics, &mut on_cpu, 0.1, 0.2)
            .unwrap();
        let image = image.to_gpu_ctx(&gpu).unwrap();
        gpu.tsdf_integrate(&image, &IDENTITY, &intrinsics, &mut on_gpu, 0.1, 0.2)
            .unwrap();
    }
    let on_gpu = on_gpu.to_cpu_ctx(&gpu).unwrap();
    let (a, b) = (on_cpu.as_slice().unwrap(), on_gpu.as_slice().unwrap());
    assert!(a.iter().any(|&w| w == 50.0), "the weight cap was reached");
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).abs() < 1e-4, "value {i}: CPU {a}, GPU {b}");
    }
}

/// The GPU context's three suppressions follow `cv2.dnn.NMSBoxes` on NaN
/// scores, as the CPU ones do (`nms_nan_scores.rs`).
#[test]
fn a_nan_score_is_never_kept_on_the_gpu() {
    let Ok(gpu) = GpuContext::new() else { return };
    #[rustfmt::skip]
    let boxes: T32 = tensor(vec![
        0.0, 0.0, 10.0, 10.0, NAN,
        1.0, 1.0, 11.0, 11.0, 0.9,
        0.0, 0.0, 10.0, 10.0, 0.95,
    ], (1, 3, 5));
    let boxes = boxes.to_gpu_ctx(&gpu).unwrap();
    assert_eq!(gpu.nms_boxes(&boxes, 0.5).unwrap(), [2]);

    #[rustfmt::skip]
    let rotated: T32 = tensor(vec![
        5.0, 5.0, 10.0, 10.0, 0.0, NAN,
        6.0, 6.0, 10.0, 10.0, 0.0, 0.9,
        5.0, 5.0, 10.0, 10.0, 0.0, 0.95,
    ], (1, 3, 6));
    let rotated = rotated.to_gpu_ctx(&gpu).unwrap();
    assert_eq!(gpu.nms_rotated_boxes(&rotated, 0.5).unwrap(), [2]);

    let square = |o: f32| {
        Polygon::new(vec![
            [o, o],
            [o + 10.0, o],
            [o + 10.0, o + 10.0],
            [o, o + 10.0],
        ])
    };
    let polygons = [square(0.0), square(1.0), square(0.0)];
    let kept = gpu.nms_polygons(&polygons, &[NAN, 0.9, 0.95], 0.5).unwrap();
    assert_eq!(kept, [2]);
}

/// `cv2.bilateralFilter` (4.13) returns the input when either sigma is not
/// positive. Both backends smoothed with a sigma of 1 instead.
#[test]
fn a_bilateral_sigma_that_is_not_positive_copies_the_input() {
    let data: Vec<f32> = (0..12 * 9).map(|i| (i * 37 % 101) as f32 / 7.0).collect();
    let image: T32 = tensor(data.clone(), (1, 9, 12));
    let cpu = CpuBackend::new().unwrap();
    let gpu = GpuContext::new().ok();
    for (color, space) in [(0.0, 2.0), (30.0, 0.0), (-1.0, -1.0), (NAN, 2.0)] {
        let out = cpu.bilateral_filter(&image, 5, color, space).unwrap();
        assert_eq!(out.as_slice().unwrap(), data, "CPU, sigmas {color} {space}");
        if let Some(gpu) = &gpu {
            let input = image.to_gpu_ctx(gpu).unwrap();
            let out = gpu.bilateral_filter(&input, 5, color, space).unwrap();
            let out = out.to_cpu_ctx(gpu).unwrap();
            assert_eq!(out.as_slice().unwrap(), data, "GPU, sigmas {color} {space}");
        }
    }
    // Control: positive sigmas do smooth.
    let out = cpu.bilateral_filter(&image, 5, 30.0, 2.0).unwrap();
    assert_ne!(out.as_slice().unwrap(), data);
}

/// Descriptors of different sizes are not comparable. Narrower train
/// descriptors were indexed out of bounds on the CPU, and any mismatch was
/// compared at the wrong offsets.
#[test]
fn descriptors_of_different_sizes_are_an_error() {
    let cpu = CpuBackend::new().unwrap();
    let gpu = GpuContext::new().ok();
    let set = |bytes: usize| tensor(vec![7u8; 3 * bytes], (1, 3, bytes));
    for (q, t) in [(32, 16), (16, 32), (32, 61)] {
        let (q, t) = (set(q), set(t));
        assert!(cpu.match_descriptors(&q, &t, 0.8).is_err());
        if let Some(gpu) = &gpu {
            let (q, t) = (q.to_gpu_ctx(gpu).unwrap(), t.to_gpu_ctx(gpu).unwrap());
            assert!(gpu.match_descriptors(&q, &t, 0.8).is_err());
        }
    }
}

/// The transform takes homogeneous points, four values each. Rows of three
/// were read four at a time, past the end of the cloud.
#[test]
fn transforming_points_without_w_is_an_error() {
    let cpu = CpuBackend::new().unwrap();
    let points: T32 = tensor(vec![1.0; 15], (1, 5, 3));
    assert!(cpu.pointcloud_transform(&points, &IDENTITY).is_err());
    if let Ok(gpu) = GpuContext::new() {
        let points = points.to_gpu_ctx(&gpu).unwrap();
        assert!(gpu.pointcloud_transform(&points, &IDENTITY).is_err());
    }
}
