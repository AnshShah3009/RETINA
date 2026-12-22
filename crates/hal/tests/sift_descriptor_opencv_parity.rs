//! `compute_sift_descriptors` returns OpenCV's descriptors, on the CPU and on
//! the GPU.

use cv_core::storage::CpuStorage;
use cv_core::{Descriptors, KeyPoint, KeyPoints, Tensor, TensorShape};
use cv_hal::context::{BorderMode, ComputeContext};
use cv_hal::cpu::CpuBackend;
use cv_hal::gpu::GpuContext;
use cv_hal::tensor_ext::TensorToGpu;

const W: usize = 64;
const H: usize = 48;

/// Layer 1 of octave 0 in OpenCV's pyramid of a test pattern: an image taken to
/// have a blur of 0.5 brought to 1.6, then to 1.6 * 2^(1/3).
fn layer() -> Tensor<f32, CpuStorage<f32>> {
    let pattern = |i: usize| {
        let (x, y) = (i % W, i / W);
        ((x * x * 3 + y * y * 5 + x * y * 7) / 16 % 256) as f32
    };
    let image =
        Tensor::from_vec((0..W * H).map(pattern).collect(), TensorShape::new(1, H, W)).unwrap();
    let cpu = CpuBackend::new().unwrap();
    let next = 1.6 * 2f32.powf(1.0 / 3.0);
    let first = (1.6f32 * 1.6 - 0.25).sqrt();
    let second = (next * next - 1.6 * 1.6).sqrt();
    let blur = |image, sigma, size| {
        cpu.gaussian_blur_with_border(image, sigma, size, BorderMode::Reflect101)
            .unwrap()
    };
    blur(&blur(&image, first, 13), second, 11)
}

/// Position, blur and angle of the keypoints that [`OPENCV`] describes: one
/// between pixels, one near a corner, one upright, one wider than the image.
fn keypoints() -> KeyPoints {
    let mut keypoints = KeyPoints::new();
    for (x, y, sigma, angle) in [
        (30.4, 22.7, 2.0, 37.0),
        (5.0, 40.2, 3.0, 200.0),
        (40.0, 10.0, 1.6, 0.0),
        (33.5, 25.5, 6.0, 300.0),
    ] {
        keypoints.push(KeyPoint::new(x, y).with_size(sigma).with_angle(angle));
    }
    keypoints
}

/// `cv2.SIFT_create().compute` of OpenCV 5.1.0 on the pattern, with those
/// keypoints given as octave 0, layer 1 and twice the blur as the size.
#[rustfmt::skip]
const OPENCV: [[u8; 128]; 4] = [
    [
        97, 0, 0, 44, 94, 0, 0, 44, 92, 0, 0, 48, 109, 0, 0, 41,
        86, 0, 0, 30, 74, 1, 1, 40, 41, 0, 0, 19, 50, 1, 1, 21,
        109, 0, 0, 36, 75, 0, 0, 73, 93, 0, 0, 69, 109, 1, 0, 45,
        94, 0, 0, 31, 91, 1, 1, 50, 49, 0, 0, 18, 54, 2, 1, 31,
        109, 0, 0, 38, 63, 0, 0, 70, 101, 0, 0, 70, 109, 0, 0, 43,
        86, 0, 0, 44, 84, 0, 0, 37, 48, 0, 0, 23, 41, 1, 0, 21,
        83, 0, 0, 37, 69, 0, 0, 43, 91, 0, 0, 40, 73, 0, 0, 43,
        56, 0, 0, 35, 60, 0, 0, 24, 31, 0, 0, 19, 30, 0, 0, 11,
    ],
    [
        0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2, 0, 0, 0, 0,
        1, 0, 1, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        19, 2, 2, 25, 19, 2, 2, 23, 60, 6, 9, 103, 41, 6, 5, 90,
        21, 3, 12, 99, 15, 0, 10, 54, 0, 0, 0, 0, 0, 0, 0, 0,
        48, 1, 2, 98, 36, 1, 1, 94, 71, 0, 1, 132, 74, 1, 2, 132,
        42, 0, 14, 132, 47, 0, 12, 132, 0, 0, 2, 10, 1, 0, 3, 10,
        41, 0, 0, 106, 43, 0, 0, 103, 72, 0, 0, 132, 70, 0, 0, 132,
        70, 0, 3, 132, 54, 0, 11, 132, 5, 0, 3, 30, 3, 0, 5, 42,
    ],
    [
        1, 1, 14, 123, 33, 1, 3, 10, 3, 0, 0, 36, 34, 4, 29, 123,
        24, 1, 8, 28, 0, 0, 7, 123, 8, 1, 11, 123, 3, 0, 1, 18,
        0, 0, 15, 80, 1, 0, 21, 123, 0, 0, 8, 63, 3, 1, 34, 123,
        1, 0, 23, 123, 8, 0, 10, 64, 2, 0, 16, 81, 1, 0, 11, 98,
        0, 0, 10, 73, 0, 0, 20, 123, 1, 0, 31, 123, 1, 0, 7, 59,
        1, 0, 10, 84, 5, 0, 20, 123, 1, 0, 14, 68, 1, 0, 10, 78,
        0, 0, 15, 107, 1, 0, 7, 40, 1, 0, 7, 53, 1, 0, 17, 104,
        1, 0, 13, 79, 2, 0, 8, 57, 1, 0, 10, 45, 1, 0, 7, 44,
    ],
    [
        2, 45, 30, 1, 1, 46, 29, 0, 1, 105, 92, 0, 0, 115, 111, 0,
        0, 52, 55, 0, 0, 114, 115, 1, 0, 6, 9, 0, 0, 5, 14, 1,
        1, 51, 53, 3, 2, 55, 51, 3, 0, 115, 115, 0, 0, 115, 115, 0,
        1, 115, 115, 2, 1, 115, 115, 1, 1, 41, 72, 5, 1, 44, 71, 2,
        1, 8, 10, 1, 1, 7, 9, 1, 2, 44, 45, 3, 2, 40, 49, 2,
        2, 69, 83, 3, 2, 70, 81, 2, 2, 57, 71, 1, 1, 50, 74, 3,
        0, 0, 0, 0, 0, 0, 0, 0, 1, 5, 7, 6, 3, 6, 7, 2,
        3, 13, 12, 5, 2, 10, 14, 3, 1, 8, 6, 0, 1, 8, 8, 1,
    ],
];

fn distance(a: &[u8], b: &[u8]) -> f32 {
    assert_eq!(a.len(), b.len());
    let sum: i32 = a
        .iter()
        .zip(b)
        .map(|(&a, &b)| (i32::from(a) - i32::from(b)).pow(2))
        .sum();
    (sum as f32).sqrt()
}

/// OpenCV approximates the angle of a gradient to 0.3 degrees, which moves a
/// descriptor of length 512 by a few units.
fn assert_matches_opencv(found: &Descriptors) {
    assert_eq!(found.descriptors.len(), OPENCV.len());
    for (i, (found, expected)) in found.descriptors.iter().zip(&OPENCV).enumerate() {
        let d = distance(&found.data, expected);
        assert!(d < 6.0, "keypoint {i} is {d} from OpenCV's descriptor");
    }
}

#[test]
fn cpu_matches_opencv() {
    let cpu = CpuBackend::new().unwrap();
    assert_matches_opencv(
        &cpu.compute_sift_descriptors(&layer(), &keypoints())
            .unwrap(),
    );
}

#[test]
fn gpu_matches_opencv_and_the_cpu() {
    let gpu = match GpuContext::new() {
        Ok(gpu) => gpu,
        Err(e) => return eprintln!("skipped, no GPU: {e}"),
    };
    let image = layer();
    let on_gpu = image.to_gpu_ctx(&gpu).unwrap();
    assert_matches_opencv(&gpu.compute_sift_descriptors(&on_gpu, &keypoints()).unwrap());

    // Windows that leave the image, or have no pixel in it at all.
    let mut keypoints = keypoints();
    for i in 0..100 {
        let at = |step: usize, n: usize| (i * step % (n + 20)) as f64 - 10.3;
        let keypoint = KeyPoint::new(at(37, W), at(23, H));
        let size = 0.7 + (i % 11) as f64;
        keypoints.push(keypoint.with_size(size).with_angle(i as f64 * 25.7 - 400.0));
    }
    let cpu = CpuBackend::new().unwrap();
    let expected = cpu.compute_sift_descriptors(&image, &keypoints).unwrap();
    let found = gpu.compute_sift_descriptors(&on_gpu, &keypoints).unwrap();
    assert_eq!(found.descriptors.len(), keypoints.keypoints.len());
    for (f, e) in found.descriptors.iter().zip(&expected.descriptors) {
        let worst = f
            .data
            .iter()
            .zip(&e.data)
            .map(|(a, b)| a.abs_diff(*b))
            .max();
        assert!(worst <= Some(1), "{:?}: {worst:?}", e.keypoint);
    }
}

#[test]
fn a_keypoint_without_pixels_has_a_zero_descriptor() {
    let mut keypoints = KeyPoints::new();
    let nan = f64::NAN;
    for (x, y, size) in [
        (1e30, 5.0, 2.0),
        (-1e30, 5.0, 2.0),
        (nan, nan, nan),
        (9.0, 9.0, 0.0),
    ] {
        keypoints.push(KeyPoint::new(x, y).with_size(size));
    }
    let cpu = CpuBackend::new().unwrap();
    let found = cpu.compute_sift_descriptors(&layer(), &keypoints).unwrap();
    for d in &found.descriptors {
        assert_eq!(d.data, [0; 128]);
    }
}
