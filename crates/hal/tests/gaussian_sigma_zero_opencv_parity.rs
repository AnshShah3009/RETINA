//! A Gaussian whose `sigma` is not positive takes it from the kernel size, as
//! `cv::getGaussianKernel` does.
//!
//! `cv2.getGaussianKernel(k, sigma <= 0)` returns fixed tables for k = 1, 3,
//! 5, 7 and 9, and otherwise uses `sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8`.
//! `cv_hal::cpu::gaussian_kernel_1d` used sigma = 1 for every size, so
//! `gaussian_blur(img, 0.0, k)` was not `cv2.GaussianBlur(img, (k, k), 0)`.
//! `cv-imgproc`'s kernel already follows OpenCV's rule
//! (`cv-imgproc/tests/gaussian_sigma_zero_opencv_parity.rs`). All reference
//! values are from OpenCV 4.13.

use cv_core::storage::CpuStorage;
use cv_core::{Tensor, TensorShape};
use cv_hal::context::ComputeContext;
use cv_hal::cpu::{CpuBackend, gaussian_kernel_1d};

const TABLES: [&[f64]; 5] = [
    &[1.0],
    &[0.25, 0.5, 0.25],
    &[0.0625, 0.25, 0.375, 0.25, 0.0625],
    &[
        0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125,
    ],
    &[
        0.015625, 0.05078125, 0.1171875, 0.19921875, 0.234375, 0.19921875, 0.1171875, 0.05078125,
        0.015625,
    ],
];

/// `cv2.getGaussianKernel(11, 0, cv2.CV_64F)`, first half and centre.
const SIZE_11: [f64; 6] = [
    0.008812229292562288,
    0.027143577143479373,
    0.06511405659938269,
    0.12164907301380962,
    0.1769983568313557,
    0.20056541423882085,
];

#[test]
fn kernels_match_opencv_for_non_positive_sigma() {
    for sigma in [0.0f64, -2.0, f64::NAN] {
        for table in TABLES {
            // The tables are dyadic, so every type holds them exactly.
            assert_eq!(gaussian_kernel_1d(sigma, table.len()), table);
            let table32: Vec<f32> = table.iter().map(|&v| v as f32).collect();
            assert_eq!(gaussian_kernel_1d(sigma as f32, table.len()), table32);
        }
        let k = gaussian_kernel_1d(sigma, 11);
        let k32 = gaussian_kernel_1d(sigma as f32, 11);
        for i in 0..11 {
            let want = SIZE_11[i.min(10 - i)];
            assert!((k[i] - want).abs() < 1e-15, "f64 tap {i}: {}", k[i]);
            assert!(
                (k32[i] as f64 - want).abs() < 5e-8,
                "f32 tap {i}: {}",
                k32[i]
            );
        }
    }
}

/// `cv2.GaussianBlur(img, (k, k), 0, borderType=cv2.BORDER_REPLICATE)` on a
/// `CV_32F` impulse of 256 at (3, 3) in a 7x7 image: row 3 of the result.
#[test]
fn blur_matches_opencv_for_sigma_zero() {
    let cases: [(usize, [f32; 7]); 2] = [
        (3, [0.0, 0.0, 32.0, 64.0, 32.0, 0.0, 0.0]),
        (5, [0.0, 6.0, 24.0, 36.0, 24.0, 6.0, 0.0]),
    ];
    let mut data = vec![0.0f32; 49];
    data[3 * 7 + 3] = 256.0;
    let img: Tensor<f32, CpuStorage<f32>> =
        Tensor::from_vec(data, TensorShape::new(1, 7, 7)).unwrap();
    for (k, want) in cases {
        let out = CpuBackend::new()
            .unwrap()
            .gaussian_blur(&img, 0.0, k)
            .unwrap();
        assert_eq!(out.as_slice().unwrap()[21..28], want, "ksize {k}");
    }
}

/// Control: a positive sigma is used as given.
#[test]
fn a_positive_sigma_is_unchanged() {
    // cv2.getGaussianKernel(5, 1.0, cv2.CV_64F)
    let want = [
        0.054488684549642945,
        0.24420134200323335,
        0.40261994689424746,
        0.24420134200323335,
        0.054488684549642945,
    ];
    for (got, want) in gaussian_kernel_1d(1.0f64, 5).iter().zip(want) {
        assert!((got - want).abs() < 1e-15, "{got} for {want}");
    }
}
