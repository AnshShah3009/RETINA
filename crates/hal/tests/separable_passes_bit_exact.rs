//! `gaussian_blur` and `sobel` run their row and column passes in blocks
//! (`cpu::separable`). The output must keep every bit of the plain definition
//! below: one pixel at a time, taps in order, indices clamped to the edge.

use cv_core::storage::CpuStorage;
use cv_core::{Tensor, TensorShape};
use cv_hal::context::ComputeContext;
use cv_hal::cpu::{CpuBackend, gaussian_kernel_1d};

/// Image sizes around the 16-output block and narrower than the kernels.
const SIZES: [(usize, usize); 9] = [
    (1, 1),
    (1, 9),
    (9, 1),
    (3, 4),
    (15, 7),
    (16, 16),
    (17, 5),
    (37, 23),
    (70, 41),
];

macro_rules! definition {
    ($name:ident, $t:ty) => {
        /// Rows with `kx`, then columns with `ky`, plane by plane.
        fn $name(src: &[$t], (w, h): (usize, usize), kx: &[$t], ky: &[$t]) -> Vec<$t> {
            let at = |p: usize, i: usize, k: usize, n: usize| {
                (p as isize + i as isize - (k / 2) as isize).clamp(0, n as isize - 1) as usize
            };
            let pass = |src: &[$t], f: &dyn Fn(&[$t], usize, usize) -> $t| -> Vec<$t> {
                src.chunks(w * h)
                    .flat_map(|p| (0..w * h).map(move |i| f(p, i % w, i / w)))
                    .collect()
            };
            let rows = pass(src, &|p, x, y| {
                let mut sum = 0.0;
                for (i, k) in kx.iter().enumerate() {
                    sum += p[y * w + at(x, i, kx.len(), w)] * k;
                }
                sum
            });
            pass(&rows, &|p, x, y| {
                let mut sum = 0.0;
                for (i, k) in ky.iter().enumerate() {
                    sum += p[at(y, i, ky.len(), h) * w + x] * k;
                }
                sum
            })
        }
    };
}
definition!(definition_f32, f32);
definition!(definition_f64, f64);

/// Values with full mantissas and both signs, so a changed summation order
/// would show.
fn noise(n: usize) -> Vec<f64> {
    let mut s = 0x2545_f491_4f6c_dd1du64;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 12) as f64 / (1u64 << 52) as f64 * 300.0 - 45.0
        })
        .collect()
}

#[test]
fn gaussian_blur_keeps_every_bit() {
    let cpu = CpuBackend::new().unwrap();
    for (w, h) in SIZES {
        for c in [1, 3] {
            let shape = TensorShape::new(c, h, w);
            let src64 = noise(w * h * c);
            let src32: Vec<f32> = src64.iter().map(|&v| v as f32).collect();
            let img64: Tensor<f64, CpuStorage<f64>> =
                Tensor::from_vec(src64.clone(), shape).unwrap();
            let img32: Tensor<f32, CpuStorage<f32>> =
                Tensor::from_vec(src32.clone(), shape).unwrap();
            // 4 is even: its centre is tap 2.
            for ksize in [1, 3, 4, 5, 9, 21] {
                let k = gaussian_kernel_1d(1.7f32, ksize);
                let got = cpu.gaussian_blur(&img32, 1.7, ksize).unwrap();
                let bits: Vec<u32> = got
                    .as_slice()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                let want: Vec<u32> = definition_f32(&src32, (w, h), &k, &k)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(bits, want, "f32 {c}x{h}x{w}, ksize {ksize}");

                let k = gaussian_kernel_1d(1.7f64, ksize);
                let got = cpu.gaussian_blur(&img64, 1.7, ksize).unwrap();
                let bits: Vec<u64> = got
                    .as_slice()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                let want: Vec<u64> = definition_f64(&src64, (w, h), &k, &k)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(bits, want, "f64 {c}x{h}x{w}, ksize {ksize}");
            }
        }
    }
}

#[test]
fn sobel_keeps_every_bit() {
    let cpu = CpuBackend::new().unwrap();
    let kernels: [(usize, &[f32], &[f32]); 2] = [
        (3, &[-1.0, 0.0, 1.0], &[1.0, 2.0, 1.0]),
        (5, &[-1.0, -2.0, 0.0, 2.0, 1.0], &[1.0, 4.0, 6.0, 4.0, 1.0]),
    ];
    for (w, h) in SIZES {
        for c in [1, 3] {
            let src: Vec<f32> = noise(w * h * c).iter().map(|&v| v as f32).collect();
            let img: Tensor<f32, CpuStorage<f32>> =
                Tensor::from_vec(src.clone(), TensorShape::new(c, h, w)).unwrap();
            for (ksize, deriv, smooth) in kernels {
                let (gx, gy) = cpu.sobel(&img, 1, 1, ksize).unwrap();
                for (got, kx, ky) in [(gx, deriv, smooth), (gy, smooth, deriv)] {
                    let bits: Vec<u32> = got
                        .as_slice()
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    let want: Vec<u32> = definition_f32(&src, (w, h), kx, ky)
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    assert_eq!(bits, want, "{c}x{h}x{w}, ksize {ksize}");
                }
            }
        }
    }
}
