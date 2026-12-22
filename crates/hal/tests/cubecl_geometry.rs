//! The CubeCL image geometry kernels against OpenCV and the CPU backend.
//!
//! Every operation is held to `cv2` 4.13 (IPP off) at a few pixels chosen to
//! reach every corner and edge, and then, where the CPU backend implements it,
//! to that backend at every pixel of images of awkward sizes. The CPU backend
//! has no `remap` or `undistort`, and one filter in `resize_with`, so there
//! OpenCV is the only reference.
//!
//! Every check runs on the wgpu runtime, and on CUDA as well when the build
//! links it (`--features cubecl-cuda`) and the machine has a device.
//!
//! The ignored `timings` test prints how these kernels compare with the
//! hand-written WGSL ones:
//!
//!   cargo test -p cv-hal --features cubecl-cuda --test cubecl_geometry \
//!     -- --ignored --nocapture

#![cfg(feature = "cubecl")]

use std::hint::black_box;
use std::time::{Duration, Instant};

use BorderMode::{Constant, Reflect, Reflect101, Replicate, Wrap};
use Interpolation::{Cubic, Lanczos, Linear, Nearest};
use MorphologyType::{Close, Dilate, Erode, Open};
use cubecl::std::tensor::TensorHandle;
use cubecl_wgpu::WgpuDevice;
use cv_core::{CameraIntrinsics, CpuTensor, Distortion, Tensor, TensorShape};
use cv_hal::context::{
    BorderMode, ColorConversion, ComputeContext, Interpolation, MorphologyType, ThresholdType,
    WarpType,
};
use cv_hal::cpu::CpuBackend;
use cv_hal::gpu::GpuContext;
use cv_hal::gpu_kernels::cubecl_advanced::AdvancedContext;
use cv_hal::gpu_kernels::cubecl_geometry as geo;
use cv_hal::gpu_kernels::cubecl_launch as launch;
use cv_hal::gpu_kernels::cubecl_proto as proto;
use cv_hal::tensor_ext::TensorToGpu;

// ------------------------------------------------------------------ helpers

/// Size of the image most OpenCV values were taken from.
const W: usize = 37;
const H: usize = 35;

/// The `(x, y)` sampled where the output has the size of the image.
#[rustfmt::skip]
const AT: [(usize, usize); 12] = [
    (0, 0), (36, 0), (0, 34), (36, 34), (1, 2), (18, 0),
    (0, 17), (15, 16), (16, 15), (31, 32), (20, 9), (5, 33),
];

/// The `(x, y)` sampled where the output has a size `(w, h)` of its own.
fn at_size((w, h): (usize, usize)) -> [(usize, usize); 10] {
    [
        (0, 0),
        (w - 1, 0),
        (0, h - 1),
        (w - 1, h - 1),
        (w / 2, h / 2),
        (w / 3, h / 4),
        (w * 2 / 3, h / 5),
        (w / 5, h * 2 / 3),
        (w * 3 / 4, h * 3 / 4),
        (1.min(w - 1), h / 2),
    ]
}

/// Worst accepted distance from OpenCV, in grey levels of a 0..=255 image:
/// the reference values have four decimals.
const TOL: f32 = 2e-3;

/// `(height, width)` that are awkward for a 16-pixel tile or a border: one
/// pixel, one row, one column, smaller than a kernel, one short of a tile, a
/// whole number of tiles, one past, and wide enough for a dozen.
const SIZES: [(usize, usize); 9] = [
    (1, 1),
    (1, 23),
    (19, 1),
    (3, 5),
    (15, 16),
    (16, 17),
    (17, 15),
    (48, 64),
    (45, 201),
];

const BORDERS: [BorderMode<f32>; 5] = [Constant(7.5), Replicate, Reflect, Reflect101, Wrap];
const INTERPOLATIONS: [Interpolation; 4] = [Nearest, Linear, Cubic, Lanczos];

/// LCG texture (`s = s*1664525 + 1013904223`, value = `s >> 24`, seed 7), the
/// generator of `cubecl_image.rs`.
fn texture(n: usize) -> Vec<f32> {
    let mut s = 7u32;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 24) as f32
        })
        .collect()
}

/// The same texture with a fractional part, so no value is a whole grey level.
fn fractional(n: usize) -> Vec<f32> {
    let t = texture(n + 1);
    (0..n).map(|i| t[i] + t[i + 1] / 256.0).collect()
}

/// Any f32 bit pattern, every exponent equally likely.
fn any_bits(n: usize) -> Vec<f32> {
    let mut s = 17u64;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            f32::from_bits((s >> 32) as u32)
        })
        .collect()
}

/// Signed zeros, infinities, NaNs, subnormals and the values around them.
fn specials() -> Vec<f32> {
    [
        0u32,
        0x8000_0000,
        0x0000_0001,
        0x8000_0001,
        0x8000_0003,
        0x0012_3456,
        0x8040_0000,
        0x007f_ffff,
        0x807f_ffff,
        0x0080_0000,
        0x8080_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x42c8_0000,
        0x437f_0000,
        0x7f7f_ffff,
        0xff7f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0000,
        0xffc0_0001,
        0x7f80_0001,
        0x7fa0_0000,
    ]
    .map(f32::from_bits)
    .to_vec()
}

/// Every runtime this build and machine offer: wgpu always, a missing wgpu
/// adapter being a failure, and CUDA when it is linked and present.
fn runtimes() -> Vec<(&'static str, AdvancedContext)> {
    let wgpu = cubecl::Device::Wgpu(WgpuDevice::default());
    let mut all = vec![("wgpu", AdvancedContext::from_device(&wgpu))];
    match cubecl::Device::cuda(0) {
        Ok(cuda) => all.push(("cuda", AdvancedContext::from_device(&cuda))),
        Err(e) => println!("CUDA not covered: {e}"),
    }
    all
}

fn upload(ctx: &AdvancedContext, data: &[f32], shape: &[usize]) -> TensorHandle {
    proto::tensor_from_slice(ctx.client(), data, shape.to_vec()).unwrap()
}

fn download(ctx: &AdvancedContext, tensor: &TensorHandle) -> Vec<f32> {
    proto::tensor_to_slice(ctx.client(), tensor).unwrap()
}

fn cpu_tensor(data: &[f32], c: usize, h: usize, w: usize) -> CpuTensor<f32> {
    Tensor::from_vec(data.to_vec(), TensorShape::new(c, h, w)).unwrap()
}

/// Appends a line to `failures` if `got` is further than `tol` from `want`.
/// Two NaNs agree, and so do two equal infinities.
fn compare(failures: &mut Vec<String>, label: String, got: &[f32], want: &[f32], tol: f32) {
    if got.len() != want.len() {
        failures.push(format!("{label}: {} values, not {}", got.len(), want.len()));
        return;
    }
    let bad = |g: f32, w: f32| {
        let same = g == w || (g.is_nan() && w.is_nan());
        // A NaN difference is a failure too.
        !same && !((g - w).abs() <= tol)
    };
    let wrong: Vec<usize> = (0..got.len()).filter(|&i| bad(got[i], want[i])).collect();
    if let Some(&i) = wrong.iter().max_by(|&&a, &&b| {
        (got[a] - want[a])
            .abs()
            .total_cmp(&(got[b] - want[b]).abs())
    }) {
        failures.push(format!(
            "{label}: {} of {} differ, worst at {i} ({} vs {})",
            wrong.len(),
            got.len(),
            got[i],
            want[i]
        ));
    }
}

/// Appends a line to `failures` unless the bits agree, NaNs aside if
/// `nan_class_only`.
fn compare_bits(
    failures: &mut Vec<String>,
    label: String,
    got: &[f32],
    want: &[f32],
    nan_class_only: bool,
) {
    let same =
        |g: f32, w: f32| g.to_bits() == w.to_bits() || (nan_class_only && g.is_nan() && w.is_nan());
    let wrong = got.iter().zip(want).position(|(&g, &w)| !same(g, w));
    if got.len() != want.len() || wrong.is_some() {
        failures.push(format!(
            "{label}: {} vs {} values, first difference {:?}",
            got.len(),
            want.len(),
            wrong.map(|i| (i, got[i], got[i].to_bits(), want[i], want[i].to_bits()))
        ));
    }
}

fn sampled(full: &[f32], w: usize, at: &[(usize, usize)]) -> Vec<f32> {
    at.iter().map(|&(x, y)| full[y * w + x]).collect()
}

fn check(failures: Vec<String>) {
    assert!(failures.is_empty(), "{failures:#?}");
}

// ------------------------------------------------------- cvt_color, threshold

#[test]
fn cvt_color_matches_opencv() {
    // `cv2.cvtColor` of the 3-plane texture, on CV_32FC3.
    #[rustfmt::skip]
    let cases: [(ColorConversion, [f32; AT.len()]); 2] = [
        (ColorConversion::RgbToGray, [116.685, 99.126, 133.026, 66.89, 175.535, 91.939, 128.496, 197.995, 63.752, 120.949, 142.156, 193.287]),
        (ColorConversion::BgrToGray, [114.65, 92.281, 124.331, 94.085, 174.61, 76.214, 144.036, 200.215, 48.397, 118.359, 164.911, 179.597]),
    ];
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        let img = upload(&ctx, &texture(3 * H * W), &[3, H, W]);
        for (code, want) in &cases {
            let out = geo::cvt_color(&ctx, &img, *code).unwrap();
            assert_eq!(out.shape()[..], [H, W]);
            let got = sampled(&download(&ctx, &out), W, &AT);
            compare(&mut failures, format!("{rt} {code:?}"), &got, want, TOL);
        }
    }
    check(failures);
}

#[test]
fn cvt_color_has_the_bits_of_the_cpu_backend() {
    let cpu = CpuBackend::new().unwrap();
    let mut failures = Vec::new();
    let special = specials();
    let k = special.len();
    // Every special value against every other in the three channels.
    let mut crossed = Vec::new();
    for plane in 0..3 {
        for y in 0..k {
            crossed.extend((0..k).map(|x| special[[y, x, (x + y) % k][plane]]));
        }
    }
    let tiny = |n| -> Vec<f32> {
        any_bits(n)
            .iter()
            .map(|v| f32::from_bits(v.to_bits() & 0x83ff_ffff))
            .collect()
    };
    let mut cases = vec![
        ("specials", crossed, k, k),
        ("tiny", tiny(3 * 4096), 64, 64),
    ];
    for (h, w) in SIZES {
        cases.push(("fractional", fractional(3 * h * w), h, w));
        cases.push(("any bits", any_bits(3 * h * w), h, w));
    }
    for (rt, ctx) in runtimes() {
        for (name, data, h, w) in &cases {
            let img = upload(&ctx, data, &[3, *h, *w]);
            let cpu_img = cpu_tensor(data, 3, *h, *w);
            for code in [ColorConversion::RgbToGray, ColorConversion::BgrToGray] {
                let got = download(&ctx, &geo::cvt_color(&ctx, &img, code).unwrap());
                let want = cpu.cvt_color(&cpu_img, code).unwrap();
                let label = format!("{rt} {name} {h}x{w} {code:?}");
                compare_bits(&mut failures, label, &got, want.as_slice().unwrap(), true);
            }
            let gray = &data[..h * w];
            for shape in [vec![*h, *w], vec![1, *h, *w]] {
                let img = upload(&ctx, gray, &shape);
                let out = geo::cvt_color(&ctx, &img, ColorConversion::GrayToRgb).unwrap();
                assert_eq!(out.shape()[..], [3, *h, *w]);
                let label = format!("{rt} {name} {h}x{w} GrayToRgb");
                compare_bits(
                    &mut failures,
                    label,
                    &download(&ctx, &out),
                    &gray.repeat(3),
                    false,
                );
            }
        }
    }
    check(failures);
}

const THRESHOLDS: [ThresholdType; 5] = [
    ThresholdType::Binary,
    ThresholdType::BinaryInv,
    ThresholdType::Trunc,
    ThresholdType::ToZero,
    ThresholdType::ToZeroInv,
];

#[test]
fn threshold_matches_opencv() {
    let inf = f32::INFINITY;
    let values = [-1.5, 0.0, 99.5, 100.0, 100.5, 255.0, inf, -inf];
    // `cv2.threshold(values, 100, 7, type)` on CV_32FC1, in THRESHOLDS order.
    // What it does with a NaN depends on whether its SIMD lanes reach it.
    let want: [[f32; 8]; 5] = [
        [0.0, 0.0, 0.0, 0.0, 7.0, 7.0, 7.0, 0.0],
        [7.0, 7.0, 7.0, 7.0, 0.0, 0.0, 0.0, 7.0],
        [-1.5, 0.0, 99.5, 100.0, 100.0, 100.0, 100.0, -inf],
        [0.0, 0.0, 0.0, 0.0, 100.5, 255.0, inf, 0.0],
        [-1.5, 0.0, 99.5, 100.0, 0.0, 0.0, 0.0, -inf],
    ];
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        let img = upload(&ctx, &values, &[1, 8]);
        for (typ, want) in THRESHOLDS.iter().zip(&want) {
            let out = geo::threshold(&ctx, &img, 100.0, 7.0, *typ).unwrap();
            compare(
                &mut failures,
                format!("{rt} {typ:?}"),
                &download(&ctx, &out),
                want,
                0.0,
            );
        }
    }
    check(failures);
}

#[test]
fn threshold_has_the_bits_of_the_cpu_backend() {
    let cpu = CpuBackend::new().unwrap();
    let mut failures = Vec::new();
    let special = specials();
    let mut data = special.clone();
    data.extend(any_bits(3 * 7 * 13 - special.len()));
    for (rt, ctx) in runtimes() {
        let img = upload(&ctx, &data, &[3, 7, 13]);
        let cpu_img = cpu_tensor(&data, 3, 7, 13);
        for &thresh in &special {
            for max in [255.0, -0.0, f32::from_bits(1), f32::NAN] {
                for typ in THRESHOLDS {
                    let out = geo::threshold(&ctx, &img, thresh, max, typ).unwrap();
                    assert_eq!(out.shape()[..], [3, 7, 13]);
                    let want = cpu.threshold(&cpu_img, thresh, max, typ).unwrap();
                    let label = format!("{rt} {typ:?} {thresh:e} max {max}");
                    let want = want.as_slice().unwrap();
                    compare_bits(&mut failures, label, &download(&ctx, &out), want, false);
                }
            }
        }
    }
    check(failures);
}

// ------------------------------------------------------------------- resize

/// `(size, interpolation, cv2.resize of the texture at at_size(size))`.
type ResizeCase = ((usize, usize), Interpolation, [f32; 10]);

#[rustfmt::skip]
const RESIZE: [ResizeCase; 16] = [
    ((74, 70), Nearest, [61.0, 155.0, 237.0, 29.0, 90.0, 174.0, 91.0, 185.0, 74.0, 25.0]),
    ((74, 70), Linear, [61.0, 155.0, 237.0, 29.0, 106.3125, 129.4375, 98.1875, 144.875, 80.8125, 70.5]),
    ((74, 70), Cubic, [20.5037, 160.6418, 263.0533, 27.9589, 106.3858, 123.7415, 88.3829, 158.8004, 73.9834, 53.0938]),
    ((74, 70), Lanczos, [1.9321, 170.302, 257.2961, 41.5784, 98.4635, 112.418, 87.4832, 164.6734, 84.1747, 56.3148]),
    ((100, 11), Nearest, [61.0, 155.0, 10.0, 114.0, 93.0, 1.0, 106.0, 16.0, 156.0, 132.0]),
    ((100, 11), Linear, [223.0, 240.0, 90.9091, 51.818, 113.6799, 133.9705, 73.3973, 138.4891, 35.5632, 32.48]),
    ((100, 11), Cubic, [252.9794, 251.9654, 79.3916, 35.9325, 119.6913, 155.2102, 51.9833, 149.8465, -7.5958, 31.0444]),
    ((100, 11), Lanczos, [256.3708, 251.2182, 87.1162, 43.6441, 118.9887, 177.2932, 45.9513, 159.6656, -29.361, 31.9476]),
    ((19, 50), Nearest, [61.0, 21.0, 237.0, 45.0, 7.0, 63.0, 201.0, 219.0, 156.0, 161.0]),
    ((19, 50), Linear, [142.4737, 91.5266, 194.3684, 36.5789, 62.35, 158.8553, 110.7841, 157.4606, 54.1579, 132.2895]),
    ((19, 50), Cubic, [148.6139, 63.7929, 215.1375, 21.2403, 54.0235, 170.0467, 112.1777, 155.2431, 45.4675, 143.5986]),
    ((19, 50), Lanczos, [158.6401, 54.6844, 223.3205, 24.2501, 46.4667, 156.1738, 117.4821, 154.6431, 43.4469, 131.6078]),
    ((23, 16), Nearest, [61.0, 21.0, 80.0, 169.0, 7.0, 63.0, 106.0, 207.0, 74.0, 161.0]),
    ((23, 16), Linear, [156.2269, 183.9185, 144.1155, 58.2133, 12.7812, 128.7106, 88.7242, 110.7894, 28.1603, 25.5041]),
    ((23, 16), Cubic, [162.5044, 196.6716, 143.5706, 36.9835, 7.969, 134.1679, 76.644, 110.5351, 5.2558, 5.3793]),
    ((23, 16), Lanczos, [166.3515, 197.9433, 136.8514, 19.9, 12.4153, 153.6049, 73.3576, 123.2936, -10.1854, 7.9835]),
];

#[test]
fn resize_matches_opencv() {
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        let img = upload(&ctx, &texture(H * W), &[H, W]);
        for (size, interpolation, want) in &RESIZE {
            let out = geo::resize_with(&ctx, &img, *size, *interpolation).unwrap();
            assert_eq!(out.shape()[..], [size.1, size.0]);
            let got = sampled(&download(&ctx, &out), size.0, &at_size(*size));
            let label = format!("{rt} {size:?} {interpolation:?}");
            compare(&mut failures, label, &got, want, TOL);
            if *interpolation == Linear {
                let out = geo::resize(&ctx, &img, *size).unwrap();
                let got = sampled(&download(&ctx, &out), size.0, &at_size(*size));
                compare(
                    &mut failures,
                    format!("{rt} {size:?} default"),
                    &got,
                    want,
                    TOL,
                );
            }
        }
    }
    check(failures);
}

#[test]
fn resize_matches_the_cpu_backend_at_every_pixel() {
    let cpu = CpuBackend::new().unwrap();
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        for (h, w) in SIZES {
            // Three planes, each of which must be resampled on its own.
            let data = fractional(3 * h * w);
            let img = upload(&ctx, &data, &[3, h, w]);
            let cpu_img = cpu_tensor(&data, 3, h, w);
            for (nw, nh) in [
                (1, 1),
                (17, 33),
                (w, h),
                (2 * w, 2 * h),
                (w.div_ceil(3), 40),
            ] {
                let out = geo::resize(&ctx, &img, (nw, nh)).unwrap();
                assert_eq!(out.shape()[..], [3, nh, nw]);
                let want = cpu.resize(&cpu_img, (nw, nh)).unwrap();
                let label = format!("{rt} {h}x{w} to {nh}x{nw}");
                let want = want.as_slice().unwrap();
                compare(&mut failures, label, &download(&ctx, &out), want, 1e-4);
            }
        }
        // Long axes, where the position has few bits left for its fraction.
        for (h, w, nw, nh) in [
            (2, 1920, 1283, 3),
            (1080, 2, 3, 1441),
            (1, 70_000, 65_537, 1),
        ] {
            let data = fractional(h * w);
            let out = geo::resize(&ctx, &upload(&ctx, &data, &[h, w]), (nw, nh)).unwrap();
            let want = cpu.resize(&cpu_tensor(&data, 1, h, w), (nw, nh)).unwrap();
            let label = format!("{rt} {h}x{w} to {nh}x{nw}");
            let want = want.as_slice().unwrap();
            compare(&mut failures, label, &download(&ctx, &out), want, 1e-4);
        }
    }
    check(failures);
}

/// Every filter keeps a constant image, and one of the size of the target.
#[test]
fn every_resize_filter_keeps_what_it_must() {
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        for (h, w) in SIZES {
            let data = fractional(2 * h * w);
            let img = upload(&ctx, &data, &[2, h, w]);
            let flat = upload(&ctx, &vec![100.25; h * w], &[h, w]);
            for interpolation in INTERPOLATIONS {
                let label = format!("{rt} {h}x{w} {interpolation:?}");
                let out = geo::resize_with(&ctx, &img, (w, h), interpolation).unwrap();
                compare(
                    &mut failures,
                    label.clone(),
                    &download(&ctx, &out),
                    &data,
                    0.0,
                );
                let out = geo::resize_with(&ctx, &flat, (21, 30), interpolation).unwrap();
                let want = [100.25; 21 * 30];
                compare(&mut failures, label, &download(&ctx, &out), &want, 1e-4);
            }
        }
    }
    check(failures);
}

// ----------------------------------------------------- warp, remap, undistort

/// The 7x5 image the remap values were taken from.
fn small_image() -> Vec<f32> {
    (0..35)
        .map(|i| {
            let (x, y) = (i % 7, i / 7);
            ((x * 37 + y * 61 + x * y * 13) % 97) as f32 - 20.5
        })
        .collect()
}

/// Map coordinates inside, on, just past and far past every edge. They are
/// multiples of 1/32, the grid `cv2.remap` rounds to.
#[rustfmt::skip]
const MAP_X: [f32; 30] = [
    -9.0, -2.5, -0.25, 0.0, 1.75, 3.5, 5.96875, 6.25, 7.0, 15.5,
    -6.9375, -3.3125, 10.21875, 4.96875, -6.75, 1.40625, 2.5, -5.15625, 8.625, -6.28125,
    0.375, 3.40625, 1.34375, 5.09375, 8.71875, 13.9375, -2.1875, 6.5625, 7.71875, -1.96875,
];
#[rustfmt::skip]
const MAP_Y: [f32; 30] = [
    -6.5, -1.0, -0.5, 0.0, 2.25, 3.5, 4.0, 4.75, 11.0, 2.0,
    -6.96875, 10.53125, -1.625, -1.34375, 9.0625, 3.53125, 1.46875, 6.90625, -6.46875, 5.71875,
    -0.25, -5.375, 4.875, 9.78125, -3.28125, 4.34375, -1.625, 6.34375, 6.0, -3.0625,
];

/// `cv2.remap(small_image, MAP_X, MAP_Y, interpolation, border, 7.5)`.
#[rustfmt::skip]
const REMAP: [(Interpolation, BorderMode<f32>, [f32; 30]); 20] = [
    (Nearest, Constant(7.5), [7.5, 7.5, -20.5, -20.5, 33.5, -2.5, -18.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 21.5, 43.5, 7.5, 7.5, 7.5, -20.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5]),
    (Nearest, Replicate, [-20.5, -20.5, -20.5, -20.5, 33.5, -2.5, -18.5, -18.5, -18.5, -5.5, -20.5, 29.5, 7.5, 67.5, 29.5, 21.5, 43.5, 29.5, 7.5, 29.5, -20.5, -6.5, 21.5, -10.5, 7.5, -18.5, -20.5, -18.5, -18.5, -20.5]),
    (Nearest, Reflect, [-10.5, 16.5, -20.5, -20.5, 33.5, -2.5, -18.5, -18.5, 49.5, 33.5, 36.5, 43.5, -3.5, 67.5, 7.5, 21.5, 43.5, 62.5, -2.5, 57.5, -20.5, 5.5, 21.5, 67.5, 62.5, 29.5, -6.5, 36.5, 57.5, 67.5]),
    (Nearest, Wrap, [-10.5, -10.5, -20.5, -20.5, 33.5, -2.5, -18.5, 7.5, 40.5, 33.5, 65.5, 46.5, 2.5, -10.5, 29.5, 21.5, 43.5, 33.5, 13.5, -6.5, -20.5, -6.5, 16.5, 67.5, 33.5, 29.5, 57.5, 40.5, -6.5, 28.5]),
    (Nearest, Reflect101, [-0.5, 43.5, -20.5, -20.5, 33.5, -2.5, -18.5, 36.5, 57.5, 62.5, -0.5, 2.5, 33.5, -0.5, -0.5, 21.5, 43.5, -0.5, -0.5, -5.5, -20.5, 2.5, 44.5, 28.5, 2.5, 13.5, 33.5, 28.5, 62.5, 23.5]),
    (Linear, Constant(7.5), [7.5, 7.5, -3.0, -20.5, 38.6875, -3.25, -18.25, 2.625, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 26.5557, 18.3594, 7.5, 7.5, 7.5, -3.0938, 7.5, 8.9062, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5]),
    (Linear, Replicate, [-20.5, -20.5, -20.5, -20.5, 38.6875, -3.25, -18.25, -18.5, -18.5, -5.5, -20.5, 29.5, 7.5, 66.3438, 29.5, 26.5557, 18.3594, 29.5, 7.5, 29.5, -6.625, 8.5312, 18.75, -11.25, 7.5, -18.5, -20.5, -18.5, -18.5, -20.5]),
    (Linear, Reflect, [23.5, 35.0, -20.5, -20.5, 38.6875, -3.25, -18.25, -18.5, 49.5, 50.5, 36.0684, 31.5957, 6.7227, 43.8711, 22.5, 26.5557, 18.3594, 51.2051, 1.7656, 33.4971, -6.625, 2.25, 18.75, 61.875, 38.8574, 29.5, 10.5859, 22.0625, 51.5938, 64.2578]),
    (Linear, Wrap, [23.5, -6.5, 2.0, -20.5, 38.6875, -3.25, -18.25, -1.25, 40.5, 50.5, 63.0879, 25.2793, 0.0977, 12.2227, 25.0781, 26.5557, 18.3594, 38.5195, 23.4727, 6.543, 1.6562, 6.1758, 27.9102, 45.8789, 39.2305, 10.9453, 23.6562, 29.2051, 6.7188, 25.7891]),
    (Linear, Reflect101, [-2.0, 20.0, 8.75, -20.5, 38.6875, -3.25, -18.25, 27.1875, 57.5, 31.0, 3.3672, 6.8359, 37.7969, 10.7979, 12.5, 26.5557, 18.3594, 8.8008, 19.4336, 14.8467, 0.75, 5.6406, 34.9648, 20.6914, -1.5342, 17.7168, 29.9609, 16.2891, 52.9375, 23.5059]),
    (Cubic, Constant(7.5), [7.5, 7.5, -10.533, -20.5, 44.7943, -12.8682, -18.8843, 1.3055, 7.5, 7.5, 7.5, 7.5, 7.5, 0.788, 7.5, 24.7802, 13.3087, 7.5, 7.5, 7.5, -11.9672, 7.5, 8.4608, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5]),
    (Cubic, Replicate, [-20.5, -20.5, -30.9517, -20.5, 44.7943, -12.3057, -18.3124, -21.2291, -18.5, -5.5, -20.5, 29.5, 7.5, 67.9523, 29.5, 23.7315, 13.3087, 29.5, 7.5, 29.5, -12.7567, -1.0512, 18.2827, -11.5739, 7.5, -24.6067, -20.5, -19.146, -18.5, -20.5]),
    (Cubic, Reflect, [26.2188, 44.0938, -39.3555, -20.5, 44.7943, -12.3057, -18.3124, -27.1023, 49.5, 59.5938, 37.3187, 36.9004, 2.566, 43.875, 21.7738, 23.7315, 13.3087, 59.2439, -3.8706, 46.0527, -13.8069, 4.8296, 16.9855, 73.3062, 48.7495, 23.6641, 1.0496, 19.8841, 60.3398, 68.7502]),
    (Cubic, Wrap, [18.9062, -6.5, -10.8628, -20.5, 44.7943, -12.4375, -19.3682, -15.0301, 40.5, 59.5938, 66.1758, 24.3602, -3.5351, 4.3104, 29.1592, 21.6054, 13.3087, 42.4424, 18.7098, -6.7773, -6.8927, -0.6169, 36.2002, 54.6524, 46.0225, 3.8277, 22.515, 37.1246, -0.1527, 24.0789]),
    (Cubic, Reflect101, [-2.0, 20.0, 4.9923, -20.5, 44.7943, -10.5625, -18.4884, 30.8069, 57.5, 31.0, -0.6771, 1.5609, 43.07, 0.4274, 5.9443, 22.0026, 13.3087, 0.7501, 21.4362, 7.7723, -8.8336, -1.5114, 32.397, 13.853, -7.4425, 15.9388, 29.2522, 5.2793, 62.0042, 23.4598]),
    (Lanczos, Constant(7.5), [7.5, 7.5, -13.936, -20.5, 49.8624, -16.178, -18.8847, -0.5204, 7.5, 7.5, 7.5, 7.5, 7.5, -3.8102, 7.5, 17.5392, 7.286, 7.5, 7.5, 7.5, -16.3058, 7.5, 8.5592, 7.5, 7.5046, 7.5, 7.7823, 6.6648, 7.5, 7.4982]),
    (Lanczos, Replicate, [-20.5, -20.9673, -33.9905, -20.5, 49.4994, -15.5351, -18.3541, -23.6929, -18.5, -5.5, -20.5, 29.5, 9.6158, 64.6787, 29.5, 18.7202, 7.8549, 29.4796, 7.0048, 30.911, -16.9863, -7.1745, 18.4096, -11.43, 7.2026, -28.2102, -18.2214, -19.885, -18.2933, -20.3838]),
    (Lanczos, Reflect, [28.2931, 47.3404, -49.2426, -20.5, 49.2166, -17.1857, -18.3248, -31.4821, 49.5, 64.6343, 39.642, 38.1704, 4.0628, 41.5153, 23.4334, 19.5065, 7.9212, 60.9643, -6.8075, 50.7494, -16.2678, 10.0408, 18.6592, 76.1505, 52.1172, 15.5281, -0.8686, 8.8689, 62.7814, 69.0954]),
    (Lanczos, Wrap, [11.8779, -3.8605, -21.8128, -20.5, 50.7786, -14.5462, -19.363, -23.2903, 40.5, 64.5292, 67.8355, 15.9225, -4.7914, -1.3526, 28.8704, 11.1687, 6.94, 44.6323, 9.4782, -12.3792, -9.0018, -1.9139, 41.1642, 53.0578, 48.3884, -4.0722, 16.9819, 42.4925, -5.8056, 21.3153]),
    (Lanczos, Reflect101, [-1.7172, 19.9621, 5.2634, -20.5, 51.8122, -10.5439, -18.488, 30.0237, 57.5, 31.3663, -1.6461, -1.5967, 46.3149, -8.1394, 3.9431, 18.1536, 7.7945, -2.1152, 26.1093, 7.9589, -10.337, -6.0738, 28.8024, 5.8475, -8.7678, 15.3357, 24.3842, -2.6812, 65.6594, 22.8341]),
];

#[test]
fn remap_matches_opencv() {
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        let img = upload(&ctx, &small_image(), &[5, 7]);
        // The second plane differs by a constant, which every filter keeps.
        let mut planes = small_image();
        planes.extend(small_image().iter().map(|v| v + 32.0));
        let planes = upload(&ctx, &planes, &[2, 5, 7]);
        let (mx, my) = (
            upload(&ctx, &MAP_X, &[3, 10]),
            upload(&ctx, &MAP_Y, &[3, 10]),
        );
        for (interpolation, border, want) in &REMAP {
            let label = format!("{rt} {interpolation:?} {border:?}");
            let out = geo::remap(&ctx, &img, &mx, &my, *interpolation, *border).unwrap();
            assert_eq!(out.shape()[..], [3, 10]);
            compare(
                &mut failures,
                label.clone(),
                &download(&ctx, &out),
                want,
                TOL,
            );

            if matches!(border, Constant(_)) {
                continue;
            }
            let out = geo::remap(&ctx, &planes, &mx, &my, *interpolation, *border).unwrap();
            assert_eq!(out.shape()[..], [2, 3, 10]);
            let mut both = want.to_vec();
            both.extend(want.iter().map(|v| v + 32.0));
            compare(
                &mut failures,
                label + " planes",
                &download(&ctx, &out),
                &both,
                TOL,
            );
        }
    }
    check(failures);
}

/// A coordinate that is not finite, or far outside `i32`, samples the constant
/// border exactly, as in `cv2.remap`, and never reads out of bounds.
#[test]
fn remap_of_a_coordinate_that_is_not_finite() {
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    let mx = [nan, inf, -inf, 1.0, 1.0, 1e30, -3e9, 1.0];
    let my = [1.0, 1.0, 1.0, nan, inf, 1.0, 1.0, 1.0];
    let mut want = [7.5f32; 8];
    want[7] = small_image()[8];
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        let img = upload(&ctx, &small_image(), &[5, 7]);
        let (mx, my) = (upload(&ctx, &mx, &[1, 8]), upload(&ctx, &my, &[1, 8]));
        for interpolation in INTERPOLATIONS {
            for border in BORDERS {
                let out = geo::remap(&ctx, &img, &mx, &my, interpolation, border).unwrap();
                let got = download(&ctx, &out);
                let label = format!("{rt} {interpolation:?} {border:?}");
                if border == Constant(7.5) {
                    compare(&mut failures, label, &got, &want, 0.0);
                } else if !got.iter().all(|v| small_image().contains(v)) {
                    failures.push(format!("{label}: {got:?} is not made of pixels"));
                }
            }
        }
    }
    check(failures);
}

/// Inverse map whose coordinates are multiples of 1/4, half of them ties for
/// the nearest rule, reaching past the image on two sides.
const AFFINE: [[f32; 3]; 3] = [[0.5, 0.25, -3.0], [-0.25, 0.75, 5.5], [0.0, 0.0, 1.0]];

/// `cv2.warpAffine(texture, AFFINE, (41, 29), interpolation |
/// WARP_INVERSE_MAP, border, 7.5)` at `at_size((41, 29))`.
#[rustfmt::skip]
const WARP: [(Interpolation, BorderMode<f32>, [f32; 10]); 20] = [
    (Nearest, Constant(7.5), [7.5, 7.5, 49.0, 52.0, 93.0, 112.0, 252.0, 141.0, 12.0, 216.0]),
    (Nearest, Replicate, [177.0, 107.0, 49.0, 52.0, 93.0, 112.0, 252.0, 141.0, 12.0, 216.0]),
    (Nearest, Reflect, [40.0, 251.0, 49.0, 52.0, 93.0, 112.0, 252.0, 141.0, 12.0, 216.0]),
    (Nearest, Wrap, [215.0, 78.0, 49.0, 52.0, 93.0, 112.0, 252.0, 141.0, 12.0, 216.0]),
    (Nearest, Reflect101, [168.0, 118.0, 49.0, 52.0, 93.0, 112.0, 252.0, 141.0, 12.0, 216.0]),
    (Linear, Constant(7.5), [7.5, 7.5, 101.5, 118.5, 108.0, 180.125, 175.75, 148.5625, 43.5, 209.75]),
    (Linear, Replicate, [204.5, 107.0, 101.5, 118.5, 108.0, 180.125, 175.75, 148.5625, 43.5, 209.75]),
    (Linear, Reflect, [137.5, 184.5, 101.5, 118.5, 108.0, 180.125, 175.75, 148.5625, 43.5, 209.75]),
    (Linear, Wrap, [227.5, 135.5, 101.5, 118.5, 108.0, 180.125, 175.75, 148.5625, 43.5, 209.75]),
    (Linear, Reflect101, [84.5, 177.0, 101.5, 118.5, 108.0, 180.125, 175.75, 148.5625, 43.5, 209.75]),
    (Cubic, Constant(7.5), [7.5, 7.5, 106.375, 112.3125, 114.6562, 214.1771, 170.5081, 165.8804, 26.6846, 216.1016]),
    (Cubic, Replicate, [212.6562, 107.0, 106.375, 112.3125, 114.6562, 214.1771, 170.5081, 165.8804, 26.6846, 216.1016]),
    (Cubic, Reflect, [131.2188, 192.0938, 106.375, 112.3125, 114.6562, 214.1771, 170.5081, 165.8804, 26.6846, 216.1016]),
    (Cubic, Wrap, [250.2812, 141.3125, 106.375, 112.3125, 114.6562, 214.1771, 170.5081, 165.8804, 26.6846, 216.1016]),
    (Cubic, Reflect101, [75.4062, 179.8125, 106.375, 112.3125, 114.6562, 214.1771, 170.5081, 165.8804, 26.6846, 216.1016]),
    (Lanczos, Constant(7.5), [7.5, 7.5, 105.7237, 103.0036, 127.1661, 221.3513, 150.1339, 167.6668, 14.8139, 217.1209]),
    (Lanczos, Replicate, [217.7812, 107.0, 105.7237, 103.0036, 127.1661, 221.3513, 148.8341, 167.6668, 14.8139, 217.1209]),
    (Lanczos, Reflect, [134.3249, 189.3856, 105.7237, 103.0036, 127.1661, 221.3513, 148.8341, 167.6668, 14.8139, 217.1209]),
    (Lanczos, Wrap, [263.7878, 137.5425, 105.7237, 103.0036, 127.1661, 221.3513, 150.0125, 167.6668, 14.8139, 217.1209]),
    (Lanczos, Reflect101, [61.2915, 180.9473, 105.7237, 103.0036, 127.1661, 221.3513, 147.3228, 167.6668, 14.8139, 217.1209]),
];

#[test]
fn warp_matches_opencv() {
    let size = (41, 29);
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        let img = upload(&ctx, &texture(H * W), &[H, W]);
        for (interpolation, border, want) in &WARP {
            let typ = WarpType::Affine;
            let out = geo::warp_with(&ctx, &img, &AFFINE, size, typ, *interpolation, *border);
            let got = sampled(&download(&ctx, &out.unwrap()), size.0, &at_size(size));
            let label = format!("{rt} {interpolation:?} {border:?}");
            compare(&mut failures, label, &got, want, TOL);
        }
        // `warp` is bilinear with 0 outside, not blended across the edge.
        let out = geo::warp(&ctx, &img, &AFFINE, size, WarpType::Affine).unwrap();
        let got = sampled(&download(&ctx, &out), size.0, &at_size(size));
        let mut want = WARP[5].2;
        want[..2].fill(0.0);
        compare(&mut failures, format!("{rt} warp"), &got, &want, TOL);

        // On the ramp 3x + 5y - 40 a bilinear sample is that of its
        // coordinates, here those of cv2.perspectiveTransform.
        let ramp: Vec<f32> = (0..50 * 60)
            .map(|i| 3.0 * (i % 60) as f32 + 5.0 * (i / 60) as f32 - 40.0)
            .collect();
        let ramp = upload(&ctx, &ramp, &[50, 60]);
        let m = [[1.1, 0.2, -3.0], [-0.1, 0.9, 2.0], [0.002, -0.003, 1.0]];
        let mut want = [
            -39.0, 64.6296, 116.9869, 216.8273, 88.6573, 32.7363, 58.2676, 85.4432, 152.678,
            38.3333,
        ];
        // Those two are left of and above the ramp.
        want[..2].fill(0.0);
        let out = geo::warp(&ctx, &ramp, &m, size, WarpType::Perspective).unwrap();
        let got = sampled(&download(&ctx, &out), size.0, &at_size(size));
        compare(&mut failures, format!("{rt} perspective"), &got, &want, TOL);
    }
    check(failures);
}

#[test]
fn warp_matches_the_cpu_backend_at_every_pixel() {
    let cpu = CpuBackend::new().unwrap();
    let mut failures = Vec::new();
    let nan = f32::NAN;
    let matrices: [[[f32; 3]; 3]; 7] = [
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        AFFINE,
        // Coordinates within the 1/64 pixel that counts as on the edge.
        [[1.0, 0.0, -0.01], [0.0, 1.0, 0.015], [0.0, 0.0, 1.0]],
        // A last row that is not 0 0 1, which the CPU divides by even for
        // an affine warp.
        [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
        // The denominator is 0 along x = 8, and negative beyond.
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.125, 0.0, 1.0]],
        [[0.0; 3]; 3],
        [[nan, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    ];
    for (rt, ctx) in runtimes() {
        for (h, w) in SIZES {
            let data = fractional(3 * h * w);
            let img = upload(&ctx, &data, &[3, h, w]);
            let cpu_img = cpu_tensor(&data, 3, h, w);
            for m in &matrices {
                for typ in [WarpType::Affine, WarpType::Perspective] {
                    let out = geo::warp(&ctx, &img, m, (33, 18), typ).unwrap();
                    assert_eq!(out.shape()[..], [3, 18, 33]);
                    let want = cpu.warp(&cpu_img, m, (33, 18), typ).unwrap();
                    let label = format!("{rt} {h}x{w} {m:?} {typ:?}");
                    let want = want.as_slice().unwrap();
                    compare(&mut failures, label, &download(&ctx, &out), want, TOL);
                }
            }
        }
    }
    check(failures);
}

/// Maps from `cv2.initUndistortRectifyMap(K, D, R, N, (9, 6), CV_32FC1)` with
/// all five distortion coefficients and a rotation, the values of
/// `gpu_remap_undistort.rs`. On the ramp `3x + 5y - 40` a bilinear sample is
/// `3 mx + 5 my - 40`; on `100y + x` a nearest sample names its pixel.
#[test]
fn undistort_matches_opencv() {
    #[rustfmt::skip]
    let linear = [
        -20.0296, -10.7758, -0.5464, 10.5629, 22.3974, 34.7543, 47.3979, 60.0776, 72.5478,
        0.219, 10.1097, 20.9158, 32.5151, 44.729, 57.3355, 70.0848, 82.7196, 94.9947,
        21.6963, 32.2319, 43.5983, 55.6475, 68.1787, 80.9531, 93.7107, 106.1913, 118.1552,
        44.0218, 55.1755, 67.0555, 79.4895, 92.2575, 105.1072, 117.7725, 129.9951, 141.5459,
        66.7526, 78.4629, 90.7805, 103.512, 116.4212, 129.2467, 141.7212, 153.5932, 164.6492,
        89.4225, 101.596, 114.2497, 127.1725, 140.117, 152.8174, 165.0103, 176.4562, 186.9622,
    ];
    #[rustfmt::skip]
    let nearest = [
        301.0, 305.0, 209.0, 213.0, 218.0, 222.0, 127.0, 131.0, 235.0,
        801.0, 705.0, 709.0, 613.0, 618.0, 623.0, 627.0, 631.0, 636.0,
        1201.0, 1205.0, 1109.0, 1114.0, 1118.0, 1023.0, 1027.0, 1032.0, 1036.0,
        1601.0, 1605.0, 1609.0, 1614.0, 1518.0, 1523.0, 1528.0, 1532.0, 1536.0,
        2101.0, 2105.0, 2010.0, 2014.0, 2019.0, 2023.0, 2028.0, 1932.0, 1937.0,
        2502.0, 2506.0, 2510.0, 2514.0, 2519.0, 2424.0, 2428.0, 2432.0, 2337.0,
    ];
    let (h, w) = (30usize, 40usize);
    let ramp = |fx: f32, fy: f32, offset: f32| -> Vec<f32> {
        (0..h * w)
            .map(|i| fx * (i % w) as f32 + fy * (i / w) as f32 + offset)
            .collect()
    };
    let k = CameraIntrinsics::new(42.0, 40.0, 19.5, 14.5, w as u32, h as u32);
    let new_k = CameraIntrinsics::new(9.0, 8.5, 4.5, 3.0, 9, 6);
    let d = Distortion::new(-0.28, 0.09, 0.004, -0.006, -0.012);
    #[rustfmt::skip]
    let r = nalgebra::Matrix3::new(
        0.9983005382651491, -0.05026824436148817, -0.02948116192295254,
        0.04966843433742315, 0.9985504591085095, -0.020737098269863537,
        0.030480845296394242, 0.019237573209700987, 0.9993502058072629,
    );
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        let sum = upload(&ctx, &ramp(3.0, 5.0, -40.0), &[h, w]);
        let names = upload(&ctx, &ramp(1.0, 100.0, 0.0), &[h, w]);
        for (img, interpolation, want, tol) in [
            (&sum, Linear, &linear, TOL),
            (&names, Nearest, &nearest, 0.0),
        ] {
            for border in BORDERS {
                let out = geo::undistort(&ctx, img, &k, &d, &r, &new_k, interpolation, border);
                let out = out.unwrap();
                assert_eq!(out.shape()[..], [6, 9]);
                let label = format!("{rt} {interpolation:?} {border:?}");
                compare(&mut failures, label, &download(&ctx, &out), want, tol);
            }
        }
    }
    check(failures);
}

/// With maps that reach past the image, `undistort` samples what `remap` does
/// with the same coordinates, for every filter and border.
#[test]
fn undistort_samples_as_remap_does() {
    let (h, w) = (21usize, 26usize);
    let k = CameraIntrinsics::new(20.0, 22.0, 12.0, 10.0, w as u32, h as u32);
    let new_k = CameraIntrinsics::new(16.0, 16.0, 20.0, 14.0, 37, 29);
    let d = Distortion::new(0.1, -0.02, 0.003, 0.002, 0.001);
    let (mut mx, mut my) = (Vec::new(), Vec::new());
    for i in 0..37 * 29 {
        let (x, y) = (
            ((i % 37) as f64 - 20.0) / 16.0,
            ((i / 37) as f64 - 14.0) / 16.0,
        );
        let r2 = x * x + y * y;
        let radial = 1.0 + r2 * (0.1 + r2 * (-0.02 + r2 * 0.001));
        let xd = x * radial + 2.0 * 0.003 * x * y + 0.002 * (r2 + 2.0 * x * x);
        let yd = y * radial + 0.003 * (r2 + 2.0 * y * y) + 2.0 * 0.002 * x * y;
        mx.push((20.0 * xd + 12.0) as f32);
        my.push((22.0 * yd + 10.0) as f32);
    }
    assert!(mx.iter().any(|&x| x < -10.0) && my.iter().any(|&y| y > 30.0));
    // A nearest sample this close to a tie may fall on either side of it.
    let is_tie = |c: f32| (c - c.floor() - 0.5).abs() < 1e-4;
    let ties: Vec<bool> = mx
        .iter()
        .zip(&my)
        .map(|(&x, &y)| is_tie(x) || is_tie(y))
        .collect();
    assert!(ties.iter().filter(|&&tie| tie).count() < 10);
    let r = nalgebra::Matrix3::identity();
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        let img = upload(&ctx, &fractional(3 * h * w), &[3, h, w]);
        let (mx, my) = (upload(&ctx, &mx, &[29, 37]), upload(&ctx, &my, &[29, 37]));
        for interpolation in INTERPOLATIONS {
            for border in BORDERS {
                let want = geo::remap(&ctx, &img, &mx, &my, interpolation, border).unwrap();
                let got = geo::undistort(&ctx, &img, &k, &d, &r, &new_k, interpolation, border);
                let (mut got, want) = (download(&ctx, &got.unwrap()), download(&ctx, &want));
                if interpolation == Nearest {
                    for (i, v) in got.iter_mut().enumerate() {
                        if ties[i % ties.len()] {
                            *v = want[i];
                        }
                    }
                }
                let label = format!("{rt} {interpolation:?} {border:?}");
                // f32 against f64 coordinates, times a slope of 255 a pixel.
                compare(&mut failures, label, &got, &want, 5e-3);
            }
        }
    }
    check(failures);
}

// ---------------------------------------------------------------- morphology

/// A structuring element: `(mask, (height, width))`.
type Element = (Vec<u8>, (usize, usize));

fn rect(h: usize, w: usize) -> Element {
    (vec![1; h * w], (h, w))
}

/// `cv2.getStructuringElement(MORPH_ELLIPSE, (n, n))` for odd `n`.
fn ellipse(n: usize) -> Element {
    let r = (n / 2) as i32;
    let mut mask = Vec::new();
    for y in -r..=r {
        let half = f64::from(r * r - y * y).sqrt().round_ties_even() as i32;
        mask.extend((-r..=r).map(|x| u8::from(x.abs() <= half)));
    }
    (mask, (n, n))
}

fn cross(n: usize) -> Element {
    let on = |i: usize| u8::from(i % n == n / 2 || i / n == n / 2);
    ((0..n * n).map(on).collect(), (n, n))
}

/// Five rows of four, no symmetry; any mask byte but 0 is a tap.
#[rustfmt::skip]
fn asym() -> Element {
    (vec![
        1, 0, 0, 255,
        0, 0, 3, 0,
        0, 1, 0, 0,
        1, 0, 0, 0,
        0, 0, 0, 1,
    ], (5, 4))
}

/// Only the left neighbour.
fn side() -> Element {
    (vec![1, 0, 0], (1, 3))
}

/// `(element, operation, iterations, cv2.morphologyEx of the texture with
/// BORDER_REPLICATE at AT)`.
type MorphCase = (Element, MorphologyType, u32, [f32; AT.len()]);

#[rustfmt::skip]
fn morph_cases() -> Vec<MorphCase> {
    vec![
    (rect(3, 3), Erode, 1, [61.0, 21.0, 92.0, 29.0, 53.0, 44.0, 25.0, 3.0, 0.0, 44.0, 6.0, 32.0]),
    (rect(3, 3), Erode, 3, [14.0, 19.0, 4.0, 29.0, 1.0, 44.0, 7.0, 0.0, 0.0, 7.0, 0.0, 3.0]),
    (rect(3, 3), Dilate, 1, [237.0, 245.0, 237.0, 166.0, 237.0, 218.0, 216.0, 243.0, 243.0, 249.0, 183.0, 218.0]),
    (rect(3, 3), Dilate, 3, [237.0, 245.0, 240.0, 251.0, 253.0, 251.0, 243.0, 254.0, 248.0, 251.0, 250.0, 253.0]),
    (rect(3, 3), Open, 1, [61.0, 21.0, 92.0, 29.0, 68.0, 107.0, 25.0, 29.0, 12.0, 45.0, 51.0, 86.0]),
    (rect(3, 3), Open, 3, [14.0, 19.0, 4.0, 29.0, 14.0, 44.0, 7.0, 9.0, 3.0, 30.0, 6.0, 4.0]),
    (rect(3, 3), Close, 1, [237.0, 245.0, 237.0, 166.0, 226.0, 218.0, 186.0, 243.0, 146.0, 225.0, 110.0, 178.0]),
    (rect(3, 3), Close, 3, [237.0, 245.0, 240.0, 251.0, 235.0, 236.0, 243.0, 243.0, 237.0, 249.0, 239.0, 223.0]),
    (rect(4, 6), Erode, 1, [61.0, 21.0, 14.0, 29.0, 14.0, 44.0, 11.0, 0.0, 0.0, 7.0, 6.0, 3.0]),
    (rect(4, 6), Dilate, 1, [237.0, 245.0, 237.0, 251.0, 237.0, 235.0, 216.0, 248.0, 243.0, 249.0, 249.0, 240.0]),
    (rect(4, 6), Open, 1, [61.0, 21.0, 14.0, 30.0, 61.0, 45.0, 23.0, 11.0, 0.0, 30.0, 6.0, 22.0]),
    (rect(4, 6), Close, 1, [237.0, 212.0, 237.0, 251.0, 237.0, 218.0, 216.0, 230.0, 217.0, 249.0, 239.0, 218.0]),
    (rect(1, 9), Erode, 1, [12.0, 21.0, 14.0, 29.0, 53.0, 23.0, 25.0, 3.0, 2.0, 26.0, 10.0, 4.0]),
    (rect(1, 9), Dilate, 1, [237.0, 197.0, 237.0, 210.0, 243.0, 218.0, 211.0, 248.0, 228.0, 249.0, 242.0, 216.0]),
    (rect(1, 9), Open, 1, [12.0, 21.0, 14.0, 29.0, 53.0, 107.0, 25.0, 26.0, 11.0, 78.0, 10.0, 22.0]),
    (rect(1, 9), Close, 1, [237.0, 197.0, 237.0, 210.0, 243.0, 218.0, 211.0, 243.0, 223.0, 220.0, 242.0, 159.0]),
    (rect(21, 3), Erode, 1, [14.0, 15.0, 2.0, 12.0, 14.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 3.0]),
    (rect(21, 3), Dilate, 1, [237.0, 245.0, 242.0, 246.0, 254.0, 251.0, 254.0, 247.0, 249.0, 251.0, 250.0, 253.0]),
    (rect(21, 3), Open, 1, [14.0, 15.0, 2.0, 12.0, 14.0, 29.0, 14.0, 6.0, 12.0, 12.0, 3.0, 4.0]),
    (rect(21, 3), Close, 1, [237.0, 245.0, 242.0, 246.0, 237.0, 250.0, 242.0, 243.0, 244.0, 249.0, 238.0, 253.0]),
    (ellipse(7), Erode, 1, [53.0, 19.0, 4.0, 29.0, 14.0, 44.0, 7.0, 0.0, 0.0, 7.0, 6.0, 3.0]),
    (ellipse(7), Erode, 3, [1.0, 2.0, 2.0, 7.0, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 3.0]),
    (ellipse(7), Dilate, 1, [237.0, 245.0, 237.0, 251.0, 243.0, 235.0, 243.0, 248.0, 248.0, 251.0, 250.0, 253.0]),
    (ellipse(7), Dilate, 3, [254.0, 254.0, 253.0, 251.0, 254.0, 255.0, 255.0, 255.0, 255.0, 255.0, 253.0, 253.0]),
    (ellipse(7), Open, 1, [53.0, 19.0, 10.0, 29.0, 53.0, 45.0, 23.0, 11.0, 3.0, 30.0, 6.0, 22.0]),
    (ellipse(7), Open, 3, [1.0, 2.0, 3.0, 7.0, 1.0, 1.0, 7.0, 0.0, 2.0, 7.0, 2.0, 3.0]),
    (ellipse(7), Close, 1, [237.0, 245.0, 237.0, 251.0, 237.0, 218.0, 216.0, 243.0, 235.0, 247.0, 229.0, 218.0]),
    (ellipse(7), Close, 3, [254.0, 254.0, 253.0, 251.0, 254.0, 251.0, 254.0, 253.0, 251.0, 251.0, 251.0, 249.0]),
    (asym(), Erode, 1, [61.0, 21.0, 80.0, 29.0, 61.0, 52.0, 25.0, 38.0, 7.0, 7.0, 14.0, 3.0]),
    (asym(), Erode, 3, [14.0, 7.0, 10.0, 7.0, 1.0, 44.0, 11.0, 0.0, 0.0, 11.0, 3.0, 4.0]),
    (asym(), Dilate, 1, [237.0, 197.0, 237.0, 220.0, 210.0, 235.0, 191.0, 228.0, 228.0, 249.0, 221.0, 240.0]),
    (asym(), Dilate, 3, [237.0, 245.0, 253.0, 251.0, 243.0, 255.0, 254.0, 248.0, 248.0, 239.0, 251.0, 253.0]),
    (asym(), Open, 1, [61.0, 21.0, 80.0, 45.0, 68.0, 92.0, 46.0, 9.0, 30.0, 62.0, 122.0, 47.0]),
    (asym(), Open, 3, [14.0, 27.0, 10.0, 19.0, 14.0, 44.0, 24.0, 28.0, 24.0, 18.0, 12.0, 42.0]),
    (asym(), Close, 1, [210.0, 197.0, 147.0, 147.0, 232.0, 199.0, 191.0, 155.0, 155.0, 163.0, 123.0, 175.0]),
    (asym(), Close, 3, [237.0, 220.0, 237.0, 239.0, 237.0, 236.0, 236.0, 218.0, 218.0, 239.0, 236.0, 237.0]),
    (side(), Erode, 1, [61.0, 21.0, 237.0, 45.0, 83.0, 107.0, 25.0, 97.0, 228.0, 45.0, 66.0, 86.0]),
    (side(), Dilate, 1, [61.0, 21.0, 237.0, 45.0, 83.0, 107.0, 25.0, 97.0, 228.0, 45.0, 66.0, 86.0]),
    (side(), Open, 1, [61.0, 197.0, 237.0, 160.0, 83.0, 199.0, 25.0, 123.0, 36.0, 171.0, 242.0, 4.0]),
    (side(), Close, 1, [61.0, 197.0, 237.0, 160.0, 83.0, 199.0, 25.0, 123.0, 36.0, 171.0, 242.0, 4.0]),
    (cross(5), Erode, 1, [61.0, 21.0, 14.0, 29.0, 14.0, 92.0, 25.0, 0.0, 3.0, 18.0, 10.0, 4.0]),
    (cross(5), Dilate, 1, [237.0, 245.0, 237.0, 220.0, 233.0, 222.0, 186.0, 243.0, 228.0, 249.0, 242.0, 184.0]),
    (cross(5), Open, 1, [61.0, 104.0, 14.0, 29.0, 68.0, 92.0, 25.0, 65.0, 33.0, 62.0, 51.0, 47.0]),
    (cross(5), Close, 1, [237.0, 197.0, 237.0, 184.0, 226.0, 218.0, 186.0, 243.0, 130.0, 210.0, 189.0, 184.0]),
    ]
}

fn morph(
    ctx: &AdvancedContext,
    img: &TensorHandle,
    typ: MorphologyType,
    (mask, shape): &Element,
    iterations: u32,
) -> TensorHandle {
    geo::morphology(ctx, img, typ, mask, *shape, iterations).unwrap()
}

#[test]
fn morphology_matches_opencv() {
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        let img = upload(&ctx, &texture(H * W), &[H, W]);
        for (element, typ, iterations, want) in &morph_cases() {
            let out = morph(&ctx, &img, *typ, element, *iterations);
            let got = sampled(&download(&ctx, &out), W, &AT);
            let label = format!("{rt} {typ:?} {element:?} x{iterations}");
            compare(&mut failures, label, &got, want, 0.0);
        }
    }
    check(failures);
}

#[test]
fn morphology_matches_the_cpu_backend_at_every_pixel() {
    let cpu = CpuBackend::new().unwrap();
    let mut failures = Vec::new();
    let mut elements = vec![
        rect(1, 1),
        rect(3, 3),
        rect(2, 2),
        rect(4, 6),
        rect(1, 18),
        rect(17, 17),
        rect(33, 70),
        rect(150, 3),
        ellipse(7),
        ellipse(33),
        ellipse(61),
        asym(),
        side(),
        cross(5),
        // No taps: the operation's identity for 8 bits.
        (vec![0; 9], (3, 3)),
        // OpenCV's default, a 3x3 square.
        (vec![], (0, 0)),
    ];
    // A rectangle of taps within a wider mask, and one clear of the anchor.
    let mut inner = rect(5, 5);
    for i in [0, 1, 2, 3, 4, 9, 14, 19, 24] {
        inner.0[i] = 0;
    }
    elements.push(inner);
    elements.push((vec![0, 0, 0, 0, 1, 1], (1, 6)));
    for (rt, ctx) in runtimes() {
        for (h, w) in SIZES {
            let data = texture(2 * h * w);
            let img = upload(&ctx, &data, &[2, h, w]);
            let bytes: Vec<u8> = data.iter().map(|&v| v as u8).collect();
            let shape = TensorShape::new(2, h, w);
            let cpu_img: CpuTensor<u8> = Tensor::from_vec(bytes, shape).unwrap();
            for (mask, (kh, kw)) in &elements {
                let shape = TensorShape::new(1, *kh, *kw);
                let kernel = Tensor::from_vec(mask.clone(), shape).unwrap();
                for typ in [Erode, Dilate, Open, Close] {
                    for iterations in [0, 1, 2] {
                        if iterations == 2 && kh * kw > 200 {
                            continue;
                        }
                        let out =
                            geo::morphology(&ctx, &img, typ, mask, (*kh, *kw), iterations).unwrap();
                        assert_eq!(out.shape()[..], [2, h, w]);
                        let want = cpu.morphology(&cpu_img, typ, &kernel, iterations).unwrap();
                        let want: Vec<f32> = want
                            .as_slice()
                            .unwrap()
                            .iter()
                            .map(|&v| f32::from(v))
                            .collect();
                        let label = format!("{rt} {h}x{w} {typ:?} {kh}x{kw} x{iterations}");
                        compare(&mut failures, label, &download(&ctx, &out), &want, 0.0);
                    }
                }
            }
        }
    }
    check(failures);
}

/// What 8-bit images cannot hold: the order is that of the numbers, negative
/// ones and subnormals included, and a NaN is ignored unless there is
/// nothing else.
#[test]
fn morphology_of_any_float() {
    let mut failures = Vec::new();
    let (h, w) = (20usize, 33usize);
    let mut data = specials();
    data.extend(vec![f32::NAN; 5 * w]);
    data.extend(any_bits(h * w - data.len()));
    let fold = |typ, offsets: &[(isize, isize)]| -> Vec<f32> {
        let at = |x: isize, y: isize| {
            let x = x.clamp(0, w as isize - 1) as usize;
            data[y.clamp(0, h as isize - 1) as usize * w + x]
        };
        (0..h * w)
            .map(|i| {
                offsets
                    .iter()
                    .map(|&(dx, dy)| at((i % w) as isize + dx, (i / w) as isize + dy))
                    .filter(|v| !v.is_nan())
                    .reduce(|a, b| {
                        // `total_cmp` orders -0 below 0, as the kernels do.
                        let keep = a.total_cmp(&b).is_lt() == (typ == Erode);
                        if keep { a } else { b }
                    })
                    .unwrap_or(f32::NAN)
            })
            .collect()
    };
    for (rt, ctx) in runtimes() {
        let img = upload(&ctx, &data, &[h, w]);
        for element in [
            rect(3, 3),
            rect(1, 45),
            rect(1, 2),
            cross(5),
            asym(),
            ellipse(61),
            // More taps than one launch visits.
            ellipse(151),
        ] {
            let (kh, kw) = element.1;
            let offsets: Vec<_> = (0..kh * kw)
                .filter(|&i| element.0[i] != 0)
                .map(|i| {
                    let (x, y) = ((i % kw) as isize, (i / kw) as isize);
                    (x - (kw / 2) as isize, y - (kh / 2) as isize)
                })
                .collect();
            for typ in [Erode, Dilate] {
                let got = download(&ctx, &morph(&ctx, &img, typ, &element, 1));
                let label = format!("{rt} {typ:?} {kh}x{kw}");
                compare_bits(&mut failures, label, &got, &fold(typ, &offsets), true);
            }
        }
    }
    check(failures);
}

// -------------------------------------------------------------- pyramid_down

#[test]
fn pyramid_down_matches_opencv() {
    let size = (W.div_ceil(2), H.div_ceil(2));
    // `cv2.pyrDown` of the texture.
    let want: [f32; 10] = [
        149.2969, 151.2656, 135.4062, 105.8594, 105.5859, 125.3242, 136.3008, 120.1484, 76.5117,
        122.1562,
    ];
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        let img = upload(&ctx, &texture(H * W), &[H, W]);
        let out = geo::pyramid_down(&ctx, &img).unwrap();
        assert_eq!(out.shape()[..], [size.1, size.0]);
        let got = sampled(&download(&ctx, &out), size.0, &at_size(size));
        compare(&mut failures, rt.into(), &got, &want, TOL);
    }
    check(failures);
}

#[test]
fn pyramid_down_matches_the_cpu_backend_at_every_pixel() {
    let cpu = CpuBackend::new().unwrap();
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        for (h, w) in SIZES.into_iter().chain([(2, 2), (1, 2), (33, 34)]) {
            let data = fractional(3 * h * w);
            let img = upload(&ctx, &data, &[3, h, w]);
            let out = geo::pyramid_down(&ctx, &img).unwrap();
            assert_eq!(out.shape()[..], [3, h.div_ceil(2), w.div_ceil(2)]);
            let want = cpu.pyramid_down(&cpu_tensor(&data, 3, h, w)).unwrap();
            let want = want.as_slice().unwrap();
            compare(
                &mut failures,
                format!("{rt} {h}x{w}"),
                &download(&ctx, &out),
                want,
                1e-4,
            );
        }
    }
    check(failures);
}

// --------------------------------------------------------------- convolve_2d

/// A filter: `(weights, (height, width))`.
type Filter = (Vec<f32>, (usize, usize));

#[rustfmt::skip]
fn filter(name: &str) -> Filter {
    match name {
        "3x3" => (vec![1.0, -2.0, 3.0, 0.5, 4.0, -1.0, -3.0, 2.0, 0.25], (3, 3)),
        "4x5" => ((0..20).map(|i| i as f32 * 0.125 - 1.0).collect(), (4, 5)),
        _ => ((0..9).map(|i| (i as f32 - 3.0) * 0.5).collect(), (1, 9)),
    }
}

/// `(filter, border, values at AT)`: `cv2.filter2D` of the texture, padded
/// with `cv2.copyMakeBorder`, because `filter2D` takes no wrapping border.
#[rustfmt::skip]
const FILTER: [(&str, BorderMode<f32>, [f32; AT.len()]); 15] = [
    ("3x3", Constant(7.5), [498.25, 526.875, 970.625, 243.875, 1159.0, 147.5, 448.5, 1143.75, -189.5, 275.5, 247.5, 269.0]),
    ("3x3", Replicate, [459.5, 599.75, 975.25, 240.75, 1159.0, 651.5, 372.25, 1143.75, -189.5, 275.5, 247.5, 269.0]),
    ("3x3", Reflect, [459.5, 599.75, 975.25, 240.75, 1159.0, 651.5, 372.25, 1143.75, -189.5, 275.5, 247.5, 269.0]),
    ("3x3", Wrap, [-159.5, 1213.75, 729.75, 535.75, 1159.0, 142.5, 452.75, 1143.75, -189.5, 275.5, 247.5, 269.0]),
    ("3x3", Reflect101, [212.5, 860.75, 1019.5, 301.0, 1159.0, 162.5, 315.25, 1143.75, -189.5, 275.5, 247.5, 269.0]),
    ("4x5", Constant(7.5), [838.3125, 716.0625, -7.5, -414.5, 391.0, 1027.8125, 246.75, 165.0, 751.0, 776.375, 226.25, 321.625]),
    ("4x5", Replicate, [924.875, 990.0, 819.0, -369.0, 447.5, 390.0, 77.375, 165.0, 751.0, 776.375, 226.25, 321.625]),
    ("4x5", Reflect, [568.125, 582.0, 613.75, -293.125, 447.5, 411.875, 85.25, 165.0, 751.0, 776.375, 226.25, 321.625]),
    ("4x5", Wrap, [867.0, 727.0, 301.75, 440.25, 284.5, 527.875, 274.375, 165.0, 751.0, 776.375, 226.25, 321.625]),
    ("4x5", Reflect101, [613.75, 794.0, 312.5, 553.0, 316.875, 512.125, 210.5, 165.0, 751.0, 776.375, 226.25, 321.625]),
    ("1x9", Constant(7.5), [979.0, -171.0, 932.0, -512.0, 1192.0, 190.5, 791.0, 405.5, 366.5, 519.0, 578.5, 671.5]),
    ("1x9", Replicate, [818.5, 861.5, 243.5, -361.5, 965.5, 190.5, 738.5, 405.5, 366.5, 519.0, 578.5, 671.5]),
    ("1x9", Reflect, [373.5, 754.5, 741.0, 312.0, 867.5, 190.5, 319.5, 405.5, 366.5, 519.0, 578.5, 671.5]),
    ("1x9", Wrap, [555.5, 1091.5, 496.0, 131.0, 877.0, 190.5, 729.0, 405.5, 366.5, 519.0, 578.5, 671.5]),
    ("1x9", Reflect101, [668.5, 483.5, 563.5, 613.5, 943.5, 190.5, 510.5, 405.5, 366.5, 519.0, 578.5, 671.5]),
];

#[test]
fn convolve_2d_matches_opencv() {
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        let img = upload(&ctx, &texture(H * W), &[H, W]);
        for (name, border, want) in &FILTER {
            let (weights, (kh, kw)) = filter(name);
            let kernel = upload(&ctx, &weights, &[kh, kw]);
            let out = geo::convolve_2d(&ctx, &img, &kernel, *border).unwrap();
            let got = sampled(&download(&ctx, &out), W, &AT);
            compare(
                &mut failures,
                format!("{rt} {name} {border:?}"),
                &got,
                want,
                TOL,
            );
        }
    }
    check(failures);
}

#[test]
fn convolve_2d_matches_the_cpu_backend_at_every_pixel() {
    let cpu = CpuBackend::new().unwrap();
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        for (h, w) in SIZES {
            let data = fractional(2 * h * w);
            let img = upload(&ctx, &data, &[2, h, w]);
            let cpu_img = cpu_tensor(&data, 2, h, w);
            // One tap, even, one-dimensional, the last that fits in shared
            // memory for its width, and the first that does not.
            for (kh, kw) in [(1, 1), (3, 3), (4, 5), (1, 9), (11, 11), (49, 49), (50, 49)] {
                // Weights of magnitude 1/taps or less, so the sum stays in the
                // range of the image and the tolerance means the same.
                let n = (kh * kw) as f32;
                let weights: Vec<f32> = texture(kh * kw)
                    .iter()
                    .map(|v| (v / 128.0 - 0.5) / n)
                    .collect();
                let kernel = upload(&ctx, &weights, &[kh, kw]);
                let cpu_kernel = cpu_tensor(&weights, 1, kh, kw);
                for border in BORDERS {
                    let out = geo::convolve_2d(&ctx, &img, &kernel, border).unwrap();
                    assert_eq!(out.shape()[..], [2, h, w]);
                    let want = cpu.convolve_2d(&cpu_img, &cpu_kernel, border).unwrap();
                    let label = format!("{rt} {h}x{w} {kh}x{kw} {border:?}");
                    let want = want.as_slice().unwrap();
                    compare(&mut failures, label, &download(&ctx, &out), want, 1e-3);
                }
            }
        }
    }
    check(failures);
}

/// More taps than one launch visits, so the sum is carried over, in the middle
/// of a row and at its end.
#[test]
fn convolve_2d_with_a_huge_kernel_matches_the_cpu_backend() {
    let cpu = CpuBackend::new().unwrap();
    let mut failures = Vec::new();
    let (h, w) = (19, 21);
    let data = fractional(2 * h * w);
    let cpu_img = cpu_tensor(&data, 2, h, w);
    for (rt, ctx) in runtimes() {
        let img = upload(&ctx, &data, &[2, h, w]);
        for (kh, kw) in [(131, 130), (3, 8192)] {
            let n = (kh * kw) as f32;
            let weights: Vec<f32> = texture(kh * kw).iter().map(|v| v / 128.0 / n).collect();
            let kernel = upload(&ctx, &weights, &[kh, kw]);
            let cpu_kernel = cpu_tensor(&weights, 1, kh, kw);
            for border in BORDERS {
                let out = geo::convolve_2d(&ctx, &img, &kernel, border).unwrap();
                let want = cpu.convolve_2d(&cpu_img, &cpu_kernel, border).unwrap();
                let label = format!("{rt} {kh}x{kw} {border:?}");
                let want = want.as_slice().unwrap();
                compare(&mut failures, label, &download(&ctx, &out), want, 1e-2);
            }
        }
    }
    check(failures);
}

// ------------------------------------------------------------------ launching

/// Every kernel is launched in slices to leave the GPU to others in between,
/// and where a slice ends must not show in the result.
#[test]
fn results_do_not_depend_on_the_slice_budget() {
    let (h, w) = (45usize, 201usize);
    let k = CameraIntrinsics::new(150.0, 150.0, 100.0, 22.0, w as u32, h as u32);
    let d = Distortion::new(0.1, -0.02, 0.001, 0.002, 0.0);
    let id = nalgebra::Matrix3::identity();
    let data = fractional(3 * h * w);
    let weights: Vec<f32> = texture(51 * 51).iter().map(|v| v / 255.0).collect();
    let map: Vec<f32> = texture(h * w).iter().map(|v| v / 4.0).collect();
    for (rt, ctx) in runtimes() {
        let ctx = &ctx;
        let img = upload(ctx, &data, &[3, h, w]);
        let gray = upload(ctx, &data[..h * w], &[h, w]);
        let map = upload(ctx, &map, &[h, w]);
        let small = upload(ctx, &weights[..15], &[3, 5]);
        let large = upload(ctx, &weights, &[51, 51]);
        let run = || {
            let morph = |element: Element, iterations| {
                geo::morphology(ctx, &img, Open, &element.0, element.1, iterations)
            };
            [
                (
                    "threshold",
                    geo::threshold(ctx, &img, 99.0, 1.0, ThresholdType::ToZero),
                ),
                (
                    "to gray",
                    geo::cvt_color(ctx, &img, ColorConversion::RgbToGray),
                ),
                (
                    "to rgb",
                    geo::cvt_color(ctx, &gray, ColorConversion::GrayToRgb),
                ),
                ("nearest", geo::resize_with(ctx, &img, (99, 80), Nearest)),
                ("linear", geo::resize(ctx, &img, (99, 80))),
                ("lanczos", geo::resize_with(ctx, &img, (99, 80), Lanczos)),
                (
                    "warp",
                    geo::warp(ctx, &img, &AFFINE, (99, 80), WarpType::Affine),
                ),
                ("remap", geo::remap(ctx, &img, &map, &map, Cubic, Wrap)),
                (
                    "undistort",
                    geo::undistort(ctx, &img, &k, &d, &id, &k, Linear, Reflect),
                ),
                ("no taps", morph((vec![0; 9], (3, 3)), 1)),
                ("rectangle", morph(rect(3, 5), 1)),
                ("lines", morph(rect(19, 40), 1)),
                ("element", morph(asym(), 2)),
                ("large element", morph(ellipse(61), 1)),
                ("pyramid_down", geo::pyramid_down(ctx, &img)),
                ("filter", geo::convolve_2d(ctx, &img, &small, Reflect101)),
                (
                    "large filter",
                    geo::convolve_2d(ctx, &img, &large, Constant(7.5)),
                ),
            ]
            .map(|(name, out)| (name, download(ctx, &out.unwrap())))
        };
        let budget = launch::slice_budget(ctx.client());
        launch::set_slice_budget(ctx.client(), None);
        let whole = run();
        // One cube, then at most twice as many as before.
        launch::set_slice_budget(ctx.client(), Some(Duration::from_nanos(1)));
        let sliced = run();
        launch::set_slice_budget(ctx.client(), budget);
        for ((name, whole), (_, sliced)) in whole.iter().zip(&sliced) {
            assert_eq!(whole, sliced, "{rt} {name}");
        }
    }
}

// -------------------------------------------------- bad and empty input, NaN

#[test]
fn malformed_input_is_rejected() {
    let k = CameraIntrinsics::new(4.0, 4.0, 2.0, 1.5, 4, 3);
    let singular = CameraIntrinsics::new(0.0, 4.0, 2.0, 1.5, 4, 3);
    let d = Distortion::new(0.0, 0.0, 0.0, 0.0, 0.0);
    let id = nalgebra::Matrix3::identity();
    for (rt, ctx) in runtimes() {
        println!("{rt}");
        let ctx = &ctx;
        let t = |shape: &[usize]| upload(ctx, &texture(shape.iter().product()), shape);
        let (row, img, planes) = (t(&[12]), t(&[3, 4]), t(&[3, 3, 4]));
        let typ = WarpType::Affine;
        assert!(geo::cvt_color(ctx, &img, ColorConversion::RgbToGray).is_err());
        assert!(geo::cvt_color(ctx, &planes, ColorConversion::GrayToRgb).is_err());
        assert!(geo::cvt_color(ctx, &row, ColorConversion::GrayToRgb).is_err());
        assert!(geo::resize(ctx, &row, (2, 2)).is_err());
        assert!(geo::resize(ctx, &img, (usize::MAX, 2)).is_err());
        assert!(geo::warp(ctx, &row, &AFFINE, (2, 2), typ).is_err());
        assert!(geo::warp(ctx, &img, &AFFINE, (usize::MAX, 2), typ).is_err());
        assert!(geo::remap(ctx, &img, &img, &t(&[4, 3]), Linear, Wrap).is_err());
        assert!(geo::remap(ctx, &img, &planes, &planes, Linear, Wrap).is_err());
        assert!(geo::undistort(ctx, &row, &k, &d, &id, &k, Linear, Wrap).is_err());
        assert!(geo::undistort(ctx, &img, &k, &d, &id, &singular, Linear, Wrap).is_err());
        let zero = nalgebra::Matrix3::zeros();
        assert!(geo::undistort(ctx, &img, &k, &d, &zero, &k, Linear, Wrap).is_err());
        assert!(geo::morphology(ctx, &row, Erode, &[1], (1, 1), 1).is_err());
        assert!(geo::morphology(ctx, &img, Erode, &[1], (1, 2), 1).is_err());
        assert!(geo::pyramid_down(ctx, &row).is_err());
        assert!(geo::convolve_2d(ctx, &row, &img, Wrap).is_err());
        assert!(geo::convolve_2d(ctx, &img, &row, Wrap).is_err());
        // More rows than WebGPU can dispatch tiles for: an error and not a
        // lost device, which the next call shows.
        let tall = upload(ctx, &vec![1.0; 1_100_000], &[1_100_000, 1]);
        assert!(geo::pyramid_down(ctx, &tall).is_ok());
        assert!(geo::convolve_2d(ctx, &tall, &t(&[1, 1]), Wrap).is_err());
        assert!(geo::resize(ctx, &img, (4, 3)).is_ok());
        assert_eq!(download(ctx, &img).len(), 12);
    }
}

/// Empty images give what they give on the CPU backend: an empty result, or an
/// error where there is nothing to sample.
#[test]
fn empty_images() {
    let cpu = CpuBackend::new().unwrap();
    let k = CameraIntrinsics::new(4.0, 4.0, 2.0, 1.5, 4, 3);
    let none = CameraIntrinsics::new(4.0, 4.0, 2.0, 1.5, 0, 3);
    let d = Distortion::new(0.0, 0.0, 0.0, 0.0, 0.0);
    let id = nalgebra::Matrix3::identity();
    let typ = WarpType::Affine;
    for (rt, ctx) in runtimes() {
        println!("{rt}");
        let ctx = &ctx;
        let t = |shape: &[usize]| upload(ctx, &texture(shape.iter().product()), shape);
        let is_empty = |out: cv_hal::Result<TensorHandle>, shape: &[usize]| {
            let out = out.unwrap();
            assert_eq!(out.shape()[..], *shape);
            assert!(download(ctx, &out).is_empty());
        };
        let (img, one) = (t(&[3, 4]), t(&[1, 1]));
        let cpu_empty = cpu_tensor(&[], 1, 0, 4);
        let empty = t(&[0, 4]);

        is_empty(
            geo::threshold(ctx, &empty, 1.0, 2.0, ThresholdType::Trunc),
            &[0, 4],
        );
        let gray = geo::cvt_color(ctx, &t(&[3, 0, 4]), ColorConversion::BgrToGray);
        is_empty(gray, &[0, 4]);
        is_empty(
            geo::cvt_color(ctx, &empty, ColorConversion::GrayToRgb),
            &[3, 0, 4],
        );

        is_empty(geo::resize(ctx, &img, (0, 5)), &[5, 0]);
        is_empty(geo::resize_with(ctx, &empty, (0, 5), Cubic), &[5, 0]);
        is_empty(geo::resize(ctx, &t(&[0, 3, 4]), (2, 5)), &[0, 5, 2]);
        assert!(geo::resize(ctx, &empty, (2, 5)).is_err());
        assert!(cpu.resize(&cpu_empty, (2, 5)).is_err());

        is_empty(geo::warp(ctx, &img, &AFFINE, (0, 5), typ), &[5, 0]);
        assert!(geo::warp(ctx, &empty, &AFFINE, (0, 5), typ).is_err());
        assert!(cpu.warp(&cpu_empty, &AFFINE, (0, 5), typ).is_err());
        is_empty(
            geo::remap(ctx, &empty, &empty, &empty, Linear, Wrap),
            &[0, 4],
        );
        assert!(geo::remap(ctx, &empty, &img, &img, Linear, Wrap).is_err());
        is_empty(
            geo::undistort(ctx, &img, &k, &d, &id, &none, Linear, Wrap),
            &[3, 0],
        );
        assert!(geo::undistort(ctx, &empty, &k, &d, &id, &k, Linear, Wrap).is_err());

        is_empty(
            geo::morphology(ctx, &empty, Open, &[1; 9], (3, 3), 1),
            &[0, 4],
        );
        assert!(geo::pyramid_down(ctx, &empty).is_err());
        assert!(cpu.pyramid_down(&cpu_empty).is_err());
        is_empty(geo::pyramid_down(ctx, &t(&[0, 3, 4])), &[0, 2, 2]);
        is_empty(geo::convolve_2d(ctx, &empty, &one, Wrap), &[0, 4]);
        assert!(geo::convolve_2d(ctx, &img, &empty, Wrap).is_err());
        assert!(cpu.convolve_2d(&cpu_empty, &cpu_empty, Wrap).is_err());
    }
}

/// A NaN and an infinity reach the outputs they reach on the CPU backend.
#[test]
fn nan_and_infinity_spread_as_on_the_cpu_backend() {
    let cpu = CpuBackend::new().unwrap();
    let mut failures = Vec::new();
    let (h, w) = (19, 21);
    let mut data = fractional(h * w);
    data[4 * w + 5] = f32::NAN;
    data[12 * w + 17] = f32::INFINITY;
    data[17 * w] = f32::NEG_INFINITY;
    let cpu_img = cpu_tensor(&data, 1, h, w);
    let weights = [0.5, 0.0, -0.25, 1.0, 0.125, 0.0];
    let cpu_kernel = cpu_tensor(&weights, 1, 2, 3);
    for (rt, ctx) in runtimes() {
        let img = upload(&ctx, &data, &[h, w]);
        let kernel = upload(&ctx, &weights, &[2, 3]);
        let half = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]];
        let typ = WarpType::Affine;
        let cases = [
            (
                "resize",
                geo::resize(&ctx, &img, (30, 40)),
                cpu.resize(&cpu_img, (30, 40)),
            ),
            (
                "warp",
                geo::warp(&ctx, &img, &half, (40, 38), typ),
                cpu.warp(&cpu_img, &half, (40, 38), typ),
            ),
            (
                "pyramid_down",
                geo::pyramid_down(&ctx, &img),
                cpu.pyramid_down(&cpu_img),
            ),
            (
                "convolve_2d",
                geo::convolve_2d(&ctx, &img, &kernel, Reflect),
                cpu.convolve_2d(&cpu_img, &cpu_kernel, Reflect),
            ),
        ];
        for (name, got, want) in cases {
            let (got, want) = (download(&ctx, &got.unwrap()), want.unwrap());
            assert!(got.iter().any(|v| v.is_nan()));
            let want = want.as_slice().unwrap();
            compare(&mut failures, format!("{rt} {name}"), &got, want, 1e-4);
        }
    }
    check(failures);
}

/// The kernels index flat and row-major, so an input with padded rows has to
/// be packed before it reaches one.
#[test]
fn padded_rows_do_not_reach_the_kernels() {
    let (h, w) = (9usize, 11usize);
    let k = CameraIntrinsics::new(9.0, 9.0, 5.0, 4.0, w as u32, h as u32);
    let d = Distortion::new(0.1, 0.0, 0.0, 0.0, 0.0);
    let id = nalgebra::Matrix3::identity();
    let run = |ctx: &AdvancedContext, a: &TensorHandle, map: &TensorHandle| {
        [
            geo::threshold(ctx, a, 100.0, 1.0, ThresholdType::ToZero),
            geo::cvt_color(ctx, a, ColorConversion::GrayToRgb),
            geo::resize(ctx, a, (13, 8)),
            geo::resize_with(ctx, a, (13, 8), Lanczos),
            geo::warp(ctx, a, &AFFINE, (9, 5), WarpType::Affine),
            geo::remap(ctx, a, map, map, Linear, Wrap),
            geo::undistort(ctx, a, &k, &d, &id, &k, Linear, Reflect),
            geo::morphology(ctx, a, Erode, &[1; 9], (3, 3), 1),
            geo::morphology(ctx, a, Open, &asym().0, (5, 4), 2),
            geo::pyramid_down(ctx, a),
            geo::convolve_2d(ctx, a, map, Reflect),
        ]
        .map(|out| download(ctx, &out.unwrap()))
    };
    let small: Vec<f32> = fractional(h * w).iter().map(|v| v / 24.0).collect();
    for (rt, ctx) in runtimes() {
        let pad = |data: &[f32]| {
            let stride = w + 5;
            let mut rows = vec![-1000.0f32; h * stride];
            for (y, row) in data.chunks(w).enumerate() {
                rows[y * stride..y * stride + w].copy_from_slice(row);
            }
            let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
            let handle = ctx.client().create_from_slice(&bytes);
            TensorHandle::new(handle, [h, w], [stride, 1], proto::f32_storage())
        };
        let data = fractional(h * w);
        let want = run(
            &ctx,
            &upload(&ctx, &data, &[h, w]),
            &upload(&ctx, &small, &[h, w]),
        );
        let got = run(&ctx, &pad(&data), &pad(&small));
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            assert_eq!(got, want, "{rt}, call {i}");
        }
    }
}

// ------------------------------------------------------------------- timings

type Contender<'a> = (String, Box<dyn FnMut(usize) + 'a>);

/// Median times in microseconds: one call then a wait for the device, and
/// eight calls then one wait, divided by eight, also at the 10th percentile.
/// The contenders take turns, so a neighbour's load on the machine falls on all
/// of them.
fn race(rounds: usize, contenders: &mut [Contender]) {
    const BATCH: usize = 8;
    let mut times = vec![[Vec::new(), Vec::new()]; contenders.len()];
    for (_, run) in contenders.iter_mut() {
        // Compiles the kernels and fills the allocators.
        run(BATCH);
        run(1);
    }
    for _ in 0..rounds {
        for ((_, run), times) in contenders.iter_mut().zip(&mut times) {
            for (calls, times) in [1, BATCH].into_iter().zip(times) {
                let start = Instant::now();
                run(calls);
                times.push(start.elapsed().as_secs_f64() * 1e6 / calls as f64);
            }
        }
    }
    for ((name, _), [single, batched]) in contenders.iter().zip(&mut times) {
        single.sort_by(f64::total_cmp);
        batched.sort_by(f64::total_cmp);
        println!(
            "  {name:<12} {:>9.1} {:>9.1} {:>9.1}",
            single[rounds / 2],
            batched[rounds / 2],
            batched[rounds / 10]
        );
    }
}

/// CubeCL against the hand-written WGSL kernels at 1080p, on the same wgpu
/// device and on CUDA. `CASE=warp` in the environment runs the cases whose
/// name contains it.
#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings() {
    /// What a WGSL kernel returns, kept alive until the timed region ends.
    type Kept = Box<dyn std::any::Any>;

    let g = pollster::block_on(GpuContext::init_global()).unwrap();
    println!("WGSL on {}", g.device.adapter_info().name);
    let runtimes = runtimes();
    let (h, w) = (1080usize, 1920usize);

    let kept = |t: cv_hal::Result<cv_hal::GpuTensor<f32>>| -> Kept { Box::new(t.unwrap()) };
    let to_gpu = |data: &[f32], c, h, w| cpu_tensor(data, c, h, w).to_gpu_ctx(g).unwrap();
    let data = texture(3 * h * w);
    let gray = to_gpu(&data[..h * w], 1, h, w);
    let rgb = to_gpu(&data, 3, h, w);
    // A swirl of a few pixels, as a lens correction gives.
    let map = |vertical: bool| -> Vec<f32> {
        (0..h * w)
            .map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                if vertical {
                    y + 5.0 * (x * 0.02).sin()
                } else {
                    x + 5.0 * (y * 0.01).sin()
                }
            })
            .collect()
    };
    let (map_x, map_y) = (map(false), map(true));
    let (mx, my) = (to_gpu(&map_x, 1, h, w), to_gpu(&map_y, 1, h, w));
    let bytes: Vec<u8> = data[..h * w].iter().map(|&v| v as u8).collect();
    let bytes: CpuTensor<u8> = Tensor::from_vec(bytes, TensorShape::new(1, h, w)).unwrap();
    let bytes = bytes.to_gpu_ctx(g).unwrap();
    // The gray image, the colour one and the two maps.
    let inputs: Vec<[TensorHandle; 4]> = runtimes
        .iter()
        .map(|(_, ctx)| {
            [
                upload(ctx, &data[..h * w], &[h, w]),
                upload(ctx, &data, &[3, h, w]),
                upload(ctx, &map_x, &[h, w]),
                upload(ctx, &map_y, &[h, w]),
            ]
        })
        .collect();

    let filter = std::env::var("CASE").unwrap_or_default();
    type Cube<'a> =
        &'a dyn Fn(&AdvancedContext, &[TensorHandle; 4]) -> cv_hal::Result<TensorHandle>;
    let time = |name: String, cube: Cube, wgsl: Option<&dyn Fn() -> Kept>| {
        if !name.contains(&filter) {
            return;
        }
        println!("{name}: us, synced each call / every eighth / 10th percentile");
        let mut contenders: Vec<Contender> = Vec::new();
        for ((rt, ctx), input) in runtimes.iter().zip(&inputs) {
            let run = move |calls: usize| {
                for _ in 0..calls {
                    black_box(cube(ctx, input).unwrap());
                }
                pollster::block_on(ctx.client().sync()).unwrap();
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        if let Some(wgsl) = wgsl {
            let run = move |calls: usize| {
                for _ in 0..calls {
                    black_box(wgsl());
                }
                let wait = wgpu::PollType::wait_indefinitely();
                g.device.poll(wait).unwrap();
            };
            contenders.push(("WGSL".into(), Box::new(run)));
        }
        race(40, &mut contenders);
    };

    let code = ColorConversion::RgbToGray;
    time(
        "cvt_color RgbToGray".into(),
        &|c, t| geo::cvt_color(c, &t[1], code),
        Some(&|| kept(g.cvt_color(&rgb, code))),
    );
    let code = ColorConversion::GrayToRgb;
    time(
        "cvt_color GrayToRgb".into(),
        &|c, t| geo::cvt_color(c, &t[0], code),
        None,
    );
    let typ = ThresholdType::Binary;
    time(
        "threshold".into(),
        &|c, t| geo::threshold(c, &t[0], 99.0, 255.0, typ),
        Some(&|| kept(g.threshold(&gray, 99.0, 255.0, typ))),
    );
    for size in [(1280, 720), (2560, 1440)] {
        for interpolation in INTERPOLATIONS {
            // WGSL runs Lanczos for Cubic and has no Nearest.
            let wgsl = || kept(g.resize_with(&gray, size, interpolation));
            time(
                format!("resize {interpolation:?} to {size:?}"),
                &|c, t| geo::resize_with(c, &t[0], size, interpolation),
                (interpolation != Nearest).then_some(&wgsl),
            );
        }
    }
    let m = [[0.98, 0.05, 3.0], [-0.04, 0.97, 20.0], [1e-5, 2e-5, 1.0]];
    let typ = WarpType::Perspective;
    time(
        "warp".into(),
        &|c, t| geo::warp(c, &t[0], &m, (w, h), typ),
        Some(&|| kept(g.warp(&gray, &m, (w, h), typ))),
    );
    let k = CameraIntrinsics::new(1000.0, 1000.0, 960.0, 540.0, w as u32, h as u32);
    let d = Distortion::new(-0.2, 0.05, 0.001, -0.001, 0.0);
    let id = nalgebra::Matrix3::identity();
    let black = Constant(0.0);
    for interpolation in INTERPOLATIONS {
        let wgsl = || kept(g.remap(&gray, &mx, &my, interpolation, Reflect101));
        time(
            format!("remap {interpolation:?}"),
            &|c, t| geo::remap(c, &t[0], &t[2], &t[3], interpolation, Reflect101),
            (interpolation != Lanczos).then_some(&wgsl),
        );
    }
    time(
        "undistort".into(),
        &|c, t| geo::undistort(c, &t[0], &k, &d, &id, &k, Linear, black),
        Some(&|| kept(g.undistort(&gray, &k, &d, &id, &k, Linear, black))),
    );
    for (name, (mask, (kh, kw))) in [
        ("rect 3", rect(3, 3)),
        ("rect 7", rect(7, 7)),
        ("rect 15", rect(15, 15)),
        ("rect 21", rect(21, 21)),
        ("cross 3", cross(3)),
        ("ellipse 7", ellipse(7)),
        ("ellipse 15", ellipse(15)),
    ] {
        let shape = TensorShape::new(1, kh, kw);
        let kernel: CpuTensor<u8> = Tensor::from_vec(mask.clone(), shape).unwrap();
        let kernel = kernel.to_gpu_ctx(g).unwrap();
        time(
            format!("dilate {name}"),
            &|c, t| geo::morphology(c, &t[0], Dilate, &mask, (kh, kw), 1),
            Some(&|| Box::new(g.morphology(&bytes, Dilate, &kernel, 1).unwrap())),
        );
    }
    time(
        "pyramid_down".into(),
        &|c, t| geo::pyramid_down(c, &t[0]),
        Some(&|| kept(g.pyramid_down(&gray))),
    );
    for n in [3usize, 5, 9, 15] {
        let weights = vec![1.0 / (n * n) as f32; n * n];
        let kernel = to_gpu(&weights, 1, n, n);
        time(
            format!("convolve_2d {n}x{n}"),
            &|c, t| geo::convolve_2d(c, &t[0], &upload(c, &weights, &[n, n]), Reflect101),
            Some(&|| kept(g.convolve_2d(&gray, &kernel, Reflect101))),
        );
    }
}
