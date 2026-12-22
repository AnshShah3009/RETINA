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
use std::time::Instant;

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
