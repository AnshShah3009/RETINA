//! The CubeCL image filters against OpenCV and the CPU backend.
//!
//! * [`adv::bilateral_filter_opencv`] is `cv2.bilateralFilter` on `CV_32FC1`:
//!   the disc of offsets within the radius, a reflect-101 border, radius
//!   `d / 2` or `cvRound(1.5 * sigma_space)`, at least 1.
//! * [`adv::gaussian_blur_sigma`] is `cv2.GaussianBlur` with
//!   `BORDER_REPLICATE`, the border the CPU backend uses.
//! * [`adv::sobel`] is `cv2.Sobel` with `ksize` 3 or 5 and `BORDER_REPLICATE`.
//!
//! The reference values are from OpenCV 4.13 with `cv2.ipp.setUseIPP(False)`,
//! at the pixels [`AT`] of the image [`texture`] builds: every corner, all four
//! edges, and both sides of the seams of the 16-pixel tiles the kernels work
//! in. The CPU comparison then covers every pixel of images whose size is
//! awkward for the kernels, and a last test covers the memory layout of every
//! function in the module.
//!
//! Every check runs on the wgpu runtime, and on CUDA as well when the build
//! links it (`--features cubecl,cubecl/cuda`) and the machine has a device.
//!
//! The ignored `timings` test prints how these kernels compare with the
//! hand-written WGSL ones:
//!
//!   cargo test -p cv-hal --features cubecl,cubecl/cuda --test cubecl_image \
//!     -- --ignored --nocapture

#![cfg(feature = "cubecl")]

use std::hint::black_box;
use std::time::Instant;

use cubecl::std::tensor::TensorHandle;
use cubecl_wgpu::WgpuDevice;
use cv_core::{CpuTensor, Tensor, TensorShape};
use cv_hal::context::ComputeContext;
use cv_hal::cpu::CpuBackend;
use cv_hal::gpu::GpuContext;
use cv_hal::gpu_kernels::cubecl_advanced as adv;
use cv_hal::gpu_kernels::cubecl_proto as proto;
use cv_hal::tensor_ext::TensorToGpu;

/// Size of the image the OpenCV values were taken from.
const W: usize = 37;
const H: usize = 35;

/// The `(x, y)` each reference array samples, in order.
#[rustfmt::skip]
const AT: [(usize, usize); 20] = [
    (0, 0), (36, 0), (0, 34), (36, 34), (1, 2), (35, 33), (18, 0), (0, 17), (15, 15), (16, 15),
    (15, 16), (16, 16), (31, 31), (32, 31), (31, 32), (32, 32), (20, 9), (7, 24), (33, 5), (5, 33),
];

/// Worst accepted distance, in grey levels of a 0..=255 image.
const TOL: f32 = 1e-3;

/// `(d, sigma_color, sigma_space, cv2 values at [`AT`])`.
type BilateralCase = (i32, f32, f32, [f32; AT.len()]);

#[rustfmt::skip]
const BILATERAL: [BilateralCase; 8] = [
    (5, 30.0, 3.0, [
        70.1503, 185.0537, 235.0224, 37.3220, 224.1495, 165.2214, 123.4791, 35.4072, 233.6077, 102.1967,
        233.2721, 16.2119, 237.9028, 98.0699, 106.4973, 147.4156, 75.9486, 46.8686, 47.0648, 129.3664,
    ]),
    // d = 1: radius clamped up to 1
    (1, 50.0, 3.0, [
        62.5418, 173.7223, 210.0579, 37.5610, 207.1946, 171.1862, 123.7068, 48.5436, 229.9395, 95.2945,
        231.0345, 26.2074, 240.0987, 111.4080, 105.7941, 130.5226, 77.6885, 45.6638, 50.1784, 128.8904,
    ]),
    // cvRound(2.25) = 2, where ceil gives 3
    (0, 60.0, 1.5, [
        75.2180, 189.3422, 184.0327, 45.1329, 210.5469, 163.4314, 126.1593, 74.5347, 202.1677, 94.1199,
        214.2739, 34.5414, 230.4166, 99.6477, 110.7478, 145.0306, 73.4011, 63.0996, 57.1279, 132.0675,
    ]),
    (9, 80.0, 4.0, [
        96.0590, 148.8244, 162.2646, 80.3352, 188.4288, 153.5411, 117.9161, 66.4534, 169.9863, 109.2689,
        169.9842, 53.3562, 195.4120, 112.7232, 109.9306, 148.2748, 88.6210, 87.5783, 85.1495, 130.9731,
    ]),
    (7, 45.0, 2.5, [
        71.2185, 162.6766, 188.8110, 49.1704, 216.1745, 164.6214, 116.1403, 39.6840, 207.3270, 109.3052,
        217.6178, 27.6836, 227.0458, 96.5954, 95.6819, 152.5037, 71.8635, 57.5231, 63.7614, 125.9404,
    ]),
    (15, 70.0, 5.0, [
        83.7274, 148.5011, 184.6536, 68.5092, 191.7445, 154.8109, 121.2896, 62.8191, 185.5258, 113.3901,
        190.0479, 51.9525, 200.2955, 105.4992, 104.6015, 145.0652, 87.2880, 80.7437, 78.6395, 130.1623,
    ]),
    (31, 90.0, 9.0, [
        95.6042, 137.7870, 172.6557, 76.0068, 177.6781, 140.7160, 121.1472, 82.0333, 174.4760, 118.9704,
        180.0055, 66.4212, 179.4951, 106.9965, 107.5333, 134.5036, 99.9003, 91.5490, 88.7144, 128.9844,
    ]),
    (61, 100.0, 20.0, [
        97.4550, 135.6424, 168.2572, 82.0161, 168.5611, 138.6428, 122.0775, 85.8259, 167.2280, 121.4145,
        172.2527, 76.5843, 172.2324, 110.2892, 110.5333, 133.5055, 104.3684, 93.1495, 90.7781, 124.7905,
    ]),
];

/// `(k_size, sigma, values)`: `cv2.sepFilter2D` in f64 with
/// `cv2.getGaussianKernel(k_size, sigma)`, which `cv2.GaussianBlur` on f32
/// follows to 7e-5.
type BlurCase = (usize, f32, [f32; AT.len()]);

#[rustfmt::skip]
const BLUR: [BlurCase; 6] = [
    (3, 0.8, [
        124.6927, 149.6249, 187.3478, 40.8265, 151.6083, 135.4298, 133.9778, 98.7665, 128.4041, 96.6864,
        137.5780, 99.3567, 138.9530, 127.2247, 142.9431, 133.5578, 78.5856, 120.1822, 102.7515, 133.9695,
    ]),
    (5, 1.2, [
        130.1061, 151.4307, 166.4664, 67.0556, 141.4961, 121.3654, 137.3549, 114.7966, 106.3788, 92.7386,
        109.7171, 101.1882, 127.4699, 123.1244, 133.6618, 130.2537, 91.8706, 122.4540, 112.7932, 124.6639,
    ]),
    (7, 1.5, [
        132.6415, 150.7857, 155.9023, 78.0216, 141.4753, 118.2086, 138.9870, 119.1188, 104.1803, 96.8286,
        106.5797, 100.0504, 126.4083, 125.9086, 130.5896, 131.1830, 101.8178, 124.0488, 116.6856, 125.9825,
    ]),
    (15, 2.5, [
        129.9355, 143.6847, 148.2626, 95.6953, 139.8619, 115.3236, 136.3934, 126.1818, 110.3885, 108.1995,
        111.2935, 108.7751, 126.2370, 128.1312, 128.7195, 129.4218, 115.2235, 128.9567, 121.1730, 128.8098,
    ]),
    (31, 5.0, [
        125.9392, 132.9672, 150.3948, 103.2933, 133.2925, 110.8778, 134.5154, 135.3473, 119.4990, 118.5892,
        119.4241, 118.4741, 119.8220, 119.7555, 119.4248, 118.8260, 121.6642, 130.2108, 123.3224, 133.4733,
    ]),
    (61, 12.0, [
        122.1226, 131.2966, 154.1225, 99.9771, 124.8757, 102.8519, 128.5183, 136.3344, 126.3001, 125.8187,
        126.1447, 125.6337, 109.7988, 108.8532, 108.6451, 107.5993, 125.9579, 133.4050, 127.7342, 142.9033,
    ]),
];

/// `(ksize, gx, gy)`; exact integers.
type SobelCase = (usize, [f32; AT.len()], [f32; AT.len()]);

#[rustfmt::skip]
const SOBEL: [SobelCase; 2] = [
    (3, [
        347.0, 446.0, -246.0, -179.0, -138.0, -421.0, 227.0, 371.0, -11.0, -445.0,
        -69.0, -443.0, -195.0, 68.0, -38.0, -115.0, -156.0, 247.0, 717.0, -158.0,
    ], [
        363.0, 450.0, 466.0, -139.0, 192.0, -357.0, -121.0, -315.0, 395.0, 311.0,
        -257.0, -229.0, 315.0, 464.0, -172.0, -347.0, -224.0, -57.0, 373.0, 190.0,
    ]),
    (5, [
        3389.0, 3709.0, -3672.0, -3461.0, -2073.0, -3244.0, 4.0, 2033.0, -1645.0, -2448.0,
        -628.0, -2279.0, -462.0, -740.0, -455.0, -814.0, -2714.0, 268.0, 4561.0, -2368.0,
    ], [
        2653.0, 3601.0, 4586.0, -3797.0, -17.0, -3388.0, -1184.0, -1981.0, 2211.0, 2580.0,
        -1198.0, -381.0, 1946.0, 2298.0, 213.0, -206.0, -2966.0, 848.0, 2821.0, 1868.0,
    ]),
];

/// LCG texture (`s = s*1664525 + 1013904223`, value = `s >> 24`, seed 7), the
/// generator of `bilateral_opencv_parity.rs`.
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

/// `n` texture values in `0.0..16.0`, different for each `seed`.
fn seeded(seed: usize, n: usize) -> Vec<f32> {
    let skip = 100 * seed;
    let values = texture(skip + n);
    values[skip..].iter().map(|v| v / 16.0).collect()
}

/// Every runtime this build and machine offer: wgpu always, a missing wgpu
/// adapter being a failure, and CUDA when it is linked and present.
fn runtimes() -> Vec<(&'static str, adv::AdvancedContext)> {
    let wgpu = cubecl::Device::Wgpu(WgpuDevice::default());
    let mut all = vec![("wgpu", adv::AdvancedContext::from_device(&wgpu))];
    match cubecl::Device::cuda(0) {
        Ok(cuda) => all.push(("cuda", adv::AdvancedContext::from_device(&cuda))),
        Err(e) => println!("CUDA not covered: {e}"),
    }
    all
}

/// Appends a line to `failures` if `got` is further than [`TOL`] from `want`.
fn compare(failures: &mut Vec<String>, label: String, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    let (at, worst) = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    // NaN fails too.
    if worst.is_nan() || worst > TOL {
        failures.push(format!(
            "{label}: off by {worst} at {at} ({} vs {})",
            got[at], want[at]
        ));
    }
}

fn sampled(full: &[f32]) -> Vec<f32> {
    assert_eq!(full.len(), W * H);
    AT.iter().map(|&(x, y)| full[y * W + x]).collect()
}

#[test]
fn bilateral_matches_opencv() {
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        let img = adv::image_from_slice(&ctx, &texture(W * H), H, W).unwrap();
        for (d, sc, ss, want) in &BILATERAL {
            let out = adv::bilateral_filter_opencv(&ctx, &img, *d, *sc, *ss).unwrap();
            let got = proto::tensor_to_slice(ctx.client(), &out).unwrap();
            let label = format!("{rt} d {d} sigmas {sc}/{ss}");
            compare(&mut failures, label, &sampled(&got), want);
        }
    }
    assert!(failures.is_empty(), "bilateral vs cv2: {failures:#?}");
}

#[test]
fn gaussian_blur_matches_opencv() {
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        let img = adv::image_from_slice(&ctx, &texture(W * H), H, W).unwrap();
        for (k, sigma, want) in &BLUR {
            let out = adv::gaussian_blur_sigma(&ctx, &img, *sigma, *k).unwrap();
            let got = proto::tensor_to_slice(ctx.client(), &out).unwrap();
            let label = format!("{rt} k {k} sigma {sigma}");
            compare(&mut failures, label, &sampled(&got), want);
        }
    }
    assert!(failures.is_empty(), "blur vs cv2: {failures:#?}");
}

#[test]
fn sobel_matches_opencv() {
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        let img = adv::image_from_slice(&ctx, &texture(W * H), H, W).unwrap();
        for (k, want_x, want_y) in &SOBEL {
            let (gx, gy) = adv::sobel(&ctx, &img, 1, 1, *k).unwrap();
            for (name, g, want) in [("gx", gx, want_x), ("gy", gy, want_y)] {
                let got = proto::tensor_to_slice(ctx.client(), &g).unwrap();
                let label = format!("{rt} {name} ksize {k}");
                compare(&mut failures, label, &sampled(&got), want);
            }
        }
    }
    assert!(failures.is_empty(), "sobel vs cv2: {failures:#?}");
}

/// `(height, width)` that are awkward for a 16-pixel tile or a reflected
/// border: one pixel, one row, one column, smaller than the radius, one short
/// of a tile, a whole number of tiles, one past, and wide enough for a dozen.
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

fn cpu_tensor(data: &[f32], c: usize, h: usize, w: usize) -> CpuTensor<f32> {
    Tensor::from_vec(data.to_vec(), TensorShape::new(c, h, w)).unwrap()
}

#[test]
fn bilateral_matches_the_cpu_backend_at_every_pixel() {
    let cpu = CpuBackend::new().unwrap();
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        for (h, w) in SIZES {
            let data = fractional(h * w);
            let img = adv::image_from_slice(&ctx, &data, h, w).unwrap();
            let cpu_img = cpu_tensor(&data, 1, h, w);
            // Radii 1, 3, 8, 24 (the last tiled one), 25 and 3 again from
            // sigma_space; then sigmas that are not positive.
            for (d, sc, ss) in [
                (3, 40.0, 1.0),
                (7, 25.0, 2.0),
                (17, 60.0, 6.0),
                (49, 80.0, 15.0),
                (51, 80.0, 15.0),
                (0, 50.0, 2.2),
                (5, 0.0, 2.0),
                (5, 30.0, -1.0),
            ] {
                let out = adv::bilateral_filter_opencv(&ctx, &img, d, sc, ss).unwrap();
                assert_eq!(out.shape()[..], [h, w]);
                let got = proto::tensor_to_slice(ctx.client(), &out).unwrap();
                let want = cpu.bilateral_filter(&cpu_img, d, sc, ss).unwrap();
                let label = format!("{rt} {h}x{w} d {d} sigmas {sc}/{ss}");
                compare(&mut failures, label, &got, want.as_slice().unwrap());
            }
        }
    }
    assert!(failures.is_empty(), "bilateral vs CPU: {failures:#?}");
}

#[test]
fn gaussian_blur_matches_the_cpu_backend_at_every_pixel() {
    let cpu = CpuBackend::new().unwrap();
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        for (h, w) in SIZES {
            // Three planes, each of which must be filtered on its own.
            let data = fractional(3 * h * w);
            let img = proto::tensor_from_slice(ctx.client(), &data, vec![3, h, w]).unwrap();
            let cpu_img = cpu_tensor(&data, 3, h, w);
            // One tap, an even count, the last one-pass size, the first
            // two-pass one and the first not unrolled; then a sigma that is
            // not positive.
            for (k, sigma) in [
                (1, 1.0),
                (4, 1.1),
                (19, 3.2),
                (20, 3.3),
                (65, 9.0),
                (5, 0.0),
            ] {
                let out = adv::gaussian_blur_sigma(&ctx, &img, sigma, k).unwrap();
                assert_eq!(out.shape()[..], [3, h, w]);
                let got = proto::tensor_to_slice(ctx.client(), &out).unwrap();
                let want = cpu.gaussian_blur(&cpu_img, sigma, k).unwrap();
                let label = format!("{rt} {h}x{w} k {k} sigma {sigma}");
                compare(&mut failures, label, &got, want.as_slice().unwrap());
            }
        }
    }
    assert!(failures.is_empty(), "blur vs CPU: {failures:#?}");
}

#[test]
fn sobel_matches_the_cpu_backend_at_every_pixel() {
    let cpu = CpuBackend::new().unwrap();
    let mut failures = Vec::new();
    for (rt, ctx) in runtimes() {
        for (h, w) in SIZES {
            let data = texture(3 * h * w);
            let img = proto::tensor_from_slice(ctx.client(), &data, vec![3, h, w]).unwrap();
            let cpu_img = cpu_tensor(&data, 3, h, w);
            for (dx, dy, k) in [(1, 1, 3), (1, 1, 5), (1, 0, 3), (0, 1, 5)] {
                let (gx, gy) = adv::sobel(&ctx, &img, dx, dy, k).unwrap();
                let (want_x, want_y) = cpu.sobel(&cpu_img, dx, dy, k).unwrap();
                for (name, g, want) in [("gx", gx, want_x), ("gy", gy, want_y)] {
                    assert_eq!(g.shape()[..], [3, h, w]);
                    let got = proto::tensor_to_slice(ctx.client(), &g).unwrap();
                    let label = format!("{rt} {h}x{w} {name} d {dx}/{dy} ksize {k}");
                    compare(&mut failures, label, &got, want.as_slice().unwrap());
                }
            }
        }
    }
    assert!(failures.is_empty(), "sobel vs CPU: {failures:#?}");
}

#[test]
fn malformed_input_is_rejected() {
    let (_, ctx) = runtimes().remove(0);
    let t = |shape: Vec<usize>| {
        let n = shape.iter().product();
        proto::tensor_from_slice(ctx.client(), &texture(n), shape).unwrap()
    };
    let (row, img, planes) = (t(vec![12]), t(vec![3, 4]), t(vec![2, 3, 4]));
    assert!(adv::bilateral_filter_opencv(&ctx, &row, 5, 10.0, 2.0).is_err());
    assert!(adv::bilateral_filter_opencv(&ctx, &planes, 5, 10.0, 2.0).is_err());
    assert!(adv::gaussian_blur_sigma(&ctx, &row, 1.0, 5).is_err());
    assert!(adv::gaussian_blur_sigma(&ctx, &img, 1.0, 0).is_err());
    assert!(adv::sobel(&ctx, &row, 1, 1, 3).is_err());
    assert!(adv::sobel(&ctx, &img, 1, 1, 7).is_err());
}

/// Every function of `cubecl_advanced`, on what `input` makes of a seed and a
/// shape.
fn run_all(
    ctx: &adv::AdvancedContext,
    input: &dyn Fn(usize, [usize; 2]) -> TensorHandle,
) -> Vec<(&'static str, Vec<f32>)> {
    let (a, b) = (input(1, [9, 11]), input(2, [9, 11]));
    let (p, q, m) = (input(3, [5, 3]), input(4, [6, 3]), input(5, [4, 4]));
    let (gx, gy) = adv::compute_gradients(ctx, &a).unwrap();
    let (sx, sy) = adv::sobel(ctx, &a, 1, 1, 3).unwrap();
    let outputs = [
        (
            "icp_residuals",
            adv::icp_residuals(ctx, &p, &q, &m).unwrap(),
        ),
        ("compute_gradients x", gx),
        ("compute_gradients y", gy),
        (
            "lucas_kanade_flow",
            adv::lucas_kanade_flow(ctx, &a, &b, 3).unwrap(),
        ),
        (
            "depth_to_normals",
            adv::depth_to_normals(ctx, &a, 5.0, 5.0).unwrap(),
        ),
        ("gaussian_blur", adv::gaussian_blur(ctx, &a).unwrap()),
        (
            "bilateral_filter",
            adv::bilateral_filter(ctx, &a, 2.0, 40.0).unwrap(),
        ),
        ("max_pool2d", adv::max_pool2d(ctx, &a, 2, 2).unwrap()),
        ("avg_pool2d", adv::avg_pool2d(ctx, &a, 2, 2).unwrap()),
        (
            "bilateral_filter_opencv",
            adv::bilateral_filter_opencv(ctx, &a, 5, 40.0, 2.0).unwrap(),
        ),
        (
            "bilateral, untiled",
            adv::bilateral_filter_opencv(ctx, &a, 51, 40.0, 2.0).unwrap(),
        ),
        (
            "gaussian_blur_sigma",
            adv::gaussian_blur_sigma(ctx, &a, 1.0, 5).unwrap(),
        ),
        (
            "blur, two passes",
            adv::gaussian_blur_sigma(ctx, &a, 5.0, 31).unwrap(),
        ),
        ("sobel x", sx),
        ("sobel y", sy),
    ];
    let mut results: Vec<_> = outputs
        .iter()
        .map(|(name, t)| (*name, proto::tensor_to_slice(ctx.client(), t).unwrap()))
        .collect();

    let plan = adv::GaussianPyramidPlan::new(ctx, 9, 11, 2).unwrap();
    plan.upload(&seeded(1, 9 * 11)).unwrap();
    plan.execute().unwrap();
    let level = proto::tensor_to_slice(plan.client(), plan.level(1)).unwrap();
    results.push(("pyramid level 1", level));
    let gradient = proto::tensor_to_slice(plan.client(), plan.gradients(1).0).unwrap();
    results.push(("pyramid gradient 1", gradient));
    results
}

/// The kernels index flat and row-major, so both sides have to be packed: the
/// outputs, which CUDA pads if asked for a tensor, and the inputs, which a
/// caller may have padded on any runtime. The reference is packed inputs on
/// wgpu, which `cubecl_kernels_test.rs` checks against the CPU.
#[test]
fn row_padding_does_not_reach_the_kernels() {
    let all = runtimes();
    let (_, wgpu) = &all[0];
    let want = run_all(wgpu, &|seed, [h, w]| {
        adv::image_from_slice(wgpu, &seeded(seed, h * w), h, w).unwrap()
    });
    let mut failures = Vec::new();
    for (rt, ctx) in &all {
        let packed = run_all(ctx, &|seed, [h, w]| {
            adv::image_from_slice(ctx, &seeded(seed, h * w), h, w).unwrap()
        });
        let padded = run_all(ctx, &|seed, [h, w]| {
            let stride = w + 5;
            let mut rows = vec![-1000.0f32; h * stride];
            for (y, row) in seeded(seed, h * w).chunks(w).enumerate() {
                rows[y * stride..y * stride + w].copy_from_slice(row);
            }
            let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
            let handle = ctx.client().create_from_slice(&bytes);
            TensorHandle::new(handle, [h, w], [stride, 1], proto::f32_storage())
        });
        for (inputs, got) in [("packed", packed), ("padded", padded)] {
            for ((name, got), (_, want)) in got.iter().zip(&want) {
                compare(&mut failures, format!("{rt} {inputs} {name}"), got, want);
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Median times in microseconds: one call then a wait for the device, and
/// eight calls then one wait, divided by eight, also at the 10th percentile.
/// The contenders take turns, so a neighbour's load on the machine falls on all
/// of them.
fn race(rounds: usize, contenders: &mut [(String, Box<dyn FnMut(usize) + '_>)]) {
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

/// CubeCL against the hand-written WGSL kernels and the CPU backend.
///
/// Up to 1080p, because the CPU bilateral needs seconds beyond it. At a
/// diameter of 61 and at 71 taps CubeCL loops over the taps as the WGSL kernels
/// do, with neither tiles nor unrolling.
#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings() {
    let cpu = CpuBackend::new().unwrap();
    let wgsl = pollster::block_on(GpuContext::init_global()).unwrap();
    println!("WGSL on {}", wgsl.device.adapter_info().name);
    let runtimes = runtimes();

    #[derive(Clone, Copy)]
    enum Op {
        Bilateral(i32),
        Blur(usize),
        Sobel,
    }
    let mut ops = Vec::from([5, 9, 15, 31, 61].map(Op::Bilateral));
    ops.extend([5, 7, 15, 31, 71].map(Op::Blur));
    ops.push(Op::Sobel);
    let sigma = |k: usize| k as f32 / 6.0;

    for (h, w) in [(480, 640), (1080, 1920)] {
        let data = texture(h * w);
        let cpu_img = cpu_tensor(&data, 1, h, w);
        let wgsl_img = cpu_img.to_gpu_ctx(wgsl).unwrap();
        let images: Vec<_> = runtimes
            .iter()
            .map(|(_, ctx)| adv::image_from_slice(ctx, &data, h, w).unwrap())
            .collect();
        for &op in &ops {
            // Eight of these at once took an integrated Radeon past the
            // driver's time limit: it reset the GPU.
            if matches!(op, Op::Bilateral(61)) && h > 480 {
                continue;
            }
            let title = match op {
                Op::Bilateral(d) => format!("bilateral d {d}"),
                Op::Blur(k) => format!("blur k {k}"),
                Op::Sobel => "sobel 3".into(),
            };
            println!("{w}x{h} {title}: us, synced each call / every eighth / 10th percentile");
            let mut contenders: Vec<(String, Box<dyn FnMut(usize) + '_>)> = Vec::new();
            for ((rt, ctx), img) in runtimes.iter().zip(&images) {
                let run = move |calls: usize| {
                    for _ in 0..calls {
                        match op {
                            Op::Bilateral(d) => {
                                let out = adv::bilateral_filter_opencv(ctx, img, d, 30.0, 3.0);
                                black_box(out.unwrap());
                            }
                            Op::Blur(k) => {
                                let out = adv::gaussian_blur_sigma(ctx, img, sigma(k), k);
                                black_box(out.unwrap());
                            }
                            Op::Sobel => {
                                black_box(adv::sobel(ctx, img, 1, 1, 3).unwrap());
                            }
                        }
                    }
                    pollster::block_on(ctx.client().sync()).unwrap();
                };
                contenders.push((format!("CubeCL {rt}"), Box::new(run)));
            }
            let run = |calls: usize| {
                for _ in 0..calls {
                    match op {
                        Op::Bilateral(d) => {
                            black_box(wgsl.bilateral_filter(&wgsl_img, d, 30.0, 3.0).unwrap());
                        }
                        Op::Blur(k) => {
                            black_box(wgsl.gaussian_blur(&wgsl_img, sigma(k), k).unwrap());
                        }
                        Op::Sobel => {
                            black_box(wgsl.sobel(&wgsl_img, 1, 1, 3).unwrap());
                        }
                    }
                }
                let wait = wgpu::PollType::wait_indefinitely();
                wgsl.device.poll(wait).unwrap();
            };
            contenders.push(("WGSL".into(), Box::new(run)));
            race(60, &mut contenders);

            let start = Instant::now();
            match op {
                Op::Bilateral(d) => {
                    black_box(cpu.bilateral_filter(&cpu_img, d, 30.0, 3.0).unwrap());
                }
                Op::Blur(k) => {
                    black_box(cpu.gaussian_blur(&cpu_img, sigma(k), k).unwrap());
                }
                Op::Sobel => {
                    black_box(cpu.sobel(&cpu_img, 1, 1, 3).unwrap());
                }
            }
            println!(
                "  {:<12} {:>9.1}",
                "CPU, once",
                start.elapsed().as_secs_f64() * 1e6
            );
        }
    }
}
