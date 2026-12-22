//! The CubeCL image filters against OpenCV and the CPU backend.
//!
//! * [`adv::bilateral_filter_opencv`] is `cv2.bilateralFilter` on `CV_32FC1`:
//!   the disc of offsets within the radius, a reflect-101 border, radius
//!   `d / 2` or `cvRound(1.5 * sigma_space)`, at least 1.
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

#![cfg(feature = "cubecl")]

use cubecl::std::tensor::TensorHandle;
use cubecl_wgpu::WgpuDevice;
use cv_core::{CpuTensor, Tensor, TensorShape};
use cv_hal::context::ComputeContext;
use cv_hal::cpu::CpuBackend;
use cv_hal::gpu_kernels::cubecl_advanced as adv;
use cv_hal::gpu_kernels::cubecl_proto as proto;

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
fn malformed_input_is_rejected() {
    let (_, ctx) = runtimes().remove(0);
    let t = |shape: Vec<usize>| {
        let n = shape.iter().product();
        proto::tensor_from_slice(ctx.client(), &texture(n), shape).unwrap()
    };
    let (row, planes) = (t(vec![12]), t(vec![2, 3, 4]));
    assert!(adv::bilateral_filter_opencv(&ctx, &row, 5, 10.0, 2.0).is_err());
    assert!(adv::bilateral_filter_opencv(&ctx, &planes, 5, 10.0, 2.0).is_err());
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
