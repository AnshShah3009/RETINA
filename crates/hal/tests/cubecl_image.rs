//! The functions of `cubecl_advanced` on every CubeCL runtime.
//!
//! Every check runs on the wgpu runtime, and on CUDA as well when the build
//! links it (`--features cubecl,cubecl/cuda`) and the machine has a device.

#![cfg(feature = "cubecl")]

use cubecl::std::tensor::TensorHandle;
use cubecl_wgpu::WgpuDevice;
use cv_hal::gpu_kernels::cubecl_advanced as adv;
use cv_hal::gpu_kernels::cubecl_proto as proto;

/// Worst accepted distance, in grey levels of a 0..=255 image.
const TOL: f32 = 1e-3;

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
