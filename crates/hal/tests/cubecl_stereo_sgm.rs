//! Semi-global matching in CubeCL against known shifts and the hand-written
//! shader, on wgpu and, if the build links it, on CUDA.
//!
//! The truth for both is the CPU matcher in cv-calib3d, whose tests compare all
//! three bit for bit:
//!
//!   cargo test -p cv-calib3d --features cubecl-cuda --lib sgm
//!
//! The ignored `timings` test compares the speed, transfers included:
//!
//!   cargo test --release -p cv-hal --features cubecl-cuda \
//!     --test cubecl_stereo_sgm -- --ignored --nocapture

#![cfg(feature = "cubecl")]

use std::sync::Mutex;
use std::time::{Duration, Instant};

use cubecl::std::tensor::TensorHandle;
use cubecl_wgpu::WgpuDevice;
use cv_core::{CpuTensor, Tensor, TensorShape};
use cv_hal::context::{ComputeContext, StereoSgmParams};
use cv_hal::gpu::GpuContext;
use cv_hal::gpu_kernels::cubecl_advanced::AdvancedContext;
use cv_hal::gpu_kernels::cubecl_launch as launch;
use cv_hal::gpu_kernels::cubecl_proto as proto;
use cv_hal::gpu_kernels::cubecl_stereo_sgm::{gray_image, stereo_sgm};
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};
use cv_hal::{Error, GpuTensor, Result};

const PLAIN: StereoSgmParams = StereoSgmParams {
    min_disparity: 0,
    max_disparity: 12,
    p1: 12,
    p2: 60,
    uniqueness_ratio: 5,
    max_left_right_difference: Some(1),
};

/// Held by the tests that change the slice budget, which belongs to the device
/// and so to all of them.
static BUDGET: Mutex<()> = Mutex::new(());

/// Wgpu always, a missing adapter being a failure, and CUDA when it is linked
/// and present.
fn runtimes() -> Vec<(&'static str, AdvancedContext)> {
    let wgpu = cubecl::Device::Wgpu(WgpuDevice::default());
    let mut all = vec![("wgpu", AdvancedContext::from_device(&wgpu))];
    match cubecl::Device::cuda(0) {
        Ok(cuda) => all.push(("cuda", AdvancedContext::from_device(&cuda))),
        Err(e) => println!("CUDA not covered: {e}"),
    }
    all
}

fn shader() -> &'static GpuContext {
    pollster::block_on(GpuContext::init_global()).unwrap()
}

/// Two images of one size.
struct Pair {
    height: usize,
    width: usize,
    left: Vec<u8>,
    right: Vec<u8>,
}

/// Deterministic bytes (xorshift32).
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

/// Texture with even patches, seen by the right camera at a disparity that
/// changes from block to block, and with some noise.
fn pair(width: usize, height: usize) -> Pair {
    let texture = noise(7, width * height);
    let (steps, grain) = (noise(8, 64), noise(9, width * height));
    let left: Vec<u8> = (0..width * height)
        .map(|i| match (i % width / 23 + i / width / 19) % 7 {
            0 => 128,
            _ => texture[i],
        })
        .collect();
    let right = (0..width * height)
        .map(|i| {
            let (x, y) = (i % width, i / width);
            let shift = usize::from(steps[(x / 40 + y / 24 * 5) % 64] % 24);
            left[y * width + (x + shift).min(width - 1)].saturating_add(grain[i] % 8)
        })
        .collect();
    Pair {
        height,
        width,
        left,
        right,
    }
}

fn in_cubecl(ctx: &AdvancedContext, pair: &Pair, params: &StereoSgmParams) -> Result<Vec<f32>> {
    let [left, right] = [&pair.left, &pair.right]
        .map(|pixels| gray_image(ctx.client(), pixels, pair.height, pair.width));
    let map = stereo_sgm(ctx, &left?, &right?, params)?;
    assert_eq!(map.shape()[..], [pair.height, pair.width]);
    proto::tensor_to_slice(ctx.client(), &map)
}

fn in_wgsl(ctx: &GpuContext, pair: &Pair, params: &StereoSgmParams) -> Result<Vec<f32>> {
    let upload = |pixels: &Vec<u8>| {
        let shape = TensorShape::new(1, pair.height, pair.width);
        let image: CpuTensor<u8> = Tensor::from_vec(pixels.clone(), shape)?;
        image.to_gpu_ctx(ctx)
    };
    let map: GpuTensor<f32> =
        ctx.stereo_sgm(&upload(&pair.left)?, &upload(&pair.right)?, params)?;
    Ok(map.to_cpu_ctx(ctx)?.as_slice()?.to_vec())
}

fn assert_same_bits(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}");
    let differs = |(a, b): (&f32, &f32)| a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan());
    let first = got.iter().zip(want).position(differs);
    assert!(
        first.is_none(),
        "{label}: first at {first:?}: {:?}",
        first.map(|i| (got[i], want[i]))
    );
}

/// The match of a shifted image is perfect and unique, so the fraction, which
/// the texture decides, stays below a half.
#[test]
fn a_known_shift_is_found() {
    let (height, width) = (70, 101);
    let left = noise(17, height * width);
    for (rt, ctx) in runtimes() {
        for shift in [0usize, 7, 12] {
            let right = (0..height * width)
                .map(|i| left[i / width * width + (i % width + shift).min(width - 1)])
                .collect();
            let pair = Pair {
                height,
                width,
                left: left.clone(),
                right,
            };
            let map = in_cubecl(&ctx, &pair, &PLAIN).unwrap();
            for (i, &d) in map.iter().enumerate() {
                let x = i % width;
                if x < 12 {
                    assert!(d.is_nan(), "{rt}, column {x}: {d}");
                } else if (18..width - 6).contains(&x) {
                    assert!((d - shift as f32).abs() < 0.5, "{rt}, {shift}, {i}: {d}");
                }
            }
        }
    }
}

/// Sizes around those of a band, of its lead and of the census window, and
/// ranges that end anywhere in a group of four, within a plane and beyond it.
#[test]
fn every_size_and_range_agrees_with_the_shader() {
    let wgsl = shader();
    let ranges = [
        (0, 0),
        (-6, 9),
        (-9, -2),
        (3, 33),
        (0, 127),
        (-2, 128),
        (0, 400),
    ];
    for (rt, ctx) in runtimes() {
        for (width, height) in [(1, 1), (2, 50), (90, 1), (67, 32), (131, 33), (450, 104)] {
            let pair = pair(width, height);
            for (min_disparity, max_disparity) in ranges {
                let params = StereoSgmParams {
                    min_disparity,
                    max_disparity,
                    ..PLAIN
                };
                let got = in_cubecl(&ctx, &pair, &params).unwrap();
                let want = in_wgsl(wgsl, &pair, &params).unwrap();
                assert_same_bits(&got, &want, &format!("{rt}, {width}x{height}, {params:?}"));
            }
        }
    }
}

#[test]
fn every_option_agrees_with_the_shader() {
    let wgsl = shader();
    let pair = pair(233, 75);
    for (rt, ctx) in runtimes() {
        for max_disparity in [27, 140] {
            for (p1, p2) in [(12, 60), (0, 0), (0, 4000), (4000, 4000)] {
                for uniqueness_ratio in [0, 40, 500] {
                    for max_left_right_difference in [None, Some(0), Some(9), Some(u32::MAX)] {
                        let params = StereoSgmParams {
                            min_disparity: -3,
                            max_disparity,
                            p1,
                            p2,
                            uniqueness_ratio,
                            max_left_right_difference,
                        };
                        let got = in_cubecl(&ctx, &pair, &params).unwrap();
                        let want = in_wgsl(wgsl, &pair, &params).unwrap();
                        assert_same_bits(&got, &want, &format!("{rt}, {params:?}"));
                    }
                }
            }
        }
    }
}

/// The example of `gray_image` passes one image twice.
#[test]
fn one_image_can_be_left_and_right() {
    let (height, width) = (40, 90);
    for (rt, ctx) in runtimes() {
        let image = gray_image(ctx.client(), &noise(3, height * width), height, width).unwrap();
        let map = stereo_sgm(&ctx, &image, &image, &PLAIN).unwrap();
        let map = proto::tensor_to_slice(ctx.client(), &map).unwrap();
        for (i, d) in map.iter().enumerate() {
            let expected = if i % width < 12 { f32::NAN } else { 0.0 };
            assert_same_bits(&[*d], &[expected], &format!("{rt}, {i}"));
        }
    }
}

/// With a budget that no launch keeps to, every kernel runs in many slices.
#[test]
fn slices_change_nothing() {
    let _alone = BUDGET.lock().unwrap_or_else(|e| e.into_inner());
    let pair = pair(300, 70);
    let params = StereoSgmParams {
        max_disparity: 63,
        ..PLAIN
    };
    for (rt, ctx) in runtimes() {
        let before = launch::slice_budget(ctx.client());
        launch::set_slice_budget(ctx.client(), None);
        let whole = in_cubecl(&ctx, &pair, &params).unwrap();
        launch::set_slice_budget(ctx.client(), Some(Duration::from_nanos(1)));
        let sliced = in_cubecl(&ctx, &pair, &params).unwrap();
        launch::set_slice_budget(ctx.client(), before);
        assert_same_bits(&sliced, &whole, rt);
    }
}

#[test]
fn bad_input_is_refused_and_nothing_to_match_is_nan() {
    let image = |height, width| Pair {
        height,
        width,
        left: noise(4, height * width),
        right: noise(5, height * width),
    };
    let small = image(8, 30);
    for (_, ctx) in runtimes() {
        let upload = |height: usize, width: usize| {
            gray_image(ctx.client(), &noise(4, height * width), height, width).unwrap()
        };
        let refused = |other: &TensorHandle| {
            let result = stereo_sgm(&ctx, &upload(8, 30), other, &PLAIN);
            assert!(matches!(result, Err(Error::InvalidInput(_))));
        };
        refused(&upload(9, 30));
        refused(&upload(8, 31));
        refused(&proto::tensor_from_slice(ctx.client(), &[0.0; 240], vec![8, 30]).unwrap());
        let short = gray_image(ctx.client(), &[0; 239], 8, 30);
        assert!(matches!(short, Err(Error::InvalidInput(_))));

        for (p1, p2) in [(2, 1), (1, 4001), (u32::MAX, u32::MAX)] {
            let result = in_cubecl(&ctx, &small, &StereoSgmParams { p1, p2, ..PLAIN });
            assert!(matches!(result, Err(Error::InvalidInput(_))));
        }
        let long = StereoSgmParams {
            min_disparity: -1012,
            ..PLAIN
        };
        for (pair, params) in [(image(1, 2000), long), (image(1, 65_504), PLAIN)] {
            let result = in_cubecl(&ctx, &pair, &params);
            assert!(matches!(result, Err(Error::NotSupported(_))));
        }

        assert!(in_cubecl(&ctx, &image(0, 5), &PLAIN).unwrap().is_empty());
        for (min_disparity, max_disparity) in [(3, 2), (0, 30), (-30, 0), (i32::MIN, i32::MAX)] {
            let params = StereoSgmParams {
                min_disparity,
                max_disparity,
                ..PLAIN
            };
            let map = in_cubecl(&ctx, &small, &params).unwrap();
            assert!(map.len() == 240 && map.iter().all(|d| d.is_nan()));
        }
    }
}

/// The sums of a full HD image alone would take 475 MiB. In parts, all of it with
/// the images and the result stays below 400 MiB.
#[test]
fn full_hd_takes_little_memory() {
    let pair = pair(1920, 1080);
    let params = StereoSgmParams {
        max_disparity: 127,
        ..PLAIN
    };
    for (rt, ctx) in runtimes() {
        in_cubecl(&ctx, &pair, &params).unwrap();
        let report = ctx
            .client()
            .memory_report(cubecl::MemoryScope::CurrentStream);
        let reserved = report.usage().bytes_reserved >> 20;
        println!("{rt}: {reserved} MiB");
        assert!((256..400).contains(&reserved), "{rt}: {reserved} MiB");
    }
}

/// Median times of contenders that take turns, so that another program's load
/// falls on all of them. Uploads and the download are included.
#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings() {
    let _alone = BUDGET.lock().unwrap_or_else(|e| e.into_inner());
    let wgsl = shader();
    let runtimes = runtimes();
    println!("WGSL on {}", wgsl.device.adapter_info().name);
    for (width, height, count) in [(450, 375, 64), (1280, 720, 128), (1920, 1080, 128)] {
        let pair = pair(width, height);
        let params = StereoSgmParams {
            max_disparity: count - 1,
            ..PLAIN
        };
        let mut contenders: Vec<(String, Box<dyn Fn() + '_>)> = vec![(
            "WGSL".into(),
            Box::new(|| {
                in_wgsl(wgsl, &pair, &params).unwrap();
            }),
        )];
        for (rt, ctx) in &runtimes {
            let run = || {
                in_cubecl(ctx, &pair, &params).unwrap();
            };
            contenders.push((format!("CubeCL {rt}"), Box::new(run)));
        }
        // CubeCL cannot tell that a wgpu device is discrete, so its launches are
        // shorter by default than those of the shader, and it waits more often.
        let (_, on_wgpu) = &runtimes[0];
        let run = || {
            let before = launch::slice_budget(on_wgpu.client());
            launch::set_slice_budget(on_wgpu.client(), wgsl.slice_budget());
            in_cubecl(on_wgpu, &pair, &params).unwrap();
            launch::set_slice_budget(on_wgpu.client(), before);
        };
        contenders.push(("CubeCL wgpu, slices as WGSL".into(), Box::new(run)));
        let mut times = vec![Vec::new(); contenders.len()];
        for round in 0..18 {
            for ((_, run), times) in contenders.iter().zip(&mut times) {
                let start = Instant::now();
                run();
                // The first ones compile the kernels and measure their cost.
                if round >= 3 {
                    times.push(start.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        println!("{width}x{height}x{count}");
        for ((name, _), times) in contenders.iter().zip(&mut times) {
            times.sort_by(f64::total_cmp);
            println!(
                "  {name:<27} median {:>7.2} ms, best {:>7.2} ms",
                times[times.len() / 2],
                times[0]
            );
        }
    }
}
