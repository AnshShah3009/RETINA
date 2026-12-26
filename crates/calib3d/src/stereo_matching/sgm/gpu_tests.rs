//! The GPU writes the disparities of the CPU, bit for bit.
//!
//! With the feature `cubecl` the CubeCL kernels are held to them as well: on
//! CUDA if the feature `cubecl-cuda` links it and the machine has a device,
//! otherwise on wgpu.

use super::*;
use image::Luma;

fn runners() -> (RuntimeRunner, Option<RuntimeRunner>) {
    let registry = cv_runtime::registry().unwrap();
    let gpu = registry.default_gpu();
    if gpu.is_none() {
        println!("no GPU: skipping the GPU half");
    }
    (
        RuntimeRunner::Sync(registry.default_cpu().id()),
        gpu.map(|gpu| RuntimeRunner::Sync(gpu.id())),
    )
}

/// The context that the registry has made.
fn gpu() -> Option<&'static GpuContext> {
    runners().1.map(|_| GpuContext::global().unwrap())
}

fn hash(seed: u64, x: u64, y: u64) -> u8 {
    let mut h = (x + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (y + 1).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
        ^ seed.wrapping_mul(0x1656_67b1_9e37_79f9);
    h = (h ^ (h >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (h >> 56) as u8
}

/// Slanted stripes over random texture, at a disparity that changes from block
/// to block, with noise in the right image and an even patch in both.
fn pair(width: u32, height: u32, seed: u64) -> (GrayImage, GrayImage) {
    let scene = |x: u64, y: u64| {
        if (x / 23 + y / 19) % 7 == 0 {
            return 128;
        }
        let texture = hash(seed, x / 2, y / 2) / 2;
        texture + if (x + y) / 11 % 2 == 0 { 100 } else { 0 }
    };
    let left = GrayImage::from_fn(width, height, |x, y| {
        Luma([scene(u64::from(x) + 64, y.into())])
    });
    let right = GrayImage::from_fn(width, height, |x, y| {
        let shift = u64::from(hash(seed + 1, (x / 40).into(), (y / 24).into()) % 24);
        let noise = hash(seed + 2, x.into(), y.into()) % 8;
        Luma([scene(u64::from(x) + 56 + shift, y.into()).saturating_add(noise)])
    });
    (left, right)
}

fn on_cpu(matcher: &SgmMatcher, left: &GrayImage, right: &GrayImage) -> Vec<f32> {
    let mut out = vec![f32::NAN; (left.width() * left.height()) as usize];
    let columns = matcher.params().testable_columns(left.width() as usize);
    if !columns.is_empty() && matcher.params().num_disparities().is_some() {
        Matching::new(matcher, left, right, columns).run(&mut out);
    }
    out
}

/// What the CubeCL kernels find. `None` without the feature `cubecl`.
#[cfg(not(feature = "cubecl"))]
fn in_cubecl(
    _params: &StereoSgmParams,
    _left: &GrayImage,
    _right: &GrayImage,
) -> Option<cv_hal::Result<Vec<f32>>> {
    None
}

#[cfg(feature = "cubecl")]
fn in_cubecl(
    params: &StereoSgmParams,
    left: &GrayImage,
    right: &GrayImage,
) -> Option<cv_hal::Result<Vec<f32>>> {
    use cv_hal::gpu_kernels::cubecl_advanced::AdvancedContext;
    use cv_hal::gpu_kernels::cubecl_proto as proto;
    use cv_hal::gpu_kernels::cubecl_stereo_sgm::{gray_image, stereo_sgm};
    let ctx = AdvancedContext::from_device(&proto::default_device().unwrap());
    let upload = |image: &GrayImage| {
        let (width, height) = image.dimensions();
        gray_image(
            ctx.client(),
            image.as_raw(),
            height as usize,
            width as usize,
        )
    };
    let run = || {
        let map = stereo_sgm(&ctx, &upload(left)?, &upload(right)?, params)?;
        proto::tensor_to_slice(ctx.client(), &map)
    };
    Some(run())
}

/// Asserts equal bits, and returns the share of pixels with a disparity.
fn assert_same(gpu: &GpuContext, matcher: &SgmMatcher, images: &(GrayImage, GrayImage)) -> f64 {
    let (left, right) = images;
    let cpu = on_cpu(matcher, left, right);
    let wgsl = match_on_gpu(gpu, &matcher.params(), left, right).unwrap();
    assert_equal("WGSL", &cpu, &wgsl, matcher, left);
    if let Some(cubecl) = in_cubecl(&matcher.params(), left, right) {
        assert_equal("CubeCL", &cpu, &cubecl.unwrap(), matcher, left);
    }
    cpu.iter().filter(|d| !d.is_nan()).count() as f64 / cpu.len().max(1) as f64
}

fn assert_equal(name: &str, cpu: &[f32], gpu: &[f32], matcher: &SgmMatcher, left: &GrayImage) {
    assert_eq!(cpu.len(), gpu.len());
    let same = |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
    let differing = cpu.iter().zip(gpu).filter(|&pair| !same(pair)).count();
    let first = cpu.iter().zip(gpu).position(|pair| !same(pair));
    assert_eq!(
        differing,
        0,
        "{name}, {:?}: {matcher:?}, first at {first:?}: {:?}",
        left.dimensions(),
        first.map(|i| (cpu[i], gpu[i]))
    );
}

/// Sizes around those of a band, of its lead and of the census window, and
/// ranges that end anywhere in a group of four.
#[test]
fn every_size_and_range_is_the_same() {
    let Some(gpu) = gpu() else { return };
    let ranges = [(0, 0), (0, 5), (-6, 9), (-9, -2), (3, 33), (0, 64), (5, 4)];
    for (width, height) in [
        (1, 1),
        (2, 50),
        (90, 1),
        (71, 3),
        (67, 32),
        (131, 33),
        (66, 39),
        (100, 41),
        (173, 104),
    ] {
        let images = pair(width, height, u64::from(width));
        for (min, max) in ranges {
            let matcher = SgmMatcher::new().with_disparity_range(min, max);
            assert_same(gpu, &matcher, &images);
        }
    }
}

#[test]
fn every_option_is_the_same() {
    let Some(gpu) = gpu() else { return };
    let images = pair(163, 75, 5);
    let default = SgmMatcher::new().with_disparity_range(-3, 27);
    for (p1, p2) in [(12, 60), (0, 0), (0, 4000), (7, 7), (4000, 4000), (30, 500)] {
        for uniqueness_ratio in [0, 5, 40, 98, 99, 500] {
            for max_left_right_difference in [None, Some(0), Some(1), Some(9), Some(u32::MAX)] {
                let matcher = SgmMatcher {
                    p1,
                    p2,
                    uniqueness_ratio,
                    max_left_right_difference,
                    ..default.clone()
                };
                let found = assert_same(gpu, &matcher, &images);
                let easy = uniqueness_ratio <= 5 && max_left_right_difference != Some(0);
                assert!(!easy || p1 > 30 || found > 0.3, "{matcher:?}: {found}");
            }
        }
    }
}

/// Equal sums, extreme sums, and sums that pull the fraction either way.
#[test]
fn every_kind_of_image_is_the_same() {
    let Some(gpu) = gpu() else { return };
    let noise = |seed| GrayImage::from_fn(150, 70, |x, y| Luma([hash(seed, x.into(), y.into())]));
    let even = GrayImage::from_pixel(150, 70, Luma([200]));
    let ramp = GrayImage::from_fn(150, 70, |x, _| Luma([x as u8]));
    let falling = GrayImage::from_fn(150, 70, |x, _| Luma([255 - x as u8]));
    for (left, right) in [
        (noise(1), noise(2)),
        (noise(1), noise(1)),
        (noise(3), even.clone()),
        (even.clone(), even.clone()),
        (ramp.clone(), falling),
        (ramp.clone(), ramp),
    ] {
        for uniqueness_ratio in [0, 5] {
            for p2 in [60, 4000] {
                let matcher = SgmMatcher {
                    uniqueness_ratio,
                    p2,
                    max_left_right_difference: None,
                    ..SgmMatcher::new().with_disparity_range(-12, 40)
                };
                assert_same(gpu, &matcher, &(left.clone(), right.clone()));
            }
        }
    }
}

/// The sums of this pair take 290 MB, more than are kept at once, and the
/// disparities are the most that the GPU accepts.
#[test]
fn images_matched_in_parts_are_the_same() {
    let Some(gpu) = gpu() else { return };
    let images = pair(1163, 1010, 8);
    let matcher = SgmMatcher::new().with_disparity_range(0, 1023);
    assert_same(gpu, &matcher, &images);
}

/// Images as wide and as high as one dispatch can take. The GPU refuses larger
/// ones, instead of failing in the middle, and the matcher turns to the CPU.
#[test]
fn very_long_images_are_the_same_or_refused() {
    let Some(gpu) = gpu() else { return };
    let matcher = SgmMatcher::new().with_disparity_range(0, 4);
    for (width, height) in [(65_503, 5), (13, 524_280)] {
        assert_same(gpu, &matcher, &pair(width, height, 2));
    }
    for (width, height) in [(65_504, 5), (13, 524_281)] {
        let (left, right) = pair(width, height, 2);
        let result = match_on_gpu(gpu, &matcher.params(), &left, &right);
        assert!(matches!(result, Err(cv_hal::Error::NotSupported(_))));
        if let Some(result) = in_cubecl(&matcher.params(), &left, &right) {
            assert!(matches!(result, Err(cv_hal::Error::NotSupported(_))));
        }
    }
}

/// With filters, and with a range that only the CPU can do.
#[test]
fn the_matcher_gives_one_answer_on_every_device() {
    let (cpu, Some(gpu)) = runners() else { return };
    let (left, right) = pair(1100, 90, 3);
    for max in [64, 1040] {
        let matcher = SgmMatcher::new().with_disparity_range(0, max);
        let volume = (1100 - max as u64) * 90 * (max as u64 + 1);
        assert!(volume >= WORTH_THE_GPU, "{volume}");
        let [cpu, gpu] = [&cpu, &gpu].map(|runner| {
            let map = matcher.compute_ctx(&left, &right, runner).unwrap();
            map.data.iter().map(|d| d.to_bits()).collect::<Vec<_>>()
        });
        assert!(cpu == gpu, "disparities up to {max}");
    }
    let refused = SgmMatcher::new().with_disparity_range(0, 1024).params();
    let result = match_on_gpu(GpuContext::global().unwrap(), &refused, &left, &right);
    assert!(matches!(result, Err(cv_hal::Error::NotSupported(_))));
}

/// Times on both devices, transfers included. Not a check:
/// `cargo test --release -p cv-calib3d --lib sgm -- --ignored --nocapture`
#[test]
#[ignore = "measures time"]
fn time_on_both_devices() {
    let Some(gpu) = gpu() else { return };
    let median = |run: &dyn Fn()| {
        let mut times: Vec<f64> = (0..7)
            .map(|_| {
                let start = std::time::Instant::now();
                run();
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        println!("  first run {:.2} ms", times[0]);
        times.sort_by(f64::total_cmp);
        times[3]
    };
    for (width, height, count) in [
        (128, 96, 32),
        (160, 120, 32),
        (320, 240, 32),
        (320, 240, 64),
        (450, 375, 64),
        (640, 480, 64),
        (1280, 720, 128),
        (1920, 1080, 128),
    ] {
        let images = pair(width, height, 1);
        let (left, right) = &images;
        let matcher = SgmMatcher::new().with_disparity_range(0, count - 1);
        let on_gpu = median(&|| {
            match_on_gpu(gpu, &matcher.params(), left, right).unwrap();
        });
        let mut cubecl = String::new();
        if cfg!(feature = "cubecl") {
            let ms = median(&|| {
                in_cubecl(&matcher.params(), left, right).unwrap().unwrap();
            });
            cubecl = format!("CubeCL {ms:.2} ms, ");
        }
        let on_cpu = median(&|| {
            on_cpu(&matcher, left, right);
        });
        let mut map = DisparityMap::new(width, height, 0, count - 1);
        map.data = match_on_gpu(gpu, &matcher.params(), left, right).unwrap();
        let filters = median(&|| {
            let mut map = map.clone();
            median3(&mut map);
            crate::stereo_matching::filter_speckles(&mut map, 100, 1.0);
        });
        let volume = u64::from((width - count as u32 + 1) * height) * count as u64;
        println!(
            "{width}x{height}x{count} ({:.1} M): WGSL {on_gpu:.2} ms, {cubecl}\
             CPU {on_cpu:.2} ms, filters on the CPU {filters:.2} ms",
            volume as f64 / 1e6
        );
    }
}
