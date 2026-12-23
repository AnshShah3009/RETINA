//! `hough_circles` against `cv2.HoughCircles(.., HOUGH_GRADIENT, ..)` 5.1.0, on
//! the CPU, in WGSL and in CubeCL, bit for bit.
//!
//! The backends used to have a rule each, and neither was OpenCV's. The CPU took
//! every positive pixel for an edge and counted whole radii; the shader took
//! edges from a Sobel filter, voted for centre and radius at once and reported
//! every local maximum. On `Image::Disks` they found 159 and 5 circles where
//! OpenCV finds 3.
//!
//! The CubeCL kernels had the rule of that CPU backend.
//!
//! WGSL parts are skipped when no adapter is available. CubeCL takes part with
//! `--features cubecl`, and on CUDA too with `--features cubecl-cuda`.

use cv_core::{CpuTensor, HoughCircle, Tensor, TensorShape};
use cv_hal::context::{ComputeContext, HoughCirclesParams};
use cv_hal::cpu::CpuBackend;
use cv_hal::cpu::hough_gradient::{hough_circles, hough_circles_u8};
use cv_hal::gpu::GpuContext;
use cv_hal::gpu_kernels::hough_circles::hough_circles_gradient;
use cv_hal::tensor_ext::TensorToGpu;

struct Case {
    image: Image,
    dp: f32,
    min_dist: f32,
    canny: u32,
    votes: u32,
    radii: (u32, u32),
    /// Number of circles, FNV-1a hash of all of them and the first four.
    found: usize,
    hash: u64,
    first: &'static [(f32, f32, f32, u32)],
}

#[derive(Debug, Clone, Copy)]
enum Image {
    Disks,
    Rings,
    Noise,
    Scene,
}

include!("fixtures/hough_circles_cv2.rs");

fn noise(len: usize, mut seed: u32) -> Vec<u8> {
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    (0..len).map(|_| next()).collect()
}

/// Filled disks `(x, y, radius, value)` on black, later ones on top.
fn disks(w: usize, h: usize, shapes: &[(i32, i32, i32, u8)]) -> Vec<u8> {
    let value = |i: usize| {
        let (x, y) = ((i % w) as i32, (i / w) as i32);
        let inside = |s: &&(i32, i32, i32, u8)| (x - s.0).pow(2) + (y - s.1).pow(2) <= s.2 * s.2;
        shapes.iter().rev().find(inside).map_or(0, |s| s.3)
    };
    (0..w * h).map(value).collect()
}

/// The images of `fixtures/hough_circles_cv2.py`: pixels, width and height.
fn image(name: Image) -> (Vec<u8>, usize, usize) {
    match name {
        Image::Disks => {
            let shapes = [
                (30, 40, 14, 255),
                (88, 35, 22, 120),
                (60, 78, 11, 200),
                (120, 90, 19, 90),
            ];
            (disks(131, 101, &shapes), 131, 101)
        }
        Image::Rings => {
            let shapes = [
                (48, 56, 45, 180),
                (48, 56, 33, 40),
                (48, 56, 20, 220),
                (50, 54, 9, 10),
            ];
            (disks(97, 113, &shapes), 97, 113)
        }
        Image::Noise => (noise(79 * 61, 3), 79, 61),
        Image::Scene => {
            let shapes =
                [0, 1, 2, 3, 4].map(|i| (60 + 50 * i, 50 + 37 * (i % 4), 12 + 5 * i, 90 + 25 * i));
            let shapes = shapes.map(|(x, y, r, v)| (x, y, r, v as u8));
            let mut img = disks(320, 240, &shapes);
            for (i, (p, n)) in img.iter_mut().zip(noise(320 * 240, 11)).enumerate() {
                *p = p.saturating_add((i % 320 / 8) as u8 + n / 16);
            }
            (img, 320, 240)
        }
    }
}

fn tensor(pixels: Vec<f32>, w: usize, h: usize) -> CpuTensor<f32> {
    Tensor::from_vec(pixels, TensorShape::new(1, h, w)).unwrap()
}

fn gpu() -> Option<&'static GpuContext> {
    if let Ok(ctx) = GpuContext::global() {
        return Some(ctx);
    }
    pollster::block_on(GpuContext::init_global())
        .inspect_err(|e| println!("Skipping the GPU part (no adapter): {e}"))
        .ok()
}

/// What CubeCL finds, on every runtime that this build and machine offer.
#[cfg(feature = "cubecl")]
mod on_cubecl {
    use super::HoughCirclesParams;
    use cubecl::std::tensor::TensorHandle;
    use cv_core::HoughCircle;
    use cv_hal::Result;
    use cv_hal::gpu_kernels::cubecl_advanced::AdvancedContext;
    use cv_hal::gpu_kernels::cubecl_features as feat;
    use cv_hal::gpu_kernels::cubecl_proto::tensor_from_slice;

    type Found = Vec<(&'static str, Result<Vec<HoughCircle>>)>;

    fn run(
        (pixels, w, h): (&[f32], usize, usize),
        find: impl Fn(&AdvancedContext, &TensorHandle) -> Result<Vec<HoughCircle>>,
    ) -> Found {
        let wgpu = cubecl::Device::Wgpu(Default::default());
        let mut devices = vec![("CubeCL on wgpu", wgpu)];
        match cubecl::Device::cuda(0) {
            Ok(cuda) => devices.push(("CubeCL on CUDA", cuda)),
            Err(e) => println!("CUDA not covered: {e}"),
        }
        let find = |(name, device)| {
            let ctx = AdvancedContext::from_device(&device);
            let img = tensor_from_slice(ctx.client(), pixels, vec![h, w]).unwrap();
            (name, find(&ctx, &img))
        };
        devices.into_iter().map(find).collect()
    }

    pub fn gradient(img: (&[f32], usize, usize), params: &HoughCirclesParams) -> Found {
        run(img, |ctx, img| {
            feat::hough_circles_gradient(ctx, img, params)
        })
    }

    pub fn radii(img: (&[f32], usize, usize), (low, high): (f32, f32), votes: u32) -> Found {
        run(img, |ctx, img| {
            feat::hough_circles(ctx, img, low, high, votes)
        })
    }
}

#[cfg(not(feature = "cubecl"))]
mod on_cubecl {
    use super::HoughCirclesParams;
    use cv_core::HoughCircle;

    type Found = Vec<(&'static str, cv_hal::Result<Vec<HoughCircle>>)>;

    pub fn gradient(_: (&[f32], usize, usize), _: &HoughCirclesParams) -> Found {
        Vec::new()
    }

    pub fn radii(_: (&[f32], usize, usize), _: (f32, f32), _: u32) -> Found {
        Vec::new()
    }
}

fn values(circles: &[HoughCircle]) -> Vec<(f32, f32, f32, u32)> {
    circles.iter().map(|c| (c.cx, c.cy, c.r, c.score)).collect()
}

fn hash(circles: &[HoughCircle]) -> u64 {
    circles
        .iter()
        .flat_map(|c| [c.cx.to_bits(), c.cy.to_bits(), c.r.to_bits(), c.score])
        .fold(0xcbf29ce484222325, |h, v| {
            (h ^ u64::from(v)).wrapping_mul(0x100000001b3)
        })
}

fn params(case: &Case) -> HoughCirclesParams {
    HoughCirclesParams {
        dp: case.dp,
        min_dist: case.min_dist,
        canny_threshold: case.canny,
        acc_threshold: case.votes,
        min_radius: case.radii.0,
        max_radius: case.radii.1,
    }
}

#[test]
fn circles_are_those_of_opencv() {
    let gpu = gpu();
    for (i, case) in CASES.iter().enumerate() {
        let (bytes, w, h) = image(case.image);
        let floats = tensor(bytes.iter().map(|&v| v.into()).collect(), w, h);
        let params = params(case);

        let mut runs = vec![
            ("CPU u8", hough_circles_u8(&bytes, w, h, &params).unwrap()),
            (
                "CPU f32",
                hough_circles(floats.as_slice().unwrap(), w, h, &params).unwrap(),
            ),
        ];
        if let Some(gpu) = gpu {
            let on_gpu = floats.to_gpu_ctx(gpu).unwrap();
            runs.push((
                "GPU",
                hough_circles_gradient(gpu, &on_gpu, &params).unwrap(),
            ));
        }
        for (runtime, found) in on_cubecl::gradient((floats.as_slice().unwrap(), w, h), &params) {
            runs.push((runtime, found.unwrap()));
        }
        for (backend, found) in runs {
            let label = format!("case {i}, {:?} on the {backend}", case.image);
            let first = values(&found[..found.len().min(4)]);
            assert_eq!(first, case.first, "{label}");
            assert_eq!(found.len(), case.found, "{label}");
            assert_eq!(hash(&found), case.hash, "{label}");
        }
    }
}

/// `cv2.HoughCirclesWithAccumulator(disks, HOUGH_GRADIENT, 1, 10, param1=100,
/// param2=12, minRadius=5, maxRadius=30)`: the parameters that the
/// [`ComputeContext`] method stands for.
#[test]
fn backends_use_the_defaults_of_opencv() {
    let (bytes, w, h) = image(Image::Disks);
    let img = tensor(bytes.iter().map(|&v| v.into()).collect(), w, h);
    let want = [
        (88.5, 35.5, 21.7, 59),
        (30.5, 40.5, 14.7, 39),
        (60.5, 78.5, 11.6, 33),
    ];
    let cpu = CpuBackend::new().unwrap();
    let found = cpu.hough_circles(&img, 5.0, 30.9, 12).unwrap();
    assert_eq!(values(&found), want, "CPU");
    if let Some(gpu) = gpu() {
        let on_gpu = img.to_gpu_ctx(gpu).unwrap();
        let found = gpu.hough_circles(&on_gpu, 5.0, 30.9, 12).unwrap();
        assert_eq!(values(&found), want, "GPU");
    }
    for (runtime, found) in on_cubecl::radii((img.as_slice().unwrap(), w, h), (5.0, 30.9), 12) {
        assert_eq!(values(&found.unwrap()), want, "{runtime}");
    }
}

/// What all backends answer, which must be the same.
fn on_all(pixels: &[f32], w: usize, h: usize, params: &HoughCirclesParams) -> Vec<HoughCircle> {
    let found = hough_circles(pixels, w, h, params).unwrap();
    if let Some(gpu) = gpu() {
        let on_gpu = tensor(pixels.to_vec(), w, h).to_gpu_ctx(gpu).unwrap();
        let there = hough_circles_gradient(gpu, &on_gpu, params).unwrap();
        assert_eq!(values(&there), values(&found), "{w}x{h}, {params:?}");
    }
    for (runtime, there) in on_cubecl::gradient((pixels, w, h), params) {
        let there = values(&there.unwrap());
        assert_eq!(there, values(&found), "{runtime}: {w}x{h}, {params:?}");
    }
    found
}

/// A NaN position used to be cast to 0, so that an edge pixel with an infinite
/// or NaN neighbour voted for the first column or row.
#[test]
fn pixels_next_to_infinite_and_nan_ones_cast_no_vote() {
    let (w, h) = (41, 37);
    let params = HoughCirclesParams {
        min_dist: 1.0,
        acc_threshold: 0,
        min_radius: 3,
        max_radius: 16,
        ..Default::default()
    };
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        // Alone it would be an edge around itself.
        let mut img = vec![0.0; w * h];
        img[18 * w + 20] = value;
        assert_eq!(values(&on_all(&img, w, h, &params)), [], "{value}");
        img = vec![100.0; w * h];
        (img[0], img[w * h - 1]) = (value, value);
        assert_eq!(values(&on_all(&img, w, h, &params)), [], "{value}");

        // It takes its neighbours from the edge of a disk, and no other.
        let mut img: Vec<f32> = disks(w, h, &[(20, 18, 13, 255)])
            .into_iter()
            .map(f32::from)
            .collect();
        let whole = on_all(&img, w, h, &params);
        img[18 * w + 33] = value;
        let dented = on_all(&img, w, h, &params);
        let best = |c: &[HoughCircle]| (c[0].cx, c[0].cy, c[0].r);
        assert_eq!(best(&whole), best(&dented), "{value}");
        let lost = whole[0].score - dented[0].score;
        assert!((1..=9).contains(&lost), "{value}: {lost} votes less");
    }
}

/// Values between whole numbers and outside 0..=255 are those of the 8-bit image
/// that Canny sees too.
#[test]
fn float_images_are_rounded_and_saturated() {
    let (bytes, w, h) = image(Image::Scene);
    let params = params(&CASES[15]);
    let near: Vec<f32> = bytes
        .iter()
        .zip(noise(w * h, 5))
        .map(|(&v, n)| match (v, n) {
            (255, _) => 255.0 + f32::from(n),
            (0, _) => -f32::from(n),
            _ => f32::from(v) + f32::from(n) / 255.0 * 0.98 - 0.49,
        })
        .collect();
    let found = on_all(&near, w, h, &params);
    assert_eq!(hash(&found), CASES[15].hash);
}

#[test]
fn small_and_odd_sizes_agree() {
    let all = HoughCirclesParams {
        min_dist: 1.0,
        canny_threshold: 200,
        acc_threshold: 1,
        ..Default::default()
    };
    let mut found = 0;
    for (w, h) in [
        (1, 1),
        (1, 9),
        (9, 1),
        (2, 2),
        (3, 3),
        (5, 4),
        (17, 13),
        (33, 65),
    ] {
        let img: Vec<f32> = noise(w * h, 7).into_iter().map(f32::from).collect();
        found += on_all(&img, w, h, &all).len();
        found += on_all(&img, w, h, &HoughCirclesParams { dp: 1.7, ..all }).len();
        assert!(on_all(&vec![9.0; w * h], w, h, &all).is_empty());
    }
    assert!(found > 50, "{found}");
    for (w, h) in [(0, 0), (0, 5), (5, 0)] {
        assert!(on_all(&[], w, h, &all).is_empty());
    }
}

/// Against one another and Canny alone, at 1920x1080 with radii 10 to 40.
#[test]
#[ignore = "prints timings, asserts nothing"]
fn timings() {
    use std::hint::black_box;
    use std::time::Instant;

    let gpu = gpu().expect("a GPU");
    println!("{}", gpu.device.adapter_info().name);
    let cpu = CpuBackend::new().unwrap();
    let (w, h) = (1920, 1080);
    let shapes: Vec<_> = noise(4 * 60, 5)
        .chunks(4)
        .map(|n| {
            let [x, y, r, v] = [n[0], n[1], n[2], n[3]].map(i32::from);
            (x * 7 + 60, y * 4 + 30, 12 + r / 9, (90 + v / 2) as u8)
        })
        .collect();
    let mut plain = disks(w, h, &shapes);
    let mut busy = noise(w * h, 11);
    for (p, n) in plain.iter_mut().zip(&mut busy) {
        // The second image has edges all over.
        (*p, *n) = (p.saturating_add(*n / 16), p.saturating_add(*n / 4));
    }
    for (name, img, runs) in [("disks", plain, 21), ("disks in noise", busy, 5)] {
        let bytes = img.clone();
        let img = tensor(img.into_iter().map(f32::from).collect(), w, h);
        let on_gpu = img.to_gpu_ctx(gpu).unwrap();
        let count = |found: Vec<HoughCircle>| found.len();
        let mut contenders: [(&str, Box<dyn Fn() -> usize>); 4] = [
            (
                "CPU",
                Box::new(|| count(cpu.hough_circles(&img, 10.0, 40.0, 20).unwrap())),
            ),
            (
                "GPU",
                Box::new(|| count(gpu.hough_circles(&on_gpu, 10.0, 40.0, 20).unwrap())),
            ),
            (
                "CPU Canny",
                Box::new(|| {
                    let edges = cv_hal::cpu::canny_opencv::canny_u8(&bytes, w, h, 50., 100., false);
                    edges.iter().filter(|&&e| e > 0).count()
                }),
            ),
            (
                "GPU Canny",
                Box::new(|| {
                    black_box(gpu.canny(&on_gpu, 50.0, 100.0).unwrap());
                    0
                }),
            ),
        ];
        for (label, run) in &mut contenders {
            run();
            run();
            let mut times = vec![0.0; runs];
            let mut found = 0;
            for t in &mut times {
                let start = Instant::now();
                found = black_box(run());
                *t = start.elapsed().as_secs_f64() * 1e3;
            }
            times.sort_by(f64::total_cmp);
            let (least, median, most) = (times[0], times[runs / 2], times[runs - 1]);
            println!("{name}, {label}: median {median:.2} ms ({least:.2} to {most:.2}), {found}");
        }
    }
}

#[test]
fn bad_parameters_are_errors() {
    let img = tensor(vec![1.0; 30], 6, 5);
    let ok = HoughCirclesParams::default();
    let bad = [
        HoughCirclesParams { dp: 0.0, ..ok },
        HoughCirclesParams { dp: f32::NAN, ..ok },
        HoughCirclesParams {
            min_dist: 0.0,
            ..ok
        },
        HoughCirclesParams {
            min_dist: f32::NAN,
            ..ok
        },
    ];
    let on_gpu = gpu().map(|gpu| (gpu, img.to_gpu_ctx(gpu).unwrap()));
    for params in bad {
        assert!(hough_circles(img.as_slice().unwrap(), 6, 5, &params).is_err());
        if let Some((gpu, img)) = &on_gpu {
            assert!(hough_circles_gradient(gpu, img, &params).is_err());
        }
        for (runtime, found) in on_cubecl::gradient((&[1.0; 30], 6, 5), &params) {
            assert!(found.is_err(), "{runtime}: {params:?}");
        }
    }
    assert!(hough_circles_u8(&[0; 30], 6, 6, &ok).is_err());

    let cpu = CpuBackend::new().unwrap();
    for (low, high) in [(-1.0, 5.0), (1.0, f32::NAN), (f32::NAN, 5.0), (1.0, -5.0)] {
        assert!(cpu.hough_circles(&img, low, high, 1).is_err());
        if let Some((gpu, img)) = &on_gpu {
            assert!(gpu.hough_circles(img, low, high, 1).is_err());
        }
        for (runtime, found) in on_cubecl::radii((&[1.0; 30], 6, 5), (low, high), 1) {
            assert!(found.is_err(), "{runtime}: {low} to {high}");
        }
    }
    // Radii without an end, and beyond the image.
    for (low, high) in [(1.0, f32::INFINITY), (1e30, 1e30), (9e8, f32::INFINITY)] {
        assert!(cpu.hough_circles(&img, low, high, 1).unwrap().is_empty());
        if let Some((gpu, img)) = &on_gpu {
            assert!(gpu.hough_circles(img, low, high, 1).unwrap().is_empty());
        }
        for (runtime, found) in on_cubecl::radii((&[1.0; 30], 6, 5), (low, high), 1) {
            assert!(found.unwrap().is_empty(), "{runtime}: {low} to {high}");
        }
    }
}
