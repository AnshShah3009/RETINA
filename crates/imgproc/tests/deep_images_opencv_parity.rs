//! Filters, morphology, warps and resizes of 16-bit and float images.
//!
//! They only took bytes. The reference values come from OpenCV 5.1, through
//! `tests/fixtures/generate_deep_images.py`.

use cv_hal::context::ComputeContext;
use cv_hal::gpu::GpuContext;
use cv_imgproc::*;
use cv_runtime::orchestrator::RuntimeRunner;
use image::{ImageBuffer, Luma, Pixel, Rgb};

type Image<P> = ImageBuffer<P, Vec<<P as Pixel>::Subpixel>>;

/// The first image of this name for the `u16` pixels, or the second for `f32`.
fn reference<P: Pixel<Subpixel: Sample>>(name: &str) -> Image<P>
where
    P::Subpixel: std::str::FromStr<Err: std::fmt::Debug>,
{
    let text = include_str!("fixtures/deep_images.txt");
    let mut lines = text.lines().map(|line| line.split(' '));
    let channels = P::CHANNEL_COUNT.to_string();
    let mut fields = lines
        .find_map(|mut f| (f.next() == Some(name) && f.next() == Some(&channels)).then_some(f))
        .unwrap_or_else(|| panic!("no reference {name}"));
    let mut size = || fields.next().unwrap().parse().unwrap();
    let (width, height) = (size(), size());
    let samples = fields.map(|v| v.parse().unwrap()).collect();
    Image::<P>::from_raw(width, height, samples).unwrap()
}

/// Largest difference. The sizes are equal and no value is NaN.
fn off_by<P: Pixel<Subpixel: Sample>>(got: &Image<P>, want: &Image<P>, what: &str) -> f32 {
    assert_eq!(got.dimensions(), want.dimensions(), "{what}");
    let pairs = got.as_raw().iter().zip(want.as_raw());
    pairs.fold(0.0, |most, (&a, &b)| {
        let off = (Into::<f32>::into(a) - Into::<f32>::into(b)).abs();
        assert!(!off.is_nan(), "{what}");
        most.max(off)
    })
}

fn runners() -> Vec<(&'static str, RuntimeRunner)> {
    let cpu = cv_runtime::registry().unwrap().default_cpu().id();
    let mut runners = vec![("CPU", RuntimeRunner::Sync(cpu))];
    match pollster::block_on(GpuContext::init_global()) {
        Ok(gpu) => runners.push(("GPU", RuntimeRunner::Sync(gpu.device_id()))),
        Err(e) => println!("skipping the GPU half (no adapter): {e}"),
    }
    runners
}

/// `limit` is the constant of the generator, `rounding` what a filter may be off.
fn check<P: Pixel<Subpixel: Sample + MedianSample> + Send + Sync>(
    limit: P::Subpixel,
    twice: P::Subpixel,
    rounding: f32,
) where
    P::Subpixel: std::str::FromStr<Err: std::fmt::Debug>,
{
    let src = reference::<P>("input");
    let same = |name: &str, got: Image<P>, tolerance: f32, on: &str| {
        let off = off_by(&got, &reference(name), name);
        assert!(off <= tolerance, "{name} on the {on} is off by {off}");
    };
    let border = BorderMode::Reflect101;
    let k = Kernel::new(vec![0.1, -0.3, 0.2, 0.5, 0.4, -0.7, 1.1, 0.2, -0.4], 3, 3);
    for (on, group) in &runners() {
        let filtered = |name: &str, got| same(name, got, rounding, on);
        filtered("blur", box_blur_with_border_ctx(&src, 5, border, group));
        filtered("gaussian", gaussian_blur_ctx(&src, 1.5, border, group));
        filtered("convolve", convolve_ctx(&src, &k, border, group));
        let sobel = sobel_ex_ctx(&src, 1, 0, 3, 0.25, 3.0, border, group);
        filtered("sobel", sobel.unwrap());
        let scharr = scharr_ex_ctx(&src, 0, 1, 0.125, 0.0, border, group);
        filtered("scharr", scharr.unwrap());
        filtered("laplacian", laplacian_ctx(&src, group));
        for (name, interpolation) in [
            ("nearest", Interpolation::Nearest),
            ("linear", Interpolation::Linear),
            ("cubic", Interpolation::Cubic),
            ("lanczos", Interpolation::Lanczos),
        ] {
            let (x, y): (Vec<f32>, Vec<f32>) = (0..15 * 8)
                .map(|i| ((i % 15) as f32 * 1.25 - 2.5, (i / 15) as f32 * 1.75 - 2.25))
                .unzip();
            let constant = BorderMode::Constant(limit);
            let got = remap_ex_ctx(&src, &x, &y, 15, 8, interpolation, constant, group);
            filtered(&format!("remap_{name}"), got);
        }
    }

    let exact = |name: &str, got| same(name, got, 0.0, "CPU");
    let cross = create_morph_kernel(MorphShape::Cross, 3, 3);
    let constant = BorderMode::Constant(limit);
    exact("dilate", dilate_with_border(&src, &cross, 1, constant));
    let rect = create_morph_kernel(MorphShape::Rectangle, 5, 3);
    exact(
        "erode",
        erode_with_border(&src, &rect, 1, BorderMode::Replicate),
    );
    exact("median", median_blur(&src, 3).unwrap());
    let kinds = [
        ("trunc", ThresholdType::Trunc),
        ("binary", ThresholdType::Binary),
    ];
    for (name, kind) in kinds {
        exact(
            &format!("threshold_{name}"),
            threshold(&src, limit, twice, kind),
        );
    }
    // OpenCV rounds the position to an `f32`.
    let resized = |name: &str, got| same(name, got, rounding.max(3e-4), "default device");
    resized("pyr_down", pyr_down(&src));
    resized("pyr_up", pyr_up(&src));
    for (name, interpolation) in [
        ("resize_nearest", Interpolation::Nearest),
        ("resize_linear", Interpolation::Linear),
        ("resize_cubic", Interpolation::Cubic),
        ("resize_lanczos", Interpolation::Lanczos),
    ] {
        resized(name, resize(&src, 17, 5, interpolation));
    }
    resized("resize_area", resize(&src, 6, 4, Interpolation::Area));
}

#[test]
fn u16_images_match_opencv() {
    check::<Luma<u16>>(30000, 60000, 1.0);
}

#[test]
fn f32_images_match_opencv() {
    check::<Rgb<f32>>(12.5, 25.0, 1e-4);
}

/// The position of a column was an `f32`, off by up to 1/2000 of a pixel here:
/// 30 units on this ramp of steps.
#[test]
fn positions_in_wide_images_are_exact() {
    let (from, to) = (6001u32, 7003u32);
    let step = |x: u32| if x.is_multiple_of(2) { 0.0 } else { 65535.0 };
    let deep = Image::<Luma<u16>>::from_fn(from, 2, |x, _| Luma([step(x) as u16]));
    let real = Image::<Luma<f32>>::from_fn(from, 2, |x, _| Luma([step(x)]));
    let wide = resize(&deep, to, 2, Interpolation::Linear);
    let wide_real = resize(&real, to, 2, Interpolation::Linear);
    for x in 0..to {
        let at = (f64::from(x) + 0.5) * f64::from(from) / f64::from(to) - 0.5;
        let at = at.clamp(0.0, f64::from(from - 1));
        let (left, d) = (at.floor() as u32, at.fract());
        let right = (left + 1).min(from - 1);
        let want = f64::from(step(left)) * (1.0 - d) + f64::from(step(right)) * d;
        let got = f64::from(wide.get_pixel(x, 0)[0]);
        assert!((got - want).abs() < 0.6, "column {x}: {got}, not {want}");
        let got = f64::from(wide_real.get_pixel(x, 1)[0]);
        assert!((got - want).abs() < 0.05, "column {x}: {got}, not {want}");
    }
}

/// A derivative of bytes is cut off at 0; one of floats keeps its sign.
#[test]
fn derivatives_of_floats_are_signed() {
    let falling = Image::<Luma<f32>>::from_fn(20, 9, |x, y| Luma([y as f32 - 0.5 * x as f32]));
    for (on, group) in &runners() {
        let dx = sobel_ex_ctx(&falling, 1, 0, 3, 0.125, 0.0, BorderMode::Replicate, group);
        assert!((dx.unwrap().get_pixel(9, 4)[0] + 0.5).abs() < 1e-6, "{on}");
    }
}

/// One bad pixel of a depth image must not spread beyond the window.
#[test]
fn an_infinity_or_nan_stays_in_its_window() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut src = Image::<Luma<f32>>::from_pixel(40, 40, Luma([2.0]));
        src.put_pixel(12, 12, Luma([bad]));
        let far = |x: u32, y: u32, r: u32| x.abs_diff(12) > r || y.abs_diff(12) > r;
        for (name, radius, out) in [
            ("box_blur", 2, box_blur(&src, 5)),
            ("gaussian_blur", 4, gaussian_blur(&src, 1.0)),
            (
                "pyr_up",
                0,
                resize(&pyr_up(&src), 40, 40, Interpolation::Nearest),
            ),
        ] {
            for (x, y, p) in out.enumerate_pixels() {
                let clean = if radius == 0 {
                    x > 28 || y > 28
                } else {
                    far(x, y, radius)
                };
                assert!(
                    !clean || (p[0] - 2.0).abs() < 1e-5,
                    "{name} {bad} at {x}, {y}: {p:?}"
                );
            }
        }
        // Morphology passes over NaN.
        if bad.is_nan() {
            let rect = create_morph_kernel(MorphShape::Rectangle, 5, 5);
            for out in [dilate(&src, &rect, 1), erode(&src, &rect, 1)] {
                assert!(out.iter().all(|&v| v == 2.0));
            }
        }
    }
}
