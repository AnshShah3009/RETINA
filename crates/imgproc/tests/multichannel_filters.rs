//! Filters, morphology and warps on images of several channels.
//!
//! They only took `GrayImage`. Now any `u8` pixel type works, each channel is
//! filtered like a grey image of its own, and the results equal OpenCV's.
//! Reference checksums come from OpenCV 4.13 and 5.1, which agree, through
//! `tests/fixtures/generate_multichannel.py`.

use cv_hal::context::ComputeContext;
use cv_hal::gpu::GpuContext;
use cv_imgproc::*;
use cv_runtime::orchestrator::RuntimeRunner;
use image::{GrayImage, ImageBuffer, Luma, LumaA, Pixel, Rgb, Rgba};
use nalgebra::{Matrix3, Vector3};

type Image<P> = ImageBuffer<P, Vec<u8>>;

const BORDERS: [BorderMode; 6] = [
    BorderMode::Constant(0),
    BorderMode::Constant(90),
    BorderMode::Replicate,
    BorderMode::Reflect,
    BorderMode::Reflect101,
    BorderMode::Wrap,
];

/// `sum(byte[i] * ((i * 2654435761 + 1) mod 2^32)) mod 2^64`.
fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().enumerate().fold(0, |acc, (i, &b)| {
        let weight = (i as u64).wrapping_mul(2654435761).wrapping_add(1) & 0xffff_ffff;
        acc.wrapping_add(u64::from(b) * weight)
    })
}

fn noise<P: Pixel<Subpixel = u8>>(w: u32, h: u32) -> Image<P> {
    let mut x = 1u32;
    let mut out = Image::new(w, h);
    for v in out.iter_mut() {
        x = x.wrapping_mul(1103515245).wrapping_add(12345);
        *v = (x >> 24) as u8;
    }
    out
}

fn channel<P: Pixel<Subpixel = u8>>(img: &Image<P>, c: usize) -> GrayImage {
    GrayImage::from_fn(img.width(), img.height(), |x, y| {
        Luma([img.get_pixel(x, y).channels()[c]])
    })
}

fn cpu() -> RuntimeRunner {
    RuntimeRunner::Sync(cv_runtime::registry().unwrap().default_cpu().id())
}

fn gpu() -> Option<RuntimeRunner> {
    match pollster::block_on(GpuContext::init_global()) {
        Ok(gpu) => Some(RuntimeRunner::Sync(gpu.device_id())),
        Err(e) => {
            println!("skipping the GPU half (no adapter): {e}");
            None
        }
    }
}

fn cross() -> Vec<(i32, i32)> {
    create_morph_kernel(MorphShape::Cross, 7, 5)
}

fn rect() -> Vec<(i32, i32)> {
    create_morph_kernel(MorphShape::Rectangle, 7, 5)
}

/// Name and checksums for 1, 3 and 4 channels.
const OPENCV: &[(&str, [u64; 3])] = &[
    (
        "box_blur 5",
        [786790488792655, 2370572831569679, 3152229839539981],
    ),
    (
        "box_blur 7 reflect",
        [789144724746573, 2365895343731906, 3153119295773220],
    ),
    (
        "separable",
        [137539575931946, 417416429608042, 553945925584061],
    ),
    (
        "convolve reflect",
        [137950185705663, 417713971417507, 554813504275950],
    ),
    (
        "dilate cross replicate",
        [1432736783107683, 4322714209435800, 5753014924492113],
    ),
    (
        "erode cross replicate",
        [138710204163896, 400044353720979, 535593679610568],
    ),
    (
        "dilate rect replicate",
        [1521168627218152, 4575716273125667, 6096295726586164],
    ),
    (
        "erode rect replicate",
        [46038162697887, 131866008314967, 183734130717143],
    ),
    (
        "dilate cross constant",
        [1432736783107683, 4322714209435800, 5753014924492113],
    ),
    (
        "erode cross constant",
        [138460086157618, 398846501995648, 534210107581982],
    ),
    (
        "dilate rect constant",
        [1521168627218152, 4575716273125667, 6096295726586164],
    ),
    (
        "erode rect constant",
        [46038162697887, 131866008314967, 183734130717143],
    ),
    (
        "remap nearest constant",
        [920598765504637, 2725874475708275, 3634440800655138],
    ),
    (
        "remap linear constant",
        [913119105809004, 2725993077501473, 3637302399979200],
    ),
    (
        "warp_affine constant",
        [960345120542083, 2889777351020421, 3792389002686988],
    ),
    (
        "warp_perspective constant",
        [960345120542083, 2889777351020421, 3792389002686988],
    ),
    (
        "remap nearest reflect 101",
        [970359391467624, 2884004004375829, 3842357500965404],
    ),
    (
        "remap linear reflect 101",
        [967013633986227, 2885683742548033, 3846825181849938],
    ),
    (
        "warp_affine reflect 101",
        [961881221313200, 2904527381026685, 3808491964288512],
    ),
    (
        "warp_perspective reflect 101",
        [961881221313200, 2904527381026685, 3808491964288512],
    ),
];

/// The calls whose results `generate_multichannel.py` lists.
fn like_opencv<P: Pixel<Subpixel = u8>>(name: &str) -> Image<P> {
    let img = noise::<P>(61, 47);
    let run = cpu();
    let border = match name.split(' ').next_back().unwrap() {
        "replicate" => BorderMode::Replicate,
        "reflect" => BorderMode::Reflect,
        "constant" => BorderMode::Constant(90),
        _ => BorderMode::Reflect101,
    };
    let kx = [-0.25, 0.0, 0.5];
    let ky = [0.0625, 0.125, 0.3125, 0.125, 0.0625];
    let affine = [[2.0, 0.0, 1.5], [0.0, 2.0, -20.5]];
    let kernel = if name.contains("cross") {
        cross()
    } else {
        rect()
    };
    let linear = Interpolation::Linear;
    let mut out = Image::new(0, 0);
    match name.split(' ').next().unwrap() {
        "box_blur" if name.contains('5') => box_blur_ctx(&img, 5, &run),
        "box_blur" => box_blur_with_border_ctx(&img, 7, border, &run),
        "separable" => {
            separable_convolve_into_ctx(&img, &mut out, &kx, &ky, border, &run);
            out
        }
        "convolve" => {
            let outer = ky.iter().flat_map(|y| kx.map(|x| x * y)).collect();
            convolve_ctx(&img, &Kernel::new(outer, 3, 5), border, &run)
        }
        "dilate" => {
            dilate_with_border_into(&img, &mut out, &kernel, 1, border);
            out
        }
        "erode" => {
            erode_with_border_into(&img, &mut out, &kernel, 1, border);
            out
        }
        "remap" => {
            let grid = |f: fn(f32, f32) -> f32| -> Vec<f32> {
                let at = |i| f((i % 70) as f32, (i / 70) as f32);
                (0..70 * 50).map(at).collect()
            };
            let mx = grid(|x, y| x * 0.875 - 2.25 + y * 0.125);
            let my = grid(|_, y| y * 1.125 - 4.5);
            let nearest = name.contains("nearest");
            let interpolation = if nearest {
                Interpolation::Nearest
            } else {
                linear
            };
            remap(&img, &mx, &my, 70, 50, interpolation, border)
        }
        "warp_affine" => warp_affine_ex_ctx(&img, affine, 70, 50, linear, border, &run),
        "warp_perspective" => {
            let m = Matrix3::new(2.0, 0.0, 1.5, 0.0, 2.0, -20.5, 0.0, 0.0, 1.0);
            warp_perspective_ex_ctx(&img, &m, 70, 50, linear, border, &run)
        }
        other => unreachable!("{other}"),
    }
}

#[test]
fn equals_opencv_for_1_3_and_4_channels() {
    let mut wrong = Vec::new();
    for (name, want) in OPENCV {
        let got = [
            checksum(&like_opencv::<Luma<u8>>(name)),
            checksum(&like_opencv::<Rgb<u8>>(name)),
            checksum(&like_opencv::<Rgba<u8>>(name)),
        ];
        if got != *want {
            wrong.push(format!("{name}: {got:?}, OpenCV {want:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Every entry point on `run`, applied to `img`.
fn all_operations<P: Pixel<Subpixel = u8>>(
    img: &Image<P>,
    border: BorderMode,
    run: &RuntimeRunner,
) -> Vec<(&'static str, Image<P>)> {
    let (w, h) = (img.width() + 5, img.height() + 3);
    let affine = [[0.9, 0.2, -3.3], [-0.2, 1.1, 4.4]];
    let homography = Matrix3::new(0.9, 0.2, -3.0, -0.2, 0.9, 5.5, 1e-3, 2e-3, 1.0);
    let mx: Vec<f32> = (0..w * h).map(|i| (i % w) as f32 * 1.3 - 4.7).collect();
    let my: Vec<f32> = (0..w * h).map(|i| (i / w) as f32 * 1.2 - 3.1).collect();
    let sobel = Kernel::new((0..15).map(|v| v as f32 * 0.31 - 2.0).collect(), 5, 3);
    let mut out = Vec::new();
    for sigma in [0.0, 0.8, 2.5] {
        out.push(("gaussian", gaussian_blur_ctx(img, sigma, border, run)));
    }
    for size in [0, 1, 4, 9] {
        out.push(("box", box_blur_with_border_ctx(img, size, border, run)));
    }
    out.push(("convolve", convolve_ctx(img, &sobel, border, run)));
    out.push((
        "separable",
        separable_convolve(img, &[0.1, 0.9, 0.3], border),
    ));
    for kernel in [cross(), rect(), vec![(-90, 2), (3, 80), (0, 0)]] {
        out.push(("dilate", dilate_with_border(img, &kernel, 2, border)));
        out.push(("erode", erode_with_border(img, &kernel, 1, border)));
    }
    out.push(("opening", opening(img, &cross(), 1)));
    out.push(("closing", closing(img, &cross(), 1)));
    out.push(("gradient", morphological_gradient(img, 3)));
    for i in [
        Interpolation::Nearest,
        Interpolation::Linear,
        Interpolation::Cubic,
        Interpolation::Lanczos,
    ] {
        out.push((
            "warp_affine",
            warp_affine_ex_ctx(img, affine, w, h, i, border, run),
        ));
        out.push((
            "warp_perspective",
            warp_perspective_ex_ctx(img, &homography, w, h, i, border, run),
        ));
        out.push(("remap", remap(img, &mx, &my, w, h, i, border)));
        out.push((
            "remap_ex",
            remap_ex_ctx(img, &mx, &my, w, h, i, border, run),
        ));
    }
    out
}

fn channels_equal_gray<P: Pixel<Subpixel = u8>>(w: u32, h: u32, runner: &RuntimeRunner) {
    let img = noise::<P>(w, h);
    for border in BORDERS {
        let all = all_operations(&img, border, runner);
        for c in 0..usize::from(P::CHANNEL_COUNT) {
            let gray = all_operations(&channel(&img, c), border, runner);
            for (i, ((name, got), (_, want))) in all.iter().zip(&gray).enumerate() {
                assert!(
                    channel(got, c) == *want,
                    "{name} (operation {i}), {w}x{h}, {border:?}, channel {c}"
                );
            }
        }
    }
}

#[test]
fn every_channel_is_filtered_like_a_gray_image() {
    for (w, h) in [(37, 23), (1, 1), (1, 9), (16, 1)] {
        channels_equal_gray::<LumaA<u8>>(w, h, &cpu());
        channels_equal_gray::<Rgb<u8>>(w, h, &cpu());
        channels_equal_gray::<Rgba<u8>>(w, h, &cpu());
    }
}

#[test]
fn every_channel_is_filtered_like_a_gray_image_on_the_gpu() {
    if let Some(gpu) = gpu() {
        channels_equal_gray::<Rgb<u8>>(37, 23, &gpu);
        channels_equal_gray::<Rgba<u8>>(16, 9, &gpu);
    }
}

#[test]
fn empty_images_stay_empty() {
    for (w, h) in [(0, 0), (0, 4), (4, 0)] {
        let img = Image::<Rgb<u8>>::new(w, h);
        for border in BORDERS {
            assert_eq!(gaussian_blur_ctx(&img, 1.0, border, &cpu()), img);
            assert_eq!(box_blur_with_border_ctx(&img, 3, border, &cpu()), img);
            assert_eq!(dilate_with_border(&img, &cross(), 1, border), img);
        }
        let border = BorderMode::Constant(7);
        let warped = remap(
            &img,
            &[0.0; 6],
            &[0.0; 6],
            3,
            2,
            Interpolation::Linear,
            border,
        );
        assert_eq!(warped, Image::from_pixel(3, 2, Rgb([7; 3])));
    }
}

/// An infinite map value used to overflow the index of the next pixel, and
/// NaN gave 0 whatever the border. OpenCV puts both outside the image, NaN on
/// the low side.
#[test]
fn coordinates_that_are_not_finite_are_outside() {
    let img = noise::<Rgb<u8>>(9, 7);
    let map = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e30, -1e30];
    for i in [
        Interpolation::Nearest,
        Interpolation::Linear,
        Interpolation::Cubic,
        Interpolation::Lanczos,
    ] {
        let sample = |border| remap(&img, &map, &[2.0; 5], 5, 1, i, border);
        let outside = sample(BorderMode::Constant(33));
        assert_eq!(outside, Image::from_pixel(5, 1, Rgb([33; 3])), "{i:?}");
        let edge = sample(BorderMode::Replicate);
        let (left, right) = (*img.get_pixel(0, 2), *img.get_pixel(8, 2));
        let got: Vec<_> = edge.pixels().copied().collect();
        assert_eq!(got, [left, right, left, right, left], "{i:?}");
    }
}

/// Timing of the CPU paths for 1920x1080; run with
/// `--ignored --nocapture`.
#[test]
#[ignore]
fn time_filters() {
    fn time<P: Pixel<Subpixel = u8>>(threads: usize) {
        let img = noise::<P>(1920, 1080);
        let mut out = Image::<P>::new(1920, 1080);
        let run = cpu();
        let (border, black) = (BorderMode::Reflect101, BorderMode::Constant(0));
        let affine = [[0.9, 0.2, 10.0], [-0.2, 0.9, 200.0]];
        let m = Matrix3::new(0.9, 0.2, 10.0, -0.2, 0.9, 200.0, 1e-4, 2e-5, 1.0);
        // `m` as a map, of its inverse.
        let inverse = m.try_inverse().unwrap();
        let (map_x, map_y): (Vec<f32>, Vec<f32>) = (0..1920 * 1080)
            .map(|i| {
                let p = inverse * Vector3::new((i % 1920) as f32, (i / 1920) as f32, 1.0);
                (p.x / p.z, p.y / p.z)
            })
            .unzip();
        let mut ms = |name: &str, f: &mut dyn FnMut(&mut Image<P>)| {
            let mut times: Vec<f64> = (0..11)
                .map(|_| {
                    let start = std::time::Instant::now();
                    f(&mut out);
                    start.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            times.sort_by(f64::total_cmp);
            println!(
                "{threads}T {}ch {name}: {:.2} ms, best {:.2}",
                P::CHANNEL_COUNT,
                times[5],
                times[0]
            );
        };
        ms("gaussian_blur sigma 2", &mut |o| {
            gaussian_blur_ctx_into(&img, o, 2.0, border, &run)
        });
        ms("box_blur 5", &mut |o| {
            box_blur_cpu_with_border_into(&img, o, 5, border)
        });
        let kernel = gaussian_kernel(1.0, 5);
        ms("convolve 5x5", &mut |o| {
            convolve_into_ctx(&img, o, &kernel, border, &run)
        });
        ms("dilate 7x5 rectangle", &mut |o| {
            dilate_with_border_into(&img, o, &rect(), 1, border)
        });
        ms("dilate 7x5 cross", &mut |o| {
            dilate_with_border_into(&img, o, &cross(), 1, border)
        });
        for i in [
            Interpolation::Nearest,
            Interpolation::Linear,
            Interpolation::Cubic,
        ] {
            ms(&format!("warp_affine {i:?}"), &mut |o| {
                *o = warp_affine_ex_ctx(&img, affine, 1920, 1080, i, black, &run)
            });
            ms(&format!("warp_perspective {i:?}"), &mut |o| {
                *o = warp_perspective_ex_ctx(&img, &m, 1920, 1080, i, black, &run)
            });
            ms(&format!("remap {i:?}"), &mut |o| {
                *o = remap(&img, &map_x, &map_y, 1920, 1080, i, black)
            });
        }
    }
    for threads in [1, 8] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        pool.unwrap().install(|| {
            time::<Luma<u8>>(threads);
            time::<Rgb<u8>>(threads);
        });
    }
}
