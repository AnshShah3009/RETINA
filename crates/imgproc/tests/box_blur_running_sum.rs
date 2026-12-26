//! `box_blur` on the CPU returns the exact mean under the box, rounded to the
//! nearest, for every size and border mode, in a time that does not depend on
//! the size.
//!
//! It used to reproduce the rounding errors of a dense `f32` convolution, by
//! running it for the pixels they might decide: all of them at size 255.

use cv_imgproc::{
    BorderMode, box_blur_cpu_into, box_blur_cpu_with_border_into, box_blur_ctx, box_kernel,
    convolve_with_border_into_ctx,
};
use cv_runtime::RuntimeRunner;
use image::{GrayImage, RgbImage};
use std::time::Instant;

fn cpu_runner() -> RuntimeRunner {
    RuntimeRunner::Sync(cv_runtime::registry().unwrap().default_cpu().id())
}

fn noise(w: u32, h: u32, seed: u64) -> GrayImage {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    GrayImage::from_fn(w, h, |x, y| {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // Mix smooth structure with noise so window means hit every residue.
        let v = ((s >> 33) as u32 % 256 + x * 3 + y * 5) % 256;
        image::Luma([v as u8])
    })
}

fn dense_with(img: &GrayImage, size: usize, border: BorderMode) -> GrayImage {
    let mut out = GrayImage::new(img.width(), img.height());
    convolve_with_border_into_ctx(img, &mut out, &box_kernel(size), border, &cpu_runner());
    out
}

/// Source index of a coordinate next to an axis of `len` pixels, following
/// the definitions of `cv::BorderTypes`; `None` is the constant.
fn map(i: i64, len: i64, border: BorderMode) -> Option<usize> {
    let mirrored = |period: i64, shift: i64| {
        let i = i.rem_euclid(period.max(1));
        if i < len { i } else { period - shift - i }
    };
    let i = match border {
        BorderMode::Constant(_) if !(0..len).contains(&i) => return None,
        BorderMode::Constant(_) => i,
        BorderMode::Replicate => i.clamp(0, len - 1),
        BorderMode::Reflect => mirrored(2 * len, 1),
        BorderMode::Reflect101 => mirrored(2 * len - 2, 0),
        BorderMode::Wrap => i.rem_euclid(len),
    };
    Some(i as usize)
}

/// The mean of the `size * size` pixels around each pixel, from integers. How
/// often the box covers each row and column is counted, so any size is quick.
fn exact_mean(img: &GrayImage, size: usize, border: BorderMode) -> Vec<u8> {
    let fill = match border {
        BorderMode::Constant(fill) => fill,
        _ => 0,
    };
    let (w, h) = (img.width() as usize, img.height() as usize);
    let counts = |i: usize, len: usize| {
        let mut counts = vec![0u64; len];
        for k in 0..size {
            let k = i as i64 + k as i64 - (size / 2) as i64;
            if let Some(k) = map(k, len as i64, border) {
                counts[k] += 1;
            }
        }
        counts
    };
    let columns: Vec<_> = (0..w).map(|x| counts(x, w)).collect();
    let n = (size * size) as u64;
    let mut out = Vec::new();
    for rows in (0..h).map(|y| counts(y, h)) {
        for columns in &columns {
            let (mut sum, mut inside) = (0, 0);
            for (y, row) in rows.iter().enumerate().filter(|&(_, &row)| row > 0) {
                for (x, column) in columns.iter().enumerate() {
                    sum += row * column * u64::from(img.as_raw()[y * w + x]);
                    inside += row * column;
                }
            }
            sum += (n - inside) * u64::from(fill);
            let (floor, rest) = (sum / n, 2 * (sum % n));
            // `cv2.blur` takes ties up for at most 256 pixels, to even above.
            let up = rest > n || rest == n && (n <= 256 || floor % 2 == 1);
            out.push((floor + u64::from(up)) as u8);
        }
    }
    out
}

const BORDERS: [BorderMode; 6] = [
    BorderMode::Replicate,
    BorderMode::Reflect101,
    BorderMode::Reflect,
    BorderMode::Wrap,
    BorderMode::Constant(0),
    BorderMode::Constant(200),
];

#[test]
fn box_blur_is_the_exact_mean() {
    let shapes = [(1, 1), (1, 7), (7, 1), (2, 3), (17, 9), (37, 41)];
    for (i, &(w, h)) in shapes.iter().enumerate() {
        let img = noise(w, h, i as u64);
        for size in [
            1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 18, 31, 32, 40, 51, 101, 256,
            1025, 4096, 4097,
        ] {
            for border in BORDERS {
                let mut out = GrayImage::new(w, h);
                box_blur_cpu_with_border_into(&img, &mut out, size, border);
                assert_eq!(
                    out.as_raw(),
                    &exact_mean(&img, size, border),
                    "box_blur size {size} on {w}x{h} with {border:?}"
                );
            }
            // The public entry points route to the same code.
            assert_eq!(
                box_blur_ctx(&img, size, &cpu_runner()).as_raw(),
                &exact_mean(&img, size, BorderMode::Reflect101)
            );
            let mut out = GrayImage::new(w, h);
            box_blur_cpu_into(&img, &mut out, size);
            assert_eq!(out.as_raw(), &exact_mean(&img, size, BorderMode::Replicate));
        }
        assert!(box_blur_ctx(&img, 0, &cpu_runner()).iter().all(|&v| v == 0));
    }
}

/// Up to 121 of these 76800 pixels differed from the mean.
#[test]
fn large_boxes_have_no_rounding_errors() {
    let img = noise(320, 240, 5);
    for size in [51, 101, 255, 401] {
        let got = box_blur_ctx(&img, size, &cpu_runner());
        let want = exact_mean(&img, size, BorderMode::Reflect101);
        let wrong = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert_eq!(wrong, 0, "size {size}");
    }
}

/// The buffer of an image may be longer than its pixels.
#[test]
fn bytes_after_the_pixels_are_ignored() {
    let img = noise(20, 70, 9);
    let mut bytes = img.as_raw().clone();
    bytes.extend([255; 90]);
    let long = GrayImage::from_raw(20, 70, bytes).unwrap();
    for size in [0, 1, 3, 13, 40, 4097] {
        let want = box_blur_ctx(&img, size, &cpu_runner());
        assert_eq!(box_blur_ctx(&long, size, &cpu_runner()), want, "{size}");
        // The same for the output, whose further bytes stay as they are.
        let mut out = long.clone();
        box_blur_cpu_with_border_into(&long, &mut out, size, BorderMode::Reflect101);
        assert_eq!(out.as_raw()[..1400], want.as_raw()[..], "{size}");
        assert_eq!(out.as_raw()[1400..], [255; 90], "{size}");
    }
}

#[test]
fn channels_are_averaged_apart() {
    let planes = [1, 2, 3].map(|seed| noise(43, 70, seed));
    let img = RgbImage::from_fn(43, 70, |x, y| {
        image::Rgb([0, 1, 2].map(|c: usize| planes[c].get_pixel(x, y)[0]))
    });
    for size in [3, 24, 65, 5000] {
        let out = box_blur_ctx(&img, size, &cpu_runner());
        for (c, plane) in planes.iter().enumerate() {
            let got: Vec<u8> = out.iter().skip(c).step_by(3).copied().collect();
            assert_eq!(got, exact_mean(plane, size, BorderMode::Reflect101));
        }
    }
}

/// `cargo test --release -p cv-imgproc --test box_blur_running_sum -- --ignored --nocapture`
#[test]
#[ignore]
fn box_blur_timing() {
    let img = noise(1920, 1080, 7);
    for size in [3usize, 4, 7, 15, 31, 255] {
        if size == 255 {
            let t = Instant::now();
            box_blur_cpu_into(&img, &mut GrayImage::new(1920, 1080), size);
            println!("box_blur 1920x1080 size 255: {:?}", t.elapsed());
            continue;
        }
        let reps = 5;
        let mut fast = GrayImage::new(1920, 1080);
        box_blur_cpu_into(&img, &mut fast, size);
        let t = Instant::now();
        for _ in 0..reps {
            box_blur_cpu_into(&img, &mut fast, size);
        }
        let t_fast = t.elapsed().as_secs_f64() / reps as f64;
        let reference = dense_with(&img, size, BorderMode::Replicate);
        let t = Instant::now();
        for _ in 0..reps {
            std::hint::black_box(dense_with(&img, size, BorderMode::Replicate));
        }
        let t_dense = t.elapsed().as_secs_f64() / reps as f64;
        assert_eq!(fast.dimensions(), reference.dimensions());
        println!(
            "box_blur 1920x1080 size {size:2}: dense {:8.2} ms, running-sum {:6.2} ms ({:.0}x)",
            t_dense * 1e3,
            t_fast * 1e3,
            t_dense / t_fast
        );
    }
}
