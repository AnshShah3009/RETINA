//! `resize` uses **half-pixel** (`(x+0.5)·w/nw − 0.5`), matching OpenCV. Pin
//! that here.
//!
//! # Why this needs a test rather than a comment
//!
//! The two coordinate conventions - this one and align-corners
//! (`x·(w−1)/(nw−1)`) - are indistinguishable on same-size and even-width
//! inputs, which is most of them. An impulse at an **odd** width is the
//! discriminating input: one lit pixel, one number, no hypothesis about phase.
//!
//! # The measurement
//!
//! A 16x16 image with a single `255` at the centre, downscaled to 8x8:
//!
//! ```text
//! align-corners  fx = x*(w-1)/(nw-1)     = 8.5714  -> 255*(1-0.5714)^2 = 46.84
//! half-pixel     fx = (x+0.5)*w/nw - 0.5 = 8.5000  -> 255*(1-0.5)^2     = 63.75
//!
//! OpenCV LINEAR  :  64 = 255/4   (half-pixel, rounded)
//! ```
//!
//! `resize` used to return 47 - align-corners - while every OpenCV-based caller
//! expects 64. **The convention was switched to half-pixel deliberately** (an
//! explicit contract decision, recorded in `docs/PARITY.md`): the library is
//! positioned as an OpenCV replacement, and silently choosing the opposite
//! convention hands a user compositing `resize` with `warp_affine` or a camera
//! matrix a half-pixel displacement they cannot see. Align-corners remains
//! defensible in the abstract - it pins the corner samples, so a downscale and a
//! matching upscale are exact inverses at the endpoints - but interchangeability
//! with `cv2.resize` is worth more here.
//!
//! **Scope, and what was actually checked.** `resize.rs` implements the mapping
//! for images, `cv_hal`'s CPU resize for tensors, and a test here compares
//! them. The GPU path
//! is a separate implementation - `hal/shaders/resize_f32.wgsl` (any channel
//! count) and `resize_packed16.wgsl` (f16 and bf16, which samples the CPU's
//! own taps, handed over by the host), reached through `gpu_kernels::resize` -
//! and it is **not** covered by a test here, because that needs an adapter
//! (`cv-hal`'s `resize_planar_layout` and `gpu_half_resize` compare it with
//! the CPU). The f32 shader was checked by reading:
//!
//! ```wgsl
//! src_width_f  = f32(params.src_w);
//! dst_width_f  = max(f32(params.dst_w), 1.0);
//! src_x_f      = max((f32(x_dst) + 0.5) * src_width_f / dst_width_f - 0.5, 0.0);
//! ```
//!
//! which is half-pixel, matching the CPU path. So the two backends agree with
//! each other and with OpenCV together. **If the convention is ever changed,
//! all of `imgproc`, `hal`'s CPU resize, and the WGSL shaders must change
//! together**, or `resize` will disagree with itself depending on which backend
//! ran it. That requirement is recorded here because the GPU side has no test
//! guarding it.

#![forbid(unsafe_code)]

use cv_imgproc::resize::{Interpolation, resize, resize_ctx, resize_rgb};
use cv_runtime::orchestrator::ResourceGroup;
use image::{GrayImage, Luma, Rgb, RgbImage};
use std::sync::{Arc, OnceLock};

/// `half-pixel`: output pixel `x` samples source `(x + 0.5)·w/nw − 0.5`.
fn half_pixel(x: usize, w: usize, nw: usize) -> f64 {
    (x as f64 + 0.5) * w as f64 / nw as f64 - 0.5
}

/// The 2-D bilinear weight of a single source pixel at `(sx, sy)` for one output
/// pixel, under half-pixel. This is the whole test: the impulse response is
/// `255 · weight`, and comparing that number distinguishes the conventions.
fn impulse_weight(
    ox: usize,
    oy: usize,
    sx: usize,
    sy: usize,
    w: usize,
    h: usize,
    nw: usize,
    nh: usize,
) -> f64 {
    let axis = |o: usize, s: usize, a: usize, b: usize| -> f64 {
        // Positions below 0 clamp to the edge sample, as the resamplers do.
        let f = half_pixel(o, a, b).max(0.0);
        let x0 = (f as usize).min(a.saturating_sub(1));
        let x1 = (x0 + 1).min(a.saturating_sub(1));
        let d = if x0 == x1 {
            0.0
        } else {
            (f - x0 as f64).clamp(0.0, 1.0)
        };
        if s == x0 {
            1.0 - d
        } else if s == x1 {
            d
        } else {
            0.0
        }
    };
    axis(ox, sx, w, nw) * axis(oy, sy, h, nh)
}

fn impulse_image(s: u32) -> GrayImage {
    let mut img = GrayImage::new(s, s);
    img.put_pixel(s / 2, s / 2, Luma([255]));
    img
}

/// The convention, stated as an assertion.
///
/// The impulse response is 64 - `255/4`, exactly what OpenCV's `INTER_LINEAR`
/// produces on this input. Under align-corners it is 47. If this number moves,
/// the sampling convention changed again - which is a contract decision, not a
/// bug fix, and it must change in imgproc, hal's CPU resize AND hal's GPU
/// resize together.
#[test]
fn resize_uses_half_pixel_sampling() {
    let (w, h) = (16u32, 16u32);
    let (nw, nh) = (8usize, 8usize);
    let img = impulse_image(w);

    let out = resize(&img, nw as u32, nh as u32, Interpolation::Linear);
    let got = out.get_pixel(4, 4)[0];

    let want = (255.0 * impulse_weight(4, 4, 8, 8, w as usize, h as usize, nw, nh) + 0.5) as u8;

    assert_eq!(
        got, want,
        "the impulse response is {got} but half-pixel predicts {want}. If this \\
         changed, the sampling convention did - which is a contract decision, not \\
         a bug fix, and it must change in imgproc, hal's CPU resize AND hal's GPU \\
         resize together."
    );

    // And the number itself, so a reader does not have to re-derive it:
    //   half-pixel fx = (4 + 0.5) * 2 - 0.5 = 8.5, dx = 0.5
    //   2-D weight on the source pixel = (1 - 0.5)^2 = 0.25
    //   255 * 0.25 = 63.75 -> 64   (OpenCV's value)
    assert_eq!(got, 64, "the documented value for this configuration");
}

/// CONTROL: `Nearest` agrees with OpenCV exactly - it floors
/// `x * (1 / (nw/w))` in f64. Nearest is not half-pixel, and no smooth-kernel
/// convention affects it.
#[test]
fn nearest_neighbour_agrees_with_opencv() {
    let img = impulse_image(16);
    let out = resize(&img, 8, 8, Interpolation::Nearest);
    let lit: Vec<(u32, u32, u8)> = (0..8)
        .flat_map(|y| (0..8).map(move |x| (y, x)))
        .filter(|&(y, x)| out.get_pixel(x, y)[0] != 0)
        .map(|(y, x)| (x, y, out.get_pixel(x, y)[0]))
        .collect();
    assert_eq!(
        lit,
        vec![(4, 4, 255)],
        "OpenCV INTER_NEAREST on this input gives [(4, 4, 255)]"
    );
}

/// Ties decide which arithmetic `Nearest` needs. The columns are those of
/// `cv2.resize(np.arange(w)[None], (nw, 1), interpolation=cv2.INTER_NEAREST)`,
/// cv2 5.1. Dividing in f32 gave 6 for the last column of 14 -> 2, whose
/// source is exactly 7, and wrong columns in the other cases.
#[test]
fn nearest_neighbour_ties_agree_with_opencv() {
    for (w, nw, x, want) in [
        (14u32, 2u32, 0u32, 0u8),
        (14, 2, 1, 7),
        (6, 34, 16, 2),
        (6, 34, 17, 2),
        (6, 34, 18, 3),
        (2, 98, 48, 0),
        (2, 98, 49, 0),
        (2, 98, 50, 1),
        (36, 40, 30, 26),
    ] {
        let row = GrayImage::from_fn(w, 1, |x, _| Luma([x as u8]));
        let out = resize(&row, nw, 1, Interpolation::Nearest);
        assert_eq!(out.get_pixel(x, 0)[0], want, "column {x} of {w} -> {nw}");
        let column = GrayImage::from_fn(1, w, |_, y| Luma([y as u8]));
        let out = resize(&column, 1, nw, Interpolation::Nearest);
        assert_eq!(out.get_pixel(0, x)[0], want, "row {x} of {w} -> {nw}");
        let rgb = RgbImage::from_fn(w, 1, |x, _| Rgb([x as u8, 50 + x as u8, 9]));
        let out = resize_rgb(&rgb, nw, 1, Interpolation::Nearest);
        assert_eq!(out.get_pixel(x, 0).0, [want, 50 + want, 9]);
    }
}

/// `cv2.resize(a, (2, 2))`, cv2 5.1, of `a = np.arange(48)**2 % 251` as 4x4
/// RGB. Every mean of four pixels with a half goes up; RGB images used to
/// round halves to even, unlike gray ones and OpenCV.
#[test]
fn halves_go_up_in_rgb_as_in_gray() {
    let data: Vec<u8> = (0..48u32).map(|i| (i * i % 251) as u8).collect();
    let rgb = RgbImage::from_raw(4, 4, data).unwrap();
    let out = resize_rgb(&rgb, 2, 2, Interpolation::Linear);
    let want = [95, 48, 66, 95, 123, 90, 89, 91, 157, 64, 140, 155];
    assert_eq!(out.as_raw(), &want);
}

fn noise(w: u32, h: u32) -> RgbImage {
    let mut s = 7u32;
    RgbImage::from_fn(w, h, |_, _| {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        Rgb([(s >> 24) as u8, (s >> 16) as u8, (s >> 8) as u8])
    })
}

fn channel(rgb: &RgbImage, c: usize) -> GrayImage {
    GrayImage::from_fn(rgb.width(), rgb.height(), |x, y| {
        Luma([rgb.get_pixel(x, y)[c]])
    })
}

/// Sizes that need several bands of rows, both directions and thin images.
const SIZES: [((u32, u32), (u32, u32)); 8] = [
    ((37, 29), (74, 150)),
    ((37, 150), (19, 71)),
    ((64, 48), (32, 24)),
    ((31, 17), (31, 17)),
    ((1, 1), (5, 3)),
    ((3, 1), (2, 7)),
    ((50, 40), (7, 90)),
    ((61, 97), (1, 1)),
];

#[test]
fn rgb_channels_are_resized_like_gray_images() {
    for ((w, h), (nw, nh)) in SIZES {
        let rgb = noise(w, h);
        for interpolation in [
            Interpolation::Nearest,
            Interpolation::Linear,
            Interpolation::Cubic,
            Interpolation::Lanczos,
            Interpolation::Area,
        ] {
            let out = resize_rgb(&rgb, nw, nh, interpolation);
            for c in 0..3 {
                let gray = resize_on_cpu(&channel(&rgb, c), nw, nh, interpolation);
                let what = format!("{w}x{h} to {nw}x{nh}, {interpolation:?}");
                assert_eq!(channel(&out, c), gray, "{what}");
            }
        }
    }
}

/// `resize` on a group without a GPU.
fn resize_on_cpu(img: &GrayImage, w: u32, h: u32, interpolation: Interpolation) -> GrayImage {
    static GROUP: OnceLock<Arc<ResourceGroup>> = OnceLock::new();
    let group = GROUP.get_or_init(|| {
        let cpu = cv_runtime::registry().unwrap().default_cpu().id();
        let policy = cv_runtime::GroupPolicy::default();
        cv_runtime::scheduler()
            .unwrap()
            .create_group_with_device("cpu_resize", 2, None, policy, cpu)
            .unwrap()
    });
    resize_ctx(img, w, h, interpolation, group)
}

/// The buffer of an image may be longer than its pixels.
#[test]
fn bytes_after_the_pixels_are_ignored() {
    let (w, h) = (12, 9);
    let gray = channel(&noise(w, h), 0);
    let mut bytes = gray.as_raw().clone();
    bytes.extend([255; 40]);
    let long = GrayImage::from_raw(w, h, bytes).unwrap();
    for interpolation in [
        Interpolation::Nearest,
        Interpolation::Linear,
        Interpolation::Cubic,
        Interpolation::Lanczos,
        Interpolation::Area,
    ] {
        for (nw, nh) in [(6, 3), (5, 7), (20, 30)] {
            assert_eq!(
                resize_on_cpu(&long, nw, nh, interpolation),
                resize_on_cpu(&gray, nw, nh, interpolation),
                "{interpolation:?} to {nw}x{nh}"
            );
        }
    }
}

/// The definition of `Interpolation::Area`, by integers: overlaps in units of
/// `1 / nw` and `1 / nh`, halves up.
#[test]
fn area_is_the_exact_mean_of_the_covered_rectangle() {
    let mut sizes = SIZES.to_vec();
    // Whole factors of 2 to 5.
    sizes.extend([((60, 45), (20, 15)), ((40, 9), (10, 4)), ((35, 12), (7, 3))]);
    // More weight than fits 24 bits: 4099 and 4111 are primes.
    sizes.push(((4099, 1), (2, 1)));
    sizes.push(((1, 4099), (1, 4096)));
    sizes.push(((4099, 1), (4098, 1)));
    for ((w, h), (nw, nh)) in sizes {
        let rgb = noise(w, h);
        let out = resize_rgb(&rgb, nw, nh, Interpolation::Area);
        let overlap = |i: u32, x: u32, src: u32, dst: u32| {
            let (i, x, src, dst) = (u64::from(i), u64::from(x), u64::from(src), u64::from(dst));
            ((i + 1) * dst)
                .min((x + 1) * src)
                .saturating_sub((i * dst).max(x * src))
        };
        for y in 0..nh {
            for x in 0..nw.min(9) {
                let mut sum = [0u64; 3];
                for j in 0..h {
                    let wy = overlap(j, y, h, nh);
                    for i in (0..w).filter(|_| wy > 0) {
                        let weight = wy * overlap(i, x, w, nw);
                        for (sum, &v) in sum.iter_mut().zip(&rgb.get_pixel(i, j).0) {
                            *sum += weight * u64::from(v);
                        }
                    }
                }
                let n = u64::from(w) * u64::from(h);
                let want = sum.map(|sum| ((2 * sum + n) / (2 * n)) as u8);
                assert_eq!(
                    out.get_pixel(x, y).0,
                    want,
                    "{w}x{h} to {nw}x{nh} at {x}, {y}"
                );
            }
        }
    }
}

/// Bilinear resizing exists here for `u8` images and in cv-hal for tensors.
#[test]
fn linear_agrees_with_the_tensor_resize_of_cv_hal() {
    use cv_core::{CpuTensor, TensorShape, storage::Storage};
    use cv_hal::context::ComputeContext;
    let cpu = cv_hal::cpu::CpuBackend::new().unwrap();
    for ((w, h), (nw, nh)) in SIZES {
        let gray = channel(&noise(w, h), 0);
        let data: Vec<f32> = gray.iter().map(|&v| f32::from(v)).collect();
        let shape = TensorShape::new(1, h as usize, w as usize);
        let tensor = CpuTensor::from_vec(data, shape).unwrap();
        let tensor = cpu.resize(&tensor, (nw as usize, nh as usize)).unwrap();
        let want = tensor.storage.as_slice().unwrap().iter();
        let want: Vec<u8> = want.map(|&v| (v + 0.5) as u8).collect();
        let got = resize_on_cpu(&gray, nw, nh, Interpolation::Linear);
        assert_eq!(got.as_raw(), &want, "{w}x{h} to {nw}x{nh}");
    }
}

/// At `w == nw` the two conventions coincide exactly (`x*(w-1)/(w-1) = x` and
/// `(x+0.5)*w/w - 0.5 = x`), which is why every earlier parity attempt that
/// used same-size or well-chosen even widths failed to see the difference.
/// Asserted so the choice of test input above is not mistaken for arbitrary.
#[test]
fn same_size_sampling_coincides_with_align_corners() {
    fn align_corners(x: usize, w: usize) -> f64 {
        x as f64 * (w - 1) as f64 / (w - 1) as f64
    }
    for w in [16usize, 48, 64, 100] {
        for x in 0..w {
            assert!(
                (align_corners(x, w) - half_pixel(x, w, w)).abs() < 1e-12,
                "at equal width both mappings are x = {x}; w={w}"
            );
        }
    }
}

/// CONTROL: a resize to the same size is the identity under half-pixel too,
/// because `(x+0.5)*w/w - 0.5 = x` exactly. A direct check of the mapping.
#[test]
fn resizing_to_the_same_size_is_the_identity() {
    let mut src = GrayImage::new(16, 16);
    for y in 0..16u32 {
        for x in 0..16u32 {
            src.put_pixel(x, y, Luma([((x * 16 + y * 3) % 256) as u8]));
        }
    }
    let out = resize(&src, 16, 16, Interpolation::Linear);
    let diff: i32 = (0..16u32)
        .flat_map(|y| (0..16u32).map(move |x| (x, y)))
        .map(|(x, y)| (out.get_pixel(x, y)[0] as i32 - src.get_pixel(x, y)[0] as i32).abs())
        .sum();
    assert_eq!(diff, 0, "a same-size bilinear resize must be the identity");
}
