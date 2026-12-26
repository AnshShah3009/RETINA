//! `sobel_ex` / `scharr_ex` must apply `scale` and `delta` to the signed
//! gradient, before saturating to `u8`, and must honour the requested
//! derivative order, as `cv2.Sobel(img, CV_8U, dx, dy, ksize, scale, delta)`
//! and `cv2.Scharr` do.
//!
//! The gradient used to be saturated to `0..=255` first and transformed
//! afterwards, so `scale = 0.25, delta = 128` (the usual way to view a signed
//! gradient in 8 bits) lost every negative gradient and clipped every one
//! above 255. Any `dx > 1` silently used the first-derivative kernel.
//!
//! Reference values: OpenCV 4.13, default border, on the 9x7 [`lcg`] image.

use cv_hal::context::ComputeContext;
use cv_hal::gpu::GpuContext;
use cv_imgproc::{BorderMode, scharr_ex, sobel_ex, sobel_ex_ctx};
use cv_runtime::orchestrator::RuntimeRunner;
use image::GrayImage;

const W: u32 = 9;
const H: u32 = 7;

fn lcg() -> GrayImage {
    let mut s = 3u32;
    let data = (0..W * H)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 24) as u8
        })
        .collect();
    GrayImage::from_raw(W, H, data).unwrap()
}

#[test]
fn sobel_ex_matches_opencv() {
    let img = lcg();
    let failed: Vec<String> = SOBEL
        .iter()
        .filter_map(|&(dx, dy, k, scale, delta, want)| {
            let got = sobel_ex(&img, dx, dy, k, scale, delta, BorderMode::Reflect101).unwrap();
            let bad = got
                .as_raw()
                .iter()
                .zip(want)
                .filter(|(g, w)| g != w)
                .count();
            (bad > 0).then(|| {
                format!("dx={dx} dy={dy} k={k} scale={scale} delta={delta}: {bad} pixels differ")
            })
        })
        .collect();
    assert!(failed.is_empty(), "{failed:#?}");
}

#[test]
fn scharr_ex_matches_opencv() {
    let img = lcg();
    for &(dx, dy, scale, delta, want) in SCHARR {
        let got = scharr_ex(&img, dx, dy, scale, delta, BorderMode::Reflect101).unwrap();
        assert_eq!(
            got.as_raw(),
            want,
            "dx={dx} dy={dy} scale={scale} delta={delta}"
        );
    }
}

/// OpenCV raises for these. `(2, 0)` used to give the first derivative and
/// `(0, 0)` an image that is white nearly everywhere.
#[test]
fn scharr_ex_rejects_orders_opencv_rejects() {
    let img = lcg();
    for (dx, dy) in [(2, 0), (0, 2), (1, 1), (0, 0), (-1, 0), (1, -1)] {
        assert!(
            scharr_ex(&img, dx, dy, 1.0, 0.0, BorderMode::Reflect101).is_err(),
            "dx={dx} dy={dy} must be rejected"
        );
    }
}

/// OpenCV raises for these; `sobel_ex` used to return an image for each.
#[test]
fn sobel_ex_rejects_orders_opencv_rejects() {
    let img = lcg();
    for (dx, dy, k) in [(0, 0, 3), (-1, 1, 3), (1, -1, 5), (3, 0, 3), (0, 5, 5)] {
        assert!(
            sobel_ex(&img, dx, dy, k, 1.0, 0.0, BorderMode::Reflect101).is_err(),
            "dx={dx} dy={dy} ksize={k} must be rejected"
        );
    }
}

/// The GPU runner takes a separate path for 3x3 first derivatives; it must
/// apply the same transform. Only interior pixels are compared, because the
/// GPU kernel does not implement the border modes. Skips without an adapter.
#[test]
fn gpu_runner_matches_opencv_inside_the_border() {
    let gpu = match GpuContext::global() {
        Ok(g) => g,
        Err(_) => match pollster::block_on(GpuContext::init_global()) {
            Ok(g) => g,
            Err(e) => {
                println!("skipping, no adapter: {e}");
                return;
            }
        },
    };
    let runner = RuntimeRunner::Sync(gpu.device_id());
    let img = lcg();
    for &(dx, dy, k, scale, delta, want) in SOBEL.iter().filter(|c| c.2 == 3 && c.0 + c.1 == 1) {
        let got = sobel_ex_ctx(
            &img,
            dx,
            dy,
            k,
            scale,
            delta,
            BorderMode::Reflect101,
            &runner,
        )
        .unwrap();
        for y in 1..H - 1 {
            for x in 1..W - 1 {
                assert_eq!(
                    got.get_pixel(x, y)[0],
                    want[(y * W + x) as usize],
                    "dx={dx} dy={dy} scale={scale} delta={delta} at ({x}, {y})"
                );
            }
        }
    }
}

const SOBEL: &[(i32, i32, usize, f32, f32, &[u8])] = &[
    (
        1,
        0,
        3,
        0.25,
        128.0,
        &[
            128, 214, 207, 59, 158, 182, 0, 0, 128, 128, 194, 187, 78, 168, 163, 38, 45, 128, 128,
            176, 93, 69, 177, 114, 106, 158, 128, 128, 190, 0, 36, 210, 78, 109, 219, 128, 128,
            228, 0, 59, 255, 101, 46, 223, 128, 128, 217, 32, 143, 255, 84, 32, 177, 128, 128, 178,
            30, 200, 226, 40, 56, 140, 128,
        ],
    ),
    (
        0,
        1,
        3,
        0.25,
        128.0,
        &[
            128, 128, 128, 128, 128, 128, 128, 128, 128, 102, 82, 42, 42, 70, 61, 80, 184, 250,
            240, 243, 171, 68, 40, 10, 10, 86, 134, 158, 169, 144, 105, 134, 160, 128, 116, 128, 0,
            0, 53, 124, 174, 227, 218, 172, 163, 186, 147, 106, 161, 186, 108, 87, 74, 38, 128,
            128, 128, 128, 128, 128, 128, 128, 128,
        ],
    ),
    (
        1,
        1,
        5,
        0.125,
        100.0,
        &[
            100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 5, 0, 62, 90, 95, 255, 255, 100, 100,
            0, 0, 0, 80, 72, 216, 255, 100, 100, 101, 19, 84, 178, 102, 66, 135, 100, 100, 151,
            216, 255, 205, 92, 6, 20, 100, 100, 70, 184, 240, 99, 24, 39, 23, 100, 100, 100, 100,
            100, 100, 100, 100, 100, 100,
        ],
    ),
    (
        1,
        0,
        3,
        1.0,
        0.0,
        &[
            0, 255, 255, 0, 120, 218, 0, 0, 0, 0, 255, 237, 0, 158, 141, 0, 0, 0, 0, 192, 0, 0,
            197, 0, 0, 122, 0, 0, 247, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0,
            255, 0, 60, 255, 0, 0, 197, 0, 0, 202, 0, 255, 255, 0, 0, 50, 0,
        ],
    ),
    (
        2,
        0,
        3,
        1.0,
        0.0,
        &[
            0, 255, 0, 72, 255, 0, 0, 255, 168, 0, 255, 0, 255, 66, 0, 0, 255, 0, 0, 255, 0, 255,
            0, 34, 0, 255, 0, 218, 29, 0, 255, 0, 0, 255, 157, 0, 255, 0, 0, 255, 0, 0, 184, 255,
            0, 255, 0, 0, 255, 0, 0, 2, 255, 0, 255, 0, 0, 255, 0, 54, 14, 255, 0,
        ],
    ),
    (
        0,
        2,
        3,
        0.5,
        64.0,
        &[
            130, 0, 0, 14, 142, 137, 103, 103, 116, 0, 60, 94, 0, 0, 0, 0, 138, 255, 255, 255, 255,
            240, 196, 171, 58, 0, 0, 0, 0, 0, 0, 121, 255, 255, 255, 255, 220, 166, 162, 203, 88,
            4, 0, 0, 0, 255, 255, 72, 0, 62, 0, 0, 84, 155, 0, 0, 99, 62, 0, 255, 255, 151, 154,
        ],
    ),
    (
        2,
        0,
        5,
        0.125,
        128.0,
        &[
            255, 255, 0, 59, 255, 0, 0, 255, 255, 255, 209, 0, 126, 255, 0, 0, 255, 255, 255, 51,
            0, 255, 238, 0, 183, 205, 59, 255, 0, 0, 255, 214, 0, 255, 199, 0, 255, 0, 0, 255, 162,
            0, 255, 255, 0, 255, 0, 0, 255, 10, 0, 255, 255, 0, 255, 0, 76, 255, 0, 0, 255, 255, 4,
        ],
    ),
    (
        0,
        3,
        5,
        0.25,
        128.0,
        &[
            128, 128, 128, 128, 128, 128, 128, 128, 128, 255, 255, 255, 255, 255, 166, 0, 0, 0, 0,
            0, 0, 118, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 14, 194, 255, 255, 255, 255, 255,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 60, 255, 255, 255, 255, 128, 128, 128, 128, 128, 128, 128,
            128, 128,
        ],
    ),
    (
        1,
        2,
        7,
        0.0625,
        128.0,
        &[
            128, 0, 0, 0, 66, 255, 255, 255, 128, 128, 0, 0, 0, 32, 148, 255, 255, 128, 128, 247,
            234, 218, 231, 81, 0, 0, 128, 128, 255, 255, 255, 255, 106, 0, 0, 128, 128, 179, 255,
            255, 87, 0, 6, 3, 128, 128, 19, 0, 0, 0, 131, 255, 255, 128, 128, 105, 0, 0, 67, 255,
            255, 255, 128,
        ],
    ),
    (
        1,
        0,
        3,
        -1.0,
        0.0,
        &[
            0, 0, 0, 255, 0, 0, 255, 255, 0, 0, 0, 0, 199, 0, 0, 255, 255, 0, 0, 0, 139, 237, 0,
            54, 89, 0, 0, 0, 0, 255, 255, 0, 198, 76, 0, 0, 0, 0, 255, 255, 0, 109, 255, 0, 0, 0,
            0, 255, 0, 0, 174, 255, 0, 0, 0, 0, 255, 0, 0, 255, 255, 0, 0,
        ],
    ),
];
const SCHARR: &[(i32, i32, f32, f32, &[u8])] = &[
    (
        1,
        0,
        0.0625,
        128.0,
        &[
            128, 233, 202, 45, 156, 185, 1, 0, 128, 128, 180, 197, 87, 167, 165, 27, 30, 128, 128,
            184, 97, 72, 180, 115, 120, 178, 128, 128, 179, 0, 27, 200, 72, 109, 209, 128, 128,
            235, 0, 60, 255, 98, 49, 239, 128, 128, 226, 50, 134, 255, 106, 14, 168, 128, 128, 159,
            11, 223, 217, 7, 81, 140, 128,
        ],
    ),
    (
        0,
        1,
        0.0625,
        128.0,
        &[
            128, 128, 128, 128, 128, 128, 128, 128, 128, 112, 78, 46, 28, 87, 52, 75, 183, 255,
            222, 255, 173, 55, 46, 12, 0, 98, 135, 144, 180, 145, 96, 133, 171, 123, 112, 135, 0,
            0, 51, 130, 169, 232, 231, 153, 180, 186, 156, 89, 164, 205, 92, 86, 90, 12, 128, 128,
            128, 128, 128, 128, 128, 128, 128,
        ],
    ),
    (
        1,
        0,
        1.0,
        0.0,
        &[
            0, 255, 255, 0, 255, 255, 0, 0, 0, 0, 255, 255, 0, 255, 255, 0, 0, 0, 0, 255, 0, 0,
            255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0,
            255, 0, 100, 255, 0, 0, 255, 0, 0, 255, 0, 255, 255, 0, 0, 194, 0,
        ],
    ),
];
