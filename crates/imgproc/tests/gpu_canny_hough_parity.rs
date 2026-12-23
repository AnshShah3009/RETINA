//! GPU `canny` / `hough_lines` / `hough_circles` must return exactly what the
//! CPU paths return (which match OpenCV 4.13 - see canny_opencv_parity.rs and
//! hough_opencv_parity.rs - and 5.1 for the circles).
//!
//! The `*_ctx` entry points try the GPU first on a GPU runner/group and fall
//! back to the CPU on error, so a GPU-runner result that equals the CPU result
//! could also mean the GPU path silently failed. Each test therefore also
//! calls the GPU kernel directly. Tests skip when no adapter is available.

use cv_hal::context::ComputeContext;
use cv_hal::gpu::GpuContext;
use cv_imgproc::hough::{
    HoughCirclesParams, hough_circles, hough_circles_ctx, hough_circles_gpu,
    hough_circles_with_params_ctx, hough_lines, hough_lines_ctx,
};
use cv_imgproc::{CannyOptions, canny_with_options_ctx};
use cv_runtime::orchestrator::{ResourceGroup, RuntimeRunner};
use image::GrayImage;
use std::sync::{Arc, OnceLock};

fn gpu() -> Option<&'static GpuContext> {
    if let Ok(ctx) = GpuContext::global() {
        return Some(ctx);
    }
    match pollster::block_on(GpuContext::init_global()) {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            println!("Skipping GPU canny/hough parity test (no adapter): {e}");
            None
        }
    }
}

fn gpu_runner(gpu: &GpuContext) -> RuntimeRunner {
    RuntimeRunner::Sync(gpu.device_id())
}

fn cpu_runner() -> RuntimeRunner {
    RuntimeRunner::Sync(cv_runtime::registry().unwrap().default_cpu().id())
}

fn gpu_group(gpu: &GpuContext) -> Arc<ResourceGroup> {
    static GROUP: OnceLock<Arc<ResourceGroup>> = OnceLock::new();
    GROUP
        .get_or_init(|| {
            cv_runtime::scheduler()
                .unwrap()
                .create_group_with_device(
                    "gpu_canny_hough_parity",
                    1,
                    None,
                    cv_runtime::GroupPolicy::default(),
                    gpu.device_id(),
                )
                .unwrap()
        })
        .clone()
}

// ---- fixtures (same images as the OpenCV parity tests) ----------------------

fn rand_img(w: u32, h: u32, seed: u32) -> GrayImage {
    let mut s = seed;
    GrayImage::from_fn(w, h, |_, _| {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        image::Luma([(s >> 24) as u8])
    })
}

fn vstep() -> GrayImage {
    GrayImage::from_fn(32, 24, |x, _| image::Luma([if x < 16 { 50 } else { 200 }]))
}

fn rect() -> GrayImage {
    GrayImage::from_fn(40, 30, |x, y| {
        image::Luma([if (8..30).contains(&x) && (6..22).contains(&y) {
            180
        } else {
            30
        }])
    })
}

fn disc() -> GrayImage {
    GrayImage::from_fn(40, 40, |x, y| {
        let (dx, dy) = (x as i32 - 20, y as i32 - 20);
        image::Luma([if dx * dx + dy * dy <= 121 { 220 } else { 40 }])
    })
}

fn diag() -> GrayImage {
    GrayImage::from_fn(32, 32, |x, y| {
        image::Luma([if x + y < 30 { 60 } else { 190 }])
    })
}

/// Larger smooth-plus-noise scene: blobs, ramps and texture, so every NMS
/// branch, long hysteresis chains and many ties occur.
fn scene(w: u32, h: u32) -> GrayImage {
    let n = rand_img(w, h, 77);
    GrayImage::from_fn(w, h, |x, y| {
        let (xf, yf) = (x as f32, y as f32);
        let mut v = 0.25 * xf + 0.1 * yf;
        if ((xf - 150.0).powi(2) + (yf - 120.0).powi(2)) < 70.0f32.powi(2) {
            v += 90.0;
        }
        if (x / 40 + y / 40) % 2 == 0 {
            v += 35.0;
        }
        v += 30.0 * ((xf * 0.07).sin() * (yf * 0.05).cos());
        v += (n.get_pixel(x, y)[0] as f32 - 128.0) * 0.15;
        image::Luma([v.clamp(0.0, 255.0) as u8])
    })
}

fn hline() -> GrayImage {
    GrayImage::from_fn(100, 100, |_, y| {
        image::Luma([if y == 50 { 255 } else { 0 }])
    })
}

fn multi() -> GrayImage {
    let n = rand_img(80, 60, 9);
    GrayImage::from_fn(80, 60, |x, y| {
        let on = x == y || x == 20 || y == (x + 20) / 2 || n.get_pixel(x, y)[0] > 250;
        image::Luma([if on { 255 } else { 0 }])
    })
}

fn dashed() -> GrayImage {
    GrayImage::from_fn(120, 90, |x, y| {
        let on = (y == 30 && x % 12 < 8) || x + y == 100;
        image::Luma([if on { 255 } else { 0 }])
    })
}

fn theta(div: f64) -> f32 {
    (std::f64::consts::PI / div) as f32
}

// ---- canny -----------------------------------------------------------------

fn assert_same_mask(name: &str, gpu: &GrayImage, cpu: &GrayImage) {
    assert_eq!(gpu.dimensions(), cpu.dimensions(), "{name}: size");
    let w = gpu.width() as usize;
    let diffs: Vec<(usize, usize, u8, u8)> = gpu
        .as_raw()
        .iter()
        .zip(cpu.as_raw())
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, (a, b))| (i % w, i / w, *a, *b))
        .collect();
    let g = gpu.as_raw().iter().filter(|&&v| v != 0).count();
    let c = cpu.as_raw().iter().filter(|&&v| v != 0).count();
    assert!(
        diffs.is_empty(),
        "{name}: {} pixels differ (gpu {g} edge px, cpu {c}); first (x, y, gpu, cpu): {:?}",
        diffs.len(),
        &diffs[..diffs.len().min(8)]
    );
}

fn check_canny(gpu: &GpuContext, name: &str, img: &GrayImage, lo: f32, hi: f32, o: CannyOptions) {
    let cpu = canny_with_options_ctx(img, lo, hi, &o, &cpu_runner());
    let via_ctx = canny_with_options_ctx(img, lo, hi, &o, &gpu_runner(gpu));
    assert_same_mask(&format!("{name} (ctx)"), &via_ctx, &cpu);
    if o.blur_sigma.is_none() {
        // The kernel itself, so a silent CPU fallback cannot pass the test.
        let direct = cv_hal::gpu_kernels::canny::canny_u8(
            gpu,
            img.as_raw(),
            img.width() as usize,
            img.height() as usize,
            lo as f64,
            hi as f64,
            o.l2_gradient,
        )
        .expect("GPU canny kernel");
        let direct = GrayImage::from_raw(img.width(), img.height(), direct).unwrap();
        assert_same_mask(&format!("{name} (kernel)"), &direct, &cpu);
    }
}

const L1: CannyOptions = CannyOptions {
    l2_gradient: false,
    blur_sigma: None,
};
const L2: CannyOptions = CannyOptions {
    l2_gradient: true,
    blur_sigma: None,
};

#[test]
fn gpu_canny_matches_cpu_on_the_opencv_fixtures() {
    let Some(gpu) = gpu() else { return };
    check_canny(gpu, "vstep", &vstep(), 50.0, 150.0, L1);
    check_canny(gpu, "rect", &rect(), 50.0, 150.0, L1);
    check_canny(gpu, "disc", &disc(), 50.0, 150.0, L1);
    check_canny(gpu, "diag", &diag(), 50.0, 150.0, L1);
    check_canny(gpu, "noise", &rand_img(40, 30, 5), 300.0, 600.0, L1);
    check_canny(gpu, "rect swapped", &rect(), 150.0, 50.0, L1);
}

#[test]
fn gpu_canny_l2_matches_cpu_on_the_opencv_fixtures() {
    let Some(gpu) = gpu() else { return };
    check_canny(gpu, "disc L2", &disc(), 50.0, 150.0, L2);
    check_canny(gpu, "noise L2", &rand_img(40, 30, 5), 200.0, 400.0, L2);
}

#[test]
fn gpu_canny_matches_cpu_on_a_large_scene() {
    let Some(gpu) = gpu() else { return };
    let img = scene(641, 479);
    for &(lo, hi) in &[(10.0, 30.0), (40.0, 120.0), (100.0, 250.0), (0.0, 0.0)] {
        check_canny(gpu, &format!("scene L1 {lo}/{hi}"), &img, lo, hi, L1);
        check_canny(gpu, &format!("scene L2 {lo}/{hi}"), &img, lo, hi, L2);
    }
    check_canny(
        gpu,
        "noise 300x200",
        &rand_img(300, 200, 3),
        200.0,
        500.0,
        L1,
    );
}

#[test]
fn gpu_canny_with_pre_blur_matches_cpu() {
    let Some(gpu) = gpu() else { return };
    let blur = CannyOptions {
        l2_gradient: false,
        blur_sigma: Some(1.0),
    };
    check_canny(gpu, "vstep blur", &vstep(), 10.0, 30.0, blur);
    check_canny(gpu, "scene blur", &scene(200, 150), 20.0, 60.0, blur);
}

#[test]
fn gpu_canny_tiny_images_match_cpu() {
    let Some(gpu) = gpu() else { return };
    for (w, h) in [(1, 1), (1, 7), (5, 1), (2, 2), (3, 3)] {
        let img = rand_img(w, h, w * 31 + h);
        check_canny(gpu, &format!("{w}x{h}"), &img, 20.0, 60.0, L1);
    }
}

// ---- hough -----------------------------------------------------------------

type L = (f32, f32, u32);

fn lines(v: Vec<cv_imgproc::hough::Line>) -> Vec<L> {
    v.iter().map(|l| (l.rho, l.theta, l.score)).collect()
}

fn check_hough(gpu: &GpuContext, name: &str, img: &GrayImage, rho: f32, th: f32, thr: u32) {
    let cpu = lines(hough_lines_ctx(img, rho, th, thr, &cpu_group()).unwrap());
    let via_ctx = lines(hough_lines_ctx(img, rho, th, thr, &gpu_group(gpu)).unwrap());
    assert_eq!(via_ctx, cpu, "{name}: GPU hough_lines_ctx differs from CPU");
    let direct = lines(
        cv_imgproc::hough::hough_lines_gpu(gpu, img, rho, th, thr).expect("GPU hough kernel"),
    );
    assert_eq!(direct, cpu, "{name}: GPU hough kernel differs from CPU");
}

fn cpu_group() -> Arc<ResourceGroup> {
    static GROUP: OnceLock<Arc<ResourceGroup>> = OnceLock::new();
    GROUP
        .get_or_init(|| {
            let cpu = cv_runtime::registry().unwrap().default_cpu().id();
            cv_runtime::scheduler()
                .unwrap()
                .create_group_with_device(
                    "cpu_canny_hough_parity",
                    2,
                    None,
                    cv_runtime::GroupPolicy::default(),
                    cpu,
                )
                .unwrap()
        })
        .clone()
}

#[test]
fn gpu_hough_lines_match_cpu_on_the_opencv_fixtures() {
    let Some(gpu) = gpu() else { return };
    check_hough(gpu, "hline", &hline(), 1.0, theta(180.0), 50);
    check_hough(gpu, "multi", &multi(), 1.0, theta(180.0), 25);
    check_hough(gpu, "multi coarse", &multi(), 2.0, theta(90.0), 25);
    check_hough(gpu, "dashed", &dashed(), 1.0, theta(180.0), 40);
}

#[test]
fn gpu_hough_lines_match_cpu_on_canny_edges_of_a_scene() {
    let Some(gpu) = gpu() else { return };
    let img = scene(641, 479);
    let edges = canny_with_options_ctx(&img, 40.0, 120.0, &L1, &cpu_runner());
    for &(rho, div, thr) in &[
        (1.0f32, 180.0, 80u32),
        (1.0, 360.0, 60),
        (0.5, 720.0, 40),
        (3.0, 45.0, 100),
        (1.5, 101.0, 70),
    ] {
        check_hough(
            gpu,
            &format!("scene rho {rho} pi/{div} thr {thr}"),
            &edges,
            rho,
            theta(div),
            thr,
        );
    }
    // Default entry point too (whatever the default group is).
    let _ = hough_lines(&edges, 1.0, theta(180.0), 80).unwrap();
}

/// Four disks of `(x, y, radius, value)`, on both devices and by default.
///
/// The CPU path used to vote in an accumulator for every radius, so that no cell
/// had enough votes here and it found nothing. The GPU path had other edges and
/// no least distance between circles and found 5. OpenCV finds 3.
#[test]
fn hough_circles_match_opencv_on_every_path() {
    let shapes = [
        (30, 40, 14, 255),
        (88, 35, 22, 120),
        (60, 78, 11, 200),
        (120, 90, 19, 90),
    ];
    let img = GrayImage::from_fn(131, 101, |x, y| {
        let (x, y) = (x as i32, y as i32);
        let inside = |s: &&(i32, i32, i32, u8)| (x - s.0).pow(2) + (y - s.1).pow(2) <= s.2 * s.2;
        image::Luma([shapes.iter().find(inside).map_or(0, |s| s.3)])
    });
    // cv2.HoughCirclesWithAccumulator (5.1.0) of this image, HOUGH_GRADIENT:
    // dp=1, minDist=10, param1=100, param2=12, minRadius=5, maxRadius=30
    let plain = [
        (88.5, 35.5, 21.7, 59),
        (30.5, 40.5, 14.7, 39),
        (60.5, 78.5, 11.6, 33),
    ];
    // dp=1.5, minDist=20, param1=150, param2=15, minRadius=10, maxRadius=25
    let coarse = [
        (87.75, 35.25, 22.3, 111),
        (120.75, 90.75, 19.75, 53),
        (30.75, 39.75, 13.0, 43),
        (60.75, 78.75, 11.65, 37),
    ];
    let params = HoughCirclesParams {
        dp: 1.5,
        min_dist: 20.0,
        canny_threshold: 150,
        acc_threshold: 15,
        min_radius: 10,
        max_radius: 25,
    };
    let values = |circles: Vec<cv_core::HoughCircle>| -> Vec<_> {
        circles.iter().map(|c| (c.cx, c.cy, c.r, c.score)).collect()
    };
    assert_eq!(values(hough_circles(&img, 5.0, 30.0, 12)), plain);
    let mut groups = vec![cpu_group()];
    if let Some(gpu) = gpu() {
        groups.push(gpu_group(gpu));
        let found = hough_circles_gpu(gpu, &img, &params).expect("GPU circles kernel");
        assert_eq!(values(found), coarse);
    }
    for group in &groups {
        let found = hough_circles_ctx(&img, 5.0, 30.0, 12, group);
        assert_eq!(values(found), plain);
        let found = hough_circles_with_params_ctx(&img, &params, group).unwrap();
        assert_eq!(values(found), coarse);
        for (low, high) in [(f32::NAN, 9.0), (-1.0, 9.0), (1.0, f32::NAN)] {
            assert!(hough_circles_ctx(&img, low, high, 1, group).is_empty());
        }
        let bad = HoughCirclesParams { dp: -1.0, ..params };
        assert!(hough_circles_with_params_ctx(&img, &bad, group).is_err());
    }
}
