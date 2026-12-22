//! A GPU runner must honour the border the caller asks for.
//!
//! `gaussian_blur_ctx` passed no border to the GPU blur, which then
//! replicated the edge, and the GPU morphology always replicates it. On a GPU
//! runner `gaussian_blur_ctx(img, 2.0, BorderMode::Reflect101, gpu)`, the
//! default border, was up to 37 grey levels away from the CPU and OpenCV
//! along the image edge. Skipped without an adapter.

use cv_hal::context::{ComputeContext, MorphologyType};
use cv_hal::gpu::GpuContext;
use cv_imgproc::*;
use cv_runtime::orchestrator::RuntimeRunner;
use image::GrayImage;

const BORDERS: [BorderMode; 6] = [
    BorderMode::Constant(0),
    BorderMode::Constant(90),
    BorderMode::Replicate,
    BorderMode::Reflect,
    BorderMode::Reflect101,
    BorderMode::Wrap,
];

fn gpu() -> Option<&'static GpuContext> {
    pollster::block_on(GpuContext::init_global())
        .inspect_err(|e| println!("skipped, no adapter: {e}"))
        .ok()
}

fn image() -> GrayImage {
    let mut x = 1u32;
    GrayImage::from_fn(41, 29, |_, _| {
        x = x.wrapping_mul(1103515245).wrapping_add(12345);
        image::Luma([(x >> 24) as u8])
    })
}

fn max_difference(a: &GrayImage, b: &GrayImage) -> u8 {
    let pairs = a.as_raw().iter().zip(b.as_raw());
    pairs.map(|(a, b)| a.abs_diff(*b)).max().unwrap()
}

#[test]
fn gaussian_blur_borders_equal_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let gpu = RuntimeRunner::Sync(gpu.device_id());
    let cpu = RuntimeRunner::Sync(cv_runtime::registry().unwrap().default_cpu().id());
    let wrong: Vec<_> = BORDERS
        .into_iter()
        .map(|border| {
            let on_gpu = gaussian_blur_ctx(&image(), 2.0, border, &gpu);
            let on_cpu = gaussian_blur_ctx(&image(), 2.0, border, &cpu);
            (border, max_difference(&on_gpu, &on_cpu))
        })
        // The float sums differ in the last bit, which can move a rounding.
        .filter(|(_, difference)| *difference > 1)
        .collect();
    assert!(wrong.is_empty(), "{wrong:?}");
}

#[test]
fn sobel_borders_equal_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let gpu = RuntimeRunner::Sync(gpu.device_id());
    let cpu = RuntimeRunner::Sync(cv_runtime::registry().unwrap().default_cpu().id());
    for border in BORDERS {
        for (dx, dy) in [(1, 0), (0, 1)] {
            let sobel = |on| sobel_ex_ctx(&image(), dx, dy, 3, 0.5, 100.0, border, on).unwrap();
            assert_eq!(sobel(&gpu), sobel(&cpu), "{dx} {dy}, {border:?}");
        }
    }
}

#[test]
fn morphology_borders_equal_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let group = cv_runtime::scheduler()
        .unwrap()
        .create_group_with_device(
            "gpu_filter_borders",
            1,
            None,
            cv_runtime::GroupPolicy::default(),
            gpu.device_id(),
        )
        .unwrap();
    let kernel = create_morph_kernel(MorphShape::Cross, 5, 5);
    let mut wrong = Vec::new();
    for border in BORDERS {
        let mut want = GrayImage::new(0, 0);
        dilate_with_border_into(&image(), &mut want, &kernel, 1, border);
        let got = morphology_ctx(&image(), MorphologyType::Dilate, &kernel, 1, border, &group);
        if got != want {
            wrong.push((border, "dilate", max_difference(&got, &want)));
        }
        erode_with_border_into(&image(), &mut want, &kernel, 2, border);
        let got = morphology_ctx(&image(), MorphologyType::Erode, &kernel, 2, border, &group);
        if got != want {
            wrong.push((border, "erode", max_difference(&got, &want)));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}
