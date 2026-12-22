//! `gaussian_blur_with_border` and `sobel_with_border` read outside the image
//! as OpenCV does, on the CPU and on the GPU.

use cv_core::storage::{CpuStorage, Storage};
use cv_core::{Tensor, TensorShape};
use cv_hal::context::{BorderMode, ComputeContext};
use cv_hal::cpu::CpuBackend;
use cv_hal::gpu::GpuContext;
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};

type CpuTensor = Tensor<f32, CpuStorage<f32>>;

const MODES: [BorderMode<f32>; 5] = [
    BorderMode::Constant(50.0),
    BorderMode::Replicate,
    BorderMode::Reflect,
    BorderMode::Reflect101,
    BorderMode::Wrap,
];

fn gpu() -> Option<GpuContext> {
    GpuContext::new()
        .inspect_err(|e| eprintln!("skipped, no GPU: {e}"))
        .ok()
}

fn tensor(data: &[f32], c: usize, h: usize, w: usize) -> CpuTensor {
    Tensor::from_vec(data.to_vec(), TensorShape::new(c, h, w)).unwrap()
}

fn assert_close(got: &CpuTensor, expected: &[f32], tolerance: f32, what: &str) {
    let got = got.storage.as_slice().unwrap();
    assert_eq!(got.len(), expected.len(), "{what}");
    for (i, (g, e)) in got.iter().zip(expected).enumerate() {
        assert!((g - e).abs() <= tolerance, "{what}: [{i}] is {g}, not {e}");
    }
}

/// `cv2.copyMakeBorder`, then the filter, then a crop, with OpenCV 5.1.0:
/// `GaussianBlur((7, 7), 1.5)`, `Sobel` d/dx and d/dy with `ksize` 3, and both
/// with `ksize` 5. The blur's window is wider than the image is high.
const IMAGE: [f32; 15] = [
    10., 200., 30., 90., 250., 60., 0., 140., 20., 170., 220., 80., 5., 110., 40.,
];

type Expected = (
    BorderMode<f32>,
    [f32; 15],
    [f32; 15],
    [f32; 15],
    [f32; 15],
    [f32; 15],
);

#[rustfmt::skip]
const OPENCV: [Expected; 5] = [
    (BorderMode::Constant(50.),
      [61.3658, 67.2727, 71.9553, 76.1369, 76.0012, 65.5221, 70.0243, 72.8753, 75.8285, 74.9538, 65.9540, 67.6152, 67.4217, 67.9784, 66.4871],
      [250., 120., -200., 470., -50., 80., -35., -40., 315., -40., 10., -350., 80., 100., -90.],
      [-30., 0., 100., 150., 210., 300., -55., -150., -195., -400., 30., 0., -100., -150., -210.],
      [1655., 630., 600., 2220., -555., 1120., -380., 500., 1980., -720., 330., -1620., -100., 970., -630.],
      [995., 880., 950., 1390., 1515., 1510., 80., -1100., -1880., -2410., -240., -840., -1500., -2330., -2720.],
    ),
    (BorderMode::Replicate,
      [71.5095, 83.4333, 98.0349, 122.7968, 155.6120, 94.2436, 89.4028, 90.0805, 102.5596, 122.7826, 122.8662, 99.6211, 84.1717, 82.7087, 89.1929],
      [510., 140., -310., 690., 630., -70., -35., -40., 315., 390., -480., -565., 110., 135., -60.],
      [-50., -240., -50., -110., -310., 510., -55., -150., -195., -610., 560., 185., -100., -85., -300.],
      [3745., 1260., 700., 6340., 7155., -715., -1380., 400., 3980., 4155., -5205., -5340., -700., 1740., 705.],
      [1525., -910., -1450., -2310., -4355., 5415., 750., -1650., -3450., -6765., 5695., 1910., -750., -2290., -4665.],
    ),
    (BorderMode::Reflect,
      [80.2627, 83.8399, 93.3003, 110.6232, 126.5808, 88.4377, 86.3619, 88.6911, 99.3258, 110.8302, 98.4451, 90.2373, 84.6859, 88.2649, 95.1135],
      [510., 140., -310., 690., 630., -70., -35., -40., 315., 390., -480., -565., 110., 135., -60.],
      [-50., -240., -50., -110., -310., 510., -55., -150., -195., -610., 560., 185., -100., -85., -300.],
      [1845., 1260., 830., 6080., 4665., -605., -1380., 400., 3980., 2805., -3240., -4680., -430., 1940., 930.],
      [1085., -330., -1000., -1730., -3065., 4425., 750., -1650., -3450., -6075., 3340., 1080., -650., -1720., -3010.],
    ),
    (BorderMode::Reflect101,
      [75.5682, 78.1082, 82.1165, 89.1247, 92.7280, 76.3177, 78.3888, 81.6943, 88.0827, 91.3709, 75.6031, 77.5250, 80.5716, 86.7248, 89.7190],
      [0., 200., -180., 500., 0., 0., -35., -40., 315., 0., 0., -270., 100., 130., 0.],
      [0., 0., 0., 0., 0., 180., -55., -150., -195., -380., 0., 0., 0., 0., 0.],
      [0., 220., 1080., 2820., 0., 0., -440., 800., 2360., 0., 0., -1100., 520., 1900., 0.],
      [0., 0., 0., 0., 0., 500., -160., -1100., -1840., -2300., 0., 0., 0., 0., 0.],
    ),
    (BorderMode::Wrap,
      [99.4058, 92.7160, 89.2195, 94.1861, 101.1444, 98.7492, 92.0530, 88.6911, 93.6347, 100.5186, 99.1602, 92.3898, 88.7666, 93.6733, 100.6916],
      [-230., -95., -170., 505., -10., -350., -35., -40., 315., 110., -140., -330., -30., 320., 180.],
      [-270., -185., 100., 85., 10., 90., -55., -150., -195., -190., 180., 240., 50., 110., 180.],
      [-2185., -2470., 270., 3150., 1235., -2245., -2340., 400., 3020., 1165., -2050., -2710., 130., 3110., 1520.],
      [-715., -540., 100., 280., -165., -65., -170., -550., -730., -485., 780., 710., 450., 450., 650.],
    ),
];

#[test]
fn cpu_matches_opencv() {
    let cpu = CpuBackend::new().unwrap();
    let image = tensor(&IMAGE, 1, 3, 5);
    for (mode, blur, dx3, dy3, dx5, dy5) in &OPENCV {
        let got = cpu
            .gaussian_blur_with_border(&image, 1.5, 7, *mode)
            .unwrap();
        assert_close(&got, blur, 1e-3, &format!("blur, {mode:?}"));
        for (ksize, dx, dy) in [(3, dx3, dy3), (5, dx5, dy5)] {
            let (gx, gy) = cpu.sobel_with_border(&image, 1, 1, ksize, *mode).unwrap();
            assert_close(&gx, dx, 0.0, &format!("dx, ksize {ksize}, {mode:?}"));
            assert_close(&gy, dy, 0.0, &format!("dy, ksize {ksize}, {mode:?}"));
        }
    }
}

#[test]
fn gpu_matches_opencv() {
    let Some(gpu) = gpu() else { return };
    let image = tensor(&IMAGE, 1, 3, 5).to_gpu_ctx(&gpu).unwrap();
    for (mode, blur, dx3, dy3, ..) in &OPENCV {
        let got = gpu
            .gaussian_blur_with_border(&image, 1.5, 7, *mode)
            .unwrap();
        let got = got.to_cpu_ctx(&gpu).unwrap();
        assert_close(&got, blur, 1e-3, &format!("blur, {mode:?}"));
        let (gx, gy) = gpu.sobel_with_border(&image, 1, 1, 3, *mode).unwrap();
        let (gx, gy) = (gx.to_cpu_ctx(&gpu).unwrap(), gy.to_cpu_ctx(&gpu).unwrap());
        assert_close(&gx, dx3, 0.0, &format!("dx, {mode:?}"));
        assert_close(&gy, dy3, 0.0, &format!("dy, {mode:?}"));
    }
}

/// Planes, images narrower than the window, and sizes around a workgroup.
#[test]
fn gpu_matches_cpu_at_odd_sizes() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuBackend::new().unwrap();
    for (c, h, w) in [
        (1, 1, 1),
        (1, 1, 9),
        (1, 9, 1),
        (2, 2, 2),
        (3, 23, 37),
        (1, 0, 4),
    ] {
        let data: Vec<f32> = (0..c * h * w).map(|i| (i * 7919 % 256) as f32).collect();
        let image = tensor(&data, c, h, w);
        let on_gpu = image.to_gpu_ctx(&gpu).unwrap();
        for mode in MODES {
            let what = format!("{c} x {h} x {w}, {mode:?}");
            let expected = cpu
                .gaussian_blur_with_border(&image, 2.0, 13, mode)
                .unwrap();
            let got = gpu
                .gaussian_blur_with_border(&on_gpu, 2.0, 13, mode)
                .unwrap();
            let expected = expected.storage.as_slice().unwrap();
            assert_close(&got.to_cpu_ctx(&gpu).unwrap(), expected, 1e-3, &what);
            let (gx, gy) = cpu.sobel_with_border(&image, 1, 1, 3, mode).unwrap();
            let (hx, hy) = gpu.sobel_with_border(&on_gpu, 1, 1, 3, mode).unwrap();
            for (got, expected) in [(hx, gx), (hy, gy)] {
                let expected = expected.storage.as_slice().unwrap();
                assert_close(&got.to_cpu_ctx(&gpu).unwrap(), expected, 0.0, &what);
            }
        }
    }
}

/// The functions without a border argument keep repeating the edge pixel.
#[test]
fn default_border_is_replicate() {
    let cpu = CpuBackend::new().unwrap();
    let image = tensor(&IMAGE, 1, 3, 5);
    let (_, blur, dx, dy, ..) = &OPENCV[1];
    assert_close(
        &cpu.gaussian_blur(&image, 1.5, 7).unwrap(),
        blur,
        1e-3,
        "blur",
    );
    let (gx, gy) = cpu.sobel(&image, 1, 1, 3).unwrap();
    assert_close(&gx, dx, 0.0, "dx");
    assert_close(&gy, dy, 0.0, "dy");
}
