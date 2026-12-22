//! GPU `remap` and `undistort` against OpenCV 4.13.
//!
//! Both kernels take f32 tensors, but their shaders declared the image and the
//! output `array<u32>` and read four packed bytes per word: every sample was a
//! byte of some f32's bit pattern. The CPU backend implements neither operation,
//! so no CPU/GPU parity test could see it. The references are `cv2` outputs.
//!
//! Every test returns early when there is no GPU adapter.

use cv_core::{CameraIntrinsics, CpuTensor, Distortion, Tensor, TensorShape, storage::Storage};
use cv_hal::context::{BorderMode, ComputeContext, Interpolation};
use cv_hal::gpu::GpuContext;
use cv_hal::storage::GpuStorage;
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};

fn gpu() -> Option<&'static GpuContext> {
    pollster::block_on(GpuContext::init_global()).ok()
}

fn tensor(data: Vec<f32>, h: usize, w: usize) -> CpuTensor<f32> {
    CpuTensor::from_vec(data, TensorShape::new(1, h, w)).unwrap()
}

fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol,
            "{label} [{i}]: got {g}, cv2 gives {w}"
        );
    }
}

const H: usize = 5;
const W: usize = 7;

/// Fractional and negative values, which an 8-bit image cannot hold.
fn image() -> CpuTensor<f32> {
    let data = (0..H * W)
        .map(|i| {
            let (x, y) = (i % W, i / W);
            ((x * 37 + y * 61 + x * y * 13) % 97) as f32 - 20.5
        })
        .collect();
    tensor(data, H, W)
}

fn remap(
    g: &GpuContext,
    mx: &[f32],
    my: &[f32],
    w: usize,
    interpolation: Interpolation,
    border: BorderMode<f32>,
) -> cv_hal::Result<Vec<f32>> {
    let map = |m: &[f32]| tensor(m.to_vec(), m.len() / w, w).to_gpu_ctx(g).unwrap();
    let out = g.remap(
        &image().to_gpu_ctx(g).unwrap(),
        &map(mx),
        &map(my),
        interpolation,
        border,
    )?;
    Ok(out.to_cpu_ctx(g)?.storage.as_slice().unwrap().to_vec())
}

/// `cv2.remap(img, mx, my, interp, borderMode=b, borderValue=7.5)`. The map
/// coordinates are multiples of 1/32, the grid `cv2.remap` rounds to, so its
/// quantisation does not enter.
#[test]
fn remap_matches_cv2_for_every_mode_and_border() {
    let Some(g) = gpu() else { return };
    #[rustfmt::skip]
    let mx: &[f32] = &[-9.0, -2.5, -0.25, 0.0, 1.75, 3.5, 5.96875, 6.25, 7.0, 15.5, -6.9375, -3.3125, 10.21875, 4.96875, -6.75, 1.40625, 2.5, -5.15625, 8.625, -6.28125, 0.375, 3.40625, 1.34375, 5.09375, 8.71875, 13.9375, -2.1875, 6.5625, 7.71875, -1.96875];
    #[rustfmt::skip]
    let my: &[f32] = &[-6.5, -1.0, -0.5, 0.0, 2.25, 3.5, 4.0, 4.75, 11.0, 2.0, -6.96875, 10.53125, -1.625, -1.34375, 9.0625, 3.53125, 1.46875, 6.90625, -6.46875, 5.71875, -0.25, -5.375, 4.875, 9.78125, -3.28125, 4.34375, -1.625, 6.34375, 6.0, -3.0625];
    #[rustfmt::skip]
    let cases: &[(Interpolation, BorderMode<f32>, &[f32])] = &[
        (Interpolation::Nearest, BorderMode::Constant(7.5), &[7.5, 7.5, -20.5, -20.5, 33.5, -2.5, -18.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 21.5, 43.5, 7.5, 7.5, 7.5, -20.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5]),
        (Interpolation::Nearest, BorderMode::Replicate, &[-20.5, -20.5, -20.5, -20.5, 33.5, -2.5, -18.5, -18.5, -18.5, -5.5, -20.5, 29.5, 7.5, 67.5, 29.5, 21.5, 43.5, 29.5, 7.5, 29.5, -20.5, -6.5, 21.5, -10.5, 7.5, -18.5, -20.5, -18.5, -18.5, -20.5]),
        (Interpolation::Nearest, BorderMode::Reflect, &[-10.5, 16.5, -20.5, -20.5, 33.5, -2.5, -18.5, -18.5, 49.5, 33.5, 36.5, 43.5, -3.5, 67.5, 7.5, 21.5, 43.5, 62.5, -2.5, 57.5, -20.5, 5.5, 21.5, 67.5, 62.5, 29.5, -6.5, 36.5, 57.5, 67.5]),
        (Interpolation::Nearest, BorderMode::Wrap, &[-10.5, -10.5, -20.5, -20.5, 33.5, -2.5, -18.5, 7.5, 40.5, 33.5, 65.5, 46.5, 2.5, -10.5, 29.5, 21.5, 43.5, 33.5, 13.5, -6.5, -20.5, -6.5, 16.5, 67.5, 33.5, 29.5, 57.5, 40.5, -6.5, 28.5]),
        (Interpolation::Nearest, BorderMode::Reflect101, &[-0.5, 43.5, -20.5, -20.5, 33.5, -2.5, -18.5, 36.5, 57.5, 62.5, -0.5, 2.5, 33.5, -0.5, -0.5, 21.5, 43.5, -0.5, -0.5, -5.5, -20.5, 2.5, 44.5, 28.5, 2.5, 13.5, 33.5, 28.5, 62.5, 23.5]),
        (Interpolation::Linear, BorderMode::Constant(7.5), &[7.5, 7.5, -3.0, -20.5, 38.6875, -3.25, -18.25, 2.625, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 26.55566, 18.35938, 7.5, 7.5, 7.5, -3.09375, 7.5, 8.90625, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5]),
        (Interpolation::Linear, BorderMode::Replicate, &[-20.5, -20.5, -20.5, -20.5, 38.6875, -3.25, -18.25, -18.5, -18.5, -5.5, -20.5, 29.5, 7.5, 66.34375, 29.5, 26.55566, 18.35938, 29.5, 7.5, 29.5, -6.625, 8.53125, 18.75, -11.25, 7.5, -18.5, -20.5, -18.5, -18.5, -20.5]),
        (Interpolation::Linear, BorderMode::Reflect, &[23.5, 35.0, -20.5, -20.5, 38.6875, -3.25, -18.25, -18.5, 49.5, 50.5, 36.06836, 31.5957, 6.72266, 43.87109, 22.5, 26.55566, 18.35938, 51.20508, 1.76562, 33.49707, -6.625, 2.25, 18.75, 61.875, 38.85742, 29.5, 10.58594, 22.0625, 51.59375, 64.25781]),
        (Interpolation::Linear, BorderMode::Wrap, &[23.5, -6.5, 2.0, -20.5, 38.6875, -3.25, -18.25, -1.25, 40.5, 50.5, 63.08789, 25.2793, 0.09766, 12.22266, 25.07812, 26.55566, 18.35938, 38.51953, 23.47266, 6.54297, 1.65625, 6.17578, 27.91016, 45.87891, 39.23047, 10.94531, 23.65625, 29.20508, 6.71875, 25.78906]),
        (Interpolation::Linear, BorderMode::Reflect101, &[-2.0, 20.0, 8.75, -20.5, 38.6875, -3.25, -18.25, 27.1875, 57.5, 31.0, 3.36719, 6.83594, 37.79688, 10.79785, 12.5, 26.55566, 18.35938, 8.80078, 19.43359, 14.84668, 0.75, 5.64062, 34.96484, 20.69141, -1.53418, 17.7168, 29.96094, 16.28906, 52.9375, 23.50586]),
        (Interpolation::Cubic, BorderMode::Constant(7.5), &[7.5, 7.5, -10.53296, -20.5, 44.7943, -12.86816, -18.88432, 1.3055, 7.5, 7.5, 7.5, 7.5, 7.5, 0.78795, 7.5, 24.78016, 13.30869, 7.5, 7.5, 7.5, -11.96716, 7.5, 8.46075, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5]),
        (Interpolation::Cubic, BorderMode::Replicate, &[-20.5, -20.5, -30.95166, -20.5, 44.7943, -12.30566, -18.31244, -21.22914, -18.5, -5.5, -20.5, 29.5, 7.5, 67.95226, 29.5, 23.73149, 13.30869, 29.5, 7.5, 29.5, -12.75668, -1.05123, 18.2827, -11.57391, 7.5, -24.60669, -20.5, -19.146, -18.5, -20.5]),
        (Interpolation::Cubic, BorderMode::Reflect, &[26.21875, 44.09375, -39.35547, -20.5, 44.7943, -12.30566, -18.31244, -27.10229, 49.5, 59.59375, 37.31865, 36.90039, 2.56596, 43.875, 21.7738, 23.73149, 13.30869, 59.24387, -3.87065, 46.05272, -13.80692, 4.82958, 16.98546, 73.30619, 48.74952, 23.66409, 1.04963, 19.88406, 60.33983, 68.75018]),
        (Interpolation::Cubic, BorderMode::Wrap, &[18.90625, -6.5, -10.86279, -20.5, 44.7943, -12.4375, -19.36823, -15.03006, 40.5, 59.59375, 66.17575, 24.3602, -3.53515, 4.31038, 29.15921, 21.60542, 13.30869, 42.44244, 18.70978, -6.7773, -6.89269, -0.61694, 36.20016, 54.6524, 46.02254, 3.82772, 22.51498, 37.12464, -0.15272, 24.07886]),
        (Interpolation::Cubic, BorderMode::Reflect101, &[-2.0, 20.0, 4.99231, -20.5, 44.7943, -10.5625, -18.4884, 30.80695, 57.5, 31.0, -0.67708, 1.56089, 43.07002, 0.42739, 5.94428, 22.0026, 13.30869, 0.75014, 21.43618, 7.77226, -8.83361, -1.51139, 32.39697, 13.853, -7.44249, 15.93876, 29.2522, 5.27928, 62.00417, 23.45983]),
    ];
    for (interpolation, border, want) in cases {
        let got = remap(g, mx, my, 10, *interpolation, *border).unwrap();
        assert_close(&format!("{interpolation:?} {border:?}"), &got, want, 2e-3);
    }
}

/// A coordinate that is not finite, or far outside i32, samples the constant
/// border, as in `cv2.remap`.
#[test]
fn remap_of_a_non_finite_coordinate_is_the_border() {
    let Some(g) = gpu() else { return };
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    let mx = [nan, inf, -inf, 1.0, 1.0, 1e30, 1.0];
    let my = [1.0, 1.0, 1.0, nan, inf, 1.0, 1.0];
    for interpolation in [
        Interpolation::Nearest,
        Interpolation::Linear,
        Interpolation::Cubic,
    ] {
        let got = remap(g, &mx, &my, 7, interpolation, BorderMode::Constant(7.5)).unwrap();
        let mut want = [7.5f32; 7];
        want[6] = image().storage.as_slice().unwrap()[W + 1];
        assert_eq!(got, want, "{interpolation:?}");
    }
}

/// Lanczos has no kernel here. It used to run as bilinear without saying so.
#[test]
fn remap_declines_lanczos() {
    let Some(g) = gpu() else { return };
    let r = remap(
        g,
        &[1.0],
        &[1.0],
        1,
        Interpolation::Lanczos,
        BorderMode::Replicate,
    );
    assert!(matches!(r, Err(cv_hal::Error::NotSupported(_))), "{r:?}");
}

/// Maps from `cv2.initUndistortRectifyMap(K, D, R, N, (9, 6), CV_32FC1)` with
/// all five distortion coefficients and a rotation. On the ramp
/// `3x + 5y - 40` a bilinear sample is `3 mx + 5 my - 40` exactly; on
/// `100y + x` a nearest sample names the pixel it took.
#[test]
fn undistort_matches_cv2_maps() {
    let Some(g) = gpu() else { return };
    #[rustfmt::skip]
    let linear: &[f32] = &[-20.0296, -10.7758, -0.5464, 10.5629, 22.3974, 34.7543, 47.3979, 60.0776, 72.5478, 0.219, 10.1097, 20.9158, 32.5151, 44.729, 57.3355, 70.0848, 82.7196, 94.9947, 21.6963, 32.2319, 43.5983, 55.6475, 68.1787, 80.9531, 93.7107, 106.1913, 118.1552, 44.0218, 55.1755, 67.0555, 79.4895, 92.2575, 105.1072, 117.7725, 129.9951, 141.5459, 66.7526, 78.4629, 90.7805, 103.512, 116.4212, 129.2467, 141.7212, 153.5932, 164.6492, 89.4225, 101.596, 114.2497, 127.1725, 140.117, 152.8174, 165.0103, 176.4562, 186.9622];
    #[rustfmt::skip]
    let nearest: &[f32] = &[301.0, 305.0, 209.0, 213.0, 218.0, 222.0, 127.0, 131.0, 235.0, 801.0, 705.0, 709.0, 613.0, 618.0, 623.0, 627.0, 631.0, 636.0, 1201.0, 1205.0, 1109.0, 1114.0, 1118.0, 1023.0, 1027.0, 1032.0, 1036.0, 1601.0, 1605.0, 1609.0, 1614.0, 1518.0, 1523.0, 1528.0, 1532.0, 1536.0, 2101.0, 2105.0, 2010.0, 2014.0, 2019.0, 2023.0, 2028.0, 1932.0, 1937.0, 2502.0, 2506.0, 2510.0, 2514.0, 2519.0, 2424.0, 2428.0, 2432.0, 2337.0];
    let (h, w) = (30usize, 40usize);
    let ramp = |f: fn(f32, f32) -> f32| {
        let data = (0..h * w)
            .map(|i| f((i % w) as f32, (i / w) as f32))
            .collect();
        tensor(data, h, w).to_gpu_ctx(g).unwrap()
    };
    let k = CameraIntrinsics::new(42.0, 40.0, 19.5, 14.5, w as u32, h as u32);
    let new_k = CameraIntrinsics::new(9.0, 8.5, 4.5, 3.0, 9, 6);
    let d = Distortion::new(-0.28, 0.09, 0.004, -0.006, -0.012);
    #[rustfmt::skip]
    let r = nalgebra::Matrix3::new(
        0.9983005382651491, -0.05026824436148817, -0.02948116192295254,
        0.04966843433742315, 0.9985504591085095, -0.020737098269863537,
        0.030480845296394242, 0.019237573209700987, 0.9993502058072629,
    );
    let run = |img: Tensor<f32, GpuStorage<f32>>, interpolation| {
        let out = g
            .undistort(
                &img,
                &k,
                &d,
                &r,
                &new_k,
                interpolation,
                BorderMode::Constant(0.0),
            )
            .unwrap();
        assert_eq!(out.shape, TensorShape::new(1, 6, 9));
        out.to_cpu_ctx(g)
            .unwrap()
            .storage
            .as_slice()
            .unwrap()
            .to_vec()
    };
    let got = run(ramp(|x, y| 3.0 * x + 5.0 * y - 40.0), Interpolation::Linear);
    assert_close("linear", &got, linear, 2e-3);
    let got = run(ramp(|x, y| 100.0 * y + x), Interpolation::Nearest);
    assert_close("nearest", &got, nearest, 0.0);
}
