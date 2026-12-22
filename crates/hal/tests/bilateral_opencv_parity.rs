//! `bilateral_filter` on a float tensor must produce what `cv2.bilateralFilter`
//! does on a `CV_32FC1` image: the disc of offsets within the radius, a
//! reflect-101 (`BORDER_DEFAULT`) border, and OpenCV's radius rule (`d / 2`, or
//! `cvRound(1.5 * sigma_space)` for `d <= 0`, never below 1). OpenCV does not
//! round the mean of a float image, so neither does this.
//!
//! Reference values: OpenCV 4.13 with `cv2.ipp.setUseIPP(False)`,
//! `cv2.bilateralFilter(img, d, sigma_color, sigma_space)` on the 9x7 float32
//! image built by [`input`]. OpenCV reads the range weight from an
//! interpolated 4096-bin table; the direct formula is within 5e-5 of it here.

use cv_core::{CpuTensor, Tensor, TensorShape};
use cv_hal::context::ComputeContext;
use cv_hal::cpu::CpuBackend;
use cv_hal::gpu::GpuContext;
use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};

const W: usize = 9;
const H: usize = 7;

/// Worst accepted distance from OpenCV, in grey levels.
const TOL: f32 = 1e-3;

/// `(d, sigma_color, sigma_space, expected)`, `expected` row-major.
type Case = (i32, f32, f32, [f32; W * H]);

#[rustfmt::skip]
const CASES: [Case; 4] = [
    // disc and reflect-101 border
    (5, 30.0, 3.0, [
        72.4188, 237.3828, 137.4862, 229.4282, 19.4604, 204.8695, 97.4102, 17.0827, 24.1645,
        241.9425, 243.0710, 130.5505, 123.2414, 139.8381, 159.4333, 196.3876, 198.4146, 97.8953,
        112.4017, 232.6844, 106.1589, 123.7588, 25.9653, 188.5542, 197.2175, 90.6640, 50.1559,
        238.4038, 41.9443, 119.0357, 110.0965, 32.3704, 33.0863, 171.2554, 192.7343, 38.4786,
        152.1550, 232.5095, 77.8348, 132.6631, 91.1525, 80.4419, 131.1251, 182.7464, 68.5183,
        41.5215, 222.1164, 148.4139, 99.1451, 254.5883, 114.7930, 51.3134, 62.5090, 218.0694,
        147.0746, 134.2614, 60.2694, 116.4097, 57.4663, 22.6170, 166.1111, 193.4530, 59.4918,
    ]),
    // d = 1: radius clamped up to 1
    (1, 50.0, 3.0, [
        62.1323, 234.9647, 158.4170, 213.0208, 20.5730, 187.8539, 94.5501, 24.5367, 25.0218,
        248.2294, 236.8312, 130.0182, 129.2302, 133.0072, 172.7350, 191.7673, 187.2047, 100.9157,
        147.8570, 220.5842, 115.4981, 109.4978, 34.3781, 187.4841, 193.2611, 89.8662, 63.1655,
        235.2739, 46.6610, 97.2038, 119.9828, 39.0608, 41.4881, 168.2962, 178.0557, 41.9944,
        182.5329, 221.4789, 100.2896, 116.6208, 87.1062, 90.1601, 132.3050, 169.2356, 76.9536,
        55.0867, 211.5601, 148.7975, 121.0985, 249.5043, 98.2855, 70.2631, 61.3772, 232.8851,
        129.3396, 137.7640, 78.6081, 89.4976, 43.9107, 22.9893, 180.6889, 181.4620, 39.2617,
    ]),
    // cvRound(2.25) = 2, where ceil gives 3
    (0, 60.0, 1.5, [
        95.8337, 228.6549, 150.7679, 192.1010, 46.9333, 188.1885, 116.5325, 42.4778, 39.0722,
        236.2990, 230.7490, 141.9604, 122.4085, 144.4541, 163.4454, 185.1033, 184.4782, 95.9289,
        125.9286, 216.1306, 106.7139, 120.9939, 50.8280, 175.5837, 186.5245, 103.2238, 65.2513,
        228.0851, 67.3088, 114.6313, 100.9533, 56.9889, 56.1127, 160.4511, 177.3662, 59.8865,
        167.0543, 214.7747, 92.3673, 125.2071, 87.7530, 86.5606, 126.5925, 168.1053, 83.4124,
        78.6120, 198.8248, 146.0091, 101.7582, 227.7446, 103.7957, 67.6571, 76.7238, 205.6808,
        151.3648, 134.4344, 82.6630, 111.0026, 72.1597, 41.3621, 145.7979, 190.6272, 63.1973,
    ]),
    // radius 4 on a 7-row image
    (9, 80.0, 4.0, [
        106.5972, 201.7100, 153.0093, 187.5905, 74.1511, 167.9944, 106.7478, 63.7137, 72.3742,
        207.6321, 204.5226, 142.1599, 129.4437, 140.8792, 142.6194, 163.9015, 167.8735, 128.6605,
        137.1464, 190.4036, 113.2561, 131.8661, 80.0953, 154.5466, 171.9881, 109.4552, 78.9452,
        197.3044, 87.8782, 123.8380, 120.4839, 78.1288, 76.9529, 140.6585, 165.5379, 70.7894,
        143.5094, 193.2688, 95.7745, 139.6385, 105.0646, 97.1591, 124.4137, 156.9848, 95.4137,
        93.4106, 183.7390, 140.3698, 104.3528, 183.0809, 115.8898, 80.0517, 89.0376, 177.1425,
        137.1246, 127.5455, 86.0098, 108.4206, 81.3404, 68.5737, 148.8822, 157.9085, 76.2010,
    ]),
];

/// LCG texture (`s = s*1664525 + 1013904223`, value = `s >> 24`, seed 7).
fn input() -> CpuTensor<f32> {
    let mut s = 7u32;
    let v = (0..W * H)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 24) as f32
        })
        .collect();
    Tensor::from_vec(v, TensorShape::new(1, H, W)).unwrap()
}

fn gpu() -> Option<&'static GpuContext> {
    if let Ok(c) = GpuContext::global() {
        return Some(c);
    }
    match pollster::block_on(GpuContext::init_global()) {
        Ok(c) => Some(c),
        Err(e) => {
            println!("no GPU adapter, skipping: {e}");
            None
        }
    }
}

/// Runs every case and reports all that miss OpenCV, not only the first.
fn check(backend: &str, filter: impl Fn(i32, f32, f32) -> Vec<f32>) {
    let mut failures = Vec::new();
    for (d, sc, ss, want) in &CASES {
        let got = filter(*d, *sc, *ss);
        assert_eq!(got.len(), want.len());
        let (at, worst) = got
            .iter()
            .zip(want)
            .map(|(g, w)| (g - w).abs())
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        // NaN fails too.
        if worst.is_nan() || worst > TOL {
            failures.push(format!(
                "d {d} sigmas {sc}/{ss}: off by {worst} at (x {}, y {})",
                at % W,
                at / W
            ));
        }
    }
    assert!(failures.is_empty(), "{backend} vs cv2: {failures:#?}");
}

#[test]
fn cpu_bilateral_matches_opencv() {
    let cpu = CpuBackend::new().unwrap();
    let img = input();
    check("CPU", |d, sc, ss| {
        let out = cpu.bilateral_filter(&img, d, sc, ss).unwrap();
        out.as_slice().unwrap().to_vec()
    });
}

#[test]
fn gpu_bilateral_matches_opencv() {
    let Some(gpu) = gpu() else { return };
    let img = input().to_gpu_ctx(gpu).unwrap();
    check("GPU", |d, sc, ss| {
        let out = gpu.bilateral_filter(&img, d, sc, ss).unwrap();
        out.to_cpu_ctx(gpu).unwrap().as_slice().unwrap().to_vec()
    });
}
