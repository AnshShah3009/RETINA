//! PSNR, SSIM and MS-SSIM against OpenCV 5.1, scikit-image 0.26 and a direct
//! NumPy evaluation of the formulas, on images that both sides generate.

use cv_eval::image::{SsimBorder, SsimOptions, ms_ssim, psnr, ssim, ssim_with_gradient};

/// A shaded pattern with sharp steps, and the same with an error of up to 15.
fn pair(width: usize, height: usize) -> (Vec<u8>, Vec<u8>) {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for y in 0..height {
        for x in 0..width {
            for c in 0..3 {
                let v = (3 * x + 2 * y + 40 * c + x * y / 16) % 256;
                let error = ((7 * x + 13 * y + 5 * c) % 31) as i32 - 15;
                a.push(v as u8);
                b.push((v as i32 + error).clamp(0, 255) as u8);
            }
        }
    }
    (a, b)
}

fn close(value: f64, expected: f64, tolerance: f64) {
    assert!(
        (value - expected).abs() < tolerance,
        "{value} instead of {expected}"
    );
}

#[test]
fn psnr_equals_opencv() {
    let (a, b) = pair(64, 48);
    // cv2.PSNR(a, b); skimage.metrics.peak_signal_noise_ratio gives the same.
    close(psnr(&a, &b, 255.0).unwrap(), 29.225005930328336, 1e-12);
    assert_eq!(psnr(&a, &a, 255.0).unwrap(), f64::INFINITY);
}

#[test]
fn ssim_equals_scikit_image_and_opencv() {
    let (a, b) = pair(64, 48);
    let shape = [48, 64, 3];
    let options = SsimOptions::new(255.0);
    let with = |border| ssim(&a, &b, shape, &options.with_border(border)).unwrap();
    // skimage.metrics.structural_similarity(a, b, channel_axis=2, sigma=1.5,
    //     gaussian_weights=True, use_sample_covariance=False)
    close(with(SsimBorder::Crop), 0.779012473160766, 1e-12);
    // Mean of the channels of cv2.quality.QualitySSIM_compute(a, b), which works
    // in f32; the formula in f64 gives 0.765185172106865.
    close(with(SsimBorder::Reflect101), 0.7651852385994667, 1e-7);
    close(with(SsimBorder::Reflect101), 0.765185172106865, 1e-12);
    // scipy.ndimage.correlate1d(mode="constant") in the formula.
    close(with(SsimBorder::Zero), 0.8226640590918683, 1e-12);
}

#[test]
fn ms_ssim_equals_the_formula() {
    let (a, b) = pair(203, 181);
    let shape = [181, 203, 3];
    let options = SsimOptions::new(255.0);
    // Five scales with scipy.ndimage.correlate1d windows, NumPy 2 x 2 means and
    // the weights of the paper. The odd sizes exercise the halving.
    close(
        ms_ssim(&a, &b, shape, &options).unwrap(),
        0.9956884335813775,
        1e-12,
    );
    close(ms_ssim(&a, &a, shape, &options).unwrap(), 1.0, 1e-12);

    let inverted: Vec<u8> = a.iter().map(|v| 255 - v).collect();
    assert_eq!(ms_ssim(&a, &inverted, shape, &options).unwrap(), 0.0);
}

#[test]
fn unit_range_floats_score_like_bytes() {
    let (a, b) = pair(40, 30);
    let unit = |image: &[u8]| -> Vec<f64> { image.iter().map(|&v| v as f64 / 255.0).collect() };
    let shape = [30, 40, 3];
    close(
        ssim(&unit(&a), &unit(&b), shape, &SsimOptions::new(1.0)).unwrap(),
        ssim(&a, &b, shape, &SsimOptions::new(255.0)).unwrap(),
        1e-12,
    );
}

#[test]
fn gradient_matches_finite_differences() {
    let shape = [13, 12, 2];
    let sample = |i: usize, f: f64| 0.5 + 0.4 * (i as f64 * f).sin();
    let a: Vec<f64> = (0..312).map(|i| sample(i, 0.7)).collect();
    let b: Vec<f64> = (0..312).map(|i| sample(i, 0.71)).collect();
    for border in [SsimBorder::Crop, SsimBorder::Reflect101, SsimBorder::Zero] {
        let options = SsimOptions::new(1.0).with_border(border);
        let (score, gradient) = ssim_with_gradient(&a, &b, shape, &options).unwrap();
        close(score, ssim(&a, &b, shape, &options).unwrap(), 1e-14);
        for i in 0..a.len() {
            let moved = |step: f64| {
                let mut a = a.clone();
                a[i] += step;
                ssim(&a, &b, shape, &options).unwrap()
            };
            let numeric = (moved(1e-5) - moved(-1e-5)) / 2e-5;
            close(gradient[i], numeric, 1e-8);
        }
    }
}

#[test]
fn sizes_and_ranges_are_checked() {
    let image = vec![0.5f32; 300];
    let options = SsimOptions::new(1.0);
    assert!(psnr(&image, &image[1..], 1.0).is_err());
    assert!(psnr::<f32>(&[], &[], 1.0).is_err());
    assert!(psnr(&image, &image, 0.0).is_err());
    assert!(ssim(&image, &image, [10, 30, 1], &options).is_err()); // below 11 rows
    assert!(ssim(&image, &image, [10, 31, 1], &options).is_err());
    assert!(ssim(&image, &image, [usize::MAX, 2, 1], &options).is_err());
    assert!(ssim::<f32>(&[], &[], [20, 20, 0], &options).is_err());
    assert!(ssim(&image, &image, [15, 20, 1], &SsimOptions::new(f64::NAN)).is_err());
    assert!(ms_ssim(&image, &image, [15, 20, 1], &options).is_err());
    let zero = options.with_border(SsimBorder::Zero);
    close(
        ssim(&image, &image, [10, 30, 1], &zero).unwrap(),
        1.0,
        1e-12,
    );
}

/// A broken image must not pass for one that is merely different.
#[test]
fn nan_samples_give_nan() {
    let good = vec![0.5f64; 200 * 180];
    let mut bad = good.clone();
    bad[7000] = f64::NAN;
    let (shape, options) = ([180, 200, 1], SsimOptions::new(1.0));
    assert!(psnr(&bad, &good, 1.0).unwrap().is_nan());
    assert!(ssim(&bad, &good, shape, &options).unwrap().is_nan());
    assert!(ms_ssim(&bad, &good, shape, &options).unwrap().is_nan());
}
