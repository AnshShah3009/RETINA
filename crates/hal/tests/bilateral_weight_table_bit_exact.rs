//! On an integer-valued image `bilateral_filter` reads its weights from a table
//! of `exp(space + range)`. The output must keep every bit of the definition
//! below, which evaluates `exp` for every tap, and so must images the table
//! does not apply to.

use cv_core::storage::CpuStorage;
use cv_core::{Tensor, TensorShape};
use cv_hal::context::ComputeContext;
use cv_hal::cpu::CpuBackend;

/// `cv2.bilateralFilter` on `CV_32FC1` with `d > 1` and the range weight from
/// `exp` itself: disc of radius `d / 2`, taps in raster order, reflect-101.
fn definition(src: &[f32], (w, h): (usize, usize), d: i32, sc: f32, ss: f32) -> Vec<f32> {
    let radius = d / 2;
    let (color, space) = (-0.5 / (sc * sc), -0.5 / (ss * ss));
    let reflect = |p: i32, n: usize| {
        let period = (2 * n as i32 - 2).max(1);
        let p = p.rem_euclid(period);
        (if p >= n as i32 { period - p } else { p }) as usize
    };
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let center = src[y as usize * w + x as usize];
            let (mut sum, mut norm) = (0.0f32, 0.0f32);
            for j in -radius..=radius {
                for i in -radius..=radius {
                    let d2 = i * i + j * j;
                    if d2 > radius * radius {
                        continue;
                    }
                    let v = src[reflect(y + j, h) * w + reflect(x + i, w)];
                    let diff = v - center;
                    let weight = (d2 as f32 * space + diff * diff * color).exp();
                    sum += v * weight;
                    norm += weight;
                }
            }
            out.push(sum / norm);
        }
    }
    out
}

/// LCG texture in `0..=255` on a ramp, so that small and large gaps occur.
fn texture(w: usize, h: usize) -> Vec<f32> {
    let mut s = 7u32;
    (0..w * h)
        .map(|i| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = (s >> 24) % if i % 3 == 0 { 256 } else { 16 };
            ((i % w * 4) as u32 + noise).min(255) as f32
        })
        .collect()
}

fn check(name: &str, src: Vec<f32>, (w, h): (usize, usize)) {
    let img: Tensor<f32, CpuStorage<f32>> =
        Tensor::from_vec(src.clone(), TensorShape::new(1, h, w)).unwrap();
    for (d, sc, ss) in [
        (3, 12.0, 0.8),
        (5, 30.0, 3.0),
        (9, 75.0, 75.0),
        (15, 0.3, 5.0),
    ] {
        let got = CpuBackend::new()
            .unwrap()
            .bilateral_filter(&img, d, sc, ss)
            .unwrap();
        let want = definition(&src, (w, h), d, sc, ss);
        for (i, (g, e)) in got.as_slice().unwrap().iter().zip(&want).enumerate() {
            assert!(
                g.to_bits() == e.to_bits() || (g.is_nan() && e.is_nan()),
                "{name}, d {d}: pixel {i} is {g}, want {e}"
            );
        }
    }
}

#[test]
fn integer_images_keep_every_bit() {
    check("u8 range", texture(61, 47), (61, 47));
    // Too few taps for the table.
    check("tiny", texture(5, 3), (5, 3));
    // Gaps past 255 are not in the table.
    let wide = texture(61, 47).iter().map(|v| v * 9.0 - 700.0).collect();
    check("wide range", wide, (61, 47));
}

#[test]
fn other_images_keep_every_bit() {
    let unit = texture(61, 47).iter().map(|v| v / 255.0).collect();
    check("unit range", unit, (61, 47));
    let mut holes = texture(61, 47);
    holes[700] = f32::NAN;
    holes[1500] = f32::INFINITY;
    check("NaN and infinity", holes, (61, 47));
}
