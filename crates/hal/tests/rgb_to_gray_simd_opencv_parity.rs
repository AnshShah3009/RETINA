//! `cpu::simd::rgb_to_gray_simd` must give `cv2.cvtColor(img, COLOR_RGB2GRAY)`
//! for every 8-bit colour, as `cv_imgproc::rgb_to_gray_u8` does.
//!
//! OpenCV 4.13 converts in 15-bit fixed point,
//! `(9798 R + 19235 G + 3735 B + 2^14) >> 15`. The f32 weights used here
//! before were one grey level off on 21,247 of the 2^24 colours.
//!
//! The checksums are OpenCV 4.13's output on the 4096x4096 image that holds
//! every colour once (pixel `i` is `(i >> 16, (i >> 8) & 255, i & 255)`), the
//! same reference as `cv-imgproc/tests/rgb_to_gray_opencv_parity.rs`.

use cv_hal::cpu::simd::rgb_to_gray_simd;

/// `sum(gray[i] * ((i * 2654435761) mod 2^32))` mod 2^64 over OpenCV's output.
const OPENCV_WEIGHTED_CHECKSUM: u64 = 4593675103442398182;
/// `sum(gray[i])` over OpenCV's output.
const OPENCV_SUM: u64 = 2139096404;

#[test]
fn every_colour_matches_opencv() {
    let rgb: Vec<u8> = (0..1u32 << 24)
        .flat_map(|i| [(i >> 16) as u8, (i >> 8) as u8, i as u8])
        .collect();
    let mut gray = vec![0u8; 1 << 24];
    rgb_to_gray_simd(&rgb, &mut gray);

    let (mut weighted, mut sum) = (0u64, 0u64);
    for (i, &g) in gray.iter().enumerate() {
        let w = (i as u64).wrapping_mul(2654435761) & 0xffff_ffff;
        weighted = weighted.wrapping_add(g as u64 * w);
        sum += g as u64;
    }
    assert_eq!((weighted, sum), (OPENCV_WEIGHTED_CHECKSUM, OPENCV_SUM));
}

/// Colours the float weights got wrong, at every length from 1 to 24 so that
/// both the 8-pixel blocks and the tail are covered.
#[test]
fn individual_colours_match_opencv_at_every_length() {
    const CASES: [([u8; 3], u8); 8] = [
        ([0, 0, 250], 28),
        ([0, 1, 201], 23),
        ([8, 140, 245], 112),
        ([47, 244, 37], 162),
        ([125, 130, 244], 141),
        ([187, 72, 73], 107),
        ([223, 174, 6], 170),
        ([249, 240, 19], 218),
    ];
    for len in 1..=24 {
        let rgb: Vec<u8> = (0..len).flat_map(|i| CASES[i % 8].0).collect();
        let want: Vec<u8> = (0..len).map(|i| CASES[i % 8].1).collect();
        let mut gray = vec![0u8; len];
        rgb_to_gray_simd(&rgb, &mut gray);
        assert_eq!(gray, want, "length {len}");
    }
}
