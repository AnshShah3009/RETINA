//! `tonemap_drago` must keep the highlight end of the curve that
//! `cv2.createTonemapDrago` produces.
//!
//! The mapped luminance `ln(1 + L) / ln(base)` exceeds 1 as soon as a pixel is
//! a few times brighter than the log-average. It used to be clamped to 1
//! *before* the frame was normalised by its maximum, so every such pixel came
//! back as the same pure white: 4 of the 12 levels below, spanning a factor
//! of 2.9 in radiance.

use cv_core::{CpuTensor, TensorShape};
use cv_photo::tonemap_drago;

/// Radiance levels of the 3x4 gray (R = G = B) test frame. OpenCV was given
/// `0.0` for the first one: it stretches its input to `[0, 1]` and floors the
/// luminance at `1e-4` inside the log average, so this is the same frame.
const LEVELS: [f64; 12] = [
    1e-4, 0.001, 0.004, 0.01, 0.03, 0.06, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0,
];

#[test]
fn highlights_match_opencv_instead_of_clipping() {
    // `cv2.createTonemapDrago(gamma, saturation=1, bias=0.85)`, OpenCV 4.13,
    // levels 1.. divided by the brightest one. (OpenCV returns NaN for the
    // black pixel, 0/0 in its `mapLuminance`.)
    let cases: [(f64, [f32; 11]); 2] = [
        (
            1.0,
            [
                0.013578, 0.046692, 0.101055, 0.230525, 0.355666, 0.465564, 0.628007, 0.761729,
                0.845284, 0.937215, 1.000000,
            ],
        ),
        (
            2.2,
            [
                0.141674, 0.248377, 0.352798, 0.513248, 0.625070, 0.706450, 0.809405, 0.883635,
                0.926445, 0.970957, 1.000000,
            ],
        ),
    ];
    let data: Vec<f64> = (0..3).flat_map(|_| LEVELS).collect();
    let hdr = CpuTensor::<f64>::from_vec(data, TensorShape::new(3, 3, 4)).unwrap();
    for (gamma, want) in cases {
        let out = tonemap_drago(&hdr, gamma, 1.0).unwrap();
        let got = out.as_slice().unwrap();
        for c in 0..3 {
            for (i, w) in want.iter().enumerate() {
                let g = got[c * 12 + i + 1];
                assert!(
                    (g - w).abs() < 1e-4,
                    "gamma {gamma}, channel {c}, radiance {}: got {g}, OpenCV {w}",
                    LEVELS[i + 1]
                );
            }
        }
    }
}
