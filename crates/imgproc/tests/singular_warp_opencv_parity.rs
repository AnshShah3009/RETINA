//! Warps by a matrix without an inverse, against cv2 5.1. They used to sample
//! with the matrix itself, which maps the other way round: an unrelated
//! picture and no error.

use cv_imgproc::{BorderMode, Interpolation, warp_affine, warp_affine_ex, warp_perspective_ex};
use image::GrayImage;
use nalgebra::Matrix3;

const INTERPOLATIONS: [Interpolation; 3] = [
    Interpolation::Nearest,
    Interpolation::Linear,
    Interpolation::Cubic,
];

fn input() -> GrayImage {
    GrayImage::from_fn(4, 4, |x, y| image::Luma([(10 * y + x + 1) as u8]))
}

/// `cv2.warpAffine(img, m, (6, 5))` is the pixel `(0, 0)` everywhere.
#[test]
fn affine_warp_shows_the_first_pixel() {
    let flat = [[1.0, 0.0, 0.0], [0.0, 0.0, 3.0]];
    let out = warp_affine(&input(), flat, 6, 5);
    assert_eq!(out, GrayImage::from_pixel(6, 5, image::Luma([1])));
    for m in [flat, [[1.0, 2.0, 5.0], [2.0, 4.0, -3.0]], [[0.0; 3]; 2]] {
        for interpolation in INTERPOLATIONS {
            for border in [BorderMode::Constant(77), BorderMode::Reflect101] {
                let out = warp_affine_ex(&input(), m, 6, 5, interpolation, border);
                let first = |v: &u8| *v == 1;
                assert!(out.iter().all(first), "{interpolation:?} {border:?}");
            }
        }
    }
}

/// `cv2.warpPerspective(img, m, (6, 5), borderValue=77)` is 77 everywhere.
#[test]
fn perspective_warp_shows_the_border() {
    for m in [
        Matrix3::new(1.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 1.0),
        Matrix3::new(1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 0.0, 0.0, 1.0),
        Matrix3::zeros(),
    ] {
        for interpolation in INTERPOLATIONS {
            let warp = |border| warp_perspective_ex(&input(), &m, 6, 5, interpolation, border);
            assert!(warp(BorderMode::Constant(77)).iter().all(|&v| v == 77));
            assert!(warp(BorderMode::Constant(0)).iter().all(|&v| v == 0));
            assert!(warp(BorderMode::Replicate).iter().all(|&v| v == 1));
        }
    }
}

/// A homography has no scale. In `f32` the determinant of the small one is 0,
/// as if it were singular. The large one stays above the smallest `w` of the
/// samplers.
#[test]
fn scaled_homographies_are_not_singular() {
    let m = Matrix3::new(0.9, 0.1, 0.3, -0.1, 1.1, 0.2, 0.01, -0.02, 1.0);
    let warp = |m: Matrix3<f32>| {
        let linear = Interpolation::Linear;
        warp_perspective_ex(&input(), &m, 6, 5, linear, BorderMode::Constant(77))
    };
    let want = warp(m);
    assert!(want.iter().any(|&v| v != 77));
    for scale in [2f32.powi(-60), 2f32.powi(20)] {
        assert_eq!(warp(m * scale), want, "times {scale}");
    }
}
