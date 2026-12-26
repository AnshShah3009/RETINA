//! `sobel_i16` and `gradient_magnitude` against `cv2.Sobel` with depth
//! `CV_16S` and `cv2.magnitude`, cv2 5.1.
//!
//! The only magnitude used to be `sobel_magnitude`, of two images that no
//! longer hold the negative derivatives.

use cv_imgproc::{BorderMode, gradient_magnitude, sobel, sobel_i16};
use image::{GrayImage, Luma};

const W: u32 = 9;
const H: u32 = 7;

/// The image of `sobel_scale_delta_opencv_parity.rs`.
fn lcg() -> GrayImage {
    let mut s = 3u32;
    GrayImage::from_fn(W, H, |_, _| {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        Luma([(s >> 24) as u8])
    })
}

/// Rows 0, 3 and 6 of `cv2.Sobel(img, cv2.CV_16S, 1, 0)` and `(..., 0, 1)`.
/// For the constant border the image was padded with 90 first.
#[test]
fn signed_derivatives_match_opencv() {
    let img = lcg();
    let replicate = (
        [
            [87, 498, 276, -388, 104, 239, -501, -607, -224],
            [109, 247, -578, -368, 330, -198, -76, 365, 261],
            [365, 49, -541, 472, 321, -613, -89, 47, -101],
        ],
        [
            [299, -88, -202, -50, 78, 73, 39, 39, 192],
            [7, 163, 66, -92, 24, 130, 2, -49, 57],
            [339, 265, -35, 2, 113, -219, -281, -87, -377],
        ],
    );
    let reflect101 = (
        [
            [0, 344, 316, -276, 120, 218, -514, -594, 0],
            [0, 247, -578, -368, 330, -198, -76, 365, 0],
            [0, 202, -394, 288, 394, -354, -286, 50, 0],
        ],
        [[0; 9], [118, 163, 66, -92, 24, 130, 2, -49, 2], [0; 9]],
    );
    let constant = (
        [
            [50, 335, 217, -263, 82, 174, -379, -452, 30],
            [331, 247, -578, -368, 330, -198, -76, 365, -7],
            [237, 75, -369, 308, 259, -395, -116, 36, -11],
        ],
        [
            [156, 115, 223, 309, 334, 416, 325, 48, -46],
            [33, 163, 66, -92, 24, 130, 2, -49, 29],
            [115, 5, -97, -52, -167, -343, -214, -58, -149],
        ],
    );
    for (border, (want_x, want_y)) in [
        (BorderMode::Replicate, replicate),
        // The pixel next to the edge is the edge itself.
        (BorderMode::Reflect, replicate),
        (BorderMode::Reflect101, reflect101),
        (BorderMode::Constant(90), constant),
    ] {
        let (gx, gy) = sobel_i16(&img, border);
        for (i, y) in [0, 3, 6].into_iter().enumerate() {
            let row = y * W as usize..(y + 1) * W as usize;
            assert_eq!(gx[row.clone()], want_x[i], "{border:?}, row {y}");
            assert_eq!(gy[row], want_y[i], "{border:?}, row {y}");
        }
    }
}

/// `cv2.magnitude` of the derivatives of the image divided by 16.
#[test]
fn magnitude_matches_opencv() {
    let mut img = lcg();
    img.iter_mut().for_each(|v| *v /= 16);
    let want: [[u8; 9]; 7] = [
        [0, 20, 20, 16, 8, 14, 32, 38, 0],
        [6, 19, 26, 25, 19, 19, 26, 25, 30],
        [28, 31, 14, 21, 26, 29, 30, 13, 2],
        [8, 19, 37, 24, 22, 14, 7, 23, 0],
        [44, 45, 38, 17, 37, 25, 31, 26, 8],
        [14, 24, 24, 9, 35, 13, 27, 18, 22],
        [0, 14, 24, 18, 24, 24, 18, 4, 0],
    ];
    let got = gradient_magnitude(&img, BorderMode::Reflect101);
    assert_eq!(got.as_raw().as_slice(), want.as_flattened());
}

/// A bright square has an edge on every side.
#[test]
fn all_sides_of_a_square_have_an_edge() {
    let inside = 4..=11;
    let square = GrayImage::from_fn(16, 16, |x, y| {
        let inside = inside.contains(&x) && inside.contains(&y);
        Luma([if inside { 200 } else { 0 }])
    });
    let strength = gradient_magnitude(&square, BorderMode::Reflect101);
    let row: Vec<u32> = (0..16).filter(|&x| strength[(x, 8)][0] == 255).collect();
    assert_eq!(row, [3, 4, 11, 12]);
    let column: Vec<u32> = (0..16).filter(|&y| strength[(8, y)][0] == 255).collect();
    assert_eq!(column, [3, 4, 11, 12]);
    assert_eq!(strength.iter().filter(|&&v| v != 0).count(), 64);
}

#[test]
fn sobel_is_the_positive_part() {
    let img = lcg();
    let (gx, gy) = sobel(&img);
    let (sx, sy) = sobel_i16(&img, BorderMode::Reflect101);
    for (image, signed) in [(gx, sx), (gy, sy)] {
        let positive = signed.iter().map(|&v| v.clamp(0, 255) as u8);
        assert!(image.iter().copied().eq(positive));
    }
}

/// Deprecated, but it still is the length of the vector of two images: 3-4-5
/// and 5-12-13 triangles, 1.41 down to 1, and saturation.
#[test]
#[allow(deprecated)]
fn sobel_magnitude_of_two_images() {
    let image = |row: [u8; 6]| GrayImage::from_raw(3, 2, row.to_vec()).unwrap();
    let (gx, gy) = (image([3, 5, 1, 255, 0, 0]), image([4, 12, 1, 255, 0, 9]));
    let out = cv_imgproc::sobel_magnitude(&gx, &gy);
    assert_eq!(out, image([5, 13, 1, 255, 0, 9]));
}
