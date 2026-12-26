use crate::KeyPoints;
use cv_core::KeyPoint;
use image::GrayImage;
use rayon::prelude::*;

use crate::gradients::{GradientMatrix, Peak, peak_at};

/// Detect corners using the Harris corner detector.
///
/// Computes the Harris response `det(M) - k * trace(M)^2` at each pixel where
/// the structure tensor `M` is Gaussian-weighted over a window of `block_size`.
/// Sobel gradients use aperture size `ksize`.
///
/// Non-maximum suppression (3x3) is applied so only local maxima are returned.
/// Where neighbouring pixels have the same greatest response, as around an ideal
/// corner that lies between pixels, one of them is returned.
///
/// * `block_size` - Size of the Gaussian window for the structure tensor (must be odd, >= 3)
/// * `ksize` - Sobel operator aperture size (3, 5, or 7)
/// * `k` - Harris sensitivity parameter (typically 0.04-0.06)
/// * `threshold` - Minimum response value for a pixel to be returned as a keypoint
pub fn harris_detect(
    image: &GrayImage,
    block_size: i32,
    ksize: i32,
    k: f64,
    threshold: f64,
) -> KeyPoints {
    let (width, height) = (image.width() as usize, image.height() as usize);
    let response = GradientMatrix::new(image, block_size, ksize).response(|xx, yy, xy| {
        let trace = xx + yy;
        xx * yy - xy * xy - k * trace * trace
    });

    let kps: Vec<KeyPoint> = (1..height.saturating_sub(1))
        .into_par_iter()
        .flat_map_iter(|y| {
            let response = &response;
            (1..width.saturating_sub(1)).filter_map(move |x| {
                let i = y * width + x;
                let r = response[i];
                (r > threshold && peak_at(response, width, i) == Peak::Yes)
                    .then(|| KeyPoint::new(x as f64, y as f64).with_response(r))
            })
        })
        .collect();

    KeyPoints { keypoints: kps }
}

/// Detect corners using the Shi-Tomasi (Good Features to Track) criterion.
///
/// Uses the minimum eigenvalue `R = min(lambda_1, lambda_2)` of the structure tensor
/// as corner response. Returns at most `max_corners` keypoints with a minimum quality of
/// `quality_level` (fraction of the strongest response) and spaced at least
/// `min_distance` pixels apart.
pub fn shi_tomasi_detect(
    image: &GrayImage,
    max_corners: usize,
    quality_level: f64,
    min_distance: f64,
) -> KeyPoints {
    crate::gftt::gftt_detect(image, max_corners, quality_level, min_distance)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn create_test_image_with_corners() -> GrayImage {
        let mut img = GrayImage::new(20, 20);
        for y in 0..20 {
            for x in 0..20 {
                let val = if (x < 5 && y < 5)
                    || (x > 14 && y < 5)
                    || (x < 5 && y > 14)
                    || (x > 14 && y > 14)
                {
                    255
                } else {
                    0
                };
                img.put_pixel(x, y, Luma([val]));
            }
        }
        img
    }

    fn create_uniform_image() -> GrayImage {
        GrayImage::from_pixel(20, 20, Luma([128]))
    }

    #[test]
    fn test_harris_detect_finds_corners() {
        let img = create_test_image_with_corners();
        let kps = harris_detect(&img, 3, 3, 0.04, 1000.0);
        assert!(
            !kps.keypoints.is_empty(),
            "Should detect corners in image with corners"
        );

        // The four white blocks are at corners (0-4,0-4), (15-19,0-4),
        // (0-4,15-19), (15-19,15-19). The block junctions where all four
        // quadrants meet are approximately at (5, 5), (14, 5), (5, 14), (14, 14).
        let expected_corners: [(f64, f64); 4] =
            [(5.0, 5.0), (14.0, 5.0), (5.0, 14.0), (14.0, 14.0)];
        let tolerance = 3.0;

        for &(ex, ey) in &expected_corners {
            let has_nearby = kps.keypoints.iter().any(|kp| {
                let dx = kp.x - ex;
                let dy = kp.y - ey;
                (dx * dx + dy * dy).sqrt() <= tolerance
            });
            assert!(
                has_nearby,
                "Expected a Harris keypoint within {}px of ({}, {}), but none found. \
                 Detected keypoints: {:?}",
                tolerance,
                ex,
                ey,
                kps.keypoints
                    .iter()
                    .map(|kp| (kp.x, kp.y))
                    .collect::<Vec<_>>()
            );
        }
    }

    /// Every crossing lies between pixels, so four pixels share the greatest
    /// response. All four used to reject each other and nothing was found.
    #[test]
    fn harris_finds_every_crossing_of_a_checkerboard_once() {
        for square in [16u32, 20, 25] {
            let img = GrayImage::from_fn(200, 200, |x, y| {
                Luma([if (x / square + y / square) % 2 == 0 {
                    0
                } else {
                    255
                }])
            });
            let kps = harris_detect(&img, 3, 3, 0.04, 1.0);
            let last = (200 - 1) / square;
            assert_eq!(kps.len(), (last * last) as usize, "square {square}");
            for (i, j) in (1..=last).flat_map(|i| (1..=last).map(move |j| (i, j))) {
                let (cx, cy) = (f64::from(i * square) - 0.5, f64::from(j * square) - 0.5);
                let near = |kp: &&KeyPoint| (kp.x - cx).abs() < 1.0 && (kp.y - cy).abs() < 1.0;
                assert_eq!(kps.keypoints.iter().filter(near).count(), 1);
            }
        }
    }

    #[test]
    fn test_harris_detect_uniform_image() {
        let img = create_uniform_image();
        let kps = harris_detect(&img, 3, 3, 0.04, 1000.0);
        assert!(
            kps.keypoints.is_empty(),
            "Uniform image should have no corners above threshold"
        );
    }

    #[test]
    fn test_harris_detect_keypoint_properties() {
        let img = create_test_image_with_corners();
        let kps = harris_detect(&img, 3, 3, 0.04, 1000.0);

        for kp in &kps.keypoints {
            assert!(kp.x >= 0.0 && kp.x < 20.0);
            assert!(kp.y >= 0.0 && kp.y < 20.0);
            assert!(kp.response > 1000.0);
        }
    }

    #[test]
    fn test_shi_tomasi_detect() {
        let img = create_test_image_with_corners();
        let kps = shi_tomasi_detect(&img, 100, 0.01, 1.0);
        assert!(
            !kps.keypoints.is_empty(),
            "Shi-Tomasi should detect corners"
        );
    }

    #[test]
    fn test_harris_detect_low_threshold() {
        let img = create_test_image_with_corners();
        let kps_low = harris_detect(&img, 3, 3, 0.04, 10.0);
        let kps_high = harris_detect(&img, 3, 3, 0.04, 10000.0);
        assert!(kps_low.keypoints.len() >= kps_high.keypoints.len());
    }

    #[test]
    fn test_harris_detect_k_parameter() {
        let img = create_test_image_with_corners();
        let kps1 = harris_detect(&img, 3, 3, 0.04, 1000.0);
        let kps2 = harris_detect(&img, 3, 3, 0.06, 1000.0);
        assert!(!kps1.keypoints.is_empty() || !kps2.keypoints.is_empty());
    }

    #[test]
    fn test_harris_nms_reduces_detections() {
        // With NMS enabled we should get fewer (sparser) detections
        // than the total number of above-threshold pixels
        let img = create_test_image_with_corners();
        let kps = harris_detect(&img, 3, 3, 0.04, 100.0);
        // The NMS should significantly thin out dense clusters
        // Just verify we still get corners and that the count is reasonable
        assert!(!kps.keypoints.is_empty());
        // On a 20x20 image the NMS corners should be relatively few
        assert!(kps.keypoints.len() < 20 * 20);
    }

    #[test]
    fn test_harris_block_size_effect() {
        let img = create_test_image_with_corners();
        // Larger block_size uses a wider Gaussian window, should still detect corners
        let kps3 = harris_detect(&img, 3, 3, 0.04, 1000.0);
        let kps5 = harris_detect(&img, 5, 3, 0.04, 1000.0);
        assert!(!kps3.keypoints.is_empty());
        assert!(!kps5.keypoints.is_empty());
    }
}
