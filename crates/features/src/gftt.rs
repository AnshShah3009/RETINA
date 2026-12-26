use cv_core::{KeyPoint, KeyPoints};
use image::GrayImage;
use rayon::prelude::*;

use crate::gradients::{GradientMatrix, Peak, peak_at};

/// Detect corners using the Good Features to Track (Shi-Tomasi) criterion.
///
/// Computes the minimum eigenvalue of the Gaussian-weighted structure tensor
/// at each pixel (`R = min(lambda_1, lambda_2)`). Sobel gradients use aperture
/// size 3. The structure tensor window is `block_size` with Gaussian weighting.
///
/// Non-maximum suppression (3x3) is applied before quality and distance filtering.
/// Neighbouring pixels with the same greatest response pass it together, as in
/// OpenCV; a `min_distance` of 2 or more leaves one of them.
///
/// Returns at most `max_corners` keypoints with a minimum quality of
/// `quality_level` (fraction of the strongest response) and spaced at least
/// `min_distance` pixels apart.
pub fn gftt_detect(
    image: &GrayImage,
    max_corners: usize,
    quality_level: f64,
    min_distance: f64,
) -> KeyPoints {
    gftt_detect_with_params(image, max_corners, quality_level, min_distance, 3, 3)
}

/// Full-parameter variant of GFTT detection.
pub fn gftt_detect_with_params(
    image: &GrayImage,
    max_corners: usize,
    quality_level: f64,
    min_distance: f64,
    block_size: i32,
    ksize: i32,
) -> KeyPoints {
    let (width, height) = (image.width() as usize, image.height() as usize);
    let response = GradientMatrix::new(image, block_size, ksize).response(|xx, yy, xy| {
        let gap = ((xx - yy).powi(2) + 4.0 * xy * xy).sqrt();
        ((xx + yy - gap) * 0.5).max(0.0)
    });
    let strongest = response.iter().copied().fold(0.0, f64::max);
    let threshold = strongest * quality_level;

    // Of neighbours with the same greatest response all are candidates, as in
    // OpenCV; the minimum distance then leaves one.
    let mut candidates: Vec<(usize, f64)> = (1..height.saturating_sub(1))
        .into_par_iter()
        .flat_map_iter(|y| {
            let response = &response;
            (y * width + 1..(y * width + width).saturating_sub(1)).filter_map(move |i| {
                let r = response[i];
                (r > 0.0 && r >= threshold && peak_at(response, width, i) != Peak::No)
                    .then_some((i, r))
            })
        })
        .collect();
    // Strongest first; of equal ones the last in raster order, as in OpenCV.
    candidates.par_sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(b.0.cmp(&a.0)));

    let mut corners = KeyPoints::new();
    let mut spacing = Spacing::new(width, height, min_distance);
    for (i, score) in candidates {
        if corners.len() >= max_corners {
            break;
        }
        let (x, y) = ((i % width) as f64, (i / width) as f64);
        if spacing.accept(x, y) {
            corners.push(KeyPoint::new(x, y).with_response(score));
        }
    }
    corners
}

/// The accepted points of an image in a grid of cells at least `min_distance`
/// wide, so that a new point is compared with nine cells and not with all.
struct Spacing {
    min_distance: f64,
    cell: f64,
    columns: usize,
    rows: usize,
    /// Per cell, the last point accepted there.
    head: Vec<Option<usize>>,
    /// Every accepted point, and the one accepted in its cell before it.
    points: Vec<(f64, f64, Option<usize>)>,
}

impl Spacing {
    fn new(width: usize, height: usize, min_distance: f64) -> Self {
        // No point is closer than a negative distance.
        let min_distance = min_distance.max(0.0);
        // A cell need not be larger than the image, whatever the distance.
        let cell = min_distance.max(4.0).min(width.max(height).max(4) as f64);
        let columns = (width as f64 / cell) as usize + 1;
        let rows = (height as f64 / cell) as usize + 1;
        Self {
            min_distance,
            cell,
            columns,
            rows,
            head: vec![None; columns * rows],
            points: Vec::new(),
        }
    }

    /// Add `(x, y)` unless it is closer than `min_distance` to a point added
    /// before.
    fn accept(&mut self, x: f64, y: f64) -> bool {
        let (column, row) = ((x / self.cell) as usize, (y / self.cell) as usize);
        for r in row.saturating_sub(1)..=(row + 1).min(self.rows - 1) {
            for c in column.saturating_sub(1)..=(column + 1).min(self.columns - 1) {
                let mut next = self.head[r * self.columns + c];
                while let Some(i) = next {
                    let (px, py, before) = self.points[i];
                    let (dx, dy) = (x - px, y - py);
                    if dx * dx + dy * dy < self.min_distance * self.min_distance {
                        return false;
                    }
                    next = before;
                }
            }
        }
        let head = &mut self.head[row * self.columns + column];
        self.points.push((x, y, *head));
        *head = Some(self.points.len() - 1);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn create_test_image_with_corners() -> GrayImage {
        let mut img = GrayImage::new(30, 30);
        for y in 0..30 {
            for x in 0..30 {
                let val = if (x < 10 && y < 10)
                    || (x > 19 && y < 10)
                    || (x < 10 && y > 19)
                    || (x > 19 && y > 19)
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
        GrayImage::from_pixel(30, 30, Luma([128]))
    }

    #[test]
    fn test_gftt_detect_finds_corners() {
        let img = create_test_image_with_corners();
        let kps = gftt_detect(&img, 100, 0.01, 5.0);
        assert!(!kps.keypoints.is_empty(), "Should detect corners");
    }

    /// Every crossing lies between pixels, so four pixels share the greatest
    /// response. All four used to reject each other and nothing was found.
    /// cv2 5.1 `goodFeaturesToTrack(im, 1000, 0.01, 5)` returns the lower right
    /// one of each: 144, 81 and 49 corners at the multiples of the square.
    #[test]
    fn gftt_finds_every_crossing_of_a_checkerboard() {
        for (square, count) in [(16u32, 144), (20, 81), (25, 49)] {
            let img = GrayImage::from_fn(200, 200, |x, y| {
                Luma([if (x / square + y / square) % 2 == 0 {
                    0
                } else {
                    255
                }])
            });
            let kps = gftt_detect(&img, 1000, 0.01, 5.0);
            assert_eq!(kps.len(), count, "square {square}");
            for kp in &kps.keypoints {
                let on_crossing = |v: f64| v > 0.0 && v % f64::from(square) == 0.0;
                assert!(on_crossing(kp.x) && on_crossing(kp.y), "{}, {}", kp.x, kp.y);
            }
            // Without a distance cv2 returns all four pixels of each and no other.
            let all = gftt_detect(&img, 1000, 0.01, 0.0);
            assert_eq!(all.len(), 4 * count, "square {square}");
        }
    }

    /// The grid must accept exactly the points that a comparison with every
    /// accepted point does.
    #[test]
    fn spacing_equals_the_comparison_with_all_points() {
        let mut state = 5u64;
        let mut next = move |m: u64| {
            state = (state * 1_103_515_245 + 12_345) & 0x7fff_ffff;
            ((state >> 16) % m) as f64
        };
        let points: Vec<(f64, f64)> = (0..3000).map(|_| (next(97), next(61))).collect();
        let mut none = Spacing::new(97, 61, -9.0);
        assert!(points.iter().all(|&(x, y)| none.accept(x, y)));
        for min_distance in [0.0, 1.0, 2.5, 4.0, 7.3, 40.0, 1e300, f64::INFINITY] {
            let mut spacing = Spacing::new(97, 61, min_distance);
            let mut kept: Vec<(f64, f64)> = Vec::new();
            for &(x, y) in &points {
                let near = |p: &(f64, f64)| {
                    (x - p.0).powi(2) + (y - p.1).powi(2) < min_distance * min_distance
                };
                let expect = !kept.iter().any(near);
                assert_eq!(spacing.accept(x, y), expect, "{min_distance}: {x}, {y}");
                if expect {
                    kept.push((x, y));
                }
            }
        }
    }

    #[test]
    fn test_gftt_detect_uniform_image() {
        let img = create_uniform_image();
        let kps = gftt_detect(&img, 100, 0.01, 5.0);
        assert!(
            kps.keypoints.is_empty(),
            "Uniform image should have no corners"
        );
    }

    #[test]
    fn test_gftt_detect_max_corners_limit() {
        let img = create_test_image_with_corners();
        let kps = gftt_detect(&img, 2, 0.01, 5.0);
        assert!(kps.keypoints.len() <= 2);
    }

    #[test]
    fn test_gftt_detect_min_distance() {
        let img = create_test_image_with_corners();
        let kps = gftt_detect(&img, 100, 0.01, 10.0);

        for i in 0..kps.keypoints.len() {
            for j in (i + 1)..kps.keypoints.len() {
                let dx = kps.keypoints[i].x - kps.keypoints[j].x;
                let dy = kps.keypoints[i].y - kps.keypoints[j].y;
                let dist = (dx * dx + dy * dy).sqrt();
                assert!(dist >= 10.0 || dist < 0.1);
            }
        }
    }

    #[test]
    fn test_gftt_detect_quality_level() {
        let img = create_test_image_with_corners();
        let kps_low = gftt_detect(&img, 100, 0.001, 5.0);
        let kps_high = gftt_detect(&img, 100, 0.5, 5.0);
        assert!(kps_low.keypoints.len() >= kps_high.keypoints.len());
    }

    #[test]
    fn test_gftt_keypoint_response() {
        let img = create_test_image_with_corners();
        let kps = gftt_detect(&img, 100, 0.01, 5.0);

        for kp in &kps.keypoints {
            assert!(kp.response > 0.0);
        }
    }
}
