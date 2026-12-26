//! Stereo rectification
//!
//! Rectify stereo image pairs so that epipolar lines are horizontal
//! and aligned, making stereo matching much simpler.

use cv_core::Result;
use cv_core::{CameraIntrinsics, Pose};
use image::GrayImage;
use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;

/// Stereo rectification result
#[derive(Debug, Clone)]
pub struct RectificationResult {
    pub left_rectified: GrayImage,
    pub right_rectified: GrayImage,
    pub left_map_x: Vec<f32>,
    pub left_map_y: Vec<f32>,
    pub right_map_x: Vec<f32>,
    pub right_map_y: Vec<f32>,
    pub new_intrinsics: CameraIntrinsics,
}

/// Rectify stereo pair using calibration parameters
pub fn rectify_stereo_pair(
    left: &GrayImage,
    right: &GrayImage,
    left_intrinsics: &CameraIntrinsics,
    right_intrinsics: &CameraIntrinsics,
    left_extrinsics: &Pose,
    right_extrinsics: &Pose,
) -> Result<RectificationResult> {
    // Compute rectification transforms
    let (left_rect_matrix, right_rect_matrix, new_intrinsics) = compute_rectification_transforms(
        left_intrinsics,
        right_intrinsics,
        left_extrinsics,
        right_extrinsics,
    )?;

    // Create rectification maps
    let (left_map_x, left_map_y) = create_rectification_map(
        left.width(),
        left.height(),
        left_intrinsics,
        &left_rect_matrix,
        &new_intrinsics,
    )?;

    let (right_map_x, right_map_y) = create_rectification_map(
        right.width(),
        right.height(),
        right_intrinsics,
        &right_rect_matrix,
        &new_intrinsics,
    )?;

    // Remap images
    let left_rectified = remap_image(left, &left_map_x, &left_map_y);
    let right_rectified = remap_image(right, &right_map_x, &right_map_y);

    Ok(RectificationResult {
        left_rectified,
        right_rectified,
        left_map_x,
        left_map_y,
        right_map_x,
        right_map_y,
        new_intrinsics,
    })
}

/// Compute rectification transforms for both cameras
fn compute_rectification_transforms(
    left_intrinsics: &CameraIntrinsics,
    right_intrinsics: &CameraIntrinsics,
    left_extrinsics: &Pose,
    right_extrinsics: &Pose,
) -> Result<(Matrix3<f64>, Matrix3<f64>, CameraIntrinsics)> {
    // Relative rotation mapping left-camera coordinates to right-camera
    // coordinates: X_right = M · X_left.
    let r_left = left_extrinsics.rotation_matrix();
    let r_right = right_extrinsics.rotation_matrix();
    let m = r_right * r_left.transpose();

    // Camera centers under the world→camera convention (X_c = R·X_w + t ⇒ C = −Rᵀ·t).
    let c_left = -r_left.transpose() * left_extrinsics.translation;
    let c_right = -r_right.transpose() * right_extrinsics.translation;

    // Baseline direction (left → right) in the left camera's frame.
    let b_left = r_left * (c_right - c_left);
    if b_left.norm() <= 1e-12 {
        return Err(cv_core::Error::AlgorithmError(
            "stereo rectification requires a non-zero baseline".into(),
        ));
    }
    let ex_l = b_left.normalize();

    // Rows of R₁ are the new basis: baseline → +x (epipole at infinity),
    // old optical axis kept as the new +z (scene stays in front).
    let k = Vector3::new(0.0, 0.0, 1.0);
    let mut ey_l = k.cross(&ex_l);
    if ey_l.norm() < 1e-6 {
        // Baseline nearly parallel to the optical axis; fall back to +y.
        ey_l = Vector3::new(0.0, 1.0, 0.0).cross(&ex_l);
    }
    let ey_l = ey_l.normalize();
    let ez_l = ex_l.cross(&ey_l).normalize();
    let left_rect_rotation = Matrix3::from_columns(&[ex_l, ey_l, ez_l]).transpose();

    // Right camera shares the same world-frame axes expressed through M:
    // O_right = R₂·R_right = R₁·Mᵀ·R_right = R₁·R_left = O_left ⇒ parallel axes.
    let right_rect_rotation = left_rect_rotation * m.transpose();

    // New common intrinsics (average of both)
    let new_intrinsics = CameraIntrinsics::new(
        (left_intrinsics.fx + right_intrinsics.fx) / 2.0,
        (left_intrinsics.fy + right_intrinsics.fy) / 2.0,
        (left_intrinsics.cx + right_intrinsics.cx) / 2.0,
        (left_intrinsics.cy + right_intrinsics.cy) / 2.0,
        left_intrinsics.width,
        left_intrinsics.height,
    );

    Ok((left_rect_rotation, right_rect_rotation, new_intrinsics))
}

/// Convert intrinsics to matrix form
fn intrinsics_matrix(intrinsics: &CameraIntrinsics) -> Matrix3<f64> {
    Matrix3::new(
        intrinsics.fx,
        0.0,
        intrinsics.cx,
        0.0,
        intrinsics.fy,
        intrinsics.cy,
        0.0,
        0.0,
        1.0,
    )
}

/// Create rectification map for remapping
///
/// `rect_rotation` is the pure rectifying ROTATION (orthonormal). The inverse
/// mapping chain is: dest pixel → normalized ray via new intrinsics →
/// un-rotate with Rᵀ → project with the ORIGINAL intrinsics.
fn create_rectification_map(
    width: u32,
    height: u32,
    intrinsics: &CameraIntrinsics,
    rect_rotation: &Matrix3<f64>,
    new_intrinsics: &CameraIntrinsics,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let size = (width * height) as usize;
    let mut map_x = vec![0.0f32; size];
    let mut map_y = vec![0.0f32; size];

    // Not the identity: that means "the new camera has no intrinsics", so every
    // destination pixel is treated as already normalised and the whole frame
    // rectifies to a single point - while still mapping inside the source image,
    // so no bounds check objects.
    let new_intrinsics_mat = intrinsics_matrix(new_intrinsics);
    let inv_new_intrinsics = new_intrinsics_mat.try_inverse().ok_or_else(|| {
        cv_core::Error::InvalidInput(format!(
            "rectify_stereo_pair: new intrinsics are singular (fx={}, fy={})",
            new_intrinsics.fx, new_intrinsics.fy
        ))
    })?;
    // Orthonormal: inverse is the transpose.
    let inv_rect = rect_rotation.transpose();

    for y in 0..height {
        for x in 0..width {
            // Destination coordinates
            let dest = Vector3::new(x as f64, y as f64, 1.0);

            // Convert to normalized coordinates in new camera
            let norm = inv_new_intrinsics * dest;

            // Apply inverse rectification to get to original camera
            let original = inv_rect * norm;

            // Apply original intrinsics
            let src_pixel = intrinsics_matrix(intrinsics) * original;

            let idx = (y * width + x) as usize;
            if src_pixel[2] > 1e-10 {
                map_x[idx] = (src_pixel[0] / src_pixel[2]) as f32;
                map_y[idx] = (src_pixel[1] / src_pixel[2]) as f32;
            } else {
                // Point behind / on the plane of the rectified camera: mark
                // invalid so remap does not sample pixel (0,0).
                map_x[idx] = -1.0;
                map_y[idx] = -1.0;
            }
        }
    }

    Ok((map_x, map_y))
}

/// Remap image using coordinate maps.
///
/// Linear sampling matches `cv_imgproc` remap: each tap outside the source is
/// the constant border (0), and the blend is rounded half-to-even.
fn remap_image(src: &GrayImage, map_x: &[f32], map_y: &[f32]) -> GrayImage {
    let width = src.width();
    let height = src.height();
    let mut dst = GrayImage::new(width, height);

    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) as usize;
            let value = bilinear_interpolate(src, map_x[idx], map_y[idx]);
            dst.put_pixel(x, y, image::Luma([value]));
        }
    }

    dst
}

/// Bilinear sample with a constant-0 border, then half-to-even quantisation.
///
/// `floor` is kept as a signed coordinate. Casting a negative floor to `u32`
/// wraps to `u32::MAX`, and `(-0.1) as i32` is 0, so a truncating inside test
/// used to accept that sample and then index off the image.
fn bilinear_interpolate(img: &GrayImage, x: f32, y: f32) -> u8 {
    let x0 = x.floor() as i64;
    let y0 = y.floor() as i64;
    let x1 = x0.saturating_add(1);
    let y1 = y0.saturating_add(1);
    let dx = x - x0 as f32;
    let dy = y - y0 as f32;

    let i00 = sample_constant_border(img, x0, y0);
    let i10 = sample_constant_border(img, x1, y0);
    let i01 = sample_constant_border(img, x0, y1);
    let i11 = sample_constant_border(img, x1, y1);

    // Same association as imgproc's bilinear lerp.
    let v0 = i00 * (1.0 - dx) + i10 * dx;
    let v1 = i01 * (1.0 - dx) + i11 * dx;
    let value = v0 * (1.0 - dy) + v1 * dy;

    value.round_ties_even().clamp(0.0, 255.0) as u8
}

fn sample_constant_border(img: &GrayImage, x: i64, y: i64) -> f32 {
    if x < 0 || y < 0 || x > u32::MAX as i64 || y > u32::MAX as i64 {
        return 0.0;
    }
    let (x, y) = (x as u32, y as u32);
    if x >= img.width() || y >= img.height() {
        0.0
    } else {
        img.get_pixel(x, y)[0] as f32
    }
}

/// By how many rows a stereo pair misses being rectified: the median over the image.
///
/// Compares blocks of the left image, at eight places in each of `num_checks`
/// rows, with the right image at up to 8 rows above and below and 64 columns to
/// either side. 0 means that matches lie on the same row; the horizontal
/// distance is the disparity and does not matter. Errors of more than 8 rows
/// come out wrong.
///
/// Infinite if nothing can be compared: blocks in which the rows look alike and
/// blocks without a good match do not count.
///
/// ```
/// use cv_calib3d::stereo_matching::check_rectification_quality;
/// use image::{GrayImage, Luma};
///
/// let view = |dx: u32, dy: u32| GrayImage::from_fn(200, 100, |x, y| {
///     let (x, y) = (f64::from(x + dx), f64::from(y + dy));
///     Luma([(128.0 + 60.0 * (0.3 * x + 0.2 * y).sin() + 60.0 * (0.4 * y).cos()) as u8])
/// });
/// assert_eq!(check_rectification_quality(&view(0, 0), &view(5, 0), 6), 0.0);
/// assert_eq!(check_rectification_quality(&view(0, 0), &view(5, 2), 6), 2.0);
/// ```
pub fn check_rectification_quality(left: &GrayImage, right: &GrayImage, num_checks: usize) -> f64 {
    const PLACES: usize = 8;
    let (width, height) = (left.width() as usize, left.height() as usize);
    if num_checks == 0 || width < BLOCK || height < BLOCK {
        return f64::INFINITY;
    }
    let num_checks = num_checks.min(height - BLOCK + 1);
    // The first and the last block touch the border.
    let spread = |i: usize, n: usize, length: usize| i * (length - BLOCK) / (n - 1).max(1);
    let mut errors: Vec<f64> = (0..num_checks * PLACES)
        .into_par_iter()
        .filter_map(|i| {
            let x = spread(i % PLACES, PLACES, width);
            let y = spread(i / PLACES, num_checks, height);
            row_error(left, right, x, y)
        })
        .collect();
    if errors.is_empty() {
        return f64::INFINITY;
    }
    // Not the mean: a block whose counterpart the right camera does not see may
    // resemble another one anywhere.
    errors.sort_by(f64::total_cmp);
    0.5 * (errors[(errors.len() - 1) / 2] + errors[errors.len() / 2])
}

/// Side of the blocks that [`check_rectification_quality`] compares.
const BLOCK: usize = 15;

/// The grey levels of a block less their mean, and the root of the sum of their squares.
fn centered_block(img: &GrayImage, x: usize, y: usize) -> ([f64; BLOCK * BLOCK], f64) {
    let (width, data) = (img.width() as usize, img.as_raw());
    let mut block = [0.0; BLOCK * BLOCK];
    for (row, out) in block.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
        let start = (y + row) * width + x;
        for (out, &v) in out.iter_mut().zip(&data[start..start + BLOCK]) {
            *out = f64::from(v);
        }
    }
    let mean = block.iter().sum::<f64>() / block.len() as f64;
    block.iter_mut().for_each(|v| *v -= mean);
    let norm = block.iter().map(|v| v * v).sum::<f64>().sqrt();
    (block, norm)
}

/// How many rows the best match of the block at (`x`, `y`) of the left image is away in the
/// right one.
fn row_error(left: &GrayImage, right: &GrayImage, x: usize, y: usize) -> Option<f64> {
    /// Least standard deviation of a block, and least mean difference between its rows.
    const TEXTURE: f64 = 2.0;
    const GOOD: f64 = 0.8;
    let (block, norm) = centered_block(left, x, y);
    let below = block[BLOCK..].iter().zip(&block);
    let differ = below.map(|(a, b)| (a - b).abs()).sum::<f64>() / (BLOCK * (BLOCK - 1)) as f64;
    if norm < TEXTURE * BLOCK as f64 || differ < TEXTURE {
        return None;
    }
    let inside = |at: i64, length: u32| (0..=i64::from(length) - BLOCK as i64).contains(&at);
    let mut best = (GOOD, None);
    // Near rows first, which win a tie.
    for distance in 0..=8i64 {
        for v in [y as i64 - distance, y as i64 + distance] {
            for u in x as i64 - 64..=x as i64 + 64 {
                if !inside(u, right.width()) || !inside(v, right.height()) {
                    continue;
                }
                let (other, other_norm) = centered_block(right, u as usize, v as usize);
                if other_norm < TEXTURE * BLOCK as f64 {
                    continue;
                }
                let product: f64 = block.iter().zip(&other).map(|(a, b)| a * b).sum();
                let correlation = product / (norm * other_norm);
                if correlation > best.0 {
                    best = (correlation, Some(distance as f64));
                }
            }
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    #[test]
    fn remap_linear_half_up_and_negative_sample_uses_border() {
        // Pixels [0, 1]. x = 0.6 is the linear blend 0.6, which imgproc rounds
        // half-to-even to 1; truncating `as u8` yields 0. x = -0.1 is outside,
        // so the constant border fill is the sample — `(-0.1) as i32` is 0 and
        // used to pass the inside test, then `floor` cast to `u32::MAX`.
        let mut img = GrayImage::new(2, 1);
        img.put_pixel(0, 0, Luma([0]));
        img.put_pixel(1, 0, Luma([1]));

        let rounded = remap_image(&img, &[0.6, 0.0], &[0.0, 0.0]);
        assert_eq!(rounded.get_pixel(0, 0)[0], 1);

        let outside = remap_image(&img, &[-0.1, 0.0], &[0.0, 0.0]);
        assert_eq!(outside.get_pixel(0, 0)[0], 0);
    }

    #[test]
    fn test_bilinear_interpolation() {
        let mut img = GrayImage::new(2, 2);
        img.put_pixel(0, 0, Luma([0]));
        img.put_pixel(1, 0, Luma([255]));
        img.put_pixel(0, 1, Luma([255]));
        img.put_pixel(1, 1, Luma([0]));

        // Center point should be average
        let val = bilinear_interpolate(&img, 0.5, 0.5);
        assert!(val > 120 && val < 140, "Center should be around 127");
    }

    /// A texture of waves, moved right by `dx` and down by `dy`.
    fn waves(dx: f64, dy: f64) -> GrayImage {
        GrayImage::from_fn(300, 120, |x, y| {
            let (x, y) = (f64::from(x) - dx, f64::from(y) - dy);
            let sum = 40.0 * (0.23 * x + 0.31 * y).sin()
                + 40.0 * (0.17 * x - 0.39 * y + 1.0).sin()
                + 30.0 * (0.41 * x + 0.12 * y + 2.0).sin();
            Luma([(128.5 + sum) as u8])
        })
    }

    #[test]
    fn rectification_quality_is_the_error_between_the_rows() {
        let left = waves(0.0, 0.0);
        let quality = |right: &GrayImage| check_rectification_quality(&left, right, 10);
        assert_eq!(quality(&left), 0.0);
        // A disparity is no error.
        assert_eq!(quality(&waves(-20.0, 0.0)), 0.0);
        assert_eq!(quality(&waves(-20.0, 3.0)), 3.0);
        assert_eq!(quality(&waves(12.0, -5.0)), 5.0);
        // Neither is another exposure.
        let darker = GrayImage::from_fn(300, 120, |x, y| Luma([left.get_pixel(x, y)[0] / 2 + 20]));
        assert_eq!(quality(&darker), 0.0);
    }

    #[test]
    fn rectification_quality_needs_rows_that_differ() {
        let flat = GrayImage::from_pixel(300, 50, Luma([200]));
        let ramp = GrayImage::from_fn(300, 50, |x, _| Luma([(140.0 + 0.35 * f64::from(x)) as u8]));
        for image in [&flat, &ramp, &GrayImage::new(5, 5), &GrayImage::new(0, 0)] {
            assert_eq!(check_rectification_quality(image, image, 10), f64::INFINITY);
        }
        assert_eq!(
            check_rectification_quality(&waves(0.0, 0.0), &waves(0.0, 0.0), 0),
            f64::INFINITY
        );
    }

    #[test]
    fn test_stereo_rectify_scanline_alignment() {
        // Create two synthetic cameras separated by a pure horizontal translation.
        // After rectification, corresponding 3D points projected into both views
        // should have the same y-coordinate.
        use nalgebra::{Matrix3, Point3, Vector3};

        let intrinsics = CameraIntrinsics::new(500.0, 500.0, 160.0, 120.0, 320, 240);

        // Left camera at origin, right camera translated 0.1m along x.
        let left_extrinsics = Pose::identity();
        let right_extrinsics = Pose::new(Matrix3::identity(), Vector3::new(0.1, 0.0, 0.0));

        let width = 320u32;
        let height = 240u32;
        let left_img = GrayImage::from_pixel(width, height, Luma([128]));
        let right_img = GrayImage::from_pixel(width, height, Luma([128]));

        let result = rectify_stereo_pair(
            &left_img,
            &right_img,
            &intrinsics,
            &intrinsics,
            &left_extrinsics,
            &right_extrinsics,
        )
        .expect("rectification should succeed");

        // Generate 3D world points in front of both cameras.
        let world_points = vec![
            Point3::new(0.0, 0.0, 3.0),
            Point3::new(0.5, 0.3, 4.0),
            Point3::new(-0.3, -0.2, 2.5),
            Point3::new(0.1, -0.4, 5.0),
        ];

        // For each world point, compute where it lands in the rectified left
        // and right images, and verify the y-coordinates match.
        for pt in &world_points {
            // Project into left camera (at identity)
            let left_px = intrinsics.project(pt);
            let lx = left_px.x.round() as i32;
            let ly = left_px.y.round() as i32;
            if lx < 0 || lx >= width as i32 || ly < 0 || ly >= height as i32 {
                continue;
            }

            // Project into right camera (translated along x)
            let pt_right = Point3::new(pt.x - 0.1, pt.y, pt.z);
            let right_px = intrinsics.project(&pt_right);
            let rx = right_px.x.round() as i32;
            let ry = right_px.y.round() as i32;
            if rx < 0 || rx >= width as i32 || ry < 0 || ry >= height as i32 {
                continue;
            }

            // The rectification maps go from rectified -> original, so we
            // search for the rectified coordinates that map closest to our
            // original pixel coordinates.
            let mut best_ly_rect = -1.0f32;
            let mut best_ry_rect = -1.0f32;
            let mut best_l_dist = f32::MAX;
            let mut best_r_dist = f32::MAX;

            for ry_rect in 0..height {
                for rx_rect in 0..width {
                    let idx = (ry_rect * width + rx_rect) as usize;
                    let dl = (result.left_map_x[idx] - lx as f32).powi(2)
                        + (result.left_map_y[idx] - ly as f32).powi(2);
                    if dl < best_l_dist {
                        best_l_dist = dl;
                        best_ly_rect = ry_rect as f32;
                    }
                    let dr = (result.right_map_x[idx] - rx as f32).powi(2)
                        + (result.right_map_y[idx] - ry as f32).powi(2);
                    if dr < best_r_dist {
                        best_r_dist = dr;
                        best_ry_rect = ry_rect as f32;
                    }
                }
            }

            // After rectification, the y-coordinates of corresponding points
            // should be equal (scanline alignment).
            let y_diff = (best_ly_rect - best_ry_rect).abs();
            assert!(
                y_diff <= 2.0,
                "Scanline alignment violated for {:?}: left_y_rect={}, right_y_rect={}, diff={}",
                pt,
                best_ly_rect,
                best_ry_rect,
                y_diff
            );
        }
    }
}
