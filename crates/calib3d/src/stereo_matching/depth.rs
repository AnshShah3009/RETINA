//! Depth estimation from disparity maps
//!
//! Convert disparity values to 3D depth and point clouds.

use super::{DisparityMap, StereoParams};
use cv_core::{CameraIntrinsics, Error, PointCloudf64 as PointCloud, project_point};
use nalgebra::{Matrix4, Point2, Point3, Vector4};
use rayon::prelude::*;

/// Compute depth map from disparity map
pub fn disparity_to_depth(disparity: &DisparityMap, params: &StereoParams) -> Vec<Option<f64>> {
    let size = (disparity.width * disparity.height) as usize;
    let mut depths = Vec::with_capacity(size);

    for y in 0..disparity.height {
        for x in 0..disparity.width {
            let d = disparity.get(x, y);

            // Filter invalid disparities. The matchers scan the inclusive range
            // min_disparity..=max_disparity, so max_disparity is valid.
            let depth = if d <= 0.0 || d > (disparity.max_disparity as f32) {
                None
            } else {
                params.disparity_to_depth(d as f64)
            };

            depths.push(depth);
        }
    }

    depths
}

/// Compute 3D point cloud from disparity map
pub fn disparity_to_pointcloud(
    disparity: &DisparityMap,
    left_image: &image::GrayImage,
    params: &StereoParams,
) -> cv_core::Result<PointCloud> {
    // The loop below indexes `left_image` with coordinates taken from
    // `disparity`, so a mismatch between the two would walk `get_pixel` off the
    // end of the image and panic. That mismatch is an ordinary caller mistake
    // (a matcher and an image from different captures), so it is reported as an
    // error instead. Validated up front, before any indexing happens.
    if left_image.width() != disparity.width || left_image.height() != disparity.height {
        return Err(Error::InvalidInput(format!(
            "disparity map is {}x{} but the left image is {}x{}; \
             they must have identical dimensions",
            disparity.width,
            disparity.height,
            left_image.width(),
            left_image.height()
        )));
    }

    let estimated_capacity = (disparity.width * disparity.height / 4) as usize;
    let mut points = Vec::with_capacity(estimated_capacity);
    let mut colors = Vec::with_capacity(estimated_capacity);

    for y in 0..disparity.height {
        for x in 0..disparity.width {
            let d = disparity.get(x, y);

            // Skip invalid disparities (matchers scan inclusive min..=max)
            if d <= 0.0 || d > (disparity.max_disparity as f32) {
                continue;
            }

            if let Some(depth) = params.disparity_to_depth(d as f64) {
                // Compute 3D coordinates using pinhole camera model
                let x_normalized = (x as f64 - params.cx) / params.focal_length;
                let y_normalized = (y as f64 - params.cy) / params.focal_length;

                let x_3d = x_normalized * depth;
                let y_3d = y_normalized * depth;
                let z_3d = depth;

                points.push(Point3::new(x_3d, y_3d, z_3d));

                // Get intensity as grayscale color (mapped to 0.0-1.0 Point3 for core PointCloud)
                let intensity = left_image.get_pixel(x, y)[0] as f64 / 255.0;
                colors.push(Point3::new(intensity, intensity, intensity));
            }
        }
    }

    PointCloud::new(points).with_colors(colors)
}

/// The point of every pixel of a disparity map in the frame of the rectified
/// left camera, `cv2.reprojectImageTo3D`, row by row. `q` comes from
/// [`stereo_rectify`](crate::stereo_rectify).
///
/// A pixel without a disparity, or with one that puts it at infinity, is NaN.
pub fn reproject_disparity(disparity: &DisparityMap, q: &Matrix4<f64>) -> Vec<[f32; 3]> {
    let width = (disparity.width as usize).max(1);
    let mut points = vec![[f32::NAN; 3]; disparity.data.len()];
    points
        .par_chunks_mut(width)
        .zip(disparity.data.par_chunks(width))
        .enumerate()
        .for_each(|(y, (points, row))| {
            for (x, (point, &d)) in points.iter_mut().zip(row).enumerate() {
                let p = q * Vector4::new(x as f64, y as f64, f64::from(d), 1.0);
                let at = [p.x / p.w, p.y / p.w, p.z / p.w].map(|v| v as f32);
                if at.iter().all(|v| v.is_finite()) {
                    *point = at;
                }
            }
        });
    points
}

/// Reproject 3D point to image coordinates
pub fn project_point_to_image(
    point: &Point3<f64>,
    params: &StereoParams,
) -> cv_core::Result<Point2<f64>> {
    // Construct CameraIntrinsics from stereo parameters
    // For stereo, fx=fy=focal_length, and width/height are unused in projection
    let intrinsics = CameraIntrinsics::new(
        params.focal_length,
        params.focal_length,
        params.cx,
        params.cy,
        0,
        0,
    );

    // Delegate to unified projection function (no extrinsics, no distortion for stereo)
    project_point(point, &intrinsics, None, None).ok_or_else(|| {
        Error::InvalidInput("Point depth (z) must be non-zero to project to image".to_string())
    })
}

/// Compute 3D coordinates from disparity
pub fn disparity_to_3d(
    x: u32,
    y: u32,
    disparity: f64,
    params: &StereoParams,
) -> Option<Point3<f64>> {
    if disparity.abs() < 1e-6 {
        return None;
    }

    let depth = (params.focal_length * params.baseline) / disparity;

    let x_normalized = (x as f64 - params.cx) / params.focal_length;
    let y_normalized = (y as f64 - params.cy) / params.focal_length;

    let x_3d = x_normalized * depth;
    let y_3d = y_normalized * depth;
    let z_3d = depth;

    Some(Point3::new(x_3d, y_3d, z_3d))
}

/// Filter point cloud by depth range
pub fn filter_pointcloud_by_depth(
    pointcloud: &PointCloud,
    min_depth: f64,
    max_depth: f64,
) -> cv_core::Result<PointCloud> {
    let mut filtered_points = Vec::with_capacity(pointcloud.points.len());
    let mut filtered_colors = Vec::with_capacity(pointcloud.points.len());

    for (i, point) in pointcloud.points.iter().enumerate() {
        let depth = point.z;
        if depth >= min_depth && depth <= max_depth {
            filtered_points.push(*point);
            if let Some(ref colors) = pointcloud.colors {
                filtered_colors.push(colors[i]);
            }
        }
    }

    let mut filtered = PointCloud::new(filtered_points);
    if !filtered_colors.is_empty() {
        filtered = filtered
            .with_colors(filtered_colors)
            .map_err(|e| Error::RuntimeError(format!("Core error: {}", e)))?;
    }
    Ok(filtered)
}

/// Compute depth statistics
pub fn compute_depth_stats(depths: &[Option<f64>]) -> Option<(f64, f64, f64)> {
    // **Non-finite depths must be dropped, not merely unwrapped.**
    //
    // `filter_map(|&d| d)` keeps `Some(NaN)` and `Some(inf)` because `Option` is
    // populated - they are not `None`. Measured on `[Some(1.0), Some(NaN),
    // Some(inf)]`, this returned:
    //
    //     Some((1.0, inf, NaN))
    //
    // A plausible-looking triple carrying NaN in the mean, and the failure is
    // **silent in a way that is easy to miss**: `f64::min` and `f64::max` return
    // the *non-NaN* operand, so `min` survives as a clean `1.0` while only the
    // mean is destroyed. Every component looked plausible individually.
    //
    // A depth of NaN or infinity is not a measurement, so it is excluded on the
    // same grounds as `None`.
    let valid_depths: Vec<f64> = depths
        .iter()
        .filter_map(|&d| d)
        .filter(|d| d.is_finite())
        .collect();

    if valid_depths.is_empty() {
        return None;
    }

    let min = valid_depths.iter().copied().fold(f64::INFINITY, f64::min);
    let max = valid_depths
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mean = valid_depths.iter().sum::<f64>() / valid_depths.len() as f64;

    Some((min, max, mean))
}

/// Export point cloud to PLY format
pub fn export_to_ply(pointcloud: &PointCloud, filename: &str) -> std::io::Result<()> {
    use std::fs::File;
    use std::io::Write;

    let mut file = File::create(filename)?;

    // Write PLY header
    writeln!(file, "ply")?;
    writeln!(file, "format ascii 1.0")?;
    writeln!(file, "element vertex {}", pointcloud.len())?;
    writeln!(file, "property float x")?;
    writeln!(file, "property float y")?;
    writeln!(file, "property float z")?;

    if pointcloud.colors.is_some() {
        writeln!(file, "property uchar red")?;
        writeln!(file, "property uchar green")?;
        writeln!(file, "property uchar blue")?;
    }

    writeln!(file, "end_header")?;

    // Write points
    for (i, point) in pointcloud.points.iter().enumerate() {
        if let Some(ref colors) = pointcloud.colors {
            let color = colors[i];
            let r = (color.x * 255.0) as u8;
            let g = (color.y * 255.0) as u8;
            let b = (color.z * 255.0) as u8;
            writeln!(
                file,
                "{} {} {} {} {} {}",
                point.x, point.y, point.z, r, g, b
            )?;
        } else {
            writeln!(file, "{} {} {}", point.x, point.y, point.z)?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stereo_matching::DisparityMap;

    #[test]
    fn test_disparity_to_depth() {
        let params = StereoParams::new(500.0, 0.1, 320.0, 240.0);

        // Create a simple disparity map
        let mut disparity = DisparityMap::new(10, 10, 0, 64);
        disparity.set(5, 5, 50.0);

        let depths = disparity_to_depth(&disparity, &params);

        // At position (5, 5), depth should be (500 * 0.1) / 50 = 1.0
        let idx = 5 * 10 + 5;
        assert_eq!(depths[idx], Some(1.0));
    }

    #[test]
    fn test_disparity_to_depth_includes_max_disparity() {
        let params = StereoParams::new(500.0, 0.1, 320.0, 240.0);
        let mut disparity = DisparityMap::new(2, 1, 0, 10);
        disparity.set(0, 0, 10.0); // == max_disparity -> valid (matchers scan ^..=)
        disparity.set(1, 0, 11.0); // > max_disparity -> invalid

        let depths = disparity_to_depth(&disparity, &params);
        assert_eq!(depths[0], Some(500.0 * 0.1 / 10.0));
        assert_eq!(depths[1], None);
    }

    #[test]
    fn test_disparity_to_3d() {
        let params = StereoParams::new(500.0, 0.1, 320.0, 240.0);

        // At center point with disparity 50
        let point = disparity_to_3d(320, 240, 50.0, &params);

        assert!(point.is_some());
        let p = point.unwrap();

        // At center (cx, cy), x_normalized and y_normalized are 0
        // So x_3d and y_3d should be 0
        assert!((p.x).abs() < 1e-6);
        assert!((p.y).abs() < 1e-6);
        assert!((p.z - 1.0).abs() < 1e-6); // depth = 1.0
    }

    #[test]
    fn test_pointcloud_filtering() {
        let mut pc = PointCloud::new(Vec::new());

        pc.points.push(Point3::new(1.0, 2.0, 0.5)); // Too close
        pc.points.push(Point3::new(2.0, 3.0, 2.0)); // Valid
        pc.points.push(Point3::new(3.0, 4.0, 5.0)); // Too far

        let filtered = filter_pointcloud_by_depth(&pc, 1.0, 3.0).unwrap();

        assert_eq!(filtered.len(), 1);
        assert!((filtered.points[0].z - 2.0).abs() < 1e-6);
    }
}
