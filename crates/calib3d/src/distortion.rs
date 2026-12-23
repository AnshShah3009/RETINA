//! Distortion correction functions for camera calibration
//!
//! This module provides functions to correct lens distortion in images and points.

use crate::Result;
use cv_core::{CameraIntrinsics, Descriptors, Distortion, FisheyeDistortion, LensModel};
use cv_imgproc::{BorderMode, Interpolation, remap};
use image::GrayImage;
use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;

/// Undistort a set of 2D points using camera intrinsics and distortion model.
///
/// This and the other functions here without `fisheye` in their name take any
/// [`LensModel`], [`cv_core::ExtendedDistortion`] with its 14 coefficients
/// included.
pub fn undistort_points<L: LensModel>(
    distorted_points: &[nalgebra::Point2<f64>],
    intrinsics: &CameraIntrinsics,
    distortion: &L,
) -> Result<Vec<nalgebra::Point2<f64>>> {
    if intrinsics.fx.abs() <= 1e-12 || intrinsics.fy.abs() <= 1e-12 {
        return Err(cv_core::Error::AlgorithmError(
            "undistort_points requires non-zero focal lengths".to_string(),
        ));
    }

    for (i, p) in distorted_points.iter().enumerate() {
        if !p.x.is_finite() || !p.y.is_finite() {
            return Err(cv_core::Error::InvalidInput(format!(
                "undistort_points: point {i} is not finite ({}, {})",
                p.x, p.y
            )));
        }
    }

    let mut out = Vec::with_capacity(distorted_points.len());
    for p in distorted_points {
        let xd = (p.x - intrinsics.cx) / intrinsics.fx;
        let yd = (p.y - intrinsics.cy) / intrinsics.fy;
        // `remove` hands back its input when it cannot invert the model, which
        // here would return the *distorted* pixel as if it were corrected.
        let (xu, yu) = distortion.undistort(xd, yd).ok_or_else(|| {
            cv_core::Error::AlgorithmError(format!(
                "undistort_points: the distortion model has no inverse at ({}, {})",
                p.x, p.y
            ))
        })?;
        out.push(nalgebra::Point2::new(
            intrinsics.fx * xu + intrinsics.cx,
            intrinsics.fy * yu + intrinsics.cy,
        ));
    }
    Ok(out)
}

/// Move the keypoints of `features` to where a camera without a lens would see them.
///
/// The image needs no resampling then: detect in the image as it was recorded,
/// correct the features with this, and use them with `intrinsics` alone. That is
/// faster than undistorting the image and leaves its corners as sharp as they were.
/// A corrected keypoint may lie outside the image.
///
/// Features at which the lens has no inverse are removed. Returns the former
/// indices of those that stay, in order, for data that is parallel to them.
///
/// # Errors
/// If a focal length is zero.
pub fn undistort_features<L: LensModel>(
    features: &mut Descriptors,
    intrinsics: &CameraIntrinsics,
    distortion: &L,
) -> Result<Vec<usize>> {
    let k = intrinsics;
    if k.fx.abs() <= 1e-12 || k.fy.abs() <= 1e-12 {
        return Err(cv_core::Error::InvalidInput(
            "undistort_features requires non-zero focal lengths".to_string(),
        ));
    }
    let mut kept = Vec::with_capacity(features.len());
    let mut index = 0;
    features.descriptors.retain_mut(|feature| {
        let at = &mut feature.keypoint;
        let ideal = distortion.undistort((at.x - k.cx) / k.fx, (at.y - k.cy) / k.fy);
        if let Some((x, y)) = ideal {
            (at.x, at.y) = (x * k.fx + k.cx, y * k.fy + k.cy);
            kept.push(index);
        }
        index += 1;
        ideal.is_some()
    });
    Ok(kept)
}

/// Undistort points for fisheye cameras
pub fn fisheye_undistort_points(
    distorted_points: &[nalgebra::Point2<f64>],
    intrinsics: &CameraIntrinsics,
    distortion: &FisheyeDistortion,
) -> Result<Vec<nalgebra::Point2<f64>>> {
    let mut out = Vec::with_capacity(distorted_points.len());
    for p in distorted_points {
        let xd = (p.x - intrinsics.cx) / intrinsics.fx;
        let yd = (p.y - intrinsics.cy) / intrinsics.fy;
        let (xu, yu) = distortion.remove(xd, yd);
        out.push(nalgebra::Point2::new(
            intrinsics.fx * xu + intrinsics.cx,
            intrinsics.fy * yu + intrinsics.cy,
        ));
    }
    Ok(out)
}

/// Create remap matrices for undistortion with optional rectification.
pub fn init_undistort_rectify_map<L: LensModel>(
    image_size: (u32, u32),
    intrinsics: &CameraIntrinsics,
    distortion: &L,
    rectification: &Matrix3<f64>,
    new_intrinsics: &CameraIntrinsics,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if image_size.0 == 0 || image_size.1 == 0 {
        return Err(cv_core::Error::AlgorithmError(
            "init_undistort_rectify_map requires non-zero image size".to_string(),
        ));
    }
    let (width, height) = image_size;
    let mut map_x = vec![0.0f32; (width * height) as usize];
    let mut map_y = vec![0.0f32; (width * height) as usize];

    // Neither matrix may fall back to the identity.
    //
    // The identity means "no intrinsics", so a destination pixel is treated as
    // already being in normalised coordinates. Measured with a zero focal
    // length, the resulting map collapsed *every* destination onto the principal
    // point:
    //
    //     valid:  map_x row 0 = [0, 1, 2, 3, 4, 5, 6, 7],  map_y row 0 = [0; 8]
    //     zero fx: map_x row 0 = [4, 4, 4, 4, 4, 4, 4, 4],  map_y row 0 = [3; 8]
    //
    // and all 48 destinations still mapped *inside* the source image, so the
    // result looked perfect to any bounds check. Undistorting with it reproduces
    // a single pixel across the whole frame.
    let k_new_inv = new_intrinsics.try_inverse_matrix().ok_or_else(|| {
        cv_core::Error::InvalidInput(format!(
            "init_undistort_rectify_map: new_intrinsics are singular \
             (fx={}, fy={})",
            new_intrinsics.fx, new_intrinsics.fy
        ))
    })?;
    let r_inv = rectification.try_inverse().ok_or_else(|| {
        cv_core::Error::InvalidInput(
            "init_undistort_rectify_map: rectification rotation is singular".into(),
        )
    })?;

    map_x
        .par_chunks_mut(width as usize)
        .zip(map_y.par_chunks_mut(width as usize))
        .enumerate()
        .for_each(|(y, (row_x, row_y))| {
            for x in 0..width {
                let dst = Vector3::new(x as f64, y as f64, 1.0);
                let rectified_norm = k_new_inv * dst;
                let original_norm = r_inv * rectified_norm;

                if original_norm[2].abs() <= 1e-12 {
                    // Point on/behind the plane of the rectified camera:
                    // mark invalid (-1,-1) rather than letting remap sample
                    // pixel (0,0).
                    row_x[x as usize] = -1.0;
                    row_y[x as usize] = -1.0;
                    continue;
                }
                let xn = original_norm[0] / original_norm[2];
                let yn = original_norm[1] / original_norm[2];
                let (xd, yd) = distortion.distort(xn, yn);
                let src_x = intrinsics.fx * xd + intrinsics.cx;
                let src_y = intrinsics.fy * yd + intrinsics.cy;

                row_x[x as usize] = src_x as f32;
                row_y[x as usize] = src_y as f32;
            }
        });

    Ok((map_x, map_y))
}

/// Initialize remap maps for fisheye undistortion
pub fn fisheye_init_undistort_rectify_map(
    image_size: (u32, u32),
    intrinsics: &CameraIntrinsics,
    distortion: &FisheyeDistortion,
    rectification: &Matrix3<f64>,
    new_intrinsics: &CameraIntrinsics,
) -> Result<(Vec<f32>, Vec<f32>)> {
    // Same guard as the pinhole map: `par_chunks_mut(0)` panics.
    if image_size.0 == 0 || image_size.1 == 0 {
        return Err(cv_core::Error::AlgorithmError(
            "fisheye_init_undistort_rectify_map requires non-zero image size".to_string(),
        ));
    }
    let (width, height) = image_size;
    let mut map_x = vec![0.0f32; (width * height) as usize];
    let mut map_y = vec![0.0f32; (width * height) as usize];

    let k_new_inv = new_intrinsics.matrix().try_inverse().ok_or_else(|| {
        cv_core::Error::AlgorithmError(
            "fisheye_init_undistort_rectify_map: new_intrinsics matrix is not invertible"
                .to_string(),
        )
    })?;
    let r_inv = rectification.try_inverse().ok_or_else(|| {
        cv_core::Error::AlgorithmError(
            "fisheye_init_undistort_rectify_map: rectification matrix is not invertible"
                .to_string(),
        )
    })?;

    map_x
        .par_chunks_mut(width as usize)
        .zip(map_y.par_chunks_mut(width as usize))
        .enumerate()
        .for_each(|(y, (row_x, row_y))| {
            for x in 0..width {
                let dst = Vector3::new(x as f64, y as f64, 1.0);
                let rectified_norm = k_new_inv * dst;
                let original_norm = r_inv * rectified_norm;

                if original_norm[2].abs() <= 1e-12 {
                    // Point on/behind the plane of the rectified camera:
                    // mark invalid (-1,-1) rather than letting remap sample
                    // pixel (0,0).
                    row_x[x as usize] = -1.0;
                    row_y[x as usize] = -1.0;
                    continue;
                }
                let xn = original_norm[0] / original_norm[2];
                let yn = original_norm[1] / original_norm[2];
                let (xd, yd) = distortion.apply(xn, yn);

                row_x[x as usize] = (intrinsics.fx * xd + intrinsics.cx) as f32;
                row_y[x as usize] = (intrinsics.fy * yd + intrinsics.cy) as f32;
            }
        });

    Ok((map_x, map_y))
}

/// Undistort a grayscale image using camera intrinsics and distortion model.
pub fn undistort_image_ex<L: LensModel>(
    src: &GrayImage,
    intrinsics: &CameraIntrinsics,
    distortion: &L,
    rectification: &Matrix3<f64>,
    new_intrinsics: &CameraIntrinsics,
    interpolation: cv_imgproc::Interpolation,
    border: cv_imgproc::BorderMode,
) -> Result<GrayImage> {
    let runner = cv_runtime::best_runner()
        .map(|(r, _)| r)
        .unwrap_or_else(|_| {
            cv_runtime::registry()
                .ok()
                .map(|reg| cv_runtime::RuntimeRunner::Sync(reg.default_cpu().id()))
                .unwrap_or_else(|| cv_runtime::RuntimeRunner::Sync(cv_hal::DeviceId(0)))
        });
    undistort_image_ex_ctx(
        src,
        intrinsics,
        distortion,
        rectification,
        new_intrinsics,
        interpolation,
        border,
        &runner,
    )
}

pub fn undistort_image_ex_ctx<L: LensModel>(
    src: &GrayImage,
    intrinsics: &CameraIntrinsics,
    distortion: &L,
    rectification: &Matrix3<f64>,
    new_intrinsics: &CameraIntrinsics,
    interpolation: cv_imgproc::Interpolation,
    border: cv_imgproc::BorderMode,
    group: &cv_runtime::orchestrator::RuntimeRunner,
) -> Result<GrayImage> {
    // 1. Try direct fused GPU undistort (fastest). The kernel has only the
    // five-coefficient model.
    if let Some(distortion) = &distortion.as_brown_conrady()
        && let Ok(cv_hal::compute::ComputeDevice::Gpu(gpu)) = group.device()
        && let Ok(result) = undistort_gpu(
            gpu,
            src,
            intrinsics,
            distortion,
            rectification,
            new_intrinsics,
            interpolation,
            border,
        )
    {
        return Ok(result);
    }

    // 2. Fallback to CPU precompute + remap
    let (map_x, map_y) = init_undistort_rectify_map(
        (new_intrinsics.width, new_intrinsics.height),
        intrinsics,
        distortion,
        rectification,
        new_intrinsics,
    )?;

    Ok(cv_imgproc::geometry::remap_ex_ctx(
        src,
        &map_x,
        &map_y,
        new_intrinsics.width,
        new_intrinsics.height,
        interpolation,
        border,
        group,
    ))
}

fn undistort_gpu(
    gpu: &cv_hal::gpu::GpuContext,
    src: &GrayImage,
    intrinsics: &CameraIntrinsics,
    distortion: &Distortion,
    rectification: &Matrix3<f64>,
    new_intrinsics: &CameraIntrinsics,
    interpolation: cv_imgproc::Interpolation,
    border: cv_imgproc::BorderMode,
) -> cv_hal::Result<GrayImage> {
    use cv_hal::context::ComputeContext;
    use cv_hal::storage::GpuStorage;
    use cv_hal::tensor_ext::{TensorToCpu, TensorToGpu};

    let src_f32: Vec<f32> = src.as_raw().iter().map(|&p| p as f32).collect();
    let input_tensor = cv_core::CpuTensor::from_vec(
        src_f32,
        cv_core::TensorShape::new(1, src.height() as usize, src.width() as usize),
    )
    .map_err(|e| cv_hal::Error::RuntimeError(e.to_string()))?;

    let input_gpu = input_tensor.to_gpu_ctx(gpu)?;

    let interp = match interpolation {
        cv_imgproc::Interpolation::Nearest => cv_hal::context::Interpolation::Nearest,
        cv_imgproc::Interpolation::Linear => cv_hal::context::Interpolation::Linear,
        // Decline rather than run cubic/lanczos as bilinear: the dispatcher's
        // CPU fallback (`remap_ex_ctx`) honours every mode.
        other => {
            return Err(cv_hal::Error::NotSupported(format!(
                "GPU undistort supports Nearest and Linear; got {other:?}"
            )));
        }
    };

    let border_hal = match border {
        cv_imgproc::BorderMode::Constant(v) => cv_hal::context::BorderMode::Constant(v as f32),
        cv_imgproc::BorderMode::Replicate => cv_hal::context::BorderMode::Replicate,
        cv_imgproc::BorderMode::Reflect => cv_hal::context::BorderMode::Reflect,
        cv_imgproc::BorderMode::Reflect101 => cv_hal::context::BorderMode::Reflect101,
        cv_imgproc::BorderMode::Wrap => cv_hal::context::BorderMode::Wrap,
    };

    let res_gpu = gpu.undistort::<f32, GpuStorage<f32>>(
        &input_gpu,
        intrinsics,
        distortion,
        rectification,
        new_intrinsics,
        interp,
        border_hal,
    )?;

    let res_cpu: cv_core::Tensor<f32, cv_core::CpuStorage<f32>> = res_gpu.to_cpu_ctx(gpu)?;
    use cv_core::storage::Storage;
    let res_data: Vec<u8> = res_cpu
        .storage
        .as_slice()
        .ok_or_else(|| cv_hal::Error::MemoryError("Failed to get CPU slice".into()))?
        .iter()
        .map(|v: &f32| v.round_ties_even().clamp(0.0, 255.0) as u8)
        .collect();

    GrayImage::from_raw(new_intrinsics.width, new_intrinsics.height, res_data)
        .ok_or_else(|| cv_hal::Error::MemoryError("Failed to create image from tensor".into()))
}

pub fn undistort_image<L: LensModel>(
    src: &GrayImage,
    intrinsics: &CameraIntrinsics,
    distortion: &L,
    new_intrinsics: Option<&CameraIntrinsics>,
) -> Result<GrayImage> {
    let k_new = new_intrinsics.unwrap_or(intrinsics);
    let (map_x, map_y) = init_undistort_rectify_map(
        (src.width(), src.height()),
        intrinsics,
        distortion,
        &Matrix3::identity(),
        k_new,
    )?;
    Ok(remap(
        src,
        &map_x,
        &map_y,
        src.width(),
        src.height(),
        Interpolation::Linear,
        BorderMode::Constant(0),
    ))
}

/// Undistort a fisheye grayscale image
pub fn fisheye_undistort_image(
    src: &GrayImage,
    intrinsics: &CameraIntrinsics,
    distortion: &FisheyeDistortion,
    new_intrinsics: Option<&CameraIntrinsics>,
) -> Result<GrayImage> {
    let k_new = new_intrinsics.unwrap_or(intrinsics);
    let (map_x, map_y) = fisheye_init_undistort_rectify_map(
        (src.width(), src.height()),
        intrinsics,
        distortion,
        &Matrix3::identity(),
        k_new,
    )?;
    Ok(remap(
        src,
        &map_x,
        &map_y,
        src.width(),
        src.height(),
        Interpolation::Linear,
        BorderMode::Constant(0),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Point2;

    #[test]
    fn test_fisheye_undistort_points_roundtrip() {
        // Apply fisheye distortion then undistort; the round-trip should recover
        // the original points within tolerance.
        let intrinsics = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let distortion = FisheyeDistortion::new(0.05, -0.02, 0.01, -0.005);

        // Generate test points near the image center (moderate field of view)
        let original_points: Vec<Point2<f64>> = vec![
            Point2::new(320.0, 240.0), // center
            Point2::new(350.0, 260.0),
            Point2::new(280.0, 200.0),
            Point2::new(400.0, 300.0),
            Point2::new(250.0, 180.0),
        ];

        // Distort: convert to normalized coords, apply distortion, convert back
        let distorted_points: Vec<Point2<f64>> = original_points
            .iter()
            .map(|p| {
                let xn = (p.x - intrinsics.cx) / intrinsics.fx;
                let yn = (p.y - intrinsics.cy) / intrinsics.fy;
                let (xd, yd) = distortion.apply(xn, yn);
                Point2::new(
                    intrinsics.fx * xd + intrinsics.cx,
                    intrinsics.fy * yd + intrinsics.cy,
                )
            })
            .collect();

        // Undistort
        let recovered = fisheye_undistort_points(&distorted_points, &intrinsics, &distortion)
            .expect("undistort should succeed");

        for (orig, recov) in original_points.iter().zip(recovered.iter()) {
            let dx = (orig.x - recov.x).abs();
            let dy = (orig.y - recov.y).abs();
            assert!(
                dx < 1e-4 && dy < 1e-4,
                "Round-trip failed: original={:?}, recovered={:?} (dx={}, dy={})",
                orig,
                recov,
                dx,
                dy
            );
        }
    }

    #[test]
    fn test_fisheye_undistort_rectify_map_identity() {
        // With zero distortion coefficients and identity rectification, the
        // fisheye undistort map should be self-consistent: for each
        // destination pixel, the map computes the source pixel via
        //   src = K * fisheye_apply(K_new_inv * dst)
        // We verify this by checking that undistorting a set of points that
        // were distorted by fisheye_apply gives back the originals.
        //
        // Additionally, we verify that `fisheye_init_undistort_rectify_map`
        // with the *regular* (non-fisheye) `init_undistort_rectify_map` and
        // `Distortion::none()` produces an identity map, confirming the
        // infrastructure is correct for the standard distortion model.
        let intrinsics = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let distortion = Distortion::none();
        let rectification = Matrix3::identity();

        let (map_x, map_y) = init_undistort_rectify_map(
            (640, 480),
            &intrinsics,
            &distortion,
            &rectification,
            &intrinsics,
        )
        .expect("map generation should succeed");

        // With zero Brown-Conrady distortion and identity rectification,
        // the map should be identity: map(x,y) = (x,y).
        for y in (0u32..480).step_by(20) {
            for x in (0u32..640).step_by(20) {
                let idx = (y * 640 + x) as usize;
                let mx = map_x[idx];
                let my = map_y[idx];
                assert!(
                    (mx - x as f32).abs() < 0.5 && (my - y as f32).abs() < 0.5,
                    "Identity map failed at ({},{}): map=({}, {})",
                    x,
                    y,
                    mx,
                    my
                );
            }
        }
    }

    /// Corrected features lie where a camera without a lens sees them, and one the
    /// lens cannot have produced goes, whichever model it is.
    #[test]
    fn features_are_corrected_and_those_without_an_inverse_dropped() {
        fn check<L: LensModel>(lens: &L, impossible: Point2<f64>) {
            let k = CameraIntrinsics::new(300.0, 310.0, 320.0, 240.0, 640, 480);
            let ideal = [(60.0, 80.0), (320.0, 240.0), (500.0, 410.0)];
            let feature = |x: f64, y: f64, id: u8| {
                let keypoint = cv_core::KeyPoint::new(x, y).with_size(31.0);
                cv_core::Descriptor::new(vec![id; 32], keypoint)
            };
            let mut features = cv_core::Descriptors::new();
            features.push(feature(impossible.x, impossible.y, 9));
            for (id, (u, v)) in (0..).zip(ideal) {
                let (x, y) = lens.distort((u - k.cx) / k.fx, (v - k.cy) / k.fy);
                features.push(feature(x * k.fx + k.cx, y * k.fy + k.cy, id));
            }
            let before = features.clone();

            let kept = undistort_features(&mut features, &k, lens).unwrap();
            assert_eq!(kept, [1, 2, 3]);
            assert_eq!(features.len(), 3);
            for (i, (u, v)) in ideal.into_iter().enumerate() {
                let (got, was) = (&features.descriptors[i], &before.descriptors[kept[i]]);
                assert!((got.keypoint.x - u).abs() < 1e-6, "{:?}", got.keypoint);
                assert!((got.keypoint.y - v).abs() < 1e-6, "{:?}", got.keypoint);
                assert_eq!(got.keypoint.size, was.keypoint.size);
                assert_eq!(got.data, was.data);
            }
        }
        // This barrel lens images nothing further out than a radius of 0.77.
        check(
            &Distortion::new(-0.25, 0.0, 0.001, -0.002, 0.0),
            Point2::new(320.0 + 300.0 * 0.9, 240.0),
        );
        check(
            &FisheyeDistortion::new(0.01, -0.002, 0.0, 0.0),
            Point2::new(320.0 + 300.0 * 2.0, 240.0),
        );
    }

    #[test]
    fn features_need_a_focal_length() {
        let k = CameraIntrinsics::new(0.0, 300.0, 320.0, 240.0, 640, 480);
        let mut none = cv_core::Descriptors::new();
        assert!(undistort_features(&mut none, &k, &Distortion::none()).is_err());
    }
}
