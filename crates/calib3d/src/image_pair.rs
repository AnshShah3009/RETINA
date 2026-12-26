//! What kind of geometry two images have, with or without known cameras.
//!
//! [`estimate_two_view_geometry`] trusts the focal lengths it is given. Those of
//! images from anywhere are often guesses, or missing. [`classify_image_pair`]
//! therefore also fits a fundamental matrix, which needs none, and compares the
//! number of matches that each model explains, as COLMAP does before it builds a
//! map.

use crate::Result;
use crate::robust_fit::UsacOptions;
use crate::two_view::{TwoViewConfig, TwoViewGeometry, TwoViewModel, estimate_two_view_geometry};
use crate::usac::UsacResult;
use crate::usac_models::{find_fundamental_mat_usac, find_homography_usac};
use cv_core::{CameraIntrinsics, Error};
use nalgebra::{Matrix3, Point2, Vector3};

/// The kinds of image pairs, from [`classify_image_pair`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImagePairClass {
    /// Too few matches agree on any model.
    Degenerate,
    /// The camera moved, and the camera matrices fit the matches: there is a
    /// relative pose, and points can be triangulated.
    Calibrated,
    /// Only a fundamental matrix explains the matches. The camera matrices are
    /// missing or wrong.
    Uncalibrated,
    /// The camera moved, but the points are on one plane.
    Planar,
    /// The camera only turned: no point can be triangulated.
    PureRotation,
    /// A homography explains the matches, and without the right camera matrices
    /// nothing tells a plane from a rotation.
    PlanarOrRotation,
}

/// Settings of [`classify_image_pair`].
///
/// ```
/// use cv_calib3d::image_pair::ImagePairConfig;
///
/// assert_eq!(ImagePairConfig::default().min_essential_ratio, 0.95);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ImagePairConfig {
    /// Thresholds in pixels, number of samples, least number of inliers, and
    /// the share of the matches from which on a homography is enough.
    pub two_view: TwoViewConfig,
    /// The camera matrices are right if the essential matrix explains at least
    /// this share of the matches that the fundamental matrix does. COLMAP uses
    /// the same 0.95.
    pub min_essential_ratio: f64,
}

impl Default for ImagePairConfig {
    fn default() -> Self {
        Self {
            two_view: TwoViewConfig::default(),
            min_essential_ratio: 0.95,
        }
    }
}

/// The geometry of two images, from [`classify_image_pair`].
#[derive(Debug, Clone)]
pub struct ImagePair {
    /// The kind of the pair.
    pub class: ImagePairClass,
    /// Matches that the model of `class` explains, parallel to the input.
    pub inliers: Vec<bool>,
    /// `x2' F x1 = 0` for the pixels of a match, with a norm of 1. `None` where
    /// the matches do not fix it: on a plane without a pose, and for a rotation.
    pub fundamental: Option<Matrix3<f64>>,
    /// `x2 ~ H x1` in pixels, if one was found.
    pub homography: Option<Matrix3<f64>>,
    /// The relative pose and the essential matrix, for the three classes that
    /// have known cameras.
    pub geometry: Option<TwoViewGeometry>,
    /// Median angle in radians between the two rays of an inlier, 0 for a
    /// rotation. A small one means uncertain depths. `None` without a pose.
    pub triangulation_angle: Option<f64>,
    /// Matches that the best essential matrix explains, 0 without cameras or if
    /// too few match. Less than `fundamental_inliers` where the cameras are wrong.
    pub essential_inliers: usize,
    /// Matches that the best fundamental matrix explains.
    pub fundamental_inliers: usize,
    /// Matches that the best homography explains.
    pub homography_inliers: usize,
}

/// Finds out what kind of geometry two images have, from matches that may
/// contain outliers.
///
/// `cameras` holds the pinhole cameras of both images, or `None` if they are
/// unknown; take the lens distortion out of the points first. An essential
/// matrix that explains about as many matches as a fundamental matrix shows that
/// the cameras are right. A homography that explains about as many as either
/// shows a plane or a rotation, which the pose then tells apart.
///
/// # Errors
/// Lists of different lengths, values that are not finite, thresholds that are
/// not positive, a confidence that is no probability, or cameras without a focal length.
///
/// ```
/// use cv_calib3d::{ImagePairClass, classify_image_pair, image_pair::ImagePairConfig};
/// use cv_core::CameraIntrinsics;
/// use nalgebra::Point2;
///
/// let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
/// // A sideways motion before points at different depths.
/// let project = |i: usize, shift: f64| {
///     let a = i as f64;
///     let depth = 4.0 + (0.6 * a).sin();
///     let (x, y) = ((1.7 * a).sin() - shift, 0.8 * (2.9 * a).cos());
///     Point2::new(500.0 * x / depth + 320.0, 500.0 * y / depth + 240.0)
/// };
/// let first: Vec<_> = (0..60).map(|i| project(i, 0.0)).collect();
/// let second: Vec<_> = (0..60).map(|i| project(i, 0.5)).collect();
/// let config = ImagePairConfig::default();
/// let pair = classify_image_pair(&first, &second, Some((&k, &k)), &config)?;
/// assert_eq!(pair.class, ImagePairClass::Calibrated);
/// // 0.5 of baseline at a distance of about 4.
/// assert!((pair.triangulation_angle.unwrap() - 0.125).abs() < 0.01);
///
/// let pair = classify_image_pair(&first, &second, None, &config)?;
/// assert_eq!(pair.class, ImagePairClass::Uncalibrated);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn classify_image_pair(
    points1: &[Point2<f64>],
    points2: &[Point2<f64>],
    cameras: Option<(&CameraIntrinsics, &CameraIntrinsics)>,
    config: &ImagePairConfig,
) -> Result<ImagePair> {
    check(points1, points2, config)?;
    let two_view = &config.two_view;
    let geometry = match cameras {
        Some((k1, k2)) => estimate_two_view_geometry(points1, points2, k1, k2, two_view)?,
        None => None,
    };
    let options = |threshold: f64, iterations: usize| UsacOptions {
        confidence: two_view.confidence,
        max_iterations: iterations,
        seed: two_view.seed,
        ..UsacOptions::new(threshold)
    };
    // Without a model there are no inliers; the input is known to be valid.
    let count = |fit: &Option<UsacResult<Matrix3<f64>>>| fit.as_ref().map_or(0, |f| f.inliers);
    let epipolar = options(
        two_view.epipolar_threshold_px,
        two_view.essential_iterations,
    );
    let fundamental = find_fundamental_mat_usac(points1, points2, &epipolar).ok();
    let fundamental_inliers = count(&fundamental);
    let essential_inliers = geometry.as_ref().map_or(0, |g| g.essential_inliers);

    let calibrated = geometry.filter(|g| {
        // A plane leaves the fundamental matrix two degrees of freedom to
        // collect outliers with, so there it says less about the cameras.
        let ratio = match g.model {
            TwoViewModel::General => config.min_essential_ratio,
            _ => config
                .min_essential_ratio
                .min(two_view.max_simpler_model_ratio),
        };
        let explained = g.essential_inliers.max(g.homography_inliers);
        explained as f64 >= ratio * fundamental_inliers as f64
    });
    if let (Some(geometry), Some((k1, k2))) = (calibrated, cameras) {
        return Ok(with_cameras(
            points1,
            points2,
            k1,
            k2,
            geometry,
            fundamental_inliers,
        ));
    }

    let transfer = options(
        two_view.homography_threshold_px,
        two_view.homography_iterations,
    );
    let homography = find_homography_usac(points1, points2, &transfer).ok();
    let homography_inliers = count(&homography);
    let least = two_view.min_inliers.max(8);
    let on_plane = homography_inliers >= least
        && homography_inliers as f64
            >= two_view.max_simpler_model_ratio * fundamental_inliers as f64;
    let (class, best) = if on_plane {
        (ImagePairClass::PlanarOrRotation, &homography)
    } else if fundamental_inliers >= least {
        (ImagePairClass::Uncalibrated, &fundamental)
    } else {
        (ImagePairClass::Degenerate, &None)
    };
    Ok(ImagePair {
        class,
        inliers: best
            .as_ref()
            .map_or_else(|| vec![false; points1.len()], |fit| fit.mask.clone()),
        fundamental: fundamental
            .filter(|_| class == ImagePairClass::Uncalibrated)
            .map(|fit| fit.model),
        homography: homography.map(|fit| fit.model),
        geometry: None,
        triangulation_angle: None,
        essential_inliers,
        fundamental_inliers,
        homography_inliers,
    })
}

fn check(points1: &[Point2<f64>], points2: &[Point2<f64>], config: &ImagePairConfig) -> Result<()> {
    let two_view = &config.two_view;
    for threshold in [
        two_view.epipolar_threshold_px,
        two_view.homography_threshold_px,
    ] {
        if !(threshold > 0.0 && threshold.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "classify_image_pair: a threshold must be positive, got {threshold}"
            )));
        }
    }
    if !(0.0..=1.0).contains(&two_view.confidence) {
        return Err(Error::InvalidInput(format!(
            "classify_image_pair: the confidence must be between 0 and 1, got {}",
            two_view.confidence
        )));
    }
    if points1.len() != points2.len() {
        return Err(Error::InvalidInput(format!(
            "classify_image_pair: {} points against {}",
            points1.len(),
            points2.len()
        )));
    }
    let mut points = points1.iter().chain(points2);
    if !points.all(|p| p.x.is_finite() && p.y.is_finite()) {
        return Err(Error::InvalidInput(
            "classify_image_pair: a point is not finite".into(),
        ));
    }
    Ok(())
}

fn with_cameras(
    points1: &[Point2<f64>],
    points2: &[Point2<f64>],
    k1: &CameraIntrinsics,
    k2: &CameraIntrinsics,
    geometry: TwoViewGeometry,
    fundamental_inliers: usize,
) -> ImagePair {
    let class = match geometry.model {
        TwoViewModel::General => ImagePairClass::Calibrated,
        TwoViewModel::Planar => ImagePairClass::Planar,
        TwoViewModel::PureRotation => ImagePairClass::PureRotation,
    };
    let known = class == ImagePairClass::Calibrated
        || (class == ImagePairClass::Planar && geometry.pose.is_some());
    let fundamental = known
        .then(|| crate::fundamental_from_essential(&geometry.essential, k1, k2))
        .map(|f| f / f.norm());
    ImagePair {
        class,
        inliers: geometry.inliers.clone(),
        fundamental,
        homography: geometry.homography,
        triangulation_angle: median_angle(points1, points2, k1, k2, &geometry),
        essential_inliers: geometry.essential_inliers,
        fundamental_inliers,
        homography_inliers: geometry.homography_inliers,
        geometry: Some(geometry),
    }
}

/// The median angle between the rays of the inliers.
fn median_angle(
    points1: &[Point2<f64>],
    points2: &[Point2<f64>],
    k1: &CameraIntrinsics,
    k2: &CameraIntrinsics,
    geometry: &TwoViewGeometry,
) -> Option<f64> {
    let pose = geometry.pose?;
    if geometry.model == TwoViewModel::PureRotation {
        return Some(0.0);
    }
    let ray = |k: &CameraIntrinsics, p: &Point2<f64>| {
        Vector3::new((p.x - k.cx) / k.fx, (p.y - k.cy) / k.fy, 1.0)
    };
    let mut angles: Vec<f64> = (0..points1.len())
        .filter(|&i| geometry.inliers[i])
        .map(|i| (pose.rotation * ray(k1, &points1[i])).angle(&ray(k2, &points2[i])))
        .collect();
    if angles.is_empty() {
        return None;
    }
    let middle = angles.len() / 2;
    Some(*angles.select_nth_unstable_by(middle, f64::total_cmp).1)
}
