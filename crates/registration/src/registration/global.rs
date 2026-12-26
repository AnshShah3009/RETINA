//! Global Registration
//!
//! RANSAC-based global registration that doesn't require initial alignment.
//! Uses FPFH (Fast Point Feature Histograms) for feature matching.
//!
//! FPFH feature computation lives in `fpfh.rs`.
//! RANSAC and FGR registration live in `ransac.rs`.

#![allow(deprecated)]

pub mod fpfh;
pub mod ransac;

pub use fpfh::*;
pub use ransac::*;

use super::SimpleNN;
use cv_core::point_cloud::PointCloud;
use cv_core::{Error, Result};
use nalgebra::{Matrix3, Point3, Vector3};
use rayon::prelude::*;

/// ISS (Intrinsic Shape Signatures) feature detector
/// Alternative to FPFH, good for scenes with repeated structures
#[derive(Debug, Clone)]
pub struct ISSFeature {
    pub keypoint_index: usize,
    pub descriptor: [f32; 16], // Simplified 16D descriptor
    /// Of the points within the saliency radius, in descending order.
    pub covariance_eigenvalues: [f32; 3],
}

impl Default for ISSFeature {
    fn default() -> Self {
        Self {
            keypoint_index: 0,
            descriptor: [0.0; 16],
            covariance_eigenvalues: [0.0; 3],
        }
    }
}

/// ISS feature detector parameters. All but the radii are the defaults of
/// Open3D's `compute_iss_keypoints`.
#[derive(Debug, Clone)]
pub struct ISSDetector {
    /// Radius of the points whose covariance is taken. About 6 times the distance
    /// between points.
    pub saliency_radius: f32,
    /// The smallest eigenvalue must be larger than this. In squared units of the
    /// cloud, so 0 by default.
    pub min_eigenvalue: f32,
    /// A key point has the largest smallest eigenvalue within this radius. About 4
    /// times the distance between points.
    pub non_max_radius: f32,
    /// Points needed within each radius, the point itself included.
    pub min_neighbors: usize,
    /// The second eigenvalue must be below this fraction of the first.
    pub gamma_21: f32,
    /// The third eigenvalue must be below this fraction of the second.
    pub gamma_32: f32,
}

impl Default for ISSDetector {
    fn default() -> Self {
        Self {
            saliency_radius: 0.1,
            min_eigenvalue: 0.0,
            non_max_radius: 0.05,
            min_neighbors: 5,
            gamma_21: 0.975,
            gamma_32: 0.975,
        }
    }
}

/// The spread of the points around one of them.
struct Neighbourhood {
    count: usize,
    /// Relative to the point.
    centroid: Vector3<f64>,
    /// Of the covariance, in descending order.
    eigenvalues: [f64; 3],
    /// An eigenvalue up to this may be the rounding of the points alone.
    rounding: f64,
}

impl Neighbourhood {
    /// The points within `radius` of `center`, itself included.
    fn new(tree: &SimpleNN, center: &Point3<f32>, radius: f32) -> Self {
        let near = tree.within(center, radius);
        let count = near.len();
        // Relative to the centre, so that far from the origin no digits are lost.
        let offsets = || near.iter().map(|(p, _)| (p - center).cast::<f64>());
        let mean = offsets().sum::<Vector3<f64>>() / count.max(1) as f64;
        let scatter: Matrix3<f64> = offsets().map(|d| (d - mean) * (d - mean).transpose()).sum();
        // The symmetric solver: the general one never returns on a zero matrix,
        // which coincident points give.
        let eigenvalues = scatter.symmetric_eigen().eigenvalues / count.max(1) as f64;
        let mut eigenvalues = [eigenvalues[0], eigenvalues[1], eigenvalues[2]];
        eigenvalues.sort_by(|a, b| b.total_cmp(a));
        Self {
            count,
            centroid: mean,
            eigenvalues,
            rounding: f64::from(f32::EPSILON * (center.coords.amax() + radius)).powi(2),
        }
    }

    /// The smallest eigenvalue if the points spread by a different amount along
    /// each axis, else 0.
    fn saliency(&self, detector: &ISSDetector) -> f64 {
        let [e1, e2, e3] = self.eigenvalues;
        let salient = self.count >= detector.min_neighbors
            && e2 < f64::from(detector.gamma_21) * e1
            && e3 < f64::from(detector.gamma_32) * e2
            && e3 > f64::from(detector.min_eigenvalue).max(self.rounding);
        if salient { e3 } else { 0.0 }
    }

    fn descriptor(&self) -> [f32; 16] {
        let [e1, e2, e3] = self.eigenvalues.map(|e| (e as f32).max(1e-10));
        let sum = e1 + e2 + e3;
        let to_centroid = self.centroid.cast::<f32>();
        let [dx, dy, dz] = (to_centroid / to_centroid.norm().max(1e-10)).into();
        [
            e1 / sum,
            e2 / sum,
            e3 / sum,
            self.count as f32,
            dx,
            dy,
            dz,
            (e1 * e2 / (e3 * e3)).min(100.0),
            (e1 * e3 / (e2 * e2)).min(100.0),
            (e2 * e3 / (e1 * e1)).min(100.0),
            (e1 / e3).min(100.0),
            (e2 / e3).min(100.0),
            (e1 - e2) / e3,
            (e1 - e3) / e2,
            (e2 - e3) / e1,
            (e1 - e2 - e3).abs() / e1,
        ]
    }
}

/// Find ISS key points (Zhong 2009) and describe them, in the order of the cloud.
///
/// A key point is where the points around spread by a different amount along
/// each of three axes, and along the smallest one more than around any other point
/// within `non_max_radius`. Edges and flat parts have none. The key points are
/// those of Open3D's `compute_iss_keypoints`, except that of points with equal
/// spread, such as copies of one, only the first is kept.
///
/// Points with a non-finite coordinate are ignored.
///
/// # Errors
///
/// `InvalidInput` for a radius that is not positive and finite.
///
/// ```
/// use cv_core::PointCloud;
/// use cv_registration::registration::global::{ISSDetector, compute_iss_features};
/// use nalgebra::Point3;
///
/// let grid = (0..400).map(|i| Point3::new((i % 20) as f32, (i / 20) as f32, 0.0) * 0.02);
/// let flat = PointCloud::new(grid.collect());
/// assert!(compute_iss_features(&flat, ISSDetector::default())?.is_empty());
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn compute_iss_features(cloud: &PointCloud, detector: ISSDetector) -> Result<Vec<ISSFeature>> {
    for radius in [detector.saliency_radius, detector.non_max_radius] {
        if !(radius > 0.0 && radius.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "ISS: the radii must be positive, got {detector:?}"
            )));
        }
    }
    let finite: Vec<usize> = (0..cloud.points.len())
        .filter(|&i| cloud.points[i].iter().all(|v| v.is_finite()))
        .collect();
    let points: Vec<Point3<f32>> = finite.iter().map(|&i| cloud.points[i]).collect();
    let tree = SimpleNN::new(points.clone());
    let saliency: Vec<f64> = points
        .par_iter()
        .map(|p| Neighbourhood::new(&tree, p, detector.saliency_radius).saliency(&detector))
        .collect();
    let is_key_point = |i: usize| {
        if saliency[i] <= 0.0 {
            return false;
        }
        let near = tree.within(&points[i], detector.non_max_radius);
        near.len() >= detector.min_neighbors
            && near
                .iter()
                .all(|&(_, j)| saliency[j] < saliency[i] || (saliency[j] == saliency[i] && j >= i))
    };
    Ok((0..points.len())
        .into_par_iter()
        .filter(|&i| is_key_point(i))
        .map(|i| {
            let around = Neighbourhood::new(&tree, &points[i], detector.saliency_radius);
            ISSFeature {
                keypoint_index: finite[i],
                descriptor: around.descriptor(),
                covariance_eigenvalues: around.eigenvalues.map(|e| e as f32),
            }
        })
        .collect())
}
