//! Splitting a cloud into smooth regions.
//!
//! The rule is that of OpenCV 5's
//! `modules/geometry/src/ptcloud/region_growing_3d.cpp` (Apache-2.0).

use cv_core::{Error, PointCloud, Result};
use nalgebra::{Matrix3, Point3, Vector3};
use rayon::prelude::*;

use crate::filters::{FiniteKnn, is_finite_point};

/// Parameters of [`region_growing`]. The defaults suit a cloud with normals
/// from about the same number of neighbours.
#[derive(Debug, Clone, PartialEq)]
pub struct RegionGrowing {
    /// Neighbours looked at from each point, the point itself included.
    pub neighbors: usize,
    /// Largest angle, in radians, between two normals of one region.
    pub max_angle: f32,
    /// Largest curvature of a point in a region: the share of the smallest
    /// eigenvalue in the covariance of its neighbourhood, from 0 (flat) to 1/3.
    /// Points on sharp edges exceed it and end up in no region.
    pub max_curvature: f32,
    /// Compare a point with the neighbour it is reached from, so a region may
    /// bend. If false, compare it with the first point of the region, which
    /// keeps regions flat.
    pub smooth: bool,
    /// Regions with fewer points are left out.
    pub min_size: usize,
    /// Regions with more points are left out.
    pub max_size: usize,
}

impl Default for RegionGrowing {
    /// 30 neighbours, 30 degrees, curvature 0.05, smooth, any size.
    fn default() -> Self {
        Self {
            neighbors: 30,
            max_angle: std::f32::consts::FRAC_PI_6,
            max_curvature: 0.05,
            smooth: true,
            min_size: 1,
            max_size: usize::MAX,
        }
    }
}

/// Split a cloud into regions whose normals change slowly.
///
/// The method of OpenCV 5's `RegionGrowing3D`: starting from the flattest free
/// point, a region takes in the neighbours of its points whose normals differ
/// by at most [`max_angle`](RegionGrowing::max_angle) and whose curvature is at
/// most [`max_curvature`](RegionGrowing::max_curvature). The sign of a normal
/// does not matter. The curvatures are worked out here, from the same
/// neighbours.
///
/// Returns the regions as ascending indices into the cloud, largest region
/// first. Points in no region are the edges, the clutter, the regions outside
/// the size limits, and every point with a non-finite position or an unusable
/// normal. (OpenCV stops at the first region above the size limit; here only
/// that region is left out.)
///
/// # Errors
///
/// [`Error::InvalidInput`] if the cloud does not have one normal per point,
/// `max_angle` is not between 0 and 90 degrees, or `max_curvature` is negative
/// or NaN.
///
/// # Example
///
/// ```
/// use cv_core::PointCloud;
/// use cv_pointcloud::{RegionGrowing, estimate_normals, region_growing};
/// use nalgebra::Point3;
///
/// // Two steps of a stair.
/// let mut points = Vec::new();
/// for i in 0..20 {
///     for j in 0..10 {
///         let height = if i < 12 { 0.0 } else { 3.0 };
///         points.push(Point3::new(i as f32, j as f32, height));
///     }
/// }
/// let mut cloud = PointCloud::new(points);
/// estimate_normals(&mut cloud, 8);
/// let options = RegionGrowing { neighbors: 8, ..Default::default() };
/// let regions = region_growing(&cloud, &options)?;
/// assert_eq!(regions, [(0..120).collect::<Vec<_>>(), (120..200).collect()]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn region_growing(pc: &PointCloud, options: &RegionGrowing) -> Result<Vec<Vec<usize>>> {
    let n = pc.points.len();
    let normals = pc
        .normals
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("region growing needs normals".into()))?;
    if normals.len() != n {
        return Err(Error::InvalidInput(format!(
            "{} normals for {n} points",
            normals.len()
        )));
    }
    if !(0.0..std::f32::consts::FRAC_PI_2).contains(&options.max_angle) {
        return Err(Error::InvalidInput(format!(
            "angle {} is not between 0 and pi / 2",
            options.max_angle
        )));
    }
    if options.max_curvature.is_nan() || options.max_curvature < 0.0 {
        return Err(Error::InvalidInput(format!(
            "curvature limit {} is negative",
            options.max_curvature
        )));
    }

    let points: Vec<Point3<f64>> = pc.points.iter().map(|p| p.cast()).collect();
    let axes: Vec<Vector3<f64>> = normals
        .iter()
        .map(|v| {
            let v = v.cast::<f64>();
            v / v.norm()
        })
        .collect();
    let usable: Vec<usize> = (0..n)
        .filter(|&i| is_finite_point(&points[i]) && axes[i].iter().all(|v| v.is_finite()))
        .collect();
    let Some(tree) = FiniteKnn::new(&points, &usable) else {
        return Ok(Vec::new());
    };
    let k = options.neighbors.min(usable.len());

    // Neighbours and curvature of the usable points; a point that may not be in
    // a region gets no neighbours.
    let around: Vec<(f64, Vec<u32>)> = usable
        .par_iter()
        .map(|&i| {
            let near = tree.query(&points[i], k);
            let curvature = curvature(near.iter().map(|&(j, _)| points[j].coords));
            let near = near.into_iter().map(|(j, _)| j as u32);
            (curvature, near.filter(|&j| j as usize != i).collect())
        })
        .collect();

    let limit = options.max_curvature as f64;
    let mut neighbours: Vec<&[u32]> = vec![&[]; n];
    let mut free = vec![false; n];
    let mut seeds = Vec::with_capacity(usable.len());
    for (&i, (curvature, near)) in usable.iter().zip(&around) {
        if *curvature <= limit {
            neighbours[i] = near;
            free[i] = true;
            seeds.push((*curvature, i));
        }
    }
    seeds.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

    let min_cosine = (options.max_angle as f64).cos();
    let mut regions = Vec::new();
    for (_, seed) in seeds {
        if !free[seed] {
            continue;
        }
        free[seed] = false;
        let mut region = vec![seed];
        let mut next = 0;
        while next < region.len() {
            let from = region[next];
            next += 1;
            let axis = axes[if options.smooth { from } else { seed }];
            for &j in neighbours[from] {
                let j = j as usize;
                if free[j] && axis.dot(&axes[j]).abs() >= min_cosine {
                    free[j] = false;
                    region.push(j);
                }
            }
        }
        if (options.min_size..=options.max_size).contains(&region.len()) {
            region.sort_unstable();
            regions.push(region);
        }
    }
    regions.sort_by_key(|r| std::cmp::Reverse(r.len()));
    Ok(regions)
}

/// Smallest eigenvalue of the covariance over the sum of all three; 0 for
/// fewer than three points or points that coincide.
fn curvature(points: impl ExactSizeIterator<Item = Vector3<f64>> + Clone) -> f64 {
    let n = points.len();
    if n < 3 {
        return 0.0;
    }
    let mean = points.clone().sum::<Vector3<f64>>() / n as f64;
    let spread = points.fold(Matrix3::zeros(), |s, p| {
        let e = p - mean;
        s + e * e.transpose()
    });
    let total = spread.trace();
    if total <= 0.0 {
        return 0.0;
    }
    let normal = cv_math::linalg::min_eigenvector_3x3(&spread);
    normal.dot(&(spread * normal)) / total
}
