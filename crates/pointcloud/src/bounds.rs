//! The size of a cloud and the distance between its points.

use cv_core::PointCloud;
use nalgebra::{Matrix3, Point3, Vector3};
use rayon::prelude::*;

use crate::filters::{FiniteKnn, finite_indices};

/// The smallest sphere around a cloud, as `(centre, radius)`.
///
/// This is the exact smallest sphere, up to the rounding of the result. (OpenCV
/// 5.1's `approxEnclosingSphere3D` returns a somewhat larger one.) The radius is
/// rounded up, so that every point lies inside or on the sphere.
///
/// Points with a non-finite coordinate are ignored; `None` if there are no
/// others.
///
/// # Example
///
/// ```
/// use cv_core::PointCloud;
/// use cv_pointcloud::bounding_sphere;
/// use nalgebra::Point3;
///
/// let cloud = PointCloud::new(vec![
///     Point3::new(1.0, 0.0, 0.0),
///     Point3::new(3.0, 0.0, 0.0),
///     Point3::new(2.0, 0.5, 0.0),
/// ]);
/// let (center, radius) = bounding_sphere(&cloud).unwrap();
/// assert_eq!(center, Point3::new(2.0, 0.0, 0.0));
/// assert!((radius - 1.0).abs() < 1e-6);
/// ```
pub fn bounding_sphere(pc: &PointCloud) -> Option<(Point3<f32>, f32)> {
    let finite = |p: &&Point3<f32>| p.iter().all(|v| v.is_finite());
    let points: Vec<Vector3<f64>> = pc
        .points
        .iter()
        .filter(finite)
        .map(|p| p.coords.cast())
        .collect();

    // The sphere is held by at most four points. Add the point farthest outside
    // to those that hold the current one, and shrink again; the radius grows
    // with every round, so no set of points comes back.
    let mut support = vec![*points.first()?];
    let mut center = support[0];
    let mut radius = 0.0;
    loop {
        let (far, distance) = farthest(&points, &center);
        if distance <= radius * (1.0 + 1e-12) {
            break;
        }
        support.push(far);
        let (next, next_radius, held_by) = smallest_through(&support);
        if next_radius <= radius {
            break; // No progress left in f64.
        }
        (center, radius, support) = (next, next_radius, held_by);
    }

    let rounded = center.cast::<f32>();
    let (_, exact) = farthest(&points, &rounded.cast());
    let radius = exact as f32;
    let radius = if (radius as f64) < exact {
        radius.next_up()
    } else {
        radius
    };
    Some((Point3::from(rounded), radius))
}

/// The point farthest from `center` and its distance.
fn farthest(points: &[Vector3<f64>], center: &Vector3<f64>) -> (Vector3<f64>, f64) {
    let (far, squared) = points.iter().fold((*center, 0.0), |best, p| {
        let d = (p - center).norm_squared();
        if d > best.1 { (*p, d) } else { best }
    });
    (far, squared.sqrt())
}

/// The smallest sphere around at most five points, the last of which lies on
/// it, and the points that hold it.
fn smallest_through(points: &[Vector3<f64>]) -> (Vector3<f64>, f64, Vec<Vector3<f64>>) {
    let (last, others) = points.split_last().expect("at least the new point");
    // By how much a sphere must grow to hold all points, up to rounding.
    let growth = |center: &Vector3<f64>, radius: f64| {
        let reach = farthest(points, center).1;
        (reach / radius - 1.0 - 1e-12).max(0.0)
    };
    let mut best = (f64::INFINITY, *last, 0.0, vec![*last]);
    for choice in 1u32..1 << others.len() {
        if choice.count_ones() > 3 {
            continue;
        }
        let mut held_by: Vec<_> = (0..others.len())
            .filter(|i| choice >> i & 1 == 1)
            .map(|i| others[i])
            .collect();
        held_by.push(*last);
        let Some((center, radius)) = circumsphere(&held_by) else {
            continue;
        };
        // One sphere holds all points; if rounding hides it, the nearest to that.
        let growth = growth(&center, radius);
        if (growth, radius) < (best.0, best.2) {
            best = (growth, center, radius, held_by);
        }
    }
    let (growth, center, radius, held_by) = best;
    let radius = if growth > 0.0 {
        farthest(points, &center).1
    } else {
        radius
    };
    (center, radius, held_by)
}

/// The smallest sphere with all of the two to four points on its surface;
/// `None` if they are not in general position.
fn circumsphere(points: &[Vector3<f64>]) -> Option<(Vector3<f64>, f64)> {
    // Edges from a point are nearly parallel if the others lie close together far
    // away from it. They are not from one of those, so take the best origin.
    let (origin, edges, gram, spread) = (0..points.len())
        .map(|k| {
            let mut edges = [Vector3::zeros(); 3];
            let others = (0..points.len()).filter(|&i| i != k);
            for (e, i) in edges.iter_mut().zip(others) {
                *e = points[i] - points[k];
            }
            let mut gram = Matrix3::identity();
            for i in 0..points.len() - 1 {
                for j in 0..points.len() - 1 {
                    gram[(i, j)] = edges[i].dot(&edges[j]);
                }
            }
            let scale: f64 = (0..3).map(|i| gram[(i, i)]).product();
            (points[k], edges, gram, gram.determinant() / scale)
        })
        .max_by(|a, b| a.3.total_cmp(&b.3))?;
    // Two points that coincide give NaN.
    if spread.is_nan() || spread <= 1e-14 {
        return None;
    }
    // The centre is origin + sum of s_i e_i with e_j . centre = |e_j|^2 / 2.
    let half = Vector3::from_fn(|i, _| {
        if i < points.len() - 1 {
            0.5 * gram[(i, i)]
        } else {
            0.0
        }
    });
    let s = gram.cholesky()?.solve(&half);
    let offset = edges[0] * s.x + edges[1] * s.y + edges[2] * s.z;
    Some((origin + offset, offset.norm()))
}

/// The median distance from a point to its nearest neighbour.
///
/// A measure of the density that a few outliers do not change, for choosing
/// voxel sizes, search radii and the balls of ball pivoting. OpenCV 5.1's
/// `estimateMedianSpacing` takes the median of up to 1000 of the points; this
/// uses all of them. Of an even number, the larger of the two middle distances
/// is returned, as there.
///
/// Points with a non-finite coordinate are ignored; `None` if there are fewer
/// than two others.
///
/// # Example
///
/// ```
/// use cv_core::PointCloud;
/// use cv_pointcloud::median_spacing;
/// use nalgebra::Point3;
///
/// let x = [0.0, 0.5, 1.0, 1.5, 9.0];
/// let cloud = PointCloud::new(x.iter().map(|&x| Point3::new(x, 0.0, 0.0)).collect());
/// assert_eq!(median_spacing(&cloud), Some(0.5));
/// ```
pub fn median_spacing(pc: &PointCloud) -> Option<f32> {
    let points: Vec<Point3<f64>> = pc.points.iter().map(|p| p.cast()).collect();
    let finite = finite_indices(&points);
    if finite.len() < 2 {
        return None;
    }
    let tree = FiniteKnn::new(&points, &finite)?;
    // The nearest two include the point itself, or a copy at distance 0.
    let mut distances: Vec<f64> = finite
        .par_iter()
        .map(|&i| tree.query(&points[i], 2)[1].1)
        .collect();
    let middle = distances.len() / 2;
    let (_, median, _) = distances.select_nth_unstable_by(middle, f64::total_cmp);
    Some(*median as f32)
}
