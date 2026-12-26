use nalgebra::Point3;
use rayon::prelude::*;

/// Radius outlier removal (Open3D equivalent).
///
/// Removes points that have fewer than `min_neighbors` neighbours within the
/// given `radius`. Uses HashGrid for O(n) amortized instead of O(n²) brute force.
///
/// # Returns
/// `(inlier_points, inlier_indices)`.
pub fn radius_outlier_removal(
    points: &[Point3<f64>],
    radius: f64,
    min_neighbors: usize,
) -> (Vec<Point3<f64>>, Vec<usize>) {
    use crate::spatial::hash_grid::HashGrid;

    if radius.is_nan() || radius <= 0.0 {
        // No neighbour is that near.
        let all = 0..if min_neighbors == 0 { points.len() } else { 0 };
        return (points[all.clone()].to_vec(), all.collect());
    }

    // Build HashGrid in f32, about the first point and in units of the radius. In
    // f32 the coordinates of a survey, 5e6 m from the origin, are half a metre
    // apart, and every outlier fell onto its neighbours.
    let origin = points
        .iter()
        .find(|p| p.iter().all(|c| c.is_finite()))
        .copied()
        .unwrap_or_else(Point3::origin);
    let pts_f32: Vec<Point3<f32>> = points
        .iter()
        .map(|p| Point3::from(((p - origin) / radius).cast::<f32>()))
        .collect();
    // A cell a little larger than the search radius below, which so touches 27
    // cells and not 125.
    let grid = HashGrid::build(&pts_f32, 1.01);
    let radius_sq = radius * radius;

    let counts: Vec<usize> = pts_f32
        .par_iter()
        .enumerate()
        .map(|(self_idx, p)| {
            // The grid finds the candidates, a little more than needed, and the
            // f64 points decide.
            let slack = 1.0 + 1e-3 + 8.0 * f32::EPSILON * p.coords.abs().max();
            grid.radius_search(p, slack)
                .into_iter()
                .filter(|&(idx, _)| {
                    idx != self_idx && (points[idx] - points[self_idx]).norm_squared() <= radius_sq
                })
                .count()
        })
        .collect();

    let mut inlier_points = Vec::new();
    let mut inlier_indices = Vec::new();
    for (i, &c) in counts.iter().enumerate() {
        if c >= min_neighbors {
            inlier_points.push(points[i]);
            inlier_indices.push(i);
        }
    }

    (inlier_points, inlier_indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_radius_outlier_removal_keeps_dense_cluster() {
        let points = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.05, 0.0, 0.0),
            Point3::new(0.0, 0.05, 0.0),
            Point3::new(10.0, 10.0, 10.0),
        ];
        // Each cluster point has two neighbours within 0.2; the isolated point
        // has none, so it must be reported as an outlier.
        let (inliers, indices) = radius_outlier_removal(&points, 0.2, 2);
        assert_eq!(indices, vec![0, 1, 2]);
        assert_eq!(inliers.len(), 3);
    }

    #[test]
    fn far_from_the_origin_outliers_are_still_found() {
        // A row of points 0.05 apart and one 0.4 beside it, near (5e6, 5e6, 0).
        let far = |x: f64, y: f64| Point3::new(5e6 + x, 5e6 + y, 0.0);
        let mut points: Vec<_> = (0..20).map(|i| far(0.05 * f64::from(i), 0.0)).collect();
        points.push(far(0.5, 0.4));
        let (_, indices) = radius_outlier_removal(&points, 0.12, 2);
        assert_eq!(indices, (0..20).collect::<Vec<_>>());
    }
}
