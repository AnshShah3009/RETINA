//! Triangulation of points that any number of cameras see.

use crate::triangulation::Triangulator;
use nalgebra::{Matrix3x4, OMatrix, Point2, Point3, Vector3, Vector4};
use rayon::prelude::*;

/// One sighting of a point: the index of the camera and the pixel.
pub type Sighting = (usize, Point2<f64>);

/// The point that each track shows, `None` where the cameras do not decide it.
///
/// `projections` are `K [R | t]` of the cameras. Each track holds the sightings
/// of one point, without distortion. The linear solution over all sightings is
/// the start of a refinement that minimises the squared distances in the images.
/// With two views that is what [`correct_matches`](crate::correct_matches)
/// followed by [`triangulate_points`](crate::triangulate_points) gives.
///
/// There is no answer for less than two sightings, for a camera index beyond
/// `projections`, for values that are not finite, for cameras that all stand at
/// one place, and for rays that are parallel. Whether a point is in front of the
/// cameras is not checked.
///
/// ```
/// use cv_calib3d::triangulate_tracks;
/// use nalgebra::{Matrix3x4, Point2, Point3};
///
/// // Three cameras in a row, one apart.
/// let camera = |x: f64| {
///     Matrix3x4::new(1.0, 0.0, 0.0, -x, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
/// };
/// let cameras = [camera(0.0), camera(1.0), camera(2.0)];
/// let everywhere = vec![
///     (0, Point2::new(0.25, 0.5)),
///     (1, Point2::new(0.0, 0.5)),
///     (2, Point2::new(-0.25, 0.5)),
/// ];
/// let once = vec![(1, Point2::new(0.0, 0.5))];
/// let points = triangulate_tracks(&cameras, &[everywhere, once]);
/// assert!((points[0].unwrap() - Point3::new(1.0, 2.0, 4.0)).norm() < 1e-9);
/// assert!(points[1].is_none());
/// ```
pub fn triangulate_tracks(
    projections: &[Matrix3x4<f64>],
    tracks: &[Vec<Sighting>],
) -> Vec<Option<Point3<f64>>> {
    let centres: Vec<Vector4<f64>> = projections.iter().map(centre).collect();
    tracks
        .par_iter()
        .with_min_len(64)
        .map(|track| triangulate(projections, &centres, track))
        .collect()
}

/// The homogeneous centre of a camera, which `P` maps to zero.
fn centre(p: &Matrix3x4<f64>) -> Vector4<f64> {
    Vector4::from_fn(|column, _| {
        let minor = p.remove_column(column).determinant();
        if column % 2 == 0 { minor } else { -minor }
    })
}

/// Whether `centre` is also the centre of the camera `p`, up to rounding.
fn stands_at(p: &Matrix3x4<f64>, centre: &Vector4<f64>) -> bool {
    (p * centre).norm() <= 1e-12 * (p.abs() * centre.abs()).norm()
}

fn triangulate(
    projections: &[Matrix3x4<f64>],
    centres: &[Vector4<f64>],
    track: &[Sighting],
) -> Option<Point3<f64>> {
    if track.len() < 2 {
        return None;
    }
    let cameras: Vec<Matrix3x4<f64>> = track
        .iter()
        .map(|&(view, _)| projections.get(view).copied())
        .collect::<Option<_>>()?;
    // The rays then meet at the centre, whatever the pixels.
    let centre = &centres[track[0].0];
    if cameras.iter().all(|p| stands_at(p, centre)) {
        return None;
    }
    let pixels: Vec<[f64; 2]> = track.iter().map(|(_, p)| [p.x, p.y]).collect();
    let start = linear(&cameras, &pixels)?;
    let point = Triangulator::refine_triangulation(&cameras, &pixels, start, 10);
    point.iter().all(|v| v.is_finite()).then(|| point.into())
}

/// The homogeneous point with the smallest `sum |(x P3 - P1) X|² + |(y P3 - P2) X|²`.
fn linear(cameras: &[Matrix3x4<f64>], pixels: &[[f64; 2]]) -> Option<Vector3<f64>> {
    let mut rows = OMatrix::<f64, nalgebra::Dyn, nalgebra::U4>::zeros(2 * cameras.len());
    for (i, (p, pixel)) in cameras.iter().zip(pixels).enumerate() {
        for (axis, &value) in pixel.iter().enumerate() {
            rows.set_row(2 * i + axis, &(p.row(2) * value - p.row(axis)));
        }
    }
    // The singular value iteration would not end on a NaN.
    if !rows.iter().all(|v| v.is_finite()) {
        return None;
    }
    let svd = rows.svd(false, true);
    let s = svd.singular_values;
    // Two small singular values: every point of a line has the same pixels.
    if s[2] <= 1e-14 * s[0] {
        return None;
    }
    let x = svd.v_t?.row(3).transpose();
    (x.w.abs() > 1e-12).then(|| x.xyz() / x.w)
}
