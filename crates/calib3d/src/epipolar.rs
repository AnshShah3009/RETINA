//! What a known fundamental matrix says about matching points, and the camera
//! inside a projection matrix.

use crate::Result;
use cv_core::{Error, Pose};
use nalgebra::{Matrix2, Matrix3, Matrix3x4, Point2, Vector2, Vector3};
use rayon::prelude::*;

/// Matching points of the first and of the second image.
type Matches = (Vec<Point2<f64>>, Vec<Point2<f64>>);

/// Points per task of the thread pool.
const CHUNK: usize = 1024;

/// The epipolar line of each point: `(a, b, c)` with `a x + b y + c = 0` in the
/// other image and `a² + b² = 1`, so that `a x + b y + c` is the distance of a
/// pixel from the line. As `cv2.computeCorrespondEpilines`.
///
/// `fundamental` maps the image of the points to the other one: with
/// `x2' F x1 = 0` it is `F` for points of the first image and `F'` for points of
/// the second. The epipole itself has no line; its result is NaN.
///
/// ```
/// use cv_calib3d::epipolar_lines;
/// use nalgebra::{Matrix3, Point2, Vector3};
///
/// // A camera that moves sideways keeps every point on its row.
/// let f = Matrix3::new(0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0);
/// let lines = epipolar_lines(&[Point2::new(30.0, 40.0)], &f);
/// assert_eq!(lines[0], Vector3::new(0.0, -1.0, 40.0));
/// ```
pub fn epipolar_lines(points: &[Point2<f64>], fundamental: &Matrix3<f64>) -> Vec<Vector3<f64>> {
    let line = |p: &Point2<f64>| {
        let line = fundamental * p.to_homogeneous();
        line / line.xy().norm()
    };
    points.iter().map(line).collect()
}

/// How far each match is from agreeing with a fundamental matrix, in pixels:
/// the first-order estimate of the smallest correction to the four coordinates
/// that satisfies `x2' F x1 = 0`. The root of `cv2.sampsonDistance`.
///
/// [`correct_matches`] finds the correction itself.
///
/// # Errors
/// Lists of different lengths.
pub fn sampson_distances(
    fundamental: &Matrix3<f64>,
    points1: &[Point2<f64>],
    points2: &[Point2<f64>],
) -> Result<Vec<f64>> {
    same_length(points1, points2)?;
    let distance = |(a, b): (&Point2<f64>, &Point2<f64>)| {
        let (a, b) = (a.to_homogeneous(), b.to_homogeneous());
        let (line2, line1) = (fundamental * a, fundamental.tr_mul(&b));
        let error = b.dot(&line2).abs();
        // The epipoles are at distance 0 of every match.
        if error == 0.0 {
            return 0.0;
        }
        error / line1.xy().norm().hypot(line2.xy().norm())
    };
    Ok(points1.iter().zip(points2).map(distance).collect())
}

/// Move matching points by the least sum of squared distances that makes them
/// satisfy `x2' F x1 = 0`, as `cv2.correctMatches`.
///
/// The rays of a corrected match meet, so any triangulation gives the point
/// that is optimal for noise in both images. The iteration is that of
/// P. Lindstrom, "Triangulation Made Easy", CVPR 2010, which reaches the optimum
/// in two or three steps where OpenCV finds the roots of a polynomial of degree
/// six. A match that no finite step corrects, which takes both points at the
/// epipoles, becomes NaN.
///
/// # Errors
/// Lists of different lengths, or values that are not finite.
///
/// ```
/// use cv_calib3d::correct_matches;
/// use nalgebra::{Matrix3, Point2};
///
/// // After a sideways motion the rows must agree. They meet half way.
/// let f = Matrix3::new(0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0);
/// let (first, second) =
///     correct_matches(&f, &[Point2::new(30.0, 40.0)], &[Point2::new(10.0, 42.0)]).unwrap();
/// assert!((first[0] - Point2::new(30.0, 41.0)).norm() < 1e-12);
/// assert!((second[0] - Point2::new(10.0, 41.0)).norm() < 1e-12);
/// ```
pub fn correct_matches(
    fundamental: &Matrix3<f64>,
    points1: &[Point2<f64>],
    points2: &[Point2<f64>],
) -> Result<Matches> {
    same_length(points1, points2)?;
    let finite = |p: &Point2<f64>| p.coords.iter().all(|v| v.is_finite());
    if !points1.iter().chain(points2).all(finite) || !fundamental.iter().all(|v| v.is_finite()) {
        return Err(Error::InvalidInput(
            "correct_matches: the points and the matrix must be finite".into(),
        ));
    }
    Ok(points1
        .par_iter()
        .zip(points2)
        .with_min_len(CHUNK)
        .map(|(a, b)| correct_match(fundamental, a, b))
        .unzip())
}

fn correct_match(f: &Matrix3<f64>, a: &Point2<f64>, b: &Point2<f64>) -> (Point2<f64>, Point2<f64>) {
    let (line2, line1) = (f * a.to_homogeneous(), f.tr_mul(&b.to_homogeneous()));
    let error = line2.dot(&b.to_homogeneous());
    if error == 0.0 {
        return (*a, *b);
    }
    let inner: Matrix2<f64> = f.fixed_view::<2, 2>(0, 0).into();
    // The gradients of `x2' F x1` with respect to the two points, here and at
    // the corrected match. The correction is a multiple of the latter.
    let (base1, base2): (Vector2<f64>, Vector2<f64>) = (line1.xy(), line2.xy());
    let (mut g1, mut g2) = (base1, base2);
    let mut last = f64::INFINITY;
    let mut step = (Vector2::zeros(), Vector2::zeros());
    for _ in 0..10 {
        // The smaller root `s` of (b - s g2)' F (a - s g1) = 0.
        let square = g2.dot(&(inner * g1));
        let half = 0.5 * (g1.dot(&base1) + g2.dot(&base2));
        let root = (half * half - square * error).max(0.0).sqrt();
        let s = error / (half + root.copysign(half));
        step = (g1 * s, g2 * s);
        let size = step.0.norm_squared() + step.1.norm_squared();
        if (size - last).abs() <= 1e-14 * size {
            break;
        }
        last = size;
        g1 = base1 - inner.tr_mul(&step.1);
        g2 = base2 - inner * step.0;
    }
    (a - step.0, b - step.1)
}

fn same_length(points1: &[Point2<f64>], points2: &[Point2<f64>]) -> Result<()> {
    if points1.len() == points2.len() {
        return Ok(());
    }
    Err(Error::InvalidInput(format!(
        "{} points in the first image and {} in the second",
        points1.len(),
        points2.len()
    )))
}

/// Split a projection matrix `P ~ K [R | t]` into the camera matrix `K` and the
/// pose, as `cv2.decomposeProjectionMatrix`.
///
/// `K` is upper triangular with a positive diagonal and 1 as the last entry,
/// whatever the scale and the sign of `P`; OpenCV leaves both in `K`. The entry
/// `K[(0, 1)]` is the skew.
///
/// # Errors
/// A matrix that is not finite, or whose left part is singular, as that of a
/// camera at infinity.
///
/// ```
/// use cv_calib3d::decompose_projection;
/// use nalgebra::{Matrix3, Vector3};
///
/// let k = Matrix3::new(500.0, 0.0, 320.0, 0.0, 510.0, 240.0, 0.0, 0.0, 1.0);
/// let mut p = k.insert_column(3, 0.0);
/// p.set_column(3, &(k * Vector3::new(0.1, 0.2, 3.0)));
/// let (camera, pose) = decompose_projection(&(p * -2.0)).unwrap();
/// assert!((camera - k).norm() < 1e-9);
/// assert!((pose.translation - Vector3::new(0.1, 0.2, 3.0)).norm() < 1e-9);
/// ```
pub fn decompose_projection(projection: &Matrix3x4<f64>) -> Result<(Matrix3<f64>, Pose)> {
    let singular = || {
        Error::InvalidInput(
            "decompose_projection: the first three columns must be finite and invertible".into(),
        )
    };
    let left: Matrix3<f64> = projection.fixed_columns::<3>(0).into();
    let singular_values = if projection.iter().all(|v| v.is_finite()) {
        left.singular_values()
    } else {
        return Err(singular());
    };
    if singular_values.min() <= 1e-14 * singular_values.max() {
        return Err(singular());
    }
    // `P` and `-P` are the same camera; a rotation needs the one with det > 0.
    let sign = left.determinant().signum();
    // An RQ decomposition is the QR decomposition of the transpose with the
    // order of the rows reversed.
    let flip = Matrix3::new(0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0);
    let qr = (flip * left * sign).transpose().qr();
    let camera = flip * qr.r().transpose() * flip;
    let signs = Matrix3::from_diagonal(&camera.diagonal().map(f64::signum));
    let mut camera = camera * signs;
    // Rounding must not turn a camera without skew into one with.
    if camera[(0, 1)].abs() <= 1e-13 * camera[(0, 0)] {
        camera[(0, 1)] = 0.0;
    }
    let rotation = signs * flip * qr.q().transpose();
    let translation = camera
        .solve_upper_triangular(&(projection.column(3) * sign))
        .ok_or_else(singular)?;
    Ok((camera / camera[(2, 2)], Pose::new(rotation, translation)))
}
