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
/// that is optimal for noise in both images. The result is the smallest
/// correction also for matches at the epipoles and for wrong ones. A match that
/// no finite step corrects becomes NaN; that takes a matrix that is not a
/// fundamental matrix.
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
    let correction = Correction::new(fundamental);
    Ok(points1
        .par_iter()
        .zip(points2)
        .with_min_len(CHUNK)
        .map(|(a, b)| correction.apply(a, b))
        .unzip())
}

/// The smallest correction of a match, up to one number in closed form.
///
/// With `e = x2' F x1`, its gradient `g` with respect to the four coordinates and
/// its constant second derivative `Q`, a correction `d` has to satisfy
/// `e - g.d + d'Q d / 2 = 0`. The shortest is `d = (l + Q)^-1 g`, where `l` is the
/// inverse of the Lagrange multiplier. For `e > 0` there is one `l` that makes
/// `l + Q` positive definite, and it belongs to the global minimum.
struct Correction {
    f: Matrix3<f64>,
    /// Singular vectors and values of the upper left block of `F`. `Q` has the
    /// eigenvectors `(v, u)` and `(v, -u)` with the eigenvalues `s` and `-s`.
    u: Matrix2<f64>,
    v: Matrix2<f64>,
    s: Vector2<f64>,
}

impl Correction {
    fn new(f: &Matrix3<f64>) -> Self {
        let f = f / f.amax().max(f64::MIN_POSITIVE);
        let svd = f
            .fixed_view::<2, 2>(0, 0)
            .into_owned()
            .svd_unordered(true, true);
        Self {
            f,
            u: svd.u.unwrap_or_default(),
            v: svd.v_t.unwrap_or_default().transpose(),
            s: svd.singular_values,
        }
    }

    fn apply(&self, a: &Point2<f64>, b: &Point2<f64>) -> (Point2<f64>, Point2<f64>) {
        let (line2, line1) = (
            self.f * a.to_homogeneous(),
            self.f.tr_mul(&b.to_homogeneous()),
        );
        let error = line2.dot(&b.to_homogeneous());
        if error == 0.0 {
            return (*a, *b);
        }
        // The gradient and the eigenvalues along `(v, u)` and `(v, -u)`, times
        // the sign of the error, which makes the error positive.
        let (p, q) = (self.v.tr_mul(&line1.xy()), self.u.tr_mul(&line2.xy()));
        let sign = error.signum();
        let g = [p.x + q.x, p.x - q.x, p.y + q.y, p.y - q.y].map(|g| g * sign);
        let q = [self.s.x, -self.s.x, self.s.y, -self.s.y].map(|s| s * sign);
        let d = least_step(error.abs(), &g, &q);
        let sum = Vector2::new(d[0] + d[1], d[2] + d[3]);
        let difference = Vector2::new(d[0] - d[1], d[2] - d[3]);
        (a - self.v * sum * 0.5, b - self.u * difference * 0.5)
    }
}

/// The shortest `d` with `e - sum(g d) / 2 + sum(q d²) / 4 = 0`, for `e > 0`.
fn least_step(e: f64, g: &[f64; 4], q: &[f64; 4]) -> [f64; 4] {
    // `d = g / (l + q)` with `l > pole`. The unknown is `m = l - pole`, because
    // `l` itself would lose its digits close to the pole.
    let pole = q.iter().fold(0.0, |pole: f64, q| pole.max(-q));
    let gap = q.map(|q| q + pole);
    let half = g.map(|g| 0.5 * g * g);
    let total: f64 = half.iter().sum();
    let worst: f64 = (0..4).filter(|&i| gap[i] == 0.0).map(|i| half[i]).sum();
    // The error that is left, and its derivative. It rises and is concave.
    let rest = |m: f64| {
        let (mut value, mut slope) = (e, 0.0);
        for i in (0..4).filter(|&i| half[i] > 0.0) {
            let per = 1.0 / (m + gap[i]);
            value -= half[i] * per * (1.0 - 0.5 * q[i] * per);
            slope += half[i] * per * per * (1.0 - q[i] * per);
        }
        (value, slope)
    };
    if worst == 0.0 {
        let left = rest(0.0).0;
        if left >= 0.0 {
            // No gradient along the worst axis, as for two points at right angles
            // around the epipole. A step to either side of it is as good.
            if pole == 0.0 {
                return [f64::NAN; 4];
            }
            let mut d: [f64; 4] =
                std::array::from_fn(|i| if gap[i] == 0.0 { 0.0 } else { g[i] / gap[i] });
            if let Some(i) = gap.iter().position(|&gap| gap == 0.0) {
                d[i] = 2.0 * (left / pole).sqrt();
            }
            return d;
        }
    }
    // The root if only the gradient `half` along the worst axis counted. With
    // that part of the gradient it is below the true root, with all of it above.
    let bound = |half: f64| (half + (half * (half + 2.0 * e * pole)).sqrt()) / (2.0 * e);
    // Newton's method on a concave function comes from below, also after a start
    // from above.
    let newton = |m: f64| {
        let (value, slope) = rest(m);
        m - value / slope
    };
    let mut m = newton(bound(total)).max(bound(worst));
    for _ in 0..200 {
        let next = newton(m);
        let done = next <= m * (1.0 + 4.0 * f64::EPSILON);
        m = next;
        if done {
            break;
        }
    }
    std::array::from_fn(|i| {
        if g[i] == 0.0 {
            0.0
        } else {
            g[i] / (m + gap[i])
        }
    })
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
    if !projection.iter().all(|v| v.is_finite()) {
        return Err(singular());
    }
    // The scale is free. A determinant of large or small numbers is not.
    let projection = projection / projection.amax().max(f64::MIN_POSITIVE);
    let left: Matrix3<f64> = projection.fixed_columns::<3>(0).into();
    let singular_values = left.singular_values();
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
