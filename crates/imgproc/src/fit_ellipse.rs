//! Ellipse fitting algorithms from OpenCV 5.x
//!
//! - `fit_ellipse_ams`: Approximate Mean Square (Taubin 1991)
//! - `fit_ellipse_direct`: Direct Least Squares (Fitzgibbon 1999)
//! - `fit_ellipse`: Standard ellipse fitting

use cv_core::geometry::RotatedRect;
use nalgebra::{DMatrix, DVector, Matrix3, Matrix6, Point2, Vector2};

/// Result of ellipse fitting — returns RotatedRect bounding the ellipse
#[derive(Debug, Clone, Copy)]
pub struct EllipseResult {
    pub center: Point2<f64>,
    pub size: (f64, f64), // (width, height) = (major_axis*2, minor_axis*2)
    pub angle: f64,       // rotation in degrees
}

impl EllipseResult {
    pub fn to_rotated_rect(&self) -> RotatedRect {
        RotatedRect::new(
            self.center.x as f32,
            self.center.y as f32,
            self.size.0 as f32,
            self.size.1 as f32,
            self.angle as f32,
        )
    }
}

/// Points that determine a conic. With fewer, every fit is `None`.
const MIN_POINTS: usize = 5;
/// Width over length below which points count as lying on a line. Coordinates
/// rounded to single precision stay below it unless the line is short and far
/// from the origin.
const FLAT: f64 = 1e-6;

/// Points moved to their centroid, scaled to a mean radius of `sqrt(2)` and
/// turned so that the farthest one lies on the x axis. The fits work on these,
/// whatever the position and unit of the originals.
struct Normalized {
    points: Vec<Point2<f64>>,
    centroid: Point2<f64>,
    scale: f64,
    /// Direction of the x axis among the originals.
    axis: Vector2<f64>,
    /// Largest `|y|` over largest `|x|`.
    flatness: f64,
}

impl Normalized {
    /// `None` for points that determine no ellipse: fewer than [`MIN_POINTS`]
    /// different ones, points on a line, or coordinates that are not finite.
    fn new(points: &[Point2<f64>]) -> Option<Self> {
        let mut distinct: Vec<&Point2<f64>> = Vec::with_capacity(MIN_POINTS);
        for p in points {
            if distinct.len() < MIN_POINTS && !distinct.contains(&p) {
                distinct.push(p);
            }
        }
        if distinct.len() < MIN_POINTS {
            return None;
        }
        let n = points.len() as f64;
        let centroid = Point2::from(points.iter().map(|p| p.coords / n).sum::<Vector2<f64>>());
        let radius = points.iter().map(|p| (p - centroid).norm()).sum::<f64>() / n;
        let scale = std::f64::consts::SQRT_2 / radius;
        if !(radius.is_finite() && scale.is_finite()) {
            return None;
        }
        let offsets = || points.iter().map(|p| (p - centroid) * scale);
        let farthest = offsets().max_by(|a, b| a.norm_squared().total_cmp(&b.norm_squared()))?;
        let length = farthest.norm();
        let axis = farthest / length;
        let points: Vec<_> = offsets()
            .map(|p| Point2::new(axis.dot(&p), axis.perp(&p)))
            .collect();
        let flatness = points.iter().fold(0.0, |y: f64, p| y.max(p.y.abs())) / length;
        (flatness > FLAT).then_some(Normalized {
            points,
            centroid,
            scale,
            axis,
            flatness,
        })
    }

    /// The ellipse of a conic of the normalized points, among the originals.
    fn ellipse(&self, conic: &[f64; 6]) -> Option<EllipseResult> {
        let e = conic_to_ellipse_result(conic)?;
        let [x, y] = [e.center.x / self.scale, e.center.y / self.scale];
        let across = Vector2::new(-self.axis.y, self.axis.x);
        Some(EllipseResult {
            center: self.centroid + self.axis * x + across * y,
            size: (e.size.0 / self.scale, e.size.1 / self.scale),
            angle: e.angle + self.axis.y.atan2(self.axis.x).to_degrees(),
        })
    }
}

/// Standard ellipse fitting — tries Direct first, falls back to AMS
///
/// Five points on an ellipse give exactly that ellipse. The result is `None`
/// for fewer than five different points, for points on a line and for
/// coordinates that are not finite.
///
/// # Example
///
/// ```
/// use cv_imgproc::fit_ellipse::fit_ellipse;
/// use nalgebra::Point2;
///
/// let points: Vec<_> = (0..5)
///     .map(|k| f64::from(k) * std::f64::consts::TAU / 5.0)
///     .map(|t| Point2::new(100.0 + 40.0 * t.cos(), 60.0 + 15.0 * t.sin()))
///     .collect();
/// let ellipse = fit_ellipse(&points).unwrap();
/// assert!((ellipse.center.x - 100.0).abs() < 1e-9);
/// assert!((ellipse.size.0 - 80.0).abs() < 1e-9 && (ellipse.size.1 - 30.0).abs() < 1e-9);
/// assert!(fit_ellipse(&points[..4]).is_none());
/// ```
pub fn fit_ellipse(points: &[Point2<f64>]) -> Option<EllipseResult> {
    fit_ellipse_direct(points).or_else(|| fit_ellipse_ams(points))
}

/// AMS (Approximate Mean Square) ellipse fitting — Taubin 1991
///
/// Uses a generalized eigenvalue problem to find the best-fitting conic. If
/// that is a parabola or hyperbola, the result is the one of
/// [`fit_ellipse_direct`], as in `cv2.fitEllipseAMS`.
pub fn fit_ellipse_ams(points: &[Point2<f64>]) -> Option<EllipseResult> {
    let normalized = Normalized::new(points)?;

    let mut dtd = DMatrix::zeros(6, 6);
    let mut dxtdx_plus_dytdy = DMatrix::zeros(6, 6);

    for p in &normalized.points {
        let x = p.x;
        let y = p.y;
        let d = DVector::from_vec(vec![x * x, x * y, y * y, x, y, 1.0]);
        let dx = DVector::from_vec(vec![2.0 * x, y, 0.0, 1.0, 0.0, 0.0]);
        let dy = DVector::from_vec(vec![0.0, x, 2.0 * y, 0.0, 1.0, 0.0]);

        dtd += &d * d.transpose();
        dxtdx_plus_dytdy += &dx * dx.transpose() + &dy * dy.transpose();
    }

    solve_ams_eigen(&dtd, &dxtdx_plus_dytdy)
        .and_then(|conic| normalized.ellipse(&conic))
        .or_else(|| fit_ellipse_direct(points))
}

/// Direct Least Squares ellipse fitting — Fitzgibbon 1999
///
/// Enforces 4*Axx*Ayy - Axy² = 1 constraint via generalized eigenvalue problem.
pub fn fit_ellipse_direct(points: &[Point2<f64>]) -> Option<EllipseResult> {
    // Hartley normalization: centroid at origin, mean distance sqrt(2).
    // Pixel-scale coordinates make S entries ~1e8+ and destroy the small
    // positive eigenvalue the method depends on.
    let normalized = Normalized::new(points)?;
    let points = &normalized.points;
    // The fit does not depend on the unit of y, so flat ellipses are widened:
    // the fourth power of a small y would drown in rounding.
    let widen = 1.0 / normalized.flatness;

    // Build design matrix D (n x 6)
    let mut d = DMatrix::zeros(points.len(), 6);
    for (i, p) in points.iter().enumerate() {
        let x = p.x;
        let y = p.y * widen;
        d[(i, 0)] = x * x;
        d[(i, 1)] = x * y;
        d[(i, 2)] = y * y;
        d[(i, 3)] = x;
        d[(i, 4)] = y;
        d[(i, 5)] = 1.0;
    }

    // Scatter matrix S = D^T * D (6x6)
    let s_dyn = d.transpose() * &d;
    let s = Matrix6::from_row_slice(s_dyn.as_slice());

    // Constraint matrix: 4*Axx*Ayy - Axy^2 = 1
    let mut c = Matrix6::zeros();
    c[(0, 2)] = 2.0;
    c[(2, 0)] = 2.0;
    c[(1, 1)] = -1.0;

    // Solve for conic via eigenvalue decomposition
    let [xx, xy, yy, x, y, one] = solve_direct_eigen(&s, &c)?;
    normalized.ellipse(&[xx, xy * widen, yy * widen * widen, x, y * widen, one])
}

/// Solve the AMS (Taubin) problem: minimise `u'Au / u'Bu`.
///
/// `B` is the gradient scatter matrix, and the gradient of the constant
/// monomial is zero, so its last row and column are zero and `B` is
/// singular - a Cholesky factorisation of it always fails, which is why this
/// returned `None` for every input. The constant term `f` is instead
/// eliminated: for fixed `v = (a..e)` the optimal `f = -A[5,0..5] v / A[5,5]`,
/// which leaves `S v = lambda B5 v` with `S` the Schur complement of `A[5,5]`
/// and `B5` the (positive definite) top-left 5x5 block of `B`. The fit is the
/// eigenvector of the smallest eigenvalue; it can be any conic.
fn solve_ams_eigen(a: &DMatrix<f64>, b: &DMatrix<f64>) -> Option<[f64; 6]> {
    let a55 = a[(5, 5)];
    if !(a55 > 0.0) {
        return None;
    }
    let a1 = a.view((0, 0), (5, 5)).into_owned();
    let a12 = a.view((0, 5), (5, 1)).into_owned();
    let s = &a1 - &a12 * a12.transpose() / a55;
    let b5 = b.view((0, 0), (5, 5)).into_owned();

    // B5 = L L'. With z = L' v the problem becomes the symmetric
    // C z = lambda z, C = L^-1 S L^-T, and v = L^-T z.
    let chol = b5.cholesky()?;
    let mut linv_t = DMatrix::<f64>::zeros(5, 5);
    for j in 0..5 {
        // Column j of B5^-1 = L^-T L^-1 ...
        let mut e = DVector::<f64>::zeros(5);
        e[j] = 1.0;
        linv_t.set_column(j, &chol.solve(&e));
    }
    // ... and L^-T = B5^-1 L, so build L^-T from it.
    let linv_t = &linv_t * chol.l();
    let c = linv_t.transpose() * &s * &linv_t;
    let c = (&c + c.transpose()) * 0.5;

    let eig = c.symmetric_eigen();
    let v = &linv_t * eig.eigenvectors.column(eig.eigenvalues.imin());
    let f = -(a12.transpose() * &v)[(0, 0)] / a55;
    Some([v[0], v[1], v[2], v[3], v[4], f])
}

/// Solve the Direct least squares constrained eigenvalue problem
fn solve_direct_eigen(s: &Matrix6<f64>, c: &Matrix6<f64>) -> Option<[f64; 6]> {
    // Decompose S = [S1 S2; S2^T S3] and C = [C1 0; 0 0]
    // Solve reduced 3x3 eigenvalue problem
    let s11 = s.fixed_view::<3, 3>(0, 0).into_owned();
    let s12 = s.fixed_view::<3, 3>(0, 3).into_owned();
    let s22 = s.fixed_view::<3, 3>(3, 3).into_owned();
    let c1 = c.fixed_view::<3, 3>(0, 0).into_owned();

    let s22_inv = s22.try_inverse()?;
    let s12t = s12.transpose();
    let tmp = s11 - s12 * s22_inv * s12t;
    // C1⁻¹·S' is NOT symmetric; symmetric_eigen previously solved the wrong
    // problem. Solve the 3x3 eigenproblem exactly via its characteristic
    // cubic (trigonometric form) and pick the LARGEST positive eigenvalue.
    let m_red = c1.try_inverse()? * tmp;

    let pairs = eigenpairs_3x3(&m_red);

    let mut found = None;
    // No sign gate: for circle-like data every reduced eigenvalue can be
    // negative while the largest still carries the valid ellipse conic.
    // The 4ac−b²>0 condition below is the real filter.
    for &(_eval, ref evec) in pairs.iter() {
        let a1 = evec;
        {
            let a1 = a1;
            let a2 = -&s22_inv * s12t * a1;

            let mut conic = [0.0f64; 6];
            for j in 0..3 {
                conic[j] = a1[j];
                conic[j + 3] = a2[j];
            }

            if 4.0 * conic[0] * conic[2] - conic[1] * conic[1] > 0.0 {
                let scale = (1.0 / conic[5]).abs();
                // Scale so that the conic constant is ~1
                for c in conic.iter_mut() {
                    *c *= scale;
                }
                found = Some(conic);
                break;
            }
        }
    }
    found
}

/// Real eigen-decomposition of a general 3x3 matrix: closed-form cubic roots
/// plus cross-product null-space eigenvectors. Returns pairs sorted by
/// descending eigenvalue; complex-conjugate pairs are skipped.
fn eigenpairs_3x3(m: &Matrix3<f64>) -> Vec<(f64, nalgebra::Vector3<f64>)> {
    use std::f64::consts::PI;

    let tr = m.trace();
    // Sum of principal 2x2 minors:
    let b = m[(1, 1)] * m[(2, 2)] + m[(0, 0)] * m[(2, 2)] + m[(0, 0)] * m[(1, 1)]
        - m[(1, 2)] * m[(2, 1)]
        - m[(0, 2)] * m[(2, 0)]
        - m[(0, 1)] * m[(1, 0)];
    let det = m.determinant();

    // Depressed cubic t³ + P t + Q = 0 for λ = t + tr/3.
    let p = b - tr * tr / 3.0;
    let q = -tr * tr * tr / 13.5 + tr * b / 3.0 - det;

    let disc = -4.0 * p * p * p - 27.0 * q * q;
    let mut out = Vec::with_capacity(3);

    // Near-zero discriminant (relative to the term magnitudes) sits at the
    // repeated-root boundary where rounding flips its sign; clamp into the
    // trig branch there instead of dropping to the single-root Cardano path
    // and losing the coincident real roots.
    let disc_tol = 1e-9_f64 * (4.0 * p.abs().powi(3) + 27.0 * q.abs()).max(1.0);
    if disc >= -disc_tol && p.abs() > 1e-15 {
        // Three real roots (trigonometric form).
        let mm = 2.0 * (-p / 3.0).sqrt();
        let theta = (3.0 * q / (p * mm)).clamp(-1.0, 1.0).acos() / 3.0;
        for k in 0..3usize {
            let lam = mm * (theta - 2.0 * PI * k as f64 / 3.0).cos() + tr / 3.0;
            if let Some(v) = eigvec_for_lambda(m, lam) {
                out.push((lam, v));
            }
        }
    } else {
        // One real root (Cardano).
        let sq = (q * q / 4.0 + p * p * p / 27.0).max(0.0).sqrt();
        let lam = (-q / 2.0 + sq).cbrt() + (-q / 2.0 - sq).cbrt() + tr / 3.0;
        if let Some(v) = eigvec_for_lambda(m, lam) {
            out.push((lam, v));
        }
    }

    out.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
    out
}

/// Null-space vector of (M − λI) via the largest-magnitude row cross product.
fn eigvec_for_lambda(m: &Matrix3<f64>, lam: f64) -> Option<nalgebra::Vector3<f64>> {
    let d = m - Matrix3::identity() * lam;
    let r0 = nalgebra::Vector3::new(d[(0, 0)], d[(0, 1)], d[(0, 2)]);
    let r1 = nalgebra::Vector3::new(d[(1, 0)], d[(1, 1)], d[(1, 2)]);
    let r2 = nalgebra::Vector3::new(d[(2, 0)], d[(2, 1)], d[(2, 2)]);

    let c01 = r0.cross(&r1);
    let c02 = r0.cross(&r2);
    let c12 = r1.cross(&r2);

    let n01 = c01.norm();
    let n02 = c02.norm();
    let n12 = c12.norm();

    let best = [(n01, c01), (n02, c02), (n12, c12)].into_iter().fold(
        None::<(f64, nalgebra::Vector3<f64>)>,
        |acc, (n, v)| match acc {
            Some((bn, _)) if bn >= n => acc,
            _ => Some((n, v)),
        },
    )?;

    let (_, v) = best;
    let n = v.norm();
    if !n.is_finite() || n < 1e-14 {
        return None;
    }
    Some(v / n)
}

/// Convert conic coefficients [A, B, C, D, E, F] to ellipse parameters
/// Conic: A*x² + B*x*y + C*y² + D*x + E*y + F = 0
fn conic_to_ellipse_result(conic: &[f64; 6]) -> Option<EllipseResult> {
    let (a, b, c, d, e, f) = (conic[0], conic[1], conic[2], conic[3], conic[4], conic[5]);
    let det = b * b - 4.0 * a * c;
    if det >= 0.0 {
        return None; // not an ellipse
    }

    // Center for UNPACKED coefficients (poly = Ax²+Bxy+Cy²+Dx+Ey+F):
    // solve [2A B; B 2C]·[x,y]ᵀ = [−D,−E]ᵀ.
    let denom = 4.0 * a * c - b * b;
    if !denom.is_finite() || denom.abs() < 1e-15 {
        return None;
    }
    let cx = (b * e - 2.0 * c * d) / denom;
    let cy = (b * d - 2.0 * a * e) / denom;

    // Rotation angle: tan(2θ) = b/(a−c); atan2 resolves a≈c (θ=45° when b≠0).
    let angle = 0.5 * b.atan2(a - c);

    let cos_t = angle.cos();
    let sin_t = angle.sin();

    // Renormalize F to the center
    let f_center = a * cx * cx + b * cx * cy + c * cy * cy + d * cx + e * cy + f;

    // Normalize conic such that F_center = -1
    let norm = (-f_center).abs().max(1e-12);
    let a_n = a / norm;
    let b_n = b / norm;
    let c_n = c / norm;

    // Semi-axes
    let a_rot = a_n * cos_t * cos_t + b_n * cos_t * sin_t + c_n * sin_t * sin_t;
    let c_rot = a_n * sin_t * sin_t - b_n * cos_t * sin_t + c_n * cos_t * cos_t;

    // Definiteness (guaranteed for a real ellipse by the det<0 check above)
    // means a_rot/c_rot share one sign; its direction depends on the
    // arbitrary eigenvector sign, so take magnitudes.
    if !(a_rot.abs() > 1e-15 && c_rot.abs() > 1e-15) {
        return None;
    }

    let a_len = (1.0 / a_rot.abs()).sqrt();
    let b_len = (1.0 / c_rot.abs()).sqrt();

    let (major, minor, rot) = if a_len > b_len {
        (a_len, b_len, angle)
    } else {
        (b_len, a_len, angle + std::f64::consts::FRAC_PI_2)
    };

    Some(EllipseResult {
        center: Point2::new(cx, cy),
        size: (2.0 * major, 2.0 * minor),
        angle: rot.to_degrees(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn ellipse_points(cx: f64, cy: f64, a: f64, b: f64, angle: f64, n: usize) -> Vec<Point2<f64>> {
        (0..n)
            .map(|i| {
                let t = 2.0 * PI * i as f64 / n as f64;
                let x = a * t.cos();
                let y = b * t.sin();
                Point2::new(
                    cx + x * angle.cos() - y * angle.sin(),
                    cy + x * angle.sin() + y * angle.cos(),
                )
            })
            .collect()
    }

    #[test]
    fn test_fit_ellipse_circle() {
        let pts = ellipse_points(100.0, 100.0, 50.0, 50.0, 0.0, 100);
        let result = fit_ellipse_direct(&pts).unwrap();
        assert!((result.center.x - 100.0).abs() < 2.0);
        assert!((result.center.y - 100.0).abs() < 2.0);
        assert!((result.size.0 - 100.0).abs() < 5.0);
        assert!((result.size.1 - 100.0).abs() < 5.0);
    }

    /// Centre, major and minor axis, and angle of the major axis in [0, 180).
    fn summary(e: EllipseResult) -> [f64; 5] {
        let (width, height) = e.size;
        assert!(width >= height);
        [
            e.center.x,
            e.center.y,
            width,
            height,
            e.angle.rem_euclid(180.0),
        ]
    }

    fn assert_close(got: [f64; 5], want: [f64; 5], tolerance: f64) {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let mut d = (g - w).abs();
            if i == 4 {
                d = d.min(180.0 - d);
            }
            assert!(d <= tolerance, "{got:?} is not {want:?}");
        }
    }

    type Fit = fn(&[Point2<f64>]) -> Option<EllipseResult>;
    const FITS: [Fit; 3] = [fit_ellipse, fit_ellipse_direct, fit_ellipse_ams];

    #[test]
    fn five_points_determine_the_ellipse() {
        let axis_parallel = ellipse_points(100.0, 60.0, 40.0, 15.0, 0.0, 5);
        let turned = ellipse_points(-7.0, 300.0, 25.0, 11.0, 1.1, 5);
        // cv2 5.1 gives centre (0.110143, 0.709201), axes 22.568617 and
        // 19.829931 and 174.98567 degrees for the minor axis, with
        // fitEllipse, fitEllipseAMS and fitEllipseDirect alike.
        let integer = [(10, 0), (7, 9), (-8, 7), (-9, -4), (3, -10)]
            .map(|(x, y)| Point2::new(f64::from(x), f64::from(y)));
        for fit in FITS {
            let got = summary(fit(&axis_parallel).unwrap());
            assert_close(got, [100.0, 60.0, 80.0, 30.0, 0.0], 1e-6);
            let got = summary(fit(&turned).unwrap());
            assert_close(got, [-7.0, 300.0, 50.0, 22.0, 1.1f64.to_degrees()], 1e-6);
            let got = summary(fit(&integer).unwrap());
            let want = [0.110143, 0.709201, 22.568617, 19.829931, 84.98567];
            assert_close(got, want, 2e-5);
        }
    }

    /// Many ellipses, also flat ones and with the points on half of the arc.
    #[test]
    fn five_exact_points_of_any_ellipse() {
        for i in 0..500 {
            let f = |step: f64| (f64::from(i) * step).fract();
            let (a, b) = (10.0 + 90.0 * f(0.618), 0.2 + 0.7 * f(0.414));
            let (turn, start) = (PI * f(0.732), 2.0 * PI * f(0.236));
            let span = PI * (1.0 + 0.6 * f(0.303));
            let points: Vec<_> = (0..5)
                .map(|k| {
                    let t = start + span * f64::from(k) / 4.0;
                    let (x, y) = (a * t.cos(), a * b * t.sin());
                    let (sin, cos) = turn.sin_cos();
                    Point2::new(320.0 + x * cos - y * sin, 240.0 + x * sin + y * cos)
                })
                .collect();
            let want = [320.0, 240.0, 2.0 * a, 2.0 * a * b, turn.to_degrees()];
            for fit in FITS {
                assert_close(summary(fit(&points).unwrap()), want, 1e-4);
            }
        }
    }

    /// The conic through these five points is a hyperbola. cv2 5.1 gives this
    /// ellipse with fitEllipse, fitEllipseAMS and fitEllipseDirect alike.
    #[test]
    fn five_points_of_a_hyperbola_still_give_an_ellipse() {
        let points = [(0, 0), (9, 1), (1, 8), (10, 12), (4, 3)]
            .map(|(x, y)| Point2::new(f64::from(x), f64::from(y)));
        let want = [6.078320, 5.784701, 14.538114, 10.047008, 42.855057];
        for fit in FITS {
            assert_close(summary(fit(&points).unwrap()), want, 2e-5);
        }
    }

    #[test]
    fn four_points_determine_no_ellipse() {
        let points = ellipse_points(0.0, 0.0, 4.0, 2.0, 0.0, 4);
        // The same points again tell nothing new.
        let repeated = points.repeat(3);
        for fit in FITS {
            for n in 0..=4 {
                assert!(fit(&points[..n]).is_none(), "{n} points");
            }
            assert!(fit(&repeated).is_none());
        }
    }

    /// Rounding moves the points off the line, in both precisions.
    #[test]
    fn points_on_a_line_determine_no_ellipse() {
        for i in 0..500 {
            let f = |step: f64| (f64::from(i) * step).fract();
            let (sin, cos) = (PI * f(0.732)).sin_cos();
            let (x, y) = (1000.0 * f(0.618), 1000.0 * f(0.414));
            for n in [5, 6, 20] {
                let points: Vec<_> = (0..n)
                    .map(|k| 200.0 * (f(0.236) + f64::from(k) * 0.618).fract())
                    .map(|t| Point2::new(x + t * cos, y + t * sin))
                    .collect();
                let single: Vec<_> = points.iter().map(|p| p.cast::<f32>().cast()).collect();
                for fit in FITS {
                    assert!(fit(&points).is_none(), "{points:?}");
                    assert!(fit(&single).is_none(), "{single:?}");
                }
            }
        }
        let undefined = [
            (0.0, 0.0),
            (1.0, f64::NAN),
            (2.0, 0.0),
            (3.0, 4.0),
            (0.0, 5.0),
        ]
        .map(|(x, y)| Point2::new(x, y));
        assert!(FITS.iter().all(|fit| fit(&undefined).is_none()));
    }

    /// Ellipses far from the origin, tiny, wider than 10^4 pixels, and flat.
    #[test]
    fn any_size_place_and_flatness() {
        for (a, b, offset) in [
            (4e-6, 3e-6, 0.0),
            (4e3, 3e3, 0.0),
            (4e4, 3e4, -7e4),
            (4e8, 3e8, 0.0),
            (4.0, 3.0, 1e6),
            (50.0, 0.05, 300.0),
        ] {
            for n in [5, 40] {
                let points = ellipse_points(offset, 2.0 * offset, a, b, 0.7, n);
                let want = [offset, 2.0 * offset, 2.0 * a, 2.0 * b, 0.7f64.to_degrees()];
                for fit in FITS {
                    let mut got = summary(fit(&points).unwrap());
                    assert!((got[4] - want[4]).abs() < 1e-6, "{got:?} is not {want:?}");
                    got[4] = want[4];
                    assert_close(got, want, 1e-8 * a);
                }
            }
        }
    }

    #[test]
    fn test_fit_ellipse_rotated() {
        let pts = ellipse_points(50.0, 60.0, 80.0, 30.0, 0.3, 400);
        let result = fit_ellipse(&pts).unwrap();
        assert!((result.center.x - 50.0).abs() < 10.0);
        assert!((result.center.y - 60.0).abs() < 10.0);
        assert!(result.size.0 > 100.0);
        assert!(result.size.1 > 10.0);
    }
}
