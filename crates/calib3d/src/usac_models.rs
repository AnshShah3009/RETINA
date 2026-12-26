//! USAC estimators of the homography, the fundamental and essential matrices
//! and the camera pose.

use crate::Result;
use crate::essential::EssentialSolver;
use crate::pnp::{MAX_STEPS, PnpSolver, better_tilt, solve_pnp_refine_lens};
use crate::robust_fit::{BLOCK, Problem, Sampler, UsacOptions, samples_needed, search, within};
use crate::two_view::{Pair, motion_from_essential};
use crate::usac::UsacResult;
use cv_core::{CameraIntrinsics, Error, LensModel, PinholeModel, Pose};
use nalgebra::{Matrix3, Point2, Point3, SMatrix, SVector, Vector2, Vector3};

/// The homography that maps most of `src` onto `dst`, as `cv::findHomography`
/// finds it with a `USAC_*` method. Needs four points, no three on a line.
///
/// An inlier lies within `options.threshold` pixels of its place in the second
/// image. The model minimises the squared distances of the inliers, and has a
/// Frobenius norm of 1, or a last element of 1 where that is not close to zero.
///
/// # Errors
/// Fewer than four points, lists of different lengths, values that are not
/// finite, or only degenerate samples.
///
/// ```
/// use cv_calib3d::{ScoreMethod, UsacOptions, find_homography_usac};
/// use nalgebra::{Matrix3, Point2, Vector3};
///
/// let truth = Matrix3::new(1.1, 0.1, 20.0, -0.05, 0.95, 8.0, 1e-4, 2e-4, 1.0);
/// let src: Vec<_> =
///     (0..30).map(|i| Point2::new((i % 6) as f64 * 50.0, (i / 6) as f64 * 40.0)).collect();
/// let mut dst: Vec<_> = src
///     .iter()
///     .map(|p| Point2::from_homogeneous(truth * p.to_homogeneous()).unwrap())
///     .collect();
/// for i in [2, 11, 17, 23] {
///     dst[i].y -= 60.0;
/// }
/// let options = UsacOptions { scoring: ScoreMethod::Magsac, ..UsacOptions::new(2.0) };
/// let fit = find_homography_usac(&src, &dst, &options).unwrap();
/// assert!((fit.model - truth).norm() < 1e-8);
/// assert_eq!(fit.inliers, 26);
/// ```
pub fn find_homography_usac(
    src: &[Point2<f64>],
    dst: &[Point2<f64>],
    options: &UsacOptions,
) -> Result<UsacResult<Matrix3<f64>>> {
    let mut fit = search(&HomographyProblem(&Images::new(src, dst)?), options)?;
    let h = &mut fit.model;
    *h /= h.norm();
    if h[(2, 2)].abs() > 1e-9 {
        *h /= h[(2, 2)];
    }
    Ok(fit)
}

/// The fundamental matrix that most of the matches agree on, as
/// `cv::findFundamentalMat` finds it with a `USAC_*` method. Needs seven
/// matches, not all in one plane.
///
/// Most of them may be: when a wall or a floor holds the greater part of the
/// inliers, the matches off it decide between the many matrices that fit it.
/// [`ScoreMethod::Lmeds`](crate::ScoreMethod::Lmeds) cannot do that, since
/// these matches do not change the median.
///
/// Inliers have a Sampson distance of at most `options.threshold` pixels. The
/// model minimises those distances and has a Frobenius norm of 1.
///
/// # Errors
/// Fewer than seven points, lists of different lengths, values that are not
/// finite, or only degenerate samples.
///
/// ```
/// use cv_calib3d::{UsacOptions, find_fundamental_mat_usac};
/// use nalgebra::{Point2, Point3, Vector3};
///
/// // A camera with a focal length of 500 that moves sideways.
/// let project = |p: &Point3<f64>, x: f64| {
///     Point2::new((p.x - x) / p.z * 500.0 + 320.0, p.y / p.z * 500.0 + 240.0)
/// };
/// let scene: Vec<_> = (0..40)
///     .map(|i| {
///         let depth = 3.0 + (i * 7 % 11) as f64 * 0.3;
///         Point3::new((i % 8) as f64 * 0.4 - 1.4, (i / 8) as f64 * 0.4 - 0.8, depth)
///     })
///     .collect();
/// let a: Vec<_> = scene.iter().map(|p| project(p, 0.0)).collect();
/// let mut b: Vec<_> = scene.iter().map(|p| project(p, 0.3)).collect();
/// b[9].y += 30.0;
/// let fit = find_fundamental_mat_usac(&a, &b, &UsacOptions::new(1.0)).unwrap();
/// // Every match stays on its row.
/// assert!((fit.model[(1, 2)] + fit.model[(2, 1)]).abs() < 1e-9);
/// assert_eq!((fit.inliers, fit.mask[9]), (39, false));
/// ```
pub fn find_fundamental_mat_usac(
    pts1: &[Point2<f64>],
    pts2: &[Point2<f64>],
    options: &UsacOptions,
) -> Result<UsacResult<Matrix3<f64>>> {
    let mut fit = search(&FundamentalProblem(Images::new(pts1, pts2)?), options)?;
    fit.model /= fit.model.norm();
    Ok(fit)
}

/// The essential matrix that most of the matches agree on, as
/// `cv::findEssentialMat` finds it with a `USAC_*` method. Needs five matches.
///
/// Both images come from the camera `intrinsics`, without distortion. Inliers
/// have a Sampson distance of at most `options.threshold` pixels, which the
/// model minimises over all valid essential matrices.
/// [`recover_pose_from_essential`](crate::recover_pose_from_essential) gives
/// the motion.
///
/// # Errors
/// Fewer than five points, lists of different lengths, values that are not
/// finite, a camera without a focal length, or only degenerate samples.
pub fn find_essential_mat_usac(
    pts1: &[Point2<f64>],
    pts2: &[Point2<f64>],
    intrinsics: &CameraIntrinsics,
    options: &UsacOptions,
) -> Result<UsacResult<Matrix3<f64>>> {
    // Checks the lengths and the values.
    Images::new(pts1, pts2)?;
    let k = intrinsics;
    let focal = 0.5 * (k.fx + k.fy);
    if intrinsics.try_inverse_matrix().is_none() || !(focal > 0.0 && focal.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "the focal lengths must be positive, got {} and {}",
            k.fx, k.fy
        )));
    }
    let ray = |p: &Point2<f64>| Vector2::new((p.x - k.cx) / k.fx, (p.y - k.cy) / k.fy);
    let problem = EssentialProblem {
        rays: pts1
            .iter()
            .zip(pts2)
            .map(|(a, b)| (ray(a), ray(b)))
            .collect(),
        focal,
    };
    search(&problem, options)
}

/// The camera pose that most of the points agree on, for any [`LensModel`], as
/// `cv::solvePnPRansac` finds it with a `USAC_*` method. Needs four points.
///
/// Errors are distances in the distorted image, in pixels.
///
/// # Errors
/// Fewer than four points, lists of different lengths, values that are not
/// finite, a camera without a focal length, or only degenerate samples.
///
/// ```
/// use cv_calib3d::{UsacOptions, project_points_with_distortion, solve_pnp_usac};
/// use cv_core::{CameraIntrinsics, Distortion, Pose};
/// use nalgebra::{Matrix3, Point3, Vector3};
///
/// let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
/// let lens = Distortion::new(-0.1, 0.01, 0.0, 0.0, 0.0);
/// let pose = Pose::new(Matrix3::identity(), Vector3::new(0.1, -0.2, 4.0));
/// let object: Vec<_> = (0..16)
///     .map(|i| Point3::new((i % 4) as f64 - 1.5, (i / 4) as f64 - 1.0, (i % 3) as f64 * 0.4))
///     .collect();
/// let mut pixels = project_points_with_distortion(&object, &k, &pose, &lens).unwrap();
/// pixels[5].x += 40.0;
/// let fit = solve_pnp_usac(&object, &pixels, &k, &lens, &UsacOptions::new(2.0)).unwrap();
/// assert!((fit.model.translation - pose.translation).norm() < 1e-8);
/// assert_eq!(fit.inliers, 15);
/// ```
pub fn solve_pnp_usac<L: LensModel>(
    object_points: &[Point3<f64>],
    image_points: &[Point2<f64>],
    intrinsics: &CameraIntrinsics,
    lens: &L,
    options: &UsacOptions,
) -> Result<UsacResult<Pose>> {
    if object_points.len() != image_points.len() || object_points.len() < 4 {
        return Err(Error::InvalidInput(format!(
            "solve_pnp_usac needs >=4 paired points, got {} and {}",
            object_points.len(),
            image_points.len()
        )));
    }
    let finite = object_points.iter().flat_map(|p| p.coords.iter());
    if !finite
        .chain(image_points.iter().flat_map(|p| p.coords.iter()))
        .all(|v| v.is_finite())
    {
        return Err(Error::InvalidInput("the points must be finite".into()));
    }
    if intrinsics.try_inverse_matrix().is_none() {
        return Err(Error::InvalidInput(
            "the focal lengths must not be zero".into(),
        ));
    }
    let problem = PoseProblem {
        object: object_points,
        image: image_points,
        model: PinholeModel::new(*intrinsics, *lens),
    };
    search(&problem, options)
}

/// Matches between two images, in pixels and in coordinates with zero mean and
/// a spread near one.
struct Images {
    pixels: [Vec<Point2<f64>>; 2],
    scaled: [Vec<Vector3<f64>>; 2],
    /// Pixels to scaled coordinates.
    scaling: [Matrix3<f64>; 2],
}

impl Images {
    fn new(a: &[Point2<f64>], b: &[Point2<f64>]) -> Result<Self> {
        if a.len() != b.len() {
            return Err(Error::InvalidInput(format!(
                "{} points in the first image and {} in the second",
                a.len(),
                b.len()
            )));
        }
        if !a
            .iter()
            .chain(b)
            .all(|p| p.x.is_finite() && p.y.is_finite())
        {
            return Err(Error::InvalidInput("the points must be finite".into()));
        }
        let scaling = [a, b].map(scaling);
        let scale = |points: &[Point2<f64>], m: &Matrix3<f64>| {
            points.iter().map(|p| m * p.to_homogeneous()).collect()
        };
        Ok(Self {
            scaled: [scale(a, &scaling[0]), scale(b, &scaling[1])],
            pixels: [a.to_vec(), b.to_vec()],
            scaling,
        })
    }

    /// Match `i` in the coordinates of another `scaling`.
    fn transformed(&self, i: usize, scaling: &[Matrix3<f64>; 2]) -> [Vector3<f64>; 2] {
        [0, 1].map(|image| {
            let (p, m) = (self.pixels[image][i], &scaling[image]);
            Vector3::new(m.m11 * p.x + m.m13, m.m22 * p.y + m.m23, 1.0)
        })
    }
}

/// The transform that gives most points coordinates near one.
///
/// From medians: with means, one outlier that is far enough away would move all
/// the good points to one place.
fn scaling(points: &[Point2<f64>]) -> Matrix3<f64> {
    if points.is_empty() {
        return Matrix3::identity();
    }
    let median = |mut values: Vec<f64>| {
        let middle = values.len() / 2;
        *values.select_nth_unstable_by(middle, f64::total_cmp).1
    };
    let x = median(points.iter().map(|p| p.x).collect());
    let y = median(points.iter().map(|p| p.y).collect());
    let distances: Vec<f64> = points.iter().map(|p| (p.x - x).hypot(p.y - y)).collect();
    let mean = distances.iter().sum::<f64>() / distances.len() as f64;
    // The mean when half of the points are in one place.
    let spread = Some(median(distances)).filter(|d| *d > 0.0).unwrap_or(mean);
    scaled_by(Vector2::new(x, y), spread)
}

/// The transform that gives the `chosen` points zero mean and a mean distance of
/// the square root of two (Hartley 1997).
///
/// [`scaling`] is not good enough for a least-squares fit: when half of the points
/// are in one spot, it makes the others very large.
fn scaling_of(points: &[Point2<f64>], chosen: &[usize]) -> Matrix3<f64> {
    let per = 1.0 / chosen.len() as f64;
    let mean: Vector2<f64> = chosen.iter().map(|&i| points[i].coords * per).sum();
    let distance = |&i: &usize| (points[i].coords - mean).norm() * per;
    scaled_by(mean, chosen.iter().map(distance).sum())
}

/// Moves `center` to the origin and scales `spread` to the square root of two.
/// The identity when that is not possible.
fn scaled_by(center: Vector2<f64>, spread: f64) -> Matrix3<f64> {
    let s = std::f64::consts::SQRT_2 / spread;
    if !(s > 0.0 && s.is_finite()) {
        return Matrix3::identity();
    }
    Matrix3::new(s, 0.0, -s * center.x, 0.0, s, -s * center.y, 0.0, 0.0, 1.0)
}

struct HomographyProblem<'a>(&'a Images);

/// The matrix that maps the first three unit points and `(1, 1, 1)` to `p`,
/// and the coordinates of the fourth point in the first three. `None` when
/// three of the points are on a line.
fn projective_basis(p: [Vector3<f64>; 4]) -> Option<(Matrix3<f64>, Vector3<f64>)> {
    let m = Matrix3::from_columns(&p[..3]);
    // Twice the area of the triangle. Rounding leaves about 1e-16 for a line.
    if m.determinant().abs() < 1e-12 {
        return None;
    }
    let weights = m.try_inverse()? * p[3];
    if !weights.iter().all(|w| w.abs() > 1e-6 && w.abs() < 1e6) {
        return None;
    }
    Some((m * Matrix3::from_diagonal(&weights), weights))
}

impl Problem for HomographyProblem<'_> {
    type Model = Matrix3<f64>;
    const SAMPLE: usize = 4;

    fn len(&self) -> usize {
        self.0.pixels[0].len()
    }

    fn solve(&self, sample: &[usize], models: &mut Vec<Self::Model>) {
        let corners = |image: usize| [0, 1, 2, 3].map(|i| self.0.scaled[image][sample[i]]);
        let Some((from, w1)) = projective_basis(corners(0)) else {
            return;
        };
        let Some((to, w2)) = projective_basis(corners(1)) else {
            return;
        };
        // Each weight has the sign of a triangle's area. They change together,
        // or the four points are not seen from one side of the plane.
        let signs = w1.component_mul(&w2);
        if signs.min() < 0.0 && signs.max() > 0.0 {
            return;
        }
        let Some(inverse) = from.try_inverse() else {
            return;
        };
        let Some(back) = self.0.scaling[1].try_inverse() else {
            return;
        };
        models.push(back * to * inverse * self.0.scaling[0]);
    }

    /// Gauss-Newton on the distances in the second image.
    fn refit(&self, inliers: &[usize], start: &Self::Model) -> Option<Self::Model> {
        let scaling = [0, 1].map(|image| scaling_of(&self.0.pixels[image], inliers));
        let back = scaling[1].try_inverse()?;
        let mut h = scaling[1] * start * scaling[0].try_inverse()?;
        for _ in 0..3 {
            h /= h.norm();
            // The normal matrix consists of sums of weights times `a a'`: the
            // weights of its blocks [0,0] = [1,1], [2,0], [2,1] and [2,2].
            let mut sums = [Matrix3::<f64>::zeros(); 4];
            let mut right = Matrix3::<f64>::zeros();
            for &i in inliers {
                let [a, b] = self.0.transformed(i, &scaling);
                let p = h * a;
                let w = 1.0 / p.z;
                if !w.is_finite() {
                    return None;
                }
                let (x, y) = (p.x * w, p.y * w);
                let (rx, ry) = (x - b.x, y - b.y);
                let ww = w * w;
                for (sum, weight) in sums.iter_mut().zip([1.0, -x, -y, x * x + y * y]) {
                    let q = a * (ww * weight);
                    for column in 0..3 {
                        for row in column..3 {
                            sum[(row, column)] += q[row] * a[column];
                        }
                    }
                }
                for (row, r) in [rx, ry, -(x * rx + y * ry)].into_iter().enumerate() {
                    for column in 0..3 {
                        right[(row, column)] += w * r * a[column];
                    }
                }
            }
            let mut jtj = SMatrix::<f64, 9, 9>::zeros();
            for (row, column, sum) in [(0, 0, 0), (1, 1, 0), (2, 0, 1), (2, 1, 2), (2, 2, 3)] {
                sums[sum].fill_upper_triangle_with_lower_triangle();
                jtj.fixed_view_mut::<3, 3>(3 * row, 3 * column)
                    .copy_from(&sums[sum]);
            }
            let jtr = SVector::<f64, 9>::from_fn(|i, _| right[(i / 3, i % 3)]);
            // The scale of h changes nothing. Hold it, which also makes the
            // system definite.
            let direction = SVector::<f64, 9>::from_fn(|i, _| h[(i / 3, i % 3)]);
            jtj.syger(jtj.trace(), &direction, &direction, 1.0);
            let step = jtj.cholesky()?.solve(&jtr);
            h -= Matrix3::from_row_slice(step.as_slice());
            if step.norm() < 1e-12 {
                break;
            }
        }
        Some(back * h * scaling[0])
    }

    fn squared_errors(
        &self,
        h: &Self::Model,
        points: impl Iterator<Item = usize>,
        out: &mut [f64],
    ) {
        let [a, b] = &self.0.pixels;
        for (i, e) in points.zip(out) {
            let (a, b) = (&a[i], &b[i]);
            let w = 1.0 / (h[(2, 0)] * a.x + h[(2, 1)] * a.y + h[(2, 2)]);
            let x = (h[(0, 0)] * a.x + h[(0, 1)] * a.y + h[(0, 2)]) * w - b.x;
            let y = (h[(1, 0)] * a.x + h[(1, 1)] * a.y + h[(1, 2)]) * w - b.y;
            *e = x * x + y * y;
        }
    }

    fn positions(&self) -> Vec<Point2<f64>> {
        self.0.pixels[0].clone()
    }
}

struct FundamentalProblem(Images);

/// The share of the inliers of a fundamental matrix on one plane, from which on
/// samples from the plane may have decided it.
const PLANE_SHARE: f64 = 0.6;

impl FundamentalProblem {
    /// The homography that at least [`PLANE_SHARE`] of `inliers` follow.
    fn plane(&self, inliers: &[usize], limit: f64, sampler: &mut Sampler) -> Option<Matrix3<f64>> {
        // A few hundred points show it as well as all of them.
        let step = inliers.len().div_ceil(500).max(1);
        let some: Vec<usize> = inliers.iter().copied().step_by(step).collect();
        if some.len() < 8 {
            return None;
        }
        let problem = HomographyProblem(&self.0);
        let followers = |h: &Matrix3<f64>| within(&problem, h, some.iter().copied(), 4.0 * limit);
        let mut best = Vec::new();
        let mut plane = None;
        let mut sample = [0; 4];
        let mut models = Vec::new();
        for _ in 0..samples_needed(PLANE_SHARE, 4, 0.999).ceil() as usize {
            sampler.draw(some.len(), &mut sample);
            models.clear();
            problem.solve(&sample.map(|i| some[i]), &mut models);
            for h in models.drain(..) {
                let found = followers(&h);
                if found.len() > best.len() {
                    best = found;
                    plane = Some(h);
                }
            }
        }
        let mut plane = plane?;
        for _ in 0..2 {
            plane = problem.refit(&best, &plane)?;
            best = followers(&plane);
        }
        (best.len() as f64 >= PLANE_SHARE * some.len() as f64).then_some(plane)
    }

    /// From scaled coordinates to pixels.
    fn to_pixels(&self, f: &Matrix3<f64>) -> Matrix3<f64> {
        in_pixels(f, &self.0.scaling)
    }
}

/// The fundamental matrix between pixels, of norm 1, for one between points that
/// `scaling` made of them.
fn in_pixels(f: &Matrix3<f64>, scaling: &[Matrix3<f64>; 2]) -> Matrix3<f64> {
    let f = scaling[1].transpose() * f * scaling[0];
    f / f.norm()
}

/// The two matrices that span the solutions of `x2' F x1 = 0` for seven
/// matches, by elimination with full pivoting. `None` when there are more.
fn seven_point_basis(rows: [[f64; 9]; 7]) -> Option<[Matrix3<f64>; 2]> {
    let mut m = rows;
    let mut order: [usize; 9] = std::array::from_fn(|i| i);
    for k in 0..7 {
        let (mut row, mut column) = (k, k);
        for i in k..7 {
            for j in k..9 {
                if m[i][j].abs() > m[row][column].abs() {
                    (row, column) = (i, j);
                }
            }
        }
        if !(m[row][column].abs() > 1e-9) {
            return None;
        }
        m.swap(k, row);
        order.swap(k, column);
        for r in &mut m {
            r.swap(k, column);
        }
        let pivot = m[k];
        for (i, r) in m.iter_mut().enumerate() {
            if i != k {
                let factor = r[k] / pivot[k];
                for j in k..9 {
                    r[j] -= factor * pivot[j];
                }
            }
        }
    }
    Some([7, 8].map(|free| {
        let mut f = [0.0; 9];
        f[order[free]] = 1.0;
        for k in 0..7 {
            f[order[k]] = -m[k][free] / m[k][k];
        }
        let f = Matrix3::from_row_slice(&f);
        f / f.norm()
    }))
}

pub(crate) fn adjugate(m: &Matrix3<f64>) -> Matrix3<f64> {
    let [a, b, c] = [0, 1, 2].map(|i| m.column(i).into_owned());
    Matrix3::from_rows(&[
        b.cross(&c).transpose(),
        c.cross(&a).transpose(),
        a.cross(&b).transpose(),
    ])
}

/// The real roots of `c[3] x^3 + c[2] x^2 + c[1] x + c[0]`.
pub(crate) fn real_roots(c: [f64; 4]) -> Vec<f64> {
    let scale = c.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if c[3].abs() <= 1e-12 * scale {
        if c[2].abs() <= 1e-12 * scale {
            return if c[1] != 0.0 {
                vec![-c[0] / c[1]]
            } else {
                Vec::new()
            };
        }
        let discriminant = c[1] * c[1] - 4.0 * c[2] * c[0];
        if discriminant < 0.0 {
            return Vec::new();
        }
        let q = -0.5 * (c[1] + discriminant.sqrt().copysign(c[1]));
        let mut roots = vec![q / c[2]];
        if q != 0.0 {
            roots.push(c[0] / q);
        }
        return roots;
    }
    let (a, b, d) = (c[2] / c[3], c[1] / c[3], c[0] / c[3]);
    let q = (a * a - 3.0 * b) / 9.0;
    let r = (2.0 * a * a * a - 9.0 * a * b + 27.0 * d) / 54.0;
    let mut roots = if r * r < q * q * q {
        let theta = (r / (q * q * q).sqrt()).clamp(-1.0, 1.0).acos();
        [0.0, 1.0, -1.0]
            .map(|turn| {
                -2.0 * q.sqrt() * ((theta + turn * std::f64::consts::TAU) / 3.0).cos() - a / 3.0
            })
            .to_vec()
    } else {
        let s = -(r.abs() + (r * r - q * q * q).sqrt()).cbrt().copysign(r);
        let t = if s != 0.0 { q / s } else { 0.0 };
        vec![s + t - a / 3.0]
    };
    // The closed form loses digits to cancellation; a Newton step returns them.
    for x in &mut roots {
        for _ in 0..2 {
            let value = ((*x + a) * *x + b) * *x + d;
            let slope = (3.0 * *x + 2.0 * a) * *x + b;
            if slope != 0.0 {
                *x -= value / slope;
            }
        }
    }
    roots
}

impl Problem for FundamentalProblem {
    type Model = Matrix3<f64>;
    const SAMPLE: usize = 7;

    fn len(&self) -> usize {
        self.0.pixels[0].len()
    }

    fn solve(&self, sample: &[usize], models: &mut Vec<Self::Model>) {
        let rows = std::array::from_fn(|i| {
            let (a, b) = (self.0.scaled[0][sample[i]], self.0.scaled[1][sample[i]]);
            std::array::from_fn(|j| b[j / 3] * a[j % 3])
        });
        let Some([f, g]) = seven_point_basis(rows) else {
            return;
        };
        // det(g + x d) = 0.
        let d = f - g;
        let cubic = [
            g.determinant(),
            (adjugate(&g) * d).trace(),
            (adjugate(&d) * g).trace(),
            d.determinant(),
        ];
        for x in real_roots(cubic) {
            let f = self.to_pixels(&(g + d * x));
            if f.iter().all(|v| v.is_finite()) {
                models.push(f);
            }
        }
    }

    /// Gauss-Newton on the Sampson distances, over matrices of norm 1 and
    /// determinant 0.
    fn refit(&self, inliers: &[usize], start: &Self::Model) -> Option<Self::Model> {
        if inliers.len() < 8 {
            return None;
        }
        let scaling = [0, 1].map(|image| scaling_of(&self.0.pixels[image], inliers));
        let first = scaling[0].try_inverse()?;
        let second = scaling[1].try_inverse()?;
        let mut f = second.transpose() * start * first;
        f /= f.norm();
        // Distances are in pixels of either image.
        let units = scaling.map(|m| m[(0, 0)] * m[(0, 0)]);
        for _ in 0..5 {
            let mut jtj = SMatrix::<f64, 9, 9>::zeros();
            let mut jtr = SVector::<f64, 9>::zeros();
            for &i in inliers {
                let [a, b] = self.0.transformed(i, &scaling);
                let (l2, l1) = (f * a, f.tr_mul(&b));
                let norm = units[1] * l2.xy().norm_squared() + units[0] * l1.xy().norm_squared();
                if !(norm > 0.0) {
                    continue;
                }
                let per = 1.0 / norm.sqrt();
                let r = b.dot(&l2) * per;
                let (g2, g1) = (l2 * (units[1] * r * per), l1 * (units[0] * r * per));
                let row = SVector::<f64, 9>::from_fn(|j, _| {
                    let (y, x) = (j / 3, j % 3);
                    let of_second = if y < 2 { g2[y] * a[x] } else { 0.0 };
                    let of_first = if x < 2 { g1[x] * b[y] } else { 0.0 };
                    per * (b[y] * a[x] - of_second - of_first)
                });
                jtj.syger(1.0, &row, &row, 1.0);
                jtr.axpy(r, &row, 1.0);
            }
            jtj.fill_upper_triangle_with_lower_triangle();
            let scale = jtj.trace();
            // The step that keeps both constraints to first order.
            let cofactors = adjugate(&f).transpose();
            let mut system = SMatrix::<f64, 11, 11>::zeros();
            let mut right = SVector::<f64, 11>::zeros();
            system
                .fixed_view_mut::<9, 9>(0, 0)
                .copy_from(&(jtj / scale));
            right.fixed_rows_mut::<9>(0).copy_from(&(-jtr / scale));
            for j in 0..9 {
                let at = (j / 3, j % 3);
                for (k, constraint) in [&f, &cofactors].into_iter().enumerate() {
                    system[(j, 9 + k)] = constraint[at];
                    system[(9 + k, j)] = constraint[at];
                }
            }
            right[10] = -f.determinant();
            let step = system.lu().solve(&right)?;
            let step = step.fixed_rows::<9>(0);
            if !step.iter().all(|v| v.is_finite()) {
                return None;
            }
            f += Matrix3::from_fn(|y, x| step[3 * y + x]);
            f /= f.norm();
            if step.norm() < 1e-12 {
                break;
            }
        }
        Some(in_pixels(&crate::dlt::enforce_rank2(&f)?, &scaling))
    }

    fn squared_errors(
        &self,
        f: &Self::Model,
        points: impl Iterator<Item = usize>,
        out: &mut [f64],
    ) {
        let [a, b] = &self.0.pixels;
        for (i, e) in points.zip(out) {
            let (a, b) = (&a[i], &b[i]);
            *e = sampson(f, a.x, a.y, b.x, b.y);
        }
    }

    fn positions(&self) -> Vec<Point2<f64>> {
        self.0.pixels[0].clone()
    }

    /// Five or more points of one plane in a sample give a matrix that holds the
    /// whole plane, whatever the epipole. Two matches off the plane fix it: each
    /// is on a line through the epipole with the place where the plane would
    /// have put it (plane and parallax; Chum, Werner and Matas 2005).
    fn beyond_degeneracy(
        &self,
        inliers: &[usize],
        limit: f64,
        sampler: &mut Sampler,
    ) -> Option<Self::Model> {
        let plane = self.plane(inliers, limit, sampler)?;
        let mut near = vec![false; self.len()];
        // Three times the threshold: next to the plane, noise turns the lines.
        for i in within(
            &HomographyProblem(&self.0),
            &plane,
            0..self.len(),
            9.0 * limit,
        ) {
            near[i] = true;
        }
        let off: Vec<usize> = (0..self.len()).filter(|&i| !near[i]).collect();
        if off.len() < 3 {
            return None;
        }
        let [first, second] = &self.0.scaled;
        let h = self.0.scaling[1] * plane * self.0.scaling[0].try_inverse()?;
        let line = |i: usize| second[i].cross(&(h * first[i]));
        let mut best = None;
        let mut least = f64::INFINITY;
        let mut needed = 1000.0;
        let mut pair = [0; 2];
        let mut errors = [0.0; BLOCK];
        let mut iterations = 0.0;
        while iterations < needed {
            iterations += 1.0;
            sampler.draw(off.len(), &mut pair);
            let epipole = line(off[pair[0]]).cross(&line(off[pair[1]]));
            let f = self.to_pixels(&(epipole.cross_matrix() * h));
            // The matches on the plane fit all of these matrices.
            let mut cost = 0.0;
            let mut good = 0;
            for block in off.chunks(BLOCK) {
                self.squared_errors(&f, block.iter().copied(), &mut errors);
                for e in &errors[..block.len()] {
                    // `min` returns the other operand for a NaN.
                    cost += e.min(limit);
                    good += usize::from(*e <= limit);
                }
                if cost >= least {
                    break;
                }
            }
            if cost < least {
                least = cost;
                best = Some(f);
                let share = good as f64 / off.len() as f64;
                needed = samples_needed(share, 2, 0.999).min(needed);
            }
        }
        best
    }
}

/// The squared Sampson distance.
#[inline]
fn sampson(f: &Matrix3<f64>, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    let u2 = f[(0, 0)] * x1 + f[(0, 1)] * y1 + f[(0, 2)];
    let v2 = f[(1, 0)] * x1 + f[(1, 1)] * y1 + f[(1, 2)];
    let w2 = f[(2, 0)] * x1 + f[(2, 1)] * y1 + f[(2, 2)];
    let u1 = f[(0, 0)] * x2 + f[(1, 0)] * y2 + f[(2, 0)];
    let v1 = f[(0, 1)] * x2 + f[(1, 1)] * y2 + f[(2, 1)];
    let value = x2 * u2 + y2 * v2 + w2;
    value * value / (u2 * u2 + v2 * v2 + u1 * u1 + v1 * v1)
}

struct EssentialProblem {
    rays: Vec<Pair>,
    /// Pixels per unit of the rays.
    focal: f64,
}

impl Problem for EssentialProblem {
    type Model = Matrix3<f64>;
    const SAMPLE: usize = 5;

    fn len(&self) -> usize {
        self.rays.len()
    }

    fn solve(&self, sample: &[usize], models: &mut Vec<Self::Model>) {
        // A repeated match leaves a family of solutions.
        let repeated = |i: usize| {
            let same = |&j: &usize| self.rays[j] == self.rays[sample[i]];
            sample[..i].iter().any(same)
        };
        if (1..Self::SAMPLE).any(repeated) {
            return;
        }
        let a = [0, 1, 2, 3, 4].map(|i| self.rays[sample[i]].0.into());
        let b = [0, 1, 2, 3, 4].map(|i| self.rays[sample[i]].1.into());
        if let Ok(candidates) = EssentialSolver::estimate_5point(&a, &b) {
            models.extend(
                candidates
                    .into_iter()
                    .filter(|e| e.iter().all(|v| v.is_finite())),
            );
        }
    }

    fn refit(&self, inliers: &[usize], start: &Self::Model) -> Option<Self::Model> {
        let chosen: Vec<Pair> = inliers.iter().map(|&i| self.rays[i]).collect();
        let motion = motion_from_essential(start)?;
        Some(motion.refine(&chosen, f64::INFINITY).essential())
    }

    fn squared_errors(
        &self,
        e: &Self::Model,
        points: impl Iterator<Item = usize>,
        out: &mut [f64],
    ) {
        let scale = self.focal * self.focal;
        for (i, out) in points.zip(out) {
            let (a, b) = &self.rays[i];
            *out = scale * sampson(e, a.x, a.y, b.x, b.y);
        }
    }

    fn positions(&self) -> Vec<Point2<f64>> {
        self.rays.iter().map(|(a, _)| Point2::from(*a)).collect()
    }
}

struct PoseProblem<'a, L> {
    object: &'a [Point3<f64>],
    image: &'a [Point2<f64>],
    model: PinholeModel<L>,
}

impl<L> PoseProblem<'_, L> {
    fn select(&self, points: &[usize]) -> (Vec<Point3<f64>>, Vec<Point2<f64>>) {
        let pair = |&i: &usize| (self.object[i], self.image[i]);
        points.iter().map(pair).unzip()
    }
}

impl<L: LensModel> Problem for PoseProblem<'_, L> {
    type Model = Pose;
    const SAMPLE: usize = 3;
    const MIN_INLIERS: usize = 4;

    fn len(&self) -> usize {
        self.object.len()
    }

    fn solve(&self, sample: &[usize], models: &mut Vec<Self::Model>) {
        let object = [0, 1, 2].map(|i| self.object[sample[i]].coords);
        let image = [0, 1, 2].map(|i| self.image[sample[i]].into());
        if let Ok(poses) = PnpSolver::estimate_p3p(&object, &image, &self.model) {
            models.extend(poses);
        }
    }

    fn refit(&self, inliers: &[usize], start: &Self::Model) -> Option<Self::Model> {
        let (object, image) = self.select(inliers);
        let (k, lens) = (&self.model.intrinsics, &self.model.distortion);
        solve_pnp_refine_lens(start, &object, &image, k, lens, MAX_STEPS).ok()
    }

    fn better_minimum(&self, inliers: &[usize], model: &Self::Model) -> Option<Self::Model> {
        let (object, image) = self.select(inliers);
        let (k, lens) = (&self.model.intrinsics, &self.model.distortion);
        better_tilt(model, &object, &image, k, lens)
    }

    fn squared_errors(
        &self,
        pose: &Self::Model,
        points: impl Iterator<Item = usize>,
        out: &mut [f64],
    ) {
        let k = &self.model.intrinsics;
        let rotation = pose.rotation_matrix();
        for (i, e) in points.zip(out) {
            let (p, q) = (&self.object[i], &self.image[i]);
            let pc = rotation * p.coords + pose.translation;
            // A point behind the camera has no pixel.
            *e = if pc.z > 0.0 {
                let (xd, yd) = self.model.distortion.distort(pc.x / pc.z, pc.y / pc.z);
                (k.fx * xd + k.cx - q.x).powi(2) + (k.fy * yd + k.cy - q.y).powi(2)
            } else {
                f64::INFINITY
            };
        }
    }

    fn positions(&self) -> Vec<Point2<f64>> {
        self.image.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_roots() {
        let check = |coefficients: [f64; 4], expected: &[f64]| {
            let mut roots = real_roots(coefficients);
            roots.sort_by(f64::total_cmp);
            assert_eq!(roots.len(), expected.len(), "{coefficients:?}: {roots:?}");
            for (a, b) in roots.iter().zip(expected) {
                assert!((a - b).abs() < 1e-12, "{coefficients:?}: {roots:?}");
            }
        };
        // (x - 1)(x - 2)(x + 3), and its negative.
        check([6.0, -7.0, 0.0, 1.0], &[-3.0, 1.0, 2.0]);
        check([-6.0, 7.0, 0.0, -1.0], &[-3.0, 1.0, 2.0]);
        // (x - 2)(x^2 + 1), x^2 - 4, 2x - 1, a constant.
        check([-2.0, 1.0, -2.0, 1.0], &[2.0]);
        check([-4.0, 0.0, 1.0, 0.0], &[-2.0, 2.0]);
        check([-1.0, 2.0, 0.0, 0.0], &[0.5]);
        check([1.0, 0.0, 0.0, 0.0], &[]);
        check([1.0, 0.0, 1.0, 0.0], &[]);
    }
}
