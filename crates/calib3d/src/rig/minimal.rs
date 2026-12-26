//! Poses of a rig from three or four viewing rays with different origins.
//!
//! A point `X` of the object lies on its ray, so for the two directions `n`
//! across that ray `n . (R X + t - s c) = 0`, with `c` the origin of the ray and
//! `s` the length of the rig's unit in units of the object. The equations are
//! linear in `t` and `s`. With those eliminated and the rotation written with the
//! Cayley parameters `(x, y, z)`, three quadratic equations in three unknowns
//! are left, which have up to eight common roots: Kukelova, Heller and
//! Fitzgibbon, *Efficient Intersection of Three Quadrics and Applications in
//! Computer Vision*, CVPR 2016.

use super::is_same_place;
use crate::Result;
use cv_core::{Error, Pose};
use nalgebra::{
    Matrix3, Point3, Rotation3, SMatrix, SVector, Similarity3, UnitQuaternion, Vector3,
};

/// The poses of a rig that sees three points, each along a ray with its own
/// origin: the generalised P3P problem. Up to eight.
///
/// `origins` and `directions` (of any length) are the rays in the frame of the
/// rig. A pose maps the frame of the points to that of the rig, and puts every
/// point on its ray, in front of the origin. Which one is right takes a fourth
/// point; [`solve_rig_pnp_usac`](crate::solve_rig_pnp_usac) does that.
///
/// The origins may coincide, which is the P3P problem.
///
/// # Errors
/// Values that are not finite, a direction of length zero, or points on a line.
///
/// ```
/// use cv_calib3d::solve_rig_p3p;
/// use cv_core::Pose;
/// use nalgebra::{Point3, Rotation3, Vector3};
///
/// let pose = Pose::new(Rotation3::new(Vector3::new(0.1, -0.7, 0.3)).into_inner(), Vector3::new(0.2, 0.1, 3.0));
/// let points = [Point3::new(-1.0, 0.0, 0.2), Point3::new(1.0, 0.3, 0.0), Point3::new(0.1, 0.8, 0.5)];
/// let origins = [Vector3::zeros(), Vector3::new(0.5, 0.0, 0.0), Vector3::new(0.0, 0.0, -0.4)];
/// let directions = [0, 1, 2].map(|i| pose.transform_point(&points[i]).coords - origins[i]);
/// let found = solve_rig_p3p(&origins, &directions, &points).unwrap();
/// assert!(found.iter().any(|p| (p.matrix() - pose.matrix()).norm() < 1e-8));
/// ```
pub fn solve_rig_p3p(
    origins: &[Vector3<f64>; 3],
    directions: &[Vector3<f64>; 3],
    points: &[Point3<f64>; 3],
) -> Result<Vec<Pose>> {
    check(origins, directions, points)?;
    let mut found = Vec::new();
    solve::<3, 6, 3>(origins, directions, &points.map(|p| p.coords), &mut found);
    Ok(found
        .iter()
        .map(|s| Pose::from_quat_translation(s.isometry.rotation, s.isometry.translation.vector))
        .collect())
}

/// The poses of a rig that sees four points, and the ratio of the two units of
/// length: the generalised P4P problem with unknown scale. Up to eight, best
/// first.
///
/// As [`solve_rig_p3p`], for points from a map without a metric scale, such as
/// one from structure from motion. A result maps a point `X` to `s R X + t` in
/// the frame and the unit of the rig. Four points give one equation too many;
/// the results are sorted by how well they meet it. The same point on two rays is
/// allowed, but gives no equation too many, so that the order then means nothing.
///
/// # Errors
/// As [`solve_rig_p3p`], and origins that coincide, since the size of the rig
/// then shows nowhere.
///
/// ```
/// use cv_calib3d::solve_rig_p4p_scale;
/// use nalgebra::{Point3, Similarity3, Vector3};
///
/// let truth = Similarity3::new(Vector3::new(0.2, 0.1, 3.0), Vector3::new(0.1, -0.7, 0.3), 0.25);
/// let points = [[-4.0, 0.0, 1.0], [4.0, 1.0, 0.0], [0.5, 3.0, 2.0], [1.0, -3.0, 0.7]].map(Point3::from);
/// let origins = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.3, 0.0], [0.5, 0.0, 0.0]].map(Vector3::from);
/// let directions = [0, 1, 2, 3].map(|i| (truth * points[i]).coords - origins[i]);
/// let found = solve_rig_p4p_scale(&origins, &directions, &points).unwrap();
/// assert!((found[0].scaling() - 0.25).abs() < 1e-8);
/// ```
pub fn solve_rig_p4p_scale(
    origins: &[Vector3<f64>; 4],
    directions: &[Vector3<f64>; 4],
    points: &[Point3<f64>; 4],
) -> Result<Vec<Similarity3<f64>>> {
    check(origins, directions, points)?;
    if (1..4).all(|i| is_same_place(&origins[i], &origins[0])) {
        return Err(Error::InvalidInput(
            "rays from one point do not tell the scale".into(),
        ));
    }
    let mut found = Vec::new();
    solve::<4, 8, 4>(origins, directions, &points.map(|p| p.coords), &mut found);
    Ok(found)
}

fn check(
    origins: &[Vector3<f64>],
    directions: &[Vector3<f64>],
    points: &[Point3<f64>],
) -> Result<()> {
    let coords = points.iter().map(|p| &p.coords);
    if !origins
        .iter()
        .chain(directions)
        .chain(coords)
        .all(|v| v.iter().all(|x| x.is_finite()))
    {
        return Err(Error::InvalidInput(
            "the rays and points must be finite".into(),
        ));
    }
    if directions.iter().any(|d| d.norm() == 0.0) {
        return Err(Error::InvalidInput("a direction has length zero".into()));
    }
    // Points are on a line if no triangle with the longest side has an area.
    let sides: Vec<_> = points[1..].iter().map(|p| p - points[0]).collect();
    let longest = sides.iter().fold(
        Vector3::zeros(),
        |a, b| if b.norm() > a.norm() { *b } else { a },
    );
    let largest = sides
        .iter()
        .map(|s| longest.cross(s).norm())
        .fold(0.0, f64::max);
    if !(largest > 1e-12 * longest.norm_squared()) {
        return Err(Error::InvalidInput("the points are on a line".into()));
    }
    Ok(())
}

/// Appends the poses for `P` rays to `out`. `ROWS` is `2 P`, and `LINEAR` the
/// number of unknowns to eliminate: 3 for the translation, 4 for the scale too.
pub(super) fn solve<const P: usize, const ROWS: usize, const LINEAR: usize>(
    origins: &[Vector3<f64>; P],
    directions: &[Vector3<f64>; P],
    points: &[Vector3<f64>; P],
    out: &mut Vec<Similarity3<f64>>,
) {
    let with_scale = LINEAR == 4;
    // The Cayley parameters are infinite for half a turn. A fixed turn that no
    // set of axes shares moves that case, and those of points in a plane of the
    // axes, to where no input is.
    let turn = Rotation3::from_axis_angle(
        &nalgebra::Unit::new_normalize(Vector3::new(0.557, -0.413, 0.721)),
        1.2345,
    );
    let mean = points.iter().sum::<Vector3<f64>>() / P as f64;
    let unit = points.iter().map(|p| (p - mean).norm()).fold(0.0, f64::max);
    if !(unit > 0.0) {
        return;
    }
    let object = points.map(|p| turn * (p - mean) / unit);
    // Rows of `n . t - s n . c` and the quadratic of the rotation.
    let mut across = [Vector3::zeros(); ROWS];
    let mut linear = SMatrix::<f64, ROWS, LINEAR>::zeros();
    let mut quadratic = [[0.0; 10]; ROWS];
    let origin = origins.iter().sum::<Vector3<f64>>() / P as f64;
    for i in 0..P {
        let d = directions[i].normalize();
        let n = d.cross(&Vector3::ith(d.iamin(), 1.0)).normalize();
        for (k, n) in [n, d.cross(&n)].into_iter().enumerate() {
            let row = 2 * i + k;
            across[row] = n;
            quadratic[row] = rotated_dot(&n, &object[i]);
            for j in 0..3 {
                linear[(row, j)] = n[j];
            }
            let offset = -n.dot(&(origins[i] - origin));
            if with_scale {
                linear[(row, 3)] = offset;
            } else {
                // One, times the common denominator of the rotation.
                for m in [X2, Y2, Z2, ONE] {
                    quadratic[row][m] += offset / unit;
                }
            }
        }
    }
    let mut eliminated = linear;
    let mut quadrics = quadratic;
    if !eliminate(&mut eliminated, &mut quadrics) {
        return;
    }
    let quadrics = &mut quadrics[LINEAR..];
    if with_scale {
        // Two rays that meet in one point leave an equation without the pose,
        // which must not be one of the three to solve.
        let size = |q: &Quadric| q.iter().map(|c| c * c).sum::<f64>();
        let smallest = (0..4).min_by(|&a, &b| size(&quadrics[a]).total_cmp(&size(&quadrics[b])));
        quadrics.swap(smallest.unwrap_or(3), 3);
    }
    let mut roots = [Vector3::zeros(); 8];
    let count = intersect([&quadrics[0], &quadrics[1], &quadrics[2]], &mut roots);
    let first = out.len();
    let mut misfits = [0.0; 8];
    let normal = linear.transpose() * linear;
    let Some(normal) = normal.cholesky() else {
        return;
    };
    for root in &roots[..count] {
        let quaternion =
            UnitQuaternion::new_normalize(nalgebra::Quaternion::from_parts(1.0, *root));
        let rotation = quaternion.to_rotation_matrix();
        let mut right = SVector::<f64, LINEAR>::zeros();
        let at: [Vector3<f64>; P] = object.map(|p| rotation * p);
        for (row, n) in across.iter().enumerate() {
            let mut value = n.dot(&at[row / 2]);
            if !with_scale {
                value -= n.dot(&(origins[row / 2] - origin)) / unit;
            }
            right -= linear.row(row).transpose() * value;
        }
        let solution = normal.solve(&right);
        let shift = Vector3::new(solution[0], solution[1], solution[2]);
        let rig_unit = if with_scale { solution[3] } else { 1.0 / unit };
        if !(rig_unit > 0.0) || !shift.iter().all(|v| v.is_finite()) {
            continue;
        }
        let in_front = (0..P).all(|i| {
            let from_origin = at[i] + shift - (origins[i] - origin) * rig_unit;
            from_origin.dot(&directions[i]) > 0.0
        });
        if !in_front {
            continue;
        }
        let scale = if with_scale {
            1.0 / (rig_unit * unit)
        } else {
            1.0
        };
        let rotation = quaternion * UnitQuaternion::from_rotation_matrix(&turn);
        let translation = shift / rig_unit + origin - rotation * mean * scale;
        let last = out.len();
        if with_scale {
            misfits[last - first] = value(&quadrics[3], root).abs() / (1.0 + root.norm_squared());
        }
        out.push(Similarity3::from_parts(translation.into(), rotation, scale));
        // Insertion sort by the misfit.
        for k in (first..last).rev() {
            if misfits[k - first] <= misfits[k + 1 - first] {
                break;
            }
            misfits.swap(k - first, k + 1 - first);
            out.swap(k, k + 1);
        }
    }
}

/// Columns of a quadric.
const X2: usize = 0;
const Y2: usize = 1;
const Z2: usize = 2;
const XY: usize = 3;
const XZ: usize = 4;
const YZ: usize = 5;
const X: usize = 6;
const ONE: usize = 9;

type Quadric = [f64; 10];

/// `n . R p` as a quadric in the Cayley parameters of `R`, times
/// `1 + x^2 + y^2 + z^2`.
fn rotated_dot(n: &Vector3<f64>, p: &Vector3<f64>) -> Quadric {
    let (a, b, c) = (n.x * p.x, n.y * p.y, n.z * p.z);
    let turn = p.cross(n) * 2.0;
    [
        a - b - c,
        b - a - c,
        c - a - b,
        2.0 * (n.x * p.y + n.y * p.x),
        2.0 * (n.x * p.z + n.z * p.x),
        2.0 * (n.y * p.z + n.z * p.y),
        turn.x,
        turn.y,
        turn.z,
        a + b + c,
    ]
}

fn value(q: &Quadric, v: &Vector3<f64>) -> f64 {
    v.x * (q[X2] * v.x + q[XY] * v.y + q[XZ] * v.z + q[X])
        + v.y * (q[Y2] * v.y + q[YZ] * v.z + q[X + 1])
        + v.z * (q[Z2] * v.z + q[X + 2])
        + q[ONE]
}

fn gradient(q: &Quadric, v: &Vector3<f64>) -> Vector3<f64> {
    Vector3::new(
        2.0 * q[X2] * v.x + q[XY] * v.y + q[XZ] * v.z + q[X],
        q[XY] * v.x + 2.0 * q[Y2] * v.y + q[YZ] * v.z + q[X + 1],
        q[XZ] * v.x + q[YZ] * v.y + 2.0 * q[Z2] * v.z + q[X + 2],
    )
}

/// Clears the columns of `linear` below its first rows, with the same row
/// operations on `rest`. False if they are not independent.
fn eliminate<const ROWS: usize, const COLS: usize>(
    linear: &mut SMatrix<f64, ROWS, COLS>,
    rest: &mut [Quadric; ROWS],
) -> bool {
    for column in 0..COLS {
        let scale = linear.column(column).amax();
        let pivot = (column..ROWS)
            .max_by(|&a, &b| {
                linear[(a, column)]
                    .abs()
                    .total_cmp(&linear[(b, column)].abs())
            })
            .unwrap_or(column);
        if !(linear[(pivot, column)].abs() > 1e-10 * scale) {
            return false;
        }
        linear.swap_rows(column, pivot);
        rest.swap(column, pivot);
        for row in column + 1..ROWS {
            let factor = linear[(row, column)] / linear[(column, column)];
            for k in column..COLS {
                linear[(row, k)] -= factor * linear[(column, k)];
            }
            let source = rest[column];
            for (value, from) in rest[row].iter_mut().zip(source) {
                *value -= factor * from;
            }
        }
    }
    true
}

/// A polynomial, the constant first.
type Poly<const N: usize> = [f64; N];

/// `out += sign * a * b`
#[inline]
fn add_product<const A: usize, const B: usize, const O: usize>(
    out: &mut Poly<O>,
    sign: f64,
    a: &Poly<A>,
    b: &Poly<B>,
) {
    for (i, a) in a.iter().enumerate() {
        for (j, b) in b.iter().enumerate() {
            out[i + j] += sign * a * b;
        }
    }
}

/// The common roots of three quadrics.
fn intersect(quadrics: [&Quadric; 3], roots: &mut [Vector3<f64>; 8]) -> usize {
    // Two of the variables are expressed by the third. Any will do in theory;
    // take the one that divides by the largest number.
    let product = |a: usize, b: usize| a + b + 2;
    let system = |[a, b]: [usize; 2]| {
        let columns = [a, b, product(a, b)];
        Matrix3::from_fn(|i, j| quadrics[i][columns[j]])
    };
    let choices = [[1, 2], [2, 0], [0, 1]];
    let mut kept = 0;
    let mut largest = 0.0;
    for (i, &others) in choices.iter().enumerate() {
        let determinant = system(others).determinant().abs();
        if determinant > largest {
            (kept, largest) = (i, determinant);
        }
    }
    let [second, third] = choices[kept];
    let Some(inverse) = system([second, third]).try_inverse() else {
        return 0;
    };
    // With `u` the kept variable: v^2, w^2 and v w are a(u) v + b(u) w + c(u).
    let solved = |column: usize| -(inverse * Vector3::from_fn(|i, _| quadrics[i][column]));
    let (uv, v) = (solved(product(kept, second)), solved(X + second));
    let (uw, w) = (solved(product(kept, third)), solved(X + third));
    let (uu, u, one) = (solved(kept), solved(X + kept), solved(ONE));
    let a: [Poly<2>; 3] = std::array::from_fn(|i| [v[i], uv[i]]);
    let b: [Poly<2>; 3] = std::array::from_fn(|i| [w[i], uw[i]]);
    let c: [Poly<3>; 3] = std::array::from_fn(|i| [one[i], u[i], uu[i]]);

    // Three products of degree three or four, written in two ways, are linear
    // in (v, w, 1): v^2 w = v (v w), w^2 v = w (v w), v^2 w^2 = (v w)^2.
    let [a1, a2, a3] = &a;
    let [b1, b2, b3] = &b;
    let [c1, c2, c3] = &c;
    let (mut m00, mut m01, mut m02) = ([0.0; 3], [0.0; 3], [0.0; 4]);
    add_product(&mut m00, 1.0, b1, a2);
    add_product(&mut m00, -1.0, a3, b3);
    add_product(&mut m01, 1.0, a1, b3);
    add_product(&mut m01, 1.0, b1, b2);
    add_product(&mut m01, -1.0, a3, b1);
    add_product(&mut m01, -1.0, b3, b3);
    add_product(&mut m02, 1.0, a1, c3);
    add_product(&mut m02, 1.0, b1, c2);
    add_product(&mut m02, -1.0, a3, c1);
    add_product(&mut m02, -1.0, b3, c3);
    let (mut m10, mut m11, mut m12) = ([0.0; 3], [0.0; 3], [0.0; 4]);
    add_product(&mut m10, 1.0, a2, a1);
    add_product(&mut m10, 1.0, b2, a3);
    add_product(&mut m10, -1.0, a3, a3);
    add_product(&mut m10, -1.0, b3, a2);
    add_product(&mut m11, 1.0, a2, b1);
    add_product(&mut m11, -1.0, a3, b3);
    add_product(&mut m12, 1.0, a2, c1);
    add_product(&mut m12, 1.0, b2, c3);
    add_product(&mut m12, -1.0, a3, c3);
    add_product(&mut m12, -1.0, b3, c2);
    let (mut mixed, mut of_v, mut of_w) = ([0.0; 3], [0.0; 3], [0.0; 3]);
    add_product(&mut mixed, 2.0, a3, b3);
    add_product(&mut mixed, -1.0, a1, a3);
    add_product(&mut mixed, -1.0, b1, a2);
    add_product(&mut of_v, 1.0, a3, a3);
    add_product(&mut of_w, 1.0, b3, b3);
    add_product(&mut of_w, -1.0, a1, b3);
    add_product(&mut of_w, -1.0, b1, b2);
    for i in 0..3 {
        m00[i] -= c3[i];
        m01[i] += c1[i];
        m10[i] += c2[i];
        m11[i] -= c3[i];
        mixed[i] += c3[i];
        of_w[i] -= c1[i];
    }
    let (mut m20, mut m21, mut m22) = ([0.0; 4], [0.0; 4], [0.0; 5]);
    for (factor, a, b, c) in [
        (&of_v, a1, b1, c1),
        (&mixed, a3, b3, c3),
        (&of_w, a2, b2, c2),
    ] {
        add_product(&mut m20, 1.0, factor, a);
        add_product(&mut m21, 1.0, factor, b);
        add_product(&mut m22, 1.0, factor, c);
    }
    add_product(&mut m20, 1.0, a3, c3);
    add_product(&mut m21, 1.0, b3, c3);
    add_product(&mut m21, -1.0, a1, c3);
    add_product(&mut m21, -1.0, b1, c2);

    // The determinant, by the last row.
    let (mut minor0, mut minor1, mut minor2) = ([0.0; 6], [0.0; 6], [0.0; 5]);
    add_product(&mut minor0, 1.0, &m01, &m12);
    add_product(&mut minor0, -1.0, &m02, &m11);
    add_product(&mut minor1, 1.0, &m02, &m10);
    add_product(&mut minor1, -1.0, &m00, &m12);
    add_product(&mut minor2, 1.0, &m00, &m11);
    add_product(&mut minor2, -1.0, &m01, &m10);
    let mut octic = [0.0; 9];
    add_product(&mut octic, 1.0, &m20, &minor0);
    add_product(&mut octic, 1.0, &m21, &minor1);
    add_product(&mut octic, 1.0, &m22, &minor2);

    let mut kept_roots = [0.0; 8];
    let count = real_roots(&octic, &mut kept_roots);
    let mut found = 0;
    for &u in &kept_roots[..count] {
        let row0 = Vector3::new(horner(&m00, u), horner(&m01, u), horner(&m02, u));
        let row1 = Vector3::new(horner(&m10, u), horner(&m11, u), horner(&m12, u));
        let row2 = Vector3::new(horner(&m20, u), horner(&m21, u), horner(&m22, u));
        let (row0, row1, row2) = (row0.normalize(), row1.normalize(), row2.normalize());
        let null = [row0.cross(&row1), row0.cross(&row2), row1.cross(&row2)]
            .into_iter()
            .max_by(|a, b| a.norm_squared().total_cmp(&b.norm_squared()))
            .unwrap_or_default();
        let mut root = Vector3::zeros();
        root[kept] = u;
        root[second] = null.x / null.z;
        root[third] = null.y / null.z;
        // The elimination loses digits. Newton's method gets them back.
        for _ in 0..3 {
            let residual = Vector3::from_fn(|i, _| value(quadrics[i], &root));
            let rows = quadrics.map(|q| gradient(q, &root).transpose());
            let Some(inverse) = Matrix3::from_rows(&rows).try_inverse() else {
                break;
            };
            let step = inverse * residual;
            root -= step;
            if step.norm_squared() <= 1e-28 * (1.0 + root.norm_squared()) {
                break;
            }
        }
        if root.iter().all(|v| v.is_finite()) {
            roots[found] = root;
            found += 1;
        }
    }
    found
}

#[inline]
fn horner(p: &[f64], x: f64) -> f64 {
    p.iter().rev().fold(0.0, |sum, c| sum * x + c)
}

/// The real roots of a polynomial of degree eight, ascending.
///
/// Between two neighbouring extrema there is at most one root, and the extrema
/// are the roots of the derivative, so the roots of all derivatives come first,
/// from the line upwards.
fn real_roots(p: &Poly<9>, roots: &mut [f64; 8]) -> usize {
    let largest = p.iter().fold(0.0f64, |m, c| m.max(c.abs()));
    if !(largest > 0.0 && largest.is_finite()) {
        return 0;
    }
    let degree = (0..9)
        .rev()
        .find(|&i| p[i].abs() > 1e-14 * largest)
        .unwrap_or(0);
    // Derivatives divided by their order's factorial: binomial(j, k) p[j].
    let derivative = |k: usize| -> (Poly<9>, usize) {
        let mut out = [0.0; 9];
        for j in k..=degree {
            let binomial = (0..k).fold(1.0, |b, i| b * (j - i) as f64 / (i + 1) as f64);
            out[j - k] = binomial * p[j];
        }
        (out, degree - k)
    };
    // Every root is closer to zero than this (Fujiwara), those of the
    // derivatives included.
    let lead = p[degree].abs();
    let bound = 2.0
        * (0..degree)
            .map(|i| (p[i].abs() / lead).powf(1.0 / (degree - i) as f64))
            .fold(0.0, f64::max)
        * 1.0001;
    let mut count = 0;
    for k in (0..degree).rev() {
        let (q, n) = derivative(k);
        let q = &q[..=n];
        let mut next = [0.0; 8];
        let mut found = 0;
        let mut low = -bound;
        let mut at_low = horner(q, low);
        let extrema = roots.iter().take(count).copied();
        for (i, high) in extrema.chain([bound]).enumerate() {
            let at_high = horner(q, high);
            if at_low * at_high < 0.0 || (at_high == 0.0 && i < count) {
                next[found] = root_between(q, low, high, at_low);
                found += 1;
            }
            (low, at_low) = (high, at_high);
        }
        *roots = next;
        count = found;
    }
    count
}

/// The root in an interval where the polynomial changes its sign: Newton's
/// method, with bisection where that leaves the interval or is slow.
fn root_between(q: &[f64], mut low: f64, mut high: f64, at_low: f64) -> f64 {
    let mut x = 0.5 * (low + high);
    let mut last_step = high - low;
    for _ in 0..200 {
        let (mut value, mut slope) = (0.0, 0.0);
        for c in q.iter().rev() {
            slope = slope * x + value;
            value = value * x + c;
        }
        if value == 0.0 {
            return x;
        }
        if (value < 0.0) == (at_low < 0.0) {
            low = x;
        } else {
            high = x;
        }
        let mut next = x - value / slope;
        if !(next > low && next < high && (next - x).abs() < 0.5 * last_step) {
            next = 0.5 * (low + high);
        }
        last_step = (next - x).abs();
        if last_step <= 1e-15 * (1.0 + x.abs()) {
            return next;
        }
        x = next;
    }
    x
}
