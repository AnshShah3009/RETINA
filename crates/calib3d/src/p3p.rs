//! The pose of a camera from three points.

use crate::usac_models::{adjugate, real_roots};
use cv_core::Pose;
use nalgebra::{Matrix3, Vector3};

/// The sides of a triangle as pairs of corners.
const SIDES: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

/// The poses, at most four, that put three object points at positive distances
/// on their unit viewing rays. `None` for points on a line.
///
/// The law of cosines gives one quadratic equation in the three distances for
/// each side of the triangle. Two combinations of these have no constant term:
/// they are conics in the ratios of the distances, which meet in up to four
/// points. The pencil of the two conics contains a pair of lines, found from a
/// cubic, and the lines meet either conic in the same points. This way has no
/// special case for symmetric views, where two solutions share a ratio, unlike
/// the elimination of one ratio (Grunert). See M. Persson and K. Nordberg,
/// "Lambda Twist: An Accurate Fast Robust Perspective Three Point (P3P)
/// Solver", 2018, and Y. Ding et al., "Revisiting the P3P Problem", 2023.
pub(crate) fn poses_of_triangle(
    object: &[Vector3<f64>; 3],
    rays: &[Vector3<f64>; 3],
) -> Option<Vec<Pose>> {
    let lengths = SIDES.map(|(i, j)| (object[i] - object[j]).norm());
    let longest = lengths.into_iter().fold(0.0, f64::max);
    let area = (object[1] - object[0])
        .cross(&(object[2] - object[0]))
        .norm();
    // Also refuses points that coincide or are not finite.
    if !(area > 1e-6 * longest * longest) {
        return None;
    }
    // Lengths are in units of the longest side from here on.
    let squares = lengths.map(|l| (l / longest).powi(2));
    let poses = distance_ratios(&squares, rays)
        .into_iter()
        .filter_map(|ratios| distances(ratios, &squares, rays))
        .map(|d| {
            let camera = [0, 1, 2].map(|i| rays[i] * (d[i] * longest));
            let r = frame(&camera) * frame(object).transpose();
            Pose::new(r, camera[0] - r * object[0])
        })
        .collect();
    Some(poses)
}

/// The rotation whose first axis is the first side of a triangle and whose
/// third axis is the normal.
fn frame(p: &[Vector3<f64>; 3]) -> Matrix3<f64> {
    let x = (p[1] - p[0]).normalize();
    let z = x.cross(&(p[2] - p[0])).normalize();
    Matrix3::from_columns(&[x, z.cross(&x), z])
}

/// The distances of the corners from the camera, up to a common factor.
fn distance_ratios(squares: &[f64; 3], rays: &[Vector3<f64>; 3]) -> Vec<Vector3<f64>> {
    let mut order = [0, 1, 2];
    order.sort_by(|&x, &y| squares[x].total_cmp(&squares[y]));
    let [shortest, middle, longest] = order;

    // The ends of a short side are almost equally far away, and the difference
    // `d[j] - d[i]`, in units of the side, takes the place of `d[j]`. So the
    // coefficients below keep their digits however short the side is.
    let (i, j) = SIDES[shortest];
    let short = squares[shortest].sqrt();
    let mut unit = Matrix3::identity();
    unit[(j, i)] = 1.0;
    unit[(j, j)] = short;

    // The squares of the sides as quadratic forms, the first one divided by its
    // value. Its cosine is close to one, which `half` avoids.
    let half = (rays[i] - rays[j]).norm_squared() / 2.0;
    let mut first = Matrix3::zeros();
    first[(i, i)] = 2.0 * half / squares[shortest];
    first[(i, j)] = half / short;
    first[(j, i)] = first[(i, j)];
    first[(j, j)] = 1.0;
    let [middle_form, longest_form] = [middle, longest].map(|side| {
        let (i, j) = SIDES[side];
        let mut m = Matrix3::zeros();
        m[(i, i)] = 1.0;
        m[(j, j)] = 1.0;
        m[(i, j)] = -rays[i].dot(&rays[j]);
        m[(j, i)] = m[(i, j)];
        m
    });
    // The square of the longest side is one, so these two have no constant.
    let first = first - unit.transpose() * longest_form * unit;
    let second = middle_form - longest_form * squares[middle];
    let second = unit.transpose() * second * unit / short;

    // det(first + x second) = 0.
    let [a, b] = degenerate_member([
        first.determinant(),
        (adjugate(&first) * second).trace(),
        (adjugate(&second) * first).trace(),
        second.determinant(),
    ]);
    let Some(lines) = split(&(first * a + second * b)) else {
        return Vec::new();
    };
    // Any other conic of the pencil will do: take the one less like the lines.
    let conic = if a.abs() > b.abs() { second } else { first };
    lines
        .iter()
        .filter_map(|line| intersections(line, &conic))
        .flatten()
        .map(|point| unit * point)
        .collect()
}

/// The factors `(a, b)` that make `a first + b second` a pair of lines, from
/// the cubic in `b / a`.
///
/// Of three real roots, take the one farthest from the others. Where two roots
/// meet, so do two of the solutions, and rounding could make both complex.
fn degenerate_member(cubic: [f64; 4]) -> [f64; 2] {
    let mut roots = real_roots(cubic);
    roots.sort_by(f64::total_cmp);
    let x = match roots[..] {
        [x] => x,
        [low, middle, high] if middle - low > high - middle => low,
        [_, _, high] => high,
        // Without a cubic term, the second conic is a pair of lines itself.
        _ => return [0.0, 1.0],
    };
    if x.abs() <= 1.0 {
        [1.0, x]
    } else {
        [1.0 / x, 1.0]
    }
}

/// The lines `l` and `m` of a conic `l m^T + m l^T`, or `None` if they are
/// complex.
fn split(conic: &Matrix3<f64>) -> Option<[Vector3<f64>; 2]> {
    let conic = conic / conic.norm();
    // The adjugate is `-p p^T`, where `p = l x m` is the point on both lines.
    let adjugate = adjugate(&conic);
    let i = adjugate.diagonal().iamax();
    let square = -adjugate[(i, i)];
    if square < -1e-14 {
        return None;
    }
    let p = if square > 0.0 {
        adjugate.column(i) / square.sqrt()
    } else {
        Vector3::zeros()
    };
    // Adding `[p]x = m l^T - l m^T` leaves a matrix of rank one.
    let product = conic + p.cross_matrix();
    let (row, column) = product.iamax_full();
    Some([
        product.row(row).transpose(),
        product.column(column).into_owned(),
    ])
}

/// The two points of a conic on a line, or `None` if they are complex.
fn intersections(line: &Vector3<f64>, conic: &Matrix3<f64>) -> Option<[Vector3<f64>; 2]> {
    let u = line.cross(&Vector3::ith(line.iamin(), 1.0)).normalize();
    let v = line.cross(&u).normalize();
    // `a s^2 + 2 b s t + c t^2 = 0` for the point `s u + t v`.
    let (a, b, c) = (
        u.dot(&(conic * u)),
        u.dot(&(conic * v)),
        v.dot(&(conic * v)),
    );
    let square = b * b - a * c;
    // Rounding must not lose two solutions that coincide. `distances` refuses
    // what is none.
    if square < -1e-6 * (b * b + (a * c).abs()) {
        return None;
    }
    let q = -(b + square.max(0.0).sqrt().copysign(b));
    Some([u * q + v * a, u * c + v * q])
}

/// Scales `ratios` to the distances that give the triangle its size, and
/// removes the rounding errors. `None` if they are not positive, or do not
/// belong to a solution.
fn distances(
    ratios: Vector3<f64>,
    squares: &[f64; 3],
    rays: &[Vector3<f64>; 3],
) -> Option<Vector3<f64>> {
    let sides = |d: &Vector3<f64>| SIDES.map(|(i, j)| rays[i] * d[i] - rays[j] * d[j]);
    // Relative to each side, or a short one would hardly count.
    let excess = |sides: &[Vector3<f64>; 3]| {
        Vector3::from_fn(|k, _| sides[k].norm_squared() / squares[k] - 1.0)
    };
    let size: f64 = sides(&ratios).iter().map(|s| s.norm_squared()).sum();
    let mut d = ratios
        * (squares.iter().sum::<f64>() / size)
            .sqrt()
            .copysign(ratios.sum());
    let mut now = sides(&d);
    let mut error = excess(&now);
    // Newton's method. It only halves the way to two solutions that coincide.
    for _ in 0..30 {
        let mut slope = Matrix3::zeros();
        for (k, (i, j)) in SIDES.into_iter().enumerate() {
            slope[(k, i)] = 2.0 * rays[i].dot(&now[k]) / squares[k];
            slope[(k, j)] = -2.0 * rays[j].dot(&now[k]) / squares[k];
        }
        let Some(inverse) = slope.try_inverse() else {
            break;
        };
        let next = d - inverse * error;
        let next_sides = sides(&next);
        let next_error = excess(&next_sides);
        if !(next_error.norm() < error.norm()) {
            break;
        }
        (d, now, error) = (next, next_sides, next_error);
    }
    // What rounding the distances does to the shortest side comes on top. Rays
    // that are equal lead to distances without a limit, which are no solution.
    let rounding = 1e-14 * d.norm() / squares.iter().copied().fold(1.0, f64::min).sqrt();
    (d.min() > 0.0 && error.norm() < 1e-9 + rounding.min(1e-6)).then_some(d)
}
