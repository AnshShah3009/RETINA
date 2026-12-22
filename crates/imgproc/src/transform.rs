//! Affine and perspective transforms from point pairs, and their application
//! to points: OpenCV's `getAffineTransform`, `getPerspectiveTransform` and
//! `perspectiveTransform`.

use crate::Result;
use cv_core::Error;
use nalgebra::{Matrix3, Matrix4, Point2, Point3, Vector3};

/// Twice the signed area of the triangle `a`, `b`, `c`, or an error where the
/// corners lie on one line, up to the precision of `f32`, or are not finite.
fn doubled_area(name: &str, a: Point2<f64>, b: Point2<f64>, c: Point2<f64>) -> Result<f64> {
    let (ab, ac, bc) = (b - a, c - a, c - b);
    let area = ab.perp(&ac);
    let longest = ab
        .norm_squared()
        .max(ac.norm_squared())
        .max(bc.norm_squared());
    if area.is_finite() && area.abs() > 4.0 * f64::from(f32::EPSILON) * longest {
        Ok(area)
    } else {
        Err(Error::InvalidInput(format!(
            "three {name} points lie on one line or are not finite"
        )))
    }
}

/// `cv2.getAffineTransform(src, dst)`: the 2x3 matrix that maps each `src`
/// point to the `dst` point of the same index.
///
/// [`warp_affine`](crate::warp_affine) takes the matrix with each entry
/// narrowed by `as f32`.
///
/// # Errors
///
/// `InvalidInput` if the `src` points lie on one line, where OpenCV returns
/// zeros, or if a coordinate is not finite.
///
/// ```
/// use cv_imgproc::get_affine_transform;
/// use nalgebra::Point2;
///
/// let src = [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]].map(Point2::from);
/// let dst = [[5.0, 1.0], [25.0, 1.0], [5.0, 31.0]].map(Point2::from);
/// let m = get_affine_transform(&src, &dst)?;
/// assert_eq!(m, [[2.0, 0.0, 5.0], [0.0, 3.0, 1.0]]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn get_affine_transform(
    src: &[Point2<f32>; 3],
    dst: &[Point2<f32>; 3],
) -> Result<[[f64; 3]; 2]> {
    let [a, b, c] = src.map(|p| p.cast::<f64>());
    let area = doubled_area("source", a, b, c)?;
    let (ab, ac) = (b - a, c - a);
    let [u, v, w] = dst.map(|p| p.cast::<f64>());
    if ![u, v, w].iter().all(|p| p.x.is_finite() && p.y.is_finite()) {
        return Err(Error::InvalidInput(
            "a destination point is not finite".into(),
        ));
    }
    let (uv, uw) = (v - u, w - u);
    // One output axis: the linear function of `x - a` with the values `du` at
    // `b` and `dv` at `c`.
    let row = |origin: f64, du: f64, dv: f64| {
        let along_x = (du * ac.y - dv * ab.y) / area;
        let along_y = (dv * ab.x - du * ac.x) / area;
        [along_x, along_y, origin - along_x * a.x - along_y * a.y]
    };
    Ok([row(u.x, uv.x, uw.x), row(u.y, uv.y, uw.y)])
}

/// `cv2.getPerspectiveTransform(src, dst)`: the homography that maps each
/// `src` point to the `dst` point of the same index, scaled so that its last
/// entry is 1.
///
/// Where that entry is 0, because the origin maps to infinity, the matrix has
/// norm 1 instead, as in OpenCV. [`warp_perspective`](crate::warp_perspective)
/// takes the matrix after `.cast::<f32>()`, [`perspective_transform`] as it is.
///
/// # Errors
///
/// `InvalidInput` if three `src` or three `dst` points lie on one line, where
/// OpenCV returns a matrix that cannot be inverted, or if a coordinate is not
/// finite.
///
/// ```
/// use cv_imgproc::{get_perspective_transform, perspective_transform};
/// use nalgebra::Point2;
///
/// // Straighten a photographed page.
/// let page = [[56.0, 65.0], [368.0, 52.0], [28.0, 387.0], [389.0, 390.0]].map(Point2::from);
/// let flat = [[0.0, 0.0], [300.0, 0.0], [0.0, 300.0], [300.0, 300.0]].map(Point2::from);
/// let m = get_perspective_transform(&page, &flat)?;
/// let corner = perspective_transform(&page[3..], &m)[0];
/// assert!((corner - flat[3]).norm() < 1e-3);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn get_perspective_transform(
    src: &[Point2<f32>; 4],
    dst: &[Point2<f32>; 4],
) -> Result<Matrix3<f64>> {
    // The columns are the first three points in homogeneous coordinates, each
    // scaled so that they add up to a multiple of the fourth. The matrix maps
    // the unit vectors and (1, 1, 1) to the four points. All relative to the
    // first point, to keep the products small.
    let basis = |name: &str, points: &[Point2<f32>; 4]| -> Result<Matrix3<f64>> {
        let [a, b, c, d] = points.map(|p| p.cast::<f64>());
        doubled_area(name, a, b, c)?;
        let weights = [
            doubled_area(name, d, b, c)?,
            doubled_area(name, a, d, c)?,
            doubled_area(name, a, b, d)?,
        ];
        let column = |p: Point2<f64>, w: f64| Vector3::new(p.x - a.x, p.y - a.y, 1.0) * w;
        Ok(Matrix3::from_columns(&[
            column(a, weights[0]),
            column(b, weights[1]),
            column(c, weights[2]),
        ]))
    };
    let from = basis("source", src)?;
    let to = basis("destination", dst)?;
    let [a, b, c] = [0, 1, 2].map(|i| from.column(i).into_owned());
    // The inverse of `from`, up to a factor.
    let inverse =
        Matrix3::from_rows(&[b.cross(&c), c.cross(&a), a.cross(&b)].map(|v| v.transpose()));
    let origin = |p: Point2<f32>| p.cast::<f64>().coords;
    let h = Matrix3::new_translation(&origin(dst[0]))
        * (to * inverse)
        * Matrix3::new_translation(&-origin(src[0]));
    let last = h[(2, 2)];
    let scale = if last.abs() > 1e-14 * h.amax() {
        last
    } else {
        h.norm()
    };
    Ok(h / scale)
}

/// `cv2.perspectiveTransform` for 2-D points: `matrix` applied to each point,
/// divided by its third coordinate.
///
/// A point that maps to infinity, its third coordinate at most
/// `f32::EPSILON` in size, becomes the origin, as in OpenCV.
///
/// ```
/// use cv_imgproc::perspective_transform;
/// use nalgebra::{Matrix3, Point2};
///
/// let m = Matrix3::new(1.0, 0.0, 4.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0);
/// let moved = perspective_transform(&[Point2::new(6.0, 8.0)], &m);
/// assert_eq!(moved, [Point2::new(5.0, 4.0)]);
/// ```
pub fn perspective_transform(points: &[Point2<f32>], matrix: &Matrix3<f64>) -> Vec<Point2<f32>> {
    let project = |p: &Point2<f32>| {
        let v = matrix * p.cast::<f64>().to_homogeneous();
        (v.xy() * inverse_weight(v.z)).cast::<f32>().into()
    };
    points.iter().map(project).collect()
}

/// `cv2.perspectiveTransform` for 3-D points: [`perspective_transform`] with a
/// 4x4 matrix.
///
/// ```
/// use cv_imgproc::perspective_transform_3d;
/// use nalgebra::{Matrix4, Point3};
///
/// let m = Matrix4::new_scaling(3.0);
/// let scaled = perspective_transform_3d(&[Point3::new(1.0, 2.0, 0.5)], &m);
/// assert_eq!(scaled, [Point3::new(3.0, 6.0, 1.5)]);
/// ```
pub fn perspective_transform_3d(points: &[Point3<f32>], matrix: &Matrix4<f64>) -> Vec<Point3<f32>> {
    let project = |p: &Point3<f32>| {
        let v = matrix * p.cast::<f64>().to_homogeneous();
        (v.xyz() * inverse_weight(v.w)).cast::<f32>().into()
    };
    points.iter().map(project).collect()
}

/// `1 / w`, or 0 for a point at infinity.
fn inverse_weight(w: f64) -> f64 {
    if w.abs() > f64::from(f32::EPSILON) {
        1.0 / w
    } else {
        0.0
    }
}
