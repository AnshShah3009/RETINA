//! `min_eigenvector_3x3` on covariances whose spread is very unequal.
//!
//! The closed form took the smallest eigenvalue from `acos`, which is worst
//! where the two smaller eigenvalues are close next to the largest one: a scan
//! line or a thin strip of points. A strip with sides 1 and 1e-4 gave a normal
//! up to 90 degrees off in f64, and in f32 a ratio of 0.03 was enough.

use cv_math::linalg::min_eigenvector_3x3;
use nalgebra::{Matrix3, Rotation3, Vector3};

/// `R diag(eigenvalues) R^T`, symmetric to the last bit, and `R`.
fn cases(eigenvalues: [f64; 3]) -> impl Iterator<Item = (Matrix3<f64>, Matrix3<f64>)> {
    (0..200).map(move |i| {
        let t = f64::from(i);
        let r = Rotation3::from_euler_angles(0.37 * t, 1.3 * (0.71 * t).sin(), 0.93 * t);
        let r = r.into_inner();
        let mut m = Matrix3::zeros();
        for (column, value) in r.column_iter().zip(eigenvalues) {
            m += column * column.transpose() * value;
        }
        (m, r)
    })
}

/// The angle between two lines, in radians.
fn angle(a: &Vector3<f64>, b: &Vector3<f64>) -> f64 {
    a.cross(b).norm().atan2(a.dot(b).abs())
}

/// The error may only be rounding divided by the gap between the smallest
/// eigenvalue and the others, which no algorithm can avoid.
#[test]
fn normals_of_thin_strips_in_f64() {
    for width in [1.0, 0.1, 1e-2, 1e-3, 1e-4, 1e-5] {
        let gap = width * width;
        for (m, r) in cases([gap, 0.0, 1.0]) {
            let n = min_eigenvector_3x3(&m);
            let error = angle(&n, &r.column(1).into_owned());
            assert!(error < 4e-15 / gap, "width {width:e}: {error:e} rad");
            assert!((n.norm() - 1.0).abs() < 1e-14);
        }
    }
}

#[test]
fn normals_of_thin_strips_in_f32() {
    for width in [1.0, 0.3, 0.1, 0.03] {
        let gap = width * width;
        for (m, r) in cases([0.0, 1.0, gap]) {
            let n = min_eigenvector_3x3(&m.cast::<f32>()).cast::<f64>();
            let error = angle(&n, &r.column(0).into_owned());
            assert!(error < 2e-6 / gap, "width {width:e}: {error:e} rad");
        }
    }
}

/// Every order of the eigenvalues, including two equal large ones and three
/// that are nearly the same.
#[test]
fn the_smallest_eigenvalue_is_found_for_every_spectrum() {
    for (values, smallest) in [
        ([3.0, 2.0, 1.0], 2),
        ([-1.0, 2.0, 5.0], 0),
        ([2.0, -4.0, 2.0], 1),
        ([1.0 + 1e-6, 1.0, 1.0 + 3e-6], 1),
        ([1e-20, 3e-20, 2e-20], 0),
    ] {
        for (m, r) in cases(values) {
            let n = min_eigenvector_3x3(&m);
            let error = angle(&n, &r.column(smallest).into_owned());
            assert!(error < 1e-8, "{values:?}: {error:e} rad");
        }
    }
}

/// A line of points has no normal of its own; the result must still be a unit
/// vector across the line.
#[test]
fn a_line_gives_a_perpendicular_unit_vector() {
    for (m, r) in cases([0.0, 0.0, 2.5]) {
        let n = min_eigenvector_3x3(&m);
        assert!((n.norm() - 1.0).abs() < 1e-14);
        assert!(n.dot(&r.column(2)).abs() < 1e-14, "{n}");
    }
}

/// Matrices a few units in the last place away from a multiple of the
/// identity: what is left after the mean is taken off is rounding noise, and
/// so is every direction, but the result must be a unit vector.
#[test]
fn nearly_isotropic_matrices_give_a_unit_vector() {
    for case in 0..125 {
        let [i, j, k] = [1, 5, 25].map(|place| f64::from(case / place % 5) - 2.0);
        for off in [0.0, 1.0, -0.5] {
            let build = |unit: f64| {
                let mut m = Matrix3::from_diagonal(&Vector3::new(
                    1.0 + i * unit,
                    1.0 + j * unit,
                    1.0 + k * unit,
                ));
                m[(0, 1)] = off * unit;
                m[(1, 0)] = off * unit;
                m
            };
            // Half of EPSILON is the spacing of the numbers just below 1.
            for unit in [f64::from(f32::EPSILON) / 2.0, f64::from(f32::EPSILON)] {
                let single = min_eigenvector_3x3(&build(unit).cast::<f32>());
                assert!((single.norm() - 1.0).abs() < 1e-6, "{i} {j} {k}: {single}");
            }
            // 2^-33 is just above the limit under which f64 gives up.
            for unit in [f64::EPSILON, 2f64.powi(-33)] {
                let double = min_eigenvector_3x3(&build(unit));
                assert!((double.norm() - 1.0).abs() < 1e-14, "{i} {j} {k}: {double}");
            }
        }
    }
}
