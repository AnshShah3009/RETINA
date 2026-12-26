//! Regression tests for the linalg defects:
//!
//! * 8. `qr_solve` used an ABSOLUTE rank threshold (`|R[i,i]| < 1e-14`). R's
//!    diagonal scales with the input, so a perfectly well-conditioned system
//!    scaled down by 1e-14 was wrongly declared rank-deficient.
//! * 9. `cond` used an ABSOLUTE singularity cutoff (`min_sv < 1e-15`), so
//!    `diag(1, 1e-16)` reported INFINITY where the true condition number is
//!    1e16 - a value f64 represents exactly.
//!
//! Each test carries a CONTROL assertion.

use cv_math::linalg::{cond, eig, qr_solve};
use nalgebra::{DMatrix, DVector};

fn rel_close(got: f64, want: f64, tol: f64) -> bool {
    (got / want - 1.0).abs() <= tol
}

// ---------------------------------------------------------------------------
// Defect 8: qr_solve relative rank threshold
// ---------------------------------------------------------------------------

#[test]
fn qr_solve_scaled_well_conditioned_system() {
    // A = [[2,-1],[-1,2]] * 1e-14, b = [1,2] * 1e-14.
    // The exact solution is x = [4/3, 5/3] and the conditioning is unchanged
    // by the scaling. Pre-fix: Err("QR solve failed: rank-deficient matrix")
    // because |R[0,0]| = 2e-14 ... and R[1,1] = 1e-14 both sat under the
    // absolute 1e-14 cutoff.
    let s = 1e-14;
    let a = DMatrix::from_row_slice(2, 2, &[2.0 * s, -s, -s, 2.0 * s]);
    let b = DVector::from_column_slice(&[s, 2.0 * s]);
    let x = qr_solve(&a, &b).unwrap_or_else(|e| {
        panic!("qr_solve on a well-conditioned system scaled by 1e-14 failed: {e}")
    });
    assert!((x[0] - 4.0 / 3.0).abs() < 1e-9, "x[0] = {}, want 4/3", x[0]);
    assert!((x[1] - 5.0 / 3.0).abs() < 1e-9, "x[1] = {}, want 5/3", x[1]);

    // Same at 1e-15 and 1e-16 - still perfectly solvable.
    for s in [1e-15_f64, 1e-16, 1e-20] {
        let a = DMatrix::from_row_slice(2, 2, &[2.0 * s, -s, -s, 2.0 * s]);
        let b = DVector::from_column_slice(&[s, 2.0 * s]);
        let x = qr_solve(&a, &b).unwrap_or_else(|e| panic!("s = {s:e}: {e}"));
        assert!(
            (x[0] - 4.0 / 3.0).abs() < 1e-9,
            "s = {s:e}: x[0] = {}",
            x[0]
        );
        assert!(
            (x[1] - 5.0 / 3.0).abs() < 1e-9,
            "s = {s:e}: x[1] = {}",
            x[1]
        );
    }

    // Upscaling in the other direction must keep working too.
    let s = 1e14_f64;
    let a = DMatrix::from_row_slice(2, 2, &[2.0 * s, -s, -s, 2.0 * s]);
    let b = DVector::from_column_slice(&[s, 2.0 * s]);
    let x = qr_solve(&a, &b).unwrap_or_else(|e| panic!("s = {s:e}: {e}"));
    assert!((x[0] - 4.0 / 3.0).abs() < 1e-9);

    // CONTROL: the unscaled system, and a genuinely rank-deficient one.
    let a = DMatrix::from_row_slice(2, 2, &[2.0, -1.0, -1.0, 2.0]);
    let b = DVector::from_column_slice(&[1.0, 2.0]);
    let x = qr_solve(&a, &b).unwrap();
    assert!((x[0] - 4.0 / 3.0).abs() < 1e-12);
    assert!((x[1] - 5.0 / 3.0).abs() < 1e-12);

    let singular = DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 2.0, 4.0]);
    let b = DVector::from_column_slice(&[1.0, 2.0]);
    assert!(
        qr_solve(&singular, &b).is_err(),
        "CONTROL: a truly rank-deficient matrix must still be rejected"
    );
}

// ---------------------------------------------------------------------------
// Defect 9: cond relative singularity cutoff
// ---------------------------------------------------------------------------

#[test]
fn cond_is_relative_to_matrix_scale() {
    // diag(1, 1e-16): true condition number 1e16, representable exactly in f64.
    // Pre-fix: INFINITY, because min_sv = 1e-16 < 1e-15 in absolute terms.
    let a = DMatrix::from_diagonal(&DVector::from_column_slice(&[1.0, 1e-16]));
    let c = cond(&a);
    assert!(
        c.is_finite(),
        "cond(diag(1,1e-16)) = {c}, want a finite 1e16"
    );
    assert!(
        rel_close(c, 1e16, 1e-9),
        "cond(diag(1,1e-16)) = {c}, want 1e16"
    );

    // The same matrix scaled up by 1e8 has the SAME condition number, and
    // pre-fix it was also reported as INFINITY.
    let a = DMatrix::from_diagonal(&DVector::from_column_slice(&[1e8, 1e-8]));
    let c = cond(&a);
    assert!(
        c.is_finite(),
        "cond(1e8*diag(1,1e-16)) = {c}, want finite 1e16"
    );
    assert!(rel_close(c, 1e16, 1e-9));

    // And scaled down by 1e-8.
    let a = DMatrix::from_diagonal(&DVector::from_column_slice(&[1e-8, 1e-24]));
    let c = cond(&a);
    assert!(
        c.is_finite(),
        "cond(1e-8*diag(1,1e-16)) = {c}, want finite 1e16"
    );
    assert!(rel_close(c, 1e16, 1e-6));

    // CONTROL: well-conditioned matrices give exactly the same answer as before.
    let a = DMatrix::from_diagonal(&DVector::from_column_slice(&[1.0, 2.0]));
    assert!(rel_close(cond(&a), 2.0, 1e-12));
    let a = DMatrix::from_row_slice(2, 2, &[3.0, 1.0, 1.0, 3.0]);
    // singular values 4 and 2
    assert!(rel_close(cond(&a), 2.0, 1e-12));
    // A large-norm but perfectly conditioned matrix.
    let a = DMatrix::from_diagonal(&DVector::from_column_slice(&[1e10, 2e10]));
    assert!(rel_close(cond(&a), 2.0, 1e-12));

    // CONTROL: truly singular matrices must still report INFINITY.
    let a = DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 2.0, 4.0]);
    assert!(cond(&a).is_infinite(), "rank-1 matrix must be INFINITY");
    let a = DMatrix::from_row_slice(2, 2, &[1.0, 1.0, 1.0, 1.0]);
    assert!(cond(&a).is_infinite(), "duplicate rows must be INFINITY");
    assert!(cond(&DMatrix::zeros(3, 3)).is_infinite());
}

// ---------------------------------------------------------------------------
// eig: thresholds relative to the matrix
// ---------------------------------------------------------------------------

/// Largest `|A v - lambda v| / |A|` and `|det V|` over a `dgeev`-packed basis.
fn eig_quality(a: &DMatrix<f64>, vals: &[(f64, f64)], vecs: &DMatrix<f64>) -> (f64, f64) {
    let n = a.nrows();
    let mut worst = 0.0f64;
    let mut j = 0;
    while j < n {
        let (re, im) = vals[j];
        let v = vecs.column(j);
        let paired = im != 0.0;
        let w = if paired {
            vecs.column(j + 1).into_owned()
        } else {
            DVector::zeros(n)
        };
        // A (v + i w) = (re + i im) (v + i w)
        let real = a * v - v * re + &w * im;
        let imag = a * &w - &w * re - v * im;
        worst = worst.max(real.norm().hypot(imag.norm()) / a.norm());
        j += if paired { 2 } else { 1 };
    }
    (worst, vecs.determinant().abs())
}

/// `eig(diag(1e-9, 2e-9))` returned `[1, 0]` for both eigenvalues: they are
/// closer than the absolute `1e-8` that counted as "repeated", and the residual
/// was below the absolute `1e-6`.
#[test]
fn eig_does_not_depend_on_the_scale() {
    let diagonal = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 2.0]);
    let general = DMatrix::from_row_slice(3, 3, &[4.0, 1.0, 0.0, -2.0, 1.0, 3.0, 0.5, 0.0, -1.0]);
    for a in [diagonal, general] {
        let (want, vectors) = eig(&a).unwrap();
        let (residual, independent) = eig_quality(&a, &want, &vectors);
        assert!(residual < 1e-14 && independent > 0.1, "control {a}");
        for s in [1e-200, 1e-15, 1e-9, 1e9, 1e200] {
            let (got, vectors) = eig(&(&a * s)).unwrap();
            let (residual, independent) = eig_quality(&(&a * s * (1.0 / s)), &want, &vectors);
            assert!(residual < 1e-13, "scale {s:e}: residual {residual:e}");
            assert!(independent > 0.1, "scale {s:e}: |det V| {independent:e}");
            for (g, w) in got.iter().zip(&want) {
                assert!((g.0 / s - w.0).hypot(g.1 / s - w.1) < 1e-13, "scale {s:e}");
            }
        }
    }
}

/// The 2x2 block was found with an absolute `> 1e-14`, so this rotation by 90
/// degrees had the eigenvalues 0 and 0.
#[test]
fn eig_finds_a_small_complex_pair() {
    let a = DMatrix::from_row_slice(2, 2, &[0.0, -1e-15, 1e-15, 0.0]);
    let (vals, _) = eig(&a).unwrap();
    assert_eq!(vals.len(), 2);
    for (v, want) in vals.iter().zip([1e-15, -1e-15]) {
        assert!(v.0.abs() < 1e-30 && rel_close(v.1, want, 1e-14), "{vals:?}");
    }
    // The same pair next to a larger eigenvalue.
    let mut a = DMatrix::zeros(3, 3);
    a[(0, 0)] = 1.0;
    a[(1, 2)] = -3e-15;
    a[(2, 1)] = 3e-15;
    let (vals, _) = eig(&a).unwrap();
    assert!(
        vals.iter().any(|v| rel_close(v.1, 3e-15, 1e-12)),
        "{vals:?}"
    );
}

/// Eigenvalues that are close, but far more than rounding apart, are distinct.
#[test]
fn eig_separates_small_eigenvalues_next_to_a_large_one() {
    let a = DMatrix::from_diagonal(&DVector::from_vec(vec![1.0, 1e-9, 2e-9]));
    let (vals, vecs) = eig(&a).unwrap();
    for (j, &(re, _)) in vals.iter().enumerate() {
        let v = vecs.column(j);
        let error = (&a * v - v * re).norm();
        assert!(error < 1e-15, "lambda {re:e}: {v} misses by {error:e}");
    }
}

/// Equal eigenvalues still give independent vectors, and the zero matrix is
/// the extreme case.
#[test]
fn eig_of_repeated_and_zero_eigenvalues() {
    let p = DMatrix::from_row_slice(3, 3, &[1.0, 2.0, 0.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0]);
    let d = DMatrix::from_diagonal(&DVector::from_vec(vec![2.0, 2.0, 5.0]));
    let repeated = &p * d * p.clone().try_inverse().unwrap();
    for a in [repeated.clone(), repeated * 1e-12] {
        let (vals, vecs) = eig(&a).unwrap();
        let (residual, independent) = eig_quality(&a, &vals, &vecs);
        assert!(residual < 1e-13, "residual {residual:e}");
        assert!(independent > 1e-2, "|det V| {independent:e}");
    }
    let (vals, vecs) = eig(&DMatrix::zeros(3, 3)).unwrap();
    assert_eq!(vals, vec![(0.0, 0.0); 3]);
    assert!((vecs.determinant().abs() - 1.0).abs() < 1e-12);
}

/// A defect must be reported whatever the scale: `[[1, 1], [0, 1]] * 1e-9`
/// passed the absolute residual test.
#[test]
fn eig_rejects_a_scaled_jordan_block() {
    for s in [1e-9, 1.0, 1e9] {
        let a = DMatrix::from_row_slice(2, 2, &[s, s, 0.0, s]);
        assert!(eig(&a).is_err(), "scale {s:e}");
    }
}
