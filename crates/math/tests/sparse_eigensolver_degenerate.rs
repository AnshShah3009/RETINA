//! Repeated eigenvalues, small matrices and non-finite input in the sparse
//! eigensolvers. Reference: `numpy.linalg.eigvalsh` (numpy with LAPACK), which
//! returns every copy of a repeated eigenvalue.

use cv_math::sparse::{CsrMatrix, EigWhich, eigs_inverse_power, eigsh};
use nalgebra::DMatrix;

fn diag(d: &[f64]) -> CsrMatrix {
    let t: Vec<_> = d.iter().enumerate().map(|(i, &v)| (i, i, v)).collect();
    CsrMatrix::from_triplets(d.len(), d.len(), &t)
}

fn assert_pairs(a: &CsrMatrix, k: usize, which: EigWhich, want: &[f64], what: &str) {
    let (vals, vecs) =
        eigsh(a, k, which, 100, 1e-10).unwrap_or_else(|e| panic!("{what}: eigsh failed: {e}"));
    let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert_eq!(vals.len(), want.len(), "{what}");
    for (i, w) in want.iter().enumerate() {
        assert!(
            (vals[i] - w).abs() <= 1e-10 * scale,
            "{what}: got {:?}, want {want:?}",
            vals.as_slice()
        );
    }
    // Copies of one eigenvalue need independent eigenvectors.
    let gram = vecs.transpose() * &vecs;
    assert!(
        (gram - DMatrix::identity(k, k)).norm() < 1e-9,
        "{what}: eigenvectors are not orthonormal"
    );
}

#[test]
fn eigsh_returns_every_copy_of_a_repeated_eigenvalue() {
    use EigWhich::{Largest, NearSigma, Smallest};
    assert_pairs(&diag(&[3.0, 3.0, 1.0]), 2, Largest, &[3.0, 3.0], "3 3 1");
    assert_pairs(
        &diag(&[3.0, 2.0, 2.0, 1.0, 1.0, 1.0]),
        3,
        Largest,
        &[3.0, 2.0, 2.0],
        "3 2 2 1 1 1",
    );
    assert_pairs(
        &diag(&[3.0, 2.0, 2.0, 1.0, 1.0, 1.0]),
        3,
        Smallest,
        &[1.0, 1.0, 1.0],
        "3 2 2 1 1 1 smallest",
    );
    assert_pairs(&diag(&[1.0; 4]), 2, Largest, &[1.0, 1.0], "identity");
    assert_pairs(&diag(&[1.0; 4]), 4, Largest, &[1.0; 4], "whole identity");
    assert_pairs(&diag(&[0.0; 3]), 2, Largest, &[0.0, 0.0], "zero matrix");

    // Graph Laplacian of the complete graph on 5 nodes: 0, 5, 5, 5, 5.
    let k5 = DMatrix::from_fn(5, 5, |r, c| if r == c { 4.0 } else { -1.0 });
    let k5 = CsrMatrix::from_dense(&k5, 0.0);
    assert_pairs(&k5, 3, Largest, &[5.0, 5.0, 5.0], "K5");
    assert_pairs(&k5, 2, Smallest, &[0.0, 5.0], "K5 smallest");
    assert_pairs(&k5, 2, NearSigma(6.0), &[5.0, 5.0], "K5 near 6");
}

#[test]
fn eigsh_does_not_depend_on_the_scale_of_the_matrix() {
    for s in [1e-150, 1e-12, 1.0, 1e12, 1e150] {
        let d: Vec<f64> = (1..=5).map(|i| i as f64 * s).collect();
        let what = format!("diag(1..5) * {s:e}");
        assert_pairs(&diag(&d), 2, EigWhich::Largest, &[5.0 * s, 4.0 * s], &what);
        assert_pairs(&diag(&d), 5, EigWhich::Smallest, &d, &what);
    }
}

#[test]
fn eigsh_rejects_non_finite_entries() {
    for bad in [f64::NAN, f64::INFINITY] {
        let a = diag(&[1.0, bad, 3.0]);
        for which in [
            EigWhich::Largest,
            EigWhich::Smallest,
            EigWhich::NearSigma(1.0),
        ] {
            assert!(eigsh(&a, 2, which, 50, 1e-10).is_err());
        }
    }
}

/// The all-ones start vector is an eigenvector of this matrix, so the iteration
/// stayed on eigenvalue 1 whatever the shift.
#[test]
fn inverse_power_finds_the_eigenvalue_next_to_the_shift() {
    let a = CsrMatrix::from_triplets(
        2,
        2,
        &[(0, 0, 2.0), (0, 1, -1.0), (1, 0, -1.0), (1, 1, 2.0)],
    );
    for (sigma, want) in [(2.9, 3.0), (3.5, 3.0), (1.1, 1.0), (0.0, 1.0)] {
        let (val, v) = eigs_inverse_power(&a, sigma, 200, 1e-12).unwrap();
        assert!(
            (val - want).abs() < 1e-10,
            "sigma = {sigma}: got {val}, want {want}"
        );
        assert!((a.spmv(&v) - &v * want).norm() < 1e-7);
    }
}
