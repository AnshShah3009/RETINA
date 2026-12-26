//! Singular value decompositions of matrices without full rank.
//!
//! nalgebra's SVD with vectors multiplies the last two singular values it
//! finds by a factor that is made of rounding errors when one of the two is
//! nearly zero. About one in a hundred small matrices of low rank came back
//! with `U S V^T` up to 97 % off, and `pinv` and `null_space` with them.

use cv_math::linalg::{MatrixNorm, norm, null_space, pinv, svd};
use nalgebra::DMatrix;

/// Rank 4, with `|det| = 0` by construction: the last row is the sum of the
/// others. nalgebra 0.35 is 13 % off on it.
fn known() -> DMatrix<f64> {
    DMatrix::from_row_slice(
        5,
        5,
        &[
            1.0, -1.0, -1.0, 0.0, 0.0, //
            -1.0, 0.0, -1.0, 1.0, 1.0, //
            1.0, -1.0, 0.0, 1.0, -1.0, //
            0.0, 0.0, -1.0, -1.0, 1.0, //
            -1.0, 1.0, 1.0, 0.0, 0.0,
        ],
    )
}

/// `rows x cols` matrices of small integers with a rank of `rank` or less.
fn low_rank(rows: usize, cols: usize, rank: usize, count: usize) -> Vec<DMatrix<f64>> {
    let mut state = 88_172_645_463_325_252u64;
    let mut entry = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % 3) as f64 - 1.0
    };
    (0..count)
        .map(|_| {
            let left = DMatrix::from_fn(rows, rank, |_, _| entry());
            left * DMatrix::from_fn(rank, cols, |_, _| entry())
        })
        .collect()
}

fn cases() -> impl Iterator<Item = DMatrix<f64>> {
    let shapes = [
        (4, 4, 2),
        (6, 6, 3),
        (8, 8, 5),
        (9, 5, 3),
        (5, 9, 4),
        (7, 1, 1),
    ];
    std::iter::once(known())
        .chain(
            shapes
                .into_iter()
                .flat_map(|(m, n, k)| low_rank(m, n, k, 500)),
        )
        .chain([DMatrix::zeros(3, 2), known() * 1e200, known() * 1e-200])
}

#[test]
fn the_factors_give_the_matrix_back() {
    for a in cases() {
        let (u, sigma, vt) = svd(&a).unwrap();
        let k = a.nrows().min(a.ncols());
        assert_eq!((u.shape(), vt.shape()), ((a.nrows(), k), (k, a.ncols())));
        let size = a.amax().max(f64::MIN_POSITIVE);
        let product = &u * DMatrix::from_diagonal(&sigma) * &vt;
        assert!(
            (product - &a).amax() < 1e-13 * size,
            "{a} is not {u} {sigma} {vt}"
        );
        let one = DMatrix::identity(k, k);
        assert!((u.transpose() * &u - &one).amax() < 1e-13, "U of {a}: {u}");
        assert!(
            (&vt * vt.transpose() - &one).amax() < 1e-13,
            "V of {a}: {vt}"
        );
        assert!(sigma.as_slice().is_sorted_by(|a, b| a >= b), "{sigma}");
        assert!((sigma.amax() - norm(&a, MatrixNorm::Spectral)).abs() < 1e-13 * size);
    }
}

/// The four conditions that define the pseudoinverse.
#[test]
fn the_pseudoinverse_is_one() {
    for a in cases().filter(|a| a.amax() > 1e-3 && a.amax() < 1e3) {
        let p = pinv(&a, 1e-10).unwrap();
        let (ap, pa) = (&a * &p, &p * &a);
        let size = 1e-12 * (1.0 + p.amax()) * (1.0 + a.amax()).powi(2);
        assert!((&ap * &a - &a).amax() < size, "A P A for {a}");
        assert!(
            (&pa * &p - &p).amax() < size * (1.0 + p.amax()),
            "P A P for {a}"
        );
        assert!((&ap - ap.transpose()).amax() < size, "A P for {a}");
        assert!((&pa - pa.transpose()).amax() < size, "P A for {a}");
    }
}

#[test]
fn the_null_space_is_complete() {
    let basis = null_space(&known(), 1e-10);
    assert_eq!(basis.ncols(), 5 - known().rank(1e-10));
    assert!((known() * basis).amax() < 1e-14);
    for a in cases().filter(|a| a.amax() > 1e-3 && a.amax() < 1e3) {
        let basis = null_space(&a, 1e-10);
        // The rank from the singular values without vectors is right.
        let rank = a.clone().svd(false, false).rank(1e-10);
        assert_eq!(basis.ncols(), a.ncols() - rank, "{a}");
        assert!((&a * &basis).amax() < 1e-13 * (1.0 + a.amax()), "{a}");
    }
}
