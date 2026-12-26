//! Matrices on which nalgebra's real Schur iteration never ends.
//!
//! Its double shift has no exceptional shifts, and reproduces some very regular
//! matrices step after step: `eig` of the path graph with three nodes did not
//! return. `numpy.linalg.eig` has no trouble with any of them. Each call runs
//! in its own thread, so that a hang is a failed test and not a stuck one.

use cv_math::linalg::{eig, eigenvalues};
use nalgebra::DMatrix;
use std::f64::consts::PI;
use std::sync::mpsc;
use std::time::Duration;

fn check(a: DMatrix<f64>, mut want: Vec<(f64, f64)>) {
    let (send, receive) = mpsc::channel();
    let m = a.clone();
    std::thread::spawn(move || send.send((eigenvalues(&m), eig(&m))));
    let (values, pairs) = receive
        .recv_timeout(Duration::from_secs(20))
        .unwrap_or_else(|_| panic!("no answer for {a}"));
    let (mut values, (same, vectors)) = (values.unwrap(), pairs.unwrap());
    assert_eq!(same.len(), want.len());

    // The columns of a complex pair are the two parts of one vector.
    let mut j = 0;
    while j < same.len() {
        let (re, im) = same[j];
        let v = vectors.column(j);
        if im == 0.0 {
            assert!((&a * v - v * re).norm() < 1e-13, "{re} of {a}");
            j += 1;
        } else {
            let w = vectors.column(j + 1);
            assert!(
                (&a * v - v * re + w * im).norm() < 1e-13,
                "{re} {im} of {a}"
            );
            assert!(
                (&a * w - w * re - v * im).norm() < 1e-13,
                "{re} {im} of {a}"
            );
            j += 2;
        }
    }
    assert!(vectors.determinant().abs() > 1e-3, "dependent for {a}");

    // Equal real parts differ by rounding, so they are sorted as equal.
    let order = |a: &(f64, f64), b: &(f64, f64)| {
        let key = |v: f64| (v * 1e9).round() as i64;
        (key(a.0), key(a.1)).cmp(&(key(b.0), key(b.1)))
    };
    values.sort_by(order);
    want.sort_by(order);
    for (v, w) in values.iter().zip(&want) {
        assert!(
            (v.0 - w.0).hypot(v.1 - w.1) < 1e-13,
            "{values:?}, want {want:?}"
        );
    }
}

/// A path of `n` nodes has the eigenvalues `2 cos(k pi / (n + 1))`.
#[test]
fn paths() {
    for n in 2..=12usize {
        for sign in [1.0, -1.0] {
            let a = DMatrix::from_fn(n, n, |i, j| match i.abs_diff(j) {
                1 if i.min(j) == 0 => sign,
                1 => 1.0,
                _ => 0.0,
            });
            let want = (1..=n)
                .map(|k| (2.0 * (k as f64 * PI / (n as f64 + 1.0)).cos(), 0.0))
                .collect();
            check(a, want);
        }
    }
}

/// A cyclic shift, the companion matrix of `z^n - 1`, has the roots of unity.
#[test]
fn cyclic_shifts() {
    for n in 2..=12usize {
        let a = DMatrix::from_fn(n, n, |i, j| f64::from(u8::from(i == (j + 1) % n)));
        let want = (0..n)
            .map(|k| (2.0 * PI * k as f64 / n as f64).sin_cos())
            .map(|(sin, cos)| (cos, sin))
            .collect();
        check(a, want);
    }
}

/// Symmetric integer matrices with repeated eigenvalues: the same vector came
/// back twice for some, because each equal eigenvalue took its vector from a
/// null space basis of its own. `[[0.5, 1], [-1, 0.5]]` side by side with
/// itself is the same for a complex pair.
#[test]
fn repeated_eigenvalues_get_independent_vectors() {
    let mut state = 88_172_645_463_325_252u64;
    let mut entry = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % 3) as f64 - 1.0
    };
    for i in 0..2000 {
        let n = 2 + i % 7;
        let b = DMatrix::from_fn(n, n, |_, _| entry());
        let a = &b + b.transpose();
        let (_, vectors) = eig(&a).unwrap();
        // Of a symmetric matrix they can all be orthogonal.
        let overlap = vectors.transpose() * &vectors - DMatrix::identity(n, n);
        assert!(overlap.amax() < 1e-10, "{a}: {vectors}");
    }

    let turn = DMatrix::from_row_slice(2, 2, &[0.5, 1.0, -1.0, 0.5]);
    let a = DMatrix::identity(2, 2).kronecker(&turn);
    check(a, vec![(0.5, 1.0), (0.5, -1.0), (0.5, 1.0), (0.5, -1.0)]);
}

/// Repeated eigenvalues of matrices that are not symmetric stopped the
/// iteration for about one in twenty of these.
#[test]
fn repeated_eigenvalues_are_exact_to_rounding() {
    // P diag(-1, -1, 0, 1, 1, 1) P^-1 with integers only.
    let p = DMatrix::from_fn(6, 6, |i, j| match i.cmp(&j) {
        std::cmp::Ordering::Less => 0.0,
        std::cmp::Ordering::Equal => 1.0,
        std::cmp::Ordering::Greater => ((3 * i + 5 * j) % 3) as f64 - 1.0,
    });
    let p = &p * p.transpose();
    let inverse = p.clone().try_inverse().unwrap().map(f64::round);
    let values = [-1.0, -1.0, 0.0, 1.0, 1.0, 1.0];
    let a = &p * DMatrix::from_diagonal(&values.to_vec().into()) * inverse;
    let mut got = eigenvalues(&a).unwrap();
    got.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (g, w) in got.iter().zip(values) {
        assert!((g.0 - w).hypot(g.1) < 1e-11, "{got:?} for {a}");
    }
}

#[test]
fn what_has_no_eigenvalues_is_an_error() {
    assert!(eigenvalues(&DMatrix::zeros(2, 3)).is_err());
    assert!(eigenvalues(&DMatrix::from_element(4, 4, f64::NAN)).is_err());
    assert_eq!(eigenvalues(&DMatrix::zeros(0, 0)), Ok(vec![]));
    assert_eq!(eigenvalues(&DMatrix::zeros(3, 3)), Ok(vec![(0.0, 0.0); 3]));
}
