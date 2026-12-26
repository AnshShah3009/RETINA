//! A NaN or infinite entry must not hang the decompositions.
//!
//! nalgebra's SVD and Schur iterations stop when a *comparison* succeeds, and
//! every comparison with NaN is false. One NaN in a 4x4 matrix therefore made
//! `rank`, `cond`, `norm(Spectral)`, `null_space`, `svd`, `pinv` and `eig` run
//! for ever, where numpy returns NaN or raises `LinAlgError` at once. Each call
//! runs in its own thread here, so that a hang is a failed test and not a
//! stuck one.

use cv_math::linalg::{MatrixNorm, cond, eig, norm, null_space, pinv, rank, svd, try_svd};
use nalgebra::DMatrix;
use std::sync::mpsc;
use std::time::Duration;

fn returns<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (send, receive) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = send.send(f());
    });
    receive
        .recv_timeout(Duration::from_secs(20))
        .unwrap_or_else(|_| panic!("{what} did not return"))
}

fn identity_with(bad: f64) -> DMatrix<f64> {
    let mut a = DMatrix::identity(4, 4);
    a[(0, 0)] = bad;
    a
}

#[test]
fn singular_value_functions_return() {
    for bad in [f64::NAN, f64::INFINITY] {
        let a = identity_with(bad);
        let m = a.clone();
        assert!(returns("cond", move || cond(&m)).is_nan());
        let m = a.clone();
        assert!(returns("norm", move || norm(&m, MatrixNorm::Spectral)).is_nan());
        let m = a.clone();
        assert_eq!(returns("rank", move || rank(&m, 1e-12)), 0);
        let m = a.clone();
        let basis = returns("null_space", move || null_space(&m, 1e-12));
        assert_eq!(basis.shape(), (4, 0));
        let m = a.clone();
        assert!(returns("svd", move || svd(&m)).is_err());
        let m = a.clone();
        assert!(returns("try_svd", move || try_svd(&m)).is_err());
        let m = a.clone();
        assert!(returns("pinv", move || pinv(&m, 1e-12)).is_err());
    }
}

#[test]
fn eig_returns() {
    for bad in [f64::NAN, f64::INFINITY] {
        let a = identity_with(bad);
        assert!(returns("eig", move || eig(&a)).is_err());
    }
}

/// nalgebra panics on these; numpy gives rank 0 and norm 0.
#[test]
fn empty_matrices_do_not_panic() {
    let a = DMatrix::<f64>::zeros(0, 3);
    assert_eq!(rank(&a, 1e-12), 0);
    assert!(cond(&a).is_nan());
    assert_eq!(norm(&a, MatrixNorm::Spectral), 0.0);
    assert_eq!(null_space(&a, 1e-12).shape(), (3, 3));
    assert_eq!(null_space(&DMatrix::zeros(3, 0), 1e-12).shape(), (0, 0));
}
