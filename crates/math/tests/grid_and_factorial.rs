//! Input that panicked: a grid axis that does not ascend, and the double
//! factorial of a large number.

use cv_math::interpolate::interp2d_linear;
use cv_math::special::double_factorial;

const Z: [f64; 4] = [0.0, 1.0, 2.0, 3.0];

#[test]
fn a_grid_axis_that_does_not_ascend_is_an_error() {
    let up = [0.0, 1.0];
    for bad in [[1.0, 0.0], [f64::NAN, 1.0], [0.0, f64::NAN]] {
        assert!(interp2d_linear(&bad, &up, &Z, &[0.5], &[0.5]).is_err());
        assert!(interp2d_linear(&up, &bad, &Z, &[0.5], &[0.5]).is_err());
    }
    let control = interp2d_linear(&up, &up, &Z, &[0.25], &[0.5]).unwrap();
    assert_eq!(control, [1.25]);
}

/// A step below 1e-15 counted as zero width.
#[test]
fn a_tiny_grid_interpolates_like_a_large_one() {
    let axis = [0.0, 1e-16];
    let got = interp2d_linear(&axis, &axis, &Z, &[0.25e-16], &[0.5e-16]).unwrap();
    assert!((got[0] - 1.25).abs() < 1e-12, "{got:?}");
}

#[test]
fn double_factorial_of_small_and_huge_numbers() {
    for (n, want) in [(0, 1.0), (1, 1.0), (2, 2.0), (7, 105.0), (10, 3840.0)] {
        assert_eq!(double_factorial(n), want, "{n}!!");
    }
    assert_eq!(double_factorial(100_000_000), f64::INFINITY);
}
