//! Undistortion close to the radius where the lens model folds back.
//!
//! With `k1 = 0.1, k2 = -0.25` the distorted radius grows only up to
//! r = 1.011 and shrinks beyond. The search for the radius widened its bracket
//! by steps of 1.5, stepped over the turning point and then found either no
//! solution (NaN in Python, although cv2.undistortPoints has the answer) or one
//! on the outer, folded branch.

use cv_core::{Distortion, DistortionF32, ExtendedDistortion, LensModel};

/// The smallest radius at which the radial part of `lens` stops growing, or
/// `end`. A scan in small steps, independent of the code under test.
fn first_fold<L: LensModel>(lens: &L, end: f64) -> f64 {
    let step = 1e-4;
    let radial = |i: usize| lens.distort(i as f64 * step, 0.0).0;
    (1..(end / step) as usize)
        .find(|&i| radial(i) <= radial(i - 1))
        .map_or(end, |i| (i - 1) as f64 * step)
}

/// Every point inside the fold comes back; `reach` is how close to the fold
/// the points go (the inverse is infinitely steep at the fold itself).
fn check_round_trips<L: LensModel>(lens: &L, radial: &L, reach: f64) {
    let limit = first_fold(radial, 2.0) * reach;
    for i in 1..=400 {
        let r = limit * f64::from(i) / 400.0;
        for (c, s) in [(1.0, 0.0), (0.8, 0.6), (-0.28, 0.96), (-0.6, -0.8)] {
            let (x, y) = (r * c, r * s);
            let (xd, yd) = lens.distort(x, y);
            let (u, v) = lens
                .undistort(xd, yd)
                .unwrap_or_else(|| panic!("{lens:?}: no inverse at radius {r}"));
            assert!(
                (u - x).hypot(v - y) < 1e-9,
                "{lens:?} at ({x}, {y}): got ({u}, {v})"
            );
        }
    }
}

#[test]
fn points_inside_the_fold_are_recovered() {
    for [k1, k2, k3] in [
        [0.1, -0.25, 0.0],
        [0.2, -0.5, 0.0],
        [0.0, -0.1, 0.0],
        [0.05, 0.02, -0.1],
        [-0.4, 0.05, 0.0],
        [0.12, -0.35, 0.1],
        [-0.45, 0.05, 0.02],
        [0.1, -0.5, 0.3],
        [-0.28, 0.07, 0.0],
    ] {
        let lens = Distortion::new(k1, k2, 0.0, 0.0, k3);
        check_round_trips(&lens, &lens, 0.9999);
        check_round_trips(&Distortion::new(k1, k2, 5e-4, -3e-4, k3), &lens, 0.99);
    }
}

/// `cv2.undistortPoints` 5.1 with 200 iterations and tolerance 1e-12, on the
/// normalised coordinates of four pixels.
#[test]
fn values_of_opencv() {
    for (d, (f, cx, cy), (px, py), want) in [
        (
            [0.1, -0.25, 0.0],
            (600.0, 320.0, 240.0),
            (718.35048089, 538.76286067),
            (0.72912661, 0.54684496),
        ),
        (
            [0.2, -0.5, 0.0],
            (600.0, 320.0, 240.0),
            (671.39879798, 503.54909849),
            (0.62682587, 0.4701194),
        ),
        (
            [-0.4, 0.05, 0.0],
            (600.0, 480.0, 360.0),
            (791.1776738628297, 593.3832553971222),
            (0.7797731, 0.58482982),
        ),
        (
            [0.12, -0.35, 0.1],
            (600.0, 480.0, 360.0),
            (908.7050254829946, 681.528769112246),
            (0.89909173, 0.67431879),
        ),
    ] {
        let lens = Distortion::new(d[0], d[1], 0.0, 0.0, d[2]);
        let (u, v) = lens
            .remove_checked((px - cx) / f, (py - cy) / f)
            .unwrap_or_else(|| panic!("{d:?}: no inverse"));
        assert!(
            (u - want.0).hypot(v - want.1) < 1e-7,
            "{d:?}: got ({u}, {v}), want {want:?}"
        );
        let (u, v) = DistortionF32::from_distortion(&lens)
            .remove_checked(((px - cx) / f) as f32, ((py - cy) / f) as f32)
            .unwrap();
        assert!((f64::from(u) - want.0).hypot(f64::from(v) - want.1) < 1e-4);
    }
}

/// A distorted radius that only the outer branch reaches has no inverse.
#[test]
fn the_folded_branch_is_never_returned() {
    // r (1 - 0.8 r^2 + 0.25 r^4) grows up to 0.7734, shrinks, and grows again
    // from 1.1565 on without limit.
    let lens = Distortion::new(-0.8, 0.25, 0.0, 0.0, 0.0);
    let fold = first_fold(&lens, 2.0);
    let largest = lens.distort(fold, 0.0).0;
    assert!((0.7..0.8).contains(&fold), "{fold}");
    for r in [1.0001, 1.01, 1.5, 3.0, 100.0] {
        assert_eq!(lens.remove_checked(largest * r, 0.0), None, "{r}");
        let bent = Distortion::new(-0.8, 0.25, 1e-4, 2e-4, 0.0);
        assert_eq!(bent.remove_checked(largest * r * 1.01, 0.0), None, "{r}");
    }
    for i in 0..1000 {
        let r = largest * f64::from(i) / 1000.0;
        let (u, _) = lens.remove_checked(r, 0.0).unwrap();
        assert!(
            u < fold,
            "{r} came back from {u}, beyond the fold at {fold}"
        );
    }
}

/// The rational model also has poles, and all of the plane beyond one is
/// folded onto the plane inside it.
#[test]
fn the_rational_model_stays_inside_its_first_pole() {
    let lens = |c: [f64; 8]| ExtendedDistortion::from_slice(&c).unwrap();
    for c in [
        // A pole at r = 1 / sqrt(0.9) = 1.054, with and without a fold.
        [0.0, 0.0, 0.0, 0.0, 0.0, -0.9, 0.0, 0.0],
        [0.3, -0.1, 0.0, 0.0, 0.0, -0.9, 0.0, 0.0],
        // Two poles close together, at r = 0.7071 and 0.7906.
        [0.0, 0.0, 0.0, 0.0, 0.0, -3.6, 3.2, 0.0],
        // Folds, no pole.
        [0.1, -0.25, 0.0, 0.0, 0.0, 0.05, 0.1, 0.02],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0],
    ] {
        let lens = lens(c);
        let below = |r2: f64| 1.0 + r2 * (c[5] + r2 * (c[6] + r2 * c[7]));
        let pole = (1..20_000)
            .map(|i| f64::from(i) * 1e-4)
            .find(|r| below(r * r) <= 0.0)
            .unwrap_or(f64::INFINITY);
        let limit = first_fold(&lens, pole.min(2.0)).min(0.999 * pole);
        for i in 1..=400 {
            let r = 0.9999 * limit * f64::from(i) / 400.0;
            let (xd, yd) = lens.distort(0.6 * r, 0.8 * r);
            let (u, v) = lens
                .undistort(xd, yd)
                .unwrap_or_else(|| panic!("{c:?}: no inverse at radius {r}"));
            assert!((u - 0.6 * r).hypot(v - 0.8 * r) < 1e-9, "{c:?} at {r}");
        }
    }
}
