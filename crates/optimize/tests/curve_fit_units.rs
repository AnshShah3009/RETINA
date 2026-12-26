//! `curve_fit` must not depend on the units of its parameters. Its step tolerance, its
//! difference step and its damping were absolute numbers, so a fit with parameters of
//! 1e-10 or less ended at once and was returned as a success. The expected values are the
//! parameters the exact data were made with.

use cv_optimize::general::curve_fit;

fn fit(model: fn(f64, &[f64]) -> f64, x: &[f64], truth: &[f64], start: &[f64]) -> Vec<f64> {
    let y: Vec<f64> = x.iter().map(|&x| model(x, truth)).collect();
    let fit = curve_fit(model, x, &y, start, 200).unwrap();
    assert!(fit.r_squared > 1.0 - 1e-12, "r^2 = {}", fit.r_squared);
    fit.params
}

fn assert_close(got: &[f64], truth: &[f64]) {
    for (g, t) in got.iter().zip(truth) {
        assert!((g / t - 1.0).abs() < 1e-8, "{got:?}, expected {truth:?}");
    }
}

#[test]
fn small_and_large_parameters_are_found() {
    let binding = |x: f64, p: &[f64]| x / (x + p[0]);
    let line = |x: f64, p: &[f64]| p[0] * x;
    for unit in [1e-30, 1e-12, 1e-11, 1e-6, 1.0, 1e9] {
        let x: Vec<f64> = (1..=20).map(|i| i as f64 * unit).collect();
        assert_close(&fit(binding, &x, &[5.0 * unit], &[unit]), &[5.0 * unit]);
        let x: Vec<f64> = (1..=20).map(f64::from).collect();
        assert_close(&fit(line, &x, &[2.0 * unit], &[unit]), &[2.0 * unit]);
    }
}

/// A capacity of picofarads next to a voltage: `v (1 - exp(-t / (r c)))`, r = 1 megohm.
#[test]
fn parameters_of_different_units_are_found_together() {
    let charge = |t: f64, p: &[f64]| p[0] * (1.0 - (-t / (1e6 * p[1])).exp());
    let t: Vec<f64> = (1..=30).map(|i| i as f64 * 1e-6).collect();
    let truth = [5.0, 8e-12];
    assert_close(&fit(charge, &t, &truth, &[3.0, 4e-12]), &truth);
}

/// The covariance follows the units: with `y = p x`, `var(p) = s^2 / sum(x^2)`.
#[test]
fn covariance_follows_the_units() {
    let x: Vec<f64> = (1..=10).map(f64::from).collect();
    for unit in [1e-20, 1.0, 1e12] {
        let noise = |i: usize| if i % 2 == 0 { 0.01 } else { -0.01 };
        let y: Vec<f64> = (0..10).map(|i| (2.0 * x[i] + noise(i)) * unit).collect();
        let fit = curve_fit(|x, p| p[0] * x, &x, &y, &[unit], 100).unwrap();
        let rss: f64 = fit.residuals.iter().map(|r| r * r).sum();
        let sxx: f64 = x.iter().map(|x| x * x).sum();
        let expected = rss / 9.0 / sxx;
        assert!((fit.covariance[0][0] / expected - 1.0).abs() < 1e-6);
        let mean = y.iter().sum::<f64>() / 10.0;
        let total: f64 = y.iter().map(|y| (y - mean).powi(2)).sum();
        assert!((fit.r_squared - (1.0 - rss / total)).abs() < 1e-12);
    }
}

/// Only the product of `p[1]` and `p[2]` is determined, so the inverse of `J^T J` does not
/// exist. That must not touch the variance of `p[0]`, which with x centred on 0 is
/// `s^2 / n`, whatever the unit of `p[1]`. It came out as 0 for a unit of 1e-8.
#[test]
fn a_redundant_parameter_does_not_hide_the_variance_of_another() {
    let x: Vec<f64> = (0..11).map(|i| i as f64 - 5.0).collect();
    let noise = |i: usize| if i % 2 == 0 { 0.01 } else { -0.01 };
    let y: Vec<f64> = (0..11).map(|i| 3.0 + 6.0 * x[i] + noise(i)).collect();
    for exponent in -14..=14 {
        let unit = 10f64.powi(exponent);
        let model = |x: f64, p: &[f64]| p[0] + p[1] / unit * p[2] * x;
        let fit = curve_fit(model, &x, &y, &[2.0, 2.0 * unit, 3.5], 100).unwrap();
        let rss: f64 = fit.residuals.iter().map(|r| r * r).sum();
        let expected = rss / 8.0 / 11.0;
        let got = fit.covariance[0][0];
        assert!(
            (got / expected - 1.0).abs() < 1e-6,
            "unit {unit:e}: {got:e}, expected {expected:e}"
        );
        assert!(fit.covariance[1][1] > 0.0 && fit.covariance[2][2] > 0.0);
    }
}

/// The data say nothing about a parameter that the model ignores.
#[test]
fn an_ignored_parameter_has_an_infinite_variance() {
    let x: Vec<f64> = (1..=10).map(f64::from).collect();
    let y: Vec<f64> = x.iter().map(|x| 2.0 * x + 0.01 * (5.0 * x).sin()).collect();
    let fit = curve_fit(|x, p| p[1] * x, &x, &y, &[7.0, 1.0], 100).unwrap();
    assert_eq!(fit.params[0], 7.0);
    assert_eq!(fit.covariance[0][0], f64::INFINITY);
    let rss: f64 = fit.residuals.iter().map(|r| r * r).sum();
    assert!((fit.covariance[1][1] / (rss / 8.0 / 385.0) - 1.0).abs() < 1e-6);
}

/// Ill-conditioned is not singular: the powers 0 to 8 of x = 1, 2, .., 30 are nearly
/// dependent. The diagonal of the inverse of `J^T J` was computed with Python's fractions.
#[test]
fn an_ill_conditioned_fit_keeps_its_variances() {
    let inverse = [
        13.811834082958521,
        21.75365247050269,
        3.980974415432681,
        0.1651773968516639,
        0.0020356766121432646,
        8.301253875313042e-6,
        1.1142866675985211e-8,
        4.243770527811764e-12,
        2.750612783184419e-16,
    ];
    let model = |x: f64, p: &[f64]| p.iter().rev().fold(0.0, |sum, p| sum * x + p);
    let x: Vec<f64> = (1..=30).map(f64::from).collect();
    let y: Vec<f64> = x.iter().map(|x| (0.3 * x).sin()).collect();
    let fit = curve_fit(model, &x, &y, &[0.0; 9], 100).unwrap();
    let rss: f64 = fit.residuals.iter().map(|r| r * r).sum();
    for (i, expected) in inverse.iter().enumerate() {
        let got = fit.covariance[i][i] / (rss / 21.0);
        assert!((got / expected - 1.0).abs() < 1e-3, "{i}: {got:e}");
    }
}

/// A parameter whose true value is zero gets close to it, but its scale stays that of the
/// data. A step in proportion to its value would find no slope there.
#[test]
fn a_parameter_that_goes_to_zero_keeps_its_variance() {
    let x: Vec<f64> = (0..11).map(|i| i as f64 - 5.0).collect();
    let noise = |x: f64| {
        if x.abs() == 1.0 {
            -0.1 * x
        } else {
            0.02 * x * (x.abs() == 5.0) as u8 as f64
        }
    };
    let y: Vec<f64> = x.iter().map(|&x| 3.0 * x + noise(x)).collect();
    // The noise is odd, so the line through the data passes the origin.
    let fit = curve_fit(|x, p| p[0] * x + p[1], &x, &y, &[1.0, 1.0], 100).unwrap();
    assert!(fit.params[1].abs() < 1e-9, "{:?}", fit.params);
    let rss: f64 = fit.residuals.iter().map(|r| r * r).sum();
    assert!((fit.covariance[1][1] / (rss / 9.0 / 11.0) - 1.0).abs() < 1e-6);
}

/// `sqrt` has no value below zero, where a central difference would look.
#[test]
fn a_start_on_the_border_of_the_domain_is_left() {
    let model = |x: f64, p: &[f64]| p[0].sqrt() * x;
    let x: Vec<f64> = (1..=10).map(f64::from).collect();
    let got = fit(model, &x, &[4.0], &[0.0]);
    assert_close(&got, &[4.0]);
}

/// A large parameter with a small share in the model: a change of 1e-5 of it is close to the
/// rounding of the constant 1, but the best there is. It passed for a parameter that the
/// model ignores, and the start 2e9 came back.
#[test]
fn a_large_parameter_with_a_small_effect_is_found() {
    let x: Vec<f64> = (1..=20).map(f64::from).collect();
    for (truth, share) in [(1e9, 1e-16), (1e6, 1e-13), (3e3, 1e-10)] {
        let model = |x: f64, p: &[f64]| 1.0 + p[0] * share * x;
        let y: Vec<f64> = x.iter().map(|&x| model(x, &[truth])).collect();
        let fit = curve_fit(model, &x, &y, &[2.0 * truth], 100).unwrap();
        let off = (fit.params[0] / truth - 1.0).abs();
        assert!(off < 1e-6, "{truth:e}: {:e}", fit.params[0]);
        assert!(fit.covariance[0][0].is_finite());
    }
}

/// Misra1a of the NIST reference data sets for nonlinear regression, with the certified
/// parameters, standard deviations and residual sum of squares, from both certified starts.
#[test]
fn nist_misra1a() {
    let y = [
        10.07, 14.73, 17.94, 23.93, 29.61, 35.18, 40.02, 44.82, 50.76, 55.05, 61.01, 66.40, 75.47,
        81.78,
    ];
    let x = [
        77.6, 114.9, 141.1, 190.8, 239.9, 289.0, 332.8, 378.4, 434.8, 477.3, 536.8, 593.1, 689.1,
        760.0,
    ];
    for start in [[500.0, 1e-4], [250.0, 5e-4]] {
        let model = |x: f64, p: &[f64]| p[0] * (1.0 - (-p[1] * x).exp());
        let fit = curve_fit(model, &x, &y, &start, 200).unwrap();
        let rss: f64 = fit.residuals.iter().map(|r| r * r).sum();
        let got = [
            fit.params[0],
            fit.params[1],
            fit.covariance[0][0].sqrt(),
            fit.covariance[1][1].sqrt(),
            rss,
        ];
        let certified = [
            2.3894212918e2,
            5.5015643181e-4,
            2.7070075241,
            7.2668688436e-6,
            1.2455138894e-1,
        ];
        for (g, c) in got.iter().zip(certified) {
            assert!((g / c - 1.0f64).abs() < 1e-7, "{g:e}, certified {c:e}");
        }
    }
}

/// Nothing can be compared with a cost that is not a number: the start came back as a fit.
#[test]
fn a_start_without_finite_residuals_is_an_error() {
    let x = [1.0, 2.0, 3.0];
    assert!(curve_fit(|x, p| p[0].ln() * x, &x, &x, &[-1.0], 100).is_err());
    assert!(curve_fit(|x, p| p[0] * x, &x, &[1.0, f64::NAN, 3.0], &[1.0], 100).is_err());
}

/// The position of a peak in hertz or in seconds since 1970 is large beside its width. A
/// step in proportion to it passes the whole peak: at 1e6 the peak was lost.
#[test]
fn a_narrow_peak_far_from_zero_is_found() {
    let peak = |x: f64, p: &[f64]| p[0] * (-0.5 * ((x - p[1]) / p[2]).powi(2)).exp();
    for (centre, width) in [
        (0.0, 1.0),
        (0.5, 1e-7),
        (1e3, 1e-2),
        (1e5, 1.0),
        (1e6, 1.0),
        (1e7, 1.0),
        (1.7e9, 1.0),
    ] {
        let x: Vec<f64> = (0..40)
            .map(|i| centre + width * (f64::from(i) - 20.0) * 0.2)
            .collect();
        let truth = [3.0, centre + 0.3 * width, width];
        let y: Vec<f64> = x.iter().map(|&x| peak(x, &truth)).collect();
        let fit = curve_fit(peak, &x, &y, &[2.0, centre, 1.3 * width], 100).unwrap();
        let off = [
            fit.params[0] / 3.0 - 1.0,
            (fit.params[1] - truth[1]) / width,
            fit.params[2] / width - 1.0,
        ];
        let ok = off.iter().all(|off| off.abs() < 1e-6);
        assert!(
            ok,
            "centre {centre:e}, width {width:e}: off by {off:?} widths"
        );
    }
}
