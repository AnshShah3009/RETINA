//! Special functions against `scipy.special`, on both sides of every point
//! where the implementation changes its method.

use cv_math::special::{bessel_k0, bessel_yn, beta, expi, log_beta, spherical_jn, spherical_yn};
use std::f64::consts::PI;

fn assert_close(name: &str, got: f64, want: f64, tolerance: f64) {
    let error = (got / want - 1.0).abs();
    assert!(
        error <= tolerance,
        "{name}: got {got:e}, want {want:e}, relative error {error:e}"
    );
}

/// The asymptotic series took over at x = 10, where its smallest term is 4e-4.
#[test]
fn expi_above_ten() {
    for (x, want) in [
        (0.5, 0.45421990486317354),
        (9.5, 1605.0284066323386),
        (10.0001, 2492.449250812035),
        (10.5, 3883.737465326969),
        (11.0, 6071.406374098614),
        (12.0, 14959.532666397537),
        (15.0, 234955.85249076821),
        (20.0, 25615652.664056595),
        (39.9, 5479032048901892.0),
        (50.0, 1.058563689713169e+20),
        (300.0, 6.496482508088666e+127),
        (700.0, 1.4509787360525605e+301),
    ] {
        assert_close(&format!("expi({x})"), expi(x), want, 5e-15);
    }
    // Where SciPy is less exact, the power series summed with 80 decimal digits:
    // its asymptotic series ends 2.6e-14 off just above 40, and it overflows
    // together with exp(x), before Ei(x) does.
    assert_close("expi(40.1)", expi(40.1), 6657825191607100.0, 5e-15);
    assert_close("expi(712)", expi(712.0), 2.321_680_084_105_211_3e306, 1e-14);
    assert_eq!(expi(f64::INFINITY), f64::INFINITY);
    assert!(expi(f64::NAN).is_nan());
}

/// The last terms of both published polynomials were missing: 1.6e-3 at 2.01.
#[test]
fn bessel_k0_on_both_sides_of_two() {
    for (x, want) in [
        (1e-8, 18.53661225961078),
        (0.1, 2.4270690247020164),
        (0.49, 0.9411981818495071),
        (1.0, 0.42102443824070823),
        (1.99, 0.11530176755177687),
        (2.0, 0.1138938727495334),
        (2.01, 0.11250436099872804),
        (2.5, 0.062347553200366196),
        (3.0, 0.03473950438627925),
        (5.0, 0.0036910983340425942),
        (10.0, 1.778006231616765e-05),
        (20.0, 5.741237815336524e-10),
        (100.0, 4.6566282291759025e-45),
        (700.0, 4.6697764316853765e-306),
    ] {
        assert_close(&format!("k0({x})"), bessel_k0(x), want, 5e-15);
    }
    assert_eq!(bessel_k0(1e4), 0.0);
    assert_eq!(bessel_k0(f64::INFINITY), 0.0);
}

/// `j_0` vanishes at the multiples of pi and cannot set the scale there; `j_1`
/// vanishes at 4.4934 and 7.7253 and cannot either.
#[test]
fn spherical_jn_at_the_zeros_of_the_first_two_orders() {
    for (n, x, want) in [
        (4, PI, 0.06471630031847754),
        (5, PI, 0.019935413383293583),
        (10, PI, 5.485546590142112e-06),
        (7, 2.0 * PI, 0.054908034817001974),
        (12, 3.0 * PI, 0.01074647674286127),
        (40, 10.0 * PI, 0.00018535342807651195),
        (5, 4.493409457909064, 0.07741089547292047),
        (9, 7.725251836937707, 0.03255571451854883),
        (6, -PI, 0.005085730497215483),
        (5, -PI, -0.019935413383293583),
        (5, 3.0, 0.016397480955999116),
    ] {
        assert_close(&format!("j_{n}({x})"), spherical_jn(n, x), want, 2e-14);
    }
}

#[test]
fn beta_has_the_sign_of_its_gamma_functions() {
    for (x, y, want) in [
        (-0.5, 2.0, -4.0),
        (0.5, -0.3, -1.67053038422712),
        (-1.5, -0.7, 4.580468477036244),
        (-2.5, 4.25, -8.521687051449389),
        (2.0, 3.0, 1.0 / 12.0),
    ] {
        assert_close(&format!("beta({x}, {y})"), beta(x, y), want, 1e-9);
        assert_close(&format!("beta({y}, {x})"), beta(y, x), want, 1e-9);
    }
    // Poles above and below the line that cancel, as scipy.special.beta and
    // betaln have them: B(-2, 1) is the limit of B(-2 + e, 1) = 1 / (-2 + e).
    for (x, y, want) in [
        (-2.0, 1.0, -0.5),
        (-2.0, 2.0, 0.5),
        (-3.0, 2.0, 1.0 / 6.0),
        (-6.0, 3.0, -1.0 / 60.0),
        (-6.0, 6.0, 1.0 / 6.0),
    ] {
        assert_close(&format!("beta({x}, {y})"), beta(x, y), want, 1e-12);
        assert_close(&format!("beta({y}, {x})"), beta(y, x), want, 1e-12);
        assert!((log_beta(x, y) - want.abs().ln()).abs() < 1e-12);
    }
    // Poles that do not cancel.
    for (x, y) in [
        (-2.0, 3.0),
        (0.0, 0.0),
        (0.0, 2.0),
        (-2.0, -2.0),
        (-3.0, -4.0),
    ] {
        assert_eq!(beta(x, y), f64::INFINITY, "beta({x}, {y})");
        assert_eq!(log_beta(x, y), f64::INFINITY, "log_beta({x}, {y})");
    }
    assert!(beta(f64::NAN, -1.0).is_nan() && beta(-1.0, f64::NAN).is_nan());
    // A pole of the denominator only, and one of the numerator only.
    assert_eq!(beta(-0.5, 0.5), 0.0);
    assert_eq!(beta(-1.0, 0.5), f64::INFINITY);
}

/// The recurrence went on from -inf to -inf - (-inf) = NaN.
#[test]
fn second_kind_overflows_to_minus_infinity() {
    assert_eq!(bessel_yn(200, 1.0), f64::NEG_INFINITY);
    assert_eq!(bessel_yn(-200, 1.0), f64::NEG_INFINITY);
    assert_eq!(bessel_yn(-201, 1.0), f64::INFINITY);
    for n in 0..5 {
        assert_eq!(bessel_yn(n, 0.0), f64::NEG_INFINITY, "Y_{n}(0)");
        assert_eq!(spherical_yn(n, 0.0), f64::NEG_INFINITY, "y_{n}(0)");
    }
    assert_eq!(spherical_yn(200, 1.0), f64::NEG_INFINITY);
    assert_close(
        "Y_100(1)",
        bessel_yn(100, 1.0),
        -3.775287810110532e+185,
        1e-6,
    );
    assert_close("y_5(2)", spherical_yn(5, 2.0), -18.591445311190984, 1e-14);
    assert!(bessel_yn(3, -1.0).is_nan());
}
