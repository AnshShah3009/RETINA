use std::f64::consts::PI;

/// `2/sqrt(pi)`, the leading coefficient of the `erf` Maclaurin series.
const TWO_OVER_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;

/// `ln Gamma(1/2) = ln sqrt(pi)`, needed by the `erfc` continued fraction.
const LN_GAMMA_HALF: f64 = 0.572_364_942_924_700_1;

/// `|x|` above which `erf(x)` rounds to exactly `1.0` in f64, so the tail can
/// be returned as a saturated value and `erfc` taken from the continued
/// fraction instead of by subtraction. `erf(26)` is `1 - 1.4e-300`, which is
/// `1.0` to the last bit.
const ERF_SATURATES_AT: f64 = 26.0;

/// Neumaier (improved Kahan) compensated summation.
///
/// The `erf` Maclaurin series is strongly alternating — for `x = 2` the terms
/// run `2.26, -1.51, 0.42, ...` — so the partial sum passes through values
/// more than an order of magnitude larger than the result, and naive
/// summation loses roughly `log10(|terms|/|result|)` digits. Compensating the
/// round-off keeps the series accurate to the point where its terms fall below
/// `f64::EPSILON`.
fn neumaier_sum(terms: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &t in terms {
        let next = sum + t;
        if sum.abs() >= t.abs() {
            comp += (sum - next) + t;
        } else {
            comp += (t - next) + sum;
        }
        sum = next;
    }
    sum + comp
}

/// `erf(x)` by its Maclaurin series
/// `erf(x) = (2/sqrt(pi)) * sum_{n>=0} (-1)^n x^(2n+1) / (n! (2n+1))`,
/// accumulated with [`neumaier_sum`].
///
/// Used for `|x| <= 2`, where the series is shortest and the largest term is
/// within a few multiples of the result, so there is no cancellation to
/// compensate and every term is representable. This branch is what makes
/// `erf(0) == 0` exact: every term is proportional to `x`, so the sum vanishes
/// with `x` instead of carrying the `1e-9` residue the old Abramowitz & Stegun
/// 7.1.26 rational fit left behind (its five coefficients sum to 0.999999999,
/// not 1).
fn erf_series(x: f64) -> f64 {
    let mut terms = Vec::with_capacity(40);
    let mut term = x;
    let mut n = 0_usize;
    loop {
        terms.push(if n.is_multiple_of(2) { term } else { -term });
        let nf = n as f64 + 1.0;
        term *= x * x * (2.0 * nf - 1.0) / (nf * (2.0 * nf + 1.0));
        n += 1;
        // Stop once the term has decayed below the last bit of the series'
        // own scale, i.e. once it can no longer move the sum. For `x <= 2` the
        // series is dominated by its first few terms, so `x` is a sound proxy
        // for that scale and the comparison is meaningful; the `n >= 200` cap
        // is unreachable there (it needs ~30 terms) and exists only so a bad
        // `x` cannot spin.
        if term.abs() <= f64::EPSILON * x || n >= 200 {
            break;
        }
    }
    TWO_OVER_SQRT_PI * neumaier_sum(&terms)
}

/// `erfc(x)` for `x > 0` by the modified-Lentz continued fraction (A&S 26.4.5)
/// for the upper incomplete gamma function `Q(1/2, x^2)`, which is exactly
/// `erfc(x)`.
///
/// This is the only branch that is safe in the tail. `erf(x)` rounds to
/// exactly `1.0` for `x >~ 5.8`, so `1 - erf(x)` returns a hard `0.0` there
/// while the true `erfc(x)` is still 2.2e-17 — a plausible value no caller can
/// recognise as wrong. The continued fraction carries the full relative
/// accuracy into the subnormals.
fn erfc_cf(x: f64) -> f64 {
    const MAXIT: usize = 100_000;
    const EPS: f64 = 1e-17;
    const FPMIN: f64 = 1e-300;

    let a = 0.5_f64;
    let big_x = x * x;
    let mut b = big_x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=MAXIT {
        let an = -(i as f64) * (i as f64 - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    (-big_x + a * big_x.ln() - LN_GAMMA_HALF).exp() * h
}

/// Error function `erf(x) = (2/sqrt(pi)) int_0^x exp(-t^2) dt`, to f64 round-off.
///
/// **This replaced the Abramowitz & Stegun 7.1.26 rational approximation**,
/// whose five coefficients sum to `0.999999999` rather than `1`. That residue
/// was not a rounding artefact but the approximation's own truncation error,
/// and it had three consequences, all measured against `scipy.special.erf`:
///
/// | property | A&S 7.1.26 | this |
/// |---|---|---|
/// | worst abs error, x in [-4, 4] | **1.3851e-07** (at x = -1.4) | 5.6e-16 |
/// | `erf(0)` | 9.999999717180685e-10 | **0.0, exactly** |
/// | `erf(-x) == -erf(x)` | false at x = 0 | exact at every x |
///
/// The A&S figure is inside the ~1.5e-7 bound A&S publishes for 7.1.26, so the
/// old code was correct *as documented* and simultaneously nine orders of
/// magnitude behind the reference library this workspace is meant to replace.
///
/// `erf` is **odd** by construction: the sign is applied once, to a result
/// computed from `|x|`. That is not cosmetic — the A&S form computed the
/// positive branch and then multiplied, and the two branches shared the same
/// `1 - ...` cancellation, so the function failed to be odd at the origin.
///
/// Three regions, each of which is evaluated in the representation that is
/// accurate in it:
///
/// * `|x| <= 2` — Maclaurin series with compensated summation. Exact at zero,
///   and the only region where the function is genuinely being computed rather
///   than subtracted from 1.
/// * `2 < |x| < 26` — `1 - erfc(|x|)`. The `1 -` is safe because `erfc` is
///   still many orders of magnitude above [`ERF_SATURATES_AT`]'s floor here.
/// * `|x| >= 26` — `+-1.0`. Beyond that `erf` is not representable as anything
///   but `1.0`, and pretending otherwise by returning the last subnormal gap
///   would be a fabricated answer.
///
/// NaN in gives NaN out; `erf(+-inf) = +-1`.
pub fn erf(x: f64) -> f64 {
    // Every branch test below is a comparison, and every comparison against
    // NaN is false, so a NaN `x` used to fall through to the saturated tail
    // and return `sign` (1.0). Guard it first, exactly as `erfc` does; +-inf
    // still reaches the saturated tail and returns +-1.
    if x.is_nan() {
        return f64::NAN;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax <= 2.0 {
        sign * erf_series(ax)
    } else if ax < ERF_SATURATES_AT {
        sign * (1.0 - erfc_cf(ax))
    } else {
        sign
    }
}

/// Complementary error function `erfc(x) = 1 - erf(x)`, accurate to f64
/// round-off across the whole real line.
///
/// Not evaluated as `1.0 - erf(x)` outside the region where that is safe. For
/// `x >= 0.5` that subtraction cancels catastrophically: `erf(x)` rounds to
/// exactly `1.0` for `x >~ 5.8`, where the true `erfc(x)` is still 2.2e-17, so
/// the difference returned a hard `0.0` for a nonzero answer — a plausible
/// value no caller can recognise as wrong. Measured against mpmath (relative
/// error of the old form): `x = 3` 6.6e-4, `x = 5` 1.4e-2, `x = 6` **1.0**
/// (returned `0.0`, true `2.1519736712498913e-17`).
///
/// * `0 <= x < 0.5` — `1 - erf_series(x)`. `erfc` is O(1) here, so the
///   subtraction costs at most the half bit it always does.
/// * `x >= 0.5` — the `Q(1/2, x^2)` continued fraction (A&S 26.4.5), which is
///   relatively accurate over the whole tail, including the subnormals below
///   `x = 26.6` where `scipy.special.erfc` itself flushes to `0.0`.
/// * `x < 0` — `2 - erfc(-x)`. `erfc` is **not** odd; this fixes `erfc(-6)`,
///   which the old form returned as `0.0` where the answer is
///   `2.0000000000000000215` (which rounds to `2.0` in f64).
///
/// Exact at the endpoints: `erfc(0) == 1.0`, `erfc(+inf) == 0.0`,
/// `erfc(-inf) == 2.0`, `erfc(NaN) == NaN`.
pub fn erfc(x: f64) -> f64 {
    if !x.is_finite() {
        // erfc(+inf) = 0, erfc(-inf) = 2, erfc(NaN) = NaN.
        return if x > 0.0 {
            0.0
        } else if x < 0.0 {
            2.0
        } else {
            f64::NAN
        };
    }
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x < 0.5 {
        return 1.0 - erf_series(x);
    }
    erfc_cf(x)
}

pub fn erfi(x: f64) -> f64 {
    if x < 0.0 {
        return -erfi(-x);
    }
    if x > 6.0 {
        // Asymptotic: e^{x^2}/(sqrt(pi)x) * sum (2k-1)!!/(2x^2)^k,
        // truncated at the smallest term (the series diverges).
        let xx = x * x;
        let mut s = 1.0;
        let mut term = 1.0;
        let mut k = 1.0;
        while k < 60.0 {
            let next = term * (2.0 * k - 1.0) / (2.0 * xx);
            if next.abs() >= term.abs() {
                break;
            }
            s += next;
            term = next;
            k += 1.0;
        }
        xx.exp() / (PI.sqrt() * x) * s
    } else {
        // Series: (2/sqrt(pi)) * sum x^(2k+1)/(k!(2k+1))
        let mut total = 0.0;
        let mut term = x;
        let mut n: u32 = 0;
        loop {
            total += term;
            let nf = f64::from(n + 1);
            term *= x * x * (2.0 * nf - 1.0) / (nf * (2.0 * nf + 1.0));
            n += 1;
            if term.abs() < 1e-18 * total.abs().max(1e-300) || n > 400 {
                break;
            }
        }
        2.0 / PI.sqrt() * (total + term)
    }
}

/// Natural log of the Gamma function.
/// Numerical Recipes gammln (Lanczos g=5, n=6), valid for x > 0.
pub fn log_gamma(x: f64) -> f64 {
    const COF: [f64; 6] = [
        76.18009172947146,
        -86.50532032941677,
        24.01409824083091,
        -1.231739572450155,
        0.1208650973866179e-2,
        -0.5395239384953e-5,
    ];
    if x <= 0.0 {
        // Non-positive integers are poles of Gamma.
        if x.fract() == 0.0 {
            return f64::INFINITY;
        }
        // Reflection: Gamma(x)*Gamma(1-x) = pi/sin(pi*x), which also covers
        // negative non-integers. The RATIO IS SIGNED (Gamma(x) is negative on
        // x in (-1,0), (-3,-2), (-5,-4), ...), but log|Gamma| only needs its
        // magnitude: taking ln() of the negative ratio returned NaN there.
        return (PI / (PI * x).sin()).abs().ln() - log_gamma(1.0 - x);
    }
    if x < 0.5 {
        // Reflection: Gamma(x)*Gamma(1-x) = pi/sin(pi*x)
        return (PI / (PI * x).sin()).abs().ln() - log_gamma(1.0 - x);
    }

    // NOTE: the series counter must be SEPARATE from the divisor. A previous
    // revision pre-shifted x by -1 and reused the shifted variable both as
    // denominator base and as the final divisor, producing values off by ~ln(x).
    let mut tmp = x + 5.5;
    tmp -= (x + 0.5) * tmp.ln();
    let mut ser = 1.000000000190015;
    let mut y = x;
    for c in &COF {
        y += 1.0;
        ser += c / y;
    }
    // Divisor is the ORIGINAL x.
    -tmp + (2.5066282746310005 * ser / x).ln()
}

pub fn gamma(x: f64) -> f64 {
    if x <= 0.0 && x.fract() == 0.0 {
        return f64::INFINITY;
    }
    // Gamma(n) = (n-1)! exactly at positive integers, and f64 holds those up to
    // 22!. `exp(log_gamma(x))` is an approximation there - gamma(2) returned
    // 0.9999999999999996 - and scipy returns the exact integers. Same class as
    // `erf(0) != 0`: a value that mathematics pins down was left approximate.
    if x > 0.0 && x.fract() == 0.0 && x <= 23.0 {
        return factorial(x as u64 - 1);
    }
    // `log_gamma` returns log|Gamma|, so the sign has to be reapplied here.
    gamma_sign(x) * log_gamma(x).exp()
}

/// Beta function B(x, y) = Gamma(x)Gamma(y)/Gamma(x+y).
///
/// Evaluated through [`log_beta`] rather than by forming the two Gamma values
/// first: the product overflows to infinity (and the quotient to NaN) long
/// before the ratio itself does. `beta(200, 200)` is ~9.7e-122 while
/// `gamma(200)` already overflows.
///
/// ```
/// // Gamma(-1/2) is negative: -2 sqrt(pi).
/// assert!((cv_math::special::beta(-0.5, 2.0) + 4.0).abs() < 1e-9);
/// ```
pub fn beta(x: f64, y: f64) -> f64 {
    if let Some((moved, integer)) = without_poles(x, y) {
        let size = beta(moved, integer);
        return if integer % 2.0 == 0.0 { size } else { -size };
    }
    let size = log_beta(x, y).exp();
    if size == f64::INFINITY {
        // A pole has no sign; SciPy returns +inf as well.
        return size;
    }
    gamma_sign(x) * gamma_sign(y) * gamma_sign(x + y) * size
}

/// Whether `Gamma` has a pole at `x`: at 0, -1, -2, ...
fn is_gamma_pole(x: f64) -> bool {
    x <= 0.0 && x.fract() == 0.0
}

/// Arguments `(1 - x - y, n)` with `B(x, y) = (-1)^n B(1 - x - y, n)`, if one of
/// `x` and `y` is a pole of `Gamma`, the other is an integer `n > 0`, and the
/// pole of `Gamma(x + y)` cancels the first one.
fn without_poles(x: f64, y: f64) -> Option<(f64, f64)> {
    let (pole, n) = if is_gamma_pole(x) { (x, y) } else { (y, x) };
    let cancels = is_gamma_pole(pole) && n > 0.0 && n.fract() == 0.0 && is_gamma_pole(pole + n);
    cancels.then_some((1.0 - pole - n, n))
}

/// The sign of `Gamma(x)`, which `log_gamma` drops: negative on (-1, 0),
/// (-3, -2), (-5, -4), ... and taken as positive at the poles.
fn gamma_sign(x: f64) -> f64 {
    if x < 0.0 && x.fract() != 0.0 && x.floor() % 2.0 != 0.0 {
        -1.0
    } else {
        1.0
    }
}

/// `ln |B(x, y)|`; [`beta`] also has the sign.
pub fn log_beta(x: f64, y: f64) -> f64 {
    if let Some((moved, integer)) = without_poles(x, y) {
        return log_beta(moved, integer);
    }
    if (is_gamma_pole(x) || is_gamma_pole(y)) && !(x + y).is_nan() {
        return f64::INFINITY;
    }
    log_gamma(x) + log_gamma(y) - log_gamma(x + y)
}

pub fn factorial(n: u64) -> f64 {
    // n! is exactly representable in f64 up to 22! (its odd part fits in 53
    // bits), and the running product is exact whenever the result is. Routing
    // 20..=22 through `gamma` handed back an approximation of a value f64 can
    // hold exactly - factorial(20) was 2.432902008204852e18 against the exact
    // 2.43290200817664e18. scipy returns the exact integers here.
    if n <= 22 {
        (1..=n).fold(1.0, |acc, i| acc * i as f64)
    } else {
        gamma(n as f64 + 1.0)
    }
}

pub fn double_factorial(n: u64) -> f64 {
    let mut product = 1.0;
    let mut k = n;
    // A loop, since one call per factor overflows the stack for a large n.
    while k > 1 && product < f64::INFINITY {
        product *= k as f64;
        k -= 2;
    }
    product
}

pub fn bessel_j0(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 8.0 {
        // Direct rational fit (Hart/NR): J0 is even in x.
        //
        // The constant term is corrected from NR's 57568490574.0 to den's
        // 57568490411.0 so the fit interpolates **J0(0) = 1 exactly**: the
        // uncorrected ratio is 1.00000000283141 at the origin, where the
        // mathematical value is pinned (window functions need unity peak), and
        // scipy returns exactly 1.0. The correction shifts every sampled value
        // by 2.8e-9 - four orders below the fit's own 5.97e-5 error - the same
        // trade the gaussian kernel-sum fix made.
        let y = ax * ax;
        let num = 57568490411.0
            + y * (-13362590354.0
                + y * (651619640.7 + y * (-11214424.18 + y * (77392.33017 + y * (-184.9052456)))));
        let den = 57568490411.0
            + y * (1029532985.0 + y * (9494680.718 + y * (59272.64853 + y * (267.8532712 + y))));
        num / den
    } else {
        // Asymptotic form for large |x|.
        let z = 8.0 / ax;
        let y = z * z;
        let xx = ax - 0.785398164;
        let p = 1.0
            + y * (-0.1098628627e-2
                + y * (0.2734510407e-4 + y * (-0.2073370639e-5 + y * 0.2093887211e-6)));
        let q = -0.1562499995e-1
            + y * (0.1430488765e-3
                + y * (-0.6911147651e-5 + y * (0.7621095161e-6 + y * -0.934945152e-7)));
        (std::f64::consts::FRAC_2_PI / ax).sqrt() * (xx.cos() * p - z * xx.sin() * q)
    }
}

pub fn bessel_j1(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 8.0 {
        // Direct rational fit; J1 is odd in x.
        let y = ax * ax;
        let mut num = -30.16036606;
        for c in [
            15704.48260,
            -2972611.439,
            242396853.1,
            -7895059235.0,
            72362614232.0,
        ] {
            num = num * y + c;
        }
        let mut den = 1.0;
        for c in [
            376.9991397,
            99447.43394,
            18583304.74,
            2300535178.0,
            144725228442.0,
        ] {
            den = den * y + c;
        }
        ax * num / den * x.signum()
    } else {
        let z = 8.0 / ax;
        let y = z * z;
        let xx = ax - 2.356194491;
        let p = 1.0
            + y * (0.183105e-2
                + y * (-0.3516396496e-4 + y * (0.2457520174e-5 + y * -0.240337019e-6)));
        let q = 0.04687499995
            + y * (-0.2002690873e-3
                + y * (0.8449199096e-5 + y * (-0.88228987e-6 + y * 0.105787412e-6)));
        let r = (std::f64::consts::FRAC_2_PI / ax).sqrt() * (xx.cos() * p - z * xx.sin() * q);
        if x < 0.0 { -r } else { r }
    }
}

pub fn bessel_jn(n: i32, x: f64) -> f64 {
    if n < 0 {
        return (-1.0_f64).powi(n) * bessel_jn(-n, x);
    }
    if !x.is_finite() {
        // A NaN argument must stay NaN: laundering it into a plausible finite
        // 0.0 defeats every downstream NaN check. +/-inf is likewise undefined
        // for the Bessel functions, so NaN is the honest answer for all of them.
        return f64::NAN;
    }
    if x == 0.0 {
        return if n == 0 { 1.0 } else { 0.0 };
    }
    match n {
        0 => return bessel_j0(x),
        1 => return bessel_j1(x),
        _ => {}
    }
    let n = n; // silence potential lint
    let neg = x.is_sign_negative();
    let x = x.abs();

    let tox = 2.0 / x;
    let result = if x > f64::from(n) {
        // Upward recurrence is stable for x > n.
        let mut bjm = bessel_j0(x);
        let mut bj = bessel_j1(x);
        for k in 1..n {
            let bjp = tox * f64::from(k) * bj - bjm;
            bjm = bj;
            bj = bjp;
        }
        bj
    } else {
        // Miller's backward algorithm. NOTE: after each update `j_k` holds
        // J_{k-1} — tag/normalize with that shifted index. Normalization uses
        // the identity 1 = J0 + 2*sum(J_{2m}); a previous revision used a
        // J0-ratio that underflowed for x < n and tagged elements off by one.
        let acc = 40.0_f64;
        let top = n + (acc * (n as f64).sqrt()).ceil() as i32 + 8;
        let mut j_kp1 = 0.0_f64; // J_{top+1}
        let mut j_k = 1e-300_f64; // J_top (arbitrary seed)
        let mut ans = 0.0_f64;
        let mut sum = 0.0_f64; // J0 + 2*(J2+J4+...) of swept values
        for k in (1..=top).rev() {
            // before update: j_k holds J_k, j_kp1 holds J_{k+1}
            let j_km1 = tox * f64::from(k) * j_k - j_kp1; // J_{k-1}
            j_kp1 = j_k;
            j_k = j_km1;
            let idx = k - 1;

            if j_k.abs() > 1e100 {
                j_k *= 1e-100;
                j_kp1 *= 1e-100;
                sum *= 1e-100;
                ans *= 1e-100;
            }

            if idx % 2 == 0 {
                sum += j_k * if idx == 0 { 1.0 } else { 2.0 };
            }
            if idx == n {
                ans = j_k;
            }
        }
        ans / sum
    };

    if neg && n % 2 == 1 { -result } else { result }
}

pub fn bessel_y0(x: f64) -> f64 {
    // Y_0 is not real for x < 0 (SciPy `y0(-1)` is NaN). x == 0 stays the
    // singularity. The old `x <= 0` branch returned -inf for both.
    if x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x < 8.0 {
        let y = x * x;
        // Rational fit plus the log singular term (a previous revision used
        // sin()/2/(pi*x) here — an unrelated formula entirely).
        let mut num = 228.4622733;
        for c in [
            -86327.92757,
            10879881.29,
            -512359803.6,
            7062834065.0,
            -2957821389.0,
        ] {
            num = num * y + c;
        }
        let mut den = 1.0;
        for c in [
            226.1030244,
            47447.26470,
            7189466.438,
            745249964.8,
            40076544269.0,
        ] {
            den = den * y + c;
        }
        num / den + std::f64::consts::FRAC_2_PI * bessel_j0(x) * x.ln()
    } else {
        let z = 8.0 / x;
        let y = z * z;
        let xx = x - 0.785398164;
        let p = 1.0
            + y * (-0.1098628627e-2
                + y * (0.2734510407e-4 + y * (-0.2073370639e-5 + y * 0.2093887211e-6)));
        let q = -0.1562499995e-1
            + y * (0.1430488765e-3
                + y * (-0.6911147651e-5 + y * (0.7621095161e-6 + y * -0.934945152e-7)));
        (std::f64::consts::FRAC_2_PI / x).sqrt() * (xx.sin() * p + z * xx.cos() * q)
    }
}

pub fn bessel_y1(x: f64) -> f64 {
    // Same domain as [`bessel_y0`]: NaN for x < 0, -inf at the x == 0 pole.
    if x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x < 8.0 {
        let y = x * x;
        // Direct evaluation with explicit tables (clearest & verified):
        // Canonical NR table (exponents matter — a previous transcription
        // inflated several entries by 10^3..10^6):
        let r = [
            -4.900604943e12,
            1.275274390e12,
            -5.153438139e10,
            7.349264551e8,
            -4.237922726e6,
            8.511937935e3,
        ];
        let sv = [
            2.499580570e13,
            4.244419664e11,
            3.733650367e9,
            2.245904002e7,
            1.020426050e5,
            3.549632885e2,
            1.0,
        ];
        let mut n_val = r[5];
        for i in (0..5).rev() {
            n_val = n_val * y + r[i];
        }
        let mut d_val = sv[6];
        for i in (0..6).rev() {
            d_val = d_val * y + sv[i];
        }
        x * (n_val / d_val) + std::f64::consts::FRAC_2_PI * (bessel_j1(x) * x.ln() - 1.0 / x)
    } else {
        let z = 8.0 / x;
        let y = z * z;
        let xx = x - 2.356194491;
        let p = 1.0
            + y * (0.183105e-2
                + y * (-0.3516396496e-4 + y * (0.2457520174e-5 + y * -0.240337019e-6)));
        let q = 0.04687499995
            + y * (-0.2002690873e-3
                + y * (0.8449199096e-5 + y * (-0.88228987e-6 + y * 0.105787412e-6)));
        (std::f64::consts::FRAC_2_PI / x).sqrt() * (xx.sin() * p + z * xx.cos() * q)
    }
}

pub fn bessel_yn(n: i32, x: f64) -> f64 {
    if n == 0 {
        return bessel_y0(x);
    }
    if n == 1 {
        return bessel_y1(x);
    }
    if n < 0 {
        return (-1.0_f64).powi(-n) * bessel_yn(-n, x);
    }

    // Y satisfies the same recurrence as J but MUST be seeded with Y0/Y1;
    // a previous revision seeded with J0/J1, propagating J-values.
    let mut bjm = bessel_y0(x);
    let mut by = bessel_y1(x);

    for j in 1..n {
        // Y_n only falls from here on; the next step would be inf - inf.
        if by == f64::NEG_INFINITY {
            break;
        }
        let byp = 2.0 * j as f64 / x * by - bjm;
        bjm = by;
        by = byp;
    }

    by
}

/// Modified Bessel function of the first kind, order zero, `I_0(x)`.
///
/// Even in `x` (`I_0(-x) = I_0(x)`), so both branches use `|x|`. `NaN` in
/// gives `NaN` out; `+-inf` gives `NaN` (matching `scipy.special.i0`), and
/// `I_0` overflows to `+inf` past `x ~ 709.78`, the same boundary SciPy has.
///
/// **Both branches were the Numerical Recipes polynomial fits, and their
/// accuracy was the fit's, not the arithmetic's.** Measured against
/// `mpmath.besseli(0, x)` at 50 digits, the old code was 4.73e-07 relative at
/// `x = 100`, 2.96e-07 at `x = 50` and 2.34e-07 at `x = 400` — five times the
/// `1e-7` relative bound `parity/parity_special.py` states for this function.
/// The harness never saw it because `bessel_grid()` stops at `x = 9`, where the
/// error is still 3.1e-08. The consequence reached the caller: cv-signal's
/// Kaiser window divides two `I_0` values, so `kaiser_window(5, 100.0)` came
/// back with edges 4.73e-07 off SciPy's (`9.313144427956708e-43` against
/// `9.313140024446352e-43`) where the reference is exact.
///
/// Both are now evaluated from their definitions rather than from a fit:
///
/// * `|x| < 18`: the power series `sum_k (x^2/4)^k / (k!)^2`, whose terms
///   decrease from the first one there, so the truncation is at round-off.
/// * `|x| >= 18`: the asymptotic series `e^x/sqrt(2*pi*x) * sum_k a_k/x^k`
///   with `a_k = ((2k-1)!!)^2 / (k! 8^k)`, truncated at its smallest term
///   (optimal truncation). At `x = 18` that is the term where the two
///   representations are equally accurate; the crossover was measured, not
///   guessed.
///
/// Measured over `1e-6 .. 709.7` after the change: worst relative error
/// **6.6e-16**, i.e. round-off, against 4.73e-07 before.
pub fn bessel_i0(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 18.0 {
        // I0(x) = sum_{k>=0} (x^2/4)^k / (k!)^2. For |x| < 18 the terms fall
        // by a factor of at least 18^2/4/1 = 81 after the first few, so the
        // 200-term cap is never reached; the series is exact to round-off.
        let z = 0.25 * ax * ax;
        let mut term = 1.0f64;
        let mut sum = 1.0f64;
        let mut k = 1u32;
        while k <= 200 {
            term *= z / (k as f64 * k as f64);
            sum += term;
            if term < 1e-18 * sum.abs() {
                break;
            }
            k += 1;
        }
        sum
    } else {
        // I0(x) ~ e^x / sqrt(2*pi*x) * sum_k a_k / x^k, a_k = ((2k-1)!!)^2 /
        // (k! 8^k). The series diverges eventually, so stop at the smallest
        // term (optimal truncation); a_k/a_{k-1} = (2k-1)^2 / (8k).
        let mut term = 1.0f64;
        let mut sum = 1.0f64;
        let mut k = 1u32;
        while k <= 400 {
            let next = term * ((2 * k - 1) as f64).powi(2) / (8.0 * k as f64 * ax);
            if next.abs() >= term.abs() {
                break;
            }
            sum += next;
            term = next;
            k += 1;
        }
        // `2*pi*x` overflows for x near f64::MAX, turning `sqrt` into inf and
        // the quotient into NaN; dividing by `sqrt(2*pi)` last keeps the
        // overflow where it belongs, in `exp`, so the result is `+inf` exactly
        // as `scipy.special.i0` returns for `i0(f64::MAX)`.
        ax.exp() / ax.sqrt() / (2.0 * PI).sqrt() * sum
    }
}

/// Modified Bessel function of the second kind, order zero, `K_0(x)`.
///
/// `K_0` has a logarithmic singularity at 0 and is defined only for `x > 0`:
/// `k0(0) = +inf`, and `k0` of a negative number or NaN is NaN, as in SciPy.
///
/// Evaluated from its definitions and not from a polynomial fit, to a few units
/// in the last place of `scipy.special.k0`:
///
/// * `x <= 1`: the power series
///   `-(ln(x/2) + gamma) I_0(x) + sum_k H_k (x^2/4)^k / (k!)^2`, whose terms
///   cancel only for larger `x`;
/// * `x > 1`: the trapezoidal rule on `int_0^inf exp(-x cosh t) dt`. For an
///   integrand that is analytic and vanishes at both ends its error falls as
///   `exp(-pi^2 / h)`, so 12 to 22 steps are enough.
///
/// The Abramowitz-Stegun polynomials used before (9.8.5 and 9.8.6) lacked their
/// last terms, which cost up to 1.6e-3 of the value just above `x = 2`.
///
/// ```
/// let k0 = cv_math::special::bessel_k0(2.5);
/// assert!((k0 - 0.062347553200366196).abs() < 1e-16);
/// ```
pub fn bessel_k0(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x <= 1.0 {
        let z = 0.25 * x * x;
        let (mut term, mut harmonic, mut sum) = (1.0, 0.0, 0.0);
        for k in 1..=20 {
            let k = f64::from(k);
            term *= z / (k * k);
            harmonic += 1.0 / k;
            sum += term * harmonic;
        }
        return sum - ((x / 2.0).ln() + std::f64::consts::EULER_GAMMA) * bessel_i0(x);
    }
    let scale = (-x).exp();
    if scale == 0.0 {
        return 0.0;
    }
    // exp(-x cosh t) = exp(-x) exp(-2 x sinh(t/2)^2). The integrand narrows as
    // 1 / sqrt(x), and the step with it.
    let h = (0.7 / x.sqrt()).min(0.2);
    let mut sum = 0.5;
    for k in 1..200 {
        let s = (0.5 * h * f64::from(k)).sinh();
        let term = (-2.0 * x * s * s).exp();
        sum += term;
        if term < 1e-18 {
            break;
        }
    }
    scale * h * sum
}

/// Spherical Bessel j_n.
///
/// Upward recurrence `j_{k+1} = (2k+1)/x * j_k - j_{k-1}` is stable ONLY for
/// `k < x`; for `n > x` the growing `y_k` solution contaminates `j_n` and the
/// result is not merely inaccurate but the WRONG SIGN (e.g. `spherical_jn(20, 1)`
/// came out -1.33e7 instead of 7.54e-26). For `n >= x` the downward (Miller
/// backward) recurrence is used, normalised with whichever of `j_0` and `j_1` is
/// larger: each of them vanishes somewhere, but never both at once.
pub fn spherical_jn(n: i32, x: f64) -> f64 {
    if n < 0 || !x.is_finite() {
        return f64::NAN;
    }
    if x.abs() < 1e-10 {
        return match n {
            0 => 1.0,
            _ => 0.0,
        };
    }
    // `j_n` is an (n+1)-order function, so its parity in `x` is that of the
    // order: `j_n(-x) = (-1)^n j_n(x)`. Negating unconditionally - which every
    // branch below used to do - gives the right answer for odd `n` and the wrong
    // one for even `n`. Measured at x = 1, where `j_n(-1)/j_n(1)` must be +1 for
    // even n and -1 for odd n:
    //
    //     n =  1: -1  correct      n =  2: -1  should be +1
    //     n =  3: -1  correct      n = 10: -1  should be +1
    //                              n = 20: -1  should be +1
    let sign = if x.is_sign_negative() && n % 2 != 0 {
        -1.0
    } else {
        1.0
    };
    let x = x.abs();
    if n == 0 {
        return x.sin() / x;
    }
    if n == 1 {
        return (x.sin() / (x * x) - x.cos() / x) * sign;
    }
    if f64::from(n) < x {
        // Upward recurrence is stable for n < x.
        let mut bjm = x.sin() / x;
        let mut bj = x.sin() / (x * x) - x.cos() / x;
        for k in 1..n {
            let bjp = (2.0 * f64::from(k) + 1.0) / x * bj - bjm;
            bjm = bj;
            bj = bjp;
        }
        return bj * sign;
    }

    // Miller's backward algorithm, applied directly to the spherical recurrence
    // j_{k-1} = (2k+1)/x * j_k - j_{k+1}. As in bessel_jn, after each update
    // `j_k` holds j_{k-1} — tag/normalize with that shifted index. The two
    // normalization anchors are captured at the LAST values the sweep produces
    // for j_0 and j_1, not the first: with `top` far larger than n the
    // start-vector contributions are cancelled to working precision many orders
    // before the sweep reaches low order, so an earlier value still carries
    // them.
    let nf = n as f64;
    let acc = 40.0_f64;
    let top = n + (acc * nf.sqrt()).ceil() as i32 + 8;
    let mut j_kp1 = 0.0_f64; // j_{top+1}
    let mut j_k = 1e-300_f64; // j_top (arbitrary seed)
    let mut ans = 0.0_f64;
    let mut j0_miller = 0.0_f64;
    let mut j1_miller = 0.0_f64;
    for k in (1..=top).rev() {
        // before update: j_k holds j_k, j_kp1 holds j_{k+1}
        let j_km1 = (2.0 * f64::from(k) + 1.0) / x * j_k - j_kp1; // j_{k-1}
        j_kp1 = j_k;
        j_k = j_km1;
        let idx = k - 1;

        if j_k.abs() > 1e100 {
            j_k *= 1e-100;
            j_kp1 *= 1e-100;
            ans *= 1e-100;
            j0_miller *= 1e-100;
            j1_miller *= 1e-100;
        }

        if idx == n {
            ans = j_k;
        }
        if idx == 0 {
            j0_miller = j_k;
        }
        if idx == 1 {
            j1_miller = j_k;
        }
    }
    // Normalise against the exactly evaluable j_0 or j_1 rather than with the
    // `1 = j_0 + 2*sum(j_2m)` series: the Miller RATIOS are stable, but that
    // series has to be summed to n significant digits before it reaches 1,
    // which throws away the accuracy the Miller step bought — measured 0.8%
    // error for n = 5, x = 0.5 in exact arithmetic.
    let j0_exact = x.sin() / x;
    let j1_exact = x.sin() / (x * x) - x.cos() / x;
    // The larger one: at a multiple of pi, j_0 is rounding noise, and so was
    // every result scaled by it.
    let (exact_anchor, miller_anchor) = if j0_exact.abs() >= j1_exact.abs() {
        (j0_exact, j0_miller)
    } else {
        (j1_exact, j1_miller)
    };
    ans * (exact_anchor / miller_anchor) * sign
}

/// Spherical Neumann y_n via upward recurrence from y0, y1; `-inf` at `x = 0`
/// and where the value is out of range, NaN for a negative `x`.
pub fn spherical_yn(n: i32, x: f64) -> f64 {
    if n < 0 || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    match n {
        0 => return -x.cos() / x,
        1 => return -x.cos() / (x * x) - x.sin() / x,
        _ => {}
    }
    let mut bjm = -x.cos() / x;
    let mut by = -x.cos() / (x * x) - x.sin() / x;
    for k in 1..n {
        if by == f64::NEG_INFINITY {
            break;
        }
        let byp = (2.0 * f64::from(k) + 1.0) / x * by - bjm;
        bjm = by;
        by = byp;
    }
    by
}

/// `E_1(x)` — the exponential integral `E_1(x) = int_x^inf exp(-t)/t dt` — by
/// its alternating Maclaurin expansion
/// `E_1(x) = -gamma - ln(x) + sum_{k>=1} (-1)^(k+1) x^k / (k k!)`.
///
/// This is the **only** representation of `E_n` that carries the logarithmic
/// term. The continued fraction alone returns `exp(-x)/(x+n-1)`, whose `x -> 0`
/// limit is `1/(n-1)`; that is the correct limit of `E_n` for `n >= 2` but it is
/// **wrong by a factor of order `ln(1/x)` for `n = 1`**, because `E_1` diverges
/// logarithmically as `x -> 0` while `1/(n-1)` does not. Measured against
/// `scipy.special.expn`, the continued fraction alone gave
/// `expn(1, 1e-8) = 6.7948` where the true value is `17.8435` — a **62%
/// error**, and one that *shrinks* as `x` grows, so it hides in any test that
/// does not probe the small-`x` end.
fn exp1_series(x: f64) -> f64 {
    const EULER_GAMMA: f64 = std::f64::consts::EULER_GAMMA;
    let mut sum = -EULER_GAMMA - x.ln();
    let mut term = 1.0_f64; // (-x)^k / k!, seeded at k = 0
    for k in 1..500 {
        term *= -x / k as f64;
        // The k-th addend is -(-x)^k / (k k!): the leading minus turns the
        // alternating (-x)^k into the (-1)^(k+1) x^k of the series.
        let addend = -term / k as f64;
        sum += addend;
        if addend.abs() <= f64::EPSILON * sum.abs() {
            break;
        }
    }
    sum
}

/// Generalised exponential integral
/// `E_n(x) = int_1^inf exp(-x t) / t^n dt`.
///
/// For `x <= 2` this is built from [`exp1_series`] and the exact upward
/// recurrence `E_{k+1}(x) = (exp(-x) - x E_k(x)) / k`, which propagates the
/// logarithmic term correctly and is stable in this direction. For `x > 2` the
/// modified-Lentz continued fraction (A&S 5.1.22, Numerical Recipes `expint`)
/// takes over; measured against SciPy it is relatively accurate to <= 1.5e-14
/// over the whole region and converges in at most ~180 steps at the `x = 2`
/// end. A previous revision summed an unrelated power series.
pub fn expn(n: i32, x: f64) -> f64 {
    if n < 0 || x < 0.0 {
        return f64::NAN;
    }
    if n == 0 {
        return (-x).exp() / x;
    }
    if x == 0.0 {
        return 1.0 / f64::from(n - 1);
    }

    // Below this crossover the series-and-recurrence path is the more accurate
    // of the two; above it the continued fraction is. Measured crossover.
    const CROSSOVER: f64 = 2.0;

    if x <= CROSSOVER {
        let ex = (-x).exp();
        let mut e = exp1_series(x);
        for k in 1..n {
            e = (ex - x * e) / k as f64;
        }
        return e;
    }

    const MAXIT: usize = 100_000;
    const EPS: f64 = 1e-17;
    const FPMIN: f64 = 1e-300;

    let b_init = x + f64::from(n);
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b_init;
    let mut h = d;

    for i in 1..=MAXIT {
        let an = -(i as f64) * ((n - 1) as f64 + i as f64);
        let b = b_init + 2.0 * i as f64;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }

    h * (-x).exp()
}

/// Exponential integral `Ei(x) = -int_{-x}^inf exp(-t)/t dt`, the principal
/// value for `x > 0`; `-inf` at 0.
///
/// ```
/// // scipy.special.expi(10.5)
/// let ei = cv_math::special::expi(10.5);
/// assert!((ei / 3883.737465326969 - 1.0).abs() < 1e-14);
/// ```
pub fn expi(x: f64) -> f64 {
    if x < 0.0 {
        // Ei is not odd: Ei(-x) = -E1(x) = -expn(1, x).
        return -expn(1, -x);
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }

    if x == f64::INFINITY {
        return x;
    }

    // Every term of the power series is positive, so it is good for any x and
    // only gets longer. The asymptotic series has its smallest term near
    // k = x, of the size exp(-x): 4e-4 at x = 10, where it used to take over,
    // and below rounding from 40 on.
    if x <= 40.0 {
        // Series: Ei(x) = gamma + ln(x) + sum_{k>=1} x^k/(k*k!)
        // A previous revision dropped the ln(x) term and alternated signs.
        let mut sum = std::f64::consts::EULER_GAMMA + x.ln();
        let mut term = 1.0;
        for k in 1..500u32 {
            term *= x / f64::from(k);
            let add = term / f64::from(k);
            sum += add;
            if add.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        sum
    } else {
        // Asymptotic: e^x/x * sum k!/x^k, truncated at the smallest term.
        // The old branch used e^{-x} and overwrote the accumulator.
        let mut acc = 1.0;
        let mut t = 1.0;
        let mut k: u32 = 1;
        loop {
            let next = t * f64::from(k) / x;
            if next.abs() >= t.abs() || k > 200 {
                break;
            }
            acc += next;
            t = next;
            k += 1;
        }
        // Two factors, since exp(x) overflows before exp(x) / x does.
        let half = (0.5 * x).exp();
        half / x * acc * half
    }
}

#[cfg(test)]
mod numeric_reference_tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * b.abs().max(1.0)
    }

    #[test]
    fn test_gamma_reference_values() {
        // Reference values from scipy.special.gamma
        assert!(close(gamma(0.5), 1.7724538509055159, 1e-12));
        assert!(close(gamma(1.0), 1.0, 1e-14));
        assert!(close(gamma(2.0), 1.0, 1e-13));
        assert!(close(gamma(5.0), 24.0, 1e-12));
        assert!(close(gamma(10.0), 362880.0, 1e-11));
    }

    #[test]
    fn test_log_gamma_reference_values() {
        // scipy.special.gammaln
        assert!(close(log_gamma(0.5), 0.572_364_942_924_700_1, 1e-12));
        assert!(close(log_gamma(1.0), 0.0, 1e-14));
        assert!(close(log_gamma(3.0), std::f64::consts::LN_2, 1e-12));
        assert!(close(log_gamma(10.0), 12.801827480081469, 1e-12));
    }

    #[test]
    fn test_factorial_large() {
        // Regression: broken gamma made factorial(20) = 41.10
        assert!(close(factorial(20), 2_432_902_008_176_640_000.0, 1e-8));
        assert!(factorial(171).is_infinite(), "171! overflows f64");
    }

    #[test]
    fn test_erfi_reference_values() {
        // scipy.special.erfi
        assert!(close(erfi(0.5), 0.614_952_094_696_511, 1e-9));
        assert!(close(erfi(2.0), 18.5648024146958, 1e-9));
        assert!(close(erfi(5.0), 8.29827388756904e9, 1e-9));
    }

    #[test]
    fn test_bessel_jn_reference_values() {
        // scipy.special.jv
        assert!(close(bessel_jn(2, 1.0), 0.11490348493190048, 1e-9));
        assert!(close(bessel_jn(2, 5.0), 0.04656511627775229, 1e-7));
        assert!(close(bessel_jn(5, 2.0), 0.007_039_629_755_871_686, 1e-9));
        assert!(close(bessel_jn(10, 15.0), -0.090_071_811_047_659_03, 1e-9));
    }

    #[test]
    fn test_bessel_yn_reference_values() {
        // scipy.special.yv — regression: seeded with J instead of Y
        assert!(close(bessel_yn(2, 1.0), -1.6506826068162554, 1e-7));
        assert!(close(bessel_yn(3, 1.0), -5.821_517_605_969_651, 1e-7));
    }

    #[test]
    fn test_spherical_bessel_reference_values() {
        // scipy.special.spherical_jn / spherical_yn — regression: previously
        // aliased to ordinary Bessel functions.
        assert!(close(spherical_jn(0, 1.0), 0.841_470_984_807_896_5, 1e-12));
        assert!(close(spherical_jn(1, 1.0), 0.30116867893975674, 1e-12));
        assert!(close(spherical_yn(0, 1.0), -0.540_302_305_868_139_8, 1e-12));
        assert!(close(spherical_yn(1, 1.0), -1.3817732906760399, 1e-12));
    }

    #[test]
    fn test_expn_reference_values() {
        // scipy.special.expn — regression: computed an unrelated series.
        assert!(close(expn(1, 1.0), 0.21938393439552027, 1e-9));
        assert!(close(expn(2, 1.0), 0.14849550677592205, 1e-9));
        assert!(close(expn(3, 0.5), 0.22160436418326517, 1e-9));
        assert!(close(expn(4, 12.0), 3.89586007095526e-7, 1e-6));
        assert!(close(expn(3, 25.0), 4.97790974813523e-13, 1e-6));
    }

    #[test]
    fn test_expi_reference_values() {
        // scipy.special.expi — regression: dropped ln(x), alternated signs,
        // and used e^{-x} in the asymptotic branch.
        assert!(close(expi(1.0), 1.8951178163559368, 1e-9));
        assert!(close(expi(5.0), 40.18527535580318, 1e-9));
        assert!(close(expi(20.0), 25615652.664056595, 1e-7));
        assert_eq!(expi(0.0), f64::NEG_INFINITY);
    }

    #[test]
    fn test_bessel_i0_k0_reference_values() {
        // scipy.special.i0 / k0 — regressions: I0 large-x used the wrong
        // leading constant (~3x too small) and K0 had an extra factor of x.
        // Tolerances reflect the Numerical-Recipes fits' intrinsic accuracy
        // (still far tighter than the ~3x errors being guarded against).
        assert!(close(bessel_i0(5.0), 27.239871823604442, 1e-6));
        assert!(close(bessel_k0(1.0), 0.42102443824070834, 1e-6));
        assert!(close(bessel_k0(3.0), 0.034_739_504_386_279_3, 1e-4));
    }

    #[test]
    fn test_expi_negative_reference_values() {
        // scipy.special.expi — regression: negative branch treated Ei as odd.
        assert!(close(expi(-1.0), -0.21938393439552027, 1e-9));
        assert!(close(expi(-5.0), -0.0011482955912753269, 1e-9));
    }

    #[test]
    fn test_gamma_negative_reference_values() {
        // scipy.special.gamma(-1.5) — regression: log_gamma early-returned
        // +inf for all x <= 0, so gamma(-1.5) was +inf.
        assert!(close(gamma(-1.5), 2.363271801207355, 1e-9));
        // Non-positive integers remain poles.
        assert!(gamma(-2.0).is_infinite());
        assert!(gamma(0.0).is_infinite());
    }
}
#[cfg(test)]
mod bessel_debug {
    use super::*;
    #[test]
    fn probe() {
        eprintln!("jn(2,1)={}", bessel_jn(2, 1.0));
        eprintln!("jn(2,5)={}", bessel_jn(2, 5.0));
        eprintln!("j0(5)={} j1(5)={}", bessel_j0(5.0), bessel_j1(5.0));
        eprintln!("yn(2,1)={}", bessel_yn(2, 1.0));
        eprintln!("y0(1)={} y1(1)={}", bessel_y0(1.0), bessel_y1(1.0));
    }
}
