//! Derivatives by central differences for functions whose scale is not known.

use nalgebra::DVector;

/// The usual step, for a value of about 1.
pub(crate) const STEP: f64 = 1e-5;
/// By how much a step is shortened while the derivative still changes, and how often.
const SHORTER: f64 = 1e-2;
const TRIES: usize = 6;
/// Relative change below which two steps are said to agree.
const AGREE: f64 = 1e-2;

fn central(f: &mut impl FnMut(f64) -> DVector<f64>, step: f64) -> DVector<f64> {
    (f(step) - f(-step)) / (2.0 * step)
}

/// Derivative at 0 of `f`, a function of the change of a value of size `size`.
///
/// [`STEP`] is right unless the value lives on a much smaller scale, such as a length of a
/// micrometre in metres. A value that is small beside the step gives reason to suspect
/// that, but may as well be a zero on a scale of 1, where a tiny step would drown in the
/// rounding of `f`. So shorter steps are tried, and used only if they agree with each
/// other where the usual one does not. A step that changes nothing at all, unlike the
/// usual one, has drowned if the usual one met a straight line. It has not if that one
/// passed a jump, such as that of an azimuth from -pi to pi.
pub(crate) fn derivative(mut f: impl FnMut(f64) -> DVector<f64>, size: f64) -> DVector<f64> {
    let first = central(&mut f, STEP);
    if size >= 1e3 * STEP {
        return first;
    }
    let mut step = STEP;
    let mut current = first.clone();
    let mut best = (AGREE, first);
    for _ in 0..TRIES {
        step *= SHORTER;
        let next = central(&mut f, step);
        let vanished = current.amax() > 0.0 && next.iter().all(|&v| v == 0.0);
        if vanished && is_straight(&mut f) {
            break;
        }
        let change = relative_change(&current, &next);
        if change < best.0 {
            best = (change, current);
        }
        // Good enough, or the rounding has taken over.
        if best.0 < 1e-7 || (best.0 < AGREE && change > best.0) {
            break;
        }
        current = next;
    }
    best.1
}

/// Whether [`STEP`] up and down change `f` by about the same amount in turn.
fn is_straight(f: &mut impl FnMut(f64) -> DVector<f64>) -> bool {
    let (below, here, above) = (f(-STEP), f(0.0), f(STEP));
    let bend = &above + &below - 2.0 * here;
    bend.iter().all(|v| v.is_finite()) && bend.amax() < 0.5 * (above - below).amax()
}

fn relative_change(a: &DVector<f64>, b: &DVector<f64>) -> f64 {
    if !a.iter().chain(b.iter()).all(|v| v.is_finite()) {
        return f64::INFINITY;
    }
    let largest = a.amax().max(b.amax());
    if largest == 0.0 {
        return 0.0;
    }
    (a - b).amax() / largest
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slope(f: impl Fn(f64) -> f64, x: f64) -> f64 {
        derivative(|d| DVector::from_element(1, f(x + d)), x.abs())[0]
    }

    #[test]
    fn finds_the_scale_of_the_function() {
        for scale in [1.0, 1e-4, 1e-7, 1e-10] {
            // The slope of atan(x / s) at x = s is 1 / (2 s).
            let got = slope(|x| (x / scale).atan(), scale) * scale;
            assert!((got - 0.5).abs() < 1e-6, "scale {scale:e}: {got}");
        }
    }

    #[test]
    fn a_small_value_on_a_large_scale_keeps_the_usual_step() {
        for x in [0.0, 1e-17, 1e-12, 1e-7, 1e-3] {
            let got = slope(|x| (x + 1.0).exp() - 1.0, x);
            assert!(
                (got / (x + 1.0).exp() - 1.0).abs() < 1e-9,
                "at {x:e}: {got}"
            );
            assert_eq!(slope(|_| 0.7, x), 0.0);
        }
    }

    /// The shorter steps round to no change at all. Two such zeros agree, but they do not
    /// speak against the usual step. `2.1e7` is the distance to a satellite in metres, and
    /// `1.7e9` a time in seconds, where the second step is lost already.
    #[test]
    fn steps_lost_in_the_rounding_are_not_used() {
        for offset in [1e5, 1e6, 5e6, 2.1e7, 1e8, 1.7e9] {
            let got = slope(|x| (offset + x) - offset, 0.0);
            let rounding = f64::EPSILON * offset / STEP;
            assert!((got - 1.0).abs() <= rounding, "offset {offset:e}: {got}");
        }
    }

    /// The usual step changes the azimuth of a point on the x axis from 0 to pi, the
    /// shorter ones do not change it at all. Its slope along the axis is 0.
    #[test]
    fn a_jump_within_the_usual_step_is_not_a_slope() {
        for x in [2e-6, 2e-8, 2e-10] {
            assert_eq!(slope(|x| 0f64.atan2(x), x), 0.0, "at {x:e}");
        }
    }

    #[test]
    fn a_step_out_of_the_domain_is_shortened() {
        // ln is not defined at x - STEP.
        let got = slope(f64::ln, 1e-6) * 1e-6;
        assert!((got - 1.0).abs() < 1e-6, "{got}");
    }
}
