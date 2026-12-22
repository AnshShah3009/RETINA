//! `cwt` against the sum that defines it, evaluated term by term. The wavelet
//! table inside `cwt` must not change a single bit of the result.

use cv_signal::signal::{CwtWavelet, cwt};
use std::f64::consts::PI;

#[test]
fn cwt_equals_the_direct_sum_to_the_bit() {
    let morlet = |x: f64| (-0.5 * x * x).exp() * (5.0 * x).cos();
    let ricker = |x: f64| {
        let x2 = x * x;
        (2.0 / (3.0_f64.sqrt() * PI.powf(0.25))) * (1.0 - x2) * (-0.5 * x2).exp()
    };
    let scales = [0.5, 1.0, 3.7, 40.0];
    for n in [0, 1, 2, 65] {
        let signal: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin() + 0.2).collect();
        let check = |wavelet: CwtWavelet, psi: &dyn Fn(f64) -> f64| {
            let got = cwt(&signal, &scales, wavelet);
            assert_eq!(got.len(), scales.len());
            for (row, &scale) in got.iter().zip(&scales) {
                assert_eq!(row.len(), n);
                for (t, g) in row.iter().enumerate() {
                    let mut sum = 0.0;
                    for (k, &s) in signal.iter().enumerate() {
                        sum += s * psi((k as f64 - t as f64) / scale);
                    }
                    let want: f64 = sum / scale.sqrt();
                    assert_eq!(
                        g.to_bits(),
                        want.to_bits(),
                        "{wavelet:?}, n = {n}, scale = {scale}, t = {t}: {g} vs {want}"
                    );
                }
            }
        };
        check(CwtWavelet::Morlet, &morlet);
        check(CwtWavelet::MexicanHat, &ricker);
    }
}
