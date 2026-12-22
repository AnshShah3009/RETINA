//! Signal processing functions (scipy.signal equivalents).
//!
//! Provides window functions, digital filter design, spectral analysis,
//! convolution/correlation, peak finding, and resampling.

use crate::fft::{fft, ifft};
use cv_math::special::bessel_i0;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use std::f64::consts::PI;

// ---------------------------------------------------------------------------
// Window Functions
// ---------------------------------------------------------------------------

/// Hann (raised cosine) window of length `n`.
pub fn hann_window(n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / (n - 1) as f64).cos()))
        .collect()
}

/// Hamming window of length `n`.
pub fn hamming_window(n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    (0..n)
        .map(|i| 0.54 - 0.46 * (2.0 * PI * i as f64 / (n - 1) as f64).cos())
        .collect()
}

/// Blackman window of length `n`.
pub fn blackman_window(n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    let nm1 = (n - 1) as f64;
    (0..n)
        .map(|i| {
            let x = i as f64 / nm1;
            0.42 - 0.5 * (2.0 * PI * x).cos() + 0.08 * (4.0 * PI * x).cos()
        })
        .collect()
}

/// Kaiser window of length `n` with shape parameter `beta`.
///
/// Uses the modified Bessel function I0 from `cv_math::special::bessel_i0`.
pub fn kaiser_window(n: usize, beta: f64) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    let denom = bessel_i0(beta);
    let nm1 = (n - 1) as f64;
    (0..n)
        .map(|i| {
            let alpha = 2.0 * i as f64 / nm1 - 1.0;
            bessel_i0(beta * (1.0 - alpha * alpha).max(0.0).sqrt()) / denom
        })
        .collect()
}

/// Bartlett (triangular) window of length `n`.
pub fn bartlett_window(n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    let nm1 = (n - 1) as f64;
    (0..n)
        .map(|i| 1.0 - (2.0 * i as f64 / nm1 - 1.0).abs())
        .collect()
}

// ---------------------------------------------------------------------------
// Digital Filters
// ---------------------------------------------------------------------------

/// Apply an IIR filter (single pass, causal) using Direct Form II transposed.
///
/// `b` are the numerator (feedforward) coefficients,
/// `a` are the denominator (feedback) coefficients.
/// `a[0]` is used to normalise; typically `a[0] == 1.0`.
pub fn lfilter(b: &[f64], a: &[f64], x: &[f64]) -> Vec<f64> {
    assert!(!a.is_empty() && a[0] != 0.0, "a[0] must be nonzero");
    assert!(!b.is_empty(), "b must be non-empty");

    let order = b.len().max(a.len());
    let mut z = vec![0.0; order]; // delay line
    lfilter_state(b, a, x, &mut z)
}

/// `lfilter` with an explicit delay-line state (length `max(b.len(), a.len())`).
///
/// The state is advanced in place, so the caller can chain passes.
fn lfilter_state(b: &[f64], a: &[f64], x: &[f64], z: &mut [f64]) -> Vec<f64> {
    let a0 = a[0];
    let order = b.len().max(a.len());

    let mut y = Vec::with_capacity(x.len());
    for &xi in x {
        let yi = b[0] / a0 * xi + z[0];
        y.push(yi);

        for j in 0..order - 1 {
            let bj1 = if j + 1 < b.len() { b[j + 1] } else { 0.0 };
            let aj1 = if j + 1 < a.len() { a[j + 1] } else { 0.0 };
            let zn = if j + 1 < order - 1 { z[j + 1] } else { 0.0 };
            z[j] = bj1 / a0 * xi - aj1 / a0 * yi + zn;
        }
    }
    y
}

/// Delay-line state that puts the filter in the steady state of a *constant*
/// input, i.e. the fixed point `zi = A*zi + B` of the transposed direct form II
/// (scipy's `lfilter_zi`, MATLAB's `filtic`).
///
/// For a held unit input the output settles at `y_ss = sum(b) / sum(a)` and the
/// state can be accumulated backwards in closed form:
/// `zi[i] = sum_{j > i} (b[j] - a[j] * y_ss) / a[0]`.
///
/// Starting a pass from this instead of from zeros removes the start-up
/// transient: a normalised lowpass applied to a constant must return that
/// constant, not a ringing edge.
fn lfilter_zi(b: &[f64], a: &[f64]) -> Vec<f64> {
    assert!(!a.is_empty() && a[0] != 0.0, "a[0] must be nonzero");
    assert!(!b.is_empty(), "b must be non-empty");

    let a0 = a[0];
    let order = b.len().max(a.len());
    let coeff = |c: &[f64], i: usize| if i < c.len() { c[i] / a0 } else { 0.0 };

    let num: f64 = (0..order).map(|i| coeff(b, i)).sum();
    let den: f64 = (0..order).map(|i| coeff(a, i)).sum();
    let y_ss = if den == 0.0 { 0.0 } else { num / den };

    let mut zi = vec![0.0; order];
    let mut acc = 0.0;
    for i in (0..order.saturating_sub(1)).rev() {
        acc += coeff(b, i + 1) - coeff(a, i + 1) * y_ss;
        zi[i] = acc;
    }
    zi
}

/// Zero-phase IIR filtering (forward + reverse pass).
///
/// The signal is padded with reflected edges to reduce transient artifacts, and
/// each pass starts from the steady state of the sample it starts on
/// (`lfilter_zi` scaled by `x[0]` forward and by the forward pass's last output
/// backwards), so a constant input comes out unchanged. Without that
/// initialisation the forward pass's transient was mirrored by the reverse pass
/// and survived inside the *unpadded* region: on 300 samples of the constant
/// 3.25 with `butter(4, 50, 1000)` the output reached 3.6113 at index 297
/// (deviation 3.613e-1), 3.1689 at index 288 and 3.1846 at index 5; for a
/// 10-sample constant the error reached 9.9976e-1 (the last sample came back as
/// 0.00077 instead of 3.25).
pub fn filtfilt(b: &[f64], a: &[f64], x: &[f64]) -> Vec<f64> {
    if x.is_empty() {
        return Vec::new();
    }
    let zi = lfilter_zi(b, a);
    let nfilt = b.len().max(a.len());
    let pad_len = 3 * nfilt;

    // Reflect-pad the signal at both ends
    let n = x.len();
    if n <= pad_len {
        // Signal too short for padding; just do forward+reverse without padding
        let mut z: Vec<f64> = zi.iter().map(|v| v * x[0]).collect();
        let fwd = lfilter_state(b, a, x, &mut z);
        let mut rev: Vec<f64> = fwd.into_iter().rev().collect();
        let mut z2: Vec<f64> = zi.iter().map(|v| v * rev[0]).collect();
        rev = lfilter_state(b, a, &rev, &mut z2);
        rev.reverse();
        return rev;
    }

    let mut padded = Vec::with_capacity(n + 2 * pad_len);
    // Left reflection: x[pad_len], x[pad_len-1], ..., x[1]  reflected about x[0]
    for i in (1..=pad_len).rev() {
        padded.push(2.0 * x[0] - x[i]);
    }
    padded.extend_from_slice(x);
    // Right reflection
    for i in 1..=pad_len {
        padded.push(2.0 * x[n - 1] - x[n - 1 - i]);
    }

    // Forward pass, started in the steady state of the first padded sample.
    let mut z: Vec<f64> = zi.iter().map(|v| v * padded[0]).collect();
    let fwd = lfilter_state(b, a, &padded, &mut z);
    // Reverse pass, started in the steady state of the last forward output.
    let mut rev: Vec<f64> = fwd.into_iter().rev().collect();
    let mut z2: Vec<f64> = zi.iter().map(|v| v * rev[0]).collect();
    rev = lfilter_state(b, a, &rev, &mut z2);
    rev.reverse();

    // Trim padding
    rev[pad_len..pad_len + n].to_vec()
}

/// Design Butterworth lowpass filter coefficients.
///
/// Returns `(b, a)` digital transfer function coefficients.
/// `cutoff` is the cutoff frequency in Hz, `sample_rate` in Hz.
pub fn butter(order: usize, cutoff: f64, sample_rate: f64) -> (Vec<f64>, Vec<f64>) {
    assert!(order > 0, "order must be >= 1");
    assert!(
        cutoff > 0.0 && cutoff < sample_rate / 2.0,
        "cutoff must be in (0, Nyquist)"
    );

    // Pre-warp
    let wc = (PI * cutoff / sample_rate).tan();

    // Analog Butterworth poles (left half-plane)
    let n = order;
    let mut poles: Vec<Complex<f64>> = Vec::with_capacity(n);
    for k in 0..n {
        let theta = PI * (2 * k + n + 1) as f64 / (2 * n) as f64;
        poles.push(Complex::new(wc * theta.cos(), wc * theta.sin()));
    }

    // Bilinear transform: s = 2*(z-1)/(z+1)  =>  z = (1 + s/2) / (1 - s/2)
    let digital_poles: Vec<Complex<f64>> = poles
        .iter()
        .map(|&p| (Complex::new(1.0, 0.0) + p) / (Complex::new(1.0, 0.0) - p))
        .collect();

    // Digital zeros: all at z = -1 for lowpass
    let digital_zeros: Vec<Complex<f64>> = vec![Complex::new(-1.0, 0.0); n];

    // Build polynomials from roots
    let a = poly_from_roots(&digital_poles);
    let b_raw = poly_from_roots(&digital_zeros);

    // Normalise gain at DC (z = 1)
    let gain_a: f64 = a.iter().sum();
    let gain_b: f64 = b_raw.iter().sum();
    let gain = gain_a / gain_b;

    let b: Vec<f64> = b_raw.iter().map(|&c| c * gain).collect();
    (b, a)
}

/// Design Butterworth highpass filter coefficients.
pub fn butter_highpass(order: usize, cutoff: f64, sample_rate: f64) -> (Vec<f64>, Vec<f64>) {
    assert!(order > 0, "order must be >= 1");
    assert!(
        cutoff > 0.0 && cutoff < sample_rate / 2.0,
        "cutoff must be in (0, Nyquist)"
    );

    // Pre-warp
    let wc = (PI * cutoff / sample_rate).tan();

    let n = order;
    // Analog lowpass prototype poles at unit cutoff, then transform to highpass: s -> wc^2/s
    // Equivalent: analog highpass poles
    let mut poles: Vec<Complex<f64>> = Vec::with_capacity(n);
    for k in 0..n {
        let theta = PI * (2 * k + n + 1) as f64 / (2 * n) as f64;
        let lp_pole = Complex::new(theta.cos(), theta.sin()); // unit Butterworth pole
        // Lowpass to highpass in analog: s -> wc / s  =>  pole_hp = wc / pole_lp
        let hp_pole = Complex::new(wc, 0.0) / lp_pole;
        poles.push(hp_pole);
    }

    // Bilinear transform
    let digital_poles: Vec<Complex<f64>> = poles
        .iter()
        .map(|&p| (Complex::new(1.0, 0.0) + p) / (Complex::new(1.0, 0.0) - p))
        .collect();

    // Digital zeros: all at z = +1 for highpass
    let digital_zeros: Vec<Complex<f64>> = vec![Complex::new(1.0, 0.0); n];

    let a = poly_from_roots(&digital_poles);
    let b_raw = poly_from_roots(&digital_zeros);

    // Normalise gain at Nyquist (z = -1)
    let gain_a: f64 = a
        .iter()
        .enumerate()
        .map(|(i, &c)| c * (-1.0_f64).powi(i as i32))
        .sum();
    let gain_b: f64 = b_raw
        .iter()
        .enumerate()
        .map(|(i, &c)| c * (-1.0_f64).powi(i as i32))
        .sum();
    let gain = gain_a / gain_b;

    let b: Vec<f64> = b_raw.iter().map(|&c| c * gain).collect();
    (b, a)
}

/// Design Butterworth bandpass filter coefficients.
///
/// `low` and `high` are the band edges in Hz.
pub fn butter_bandpass(
    order: usize,
    low: f64,
    high: f64,
    sample_rate: f64,
) -> (Vec<f64>, Vec<f64>) {
    assert!(order > 0, "order must be >= 1");
    assert!(low > 0.0 && high > low && high < sample_rate / 2.0);

    // Pre-warp both edges
    let wl = (PI * low / sample_rate).tan();
    let wh = (PI * high / sample_rate).tan();
    let bw = wh - wl;
    let w0 = (wl * wh).sqrt();

    let n = order;
    // Analog lowpass prototype poles
    let mut analog_bp_poles: Vec<Complex<f64>> = Vec::with_capacity(2 * n);
    for k in 0..n {
        let theta = PI * (2 * k + n + 1) as f64 / (2 * n) as f64;
        let lp_pole = Complex::new(theta.cos(), theta.sin());
        // LP to BP transform: s -> (s^2 + w0^2) / (bw * s)
        // Quadratic: s^2 - bw*lp*s + w0^2 = 0
        let half_bw_p = Complex::new(bw, 0.0) * lp_pole * Complex::new(0.5, 0.0);
        let disc = half_bw_p * half_bw_p - Complex::new(w0 * w0, 0.0);
        let sqrt_disc = disc.sqrt();
        analog_bp_poles.push(half_bw_p + sqrt_disc);
        analog_bp_poles.push(half_bw_p - sqrt_disc);
    }

    // Bilinear transform
    let digital_poles: Vec<Complex<f64>> = analog_bp_poles
        .iter()
        .map(|&p| (Complex::new(1.0, 0.0) + p) / (Complex::new(1.0, 0.0) - p))
        .collect();

    // Zeros: n at z=+1, n at z=-1
    let mut digital_zeros: Vec<Complex<f64>> = Vec::with_capacity(2 * n);
    for _ in 0..n {
        digital_zeros.push(Complex::new(1.0, 0.0));
    }
    for _ in 0..n {
        digital_zeros.push(Complex::new(-1.0, 0.0));
    }

    let a = poly_from_roots(&digital_poles);
    let b_raw = poly_from_roots(&digital_zeros);

    // Normalise to unit gain where the analog prototype has it: the
    // geometric centre w0 of the prewarped band, mapped back through the
    // bilinear transform (w = 2 atan(w0)). The arithmetic centre
    // (low + high) / 2 used before is not that point, so every b
    // coefficient was off by a constant factor (b0 0.206585 vs SciPy
    // 0.206572 for order 2, [100, 300] Hz at 1 kHz).
    let w_center = 2.0 * w0.atan();
    let ejw = Complex::new(0.0, w_center).exp();
    let num: Complex<f64> = b_raw
        .iter()
        .enumerate()
        .fold(Complex::new(0.0, 0.0), |acc, (i, &c)| {
            acc + Complex::new(c, 0.0) * ejw.powi(-(i as i32))
        });
    let den: Complex<f64> = a
        .iter()
        .enumerate()
        .fold(Complex::new(0.0, 0.0), |acc, (i, &c)| {
            acc + Complex::new(c, 0.0) * ejw.powi(-(i as i32))
        });
    let gain = (den / num).norm();

    let b: Vec<f64> = b_raw.iter().map(|&c| c * gain).collect();
    (b, a)
}

/// FIR filter design using the windowed-sinc method (Hamming window).
///
/// `numtaps` is the filter length (must be odd for type I),
/// `cutoff` in Hz, `sample_rate` in Hz.
pub fn firwin(numtaps: usize, cutoff: f64, sample_rate: f64) -> Vec<f64> {
    assert!(numtaps > 0, "numtaps must be >= 1");
    assert!(cutoff > 0.0 && cutoff < sample_rate / 2.0);

    let fc = cutoff / sample_rate; // normalised cutoff
    let m = (numtaps - 1) as f64;
    let window = hamming_window(numtaps);

    let mut h: Vec<f64> = (0..numtaps)
        .map(|i| {
            let n = i as f64 - m / 2.0;
            if n.abs() < 1e-12 {
                2.0 * fc
            } else {
                (2.0 * PI * fc * n).sin() / (PI * n)
            }
        })
        .collect();

    // Apply window
    for (hi, wi) in h.iter_mut().zip(window.iter()) {
        *hi *= wi;
    }

    // Normalise to unit DC gain
    let sum: f64 = h.iter().sum();
    if sum.abs() > 1e-15 {
        for hi in &mut h {
            *hi /= sum;
        }
    }

    h
}

// Helper: build real polynomial coefficients from complex roots.
// Returns coefficients [1, c1, c2, ...] of (z - r0)(z - r1)...
fn poly_from_roots(roots: &[Complex<f64>]) -> Vec<f64> {
    let n = roots.len();
    let mut coeffs: Vec<Complex<f64>> = vec![Complex::new(0.0, 0.0); n + 1];
    coeffs[0] = Complex::new(1.0, 0.0);
    for (i, &r) in roots.iter().enumerate() {
        for j in (1..=i + 1).rev() {
            coeffs[j] = coeffs[j] - r * coeffs[j - 1];
        }
    }
    coeffs.iter().map(|c| c.re).collect()
}

// ---------------------------------------------------------------------------
// Spectral Analysis
// ---------------------------------------------------------------------------

/// Periodic ("DFT-even") Hann window, `scipy.signal.get_window('hann', n)`:
/// `0.5 - 0.5 cos(2π i / n)`. Spectral estimators use this form; the
/// symmetric [`hann_window`] (denominator `n - 1`) is for filter design.
fn hann_periodic(n: usize) -> Vec<f64> {
    // A one-sample window is the identity, as in `get_window('hann', 1)`
    // (and as the symmetric [`hann_window`] already does); `0.5 - 0.5 cos(0)`
    // would be 0 instead, making `sum(w)` zero and the STFT divide by it.
    if n == 1 {
        return vec![1.0];
    }
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos())
        .collect()
}

/// Periodic Tukey window, `scipy.signal.get_window(('tukey', alpha), n)`:
/// the symmetric Tukey window of length `n + 1` without its last sample.
fn tukey_periodic(n: usize, alpha: f64) -> Vec<f64> {
    // Length one is the identity (`get_window(('tukey', alpha), 1) == [1]`):
    // the taper formula below returns 0 at its single sample, which zeroed the
    // spectrogram's `sum(w^2)` and made its density scaling infinite.
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    let m = n + 1;
    let width = (alpha * (m - 1) as f64 / 2.0).floor() as usize;
    let mut w = vec![1.0; m];
    for (i, wi) in w.iter_mut().enumerate().take(width + 1) {
        *wi = 0.5 * (1.0 + (PI * (-1.0 + 2.0 * i as f64 / alpha / (m - 1) as f64)).cos());
    }
    for (i, wi) in w.iter_mut().enumerate().skip(m - width - 1) {
        *wi = 0.5
            * (1.0 + (PI * (-2.0 / alpha + 1.0 + 2.0 * i as f64 / alpha / (m - 1) as f64)).cos());
    }
    w.truncate(n);
    w
}

/// Windowed one-sided spectra of the segments `x[k*step .. k*step+nperseg]`
/// (complete segments only), optionally mean-detrended first.
fn segment_spectra(
    x: &[f64],
    window: &[f64],
    step: usize,
    detrend: bool,
) -> Vec<Vec<Complex<f64>>> {
    let nperseg = window.len();
    let n_freqs = nperseg / 2 + 1;
    // One plan and one scratch buffer for all segments: planning costs more
    // than the transform of a short segment.
    let plan = FftPlanner::<f64>::new().plan_fft_forward(nperseg);
    let mut scratch = vec![Complex::new(0.0, 0.0); plan.get_inplace_scratch_len()];
    let mut out = Vec::new();
    let mut offset = 0;
    while offset + nperseg <= x.len() {
        let seg = &x[offset..offset + nperseg];
        let m = if detrend {
            seg.iter().sum::<f64>() / nperseg as f64
        } else {
            0.0
        };
        let mut spectrum: Vec<Complex<f64>> = seg
            .iter()
            .zip(window)
            .map(|(&xi, &wi)| Complex::new((xi - m) * wi, 0.0))
            .collect();
        plan.process_with_scratch(&mut spectrum, &mut scratch);
        spectrum.truncate(n_freqs);
        out.push(spectrum);
        offset += step;
    }
    out
}

/// `|X|²` with SciPy's one-sided `'density'` scaling: `1 / (fs Σw²)`, doubled
/// except at DC and (for even `nperseg`) Nyquist.
fn density(spectrum: &[Complex<f64>], nperseg: usize, scale: f64) -> Vec<f64> {
    let n = spectrum.len();
    let last_doubled = if nperseg.is_multiple_of(2) { n - 1 } else { n };
    spectrum
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let p = c.norm_sqr() * scale;
            if i > 0 && i < last_doubled {
                2.0 * p
            } else {
                p
            }
        })
        .collect()
}

fn rfft_freqs(nperseg: usize, sample_rate: f64) -> Vec<f64> {
    (0..nperseg / 2 + 1)
        .map(|i| i as f64 * sample_rate / nperseg as f64)
        .collect()
}

/// Welch's method for power spectral density estimation.
///
/// Returns `(frequencies, psd)`. Matches `scipy.signal.welch(x, fs, nperseg=...,
/// noverlap=...)` with its defaults: periodic Hann window, `noverlap =
/// nperseg / 2`, `nfft = nperseg`, `detrend='constant'` (each segment's mean
/// removed), one-sided, `scaling='density'`, `average='mean'`. Other SciPy
/// options (window choice, `nfft`, linear detrend, `'spectrum'` scaling,
/// median averaging) are not supported.
///
/// The previous version used a symmetric Hann window and no detrending: on
/// `5 + sin(0.7 i)`, 64 samples, `nperseg = 16`, `PSD[0]` was 249.9 (SciPy
/// 0.175).
pub fn welch(
    x: &[f64],
    nperseg: usize,
    noverlap: Option<usize>,
    sample_rate: f64,
) -> (Vec<f64>, Vec<f64>) {
    assert!(nperseg > 0 && nperseg <= x.len(), "nperseg out of range");
    let noverlap = noverlap.unwrap_or(nperseg / 2);
    assert!(noverlap < nperseg, "noverlap must be < nperseg");
    let step = nperseg - noverlap;

    let window = hann_periodic(nperseg);
    let scale = 1.0 / (sample_rate * window.iter().map(|w| w * w).sum::<f64>());
    let spectra = segment_spectra(x, &window, step, true);

    let mut psd = vec![0.0; nperseg / 2 + 1];
    for s in &spectra {
        for (p, d) in psd.iter_mut().zip(density(s, nperseg, scale)) {
            *p += d;
        }
    }
    let k = spectra.len() as f64;
    for p in &mut psd {
        *p /= k;
    }
    (rfft_freqs(nperseg, sample_rate), psd)
}

/// Short-Time Fourier Transform.
///
/// Returns `(times, frequencies, complex_spectrogram)` where each element
/// of the spectrogram is `(real, imag)`, indexed `[time][frequency]`
/// (SciPy's `Zxx` transposed).
///
/// Matches `scipy.signal.stft(x, fs, nperseg=..., noverlap=...)` with its
/// defaults: periodic Hann window, `noverlap = nperseg / 2`, no detrending,
/// `boundary='zeros'` (`nperseg / 2` zeros on both ends, so `times` starts at
/// 0), `padded=True` (zeros appended to complete the last segment), and
/// `scaling='spectrum'` (divided by `Σw`). Other SciPy options are not
/// supported.
#[allow(clippy::type_complexity)]
pub fn stft(
    x: &[f64],
    nperseg: usize,
    noverlap: Option<usize>,
    sample_rate: f64,
) -> (Vec<f64>, Vec<f64>, Vec<Vec<(f64, f64)>>) {
    assert!(nperseg > 0 && nperseg <= x.len());
    let noverlap = noverlap.unwrap_or(nperseg / 2);
    assert!(noverlap < nperseg);
    let step = nperseg - noverlap;

    // boundary='zeros'
    let half = nperseg / 2;
    let mut padded = vec![0.0; half];
    padded.extend_from_slice(x);
    padded.extend(std::iter::repeat_n(0.0, half));
    // padded=True: complete the last segment.
    let nadd = (step - (padded.len() - nperseg) % step) % step;
    padded.extend(std::iter::repeat_n(0.0, nadd));

    let window = hann_periodic(nperseg);
    let wsum: f64 = window.iter().sum();
    let spectra = segment_spectra(&padded, &window, step, false);

    let times: Vec<f64> = (0..spectra.len())
        .map(|k| (k * step) as f64 / sample_rate)
        .collect();
    let frames = spectra
        .iter()
        .map(|s| s.iter().map(|c| (c.re / wsum, c.im / wsum)).collect())
        .collect();
    (times, rfft_freqs(nperseg, sample_rate), frames)
}

/// Spectrogram: power spectral density of successive segments.
///
/// Returns `(times, frequencies, power_spectrogram)` indexed
/// `[time][frequency]` (SciPy's `Sxx` transposed).
///
/// Matches `scipy.signal.spectrogram(x, fs, nperseg=..., noverlap=...)` with
/// its defaults: periodic Tukey(0.25) window, `noverlap = nperseg / 8`,
/// `detrend='constant'`, one-sided, `scaling='density'`, `mode='psd'`, no
/// boundary extension (times are segment centres). Other SciPy options are
/// not supported.
pub fn spectrogram(
    x: &[f64],
    nperseg: usize,
    noverlap: Option<usize>,
    sample_rate: f64,
) -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
    assert!(nperseg > 0 && nperseg <= x.len());
    let noverlap = noverlap.unwrap_or(nperseg / 8);
    assert!(noverlap < nperseg);
    let step = nperseg - noverlap;

    let window = tukey_periodic(nperseg, 0.25);
    let scale = 1.0 / (sample_rate * window.iter().map(|w| w * w).sum::<f64>());
    let spectra = segment_spectra(x, &window, step, true);

    let times: Vec<f64> = (0..spectra.len())
        .map(|k| (k * step) as f64 / sample_rate + nperseg as f64 / 2.0 / sample_rate)
        .collect();
    let power = spectra.iter().map(|s| density(s, nperseg, scale)).collect();
    (times, rfft_freqs(nperseg, sample_rate), power)
}

// ---------------------------------------------------------------------------
// Convolution & Correlation
// ---------------------------------------------------------------------------

/// Convolution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvMode {
    /// Full convolution output of length `len(signal) + len(kernel) - 1`.
    Full,
    /// Output is the same length as `signal` (centred).
    Same,
    /// Only parts where the kernel fully overlaps the signal.
    Valid,
}

/// 1D convolution.
pub fn convolve1d(signal: &[f64], kernel: &[f64], mode: ConvMode) -> Vec<f64> {
    if signal.is_empty() || kernel.is_empty() {
        return Vec::new();
    }
    let ns = signal.len();
    let nk = kernel.len();
    let full_len = ns + nk - 1;

    // Compute full convolution
    let mut full = vec![0.0; full_len];
    for (i, &si) in signal.iter().enumerate() {
        for (j, &kj) in kernel.iter().enumerate() {
            full[i + j] += si * kj;
        }
    }

    match mode {
        ConvMode::Full => full,
        ConvMode::Same => {
            let start = (nk - 1) / 2;
            full[start..start + ns].to_vec()
        }
        ConvMode::Valid => {
            if ns >= nk {
                full[nk - 1..ns].to_vec()
            } else {
                full[ns - 1..nk].to_vec()
            }
        }
    }
}

/// 1D cross-correlation.
///
/// Equivalent to convolving `a` with the time-reversed `b`.
pub fn correlate1d(a: &[f64], b: &[f64], mode: ConvMode) -> Vec<f64> {
    let b_rev: Vec<f64> = b.iter().rev().copied().collect();
    convolve1d(a, &b_rev, mode)
}

/// Find peaks (local maxima) in a 1D signal.
///
/// Returns indices of peaks that satisfy optional minimum height and minimum
/// inter-peak distance constraints.
pub fn find_peaks(
    data: &[f64],
    min_height: Option<f64>,
    min_distance: Option<usize>,
) -> Vec<usize> {
    if data.len() < 3 {
        return Vec::new();
    }

    // Find all local maxima, SciPy's `_local_maxima_1d`: a flat top counts
    // as one peak at its midpoint (rounded down). Requiring strictly greater
    // on both sides never found a plateau: `[0, 1, 1, 0, 2, 0]` gave `[4]`
    // where SciPy gives `[1, 4]`.
    let n = data.len();
    let mut peaks: Vec<usize> = Vec::new();
    let mut i = 1;
    while i < n - 1 {
        if data[i - 1] < data[i] {
            let mut ahead = i + 1;
            while ahead < n - 1 && data[ahead] == data[i] {
                ahead += 1;
            }
            if data[ahead] < data[i] {
                let mid = (i + ahead - 1) / 2;
                if min_height.is_none_or(|h| data[mid] >= h) {
                    peaks.push(mid);
                }
                i = ahead;
                continue;
            }
        }
        i += 1;
    }

    // Enforce minimum distance (greedy, prefer taller peaks)
    if let Some(dist) = min_distance
        && dist > 0
    {
        // Sort by height descending
        let mut sorted: Vec<usize> = peaks.clone();
        sorted.sort_by(|&a, &b| data[b].partial_cmp(&data[a]).unwrap());

        let mut keep = vec![false; data.len()];
        let mut result = Vec::new();
        for &idx in &sorted {
            let too_close = result
                .iter()
                .any(|&r: &usize| (idx as isize - r as isize).unsigned_abs() < dist);
            if !too_close {
                keep[idx] = true;
                result.push(idx);
            }
        }
        // Return in original order
        peaks.retain(|i| keep[*i]);
    }

    peaks
}

// ---------------------------------------------------------------------------
// Resampling
// ---------------------------------------------------------------------------

/// Resample a signal to a new length using the FFT method.
///
/// Zero-pads or truncates in the frequency domain, then applies inverse FFT.
pub fn resample(x: &[f64], num: usize) -> Vec<f64> {
    if x.is_empty() || num == 0 {
        return Vec::new();
    }
    let n = x.len();
    if n == num {
        return x.to_vec();
    }

    let spectrum = fft(x);

    let mut new_spectrum = vec![Complex::new(0.0, 0.0); num];

    if num > n {
        // Zero-pad: copy positive freqs, then negative freqs
        let half = n.div_ceil(2); // positive freq bins including DC
        // Copy positive frequencies
        new_spectrum[..half].copy_from_slice(&spectrum[..half]);
        // Copy negative frequencies at the end
        let neg_start_src = half;
        let neg_count = n - half;
        let neg_start_dst = num - neg_count;
        new_spectrum[neg_start_dst..neg_start_dst + neg_count]
            .copy_from_slice(&spectrum[neg_start_src..neg_start_src + neg_count]);
        // If n is even, split the Nyquist bin
        if n.is_multiple_of(2) {
            let nyq = n / 2;
            new_spectrum[nyq] = spectrum[nyq] * Complex::new(0.5, 0.0);
            new_spectrum[num - nyq] = spectrum[nyq] * Complex::new(0.5, 0.0);
        }
    } else {
        // Truncate. For even `num` the output's Nyquist bin aliases both
        // `X[num/2]` and `X[-num/2]`; SciPy folds them together. Only the
        // negative one was copied, so that bin carried half its energy:
        // `resample([1, 3, -2, 5, .5, -1, 2, 4], 4)` gave `[2.405, 1.259, ..]`
        // against SciPy's `[2.593, 1.071, ..]`.
        let half = num.div_ceil(2);
        new_spectrum[..half].copy_from_slice(&spectrum[..half]);
        let neg_count = num - half;
        new_spectrum[half..half + neg_count].copy_from_slice(&spectrum[n - neg_count..n]);
        if num.is_multiple_of(2) {
            new_spectrum[num / 2] += spectrum[num / 2];
        }
    }

    let result = ifft(&new_spectrum);
    let scale = num as f64 / n as f64;
    result.iter().map(|c| c.re * scale).collect()
}

/// Decimate (downsample with anti-aliasing lowpass filter).
///
/// Matches `scipy.signal.decimate(x, factor)` with its defaults
/// (`ftype='iir'`, `n=8`, `zero_phase=True`): an order-8 Chebyshev type I
/// lowpass with 0.05 dB passband ripple and passband edge `0.8 / factor` of
/// Nyquist, applied forward and backward with [`filtfilt`], then every
/// `factor`-th sample starting at the first.
///
/// SciPy filters with second-order sections and `sosfiltfilt`; for this filter
/// that pads by the same 27 samples and starts each pass from the same
/// steady state as the transfer-function [`filtfilt`], so the two agree to
/// round-off (better than 1e-8 for factors up to 13).
///
/// The passband ripple is real: an even-order Chebyshev filter sits at the
/// bottom of its ripple at DC, so a constant comes back scaled by
/// `10^(-0.05/10) ≈ 0.98855`, exactly as in SciPy.
///
/// This used an order-8 *Butterworth* at the same edge, which is 3 dB down at
/// the edge rather than 0.05 dB: a tone at 0.18 cycles/sample, inside the band
/// a factor-2 decimation keeps, came back at amplitude 0.895 instead of 0.994.
///
/// Signals shorter than 24 samples get a lower filter order (`len / 3`), where
/// SciPy refuses them.
pub fn decimate(x: &[f64], factor: usize) -> Vec<f64> {
    assert!(factor > 0, "factor must be >= 1");
    if factor == 1 {
        return x.to_vec();
    }
    let order = 8.min(x.len() / 3).max(1);
    let (b, a) = cheby1_lowpass(order, 0.05, 0.8 / factor as f64);

    let filtered = filtfilt(&b, &a, x);
    filtered.iter().step_by(factor).copied().collect()
}

/// Chebyshev type I digital lowpass, `scipy.signal.cheby1(order, rp, wn)`.
///
/// `rp` is the passband ripple in dB and `wn` the passband edge as a fraction
/// of Nyquist (`0 < wn < 1`). Built the way SciPy builds it: the analog
/// prototype `cheb1ap`, scaled to the prewarped edge, mapped through the
/// bilinear transform (every zero at `z = -1`), with the prototype's gain
/// carried through rather than renormalised - so an even order keeps its DC
/// gain of `1 / sqrt(1 + eps^2)`.
fn cheby1_lowpass(order: usize, rp: f64, wn: f64) -> (Vec<f64>, Vec<f64>) {
    assert!(order > 0, "order must be >= 1");
    assert!(wn > 0.0 && wn < 1.0, "wn must be in (0, 1)");
    let n = order as f64;
    let eps = (10f64.powf(0.1 * rp) - 1.0).sqrt();
    let mu = (1.0 / eps).asinh() / n;

    // Prototype poles p_m = -sinh(mu + i theta_m), theta_m = pi m / (2N),
    // m = -N+1, -N+3, ..., N-1.
    let proto: Vec<Complex<f64>> = (0..order)
        .map(|k| {
            let m = -(n - 1.0) + 2.0 * k as f64;
            let theta = PI * m / (2.0 * n);
            -Complex::new(mu, theta).sinh()
        })
        .collect();
    let mut k_proto = proto
        .iter()
        .fold(Complex::new(1.0, 0.0), |acc, p| acc * -p)
        .re;
    if order % 2 == 0 {
        k_proto /= (1.0 + eps * eps).sqrt();
    }

    // Prewarp and bilinear transform with z = (1 + s) / (1 - s), the same map
    // `butter` uses: s = wc * p, wc = tan(pi wn / 2).
    let wc = (PI * wn / 2.0).tan();
    let one = Complex::new(1.0, 0.0);
    let digital_poles: Vec<Complex<f64>> = proto
        .iter()
        .map(|&p| (one + p * wc) / (one - p * wc))
        .collect();
    let gain = proto
        .iter()
        .fold(Complex::new(k_proto, 0.0), |acc, &p| {
            acc * Complex::new(wc, 0.0) / (one - p * wc)
        })
        .re;

    let a = poly_from_roots(&digital_poles);
    let b = poly_from_roots(&vec![Complex::new(-1.0, 0.0); order])
        .into_iter()
        .map(|c| c * gain)
        .collect();
    (b, a)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    const TOL: f64 = 1e-10;

    #[test]
    fn test_hann_window_symmetry() {
        let n = 64;
        let w = hann_window(n);
        assert_eq!(w.len(), n);
        for i in 0..n / 2 {
            assert!(
                (w[i] - w[n - 1 - i]).abs() < TOL,
                "Hann not symmetric at {}",
                i
            );
        }
        // Endpoints should be 0
        assert!(w[0].abs() < TOL);
        assert!(w[n - 1].abs() < TOL);
    }

    #[test]
    fn test_hamming_window_properties() {
        let n = 64;
        let w = hamming_window(n);
        assert_eq!(w.len(), n);
        // Hamming is symmetric
        for i in 0..n / 2 {
            assert!((w[i] - w[n - 1 - i]).abs() < TOL);
        }
        // Hamming endpoints are 0.08 (not zero)
        assert!((w[0] - 0.08).abs() < 1e-6);
    }

    #[test]
    fn test_blackman_window_endpoints() {
        let n = 64;
        let w = blackman_window(n);
        // Blackman endpoints are very close to 0
        assert!(w[0].abs() < 1e-4);
        assert!(w[n - 1].abs() < 1e-4);
        // Peak at center
        assert!(w[n / 2] > 0.9);
    }

    #[test]
    fn test_kaiser_window_beta_zero_is_rectangular() {
        let n = 32;
        let w = kaiser_window(n, 0.0);
        for &wi in &w {
            assert!(
                (wi - 1.0).abs() < 1e-6,
                "Kaiser(beta=0) should be rectangular"
            );
        }
    }

    #[test]
    fn test_bartlett_window_triangular() {
        let n = 33;
        let w = bartlett_window(n);
        // Peak at center
        assert!((w[16] - 1.0).abs() < TOL);
        // Endpoints zero
        assert!(w[0].abs() < TOL);
        assert!(w[n - 1].abs() < TOL);
    }

    #[test]
    fn test_butter_dc_and_nyquist_response() {
        // 4th order lowpass at 100 Hz, sample rate 1000 Hz
        let (b, a) = butter(4, 100.0, 1000.0);

        // DC gain (z=1): sum(b)/sum(a) should be ~1.0
        let dc_num: f64 = b.iter().sum();
        let dc_den: f64 = a.iter().sum();
        let dc_gain = (dc_num / dc_den).abs();
        assert!(
            (dc_gain - 1.0).abs() < 1e-6,
            "DC gain should be 1.0, got {}",
            dc_gain
        );

        // At Nyquist (z=-1) the response should be very small
        let nyq_num: f64 = b
            .iter()
            .enumerate()
            .map(|(i, &c)| c * (-1.0_f64).powi(i as i32))
            .sum();
        let nyq_den: f64 = a
            .iter()
            .enumerate()
            .map(|(i, &c)| c * (-1.0_f64).powi(i as i32))
            .sum();
        let nyq_gain = (nyq_num / nyq_den).abs();
        assert!(
            nyq_gain < 0.01,
            "Nyquist gain should be near 0, got {}",
            nyq_gain
        );
    }

    #[test]
    fn test_lfilter_impulse_response() {
        // For an FIR filter (a=[1]), impulse response = b coefficients
        let b = vec![1.0, 0.5, 0.25];
        let a = vec![1.0];
        let impulse = vec![1.0, 0.0, 0.0, 0.0, 0.0];

        let y = lfilter(&b, &a, &impulse);
        assert!((y[0] - 1.0).abs() < TOL);
        assert!((y[1] - 0.5).abs() < TOL);
        assert!((y[2] - 0.25).abs() < TOL);
        assert!((y[3]).abs() < TOL);
    }

    #[test]
    fn test_filtfilt_zero_phase() {
        // Filter a sinusoid; filtfilt should preserve phase
        let n = 500;
        let fs = 1000.0;
        let f = 50.0; // 50 Hz sinusoid (well within passband)
        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * f * i as f64 / fs).sin())
            .collect();

        let (b, a) = butter(4, 200.0, fs);
        let filtered = filtfilt(&b, &a, &signal);

        // Check that peak locations match (zero phase = same peak positions)
        let sig_peaks = find_peaks(&signal, Some(0.5), None);
        let filt_peaks = find_peaks(&filtered, Some(0.5), None);

        assert!(!sig_peaks.is_empty());
        // Peaks should be at the same indices (or within 1 sample)
        for (sp, fp) in sig_peaks.iter().zip(filt_peaks.iter()) {
            assert!(
                (*sp as isize - *fp as isize).unsigned_abs() <= 1,
                "Phase shift detected: sig peak at {}, filtered peak at {}",
                sp,
                fp
            );
        }
    }

    #[test]
    fn test_welch_psd_peak() {
        // 100 Hz sinusoid, sampled at 1000 Hz
        let fs = 1000.0;
        let f = 100.0;
        let n = 2048;
        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * f * i as f64 / fs).sin())
            .collect();

        let (freqs, psd) = welch(&signal, 256, None, fs);

        let max_idx = psd
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;

        assert!(
            (freqs[max_idx] - f).abs() < fs / 256.0 * 2.0,
            "PSD peak at {} Hz, expected ~{} Hz",
            freqs[max_idx],
            f
        );
    }

    #[test]
    fn test_convolve1d_known() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![0.0, 1.0, 0.5];

        let full = convolve1d(&a, &b, ConvMode::Full);
        // [1*0, 1*1+2*0, 1*0.5+2*1+3*0, 2*0.5+3*1, 3*0.5]
        // = [0, 1, 2.5, 4, 1.5]
        assert_eq!(full.len(), 5);
        assert!((full[0] - 0.0).abs() < TOL);
        assert!((full[1] - 1.0).abs() < TOL);
        assert!((full[2] - 2.5).abs() < TOL);
        assert!((full[3] - 4.0).abs() < TOL);
        assert!((full[4] - 1.5).abs() < TOL);

        let same = convolve1d(&a, &b, ConvMode::Same);
        assert_eq!(same.len(), 3);
        assert!((same[0] - 1.0).abs() < TOL);
        assert!((same[1] - 2.5).abs() < TOL);
        assert!((same[2] - 4.0).abs() < TOL);

        let valid = convolve1d(&a, &b, ConvMode::Valid);
        assert_eq!(valid.len(), 1);
        assert!((valid[0] - 2.5).abs() < TOL);
    }

    #[test]
    fn test_find_peaks_sinusoid() {
        let n = 1000;
        let fs = 1000.0;
        let f = 10.0; // 10 Hz => 10 peaks in 1 second
        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * f * i as f64 / fs).sin())
            .collect();

        let peaks = find_peaks(&signal, Some(0.5), None);
        // Expect ~10 peaks (one per cycle)
        assert!(
            peaks.len() >= 9 && peaks.len() <= 11,
            "Expected ~10 peaks, got {}",
            peaks.len()
        );

        // Peaks should be roughly 100 samples apart
        for pair in peaks.windows(2) {
            let diff = pair[1] - pair[0];
            assert!(
                (diff as f64 - 100.0).abs() < 2.0,
                "Peak spacing {} not ~100",
                diff
            );
        }
    }

    #[test]
    fn test_resample_double_length() {
        // Resample a sine wave to double length; should preserve the frequency
        let n = 128;
        let f = 5.0;
        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * f * i as f64 / n as f64).sin())
            .collect();

        let resampled = resample(&signal, 2 * n);
        assert_eq!(resampled.len(), 2 * n);

        // Check that the resampled signal still has the same frequency content
        // by verifying values at half-sample points
        for i in 0..n - 1 {
            let expected = (2.0 * PI * f * (2 * i + 1) as f64 / (2 * n) as f64).sin();
            let actual = resampled[2 * i + 1];
            assert!(
                (expected - actual).abs() < 0.15,
                "Resample mismatch at {}: expected {}, got {}",
                2 * i + 1,
                expected,
                actual
            );
        }
    }

    #[test]
    fn test_decimate_preserves_low_freq() {
        // Create signal with low + high frequency
        let n = 2000;
        let fs = 1000.0;
        let signal: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / fs;
                (2.0 * PI * 10.0 * t).sin() + (2.0 * PI * 400.0 * t).sin()
            })
            .collect();

        let decimated = decimate(&signal, 4);
        // After decimation by 4, effective sample rate is 250 Hz
        // 10 Hz component should survive, 400 Hz should be gone

        // Check that decimated length is roughly n/4
        assert!(
            decimated.len() == n / 4,
            "Expected {} samples, got {}",
            n / 4,
            decimated.len()
        );

        // The decimated signal should mostly contain the 10 Hz component
        // Check that it oscillates at roughly the right frequency
        let peaks = find_peaks(&decimated, Some(0.3), None);
        // 10 Hz with 250 Hz sample rate: period = 25 samples, ~20 peaks in 500 samples
        assert!(
            peaks.len() >= 15,
            "Expected many peaks from 10 Hz component, got {}",
            peaks.len()
        );
    }

    #[test]
    fn test_spectrogram_output_shape() {
        let n = 1024;
        let nperseg = 256;
        let noverlap = 128;
        let signal: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin()).collect();

        let (times, freqs, power) = spectrogram(&signal, nperseg, Some(noverlap), 1000.0);

        let expected_frames = (n - nperseg) / (nperseg - noverlap) + 1;
        assert_eq!(times.len(), expected_frames);
        assert_eq!(freqs.len(), nperseg / 2 + 1);
        assert_eq!(power.len(), expected_frames);
        for frame in &power {
            assert_eq!(frame.len(), nperseg / 2 + 1);
        }
    }

    #[test]
    fn test_firwin_lowpass() {
        let h = firwin(51, 100.0, 1000.0);
        assert_eq!(h.len(), 51);
        // Sum should be ~1 (unit DC gain)
        let sum: f64 = h.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-6,
            "FIR DC gain should be 1.0, got {}",
            sum
        );
        // Should be symmetric
        for i in 0..25 {
            assert!((h[i] - h[50 - i]).abs() < 1e-10);
        }
    }

    #[test]
    fn test_butter_highpass_dc_zero() {
        let (b, a) = butter_highpass(4, 100.0, 1000.0);

        // DC gain should be ~0
        let dc_num: f64 = b.iter().sum();
        let dc_den: f64 = a.iter().sum();
        let dc_gain = (dc_num / dc_den).abs();
        assert!(dc_gain < 1e-6, "HP DC gain should be ~0, got {}", dc_gain);

        // Nyquist gain should be ~1
        let nyq_num: f64 = b
            .iter()
            .enumerate()
            .map(|(i, &c)| c * (-1.0_f64).powi(i as i32))
            .sum();
        let nyq_den: f64 = a
            .iter()
            .enumerate()
            .map(|(i, &c)| c * (-1.0_f64).powi(i as i32))
            .sum();
        let nyq_gain = (nyq_num / nyq_den).abs();
        assert!(
            (nyq_gain - 1.0).abs() < 0.01,
            "HP Nyquist gain should be ~1, got {}",
            nyq_gain
        );
    }

    #[test]
    fn test_dwt_haar_roundtrip() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let (approx, detail) = dwt(&x, Wavelet::Haar);
        let reconstructed = idwt(&approx, &detail, Wavelet::Haar);
        for (a, b) in x.iter().zip(reconstructed.iter()) {
            assert!(
                (a - b).abs() < 1e-10,
                "DWT roundtrip failed: {} vs {}",
                a,
                b
            );
        }
    }

    #[test]
    fn test_dwt_db2_roundtrip() {
        let x: Vec<f64> = (0..16).map(|i| (i as f64 * 0.5).sin()).collect();
        let (approx, detail) = dwt(&x, Wavelet::Db2);
        let reconstructed = idwt(&approx, &detail, Wavelet::Db2);
        for (a, b) in x.iter().zip(reconstructed.iter()) {
            assert!(
                (a - b).abs() < 1e-10,
                "DB2 roundtrip failed: {} vs {}",
                a,
                b
            );
        }
    }

    #[test]
    fn test_wavedec_levels() {
        let x: Vec<f64> = (0..32).map(|i| i as f64).collect();
        let coeffs = wavedec(&x, Wavelet::Haar, 3);
        assert_eq!(coeffs.len(), 4); // 3 detail levels + 1 approx
        let reconstructed = waverec(&coeffs, Wavelet::Haar);
        for (a, b) in x.iter().zip(reconstructed.iter()) {
            assert!((a - b).abs() < 1e-8);
        }
    }

    #[test]
    fn test_cwt_morlet() {
        let x: Vec<f64> = (0..64).map(|i| (i as f64 * 0.2).sin()).collect();
        let scales = vec![1.0, 2.0, 4.0, 8.0];
        let result = cwt(&x, &scales, CwtWavelet::Morlet);
        assert_eq!(result.len(), 4);
        assert_eq!(result[0].len(), 64);
    }
}

// ── Wavelet Transforms ──────────────────────────────────────────────────────

/// Wavelet family for DWT.
#[derive(Debug, Clone, Copy)]
pub enum Wavelet {
    /// Haar wavelet (simplest, equivalent to db1)
    Haar,
    /// Daubechies-2 wavelet
    Db2,
    /// Daubechies-4 wavelet
    Db4,
}

impl Wavelet {
    /// Low-pass decomposition filter coefficients.
    pub fn lo_d(&self) -> &'static [f64] {
        match self {
            Wavelet::Haar => &[
                std::f64::consts::FRAC_1_SQRT_2,
                std::f64::consts::FRAC_1_SQRT_2,
            ],
            Wavelet::Db2 => &[
                -0.12940952255092145,
                0.22414386804185735,
                0.836516303737469,
                0.48296291314469025,
            ],
            Wavelet::Db4 => &[
                -0.010597401784997278,
                0.032883011666982945,
                0.030841381835986965,
                -0.18703481171888114,
                -0.02798376941698385,
                0.6308807679295904,
                0.7148465705525415,
                0.23037781330885523,
            ],
        }
    }

    /// High-pass decomposition filter coefficients.
    pub fn hi_d(&self) -> Vec<f64> {
        let lo = self.lo_d();
        let n = lo.len();
        (0..n)
            .map(|i| (-1.0f64).powi(i as i32) * lo[n - 1 - i])
            .collect()
    }

    /// Low-pass reconstruction filter coefficients.
    pub fn lo_r(&self) -> Vec<f64> {
        self.lo_d().iter().rev().copied().collect()
    }

    /// High-pass reconstruction filter coefficients.
    pub fn hi_r(&self) -> Vec<f64> {
        let hi = self.hi_d();
        hi.iter().rev().copied().collect()
    }
}

/// 1D Discrete Wavelet Transform (single level) with periodic boundary.
///
/// Returns (approximation_coefficients, detail_coefficients).
///
/// Even lengths use the periodic filter bank directly. An odd length is
/// extended by one sample — the last sample repeated, a one-point symmetric
/// extension — so the bank stays even, and one extra detail coefficient marks
/// that extension. [`idwt`] drops the reconstructed extra sample. Even-length
/// coefficient values are unchanged.
pub fn dwt(signal: &[f64], wavelet: Wavelet) -> (Vec<f64>, Vec<f64>) {
    if signal.len() % 2 == 1 {
        let mut extended = Vec::with_capacity(signal.len() + 1);
        extended.extend_from_slice(signal);
        extended.push(signal[signal.len() - 1]);
        let (approx, mut detail) = dwt_even(&extended, wavelet);
        // Length marker only. `idwt` does not read this value; it trims the
        // sample the extension added. Keeping it off `approx` lets the next
        // `wavedec` level see the real coefficients.
        detail.push(signal[signal.len() - 1]);
        return (approx, detail);
    }
    dwt_even(signal, wavelet)
}

fn dwt_even(signal: &[f64], wavelet: Wavelet) -> (Vec<f64>, Vec<f64>) {
    let lo = wavelet.lo_d();
    let hi = wavelet.hi_d();
    let n = signal.len();
    let fl = lo.len();
    let out_len = n / 2;

    let mut approx = Vec::with_capacity(out_len);
    let mut detail = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let mut a = 0.0;
        let mut d = 0.0;
        for k in 0..fl {
            let idx = (2 * i + fl - 1 - k) % n;
            a += signal[idx] * lo[k];
            d += signal[idx] * hi[k];
        }
        approx.push(a);
        detail.push(d);
    }

    (approx, detail)
}

/// 1D Inverse Discrete Wavelet Transform (single level) with periodic boundary.
///
/// The output length is `2 * approx.len()`, unless `detail` is exactly one
/// coefficient longer than `approx`. That extra coefficient is the odd-length
/// marker from [`dwt`]: the even reconstruction is trimmed by one sample so
/// the original odd length comes back.
///
/// # Preconditions
///
/// `detail` must be at least as long as `approx`. A shorter `detail` indexes
/// past its end and panics. A `detail` longer by more than one coefficient is
/// truncated to `approx.len()` and the result stays even.
pub fn idwt(approx: &[f64], detail: &[f64], wavelet: Wavelet) -> Vec<f64> {
    let odd = detail.len() == approx.len() + 1;
    let detail = if odd { &detail[..approx.len()] } else { detail };

    let lo = wavelet.lo_r();
    let hi = wavelet.hi_r();
    let fl = lo.len();
    let half = approx.len();
    let n = half * 2;

    let mut result = vec![0.0; n];

    for i in 0..half {
        for k in 0..fl {
            let idx = (2 * i + k) % n;
            result[idx] += approx[i] * lo[k] + detail[i] * hi[k];
        }
    }

    if odd {
        result.pop();
    }
    result
}

/// Multi-level DWT decomposition.
///
/// Returns `[approx_level_n, detail_level_n, detail_level_{n-1}, ..., detail_level_1]`
/// — the multi-resolution pyramid, coarsest approximation first, each following
/// entry being the detail of the level *above* it. Note that the lengths *grow*
/// down the list (`n/2^levels` for the approximation, then `2 *` per step), and
/// that this is exactly what `waverec` consumes. The order used to be documented
/// as the reverse (`[detail_n, ..., detail_1, approx_n]`), which would have made
/// `waverec` reconstruct a different signal.
pub fn wavedec(signal: &[f64], wavelet: Wavelet, levels: usize) -> Vec<Vec<f64>> {
    let mut coeffs = Vec::with_capacity(levels + 1);
    let mut current = signal.to_vec();

    for _ in 0..levels {
        let (approx, detail) = dwt(&current, wavelet);
        coeffs.push(detail);
        current = approx;
    }
    coeffs.push(current); // final approximation
    coeffs.reverse(); // [approx, detail_1, detail_2, ..., detail_n]
    coeffs
}

/// Multi-level DWT reconstruction.
///
/// Input format is `wavedec`'s output, coarsest first:
/// `[approx_level_n, detail_level_n, ..., detail_level_1]` — each `idwt` pairs
/// the running approximation with the detail of the level that produced it.
/// (The doc used to say `[approx, detail_1, ..., detail_n]`, i.e. the details in
/// the opposite order; `idwt` would then have paired each approximation with
/// the wrong detail. The implementation has always used the coarsest-first
/// order — see `test_wavedec_levels`, which pins it.)
#[allow(clippy::needless_range_loop)]
pub fn waverec(coeffs: &[Vec<f64>], wavelet: Wavelet) -> Vec<f64> {
    if coeffs.is_empty() {
        return vec![];
    }
    let mut current = coeffs[0].clone();
    for i in 1..coeffs.len() {
        current = idwt(&current, &coeffs[i], wavelet);
    }
    current
}

/// Wavelet family for CWT (Continuous Wavelet Transform).
#[derive(Debug, Clone, Copy)]
pub enum CwtWavelet {
    /// Morlet wavelet (complex sinusoid × Gaussian)
    Morlet,
    /// Mexican hat (Ricker) wavelet
    MexicanHat,
}

/// Continuous Wavelet Transform.
///
/// Computes the CWT of `signal` at the given `scales`.
/// Returns a 2D vector: `result[scale_idx][time_idx]`.
pub fn cwt(signal: &[f64], scales: &[f64], wavelet: CwtWavelet) -> Vec<Vec<f64>> {
    let n = signal.len();
    scales
        .iter()
        .map(|&scale| {
            // The wavelet depends on k - t only, so its 2n - 1 values are
            // evaluated once per scale; entry i holds the offset i - (n - 1).
            let kernel: Vec<f64> = (0..(2 * n).saturating_sub(1))
                .map(|i| {
                    let x = (i as f64 - (n - 1) as f64) / scale;
                    match wavelet {
                        CwtWavelet::Morlet => (-0.5 * x * x).exp() * (5.0 * x).cos(),
                        CwtWavelet::MexicanHat => {
                            let x2 = x * x;
                            (2.0 / (3.0_f64.sqrt() * std::f64::consts::PI.powf(0.25)))
                                * (1.0 - x2)
                                * (-0.5 * x2).exp()
                        }
                    }
                })
                .collect();
            (0..n)
                .map(|t| {
                    let mut sum = 0.0;
                    for (&s, &psi) in signal.iter().zip(&kernel[n - 1 - t..]) {
                        sum += s * psi;
                    }
                    sum / scale.sqrt()
                })
                .collect()
        })
        .collect()
}
