//! `cv_native.signal`: 1-D signal processing (cv-signal).

use cv_signal::{fft as fourier, signal as sig};
use numpy::{Complex64, PyArray1};
use pyo3::prelude::*;

use crate::helpers::{array1, index_array, read, require, run, value_error};

/// A pair of equally long float64 arrays: `(b, a)`, `(frequencies, density)`, ...
type Pair<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

/// Compute the discrete Fourier transform of a real signal, like `numpy.fft.fft`.
///
/// Args:
///     x: signal, (N,) float64.
///
/// Returns:
///     The spectrum, (N,) complex128.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import signal
///     >>> signal.fft(np.array([1.0, 1.0, 1.0, 1.0])).real.tolist()
///     [4.0, 0.0, 0.0, 0.0]
#[pyfunction]
fn fft<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
    let x = read::<f64>("x", x, "(N,)")?.data;
    Ok(array1(py, run(py, "fft", || Ok(fourier::fft(&x)))?))
}

/// Compute the inverse of `fft`, like `numpy.fft.ifft`.
///
/// Args:
///     x: spectrum, (N,) complex128.
///
/// Returns:
///     The signal, (N,) complex128.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import signal
///     >>> signal.ifft(signal.fft(np.array([1.0, 2.0]))).real.tolist()
///     [1.0, 2.0]
#[pyfunction]
fn ifft<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
    let x = read::<Complex64>("x", x, "(N,)")?.data;
    Ok(array1(py, run(py, "ifft", || Ok(fourier::ifft(&x)))?))
}

/// Estimate the power spectral density with Welch's method.
///
/// Same defaults as `scipy.signal.welch`: Hann window, half-overlapping segments and
/// constant detrending.
///
/// Args:
///     x: signal, (N,) float64.
///     sample_rate: samples per second.
///     nperseg: length of a segment, at most N.
///     noverlap: samples shared by neighbouring segments; None means nperseg // 2.
///
/// Returns:
///     (frequencies, density), both (nperseg // 2 + 1,) float64.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import signal
///     >>> t = np.arange(1024) / 1000
///     >>> f, density = signal.welch(np.sin(2 * np.pi * 125 * t), 1000.0, nperseg=256)
///     >>> float(f[density.argmax()])
///     125.0
#[pyfunction]
#[pyo3(signature = (x, sample_rate=1.0, nperseg=256, noverlap=None))]
fn welch<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    sample_rate: f64,
    nperseg: usize,
    noverlap: Option<usize>,
) -> PyResult<Pair<'py>> {
    let x = read::<f64>("x", x, "(N,)")?.data;
    positive("sample_rate", sample_rate)?;
    let limit = format!("between 1 and the signal length {}", x.len());
    require("nperseg", nperseg, (1..=x.len()).contains(&nperseg), &limit)?;
    if let Some(n) = noverlap {
        require("noverlap", n, n < nperseg, "less than nperseg")?;
    }
    let (f, density) = run(py, "welch", || {
        Ok(sig::welch(&x, nperseg, noverlap, sample_rate))
    })?;
    Ok((array1(py, f), array1(py, density)))
}

/// Design a digital Butterworth low-pass filter, like `scipy.signal.butter`.
///
/// Args:
///     order: filter order, 1 to 1000.
///     cutoff: cut-off frequency, between 0 and half the sample rate.
///     sample_rate: samples per second.
///
/// Returns:
///     (b, a), the numerator and denominator coefficients, both (order + 1,) float64.
///
/// Example:
///     >>> from cv_native import signal
///     >>> b, a = signal.butter_lowpass(1, 25.0, 100.0)
///     >>> b.round(3).tolist(), a.shape
///     ([0.5, 0.5], (2,))
#[pyfunction]
fn butter_lowpass(
    py: Python<'_>,
    order: usize,
    cutoff: f64,
    sample_rate: f64,
) -> PyResult<Pair<'_>> {
    require("order", order, order > 0, "at least 1")?;
    // The coefficients of higher orders are too large for a float64.
    require("order", order, order <= 1000, "at most 1000")?;
    positive("sample_rate", sample_rate)?;
    require(
        "cutoff",
        cutoff,
        cutoff > 0.0 && cutoff < sample_rate / 2.0,
        "a frequency between 0 and sample_rate / 2",
    )?;
    let (b, a) = run(py, "butter_lowpass", || {
        Ok(sig::butter(order, cutoff, sample_rate))
    })?;
    Ok((array1(py, b), array1(py, a)))
}

/// Filter a signal forwards and backwards, so that nothing is delayed, like
/// `scipy.signal.filtfilt`.
///
/// Args:
///     b: numerator coefficients, (M,) float64.
///     a: denominator coefficients, (K,) float64; a[0] must not be 0.
///     x: signal, (N,) float64.
///
/// Returns:
///     The filtered signal, (N,) float64.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import signal
///     >>> b, a = signal.butter_lowpass(2, 10.0, 100.0)
///     >>> signal.filtfilt(b, a, np.full(50, 3.0)).round(6)[:2].tolist()
///     [3.0, 3.0]
#[pyfunction]
fn filtfilt<'py>(
    py: Python<'py>,
    b: &Bound<'py, PyAny>,
    a: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let b = read::<f64>("b", b, "(M,)")?.data;
    let a = read::<f64>("a", a, "(K,)")?.data;
    let x = read::<f64>("x", x, "(N,)")?.data;
    if b.is_empty() {
        return Err(value_error("b", "expected at least one coefficient"));
    }
    if a.first().is_none_or(|&a0| a0 == 0.0 || a0.is_nan()) {
        return Err(value_error("a", "expected coefficients with a[0] != 0"));
    }
    Ok(array1(
        py,
        run(py, "filtfilt", || Ok(sig::filtfilt(&b, &a, &x)))?,
    ))
}

/// Find the local maxima of a signal, like `scipy.signal.find_peaks`.
///
/// Args:
///     x: signal, (N,) float64.
///     height: lowest value of a peak.
///     distance: smallest number of samples between peaks; the highest peak wins.
///
/// Returns:
///     The indices of the peaks in rising order, (P,) int64.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import signal
///     >>> signal.find_peaks(np.array([0.0, 1.0, 0.0, 3.0, 0.0])).tolist()
///     [1, 3]
#[pyfunction]
#[pyo3(signature = (x, height=None, distance=None))]
fn find_peaks<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    height: Option<f64>,
    distance: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let x = read::<f64>("x", x, "(N,)")?.data;
    if let Some(d) = distance {
        require("distance", d, d > 0, "at least 1")?;
    }
    let peaks = run(py, "find_peaks", || {
        Ok(sig::find_peaks(&x, height, distance))
    })?;
    Ok(index_array(py, peaks))
}

fn positive(name: &str, value: f64) -> PyResult<f64> {
    require(
        name,
        value,
        value > 0.0 && value.is_finite(),
        "a positive number",
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::functions!(m, fft, ifft, welch, butter_lowpass, filtfilt, find_peaks,);
    Ok(())
}
