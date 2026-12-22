"""cv_native.signal against NumPy and SciPy, and its handling of bad input."""

import numpy as np
import pytest
from cv_native import signal

NOISE = np.random.default_rng(0).normal(size=1000)


@pytest.fixture(scope="module")
def scipy_signal():
    return pytest.importorskip("scipy.signal")


@pytest.mark.parametrize("length", [0, 1, 2, 7, 512, 997, 1000])
def test_fourier_transforms(length):
    x = NOISE[:length]
    spectrum = signal.fft(x)
    assert spectrum.dtype == np.complex128 and spectrum.shape == (length,)
    if length:
        np.testing.assert_allclose(spectrum, np.fft.fft(x), atol=1e-11)
        np.testing.assert_allclose(signal.ifft(spectrum), x, atol=1e-13)


@pytest.mark.parametrize("nperseg, noverlap", [(256, None), (255, 100), (1000, 0), (1, None)])
def test_welch(scipy_signal, nperseg, noverlap):
    got = signal.welch(NOISE, 50.0, nperseg, noverlap)
    want = scipy_signal.welch(NOISE, 50.0, nperseg=nperseg, noverlap=noverlap)
    np.testing.assert_allclose(got, want, atol=1e-13)


@pytest.mark.parametrize("order", [1, 2, 3, 5, 8])
def test_butterworth_and_filtfilt(scipy_signal, order):
    b, a = signal.butter_lowpass(order, 12.0, 100.0)
    want = scipy_signal.butter(order, 12.0, fs=100.0)
    np.testing.assert_allclose((b, a), want, atol=1e-13)
    np.testing.assert_allclose(
        signal.filtfilt(b, a, NOISE), scipy_signal.filtfilt(b, a, NOISE), atol=1e-7
    )
    smooth = np.ones(5) / 5
    np.testing.assert_allclose(
        signal.filtfilt(smooth, np.ones(1), NOISE),
        scipy_signal.filtfilt(smooth, [1.0], NOISE),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "options", [{}, {"height": 0.5}, {"distance": 9}, {"height": 0.5, "distance": 30}]
)
def test_find_peaks(scipy_signal, options):
    want = scipy_signal.find_peaks(NOISE, **options)[0]
    assert np.array_equal(signal.find_peaks(NOISE, **options), want)
    flat = np.repeat(NOISE, 3)  # a flat top counts once, in its middle
    if "distance" not in options:
        want = scipy_signal.find_peaks(flat, **options)[0]
        assert np.array_equal(signal.find_peaks(flat, **options), want)


def test_layouts_and_types():
    want = signal.fft(NOISE[::3].copy())
    assert np.array_equal(signal.fft(NOISE[::3]), want)
    with pytest.raises(TypeError, match="^x: expected dtype float64"):
        signal.fft(NOISE.astype(np.float32))
    with pytest.raises(TypeError, match="^x: expected dtype complex128"):
        signal.ifft(NOISE)
    with pytest.raises(ValueError, match=r"^x: expected shape \(N,\), got \(10, 100\)"):
        signal.find_peaks(NOISE.reshape(10, 100))


def test_empty_and_nan_signals():
    none = np.zeros(0)
    assert signal.find_peaks(none).shape == (0,)
    assert signal.filtfilt(np.ones(1), np.ones(1), none).shape == (0,)
    assert signal.find_peaks(np.array([0, np.nan, 0, 2, 1])).tolist() == [3]
    assert np.isnan(signal.fft(np.array([1.0, np.nan]))).all()


BAD_ARGUMENTS = [
    ("welch", (NOISE, 0.0), "sample_rate: expected a positive number"),
    ("welch", (NOISE, 1.0, 1001), "nperseg: expected between 1 and the signal length 1000"),
    ("welch", (NOISE, 1.0, 10, 10), "noverlap: expected less than nperseg, got 10"),
    ("welch", (NOISE[:0],), "nperseg: "),
    ("butter_lowpass", (0, 10.0, 100.0), "order: expected at least 1, got 0"),
    ("butter_lowpass", (2, 50.0, 100.0), "cutoff: expected a frequency between"),
    ("butter_lowpass", (2, float("nan"), 100.0), "cutoff: "),
    ("filtfilt", (NOISE[:0], np.ones(1), NOISE), "b: expected at least one coefficient"),
    ("filtfilt", (np.ones(1), np.zeros(2), NOISE), r"a: expected coefficients with a\[0\] != 0"),
    ("find_peaks", (NOISE, None, 0), "distance: expected at least 1, got 0"),
]


@pytest.mark.parametrize("name, arguments, message", BAD_ARGUMENTS)
def test_bad_arguments(name, arguments, message):
    with pytest.raises(ValueError, match=f"^{message}"):
        getattr(signal, name)(*arguments)
