from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

__all__ = ["butter_lowpass", "fft", "filtfilt", "find_peaks", "ifft", "welch"]

_F64: TypeAlias = NDArray[np.float64]
_C128: TypeAlias = NDArray[np.complex128]

def fft(x: _F64) -> _C128: ...
def ifft(x: _C128) -> _C128: ...
def welch(
    x: _F64, sample_rate: float = 1.0, nperseg: int = 256, noverlap: int | None = None
) -> tuple[_F64, _F64]: ...
def butter_lowpass(order: int, cutoff: float, sample_rate: float) -> tuple[_F64, _F64]: ...
def filtfilt(b: _F64, a: _F64, x: _F64) -> _F64: ...
def find_peaks(
    x: _F64, height: float | None = None, distance: int | None = None
) -> NDArray[np.int64]: ...
