from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "fast_nl_means_denoising",
    "inpaint_ns",
    "inpaint_telea",
    "tonemap_reinhard",
]

_U8: TypeAlias = NDArray[np.uint8]
_F32: TypeAlias = NDArray[np.float32]
_F64: TypeAlias = NDArray[np.float64]

def inpaint_telea(image: _F32, mask: _U8, radius: float = 3.0) -> _F32: ...
def inpaint_ns(image: _F32, mask: _U8, iterations: int = 100) -> _F32: ...
def tonemap_reinhard(hdr: _F64, gamma: float = 2.2) -> _F32: ...
def fast_nl_means_denoising(
    image: _F32, h: float, template_window: int = 7, search_window: int = 21
) -> _F32: ...
