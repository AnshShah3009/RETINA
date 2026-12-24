from collections.abc import Sequence
from typing import final

import numpy as np
from numpy.typing import NDArray

from .features import KeyPoints

__all__ = ["Reconstruction", "map_views"]

@final
class Reconstruction:
    @property
    def views(self) -> NDArray[np.int64]: ...
    @property
    def poses(self) -> NDArray[np.float64]: ...
    @property
    def points(self) -> NDArray[np.float32]: ...
    @property
    def observations(self) -> NDArray[np.int64]: ...
    def __len__(self, /) -> int: ...

def map_views(
    features: Sequence[tuple[KeyPoints, NDArray[np.uint8]]],
    size: tuple[int, int],
    camera_matrix: NDArray[np.float64],
    dist_coeffs: NDArray[np.float64] | None = None,
    fisheye: bool = False,
    window: int = 5,
) -> list[Reconstruction]: ...
