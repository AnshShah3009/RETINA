from collections.abc import Sequence
from typing import Literal, final

import numpy as np
from numpy.typing import NDArray

from .features import KeyPoints

__all__ = ["PhotoReconstruction", "Reconstruction", "map_photos", "map_views"]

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

@final
class PhotoReconstruction:
    @property
    def maps(self) -> list[Reconstruction]: ...
    @property
    def camera_matrices(self) -> NDArray[np.float64]: ...
    @property
    def dist_coeffs(self) -> NDArray[np.float64]: ...
    @property
    def camera_of(self) -> NDArray[np.int64]: ...
    @property
    def converged(self) -> bool: ...

def map_photos(
    features: Sequence[tuple[KeyPoints, NDArray[np.uint8]]],
    sizes: tuple[int, int] | Sequence[tuple[int, int]],
    camera_of: Sequence[int] | None = None,
    camera_matrices: NDArray[np.float64] | None = None,
    dist_coeffs: NDArray[np.float64] | None = None,
    refine: Literal["radial", "focal", "none"] = "radial",
    similar: int | None = None,
) -> PhotoReconstruction: ...
