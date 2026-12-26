from collections.abc import Sequence
from typing import final

import numpy as np
from numpy.typing import NDArray

from .features import KeyPoints
from .sfm import Reconstruction

__all__ = ["LandmarkMap", "Location", "build_map", "map_from_reconstruction"]

@final
class LandmarkMap:
    @property
    def points(self) -> NDArray[np.float32]: ...
    @property
    def observations(self) -> NDArray[np.int64]: ...
    def localize(
        self,
        keypoints: KeyPoints,
        descriptors: NDArray[np.uint8],
        size: tuple[int, int],
        camera_matrix: NDArray[np.float64],
        dist_coeffs: NDArray[np.float64] | None = None,
        fisheye: bool = False,
        candidates: int = 10,
        min_inliers: int = 12,
    ) -> Location | None: ...
    def __len__(self, /) -> int: ...

@final
class Location:
    @property
    def pose(self) -> NDArray[np.float64]: ...
    @property
    def inliers(self) -> NDArray[np.int64]: ...
    @property
    def views(self) -> NDArray[np.int64]: ...
    @property
    def error(self) -> float: ...
    @property
    def position_std(self) -> float: ...
    @property
    def rotation_std(self) -> float: ...

def build_map(
    features: Sequence[tuple[KeyPoints, NDArray[np.uint8]]],
    poses: Sequence[NDArray[np.float64]] | NDArray[np.float64],
    size: tuple[int, int],
    camera_matrix: NDArray[np.float64],
    dist_coeffs: NDArray[np.float64] | None = None,
    fisheye: bool = False,
    neighbors: int = 30,
) -> LandmarkMap: ...
def map_from_reconstruction(
    reconstruction: Reconstruction,
    features: Sequence[tuple[KeyPoints, NDArray[np.uint8]]],
    size: tuple[int, int],
    camera_matrix: NDArray[np.float64],
    dist_coeffs: NDArray[np.float64] | None = None,
    fisheye: bool = False,
) -> LandmarkMap: ...
