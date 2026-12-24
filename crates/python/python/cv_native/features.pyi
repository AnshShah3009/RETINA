from typing import Any, Literal, SupportsIndex, TypeAlias, final, overload

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "KeyPoint",
    "KeyPoints",
    "akaze_detect_and_compute",
    "brief_compute",
    "fast_detect",
    "flann_match",
    "gftt_detect",
    "harris_detect",
    "knn_match",
    "lbd_compute",
    "linear_assignment",
    "match_descriptors",
    "orb_detect_and_compute",
    "sift_detect_and_compute",
]

_U8: TypeAlias = NDArray[np.uint8]
_I32: TypeAlias = NDArray[np.int32]
_I64: TypeAlias = NDArray[np.int64]
_F32: TypeAlias = NDArray[np.float32]
_F64: TypeAlias = NDArray[np.float64]

@final
class KeyPoint:
    @property
    def x(self) -> float: ...
    @property
    def y(self) -> float: ...
    @property
    def size(self) -> float: ...
    @property
    def angle(self) -> float: ...
    @property
    def response(self) -> float: ...
    @property
    def octave(self) -> int: ...
    @property
    def class_id(self) -> int: ...
    def __eq__(self, value: object, /) -> bool: ...

@final
class KeyPoints:
    def __new__(
        cls,
        xy: _F64,
        size: _F64 | None = None,
        angle: _F64 | None = None,
        response: _F64 | None = None,
        octave: _I32 | None = None,
        class_id: _I32 | None = None,
    ) -> KeyPoints: ...
    @property
    def xy(self) -> _F64: ...
    @property
    def size(self) -> _F64: ...
    @property
    def angle(self) -> _F64: ...
    @property
    def response(self) -> _F64: ...
    @property
    def octave(self) -> _I32: ...
    @property
    def class_id(self) -> _I32: ...
    def __len__(self, /) -> int: ...
    @overload  # An array of one integer has __index__ too.
    def __getitem__(self, key: SupportsIndex, /) -> KeyPoint: ...  # type: ignore[overload-overlap]
    @overload
    def __getitem__(self, key: slice | list[int] | NDArray[Any], /) -> KeyPoints: ...

def fast_detect(image: _U8, threshold: int = 20, nonmax_suppression: bool = True) -> KeyPoints: ...
def harris_detect(
    image: _U8, threshold: float, block_size: int = 3, ksize: int = 3, k: float = 0.04
) -> KeyPoints: ...
def gftt_detect(
    image: _U8,
    max_corners: int = 1000,
    quality_level: float = 0.01,
    min_distance: float = 5.0,
    block_size: int = 3,
    ksize: int = 3,
) -> KeyPoints: ...
def orb_detect_and_compute(
    image: _U8,
    n_features: int = 500,
    scale_factor: float = 1.2,
    n_levels: int = 8,
    fast_threshold: int = 20,
    even_spread: int | None = None,
) -> tuple[KeyPoints, _U8]: ...
def sift_detect_and_compute(
    image: _U8,
    n_features: int = 0,
    n_layers: int = 3,
    contrast_threshold: float = 0.04,
    edge_threshold: float = 10.0,
    sigma: float = 1.6,
    n_octaves: int = 4,
    upsample: bool = True,
    root: bool = False,
) -> tuple[KeyPoints, _U8]: ...
def akaze_detect_and_compute(
    image: _U8,
    threshold: float = 0.001,
    n_octaves: int = 4,
    n_sublevels: int = 4,
    diffusivity: Literal["pm_g1", "pm_g2", "weickert", "charbonnier"] = "pm_g2",
) -> tuple[KeyPoints, _U8]: ...
def brief_compute(
    image: _U8, keypoints: KeyPoints, n_bytes: Literal[16, 32, 64] = 32
) -> tuple[KeyPoints, _U8]: ...
def lbd_compute(image: _U8, segments: _F32, bandwidth: int = 7) -> _U8: ...
def match_descriptors(
    query: _U8,
    train: _U8,
    norm: Literal["hamming", "l2"] = "hamming",
    ratio: float | None = None,
    cross_check: bool = False,
) -> tuple[_I64, _F32]: ...
def knn_match(query: _U8, train: _U8, k: int = 2) -> tuple[_I64, _F32]: ...
def flann_match(query: _U8, train: _U8, ratio: float | None = None) -> tuple[_I64, _F32]: ...
def linear_assignment(cost: _F64) -> _I64: ...
