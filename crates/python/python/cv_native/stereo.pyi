from collections.abc import Sequence
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "calibrate_cameras",
    "calibrate_stereo",
    "disparity_sgm",
    "disparity_to_points",
    "filter_speckles",
    "rectify_stereo",
]

_U8: TypeAlias = NDArray[np.uint8]
_F32: TypeAlias = NDArray[np.float32]
_F64: TypeAlias = NDArray[np.float64]
_Points: TypeAlias = _F32 | _F64
_Rectangle: TypeAlias = tuple[int, int, int, int]
_Coefficient: TypeAlias = Literal[
    "k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4", "tau_x", "tau_y"
]

def calibrate_cameras(
    object_points: _Points | Sequence[_Points],
    image_points: Sequence[Sequence[_Points | None]],
    sizes: Sequence[tuple[int, int]] | None = None,
    cameras: Sequence[tuple[_F64, _F64 | None]] | None = None,
    fisheye: bool | Sequence[bool] | None = None,
    refine_cameras: bool = False,
    rational: bool = False,
    thin_prism: bool = False,
    tilted: bool = False,
    fix_coefficients: Sequence[_Coefficient] = (),
    outlier_scale: float | None = None,
) -> tuple[
    _F64, float, list[tuple[_F64, _F64]], _F64, _F64, list[tuple[_F64, _F64, _F64]]
]: ...
def calibrate_stereo(
    object_points: _Points | Sequence[_Points],
    left_points: Sequence[_Points] | NDArray[Any],
    right_points: Sequence[_Points] | NDArray[Any],
    left_camera_matrix: _F64,
    left_dist_coeffs: _F64 | None,
    right_camera_matrix: _F64,
    right_dist_coeffs: _F64 | None,
    fisheye: bool = False,
    refine_cameras: bool = False,
    rational: bool = False,
    thin_prism: bool = False,
    tilted: bool = False,
    fix_coefficients: Sequence[_Coefficient] = (),
) -> tuple[_F64, float, tuple[_F64, _F64], tuple[_F64, _F64]]: ...
def rectify_stereo(
    left_camera_matrix: _F64,
    left_dist_coeffs: _F64 | None,
    right_camera_matrix: _F64,
    right_dist_coeffs: _F64 | None,
    size: tuple[int, int],
    pose: _F64,
    alpha: float | None = 0.0,
    new_size: tuple[int, int] | None = None,
    zero_disparity: bool = True,
    fisheye: bool = False,
) -> tuple[_F64, _F64, _F64, _F64, _F64, _Rectangle, _Rectangle]: ...
def disparity_sgm(
    left: _U8,
    right: _U8,
    max_disparity: int = 64,
    min_disparity: int = 0,
    p1: int = 12,
    p2: int = 60,
    uniqueness_ratio: int = 5,
    max_left_right_difference: int | None = 1,
    speckle_size: int = 100,
) -> _F32: ...
def disparity_to_points(disparity: _F32, q: _F64) -> _F32: ...
def filter_speckles(disparity: _F32, max_size: int = 100, max_step: float = 1.0) -> _F32: ...
