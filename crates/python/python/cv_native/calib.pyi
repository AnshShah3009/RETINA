from collections.abc import Sequence
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "calibrate_camera",
    "calibrate_fisheye_camera",
    "chessboard_points",
    "corner_subpix",
    "find_chessboard_corners",
    "find_essential_matrix",
    "find_fundamental_matrix",
    "find_homography",
    "optimal_camera_matrix",
    "optimal_fisheye_camera_matrix",
    "project_points",
    "recover_pose",
    "solve_pnp",
    "solve_pnp_ransac",
    "triangulate_points",
    "undistort_image",
    "undistort_maps",
    "undistort_points",
]

_U8: TypeAlias = NDArray[np.uint8]
_F32: TypeAlias = NDArray[np.float32]
_F64: TypeAlias = NDArray[np.float64]
_Bool: TypeAlias = NDArray[np.bool_]
_Points: TypeAlias = _F32 | _F64
_Scoring: TypeAlias = Literal["msac", "magsac", "ransac", "lmeds"]
_Coefficient: TypeAlias = Literal[
    "k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4", "tau_x", "tau_y"
]

def chessboard_points(pattern_size: tuple[int, int], square_size: float = 1.0) -> _F32: ...
def find_chessboard_corners(image: _U8, pattern_size: tuple[int, int]) -> _F64 | None: ...
def corner_subpix(
    image: _U8,
    corners: _Points,
    window: int = 5,
    max_iterations: int = 30,
    epsilon: float = 0.001,
) -> _F64: ...
def calibrate_camera(
    object_points: _Points | Sequence[_Points],
    image_points: Sequence[_Points] | NDArray[Any],
    size: tuple[int, int],
    rational: bool = False,
    thin_prism: bool = False,
    tilted: bool = False,
    zero_tangential: bool = False,
    fix_k3: bool = False,
    fix_aspect_ratio: float | None = None,
    fix_principal_point: tuple[float, float] | None = None,
    camera_matrix: _F64 | None = None,
    dist_coeffs: _F64 | None = None,
    fix_focal_length: bool = False,
    fix_coefficients: Sequence[_Coefficient] = (),
) -> tuple[_F64, _F64, _F64, float]: ...
def calibrate_fisheye_camera(
    object_points: _Points | Sequence[_Points],
    image_points: Sequence[_Points] | NDArray[Any],
    size: tuple[int, int],
) -> tuple[_F64, _F64, _F64, float]: ...
def project_points(
    points: _Points,
    pose: _F64,
    camera_matrix: _F64,
    dist_coeffs: _F64 | None = None,
    fisheye: bool = False,
) -> _F64: ...
def undistort_points(
    points: _Points, camera_matrix: _F64, dist_coeffs: _F64, fisheye: bool = False
) -> _F64: ...
def undistort_maps(
    camera_matrix: _F64,
    dist_coeffs: _F64,
    size: tuple[int, int],
    rectification: _F64 | None = None,
    new_camera_matrix: _F64 | None = None,
    fisheye: bool = False,
) -> tuple[_F32, _F32]: ...
def undistort_image(
    image: _U8,
    camera_matrix: _F64,
    dist_coeffs: _F64,
    new_camera_matrix: _F64 | None = None,
    fisheye: bool = False,
) -> _U8: ...
def optimal_camera_matrix(
    camera_matrix: _F64,
    dist_coeffs: _F64,
    size: tuple[int, int],
    alpha: float = 0.0,
    new_size: tuple[int, int] | None = None,
    center_principal_point: bool = False,
) -> tuple[_F64, tuple[int, int, int, int]]: ...
def optimal_fisheye_camera_matrix(
    camera_matrix: _F64,
    dist_coeffs: _F64,
    size: tuple[int, int],
    balance: float = 0.0,
    new_size: tuple[int, int] | None = None,
    fov_scale: float = 1.0,
) -> _F64: ...
def solve_pnp(
    object_points: _Points,
    image_points: _Points,
    camera_matrix: _F64,
    dist_coeffs: _F64 | None = None,
    fisheye: bool = False,
) -> _F64: ...
def solve_pnp_ransac(
    object_points: _Points,
    image_points: _Points,
    camera_matrix: _F64,
    dist_coeffs: _F64 | None = None,
    fisheye: bool = False,
    threshold: float = 3.0,
    confidence: float = 0.999,
    max_iterations: int = 5000,
    scoring: _Scoring = "msac",
) -> tuple[_F64, _Bool]: ...
def find_homography(
    source: _Points,
    target: _Points,
    threshold: float = 3.0,
    confidence: float = 0.999,
    max_iterations: int = 5000,
    scoring: _Scoring = "msac",
) -> tuple[_F64, _Bool]: ...
def find_fundamental_matrix(
    points1: _Points,
    points2: _Points,
    threshold: float = 1.0,
    confidence: float = 0.999,
    max_iterations: int = 5000,
    scoring: _Scoring = "msac",
) -> tuple[_F64, _Bool]: ...
def find_essential_matrix(
    points1: _Points,
    points2: _Points,
    camera_matrix: _F64,
    threshold: float = 1.0,
    confidence: float = 0.999,
    max_iterations: int = 5000,
    scoring: _Scoring = "msac",
) -> tuple[_F64, _Bool]: ...
def recover_pose(
    essential: _F64, points1: _Points, points2: _Points, camera_matrix: _F64
) -> _F64: ...
def triangulate_points(
    projection1: _F64, projection2: _F64, points1: _Points, points2: _Points
) -> _F32: ...
