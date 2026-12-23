from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "adaptive_threshold",
    "approx_poly_dp",
    "arc_length",
    "bilateral_filter",
    "blur",
    "bounding_rect",
    "canny",
    "clahe",
    "connected_components",
    "contour_area",
    "convex_hull",
    "corner_subpix",
    "cvt_color",
    "dilate",
    "distance_transform",
    "equalize_hist",
    "erode",
    "filter2d",
    "find_contours",
    "fit_ellipse",
    "gaussian_blur",
    "histogram",
    "hough_circles",
    "hough_lines",
    "hough_lines_p",
    "is_contour_convex",
    "laplacian",
    "local_threshold",
    "match_template",
    "min_area_rect",
    "moments",
    "morphology_ex",
    "pyr_down",
    "pyr_up",
    "remap",
    "resize",
    "rotation_matrix_2d",
    "scharr",
    "sep_filter2d",
    "skeletonize",
    "sobel",
    "structuring_element",
    "threshold",
    "threshold_otsu",
    "warp_affine",
    "warp_perspective",
]

_U8: TypeAlias = NDArray[np.uint8]
_I32: TypeAlias = NDArray[np.int32]
_F32: TypeAlias = NDArray[np.float32]
_F64: TypeAlias = NDArray[np.float64]
_Border: TypeAlias = Literal["constant", "replicate", "reflect", "reflect101", "wrap"]
_Interpolation: TypeAlias = Literal["nearest", "linear", "cubic", "area", "lanczos4"]
_Threshold: TypeAlias = Literal["binary", "binary_inv", "trunc", "tozero", "tozero_inv"]
_BinaryThreshold: TypeAlias = Literal["binary", "binary_inv"]
_RotatedRect: TypeAlias = tuple[tuple[float, float], tuple[float, float], float]

# Filters

def blur(
    image: _U8,
    ksize: tuple[int, int],
    border: _Border = "reflect101",
    border_value: int = 0,
) -> _U8: ...
def gaussian_blur(
    image: _U8,
    ksize: tuple[int, int],
    sigma_x: float = 0.0,
    sigma_y: float = 0.0,
    border: _Border = "reflect101",
    border_value: int = 0,
) -> _U8: ...
def bilateral_filter(image: _U8, d: int, sigma_color: float, sigma_space: float) -> _U8: ...
def filter2d(
    image: _U8, kernel: _F32, border: _Border = "reflect101", border_value: int = 0
) -> _U8: ...
def sep_filter2d(
    image: _U8,
    kernel_x: _F32,
    kernel_y: _F32,
    border: _Border = "reflect101",
    border_value: int = 0,
) -> _U8: ...
def sobel(
    image: _U8,
    dx: int,
    dy: int,
    ksize: int = 3,
    scale: float = 1.0,
    delta: float = 0.0,
    border: _Border = "reflect101",
    border_value: int = 0,
) -> _U8: ...
def scharr(
    image: _U8,
    dx: int,
    dy: int,
    scale: float = 1.0,
    delta: float = 0.0,
    border: _Border = "reflect101",
    border_value: int = 0,
) -> _U8: ...
def laplacian(image: _U8, border: _Border = "reflect101", border_value: int = 0) -> _U8: ...
def canny(image: _U8, low: float, high: float, l2_gradient: bool = False) -> _U8: ...
def structuring_element(
    shape: Literal["rect", "ellipse", "cross"], ksize: tuple[int, int]
) -> _U8: ...
def erode(image: _U8, kernel: _U8 | None = None, iterations: int = 1) -> _U8: ...
def dilate(image: _U8, kernel: _U8 | None = None, iterations: int = 1) -> _U8: ...
def morphology_ex(
    image: _U8,
    op: Literal["open", "close", "gradient", "tophat", "blackhat"],
    kernel: _U8 | None = None,
    iterations: int = 1,
) -> _U8: ...
def skeletonize(image: _U8) -> _U8: ...

# Geometric transforms

def resize(image: _U8, size: tuple[int, int], interpolation: _Interpolation = "linear") -> _U8: ...
def warp_affine(
    image: _U8,
    matrix: _F64,
    size: tuple[int, int],
    interpolation: _Interpolation = "linear",
    border: _Border = "constant",
    border_value: int = 0,
) -> _U8: ...
def warp_perspective(
    image: _U8,
    matrix: _F64,
    size: tuple[int, int],
    interpolation: _Interpolation = "linear",
    border: _Border = "constant",
    border_value: int = 0,
) -> _U8: ...
def remap(
    image: _U8,
    map_x: _F32,
    map_y: _F32,
    interpolation: _Interpolation = "linear",
    border: _Border = "constant",
    border_value: int = 0,
) -> _U8: ...
def rotation_matrix_2d(center: tuple[float, float], angle: float, scale: float = 1.0) -> _F64: ...
def pyr_down(image: _U8) -> _U8: ...
def pyr_up(image: _U8) -> _U8: ...

# Thresholds, histograms, color and template matching

def threshold(
    image: _U8, thresh: int, max_value: int = 255, kind: _Threshold = "binary"
) -> _U8: ...
def threshold_otsu(
    image: _U8, max_value: int = 255, kind: _Threshold = "binary"
) -> tuple[int, _U8]: ...
def adaptive_threshold(
    image: _U8,
    max_value: int = 255,
    method: Literal["mean", "gaussian"] = "mean",
    kind: _BinaryThreshold = "binary",
    block_size: int = 11,
    c: float = 2.0,
) -> _U8: ...
def local_threshold(
    image: _U8,
    method: Literal["sauvola", "niblack"] = "sauvola",
    block_size: int = 25,
    k: float = 0.2,
    r: float = 128.0,
    max_value: int = 255,
    kind: _BinaryThreshold = "binary",
) -> _U8: ...
def histogram(image: _U8) -> NDArray[np.uint32]: ...
def equalize_hist(image: _U8) -> _U8: ...
def clahe(image: _U8, clip_limit: float = 2.0, tile_grid: tuple[int, int] = ...) -> _U8: ...
def cvt_color(image: _U8, code: Literal["gray2rgb", "gray2bgr", "rgb2gray", "bgr2gray"]) -> _U8: ...
def match_template(
    image: _U8,
    template: _U8,
    method: Literal[
        "sqdiff", "sqdiff_normed", "ccorr", "ccorr_normed", "ccoeff", "ccoeff_normed"
    ] = "ccoeff_normed",
) -> _F32: ...

# Shapes

def find_contours(
    image: _U8,
    mode: Literal["external", "list", "ccomp", "tree"] = "external",
    method: Literal["simple", "none"] = "simple",
) -> tuple[list[_I32], _I32]: ...
def contour_area(contour: _I32) -> float: ...
def arc_length(contour: _I32, closed: bool = True) -> float: ...
def bounding_rect(contour: _I32) -> tuple[int, int, int, int]: ...
def convex_hull(contour: _I32) -> _I32: ...
def is_contour_convex(contour: _I32) -> bool: ...
def approx_poly_dp(contour: _I32, epsilon: float, closed: bool = True) -> _I32: ...
def min_area_rect(contour: _I32) -> _RotatedRect: ...
def fit_ellipse(points: _F64) -> _RotatedRect: ...
def moments(contour: _I32) -> dict[str, float]: ...
def connected_components(
    image: _U8, connectivity: Literal[4, 8] = 8
) -> tuple[_I32, _I32, _F64]: ...
def distance_transform(image: _U8, metric: Literal["l2", "l1", "chessboard"] = "l2") -> _F32: ...
def hough_lines(edges: _U8, rho: float, theta: float, threshold: int) -> _F32: ...
def hough_lines_p(
    edges: _U8,
    rho: float,
    theta: float,
    threshold: int,
    min_line_length: float = 0.0,
    max_line_gap: float = 0.0,
) -> _F32: ...
def hough_circles(
    image: _U8,
    dp: float = 1.0,
    min_dist: float = 10.0,
    canny_threshold: int = 100,
    threshold: int = 100,
    min_radius: int = 0,
    max_radius: int = 0,
) -> _F32: ...
def corner_subpix(
    image: _U8,
    corners: _F64,
    window: tuple[int, int] = ...,
    max_iterations: int = 30,
    epsilon: float = 0.01,
) -> _F64: ...
