from typing import TypeAlias, final

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "CharucoBoard",
    "QrCode",
    "detect_markers",
    "detect_qr_codes",
    "draw_marker",
    "draw_qr_code",
    "estimate_marker_poses",
    "marker_dictionaries",
    "read_qr_codes",
]

_U8: TypeAlias = NDArray[np.uint8]
_I64: TypeAlias = NDArray[np.int64]
_F32: TypeAlias = NDArray[np.float32]
_F64: TypeAlias = NDArray[np.float64]

@final
class CharucoBoard:
    def __new__(
        cls,
        squares: tuple[int, int],
        square_length: float,
        marker_length: float,
        dictionary: str,
    ) -> CharucoBoard: ...
    @property
    def points(self) -> _F32: ...
    def draw(self, size: tuple[int, int], margin: int = 0) -> _U8: ...
    def detect(
        self, image: _U8, min_markers: int = 2, recover_markers: bool = False
    ) -> tuple[_F64, _I64]: ...

@final
class QrCode:
    @property
    def data(self) -> bytes: ...
    @property
    def text(self) -> str | None: ...
    @property
    def corners(self) -> _F64: ...
    @property
    def version(self) -> int: ...
    @property
    def error_correction(self) -> str: ...
    @property
    def corrected(self) -> int: ...
    @property
    def part(self) -> tuple[int, int, int] | None: ...

def marker_dictionaries() -> dict[str, tuple[int, int]]: ...
def draw_marker(dictionary: str, id: int, size: int, margin: int = 0) -> _U8: ...
def detect_markers(
    image: _U8,
    dictionary: str,
    refine: bool = True,
    error_correction_rate: float = 0.6,
    min_perimeter_rate: float = 0.03,
) -> tuple[_F64, _I64, _F32]: ...
def estimate_marker_poses(
    corners: _F32 | _F64,
    marker_length: float,
    camera_matrix: _F64,
    dist_coeffs: _F64 | None = None,
    fisheye: bool = False,
) -> tuple[_F64, _F64]: ...
def read_qr_codes(image: _U8) -> list[QrCode]: ...
def detect_qr_codes(image: _U8) -> _F64: ...
def draw_qr_code(
    data: str | bytes,
    error_correction: str = "L",
    module_size: int = 8,
    quiet_zone: int = 4,
    version: int | None = None,
    mask: int | None = None,
) -> _U8: ...
