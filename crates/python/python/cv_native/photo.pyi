from collections.abc import Sequence
from typing import Literal, TypeAlias, final

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "Panorama",
    "StitchAlignment",
    "Stitcher",
    "fast_nl_means_denoising",
    "inpaint_ns",
    "inpaint_telea",
    "tonemap_reinhard",
]

_U8: TypeAlias = NDArray[np.uint8]
_F32: TypeAlias = NDArray[np.float32]
_F64: TypeAlias = NDArray[np.float64]
_I64: TypeAlias = NDArray[np.int64]

@final
class Stitcher:
    def __new__(
        cls,
        mode: Literal["panorama", "scans"] = "panorama",
        *,
        projection: Literal["spherical", "cylindrical", "plane"] = "spherical",
        focal_length: float | Literal["per_image", "shared"] | None = None,
        level: bool = True,
        exposure: Literal["none", "gain", "channels", "blocks", "channel_blocks"] | None = None,
        seams: Literal["graph_cut", "voronoi"] = "graph_cut",
        blend: Literal["multiband", "feather", "hard"] = "multiband",
        bands: int = 5,
        feather_radius: int = 20,
        registration_megapixels: float = 0.6,
        seam_megapixels: float = 0.1,
        output_megapixels: float | None = None,
        features: int = 1500,
        confidence: float = 1.0,
        match_window: int | None = None,
    ) -> Stitcher: ...
    def stitch(self, images: Sequence[_U8]) -> Panorama: ...
    def align(self, images: Sequence[_U8]) -> list[StitchAlignment]: ...
    def compose(self, images: Sequence[_U8], alignment: StitchAlignment) -> Panorama: ...

@final
class StitchAlignment:
    @property
    def images(self) -> _I64: ...
    @property
    def intrinsics(self) -> _F64: ...
    @property
    def rotations(self) -> _F64: ...
    @property
    def rms_error(self) -> float: ...

@final
class Panorama:
    @property
    def image(self) -> _U8: ...
    @property
    def mask(self) -> _U8: ...
    @property
    def alignment(self) -> StitchAlignment: ...
    def largest_rectangle(self) -> tuple[int, int, int, int]: ...
    def cropped(self) -> _U8: ...
    def locate(self, image: int, xy: _F64) -> _F64: ...

def inpaint_telea(image: _F32, mask: _U8, radius: float = 3.0) -> _F32: ...
def inpaint_ns(image: _F32, mask: _U8, iterations: int = 100) -> _F32: ...
def tonemap_reinhard(hdr: _F64, gamma: float = 2.2) -> _F32: ...
def fast_nl_means_denoising(
    image: _F32, h: float, template_window: int = 7, search_window: int = 21
) -> _F32: ...
