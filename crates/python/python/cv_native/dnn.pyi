import os
from collections.abc import Iterable, Sequence
from typing import Any, Literal, TypeAlias, final

import numpy as np
from numpy.typing import NDArray

__all__ = ["Net", "TensorInfo", "blob_from_images", "blob_to_image"]

_Resize: TypeAlias = Literal["stretch", "crop", "letterbox"]
_PerPlane: TypeAlias = tuple[float, float, float] | Sequence[float] | NDArray[Any]

@final
class TensorInfo:
    @property
    def name(self) -> str: ...
    @property
    def dtype(self) -> np.dtype[Any]: ...
    @property
    def shape(self) -> tuple[int | None, ...]: ...

@final
class Net:
    def __new__(
        cls,
        model: str | os.PathLike[str] | bytes,
        *,
        input_shapes: dict[str, Sequence[int]] | None = None,
        threads: int | None = None,
    ) -> Net: ...
    @property
    def inputs(self) -> list[TensorInfo]: ...
    @property
    def outputs(self) -> list[TensorInfo]: ...
    def run(self, inputs: NDArray[Any] | dict[str, NDArray[Any]]) -> dict[str, NDArray[Any]]: ...

def blob_from_images(
    images: NDArray[np.uint8] | Iterable[NDArray[np.uint8]],
    scale: float = 1.0,
    size: tuple[int, int] | None = None,
    mean: _PerPlane = (0.0, 0.0, 0.0),
    std: _PerPlane = (1.0, 1.0, 1.0),
    order: Literal["rgb", "bgr", "gray"] = "rgb",
    resize: _Resize = "stretch",
    fill: tuple[int, int, int] | Sequence[int] = (0, 0, 0),
) -> NDArray[np.float32]: ...
def blob_to_image(
    points: NDArray[np.float64],
    image_size: tuple[int, int],
    size: tuple[int, int],
    resize: _Resize = "stretch",
) -> NDArray[np.float64]: ...
