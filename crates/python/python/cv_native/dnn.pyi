from typing import final

from .runtime import WorkloadHint

__all__ = ["PyDnnNet"]

@final
class PyDnnNet:
    def __new__(cls, path: str, hint: WorkloadHint) -> PyDnnNet: ...
    def forward(self, image: list[int], width: int, height: int) -> list[list[float]]: ...
