import os
from typing import Literal, final

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "BackgroundSubtractor",
    "KalmanFilter",
    "ObjectTracker",
    "VideoCapture",
    "VideoWriter",
    "align_images",
    "dense_flow",
    "track_points",
]

_Box = tuple[float, float, float, float]
_Floats = NDArray[np.float32] | NDArray[np.float64]

@final
class VideoCapture:
    def __new__(cls, path: str | os.PathLike[str], color: bool = False) -> VideoCapture: ...
    @property
    def size(self) -> tuple[int, int] | None: ...
    @property
    def frame_rate(self) -> float | None: ...
    @property
    def frame_count(self) -> int | None: ...
    @property
    def position(self) -> int | None: ...
    @property
    def timestamp(self) -> float | None: ...
    def read(self) -> NDArray[np.uint8] | None: ...
    def seek(self, frame: int) -> None: ...
    def seek_time(self, seconds: float) -> None: ...
    def is_opened(self) -> bool: ...
    def __iter__(self, /) -> VideoCapture: ...
    def __next__(self, /) -> NDArray[np.uint8]: ...

@final
class VideoWriter:
    def __new__(
        cls,
        path: str | os.PathLike[str],
        size: tuple[int, int],
        frame_rate: float,
        codec: Literal["h264", "h265", "vp9", "av1", "mpeg4", "mjpeg", "ffv1"] = "h264",
        quality: int | None = None,
        bitrate: int | None = None,
    ) -> VideoWriter: ...
    def write(self, frame: NDArray[np.uint8]) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> VideoWriter: ...
    def __exit__(self, *_error: object) -> None: ...

@final
class BackgroundSubtractor:
    def __new__(
        cls, history: int = 500, var_threshold: float = 16.0, detect_shadows: bool = True
    ) -> BackgroundSubtractor: ...
    def apply(
        self, image: NDArray[np.uint8], learning_rate: float | None = None
    ) -> NDArray[np.uint8]: ...

@final
class ObjectTracker:
    def __new__(
        cls, image: NDArray[np.uint8], box: _Box, method: Literal["kcf", "mosse"] = "kcf"
    ) -> ObjectTracker: ...
    def update(self, image: NDArray[np.uint8]) -> _Box | None: ...

@final
class KalmanFilter:
    def __new__(
        cls,
        transition: _Floats,
        measurement: _Floats,
        process_noise: _Floats,
        measurement_noise: _Floats,
        control: _Floats | None = None,
        state: _Floats | None = None,
        covariance: _Floats | None = None,
    ) -> KalmanFilter: ...
    @property
    def state(self) -> NDArray[np.float64]: ...
    @property
    def covariance(self) -> NDArray[np.float64]: ...
    @property
    def gain(self) -> NDArray[np.float64]: ...
    def predict(self, control: _Floats | None = None) -> NDArray[np.float64]: ...
    def correct(self, measurement: _Floats) -> NDArray[np.float64]: ...

def track_points(
    previous: NDArray[np.uint8],
    next: NDArray[np.uint8],
    points: _Floats,
    window_size: int = 21,
    levels: int = 3,
    max_iterations: int = 30,
    epsilon: float = 0.01,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]: ...
def dense_flow(
    previous: NDArray[np.uint8],
    next: NDArray[np.uint8],
    pyramid_scale: float = 0.5,
    levels: int = 3,
    window_size: int = 15,
    iterations: int = 3,
    poly_n: int = 5,
    poly_sigma: float = 1.2,
) -> NDArray[np.float32]: ...
def align_images(
    reference: NDArray[np.uint8],
    sample: NDArray[np.uint8],
    motion: Literal["translation", "euclidean", "affine", "homography"] = "affine",
    initial: NDArray[np.float64] | None = None,
    levels: int = 4,
    max_iterations: int = 50,
    epsilon: float = 1e-6,
    smooth: bool = True,
    reference_mask: NDArray[np.uint8] | None = None,
    sample_mask: NDArray[np.uint8] | None = None,
) -> tuple[NDArray[np.float64], float]: ...
