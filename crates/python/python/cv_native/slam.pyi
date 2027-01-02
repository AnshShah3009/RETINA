from typing import final

import numpy as np
from numpy.typing import NDArray

from cv_native.optimize import ImuNoise

__all__ = ["InertialState", "Slam"]

@final
class InertialState:
    @property
    def time(self) -> float: ...
    @property
    def pose(self) -> NDArray[np.float64]: ...
    @property
    def velocity(self) -> NDArray[np.float64]: ...
    @property
    def bias(self) -> NDArray[np.float64]: ...
    @property
    def gravity(self) -> NDArray[np.float64]: ...

@final
class Slam:
    def __new__(
        cls,
        size: tuple[int, int],
        camera_matrix: NDArray[np.float64],
        dist_coeffs: NDArray[np.float64] | None = None,
        fisheye: bool = False,
    ) -> Slam: ...
    def process_frame(
        self, image: NDArray[np.uint8], depth: NDArray[np.float32] | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...
    def process_stereo(
        self,
        left: NDArray[np.uint8],
        right: NDArray[np.uint8],
        baseline: float,
        max_disparity: int = 128,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...
    def set_imu(
        self,
        body_from_camera: NDArray[np.float64] | None = None,
        noise: ImuNoise | None = None,
        gravity: float = 9.81,
    ) -> None: ...
    def feed_imu(
        self,
        times: NDArray[np.float64],
        gyro: NDArray[np.float64],
        accel: NDArray[np.float64],
        frame_time: float,
    ) -> None: ...
    @property
    def inertial_state(self) -> InertialState | None: ...
    def finish(self) -> None: ...
    def trajectory(self) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...
    @property
    def num_loops(self) -> int: ...
    @property
    def num_map_points(self) -> int: ...
    @property
    def num_keyframes(self) -> int: ...
