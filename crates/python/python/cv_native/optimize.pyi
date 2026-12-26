from collections.abc import Callable, Sequence
from typing import Literal, TypeAlias, final

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "FactorGraph",
    "ImuInitialization",
    "ImuNoise",
    "Isam2",
    "PreintegratedImu",
    "initialize_imu",
    "linear_regression",
    "minimize_nelder_mead",
    "preintegrate_imu",
    "solve_cg",
]

_I64: TypeAlias = NDArray[np.int64]
_F64: TypeAlias = NDArray[np.float64]

@final
class FactorGraph:
    def __new__(cls) -> FactorGraph: ...
    def add_prior(self, key: int, value: _F64, sigma: float | _F64) -> None: ...
    def add_between(
        self, key1: int, key2: int, measurement: _F64, sigma: float | _F64
    ) -> None: ...
    def add_range(self, key1: int, key2: int, distance: float, sigma: float) -> None: ...
    def add_imu(
        self,
        first: tuple[int, int, int],
        second: tuple[int, int, int],
        imu: PreintegratedImu,
        gravity: _F64,
    ) -> None: ...
    def optimize(
        self,
        initial: dict[int, _F64],
        method: Literal["lm", "gn"] = "lm",
        max_iters: int = 100,
    ) -> dict[int, _F64]: ...
    def total_error(self, values: dict[int, _F64]) -> float: ...
    @property
    def num_factors(self) -> int: ...

@final
class Isam2:
    def __new__(cls) -> Isam2: ...
    def add_pose(self, id: int, position: _F64) -> None: ...
    def add_factor(self, from_id: int, to_id: int, measurement: _F64, sigma: float) -> None: ...
    def update(self) -> None: ...
    def optimize(self) -> None: ...
    def get_pose(self, id: int) -> _F64 | None: ...
    def get_all_poses(self) -> tuple[_I64, _F64]: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def num_factors(self) -> int: ...

@final
class ImuNoise:
    def __new__(
        cls,
        gyro: float = 1.6968e-4,
        accel: float = 2.0e-3,
        gyro_walk: float = 1.9393e-5,
        accel_walk: float = 3.0e-3,
        integration: float = 1e-5,
    ) -> ImuNoise: ...
    @property
    def gyro(self) -> float: ...
    @property
    def accel(self) -> float: ...
    @property
    def gyro_walk(self) -> float: ...
    @property
    def accel_walk(self) -> float: ...
    @property
    def integration(self) -> float: ...

@final
class PreintegratedImu:
    @property
    def duration(self) -> float: ...
    @property
    def rotation(self) -> _F64: ...
    @property
    def velocity(self) -> _F64: ...
    @property
    def position(self) -> _F64: ...
    @property
    def bias(self) -> _F64: ...
    @property
    def covariance(self) -> _F64: ...
    def with_bias(self, bias: _F64) -> PreintegratedImu: ...
    def predict(
        self, pose: _F64, velocity: _F64, gravity: _F64, bias: _F64 | None = None
    ) -> tuple[_F64, _F64]: ...

@final
class ImuInitialization:
    @property
    def bias(self) -> _F64: ...
    @property
    def gravity(self) -> _F64: ...
    @property
    def scale(self) -> float: ...
    @property
    def scale_sigma(self) -> float: ...
    @property
    def poses(self) -> _F64: ...
    @property
    def velocities(self) -> _F64: ...

def preintegrate_imu(
    times: _F64,
    gyro: _F64,
    accel: _F64,
    keyframes: _F64,
    noise: ImuNoise | None = None,
    bias: _F64 | None = None,
) -> list[PreintegratedImu]: ...
def initialize_imu(
    cameras: _F64,
    imu: Sequence[PreintegratedImu],
    body_from_camera: _F64 | None = None,
    gravity: float = 9.81,
    estimate_scale: bool = True,
    rotation_sigma: float = 1e-3,
    position_sigma: float | None = None,
    gyro_bias_sigma: float = 0.1,
    accel_bias_sigma: float = 0.1,
) -> ImuInitialization: ...
def minimize_nelder_mead(
    f: Callable[[_F64], float], x0: _F64, max_iters: int = 1000
) -> tuple[_F64, float]: ...
def solve_cg(
    row: _I64, col: _I64, data: _F64, b: _F64, max_iters: int = 1000, tolerance: float = 1e-10
) -> _F64: ...
def linear_regression(x: _F64, y: _F64) -> tuple[float, float, float]: ...
