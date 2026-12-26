import os
from collections.abc import Sequence
from typing import Any, TypeAlias, final

import numpy as np
from numpy.typing import NDArray

from .geometry import PointCloud, TriangleMesh

__all__ = [
    "ColmapCamera",
    "ColmapImage",
    "ColmapModel",
    "EurocGroundTruth",
    "LasPoints",
    "Splats",
    "associate",
    "read_colmap",
    "read_euroc_groundtruth",
    "read_euroc_images",
    "read_euroc_sensor",
    "read_kitti_poses",
    "read_kitti_times",
    "read_las",
    "read_point_cloud",
    "read_point_cloud_with_offset",
    "read_splats",
    "read_triangle_mesh",
    "read_triangle_mesh_with_offset",
    "read_tum_images",
    "read_tum_trajectory",
    "tum_camera",
    "write_colmap",
    "write_las",
    "write_point_cloud",
    "write_splats",
    "write_triangle_mesh",
    "write_tum_trajectory",
]

_Path: TypeAlias = str | os.PathLike[str]
_U8: TypeAlias = NDArray[np.uint8]
_I64: TypeAlias = NDArray[np.int64]
_F32: TypeAlias = NDArray[np.float32]
_F64: TypeAlias = NDArray[np.float64]
_Vec3: TypeAlias = tuple[float, float, float] | Sequence[float] | NDArray[Any]

# Point clouds and meshes

def read_point_cloud(path: _Path) -> PointCloud: ...
def read_point_cloud_with_offset(path: _Path) -> tuple[PointCloud, _F64]: ...
def write_point_cloud(
    path: _Path,
    cloud: PointCloud | _F32,
    *,
    ascii: bool = False,
    compressed: bool = False,
    offset: _Vec3 | None = None,
) -> None: ...
def read_triangle_mesh(path: _Path) -> TriangleMesh: ...
def read_triangle_mesh_with_offset(path: _Path) -> tuple[TriangleMesh, _F64]: ...
def write_triangle_mesh(
    path: _Path, mesh: TriangleMesh, *, ascii: bool = False, offset: _Vec3 | None = None
) -> None: ...

# Laser scans

@final
class LasPoints:
    @property
    def points(self) -> _F32: ...
    @property
    def offset(self) -> _F64: ...
    @property
    def colors(self) -> _F32 | None: ...
    @property
    def intensities(self) -> _F32 | None: ...
    @property
    def classifications(self) -> _U8 | None: ...
    @property
    def return_numbers(self) -> _U8 | None: ...
    @property
    def number_of_returns(self) -> _U8 | None: ...
    @property
    def gps_times(self) -> _F64 | None: ...
    def to_point_cloud(self) -> PointCloud: ...
    def __len__(self, /) -> int: ...

def read_las(path: _Path) -> LasPoints: ...
def write_las(
    path: _Path,
    points: PointCloud | _F32,
    *,
    colors: _F32 | None = None,
    intensities: _F32 | None = None,
    classifications: _U8 | None = None,
    return_numbers: _U8 | None = None,
    number_of_returns: _U8 | None = None,
    gps_times: _F64 | None = None,
    offset: _Vec3 | None = None,
) -> None: ...

# Gaussian splats

@final
class Splats:
    def __new__(
        cls,
        positions: _F32,
        scales: _F32,
        rotations: _F32,
        opacities: _F32,
        colors: _F32,
        sh: _F32 | None = None,
    ) -> Splats: ...
    @property
    def positions(self) -> _F32: ...
    @property
    def scales(self) -> _F32: ...
    @property
    def rotations(self) -> _F32: ...
    @property
    def opacities(self) -> _F32: ...
    @property
    def colors(self) -> _F32: ...
    @property
    def sh(self) -> _F32 | None: ...
    def __len__(self, /) -> int: ...

def read_splats(path: _Path) -> Splats: ...
def write_splats(path: _Path, splats: Splats) -> None: ...

# TUM RGB-D, KITTI odometry and EuRoC MAV

def read_tum_images(path: _Path) -> tuple[_F64, list[str]]: ...
def read_tum_trajectory(path: _Path) -> tuple[_F64, _F64]: ...
def write_tum_trajectory(path: _Path, timestamps: _F64, poses: _F64) -> None: ...
def associate(first: _F64, second: _F64, max_difference: float = 0.02) -> _I64: ...
def tum_camera(sequence: str) -> tuple[_F64, _F64 | None]: ...
def read_kitti_poses(path: _Path) -> _F64: ...
def read_kitti_times(path: _Path) -> _F64: ...
def read_euroc_images(path: _Path) -> tuple[_I64, list[str]]: ...
def read_euroc_sensor(path: _Path) -> tuple[_I64, _F64]: ...

@final
class EurocGroundTruth:
    @property
    def timestamps(self) -> _I64: ...
    @property
    def poses(self) -> _F64: ...
    @property
    def velocities(self) -> _F64: ...
    @property
    def gyro_biases(self) -> _F64: ...
    @property
    def accel_biases(self) -> _F64: ...
    def __len__(self, /) -> int: ...

def read_euroc_groundtruth(path: _Path) -> EurocGroundTruth: ...

# COLMAP

@final
class ColmapCamera:
    def __new__(
        cls, id: int, model: str, size: tuple[int, int], params: _F64
    ) -> ColmapCamera: ...
    @property
    def id(self) -> int: ...
    @property
    def model(self) -> str: ...
    @property
    def size(self) -> tuple[int, int]: ...
    @property
    def params(self) -> _F64: ...
    @property
    def camera_matrix(self) -> _F64 | None: ...

@final
class ColmapImage:
    def __new__(
        cls,
        id: int,
        name: str,
        camera_id: int,
        world_to_camera: _F64,
        keypoints: _F64 | _F32 | None = None,
    ) -> ColmapImage: ...
    @property
    def id(self) -> int: ...
    @property
    def name(self) -> str: ...
    @property
    def camera_id(self) -> int: ...
    @property
    def world_to_camera(self) -> _F64: ...
    @property
    def keypoints(self) -> _F64: ...
    @property
    def point_ids(self) -> _I64: ...

@final
class ColmapModel:
    def __new__(
        cls,
        cameras: Sequence[ColmapCamera],
        images: Sequence[ColmapImage],
        points: _F64 | _F32,
        *,
        colors: _U8 | None = None,
        errors: _F64 | None = None,
        point_ids: _I64 | None = None,
        observations: _I64 | None = None,
    ) -> ColmapModel: ...
    @property
    def cameras(self) -> dict[int, ColmapCamera]: ...
    @property
    def images(self) -> dict[int, ColmapImage]: ...
    @property
    def points(self) -> _F64: ...
    @property
    def colors(self) -> _U8: ...
    @property
    def errors(self) -> _F64: ...
    @property
    def point_ids(self) -> _I64: ...
    @property
    def observations(self) -> _I64: ...
    def __len__(self, /) -> int: ...

def read_colmap(path: _Path) -> ColmapModel: ...
def write_colmap(path: _Path, model: ColmapModel, *, ascii: bool = False) -> None: ...
