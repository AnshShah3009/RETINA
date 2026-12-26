from collections.abc import Sequence
from typing import Any, Literal, TypeAlias, final

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "KDTree",
    "PointCloud",
    "RegistrationResult",
    "TSDFVolume",
    "TriangleMesh",
    "alpha_shapes",
    "axis_aligned_bounds",
    "ball_pivoting",
    "cluster_dbscan",
    "compute_fpfh",
    "convex_hull_2d",
    "create_sphere",
    "crop_indices",
    "delaunay_2d",
    "estimate_normals",
    "estimate_normals_from_depth",
    "evaluate_registration",
    "hidden_point_removal",
    "orient_normals",
    "oriented_bounds",
    "points_in_polygon",
    "poisson",
    "polygon_area",
    "registration_colored_icp",
    "registration_fgr",
    "registration_gnc",
    "registration_icp",
    "registration_information",
    "registration_multi_scale_icp",
    "registration_ransac",
    "remove_radius_outliers",
    "remove_statistical_outliers",
    "rgbd_odometry",
    "segment_plane",
    "simplify_edge_collapse",
    "simplify_vertex_clustering",
    "smooth_laplacian",
    "smooth_taubin",
    "subdivide_loop",
    "voxel_down_sample",
]

_I32: TypeAlias = NDArray[np.int32]
_I64: TypeAlias = NDArray[np.int64]
_F32: TypeAlias = NDArray[np.float32]
_F64: TypeAlias = NDArray[np.float64]
_Vec3: TypeAlias = tuple[float, float, float] | Sequence[float] | NDArray[Any]

# Point clouds

@final
class PointCloud:
    def __new__(
        cls, points: _F32, normals: _F32 | None = None, colors: _F32 | None = None
    ) -> PointCloud: ...
    @property
    def points(self) -> _F32: ...
    @property
    def normals(self) -> _F32 | None: ...
    @normals.setter
    def normals(self, value: _F32 | None) -> None: ...
    @property
    def colors(self) -> _F32 | None: ...
    @colors.setter
    def colors(self, value: _F32 | None) -> None: ...
    def __len__(self, /) -> int: ...

_Cloud: TypeAlias = PointCloud | _F32

def voxel_down_sample(cloud: _Cloud, voxel_size: float) -> PointCloud: ...
def remove_statistical_outliers(
    cloud: _Cloud, nb_neighbors: int = 20, std_ratio: float = 2.0
) -> tuple[PointCloud, _I64]: ...
def remove_radius_outliers(
    cloud: _Cloud, nb_points: int, radius: float
) -> tuple[PointCloud, _I64]: ...
def crop_indices(cloud: _Cloud, min_bound: _Vec3, max_bound: _Vec3) -> _I64: ...
def estimate_normals(
    cloud: _Cloud,
    k: int = 15,
    method: Literal[
        "auto", "cpu", "gpu", "gpu_tiled", "hybrid", "kdtree", "approx_integral"
    ] = "auto",
) -> _F32: ...
def orient_normals(cloud: PointCloud, k: int = 15) -> _F32: ...
def estimate_normals_from_depth(depth: _F32, camera_matrix: _F64) -> _F32: ...
def segment_plane(
    cloud: _Cloud, distance_threshold: float, num_iterations: int = 1000
) -> tuple[_F64, _I64]: ...
def cluster_dbscan(cloud: _Cloud, eps: float, min_points: int) -> _I32: ...
def hidden_point_removal(cloud: _Cloud, viewpoint: _Vec3, radius: float = 0.0) -> _I64: ...
def axis_aligned_bounds(cloud: _Cloud) -> _F64: ...
def oriented_bounds(cloud: _Cloud) -> tuple[_F64, _F64, _F64]: ...

@final
class KDTree:
    def __new__(cls, points: _F32 | _F64) -> KDTree: ...
    def query(self, points: _F32 | _F64, k: int = 1) -> tuple[_I64, _F64]: ...
    def query_radius(self, points: _F32 | _F64, radius: float) -> tuple[_I64, _F64, _I64]: ...
    def __len__(self, /) -> int: ...

# Meshes

@final
class TriangleMesh:
    def __new__(
        cls,
        vertices: _F32,
        faces: _I64,
        normals: _F32 | None = None,
        colors: _F32 | None = None,
    ) -> TriangleMesh: ...
    @property
    def vertices(self) -> _F32: ...
    @property
    def faces(self) -> _I64: ...
    @property
    def normals(self) -> _F32 | None: ...
    @normals.setter
    def normals(self, value: _F32 | None) -> None: ...
    @property
    def colors(self) -> _F32 | None: ...
    @colors.setter
    def colors(self, value: _F32 | None) -> None: ...
    @property
    def surface_area(self) -> float: ...
    def compute_vertex_normals(self) -> None: ...
    def compute_face_normals(self) -> _F32: ...
    def sample_points(self, num_points: int, seed: int = 0) -> PointCloud: ...
    def to_obj(self) -> str: ...

def create_sphere(center: _Vec3, radius: float, num_points: int) -> PointCloud: ...
def ball_pivoting(cloud: _Cloud, radius: float) -> TriangleMesh: ...
def alpha_shapes(cloud: _Cloud, alpha: float) -> TriangleMesh: ...
def poisson(cloud: PointCloud, depth: int = 6) -> TriangleMesh: ...
def smooth_laplacian(
    mesh: TriangleMesh, iterations: int = 1, strength: float = 0.5
) -> TriangleMesh: ...
def smooth_taubin(
    mesh: TriangleMesh, iterations: int = 1, strength: float = 0.5, mu: float = ...
) -> TriangleMesh: ...
def simplify_edge_collapse(mesh: TriangleMesh, target_ratio: float) -> TriangleMesh: ...
def simplify_vertex_clustering(mesh: TriangleMesh, voxel_size: float) -> TriangleMesh: ...
def subdivide_loop(mesh: TriangleMesh) -> TriangleMesh: ...

# Registration

@final
class RegistrationResult:
    @property
    def transformation(self) -> _F64: ...
    @property
    def fitness(self) -> float: ...
    @property
    def inlier_rmse(self) -> float: ...
    @property
    def correspondences(self) -> _I64 | None: ...

def registration_icp(
    source: _Cloud,
    target: PointCloud,
    max_correspondence_distance: float,
    init: _F64 | None = None,
    max_iterations: int = 30,
) -> RegistrationResult: ...
def registration_multi_scale_icp(
    source: _Cloud,
    target: PointCloud,
    max_correspondence_distances: Sequence[float],
    init: _F64 | None = None,
    max_iterations: int = 30,
) -> RegistrationResult: ...
def rgbd_odometry(
    source_depth: _F32,
    target_depth: _F32,
    camera_matrix: _F64,
    source_color: NDArray[np.uint8] | None = None,
    target_color: NDArray[np.uint8] | None = None,
    method: str = "point_to_plane",
    max_distance: float = 0.07,
) -> RegistrationResult: ...
def registration_colored_icp(
    source: PointCloud,
    target: PointCloud,
    max_correspondence_distance: float,
    init: _F64 | None = None,
    max_iterations: int = 30,
    lambda_geometric: float = 0.968,
) -> RegistrationResult: ...
def registration_gnc(
    source: _F32,
    target: _F32,
    correspondences: _I64,
    max_correspondence_distance: float,
    loss: Literal["geman_mcclure", "truncated", "welsch"] = "geman_mcclure",
) -> RegistrationResult: ...
def compute_fpfh(cloud: _Cloud, radius: float) -> _F32: ...
def registration_ransac(
    source: _Cloud,
    target: _Cloud,
    source_features: _F32,
    target_features: _F32,
    max_correspondence_distance: float,
    max_iterations: int = 100_000,
    confidence: float = 0.999,
    mutual_filter: bool = True,
    edge_length_similarity: float = 0.9,
    seed: int = 0,
) -> RegistrationResult: ...
def registration_fgr(
    source: _Cloud,
    target: _Cloud,
    source_features: _F32,
    target_features: _F32,
    max_correspondence_distance: float,
    max_iterations: int = 64,
    ratio: float = 0.95,
    max_correspondences: int = 1000,
) -> RegistrationResult: ...
def evaluate_registration(
    source: _Cloud,
    target: _Cloud,
    transformation: _F64,
    max_correspondence_distance: float,
) -> RegistrationResult: ...
def registration_information(
    source: _Cloud,
    target: _Cloud,
    transformation: _F64,
    max_correspondence_distance: float,
) -> _F64: ...

# Depth fusion

@final
class TSDFVolume:
    def __new__(
        cls,
        voxel_size: float,
        truncation: float,
        depth_scale: float = 1000.0,
        max_depth: float | None = None,
    ) -> TSDFVolume: ...
    def integrate(
        self,
        depth: _F32,
        camera_matrix: _F64,
        pose: _F64 | None = None,
        color: NDArray[np.uint8] | None = None,
    ) -> None: ...
    def extract_mesh(self) -> TriangleMesh: ...
    def extract_point_cloud(self) -> PointCloud: ...

# Points and polygons in the plane

def convex_hull_2d(points: _F64) -> _F64: ...
def delaunay_2d(points: _F64) -> _I64: ...
def polygon_area(polygon: _F64) -> float: ...
def points_in_polygon(points: _F64, polygon: _F64) -> NDArray[np.bool_]: ...
