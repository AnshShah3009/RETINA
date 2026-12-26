"""cv_native.geometry against Open3D, SciPy and known shapes, and bad input."""

import numpy as np
import pytest
from cv_native import geometry, runtime


@pytest.fixture(scope="module")
def o3d():
    return pytest.importorskip("open3d")


def rigid(axis, angle, translation):
    """A (4, 4) transform from an axis, an angle in radians and a translation."""
    x, y, z = np.asarray(axis) / np.linalg.norm(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    transform = np.eye(4)
    transform[:3, :3] += np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross
    transform[:3, 3] = translation
    return transform


def move(transform, points):
    return (points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)


def make_blob(count=6000, seed=0):
    """Points on a bumpy ellipsoid without symmetry."""
    directions = np.random.default_rng(seed).normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    x, y, z = directions.T
    radius = 1 + 0.15 * np.sin(4 * y + 1) + 0.1 * np.cos(5 * x) + 0.2 * np.exp(-8 * (z - 1) ** 2)
    return (directions * radius[:, None] * [1, 1.5, 2]).astype(np.float32)


def to_open3d(o3d, points, normals=None):
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float64)))
    if normals is not None:
        cloud.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))
    return cloud


BLOB = make_blob()
GAUSS = np.random.default_rng(1).normal(size=(5000, 3)).astype(np.float32)
SPHERE = geometry.create_sphere((0, 0, 0), 1.0, 3000)


# PointCloud and TriangleMesh


def test_point_cloud_holds_arrays():
    points = np.arange(12, dtype=np.float32).reshape(4, 3)
    cloud = geometry.PointCloud(points)
    assert len(cloud) == 4 and cloud.normals is None and cloud.colors is None
    assert np.array_equal(cloud.points, points) and cloud.points.dtype == np.float32
    cloud.normals = points + 1
    cloud.colors = points / 12
    assert np.array_equal(cloud.normals, points + 1) and np.array_equal(cloud.colors, points / 12)
    cloud.points[0] = 99  # a copy
    assert cloud.points[0].tolist() == [0, 1, 2]
    assert repr(cloud) == "PointCloud(4 points, normals, colors)"
    cloud.normals = None
    assert cloud.normals is None
    with pytest.raises(ValueError, match="^normals: expected 4 rows, one per item, got 3"):
        cloud.normals = points[:3]
    with pytest.raises(TypeError, match="^colors: expected dtype float32"):
        geometry.PointCloud(points, colors=points.astype(np.float64))
    assert geometry.PointCloud(np.zeros((0, 3), np.float32)).points.shape == (0, 3)


CUBE = np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij"), -1).reshape(-1, 3)
CUBE_FACES = np.array(
    [
        [0, 1, 3],
        [0, 3, 2],
        [4, 6, 7],
        [4, 7, 5],
        [0, 4, 5],
        [0, 5, 1],
        [2, 3, 7],
        [2, 7, 6],
        [0, 2, 6],
        [0, 6, 4],
        [1, 5, 7],
        [1, 7, 3],
    ]
)


def test_triangle_mesh_of_a_cube():
    mesh = geometry.TriangleMesh(CUBE.astype(np.float32), CUBE_FACES)
    assert repr(mesh) == "TriangleMesh(8 vertices, 12 faces)"
    assert np.array_equal(mesh.vertices, CUBE) and np.array_equal(mesh.faces, CUBE_FACES)
    assert mesh.faces.dtype == np.int64
    assert mesh.surface_area == 6.0

    centers = mesh.vertices[mesh.faces].mean(axis=1) - 0.5
    outwards = np.eye(3)[np.abs(centers).argmax(axis=1)] * np.sign(centers)
    assert np.array_equal(mesh.compute_face_normals(), np.round(outwards))
    assert mesh.normals is None
    mesh.compute_vertex_normals()
    assert np.all(np.sign(mesh.normals) == np.sign(CUBE - 0.5))
    np.testing.assert_allclose(np.linalg.norm(mesh.normals, axis=1), 1, atol=1e-6)

    sample = mesh.sample_points(3000).points
    assert sample.shape == (3000, 3)
    on_surface = np.minimum(np.abs(sample), np.abs(sample - 1)).min(axis=1)
    assert on_surface.max() < 1e-6 and sample.min() >= 0 and sample.max() <= 1
    np.testing.assert_allclose(sample.mean(axis=0), 0.5, atol=0.05)
    assert np.array_equal(mesh.sample_points(3000).points, sample)
    assert not np.array_equal(mesh.sample_points(3000, seed=1).points, sample)

    lines = mesh.to_obj().splitlines()
    assert lines[1] == "v 0 0 1" and lines[8] == "f 1 2 4" and len(lines) == 20


def test_triangle_mesh_refuses_bad_faces():
    vertices = CUBE.astype(np.float32)
    with pytest.raises(ValueError, match="^faces: vertex 8 does not exist, there are 8"):
        geometry.TriangleMesh(vertices, np.array([[0, 1, 8]]))
    with pytest.raises(ValueError, match="^faces: expected non-negative indices, got -1"):
        geometry.TriangleMesh(vertices, np.array([[0, 1, -1]]))
    with pytest.raises(TypeError, match="^faces: expected dtype int64"):
        geometry.TriangleMesh(vertices, CUBE_FACES.astype(np.int32))


# Filters


def test_voxel_down_sample_averages_each_cube():
    size = 0.25
    cloud = geometry.PointCloud(GAUSS, colors=np.abs(GAUSS) / 10)
    got = geometry.voxel_down_sample(cloud, size)
    _, cube, counts = np.unique(
        np.floor(GAUSS / size), axis=0, return_inverse=True, return_counts=True
    )
    want = np.zeros((len(counts), 6))
    np.add.at(want, cube.ravel(), np.column_stack([GAUSS, np.abs(GAUSS) / 10]).astype(np.float64))
    want /= counts[:, None]
    got = np.column_stack([got.points, got.colors])
    assert got.shape == want.shape
    order = [np.lexsort(np.round(a[:, :3], 3).T) for a in (got, want)]
    np.testing.assert_allclose(got[order[0]], want[order[1]], atol=1e-5)


def test_outlier_filters_equal_open3d(o3d):
    cloud = to_open3d(o3d, GAUSS)
    kept, indices = geometry.remove_statistical_outliers(GAUSS, 20, 1.5)
    assert np.array_equal(indices, np.sort(cloud.remove_statistical_outlier(20, 1.5)[1]))
    assert np.array_equal(kept.points, GAUSS[indices]) and 0 < len(kept) < len(GAUSS)
    kept, indices = geometry.remove_radius_outliers(GAUSS, 8, 0.3)
    assert np.array_equal(indices, np.sort(cloud.remove_radius_outlier(8, 0.3)[1]))
    assert np.array_equal(kept.points, GAUSS[indices]) and 0 < len(kept) < len(GAUSS)


def test_dbscan_equals_open3d(o3d):
    points = GAUSS[:3000]
    labels = geometry.cluster_dbscan(points, 0.25, 6)
    want = np.array(to_open3d(o3d, points).cluster_dbscan(0.25, 6))
    assert labels.dtype == np.int32 and labels.max() > 5
    assert np.array_equal(labels, want)


def test_segment_plane_finds_the_largest_plane():
    rng = np.random.default_rng(2)
    normal, d = np.array([0.6, 0, 0.8]), -1.5
    points = rng.uniform(-3, 3, (2000, 3))
    points[:1200] -= np.outer(points[:1200] @ normal + d, normal)
    plane, inliers = geometry.segment_plane(points.astype(np.float32), 0.02, 500)
    plane = plane * np.sign(plane[0])
    np.testing.assert_allclose(plane, [*normal, d], atol=0.01)
    assert set(range(1200)) <= set(inliers.tolist())
    distance = np.abs(points[inliers] @ plane[:3] + plane[3])
    assert distance.max() < 0.021
    with pytest.raises(RuntimeError, match="no plane found"):
        geometry.segment_plane(np.outer(np.arange(50), [1, 2, 3]).astype(np.float32), 0.1)


def test_crop_and_bounds(o3d):
    low, high = (-0.5, -1, 0), (0.5, 1, 2)
    points = GAUSS.copy()
    points[3] = np.nan
    want = np.flatnonzero(np.all((points >= low) & (points <= high), axis=1))
    assert np.array_equal(geometry.crop_indices(points, low, high), want)
    assert np.array_equal(
        geometry.axis_aligned_bounds(GAUSS), [GAUSS.min(axis=0), GAUSS.max(axis=0)]
    )

    box = rigid([1, 2, 3], 0.7, [5, 6, 7])
    points = move(box, np.random.default_rng(3).uniform(-1, 1, (4000, 3)) * [1, 2, 4])
    center, axes, half = geometry.oriented_bounds(points)
    np.testing.assert_allclose(center, [5, 6, 7], atol=0.05)
    np.testing.assert_allclose(np.sort(half), [1, 2, 4], atol=0.05)
    np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-6)
    assert np.all(np.abs((points - center) @ axes.T) <= half + 1e-4)


def test_hidden_point_removal_equals_open3d(o3d):
    visible = geometry.hidden_point_removal(BLOB, (0, 0, 10), 500.0)
    want = to_open3d(o3d, BLOB).hidden_point_removal([0, 0, 10], 500.0)[1]
    assert set(visible.tolist()) == set(want) and 0 < len(visible) < len(BLOB)
    with pytest.raises(ValueError):
        geometry.hidden_point_removal(np.zeros((9, 3), np.float32), (0, 0, 1))


# Normals


@pytest.mark.parametrize("method", ["auto", "cpu", "kdtree", "gpu", "gpu_tiled", "hybrid"])
def test_normals_equal_open3d(o3d, method):
    cloud = to_open3d(o3d, BLOB)
    # Open3D counts the point itself as a neighbour.
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(16))
    normals = geometry.estimate_normals(BLOB, 15, method)
    agree = np.abs(np.sum(normals * np.asarray(cloud.normals), axis=1))
    assert np.mean(agree > 0.999) > 0.99
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5)


def test_normals_of_a_scan():
    y, x = np.mgrid[:40, :50] / 10.0
    surface = np.stack([x, y, 0.3 * np.sin(x)], -1).reshape(-1, 3).astype(np.float32)
    slope = 0.3 * np.cos(x.ravel())
    want = np.column_stack([-slope, 0 * slope, np.ones_like(slope)])
    want /= np.linalg.norm(want, axis=1, keepdims=True)
    normals = geometry.estimate_normals(surface, method="approx_integral")
    assert np.median(np.abs(np.sum(normals * want, axis=1))) > 0.99


def test_orient_normals_agrees_on_one_side():
    normals = geometry.estimate_normals(BLOB, 15)
    normals *= np.random.default_rng(4).choice([-1, 1], (len(BLOB), 1)).astype(np.float32)
    oriented = geometry.orient_normals(geometry.PointCloud(BLOB, normals), 15)
    assert np.array_equal(np.abs(oriented), np.abs(normals))
    outside = np.sum(oriented * BLOB, axis=1) > 0
    assert np.mean(outside) in (0, 1)


def test_normals_from_depth_match_the_plane():
    normal = np.array([0.2, -0.3, -1])
    normal /= np.linalg.norm(normal)
    y, x = np.mgrid[:60, :80]
    camera = np.array([[70.0, 0, 40], [0, 75, 30], [0, 0, 1]])
    rays = np.stack([(x - 40) / 70, (y - 30) / 75, np.ones_like(x, float)], -1)
    depth = (-2 / (rays @ normal)).astype(np.float32)
    normals = geometry.estimate_normals_from_depth(depth, camera)
    assert normals.shape == (60, 80, 3) and normals.dtype == np.float32
    np.testing.assert_allclose(normals[5:-5, 5:-5] @ normal, 1, atol=1e-3)


# KDTree


@pytest.mark.parametrize("dtype, dim", [(np.float32, 3), (np.float64, 3), (np.float64, 5)])
def test_kd_tree_equals_brute_force(dtype, dim):
    rng = np.random.default_rng(5)
    points = rng.normal(size=(700, dim)).astype(dtype)
    queries = rng.normal(size=(60, dim)).astype(dtype)
    all_distances = np.linalg.norm(queries[:, None].astype(float) - points, axis=2)

    tree = geometry.KDTree(points)
    assert len(tree) == 700
    indices, distances = tree.query(queries, 7)
    np.testing.assert_allclose(distances, np.sort(all_distances, axis=1)[:, :7], atol=1e-6)
    np.testing.assert_allclose(
        np.take_along_axis(all_distances, indices, axis=1), distances, atol=1e-6
    )
    assert tree.query(queries)[0].shape == (60, 1)

    indices, distances, offsets = tree.query_radius(queries, 1.2)
    assert offsets[0] == 0 and offsets[-1] == len(indices) == len(distances) > 100
    for i, row in enumerate(all_distances):
        part = slice(offsets[i], offsets[i + 1])
        assert set(indices[part]) == set(np.flatnonzero(row <= 1.2))
        np.testing.assert_allclose(distances[part], np.sort(row[row <= 1.2]), atol=1e-6)


def test_kd_tree_arguments():
    tree = geometry.KDTree(GAUSS[:10])
    with pytest.raises(ValueError, match="^k: expected 1 to 10"):
        tree.query(GAUSS[:2], 11)
    with pytest.raises(TypeError, match="^points: expected dtype float32"):
        tree.query(GAUSS[:2].astype(np.float64))
    with pytest.raises(ValueError, match="^points: expected finite coordinates, but row 1"):
        tree.query(np.float32([[0, 0, 0], [0, np.nan, 0]]))
    with pytest.raises(ValueError, match="^radius: expected a positive number"):
        tree.query_radius(GAUSS[:2], 0)
    with pytest.raises(ValueError, match="^points: expected at least 1 point"):
        geometry.KDTree(np.zeros((0, 3), np.float32))
    indices, distances = tree.query(np.zeros((0, 3), np.float32), 2)
    assert indices.shape == distances.shape == (0, 2)


# Registration

TRUTH = rigid([0.6, 0.8, 0.1], 0.06, [0.03, -0.02, 0.05])
TARGET = geometry.PointCloud(BLOB, geometry.estimate_normals(BLOB, 15, "kdtree"), np.abs(BLOB) / 3)
SOURCE = geometry.PointCloud(move(np.linalg.inv(TRUTH), BLOB)[::3], colors=TARGET.colors[::3])


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_icp_recovers_the_motion(device):
    if device == "gpu" and not runtime.gpu_available():
        pytest.skip("no GPU")
    with runtime.use_device(device):
        result = geometry.registration_icp(SOURCE, TARGET, 0.2)
    np.testing.assert_allclose(result.transformation, TRUTH, atol=1e-4)
    assert result.fitness == 1.0 and result.inlier_rmse < 1e-4
    assert result.correspondences is None and result.transformation.dtype == np.float64


def test_the_other_icp_variants_recover_the_motion():
    for result in (
        geometry.registration_multi_scale_icp(SOURCE, TARGET, [0.3, 0.1]),
        geometry.registration_colored_icp(SOURCE, TARGET, 0.2),
        geometry.registration_icp(SOURCE.points, TARGET, 0.02, init=TRUTH),
    ):
        np.testing.assert_allclose(result.transformation, TRUTH, atol=1e-4)


def test_icp_without_overlap_is_an_error():
    far = SOURCE.points + np.float32(50)
    with pytest.raises(RuntimeError):
        geometry.registration_icp(far, TARGET, 0.2)
    with pytest.raises(RuntimeError, match="fewer than 3 pairs"):
        geometry.registration_multi_scale_icp(far, TARGET, [0.2])
    with pytest.raises(RuntimeError, match="fewer than 3 pairs"):
        geometry.registration_colored_icp(
            geometry.PointCloud(far, colors=SOURCE.colors), TARGET, 0.2
        )


def test_evaluation_equals_open3d(o3d):
    pipeline = o3d.pipelines.registration
    source, target = to_open3d(o3d, SOURCE.points), to_open3d(o3d, BLOB)
    got = geometry.evaluate_registration(SOURCE, BLOB, np.eye(4), 0.05)
    want = pipeline.evaluate_registration(source, target, 0.05, np.eye(4))
    assert 0.1 < got.fitness < 0.99
    assert got.fitness == pytest.approx(want.fitness, abs=1e-3)
    assert got.inlier_rmse == pytest.approx(want.inlier_rmse, rel=1e-3)
    got = geometry.registration_information(SOURCE, BLOB, TRUTH, 0.05)
    want = pipeline.get_information_matrix_from_point_clouds(source, target, 0.05, TRUTH)
    np.testing.assert_allclose(got, want, atol=1e-5 * np.abs(want).max())


@pytest.mark.parametrize("loss", ["geman_mcclure", "truncated", "welsch"])
@pytest.mark.parametrize("distance", [1, 50])
def test_gnc_ignores_wrong_pairs(loss, distance):
    rng = np.random.default_rng(6)
    source = rng.random((100, 3), np.float32)
    truth = rigid([1, 0, 1], 0.8, np.array([1, 2, 3]) * distance)
    pairs = np.column_stack([np.arange(100), np.arange(100)])
    pairs[:30, 1] = rng.permutation(100)[:30]
    result = geometry.registration_gnc(source, move(truth, source), pairs, 0.05, loss)
    np.testing.assert_allclose(result.transformation, truth, atol=1e-3)
    assert 0.699 < result.fitness < 0.75
    with pytest.raises(ValueError, match=r"^correspondences: the pair \(0, 100\) is out of range"):
        geometry.registration_gnc(source, source, np.array([[0, 100]]), 0.05)


def test_global_registration_from_a_far_start(o3d):
    truth = rigid([0, 0.6, 0.8], 1.8, [1, 0.5, -0.7])
    # Two different samples of one surface.
    target, source = make_blob(4000, 7), move(np.linalg.inv(truth), make_blob(4000, 8))
    clouds, features = [], []
    for points, center in ((source, np.linalg.inv(truth)[:3, 3]), (target, np.zeros(3))):
        normals = geometry.estimate_normals(points, 15)
        normals *= np.sign(np.sum(normals * (points - center), axis=1, keepdims=True))
        clouds.append(geometry.PointCloud(points, normals.astype(np.float32)))
        features.append(geometry.compute_fpfh(clouds[-1], 0.4))
        want = o3d.pipelines.registration.compute_fpfh_feature(
            to_open3d(o3d, points, normals), o3d.geometry.KDTreeSearchParamRadius(0.4)
        )
        assert np.corrcoef(features[-1].ravel(), want.data.T.ravel())[0, 1] > 0.999
    rough = geometry.registration_fgr(*clouds, *features, 0.1)
    assert np.abs(rough.transformation - truth).max() < 0.2
    assert rough.correspondences.shape[1] == 2 and len(rough.correspondences) >= 3
    sampled = geometry.registration_ransac(*clouds, *features, 0.15)
    assert np.abs(sampled.transformation - truth).max() < 0.2
    pipeline = o3d.pipelines.registration
    moved = [to_open3d(o3d, cloud.points) for cloud in clouds]
    want = pipeline.evaluate_registration(*moved, 0.15, truth).fitness
    assert sampled.fitness > 0.95 * want
    again = geometry.registration_ransac(*clouds, *features, 0.15)
    np.testing.assert_array_equal(sampled.transformation, again.transformation)
    fine = geometry.registration_icp(*clouds, 0.1, init=rough.transformation)
    np.testing.assert_allclose(fine.transformation, truth, atol=0.01)


# Meshes from points


def edge_use(mesh):
    """How many triangles share each edge; 2 everywhere means closed."""
    edges = np.sort(np.concatenate([mesh.faces[:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 0))]))
    return np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)[1]


def test_ball_pivoting_equals_open3d(o3d):
    rng = np.random.default_rng(9)
    xy = rng.random((800, 2))
    points = np.column_stack([xy, 0.05 * np.sin(5 * xy[:, 0])]).astype(np.float32)
    normals = np.tile(np.float32([0, 0, 1]), (800, 1))
    mesh = geometry.ball_pivoting(geometry.PointCloud(points, normals), 0.08)
    want = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        to_open3d(o3d, points, normals), o3d.utility.DoubleVector([0.08])
    )
    assert len(mesh.faces) == len(want.triangles) > 1000
    assert mesh.surface_area == pytest.approx(want.get_surface_area(), rel=1e-5)
    same = geometry.alpha_shapes(geometry.PointCloud(points, normals), 0.08)
    assert np.array_equal(same.faces, mesh.faces)


def test_poisson_closes_a_sphere():
    mesh = geometry.poisson(SPHERE, 5)
    assert np.all(edge_use(mesh) == 2)
    np.testing.assert_allclose(np.linalg.norm(mesh.vertices, axis=1), 1, atol=0.02)
    assert mesh.surface_area == pytest.approx(4 * np.pi, rel=0.01)
    side = np.sum(mesh.compute_face_normals() * mesh.vertices[mesh.faces[:, 0]], axis=1)
    assert np.all(side > 0), "the triangles face inwards"
    with pytest.raises(ValueError, match="^cloud: expected a PointCloud with normals"):
        geometry.poisson(SPHERE.points)


def test_mesh_processing_on_a_sphere():
    mesh = geometry.ball_pivoting(SPHERE, 0.15)
    assert np.all(edge_use(mesh) == 2)

    def radius(m):
        used = np.unique(m.faces)
        return np.linalg.norm(m.vertices[used], axis=1)

    shrunk, kept = geometry.smooth_laplacian(mesh, 20), geometry.smooth_taubin(mesh, 20)
    assert np.array_equal(shrunk.faces, mesh.faces)
    assert radius(shrunk).mean() < radius(kept).mean() - 0.01
    assert radius(kept).mean() == pytest.approx(1, abs=0.01)

    half = geometry.simplify_edge_collapse(mesh, 0.5)
    assert 0.4 * len(mesh.faces) < len(half.faces) <= 0.5 * len(mesh.faces)
    assert np.abs(radius(half) - 1).max() < 0.05

    assert np.all(edge_use(half) == 2) and len(half.vertices) == len(np.unique(half.faces))

    coarse = geometry.simplify_vertex_clustering(mesh, 0.2)
    assert len(coarse.vertices) < len(mesh.vertices) / 2
    assert np.abs(radius(coarse) - 1).max() < 0.05

    fine = geometry.subdivide_loop(mesh)
    assert len(fine.faces) == 4 * len(mesh.faces) and np.all(edge_use(fine) == 2)
    assert repr(mesh) == "TriangleMesh(3000 vertices, 5996 faces)", "the input was changed"


# TSDFVolume


def test_tsdf_fuses_views_of_a_ball():
    camera = np.array([[60.0, 0, 32], [0, 60, 24], [0, 0, 1]])
    center, radius = np.array([0, 0, 1.0]), 0.3
    y, x = np.mgrid[:48, :64]
    rays = np.stack([(x - 32) / 60, (y - 24) / 60, np.ones_like(x, float)], -1)
    color = np.full((48, 64, 3), (255, 0, 51), np.uint8)
    volume = geometry.TSDFVolume(0.02, 0.08, depth_scale=1000.0)
    for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        pose = rigid([0, 1, 0], angle, [0, 0, 0])
        pose[:3, 3] = center - pose[:3, :3] @ [0, 0, 1]
        directions, origin = rays @ pose[:3, :3].T, pose[:3, 3] - center
        a = np.sum(directions**2, axis=-1)
        b = directions @ origin
        root = b * b - a * (origin @ origin - radius**2)
        depth = np.where(root > 0, (-b - np.sqrt(np.maximum(root, 0))) / a, 0)
        volume.integrate((depth * 1000).astype(np.float32), camera, pose, color)

    mesh, cloud = volume.extract_mesh(), volume.extract_point_cloud()
    for vertices, normals, colors in (
        (mesh.vertices, mesh.normals, mesh.colors),
        (cloud.points, cloud.normals, cloud.colors),
    ):
        assert len(vertices) > 1000
        offset = vertices - center
        np.testing.assert_allclose(np.linalg.norm(offset, axis=1), radius, atol=0.015)
        facing = np.sum(normals * offset, axis=1) / radius
        assert np.percentile(facing, 1) > 0.8, "normals point outwards"
        np.testing.assert_allclose(colors, np.tile([1, 0, 0.2], (len(colors), 1)), atol=1e-6)
    assert np.array_equal(mesh.faces, np.arange(len(mesh.vertices)).reshape(-1, 3))

    with pytest.raises(ValueError, match=r"^color: expected shape \(48, 64, 3\)"):
        volume.integrate(np.ones((48, 64), np.float32), camera, color=color[1:])
    empty = geometry.TSDFVolume(0.02, 0.08)
    assert len(empty.extract_mesh().faces) == 0 and len(empty.extract_point_cloud()) == 0


def test_tsdf_integrates_far_depth():
    camera = np.array([[60.0, 0, 32], [0, 60, 24], [0, 0, 1]])
    wall = np.full((48, 64), 20.0, np.float32)
    volume = geometry.TSDFVolume(0.1, 0.4, depth_scale=1.0)
    volume.integrate(wall, camera)
    mesh = volume.extract_mesh()
    assert len(mesh.faces) > 10000
    np.testing.assert_allclose(mesh.vertices[:, 2], 20, atol=0.05)
    near = geometry.TSDFVolume(0.1, 0.4, depth_scale=1.0, max_depth=10.0)
    near.integrate(wall, camera)
    assert len(near.extract_mesh().faces) == 0
    with pytest.raises(ValueError, match="^max_depth: "):
        geometry.TSDFVolume(0.1, 0.4, max_depth=0.0)


# In the plane


def test_hull_and_triangulation_equal_scipy():
    spatial = pytest.importorskip("scipy.spatial")
    points = np.random.default_rng(10).normal(size=(200, 2))
    hull = geometry.convex_hull_2d(points)
    want = spatial.ConvexHull(points)
    assert set(map(tuple, hull)) == set(map(tuple, points[want.vertices]))
    assert geometry.polygon_area(hull) == pytest.approx(want.volume)

    def triangles(faces):
        return {tuple(sorted(f)) for f in faces.tolist()}

    faces = geometry.delaunay_2d(points)
    assert triangles(faces) == triangles(spatial.Delaunay(points).simplices)
    a, b, c = points[faces].transpose(1, 0, 2)
    assert np.all((b - a)[:, 0] * (c - a)[:, 1] > (b - a)[:, 1] * (c - a)[:, 0])


def test_planar_edge_cases():
    none = np.zeros((0, 2))
    assert geometry.convex_hull_2d(none).shape == (0, 2)
    assert geometry.delaunay_2d(none).shape == (0, 3)
    line = np.column_stack([np.arange(5.0), np.arange(5.0)])
    assert geometry.delaunay_2d(line).shape == (0, 3)
    star = np.array([[0.0, 0], [4, 0], [4, 4], [2, 1], [0, 4]])  # not convex
    points = np.array([[2, 0.5], [2, 3], [0.5, 2], [5, 1], [-1, 0.5]])
    assert geometry.points_in_polygon(points, star).tolist() == [True, False, True, False, False]
    assert geometry.polygon_area(star) == geometry.polygon_area(star[::-1]) == 10
    assert geometry.polygon_area(np.vstack([star, star[:1]])) == 10
    with pytest.raises(ValueError, match="^polygon: expected at least 3 vertices, got 2"):
        geometry.polygon_area(star[:2])


# Layouts and bad input

FPFH = np.zeros((10, 33), np.float32)
CLOUD_CALLS = {
    "alpha_shapes": lambda f, c: f(c, 0.5),
    "axis_aligned_bounds": lambda f, c: f(c),
    "ball_pivoting": lambda f, c: f(c, 0.5),
    "cluster_dbscan": lambda f, c: f(c, 0.5, 3),
    "compute_fpfh": lambda f, c: f(c, 3.0),
    "crop_indices": lambda f, c: f(c, (0, 0, 0), (1, 1, 1)),
    "estimate_normals": lambda f, c: f(c, 5),
    "hidden_point_removal": lambda f, c: f(c, (0, 0, 9)),
    "oriented_bounds": lambda f, c: f(c)[2],
    "remove_radius_outliers": lambda f, c: f(c, 3, 0.5)[1],
    "remove_statistical_outliers": lambda f, c: f(c)[1],
    "voxel_down_sample": lambda f, c: f(c, 0.5),
}


@pytest.mark.parametrize("name", CLOUD_CALLS)
def test_cloud_arguments(name):
    def call(cloud):
        result = CLOUD_CALLS[name](getattr(geometry, name), cloud)
        if isinstance(result, geometry.TriangleMesh):
            return result.faces
        return np.sort(result.points, axis=0) if hasattr(result, "points") else result

    want = call(GAUSS[:400])
    spread = np.zeros((800, 6), np.float32)
    spread[::2, ::2] = GAUSS[:400]
    for same in (
        spread[::2, ::2],
        np.asfortranarray(GAUSS[:400]),
        geometry.PointCloud(GAUSS[:400]),
    ):
        assert np.array_equal(call(same), want)
    with pytest.raises(TypeError, match="^cloud: expected dtype float32"):
        call(GAUSS[:400].astype(np.float64))
    with pytest.raises(TypeError, match="^cloud: expected a numpy.ndarray"):
        call([[0, 0, 0]])
    for shape in ((9,), (9, 2), (3, 9)):
        with pytest.raises(ValueError, match=r"^cloud: expected shape \(N, 3\)"):
            call(np.zeros(shape, np.float32))


@pytest.mark.parametrize("name", CLOUD_CALLS)
def test_small_and_odd_clouds_do_not_crash(name):
    """A result or a clear error, for no points, few points, copies of one point and NaN."""
    odd = GAUSS[:50].copy()
    odd[7, 1] = np.nan
    odd[9, 0] = np.inf
    clouds = [GAUSS[:n] for n in range(5)] + [np.ones((30, 3), np.float32), odd]
    for cloud in clouds:
        try:
            CLOUD_CALLS[name](getattr(geometry, name), cloud)
        except (ValueError, RuntimeError) as error:
            assert "internal error" not in str(error), str(error)


NAN = float("nan")
CAMERA = np.array([[60.0, 0, 32], [0, 60, 24], [0, 0, 1]])
DEPTH = np.ones((48, 64), np.float32)
MESH = geometry.TriangleMesh(CUBE.astype(np.float32), CUBE_FACES)
BAD_ARGUMENTS = [
    ("voxel_down_sample", (GAUSS, 0.0), "voxel_size: expected a positive number, got 0"),
    ("voxel_down_sample", (GAUSS, NAN), "voxel_size: expected a positive number"),
    ("remove_statistical_outliers", (GAUSS, 0), "nb_neighbors: "),
    ("remove_statistical_outliers", (GAUSS, 5, -1.0), "std_ratio: "),
    ("remove_radius_outliers", (GAUSS, 5, 0.0), "radius: "),
    ("estimate_normals", (GAUSS, 2), "k: expected at least 3 neighbours, got 2"),
    ("estimate_normals", (GAUSS, 9, "fast"), "method: expected one of 'auto', 'cpu'"),
    ("orient_normals", (GAUSS,), "cloud: expected a PointCloud with normals"),
    ("estimate_normals_from_depth", (DEPTH, np.eye(3)[::-1].copy()), "camera_matrix: "),
    ("estimate_normals_from_depth", (DEPTH, np.eye(3) * NAN), "camera_matrix: expected finite"),
    ("segment_plane", (GAUSS[:2], 0.1), "cloud: expected at least 3 points, got 2"),
    ("segment_plane", (GAUSS, 0.0), "distance_threshold: "),
    ("cluster_dbscan", (GAUSS, 0.0, 5), "eps: "),
    ("hidden_point_removal", (GAUSS, (0, 0, 9), -1.0), "radius: "),
    ("axis_aligned_bounds", (GAUSS[:0],), "cloud: expected at least 1 point"),
    ("create_sphere", ((0, 0, 0), 1.0, 1), "num_points: expected at least 2, got 1"),
    ("create_sphere", ((0, 0, 0), -1.0, 9), "radius: "),
    ("ball_pivoting", (GAUSS, 0.0), "radius: "),
    ("alpha_shapes", (GAUSS, NAN), "alpha: "),
    ("poisson", (SPHERE, 9), "depth: expected 1 to 8, got 9"),
    ("smooth_laplacian", (MESH, 1, 1.5), "strength: expected 0 to 1"),
    ("smooth_taubin", (MESH, 1, 0.5, 0.5), "mu: expected a negative number"),
    ("simplify_edge_collapse", (MESH, NAN), "target_ratio: "),
    ("simplify_vertex_clustering", (MESH, 0.0), "voxel_size: "),
    ("registration_icp", (GAUSS, GAUSS, 0.1), "target: expected a PointCloud with normals"),
    ("registration_icp", (GAUSS, TARGET, 0.0), "max_correspondence_distance: "),
    ("registration_icp", (GAUSS, TARGET, 0.1, np.eye(3)), r"init: expected shape \(4, 4\)"),
    ("registration_icp", (GAUSS * NAN, TARGET, 0.1), "source: expected finite coordinates"),
    ("registration_colored_icp", (GAUSS, TARGET, 0.1), "source: expected a PointCloud with col"),
    ("registration_gnc", (GAUSS, GAUSS, np.zeros((3, 3), np.int64), 0.1), "correspondences: "),
    ("registration_gnc", (GAUSS, GAUSS, np.zeros((3, 2), np.int64), 0.1, "l2"), "loss: "),
    ("registration_ransac", (GAUSS[:10], GAUSS[:9], FPFH, FPFH, 0.1), "target_features: "),
    ("registration_ransac", (GAUSS[:10], GAUSS[:10], FPFH, FPFH, 0.1, 9, 1.5), "confidence: "),
    ("compute_fpfh", (GAUSS, 0.0), "radius: "),
    ("registration_fgr", (GAUSS[:10], GAUSS[:9], FPFH, FPFH, 0.1), "target_features: "),
    ("evaluate_registration", (GAUSS, GAUSS, np.eye(4) * NAN, 0.1), "transformation: "),
    ("TSDFVolume", (0.0, 0.1), "voxel_size: "),
    ("TSDFVolume", (0.1, 0.1, NAN), "depth_scale: "),
]


@pytest.mark.parametrize("name, arguments, message", BAD_ARGUMENTS)
def test_bad_arguments(name, arguments, message):
    with pytest.raises(ValueError, match=f"^{message}"):
        getattr(geometry, name)(*arguments)


ODOMETRY_K = np.array([[250.0, 0, 159.5], [0, 250, 119.5], [0, 0, 1]])


def textured_view(motion):
    """Depth and colour of a wavy, textured wall for a camera at `motion`."""
    u, v = np.meshgrid(np.arange(320.0), np.arange(240.0))
    rays = np.stack([(u - 159.5) / 250, (v - 119.5) / 250, np.ones_like(u)], axis=-1)
    rays = rays @ motion[:3, :3].T
    centre = motion[:3, 3]

    def surface(x, y):
        return 2 + 0.15 * np.sin(2.1 * x + 0.3) * np.cos(2.7 * y)

    distance = np.full(u.shape, 2.0)
    for _ in range(60):
        x, y, z = np.moveaxis(centre + distance[..., None] * rays, -1, 0)
        distance += (surface(x, y) - z) / rays[..., 2]
    x, y, _ = np.moveaxis(centre + distance[..., None] * rays, -1, 0)
    colour = 127 + 60 * np.sin(17 * x) * np.cos(13 * y)
    # The depth is the distance along the axis of the camera, and `rays` had z = 1.
    return distance.astype(np.float32), np.repeat(colour[..., None], 3, -1).astype(np.uint8)


@pytest.mark.parametrize("method", ["point_to_plane", "intensity", "hybrid"])
def test_rgbd_odometry_finds_the_motion(method):
    motion = np.eye(4)
    angle = 0.01
    motion[:3, :3] = [
        [np.cos(angle), 0, np.sin(angle)],
        [0, 1, 0],
        [-np.sin(angle), 0, np.cos(angle)],
    ]
    motion[:3, 3] = [0.015, -0.01, 0.02]
    target_depth, target_colour = textured_view(np.eye(4))
    source_depth, source_colour = textured_view(motion)
    colours = {}
    if method != "point_to_plane":
        colours = {"source_color": source_colour, "target_color": target_colour}
    found = geometry.rgbd_odometry(
        source_depth, target_depth, ODOMETRY_K, method=method, **colours
    )
    assert found.fitness > 0.9
    assert found.correspondences is None
    np.testing.assert_allclose(found.transformation, motion, atol=2e-3)


def test_rgbd_odometry_arguments():
    depth, colour = textured_view(np.eye(4))
    odometry = geometry.rgbd_odometry
    with pytest.raises(ValueError, match="target_depth"):
        odometry(depth, depth[:-1], ODOMETRY_K)
    with pytest.raises(ValueError, match="source_color"):
        odometry(depth, depth, ODOMETRY_K, method="hybrid", target_color=colour)
    with pytest.raises(ValueError, match="target_color"):
        odometry(
            depth, depth, ODOMETRY_K, colour, colour[:, :-1], method="hybrid"
        )
    with pytest.raises(ValueError, match="method"):
        odometry(depth, depth, ODOMETRY_K, method="icp")
    with pytest.raises(ValueError, match="max_distance"):
        odometry(depth, depth, ODOMETRY_K, max_distance=0.0)
    with pytest.raises(TypeError, match="source_depth"):
        odometry(depth.astype(np.uint16), depth, ODOMETRY_K)
    missing = np.full_like(depth, np.nan)
    with pytest.raises(RuntimeError, match="odometry"):
        odometry(missing, depth, ODOMETRY_K)
    with pytest.raises(ValueError):
        odometry(depth[:0], depth[:0], ODOMETRY_K)
