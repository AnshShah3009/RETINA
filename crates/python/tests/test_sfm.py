"""cv_native.sfm on points with descriptors of their own, seen by cameras on an arc."""

import numpy as np
import pytest
from cv_native import features, sfm

SIZE = (640, 480)
CAMERA = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
LENS = np.array([-0.2, 0.05, 0.001, -0.002])


def make_scene(n_views=6, n_points=200, seed=0, width=32, lens=None):
    """What a detector would return for each view, the true poses and the points."""
    rng = np.random.default_rng(seed)
    points = rng.uniform([-1, -1, 3.5], [2.2, 1, 6.5], (n_points, 3))
    descriptors = rng.integers(0, 256, (n_points, width), np.uint8)
    views, poses = [], []
    for i in range(n_views):
        angle = 0.03 * i
        c, s = np.cos(angle), np.sin(angle)
        pose = np.eye(4)
        pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        pose[:3, 3] = -pose[:3, :3] @ [0.2 * i, 0.03 * i, 0]
        p = points @ pose[:3, :3].T + pose[:3, 3]
        x, y = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
        if lens is not None:
            k1, k2, p1, p2 = lens
            r2 = x * x + y * y
            radial = 1 + k1 * r2 + k2 * r2 * r2
            x, y = (
                x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y,
            )
        xy = np.stack([500 * x + 320, 500 * y + 240], axis=1)
        views.append((features.KeyPoints(xy), descriptors))
        poses.append(pose)
    return views, np.array(poses), points


def centers(poses):
    return -np.einsum("nji,nj->ni", poses[:, :3, :3], poses[:, :3, 3])


def aligned_error(found, truth):
    """Largest distance after the best similarity, which is all that images leave open."""
    a, b = found - found.mean(0), truth - truth.mean(0)
    u, s, vt = np.linalg.svd(b.T @ a)
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    scale = np.trace(np.diag(s) @ d) / (a**2).sum()
    return np.linalg.norm(scale * a @ (u @ d @ vt).T - b, axis=1).max()


@pytest.mark.parametrize("width", [32, 128])
def test_the_map_is_the_scene(width):
    views, truth, points = make_scene(width=width)
    (world,) = sfm.map_views(views, SIZE, CAMERA)
    assert world.views.dtype == np.int64 and world.views.tolist() == list(range(6))
    assert world.poses.shape == (6, 4, 4) and world.poses.dtype == np.float64
    assert aligned_error(centers(world.poses), centers(truth)) < 1e-4
    turn = world.poses[5, :3, :3] @ world.poses[0, :3, :3].T
    np.testing.assert_allclose(turn, truth[5, :3, :3] @ truth[0, :3, :3].T, atol=1e-4)
    np.testing.assert_array_equal(world.poses[:, 3], np.tile([0, 0, 0, 1], (6, 1)))

    # Keypoint i of every view is point i of the scene.
    point, view, keypoint = world.observations.T
    assert world.observations.dtype == np.int64 and len(world) == len(world.points) > 150
    assert world.points.dtype == np.float32
    source = np.full(len(world), -1)
    source[point] = keypoint
    np.testing.assert_array_equal(source[point], keypoint)
    assert np.bincount(point).min() >= 2 and set(view) == set(range(6))
    assert aligned_error(world.points, points[source]) < 1e-3


def test_a_lens_is_taken_out_of_the_keypoints():
    views, truth, _ = make_scene(lens=LENS)
    (world,) = sfm.map_views(views, SIZE, CAMERA, LENS)
    assert aligned_error(centers(world.poses), centers(truth)) < 1e-3
    # Without the lens the map bends.
    (bent,) = sfm.map_views(views, SIZE, CAMERA)
    assert aligned_error(centers(bent.poses), centers(truth)) > 3e-3


def test_keypoints_that_the_lens_drops_do_not_shift_the_others():
    # This lens maps nothing to beyond a radius of 0.77, so such a keypoint has no source.
    views, _, _ = make_scene(lens=[-0.25, 0, 0, 0])
    moved = []
    for keypoints, descriptors in views:
        xy = np.concatenate([[[2000.0, 240.0]], keypoints.xy])
        first = np.zeros((1, 32), np.uint8)
        moved.append((features.KeyPoints(xy), np.concatenate([first, descriptors])))
    lens = np.array([-0.25, 0, 0, 0])
    (plain,) = sfm.map_views(views, SIZE, CAMERA, lens)
    (world,) = sfm.map_views(moved, SIZE, CAMERA, lens)
    np.testing.assert_array_equal(world.observations, plain.observations + [0, 0, 1])


def test_places_that_nothing_links_are_maps_of_their_own():
    here, _, _ = make_scene(5, seed=0)
    there, truth, _ = make_scene(5, seed=1)
    maps = sfm.map_views(here + there, SIZE, CAMERA)
    assert sorted(m.views.tolist() for m in maps) == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]
    second = next(m for m in maps if m.views[0] == 5)
    assert aligned_error(centers(second.poses), centers(truth)) < 1e-4
    assert set(second.observations[:, 1]) == {5, 6, 7, 8, 9}


def test_nothing_to_map_gives_no_map():
    assert sfm.map_views([], SIZE, CAMERA) == []
    views, _, _ = make_scene(1)
    assert sfm.map_views(views, SIZE, CAMERA) == []
    empty = (features.KeyPoints(np.zeros((0, 2))), np.zeros((0, 32), np.uint8))
    assert sfm.map_views([empty] * 3, SIZE, CAMERA) == []


def test_the_window_limits_which_views_are_compared():
    views, _, _ = make_scene(4)
    # Every other view shows something else, so only a window of 2 sees across.
    other, _, _ = make_scene(4, seed=1)
    mixed = [views[0], other[0], views[1], other[1], views[2], other[2], views[3], other[3]]
    assert sfm.map_views(mixed, SIZE, CAMERA, window=1) == []
    assert len(sfm.map_views(mixed, SIZE, CAMERA, window=2)) == 2


def test_bad_arguments_are_named():
    views, _, _ = make_scene(3)
    keypoints, descriptors = views[0]
    with pytest.raises(TypeError, match=r"features\[1\]"):
        sfm.map_views([views[0], descriptors], SIZE, CAMERA)
    with pytest.raises(TypeError, match=r"features\[0\].*uint8"):
        sfm.map_views([(keypoints, descriptors.astype(np.float32))], SIZE, CAMERA)
    with pytest.raises(ValueError, match=r"features\[0\]"):
        sfm.map_views([(keypoints, descriptors[:-1])], SIZE, CAMERA)
    with pytest.raises(ValueError, match=r"features\[1\].*32"):
        sfm.map_views([views[0], (keypoints, descriptors[:, :16])], SIZE, CAMERA)
    with pytest.raises(ValueError, match="window"):
        sfm.map_views(views, SIZE, CAMERA, window=0)
    with pytest.raises(ValueError, match="size"):
        sfm.map_views(views, (0, 480), CAMERA)
    with pytest.raises(ValueError, match="camera_matrix"):
        sfm.map_views(views, SIZE, np.zeros((3, 3)))
    with pytest.raises(ValueError, match="dist_coeffs"):
        sfm.map_views(views, SIZE, CAMERA, np.zeros(3))


def make_photos(cameras, n_views=10, seed=3):
    """Photos around a scene, in no order: of each camera (focal, size, k1, k2) in turn."""
    rng = np.random.default_rng(seed)
    points = rng.uniform([-2, -1.5, -2], [2, 1.5, 2], (400, 3))
    descriptors = rng.integers(0, 256, (400, 32), np.uint8)
    photos, sizes, poses = [], [], []
    for i in range(n_views):
        focal, (width, height), k1, k2 = cameras[i % len(cameras)]
        angle = 0.14 * (i * 3 % n_views) - 0.6
        c, s = np.cos(angle), np.sin(angle)
        pose = np.eye(4)
        pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        pose[:3, 3] = [0.1 * np.sin(5 * angle), 0.2 * np.cos(3 * angle), 6]
        p = points @ pose[:3, :3].T + pose[:3, 3]
        x, y = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
        r2 = x * x + y * y
        stretch = focal * (1 + k1 * r2 + k2 * r2 * r2)
        xy = np.stack([stretch * x + (width - 1) / 2, stretch * y + (height - 1) / 2], axis=1)
        photos.append((features.KeyPoints(xy), descriptors))
        sizes.append((width, height))
        poses.append(pose)
    return photos, sizes, np.array(poses)


PHONES = [(700.0, (640, 480), -0.2, 0.05), (1300.0, (1000, 750), 0.08, 0.0)]


def test_photos_tell_their_cameras():
    photos, sizes, truth = make_photos(PHONES)
    found = sfm.map_photos(photos, sizes)
    (world,) = found.maps
    assert found.converged and "1 maps, 2 cameras" in repr(found)
    assert found.camera_of.tolist() == [0, 1] * 5
    assert world.views.tolist() == list(range(10))
    assert aligned_error(centers(world.poses), centers(truth)) < 1e-3
    assert found.camera_matrices.shape == (2, 3, 3) and found.dist_coeffs.shape == (2, 5)
    for k, d, (focal, size, k1, k2) in zip(found.camera_matrices, found.dist_coeffs, PHONES):
        np.testing.assert_allclose([k[0, 0], k[1, 1]], focal, rtol=1e-3)
        np.testing.assert_array_equal(k[:2, 2], (np.array(size) - 1) / 2)
        np.testing.assert_allclose(d, [k1, k2, 0, 0, 0], atol=2e-2)


def test_known_cameras_stay_as_they_are():
    photos, sizes, truth = make_photos(PHONES)
    matrices = np.array(
        [[[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]] for f, (w, h), _, _ in PHONES]
    )
    lenses = np.array([[k1, k2] for *_, k1, k2 in PHONES])
    found = sfm.map_photos(
        photos, sizes, camera_matrices=matrices, dist_coeffs=lenses, refine="none", similar=4
    )
    np.testing.assert_array_equal(found.camera_matrices, matrices)
    np.testing.assert_array_equal(found.dist_coeffs[:, :2], lenses)
    assert len(found.maps[0].views) == 10
    assert aligned_error(centers(found.maps[0].poses), centers(truth)) < 1e-3
    # A focal length that is 20 % off is corrected.
    wrong = matrices * [[1.2, 1, 1], [1, 1.2, 1], [1, 1, 1]]
    found = sfm.map_photos(
        photos, sizes, camera_matrices=wrong, dist_coeffs=lenses, refine="focal"
    )
    np.testing.assert_allclose(found.camera_matrices[:, 0, 0], [700, 1300], rtol=1e-3)
    np.testing.assert_array_equal(found.dist_coeffs[:, :2], lenses)


def test_no_photos_give_no_map():
    found = sfm.map_photos([], (640, 480))
    assert found.maps == [] and found.camera_matrices.shape == (0, 3, 3)
    photos, sizes, _ = make_photos(PHONES, n_views=2)
    found = sfm.map_photos(photos[:1], sizes[:1])
    assert found.maps == [] and not found.converged


def test_bad_photo_arguments_are_named():
    photos, sizes, _ = make_photos(PHONES, n_views=2)
    matrices = np.array([CAMERA, CAMERA])
    for name, kwargs in [
        ("sizes", {"sizes": sizes[:1]}),
        ("sizes", {"sizes": (0, 480)}),
        ("camera_of", {"camera_of": [0]}),
        ("camera_of", {"camera_of": [0, 2**40]}),
        ("refine", {"refine": "all"}),
        ("similar", {"similar": 0}),
        ("camera_matrices", {"refine": "none"}),
        ("camera_matrices", {"camera_matrices": matrices[:1]}),
        ("camera_matrices", {"camera_matrices": 0 * matrices}),
        ("dist_coeffs", {"dist_coeffs": np.zeros((2, 2))}),
        ("dist_coeffs", {"camera_matrices": matrices, "dist_coeffs": np.zeros((2, 3))}),
        ("distortion", {"camera_matrices": matrices, "dist_coeffs": np.ones((2, 5))}),
    ]:
        with pytest.raises(ValueError, match=name):
            sfm.map_photos(photos, **{"sizes": sizes, **kwargs})
    with pytest.raises(TypeError, match="sizes"):
        sfm.map_photos(photos, 640)
