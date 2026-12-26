"""cv_native.localization on points with descriptors of their own, seen by cameras on an arc."""

import numpy as np
import pytest
from cv_native import features, localization, sfm

SIZE = (640, 480)
CAMERA = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
LENS = np.array([-0.2, 0.05, 0.001, -0.002])


@pytest.fixture(scope="module", params=[32, 128], ids=["orb", "sift"])
def place(request):
    """Points, and what a detector finds of them: 32 bytes as ORB has, 128 as SIFT."""
    rng = np.random.default_rng(0)
    points = rng.uniform([-1, -1, 3.5], [2.2, 1, 6.5], (200, 3))
    return points, rng.integers(0, 256, (200, request.param), np.uint8)


def camera_at(position):
    """The world-to-camera transform at this many steps of an arc."""
    c, s = np.cos(0.03 * position), np.sin(0.03 * position)
    pose = np.eye(4)
    pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    pose[:3, 3] = -pose[:3, :3] @ [0.2 * position, 0.03 * position, 0]
    return pose


def look(place, pose, lens=None, order=None):
    points, descriptors = place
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
    order = np.arange(len(points)) if order is None else order
    return features.KeyPoints(xy[order]), descriptors[order]


def make_map(place, lens=None, **options):
    poses = [camera_at(i) for i in range(6)]
    views = [look(place, pose, lens) for pose in poses]
    return localization.build_map(views, poses, SIZE, CAMERA, lens, **options)


@pytest.mark.parametrize("lens", [None, LENS], ids=["pinhole", "lens"])
def test_a_new_image_is_located(place, lens):
    points, _ = place
    world = make_map(place, lens)
    assert len(world) == 200 and repr(world) == "LandmarkMap(6 views, 200 points)"
    assert world.points.dtype == np.float32 and world.points.shape == (200, 3)
    assert world.observations.dtype == np.int64 and world.observations.shape == (1200, 3)
    point, _, keypoint = world.observations.T
    np.testing.assert_allclose(world.points[point], points[keypoint], atol=1e-4)

    truth = camera_at(2.5)
    order = np.random.default_rng(1).permutation(200)
    found = world.localize(*look(place, truth, lens, order), SIZE, CAMERA, lens)
    np.testing.assert_allclose(found.pose, truth, atol=1e-5)
    assert found.inliers.dtype == np.int64 and len(found.inliers) == 200
    keypoint, point = found.inliers.T
    np.testing.assert_allclose(world.points[point], points[order[keypoint]], atol=1e-4)
    assert sorted(found.views) == list(range(6))
    assert found.error < 1e-2 and found.position_std < 1e-4 and found.rotation_std < 1e-2


def test_another_camera_may_ask(place):
    camera = np.array([[800.0, 0, 500], [0, 800, 400], [0, 0, 1]])
    truth = camera_at(3.3)
    keypoints, descriptors = look(place, truth)
    xy = (keypoints.xy - [320, 240]) / 500 * 800 + [500, 400]
    found = make_map(place).localize(features.KeyPoints(xy), descriptors, (1000, 800), camera)
    np.testing.assert_allclose(found.pose, truth, atol=1e-5)


def test_a_place_that_is_not_in_the_map_gives_none(place):
    world = make_map(place)
    rng = np.random.default_rng(5)
    xy = features.KeyPoints(rng.uniform(0, 480, (200, 2)))
    other = rng.integers(0, 256, place[1].shape, np.uint8)
    assert world.localize(xy, other, SIZE, CAMERA) is None
    # The right descriptors at places that fit no camera.
    assert world.localize(xy, place[1], SIZE, CAMERA) is None
    empty = features.KeyPoints(np.zeros((0, 2)))
    assert world.localize(empty, place[1][:0], SIZE, CAMERA) is None


def test_a_reconstruction_becomes_a_map(place):
    views = [look(place, camera_at(i), LENS) for i in range(6)]
    (scene,) = sfm.map_views(views, SIZE, CAMERA, LENS)
    world = localization.map_from_reconstruction(scene, views, SIZE, CAMERA, LENS)
    np.testing.assert_array_equal(world.points, scene.points)
    np.testing.assert_array_equal(world.observations, scene.observations)
    # The image of a view is found where the reconstruction has its camera.
    found = world.localize(*views[3], SIZE, CAMERA, LENS)
    np.testing.assert_allclose(found.pose, scene.poses[3], atol=1e-3)
    with pytest.raises(ValueError, match="features: expected those"):
        localization.map_from_reconstruction(scene, views[:3], SIZE, CAMERA, LENS)


def test_arguments_are_checked(place):
    poses = [camera_at(i) for i in range(2)]
    views = [look(place, pose) for pose in poses]
    with pytest.raises(ValueError, match="poses"):
        localization.build_map(views, poses[:1], SIZE, CAMERA)
    with pytest.raises(ValueError, match=r"poses\[1\]"):
        localization.build_map(views, [poses[0], np.zeros((4, 4))], SIZE, CAMERA)
    with pytest.raises(ValueError, match="neighbors"):
        localization.build_map(views, poses, SIZE, CAMERA, neighbors=0)
    world = localization.build_map(views, poses, SIZE, CAMERA)
    keypoints, descriptors = views[0]
    with pytest.raises(ValueError, match="descriptors"):
        world.localize(keypoints, descriptors[:, :16].copy(), SIZE, CAMERA)
    with pytest.raises(ValueError, match="descriptors"):
        world.localize(keypoints, descriptors[:50], SIZE, CAMERA)
    with pytest.raises(ValueError, match="candidates"):
        world.localize(keypoints, descriptors, SIZE, CAMERA, candidates=0)
    with pytest.raises(ValueError, match="min_inliers"):
        world.localize(keypoints, descriptors, SIZE, CAMERA, min_inliers=3)
    assert len(localization.build_map([], [], SIZE, CAMERA)) == 0
