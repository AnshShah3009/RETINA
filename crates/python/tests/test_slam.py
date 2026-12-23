"""cv_native.slam on a rendered camera path in front of a textured wall."""

import numpy as np
import pytest
from cv_native import runtime, slam

CAMERA = np.array([[400.0, 0, 160], [0, 400, 120], [0, 0, 1]])


def make_wall():
    """Random rectangles, 300 pixels per metre."""
    rng = np.random.default_rng(11)
    wall = np.full((900, 1200), 128, np.uint8)
    for _ in range(900):
        top, left = rng.integers(0, 890), rng.integers(0, 1190)
        height, width = rng.integers(6, 50, 2)
        wall[top : top + height, left : left + width] = rng.integers(0, 256)
    return wall


WALL = make_wall()


def render(center, angle):
    """Image, depth and world-to-camera transform of a camera that turned about y."""
    y, x = np.mgrid[:240, :320]
    rays = np.stack([(x - 160) / 400, (y - 120) / 400, np.ones_like(x, float)], axis=-1)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    rays = rays @ rotation.T
    depth = (2 - center[2]) / rays[..., 2]  # the wall is the plane z = 2
    points = center + rays * depth[..., None]
    u, v = points[..., 0] * 300 + 600, points[..., 1] * 300 + 450
    left, top = np.int64(u), np.int64(v)
    right, below = u - left, v - top
    image = sum(
        weight * WALL[top + dy, left + dx]
        for dy, dx, weight in (
            (0, 0, (1 - below) * (1 - right)),
            (0, 1, (1 - below) * right),
            (1, 0, below * (1 - right)),
            (1, 1, below * right),
        )
    )
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation.T, -rotation.T @ center
    return np.uint8(image), depth.astype(np.float32), pose


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_rgbd_tracking_follows_the_camera(device):
    if device == "gpu" and not runtime.gpu_available():
        pytest.skip("no GPU")
    with runtime.use_device(device):
        tracker = slam.Slam((320, 240), CAMERA)
    for i in range(20):
        center = np.array([0.02 * i, 0.01 * np.sin(i / 4), 0.01 * i])
        image, depth, truth = render(center, 0.004 * i)
        pose, tracked = tracker.process_frame(image, depth)
        assert pose.shape == (4, 4) and tracked.dtype == np.int64 and len(tracked) > 30
        assert np.linalg.norm(pose[:3, :3].T @ -pose[:3, 3] - center) < 0.06
        np.testing.assert_allclose(pose[:3, :3], truth[:3, :3], atol=0.04)
    assert tracker.num_map_points >= len(tracked) and tracker.num_keyframes >= 1


def test_stereo_tracking_and_the_trajectory():
    tracker = slam.Slam((320, 240), CAMERA)
    assert tracker.trajectory()[0].shape == (0, 4, 4)
    returned = []
    for i in range(12):
        center = np.array([0.02 * i, 0, 0.01 * i])
        left, _, truth = render(center, 0)
        right = render(center + [0.1, 0, 0], 0)[0]
        pose, tracked = tracker.process_stereo(left, right, 0.1)
        assert len(tracked) > 30
        np.testing.assert_allclose(pose, truth, atol=0.05)
        returned.append(pose)
    with pytest.raises(RuntimeError):
        tracker.process_frame(np.zeros_like(left))
    poses, parts = tracker.trajectory()
    assert poses.shape == (13, 4, 4) and poses.dtype == np.float64
    np.testing.assert_allclose(poses[:12], returned, atol=0.03)
    assert np.isnan(poses[12]).all()
    assert parts.dtype == np.int64 and parts.tolist() == [0] * 12 + [-1]
    assert tracker.num_loops == 0


def test_a_camera_that_was_covered_goes_on_in_a_new_part():
    tracker = slam.Slam((320, 240), CAMERA)
    image, depth, _ = render(np.array([-1.0, 0, 0]), 0)
    tracker.process_frame(image, depth)
    for _ in range(11):
        with pytest.raises(RuntimeError):
            tracker.process_frame(np.zeros_like(image), np.zeros_like(depth))
    image, depth, _ = render(np.array([1.0, 0, 0]), 0)  # sees nothing of the first image
    tracker.process_frame(image, depth)
    assert tracker.trajectory()[1].tolist() == [0] + [-1] * 11 + [1]


def through_lens(k1, *images):
    """What a lens with one radial coefficient makes of rendered images."""
    y, x = np.mgrid[:240, :320]
    xd, yd = (x - 160) / 400, (y - 120) / 400
    ideal_x, ideal_y = xd, yd
    for _ in range(50):
        scale = 1 + k1 * (ideal_x**2 + ideal_y**2)
        ideal_x, ideal_y = xd / scale, yd / scale
    u, v = ideal_x * 400 + 160, ideal_y * 400 + 120
    u, v = np.rint(u).astype(int), np.rint(v).astype(int)
    inside = (u >= 0) & (u < 320) & (v >= 0) & (v < 240)
    return [np.where(inside, i[v.clip(0, 239), u.clip(0, 319)], 0).astype(i.dtype) for i in images]


def test_the_lens_is_corrected():
    def error(**lens):
        tracker = slam.Slam((320, 240), CAMERA, **lens)
        worst = 0.0
        for i in range(8):
            image, depth, truth = render(np.array([0.05 * i, 0.0, 0.0]), 0.01 * i)
            pose, _ = tracker.process_frame(*through_lens(-0.4, image, depth))
            worst = max(worst, np.linalg.norm(pose[:3, 3] - truth[:3, 3]))
        return worst

    known = error(dist_coeffs=np.array([-0.4, 0, 0, 0, 0]))
    assert known < 0.02
    assert error() > 2 * known


def test_a_lens_needs_the_right_coefficients():
    with pytest.raises(ValueError, match="dist_coeffs"):
        slam.Slam((320, 240), CAMERA, dist_coeffs=np.zeros(3))
    with pytest.raises(ValueError, match="dist_coeffs"):
        slam.Slam((320, 240), CAMERA, dist_coeffs=np.zeros(5), fisheye=True)
    slam.Slam((320, 240), CAMERA, dist_coeffs=np.zeros(4), fisheye=True)


def test_the_first_frame_without_depth_has_no_pose():
    tracker = slam.Slam((320, 240), CAMERA)
    with pytest.raises(RuntimeError, match="no pose yet"):
        tracker.process_frame(render(np.zeros(3), 0)[0])


def test_bad_input():
    with pytest.raises(ValueError, match="^size: expected a positive"):
        slam.Slam((0, 240), CAMERA)
    with pytest.raises(ValueError, match="^camera_matrix: expected"):
        slam.Slam((320, 240), CAMERA.T)
    with pytest.raises(TypeError, match="^camera_matrix: expected dtype float64"):
        slam.Slam((320, 240), CAMERA.astype(np.float32))
    tracker = slam.Slam((320, 240), CAMERA)
    image, depth, _ = render(np.zeros(3), 0)
    with pytest.raises(ValueError, match=r"^image: expected shape \(240, 320\), got \(320, 240\)"):
        tracker.process_frame(image.T)
    with pytest.raises(TypeError, match="^depth: expected dtype float32"):
        tracker.process_frame(image, depth.astype(np.float64))
    with pytest.raises(ValueError, match=r"^depth: expected shape \(240, 320\)"):
        tracker.process_frame(image, depth[1:])
    with pytest.raises(ValueError, match=r"^right: expected shape \(240, 320\)"):
        tracker.process_stereo(image, image[1:], 0.1)
    with pytest.raises(ValueError, match="^baseline: expected a positive distance, got -1"):
        tracker.process_stereo(image, image, -1.0)
    with pytest.raises(ValueError, match="^max_disparity: expected 1 to the image width"):
        tracker.process_stereo(image, image, 0.1, 0)
    # An image without texture and a depth image without values are not a crash.
    with pytest.raises(RuntimeError):
        tracker.process_frame(np.zeros_like(image), np.zeros_like(depth))
