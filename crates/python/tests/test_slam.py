"""cv_native.slam on a rendered camera path in front of a textured wall."""

import numpy as np
import pytest
from cv_native import optimize, runtime, slam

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


def render(center, angle, k1=0.0):
    """Image, depth and world-to-camera transform of a camera that turned about y.

    `k1` is the radial coefficient of its lens."""
    y, x = np.mgrid[:240, :320]
    x, y = (x - 160) / 400, (y - 120) / 400
    ideal_x, ideal_y = x, y
    for _ in range(50 if k1 else 0):
        scale = 1 + k1 * (ideal_x**2 + ideal_y**2)
        ideal_x, ideal_y = x / scale, y / scale
    rays = np.stack([ideal_x, ideal_y, np.ones_like(x)], axis=-1)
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
    assert tracker.finish() is None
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


def test_the_lens_is_corrected():
    def error(**lens):
        tracker = slam.Slam((320, 240), CAMERA, **lens)
        worst = 0.0
        for i in range(8):
            image, depth, truth = render(np.array([0.05 * i, 0.0, 0.0]), 0.01 * i, k1=-0.4)
            pose, _ = tracker.process_frame(image, depth)
            worst = max(worst, np.linalg.norm(pose[:3, 3] - truth[:3, 3]))
        return worst

    known = error(dist_coeffs=np.array([-0.4, 0, 0, 0, 0]))
    # From 32 different starts the error is at most 0.022, and about 0.41 without the lens.
    assert known < 0.03
    assert error() > 10 * known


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


def test_an_imu_gives_a_single_camera_the_metre():
    """The camera swings before the wall; y points down, and the IMU is turned about z."""
    mount = np.array([[0.0, -1, 0, 0.04], [1, 0, 0, -0.02], [0, 0, 1, 0.01], [0, 0, 0, 1]])
    bias = np.array([0.01, -0.02, 0.015, 0.05, -0.03, 0.04])

    def center(t):
        return np.stack(
            [0.35 * np.sin(1.9 * t), 0.2 * np.sin(2.6 * t), 0.3 * np.sin(1.4 * t)], axis=-1
        )

    def angle(t):
        return 0.1 * np.sin(1.7 * t)

    times = np.arange(901) / 200
    c, s = np.cos(angle(times)), np.sin(angle(times))
    zero, one = np.zeros_like(c), np.ones_like(c)
    world_from_camera = np.stack([c, zero, s, zero, one, zero, -s, zero, c], axis=-1)
    world_from_body = world_from_camera.reshape(-1, 3, 3) @ mount[:3, :3].T
    step = 1e-3

    def body(t):
        c, s = np.cos(angle(t)), np.sin(angle(t))
        arm = -mount[:3, :3].T @ mount[:3, 3]  # the IMU seen from the camera
        return center(t) + np.stack(
            [c * arm[0] + s * arm[2], 0 * t + arm[1], -s * arm[0] + c * arm[2]], axis=-1
        )

    accel = (body(times + step) - 2 * body(times) + body(times - step)) / step**2
    accel -= [0, 9.81, 0]
    rate = (angle(times + step) - angle(times - step)) / (2 * step)
    gyro = np.stack([zero, rate, zero], axis=-1) @ mount[:3, :3].T + bias[:3]
    accel = np.einsum("nji,nj->ni", world_from_body, accel) + bias[3:]

    tracker = slam.Slam((320, 240), CAMERA)
    tracker.set_imu(mount, optimize.ImuNoise())
    for i in range(90):
        t = i / 20
        log = slice(max(0, 10 * (i - 1)), 10 * i + 1)
        tracker.feed_imu(times[log], gyro[log], accel[log], t)
        try:
            tracker.process_frame(render(center(t), angle(t))[0])
        except RuntimeError:
            assert i < 20
    state = tracker.inertial_state
    assert state.time == t and state.pose.shape == (4, 4) and state.velocity.shape == (3,)
    poses, _ = tracker.trajectory()
    known = np.flatnonzero(~np.isnan(poses[:, 0, 0]))
    way = np.linalg.inv(poses[known])[:, :3, 3]
    truth = center(known / 20)
    spread = np.linalg.norm(way - way.mean(0)) / np.linalg.norm(truth - truth.mean(0))
    assert abs(spread - 1) < 0.03
    assert abs(np.linalg.norm(state.gravity) - 9.81) < 0.01
    # Down, seen from the camera.
    assert (state.pose[:3, :3] @ state.gravity)[1] > 9.8
    np.testing.assert_allclose(state.bias[:3], bias[:3], atol=3e-3)


def test_an_imu_needs_its_place_and_time():
    tracker = slam.Slam((320, 240), CAMERA)
    log = np.arange(3) / 100, np.zeros((3, 3)), np.zeros((3, 3))
    with pytest.raises(RuntimeError, match="set_imu"):
        tracker.feed_imu(*log, 0.02)
    with pytest.raises(ValueError, match="^gravity"):
        tracker.set_imu(gravity=0)
    with pytest.raises(ValueError, match="^body_from_camera"):
        tracker.set_imu(np.ones((4, 4)))
    tracker.set_imu()
    with pytest.raises(ValueError, match="^times"):
        tracker.feed_imu(log[0][::-1].copy(), *log[1:], 0.02)
    tracker.feed_imu(*log, 0.02)
    with pytest.raises(RuntimeError, match="must increase"):
        tracker.feed_imu(*log, 0.01)
    assert tracker.inertial_state is None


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
