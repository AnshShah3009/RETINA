"""cv_native.calib on rigs of cameras, with priors, and on kinds of image pairs."""

import numpy as np
import pytest
from cv_native import calib

CAMERA = np.array([[500.0, 0, 320], [0, 505, 240], [0, 0, 1]])
LENS = np.array([-0.2, 0.05, 0.001, -0.0005])
FISHEYE = np.array([0.05, -0.01, 0.002, -0.0005])


def make_pose(vector, shift):
    """Rodrigues' formula, and a translation."""
    angle = np.linalg.norm(vector) or 1.0
    x, y, z = np.asarray(vector) / angle
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    pose = np.eye(4)
    pose[:3, :3] += np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross
    pose[:3, 3] = shift
    return pose


POSE = make_pose([0.2, -0.9, 0.1], [1.5, -0.4, 2.0])
MOTION = make_pose([0.03, 0.3, -0.05], [0.4, -0.05, 0.6])
# Four cameras on the sides of a box that look outwards.
FROM_RIG = np.array([make_pose([0, i * np.pi / 2, 0], [0.02, -0.1, -0.3]) for i in range(4)])
MATRICES = np.array([CAMERA] * 4)


def position(pose):
    return -pose[:3, :3].T @ pose[:3, 3]


def scene(n, lens=None, fisheye=False, noise=0.0):
    """Points around a rig, their pixels and the cameras that see them."""
    rng = np.random.default_rng(1)
    camera = np.arange(n) % 4
    seen = rng.uniform([-0.5, -0.4, 2], [0.5, 0.4, 8], (n, 3))
    seen[:, :2] *= seen[:, 2:]
    pixels = calib.project_points(seen, np.eye(4), CAMERA, lens, fisheye=fisheye)
    from_camera = np.linalg.inv(FROM_RIG @ POSE)[camera]
    points = np.einsum("nij,nj->ni", from_camera[:, :3, :3], seen) + from_camera[:, :3, 3]
    return points, pixels + noise * rng.standard_normal((n, 2)), camera


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("lens, fisheye", [(None, False), (LENS, False), (FISHEYE, True)])
def test_rig_pose_leaves_outliers_out(dtype, lens, fisheye):
    points, pixels, camera = scene(80, lens, fisheye)
    pixels[::4] += [40, -25]
    lenses = None if lens is None else [lens] * 4
    pose, inliers = calib.solve_rig_pnp_ransac(
        points.astype(dtype), pixels, camera, MATRICES, FROM_RIG, lenses, fisheye, threshold=2.0
    )
    np.testing.assert_allclose(pose, POSE, atol=1e-5)
    np.testing.assert_array_equal(inliers, np.arange(80) % 4 != 0)


def test_rig_pose_with_scale():
    points, pixels, camera = scene(80)
    pixels[::4] += [40, -25]
    pose, scale, inliers = calib.solve_rig_pnp_scale_ransac(
        points / 2.5, pixels, camera, list(MATRICES), list(FROM_RIG)
    )
    np.testing.assert_allclose(pose, POSE, atol=1e-6)
    assert scale == pytest.approx(2.5, abs=1e-6)
    np.testing.assert_array_equal(inliers, np.arange(80) % 4 != 0)


def test_one_camera_is_solve_pnp():
    points, pixels, camera = scene(200, LENS, noise=0.5)
    points, pixels = points[camera == 1], pixels[camera == 1]
    start = FROM_RIG[1] @ POSE
    expected = calib.solve_pnp(points, pixels, CAMERA, LENS)
    found, information = calib.refine_pnp(start, points, pixels, CAMERA, LENS)
    np.testing.assert_allclose(found, expected, atol=1e-7)
    rig, _ = calib.refine_rig_pnp(
        start, points, pixels, np.zeros(50, int), [CAMERA], [np.eye(4)], [LENS]
    )
    np.testing.assert_allclose(rig, found, atol=1e-12)
    np.testing.assert_allclose(information, information.T)


def test_weights_and_priors_change_the_pose():
    points, pixels, camera = scene(80)
    rig = (MATRICES, FROM_RIG)
    # A weight of zero takes a wrong pixel out.
    pixels[0] += 30
    weights = np.ones(80)
    weights[0] = 0
    found, information = calib.refine_rig_pnp(POSE, points, pixels, camera, *rig, weights=weights)
    np.testing.assert_allclose(found, POSE, atol=1e-8)
    robust, _ = calib.refine_rig_pnp(POSE, points, pixels, camera, *rig, cauchy_scale=0.5)
    plain, _ = calib.refine_rig_pnp(POSE, points, pixels, camera, *rig)
    assert np.abs(robust - POSE).max() < 1e-3 < np.abs(plain - POSE).max()
    # A sure prior is the result, whatever the pixels say.
    prior = make_pose([0.2, -0.9, 0.11], [1.5, -0.4, 2.1])
    kept, sure = calib.refine_pnp(
        FROM_RIG[0] @ POSE,
        points[camera == 0],
        pixels[camera == 0],
        CAMERA,
        prior_pose=prior,
        prior_information=np.eye(6) * 1e14,
    )
    np.testing.assert_allclose(kept, prior, atol=1e-5)
    assert sure[5, 5] > 1e13 > information[5, 5]


def test_motion_of_a_rig_has_a_length():
    rng = np.random.default_rng(3)
    points = rng.uniform(-6, 6, (6000, 3))
    moved = points @ MOTION[:3, :3].T + MOTION[:3, 3]
    pixels, seen = [], []
    for before_or_after in (points, moved):
        in_camera = np.einsum("cij,nj->cni", FROM_RIG[:, :3, :3], before_or_after)
        in_camera += FROM_RIG[:, None, :3, 3]
        z = np.where(in_camera[..., 2] > 0.5, in_camera[..., 2], np.nan)
        pixel = in_camera[..., :2] / z[..., None] * [500, 505] + [320, 240]
        pixels.append(pixel)
        seen.append(((pixel > 0) & (pixel < [640, 480])).all(2))
    first, second, i = np.nonzero(seen[0][:, None] & seen[1][None])
    pixels1, pixels2 = pixels[0][first, i], pixels[1][second, i]
    pixels2[::4] = rng.uniform(0, 480, pixels2[::4].shape)
    pose, inliers = calib.estimate_rig_motion(
        pixels1, pixels2, first, second, MATRICES, FROM_RIG, threshold=0.5
    )
    np.testing.assert_allclose(pose, MOTION, atol=1e-6)
    assert inliers.dtype == np.bool_
    good = np.arange(len(i)) % 4 != 0
    assert len(i) > 400 and inliers[good].all() and inliers[~good].mean() < 0.05


# To the side, so that the epipolar lines are nearly horizontal.
SIDEWAYS = make_pose([0.03, -0.12, 0.02], [0.7, -0.1, 0.15])


def image_pair(points, motion):
    first = calib.project_points(points, np.eye(4), CAMERA)
    second = calib.project_points(points, motion, CAMERA)
    second[::5] += [10, 60]
    return first, second


def test_kinds_of_image_pairs():
    cloud = np.random.default_rng(5).uniform([-1.5, -1, 3], [1.5, 1, 6], (200, 3))
    wall = np.c_[cloud[:, :2], 4 + 0.3 * cloud[:, 0]]
    turn = SIDEWAYS.copy()
    turn[:3, 3] = 0
    wrong = CAMERA.copy()
    wrong[0, 0] = wrong[1, 1] = 250
    good = np.arange(200) % 5 != 0
    cases = [
        (cloud, SIDEWAYS, CAMERA, "calibrated"),
        (cloud, SIDEWAYS, wrong, "uncalibrated"),
        (cloud, SIDEWAYS, None, "uncalibrated"),
        (wall, SIDEWAYS, CAMERA, "planar"),
        (cloud, turn, CAMERA, "rotation"),
        (wall, SIDEWAYS, None, "planar_or_rotation"),
        (cloud, turn, None, "planar_or_rotation"),
        (cloud[:10], SIDEWAYS, CAMERA, "degenerate"),
        (cloud[:0], SIDEWAYS, None, "degenerate"),
    ]
    for points, motion, k, kind in cases:
        first, second = image_pair(points, motion)
        pair = calib.classify_image_pair(first, second, k, k)
        assert pair.kind == kind and pair.inliers.shape == (len(points),)
        if kind == "degenerate":
            assert not pair.inliers.any() and pair.pose is None and pair.fundamental is None
            continue
        assert pair.inliers[good].all() and not pair.inliers[~good].any()
        if kind == "calibrated":
            shift = SIDEWAYS[:3, 3] / np.linalg.norm(SIDEWAYS[:3, 3])
            np.testing.assert_allclose(pair.pose[:3, :3], SIDEWAYS[:3, :3], atol=1e-6)
            np.testing.assert_allclose(pair.pose[:3, 3], shift, atol=1e-6)
            assert 0.1 < pair.triangulation_angle < 0.2
        if kind.endswith("calibrated"):
            ones = np.ones((160, 1))
            a, b = np.hstack([first[good], ones]), np.hstack([second[good], ones])
            lines = a @ pair.fundamental.T
            distance = np.abs((b * lines).sum(1)) / np.linalg.norm(lines[:, :2], axis=1)
            assert distance.max() < 1e-4
        if kind == "rotation":
            np.testing.assert_allclose(pair.pose, turn, atol=1e-6)
            assert pair.triangulation_angle == 0


def test_bad_input_names_the_argument():
    points, pixels, camera = scene(20)
    solve = calib.solve_rig_pnp_ransac
    rig = (MATRICES, FROM_RIG)
    refine = calib.refine_pnp
    pair = calib.classify_image_pair
    cases = [
        ("image_points", lambda: solve(points, pixels[1:], camera, *rig)),
        ("camera_indices", lambda: solve(points, pixels, camera[1:], *rig)),
        ("camera_indices", lambda: solve(points, pixels, camera - 1, *rig)),
        ("solve_rig_pnp_usac: camera index", lambda: solve(points, pixels, camera + 1, *rig)),
        ("solve_rig_pnp_usac needs", lambda: solve(points[:3], pixels[:3], camera[:3], *rig)),
        ("camera_matrices", lambda: solve(points, pixels, camera, [], [])),
        ("camera_matrices", lambda: solve(points, pixels, camera, -MATRICES, FROM_RIG)),
        ("cams_from_rig", lambda: solve(points, pixels, camera, MATRICES, FROM_RIG[1:])),
        ("cams_from_rig", lambda: solve(points, pixels, camera, MATRICES, 2 * FROM_RIG)),
        ("dist_coeffs", lambda: solve(points, pixels, camera, *rig, [LENS])),
        ("dist_coeffs", lambda: solve(points, pixels, camera, *rig, [LENS[:3]] * 4, True)),
        ("threshold", lambda: solve(points, pixels, camera, *rig, threshold=0.0)),
        ("prior_information", lambda: refine(POSE, points, pixels, CAMERA, prior_pose=POSE)),
        ("prior_pose", lambda: refine(POSE, points, pixels, CAMERA, prior_information=np.eye(6))),
        ("cauchy_scale", lambda: refine(POSE, points, pixels, CAMERA, cauchy_scale=0.0)),
        ("refine_rig_pose: ", lambda: refine(POSE, points, pixels, CAMERA, weights=np.ones(3))),
        ("points2", lambda: pair(pixels, pixels[1:])),
        ("camera_matrix2", lambda: pair(pixels, pixels, CAMERA)),
        ("threshold", lambda: pair(pixels, pixels, threshold=-1.0)),
        (
            "camera_indices2",
            lambda: calib.estimate_rig_motion(pixels, pixels, camera, camera[1:], *rig),
        ),
    ]
    for message, call in cases:
        with pytest.raises(ValueError, match=f".*{message}"):
            call()
    with pytest.raises(TypeError, match="^camera_indices: .*int64"):
        solve(points, pixels, camera.astype(float), *rig)
