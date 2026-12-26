"""Hand-eye calibration, transforms, rotations, poses and epipolar geometry in cv_native.calib.

The values are those of OpenCV, or of the scene that made the input.
"""

import numpy as np
import pytest
from cv_native import calib

CAMERA = np.array([[600.0, 0, 330], [0, 590, 235], [0, 0, 1]])
CAMERA2 = np.array([[500.0, 0, 310], [0, 505, 245], [0, 0, 1]])
LENS = np.array([-0.2, 0.05, 0.001, -0.002, 0.01])
FISHEYE = np.array([0.05, -0.01, 0.002, -0.0005])
SCENE = np.random.default_rng(5).uniform([-1, -1, 3], [1, 1, 6], (80, 3))


@pytest.fixture(scope="module")
def cv2():
    return pytest.importorskip("cv2")


def make_pose(vector, shift):
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = calib.rotation_matrix(np.array(vector, float)), shift
    return pose


MOTION = make_pose([0.05, -0.2, 0.1], [-0.4, 0.05, 0.1])


def two_views(noise=0.0, scene=SCENE, motion=MOTION):
    first = calib.project_points(scene, np.eye(4), CAMERA)
    second = calib.project_points(scene, motion, CAMERA2)
    rng = np.random.default_rng(3)
    return [p + rng.normal(0, noise, p.shape) for p in (first, second)]


def cross(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


ESSENTIAL = cross(MOTION[:3, 3]) @ MOTION[:3, :3]
FUNDAMENTAL = np.linalg.inv(CAMERA2).T @ ESSENTIAL @ np.linalg.inv(CAMERA)


# ── Rotations ────────────────────────────────────────────────────────────────


def test_rotations_are_opencvs(cv2):
    vectors = np.random.default_rng(0).uniform(-1.7, 1.7, (50, 3))
    vectors[0], vectors[1] = 0, [1e-9, -2e-9, 0]
    matrices = calib.rotation_matrix(vectors)
    assert matrices.dtype == np.float64 and matrices.shape == (50, 3, 3)
    want = np.array([cv2.Rodrigues(v)[0] for v in vectors])
    np.testing.assert_allclose(matrices, want, atol=1e-14)
    np.testing.assert_allclose(calib.rotation_vector(matrices), vectors, atol=1e-14)
    assert calib.rotation_matrix(vectors[3]).shape == (3, 3)
    np.testing.assert_allclose(calib.rotation_vector(matrices[3]), vectors[3], atol=1e-14)
    np.testing.assert_array_equal(
        calib.rotation_matrix(np.float32(vectors)), calib.rotation_matrix(np.float64(np.float32(vectors)))
    )


@pytest.mark.parametrize("gap", [0.0, 1e-12, 1e-9, 1e-6, 1e-3])
def test_rotations_close_to_half_a_turn(gap):
    # The axis is exact there too. For half a turn both signs are the same rotation.
    axis = np.array([2.0, -1, 2]) / 3
    vector = axis * (np.pi - gap)
    found = calib.rotation_vector(calib.rotation_matrix(vector))
    if gap == 0 and found @ axis < 0:
        found = -found
    np.testing.assert_allclose(found, vector, atol=1e-13)


def test_rotation_of_no_poses():
    assert calib.rotation_matrix(np.zeros((0, 3))).shape == (0, 3, 3)
    assert calib.rotation_vector(np.zeros((0, 3, 3))).shape == (0, 3)


# ── Hand and eye ─────────────────────────────────────────────────────────────

HAND_EYE = ["tsai", "park", "horaud", "andreff", "daniilidis"]
CAMERA_TO_GRIPPER = make_pose([0.2, -0.3, 1.4], [0.04, -0.06, 0.11])
TARGET_TO_BASE = make_pose([0.1, 0.2, -0.5], [0.6, 0.1, 0.02])


def robot(noise=0.0):
    """Poses of the hand and what the camera on it sees."""
    rng = np.random.default_rng(8)
    gripper_to_base = np.array(
        [make_pose(rng.uniform(-1, 1, 3), rng.uniform(-0.4, 0.4, 3)) for _ in range(10)]
    )
    seen = np.linalg.inv(gripper_to_base @ CAMERA_TO_GRIPPER) @ TARGET_TO_BASE
    errors = [make_pose(*rng.normal(0, noise, (2, 3))) for _ in seen]
    return gripper_to_base, seen @ np.array(errors)


@pytest.mark.parametrize("method", HAND_EYE)
def test_hand_eye_finds_the_camera(cv2, method):
    found = calib.calibrate_hand_eye(*robot(), method=method)
    assert found.dtype == np.float64 and found.shape == (4, 4)
    np.testing.assert_allclose(found, CAMERA_TO_GRIPPER, atol=1e-10)

    gripper, target = robot(noise=0.003)
    found = calib.calibrate_hand_eye(gripper, target, method=method)
    assert 1e-5 < np.abs(found - CAMERA_TO_GRIPPER).max() < 0.02
    turn, shift = cv2.calibrateHandEye(
        gripper[:, :3, :3],
        gripper[:, :3, 3],
        target[:, :3, :3],
        target[:, :3, 3],
        method=getattr(cv2, f"CALIB_HAND_EYE_{method.upper()}"),
    )
    np.testing.assert_allclose(found[:3], np.c_[turn, shift], atol=1e-8)


def test_hand_eye_of_a_camera_beside_the_robot():
    # The pattern is on the hand, and the camera at a fixed place of the base.
    camera_to_base = make_pose([1.0, 0.2, -0.4], [1.2, 0.3, 0.5])
    target_to_gripper = make_pose([0.3, 0.1, 0.2], [0.0, 0.02, 0.05])
    gripper_to_base, _ = robot()
    target_to_camera = np.linalg.inv(camera_to_base) @ gripper_to_base @ target_to_gripper
    found = calib.calibrate_hand_eye(np.linalg.inv(gripper_to_base), target_to_camera)
    np.testing.assert_allclose(found, camera_to_base, atol=1e-10)


@pytest.mark.parametrize("method", ["shah", "li"])
def test_robot_world_finds_both(cv2, method):
    gripper, world_to_camera = robot(noise=0.003)
    base_to_gripper = np.linalg.inv(gripper)
    exact = calib.calibrate_robot_world_hand_eye(robot()[1], base_to_gripper, method=method)
    np.testing.assert_allclose(exact[0], np.linalg.inv(TARGET_TO_BASE), atol=1e-10)
    np.testing.assert_allclose(exact[1], np.linalg.inv(CAMERA_TO_GRIPPER), atol=1e-10)

    found = calib.calibrate_robot_world_hand_eye(world_to_camera, base_to_gripper, method=method)
    want = cv2.calibrateRobotWorldHandEye(
        # Lists: OpenCV takes an array of all translations for a single matrix.
        list(world_to_camera[:, :3, :3]),
        list(world_to_camera[:, :3, 3:]),
        list(base_to_gripper[:, :3, :3]),
        list(base_to_gripper[:, :3, 3:]),
        method=getattr(cv2, f"CALIB_ROBOT_WORLD_HAND_EYE_{method.upper()}"),
    )
    np.testing.assert_allclose(found[0][:3], np.c_[want[0], want[1]], atol=1e-8)
    np.testing.assert_allclose(found[1][:3], np.c_[want[2], want[3]], atol=1e-8)


def test_turns_about_one_axis_leave_the_hand_open():
    turns = np.array([make_pose([0, 0, 0.2 * i + 0.1], [0.1 * i, 0, 0]) for i in range(5)])
    seen = np.linalg.inv(turns @ CAMERA_TO_GRIPPER) @ TARGET_TO_BASE
    for method in HAND_EYE:
        with pytest.raises(ValueError, match="^gripper_to_base.*two different axes"):
            calib.calibrate_hand_eye(turns, seen, method=method)
    with pytest.raises(ValueError, match="^world_to_camera.*two different axes"):
        calib.calibrate_robot_world_hand_eye(seen, np.linalg.inv(turns))


# ── Transforms ───────────────────────────────────────────────────────────────


def matching_points(linear, shift, noise=0.0, count=100):
    dimensions = len(shift)
    rng = np.random.default_rng(4)
    source = rng.uniform(0, 400, (count, dimensions))
    target = source @ np.transpose(linear) + shift + rng.normal(0, noise, source.shape)
    target[::4] += rng.uniform(40, 90, (len(target[::4]), dimensions))
    return source, target, np.arange(count) % 4 != 0


def test_points_on_a_line_have_no_homography():
    # The search must not take the rounding of a flat triangle for an answer.
    line = np.outer(np.arange(20), [13.7, 7.3]) + [2.1, 0.4]
    with pytest.raises(RuntimeError):
        calib.find_homography(line, line)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("scoring", ["msac", "magsac", "ransac", "lmeds"])
def test_planar_transforms_leave_outliers_out(dtype, scoring):
    for estimate, linear in [
        (calib.estimate_affine_2d, [[1.1, 0.3], [-0.2, 0.9]]),
        (calib.estimate_similarity_2d, [[1.2, -0.5], [0.5, 1.2]]),
    ]:
        source, target, good = matching_points(linear, [20.0, -7])
        found, inliers = estimate(
            source.astype(dtype), target.astype(dtype), threshold=1.0, scoring=scoring
        )
        assert found.dtype == np.float64 and found.shape == (2, 3)
        np.testing.assert_allclose(found, np.c_[linear, [20, -7]], atol=1e-4 if dtype == np.float32 else 1e-9)
        np.testing.assert_array_equal(inliers, good)


def test_planar_transforms_are_opencvs(cv2):
    for estimate, reference, linear in [
        (calib.estimate_affine_2d, cv2.estimateAffine2D, [[1.1, 0.3], [-0.2, 0.9]]),
        (calib.estimate_similarity_2d, cv2.estimateAffinePartial2D, [[1.2, -0.5], [0.5, 1.2]]),
    ]:
        source, target, good = matching_points(linear, [20.0, -7], noise=0.5)
        # Gross outliers and a wide threshold: both must fit the same inliers.
        found, inliers = estimate(source, target, threshold=5.0)
        want, mask = reference(source, target, ransacReprojThreshold=5.0, refineIters=50)
        np.testing.assert_array_equal(inliers, good)
        np.testing.assert_array_equal(mask.ravel() != 0, good)
        np.testing.assert_allclose(found, want, rtol=1e-3, atol=2e-3)
        # The found transform is the least-squares one, so its error is not larger.
        error = [
            np.square(source[good] @ m[:, :2].T + m[:, 2] - target[good]).sum() for m in (found, want)
        ]
        assert error[0] <= error[1] * (1 + 1e-12)


def test_affine_3d_leaves_outliers_out(cv2):
    linear = np.array([[1.1, 0.3, 0], [-0.2, 0.9, 0.1], [0.1, 0, 1.3]])
    source, target, good = matching_points(linear, [20.0, -7, 3], noise=0.5)
    found, inliers = calib.estimate_affine_3d(source, target, threshold=5.0)
    assert found.shape == (4, 4)
    np.testing.assert_array_equal(found[3], [0, 0, 0, 1])
    np.testing.assert_array_equal(inliers, good)
    want = np.linalg.lstsq(np.c_[source, np.ones(len(source))][good], target[good], rcond=None)[0].T
    np.testing.assert_allclose(found[:3], want, atol=1e-8)
    ok, reference, mask = cv2.estimateAffine3D(source, target, ransacThreshold=5.0)
    assert ok and np.array_equal(mask.ravel() != 0, good)
    # OpenCV returns the transform of its best four points, without a fit to the inliers.
    error = [
        np.square(source[good] @ m[:3, :3].T + m[:3, 3] - target[good]).sum() for m in (found, reference)
    ]
    assert error[0] < error[1] < 5 * error[0]


def test_similarity_3d_leaves_outliers_out(cv2):
    turn = calib.rotation_matrix(np.array([0.4, -1.1, 0.3]))
    source, target, good = matching_points(2.5 * turn, [20.0, -7, 3], noise=0.5)
    found, inliers = calib.estimate_similarity_3d(source, target, threshold=6.0)
    np.testing.assert_array_equal(inliers, good)
    np.testing.assert_allclose(found[:3, :3], 2.5 * turn, atol=2e-3)

    # The fit to the inliers is that of all points without the wrong ones.
    fitted = calib.fit_similarity_3d(source[good], target[good])
    np.testing.assert_allclose(found, fitted, atol=1e-8)
    want, scale = cv2.estimateAffine3D(source[good], target[good], force_rotation=True)
    np.testing.assert_allclose(fitted[:3, :3], scale * want[:, :3], atol=1e-10)
    np.testing.assert_allclose(fitted[:3, 3], want[:, 3], atol=1e-8)


def test_similarity_without_scale_is_a_pose():
    pose = make_pose([0.4, -1.1, 0.3], [2, 0, 1])
    target = SCENE @ pose[:3, :3].T + pose[:3, 3]
    np.testing.assert_allclose(calib.fit_similarity_3d(SCENE, target, with_scale=False), pose, atol=1e-12)
    target[::4] += 1
    found, inliers = calib.estimate_similarity_3d(SCENE, target, 0.01, with_scale=False)
    np.testing.assert_allclose(found, pose, atol=1e-12)
    assert inliers.sum() == 60
    # A mirrored cloud gives a rotation, not a reflection.
    mirrored = calib.fit_similarity_3d(SCENE, SCENE * [-1, 1, 1], with_scale=False)
    assert np.linalg.det(mirrored[:3, :3]) == pytest.approx(1)


# ── Poses ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("fisheye", [False, True])
def test_refine_pose_is_opencvs(cv2, fisheye):
    lens = FISHEYE if fisheye else LENS
    rng = np.random.default_rng(1)
    pixels = calib.project_points(SCENE, MOTION, CAMERA, lens, fisheye=fisheye)
    pixels += rng.normal(0, 0.5, pixels.shape)
    start = MOTION @ make_pose([0.05, -0.04, 0.03], [0.1, 0.1, -0.1])
    found = calib.refine_pose(SCENE, pixels, start, CAMERA, lens, fisheye=fisheye)
    np.testing.assert_allclose(found, MOTION, atol=5e-3)
    full = calib.solve_pnp(SCENE, pixels, CAMERA, lens, fisheye=fisheye)
    np.testing.assert_allclose(found, full, atol=1e-6)
    if not fisheye:
        # OpenCV writes the result into its arguments, and only into columns.
        turn, shift = calib.rotation_vector(start[:3, :3])[:, None], start[:3, 3:].copy()
        turn, shift = cv2.solvePnPRefineLM(SCENE, pixels, CAMERA, LENS, turn, shift)
        np.testing.assert_allclose(found[:3], np.c_[cv2.Rodrigues(turn)[0], shift], atol=1e-6)
    same = calib.refine_pose(SCENE, pixels, start, CAMERA, lens, fisheye, max_iterations=0)
    np.testing.assert_allclose(same, start, atol=1e-12)


def test_solve_p3p_has_the_pose_and_opencvs_others(cv2):
    counts = np.zeros(2, int)
    for i in range(60):
        points = SCENE[i : i + 3]
        pixels = calib.project_points(points, MOTION, CAMERA, LENS)
        poses = calib.solve_p3p(points, pixels, CAMERA, LENS)
        assert np.abs(poses - MOTION).max((1, 2)).min() < 1e-6
        for pose in poses:
            seen = calib.project_points(points, pose, CAMERA, LENS)
            np.testing.assert_allclose(seen, pixels, atol=1e-6)
            assert (points @ pose[2, :3] + pose[2, 3] > 0).all()
        _, turns, shifts = cv2.solveP3P(points, pixels, CAMERA, LENS, flags=cv2.SOLVEPNP_AP3P)
        # OpenCV returns one pose that has the points behind the camera.
        depths = [points @ cv2.Rodrigues(r)[0][2] + t[2] for r, t in zip(turns, shifts)]
        counts += len(poses), sum((d > 0).all() for d in depths)
    assert counts[0] == counts[1] > 60


# ── Homography, epipolar lines and more views ────────────────────────────────


def test_homography_falls_apart_as_in_opencv(cv2):
    normal, distance = np.array([0.2, -0.3, 0.9]) / np.sqrt(0.94), 4.0
    turn, shift = MOTION[:3, :3], MOTION[:3, 3]
    plane = turn + np.outer(shift, normal) / distance
    homography = CAMERA @ plane @ np.linalg.inv(CAMERA)
    homography /= homography[2, 2]
    poses, normals = calib.decompose_homography(homography, CAMERA)
    assert poses.shape == (4, 4, 4) and normals.shape == (4, 3)
    count, turns, shifts, others = cv2.decomposeHomographyMat(homography, CAMERA)
    assert count == 4
    for solution in zip(turns, shifts, others):
        want = np.concatenate([np.ravel(part) for part in solution])
        got = np.c_[poses[:, :3, :3].reshape(4, 9), poses[:, :3, 3], normals]
        assert np.abs(got - want).max(1).min() < 1e-6

    pixels = np.random.default_rng(2).uniform([0, 0], [640, 480], (30, 2))
    seen, seen_normals = calib.decompose_homography(homography, CAMERA, pixels)
    assert 1 <= len(seen) <= 2
    best = np.argmin(np.abs(seen_normals - normal).max(1))
    np.testing.assert_allclose(seen_normals[best], normal, atol=1e-9)
    np.testing.assert_allclose(seen[best, :3, 3], shift / distance, atol=1e-9)

    turned = CAMERA @ turn @ np.linalg.inv(CAMERA)
    poses, normals = calib.decompose_homography(turned, CAMERA, pixels)
    np.testing.assert_allclose(poses[0, :3], np.c_[turn, np.zeros(3)], atol=1e-9)
    np.testing.assert_array_equal(normals, np.zeros((1, 3)))


def test_two_view_geometry_tells_scenes_apart():
    direction = MOTION.copy()
    direction[:3, 3] /= np.linalg.norm(MOTION[:3, 3])
    first, second = two_views(0.2)
    second[::5] += [15, 30]
    kind, pose, inliers = calib.two_view_geometry(first, second, CAMERA, CAMERA2)
    assert kind == "general" and inliers.dtype == np.bool_
    np.testing.assert_allclose(pose, direction, atol=0.02)
    assert inliers[np.arange(80) % 5 != 0].mean() > 0.9 and inliers[::5].mean() < 0.2

    flat = SCENE.copy()
    flat[:, 2] = 4 + 0.3 * flat[:, 0]
    kind, pose, _ = calib.two_view_geometry(*two_views(0.2, flat), CAMERA, CAMERA2)
    assert kind == "planar"
    assert pose is None or np.abs(pose - direction).max() < 0.05

    turn = make_pose([0.05, -0.2, 0.1], [0, 0, 0])
    kind, pose, _ = calib.two_view_geometry(*two_views(0.2, SCENE, turn), CAMERA, CAMERA2)
    assert kind == "rotation"
    np.testing.assert_allclose(pose, turn, atol=2e-3)

    noise = np.random.default_rng(0).uniform(0, 480, (2, 60, 2))
    assert calib.two_view_geometry(*noise, CAMERA, min_inliers=30) is None
    assert calib.two_view_geometry(first[:4], second[:4], CAMERA) is None


def test_epipolar_lines_are_opencvs(cv2):
    first, second = two_views()
    for points, others, image in ((first, second, 1), (second, first, 2)):
        lines = calib.epipolar_lines(points, FUNDAMENTAL, image=image)
        want = cv2.computeCorrespondEpilines(points[:, None], image, FUNDAMENTAL)
        np.testing.assert_allclose(lines, want.reshape(-1, 3), rtol=1e-9, atol=1e-9)
        assert np.abs((lines * np.c_[others, np.ones(80)]).sum(1)).max() < 1e-9


def test_sampson_distances_are_opencvs(cv2):
    first, second = two_views(1.0)
    found = calib.sampson_distances(FUNDAMENTAL, first, second)
    ones = np.ones((80, 1))
    want = [
        cv2.sampsonDistance(a, b, FUNDAMENTAL)
        for a, b in zip(np.hstack([first, ones]), np.hstack([second, ones]))
    ]
    np.testing.assert_allclose(found**2, want, rtol=1e-9)
    fit, inliers = calib.find_fundamental_matrix(first, second, threshold=1.0)
    np.testing.assert_array_equal(calib.sampson_distances(fit, first, second) <= 1.0, inliers)


def test_corrected_matches_are_opencvs(cv2):
    first, second = two_views(3.0)
    found = calib.correct_matches(FUNDAMENTAL, first, second)
    want = cv2.correctMatches(FUNDAMENTAL, first[None], second[None])
    np.testing.assert_allclose(found[0], want[0][0], atol=0.02)
    np.testing.assert_allclose(found[1], want[1][0], atol=0.02)
    # The distances barely change around the optimum, so they are the sharper test. The roots
    # that OpenCV finds are not exact, which only makes its distances larger.
    moved = [
        np.square(a - first).sum(1) + np.square(b - second).sum(1)
        for a, b in (found, (want[0][0], want[1][0]))
    ]
    assert (moved[0] <= moved[1] * (1 + 1e-9)).all()
    np.testing.assert_allclose(moved[0], moved[1], rtol=1e-4)
    assert calib.sampson_distances(FUNDAMENTAL, *found).max() < 1e-10


def test_corrected_matches_after_a_forward_motion():
    # Near the epipole the polynomial of cv2.correctMatches loses its leading coefficient:
    # OpenCV 5.1 raises an error there or returns a match that is farther away.
    forward = np.array([[0.0, -1, 240], [1, 0, -320], [-240, 320, 0]])
    rng = np.random.default_rng(6)
    first, second = rng.normal([320, 240], 5, (2, 200, 2))
    found = calib.correct_matches(forward, first, second)
    cost = sum(np.square(a - b).sum(1) for a, b in zip(found, (first, second)))
    # Both points must lie on one line through the epipole, at best the major axis.
    offsets = np.stack([first, second], 1) - [320, 240]
    best = np.linalg.svd(offsets, compute_uv=False)[:, 1] ** 2
    np.testing.assert_allclose(cost, best, rtol=1e-9)
    assert calib.sampson_distances(forward, *found).max() < 1e-10


def test_tracks_are_the_least_squares_points():
    scene = SCENE[:30]
    poses = np.array([make_pose([0.02 * i, -0.05 * i, 0.01], [-0.2 * i, 0.03 * i, 0]) for i in range(5)])
    projections = CAMERA @ poses[:, :3]
    exact = np.array([calib.project_points(scene, pose, CAMERA) for pose in poses])
    exact[0, :10] = exact[1:3, 5:15] = np.nan
    found = calib.triangulate_tracks(projections, exact)
    assert found.dtype == np.float32 and found.shape == (30, 3)
    np.testing.assert_allclose(found, scene, atol=1e-5)

    exact[1:, 0] = np.nan
    exact[:, 1] = np.nan
    exact[2:, 2], exact[1, 2, 0] = np.nan, np.nan
    found = calib.triangulate_tracks(projections, exact)
    assert np.isnan(found[:3]).all() and np.isfinite(found[3:]).all()

    # Two views: the same as correcting the matches first.
    first, second = two_views(1.0)
    pair = np.array([CAMERA @ np.eye(4)[:3], CAMERA2 @ MOTION[:3]])
    found = calib.triangulate_tracks(pair, np.array([first, second]))
    corrected = calib.correct_matches(FUNDAMENTAL, first, second)
    np.testing.assert_allclose(found, calib.triangulate_points(*pair, *corrected), rtol=1e-5, atol=1e-5)


def test_tracks_of_a_camera_that_only_turns_have_no_points():
    turns = np.array([make_pose([0.02 * i, -0.05 * i, 0.01], [0, 0, 0]) for i in range(3)])
    pixels = np.array([calib.project_points(SCENE, turn, CAMERA) for turn in turns])
    pixels += np.random.default_rng(7).normal(0, 0.5, pixels.shape)
    assert np.isnan(calib.triangulate_tracks(CAMERA @ turns[:, :3], pixels)).all()


def test_projection_matrix_falls_apart(cv2):
    for scale in (1e150, 1.0, -2.5):
        camera, pose = calib.decompose_projection(scale * CAMERA @ MOTION[:3])
        np.testing.assert_allclose(camera, CAMERA, atol=1e-9)
        np.testing.assert_allclose(pose, MOTION, atol=1e-12)
        assert camera[0, 1] == 0
        calib.project_points(SCENE, pose, camera)
    want, turn, centre, *_ = cv2.decomposeProjectionMatrix(CAMERA @ MOTION[:3])
    np.testing.assert_allclose(camera, want, atol=1e-9)
    np.testing.assert_allclose(pose[:3, :3], turn, atol=1e-12)
    np.testing.assert_allclose(-turn.T @ pose[:3, 3], centre[:3, 0] / centre[3, 0], atol=1e-12)


# ── Bad input ────────────────────────────────────────────────────────────────


def test_bad_arguments_are_named():
    gripper, target = robot()
    first, second = two_views()
    line = np.outer(np.arange(6.0), [1, 2, 3])
    sheared, bottom = gripper.copy(), gripper.copy()
    sheared[4, 0, 0] += 1
    bottom[2, 3] = 1
    cases = [
        ("vectors", lambda: calib.rotation_matrix(np.zeros((3, 1)))),
        ("vectors", lambda: calib.rotation_matrix(np.full(3, np.nan))),
        ("matrices: matrix 1", lambda: calib.rotation_vector(np.array([np.eye(3), np.eye(3) * 2]))),
        ("matrices: matrix 0", lambda: calib.rotation_vector(np.full((3, 3), np.nan))),
        ("gripper_to_base", lambda: calib.calibrate_hand_eye(gripper[:2], target[:2])),
        ("gripper_to_base: transform 4", lambda: calib.calibrate_hand_eye(sheared, target)),
        ("gripper_to_base: transform 2", lambda: calib.calibrate_hand_eye(bottom, target)),
        ("target_to_camera", lambda: calib.calibrate_hand_eye(gripper, target[:-1])),
        ("target_to_camera", lambda: calib.calibrate_hand_eye(gripper, target * np.nan)),
        ("method", lambda: calib.calibrate_hand_eye(gripper, target, method="best")),
        ("method", lambda: calib.calibrate_robot_world_hand_eye(target, gripper, method="tsai")),
        ("base_to_gripper", lambda: calib.calibrate_robot_world_hand_eye(target, gripper[1:])),
        ("source", lambda: calib.estimate_affine_2d(first[:2], second[:2])),
        ("target", lambda: calib.estimate_similarity_2d(first, second[1:])),
        ("source", lambda: calib.estimate_affine_3d(first, second, 1.0)),
        ("threshold", lambda: calib.estimate_affine_3d(SCENE, SCENE, 0.0)),
        ("scoring", lambda: calib.estimate_similarity_3d(SCENE, SCENE, 1.0, scoring="best")),
        ("source", lambda: calib.fit_similarity_3d(SCENE[:2], SCENE[:2])),
        (".*line", lambda: calib.fit_similarity_3d(line, line)),
        ("pose", lambda: calib.refine_pose(SCENE, first, np.eye(4) * 2, CAMERA)),
        ("object_points", lambda: calib.refine_pose(SCENE[:3], first[:3], np.eye(4), CAMERA)),
        ("object_points", lambda: calib.solve_p3p(SCENE[:4], first[:4], CAMERA)),
        ("image_points", lambda: calib.solve_p3p(SCENE[:3], first[:4], CAMERA)),
        (".*non-collinear", lambda: calib.solve_p3p(line[:3] * 0, first[:3], CAMERA)),
        ("homography", lambda: calib.decompose_homography(np.eye(4), CAMERA)),
        (".*singular", lambda: calib.decompose_homography(np.zeros((3, 3)), CAMERA)),
        ("points1", lambda: calib.decompose_homography(np.eye(3), CAMERA, SCENE)),
        ("camera_matrix2", lambda: calib.two_view_geometry(first, second, CAMERA, np.eye(3) * 2)),
        ("threshold", lambda: calib.two_view_geometry(first, second, CAMERA, threshold=-1.0)),
        ("image", lambda: calib.epipolar_lines(first, FUNDAMENTAL, image=0)),
        ("fundamental", lambda: calib.epipolar_lines(first, FUNDAMENTAL[:2])),
        ("points2", lambda: calib.sampson_distances(FUNDAMENTAL, first, second[1:])),
        ("points1", lambda: calib.correct_matches(FUNDAMENTAL, first * np.nan, second)),
        ("projections", lambda: calib.triangulate_tracks(np.zeros((2, 3, 3)), np.zeros((2, 5, 2)))),
        ("points", lambda: calib.triangulate_tracks(np.zeros((2, 3, 4)), np.zeros((3, 5, 2)))),
        (".*invertible", lambda: calib.decompose_projection(np.zeros((3, 4)))),
    ]
    for name, call in cases:
        with pytest.raises(ValueError, match=rf"^{name}"):
            call()
    with pytest.raises(TypeError, match="^gripper_to_base: .*float64"):
        calib.calibrate_hand_eye(np.float32(gripper), target)
    with pytest.raises(TypeError, match="threshold"):
        calib.estimate_similarity_3d(SCENE, SCENE)


def test_no_points_give_no_points():
    none = np.zeros((0, 2))
    assert calib.epipolar_lines(none, FUNDAMENTAL).shape == (0, 3)
    assert calib.sampson_distances(FUNDAMENTAL, none, none).shape == (0,)
    assert [p.shape for p in calib.correct_matches(FUNDAMENTAL, none, none)] == [(0, 2)] * 2
    assert calib.triangulate_tracks(np.zeros((2, 3, 4)), np.zeros((2, 0, 2))).shape == (0, 3)
