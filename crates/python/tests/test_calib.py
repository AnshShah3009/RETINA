"""cv_native.calib against OpenCV and against cameras that made the input."""

import numpy as np
import pytest
from cv_native import calib, imgproc

SIZE = (640, 480)
CAMERA = np.array([[600.0, 0, 330], [0, 590, 235], [0, 0, 1]])
LENS = np.array([-0.2, 0.05, 0.001, -0.002, 0.01])
FISHEYE_CAMERA = np.array([[300.0, 0, 322], [0, 301, 238], [0, 0, 1]])
FISHEYE = np.array([0.05, -0.01, 0.002, -0.0005])
BOARD = calib.chessboard_points((9, 6), 0.05)


@pytest.fixture(scope="module")
def cv2():
    return pytest.importorskip("cv2")


def rotation(vector):
    """Rodrigues' formula."""
    angle = np.linalg.norm(vector)
    x, y, z = np.asarray(vector) / angle
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def make_pose(vector, shift):
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation(vector), shift
    return pose


TURNS = [[0.4, 0.1, 0.02], [-0.4, 0.2, 0.1], [0.1, -0.5, 0.2], [0.2, 0.5, -0.1], [-0.3, -0.3, 0.3]]
POSES = [make_pose(turn, [-0.2, -0.12, 0.55 + 0.03 * i]) for i, turn in enumerate(TURNS)]
SCENE = np.random.default_rng(5).uniform([-1, -1, 3], [1, 1, 6], (80, 3))
MOTION = make_pose([0.02, -0.1, 0.03], [-0.4, 0.05, 0.1])


def pose_error(found, true):
    return np.abs(found - true).max()


def draw_board(pose, squares=(10, 7), square=0.05, supersample=4):
    """A board seen by CAMERA, whose inner corner (0, 0) is the origin."""
    width, height = SIZE
    offsets = (np.arange(supersample) + 0.5) / supersample - 0.5
    x = (np.arange(width)[:, None] + offsets).ravel()
    y = (np.arange(height)[:, None] + offsets).ravel()
    x, y = np.meshgrid(x, y)
    # The plane z = 0 of the board to pixels is a homography.
    to_board = np.linalg.inv(CAMERA @ pose[:3][:, [0, 1, 3]])
    u, v, w = np.einsum("ij,jhw->ihw", to_board, np.stack([x, y, np.ones_like(x)]))
    column, row = np.floor(u / w / square) + 1, np.floor(v / w / square) + 1
    inside = (column >= 0) & (column < squares[0]) & (row >= 0) & (row < squares[1])
    fine = np.where(inside & ((column + row) % 2 == 0), 30.0, 220.0)
    image = fine.reshape(height, supersample, width, supersample).mean((1, 3))
    return np.uint8(image.round())


# ── The pattern ──────────────────────────────────────────────────────────────


def test_board_points_go_row_by_row():
    assert BOARD.dtype == np.float32 and BOARD.shape == (54, 3)
    np.testing.assert_allclose(BOARD[[0, 1, 9]], [[0, 0, 0], [0.05, 0, 0], [0, 0.05, 0]])


@pytest.mark.parametrize("pose", POSES)
def test_corners_of_a_board_are_found(pose):
    image = draw_board(pose)
    corners = calib.find_chessboard_corners(image, (9, 6))
    assert corners.dtype == np.float64
    true = calib.project_points(BOARD, pose, CAMERA)
    # A board with an odd and an even side has one order, up to its start.
    error = min(np.abs(corners - t).max() for t in (true, true[::-1]))
    # OpenCV's corners are up to 0.26 pixels off here.
    assert error < 0.25


def test_no_board_is_none():
    assert calib.find_chessboard_corners(np.full((480, 640), 90, np.uint8), (9, 6)) is None
    assert calib.find_chessboard_corners(np.zeros((4, 4), np.uint8), (9, 6)) is None
    noise = np.random.default_rng(0).integers(0, 256, (240, 320), np.uint8)
    assert calib.find_chessboard_corners(noise, (9, 6)) is None


def test_corner_subpix_is_opencvs(cv2):
    image = draw_board(POSES[0])
    start = calib.project_points(BOARD, POSES[0], CAMERA) + 1.5
    before = start.copy()
    got = calib.corner_subpix(image, start, window=5, max_iterations=30, epsilon=0.01)
    np.testing.assert_array_equal(start, before)
    stop = (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 30, 0.01)
    want = cv2.cornerSubPix(image, np.float32(start)[:, None].copy(), (5, 5), (-1, -1), stop)
    np.testing.assert_allclose(got, want[:, 0], atol=2e-3)


# ── Calibration ──────────────────────────────────────────────────────────────


def views(camera=CAMERA, lens=LENS, noise=0.0, fisheye=False, seed=0):
    rng = np.random.default_rng(seed)
    clean = [calib.project_points(BOARD, pose, camera, lens, fisheye=fisheye) for pose in POSES]
    return [points + rng.normal(0, noise, points.shape) for points in clean]


def test_calibration_finds_the_camera():
    camera, lens, poses, error = calib.calibrate_camera(BOARD, views(), SIZE)
    np.testing.assert_allclose(camera, CAMERA, atol=1e-2)
    np.testing.assert_allclose(lens[:4], LENS[:4], atol=1e-3)
    assert lens.shape == (5,) and poses.shape == (5, 4, 4) and error < 1e-4
    assert pose_error(poses, np.array(POSES)) < 1e-4


def test_calibration_is_opencvs_on_noisy_corners(cv2):
    image_points = views(noise=0.3)
    camera, lens, _, error = calib.calibrate_camera([BOARD] * 5, image_points, SIZE)
    want_error, want_camera, want_lens, *_ = cv2.calibrateCamera(
        [BOARD] * 5, [np.float32(p) for p in image_points], SIZE, None, None
    )
    assert error == pytest.approx(want_error, rel=1e-4)
    np.testing.assert_allclose(camera, want_camera, rtol=2e-3)
    np.testing.assert_allclose(lens[:2], np.ravel(want_lens)[:2], atol=0.02)


def test_calibration_options():
    points = views(noise=0.1)
    camera, lens, *_ = calib.calibrate_camera(
        BOARD,
        points,
        SIZE,
        zero_tangential=True,
        fix_k3=True,
        fix_aspect_ratio=1.0,
        fix_principal_point=(320, 240),
    )
    assert camera[0, 0] == pytest.approx(camera[1, 1])
    assert camera[0, 2] == 320 and camera[1, 2] == 240
    np.testing.assert_array_equal(lens[2:], 0)
    sizes = {"rational": 8, "thin_prism": 12, "tilted": 14}
    plain = calib.calibrate_camera(BOARD, points, SIZE)[3]
    for name, size in sizes.items():
        _, lens, _, error = calib.calibrate_camera(BOARD, points, SIZE, **{name: True})
        assert lens.shape == (size,) and error <= plain + 1e-9
        # The coefficients are in the order that every other function reads.
        assert calib.undistort_points(points[0], CAMERA, lens).shape == points[0].shape


def test_calibration_from_a_guess_is_opencvs(cv2):
    # Two views with a fixed centre, and most of a rational lens kept as given.
    points = [np.float32(p) for p in views(noise=0.1)[:2]]
    start = CAMERA + np.diag([30.0, -20, 0])
    lens = np.array([-0.1, 0.02, 1e-3, -1e-3, 0.0, 0.05, 0.01, 0.0])
    kept = ("k2", "p1", "p2", "k3", "k5", "k6")
    got = calib.calibrate_camera(
        BOARD, points, SIZE, rational=True, fix_principal_point=(330, 235),
        camera_matrix=start, dist_coeffs=lens, fix_coefficients=kept,
    )  # fmt: skip
    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_RATIONAL_MODEL
    flags |= cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_K5 | cv2.CALIB_FIX_K6
    flags |= cv2.CALIB_FIX_TANGENT_DIST
    error, camera, coefficients, *_ = cv2.calibrateCamera(
        [BOARD] * 2, points, SIZE, start.copy(), lens.copy(), flags=flags, criteria=(3, 2000, 1e-15)
    )
    assert got[3] == pytest.approx(error, rel=1e-5)
    np.testing.assert_allclose(got[0], camera, rtol=1e-3)
    np.testing.assert_array_equal(got[1][[1, 2, 3, 4, 6, 7]], lens[[1, 2, 3, 4, 6, 7]])
    assert got[1].shape == (8,)
    # A model that is not asked for keeps its coefficients.
    tight = calib.calibrate_camera(
        BOARD, points, SIZE, camera_matrix=start, dist_coeffs=lens, fix_focal_length=True
    )
    np.testing.assert_array_equal(np.diag(tight[0]), np.diag(start))
    np.testing.assert_array_equal(tight[1][5:], lens[5:])


def test_fisheye_calibration_finds_the_camera():
    points = views(FISHEYE_CAMERA, FISHEYE, fisheye=True)
    camera, lens, poses, error = calib.calibrate_fisheye_camera(BOARD, points, SIZE)
    np.testing.assert_allclose(camera, FISHEYE_CAMERA, atol=1e-2)
    np.testing.assert_allclose(lens[:2], FISHEYE[:2], atol=1e-2)
    assert lens.shape == (4,) and error < 1e-3
    assert pose_error(poses, np.array(POSES)) < 1e-3


# ── The lens ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("fisheye", [False, True])
def test_projection_is_opencvs(cv2, fisheye):
    turn, shift = np.array([0.1, -0.2, 0.05]), np.array([0.1, 0.2, 0.3])
    pose = make_pose(turn, shift)
    if fisheye:
        got = calib.project_points(SCENE, pose, FISHEYE_CAMERA, FISHEYE, fisheye=True)
        want, _ = cv2.fisheye.projectPoints(SCENE[:, None], turn, shift, FISHEYE_CAMERA, FISHEYE)
    else:
        got = calib.project_points(SCENE, pose, CAMERA, LENS)
        want, _ = cv2.projectPoints(SCENE, turn, shift, CAMERA, LENS)
    np.testing.assert_allclose(got, want.reshape(-1, 2), atol=1e-9)


@pytest.mark.parametrize("fisheye", [False, True])
def test_undistorting_points_undoes_the_lens(fisheye):
    camera, lens = (FISHEYE_CAMERA, FISHEYE) if fisheye else (CAMERA, LENS)
    ideal = calib.project_points(SCENE, np.eye(4), camera)
    seen = calib.project_points(SCENE, np.eye(4), camera, lens, fisheye=fisheye)
    assert np.abs(seen - ideal).max() > 1
    got = calib.undistort_points(seen, camera, lens, fisheye=fisheye)
    np.testing.assert_allclose(got, ideal, atol=1e-6)


@pytest.mark.parametrize("n", [4, 5, 8, 12, 14])
def test_every_perspective_lens_is_opencvs(cv2, n):
    full = [0.9, 0.3, 1e-3, -2e-3, 0.02, 1.2, 0.5, 0.08, 2e-3, -1e-3, -3e-3, 5e-4, 0.03, -0.05]
    lens = np.array(full[:n]) if n > 5 else LENS[:n]
    turn, shift = np.array([0.1, -0.2, 0.05]), np.array([0.1, 0.2, 0.3])
    pose = make_pose(turn, shift)
    pixels = calib.project_points(SCENE, pose, CAMERA, lens)
    want, _ = cv2.projectPoints(SCENE, turn, shift, CAMERA, lens)
    np.testing.assert_allclose(pixels, want.reshape(-1, 2), atol=1e-9)
    ideal = calib.project_points(SCENE, pose, CAMERA)
    np.testing.assert_allclose(calib.undistort_points(pixels, CAMERA, lens), ideal, atol=1e-9)
    assert pose_error(calib.solve_pnp(SCENE, pixels, CAMERA, lens), pose) < 1e-9
    maps = calib.undistort_maps(CAMERA, lens, SIZE)
    want = cv2.initUndistortRectifyMap(CAMERA, lens, None, CAMERA, SIZE, cv2.CV_32FC1)
    np.testing.assert_allclose(maps, want, atol=1e-3)
    image = draw_board(POSES[0])
    got = calib.undistort_image(image, CAMERA, lens)
    np.testing.assert_array_equal(got, imgproc.remap(image, *maps))


def test_a_point_that_no_ray_reaches_is_nan():
    # This lens maps nothing to beyond a radius of 0.77.
    points = np.array([[330.0, 235], [5000, 235], [400, 300]])
    got = calib.undistort_points(points, CAMERA, np.array([-0.25, 0, 0, 0]))
    assert np.isnan(got[1]).all() and np.isfinite(got[[0, 2]]).all()


@pytest.mark.parametrize("fisheye", [False, True])
def test_undistortion_maps_are_opencvs(cv2, fisheye):
    turn = rotation([0.02, -0.03, 0.01])
    new = np.array([[500.0, 0, 300], [0, 510, 220], [0, 0, 1]])
    camera, lens = (FISHEYE_CAMERA, FISHEYE) if fisheye else (CAMERA, LENS)
    module = cv2.fisheye if fisheye else cv2
    x, y = calib.undistort_maps(
        camera, lens, (320, 200), rectification=turn, new_camera_matrix=new, fisheye=fisheye
    )
    want = module.initUndistortRectifyMap(camera, lens, turn, new, (320, 200), cv2.CV_32FC1)
    assert x.dtype == y.dtype == np.float32 and x.shape == y.shape == (200, 320)
    np.testing.assert_allclose(x, want[0], atol=1e-3)
    np.testing.assert_allclose(y, want[1], atol=1e-3)


def test_undistorting_an_image_is_opencvs(cv2):
    image = draw_board(POSES[0])
    got = calib.undistort_image(image, CAMERA, LENS)
    want = cv2.undistort(image, CAMERA, LENS)
    assert got.shape == image.shape and got.dtype == np.uint8
    # OpenCV 4 rounds positions to 1/32 pixel.
    assert np.abs(got.astype(int) - want).max() <= 8
    maps = calib.undistort_maps(CAMERA, LENS, SIZE)
    np.testing.assert_array_equal(got, imgproc.remap(image, *maps))
    small = calib.undistort_image(image[..., None], CAMERA, LENS, CAMERA / 2 + np.diag([0, 0, 0.5]))
    assert small.shape == (480, 640, 1) and small[300:].max() == 0


def test_optimal_camera_matrix_is_opencvs(cv2):
    lens = np.array([-0.05, 0.01, 0, 0])
    for alpha in (0.0, 0.5, 1.0):
        camera, valid = calib.optimal_camera_matrix(CAMERA, lens, SIZE, alpha)
        want, want_valid = cv2.getOptimalNewCameraMatrix(CAMERA, lens, SIZE, alpha)
        np.testing.assert_allclose(camera, want, rtol=5e-3)
        assert len(valid) == 4 and np.abs(np.subtract(valid, want_valid)).max() <= 3
    larger, _ = calib.optimal_camera_matrix(CAMERA, lens, SIZE, 0.0, new_size=(1280, 960))
    assert larger[0, 0] > 1.9 * CAMERA[0, 0]


def test_optimal_fisheye_camera_matrix_is_opencvs(cv2):
    for balance in (0.0, 1.0):
        got = calib.optimal_fisheye_camera_matrix(FISHEYE_CAMERA, FISHEYE, SIZE, balance)
        want = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            FISHEYE_CAMERA, FISHEYE, SIZE, np.eye(3), balance=balance
        )
        np.testing.assert_allclose(got, want, rtol=2e-2)


# ── Poses ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("fisheye", [False, True])
def test_solve_pnp_finds_the_pose(dtype, fisheye):
    camera, lens = (FISHEYE_CAMERA, FISHEYE) if fisheye else (CAMERA, LENS)
    for points in (SCENE, BOARD):
        pose = MOTION if points is SCENE else POSES[1]
        pixels = calib.project_points(points, pose, camera, lens, fisheye=fisheye)
        got = calib.solve_pnp(points.astype(dtype), pixels, camera, lens, fisheye=fisheye)
        assert got.dtype == np.float64 and pose_error(got, pose) < 1e-5


def test_solve_pnp_ransac_leaves_outliers_out():
    pixels = calib.project_points(SCENE, MOTION, CAMERA, LENS)
    pixels[::4] += [40, -25]
    pose, inliers = calib.solve_pnp_ransac(SCENE, pixels, CAMERA, LENS, threshold=2.0)
    assert pose_error(pose, MOTION) < 1e-6
    assert inliers.dtype == np.bool_ and not inliers[::4].any() and inliers.sum() == 60


# ── Two views ────────────────────────────────────────────────────────────────


def two_views():
    first = calib.project_points(SCENE, np.eye(4), CAMERA)
    second = calib.project_points(SCENE, MOTION, CAMERA)
    second[::5] += [15, 30]
    return first, second


@pytest.mark.parametrize("scoring", ["msac", "magsac", "ransac", "lmeds"])
def test_homography_leaves_outliers_out(scoring):
    true = np.array([[1.1, 0.1, 20], [-0.05, 0.95, 8], [1e-4, 2e-4, 1]])
    source = np.random.default_rng(1).uniform(0, 400, (60, 2))
    target = np.c_[source, np.ones(60)] @ true.T
    target = target[:, :2] / target[:, 2:]
    target[::5] -= 50
    found, inliers = calib.find_homography(source, target, threshold=1.0, scoring=scoring)
    np.testing.assert_allclose(found, true, atol=1e-6)
    np.testing.assert_array_equal(inliers, np.arange(60) % 5 != 0)


def test_motion_and_points_from_two_views():
    first, second = two_views()
    good = np.arange(len(SCENE)) % 5 != 0

    fundamental, inliers = calib.find_fundamental_matrix(first, second, threshold=0.5)
    assert inliers[good].all() and inliers[~good].sum() <= 1
    lines = np.c_[first, np.ones(len(first))] @ fundamental.T
    assert np.abs((lines * np.c_[second, np.ones(len(second))]).sum(1)[good]).max() < 1e-6

    essential, inliers = calib.find_essential_matrix(first, second, CAMERA, threshold=0.5)
    assert inliers[good].all() and inliers[~good].sum() <= 1
    pose = calib.recover_pose(essential, first[good], second[good], CAMERA)
    true = MOTION.copy()
    length = np.linalg.norm(true[:3, 3])
    true[:3, 3] /= length
    assert pose_error(pose, true) < 1e-5

    projections = CAMERA @ np.eye(4)[:3], CAMERA @ pose[:3]
    points = calib.triangulate_points(*projections, first[good], second[good])
    assert points.dtype == np.float32
    np.testing.assert_allclose(points * length, SCENE[good], atol=1e-3)


def test_estimates_repeat():
    first, second = two_views()
    noise = np.random.default_rng(2).normal(0, 1, second.shape)
    runs = [calib.find_fundamental_matrix(first, second + noise)[0] for _ in range(3)]
    np.testing.assert_array_equal(runs[0], runs[1])
    np.testing.assert_array_equal(runs[0], runs[2])


# ── Bad input ────────────────────────────────────────────────────────────────


def test_bad_arguments_are_named():
    image = np.zeros((48, 64), np.uint8)
    points = views()
    first, second = two_views()
    behind = np.ones((5, 3))
    behind[3, 2] = -1
    cases = [
        ("pattern_size", lambda: calib.chessboard_points((0, 6))),
        ("square_size", lambda: calib.chessboard_points((9, 6), 0.0)),
        ("pattern_size", lambda: calib.find_chessboard_corners(image, (1, 6))),
        ("window", lambda: calib.corner_subpix(image, first, window=0)),
        ("image_points", lambda: calib.calibrate_camera(BOARD, points[:2], SIZE)),
        (r"image_points\[1\]", lambda: calib.calibrate_camera(BOARD, [points[0], first, points[2]], SIZE)),
        ("object_points", lambda: calib.calibrate_camera([BOARD] * 4, points, SIZE)),
        (r"object_points\[0\]", lambda: calib.calibrate_camera([BOARD + 1] * 5, points, SIZE)),
        ("object_points", lambda: calib.calibrate_camera(BOARD + 1, points, SIZE)),
        ("size", lambda: calib.calibrate_camera(BOARD, points, (0, 0))),
        ("camera_matrix", lambda: calib.calibrate_camera(BOARD, points, SIZE, fix_focal_length=True)),
        ("camera_matrix", lambda: calib.calibrate_camera(BOARD, points, SIZE, dist_coeffs=LENS)),
        ("fix_coefficients", lambda: calib.calibrate_camera(BOARD, points, SIZE, fix_coefficients=["k7"])),
        ("camera_matrix", lambda: calib.undistort_points(first, np.eye(3) * 2, LENS)),
        ("dist_coeffs", lambda: calib.undistort_points(first, CAMERA, np.zeros(3))),
        ("dist_coeffs", lambda: calib.undistort_points(first, CAMERA, LENS, fisheye=True)),
        ("points", lambda: calib.undistort_points(first * np.nan, CAMERA, LENS)),
        ("alpha", lambda: calib.optimal_camera_matrix(CAMERA, LENS, SIZE, 2.0)),
        ("balance", lambda: calib.optimal_fisheye_camera_matrix(CAMERA, FISHEYE, SIZE, -1.0)),
        ("rectification", lambda: calib.undistort_maps(CAMERA, LENS, SIZE, np.zeros((3, 3)))),
        ("pose", lambda: calib.project_points(SCENE, np.eye(4) * 2, CAMERA)),
        ("points.*3", lambda: calib.project_points(behind, np.eye(4), CAMERA)),
        ("image_points", lambda: calib.solve_pnp(SCENE, first[:-1], CAMERA)),
        ("object_points", lambda: calib.solve_pnp(SCENE[:3], first[:3], CAMERA)),
        ("threshold", lambda: calib.solve_pnp_ransac(SCENE, first, CAMERA, threshold=0.0)),
        ("confidence", lambda: calib.find_homography(first, second, confidence=1.0)),
        ("max_iterations", lambda: calib.find_homography(first, second, max_iterations=0)),
        ("scoring", lambda: calib.find_homography(first, second, scoring="best")),
        ("target", lambda: calib.find_homography(first, second[:-1])),
        ("source", lambda: calib.find_homography(first[:3], second[:3])),
        ("points1", lambda: calib.find_fundamental_matrix(first[:6], second[:6])),
        ("points2", lambda: calib.find_essential_matrix(first, second[:9], CAMERA)),
        ("points1", lambda: calib.recover_pose(np.eye(3), first[:4], second[:4], CAMERA)),
        ("points2", lambda: calib.triangulate_points(np.eye(4)[:3], np.eye(4)[:3], first, second[:9])),
    ]
    for name, call in cases:
        with pytest.raises(ValueError, match=rf"^{name}"):
            call()
    with pytest.raises(TypeError, match="^points: .*float64"):
        calib.undistort_points(first.astype(int), CAMERA, LENS)
    with pytest.raises(TypeError, match="^image: .*uint8"):
        calib.find_chessboard_corners(image.astype(float), (9, 6))


def test_no_points_give_no_points():
    none = np.zeros((0, 2))
    assert calib.undistort_points(none, CAMERA, LENS).shape == (0, 2)
    assert calib.project_points(np.zeros((0, 3)), np.eye(4), CAMERA).shape == (0, 2)
    assert calib.triangulate_points(np.eye(4)[:3], MOTION[:3], none, none).shape == (0, 3)
