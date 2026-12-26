"""cv_native.stereo against OpenCV and against cameras that made the input."""

import numpy as np
import pytest
from cv_native import calib, stereo

SIZE = (640, 480)
LEFT = np.array([[533.0, 0, 342], [0, 533, 235], [0, 0, 1]])
RIGHT = np.array([[537.0, 0, 327], [0, 536, 249], [0, 0, 1]])
LEFT_LENS = np.array([-0.28, 0.05, 0.001, -0.0003, 0.0])
RIGHT_LENS = np.array([-0.29, 0.1, -0.0005, 0.0002, 0.0])
FISHEYE = np.array([0.05, -0.01, 0.002, -0.0005])
BOARD = calib.chessboard_points((9, 6), 0.05)


@pytest.fixture(scope="module")
def cv2():
    return pytest.importorskip("cv2")


def make_pose(vector, shift):
    """Rodrigues' formula."""
    angle = np.linalg.norm(vector)
    x, y, z = np.asarray(vector) / angle
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    pose = np.eye(4)
    pose[:3, :3] += np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross
    pose[:3, 3] = shift
    return pose


RIG = make_pose([0.01, 0.03, -0.02], [-0.15, 0.004, 0.006])
TURNS = [[0.4, 0.1, 0.02], [-0.4, 0.2, 0.1], [0.1, -0.5, 0.2], [0.2, 0.5, -0.1], [-0.3, -0.3, 0.3]]
VIEWS = [make_pose(t, [-0.1 - 0.02 * i, -0.12, 0.55 + 0.03 * i]) for i, t in enumerate(TURNS)]


def seen(noise=0.0, lenses=(LEFT_LENS, RIGHT_LENS), fisheye=False, seed=0):
    rng = np.random.default_rng(seed)
    cameras = [(np.eye(4), LEFT, lenses[0]), (RIG, RIGHT, lenses[1])]
    clean = [
        [calib.project_points(BOARD, side @ view, k, lens, fisheye=fisheye) for view in VIEWS]
        for side, k, lens in cameras
    ]
    return [[p + rng.normal(0, noise, p.shape) for p in points] for points in clean]


# ── Calibration ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("fisheye", [False, True])
@pytest.mark.parametrize("views", [1, 5])
def test_the_pose_between_the_cameras_is_found(fisheye, views):
    lenses = (FISHEYE, FISHEYE) if fisheye else (LEFT_LENS, RIGHT_LENS)
    left, right = seen(lenses=lenses, fisheye=fisheye)
    pose, error, (k, lens), _ = stereo.calibrate_stereo(
        BOARD, left[:views], right[:views], LEFT, lenses[0], RIGHT, lenses[1], fisheye=fisheye
    )
    np.testing.assert_allclose(pose, RIG, atol=1e-6)
    assert error < 1e-6
    np.testing.assert_array_equal(k, LEFT)
    np.testing.assert_array_equal(lens, lenses[0])


@pytest.mark.parametrize("refine", [False, True])
def test_calibration_is_opencvs_on_noisy_corners(cv2, refine):
    left, right = seen(noise=0.3)
    # Cameras that are a little off, as after calibrating each on its own.
    start = LEFT + np.diag([3.0, 2, 0]), RIGHT - np.diag([2.0, 3, 0])
    pose, error, (left_k, left_lens), (right_k, _) = stereo.calibrate_stereo(
        [BOARD] * 5, left, right, start[0], LEFT_LENS, start[1], RIGHT_LENS, refine_cameras=refine
    )
    points = [[np.float32(p) for p in side] for side in (left, right)]
    fixed = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3 if refine else cv2.CALIB_FIX_INTRINSIC
    want_error, want_left, want_lens, want_right, _, turn, shift, *_ = cv2.stereoCalibrate(
        [BOARD] * 5, *points, start[0].copy(), LEFT_LENS.copy(), start[1].copy(),
        RIGHT_LENS.copy(), SIZE, flags=fixed, criteria=(3, 200, 1e-12),
    )  # fmt: skip
    assert error == pytest.approx(want_error, rel=1e-5)
    np.testing.assert_allclose(pose[:3, :3], turn, atol=1e-4)
    np.testing.assert_allclose(pose[:3, 3], shift.ravel(), atol=1e-4)
    np.testing.assert_allclose(left_k, want_left, rtol=1e-3)
    np.testing.assert_allclose(right_k, want_right, rtol=1e-3)
    np.testing.assert_allclose(left_lens[:2], np.ravel(want_lens)[:2], atol=1e-2)


def test_refining_the_cameras_removes_their_errors():
    left, right = seen()
    start = LEFT + np.diag([6.0, 5, 0]), RIGHT - np.diag([5.0, 4, 0])
    pose, error, (left_k, lens), (right_k, _) = stereo.calibrate_stereo(
        BOARD, left, right, start[0], LEFT_LENS * 0.9, start[1], RIGHT_LENS * 0.9,
        refine_cameras=True,
    )  # fmt: skip
    assert error < 1e-5
    np.testing.assert_allclose(pose, RIG, atol=1e-5)
    np.testing.assert_allclose(left_k, LEFT, atol=1e-2)
    np.testing.assert_allclose(right_k, RIGHT, atol=1e-2)
    np.testing.assert_allclose(lens, LEFT_LENS, atol=1e-4)
    assert lens[4] == 0


def test_refining_can_add_a_lens_model():
    rational = np.array([0.9, 0.3, 1e-3, -1e-3, 0.02, 1.2, 0.5, 0.08])
    left, right = seen(lenses=(rational, rational))
    start = LEFT + np.diag([6.0, 5, 0]), RIGHT - np.diag([5.0, 4, 0])
    plain = rational * [1, 1, 1, 1, 1, 0, 0, 0] - [1.2, 0.3, 0, 0, 0, 0, 0, 0]

    def refine(**options):
        return stereo.calibrate_stereo(
            BOARD, left, right, start[0], plain[:5], start[1], plain[:5], refine_cameras=True, **options
        )

    pose, error, (_, lens), _ = refine(rational=True)
    assert lens.shape == (8,) and error < 1e-3 < refine()[1]
    np.testing.assert_allclose(pose, RIG, atol=1e-4)
    _, _, (_, lens), _ = refine(rational=True, fix_coefficients=["k1", "k6"])
    assert lens[0] == plain[0] and lens[7] == 0 and lens[5] != 0
    with pytest.raises(ValueError, match="^refine_cameras"):
        stereo.calibrate_stereo(BOARD, left, right, LEFT, None, RIGHT, None, rational=True)


def test_calibration_checks_its_input():
    left, right = seen()
    cameras = (LEFT, LEFT_LENS, RIGHT, RIGHT_LENS)
    with pytest.raises(ValueError, match="right_points"):
        stereo.calibrate_stereo(BOARD, left, right[:4], *cameras)
    with pytest.raises(ValueError, match="left_points"):
        stereo.calibrate_stereo(BOARD, left[:2], right[:2], *cameras, refine_cameras=True)
    with pytest.raises(ValueError, match=r"right_points\[1\]"):
        stereo.calibrate_stereo(BOARD, left[:2], [right[0], right[1][:9]], *cameras)
    with pytest.raises(ValueError, match="left_points"):
        stereo.calibrate_stereo(BOARD, [], [], *cameras)


# ── More than two cameras ────────────────────────────────────────────────────

# Four cameras in a row, every other one with a fisheye lens, and a board that is shown to each
# two neighbours. No other two ever see it together.
RING = [make_pose([0, 0.5 * i + 1e-9, 0], [0, 0.01 * i, 1.0]) for i in range(4)]
RING_POSES = [pose @ np.linalg.inv(RING[0]) for pose in RING]
RING_FISHEYE = [False, True, False, True]
RING_CAMERAS = [(LEFT, LEFT_LENS), (RIGHT, FISHEYE), (RIGHT, RIGHT_LENS), (LEFT, FISHEYE)]


def ring(noise=0.0, views=6, seed=0, cameras=RING_CAMERAS):
    """The pixels by camera and view, None where a camera does not see the board."""
    rng = np.random.default_rng(seed)
    images = [[] for _ in RING]
    middle = make_pose([0, 0, 1e-9], [-0.2, -0.125, 0])
    for left in range(3):
        for _ in range(views):
            turn = rng.uniform(-0.45, 0.45, 3)
            board = make_pose(turn, rng.uniform(-0.05, 0.05, 3)) @ middle
            # Facing the point between the two cameras.
            board = make_pose([0, -0.5 * (left + 0.5), 0], [0, 0, 0]) @ board
            for i, (k, lens) in enumerate(cameras):
                seen = None
                if i in (left, left + 1):
                    seen = calib.project_points(BOARD, RING[i] @ board, k, lens, RING_FISHEYE[i])
                    seen = seen + rng.normal(0, noise, seen.shape)
                images[i].append(seen)
    return images


def test_a_rig_is_found_from_cameras_that_never_see_the_same_board():
    poses, error, cameras, boards, view_errors, uncertainty = stereo.calibrate_cameras(
        BOARD, ring(), [SIZE] * 4, fisheye=RING_FISHEYE, fix_coefficients=["k3"]
    )
    assert error < 1e-6
    np.testing.assert_allclose(poses, RING_POSES, atol=1e-6)
    for (k, lens), (want_k, want_lens) in zip(cameras, RING_CAMERAS, strict=True):
        np.testing.assert_allclose(k, want_k, atol=1e-3)
        np.testing.assert_allclose(lens, want_lens, atol=1e-4)
    assert boards.shape == (18, 4, 4)
    seen = [[image is not None for image in images] for images in ring()]
    np.testing.assert_array_equal(np.isfinite(view_errors), seen)
    camera, lens, pose = uncertainty[0]
    assert camera.shape == (4,)
    assert lens.shape == (5,)
    assert lens[4] == 0
    np.testing.assert_array_equal(pose, np.zeros((6, 6)))


def multiview(cv2, images, cameras=None):
    """`cv2.calibrateMultiview`, which wants points for every view and a mask."""
    seen = np.array([[image is not None for image in views] for views in images], np.uint8)
    points = [[np.float32(BOARD[:, :2] if p is None else p) for p in views] for views in images]
    models = np.array([[int(fisheye)] for fisheye in RING_FISHEYE], np.uint8)
    lens = [cv2.CALIB_FIX_SKEW | cv2.CALIB_RECOMPUTE_EXTRINSIC, cv2.CALIB_FIX_K3]
    flags = np.array([[lens[0] if fisheye else lens[1]] for fisheye in RING_FISHEYE], np.int32)
    ks, lenses, use = None, None, 0
    if cameras:
        ks = [k.copy() for k, _ in cameras]
        lenses = [lens.reshape(-1, 1).copy() for _, lens in cameras]
        use = cv2.CALIB_USE_INTRINSIC_GUESS
    error, ks, _, turns, shifts, _, _, _, errors = cv2.calibrateMultiviewExtended(
        [np.float32(BOARD)] * len(images[0]), points, [SIZE] * 4, seen, models, ks, lenses,
        None, None, flagsForIntrinsics=flags, flags=use, criteria=(3, 200, 1e-12),
    )  # fmt: skip
    poses = np.tile(np.eye(4), (4, 1, 1))
    for pose, turn, shift in zip(poses, turns, shifts, strict=True):
        pose[:3, :3], pose[:3, 3] = cv2.Rodrigues(turn)[0], shift.ravel()
    return error, poses, ks, errors


def test_a_rig_of_known_cameras_is_opencvs(cv2):
    images = ring(noise=0.3)
    poses, error, cameras, _, view_errors, _ = stereo.calibrate_cameras(
        BOARD, images, cameras=RING_CAMERAS, fisheye=RING_FISHEYE
    )
    want_error, want_poses, _, want_errors = multiview(cv2, images, RING_CAMERAS)
    np.testing.assert_allclose(poses, want_poses, atol=1e-4)
    assert error == pytest.approx(want_error, rel=1e-4)
    seen = np.isfinite(view_errors)
    np.testing.assert_allclose(view_errors[seen], want_errors[seen], rtol=1e-2)
    np.testing.assert_array_equal(cameras[1][0], RIGHT)


def test_a_rig_of_unknown_cameras_fits_better_than_opencvs(cv2):
    """OpenCV keeps the cameras as they are found alone."""
    ours, theirs = [], []
    for seed in range(5):
        images = ring(noise=0.3, seed=seed)
        poses, error, *_ = stereo.calibrate_cameras(
            BOARD, images, [SIZE] * 4, fisheye=RING_FISHEYE, fix_coefficients=["k3"]
        )
        want_error, want_poses, *_ = multiview(cv2, images)
        assert error < want_error
        ours.append(np.linalg.norm(poses[:, :3, 3] - np.array(RING_POSES)[:, :3, 3]))
        theirs.append(np.linalg.norm(want_poses[:, :3, 3] - np.array(RING_POSES)[:, :3, 3]))
    assert np.mean(ours) < np.mean(theirs)


def test_a_rig_of_one_camera_is_as_uncertain_as_opencv_says(cv2):
    images = [image for image in ring(noise=0.3, views=12)[0] if image is not None]
    _, error, [(k, lens)], _, view_errors, [(camera, spread, _)] = stereo.calibrate_cameras(
        BOARD, [images], [SIZE], fix_coefficients=["k3"]
    )
    want_error, want_k, want_lens, _, _, want, _, want_errors = cv2.calibrateCameraExtended(
        [np.float32(BOARD)] * 12, [np.float32(image) for image in images], SIZE, None, None,
        flags=cv2.CALIB_FIX_K3, criteria=(3, 200, 1e-14),
    )  # fmt: skip
    assert error == pytest.approx(want_error, rel=1e-6)
    np.testing.assert_allclose(k, want_k, rtol=1e-4)
    np.testing.assert_allclose(lens, want_lens.ravel(), atol=1e-4)
    np.testing.assert_allclose([*camera, *spread], want[:9, 0], rtol=1e-2)
    np.testing.assert_allclose(view_errors[0], want_errors[:, 0], rtol=1e-3)


def test_a_rig_leaves_out_what_was_not_seen():
    images = ring()
    images[1][0][:20] = np.nan
    images[0][1][5:] = np.nan  # five points on a line do not place a board
    images[1][1] = None
    poses, error, _, boards, view_errors, _ = stereo.calibrate_cameras(
        BOARD, images, cameras=RING_CAMERAS, fisheye=RING_FISHEYE
    )
    assert error < 1e-6
    np.testing.assert_allclose(poses, RING_POSES, atol=1e-6)
    assert np.isnan(boards[1]).all()
    assert np.isnan(view_errors[:, 1]).all()


def test_a_rig_fits_the_chosen_coefficients():
    """The first camera has a lens with k4 and k6, the third one with s1 and s3."""
    truth = [
        (LEFT, np.array([-0.2, 0.06, 0.001, -0.0005, 0, 0.02, 0, 0.01])),
        RING_CAMERAS[1],
        (RIGHT, np.array([0.05, -0.1, 0, 0, 0, 0, 0, 0, 0.002, 0, -0.001, 0])),
        RING_CAMERAS[3],
    ]
    images = ring(cameras=truth, views=8)
    poses, error, cameras, _, _, uncertainty = stereo.calibrate_cameras(
        BOARD, images, cameras=RING_CAMERAS, fisheye=RING_FISHEYE, refine_cameras=True,
        rational=True, thin_prism=True, fix_coefficients=["k3", "k5"],
    )  # fmt: skip
    assert error < 1e-5
    np.testing.assert_allclose(poses, RING_POSES, atol=1e-5)
    assert [len(lens) for _, lens in cameras] == [12, 4, 12, 4]
    for (_, lens), (*_, spread, _) in zip(cameras[::2], uncertainty[::2], strict=True):
        assert lens[4] == spread[4] == 0
        assert lens[6] == spread[6] == 0
        assert (spread[[5, 7, 8, 9, 10, 11]] > 0).all()
    _, plain, *_ = stereo.calibrate_cameras(
        BOARD, images, cameras=RING_CAMERAS, fisheye=RING_FISHEYE, refine_cameras=True
    )
    assert plain > 100 * error

    # The same without a start.
    _, error, cameras, *_ = stereo.calibrate_cameras(
        BOARD, images, [SIZE] * 4, fisheye=RING_FISHEYE,
        rational=True, thin_prism=True, fix_coefficients=["k3", "k5"],
    )  # fmt: skip
    assert error < 1e-5
    assert [len(lens) for _, lens in cameras] == [12, 4, 12, 4]


def test_a_rig_checks_its_input():
    images = ring(views=1)
    known = {"cameras": RING_CAMERAS, "fisheye": RING_FISHEYE}
    with pytest.raises(ValueError, match="sizes"):
        stereo.calibrate_cameras(BOARD, images)
    with pytest.raises(ValueError, match="sizes"):
        stereo.calibrate_cameras(BOARD, images, [SIZE] * 3)
    with pytest.raises(ValueError, match="fisheye"):
        stereo.calibrate_cameras(BOARD, images, [SIZE] * 4, fisheye=[True])
    with pytest.raises(ValueError, match="camera 0 needs 3 views"):
        stereo.calibrate_cameras(BOARD, images, [SIZE] * 4)
    with pytest.raises(ValueError, match=r"image_points\[3\]"):
        stereo.calibrate_cameras(BOARD, [*images[:3], images[3][:2]], **known)
    with pytest.raises(ValueError, match=r"image_points\[0\]\[0\]"):
        stereo.calibrate_cameras(BOARD, [[images[0][0][:9], None, None], *images[1:]], **known)
    with pytest.raises(ValueError, match="image_points"):
        stereo.calibrate_cameras(BOARD, [], [])
    with pytest.raises(ValueError, match="refine_cameras"):
        stereo.calibrate_cameras(BOARD, images, **known, fix_coefficients=["k3"])
    with pytest.raises(ValueError, match="not fisheye"):
        stereo.calibrate_cameras(BOARD, images, [SIZE] * 4, fisheye=True, tilted=True)
    with pytest.raises(ValueError, match="fix_coefficients"):
        stereo.calibrate_cameras(BOARD, images, [SIZE] * 4, fix_coefficients=["k7"])
    with pytest.raises(ValueError, match="outlier_scale"):
        stereo.calibrate_cameras(BOARD, images, **known, outlier_scale=0.0)
    with pytest.raises(ValueError, match=r"links the cameras \[1, 2, 3\]"):
        stereo.calibrate_cameras(BOARD, [[None] * 3, *images[1:]], **known)


# ── Rectification ────────────────────────────────────────────────────────────


def through(points, k, lens, turn, projection, fisheye=False):
    """Pixels of a camera to pixels of its rectified image."""
    ideal = calib.undistort_points(points, k, lens, fisheye=fisheye)
    rays = np.linalg.inv(k) @ np.c_[ideal, np.ones(len(ideal))].T
    u, v, w = projection[:, :3] @ turn @ rays
    return np.stack([u / w, v / w], axis=1)


VERTICAL = make_pose([0.02, 0.01, -0.02], [0.004, -0.15, 0.006])


@pytest.mark.parametrize("fisheye", [False, True])
@pytest.mark.parametrize("rig", [RIG, VERTICAL], ids=["side by side", "one above the other"])
@pytest.mark.parametrize("zero_disparity", [False, True])
def test_a_rectified_point_gives_its_depth(fisheye, rig, zero_disparity):
    lenses = (FISHEYE, FISHEYE) if fisheye else (LEFT_LENS, RIGHT_LENS)
    points = np.random.default_rng(1).uniform([-0.5, -0.4, 1.5], [0.5, 0.4, 4], (50, 3))
    r1, r2, p1, p2, q, *_ = stereo.rectify_stereo(
        LEFT, lenses[0], RIGHT, lenses[1], SIZE, rig, zero_disparity=zero_disparity, fisheye=fisheye
    )
    left = calib.project_points(points, np.eye(4), LEFT, lenses[0], fisheye=fisheye)
    right = calib.project_points(points, rig, RIGHT, lenses[1], fisheye=fisheye)
    left = through(left, LEFT, lenses[0], r1, p1, fisheye)
    right = through(right, RIGHT, lenses[1], r2, p2, fisheye)
    along = 1 if rig is VERTICAL else 0
    np.testing.assert_allclose(left[:, 1 - along], right[:, 1 - along], atol=1e-6)
    disparity = left[:, along] - right[:, along]
    found = q @ np.c_[left, disparity, np.ones(50)].T
    np.testing.assert_allclose((found[:3] / found[3]).T, points @ r1.T, atol=1e-6)
    # The projections take points of the rectified left camera.
    pixels = p2 @ np.c_[points @ r1.T, np.ones(50)].T
    np.testing.assert_allclose((pixels[:2] / pixels[2]).T, right, atol=1e-6)


@pytest.mark.parametrize("zero_disparity", [False, True])
@pytest.mark.parametrize("alpha", [0.0, 0.4, 1.0, None])
def test_rectification_is_nearly_opencvs(cv2, alpha, zero_disparity):
    cameras = (LEFT, LEFT_LENS, RIGHT, RIGHT_LENS, SIZE, RIG)
    got = stereo.rectify_stereo(*cameras, alpha=alpha, zero_disparity=zero_disparity)
    want = cv2.stereoRectify(
        LEFT, LEFT_LENS, RIGHT, RIGHT_LENS, SIZE, RIG[:3, :3].copy(), RIG[:3, 3:].copy(),
        flags=cv2.CALIB_ZERO_DISPARITY if zero_disparity else 0,
        alpha=-1 if alpha is None else alpha,
    )  # fmt: skip
    for turn, other in zip(got[:2], want[:2]):
        np.testing.assert_allclose(turn, other, atol=1e-9)
    # OpenCV undistorts the border in five steps, and counts it from 0 to 640.
    for projection, other in zip(got[2:4], want[2:4]):
        assert projection[0, 0] == pytest.approx(other[0, 0], rel=0.01)
        np.testing.assert_allclose(projection[:2, 2], other[:2, 2], atol=4)
    for valid, other in zip(got[5:], want[5:7]):
        np.testing.assert_allclose(valid, other, atol=6)


@pytest.mark.parametrize("n", [4, 5, 8, 12, 14])
def test_rectification_takes_every_lens(cv2, n):
    full = [0.9, 0.3, 1e-3, -2e-3, 0.02, 1.2, 0.5, 0.08, 2e-3, -1e-3, -3e-3, 5e-4, 0.03, -0.05]
    first = np.array(full[:n]) if n > 5 else LEFT_LENS[:n]
    second = 0.8 * first
    r1, r2, p1, p2, *_ = stereo.rectify_stereo(LEFT, first, RIGHT, second, SIZE, RIG)
    want = cv2.stereoRectify(
        LEFT, first, RIGHT, second, SIZE, RIG[:3, :3].copy(), RIG[:3, 3:].copy(), alpha=0
    )
    np.testing.assert_allclose([r1, r2], want[:2], atol=1e-9)
    # OpenCV undistorts the border in five steps.
    np.testing.assert_allclose([p1, p2], want[2:4], atol=0.5)
    points = np.random.default_rng(1).uniform([-0.5, -0.4, 1.5], [0.5, 0.4, 4], (50, 3))
    left = calib.project_points(points, np.eye(4), LEFT, first)
    right = calib.project_points(points, RIG, RIGHT, second)
    left = through(left, LEFT, first, r1, p1)
    right = through(right, RIGHT, second, r2, p2)
    np.testing.assert_allclose(left[:, 1], right[:, 1], atol=1e-6)


@pytest.mark.parametrize("alpha", [0.0, 1.0, None])
def test_a_larger_image_shows_the_same(alpha):
    """OpenCV 5.1 enlarges the shift of the centre twice, so its image moves aside."""
    cameras = (LEFT, LEFT_LENS, RIGHT, RIGHT_LENS, SIZE, RIG)
    small = stereo.rectify_stereo(*cameras, alpha=alpha)
    large = stereo.rectify_stereo(*cameras, alpha=alpha, new_size=(1280, 960))
    for projection, twice in zip(small[2:4], large[2:4]):
        np.testing.assert_allclose(2 * projection[:2], twice[:2], rtol=2e-3, atol=1)


def test_only_valid_pixels_or_all_of_them():
    cameras = (LEFT, LEFT_LENS, RIGHT, RIGHT_LENS, SIZE, RIG)
    r1, _, p1, *_, valid, _ = stereo.rectify_stereo(*cameras, alpha=0.0)
    assert valid == (0, 0, *SIZE)
    maps = calib.undistort_maps(LEFT, LEFT_LENS, SIZE, r1, p1[:, :3])
    for source, side in zip(maps, SIZE):
        assert source.min() >= -0.1 and source.max() <= side - 0.9
    r1, _, p1, *_, valid, _ = stereo.rectify_stereo(*cameras, alpha=1.0)
    corners = np.array([[0.0, 0], [639, 0], [0, 479], [639, 479]])
    placed = through(corners, LEFT, LEFT_LENS, r1, p1)
    assert placed.min() >= -0.01 and (placed <= np.array(SIZE) - 0.99).all()
    assert valid[2] < 640 and valid[3] < 480


def test_rectification_checks_its_input():
    with pytest.raises(ValueError, match="alpha"):
        stereo.rectify_stereo(LEFT, None, RIGHT, None, SIZE, RIG, alpha=1.5)
    with pytest.raises(ValueError, match="different"):
        stereo.rectify_stereo(LEFT, None, RIGHT, None, SIZE, np.eye(4))


# ── Matching ─────────────────────────────────────────────────────────────────


def scene(seed=0, noise=2.0):
    """A pair of images of a slanted floor with a box in front, and its disparities."""
    rng = np.random.default_rng(seed)
    height, width = 200, 320
    texture = rng.uniform(20, 235, (height, 3 * width))
    texture = (texture + np.roll(texture, 1, 1) + np.roll(texture, 1, 0)) / 3
    y, x = np.mgrid[:height, :width]
    floor = 8 + 12 * y / height
    box = (x > 150) & (x < 230) & (y > 50) & (y < 130)
    truth = np.where(box, 34.0, floor)

    def look(row, column):
        low = np.floor(column).astype(int)
        part = column - low
        return texture[row, low] * (1 - part) + texture[row, low + 1] * part

    left = np.where(box, look(y, x + 300.0), look(y, x + 40.0))
    column = x + 34.0
    in_front = (column > 150) & (column < 230) & (y > 50) & (y < 130)
    right = np.where(in_front, look(y, column + 300.0), look(y, x + floor + 40.0))
    images = [np.uint8(np.clip(i + rng.normal(0, noise, i.shape), 0, 255)) for i in (left, right)]
    return *images, truth


def test_disparities_of_a_scene():
    left, right, truth = scene()
    disparity = stereo.disparity_sgm(left, right, max_disparity=47)
    assert disparity.dtype == np.float32 and disparity.shape == left.shape
    assert np.isnan(disparity[:, :47]).all()
    error = np.abs(disparity - truth)[:, 47:]
    found = np.isfinite(error)
    assert found.mean() > 0.85
    assert (error[found] > 1).mean() < 0.02
    assert np.median(error[found]) < 0.15


def test_matching_is_not_worse_than_opencvs(cv2):
    def wrong(disparity, truth):
        error = np.abs(disparity - truth)[:, 48:]
        return (~(error <= 1)).mean()  # missing ones count

    ours, theirs = [], []
    for seed in range(3):
        left, right, truth = scene(seed, noise=8.0)
        ours.append(wrong(stereo.disparity_sgm(left, right, max_disparity=47), truth))
        matcher = cv2.StereoSGBM_create(
            0, 48, 3, 72, 288, 1, 63, 10, 100, 2, cv2.STEREO_SGBM_MODE_HH
        )
        theirs.append(wrong(matcher.compute(left, right) / 16, truth))
    assert np.mean(ours) <= np.mean(theirs)


def test_matching_options():
    left, right, _ = scene()
    plain = stereo.disparity_sgm(left, right, 47)
    loose = stereo.disparity_sgm(
        left, right, 47, uniqueness_ratio=0, max_left_right_difference=None, speckle_size=0
    )
    assert np.isfinite(loose).sum() > np.isfinite(plain).sum()
    # Mirrored, a scene has disparities of the other sign.
    mirrored = stereo.disparity_sgm(left[:, ::-1], right[:, ::-1], 0, min_disparity=-47)
    assert np.nanmedian(mirrored) == pytest.approx(-np.nanmedian(plain), abs=0.1)
    assert np.isnan(stereo.disparity_sgm(left[:, :40], right[:, :40], 47)).all()
    with pytest.raises(ValueError, match="right"):
        stereo.disparity_sgm(left, right[:, 1:])
    for wrong in ({"max_disparity": -1}, {"p1": 80}, {"p2": 5000}, {"uniqueness_ratio": 100}):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            stereo.disparity_sgm(left, right, **wrong)


def test_points_are_opencvs(cv2):
    *_, q, _, _ = stereo.rectify_stereo(LEFT, None, RIGHT, None, SIZE, RIG, zero_disparity=False)
    disparity = np.random.default_rng(0).uniform(20, 60, (48, 64)).astype(np.float32)
    points = stereo.disparity_to_points(disparity, q)
    np.testing.assert_allclose(points, cv2.reprojectImageTo3D(disparity, q), rtol=1e-5)
    disparity[3, 5] = np.nan
    points = stereo.disparity_to_points(disparity, q)
    assert np.isnan(points[3, 5]).all() and np.isnan(points).sum() == 3


def test_speckles_are_opencvs(cv2):
    steps = np.random.default_rng(0).integers(10, 14, (60, 80)).astype(np.float32)
    got = stereo.filter_speckles(steps, max_size=6, max_step=1.0)
    want = (steps * 16).astype(np.int16)
    cv2.filterSpeckles(want, -16, 6, 16)
    np.testing.assert_array_equal(np.isnan(got), want == -16)
    kept = ~np.isnan(got)
    assert 0 < kept.sum() < kept.size
    np.testing.assert_array_equal(got[kept], steps[kept])
