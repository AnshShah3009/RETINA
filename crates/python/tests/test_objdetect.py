"""cv_native.objdetect against stored results of OpenCV 5.1 and against scenes of known geometry.

The stored numbers are what cv2 5.1.0 returned for the images that this file makes.
"""

import zlib

import numpy as np
import pytest
from cv_native import calib, objdetect

SIZE = (640, 480)
K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])


@pytest.fixture(scope="module")
def cv2():
    return pytest.importorskip("cv2")


def photograph(page, homography, size=SIZE):
    """What a camera sees of a printed page: 16 samples per pixel, and less contrast."""
    x, y = np.meshgrid(*[(np.arange(4 * n) + 0.5) / 4 - 0.5 for n in size])
    u, v, w = np.linalg.inv(homography) @ np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
    u, v = np.rint(u / w).astype(int), np.rint(v / w).astype(int)
    on = (u >= 0) & (v >= 0) & (u < page.shape[1]) & (v < page.shape[0])
    fine = np.where(on, page[v.clip(0, page.shape[0] - 1), u.clip(0, page.shape[1] - 1)], 255.0)
    image = fine.reshape(size[1], 4, size[0], 4).mean(axis=(1, 3))
    return np.uint8(np.rint(25 + 0.8 * image))


def through(homography, points):
    x, y, w = homography @ np.c_[points, np.ones(len(points))].T
    return np.stack([x / w, y / w], axis=1)


def outline(x, y, side):
    """The corners of a square of pixels, clockwise from the top left."""
    return np.array([[0, 0], [side, 0], [side, side], [0, side]]) + [x - 0.5, y - 0.5]


def turn(x, y, z):
    """A rotation matrix: about the three axes, one after the other."""
    (a, b, c), (d, e, f) = np.cos([x, y, z]), np.sin([x, y, z])
    about_x = np.array([[1, 0, 0], [0, a, -d], [0, d, a]])
    about_y = np.array([[b, 0, e], [0, 1, 0], [-e, 0, b]])
    about_z = np.array([[c, -f, 0], [f, c, 0], [0, 0, 1]])
    return about_z @ about_y @ about_x


# ── Markers ──────────────────────────────────────────────────────────────────

# Markers, cells and the CRC-32 of generateImageMarker(dictionary, id, 50) for the first, the
# middle and the last id, from cv2 5.1.
DICTIONARIES = {
    "4x4_50": (50, 4, 0x03B28780),
    "4x4_100": (100, 4, 0x93A88C94),
    "4x4_250": (250, 4, 0x95A58F7D),
    "4x4_1000": (1000, 4, 0xC67BDBC1),
    "5x5_50": (50, 5, 0xB62EA6BC),
    "5x5_100": (100, 5, 0x755E937C),
    "5x5_250": (250, 5, 0x87412186),
    "5x5_1000": (1000, 5, 0x75464B0F),
    "6x6_50": (50, 6, 0x19120AD7),
    "6x6_100": (100, 6, 0xC13BFD55),
    "6x6_250": (250, 6, 0x053A69CA),
    "6x6_1000": (1000, 6, 0xB0A7CFA3),
    "7x7_50": (50, 7, 0x241419EF),
    "7x7_100": (100, 7, 0x7CF1FC51),
    "7x7_250": (250, 7, 0x2F66F853),
    "7x7_1000": (1000, 7, 0xFFFC2882),
    "aruco_original": (1024, 5, 0x64FD6240),
    "aruco_mip_36h12": (250, 6, 0x510EBBBA),
    "apriltag_16h5": (30, 4, 0x330B9CA9),
    "apriltag_25h9": (35, 5, 0x8A2D04F3),
    "apriltag_36h10": (2320, 6, 0x2FCD1E93),
    "apriltag_36h11": (587, 6, 0xA7B4746C),
}


def test_drawn_markers_are_opencvs():
    sizes = {name: (count, cells) for name, (count, cells, _) in DICTIONARIES.items()}
    assert objdetect.marker_dictionaries() == sizes
    for name, (count, _, checksum) in DICTIONARIES.items():
        ids = (0, count // 2, count - 1)
        drawn = b"".join(objdetect.draw_marker(name, i, 50).tobytes() for i in ids)
        assert zlib.crc32(drawn) == checksum, name


def test_a_margin_is_white_and_inside_the_size():
    image = objdetect.draw_marker("6x6_250", 5, 100, margin=10)
    assert image.shape == (100, 100)
    np.testing.assert_array_equal(image[10:90, 10:90], objdetect.draw_marker("6x6_250", 5, 80))
    image[10:90, 10:90] = 255
    assert (image == 255).all()


@pytest.mark.parametrize("name", DICTIONARIES)
def test_every_dictionary_is_found(name):
    count = DICTIONARIES[name][0]
    image = np.full((140, 420), 255, np.uint8)
    ids = [1, count // 3, count - 1]
    for i, marker in enumerate(ids):
        image[20:120, 20 + 140 * i : 120 + 140 * i] = objdetect.draw_marker(name, marker, 100)
    corners, found, confidences = objdetect.detect_markers(image, name)
    assert sorted(found) == sorted(ids)
    # Cells of 7x7 markers are 11.1 pixels large here: cv2 5.1 gives the same, 0.9637 the least.
    assert (confidences > 0.96).all()
    for marker, quad in zip(found, corners):
        truth = outline(20 + 140 * ids.index(marker), 20, 100)
        np.testing.assert_allclose(quad, truth, atol=0.12)


# Where the markers are on the page: place, id and quarter turns counter-clockwise.
PLACES = [
    ((100, 100), 3, 0),
    ((500, 120), 77, 1),
    ((850, 90), 12, 2),
    ((300, 520), 99, 3),
    ((750, 500), 50, 0),
]
TILT = np.array([[0.42, 0.06, 40.0], [-0.05, 0.44, 60.0], [-0.0001, 0.00012, 1.0]])
# detectMarkersWithConfidence of cv2 5.1 on `scene`: confidence, and the corners without and
# with CORNER_REFINE_SUBPIX.
OPENCV = {
    12: (
        0.957908,
        [[576, 178], [437, 187], [435, 62], [579, 48]],
        [[575.938, 178.292], [436.859, 187.595], [434.539, 61.560], [578.935, 47.837]],
    ),
    77: (
        0.959184,
        [[275, 211], [267, 91], [400, 79], [403, 203]],
        [[274.461, 211.267], [266.530, 90.871], [399.721, 78.619], [403.519, 202.758]],
    ),
    50: (
        0.964286,
        [[391, 246], [525, 239], [524, 354], [395, 358]],
        [[390.779, 246.078], [524.942, 238.586], [523.726, 354.787], [394.467, 358.632]],
    ),
    3: (
        0.957908,
        [[88, 99], [210, 87], [220, 206], [101, 214]],
        [[87.576, 98.680], [210.705, 87.212], [220.486, 206.392], [101.087, 214.304]],
    ),
    99: (
        0.960459,
        [[313, 259], [319, 368], [201, 372], [191, 265]],
        [[313.156, 258.524], [319.244, 368.548], [200.710, 372.385], [190.828, 265.174]],
    ),
}


@pytest.fixture(scope="module")
def scene():
    page = np.full((900, 1200), 255, np.uint8)
    for (x, y), marker, turns in PLACES:
        drawn = objdetect.draw_marker("5x5_100", marker, 280)
        page[y : y + 280, x : x + 280] = np.rot90(drawn, turns)
    return photograph(page, TILT)


@pytest.mark.parametrize("refine", [False, True])
def test_markers_of_a_photo_are_opencvs(scene, refine):
    corners, ids, confidences = objdetect.detect_markers(scene, "5x5_100", refine=refine)
    assert corners.dtype == np.float64 and corners.shape == (5, 4, 2)
    assert ids.dtype == np.int64 and confidences.dtype == np.float32
    assert ids.tolist() == list(OPENCV)
    for quad, marker, confidence in zip(corners, ids, confidences):
        want_confidence, *want = OPENCV[marker]
        assert confidence == pytest.approx(want_confidence, abs=1e-5)
        # The wheels of cv2 interpolate with IPP, which moves refined corners a little.
        np.testing.assert_allclose(quad, want[refine], atol=0.02 if refine else 0)


def test_corners_are_where_the_markers_are(scene):
    truth = {
        marker: np.roll(through(TILT, outline(*place, 280)), turns, axis=0)
        for place, marker, turns in PLACES
    }

    def error(refine):
        corners, ids, _ = objdetect.detect_markers(scene, "5x5_100", refine=refine)
        return np.linalg.norm(corners - [truth[i] for i in ids], axis=2)

    assert error(True).max() < 0.4
    assert error(True).mean() < 0.3 * error(False).mean()


def test_marker_options(scene):
    # The shortest outline is that of marker 99, about 450 pixels or 0.7 times the width.
    _, ids, _ = objdetect.detect_markers(scene, "5x5_100", min_perimeter_rate=0.75)
    assert 0 < len(ids) < 5
    # Two wrong cells: the dictionary can correct three, of which 0.6 are used.
    damaged = objdetect.draw_marker("5x5_100", 8, 180, margin=20)
    damaged[40:60, 40:80] = 255 - damaged[40:60, 40:80]
    for rate, found in ((0.6, 0), (0.7, 1)):
        ids = objdetect.detect_markers(damaged, "5x5_100", error_correction_rate=rate)[1]
        assert len(ids) == found
    light = 255 - objdetect.draw_marker("5x5_100", 8, 180, margin=20)
    assert len(objdetect.detect_markers(light, "5x5_100")[1]) == 0
    assert objdetect.detect_markers(255 - light, "5x5_100")[1] == [8]


def test_marker_images():
    image = objdetect.draw_marker("4x4_50", 0, 60, margin=10)
    want = objdetect.detect_markers(image, "4x4_50")[0]
    for same in (image[..., None], np.asfortranarray(image)):
        np.testing.assert_array_equal(objdetect.detect_markers(same, "4x4_50")[0], want)
    for empty in (np.zeros((1, 1), np.uint8), np.full((50, 3), 255, np.uint8), image[:30]):
        corners, ids, confidences = objdetect.detect_markers(empty, "4x4_50")
        assert corners.shape == (0, 4, 2) and ids.shape == confidences.shape == (0,)
    with pytest.raises(TypeError, match="image"):
        objdetect.detect_markers(image.astype(float), "4x4_50")
    with pytest.raises(ValueError, match="image"):
        objdetect.detect_markers(np.zeros((9, 9, 3), np.uint8), "4x4_50")
    with pytest.raises(ValueError, match="image"):
        objdetect.detect_markers(np.zeros((0, 9), np.uint8), "4x4_50")


def test_marker_arguments():
    with pytest.raises(ValueError, match="dictionary.*'4x4_50'"):
        objdetect.draw_marker("DICT_4X4_50", 0, 60)
    with pytest.raises(ValueError, match="id: expected 0 to 49"):
        objdetect.draw_marker("4x4_50", 50, 60)
    for size, margin in ((5, 0), (60, 28), (60, 2**32 - 1)):
        with pytest.raises(ValueError, match="size"):
            objdetect.draw_marker("4x4_50", 0, size, margin)
    image = np.zeros((9, 9), np.uint8)
    for wrong in ({"error_correction_rate": 1.5}, {"min_perimeter_rate": 0.0}):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            objdetect.detect_markers(image, "4x4_50", **wrong)


# ── Poses ────────────────────────────────────────────────────────────────────

LENSES = {
    "none": (None, False),
    "five": (np.array([-0.28, 0.05, 0.001, -0.0003, 0.02]), False),
    "rational": (np.array([-0.3, 0.1, 0.001, -0.0005, 0, 0.05, 0.02, 0]), False),
    "fisheye": (np.array([0.05, -0.01, 0.002, -0.0005]), True),
}


@pytest.mark.parametrize("lens", LENSES)
def test_poses_of_markers_come_back(lens):
    lens, fisheye = LENSES[lens]
    rng = np.random.default_rng(2)
    square = np.array([[-0.5, 0.5, 0], [0.5, 0.5, 0], [0.5, -0.5, 0], [-0.5, -0.5, 0]]) * 0.05
    truth = np.tile(np.eye(4), (40, 1, 1))
    for pose in truth:
        # Half a turn about x brings the face of the marker to the camera.
        tilt = turn(*rng.uniform([-0.8, -0.8, -3], [0.8, 0.8, 3]))
        pose[:3, :3] = tilt @ np.diag([1, -1, -1])
        pose[:3, 3] = rng.uniform([-0.1, -0.07, 0.25], [0.1, 0.07, 0.5])
    corners = np.array([calib.project_points(square, p, K, lens, fisheye=fisheye) for p in truth])
    poses, errors = objdetect.estimate_marker_poses(corners, 0.05, K, lens, fisheye=fisheye)
    np.testing.assert_allclose(poses, truth, atol=1e-6)
    assert errors.shape == (40,) and errors.max() < 1e-6


def test_the_better_of_two_poses_is_taken():
    # A marker 37 pixels wide with noise of 0.3 pixels. SOLVEPNP_ITERATIVE of cv2 5.1 ends with
    # an error of 2.9267; SOLVEPNP_IPPE_SQUARE and solvePnPRefineLM with these values.
    corners = [[385.272, 230.151], [419.882, 241.981], [406.181, 270.469], [370.883, 259.179]]
    poses, errors = objdetect.estimate_marker_poses(np.float32([corners]), 0.05, K)
    assert errors[0] == pytest.approx(0.3697, abs=1e-4)
    np.testing.assert_allclose(poses[0, :3, 2], [-0.1052, -0.5722, -0.8133], atol=1e-3)
    np.testing.assert_allclose(poses[0, :3, 3], [0.10106, 0.01362, 0.80332], atol=1e-4)


def test_pose_arguments():
    good = outline(100, 100, 50)
    folded, missing = good[[0, 1, 3, 2]], np.full((4, 2), np.nan)
    poses, errors = objdetect.estimate_marker_poses(np.array([folded, good, missing]), 0.1, K)
    assert np.isnan(errors).tolist() == [True, False, True]
    assert np.isnan(poses).all(axis=(1, 2)).tolist() == [True, False, True]
    poses, errors = objdetect.estimate_marker_poses(np.empty((0, 4, 2)), 0.1, K)
    assert poses.shape == (0, 4, 4) and errors.shape == (0,)
    with pytest.raises(ValueError, match="corners"):
        objdetect.estimate_marker_poses(good, 0.1, K)
    with pytest.raises(TypeError, match="corners"):
        objdetect.estimate_marker_poses(np.zeros((1, 4, 2), int), 0.1, K)
    with pytest.raises(ValueError, match="marker_length"):
        objdetect.estimate_marker_poses(good[None], 0.0, K)
    with pytest.raises(ValueError, match="camera_matrix"):
        objdetect.estimate_marker_poses(good[None], 0.1, np.eye(3) * 2)


# ── ChArUco boards ───────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def board():
    return objdetect.CharucoBoard((7, 5), 0.04, 0.03, "4x4_100")


def test_the_board_is_opencvs(board):
    # CRC-32 of CharucoBoard((7, 5), 0.04, 0.03, DICT_4X4_100).generateImage of cv2 5.1.
    for size, margin, checksum in (((720, 520), 10, 0x8CF81FAE), ((333, 400), 7, 0x67B15B5D)):
        image = board.draw(size, margin=margin)
        assert image.shape == size[::-1]
        assert zlib.crc32(image.tobytes()) == checksum
    first = np.array([0.04, 0.04, 0], np.float32)
    points = calib.chessboard_points((6, 4), 0.04) + first
    np.testing.assert_allclose(board.points, points, atol=1e-7)
    assert board.points.dtype == np.float32
    assert repr(board) == "CharucoBoard((7, 5), 0.04, 0.03, '4x4_100')"


PART = np.array([[0.75, 0.1, -60.0], [-0.08, 0.8, 70.0], [-0.0001, 0.0002, 1.0]])
# CharucoDetector.detectBoard of cv2 5.1 on the photo of a part of the board.
PART_IDS = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23]
PART_CORNERS = [
    [108.141, 140.734], [184.694, 134.141], [263.120, 127.295], [343.052, 120.432],
    [424.568, 113.238], [115.536, 216.429], [191.218, 210.608], [267.670, 204.720],
    [346.169, 198.535], [426.177, 192.609], [123.233, 289.152], [196.995, 283.998],
    [272.402, 278.984], [349.284, 273.896], [427.498, 268.462], [130.229, 358.928],
    [202.793, 354.833], [276.794, 350.461], [352.018, 346.029], [429.164, 341.741],
]  # fmt: skip


def test_a_part_of_the_board_is_opencvs(board):
    image = photograph(board.draw((720, 520), margin=10), PART)
    corners, ids = board.detect(image)
    assert corners.dtype == np.float64 and ids.dtype == np.int64
    assert ids.tolist() == PART_IDS
    np.testing.assert_allclose(corners, PART_CORNERS, atol=0.02)
    truth = through(PART, board.points[:, :2] / 0.04 * 100 + 9.5)
    assert np.linalg.norm(corners - truth[ids], axis=1).max() < 0.3
    more, more_ids = board.detect(image, min_markers=1)
    assert set(PART_IDS) < set(more_ids)
    assert np.linalg.norm(more - truth[more_ids], axis=1).max() < 0.4


def test_recovering_markers(board):
    page = board.draw((720, 520), margin=10)
    # Marker 1 sits in column 3 of the first row. A wrong cell is more than is read by itself.
    left, top = (int(np.ceil(10 + 100 * i + 12.5 * 2)) for i in (3, 0))
    page[top : top + 12, left : left + 12] ^= 255
    image = photograph(page, np.array([[0.8, 0, 20], [0, 0.8, 20], [0, 0, 1.0]]))
    plain, recovered = board.detect(image), board.detect(image, recover_markers=True)
    # refineDetectedMarkers of cv2 5.1 brings back the same marker.
    assert sorted(set(range(24)) - set(plain[1])) == [2, 3]
    assert recovered[1].tolist() == list(range(24))
    truth = (board.points[:, :2] / 0.04 * 100 + 9.5) * 0.8 + 20
    assert np.linalg.norm(recovered[0] - truth, axis=1).max() < 0.3


def test_boards_calibrate_a_camera(board):
    """Photos of which none shows the whole board find the camera."""
    page = board.draw((1440, 1040), margin=20)
    to_metres = np.array([[0.0002, 0, -19.5 * 0.0002], [0, 0.0002, -19.5 * 0.0002], [0, 0, 1]])
    views, objects = [], []
    for i, (x, y) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1), (0, 0), (-1, 0), (1, 0)]):
        pose = np.eye(4)
        pose[:3, :3] = turn(0.45 * (-1) ** i, 0.4 * (-1) ** (i // 2), 0.3 * i)
        middle = pose[:3, :3] @ [0.14 + 0.04 * x, 0.1 + 0.032 * y, 0]
        pose[:3, 3] = [0.03 * x, 0.02 * y, 0.24] - middle
        corners, ids = board.detect(photograph(page, K @ pose[:3][:, [0, 1, 3]] @ to_metres))
        assert 8 <= len(ids) < 24
        views.append(corners)
        objects.append(board.points[ids])
    camera, _, _, error = calib.calibrate_camera(
        objects, views, SIZE, fix_k3=True, zero_tangential=True
    )
    assert error < 0.1
    np.testing.assert_allclose(camera, K, atol=1)


def test_board_arguments(board):
    make = objdetect.CharucoBoard
    for squares in ((1, 5), (15, 14), (2**32 - 1, 2**32 - 1)):
        with pytest.raises(ValueError, match="squares"):
            make(squares, 0.04, 0.03, "4x4_100")
    with pytest.raises(ValueError, match="marker_length"):
        make((7, 5), 0.04, 0.04, "4x4_100")
    with pytest.raises(ValueError, match="square_length"):
        make((7, 5), float("nan"), 0.03, "4x4_100")
    for size, margin in (((40, 40), 0), ((400, 400), 200), ((0, 10), 0)):
        with pytest.raises(ValueError, match="size"):
            board.draw(size, margin)
    with pytest.raises(ValueError, match="min_markers"):
        board.detect(np.zeros((9, 9), np.uint8), min_markers=3)
    corners, ids = board.detect(np.zeros((1, 1), np.uint8))
    assert corners.shape == (0, 2) and ids.shape == (0,)


# ── QR codes ─────────────────────────────────────────────────────────────────


def printed(side, modules):
    """The image of a code whose dark modules are given as packed bits."""
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(modules), np.uint8))[: side * side]
    code = np.pad(255 * (1 - bits.reshape(side, side)), 4, constant_values=255)
    return np.kron(code, np.ones((4, 4), np.uint8)).astype(np.uint8)


# From QRCodeEncoder of cv2 5.1: a code at level M, and a message split over two.
LINK = (
    "fe22bfc102d06ea82bb755c5dbaf0aec15b907faaafe01a500be103e14fa28ab85e57d97b61731b6bfe804aafa"
    "64f77167f1da90fa0077c63f89aaf05591abaabfadd60b7eebe41b04a5b9fef07f80"
)
SPLIT = (
    "fe2bfc10506ea8bb7415dba5aec13907faafe01400efae20eebef3a52be9bf3bb31f00434ffbbdf058a8bacfad"
    "d3a4aeacfb053a1fed2480",
    "fefbfc16d06e9cbb74b5dba8aec15107faafe01e00e6ff9ce8045bb97f035591365a007927f86d305e2aba7d1d"
    "d208aeb9ef05137fea6980",
)


def test_codes_of_opencv_are_read():
    (code,) = objdetect.read_qr_codes(printed(25, LINK))
    assert (code.text, code.data) == ("https://example.org", b"https://example.org")
    assert (code.version, code.error_correction, code.corrected) == (2, "M", 0)
    assert code.part is None
    np.testing.assert_allclose(code.corners, outline(16, 16, 100), atol=0.05)
    assert repr(code) == "QrCode('https://example.org', version 2)"

    parts = [objdetect.read_qr_codes(printed(21, half))[0] for half in SPLIT]
    assert "".join(p.text for p in parts) == "SPLIT OVER TWO CODES"
    assert [p.part[:2] for p in parts] == [(0, 2), (1, 2)]
    parity = np.bitwise_xor.reduce(np.frombuffer(b"SPLIT OVER TWO CODES", np.uint8))
    assert {p.part[2] for p in parts} == {parity}


def test_codes_of_a_photo():
    page = np.full((900, 1200), 255, np.uint8)
    contents = ["first", "https://example.org/a/much/longer/path?with=parameters", "0123456789" * 9]
    truth = []
    for i, (text, level) in enumerate(zip(contents, "HMQ")):
        code = objdetect.draw_qr_code(text, level, module_size=8, quiet_zone=0)
        side, x, y = len(code), 60 + 380 * i, 150 + 90 * i
        page[y : y + side, x : x + side] = np.rot90(code, i)
        truth.append(np.roll(through(TILT, outline(x, y, side)), i, axis=0))
    image = photograph(page, TILT)
    found = {code.text: code for code in objdetect.read_qr_codes(image)}
    assert set(found) == set(contents)
    for text, level, corners in zip(contents, "HMQ", truth):
        assert found[text].error_correction == level
        assert np.linalg.norm(found[text].corners - corners, axis=1).max() < 0.5
    assert objdetect.detect_qr_codes(image).shape == (3, 4, 2)


@pytest.mark.parametrize("data", ["日本語 naïve", b"\x00\xff\x10binary", "A", "7" * 7089])
def test_contents_come_back(data):
    image = objdetect.draw_qr_code(data, module_size=3)
    (code,) = objdetect.read_qr_codes(image)
    assert code.data == (data.encode() if isinstance(data, str) else data)
    if isinstance(data, str):
        assert code.text == data


def test_qr_options():
    modules = objdetect.draw_qr_code("x", version=3, module_size=1, quiet_zone=0)
    assert modules.shape == (29, 29) and set(np.unique(modules)) == {0, 255}
    # Two codes of one message with different masks have different modules and the same contents.
    images = [objdetect.draw_qr_code("mask", mask=m, module_size=4) for m in range(8)]
    assert len({image.tobytes() for image in images}) == 8
    assert {objdetect.read_qr_codes(image)[0].text for image in images} == {"mask"}


def test_damaged_codes():
    image = objdetect.draw_qr_code("damaged", "H", module_size=6)
    image[90:114, 90:114] = 255
    (code,) = objdetect.read_qr_codes(image)
    assert code.text == "damaged" and code.corrected > 0
    image[84:138, 84:138] = 0
    assert objdetect.read_qr_codes(image) == []
    (corners,) = objdetect.detect_qr_codes(image)
    np.testing.assert_allclose(corners, outline(24, 24, 126), atol=0.1)


def test_opencv_reads_the_codes(cv2):
    for text, level in (("https://example.org/retina", "L"), ("0123456789" * 20, "Q")):
        image = objdetect.draw_qr_code(text, level, module_size=6)
        assert cv2.QRCodeDetector().detectAndDecode(image)[0] == text


def test_qr_arguments():
    draw = objdetect.draw_qr_code
    with pytest.raises(TypeError, match="data"):
        draw(5)
    for wrong in (
        {"error_correction": "X"},
        {"module_size": 0},
        {"version": 41},
        {"version": 0},
        {"mask": 8},
    ):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            draw("x", **wrong)
    with pytest.raises(ValueError, match="fit"):
        draw("x" * 3000)
    with pytest.raises(ValueError, match="size"):
        draw("x", module_size=10**6)
    for empty in (np.zeros((1, 1), np.uint8), np.full((90, 80), 255, np.uint8)):
        assert objdetect.read_qr_codes(empty) == []
        assert objdetect.detect_qr_codes(empty).shape == (0, 4, 2)
    with pytest.raises(TypeError, match="image"):
        objdetect.read_qr_codes(np.zeros((9, 9)))


@pytest.mark.parametrize(
    ("text", "symbology"),
    [
        ("4006381333931", "EAN-13"),
        ("96385074", "EAN-8"),
        ("036000291452", "UPC-A"),
        ("RETINA 0.2/b", "Code 128"),
        ("PART-42", "Code 39"),
    ],
)
def test_barcodes_are_read_as_they_were_drawn(text, symbology):
    image = objdetect.draw_barcode(text, symbology, module_size=3, height=70)
    (code,) = objdetect.read_barcodes(image)
    assert (code.text, code.symbology, code.gs1) == (text, symbology, False)
    left, top = code.corners[0]
    right, bottom = code.corners[2]
    dark = np.flatnonzero((image == 0).any(axis=0))
    assert abs(left - dark[0]) < 3
    assert abs(right - dark[-1]) < 3
    assert 60 < bottom - top < 75
    # Upside down, the corners turn with the code.
    (turned,) = objdetect.read_barcodes(image[::-1, ::-1])
    assert turned.text == text
    assert turned.corners[0][0] > turned.corners[1][0]


def test_barcodes_match_opencv():
    cv2 = pytest.importorskip("cv2")
    # OpenCV 5 reads this size; it finds but does not decode most others.
    image = objdetect.draw_barcode("400638133393", "EAN-13", module_size=2, height=150)
    text, corners, _ = cv2.barcode.BarcodeDetector().detectAndDecode(image)
    (code,) = objdetect.read_barcodes(image)
    assert code.text == text == "4006381333931"
    assert corners.shape == (1, 4, 2)


def test_barcode_kinds_and_gs1():
    image = objdetect.draw_barcode("036000291452", "UPC-A", module_size=3)
    (code,) = objdetect.read_barcodes(image, symbologies=["EAN-13"])
    assert (code.text, code.symbology) == ("0036000291452", "EAN-13")
    assert objdetect.read_barcodes(image, symbologies=["Code 39"]) == []
    fields = "0104006381333931\x1d10AB"
    image = objdetect.draw_barcode(fields, "Code 128", module_size=3, gs1=True)
    (code,) = objdetect.read_barcodes(image)
    assert code.gs1
    assert code.text == fields


def test_code39_full_ascii():
    image = objdetect.draw_barcode("H+E+L+L+O", "Code 39", module_size=3)
    (code,) = objdetect.read_barcodes(image)
    assert code.text == "H+E+L+L+O"
    assert code.code39_full_ascii == "Hello"
    (ean,) = objdetect.read_barcodes(objdetect.draw_barcode("96385074", "EAN-8", 3))
    assert ean.code39_full_ascii is None


def test_barcode_arguments():
    draw = objdetect.draw_barcode
    with pytest.raises(ValueError, match="symbology"):
        draw("1", "EAN13")
    with pytest.raises(ValueError):
        draw("4006381333930", "EAN-13")  # wrong check digit
    with pytest.raises(ValueError):
        draw("abc", "EAN-13")
    with pytest.raises(ValueError, match="gs1"):
        draw("96385074", "EAN-8", gs1=True)
    for name in ("module_size", "height"):
        with pytest.raises(ValueError, match=name):
            draw("96385074", "EAN-8", **{name: 0})
        with pytest.raises((ValueError, MemoryError)):
            draw("96385074", "EAN-8", **{name: 2**62})
    with pytest.raises(ValueError, match="symbologies"):
        objdetect.read_barcodes(np.zeros((9, 9), np.uint8), symbologies=["QR"])
    with pytest.raises(TypeError, match="image"):
        objdetect.read_barcodes(np.zeros((9, 9)))
    with pytest.raises(ValueError, match="non-empty"):
        objdetect.read_barcodes(np.zeros((0, 5), np.uint8))
    assert objdetect.read_barcodes(np.full((80, 90), 255, np.uint8)) == []
