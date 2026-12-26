"""cv_native.features against OpenCV and SciPy, and its handling of bad input."""

from functools import partial

import numpy as np
import pytest
from cv_native import features, runtime


@pytest.fixture(scope="module")
def cv2():
    return pytest.importorskip("cv2")


@pytest.fixture(autouse=True)
def on_the_cpu():
    with runtime.use_device("cpu"):
        yield


def make_scene(height=400, width=500, seed=5):
    """Random rectangles on a gradient: many distinct corners at several sizes."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:height, :width]
    image = np.uint8(80 + 40 * np.sin(x / 60) + 40 * np.cos(y / 45))
    for _ in range(140):
        top, left = rng.integers(0, height), rng.integers(0, width)
        h, w = rng.integers(5, 40, 2)
        image[top : top + h, left : left + w] = rng.integers(0, 256)
    # A small blur, so that corners are not steps of one pixel.
    padded = np.pad(image.astype(np.float32), 1, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
    weights = np.outer([1, 4, 1], [1, 4, 1]) / 36
    return np.uint8((windows * weights).sum(axis=(2, 3)) + 0.5)


SCENE = make_scene()


# Keypoints


def test_keypoints_hold_arrays():
    xy = np.array([[1.5, 2], [3, 4], [5, 6]])
    points = features.KeyPoints(xy, size=np.array([7.0, 8, 9]), octave=np.int32([0, 1, 2]))
    assert np.array_equal(points.xy, xy) and points.xy.dtype == np.float64
    assert points.size.tolist() == [7, 8, 9]
    assert points.angle.tolist() == [-1, -1, -1]
    assert points.response.tolist() == [0, 0, 0]
    assert points.octave.tolist() == [0, 1, 2] and points.octave.dtype == np.int32
    assert points.class_id.tolist() == [-1, -1, -1]
    assert repr(points) == "KeyPoints(3 keypoints)"
    points.xy[0] = 99  # a copy
    assert points.xy[0].tolist() == [1.5, 2]


def test_keypoints_index_like_an_array():
    points = features.KeyPoints(np.arange(10.0).reshape(5, 2))
    assert (points[-1].x, points[np.int64(1)].y) == (8.0, 3.0)
    assert points[0] == points[0] and points[0] != points[1]
    for index in (slice(1, 4), slice(None, None, -2), [3, 3, 0], np.array([], np.int64)):
        assert np.array_equal(points[index].xy, points.xy[index])
    assert points[np.array(2)] == points[2] == points[np.uint8(2)]
    mask = points.xy[:, 0] > 3
    assert np.array_equal(points[mask].xy, points.xy[mask])
    assert [p.x for p in points] == [0, 2, 4, 6, 8]
    # A bool is a mask for NumPy, not the number 0 or 1.
    for bad in (True, np.False_, [[0, 1]], 10**30, -(10**30)):
        with pytest.raises(IndexError):
            points[bad]
    for bad in (5, -6, [7], "a", (0, 0), slice("a")):
        with pytest.raises((IndexError, TypeError)):
            points[bad]


def test_keypoints_check_their_columns():
    xy = np.zeros((3, 2))
    with pytest.raises(TypeError, match="^xy: expected dtype float64"):
        features.KeyPoints(xy.astype(np.float32))
    with pytest.raises(ValueError, match=r"^xy: expected shape \(N, 2\)"):
        features.KeyPoints(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="^size: expected 3 rows, one per item, got 2"):
        features.KeyPoints(xy, size=np.ones(2))
    with pytest.raises(TypeError, match="^octave: expected dtype int32"):
        features.KeyPoints(xy, octave=np.zeros(3))
    empty = features.KeyPoints(np.zeros((0, 2)))
    assert len(empty) == 0 and empty.xy.shape == (0, 2) and empty.size.shape == (0,)


# Detectors


@pytest.mark.parametrize("suppress", [False, True])
def test_fast_equals_opencv(cv2, suppress):
    got = features.fast_detect(SCENE, 25, suppress)
    want = cv2.FastFeatureDetector_create(25, suppress).detect(SCENE)
    assert len(got) > 100
    assert got.xy.tolist() == [list(k.pt) for k in want]
    assert got.response.tolist() == [k.response for k in want]


def test_harris_and_shi_tomasi_find_the_corners_of_a_box():
    image = np.zeros((60, 80), np.uint8)
    image[20:41, 30:61] = 200
    corners = np.array([[30, 20], [60, 20], [30, 40], [60, 40]])
    harris = features.harris_detect(image, 1e7)
    shi_tomasi = features.gftt_detect(image, max_corners=4, quality_level=0.5)
    for points in (harris, shi_tomasi):
        distance = np.abs(points.xy[:, None] - corners).max(axis=2)
        assert distance.min(axis=0).max() <= 1, "a corner is missing"
        assert distance.min(axis=1).max() <= 2, "a point is not at a corner"
    assert (harris.response >= 1e7).all()


def test_corners_of_a_checkerboard(cv2):
    # They lie between pixels, so four pixels have the same response.
    row, column = np.indices((64, 64)) // 16
    image = np.uint8((row + column) % 2 * 255)
    want = cv2.goodFeaturesToTrack(image, 100, 0.01, 5).reshape(-1, 2)
    assert len(want) == 9
    assert np.array_equal(features.gftt_detect(image, 100, 0.01, 5).xy, want)
    assert len(features.harris_detect(image, 1.0)) == 9


def test_gftt_mostly_agrees_with_opencv(cv2):
    # The window of the gradient matrix is a Gaussian here and a box in OpenCV.
    got = features.gftt_detect(SCENE, 100, 0.02, 8)
    want = cv2.goodFeaturesToTrack(SCENE, 100, 0.02, 8).reshape(-1, 2)
    assert len(got) == len(want) == 100
    assert np.all(np.diff(got.response) <= 0)
    spacing = np.linalg.norm(got.xy[:, None] - got.xy, axis=2) + 100 * np.eye(100)
    assert spacing.min() >= 8
    distance = np.linalg.norm(got.xy[:, None] - want, axis=2).min(axis=1)
    assert np.mean(distance <= 1) > 0.7


def test_orb_agrees_with_opencv(cv2):
    keypoints, descriptors = features.orb_detect_and_compute(SCENE, 1000)
    want, want_descriptors = cv2.ORB_create(1000).detectAndCompute(SCENE, None)
    where = {tuple(np.round((*k.pt, k.angle), 1)): i for i, k in enumerate(want)}
    rows = np.round(np.column_stack([keypoints.xy, keypoints.angle]), 1)
    common = [(i, where[tuple(row)]) for i, row in enumerate(rows) if tuple(row) in where]
    # Each level is resized a little differently, so only some points are the same ones.
    assert len(common) > 30
    i, j = np.array(common).T
    bits = np.unpackbits(descriptors[i] ^ want_descriptors[j], axis=1).sum(axis=1)
    assert np.median(bits) <= 6, "of 256 bits"


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_sift_agrees_with_opencv(cv2, device):
    if device == "gpu" and not runtime.gpu_available():
        pytest.skip("no GPU")
    with runtime.use_device(device):
        keypoints, descriptors = features.sift_detect_and_compute(SCENE, n_octaves=8)
    want, want_descriptors = cv2.SIFT_create(enable_precise_upscale=True).detectAndCompute(
        SCENE, None
    )
    assert abs(len(keypoints) - len(want)) <= 0.01 * len(want)

    def table(x, y, size, angle):  # one unit is the tolerance
        return np.column_stack([10 * x, 10 * y, 20 * np.log(size), angle])

    got = table(*keypoints.xy.T, keypoints.size, keypoints.angle)
    reference = table(*np.array([(*k.pt, k.size, k.angle) for k in want]).T)
    distance = np.array([np.abs(reference - row).max(axis=1) for row in got])
    nearest = distance.argmin(axis=1)
    same = distance.min(axis=1) < 1
    assert same.mean() > 0.97
    difference = descriptors[same] - want_descriptors[nearest[same]]
    # Descriptors have length 512.
    assert np.median(np.linalg.norm(difference, axis=1)) < 10


def test_sift_options():
    everything, _ = features.sift_detect_and_compute(SCENE)
    strongest, descriptors = features.sift_detect_and_compute(SCENE, 50)
    assert len(strongest) == len(descriptors) == 50
    assert strongest.response.min() >= np.sort(everything.response)[-60]
    assert len(features.sift_detect_and_compute(SCENE, upsample=False)[0]) < len(everything)


def test_root_sift_is_the_root_of_the_shares():
    _, plain = features.sift_detect_and_compute(SCENE)
    _, root = features.sift_detect_and_compute(SCENE, root=True)
    share = plain / plain.sum(axis=1, keepdims=True, dtype=np.float64)
    np.testing.assert_allclose(root, np.minimum(512 * np.sqrt(share), 255), atol=0.51)


def describe_brief(image):
    points = features.gftt_detect(image, 400, 0.005)
    return features.brief_compute(image, points)


DETECTORS = {
    "orb": (features.orb_detect_and_compute, 32, "hamming"),
    "sift": (features.sift_detect_and_compute, 128, "l2"),
    "akaze": (features.akaze_detect_and_compute, 61, "hamming"),
    "brief": (describe_brief, 32, "hamming"),
}


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("name", DETECTORS)
def test_descriptors_match_between_two_views(name, device):
    """Shift the image by (11, 7) and look the keypoints up again."""
    if device == "gpu" and not runtime.gpu_available():
        pytest.skip("no GPU")
    detect, width, norm = DETECTORS[name]
    with runtime.use_device(device):
        first, first_descriptors = detect(SCENE[:-7, :-11])
        second, second_descriptors = detect(SCENE[7:, 11:])
    assert first_descriptors.shape == (len(first), width) and first_descriptors.dtype == np.uint8
    pairs, _ = features.match_descriptors(
        first_descriptors, second_descriptors, norm, ratio=0.8, cross_check=True
    )
    shift = first[pairs[:, 0]].xy - second[pairs[:, 1]].xy
    right = np.abs(shift - [11, 7]).max(axis=1) < 2
    assert len(pairs) > 80 and np.mean(right) > 0.85


@pytest.mark.parametrize("name", ["orb", "sift", "akaze"])
def test_descriptors_turn_with_the_image(name):
    detect, _, norm = DETECTORS[name]
    first, first_descriptors = detect(SCENE)
    turned, turned_descriptors = detect(np.rot90(SCENE))
    pairs, _ = features.match_descriptors(
        first_descriptors, turned_descriptors, norm, ratio=0.8, cross_check=True
    )
    x, y = first[pairs[:, 0]].xy.T
    expected = np.column_stack([y, SCENE.shape[1] - 1 - x])
    right = (
        np.abs(turned[pairs[:, 1]].xy - expected).max(axis=1) < 5
    )  # pixels of coarse levels are large
    assert len(pairs) > 80 and np.mean(right) > 0.85


def test_orb_spreads_keypoints_when_asked():
    # One corner of the image has far more contrast than the rest.
    rng = np.random.default_rng(4)
    blocks = np.kron(rng.integers(0, 2, (30, 40)), np.ones((8, 8), int))
    image = np.uint8(120 + 14 * blocks)
    image[:80, :80] = 255 * blocks[:80, :80]

    def outside(**options):
        keypoints, descriptors = features.orb_detect_and_compute(image, 200, **options)
        assert descriptors.shape == (len(keypoints), 32) and len(keypoints) <= 200
        return np.mean((keypoints.xy > 90).any(axis=1))

    assert outside() < 0.1
    assert outside(even_spread=7) > 0.6


def test_orb_shares_keypoints_between_levels_like_opencv(cv2):
    blocks = np.random.default_rng(0).integers(0, 256, (240, 320), np.uint8)
    image = cv2.GaussianBlur(cv2.resize(blocks, (960, 720)), (0, 0), 1.5)
    octaves = features.orb_detect_and_compute(image, 1000)[0].octave
    want = [k.octave for k in cv2.ORB_create(1000).detect(image)]
    assert np.array_equal(np.bincount(octaves), np.bincount(want))


def test_orb_keeps_at_most_n_features():
    keypoints, _ = features.orb_detect_and_compute(SCENE, 60)
    assert 0 < len(keypoints) <= 60


def test_flat_images_have_no_features():
    flat = np.full((80, 90), 7, np.uint8)
    assert len(features.fast_detect(flat)) == 0
    assert len(features.gftt_detect(flat)) == 0
    for detect, width, _ in DETECTORS.values():
        keypoints, descriptors = detect(flat)
        assert len(keypoints) == 0 and descriptors.shape == (0, width)


def test_lbd_tells_lines_apart():
    segments = np.float32([[20, 30, 90, 60], [200, 50, 210, 150], [300, 300, 400, 310]])
    first = features.lbd_compute(SCENE, segments)
    second = features.lbd_compute(SCENE[7:, 11:], segments - np.float32([11, 7, 11, 7]))
    pairs, _ = features.match_descriptors(first, second)
    assert pairs.tolist() == [[0, 0], [1, 1], [2, 2]]
    assert features.lbd_compute(SCENE, np.zeros((0, 4), np.float32)).shape == (0, 32)
    swapped = features.lbd_compute(SCENE, segments[:, [2, 3, 0, 1]])
    assert np.array_equal(swapped, first)


# Matching


def random_descriptors(count, seed):
    return np.random.default_rng(seed).integers(0, 256, (count, 32), np.uint8)


QUERY, TRAIN = random_descriptors(200, 1), random_descriptors(300, 2)


@pytest.mark.parametrize("cross_check", [False, True])
@pytest.mark.parametrize("norm", ["hamming", "l2"])
def test_matching_equals_opencv(cv2, norm, cross_check):
    code = cv2.NORM_HAMMING if norm == "hamming" else cv2.NORM_L2
    want = cv2.BFMatcher(code, cross_check).match(QUERY, TRAIN)
    pairs, distances = features.match_descriptors(QUERY, TRAIN, norm, cross_check=cross_check)
    assert pairs.dtype == np.int64 and distances.dtype == np.float32
    assert pairs.tolist() == [[m.queryIdx, m.trainIdx] for m in want]
    np.testing.assert_allclose(distances, [m.distance for m in want], rtol=1e-6)


def test_knn_match_equals_opencv(cv2):
    want = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(QUERY, TRAIN, 3)
    indices, distances = features.knn_match(QUERY, TRAIN, 3)
    assert np.array_equal(distances, [[m.distance for m in row] for row in want])
    assert np.array_equal(indices, [[m.trainIdx for m in row] for row in want])


def test_ratio_test_follows_from_the_two_nearest():
    indices, distances = features.knn_match(QUERY, TRAIN, 2)
    keep = distances[:, 0] <= 0.9 * distances[:, 1]
    assert 0 < keep.sum() < len(keep)
    pairs, _ = features.match_descriptors(QUERY, TRAIN, ratio=0.9)
    assert pairs.tolist() == np.column_stack([np.flatnonzero(keep), indices[keep, 0]]).tolist()


def test_flann_finds_slightly_changed_descriptors():
    train = random_descriptors(2000, 3)
    query = train[::4].copy()
    query[:, 5] ^= 0b101
    pairs, distances = features.flann_match(query, train)
    assert np.mean(pairs[:, 1] == 4 * pairs[:, 0]) > 0.85
    assert np.median(distances) == 2


def test_flann_finds_every_exact_copy():
    train = random_descriptors(2000, 0)
    pairs, distances = features.flann_match(train, train)
    assert np.array_equal(pairs[:, 0], pairs[:, 1]) and distances.max() == 0


def test_empty_descriptor_sets():
    none = np.zeros((0, 32), np.uint8)
    for match in (features.match_descriptors, features.flann_match):
        for query, train in ((none, TRAIN), (QUERY, none), (none, none)):
            pairs, distances = match(query, train)
            assert pairs.shape == (0, 2) and distances.shape == (0,)
    assert features.knn_match(none, TRAIN, 2)[0].shape == (0, 2)


@pytest.mark.parametrize("shape", [(6, 6), (5, 9), (9, 5), (1, 1), (0, 0)])
def test_linear_assignment_is_optimal(shape):
    optimize = pytest.importorskip("scipy.optimize")
    cost = np.random.default_rng(4).normal(size=shape)
    pairs = features.linear_assignment(cost)
    rows, columns = optimize.linear_sum_assignment(cost)
    assert np.array_equal(pairs, np.column_stack([rows, columns]))


@pytest.mark.parametrize("scale", [1e-200, 1e-10, 1e12])
def test_linear_assignment_does_not_depend_on_the_scale(scale):
    cost = np.random.default_rng(5).random((7, 9))
    want = features.linear_assignment(cost)
    assert np.array_equal(features.linear_assignment(cost * scale), want)


# Layouts and bad input

POINTS = features.KeyPoints(np.array([[50.0, 40], [70, 80]]))
SEGMENTS = np.float32([[10, 10, 50, 40]])
IMAGE_CALLS = {
    "akaze_detect_and_compute": lambda f, i: f(i)[1],
    "brief_compute": lambda f, i: f(i, POINTS)[1],
    "fast_detect": lambda f, i: f(i).xy,
    "gftt_detect": lambda f, i: f(i).xy,
    "harris_detect": lambda f, i: f(i, 1e6).xy,
    "lbd_compute": lambda f, i: f(i, SEGMENTS),
    "orb_detect_and_compute": lambda f, i: f(i)[1],
    "sift_detect_and_compute": lambda f, i: f(i)[1],
}


@pytest.mark.parametrize("name", IMAGE_CALLS)
def test_image_arguments(name):
    call = partial(IMAGE_CALLS[name], getattr(features, name))
    image = SCENE[:120, :160]
    want = call(image)
    assert len(want) > 0
    assert np.array_equal(call(np.asfortranarray(image)), want)
    assert np.array_equal(call(image[..., None]), want)
    with pytest.raises(TypeError, match="^image: expected dtype uint8"):
        call(image.astype(np.float32))
    with pytest.raises(ValueError, match="^image: expected shape"):
        call(np.zeros((5, 5, 3), np.uint8))
    with pytest.raises(ValueError, match="^image: expected a non-empty image"):
        call(np.zeros((0, 5), np.uint8))
    for side in (1, 2, 7, 16):  # too small for most detectors, but not an error
        call(image[:side, :side])


FLAT = np.zeros((40, 40), np.uint8)
NAN = float("nan")
BAD_ARGUMENTS = [
    ("harris_detect", (FLAT, 1.0, 4), "block_size: expected an odd number"),
    ("harris_detect", (FLAT, 1.0, 3, 4), "ksize: expected 3, 5 or 7"),
    ("harris_detect", (FLAT, NAN), "threshold: "),
    ("gftt_detect", (FLAT, 10, 0.0), "quality_level: "),
    ("gftt_detect", (FLAT, 10, 0.1, -1), "min_distance: "),
    ("orb_detect_and_compute", (FLAT, 500, 1.0), "scale_factor: expected 1.2 to 2, got 1"),
    ("orb_detect_and_compute", (FLAT, 500, 1.2, 0), "n_levels: "),
    ("sift_detect_and_compute", (FLAT, 0, 0), "n_layers: "),
    ("sift_detect_and_compute", (FLAT, 0, 3, 0.04, 10, NAN), "sigma: "),
    ("sift_detect_and_compute", (FLAT, 0, 3, 0.04, 10, 1.6, 0), "n_octaves: "),
    ("akaze_detect_and_compute", (FLAT, 0.0), "threshold: "),
    ("akaze_detect_and_compute", (FLAT, 0.1, 4, 4, "pm"), "diffusivity: expected one of"),
    ("brief_compute", (FLAT, POINTS, 20), "n_bytes: expected 16, 32 or 64, got 20"),
    ("lbd_compute", (FLAT, SEGMENTS, 9), "bandwidth: "),
    ("lbd_compute", (FLAT, SEGMENTS[:, :3]), r"segments: expected shape \(N, 4\)"),
    ("match_descriptors", (QUERY, TRAIN[:, :31]), r"train: expected shape \(M, 32\)"),
    ("match_descriptors", (QUERY, TRAIN, "l1"), "norm: expected one of 'hamming', 'l2'"),
    ("match_descriptors", (QUERY, TRAIN, "l2", 0.0), "ratio: "),
    ("match_descriptors", (QUERY[:, :0], TRAIN[:, :0]), "query: expected descriptors"),
    ("knn_match", (QUERY, TRAIN, 0), "k: expected 1 to 300"),
    ("knn_match", (QUERY, TRAIN, 301), "k: expected 1 to 300"),
    ("flann_match", (QUERY, TRAIN, 1.5), "ratio: "),
    ("linear_assignment", (np.array([[1.0, NAN]]),), "cost: expected finite values"),
]


@pytest.mark.parametrize("name, arguments, message", BAD_ARGUMENTS)
def test_bad_arguments(name, arguments, message):
    with pytest.raises(ValueError, match=f"^{message}"):
        getattr(features, name)(*arguments)


def test_segments_and_keypoints_outside_the_image():
    far = np.float32([[-1e9, 5, 1e9, 5], [np.nan, 0, 5, 5], [3, 3, 3, 3]])
    assert features.lbd_compute(SCENE, far).shape == (3, 32)
    points = features.KeyPoints(np.array([[-1e9, 5], [np.nan, 50], [np.inf, 1], [60, 60]]))
    kept, descriptors = features.brief_compute(SCENE, points)
    assert kept.xy.tolist() == [[60, 60]] and descriptors.shape == (1, 32)
