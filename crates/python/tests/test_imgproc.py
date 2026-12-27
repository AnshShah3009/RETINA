"""cv_native.imgproc against OpenCV, and its handling of bad input.

The docstring examples hold the stored literals; `test_package.py` runs them.
"""

from functools import partial

import numpy as np
import pytest
from cv_native import imgproc, runtime

BORDERS = {"constant": 0, "replicate": 1, "reflect": 2, "wrap": 3, "reflect101": 4}
INTERPOLATIONS = {"nearest": 0, "linear": 1, "cubic": 2, "lanczos4": 4}


@pytest.fixture(scope="module")
def cv2():
    cv2 = pytest.importorskip("cv2")
    # IPP rounds some results differently; OpenCV's own code is the reference.
    if hasattr(cv2, "ipp"):
        cv2.ipp.setUseIPP(False)
    return cv2


def make_image(height=97, width=131, seed=3):
    """A smooth random image with two flat shapes, so it has edges and texture."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:height, :width]
    waves = sum(
        np.sin(x * rng.uniform(0.05, 0.6) + y * rng.uniform(-0.6, 0.6) + rng.uniform(0, 6))
        for _ in range(6)
    )
    image = np.uint8(127 + 20 * waves)
    image[20:45, 15:50] = 250
    image[(x - 90) ** 2 + (y - 60) ** 2 < 400] = 5
    return image


GRAY = make_image()
RGB = np.stack([GRAY, GRAY[::-1], GRAY[:, ::-1]], axis=-1)
MASK = np.uint8(GRAY > 140) * 255
EDGES = np.zeros((100, 100), np.uint8)
EDGES[:, 50] = 255
EDGES[np.arange(20, 80), np.arange(20, 80)] = 255


def off_by(got, want, most=0, share=1.0):
    """Assert equal shape and dtype, no difference above `most`, and at most `share` of
    the values different at all."""
    assert got.shape == want.shape and got.dtype == want.dtype
    difference = np.abs(got.astype(np.float64) - want.astype(np.float64))
    assert difference.max() <= most
    assert np.mean(difference > 0) <= share


# 16-bit, float and colour images

DEEP = {
    "uint16": np.uint16(GRAY) * 256 + GRAY[::-1],
    "float32": np.float32(GRAY) / 4 - 30 + np.float32(GRAY[::-1]) / 1024,
    "uint8 colour": RGB,
    "uint16 colour": np.uint16(RGB) * 256 + RGB[::-1],
    "float32 colour": np.float32(RGB) / 4 - 30,
}


@pytest.mark.parametrize("kind", DEEP)
def test_deep_and_colour_images_match_opencv(cv2, kind):
    image = DEEP[kind]
    limit = 20.5 if image.dtype == np.float32 else 100 * np.iinfo(image.dtype).max // 255
    # A float result may differ by a millionth of the range, an integer by its rounding.
    near = {"most": 1e-4 if image.dtype == np.float32 else 1}
    # OpenCV's Gaussian of integers has rounded weights; ours is the closer one.
    blurred = {"most": 1e-4 if image.dtype == np.float32 else 2}
    kernel = np.float32([[0.1, -0.3, 0.2], [0.5, 0.4, -0.7], [1.1, 0.2, -0.4]])
    cross = imgproc.structuring_element("cross", (5, 3))

    off_by(imgproc.blur(image, (5, 3)), cv2.blur(image, (5, 3)), **near)
    want = cv2.GaussianBlur(image, (7, 7), 1.5)
    off_by(imgproc.gaussian_blur(image, (7, 7), 1.5), want, **blurred)
    if image.dtype != np.uint8:
        want = cv2.GaussianBlur(image, (0, 0), 1.5, sigmaY=0.7)
        off_by(imgproc.gaussian_blur(image, (0, 0), 1.5, 0.7), want, **blurred)
    off_by(imgproc.filter2d(image, kernel), cv2.filter2D(image, -1, kernel), **near)
    want = cv2.sepFilter2D(image, -1, kernel[0], kernel[1])
    off_by(imgproc.sep_filter2d(image, kernel[0], kernel[1]), want, **near)
    want = cv2.Sobel(image, -1, 0, 1, ksize=5, scale=0.1)
    off_by(imgproc.sobel(image, 0, 1, 5, 0.1), want, **near)
    off_by(imgproc.scharr(image, 1, 0, 0.1), cv2.Scharr(image, -1, 1, 0, scale=0.1), **near)
    off_by(imgproc.laplacian(image), cv2.Laplacian(image, -1), **near)
    off_by(imgproc.median_blur(image, 5), cv2.medianBlur(image, 5))
    off_by(imgproc.erode(image, cross), cv2.erode(image, cross))
    off_by(imgproc.dilate(image, cross), cv2.dilate(image, cross))
    want = cv2.morphologyEx(image, cv2.MORPH_GRADIENT, cross)
    off_by(imgproc.morphology_ex(image, "gradient", cross), want)
    off_by(imgproc.pyr_down(image), cv2.pyrDown(image), **near)
    off_by(imgproc.pyr_up(image), cv2.pyrUp(image), **near)
    want = cv2.threshold(image, limit, 2 * limit, cv2.THRESH_BINARY)[1]
    off_by(imgproc.threshold(image, limit, 2 * limit), want)

    matrix = np.float64([[0.75, 0.25, 3.5], [-0.125, 1.25, 2.25]])
    for name in ("nearest", "linear", "cubic"):
        flag = INTERPOLATIONS[name]
        want = cv2.resize(image, (90, 120), interpolation=flag)
        # OpenCV rounds positions to float32, which shows where neighbours differ much.
        shift = {"most": 1e-3 if image.dtype == np.float32 else 1}
        off_by(imgproc.resize(image, (90, 120), name), want, **shift)
        shift = {"most": 0.01 if image.dtype == np.float32 else 1 if limit < 256 else 30}
        if name != "nearest":  # it takes the other pixel at a half
            want = cv2.warpAffine(
                image, matrix, (100, 90), flags=flag, borderValue=(float(limit),) * 4
            )
            got = imgproc.warp_affine(image, matrix, (100, 90), name, border_value=limit)
            off_by(got, want, **shift)


def test_values_must_fit_the_image():
    for value in (-1, 0.5, 256, np.nan):
        with pytest.raises(ValueError, match="^border_value: expected a whole number from 0"):
            imgproc.blur(GRAY, (3, 3), "constant", value)
    with pytest.raises(ValueError, match="^thresh: expected a whole number from 0 to 65535"):
        imgproc.threshold(DEEP["uint16"], 65536)
    got = imgproc.blur(np.zeros((1, 1), np.float32), (3, 3), "constant", -0.5)
    assert got[0, 0] == pytest.approx(-0.5 * 8 / 9)


def test_median_blur_arguments():
    for size in (0, 4):
        with pytest.raises(ValueError):
            imgproc.median_blur(GRAY, size)
    with pytest.raises(TypeError, match="^image: .* got dtype int16"):
        imgproc.median_blur(np.int16(GRAY), 3)


# Filters


@pytest.mark.parametrize("border", BORDERS)
def test_filters_match_opencv_at_every_border(cv2, border):
    # cv2.blur and others refuse "wrap", so OpenCV filters an image with the border added.
    padded = cv2.copyMakeBorder(GRAY, 8, 8, 8, 8, BORDERS[border], value=7)

    def same(got, want, **tolerance):
        off_by(got, want[8:-8, 8:-8], **tolerance)

    options = {"border": border, "border_value": 7}
    kernel = np.outer([1, 2, 3], [1, 0, 2, 5, 1]).astype(np.float32) / 54
    row, column = kernel[1] / kernel[1].sum(), kernel[:, 3] / kernel[:, 3].sum()

    same(imgproc.blur(GRAY, (5, 5), **options), cv2.blur(padded, (5, 5)))
    same(imgproc.blur(GRAY, (3, 7), **options), cv2.blur(padded, (3, 7)))
    same(
        imgproc.filter2d(GRAY, kernel, **options),
        cv2.filter2D(padded, -1, kernel),
        most=1,
        share=0.02,
    )
    same(
        imgproc.sep_filter2d(GRAY, row, column, **options),
        cv2.sepFilter2D(padded, -1, row, column),
        most=1,
        share=0.02,
    )
    # OpenCV computes this one in fixed point.
    same(
        imgproc.gaussian_blur(GRAY, (5, 3), 1.2, 0.8, **options),
        cv2.GaussianBlur(padded, (5, 3), 1.2, sigmaY=0.8),
        most=1,
        share=0.1,
    )
    same(
        imgproc.gaussian_blur(GRAY, (0, 0), 1.5, **options),
        cv2.GaussianBlur(padded, (9, 9), 1.5),
        most=1,
        share=0.1,
    )
    same(imgproc.sobel(GRAY, 1, 0, **options), cv2.Sobel(padded, -1, 1, 0))
    same(
        imgproc.sobel(GRAY, 1, 1, 5, 0.1, 128, **options),
        cv2.Sobel(padded, -1, 1, 1, ksize=5, scale=0.1, delta=128),
        most=1,
        share=0.02,
    )
    same(
        imgproc.scharr(GRAY, 0, 1, 0.1, 100, **options),
        cv2.Scharr(padded, -1, 0, 1, scale=0.1, delta=100),
        most=1,
        share=0.02,
    )
    same(imgproc.laplacian(GRAY, **options), cv2.Laplacian(padded, -1))


@pytest.mark.parametrize("d", [0, 3, 5, 9])
def test_bilateral_filter(cv2, d):
    off_by(imgproc.bilateral_filter(GRAY, d, 30, 2), cv2.bilateralFilter(GRAY, d, 30, 2))


@pytest.mark.parametrize("l2", [False, True])
def test_canny(cv2, l2):
    got = imgproc.canny(GRAY, 60, 150, l2_gradient=l2)
    off_by(got, cv2.Canny(GRAY, 60, 150, L2gradient=l2))
    assert 0 < np.count_nonzero(got) < got.size / 2


@pytest.mark.parametrize("ksize", [(3, 3), (5, 3), (7, 7), (4, 4), (1, 5), (6, 3)])
def test_erosion_and_dilation(cv2, ksize):
    for shape, code in {"rect": cv2.MORPH_RECT, "cross": cv2.MORPH_CROSS}.items():
        kernel = imgproc.structuring_element(shape, ksize)
        off_by(kernel, cv2.getStructuringElement(code, ksize))
        off_by(imgproc.erode(GRAY, kernel, 2), cv2.erode(GRAY, kernel, iterations=2))
        off_by(imgproc.dilate(GRAY, kernel), cv2.dilate(GRAY, kernel))


def test_structuring_elements_of_all_sizes(cv2):
    codes = {"rect": cv2.MORPH_RECT, "cross": cv2.MORPH_CROSS, "ellipse": cv2.MORPH_ELLIPSE}
    for shape, code in codes.items():
        for ksize in np.ndindex(15, 15):
            ksize = (ksize[0] + 1, ksize[1] + 1)
            want = cv2.getStructuringElement(code, ksize)
            assert np.array_equal(imgproc.structuring_element(shape, ksize), want), (shape, ksize)


@pytest.mark.parametrize("size", [51, 101, 255, 401])
def test_blur_with_a_large_box(cv2, size):
    # The window sums are integers: both round the exact mean.
    assert np.array_equal(imgproc.blur(GRAY, (size, size)), cv2.blur(GRAY, (size, size)))


def test_nearest_resize_picks_the_columns_of_opencv(cv2):
    for w in range(1, 60):
        row = np.arange(w, dtype=np.uint8)[None]
        for new in [*range(1, 100), 640, 1000]:
            want = cv2.resize(row, (new, 1), interpolation=cv2.INTER_NEAREST)
            assert np.array_equal(imgproc.resize(row, (new, 1), "nearest"), want), (w, new)


def test_morphology_ex(cv2):
    codes = {
        "open": cv2.MORPH_OPEN,
        "close": cv2.MORPH_CLOSE,
        "gradient": cv2.MORPH_GRADIENT,
        "tophat": cv2.MORPH_TOPHAT,
        "blackhat": cv2.MORPH_BLACKHAT,
    }
    ones = np.ones((3, 3), np.uint8)
    for op, code in codes.items():
        want = cv2.morphologyEx(GRAY, code, ones, iterations=2)
        off_by(imgproc.morphology_ex(GRAY, op, iterations=2), want)


def test_skeletonize_keeps_shapes_connected():
    lines = imgproc.skeletonize(MASK)
    assert set(np.unique(lines)) == {0, 255}
    assert not np.any(lines[MASK == 0]), "a line leaves its shape"
    assert np.count_nonzero(lines) < np.count_nonzero(MASK) / 2
    shapes = len(imgproc.connected_components(MASK)[1])
    assert len(imgproc.connected_components(lines)[1]) == shapes


# Geometric transforms


@pytest.mark.parametrize("size", [(60, 40), (262, 194), (200, 60), (131, 97), (1, 1)])
def test_resize(cv2, size):
    for name, code in INTERPOLATIONS.items():
        off_by(
            imgproc.resize(GRAY, size, name),
            cv2.resize(GRAY, size, interpolation=code),
            most=0 if name == "nearest" else 1,
            share=0.15,
        )
    off_by(imgproc.resize(RGB, size), cv2.resize(RGB, size), most=1, share=0.15)


def test_resize_area(cv2):
    for image in (GRAY, RGB):
        for size in ((60, 40), (40, 90), (262, 194)):
            want = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            off_by(imgproc.resize(image, size, "area"), want, most=1, share=0.02)


@pytest.mark.parametrize("name", INTERPOLATIONS)
def test_warps(cv2, name):
    code = INTERPOLATIONS[name]
    # OpenCV 4 rounds every position to 1/32 pixel, OpenCV 5 only for Lanczos.
    tolerance = {"most": 1, "share": 0.001}
    if cv2.__version__.startswith("4"):
        tolerance = {"most": 30, "share": 0.25}
    elif name == "lanczos4":
        tolerance = {"most": 6, "share": 0.2}
    elif name == "nearest":  # near a tie, rounding errors decide between two pixels
        tolerance = {"most": 255, "share": 0.001}
    affine = imgproc.rotation_matrix_2d((60, 40), 25, 1.1)
    np.testing.assert_allclose(affine, cv2.getRotationMatrix2D((60, 40), 25, 1.1), atol=1e-12)
    for border, border_code in BORDERS.items():
        off_by(
            imgproc.warp_affine(GRAY, affine, (140, 90), name, border, 9),
            cv2.warpAffine(
                GRAY, affine, (140, 90), flags=code, borderMode=border_code, borderValue=9
            ),
            **tolerance,
        )
    if name != "nearest":  # ties between two pixels fall either way
        homography = np.array([[1.1, 0.1, 3], [0.05, 0.9, -4], [1e-4, 2e-4, 1]])
        off_by(
            imgproc.warp_perspective(GRAY, homography, (140, 90), name),
            cv2.warpPerspective(GRAY, homography, (140, 90), flags=code),
            **tolerance,
        )
    y, x = np.mgrid[:80, :100].astype(np.float32)
    map_x, map_y = x * 1.2 + np.sin(y / 9) * 3, y * 1.1 - 2
    off_by(
        imgproc.remap(GRAY, map_x, map_y, name),
        cv2.remap(GRAY, map_x, map_y, code),
        **tolerance,
    )


def test_remap_outside_and_nan():
    x = np.array([[0, -50, 1e30, np.inf, np.nan]], np.float32)
    got = imgproc.remap(GRAY, x, np.zeros_like(x), "nearest", "constant", 33)
    assert got[0, :4].tolist() == [GRAY[0, 0], 33, 33, 33]


@pytest.mark.parametrize("shape", [(97, 131), (96, 130), (1, 1), (2, 9)])
def test_pyramids(cv2, shape):
    image = GRAY[: shape[0], : shape[1]]
    off_by(imgproc.pyr_down(image), cv2.pyrDown(image))
    off_by(imgproc.pyr_up(image), cv2.pyrUp(image))


# Intensity


def test_thresholds(cv2):
    kinds = ["binary", "binary_inv", "trunc", "tozero", "tozero_inv"]
    for code, kind in enumerate(kinds):
        off_by(imgproc.threshold(GRAY, 100, 200, kind), cv2.threshold(GRAY, 100, 200, code)[1])
        got_level, got = imgproc.threshold_otsu(GRAY, 200, kind)
        level, want = cv2.threshold(GRAY, 0, 200, code | cv2.THRESH_OTSU)
        assert got_level == level
        off_by(got, want)
    for method_code, method in enumerate(["mean", "gaussian"]):
        for code, kind in enumerate(kinds[:2]):
            off_by(
                imgproc.adaptive_threshold(GRAY, 200, method, kind, 11, 2),
                cv2.adaptiveThreshold(GRAY, 200, method_code, code, 11, 2),
            )


@pytest.mark.parametrize("method", ["sauvola", "niblack"])
def test_local_threshold_follows_its_formula(method):
    size, k, r = 9, 0.3, 128.0
    windows = np.lib.stride_tricks.sliding_window_view(GRAY.astype(np.float64), (size, size))
    mean, std = windows.mean(axis=(2, 3)), windows.std(axis=(2, 3))
    level = mean * (1 + k * (std / r - 1)) if method == "sauvola" else mean + k * std
    inner = GRAY[4:-4, 4:-4]
    clear = np.abs(inner - level) > 0.01  # leave rounding aside
    got = imgproc.local_threshold(GRAY, method, size, k, r, 255)[4:-4, 4:-4]
    assert np.array_equal(got[clear], (np.uint8(inner > level) * 255)[clear])


def test_histograms(cv2):
    counts = imgproc.histogram(GRAY)
    assert counts.dtype == np.uint32
    assert np.array_equal(counts, np.bincount(GRAY.ravel(), minlength=256))
    off_by(imgproc.equalize_hist(GRAY), cv2.equalizeHist(GRAY))
    for clip, grid in ((2.0, (8, 8)), (40.0, (3, 5))):
        off_by(imgproc.clahe(GRAY, clip, grid), cv2.createCLAHE(clip, grid).apply(GRAY))


def test_cvt_color(cv2):
    off_by(imgproc.cvt_color(RGB, "rgb2gray"), cv2.cvtColor(RGB, cv2.COLOR_RGB2GRAY))
    off_by(imgproc.cvt_color(RGB, "bgr2gray"), cv2.cvtColor(RGB, cv2.COLOR_BGR2GRAY))
    off_by(imgproc.cvt_color(GRAY, "gray2rgb"), cv2.cvtColor(GRAY, cv2.COLOR_GRAY2RGB))


def test_match_template(cv2):
    template = GRAY[20:33, 40:57]
    methods = ["sqdiff", "sqdiff_normed", "ccorr", "ccorr_normed", "ccoeff", "ccoeff_normed"]
    for code, method in enumerate(methods):
        got = imgproc.match_template(GRAY, template, method)
        want = cv2.matchTemplate(GRAY, template, code)
        assert got.dtype == np.float32
        np.testing.assert_allclose(got, want, atol=2e-4 * np.abs(want).max())
    best = np.unravel_index(imgproc.match_template(GRAY, template).argmax(), got.shape)
    assert best == (20, 40)


# Shapes


@pytest.mark.parametrize("method", ["none", "simple"])
def test_find_contours(cv2, method):
    for code, mode in enumerate(["external", "list", "ccomp", "tree"]):
        contours, hierarchy = imgproc.find_contours(MASK, mode, method)
        want, want_hierarchy = cv2.findContours(MASK, code, 1 if method == "none" else 2)
        assert len(contours) == len(want) > 3
        for got_contour, want_contour in zip(contours, want, strict=True):
            assert np.array_equal(got_contour, want_contour.reshape(-1, 2))
        assert np.array_equal(hierarchy, want_hierarchy.reshape(-1, 4))


def test_contour_measures(cv2):
    contours, _ = cv2.findContours(MASK, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c.reshape(-1, 2) for c in contours]
    big = max(contours, key=len)
    for contour in (big, *contours[:5]):
        assert imgproc.contour_area(contour) == cv2.contourArea(contour)
        for closed in (True, False):
            want = cv2.arcLength(contour, closed)
            assert imgproc.arc_length(contour, closed) == pytest.approx(want, rel=1e-6)
        assert imgproc.bounding_rect(contour) == tuple(cv2.boundingRect(contour))
        assert imgproc.is_contour_convex(contour) == cv2.isContourConvex(contour)
        moments = cv2.moments(contour)
        for key, value in imgproc.moments(contour).items():
            assert value == pytest.approx(moments[key], rel=1e-9, abs=1e-3), key

    def as_set(points):
        return {tuple(p) for p in points.reshape(-1, 2).tolist()}

    assert as_set(imgproc.convex_hull(big)) == as_set(cv2.convexHull(big))
    for closed in (True, False):
        got = imgproc.approx_poly_dp(big, 3.0, closed)
        assert as_set(got) == as_set(cv2.approxPolyDP(big, 3.0, closed))
        assert len(got) < len(big)


def test_rotated_boxes(cv2):
    def corners(rect):
        points = cv2.boxPoints(rect)
        return points[np.lexsort(np.round(points, 2).T)]

    contours, _ = imgproc.find_contours(MASK)
    for contour in sorted(contours, key=len)[-3:]:
        got, want = corners(imgproc.min_area_rect(contour)), corners(cv2.minAreaRect(contour))
        np.testing.assert_allclose(got, want, atol=0.01)

    # Both fit a noise-free ellipse exactly.
    t = np.linspace(0, 5, 30)
    c, s = np.cos(0.4), np.sin(0.4)
    x, y = 30 * np.cos(t), 15 * np.sin(t)
    points = np.stack([50 + c * x - s * y, 40 + s * x + c * y], axis=1)
    got, want = corners(imgproc.fit_ellipse(points)), corners(cv2.fitEllipse(np.float32(points)))
    np.testing.assert_allclose(got, want, atol=0.05)
    with pytest.raises(RuntimeError, match="no ellipse fits"):
        imgproc.fit_ellipse(np.stack([t, t], axis=1))


@pytest.mark.parametrize("connectivity", [4, 8])
def test_connected_components(cv2, connectivity):
    labels, stats, centroids = imgproc.connected_components(MASK, connectivity)
    # OpenCV's faster algorithms number the shapes in another order.
    _, want_labels, want_stats, want_centroids = cv2.connectedComponentsWithStatsWithAlgorithm(
        MASK, connectivity, cv2.CV_32S, cv2.CCL_WU
    )
    off_by(labels, want_labels)
    off_by(stats, want_stats)
    np.testing.assert_allclose(centroids, want_centroids)


def test_connected_components_of_uniform_images():
    labels, stats, centroids = imgproc.connected_components(np.zeros((3, 4), np.uint8))
    assert not labels.any()
    assert stats.tolist() == [[0, 0, 4, 3, 12]] and centroids.tolist() == [[1.5, 1.0]]
    labels, stats, centroids = imgproc.connected_components(np.ones((3, 4), np.uint8))
    assert stats.tolist() == [[0, 0, 0, 0, 0], [0, 0, 4, 3, 12]]
    assert np.isnan(centroids[0]).all() and centroids[1].tolist() == [1.5, 1.0]


def test_distance_transform(cv2):
    for metric, code, size in (("l2", 2, 0), ("l1", 1, 3), ("chessboard", 3, 3)):
        off_by(
            imgproc.distance_transform(MASK, metric), cv2.distanceTransform(MASK, code, size), 1e-4
        )


def test_hough(cv2):
    step = np.pi / 180
    lines = imgproc.hough_lines(EDGES, 1, step, 40)
    np.testing.assert_allclose(lines, cv2.HoughLines(EDGES, 1, step, 40).reshape(-1, 2), atol=1e-5)
    segments = imgproc.hough_lines_p(EDGES, 1, step, 40, 30, 3)
    want = cv2.HoughLinesP(EDGES, 1, step, 40, None, 30, 3).reshape(-1, 4)
    assert np.array_equal(segments, want)


@pytest.mark.parametrize("dp, min_dist, radii", [(1, 10, (5, 30)), (1.5, 25, (0, 0))])
def test_hough_circles(cv2, dp, min_dist, radii):
    y, x = np.mgrid[:101, :131]
    image = np.full((101, 131), 20, np.uint8)
    for cx, cy, r in ((30, 40, 14), (85, 50, 25), (100, 14, 7), (20, 85, 9)):
        image[(x - cx) ** 2 + (y - cy) ** 2 <= r * r] += 90
    got = imgproc.hough_circles(image, dp, min_dist, 100, 12, *radii)
    want = cv2.HoughCirclesWithAccumulator(
        image, cv2.HOUGH_GRADIENT, dp, min_dist, None, 100, 12, *radii
    )
    assert len(got) >= 3 and np.array_equal(got, want.reshape(-1, 4))
    with pytest.raises(ValueError):
        imgproc.hough_circles(image, min_dist=0)


def test_corner_subpix(cv2):
    y, x = np.mgrid[:60, :60]
    image = np.uint8(200 / ((1 + np.exp(-(x - 29.6))) * (1 + np.exp(-(y - 24.3)))))
    start = np.array([[31.0, 24.0], [28.0, 26.0]])
    got = imgproc.corner_subpix(image, start)
    want = cv2.cornerSubPix(
        image, start.astype(np.float32).reshape(-1, 1, 2), (5, 5), (-1, -1), (3, 30, 0.01)
    )
    np.testing.assert_allclose(got, want.reshape(-1, 2), atol=1e-3)
    assert got.dtype == np.float64 and np.abs(got[0] - got[1]).max() < 0.02


# Devices, layouts and bad input

SQUARE = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], np.int32)
MAP = np.tile(np.arange(20, dtype=np.float32), (20, 1))

# One call per function that takes an image, with the image as the argument.
IMAGE_CALLS = {
    "adaptive_threshold": lambda f, i: f(i),
    "bilateral_filter": lambda f, i: f(i, 5, 20, 2),
    "blur": lambda f, i: f(i, (3, 3)),
    "canny": lambda f, i: f(i, 50, 100),
    "clahe": lambda f, i: f(i),
    "connected_components": lambda f, i: f(i)[0],
    "corner_subpix": lambda f, i: f(i, np.array([[20.0, 20.0]])),
    "cvt_color": lambda f, i: f(i, "gray2rgb"),
    "dilate": lambda f, i: f(i),
    "distance_transform": lambda f, i: f(i),
    "equalize_hist": lambda f, i: f(i),
    "erode": lambda f, i: f(i),
    "filter2d": lambda f, i: f(i, np.full((3, 3), 1 / 9, np.float32)),
    "find_contours": lambda f, i: f(i, "tree")[1],
    "gaussian_blur": lambda f, i: f(i, (5, 5)),
    "histogram": lambda f, i: f(i),
    "hough_circles": lambda f, i: f(i, threshold=20),
    "hough_lines": lambda f, i: f(i, 1, 0.1, 50),
    "hough_lines_p": lambda f, i: f(i, 1, 0.1, 50),
    "laplacian": lambda f, i: f(i),
    "local_threshold": lambda f, i: f(i),
    "match_template": lambda f, i: f(i, GRAY[:9, :9]),
    "median_blur": lambda f, i: f(i, 5),
    "morphology_ex": lambda f, i: f(i, "close"),
    "pyr_down": lambda f, i: f(i),
    "pyr_up": lambda f, i: f(i),
    "remap": lambda f, i: f(i, MAP, MAP),
    "resize": lambda f, i: f(i, (50, 40)),
    "scharr": lambda f, i: f(i, 1, 0),
    "sep_filter2d": lambda f, i: f(i, np.ones(1, np.float32), np.ones(3, np.float32) / 3),
    "skeletonize": lambda f, i: f(i),
    "sobel": lambda f, i: f(i, 1, 0),
    "threshold": lambda f, i: f(i, 99),
    "threshold_otsu": lambda f, i: f(i)[1],
    "warp_affine": lambda f, i: f(i, np.eye(2, 3), (50, 40)),
    "warp_perspective": lambda f, i: f(i, np.eye(3), (50, 40)),
}
CONTOUR_CALLS = {
    "approx_poly_dp": lambda f, c: f(c, 1.0),
    "arc_length": lambda f, c: f(c),
    "bounding_rect": lambda f, c: f(c),
    "contour_area": lambda f, c: f(c),
    "convex_hull": lambda f, c: f(c),
    "is_contour_convex": lambda f, c: f(c),
    "min_area_rect": lambda f, c: f(c),
    "moments": lambda f, c: f(c),
}


def test_the_tables_above_are_complete():
    other = {"fit_ellipse", "rotation_matrix_2d", "structuring_element"}
    assert set(IMAGE_CALLS) | set(CONTOUR_CALLS) | other == set(imgproc.__all__)


@pytest.mark.parametrize("name", IMAGE_CALLS)
def test_every_layout_and_device_gives_the_same_result(name):
    call = partial(IMAGE_CALLS[name], getattr(imgproc, name))
    image = EDGES if name.startswith("hough_lines") else GRAY
    with runtime.use_device("cpu"):
        want = call(image)
        padded = np.zeros((image.shape[0] * 2, image.shape[1] * 3), np.uint8)
        padded[::2, ::3] = image
        for other in (padded[::2, ::3], np.asfortranarray(image), image[::-1].copy()[::-1]):
            assert np.array_equal(call(other), want)
        locked = image.copy()
        locked.flags.writeable = False
        assert np.array_equal(call(locked), want)
        with_channel = call(image[..., None])
        assert np.array_equal(with_channel.reshape(want.shape), want)
        assert np.array_equal(locked, image), "the input was changed"
    if runtime.gpu_available():
        with runtime.use_device("gpu"):
            got = call(image)
        if name == "match_template":  # float32 sums, added up in another order
            off_by(got, want, most=1e-3)
        else:  # a pixel may round the other way
            off_by(got, want, most=1, share=0.1)


@pytest.mark.parametrize("border", ["reflect101", "reflect", "replicate", "wrap", "constant"])
def test_borders_are_the_same_on_the_gpu(border):
    if not runtime.gpu_available():
        pytest.skip("no GPU")
    options = {"border": border, "border_value": 50}
    for call in (
        lambda: imgproc.blur(GRAY, (5, 5), **options),
        lambda: imgproc.gaussian_blur(GRAY, (0, 0), 1.5, **options),
        lambda: imgproc.sobel(GRAY, 1, 0, **options),
    ):
        with runtime.use_device("cpu"):
            want = call()
        with runtime.use_device("gpu"):
            off_by(call(), want, most=1, share=0.1)


def test_filters_keep_the_channel_axis():
    assert imgproc.blur(GRAY[..., None], (3, 3)).shape == (*GRAY.shape, 1)
    assert imgproc.resize(GRAY[..., None], (20, 10)).shape == (10, 20, 1)


@pytest.mark.parametrize("name", IMAGE_CALLS)
def test_bad_images_are_refused(name):
    call = partial(IMAGE_CALLS[name], getattr(imgproc, name))
    argument = "edges" if name.startswith("hough_lines") else "image"
    with pytest.raises(TypeError, match=f"^{argument}: expected dtype uint8.* got dtype float64"):
        call(GRAY.astype(np.float64))
    with pytest.raises(TypeError, match=f"^{argument}: expected a numpy.ndarray .* got list"):
        call([[1, 2], [3, 4]])
    for shape in ((9,), (9, 9, 2), (2, 9, 9, 1)):
        with pytest.raises(ValueError, match=f"^{argument}: expected shape"):
            call(np.zeros(shape, np.uint8))
    for shape in ((0, 0), (0, 5), (5, 0)):
        with pytest.raises(ValueError, match=f"^{argument}: expected a non-empty image"):
            call(np.zeros(shape, np.uint8))


@pytest.mark.parametrize("name", IMAGE_CALLS)
def test_tiny_images_do_not_crash(name):
    """A 1 x 1 image gives a result, or a ValueError where that makes no sense."""
    try:
        IMAGE_CALLS[name](getattr(imgproc, name), np.array([[200]], np.uint8))
    except ValueError as error:
        assert "internal error" not in str(error)


@pytest.mark.parametrize("name", CONTOUR_CALLS)
def test_contour_arguments(name):
    call = partial(CONTOUR_CALLS[name], getattr(imgproc, name))
    with pytest.raises(TypeError, match="^contour: expected dtype int32"):
        call(SQUARE.astype(np.int64))
    with pytest.raises(ValueError, match=r"^contour: expected shape \(N, 2\), got \(4, 1, 2\)"):
        call(SQUARE[:, None])
    empty = np.zeros((0, 2), np.int32)
    if name in ("bounding_rect", "min_area_rect"):
        with pytest.raises(ValueError, match="^contour: expected at least 1 point"):
            call(empty)
    else:
        call(empty)
    for count in (1, 2):
        call(SQUARE[:count])
    # Too large to be pixels: any number or a clean error, but no crash.
    extreme = np.array([[-(2**31), 0], [2**31 - 1, 5], [7, 2**31 - 1], [0, -(2**31)]], np.int32)
    try:
        call(extreme)
    except (ValueError, RuntimeError):
        pass


NAN = float("nan")
BAD_ARGUMENTS = [
    ("blur", (GRAY, (4, 3)), "ksize: expected an odd number, got 4"),
    ("blur", (GRAY, (3, 0)), "ksize: expected an odd number, got 0"),
    ("blur", (GRAY, (3, 3), "mirror"), "border: expected one of 'constant'"),
    ("gaussian_blur", (GRAY, (0, 0)), "sigma_x: expected a positive number"),
    ("gaussian_blur", (GRAY, (3, 0)), "ksize: expected a positive size"),
    ("gaussian_blur", (GRAY, (3, 3), NAN), "sigma_x: expected 0 to 10000, got NaN"),
    ("bilateral_filter", (GRAY, 5, 0, 1), "sigma_color: expected a positive number"),
    ("filter2d", (GRAY, np.ones((2, 3), np.float32)), "kernel: expected an odd number"),
    ("sep_filter2d", (GRAY, np.ones(0, np.float32), np.ones(3, np.float32)), "kernel_x: "),
    ("sobel", (GRAY, 0, 0), ""),
    ("sobel", (GRAY, 1, 0, 4), ""),
    ("sobel", (GRAY, 3, 0, 3), ""),
    ("scharr", (GRAY, 1, 1), r"\(dx, dy\): expected"),
    ("canny", (GRAY, NAN, 3), "low: "),
    ("structuring_element", ("disk", (3, 3)), "shape: expected one of 'rect'"),
    ("structuring_element", ("rect", (0, 3)), "ksize: "),
    ("erode", (GRAY, np.zeros((3, 3), np.uint8)), "kernel: expected at least one cell"),
    ("erode", (GRAY, np.zeros((0, 3), np.uint8)), "kernel: expected at least one cell"),
    ("morphology_ex", (GRAY, "opening"), "op: expected one of 'open'"),
    ("resize", (GRAY, (0, 5)), "size: expected a positive"),
    ("resize", (GRAY, (5, 5), "bilinear"), "interpolation: expected one of 'nearest'"),
    ("warp_affine", (GRAY, np.zeros((2, 3)), (5, 5)), "matrix: expected an invertible"),
    ("warp_affine", (GRAY, np.eye(3), (5, 5)), r"matrix: expected shape \(2, 3\)"),
    ("warp_perspective", (GRAY, np.eye(3) * NAN, (5, 5)), "matrix: expected finite"),
    ("remap", (GRAY, MAP, MAP[:5]), r"map_y: expected shape \(20, 20\), got \(5, 20\)"),
    ("rotation_matrix_2d", ((1, 1), 30, 0), "scale: expected a positive number"),
    ("adaptive_threshold", (GRAY, 255, "mean", "trunc"), "kind: expected one of 'binary'"),
    ("adaptive_threshold", (GRAY, 255, "mean", "binary", 4), "block_size: expected an odd"),
    ("clahe", (GRAY[:4, :4],), "tile_grid: expected at most one tile per pixel"),
    ("cvt_color", (RGB, "rgb2hsv"), "code: expected one of"),
    ("cvt_color", (GRAY, "rgb2gray"), r"image: expected shape \(H, W, 3\)"),
    ("match_template", (GRAY[:9, :9], GRAY), "template: expected a template that is not larger"),
    ("approx_poly_dp", (SQUARE, NAN), ""),
    ("fit_ellipse", (np.zeros((4, 2)),), "points: expected at least 5 points, got 4"),
    ("fit_ellipse", (np.full((6, 2), NAN),), "points: expected finite"),
    ("connected_components", (MASK, 6), "connectivity: expected 4 or 8, got 6"),
    ("hough_lines", (EDGES, 0, 0.1, 5), ""),
    ("hough_lines", (EDGES, 1, NAN, 5), ""),
    ("hough_lines_p", (EDGES, 1, 0.1, 5, -1), "min_line_length: "),
]


@pytest.mark.parametrize("name, arguments, message", BAD_ARGUMENTS)
def test_bad_arguments(name, arguments, message):
    with pytest.raises(ValueError, match=f"^{message}"):
        getattr(imgproc, name)(*arguments)
