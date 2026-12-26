"""cv_native.photo against OpenCV and formulas, and its handling of bad input."""

import numpy as np
import pytest
from cv_native import photo


@pytest.fixture(scope="module")
def cv2():
    return pytest.importorskip("cv2")


y, x = np.mgrid[:80, :100]
SMOOTH = np.float32(0.5 + 0.3 * np.sin(x / 15) * np.cos(y / 12))
COLOR = np.stack([SMOOTH, SMOOTH[::-1], 1 - SMOOTH], axis=-1)
HOLE = np.zeros((80, 100), np.uint8)
HOLE[30:36, 40:70] = 255
HOLE[60:64, 10:14] = 1


@pytest.mark.parametrize("inpaint", [photo.inpaint_telea, photo.inpaint_ns])
def test_inpainting_fills_holes(cv2, inpaint):
    flag = cv2.INPAINT_TELEA if inpaint is photo.inpaint_telea else cv2.INPAINT_NS
    hole = HOLE > 0
    for image in (SMOOTH, COLOR):
        damaged = image.copy()
        damaged[hole] = 1
        filled = inpaint(damaged, HOLE)
        assert filled.shape == image.shape and filled.dtype == np.float32
        assert np.array_equal(filled[~hole], image[~hole])
        error = np.abs(filled - image)[hole].mean()
        want = cv2.inpaint(np.uint8(damaged * 255), HOLE, 3, flag) / 255
        assert error < 0.1 * np.abs(damaged - image)[hole].mean()
        assert error < 1.2 * np.abs(want - image)[hole].mean()


def test_non_local_means_agrees_with_opencv(cv2):
    noise = np.random.default_rng(0).normal(0, 0.05, SMOOTH.shape)
    noisy = np.uint8(np.clip(SMOOTH + noise, 0, 1) * 255 + 0.5)
    got = photo.fast_nl_means_denoising(noisy.astype(np.float32), 15.0)
    want = cv2.fastNlMeansDenoising(noisy, None, 15, 7, 21)
    assert np.abs(got - want).mean() < 1  # of 255
    clean = SMOOTH * 255
    assert np.sqrt(np.mean((got - clean) ** 2)) < 0.5 * np.sqrt(np.mean((noisy - clean) ** 2))


@pytest.mark.parametrize("gamma", [1.0, 2.2])
def test_reinhard_follows_its_formula(gamma):
    hdr = np.exp(np.random.default_rng(1).normal(0, 2, (20, 30, 3)))
    luminance = hdr @ [0.2126, 0.7152, 0.0722]
    scaled = 0.18 * luminance / np.exp(np.log(luminance).mean())
    want = hdr * (scaled / (1 + scaled) / luminance)[..., None]
    want = np.clip(want ** (1 / gamma), 0, 1)
    got = photo.tonemap_reinhard(hdr, gamma)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, want, atol=1e-6)


IMAGE_CALLS = {
    "fast_nl_means_denoising": (np.float32, lambda f, i: f(i, 0.1, 3, 5)),
    "inpaint_ns": (np.float32, lambda f, i: f(i, HOLE[: i.shape[0], : i.shape[1]])),
    "inpaint_telea": (np.float32, lambda f, i: f(i, HOLE[: i.shape[0], : i.shape[1]])),
    "tonemap_reinhard": (np.float64, lambda f, i: f(i)),
}


@pytest.mark.parametrize("name", IMAGE_CALLS)
def test_image_arguments(name):
    dtype, call = IMAGE_CALLS[name]
    function = getattr(photo, name)
    argument = "hdr" if name == "tonemap_reinhard" else "image"
    image = SMOOTH.astype(dtype)
    want = call(function, image)
    assert want.shape == image.shape and np.isfinite(want).all()
    assert np.array_equal(call(function, np.asfortranarray(image)), want)
    with pytest.raises(TypeError, match=f"^{argument}: expected dtype {np.dtype(dtype)}"):
        call(function, np.uint8(SMOOTH * 255))
    with pytest.raises(ValueError, match=f"^{argument}: expected shape"):
        function(np.zeros((2, 3, 4, 5), dtype), *([HOLE] if "inpaint" in name else [1.0]))
    with pytest.raises(ValueError, match=f"^{argument}: expected a non-empty image"):
        call(function, image[:0])
    for shape in ((1, 1), (2, 5)):
        try:
            call(function, image[: shape[0], : shape[1]])
        except ValueError:
            pass  # inpaint_ns needs 3 x 3 pixels


def test_a_mask_over_everything():
    for inpaint in (photo.inpaint_telea, photo.inpaint_ns):
        try:
            out = inpaint(SMOOTH, np.ones_like(HOLE))
        except (ValueError, RuntimeError) as error:
            assert "internal error" not in str(error)
        else:
            assert np.isfinite(out).all()


BAD_ARGUMENTS = [
    ("inpaint_telea", (SMOOTH, HOLE[1:]), r"mask: expected shape \(80, 100\), got \(79, 100\)"),
    ("inpaint_telea", (SMOOTH, HOLE, 0.0), "radius: expected a positive number"),
    ("tonemap_reinhard", (np.ones((3, 3)), 0.0), "gamma: expected a positive number"),
    ("fast_nl_means_denoising", (SMOOTH, 0.0), "h: expected a positive number"),
    ("fast_nl_means_denoising", (SMOOTH, 1.0, 4), "template_window: expected an odd number"),
    ("fast_nl_means_denoising", (SMOOTH, 1.0, 7, 20), "search_window: expected an odd number"),
]


@pytest.mark.parametrize("name, arguments, message", BAD_ARGUMENTS)
def test_bad_arguments(name, arguments, message):
    with pytest.raises(ValueError, match=f"^{message}"):
        getattr(photo, name)(*arguments)


# ── Stitching ────────────────────────────────────────────────────────────────


def turn(yaw, pitch, roll):
    (a, b, c), (d, e, f) = np.cos([yaw, pitch, roll]), np.sin([yaw, pitch, roll])
    return (
        np.array([[a, 0, d], [0, 1, 0], [-d, 0, a]])
        @ np.array([[1, 0, 0], [0, b, -e], [0, e, b]])
        @ np.array([[c, -f, 0], [f, c, 0], [0, 0, 1]])
    )


FOCAL = 500.0
TURNS = [turn(-0.35, 0.03, 0.02), turn(0, -0.02, 0), turn(0.35, 0.05, -0.03), turn(0.1, 0.3, 0)]


@pytest.fixture(scope="module")
def views(cv2):
    """Four images of 480 x 360 pixels, cut out of one spherical picture with known cameras."""
    rng = np.random.default_rng(3)
    sphere = np.zeros((1400, 2400, 3), np.float32)
    for cells, contrast in ((12, 40), (50, 40), (160, 50)):
        coarse = rng.uniform(-1, 1, (cells * 7 // 12, cells, 3)).astype(np.float32)
        sphere += contrast * cv2.resize(coarse, (2400, 1400), interpolation=cv2.INTER_CUBIC)
    y, x = np.mgrid[:360, :480]
    rays = np.stack([(x - 239.5) / FOCAL, (y - 179.5) / FOCAL, np.ones(x.shape)], -1)
    images = []
    for rotation in TURNS:
        d = rays @ rotation.T
        u = np.float32(np.arctan2(d[..., 0], d[..., 2]) * 700 + 1200)
        v = np.float32(np.arctan2(d[..., 1], np.hypot(d[..., 0], d[..., 2])) * 700 + 700)
        image = cv2.remap(sphere + 128, u, v, cv2.INTER_CUBIC)
        images.append(np.uint8(np.clip(image + 0.5, 0, 255)))
    return images


def worst_angle(rotations, order):
    """The largest error, in degrees, of the turn between two cameras."""
    errors = [
        np.linalg.norm(a.T @ b - TURNS[i].T @ TURNS[j]) / np.sqrt(2)
        for a, i in zip(rotations, order)
        for b, j in zip(rotations, order)
    ]
    return np.degrees(max(errors))


def test_a_panorama_finds_its_cameras_at_least_as_well_as_opencv(cv2, views):
    panorama = photo.Stitcher().stitch(views)
    alignment = panorama.alignment
    assert alignment.images.tolist() == [0, 1, 2, 3]
    ours = worst_angle(alignment.rotations, range(4))
    focal = np.abs(alignment.intrinsics[:, 0, 0] / FOCAL - 1).max()

    cv2.setRNGSeed(0)
    reference = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    status, image = reference.stitch(views)
    assert status == cv2.Stitcher_OK
    cameras = reference.cameras()
    theirs = worst_angle([np.float64(c.R) for c in cameras], reference.component())
    their_focal = max(abs(c.focal / reference.workScale() / FOCAL - 1) for c in cameras)
    assert ours < 0.05 and ours <= theirs
    assert focal < 0.002 and focal <= their_focal
    assert np.abs(np.subtract(panorama.image.shape, image.shape)).max() <= 6
    assert panorama.image.dtype == np.uint8 and panorama.mask.shape == panorama.image.shape[:2]


def test_a_panorama_shows_the_images(cv2, views):
    stitcher = photo.Stitcher(projection="cylindrical", exposure="none", focal_length=FOCAL)
    (alignment,) = stitcher.align(views)
    assert np.array_equal(alignment.intrinsics[2], [[500, 0, 239.5], [0, 500, 179.5], [0, 0, 1]])
    panorama = stitcher.compose(views, alignment)
    x, y = np.meshgrid(np.arange(20.0, 460, 7), np.arange(20.0, 340, 7))
    for i, view in enumerate(views):
        at = panorama.locate(i, np.stack([x.ravel(), y.ravel()], 1)).reshape(*x.shape, 2)
        seen = cv2.remap(panorama.image, np.float32(at), None, cv2.INTER_CUBIC)
        assert np.abs(np.float32(seen) - view[20:340:7, 20:460:7]).mean() < 2.5
    x, y, w, h = panorama.largest_rectangle()
    assert (panorama.mask[y : y + h, x : x + w] == 255).all()
    assert np.array_equal(panorama.cropped(), panorama.image[y : y + h, x : x + w])


def test_scans_and_images_of_something_else(cv2, views):
    page = views[1]
    parts = [page[:, :300], views[2][::-1], page[40:, 170:], page[90:, :330]]
    mosaic = photo.Stitcher("scans").stitch(parts)
    assert mosaic.alignment.images.tolist() == [0, 2, 3]
    corners = np.concatenate([mosaic.locate(i, np.zeros((1, 2))) for i in (0, 2, 3)])
    np.testing.assert_allclose(corners - corners[0], [[0, 0], [170, 40], [0, 90]], atol=0.1)
    with pytest.raises(ValueError, match="^image: image 1 is not part of the panorama"):
        mosaic.locate(1, np.zeros((1, 2)))
    with pytest.raises(RuntimeError, match="no two of the images overlap"):
        photo.Stitcher().stitch([views[0], views[2][::-1]])
    assert photo.Stitcher().align([views[0], views[2][::-1]]) == []


def test_stitching_refuses_bad_input(views):
    for options, message in (
        ({"mode": "x"}, "mode: expected one of 'panorama', 'scans', got 'x'"),
        ({"blend": "x"}, "blend: expected one of 'multiband'"),
        ({"focal_length": -1.0}, "focal_length: expected a positive number"),
        ({"focal_length": []}, "focal_length: expected a number"),
        ({"confidence": np.nan}, "confidence: expected a positive number"),
        ({"features": 0}, "features: expected a positive number"),
    ):
        with pytest.raises(ValueError, match=f"^{message}"):
            photo.Stitcher(**options)
    stitcher = photo.Stitcher()
    with pytest.raises(ValueError, match="^images: expected at least 2, got 1"):
        stitcher.stitch(views[:1])
    with pytest.raises(ValueError, match=r"^images\[1\]: expected shape \(H, W, 3\)"):
        stitcher.stitch([views[0], views[1][..., 0]])
    (alignment, *_) = stitcher.align(views)
    with pytest.raises(ValueError, match="does not fit the images"):
        stitcher.compose([views[0], views[1], views[2], views[3][1:]], alignment)
