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
