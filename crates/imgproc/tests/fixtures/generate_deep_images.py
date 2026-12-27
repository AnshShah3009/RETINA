"""Reference values of tests/deep_images_opencv_parity.rs, OpenCV 5.1.

    python generate_deep_images.py > deep_images.txt

Each line is one image: name, channels, width, height, samples.
"""

import cv2
import numpy as np

W, H = 13, 9
REFLECT_101 = cv2.BORDER_REFLECT_101


def results(img, lim):
    yield "input", img
    yield "blur", cv2.blur(img, (5, 5))
    yield "gaussian", cv2.GaussianBlur(img.astype(np.float64), (13, 13), 1.5)
    k = np.float32([[0.1, -0.3, 0.2], [0.5, 0.4, -0.7], [1.1, 0.2, -0.4]])
    yield "convolve", cv2.filter2D(img, -1, k)
    yield "sobel", cv2.Sobel(img, -1, 1, 0, ksize=3, scale=0.25, delta=3)
    yield "scharr", cv2.Scharr(img, -1, 0, 1, scale=0.125)
    yield "laplacian", cv2.Laplacian(img, -1)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    constant = dict(borderType=cv2.BORDER_CONSTANT, borderValue=(lim,) * 4)
    yield "dilate", cv2.dilate(img, cross, **constant)
    yield "erode", cv2.erode(img, np.ones((3, 5), np.uint8), borderType=cv2.BORDER_REPLICATE)
    yield "median", cv2.medianBlur(img, 3)
    yield "pyr_down", cv2.pyrDown(img)
    yield "pyr_up", cv2.pyrUp(img)
    for name, flag in ("nearest", 0), ("linear", 1), ("cubic", 2), ("lanczos", 4), ("area", 3):
        size = (6, 4) if name == "area" else (17, 5)
        yield f"resize {name}", cv2.resize(img, size, interpolation=flag)
        if name != "area":
            # Quarters: OpenCV rounds the position for Lanczos to 1/32.
            x, y = np.meshgrid(np.arange(15) * 1.25 - 2.5, np.arange(8) * 1.75 - 2.25)
            x, y = x.astype(np.float32), y.astype(np.float32)
            yield f"remap {name}", cv2.remap(img, x, y, flag, **{
                "borderMode": cv2.BORDER_CONSTANT, "borderValue": (lim,) * 4})
    for name, kind in ("trunc", cv2.THRESH_TRUNC), ("binary", cv2.THRESH_BINARY):
        yield f"threshold {name}", cv2.threshold(img, lim, 2 * lim, kind)[1]


rng = np.random.default_rng(11)
deep = rng.integers(0, 65536, (H, W), np.uint16)
real = np.float32(rng.integers(-1600, 1600, (H, W, 3)) / 16)
for img, lim in (deep, 30000), (real, 12.5):
    for name, out in results(img, lim):
        if img.dtype == np.uint16:
            out = np.rint(out).astype(np.uint16)
        h, w, c = np.atleast_3d(out).shape
        samples = " ".join(f"{v:.7g}" for v in out.ravel())
        print(f"{name.replace(' ', '_')} {c} {w} {h} {samples}")
