"""Reference values of tests/calibration_opencv.rs, made with cv2 5.1.0.

    python calibration_cv2.py > calibration_cv2.txt

`<name>.view` lines hold the pixels of an 8x6 board with 0.1875 squares, with
noise of 0.2 px. Both are exact in f32, which cv2.calibrateCamera works on. The
others hold the reprojection error, fx, fy, cx, cy and the coefficients that cv2
finds, from its own start and with tight criteria.
"""

import cv2
import numpy as np

SIZE = (1280, 960)
K = np.array([[800.0, 0, 652], [0, 790, 471], [0, 0, 1]])
WIDE_K = np.array([[400.0, 0, 652], [0, 395, 471], [0, 0, 1]])
BOARD = np.array([[x * 0.1875, y * 0.1875, 0] for y in range(6) for x in range(8)])
VIEWS = [
    ([0.0, 0.0, 0.0], [-0.7, -0.5, 0.95]),
    ([0.5, 0.1, 0.05], [-0.9, -0.6, 1.2]),
    ([-0.5, 0.2, -0.1], [-0.8, -0.3, 1.5]),
    ([0.1, 0.6, 0.0], [-0.6, -0.5, 1.4]),
    ([-0.1, -0.6, 0.2], [-0.8, -0.7, 1.3]),
    ([0.4, -0.4, 1.5], [0.4, -0.8, 1.4]),
]
WIDE = [
    ([0.0, 0.0, 0.0], [-0.7, -0.5, 0.65]),
    ([0.5, 0.1, 0.05], [-0.9, -0.6, 0.8]),
    ([-0.5, 0.2, -0.1], [-0.6, -0.3, 1.0]),
    ([0.1, 0.6, 0.0], [-0.6, -0.5, 1.2]),
    ([-0.1, -0.6, 0.2], [-0.8, -0.7, 0.7]),
    ([0.4, -0.4, 1.5], [0.4, -0.8, 1.0]),
]
LENS = np.array([0.9, 0.3, 1e-3, -2e-3, 0.02, 1.2, 0.5, 0.08, 2e-3, 0, -3e-3, 0, 0.02, -0.03])
FISHEYE = np.array([0.05, -0.02, 0.01, -3e-3])
TIGHT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 2000, 1e-15)
rng = np.random.default_rng(7)


def noisy(pixels):
    p = pixels.reshape(-1, 2)
    return np.round((p + rng.normal(0, 0.2, p.shape)) * 32) / 32


def out(name, values):
    print(name, *(repr(float(v)) for v in np.asarray(values, float).ravel()))


pinhole = [noisy(cv2.projectPoints(BOARD, np.array(r), np.array(t), K, LENS)[0]) for r, t in VIEWS]
fisheye = [
    noisy(cv2.fisheye.projectPoints(BOARD.reshape(-1, 1, 3), np.array(r), np.array(t), WIDE_K, FISHEYE)[0])
    for r, t in WIDE
]
for name, views in (("pinhole", pinhole), ("fisheye", fisheye)):
    for view in views:
        out(f"{name}.view", view)

board = [BOARD.astype(np.float32)] * len(VIEWS)
points = [v.astype(np.float32) for v in pinhole]
for name, flags in (
    ("brown", 0),
    ("rational", cv2.CALIB_RATIONAL_MODEL),
    ("all", cv2.CALIB_RATIONAL_MODEL | cv2.CALIB_THIN_PRISM_MODEL | cv2.CALIB_TILTED_MODEL),
):
    rms, k, d, _, _ = cv2.calibrateCamera(board, points, SIZE, None, None, flags=flags, criteria=TIGHT)
    out(name, [rms, k[0, 0], k[1, 1], k[0, 2], k[1, 2], *d.ravel()])
board = [BOARD.reshape(-1, 1, 3)] * len(WIDE)
rms, k, d, _, _ = cv2.fisheye.calibrate(
    board, [v.reshape(-1, 1, 2) for v in fisheye], SIZE, None, None,
    flags=cv2.CALIB_RECOMPUTE_EXTRINSIC | cv2.CALIB_FIX_SKEW, criteria=TIGHT,
)  # fmt: skip
out("equidistant", [rms, k[0, 0], k[1, 1], k[0, 2], k[1, 2], *d.ravel()])
