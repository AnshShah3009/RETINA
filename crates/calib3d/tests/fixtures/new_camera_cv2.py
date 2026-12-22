"""Reference values of tests/new_camera_opencv.rs, made with cv2 5.1.0.

    python new_camera_cv2.py > new_camera_cv2.txt

cv2.getOptimalNewCameraMatrix undistorts the image border with five fixed-point
steps, which do not converge for strong lenses. `optimal` is its algorithm with
the number of steps as an argument. With five it has to reproduce cv2, which is
checked here; the values printed are the converged ones. The region follows the
5.x branch, which counts the pixels whose centres are valid.

One line per case: lens, centred, alpha, new width, new height, then fx, fy,
cx, cy and the valid region x, y, width, height.
"""

import math

import cv2
import numpy as np

K = np.array([[600.0, 0, 330], [0, 590, 235], [0, 0, 1]])
SIZE = (640, 480)
LENSES = {
    "none": [0.0, 0, 0, 0],
    "brown": [-0.2, 0.05, 1e-3, -5e-4, 0.01],
    "pincushion": [0.15, 0.02, -1e-3, 2e-3, 0.0],
    "full": [0.9, 0.3, 1e-3, -2e-3, 0.02, 1.2, 0.5, 0.08, 2e-3, -1e-3, -3e-3, 5e-4, 0.03, -0.05],
}


def rectangles(dist, new_k, steps):
    border = [
        (x, y) for y in range(9) for x in range(9) if x in (0, 8) or y in (0, 8)
    ]
    points = np.array([[x * (SIZE[0] - 1) / 8, y * (SIZE[1] - 1) / 8] for x, y in border])
    if steps == 5:
        p = cv2.undistortPoints(points, K, dist, None, None, new_k)
    else:
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, steps, 1e-14)
        p = cv2.undistortPoints(points, K, dist, None, None, new_k, criteria)
    p = p.reshape(-1, 2)
    x, y = np.array(border).T
    x0, y0 = p[x == 0, 0].max(), p[y == 0, 1].max()
    x1, y1 = p[x == 8, 0].min(), p[y == 8, 1].min()
    return (x0, y0, x1 - x0, y1 - y0), (*p.min(0), *(p.max(0) - p.min(0)))


def optimal(dist, alpha, new, centred, steps):
    m = K.copy()
    if centred:
        c0, c = K[:2, 2], (np.array(new) - 1) * 0.5
        inner, outer = rectangles(dist, K, steps)
        ratio = lambda r: [
            c[0] / (c0[0] - r[0]), c[1] / (c0[1] - r[1]),
            c[0] / (r[0] + r[2] - c0[0]), c[1] / (r[1] + r[3] - c0[1]),
        ]  # fmt: skip
        s = max(ratio(inner)) * (1 - alpha) + min(ratio(outer)) * alpha
        m[0, 0] *= s
        m[1, 1] *= s
        m[:2, 2] = c
        inner = (
            (inner[0] - c0[0]) * s + c[0], (inner[1] - c0[1]) * s + c[1],
            inner[2] * s, inner[3] * s,
        )  # fmt: skip
    else:
        inner, outer = rectangles(dist, None, steps)
        fit = [
            np.array([f0 := (new[0] - 1) / r[2], f1 := (new[1] - 1) / r[3], -f0 * r[0], -f1 * r[1]])
            for r in (inner, outer)
        ]
        m[0, 0], m[1, 1], m[0, 2], m[1, 2] = fit[0] * (1 - alpha) + fit[1] * alpha
        inner, _ = rectangles(dist, m, steps)
    eps = [
        64 * np.finfo(float).eps * max(1.0, new[i], abs(m[i, 2]), abs(inner[i]), abs(inner[i] + inner[i + 2]))
        for i in (0, 1)
    ]
    lo = [max(0, math.ceil(inner[i] - eps[i])) for i in (0, 1)]
    hi = [min(new[i], math.floor(inner[i] + inner[i + 2] + eps[i]) + 1) for i in (0, 1)]
    region = (*lo, hi[0] - lo[0], hi[1] - lo[1])
    if hi[0] <= lo[0] or hi[1] <= lo[1]:
        region = (0, 0, 0, 0)
    # cv2 5.1.0 rounds the rectangle instead, and loses the last row and column.
    x, y, w, h = (round(v) for v in inner)
    old = (max(x, 0), max(y, 0), min(x + w, new[0]) - max(x, 0), min(y + h, new[1]) - max(y, 0))
    return m, region, old


for name, dist in LENSES.items():
    dist = np.array(dist)
    for centred in (False, True):
        for alpha in (0.0, 0.3, 1.0):
            for new in ((640, 480), (801, 333)):
                m, _, region = optimal(dist, alpha, new, centred, 5)
                cv_m, cv_region = cv2.getOptimalNewCameraMatrix(K, dist, SIZE, alpha, new, centred)
                assert np.abs(m - cv_m).max() < 1e-9, (name, centred, alpha, new)
                # Within one: a half can round either way.
                assert np.abs(np.subtract(region, cv_region)).max() <= 1, (name, centred, alpha, new)
                m, region, _ = optimal(dist, alpha, new, centred, 500)
                values = [m[0, 0], m[1, 1], m[0, 2], m[1, 2], *region]
                print(name, int(centred), alpha, *new, *(repr(float(v)) for v in values))

FISHEYE = np.array([0.05, -0.02, 0.01, -3e-3])
R, _ = cv2.Rodrigues(np.array([0.02, -0.05, 0.01]))
for balance in (0.0, 0.4, 1.0):
    for new, scale in (((640, 480), 1.0), ((801, 333), 1.3)):
        m = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, FISHEYE, SIZE, R, None, balance, new, scale
        )
        print("fisheye", scale, balance, *new, *(repr(float(v)) for v in (m[0, 0], m[1, 1], m[0, 2], m[1, 2])))
