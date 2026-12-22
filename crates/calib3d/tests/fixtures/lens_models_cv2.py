"""Reference values of tests/lens_models_opencv.rs, made with cv2 5.1.0.

    python lens_models_cv2.py > lens_models_cv2.txt

One record per line: a name, then its numbers.
"""

import cv2
import numpy as np

K = np.array([[600.0, 0, 330], [0, 590, 235], [0, 0, 1]])
RVEC = np.array([0.3, -0.2, 0.15]).reshape(3, 1)
TVEC = np.array([0.1, -0.2, 3.0]).reshape(3, 1)
POINTS = np.array(
    [[0, 0, 0], [1, 0.5, 0.2], [-1.2, 0.8, -0.3], [0.7, -1.1, 0.5], [-0.9, -0.6, 0.1]], float
)
RATIONAL = [0.9, 0.3, 1e-3, -2e-3, 0.02, 1.2, 0.5, 0.08]
PRISM = [2e-3, -1e-3, -3e-3, 5e-4]
LENSES = {
    "brown": [-0.2, 0.05, 1e-3, -5e-4, 0.01],
    "rational": RATIONAL,
    "prism": RATIONAL + PRISM,
    "tilted": RATIONAL + PRISM + [0.03, -0.05],
}
FISHEYE = np.array([0.05, -0.02, 0.01, -3e-3])
SIZE = (640, 480)
CONVERGED = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-14)


def out(name, values):
    print(name, *(repr(float(v)) for v in np.asarray(values, float).ravel()))


for name, dist in LENSES.items():
    dist = np.array(dist)
    pixels, jac = cv2.projectPoints(POINTS, RVEC, TVEC, K, dist)
    out(f"{name}.pixels", pixels)
    # Columns: rvec 3, tvec 3, fx, fy, cx, cy, then the coefficients.
    out(f"{name}.jacobian", jac)
    undistorted = cv2.undistortPoints(pixels, K, dist, None, None, K, CONVERGED)
    out(f"{name}.undistorted", undistorted)
    r, _ = cv2.Rodrigues(np.array([0.02, -0.05, 0.01]))
    new_k = np.array([[500.0, 0, 320], [0, 510, 240], [0, 0, 1]])
    mx, my = cv2.initUndistortRectifyMap(K, dist, r, new_k, SIZE, cv2.CV_32FC1)
    out(f"{name}.map", np.stack([mx, my], -1)[::97, ::131])

pixels, jac = cv2.fisheye.projectPoints(POINTS.reshape(-1, 1, 3), RVEC, TVEC, K, FISHEYE)
out("fisheye.pixels", pixels)
out("fisheye.undistorted", cv2.fisheye.undistortPoints(
    pixels, K, FISHEYE, None, None, K, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-15)))
# Columns of cv2.fisheye: fx, fy, cx, cy, the coefficients, rvec 3, tvec 3, skew.
out("fisheye.jacobian", jac)
