"""Reference values of tests/ecc_opencv_parity.rs, OpenCV 5.1."""
import cv2
import numpy as np

# motion, width, height, true transform from the reference to the sample
CASES = [
    ("Translation", 160, 120, [[1, 0, 7.3], [0, 1, -4.6], [0, 0, 1]]),
    ("Euclidean", 151, 121, [[0.9950041652780258, -0.09983341664682815, 9.5],
                             [0.09983341664682815, 0.9950041652780258, -6.25], [0, 0, 1]]),
    ("Affine", 200, 150, [[1.03, 0.04, -5.5], [-0.05, 0.97, 8.75], [0, 0, 1]]),
    ("Homography", 260, 210, [[1.02, 0.03, -4.0], [-0.04, 0.98, 9.0], [1e-4, -5e-5, 1]]),
]


def scene(x, y):
    return (128 + 40 * np.sin(x / 7 + y / 13) + 35 * np.sin(x / 11 - y / 9 + 1)
            + 25 * np.sin((x + 2 * y) / 17 + 2) + 20 * np.sin(x * y / 900))


def render(w, h, transform, gain, offset):
    """The scene as seen where `transform` maps to, 8 bits."""
    y, x = np.mgrid[0:h, 0:w].astype(float)
    m = np.linalg.inv(np.array(transform, float))
    d = m[2, 0] * x + m[2, 1] * y + m[2, 2]
    v = scene((m[0, 0] * x + m[0, 1] * y + m[0, 2]) / d, (m[1, 0] * x + m[1, 1] * y + m[1, 2]) / d)
    return np.clip(np.rint(v * gain + offset), 0, 255).astype(np.uint8)


def main():
    print("// motion, width, height, transform, that of cv2, its correlation")
    for motion, w, h, true in CASES:
        reference = render(w, h, np.eye(3), 1, 0)
        sample = render(w, h, true, 0.7, 20)
        params = cv2.ECCParameters()
        params.motionType = getattr(cv2, "MOTION_" + motion.upper())
        found = np.eye(3)[: 3 if motion == "Homography" else 2]
        rho, found = cv2.findTransformECCMultiScale(reference, sample, found.copy(), params)
        full = np.vstack([found, [0, 0, 1]])[:3]
        corners = np.array([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1]], float)
        a, b = full @ corners, np.array(true, float) @ corners
        print("//", np.abs(a[:2] / a[2] - b[:2] / b[2]).max(), "px from the truth")
        flat = lambda m: "[" + ", ".join(f"{float(v)!r}" for v in np.array(m, float).ravel()) + "]"
        print(f"    (EccMotion::{motion}, {w}, {h}, {flat(true)}, {flat(full)}, {rho!r}),")


main()
