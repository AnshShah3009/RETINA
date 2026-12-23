"""Writes hough_circles_cv2.rs: circles that cv2.HoughCircles(HOUGH_GRADIENT) finds.

Run with the OpenCV to compare with:
    python hough_circles_cv2.py > hough_circles_cv2.rs
The images are the ones `image` in ../hough_circles_opencv_parity.rs draws.
"""
import cv2
import numpy as np


def noise(w, h, seed):
    s, out = seed, np.empty(w * h, np.uint8)
    for i in range(w * h):
        s = (s * 1664525 + 1013904223) % 2**32
        out[i] = s >> 24
    return out.reshape(h, w)


def disks(w, h, shapes):
    img = np.zeros((h, w), np.uint8)
    y, x = np.mgrid[:h, :w]
    for cx, cy, r, value in shapes:
        img[(x - cx) ** 2 + (y - cy) ** 2 <= r * r] = value
    return img


# What the names stand for is also in `image` of the test.
IMAGES = {
    "Disks": disks(131, 101, [(30, 40, 14, 255), (88, 35, 22, 120), (60, 78, 11, 200), (120, 90, 19, 90)]),
    "Rings": disks(97, 113, [(48, 56, 45, 180), (48, 56, 33, 40), (48, 56, 20, 220), (50, 54, 9, 10)]),
    "Noise": noise(79, 61, 3),
    "Scene": np.clip(
        disks(320, 240, [(60 + 50 * i, 50 + 37 * (i % 4), 12 + 5 * i, 90 + 25 * i) for i in range(5)]).astype(int)
        + np.arange(320)[None] // 8 + noise(320, 240, 11) // 16, 0, 255).astype(np.uint8),
}

# image, dp, min_dist, canny_threshold, acc_threshold, min_radius, max_radius
CASES = [
    ("Disks", 1, 10, 100, 12, 5, 30),
    ("Disks", 1, 1, 100, 12, 0, 0),
    ("Disks", 1.5, 20, 150, 15, 10, 25),
    ("Disks", 1, 10, 100, 200, 5, 30),
    ("Rings", 1, 10, 100, 20, 5, 60),
    ("Rings", 1, 0.5, 100, 25, 15, 50),
    ("Rings", 2, 3, 60, 30, 1, 0),
    ("Noise", 1, 10, 100, 12, 3, 9),
    ("Noise", 1, 1, 400, 8, 0, 6),
    ("Noise", 1, 4, 100, 5, 7, 7),
    ("Noise", 1, 4, 100, 5, 7, 8),
    ("Noise", 1.2, 4, 300, 10, 4, 30),
    ("Noise", 3.7, 2, 1, 10, 2, 20),
    ("Noise", 0.5, 6, 100, 6, 20, 5),
    ("Scene", 1, 10, 100, 12, 10, 40),
    ("Scene", 1, 1, 100, 10, 10, 40),
    ("Scene", 1.3, 1, 50, 15, 3, 0),
]


def fnv(values):
    h = 0xCBF29CE484222325
    for v in values:
        h = (h ^ int(v)) * 0x100000001B3 % 2**64
    return h


print("// Written by hough_circles_cv2.py (next to this file) with OpenCV", cv2.__version__ + ".")
print("const CASES: &[Case] = &[")
for name, dp, dist, canny, votes, lo, hi in CASES:
    found = cv2.HoughCirclesWithAccumulator(IMAGES[name], cv2.HOUGH_GRADIENT, dp, dist,
                                            param1=canny, param2=votes, minRadius=lo, maxRadius=hi)
    found = np.empty((0, 4), np.float32) if found is None else found.reshape(-1, 4)
    bits = found.copy().view(np.uint32)
    bits[:, 3] = found[:, 3].astype(np.uint32)
    first = ", ".join(f"({x!r}, {y!r}, {r!r}, {int(v)})" for x, y, r, v in found[:4].tolist())
    print(f"    Case {{ image: Image::{name}, dp: {float(dp)}, min_dist: {float(dist)}, canny: {canny}, "
          f"votes: {votes}, radii: ({lo}, {hi}), found: {len(found)}, hash: {fnv(bits.ravel()):#018x}, "
          f"first: &[{first}] }},")
print("];")
