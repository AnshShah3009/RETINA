"""Regenerate `descriptors.txt`, the OpenCV reference of tests/hog_opencv.rs.

Run from this directory with OpenCV 5.1 (`python3 generate.py`). Each line is
one `cv2.HOGDescriptor.compute` result: width, height, cell size, block size in
cells, bins, gamma correction (0 or 1), then the descriptor. The image is the
one `test_image` in the test draws.
"""

import cv2
import numpy as np


def test_image(w, h):
    y, x = np.mgrid[:h, :w]
    pattern = (x * x + 2 * y * y + 3 * x * y) // 16 + ((x // 6 + y // 9) % 2) * 60
    return (pattern % 256).astype(np.uint8)


with open("descriptors.txt", "w") as out:
    for w, h, cell, block, bins in ((24, 32, 8, 2, 9), (24, 24, 6, 3, 8), (16, 24, 8, 1, 9)):
        for gamma in (0, 1):
            side = (block * cell, block * cell)
            hog = cv2.HOGDescriptor(
                (w, h), side, (cell, cell), (cell, cell), bins, 1, -1, 0, 0.2, bool(gamma)
            )
            values = " ".join(f"{v:.6f}" for v in hog.compute(test_image(w, h)).ravel())
            out.write(f"{w} {h} {cell} {block} {bins} {gamma} {values}\n")
