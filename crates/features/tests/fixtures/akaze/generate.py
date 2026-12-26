#!/usr/bin/env python3
"""Write `scene.png` and cv2.AKAZE's keypoints and descriptors for it.

Run in this folder with opencv-contrib-python 5.1. One keypoint per line:
x y size angle response level, then the 61 descriptor bytes in hex. One octave
only; `akaze_opencv_parity.rs` says why.
"""

import cv2
import numpy as np

rng = np.random.default_rng(3)
image = np.full((240, 320), 128, np.uint8)
for _ in range(90):
    x, y = (int(v) for v in rng.integers(0, (320, 240)))
    a, b = (int(v) for v in rng.integers(4, 26, 2))
    grey, turn = int(rng.integers(0, 256)), float(rng.uniform(0, 180))
    if rng.random() < 0.5:
        cv2.ellipse(image, (x, y), (a, b), turn, 0, 360, grey, -1)
    else:
        corners = cv2.boxPoints(((x, y), (2 * a, 2 * b), turn))
        cv2.fillPoly(image, [np.round(corners).astype(np.int32)], grey)
cv2.imwrite("scene.png", image)

akaze = cv2.xfeatures2d.AKAZE_create(nOctaves=1)
keypoints, descriptors = akaze.detectAndCompute(image, None)
with open("scene_cv2_5_1.txt", "w") as out:
    for k, d in zip(keypoints, descriptors):
        out.write(
            f"{k.pt[0]:.4f} {k.pt[1]:.4f} {k.size:.4f} {k.angle:.3f} "
            f"{k.response:.6f} {k.class_id} {d.tobytes().hex()}\n"
        )
print(len(keypoints), "keypoints, cv2", cv2.__version__)
