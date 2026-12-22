#!/usr/bin/env python3
"""Write cv2.SIFT's keypoints and descriptors for `scene.png`.

Run in this folder with opencv-python 4.13. One keypoint per line:
x y size angle response octave layer, then the 128 descriptor bytes in hex.
Positions, sizes and responses are as OpenCV returns them; the octave has
OpenCV's -1 for the upsampled image.

`enable_precise_upscale` samples the doubled image at x / 2. OpenCV's default
samples it at x / 2 - 0.25, which moves every keypoint by a quarter pixel.
"""

import cv2
import numpy as np

image = cv2.imread("scene.png", cv2.IMREAD_GRAYSCALE)
sift = cv2.SIFT_create(enable_precise_upscale=True)
keypoints, descriptors = sift.detectAndCompute(image, None)
with open("scene_cv2_4_13.txt", "w") as out:
    for k, d in zip(keypoints, descriptors):
        octave = k.octave & 255
        octave = octave if octave < 128 else octave - 256
        layer = (k.octave >> 8) & 255
        hexed = d.astype(np.uint8).tobytes().hex()
        out.write(
            f"{k.pt[0]:.4f} {k.pt[1]:.4f} {k.size:.4f} {k.angle:.3f} "
            f"{k.response:.5f} {octave} {layer} {hexed}\n"
        )
print(len(keypoints), "keypoints, cv2", cv2.__version__)
