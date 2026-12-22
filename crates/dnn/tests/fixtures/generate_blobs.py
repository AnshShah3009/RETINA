"""Writes blobs_cv2.txt, the reference for tests/blob_opencv_parity.rs.

Made with OpenCV 5.1.0; 4.13.0 writes the same file.
    python3 generate_blobs.py > blobs_cv2.txt
`generate_blobs.py N` adds N random cases, for a wider check by hand.
"""

import random
import sys

import cv2
import numpy as np

MODES = {
    "stretch": cv2.dnn.DNN_PMODE_NULL,
    "crop": cv2.dnn.DNN_PMODE_CROP_CENTER,
    "letterbox": cv2.dnn.DNN_PMODE_LETTERBOX,
}
FILL = (114.0, 7.0, 201.0)
# OpenCV 5 moved this constant out of cv2.dnn.
NCHW = getattr(cv2, "DATA_LAYOUT_NCHW", None) or cv2.dnn.DNN_LAYOUT_NCHW


def image(w, h):
    y, x, c = np.mgrid[0:h, 0:w, 0:3]
    return ((x * x * 3 + y * 37 + c * 85 + x * y * 11) % 251).astype(np.uint8)


def blob(mode, order, w, h, out_w, out_h, mean=(0.0,) * 3, scale=(1.0,) * 3):
    # The image is RGB, so asking OpenCV to swap gives BGR planes. OpenCV applies
    # the border value before it swaps.
    img, swap, fill = image(w, h), order == "bgr", FILL
    if swap:
        fill = FILL[::-1]
    if order == "gray":
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    params = cv2.dnn.Image2BlobParams(
        scale, (out_w, out_h), mean, swap, cv2.CV_32F,
        NCHW, MODES[mode], fill,
    )
    return cv2.dnn.blobFromImageWithParams(img, params)


CASES = [
    ("stretch", "rgb", 23, 17, 9, 7),
    ("stretch", "bgr", 5, 3, 11, 9),
    ("stretch", "gray", 13, 9, 7, 11),
    ("stretch", "rgb", 16, 12, 8, 6),  # exact halving
    ("stretch", "rgb", 1, 1, 3, 2),
    ("stretch", "rgb", 6, 5, 6, 5),  # nothing to resize
    ("crop", "rgb", 23, 17, 7, 9),
    ("crop", "rgb", 7, 21, 9, 5),
    ("crop", "bgr", 17, 12, 5, 6),  # halving with an odd width
    ("crop", "gray", 9, 31, 6, 6),
    ("letterbox", "rgb", 23, 11, 9, 9),
    ("letterbox", "bgr", 7, 19, 10, 9),
    ("letterbox", "gray", 5, 4, 9, 11),
    ("letterbox", "rgb", 20, 10, 10, 9),  # halving, then padding
]

if len(sys.argv) > 1:
    rng = random.Random(7)
    while len(CASES) < 14 + int(sys.argv[1]):
        sizes = [rng.randint(1, 90) for _ in range(4)]
        if rng.random() < 0.2:
            sizes[2] = max(1, sizes[0] // 2)
        case = (rng.choice(list(MODES)), rng.choice(["rgb", "bgr", "gray"]), *sizes)
        try:
            blob(*case)
        except cv2.error:
            continue  # a letterbox so thin that OpenCV refuses it
        CASES.append(case)

for case in CASES:
    print("u8", *case, blob(*case).astype(np.uint8).tobytes().hex())

# Normalisation, compared bit for bit: the ImageNet recipe in OpenCV's terms.
mean = (0.485 * 255, 0.456 * 255, 0.406 * 255)
scale = tuple(1 / 255 / s for s in (0.229, 0.224, 0.225))
case = ("crop", "rgb", 11, 8, 4, 3)
print("f32", *case, blob(*case, mean, scale).astype("<f4").tobytes().hex())
