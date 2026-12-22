"""Reference values of tests/median_blur_opencv_parity.rs, OpenCV 4.13."""
import cv2
import numpy as np

from generate_color import checksum, noise


def image(w, h, c, bits=8):
    return noise(w * h * c, bits).reshape(h, w, c).squeeze(2 if c == 1 else ())


print("// U8")
for w, h, sizes in ((61, 47, (3, 5, 7, 9, 21, 101)), (700, 90, (5, 7, 31)), (20, 64, (3, 15, 255))):
    for size in sizes:
        sums = [checksum(cv2.medianBlur(image(w, h, c), size)) for c in (1, 3, 4)]
        print(f"    ({w}, {h}, {size}, {sums}),")
print("// DEEP")
for w, h in ((61, 47), (8, 33)):
    for size in (3, 5):
        words = [image(w, h, c, 16) for c in (1, 3)]
        floats = [a.astype(np.float32) - 32768 for a in words]
        sums = [checksum(cv2.medianBlur(a, size)) for a in words + floats]
        print(f"    ({w}, {h}, {size}, {sums}),")
