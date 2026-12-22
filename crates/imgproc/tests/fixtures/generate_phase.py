"""Reference values of tests/phase_correlation_opencv_parity.rs, OpenCV 5.1.

The release 5.1.0 takes half of an odd padded size as its centre, so that equal
images of 75 x 81 are half a pixel apart. The 5.x branch has corrected that;
the half pixel is taken off here. The release also refuses images of one
column, which the test therefore checks without references.
"""
import cv2
import numpy as np

from generate_color import noise

# width, height, shift in x and in y
CASES = [
    (64, 48, 5, -3), (65, 37, -4, 6), (45, 27, 3, 2), (75, 81, 0, 0), (90, 50, -30, 20),
    (61, 1, 4, 0), (2, 2, 0, 0), (1, 1, 0, 0),
]


def scene(w, h, dx, dy):
    """A picture of noise, and the same moved by (dx + 1/4, dy)."""
    size = 160
    big = noise(size * size).reshape(size, size).astype(np.float32)
    first = big[40 : 40 + h, 40 : 40 + w]
    y, x = 40 - dy, 40 - dx
    second = big[y : y + h, x : x + w] * 0.75 + big[y : y + h, x - 1 : x - 1 + w] * 0.25
    return first.copy(), second.astype(np.float32)


print("// width, height, shift in x and y, without a window, with one")
for w, h, dx, dy in CASES:
    a, b = scene(w, h, dx, dy)
    windows = [None] if min(w, h) < 2 else [None, cv2.createHanningWindow((w, h), cv2.CV_32F)]
    out = []
    for window in windows:
        (x, y), response = cv2.phaseCorrelate(a, b, window)
        y64 = cv2.phaseCorrelate(a.astype(float), b.astype(float), None if window is None else window.astype(float))
        assert np.allclose((x, y, response), (*y64[0], y64[1]), atol=1e-4), (x, y, response, y64)
        x -= cv2.getOptimalDFTSize(w) % 2 / 2
        y -= cv2.getOptimalDFTSize(h) % 2 / 2
        out.append(f"Some([{x:.7}, {y:.7}, {response:.7}])")
    print(f"    ({w}, {h}, {dx}, {dy}, {(out + ['None'])[0]}, {(out + ['None'])[1]}),")
print("// 5 x 4 window")
print(cv2.createHanningWindow((5, 4), cv2.CV_32F).ravel().tolist())
