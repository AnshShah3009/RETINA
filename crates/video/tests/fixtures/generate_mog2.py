"""Reference values of tests/mog2_opencv_parity.rs, OpenCV 5.1 (4.13 gives the same)."""
import cv2
import numpy as np

W, H, FRAMES = 61, 37, 60


def frame(t, channels):
    """The images of `frame` in the test."""
    y, x, c = np.meshgrid(np.arange(H), np.arange(W), np.arange(channels), indexing="ij")
    i = ((y * W + x) * channels + c).astype(np.uint64)
    n = (i + t * 65537) * 2654435761 % 2**32
    n = (n ^ (n >> 15)) * 2246822519 % 2**32 >> 29
    v = 40 + (x * 3 + y * 2 + c * 35) % 160
    v = np.where((x < 6) & (t // 3 % 2 == 1), v + 50, v)  # a flickering lamp
    if t >= 25:
        moving = (x >= t - 20) & (x < t - 6)
        v = np.where(moving & (y >= 8) & (y < 18), 235 - c * 60, v)  # an object
        v = np.where(moving & (y >= 18) & (y < 28), v * 7 // 10, v)  # its shadow
    return (v + n.astype(np.int64)).astype(np.uint8)


def checksum(masks):
    b = masks.reshape(-1).astype(object)
    return int(sum(int(v) * ((i * 2654435761 + 1) % 2**32) for i, v in enumerate(b))) % 2**64


print("OpenCV", cv2.__version__)
for channels, shadows, rate in (
    (1, True, -1), (3, True, -1), (3, False, -1), (4, True, -1), (3, True, 0.25), (1, True, 0), (3, True, 1),
):
    mog2 = cv2.createBackgroundSubtractorMOG2(40, 16, shadows)
    masks = np.stack([mog2.apply(frame(t, channels), learningRate=rate) for t in range(FRAMES)])
    counts = [int((masks[-1] == v).sum()) for v in (0, 127, 255)]
    print(f"    ({channels}, {str(shadows).lower()}, {float(rate)}, {checksum(masks)}, {counts}),")
