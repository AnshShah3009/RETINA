"""Print what OpenCV 5.1.0 decodes from two .splat records, for tests/splat_files.rs."""
import struct
import cv2
import numpy as np

RECORDS = [
    struct.pack("<6f8B", 1.5, -2.25, 3.0, 0.5, 0.02, 1.25, 255, 128, 0, 200, 220, 166, 90, 140),
    # No rotation at all: OpenCV takes it for the identity.
    struct.pack("<6f8B", 0.0, 1e6, -1e-6, 0.1, 0.2, 0.3, 1, 2, 3, 0, 128, 128, 128, 128),
]
print(cv2.__version__)
out = np.empty(0)
out = cv2.decodeGaussianSplatsPacked(np.frombuffer(b"".join(RECORDS), np.uint8))
names = ["GAUSSIAN_SPLAT_POS", "GAUSSIAN_SPLAT_COV", "GAUSSIAN_SPLAT_RGB", "GAUSSIAN_SPLAT_ALPHA"]
print({n: getattr(cv2, n) for n in names})
for row in out:
    print([float(np.format_float_positional(v)) for v in row])
