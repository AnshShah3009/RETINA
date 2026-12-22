"""Reference values of cubecl_volume.rs for TV-L1 flow, from cv2.optflow.

usage: python tvl1_points.py
"""

import os

import cv2
import numpy as np


def tvl1(prev, nxt, scales, warps, outer, inner, median):
    # epsilon = 0 runs every iteration, as the GPU does. The name of the
    # keyword is misspelt in OpenCV.
    solver = cv2.optflow.DualTVL1OpticalFlow_create(
        epsilon=0,
        nscales=scales,
        warps=warps,
        outerIterations=outer,
        innnerIterations=inner,
        medianFiltering=median,
    )
    return solver.calc(prev, nxt, None)


def waves(w, h, dx, dy):
    """The function of the same name in cubecl_volume.rs, at level 0."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    x, y = x - dx, y - dy
    return (
        127.5
        + 50 * np.sin(x * 0.31) * np.cos(y * 0.27)
        + 50 * np.sin(x * 0.16 + y * 0.21)
        + 20 * np.cos(y * 0.7 - x * 0.12)
    )


def main():
    folder = os.path.join(os.path.dirname(__file__), "optical_flow")
    prev, nxt = [
        np.load(os.path.join(folder, f"dense_parity_frame{i}.npy")).astype(np.uint8)
        for i in (1, 2)
    ]
    print("OpenCV", cv2.__version__)
    for config in [(1, 1, 3, 7, 5), (1, 1, 2, 11, 3), (2, 1, 10, 30, 5), (5, 1, 10, 30, 5)]:
        flow = tvl1(prev, nxt, *config)
        print(config)
        for x, y in [(0, 0), (95, 79), (12, 9), (50, 40), (83, 20), (30, 70)]:
            print("    [%.6f, %.6f]," % tuple(flow[y, x]))

    # A side of one pixel makes OpenCV read past the frame.
    for h, w in [(2, 2), (3, 65), (67, 33)]:
        prev, nxt = [
            np.round(waves(w, h, dx, dy)).astype(np.uint8)
            for dx, dy in [(0, 0), (0.6, -0.35)]
        ]
        flow = tvl1(prev, nxt, 2, 1, 2, 11, 5)
        print((h, w))
        for y, x in [(h // 2, w // 2), (h - 1, w - 1)]:
            print("    [%.6f, %.6f]," % tuple(flow[y, x]))

    # OpenCV multiplies frames of floats by 255.
    shift = [0.6, -0.35]
    prev, nxt = [
        (waves(203, 151, *s) / 255).astype(np.float32) for s in [(0, 0), shift]
    ]
    off = np.linalg.norm(tvl1(prev, nxt, 5, 5, 10, 30, 5) - shift, axis=2)
    print("known shift, off by", off[20:-20, 20:-20].max())


if __name__ == "__main__":
    main()
