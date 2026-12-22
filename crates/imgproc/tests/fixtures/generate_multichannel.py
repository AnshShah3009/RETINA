"""Reference values of tests/multichannel_filters.rs, OpenCV 4.13 and 5.1 (equal).

Blurs and warps run on float32 images and are rounded here: the 8-bit code of
OpenCV uses fixed-point weights, which the filters under test do not.
"""
import cv2
import numpy as np

from generate_color import checksum, noise

W, H = 61, 47
CONSTANT, REPLICATE, REFLECT, REFLECT_101 = 0, 1, 2, 4


def rounded(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def results(img):
    real = img.astype(np.float32)
    yield "box_blur 5", cv2.blur(img, (5, 5))
    yield "box_blur 7 reflect", cv2.blur(img, (7, 7), borderType=REFLECT)
    k = np.float32([1, 2, 5, 2, 1]) / 16
    kx = np.float32([-1, 0, 2]) / 4
    yield "separable", rounded(cv2.sepFilter2D(real, -1, kx, k, borderType=REFLECT_101))
    yield "convolve reflect", rounded(cv2.filter2D(real, -1, np.outer(k, kx), borderType=REFLECT))
    cross = np.zeros((5, 7), np.uint8)
    cross[2], cross[:, 3] = 1, 1
    for border, name in ((REPLICATE, "replicate"), (CONSTANT, "constant")):
        for shape, kernel in ("cross", cross), ("rect", np.ones((5, 7), np.uint8)):
            args = dict(iterations=1, borderType=border, borderValue=(90,) * 4)
            yield f"dilate {shape} {name}", cv2.dilate(img, kernel, **args)
            yield f"erode {shape} {name}", cv2.erode(img, kernel, **args)
    x, y = np.meshgrid(np.arange(70, dtype=np.float32), np.arange(50, dtype=np.float32))
    mx, my = x * 0.875 - 2.25 + y * 0.125, y * 1.125 - 4.5
    affine = np.float32([[2, 0, 1.5], [0, 2, -20.5]])
    perspective = np.vstack([affine, np.float32([0, 0, 1])])
    for border, name in ((CONSTANT, "constant"), (REFLECT_101, "reflect 101")):
        args = dict(borderMode=border, borderValue=(90,) * 4)
        for flag, inter in ((cv2.INTER_NEAREST, "nearest"), (cv2.INTER_LINEAR, "linear")):
            yield f"remap {inter} {name}", rounded(cv2.remap(real, mx, my, flag, **args))
        yield f"warp_affine {name}", rounded(cv2.warpAffine(real, affine, (70, 50), **args))
        yield f"warp_perspective {name}", rounded(cv2.warpPerspective(real, perspective, (70, 50), **args))


by_channels = [dict(results(noise(W * H * c).reshape(H, W, c).squeeze(2 if c == 1 else ()))) for c in (1, 3, 4)]
for name in by_channels[0]:
    print(f"    (\"{name}\", {[checksum(r[name]) for r in by_channels]}),")
