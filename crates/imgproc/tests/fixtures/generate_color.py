"""Reference values of tests/color_space_opencv_parity.rs.

Run with OpenCV 5.1 on x86-64 with AVX2: python3 generate_color.py
4.13 prints the same but for Oklab, which it does not have.
Prints Rust literals. Intel IPP is off, so the results are OpenCV's own.
"""
import cv2
import numpy as np

cv2.ipp.setUseIPP(False)
cv2.ocl.setUseOpenCL(False)


def checksum(a):
    """sum(byte[i] * ((i * 2654435761 + 1) mod 2^32)) mod 2^64."""
    a = np.ascontiguousarray(a).reshape(-1).view(np.uint8)
    total = 0
    for start in range(0, a.size, 1 << 24):
        part = a[start : start + (1 << 24)].astype(np.uint64)
        i = np.arange(start, start + part.size, dtype=np.uint64)
        total += int((part * ((i * 2654435761 + 1) & 0xFFFFFFFF)).sum(dtype=np.uint64))
    return total % (1 << 64)


def noise(n, bits=8):
    """The generator `noise` of the Rust test."""
    x, out = 1, []
    for _ in range(n):
        x = (x * 1103515245 + 12345) & 0xFFFFFFFF
        out.append(x >> (32 - bits))
    return np.array(out, np.uint8 if bits == 8 else np.uint16)


def floats(a, exact=False):
    return "[" + ", ".join(np.format_float_positional(v, trim="0") if exact else "%s" % float(f"{v:.7g}") for v in a) + "]"


def main():
    i = np.arange(1 << 24, dtype=np.uint32)
    every = np.stack([i >> 16, (i >> 8) & 255, i & 255], -1).astype(np.uint8)
    image = every.reshape(4096, 4096, 3)
    MODELS = ["Hsv", "HsvFull", "Hls", "HlsFull", "Lab", "Luv", "YCrCb", "Yuv", "Xyz"]
    if hasattr(cv2, "COLOR_RGB2Oklab"):
        MODELS.append("Oklab")


    def codes(model):
        name = {"Lab": "Lab", "Luv": "Luv", "YCrCb": "YCrCb", "Oklab": "Oklab"}.get(model, model.upper())
        if name.endswith("FULL"):
            name = name[:-4]
            return f"COLOR_RGB2{name}_FULL", f"COLOR_{name}2RGB_FULL"
        return f"COLOR_RGB2{name}", f"COLOR_{name}2RGB"


    print("// every 8-bit colour: model, to model, back")
    for m in MODELS:
        f, b = (checksum(cv2.cvtColor(image, getattr(cv2, c))) for c in codes(m))
        print(f"    (ColorModel::{m}, {f}, {b}),")

    # 16 pixels per row, twice, so that OpenCV's vector loops handle them all.
    rgb = np.array(
        [
            [0, 0, 0], [1, 1, 1], [0.5, 0.5, 0.5], [1, 0, 0],
            [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1],
            [1, 0, 1], [0.25, 0.5, 0.75], [0.9, 0.3, 0.1], [0.02, 0.01, 0.03],
            [0.001, 0.002, 0.003], [0.7, 0.71, 0.69], [0.123, 0.456, 0.789], [0.6, 0.2, 0.8],
        ],
        np.float32,
    )
    print("// f32: model, RGB to it, and that back to RGB")
    for m in MODELS:
        if m.endswith("Full"):
            continue
        f, b = codes(m)
        there = cv2.cvtColor(np.tile(rgb, (1, 2, 1)).reshape(1, 32, 3), getattr(cv2, f))
        back = cv2.cvtColor(there, getattr(cv2, b))
        # The way back from Oklab magnifies a rounded seventh digit near black.
        exact = m == "Oklab"
        print(f"    (ColorModel::{m}, {floats(there[0, :16].reshape(-1), exact)}, {floats(back[0, :16].reshape(-1), exact)}),")

    print("// 4:2:2 decode of every y, u, v, then encode of every colour")
    j = np.arange(1 << 23, dtype=np.uint32)
    y0, y1 = (j & 127) * 2, (j & 127) * 2 + 1
    u, v = (j >> 7) & 255, j >> 15
    for name, order in (("Yuyv", (y0, u, y1, v)), ("Uyvy", (u, y0, v, y1)), ("Yvyu", (y0, v, y1, u))):
        frame = np.stack(order, -1).astype(np.uint8).reshape(4096, 4096, 2)
        dec = checksum(cv2.cvtColor(frame, getattr(cv2, f"COLOR_YUV2RGB_{name.upper()}")))
        enc = checksum(cv2.cvtColor(image, getattr(cv2, f"COLOR_RGB2YUV_{name.upper()}")))
        print(f"    (Yuv422Layout::{name}, {dec}, {enc}),")

    print("// 4:2:0 encode of every colour")
    for name in ("I420", "Yv12"):
        print(f"    (Yuv420Layout::{name}, {checksum(cv2.cvtColor(image, getattr(cv2, f'COLOR_RGB2YUV_{name.upper()}')))}),")
    print("// 4:2:0 decode of noise, 70 x 6")
    frame = noise(70 * 9).reshape(9, 70)
    for name in ("Nv12", "Nv21", "I420", "Yv12"):
        print(f"    (Yuv420Layout::{name}, {checksum(cv2.cvtColor(frame, getattr(cv2, f'COLOR_YUV2RGB_{name.upper()}')))}),")

    print("// Bayer: width, height, pattern, u8, u16")
    for w, h in ((67, 41), (64, 20), (3, 3), (4, 3), (2, 7), (9, 2), (1, 1)):
        row = []
        for p in ("RGGB", "GRBG", "GBRG", "BGGR"):
            code = getattr(cv2, f"COLOR_Bayer{p}2RGB")
            row.append(tuple(checksum(cv2.cvtColor(noise(w * h, b).reshape(h, w), code)) for b in (8, 16)))
        print(f"    ({w}, {h}, {[tuple(r) for r in row]}),")


if __name__ == "__main__":
    main()
