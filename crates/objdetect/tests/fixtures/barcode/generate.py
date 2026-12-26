"""Regenerate the barcode fixtures of tests/barcode.rs and OpenCV's answers.

Run with OpenCV 5.1 and zxing-cpp 3.2 (`python3 generate.py`). Writes next to
this file:

- `symbols.txt`: `<kind>\t<text>\t<modules>`, 1 for a dark module, as zxing-cpp
  encodes the text;
- one `view_*.png` per view and `views.txt`:
  `<file> <kind> <text> <8 true corner coordinates> <what OpenCV's
  BarcodeDetector reads, or a dash>`.
"""

import os

import cv2
import numpy as np
import zxingcpp

SYMBOLS = [
    ("EAN13", "4006381333931"),
    ("EAN13", "9780201379624"),
    ("EAN13", "5901234123457"),
    ("EAN13", "1234567890128"),
    ("EAN13", "234567890123"),
    ("EAN13", "345678901234"),
    ("EAN13", "678901234567"),
    ("EAN13", "789012345678"),
    ("EAN13", "890123456789"),
    ("UPCA", "036000291452"),
    ("EAN8", "96385074"),
    ("EAN8", "12345670"),
    ("Code128", "Hello, World"),
    ("Code128", "0123456789"),
    ("Code128", "RETINA abc~"),
    ("Code39", "CODE 39-$/+%."),
    ("Code39", "0123456789"),
    ("Code39", "ABCDEFGHIJKLM"),
    ("Code39", "NOPQRSTUVWXYZ"),
]

# kind, text, pixels per module, turn and tilt in degrees, direction of the
# tilt axis, blur in modules, noise in grey levels, darkest light
VIEWS = [
    ("EAN13", "4006381333931", 2.0, 0, 0, 0, 0.0, 2, 1.0),
    ("EAN13", "5901234123457", 1.6, 33, 0, 0, 0.0, 8, 1.0),
    ("EAN8", "96385074", 2.6, 200, 0, 0, 0.0, 4, 0.4),
    ("UPCA", "036000291452", 2.2, 115, 40, 20, 0.0, 4, 1.0),
    ("EAN13", "9780201379624", 2.6, 290, 0, 0, 0.8, 4, 1.0),
    ("EAN13", "1234567890128", 1.0, 62, 0, 0, 0.0, 3, 1.0),
    ("EAN13", "8901234567890", 2.4, 171, 0, 0, 0.3, 40, 1.0),
    ("EAN13", "7890123456784", 2.2, 250, 60, 100, 0.0, 4, 0.7),
    ("Code128", "RETINA-128", 1.8, 140, 30, 60, 0.3, 6, 0.6),
    ("Code39", "RETINA 39", 1.8, 20, 30, 120, 0.3, 6, 0.6),
]


def modules(kind, text):
    code = zxingcpp.create_barcode(text, getattr(zxingcpp.BarcodeFormat, kind))
    image = np.array(zxingcpp.write_barcode_to_image(code, scale=1, add_hrt=False, add_quiet_zones=False))
    return image[len(image) // 4] < 128, code.text


def view(row, module, turn, tilt, axis, blur, noise, darkest, rng):
    """The code on a white label as a pinhole camera sees it, and the corners
    of its bars."""
    n, high, quiet, s, ss = len(row), 30, 11, 4, 4
    label = np.full((high + 10, n + 2 * quiet), 235, np.float32)
    label[5 : 5 + high, quiet : quiet + n] = np.where(row, 25, 235)
    label = np.kron(label, np.ones((s, s), np.float32))
    cell = 0.4 * n / high  # modules per row of the label
    size = int((n + 2 * quiet) * module * 1.1) + 16
    f = 2.0 * n * module
    a = np.deg2rad(axis)
    r = cv2.Rodrigues(np.array([np.cos(a), np.sin(a), 0]) * np.deg2rad(tilt))[0]
    r = r @ cv2.Rodrigues(np.array([0, 0, np.deg2rad(turn)]))[0]
    to_plane = np.array(
        [
            [module / s, 0, (0.5 / s - quiet - n / 2) * module],
            [0, cell * module / s, (0.5 / s - 5 - high / 2) * cell * module],
            [0, 0, 1.0],
        ]
    )
    c = (size - 1) / 2
    camera = np.array([[f, 0, c], [0, f, c], [0, 0, 1.0]])
    m = camera @ np.column_stack([r[:, 0], r[:, 1], [0, 0, f]]) @ to_plane
    up = np.array([[ss, 0, (ss - 1) / 2], [0, ss, (ss - 1) / 2], [0, 0, 1.0]])
    img = cv2.warpPerspective(label, up @ m, (size * ss, size * ss), flags=cv2.INTER_LINEAR, borderValue=170)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur * module * ss)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    img = img * np.linspace(1, darkest, size) + rng.normal(0, noise, img.shape)
    left, right, top, bottom = quiet * s, (quiet + n) * s, 5 * s, (5 + high) * s
    q = m @ np.array(
        [
            [left - 0.5, right - 0.5, right - 0.5, left - 0.5],
            [top - 0.5, top - 0.5, bottom - 0.5, bottom - 0.5],
            [1, 1, 1, 1],
        ]
    )
    return np.clip(np.rint(img), 0, 255).astype(np.uint8), (q[:2] / q[2]).T


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    print(cv2.__version__)
    with open("symbols.txt", "w") as out:
        for kind, text in SYMBOLS:
            row, text = modules(kind, text)
            out.write(f"{kind}\t{text}\t{''.join('01'[int(m)] for m in row)}\n")
    rng = np.random.default_rng(7)
    detector = cv2.barcode.BarcodeDetector()
    with open("views.txt", "w") as out:
        for i, (kind, text, *how) in enumerate(VIEWS):
            row, _ = modules(kind, text)
            img, truth = view(row, *how, rng)
            name = f"view_{i}.png"
            cv2.imwrite(name, img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
            texts = [t for t in detector.detectAndDecodeWithType(img)[1] if t]
            theirs = texts[0] if texts else "-"
            fields = [name, kind, text.replace(" ", "_"), *(f"{v:.3f}" for v in truth.ravel()), theirs]
            out.write(" ".join(fields) + "\n")
            print(name, img.shape, kind, text, "OpenCV:", theirs)


if __name__ == "__main__":
    main()
