"""Regenerate the QR code views of tests/qr_detect.rs and OpenCV's answers.

Run from this directory with OpenCV 5.1 and libqrencode's `qrencode` 4.1.1
(`python3 generate_views.py`). Writes one `view_*.png` per case and `views.txt`:

    <file> <data> <8 true corner coordinates> <corners of OpenCV's
    QRCodeDetector, or 8 dashes when it does not read the code>
"""

import subprocess

import cv2
import numpy as np

# version, level, characters, module size in pixels, turn, tilt (degrees),
# direction of the tilt axis
CASES = [
    (1, "M", 14, 6.0, 0, 0, 0),
    (2, "L", 30, 5.0, 33, 0, 0),
    (3, "Q", 30, 5.0, 90, 25, 70),
    (5, "H", 40, 5.0, 200, 35, 20),
    (7, "M", 100, 4.5, 305, 40, 110),
    (8, "L", 150, 5.0, 140, 55, 45),
    (14, "Q", 250, 4.0, 15, 30, 160),
    (21, "M", 600, 3.0, 77, 20, 10),
]


def symbol(version, level, data):
    run = subprocess.run(
        ["qrencode", "-8", "-t", "ASCII", "-m", "4", "-v", str(version), "-l", level, "-o", "-", data],
        capture_output=True,
        check=True,
    )
    rows = run.stdout.decode().splitlines()
    return np.array([[0 if c == "#" else 255 for c in row[::2]] for row in rows], np.uint8)


def view(sym, module, turn, tilt, axis):
    """The symbol (quiet zone included) as a pinhole camera sees it, and the
    corners of the symbol proper."""
    n = sym.shape[0]
    size = int(np.ceil(n * module * (1.0 if turn == 0 else 1.42))) + 16
    f = 1.5 * size
    a = np.deg2rad(axis)
    r = cv2.Rodrigues(np.array([np.cos(a), np.sin(a), 0]) * np.deg2rad(tilt))[0]
    r = r @ cv2.Rodrigues(np.array([0, 0, np.deg2rad(turn)]))[0]

    def image(corner):
        p = r @ np.array([*(corner * n * module / 2), 0.0])
        return f * p[:2] / (f + p[2]) + (size - 1) / 2

    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
    outer = np.float32([image(c) for c in square])
    truth = np.array([image(c * (n - 8) / n) for c in square])
    s, ss = 8, 4
    big = cv2.resize(sym, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    m = cv2.getPerspectiveTransform((square.astype(np.float32) + 1) * n * s / 2 - 0.5, outer)
    up = np.array([[ss, 0, (ss - 1) / 2], [0, ss, (ss - 1) / 2], [0, 0, 1.0]])
    img = cv2.warpPerspective(big, up @ m, (size * ss, size * ss), flags=cv2.INTER_LINEAR, borderValue=230)
    img = cv2.GaussianBlur(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA), (0, 0), 0.7)
    return np.rint(25 + img * 0.8).astype(np.uint8), truth


def main():
    print(cv2.__version__)
    with open("views.txt", "w") as out:
        for i, (version, level, length, module, turn, tilt, axis) in enumerate(CASES):
            data = "".join(chr(97 + (k * k * 7 + k * 31 + version) % 26) for k in range(length))
            img, truth = view(symbol(version, level, data), module, turn, tilt, axis)
            name = f"view_{i}.png"
            cv2.imwrite(name, img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
            text, points, _ = cv2.QRCodeDetector().detectAndDecode(img)
            theirs = ["-"] * 8 if text != data else [f"{v:.3f}" for v in points.ravel()]
            out.write(" ".join([name, data, *(f"{v:.3f}" for v in truth.ravel()), *theirs]) + "\n")
            if text == data:
                err = np.linalg.norm(points.reshape(4, 2) - truth, axis=1)
                print(name, img.shape, "OpenCV corner errors", err.round(2))
            else:
                print(name, img.shape, "not read by OpenCV")


if __name__ == "__main__":
    main()
