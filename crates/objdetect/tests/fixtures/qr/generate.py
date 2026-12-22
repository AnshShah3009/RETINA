"""Regenerate the QR code fixtures of tests/qr.rs.

Run from this directory with OpenCV 5.1 and libqrencode's `qrencode` 4.1.1
(`python3 generate.py`). `symbols.png` holds the symbols, one pixel per
module and no quiet zone; each line of `symbols.txt` describes one:

    <writer> <x> <y> <version> <level> <mode> <characters>

The characters are `payload(mode, version, characters)`, which the test
repeats. OpenCV 5.1 writes version 21 with the last alignment pattern two
modules off (its table ends in 92, the standard's in 94), so that version
comes from qrencode only.
"""

import subprocess
import tempfile

import cv2
import numpy as np

E = cv2.QRCodeEncoder
ALNUM = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"
LEVELS = {
    "L": cv2.QRCODE_ENCODER_CORRECT_LEVEL_L,
    "M": cv2.QRCODE_ENCODER_CORRECT_LEVEL_M,
    "Q": cv2.QRCODE_ENCODER_CORRECT_LEVEL_Q,
    "H": cv2.QRCODE_ENCODER_CORRECT_LEVEL_H,
}


def payload(mode, version, n):
    """`n` characters: a different sequence for each version."""
    r = [(i * i * 7 + i * 31 + version * 17) for i in range(n)]
    if mode == "numeric":
        return bytes(48 + v % 10 for v in r)
    if mode == "alphanumeric":
        return bytes(ALNUM[v % 45] for v in r)
    if mode == "kanji":
        # Two-byte Shift JIS characters.
        return b"".join(bytes([0x89 + v % 22, 0x9F + v % 90]) for v in r)
    return bytes(33 + v % 94 for v in r)


def capacity(version, level, mode):
    """Characters of one segment that fit (ISO/IEC 18004 table 7), from trial."""
    lo, hi = 1, 7090
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if with_qrencode(version, level, mode, mid) is not None:
            lo = mid
        else:
            hi = mid - 1
    return lo


def with_qrencode(version, level, mode, n):
    flags = {"numeric": [], "alphanumeric": [], "byte": ["-8"], "kanji": ["-k"]}[mode]
    with tempfile.NamedTemporaryFile() as f:
        f.write(payload(mode, version, n))
        f.flush()
        run = subprocess.run(
            ["qrencode", "-t", "ASCII", "-m", "0", "-v", str(version), "-l", level, "-r", f.name, "-o", "-", *flags],
            capture_output=True,
        )
    if run.returncode != 0:
        return None
    rows = run.stdout.decode().splitlines()
    m = np.array([[c == "#" for c in row[::2]] for row in rows])
    return m if m.shape == (17 + 4 * version,) * 2 else None


def with_opencv(version, level, mode, n):
    p = E.Params()
    p.version = version
    p.correction_level = LEVELS[level]
    p.mode = {
        "numeric": cv2.QRCODE_ENCODER_MODE_NUMERIC,
        "alphanumeric": cv2.QRCODE_ENCODER_MODE_ALPHANUMERIC,
        "byte": cv2.QRCODE_ENCODER_MODE_BYTE,
        "kanji": cv2.QRCODE_ENCODER_MODE_KANJI,
        "utf8": cv2.QRCODE_ENCODER_MODE_ECI,
    }[mode]
    img = E.create(p).encode(payload(mode, version, n).decode("latin-1"))
    ys, xs = np.nonzero(img == 0)
    m = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] == 0
    assert m.shape == (17 + 4 * version,) * 2, (version, m.shape)
    return m


def main():
    print(cv2.__version__)
    symbols = []
    for v in range(1, 41):
        level = "LMQH"[v % 4]
        n = capacity(v, level, "byte")
        symbols.append(("qrencode", v, level, "byte", n, with_qrencode(v, level, "byte", n)))
    for v, mode in [(1, "numeric"), (9, "alphanumeric"), (10, "numeric"), (26, "alphanumeric"), (27, "numeric"), (3, "kanji"), (12, "kanji")]:
        n = capacity(v, "M", mode)
        symbols.append(("qrencode", v, "M", mode, n, with_qrencode(v, "M", mode, n)))
    for v in (1, 2, 5, 7, 10, 14, 27):
        for level in "LMQH":
            for mode in ("numeric", "alphanumeric", "byte", "utf8"):
                # Room for every level: a third of the bytes of level H.
                n = {1: 3, 2: 9, 5: 40, 7: 60, 10: 110, 14: 190, 27: 600}[v]
                if v in (14, 27) and mode != "byte":
                    continue
                symbols.append(("opencv", v, level, mode, n, with_opencv(v, level, mode, n)))

    # Shelves, tallest first.
    symbols.sort(key=lambda s: -s[1])
    width = 1000
    x = y = shelf = 0
    placed = []
    for s in symbols:
        side = s[5].shape[0]
        if x + side > width:
            x, y, shelf = 0, y + shelf, 0
        shelf = max(shelf, side)
        placed.append((x, y, s))
        x += side
    atlas = np.zeros((y + shelf, width), np.uint8)
    with open("symbols.txt", "w") as f:
        for x, y, (writer, v, level, mode, n, m) in placed:
            atlas[y : y + m.shape[0], x : x + m.shape[1]] = np.where(m, 0, 255)
            f.write(f"{writer} {x} {y} {v} {level} {mode} {n}\n")
    cv2.imwrite("symbols.png", atlas, [cv2.IMWRITE_PNG_BILEVEL, 1, cv2.IMWRITE_PNG_COMPRESSION, 9])


if __name__ == "__main__":
    main()
