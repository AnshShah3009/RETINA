"""Recomputes the reference corners of ../corner_subpix_opencv_parity.rs.

Reads the CASES table of the test, renders every image with the same integer
and IEEE arithmetic, refines the start points with cv2.cornerSubPix (once
with Intel IPP disabled, once with the default settings) and rewrites the
`no_ipp` and `ipp_differs` rows in place.

    python generate_corner_subpix.py     # cv2 5.1.0
"""

import pathlib
import re

import cv2
import numpy as np

ROTS = [(1, 0, 1), (4, 3, 5), (12, 5, 13), (15, 8, 17), (21, 20, 29), (3, -4, 5), (24, -7, 25)]
SUB, LAT = 4, 3
FIELDS = re.compile(
    r"w: (\d+), h: (\d+), rot: (\d+), cell: ([\d.]+), cx: ([\d.]+), cy: ([\d.]+), "
    r"lo: (\d+), hi: (\d+), marker: (\w+), blur: (\d+), noise: (\d+), seed: (\d+), "
    r"margin: ([\d.]+), spread: (\d+), win: \((\d+), (\d+)\), "
    r"zero_zone: (None|Some\(\((\d+), (\d+)\)\)), "
    r"criteria: \((None|Some\((\d+)\)), (None|Some\(([\d.e+-]+)\))\)"
)


def lcg(s):
    return (s * 1664525 + 1013904223) & 0xFFFFFFFF


def render(w, h, rot, cell, cx, cy, lo, hi, marker, blur, noise, seed):
    a, b, r = ROTS[rot]
    cs, sn = a / r, b / r
    x = np.arange(w, dtype=np.float64)[None, :]
    y = np.arange(h, dtype=np.float64)[:, None]
    count = np.zeros((h, w), np.int64)
    for j in range(SUB):
        for i in range(SUB):
            px = x - 0.5 + (i + 0.5) / SUB - cx
            py = y - 0.5 + (j + 0.5) / SUB - cy
            u = (cs * px + sn * py) / cell
            v = (-sn * px + cs * py) / cell
            fu, fv = np.floor(u), np.floor(v)
            white = np.mod(fu + fv, 2) == 0
            if marker:
                du, dv = u - fu, v - fv
                white &= ~((0.25 <= du) & (du < 0.75) & (0.25 <= dv) & (dv < 0.75))
            count += white
    img = lo + (hi - lo) * count // (SUB * SUB)
    for _ in range(blur):
        p = np.pad(img, 1, mode="edge")
        rows = p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]
        img = (rows[:-2] + 2 * rows[1:-1] + rows[2:] + 8) // 16
    if noise:
        s = seed
        flat = img.ravel()
        for k in range(flat.size):
            s = lcg(s)
            flat[k] = min(max(int(flat[k]) + (s >> 24) % (2 * noise + 1) - noise, 0), 255)
        img = flat.reshape(h, w)
    return img.astype(np.uint8)


def starts(w, h, rot, cell, cx, cy, seed, margin, spread):
    a, b, r = ROTS[rot]
    cs, sn = a / r, b / r
    s = seed ^ 0x5A5A5A5A
    m = 2 * spread + 1
    out = []
    for j in range(-LAT, LAT + 1):
        for i in range(-LAT, LAT + 1):
            x = cx + cell * (cs * i - sn * j)
            y = cy + cell * (sn * i + cs * j)
            if margin <= x < w - margin and margin <= y < h - margin:
                s = lcg(s)
                sx = x + ((s >> 24) % m - spread) * 0.25
                s = lcg(s)
                sy = y + ((s >> 24) % m - spread) * 0.25
                if 0 <= sx < w and 0 <= sy < h:
                    out.append((sx, sy))
    return np.array(out, np.float32).reshape(-1, 1, 2)


def refine(img, pts, win, zero, criteria, ipp):
    cv2.ipp.setUseIPP(ipp)
    return cv2.cornerSubPix(img, pts.copy(), win, zero, criteria).reshape(-1, 2).view(np.uint32)


def main():
    print(cv2.__version__)
    path = pathlib.Path(__file__).resolve().parent.parent / "corner_subpix_opencv_parity.rs"
    lines = path.read_text().split("\n")
    for n, line in enumerate(lines):
        if not line.startswith("    Case {"):
            continue
        g = FIELDS.search(line).groups()
        w, h, rot, lo, hi, blur, noise, seed, spread = (
            int(g[k]) for k in (0, 1, 2, 6, 7, 9, 10, 11, 13)
        )
        cell, cx, cy, margin = (float(g[k]) for k in (3, 4, 5, 12))
        img = render(w, h, rot, cell, cx, cy, lo, hi, g[8] == "true", blur, noise, seed)
        pts = starts(w, h, rot, cell, cx, cy, seed, margin, spread)
        win = (int(g[14]), int(g[15]))
        zero = (-1, -1) if g[16] == "None" else (int(g[17]), int(g[18]))
        kind = (cv2.TERM_CRITERIA_COUNT if g[20] else 0) | (cv2.TERM_CRITERIA_EPS if g[22] else 0)
        criteria = (kind, int(g[20] or 0), float(g[22] or 0))
        plain = refine(img, pts, win, zero, criteria, False)
        ipp = refine(img, pts, win, zero, criteria, True)
        bits = ", ".join(f"0x{v:08x}" for v in plain.ravel())
        differ = ", ".join(
            f"({k}, 0x{i[0]:08x}, 0x{i[1]:08x})"
            for k, (p, i) in enumerate(zip(plain, ipp))
            if (p != i).any()
        )
        end = lines[n + 2][lines[n + 2].index("]") + 1 :]
        lines[n + 1] = f"        no_ipp: &[{bits}],"
        lines[n + 2] = f"        ipp_differs: &[{differ}]{end}"
    path.write_text("\n".join(lines))


main()
