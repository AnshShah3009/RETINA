"""Writes regular.bin and bold.bin: glyph outlines of DejaVu Sans for font.rs.

Uses the fonts that ship with Matplotlib (3.11 here, DejaVu 2.35) and fontTools:

    python3 generate.py

Layout, little-endian:
    u16 glyph count
    per glyph, sorted by code point: u32 code point, u16 advance, u32 offset
    at each offset: u8 contour count, then per contour
        u16 point count, then per point: i16 x, i16 y, u8 on-curve
Offsets count from the end of the table. Coordinates are font units, 2048 per em.
"""

import pathlib
import struct

import matplotlib
from fontTools.ttLib import TTFont

FONTS = pathlib.Path(matplotlib.get_data_path()) / "fonts/ttf"
HERE = pathlib.Path(__file__).parent

LATIN = [*range(0x20, 0x7F), *range(0xA0, 0x100)]
GREEK = [*range(0x391, 0x3AA), *range(0x3B1, 0x3CA)]
SYMBOLS = [ord(c) for c in "–—‘’“”…•−√∞≈≠≤≥∂∑∫→←↑↓€⁰⁴⁵⁶⁷⁸⁹⁻₀₁₂₃₄₅₆₇₈₉"]


def write(source, target, code_points):
    font = TTFont(FONTS / source)
    assert font["head"].unitsPerEm == 2048
    cmap, glyf, metrics = font.getBestCmap(), font["glyf"], font["hmtx"]
    table, data = b"", b""
    # U+FFFD stands for every character that is not in the table.
    code_points = sorted({c for c in code_points if c in cmap} | {0xFFFD})
    for c in code_points:
        name = cmap[c]
        table += struct.pack("<IHI", c, metrics[name][0], len(data))
        points, ends, flags = glyf[name].getCoordinates(glyf)
        data += struct.pack("<B", len(ends))
        start = 0
        for end in ends:
            data += struct.pack("<H", end + 1 - start)
            for i in range(start, end + 1):
                data += struct.pack("<hhB", *map(int, points[i]), flags[i] & 1)
            start = end + 1
    (HERE / target).write_bytes(struct.pack("<H", len(code_points)) + table + data)


write("DejaVuSans.ttf", "regular.bin", LATIN + GREEK + SYMBOLS)
write("DejaVuSans-Bold.ttf", "bold.bin", LATIN + GREEK)
