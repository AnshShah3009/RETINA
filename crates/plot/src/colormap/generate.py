"""Writes maps.bin: 256 RGB entries for each map, in the order of `Colormap`.

The four perceptual maps are CC0 data from Matplotlib; jet and gray are defined
by a few line segments. The bytes are what Matplotlib 3.11 draws:

    python3 generate.py
"""

import pathlib

import matplotlib
import numpy as np

NAMES = ["viridis", "plasma", "inferno", "magma", "gray", "jet"]
tables = [matplotlib.colormaps[n](np.arange(256), bytes=True)[:, :3].tobytes() for n in NAMES]
pathlib.Path(__file__).with_name("maps.bin").write_bytes(b"".join(tables))
