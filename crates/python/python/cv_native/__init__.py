"""Computer vision in Rust with NumPy arrays.

One submodule per domain. Images are ``(H, W)`` or ``(H, W, C)`` arrays, points are
``(N, 3)``, and no function converts a dtype behind your back: a wrong dtype raises
``TypeError``, a wrong shape ``ValueError``.

>>> import cv_native
>>> cv_native.runtime.get_device()
'auto'
"""

from . import (
    calib,
    dnn,
    features,
    geometry,
    imgproc,
    io,
    localization,
    objdetect,
    optimize,
    photo,
    runtime,
    sfm,
    signal,
    slam,
    stereo,
    video,
)
from ._native import __version__

__all__ = [
    "__version__",
    "calib",
    "dnn",
    "features",
    "geometry",
    "imgproc",
    "io",
    "localization",
    "objdetect",
    "optimize",
    "photo",
    "runtime",
    "sfm",
    "signal",
    "slam",
    "stereo",
    "video",
]
