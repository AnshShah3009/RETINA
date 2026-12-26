"""Reference values of tests/calibration_photos.rs, made with cv2 5.1.0.

    python chessboard_photos_cv2.py <folder with left01.jpg ... right14.jpg> > chessboard_photos_cv2.txt

The photos are those of OpenCV's samples/data, 13 of each camera of a stereo
pair with a 9x6 board. `left` and `right` lines hold the 54 corners of a photo
from cv2.findChessboardCorners and cv2.cornerSubPix, rounded to 1/64 pixel. The
others hold, for each set of flags, the reprojection error, fx, fy, cx, cy and
the 14 coefficients that cv2.calibrateCamera finds for the left and the right
camera, all with tight criteria, and the reprojection error, rotation vector and
translation of the rig, in squares. cv2.stereoCalibrate finds the rig, but stops
in the flat valleys of these models up to 7e-7 pixels above the minimum, so
scipy.optimize.least_squares goes on from there with cv2.projectPoints.
"""

import glob
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

SIZE = (640, 480)
TIGHT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 3000, 1e-15)
BOARD = np.array([[x, y, 0] for y in range(6) for x in range(9)], np.float32)
MODELS = {
    "brown": 0,
    "rational": cv2.CALIB_RATIONAL_MODEL,
    "rational_fix_k5_k6": cv2.CALIB_RATIONAL_MODEL | cv2.CALIB_FIX_K5 | cv2.CALIB_FIX_K6,
    "thin_prism": cv2.CALIB_THIN_PRISM_MODEL,
    "tilted": cv2.CALIB_TILTED_MODEL,
}
FREE = {
    "brown": [0, 1, 2, 3, 4],
    "rational_fix_k5_k6": [0, 1, 2, 3, 4, 5],
    "thin_prism": [0, 1, 2, 3, 4, 8, 9, 10, 11],
    "tilted": [0, 1, 2, 3, 4, 12, 13],
}


def out(name, *values):
    print(name, *(f"{v:.10g}" for a in values for v in np.asarray(a, float).ravel()))


def corners(path):
    image = cv2.imread(path, 0)
    _, found = cv2.findChessboardCorners(image, (9, 6))
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-3)
    found = cv2.cornerSubPix(image, found, (11, 11), (-1, -1), criteria)
    return np.float32(np.round(found.reshape(-1, 2) * 64) / 64)


def rig_minimum(found, views, free):
    """Error, rotation vector and translation of the best rig near that of cv2.stereoCalibrate."""
    board = BOARD.astype(float)
    camera = 4 + len(free)  # The parameters: both cameras, the rig, the board in each left view.
    x = []
    for k, lens in (found[1:3], found[3:5]):
        x += [k[0, 0], k[1, 1], k[0, 2], k[1, 2], *np.pad(lens.ravel(), (0, 14 - lens.size))[free]]
    x += [*cv2.Rodrigues(found[5])[0].ravel(), *found[6].ravel()]
    for photo in views["left"]:
        x += [v for part in cv2.solvePnP(board, photo, *found[1:3])[1:] for v in part.ravel()]

    def errors(x, derivatives=False):
        rows, slopes = [], []
        rig = 2 * camera
        for view in range(len(views["left"])):
            at = rig + 6 + 6 * view
            for side, photos in enumerate(views.values()):
                first = side * camera
                fx, fy, cx, cy, *c = x[first : first + camera]
                lens = np.zeros(14)
                lens[free] = c
                pose, by_board, by_rig = x[at : at + 6], np.eye(6), np.zeros((6, 6))
                if side:
                    r, t, rr1, rt1, rr2, rt2, tr1, tt1, tr2, tt2 = cv2.composeRT(
                        pose[:3], pose[3:], x[rig : rig + 3], x[rig + 3 : rig + 6]
                    )
                    pose = np.concatenate([r, t]).ravel()
                    by_board = np.block([[rr1, rt1], [tr1, tt1]])
                    by_rig = np.block([[rr2, rt2], [tr2, tt2]])
                k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
                pixels, slope = cv2.projectPoints(board, pose[:3], pose[3:], k, lens)
                rows.append((pixels.reshape(-1, 2) - photos[view]).ravel())
                row = np.zeros((len(slope), len(x)))
                row[:, first : first + camera] = slope[:, [6, 7, 8, 9, *(10 + i for i in free)]]
                row[:, at : at + 6] = slope[:, :6] @ by_board
                row[:, rig : rig + 6] = slope[:, :6] @ by_rig
                slopes.append(row)
        return np.vstack(slopes) if derivatives else np.concatenate(rows)

    best = least_squares(
        errors, x, lambda x: errors(x, True), method="lm", x_scale="jac", ftol=1e-15, xtol=1e-15, gtol=1e-15
    )
    rms = np.sqrt(4 * best.cost / best.fun.size)
    assert rms <= found[0]
    return rms, best.x[2 * camera : 2 * camera + 6]


views = {s: [corners(p) for p in sorted(glob.glob(f"{sys.argv[1]}/{s}*.jpg"))] for s in ("left", "right")}
for side, photos in views.items():
    for photo in photos:
        out(side, photo)

boards = [BOARD] * len(views["left"])
for name, flags in MODELS.items():
    cameras = []
    for side, photos in views.items():
        rms, k, lens, _, _ = cv2.calibrateCamera(boards, photos, SIZE, None, None, flags=flags, criteria=TIGHT)
        lens = np.pad(lens.ravel(), (0, 14 - lens.size))
        out(f"{name}.{side}", rms, k[0, 0], k[1, 1], k[0, 2], k[1, 2], lens)
        cameras += [k, lens]
    if name == "rational":  # the left lens has a pole, so there is nothing to compare
        continue
    found = cv2.stereoCalibrate(
        boards, *views.values(), *cameras, SIZE, flags=flags | cv2.CALIB_USE_INTRINSIC_GUESS, criteria=TIGHT
    )  # fmt: skip
    out(f"{name}.rig", *rig_minimum(found, views, FREE[name]))

# Two photos and a camera from elsewhere, with everything fixed but the focal length and k1.
guess = np.array([[500.0, 0, 330], [0, 500, 240], [0, 0, 1]])
flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_RATIONAL_MODEL
flags |= cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5 | cv2.CALIB_FIX_K6
flags |= cv2.CALIB_FIX_TANGENT_DIST
start = np.array([-0.1, 0.02, 1e-3, -1e-3, 0, 0.05, 0.01, 0])
rms, k, lens, _, _ = cv2.calibrateCamera(
    boards[:2], views["left"][:2], SIZE, guess, start, flags=flags, criteria=TIGHT
)  # fmt: skip
out("guess", rms, k[0, 0], k[1, 1], k[0, 2], k[1, 2], np.pad(lens.ravel(), (0, 14 - lens.size)))
