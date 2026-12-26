"""Regenerate the OpenCV 5.1 reference of tests/charuco_opencv.rs.

Run from this directory with OpenCV 5.1 (`python3 generate_charuco.py`). Writes
`charuco_legacy_5x4.png`, `charuco_legacy_4x6_ids.png` and
`charuco_blurred.png`, and prints the corners the test embeds.
"""

import cv2
import numpy as np

A = cv2.aruco
DICT = A.getPredefinedDictionary(A.DICT_4X4_50)


def corners(board, image, **settings):
    params = A.DetectorParameters()
    for name, value in settings.items():
        setattr(params, name, value)
    points, ids, _, _ = A.CharucoDetector(board, A.CharucoParameters(), params).detectBoard(image)
    if ids is None:
        return []
    return list(zip(ids.ravel().tolist(), points.reshape(-1, 2).tolist()))


def show(title, found):
    print("//", title)
    for i, (x, y) in found:
        print(f"({i}, ({round(x, 4)}, {round(y, 4)})),")


# Boards of OpenCV before 4.6: with an even number of rows the top-left
# square is white and holds the first marker.
board = A.CharucoBoard((5, 4), 1.0, 0.75, DICT)
board.setLegacyPattern(True)
image = board.generateImage((280, 230), None, 20, 1)
cv2.imwrite("charuco_legacy_5x4.png", image)
show("legacy 5x4", corners(board, image))
show("legacy 5x4 read as a present-day board", corners(A.CharucoBoard((5, 4), 1.0, 0.75, DICT), image))

# The same with marker ids 20..31.
board = A.CharucoBoard((4, 6), 0.03, 0.02, DICT, np.arange(20, 32))
board.setLegacyPattern(True)
image = board.generateImage((200, 280), None, 20, 1)
cv2.imwrite("charuco_legacy_4x6_ids.png", image)
show("legacy 4x6, ids from 20", corners(board, image))

# A blurred, tilted board: here the sub-pixel settings matter.
board = A.CharucoBoard((5, 4), 1.0, 0.75, DICT)
image = board.generateImage((300, 240), None, 10, 1)
src = np.float32([[0, 0], [300, 0], [300, 240], [0, 240]])
dst = np.float32([[45, 30], [280, 55], [300, 215], [25, 200]])
image = cv2.warpPerspective(image, cv2.getPerspectiveTransform(src, dst), (320, 240), borderValue=255)
image = cv2.GaussianBlur(image, (0, 0), 1.6)
cv2.imwrite("charuco_blurred.png", image)
show("blurred, default settings", corners(board, image))
show("blurred, one iteration", corners(board, image, cornerRefinementMaxIterations=1))
show(
    "blurred, 100 iterations to 1e-4",
    corners(board, image, cornerRefinementMaxIterations=100, cornerRefinementMinAccuracy=1e-4),
)
