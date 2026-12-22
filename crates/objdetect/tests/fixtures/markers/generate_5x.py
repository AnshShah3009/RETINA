"""Regenerate the OpenCV 5.1 reference fixtures of tests/markers_opencv_parity.rs.

Run from this directory with OpenCV 5.1 (`python3 generate_5x.py`). Writes
`damaged_scene.png`, `charuco_view.png` and `flipped_cells.txt`, and prints the dictionary table,
the detections in the PNG scenes and the ChArUco corners the test embeds.

The scenes of `generate.py` are only read here: `warpPerspective` differs
between 4.13 and 5.1, so they stay as 4.13 drew them.
"""

import cv2
import numpy as np

from generate import fnv1a, scene

A = cv2.aruco

DICTS = [
    ("Dict4x4_50", A.DICT_4X4_50),
    ("Dict4x4_100", A.DICT_4X4_100),
    ("Dict4x4_250", A.DICT_4X4_250),
    ("Dict4x4_1000", A.DICT_4X4_1000),
    ("Dict5x5_50", A.DICT_5X5_50),
    ("Dict5x5_100", A.DICT_5X5_100),
    ("Dict5x5_250", A.DICT_5X5_250),
    ("Dict5x5_1000", A.DICT_5X5_1000),
    ("Dict6x6_50", A.DICT_6X6_50),
    ("Dict6x6_100", A.DICT_6X6_100),
    ("Dict6x6_250", A.DICT_6X6_250),
    ("Dict6x6_1000", A.DICT_6X6_1000),
    ("Dict7x7_50", A.DICT_7X7_50),
    ("Dict7x7_100", A.DICT_7X7_100),
    ("Dict7x7_250", A.DICT_7X7_250),
    ("Dict7x7_1000", A.DICT_7X7_1000),
    ("ArucoOriginal", A.DICT_ARUCO_ORIGINAL),
    ("ArucoMip36h12", A.DICT_ARUCO_MIP_36h12),
    ("AprilTag16h5", A.DICT_APRILTAG_16h5),
    ("AprilTag25h9", A.DICT_APRILTAG_25h9),
    ("AprilTag36h10", A.DICT_APRILTAG_36h10),
    ("AprilTag36h11", A.DICT_APRILTAG_36h11),
]


def checksum(d):
    """FNV-1a over every marker's payload grid (row-major, 1 = white)."""
    h = 0xCBF29CE484222325
    for i in range(d.bytesList.shape[0]):
        bits = d.getBitsFromByteList(d.bytesList[i : i + 1], d.markerSize)
        h = fnv1a(bits.ravel().tolist(), h)
    return h


def damaged(d, mid, cell, flips):
    """Marker `mid` at `cell` pixels per cell with the payload cells
    `(7 k + 3) mod n`, `k < flips`, inverted (n = payload cells)."""
    s = d.markerSize
    img = d.generateImageMarker(mid, cell * (s + 2))
    for k in range(flips):
        c = (7 * k + 3) % (s * s)
        y, x = (c // s + 1) * cell, (c % s + 1) * cell
        img[y : y + cell, x : x + cell] = 255 - img[y : y + cell, x : x + cell]
    return img


def detections(d, img):
    corners, ids, conf, _ = A.ArucoDetector(d).detectMarkersWithConfidence(img)
    if ids is None or len(ids) == 0:
        return []
    return sorted(zip(ids.ravel().tolist(), [c.reshape(4, 2).tolist() for c in corners], conf.ravel().tolist()))


def flipped_cells():
    """`<dictionary> <id> <flipped cells> <found id or -> <confidence>`."""
    rows = []
    for name, const in DICTS:
        d = A.getPredefinedDictionary(const)
        n = d.bytesList.shape[0]
        for mid in (0, n // 2, n - 1):
            for flips in range(d.maxCorrectionBits + 3):
                img = damaged(d, mid, 10, flips)
                img = cv2.copyMakeBorder(img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
                det = detections(d, img)
                assert len(det) <= 1
                found = f"{det[0][0]} {det[0][2]:.6f}" if det else "- 0"
                rows.append(f"{name} {mid} {flips} {found}\n")
    with open("flipped_cells.txt", "w") as f:
        f.writelines(rows)


def main():
    print(cv2.__version__)
    print("// variant, side, markers, maxCorrectionBits, checksum")
    for name, const in DICTS:
        d = A.getPredefinedDictionary(const)
        print(f"(ArucoDictionary::{name}, {d.markerSize}, {d.bytesList.shape[0]}, {d.maxCorrectionBits}, 0x{checksum(d):016x}),")

    flipped_cells()

    # Markers of several dictionaries, some with flipped cells, turned, seen
    # in perspective, blurred.
    canvas = np.full((480, 640), 255, np.uint8)
    placed = [
        (A.DICT_APRILTAG_36h11, 17, 3, 0),
        (A.DICT_APRILTAG_36h10, 2000, 2, 1),
        (A.DICT_APRILTAG_25h9, 8, 2, 2),
        (A.DICT_APRILTAG_16h5, 21, 1, 3),
        (A.DICT_ARUCO_MIP_36h12, 200, 3, 0),
        (A.DICT_7X7_1000, 777, 3, 1),
        (A.DICT_6X6_1000, 640, 2, 2),
        (A.DICT_ARUCO_ORIGINAL, 1023, 0, 3),
        (A.DICT_5X5_1000, 512, 1, 0),
        (A.DICT_4X4_1000, 999, 0, 1),
        (A.DICT_7X7_50, 49, 5, 2),
        (A.DICT_APRILTAG_36h11, 400, 4, 3),
    ]
    for i, (const, mid, flips, turns) in enumerate(placed):
        d = A.getPredefinedDictionary(const)
        img = np.rot90(damaged(d, mid, 96 // (d.markerSize + 2), flips), turns)
        y, x = 40 + 145 * (i // 4), 40 + 150 * (i % 4)
        canvas[y : y + img.shape[0], x : x + img.shape[1]] = img
    src = np.float32([[0, 0], [639, 0], [639, 479], [0, 479]])
    dst = src + np.float32([[30, 12], [-18, 40], [-6, -14], [9, -31]])
    img = cv2.warpPerspective(canvas, cv2.getPerspectiveTransform(src, dst), (640, 480), borderValue=255)
    img = cv2.GaussianBlur(img, (0, 0), 1.6)
    cv2.imwrite("damaged_scene.png", img)

    for png in ("damaged_scene.png", "aruco_scene.png", "apriltag_scene.png"):
        img = cv2.imread(png, 0)
        print("//", png)
        for name, const in DICTS:
            for mid, c, conf in detections(A.getPredefinedDictionary(const), img):
                pts = ", ".join(f"({x:.1f}, {y:.1f})" for x, y in c)
                print(f"(ArucoDictionary::{name}, {mid}, [{pts}], {conf:.6f}),")

    b = A.CharucoBoard((5, 7), 0.04, 0.03, A.getPredefinedDictionary(A.DICT_4X4_50))
    img = cv2.copyMakeBorder(b.generateImage((200, 280)), 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    corners, ids, _, _ = A.CharucoDetector(b).detectBoard(img)
    print("// charuco corners, board in a 20 px frame")
    for c, i in sorted(zip(corners.reshape(-1, 2).tolist(), ids.ravel().tolist()), key=lambda t: t[1]):
        print(f"({i}, ({c[0]:.4f}, {c[1]:.4f})),")

    # Another board seen in perspective, blurred, with a marker covered.
    b = A.CharucoBoard((7, 5), 0.035, 0.021, A.getPredefinedDictionary(A.DICT_6X6_250))
    img = cv2.copyMakeBorder(b.generateImage((560, 400)), 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    img[205:275, 285:355] = 128
    src = np.float32([[0, 0], [639, 0], [639, 479], [0, 479]])
    dst = src + np.float32([[60, 25], [-20, 70], [-55, -10], [15, -45]])
    img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (640, 480), borderValue=255)
    cv2.imwrite("charuco_view.png", cv2.GaussianBlur(img, (0, 0), 1.1))
    corners, ids, _, _ = A.CharucoDetector(b).detectBoard(cv2.imread("charuco_view.png", 0))
    print("// charuco_view.png")
    for c, i in sorted(zip(corners.reshape(-1, 2).tolist(), ids.ravel().tolist()), key=lambda t: t[1]):
        print(f"({i}, ({c[0]:.4f}, {c[1]:.4f})),")


if __name__ == "__main__":
    main()
