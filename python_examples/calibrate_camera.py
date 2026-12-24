"""Calibrate a camera from photos of a chessboard, then take its lens out of an image."""

import numpy as np
from cv_native import calib

SIZE = (640, 480)
PATTERN = (9, 6)  # inner corners
SQUARE = 0.03  # metres
# What the calibration has to find.
CAMERA = np.array([[560.0, 0, 325], [0, 558, 236], [0, 0, 1]])
LENS = np.array([-0.28, 0.08, 0.0005, -0.0004, 0.0])


def tilt(x, y, z):
    """Turns about the three axes, in radians, one after the other."""
    (a, b, c), (d, e, f) = np.cos([x, y, z]), np.sin([x, y, z])
    about_x = np.array([[1, 0, 0], [0, a, -d], [0, d, a]])
    about_y = np.array([[b, 0, e], [0, 1, 0], [-e, 0, b]])
    about_z = np.array([[c, -f, 0], [f, c, 0], [0, 0, 1]])
    return about_z @ about_y @ about_x


def photograph(pose, rays, rng):
    """Stands in for a photo: what the camera sees of a board with this pose."""
    to_board = np.linalg.inv(pose[:3][:, [0, 1, 3]])
    u, v, w = to_board @ rays
    column, row = np.floor(u / w / SQUARE) + 1, np.floor(v / w / SQUARE) + 1
    on_board = (column >= 0) & (column <= PATTERN[0]) & (row >= 0) & (row <= PATTERN[1])
    fine = np.where(on_board & ((column + row) % 2 == 0), 35.0, 215.0)
    image = fine.reshape(SIZE[1], 3, SIZE[0], 3).mean(axis=(1, 3))
    return np.uint8(np.clip(image + rng.normal(0, 3, image.shape), 0, 255))


def main():
    rng = np.random.default_rng(4)
    # The ray of each point of a grid three times as fine as the pixels.
    x, y = np.meshgrid(*[(np.arange(3 * n) + 0.5) / 3 - 0.5 for n in SIZE])
    ideal = calib.undistort_points(np.stack([x.ravel(), y.ravel()], axis=1), CAMERA, LENS)
    rays = np.linalg.inv(CAMERA) @ np.c_[ideal, np.ones(len(ideal))].T

    middle = np.array([(PATTERN[0] - 1) / 2, (PATTERN[1] - 1) / 2, 0]) * SQUARE
    corners = []
    for i in range(12):
        pose = np.eye(4)
        pose[:3, :3] = tilt(*rng.uniform(-0.5, 0.5, 3))
        # Bring the board to all parts of the image.
        place = [0.07 * (i % 3 - 1), 0.04 * (i // 3 % 3 - 1), 0.45]
        pose[:3, 3] = place - pose[:3, :3] @ middle
        found = calib.find_chessboard_corners(photograph(pose, rays, rng), PATTERN)
        if found is not None:
            corners.append(found)
    print(f"the board is found in {len(corners)} of 12 images")

    board = calib.chessboard_points(PATTERN, SQUARE)
    camera, lens, poses, error = calib.calibrate_camera(board, corners, SIZE, fix_k3=True)
    print(f"reprojection error {error:.3f} pixels")
    print(f"fx {camera[0, 0]:.1f} fy {camera[1, 1]:.1f} cx {camera[0, 2]:.1f} cy {camera[1, 2]:.1f}")
    print(f"k1 {lens[0]:.3f} k2 {lens[1]:.3f}")

    # Without the lens the rows of the board are straight.
    def bend(points):
        rows = points.reshape(PATTERN[1], PATTERN[0], 2)
        rows = rows - rows.mean(axis=1, keepdims=True)
        return max(np.linalg.svd(row)[1][1] for row in rows) / np.sqrt(PATTERN[0])

    straight = [calib.undistort_points(points, camera, lens) for points in corners]
    print(f"rows of corners bend by {max(map(bend, corners)):.2f} pixels in the photos")
    print(f"and by {max(map(bend, straight)):.2f} pixels after undistortion")


if __name__ == "__main__":
    main()
