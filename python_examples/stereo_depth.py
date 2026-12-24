"""Depth from two cameras: calibrate them, rectify their images, match, and reproject."""

import numpy as np
from cv_native import calib, imgproc, stereo

SIZE = (640, 480)
PATTERN, SQUARE = (9, 6), 0.03  # inner corners, metres
LEFT = np.array([[560.0, 0, 325], [0, 558, 236], [0, 0, 1]])
RIGHT = np.array([[563.0, 0, 316], [0, 562, 243], [0, 0, 1]])
LENS = np.array([-0.28, 0.08, 0.0005, -0.0004, 0.0])


def make_pose(angles, shift):
    """Turns about the three axes, in radians, one after the other, then a shift."""
    (a, b, c), (d, e, f) = np.cos(angles), np.sin(angles)
    about_x = np.array([[1, 0, 0], [0, a, -d], [0, d, a]])
    about_y = np.array([[b, 0, e], [0, 1, 0], [-e, 0, b]])
    about_z = np.array([[c, -f, 0], [f, c, 0], [0, 0, 1]])
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = about_z @ about_y @ about_x, shift
    return pose


# What the calibration has to find: the right camera is 12 cm to the right, and turned a little.
RIG = make_pose([0.01, 0.03, -0.015], [-0.12, 0.002, 0.004])


def photograph_room(rays, camera_pose, texture):
    """Stands in for a photo: a wall 3 m away and a box 1.5 m away."""
    to_room = np.linalg.inv(camera_pose)
    directions = to_room[:3, :3] @ rays
    image = np.zeros(rays.shape[1])
    for depth, place, edge in ((3.0, 0, np.inf), (1.5, 400, 0.3)):
        x, y, _ = to_room[:3, 3:] + directions * ((depth - to_room[2, 3]) / directions[2])
        column, row = (np.clip(v / 0.012 + 200 + place, 0, 798) for v in (x, y))
        near = (np.abs(x) < edge) & (np.abs(y) < edge)
        i, j = column.astype(int), row.astype(int)
        a, b = column - i, row - j
        seen = (texture[j, i] * (1 - a) + texture[j, i + 1] * a) * (1 - b)
        seen += (texture[j + 1, i] * (1 - a) + texture[j + 1, i + 1] * a) * b
        image = np.where(near, seen, image)
    return np.uint8(image.round()).reshape(SIZE[1], SIZE[0])


def main():
    rng = np.random.default_rng(2)
    board = calib.chessboard_points(PATTERN, SQUARE)

    # Corners as `calib.find_chessboard_corners` finds them; see calibrate_camera.py for images.
    left_corners, right_corners = [], []
    for i in range(12):
        place = [0.05 * (i % 3) - 0.12, 0.05 * (i // 3 % 3) - 0.12, 0.5]
        view = make_pose(rng.uniform(-0.4, 0.4, 3), place)
        for corners, pose, camera in (
            (left_corners, view, LEFT),
            (right_corners, RIG @ view, RIGHT),
        ):
            seen = calib.project_points(board, pose, camera, LENS)
            corners.append(seen + rng.normal(0, 0.1, seen.shape))

    # Each camera on its own, then both together.
    left, left_lens, *_ = calib.calibrate_camera(board, left_corners, SIZE, fix_k3=True)
    right, right_lens, *_ = calib.calibrate_camera(board, right_corners, SIZE, fix_k3=True)
    pose, error, (left, left_lens), (right, right_lens) = stereo.calibrate_stereo(
        board, left_corners, right_corners, left, left_lens, right, right_lens, refine_cameras=True
    )
    distance = np.linalg.norm(pose[:3, 3])
    print(f"the cameras are {distance * 100:.2f} cm apart, reprojection error {error:.3f} pixels")

    left_turn, right_turn, left_projection, right_projection, q, *_ = stereo.rectify_stereo(
        left, left_lens, right, right_lens, SIZE, pose
    )
    # The maps serve every pair of frames.
    left_maps = calib.undistort_maps(left, left_lens, SIZE, left_turn, left_projection[:, :3])
    right_maps = calib.undistort_maps(right, right_lens, SIZE, right_turn, right_projection[:, :3])

    texture = rng.uniform(20, 235, (800, 800))
    x, y = np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1]))
    pixels = np.stack([x.ravel(), y.ravel()], axis=1).astype(np.float64)
    frames = []
    for camera, camera_pose, maps in ((LEFT, np.eye(4), left_maps), (RIGHT, RIG, right_maps)):
        ideal = calib.undistort_points(pixels, camera, LENS)
        rays = np.linalg.inv(camera) @ np.c_[ideal, np.ones(len(ideal))].T
        frames.append(imgproc.remap(photograph_room(rays, camera_pose, texture), *maps))

    disparity = stereo.disparity_sgm(*frames, max_disparity=79)
    # Back from the rectified camera to the left one.
    points = stereo.disparity_to_points(disparity, q) @ left_turn
    found = np.isfinite(disparity)
    print(f"{found[:, 79:].mean():.0%} of the pixels have a depth")
    for name, part in (("box", np.s_[200:280, 290:360]), ("wall", np.s_[30:80, 200:500])):
        print(f"the {name} is {np.nanmedian(points[part][..., 2]):.2f} m away")


if __name__ == "__main__":
    main()
