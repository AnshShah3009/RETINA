"""Calibrate a camera with a ChArUco board, then find tagged boxes and read their labels."""

import numpy as np
from cv_native import calib, objdetect

SIZE = (640, 480)
# What the calibration has to find.
CAMERA = np.array([[560.0, 0, 325], [0, 558, 236], [0, 0, 1]])
LENS = np.array([-0.28, 0.08, 0.0005, -0.0004, 0.0])
PIXEL = 0.00025  # metres per pixel of a printed page
TAG = 0.04  # metres, the black square of a tag


def tilt(x, y, z):
    """Turns about the three axes, in radians, one after the other."""
    (a, b, c), (d, e, f) = np.cos([x, y, z]), np.sin([x, y, z])
    about_x = np.array([[1, 0, 0], [0, a, -d], [0, d, a]])
    about_y = np.array([[b, 0, e], [0, 1, 0], [-e, 0, b]])
    about_z = np.array([[c, -f, 0], [f, c, 0], [0, 0, 1]])
    return about_z @ about_y @ about_x


def place(rotation, middle, page):
    """The pose that shows the middle of a page at a point before the camera."""
    pose = np.eye(4)
    pose[:3, :3] = rotation
    height, width = page.shape
    pose[:3, 3] = middle - rotation @ [width / 2 * PIXEL, height / 2 * PIXEL, 0]
    return pose


def photograph(page, pose, rays, rng):
    """Stands in for a photo: what the camera sees of a printed page with this pose."""
    u, v, w = np.linalg.inv(pose[:3][:, [0, 1, 3]]) @ rays
    u, v = np.floor(u / w / PIXEL).astype(int), np.floor(v / w / PIXEL).astype(int)
    height, width = page.shape
    on = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    fine = np.where(on, page[v.clip(0, height - 1), u.clip(0, width - 1)], 200.0)
    image = fine.reshape(SIZE[1], 3, SIZE[0], 3).mean(axis=(1, 3)) * 0.8 + 25
    return np.uint8(np.clip(image + rng.normal(0, 3, image.shape), 0, 255))


def label(tag, text):
    """A page with an AprilTag, 4 cm wide, and a QR code beside it."""
    page = np.full((240, 460), 255, np.uint8)
    page[40:200, 40:200] = objdetect.draw_marker("apriltag_36h11", tag, 160)
    code = objdetect.draw_qr_code(text, error_correction="M", module_size=6)
    page[: len(code), 210 : 210 + len(code)] = code
    return page


def main():
    rng = np.random.default_rng(1)
    # The ray of each point of a grid three times as fine as the pixels.
    x, y = np.meshgrid(*[(np.arange(3 * n) + 0.5) / 3 - 0.5 for n in SIZE])
    ideal = calib.undistort_points(np.stack([x.ravel(), y.ravel()], axis=1), CAMERA, LENS)
    rays = np.linalg.inv(CAMERA) @ np.c_[ideal, np.ones(len(ideal))].T

    # A photo may show a part of the board, so the corners reach the edges of the image.
    board = objdetect.CharucoBoard((9, 7), 0.03, 0.022, "5x5_100")
    page = board.draw((1080, 840))
    corners, points = [], []
    for i in range(12):
        middle = [0.08 * (i % 3 - 1), 0.06 * (i // 3 % 3 - 1), 0.28]
        pose = place(tilt(*rng.uniform(-0.5, 0.5, 3)), middle, page)
        found, ids = board.detect(photograph(page, pose, rays, rng))
        if len(ids) >= 6:
            corners.append(found)
            points.append(board.points[ids])
    seen = sum(map(len, corners)) / len(corners)
    print(f"{len(corners)} photos show {seen:.0f} of {len(board.points)} corners on average")
    camera, lens, _, error = calib.calibrate_camera(points, corners, SIZE, fix_k3=True)
    print(f"reprojection error {error:.3f} pixels")
    print(f"fx {camera[0, 0]:.1f} fy {camera[1, 1]:.1f} cx {camera[0, 2]:.1f} cy {camera[1, 2]:.1f}")

    for tag, text, depth in ((17, "box 17: screws", 0.25), (230, "box 230: nuts", 0.4)):
        page = label(tag, text)
        pose = place(tilt(0.3, -0.4, 0.5), [0.02, 0.01, depth], page)
        image = photograph(page, pose, rays, rng)
        quads, ids, _ = objdetect.detect_markers(image, "apriltag_36h11")
        poses, errors = objdetect.estimate_marker_poses(quads, TAG, camera, lens)
        codes = objdetect.read_qr_codes(image)
        # The tag lies centred in its own frame.
        truth = (pose @ [120 * PIXEL, 120 * PIXEL, 0, 1])[:3]
        for i, found, off in zip(ids, poses, errors):
            distance = np.linalg.norm(found[:3, 3])
            wrong = np.linalg.norm(found[:3, 3] - truth) * 1000
            print(f"tag {i} at {distance:.3f} m, {wrong:.1f} mm off, corners fit to {off:.2f} pixels")
        print("label:", ", ".join(repr(code.text) for code in codes))


if __name__ == "__main__":
    main()
