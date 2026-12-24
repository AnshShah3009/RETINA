"""Find where a series of images was taken, and the points they show, from the images alone."""

import numpy as np
from cv_native import features, imgproc, sfm

WIDTH, HEIGHT = 640, 480
CAMERA = np.array([[525.0, 0, 320], [0, 525, 240], [0, 0, 1]])
# Rectangles of the scene: a corner and the two edges from it, in metres.
RECTANGLES = [
    ([-4.0, -3, 6], [10.0, 0, 0], [0, 6.0, 0]),  # back wall
    ([-4.0, 1.2, 1], [10.0, 0, 0], [0, 0, 5.0]),  # floor
    ([-1.2, 0, 4], [1.2, 0, 0.3], [0, 1.2, 0]),  # fronts of two boxes
    ([0.9, -0.4, 4.6], [1.4, 0, -0.4], [0, 1.6, 0]),
]
TEXELS_PER_METRE = 120


def make_texture(rng, width, height):
    texture = np.full((height, width), 128, np.uint8)
    for _ in range(width * height // 400):
        top, left = rng.integers(0, height), rng.integers(0, width)
        size = rng.integers(4, 26, 2)
        texture[top : top + size[0], left : left + size[1]] = rng.integers(20, 236)
    return imgproc.gaussian_blur(texture, (5, 5), 1.0)


def render(textures, pose):
    """The image of a camera with this world-to-camera pose."""
    x, y = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    pixels = np.stack([x, y, np.ones_like(x)], axis=-1).reshape(-1, 3)
    rays = pixels @ np.linalg.inv(CAMERA).T @ pose[:3, :3]
    center = -pose[:3, :3].T @ pose[:3, 3]
    image = np.zeros(len(rays), np.uint8)
    nearest = np.full(len(rays), np.inf)
    for (corner, right, down), texture in zip(RECTANGLES, textures, strict=True):
        # center + depth * ray = corner + u * right + v * down
        plane = np.linalg.inv(np.stack([right, down, np.cross(right, down)], axis=1))
        start, step = plane @ (center - corner), rays @ plane.T
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = -start[2] / step[:, 2]
            u, v = start[0] + depth * step[:, 0], start[1] + depth * step[:, 1]
        seen = (depth > 0) & (depth < nearest) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        nearest[seen] = depth[seen]
        height, width = texture.shape
        image[seen] = texture[(v[seen] * height).astype(int), (u[seen] * width).astype(int)]
    return image.reshape(HEIGHT, WIDTH)


def camera_centers(poses):
    return -np.einsum("nji,nj->ni", poses[:, :3, :3], poses[:, :3, 3])


def main():
    rng = np.random.default_rng(3)
    textures = []
    for _, right, down in RECTANGLES:
        width, height = np.linalg.norm([right, down], axis=1) * TEXELS_PER_METRE
        textures.append(make_texture(rng, int(width), int(height)))

    # The camera walks 1.4 m to the right and turns a little to the left.
    truth = []
    for i in range(8):
        c, s = np.cos(0.03 * i), np.sin(0.03 * i)
        pose = np.eye(4)
        pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        pose[:3, 3] = -pose[:3, :3] @ [0.2 * i, -0.02 * i, 0.05 * i]
        truth.append(pose)
    images = [render(textures, pose) for pose in truth]

    views = [features.sift_detect_and_compute(image, 2000, root=True) for image in images]
    maps = sfm.map_views(views, (WIDTH, HEIGHT), CAMERA)
    world = maps[0]
    print(f"{len(world.views)} of {len(images)} images located, {len(world)} points")

    # Images alone leave the frame and the unit open. Take the frame of the first camera, which
    # is that of the scene here, and the unit that fits the length of the walk.
    first = world.poses[0]
    found = camera_centers(world.poses) @ first[:3, :3].T + first[:3, 3]
    real = camera_centers(np.array(truth)[world.views])
    scale = (found * real).sum() / (found**2).sum()
    error = np.linalg.norm(scale * found - real, axis=1)
    print(f"camera positions are off by {1000 * error.max():.1f} mm at most")

    points = scale * (world.points @ first[:3, :3].T + first[:3, 3])
    wall = np.abs(points[:, 2] - 6) < 0.2
    off = np.median(np.abs(points[wall, 2] - 6))
    print(f"{wall.sum()} points lie on the back wall, half of them within {1000 * off:.0f} mm")


if __name__ == "__main__":
    main()
