"""Fuse depth images from known camera poses into one mesh."""

import numpy as np
from cv_native import geometry

CAMERA = np.array([[120.0, 0, 80], [0, 120, 60], [0, 0, 1]])
CENTER, RADIUS = np.array([0, 0, 1.0]), 0.3


def render(pose):
    """Depth in millimetres of a ball, seen from a camera-to-world pose."""
    y, x = np.mgrid[:120, :160]
    rays = np.stack([(x - 80) / 120, (y - 60) / 120, np.ones_like(x, float)], axis=-1)
    rays, origin = rays @ pose[:3, :3].T, pose[:3, 3] - CENTER
    a, b = np.sum(rays**2, axis=-1), rays @ origin
    root = b * b - a * (origin @ origin - RADIUS**2)
    depth = np.where(root > 0, (-b - np.sqrt(np.maximum(root, 0))) / a, 0)
    return (1000 * depth).astype(np.float32)


def main():
    volume = geometry.TSDFVolume(voxel_size=0.01, truncation=0.04, depth_scale=1000.0)
    color = np.full((120, 160, 3), (230, 120, 20), np.uint8)
    for angle in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        c, s = np.cos(angle), np.sin(angle)
        pose = np.eye(4)
        pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        pose[:3, 3] = CENTER - pose[:3, :3] @ [0, 0, 1]
        volume.integrate(render(pose), CAMERA, pose, color)

    mesh = volume.extract_mesh()
    error = np.linalg.norm(mesh.vertices - CENTER, axis=1) - RADIUS
    print(mesh)
    print(f"distance from the true surface: {1000 * np.abs(error).mean():.2f} mm on average")


if __name__ == "__main__":
    main()
