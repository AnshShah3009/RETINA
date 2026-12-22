"""Align two scans of one object that start far apart."""

import numpy as np
from cv_native import geometry


def make_scan(seed, count=20_000):
    """Points on a bumpy ellipsoid; another seed gives other points of the same surface."""
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    x, y, z = directions.T
    radius = 1 + 0.15 * np.sin(4 * y + 1) + 0.1 * np.cos(5 * x) + 0.2 * np.exp(-8 * (z - 1) ** 2)
    points = directions * radius[:, None] * [1, 1.5, 2]
    return (points + rng.normal(0, 0.002, points.shape)).astype(np.float32)


def prepare(points):
    """Thin a scan out, and give it normals and features."""
    cloud = geometry.voxel_down_sample(points, voxel_size=0.08)
    cloud, _ = geometry.remove_statistical_outliers(cloud)
    normals = geometry.estimate_normals(cloud)
    # Both scans need the same rule for the sign: away from the middle.
    outwards = np.sum(normals * (cloud.points - points.mean(axis=0)), axis=1) > 0
    cloud.normals = np.where(outwards[:, None], normals, -normals)
    return cloud, geometry.compute_fpfh(cloud, radius=0.4)


def main():
    angle = np.radians(120)
    truth = np.eye(4)
    truth[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    truth[:3, 3] = [3, -1, 0.5]
    target = make_scan(1)
    inverse = np.linalg.inv(truth)
    source = (make_scan(2) @ inverse[:3, :3].T + inverse[:3, 3]).astype(np.float32)

    (source, source_features), (target, target_features) = prepare(source), prepare(target)
    print(f"{len(source)} and {len(target)} points")
    rough = geometry.registration_fgr(source, target, source_features, target_features, 0.1)
    fine = geometry.registration_icp(source, target, 0.2, init=rough.transformation)
    for name, result in (("global registration", rough), ("then ICP", fine)):
        error = np.abs(result.transformation - truth).max()
        print(f"{name}: {result}, largest error of the transform {error:.4f}")


if __name__ == "__main__":
    main()
