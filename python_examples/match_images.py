"""Find the same points in two views of a scene and measure the motion."""

import numpy as np
from cv_native import features, imgproc


def make_scene():
    rng = np.random.default_rng(1)
    scene = np.full((480, 640), 120, np.uint8)
    for _ in range(250):
        top, left = rng.integers(0, 460), rng.integers(0, 620)
        height, width = rng.integers(8, 60, 2)
        scene[top : top + height, left : left + width] = rng.integers(0, 256)
    return imgproc.gaussian_blur(scene, (3, 3), 0.8)


def fit_similarity(source, target):
    """Rotation in degrees, scale and shift that move source onto target, by least squares."""
    a, b = source - source.mean(axis=0), target - target.mean(axis=0)
    ratio = np.sum((b @ [1, 1j]) * np.conj(a @ [1, 1j])) / np.sum(a**2)
    return np.degrees(np.angle(ratio)), np.abs(ratio)


def main():
    first = make_scene()
    motion = imgproc.rotation_matrix_2d((320, 240), angle=15, scale=1.1)
    second = imgproc.warp_affine(first, motion, (640, 480))

    points1, descriptors1 = features.orb_detect_and_compute(first, n_features=1000)
    points2, descriptors2 = features.orb_detect_and_compute(second, n_features=1000)
    pairs, distances = features.match_descriptors(
        descriptors1, descriptors2, ratio=0.8, cross_check=True
    )
    print(f"{len(points1)} and {len(points2)} keypoints, {len(pairs)} matches")
    print(f"median distance {np.median(distances):.0f} of 256 bits")

    source, target = points1[pairs[:, 0]].xy, points2[pairs[:, 1]].xy
    error = np.linalg.norm(source @ motion[:, :2].T + motion[:, 2] - target, axis=1)
    right = error < 3
    print(f"{right.sum()} of them are right, {np.median(error[right]):.1f} pixels off")
    angle, scale = fit_similarity(source[right], target[right])
    print(f"the second view is turned by {-angle:.1f} degrees and scaled by {scale:.2f}")


if __name__ == "__main__":
    main()
