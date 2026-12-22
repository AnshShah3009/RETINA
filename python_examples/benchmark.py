"""Time cv_native against OpenCV and Open3D, conversion of the arrays included.

    python benchmark.py [--threads N] [--device auto|cpu|gpu]

Prints the median of several runs in milliseconds. On Linux every library gets the same N
CPUs; elsewhere Open3D takes all of them. Close other programs first, and build cv_native
with `maturin develop --release`.
"""

import argparse
import os
import statistics
import time


def median_ms(function, seconds=1.0):
    """The median time of a call, after one call to warm up."""
    function()
    times, end = [], time.perf_counter() + seconds
    while len(times) < 5 or (time.perf_counter() < end and len(times) < 200):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return 1000 * statistics.median(times)


def image_cases(np, cv2, imgproc, features):
    rng = np.random.default_rng(0)
    small = rng.integers(0, 256, (135, 240), np.uint8)
    image = imgproc.resize(small, (1920, 1080), "cubic")
    rgb = np.stack([image, image[::-1], image[:, ::-1]], axis=-1).copy()
    matrix = imgproc.rotation_matrix_2d((960, 540), 10.0)
    descriptors = rng.integers(0, 256, (2, 2000, 32), np.uint8)
    orb = cv2.ORB_create(1000)
    fast = cv2.FastFeatureDetector_create(20)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    return {
        "copy of the image": (image.copy, image.copy),
        "blur 5 x 5": (lambda: imgproc.blur(image, (5, 5)), lambda: cv2.blur(image, (5, 5))),
        "Gaussian 5 x 5": (
            lambda: imgproc.gaussian_blur(image, (5, 5), 1.2),
            lambda: cv2.GaussianBlur(image, (5, 5), 1.2),
        ),
        "bilateral d = 9": (
            lambda: imgproc.bilateral_filter(image, 9, 30, 3),
            lambda: cv2.bilateralFilter(image, 9, 30, 3),
        ),
        "Sobel": (lambda: imgproc.sobel(image, 1, 0), lambda: cv2.Sobel(image, -1, 1, 0)),
        "Canny": (lambda: imgproc.canny(image, 60, 150), lambda: cv2.Canny(image, 60, 150)),
        "resize to half": (
            lambda: imgproc.resize(image, (960, 540)),
            lambda: cv2.resize(image, (960, 540)),
        ),
        "resize RGB to 1280 x 720": (
            lambda: imgproc.resize(rgb, (1280, 720)),
            lambda: cv2.resize(rgb, (1280, 720)),
        ),
        "warp_affine": (
            lambda: imgproc.warp_affine(image, matrix, (1920, 1080)),
            lambda: cv2.warpAffine(image, matrix, (1920, 1080)),
        ),
        "FAST": (lambda: features.fast_detect(image, 20), lambda: fast.detect(image)),
        "ORB, 1000 features": (
            lambda: features.orb_detect_and_compute(image, 1000),
            lambda: orb.detectAndCompute(image, None),
        ),
        "match 2000 x 2000 ORB": (
            lambda: features.match_descriptors(*descriptors),
            lambda: matcher.match(*descriptors),
        ),
    }


def cloud_cases(np, o3d, geometry):
    points = np.random.default_rng(1).normal(size=(100_000, 3)).astype(np.float32)

    def cloud():
        # From the same array, so that both pay for the conversion.
        return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float64)))

    search = o3d.geometry.KDTreeSearchParamKNN(16)
    return {
        "voxel_down_sample": (
            lambda: geometry.voxel_down_sample(points, 0.1).points,
            lambda: np.asarray(cloud().voxel_down_sample(0.1).points),
        ),
        "statistical outliers": (
            lambda: geometry.remove_statistical_outliers(points)[1],
            lambda: np.asarray(cloud().remove_statistical_outlier(20, 2.0)[1]),
        ),
        "normals, 15 neighbours": (
            lambda: geometry.estimate_normals(points),
            lambda: cloud().estimate_normals(search),
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "gpu"])
    options = parser.parse_args()
    # Read when the thread pools start, so before the imports.
    os.environ["RAYON_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = str(options.threads)
    if hasattr(os, "sched_setaffinity"):
        # Open3D reads neither variable, but it counts the CPUs it may use.
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[: options.threads])

    import numpy as np
    from cv_native import features, geometry, imgproc, runtime

    runtime.set_device(options.device)
    print(f"{runtime.num_threads()} threads, device {options.device}")

    def table(other, cases):
        print(f"\n{'':28}{'cv_native':>10}{other:>16}{'ratio':>8}")
        for name, (ours, theirs) in cases.items():
            a, b = median_ms(ours), median_ms(theirs)
            print(f"{name:28}{a:10.2f}{b:16.2f}{b / a:8.2f}")

    try:
        import cv2
    except ImportError:
        print("OpenCV is not installed")
    else:
        cv2.setNumThreads(options.threads)
        table(f"OpenCV {cv2.__version__}", image_cases(np, cv2, imgproc, features))
    try:
        import open3d as o3d
    except ImportError:
        print("Open3D is not installed")
    else:
        table(f"Open3D {o3d.__version__}", cloud_cases(np, o3d, geometry))


if __name__ == "__main__":
    main()
