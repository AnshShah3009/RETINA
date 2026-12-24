"""Reference values for `tests/multiview_reference.rs`.

    env/bin/python multiview_reference.py      # pycolmap 4.2.1, opencv-python 5.x, scipy 1.18

Prints what is written into the test. The disturbances are sines, so that the
test makes the same input. A part whose library is missing is skipped.
"""

import numpy as np

K = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]])
# The lens of the TUM fr1 camera, a strong barrel and a pincushion.
LENSES = {
    "fr1": [0.2624, -0.9531, -0.0054, 0.0026, 1.1633],
    "barrel": [-0.45, 0.25, 0.002, -0.003, -0.05],
    "pincushion": [0.4, 0.2, 0.001, 0.001, 0.1],
}


def rot(w):
    a = np.linalg.norm(w)
    x, y, z = np.array(w) / a
    s = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * s + (1 - np.cos(a)) * s @ s


def distort(x, y, d):
    k1, k2, p1, p2, k3 = d
    r2 = x * x + y * y
    q = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xy = 2 * x * y
    return x * q + p1 * xy + p2 * (r2 + 2 * x * x), y * q + p1 * (r2 + 2 * y * y) + p2 * xy


def undistortion():
    import cv2

    pixels = np.array([(0, 0), (639, 0), (0, 479), (639, 479), (318, 10), (12, 250), (500, 400)], float)
    for name, d in LENSES.items():
        # The default of 5 iterations is off by up to 2 px for these lenses.
        out = cv2.undistortPoints(pixels[:, None], K, np.array(d), P=K, criteria=(3, 2000, 1e-15))
        print("undistort", name, out[:, 0].round(9).tolist())


def triangulation():
    import pycolmap

    # Baseline, point in the first camera: short, near, forward, behind both.
    for i, (b, x) in enumerate(
        [
            ([-0.03, 0.0, 0.002], [0.4, -0.3, 5.0]),
            ([-0.1, 0.02, 0.0], [0.05, 0.04, 0.35]),
            ([0.0, 0.01, -0.4], [0.5, 0.3, 2.0]),
            ([-0.3, 0.0, 0.0], [0.2, 0.1, -2.0]),
        ]
    ):
        r = rot([0.02, -0.05, 0.01])
        # The first camera is not at the origin.
        first = np.column_stack([rot([0.1, 0.4, -0.2]), [1.0, -2.0, 0.5]])
        second = np.column_stack([r @ first[:, :3], r @ first[:, 3] + b])
        x = np.array(x)
        y = r @ x + b
        n = 0.7 / 517 * np.sin(1.1 * i + np.arange(4))
        a, c = x[:2] / x[2] + n[:2], y[:2] / y[2] + n[2:]
        print("triangulate", pycolmap.triangulate_point(first, second, a, c).tolist())


def resection():
    import pycolmap
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    i = np.arange(30.0)
    ray = np.column_stack([0.55 * np.sin(1.7 * i), 0.42 * np.cos(2.9 * i), np.ones(30)])
    for name, depth, lens in [
        ("wall", np.full(30, 2.5), None),
        ("near", 0.55 + 0.25 * np.sin(4.1 * i), None),
        ("far", 9 + np.sin(4.1 * i), None),
        ("lens", 3 + 2 * np.sin(4.1 * i), LENSES["fr1"]),
    ]:
        w, t = np.array([0.4, -0.9, 0.3]), np.array([0.3, -0.5, 0.8])
        x = ray * depth[:, None]
        world = (x - t) @ rot(w)
        u, v = (ray[:, 0], ray[:, 1]) if lens is None else distort(ray[:, 0], ray[:, 1], lens)
        noise = np.column_stack([np.sin(12.9 * i + 1), np.sin(78.2 * i + 2)])
        pixels = np.column_stack([u * K[0, 0] + K[0, 2], v * K[1, 1] + K[1, 2]]) + noise
        four = [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]
        k1, k2, p1, p2, k3 = lens or [0] * 5
        camera = pycolmap.Camera(
            model="FULL_OPENCV", width=640, height=480, params=[*four, k1, k2, p1, p2, k3, 0, 0, 0]
        )
        start = pycolmap.Rigid3d(pycolmap.Rotation3d(rot(w + 0.03)), t + 0.05)
        options = pycolmap.AbsolutePoseRefinementOptions()
        # COLMAP's loss is Cauchy's. This wide it is plain least squares.
        options.loss_function_scale = 1e7
        options.gradient_tolerance = 1e-9
        out = pycolmap.refine_absolute_pose(start, pixels, world, np.ones(30, bool), camera, options)
        colmap = out["cam_from_world"]

        def error(p):
            c = world @ rot(p[:3]).T + p[3:]
            x, y = c[:, 0] / c[:, 2], c[:, 1] / c[:, 2]
            x, y = (x, y) if lens is None else distort(x, y, lens)
            return (np.column_stack([x * K[0, 0] + K[0, 2], y * K[1, 1] + K[1, 2]]) - pixels).ravel()

        tight = dict(xtol=1e-15, ftol=1e-15, gtol=1e-15, x_scale="jac", jac="3-point")
        best = least_squares(error, np.concatenate([w, t]), **tight).x
        q = Rotation.from_rotvec(best[:3]).as_quat()
        print("pnp", name, q.round(12).tolist(), best[3:].round(12).tolist())
        # COLMAP stops once the cost falls by less than 1e-6 of itself.
        off = np.linalg.norm(colmap.translation - best[3:])
        print("    COLMAP's translation is", f"{off:.1e}", "from there")


for part in (undistortion, triangulation, resection):
    try:
        part()
    except ImportError as e:
        print(part.__name__, "skipped:", e)
