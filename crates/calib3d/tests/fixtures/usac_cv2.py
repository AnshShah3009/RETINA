"""Reference values of tests/usac_opencv.rs, made with cv2 5.1.0 and scipy.

    python usac_cv2.py > usac_cv2.txt

`<name>.from` and `<name>.to` hold matches with noise, a third of them wrong.
Coordinates are multiples of 1/1024, exact in the f32 that cv2 works on. The
wrong ones are far from the true model, so that every method has to find the
same inliers, `<name>.mask`, and the same least-squares model, `<name>.model`.
"""

import cv2
import numpy as np
from scipy.optimize import least_squares

N, BAD = 90, 30
K = np.array([[700.0, 0, 320], [0, 710, 240], [0, 0, 1]])
LENS = np.array([-0.2, 0.05, 1e-3, -2e-3, 0.01])
rng = np.random.default_rng(11)


def grid(a):
    return np.round(np.asarray(a) * 1024) / 1024


def out(name, values):
    print(name, " ".join(repr(float(v)) for v in np.ravel(values)))


def homogeneous(p):
    return np.c_[p, np.ones(len(p))]


def spoil(to, size, error, far):
    """Moves the first matches until their error is at least `far`."""
    to = to + rng.normal(0, 0.3 * far / 10, to.shape)
    for i in range(BAD):
        while error(to)[i] < far:
            to[i] += rng.uniform(-size, size, to.shape[1])
    return grid(to)


def least(residuals, v):
    """least_squares, then Gauss-Newton steps: it stops some digits early."""
    v = least_squares(residuals, v, x_scale="jac", xtol=1e-14, ftol=1e-14, gtol=1e-14).x
    for _ in range(5):
        step = 1e-5 * np.maximum(abs(v), 1e-4)
        jac = [(residuals(v + e) - residuals(v - e)) / 2 / e.sum() for e in np.diag(step)]
        jac = np.array(jac).T
        size = np.linalg.norm(jac, axis=0)
        v = v - np.linalg.lstsq(jac / size, residuals(v), rcond=None)[0] / size
    return v


def write(name, a, b, mask, model):
    out(name + ".from", a)
    out(name + ".to", b)
    out(name + ".mask", mask)
    out(name + ".model", model)
    assert mask.sum() == N - BAD and not mask[:BAD].any(), name


# Affine transforms: cv2 ends with a least-squares fit of its inliers.
a = grid(rng.uniform(0, 640, (N, 2)))
for name, m, estimate in [
    ("affine", np.array([[1.1, 0.2, 30], [-0.15, 0.9, 12]]), cv2.estimateAffine2D),
    ("partial", np.array([[0.8, -0.6, 200], [0.6, 0.8, 12]]), cv2.estimateAffinePartial2D),
]:
    exact = homogeneous(a) @ m.T
    b = spoil(exact, 100, lambda p: np.linalg.norm(p - exact, axis=1), 10)
    found, mask = estimate(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.0, confidence=0.9999)
    write(name, a, b, mask.ravel(), found)

# cv2 returns the model of a sample in 3-D: refit it.
a = grid(rng.uniform(-3, 3, (N, 3)))
m = np.array([[1.1, 0.2, -0.1, 3], [-0.15, 0.9, 0.3, 1], [0.1, -0.2, 1.2, -2]])
exact = homogeneous(a) @ m.T
b = spoil(exact, 2, lambda p: np.linalg.norm(p - exact, axis=1), 1)
_, _, mask = cv2.estimateAffine3D(a, b, ransacThreshold=0.2, confidence=0.9999)
mask = mask.ravel()
good = mask > 0
write("affine3", a, b, mask, np.linalg.lstsq(homogeneous(a[good]), b[good], rcond=None)[0].T)

# Its closed form with scale has no outlier handling.
r = cv2.Rodrigues(np.array([0.4, -0.7, 1.1]))[0]
exact = 1.7 * a @ r.T + [1, 2, 3]
b = spoil(exact, 2, lambda p: np.linalg.norm(p - exact, axis=1), 1)
mask = np.arange(N) >= BAD
found, scale = cv2.estimateAffine3D(a[mask], b[mask], force_rotation=True)
write("similar", a, b, mask, np.c_[scale * found[:, :3], found[:, 3]])

# Homography: method 0 minimises the reprojection error of all points.
a = grid(rng.uniform(0, 640, (N, 2)))
h = np.array([[1.05, 0.1, 12], [-0.08, 0.95, 20], [2e-4, -1e-4, 1]])
exact = homogeneous(a) @ h.T
exact = exact[:, :2] / exact[:, 2:]
b = spoil(exact, 100, lambda p: np.linalg.norm(p - exact, axis=1), 10)
_, mask = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 2.0, confidence=0.9999)
mask = mask.ravel()
found = cv2.findHomography(a[mask > 0], b[mask > 0], 0)[0]


def reprojection(v):
    p = homogeneous(a[mask > 0]) @ np.append(v, 1).reshape(3, 3).T
    return (p[:, :2] / p[:, 2:] - b[mask > 0]).ravel()


write("homography", a, b, mask, np.append(least(reprojection, found.ravel()[:8]), 1))

# Two views of a deep scene.
scene = np.c_[rng.uniform(-2, 2, (N, 2)), rng.uniform(4, 9, N)]
rotation, move = np.array([0.05, -0.12, 0.08]), np.array([0.6, 0.1, 0.15])


def project(p, rv, t):
    return cv2.projectPoints(p, rv, t, K, None)[0].reshape(-1, 2)


def cross(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def sampson(f, a, b):
    l2, l1 = homogeneous(a) @ f.T, homogeneous(b) @ f
    value = (homogeneous(b) * l2).sum(1)
    return value / np.sqrt((l2[:, :2] ** 2).sum(1) + (l1[:, :2] ** 2).sum(1))


def essential(v):
    """Of a rotation vector and y and z of a translation with x = 1."""
    return cross(np.r_[1, v[3:]] / np.hypot(1, np.hypot(*v[3:]))) @ cv2.Rodrigues(v[:3])[0]


back = np.linalg.inv(K)
start = np.r_[rotation, move[1:] / move[0]]
truth = back.T @ essential(start) @ back
a = grid(project(scene, np.zeros(3), np.zeros(3)) + rng.normal(0, 0.3, (N, 2)))
b = spoil(project(scene, rotation, move), 100, lambda p: abs(sampson(truth, a, p)), 10)

# All seven degrees of freedom: U diag(1, s, 0) V'.
u, s, vt = np.linalg.svd(truth)


def fundamental(v):
    d = np.diag([1, v[6], 0])
    return cv2.Rodrigues(v[:3])[0] @ u @ d @ vt @ cv2.Rodrigues(v[3:6])[0]


good = np.arange(N) >= BAD
start_f = np.r_[np.zeros(6), s[1] / s[0]]
f = fundamental(least(lambda v: sampson(fundamental(v), a[good], b[good]), start_f))
write("fundamental", a, b, good, f / np.linalg.norm(f))

# The Sampson distance of the rays, times the mean focal length, as cv2 scores.
ray_a, ray_b = ((p - K[:2, 2]) / K[[0, 1], [0, 1]] for p in (a, b))
fit = least(lambda v: sampson(essential(v), ray_a[good], ray_b[good]) * 705, start)
write("essential", a, b, good, essential(fit) / np.sqrt(2))

# Pose with a distorted lens.
exact = cv2.projectPoints(scene, rotation, move, K, LENS)[0].reshape(-1, 2)
scene = grid(scene)
b = spoil(exact, 100, lambda p: np.linalg.norm(p - exact, axis=1), 10)
_, rv, t = cv2.solvePnP(scene[good], b[good], K, LENS)
rv, t = cv2.solvePnPRefineLM(
    scene[good], b[good], K, LENS, rv, t, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-15)
)
write("pose", scene, b, good, np.c_[cv2.Rodrigues(rv)[0], t])
