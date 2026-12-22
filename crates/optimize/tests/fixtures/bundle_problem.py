"""Synthetic bundle-adjustment problems, and their minima according to SciPy.

Written with numpy 2.4 and scipy 1.17.1.

    python3 bundle_problem.py fixture bundle_small.txt        # used by the tests
    python3 bundle_problem.py problem 50 100 > /tmp/ba50.txt  # cameras, points per camera
    python3 bundle_problem.py time /tmp/ba50.txt              # SciPy on that file

A file is "cameras points observations fx fy cx cy baseline", then a line
"fixed rx ry rz tx ty tz" per camera (world to camera, axis-angle), a line
"x y z" per point, a line "camera point u v u_right" per observation, and for
the fixture lines "expected <variant> <cost> <fx> <fy> <cx> <cy>".
"""

import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

HUBER = 2.0


def rotate(w, x):
    """Rodrigues' formula for rows of `w` applied to rows of `x`."""
    theta = np.linalg.norm(w, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        axis = np.where(theta > 0, w / theta, 0.0)
    dot = np.sum(axis * x, axis=1, keepdims=True)
    c, s = np.cos(theta), np.sin(theta)
    return c * x + s * np.cross(axis, x) + (1 - c) * dot * axis


def project(cams, pts, k, baseline):
    p = rotate(cams[:, :3], pts) + cams[:, 3:]
    u = k[0] * p[:, 0] / p[:, 2] + k[2]
    v = k[1] * p[:, 1] / p[:, 2] + k[3]
    return np.column_stack([u, v, u - k[0] * baseline / p[:, 2]]), p[:, 2]


def make(n_cam, per_camera, seed=7):
    """A camera moving past a slab of points, each seen by about eight views."""
    rng = np.random.default_rng(seed)
    k = np.array([520.0, 515.0, 320.0, 240.0])
    baseline = 0.2
    centre = np.column_stack(
        [np.arange(n_cam) * 1.0, 0.3 * np.sin(np.arange(n_cam) * 0.4), np.zeros(n_cam)]
    )
    w = np.column_stack(
        [0.05 * np.sin(np.arange(n_cam)), 0.1 * np.cos(np.arange(n_cam) * 0.7), np.zeros(n_cam)]
    )
    cams = np.hstack([w, -rotate(w, centre)])
    n = n_cam * per_camera
    pts = np.column_stack(
        [rng.uniform(-4, n_cam + 3, n), rng.uniform(-2.5, 2.5, n), rng.uniform(5, 9, n)]
    )
    obs = []
    for c in range(n_cam):
        near = np.flatnonzero(np.abs(pts[:, 0] - centre[c, 0]) < 7)
        uv, z = project(np.repeat(cams[c : c + 1], len(near), 0), pts[near], k, baseline)
        ok = (z > 0.5) & (uv[:, 0] > 0) & (uv[:, 0] < 640) & (uv[:, 1] > 0) & (uv[:, 1] < 480)
        obs += [(c, p, *m) for p, m in zip(near[ok], uv[ok])]
    obs = np.array(obs)
    seen = np.bincount(obs[:, 1].astype(int), minlength=n) >= 2
    index = np.cumsum(seen) - 1
    obs = obs[seen[obs[:, 1].astype(int)]]
    obs[:, 1] = index[obs[:, 1].astype(int)]
    pts = pts[seen]
    obs[:, 2:] += rng.normal(0, 0.5, (len(obs), 3))
    bad = rng.random(len(obs)) < 0.03
    obs[bad, 2:] += rng.uniform(-40, 40, (bad.sum(), 1))
    fixed = np.arange(n_cam) < 2
    noise = rng.normal(0, 1, (n_cam, 6)) * [0.01, 0.01, 0.01, 0.05, 0.05, 0.05]
    cams0 = cams + noise * ~fixed[:, None]
    pts0 = pts + rng.normal(0, 0.1, pts.shape)
    k0 = k * [1.02, 0.985, 1.0, 1.0]
    return k0, baseline, fixed, cams0, pts0, obs


def write(problem, out):
    k, baseline, fixed, cams, pts, obs = problem
    print(len(cams), len(pts), len(obs), *k, baseline, file=out)
    for f, c in zip(fixed, cams):
        print(int(f), *(f"{v:.9f}" for v in c), file=out)
    for p in pts:
        print(*(f"{v:.6f}" for v in p), file=out)
    for o in obs:
        print(int(o[0]), int(o[1]), *(f"{v:.4f}" for v in o[2:]), file=out)


def read(path):
    lines = open(path).read().split("\n")
    head = lines[0].split()
    nc, npt, no = map(int, head[:3])
    rest = np.array(list(map(float, head[3:])))
    grab = lambda a, n: np.array([list(map(float, l.split())) for l in lines[a : a + n]])
    cams = grab(1, nc)
    return (rest[:4], rest[4], cams[:, 0] > 0, cams[:, 1:], grab(1 + nc, npt), grab(1 + nc + npt, no))


def solve(problem, robust=False, stereo=False, refine=0, exact=True):
    k0, baseline, fixed, cams, pts, obs = problem
    ci, pi = obs[:, 0].astype(int), obs[:, 1].astype(int)
    rows = 3 if stereo else 2
    free = np.flatnonzero(~fixed)

    def unpack(x):
        k = k0.copy()
        k[:refine] = x[:refine]
        c = cams.copy()
        c[free] = x[refine : refine + 6 * len(free)].reshape(-1, 6)
        return k, c, x[refine + 6 * len(free) :].reshape(-1, 3)

    def fun(x):
        k, c, p = unpack(x)
        r = (project(c[ci], p[pi], k, baseline)[0] - obs[:, 2:])[:, :rows]
        if robust:  # Huber on the norm of each observation, not per component
            n = np.linalg.norm(r, axis=1)
            rho = np.where(n <= HUBER, n, np.sqrt(np.maximum(2 * HUBER * n - HUBER**2, 0)))
            r = r * (rho / np.maximum(n, 1e-300))[:, None]
        return r.ravel()

    x0 = np.concatenate([k0[:refine], cams[free].ravel(), pts.ravel()])
    sparsity = lil_matrix((rows * len(obs), len(x0)), dtype=int)
    slot = np.full(len(cams), -1)
    slot[free] = np.arange(len(free))
    r = np.arange(len(obs))
    for row in range(rows):
        sparsity[rows * r + row, :refine] = 1
        for i in range(6):
            m = slot[ci] >= 0
            sparsity[rows * r[m] + row, refine + 6 * slot[ci[m]] + i] = 1
        for i in range(3):
            sparsity[rows * r + row, refine + 6 * len(free) + 3 * pi + i] = 1
    if exact:
        how = dict(jac="3-point", tr_solver="exact", xtol=1e-14, ftol=1e-14, gtol=1e-14)
    else:
        how = dict(jac_sparsity=sparsity, xtol=1e-8, ftol=1e-6, gtol=1e-10)
    res = least_squares(fun, x0, method="trf", x_scale="jac", max_nfev=200, **how)
    return res, unpack(res.x)[0]


if __name__ == "__main__":
    if sys.argv[1] == "fixture":
        with open(sys.argv[2], "w") as out:
            write(make(6, 12), out)
        problem = read(sys.argv[2])  # solve what the tests read, after rounding
        out = open(sys.argv[2], "a")
        variants = {
            "plain": {},
            "huber": {"robust": True},
            "stereo": {"robust": True, "stereo": True},
            "focal": {"robust": True, "refine": 2},
            "intrinsics": {"robust": True, "stereo": True, "refine": 4},
        }
        for name, args in variants.items():
            res, k = solve(problem, **args)
            print("expected", name, repr(float(res.cost)), *(repr(float(v)) for v in k), file=out)
            print(name, res.message, res.nfev, res.optimality, file=sys.stderr)
    elif sys.argv[1] == "problem":
        write(make(int(sys.argv[2]), int(sys.argv[3])), sys.stdout)
    else:
        problem = read(sys.argv[2])
        t = time.perf_counter()
        res, _ = solve(problem, robust=True, exact=False)
        print(f"{time.perf_counter() - t:.2f} s, cost {res.cost!r}, {res.nfev} evaluations")
