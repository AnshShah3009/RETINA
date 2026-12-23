"""A bundle adjustment problem with its minima according to GTSAM.

Written with gtsam 4.3.0 and numpy 2.5.

    env/bin/python bundle_gtsam.py bundle_gtsam.txt

Seven cameras pass a wall, with some points close in front of them. Every
observation has its own weight, a third of them have a right-image column (what
a measured depth is turned into), and one in twelve is wrong by up to 60 pixels.

The format is that of `bundle_problem.py`, with a weight at the end of each
observation, and "nan" for a missing right column. The lines "expected <variant>
<cost>" are followed by a line per camera, world to camera.
"""

import sys

import gtsam
import numpy as np
from gtsam import Cal3_S2, Cal3_S2Stereo, Point3, Pose3, Rot3, StereoPoint2, noiseModel
from gtsam.symbol_shorthand import L, X

K = (520.0, 515.0, 318.0, 243.0)
BASELINE = 0.08
HUBER = 2.447


def pose(c):
    """GTSAM's camera to world from the world to camera of the file."""
    return Pose3(Rot3.Expmap(c[:3]), c[3:]).inverse()


def back(p):
    inv = p.inverse()
    return np.concatenate([Rot3.Logmap(inv.rotation()), inv.translation()])


def make():
    rng = np.random.default_rng(3)
    cams = []
    for c in range(7):
        w = [0.04 * np.sin(c), 0.12 * np.cos(0.9 * c), 0.05 * np.sin(2 * c)]
        centre = [0.25 * c - 0.7, 0.05 * np.sin(1.7 * c), 0.1 * np.cos(c)]
        r = Rot3.Expmap(np.array(w))
        cams.append(np.concatenate([w, -r.matrix() @ centre]))
    cams = np.array(cams)
    wall = np.column_stack([rng.uniform(-2, 2, 40), rng.uniform(-1.2, 1.2, 40), np.full(40, 3.0)])
    near = np.column_stack(
        [rng.uniform(-0.8, 0.8, 12), rng.uniform(-0.3, 0.3, 12), rng.uniform(0.7, 1.4, 12)]
    )
    pts = np.vstack([wall, near])
    obs = []
    for c in range(7):
        r = Rot3.Expmap(cams[c, :3]).matrix()
        p = pts @ r.T + cams[c, 3:]
        u = K[0] * p[:, 0] / p[:, 2] + K[2]
        v = K[1] * p[:, 1] / p[:, 2] + K[3]
        right = u - K[0] * BASELINE / p[:, 2]
        for i in np.flatnonzero((p[:, 2] > 0.2) & (u > 0) & (u < 640) & (v > 0) & (v < 480)):
            sigma = 1.2 ** rng.integers(0, 5)
            m = np.array([u[i], v[i], right[i]]) + rng.normal(0, 0.6 * sigma, 3)
            if rng.random() < 1 / 12:
                m[:2] += rng.uniform(-60, 60, 2)
            obs.append([c, i, *m[:2], m[2] if rng.random() < 1 / 3 else np.nan, 1 / sigma])
    obs = np.array(obs)
    seen = np.bincount(obs[:, 1].astype(int), minlength=len(pts)) >= 3
    obs = obs[seen[obs[:, 1].astype(int)]]
    obs[:, 1] = (np.cumsum(seen) - 1)[obs[:, 1].astype(int)]
    pts = pts[seen]
    cams[2:] += rng.normal(0, 1, (5, 6)) * [0.01, 0.01, 0.01, 0.02, 0.02, 0.02]
    return cams, pts + rng.normal(0, 0.03, pts.shape), obs


def solve(cams, pts, obs, stereo, fixed):
    fg, start = gtsam.NonlinearFactorGraph(), gtsam.Values()
    for c, w2c in enumerate(cams):
        start.insert(X(c), pose(w2c))
        if c < fixed:
            fg.add(gtsam.NonlinearEqualityPose3(X(c), pose(w2c)))
    for i, x in enumerate(pts):
        start.insert(L(i), Point3(x))
    mono, two = Cal3_S2(K[0], K[1], 0, K[2], K[3]), Cal3_S2Stereo(K[0], K[1], 0, K[2], K[3], BASELINE)
    huber = noiseModel.mEstimator.Huber.Create(HUBER)
    for c, p, u, v, right, weight in obs:
        dim = 3 if stereo and not np.isnan(right) else 2
        model = noiseModel.Robust.Create(huber, noiseModel.Isotropic.Sigma(dim, 1 / weight))
        key = X(int(c)), L(int(p))
        if dim == 3:
            fg.add(gtsam.GenericStereoFactor3D(StereoPoint2(u, right, v), model, *key, two))
        else:
            fg.add(gtsam.GenericProjectionFactorCal3_S2(np.array([u, v]), model, *key, mono))
    params = gtsam.LevenbergMarquardtParams()
    params.setMaxIterations(2000)
    params.setRelativeErrorTol(1e-15)
    params.setAbsoluteErrorTol(1e-15)
    result = gtsam.LevenbergMarquardtOptimizer(fg, start, params).optimize()
    print("cost", fg.error(start), "->", fg.error(result), file=sys.stderr)
    return fg.error(result), [back(result.atPose3(X(c))) for c in range(len(cams))]


cams, pts, obs = make()
lines = [" ".join(map(repr, [len(cams), len(pts), len(obs), *K, BASELINE]))]
lines += [" ".join(["0"] + [f"{v:.9f}" for v in c]) for c in cams]
lines += [" ".join(f"{v:.6f}" for v in p) for p in pts]
lines += [f"{int(o[0])} {int(o[1])} " + " ".join(f"{v:.4f}" for v in o[2:]) for o in obs]
# Solve what the tests read, after rounding.
grab = lambda a, n: np.array([[float(v) for v in l.split()] for l in lines[a : a + n]])
cams, pts = grab(1, len(cams))[:, 1:], grab(1 + len(cams), len(pts))
obs = grab(1 + len(cams) + len(pts), len(obs))
for name, stereo, fixed in [("mono", False, 2), ("stereo", True, 1)]:
    cost, found = solve(cams, pts, obs, stereo, fixed)
    lines.append(f"expected {name} {cost!r}")
    lines += [" ".join(f"{v:.12f}" for v in c) for c in found]
open(sys.argv[1], "w").write("\n".join(lines) + "\n")
