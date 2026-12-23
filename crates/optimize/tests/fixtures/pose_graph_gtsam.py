"""GTSAM minima for `tests/pose_graph_gtsam.rs`. Written with gtsam 4.3.0.

    uv venv env && VIRTUAL_ENV=env uv pip install gtsam numpy
    env/bin/python pose_graph_gtsam.py > pose_graph_gtsam.txt

A closed path of 20 cameras with odometry and three loop edges, two of which
point backwards, and a different full information matrix on every edge. The
disturbances are sines, so the Rust test writes the same graph.

"native" uses GTSAM's own BetweenFactor. Its residual is the logarithm of the
error, whose translation part is `V^-1 t`; RETINA uses `t` itself. The two agree
to first order in the residual. "same" gives GTSAM a factor with RETINA's
residual, so that the minimum must agree exactly.

Each result is a line "<name> <cost>" and, for the nodes 4, 12 and 18, a line
with translation, rotation vector and scale.
"""

import gtsam
import numpy as np
from gtsam import Pose3, Rot3, Similarity3, noiseModel
from gtsam.symbol_shorthand import X

N = 20
LOOPS = [(19, 0), (3, 14), (17, 5)]
FIXED = [0, 7]


def rot(w):
    return Rot3.Expmap(np.array(w, float))


class Rigid:
    dof = 6

    @staticmethod
    def make(r, t, s):
        return Pose3(r, np.array(t))

    @staticmethod
    def parts(x):
        return x.rotation(), x.translation(), 1.0

    at = staticmethod(lambda v, k: v.atPose3(k))
    between = gtsam.BetweenFactorPose3
    # GTSAM orders the tangent (rotation, translation).
    order = [3, 4, 5, 0, 1, 2]


class Similar:
    dof = 7

    @staticmethod
    def make(r, t, s):
        # GTSAM writes `s (R x + t)`.
        return Similarity3(r, np.array(t) / s, s)

    @staticmethod
    def parts(x):
        return x.rotation(), x.scale() * x.translation(), x.scale()

    at = staticmethod(lambda v, k: v.atSimilarity3(k))
    between = gtsam.BetweenFactorSimilarity3
    order = [3, 4, 5, 0, 1, 2, 6]


def truth(k, kind):
    a = 2 * np.pi * k / N
    r = rot([0.2 * np.sin(k), a, 0.15 * np.cos(2 * k)])
    t = [3 * np.cos(a), 0.4 * np.sin(2 * a), 3 * np.sin(a)]
    s = 1 + 0.3 * np.sin(a) if kind is Similar else 1.0
    return kind.make(r, t, s)


def graph(kind, level, wrong):
    out = []
    for e, (i, j) in enumerate([(k, k + 1) for k in range(N - 1)] + LOOPS):
        noise = level * np.sin(1.3 * e + 0.7 * np.arange(1, 8))
        z = truth(i, kind).inverse().compose(truth(j, kind))
        d = kind.make(rot(noise[3:6]), noise[:3], np.exp(noise[6]))
        z = z.compose(d)
        if wrong and (i, j) == (3, 14):
            z = kind.make(rot([0.5, 0.2, -0.4]), [1.0, 2.0, 0.5], 1.0)
        # Information `B' B`, order (translation, rotation, log scale).
        d = np.array([20.0, 30.0, 6.0, 100.0, 50.0, 80.0, 10.0])
        r, c = np.meshgrid(np.arange(7), np.arange(7), indexing="ij")
        b = d[:, None] * (np.eye(7) + 0.25 * np.sin(1 + 3 * r + 5 * c + e))
        b = b[: kind.dof, : kind.dof]
        out.append((i, j, z, b.T @ b))
    return out


def residual(kind, z, xi, xj):
    r, t, s = kind.parts(z.inverse().compose(xi.inverse().compose(xj)))
    return np.concatenate([t, Rot3.Logmap(r), [np.log(s)]])[: kind.dof]


def same_residual(kind, z, i, j, model):
    def error(_, values, jacobians):
        x = [kind.at(values, i), kind.at(values, j)]
        if jacobians is not None:
            h = 1e-5
            for n in range(2):
                m = np.zeros((kind.dof, kind.dof), order="F")
                for k in range(kind.dof):
                    d = np.zeros(kind.dof)
                    d[k] = h
                    plus, minus = list(x), list(x)
                    plus[n], minus[n] = x[n].retract(d), x[n].retract(-d)
                    m[:, k] = (residual(kind, z, *plus) - residual(kind, z, *minus)) / (2 * h)
                jacobians[n] = m
        return residual(kind, z, *x)

    return gtsam.CustomFactor(model, [i, j], error)


def solve(name, kind, level, native, loop_kernel=None):
    fg, start = gtsam.NonlinearFactorGraph(), gtsam.Values()
    # With a kernel, one of the loops is wrong.
    edges = graph(kind, level, loop_kernel is not None)
    x = {}
    for k in range(N):
        x[k] = truth(k, kind) if k in FIXED else x[k - 1].compose(edges[k - 1][2])
        start.insert(X(k), x[k])
    for i, j, z, info in edges:
        if native:
            info = info[np.ix_(kind.order, kind.order)]
        model = noiseModel.Gaussian.Information(info)
        if loop_kernel is not None and (i, j) in LOOPS:
            model = noiseModel.Robust.Create(loop_kernel, model)
        if native:
            fg.add(kind.between(X(i), X(j), z, model))
        else:
            fg.add(same_residual(kind, z, X(i), X(j), model))
    equality = gtsam.NonlinearEqualityPose3 if kind is Rigid else gtsam.NonlinearEqualitySimilarity3
    for k in FIXED:
        fg.add(equality(X(k), x[k]))
    params = gtsam.LevenbergMarquardtParams()
    params.setMaxIterations(500)
    params.setRelativeErrorTol(1e-15)
    params.setAbsoluteErrorTol(1e-15)
    result = gtsam.LevenbergMarquardtOptimizer(fg, start, params).optimize()
    # GTSAM halves the cost.
    print(name, repr(2 * fg.error(result)))
    for k in (4, 12, 18):
        r, t, s = kind.parts(kind.at(result, X(k)))
        print(*(f"{v:.10f}" for v in [*t, *Rot3.Logmap(r), s]))


for name, kind in (("rigid", Rigid), ("similar", Similar)):
    solve(f"{name}-small-native", kind, 0.001, True)
    solve(f"{name}-large-native", kind, 0.05, True)
    solve(f"{name}-large-same", kind, 0.05, False)
    solve(f"{name}-huber-same", kind, 0.05, False, noiseModel.mEstimator.Huber.Create(2.0))
    solve(f"{name}-geman-same", kind, 0.05, False, noiseModel.mEstimator.GemanMcClure.Create(50.0))
