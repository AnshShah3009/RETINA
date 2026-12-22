"""SciPy minima for `tests/pose_graph_reference.rs`. Written with scipy 1.17.1.

A ring of N nodes with one odometry edge per step and a closing edge. The
measurements are the true steps disturbed by sines, so both languages can write
the same graph without a data file.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

N = 12


def mul(a, b):
    return a[0] * b[0], a[1] + a[2] * a[0].apply(b[1]), a[2] * b[2]


def inv(a):
    r = a[0].inv()
    return r, -r.apply(a[1]) / a[2], 1 / a[2]


def edges(scale):
    turn = 2 * np.pi / N
    out = []
    for k in range(N):
        w = [0.03 * np.sin(k + 1), turn + 0.02 * np.cos(3 * k), 0.03 * np.sin(2 * k)]
        t = [1 + 0.05 * np.sin(5 * k), 0.04 * np.cos(k), 0.05 * np.sin(7 * k + 1)]
        s = 1 + 0.03 * np.sin(k + 0.5) + 0.02 if scale else 1.0
        out.append((k, (k + 1) % N, (R.from_rotvec(w), np.array(t), s)))
    return out


def solve(dof):
    graph = edges(dof == 7)
    x = [(R.identity(), np.zeros(3), 1.0)]
    for _, _, z in graph[:-1]:
        x.append(mul(x[-1], z))
    # Unequal weights, with a translation-rotation coupling.
    info = np.diag([4.0, 9.0, 16.0, 100.0, 64.0, 81.0, 50.0][:dof])
    info[0, 4] = info[4, 0] = 5.0
    root = np.linalg.cholesky(info).T

    def residual(e, z):
        r = np.concatenate([e[1], e[0].as_rotvec(), [np.log(e[2])]])[:dof]
        return root @ r

    def fun(p):
        p = p.reshape(-1, 7)
        nodes = [x[0]] + [
            (x[k + 1][0] * R.from_rotvec(d[3:6]), x[k + 1][1] + d[:3], x[k + 1][2] * np.exp(d[6]))
            for k, d in enumerate(p)
        ]
        if dof == 6:
            nodes = [(n[0], n[1], 1.0) for n in nodes]
        r = [residual(mul(inv(z), mul(inv(nodes[i]), nodes[j])), z) for i, j, z in graph]
        return np.concatenate(r)

    res = least_squares(fun, np.zeros(7 * (N - 1)), jac="3-point", xtol=1e-15, ftol=1e-15, gtol=1e-15)
    d = res.x.reshape(-1, 7)[5]
    print(dof, "start", np.sum(fun(0 * res.x) ** 2), "cost", repr(float(2 * res.cost)))
    print("  node 6 t", (x[6][1] + d[:3]).tolist())
    if dof == 7:
        print("  node 6 scale", x[6][2] * np.exp(d[6]))


solve(6)
solve(7)
