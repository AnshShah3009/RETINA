"""Reference values of tests/dense_icp.rs: one dense point-to-plane ICP step.

Two depth images of three planes are ray cast in closed form. The normal
equations are summed in float64 from the float32 depths, and the solved step is
compared with the one Open3D takes on the same maps.

Run with NumPy and Open3D (tested: numpy 2, open3d 0.20) and copy the output.
"""

import numpy as np

W, H = 33, 25
FX, FY, CX, CY = 30.0, 31.0, 15.7, 12.2
# n . x = d in the frame of the target camera: a wall, a floor and a side.
PLANES = [((0.2, 0.1, 1.0), 3.0), ((0.0, 1.0, 0.05), 0.75), ((1.0, 0.0, -0.3), 0.3)]
MAX_DIST, MAX_ANGLE = 0.1, np.radians(30.0)


def rodrigues(w):
    a = np.linalg.norm(w)
    if a == 0:
        return np.eye(3)
    k = np.cross(np.eye(3), np.asarray(w) / a)
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def pose(w, t):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rodrigues(w), t
    return m


V, U = np.mgrid[:H, :W].astype(np.float64)
RAYS = np.stack([(U - CX) / FX, (V - CY) / FY, np.ones_like(U)], -1)


def render(cam):
    rays, best = RAYS @ cam[:3, :3].T, np.full((H, W), np.inf)
    for n, d in PLANES:
        with np.errstate(divide="ignore"):
            z = (d - np.dot(n, cam[:3, 3])) / (rays @ n)
        best = np.where((z > 0) & (z < best), z, best)
    return best.astype(np.float32)


def normals(vertices, valid):
    """Central differences where the pixel and its four neighbours are valid."""
    n = np.zeros((H, W, 3))
    dx = vertices[1:-1, 2:] - vertices[1:-1, :-2]
    dy = vertices[2:, 1:-1] - vertices[:-2, 1:-1]
    c = np.cross(dx, dy)
    n[1:-1, 1:-1] = c / np.linalg.norm(c, axis=-1, keepdims=True)
    ok = np.zeros((H, W), bool)
    ok[1:-1, 1:-1] = (
        valid[1:-1, 1:-1] & valid[1:-1, 2:] & valid[1:-1, :-2] & valid[2:, 1:-1] & valid[:-2, 1:-1]
    )
    return n, ok


def surface(depth):
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth.astype(np.float64), 1.0)
    vertices = RAYS * z[..., None]
    n, ok = normals(vertices, valid)
    return vertices, n, ok


def system(source, target, guess, use_angle=True):
    ps, ns, oks = surface(source)
    qs, nq, okq = surface(target)
    a, b, err, count = np.zeros((6, 6)), np.zeros(6), 0.0, 0
    for v in range(H):
        for u in range(W):
            if not oks[v, u]:
                continue
            p = guess[:3, :3] @ ps[v, u] + guess[:3, 3]
            if p[2] <= 0:
                continue
            x = int(np.floor(p[0] * FX / p[2] + CX + 0.5))
            y = int(np.floor(p[1] * FY / p[2] + CY + 0.5))
            if not (0 <= x < W and 0 <= y < H) or not okq[y, x]:
                continue
            n = nq[y, x]
            if np.linalg.norm(p - qs[y, x]) > MAX_DIST:
                continue
            if use_angle and abs(n @ (guess[:3, :3] @ ns[v, u])) < np.cos(MAX_ANGLE):
                continue
            j = np.concatenate([n, np.cross(p, n)])
            r = n @ (p - qs[y, x])
            a += np.outer(j, j)
            b += j * r
            err += r * r
            count += 1
    return a, b, err, count


TRUTH = pose([0.02, -0.03, 0.01], [0.05, -0.02, 0.04])
GUESS = pose([0.015, -0.025, 0.012], [0.04, -0.015, 0.03])


def frames():
    source, target = render(TRUTH), render(np.eye(4))
    # Missing measurements: zero, NaN, infinite and negative.
    source[3, 5], source[7, 20], source[20, 9], source[15, 15] = 0, np.nan, np.inf, -1
    target[4, 12], target[9, 25], target[18, 6], target[12, 14] = 0, np.nan, np.inf, -2
    return source, target


def main():
    source, target = frames()
    a, b, err, count = system(source, target, GUESS)
    print("count", count, "squared_error", repr(float(err)))
    print("jtj", [float(a[i, j]) for i in range(6) for j in range(i, 6)])
    print("jtr", [float(x) for x in b])
    step = np.linalg.solve(a, -b)
    moved = pose(step[3:], step[:3]) @ GUESS
    print("error before", np.abs(GUESS - TRUTH).max(), "after one step", np.abs(moved - TRUTH).max())

    # Open3D's own step. It has no angle test and compares depths, not points,
    # so both are left out here and every pixel pair is in range.
    import open3d as o3d

    global MAX_DIST
    MAX_DIST = 10.0
    source, target = render(TRUTH), render(np.eye(4))
    a, b, _, _ = system(source, target, GUESS, use_angle=False)
    ours = np.linalg.solve(a, -b)
    tensor = o3d.core.Tensor

    def maps(depth):
        vertices, n, ok = surface(depth)
        vertices, n = vertices.astype(np.float32), n.astype(np.float32)
        vertices[~ok] = np.nan
        n[~ok] = np.nan
        return tensor(vertices.copy()), tensor(n.copy())

    k = tensor(np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]]))
    result = o3d.t.pipelines.odometry.compute_odometry_result_point_to_plane(
        maps(source)[0], *maps(target), k, tensor(GUESS), 10.0, 1e6
    )
    delta = result.transformation.numpy()
    print("open3d step", np.round(delta, 7).tolist())
    print("our step   ", np.round(pose(ours[3:], ours[:3]), 7).tolist())


if __name__ == "__main__":
    main()
