"""cv_native.optimize against closed-form solutions and SciPy, and bad input."""

import numpy as np
import pytest
from cv_native import optimize


def chain(seed=1, count=8):
    """Positions on a line with noisy offsets between neighbours and one long loop.

    Returns the measurements (i, j, offset, sigma) and the least-squares solution.
    """
    rng = np.random.default_rng(seed)
    truth = np.cumsum(rng.normal(1, 0.3, (count, 3)), axis=0)
    truth -= truth[0]
    edges = [(i, i + 1, 0.1) for i in range(count - 1)] + [(0, count - 1, 0.05), (2, 5, 0.2)]
    edges = [(i, j, truth[j] - truth[i] + rng.normal(0, s, 3), s) for i, j, s in edges]
    rows, right = [], []
    for i, j, offset, sigma in edges:
        row = np.zeros(count)
        row[j], row[i] = 1 / sigma, -1 / sigma
        rows.append(row)
        right.append(offset / sigma)
    # Position 0 is fixed at the origin.
    solution = np.linalg.lstsq(np.array(rows)[:, 1:], np.array(right), rcond=None)[0]
    return edges, np.vstack([np.zeros(3), solution])


@pytest.mark.parametrize("method", ["lm", "gn"])
def test_factor_graph_solves_least_squares(method):
    edges, want = chain()
    graph = optimize.FactorGraph()
    graph.add_prior(0, np.zeros(3), 1e-3)
    for i, j, offset, sigma in edges:
        graph.add_between(i, j, offset, sigma)
    assert graph.num_factors == 10
    start = {i: np.full(3, float(i)) for i in range(8)}
    solution = graph.optimize(start, method)
    assert sorted(solution) == list(range(8))
    np.testing.assert_allclose([solution[i] for i in range(8)], want, atol=1e-6)

    def error(values):
        return sum(np.sum(((values[j] - values[i] - d) / s) ** 2) for i, j, d, s in edges)

    assert graph.total_error(solution) == pytest.approx(error(solution), rel=1e-6)
    assert graph.total_error(solution) < graph.total_error(start)


def test_range_factors_locate_a_point():
    anchors = np.array([[0.0, 0], [10, 0], [0, 10]])
    target = np.array([3.0, 4.0])
    graph = optimize.FactorGraph()
    for i, anchor in enumerate(anchors):
        graph.add_prior(i, anchor, 1e-4)
        graph.add_range(i, 9, float(np.linalg.norm(target - anchor)), 0.1)
    values = {i: a for i, a in enumerate(anchors)} | {9: np.array([1.0, 1.0])}
    np.testing.assert_allclose(graph.optimize(values)[9], target, atol=1e-6)


def test_factor_graph_checks_its_variables():
    graph = optimize.FactorGraph()
    graph.add_between(0, 1, np.ones(2), 0.1)
    with pytest.raises(ValueError, match="^key: variable 1 has another length"):
        graph.add_prior(1, np.ones(3), 0.1)
    with pytest.raises(ValueError, match="^initial: no value for variable 1"):
        graph.optimize({0: np.ones(2)})
    with pytest.raises(ValueError, match=r"^initial\[1\]: a factor needs another length than 3"):
        graph.optimize({0: np.ones(2), 1: np.ones(3)})
    with pytest.raises(TypeError, match=r"^initial\[0\]: expected dtype float64"):
        graph.optimize({0: np.ones(2, np.float32), 1: np.ones(2)})
    with pytest.raises(ValueError, match="^initial: expected int keys, got a"):
        graph.optimize({"a": np.ones(2)})
    for sigma in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="^sigma: expected a positive number"):
            graph.add_prior(0, np.ones(2), sigma)
    with pytest.raises(ValueError, match="^distance: "):
        graph.add_range(0, 1, -1.0, 0.1)
    line = optimize.FactorGraph()
    line.add_prior(0, np.ones(1), 0.1)
    with pytest.raises(ValueError, match="^key1: variable 0 has another length"):
        line.add_range(0, 1, 1.0, 0.1)


def test_isam2_agrees_with_the_batch_solution():
    edges, want = chain()
    isam = optimize.Isam2()
    isam.add_pose(0, np.zeros(3))
    assert isam.get_pose(0) is None  # not before update()
    for i in range(1, 8):
        isam.add_pose(i, np.full(3, i * 0.9))
        for a, b, offset, sigma in edges:
            if max(a, b) == i:
                isam.add_factor(a, b, offset, sigma)
        isam.update()
    assert (isam.num_nodes, isam.num_factors) == (8, 9)
    isam.optimize()
    ids, positions = isam.get_all_poses()
    assert ids.tolist() == list(range(8)) and ids.dtype == np.int64
    # Nothing ties the chain to the origin, so compare the shape.
    np.testing.assert_allclose(positions - positions[0], want, atol=1e-5)
    np.testing.assert_allclose(isam.get_pose(5), positions[5])
    assert isam.get_pose(77) is None


def test_isam2_arguments():
    isam = optimize.Isam2()
    isam.add_pose(1, np.zeros(3))
    with pytest.raises(ValueError, match="^to_id: expected a pose added with add_pose, got 2"):
        isam.add_factor(1, 2, np.zeros(3), 0.1)
    with pytest.raises(ValueError, match="^id: expected a number below 1000000"):
        isam.add_pose(1_000_000, np.zeros(3))
    with pytest.raises(ValueError, match=r"^position: expected shape \(3,\), got \(2,\)"):
        isam.add_pose(2, np.zeros(2))


def test_nelder_mead_finds_the_minimum():
    def rosenbrock(x):
        return (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2

    x, value = optimize.minimize_nelder_mead(rosenbrock, np.array([-1.2, 1.0]))
    np.testing.assert_allclose(x, [1, 1], atol=1e-4)
    assert value == pytest.approx(rosenbrock(x))
    _, rough = optimize.minimize_nelder_mead(rosenbrock, np.array([-1.2, 1.0]), max_iters=3)
    assert rough > value


def test_nelder_mead_passes_exceptions_on():
    calls = []

    def fails(x):
        calls.append(x)
        if len(calls) == 5:
            raise KeyError("five")
        return float(x[0])

    with pytest.raises(KeyError, match="five"):
        optimize.minimize_nelder_mead(fails, np.zeros(2))
    assert len(calls) == 5
    with pytest.raises(TypeError):
        optimize.minimize_nelder_mead(lambda x: "text", np.zeros(2))
    with pytest.raises(ValueError, match="^x0: expected at least one element"):
        optimize.minimize_nelder_mead(fails, np.zeros(0))


def test_conjugate_gradients():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(60, 60)) * (rng.random((60, 60)) < 0.1)
    a = a @ a.T + np.eye(60)
    b = rng.normal(size=60)
    row, col = np.nonzero(a)
    want = np.linalg.solve(a, b)
    np.testing.assert_allclose(optimize.solve_cg(row, col, a[row, col], b), want, atol=1e-7)
    # Entries at one position add up.
    twice = [np.concatenate([v, v]) for v in (row, col, a[row, col] / 2)]
    np.testing.assert_allclose(optimize.solve_cg(*twice, b), want, atol=1e-7)
    with pytest.raises(RuntimeError):
        optimize.solve_cg(row, col, a[row, col], b, max_iters=2)
    with pytest.raises(ValueError, match="^col: expected indices below 60"):
        optimize.solve_cg(row, col + 60, a[row, col], b)
    with pytest.raises(ValueError, match="^row: expected .* rows, one per item"):
        optimize.solve_cg(row[1:], col, a[row, col], b)


def test_linear_regression():
    stats = pytest.importorskip("scipy.stats")
    x, y = np.random.default_rng(3).normal(size=(2, 50))
    want = stats.linregress(x, y)
    got = optimize.linear_regression(x, y)
    np.testing.assert_allclose(got, [want.slope, want.intercept, want.rvalue**2])
    for bad in ((x[:2], y[:2]), (x, y[:49]), (np.ones(5), np.arange(5.0))):
        with pytest.raises(ValueError):
            optimize.linear_regression(*bad)


def test_values_that_are_not_finite_are_refused():
    # "lm" returned the start as the solution: every step had a NaN error and was rejected.
    start = {0: np.array([7.0, 7.0]), 1: np.zeros(2)}
    graph = optimize.FactorGraph()
    graph.add_prior(1, np.zeros(2), 0.1)
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="^measurement: expected finite values, got"):
            graph.add_between(1, 0, np.array([bad, 1.0]), 0.1)
        with pytest.raises(ValueError, match="^value: expected finite values, got"):
            graph.add_prior(0, np.array([bad, 1.0]), 0.1)
    graph.add_between(1, 0, np.array([3.0, 1.0]), 0.1)
    assert graph.num_factors == 2  # nothing of the refused ones stays
    np.testing.assert_allclose(graph.optimize(start)[0], [3.0, 1.0], atol=1e-9)
    broken = {**start, 0: np.array([np.nan, 7.0])}
    with pytest.raises(ValueError, match=r"^initial\[0\]: expected finite values, got NaN"):
        graph.optimize(broken)
    with pytest.raises(ValueError, match=r"^values\[0\]: expected finite values, got NaN"):
        graph.total_error(broken)

    isam = optimize.Isam2()
    isam.add_pose(0, np.zeros(3))
    with pytest.raises(ValueError, match="^position: expected finite values, got NaN"):
        isam.add_pose(1, np.array([1.0, np.nan, 0.0]))
    isam.add_pose(1, np.ones(3))
    with pytest.raises(ValueError, match="^measurement: expected finite values, got inf"):
        isam.add_factor(0, 1, np.array([np.inf, 0.0, 0.0]), 0.1)

    with pytest.raises(ValueError, match="^x0: expected finite values, got NaN"):
        optimize.minimize_nelder_mead(lambda x: x[0] ** 2, np.array([np.nan]))
    index, one = np.arange(2), np.ones(2)
    for name, data, b in [("data", one * np.nan, one), ("b", one, np.array([1.0, np.inf]))]:
        with pytest.raises(ValueError, match=f"^{name}: expected finite values, got"):
            optimize.solve_cg(index, index, data, b)


# ── Inertial measurements ────────────────────────────────────────────────────

GRAVITY = np.array([0.0, 0.0, -9.81])
IMU_BIAS = np.array([0.02, -0.03, 0.01, 0.05, -0.04, 0.03])


def flight_position(t, derivative=0):
    """Position on a flight, or its first or second derivative, (N, 3)."""
    amplitude, w, phase = np.array([[3, 0.9, 0.2], [2, 1.3, 1.1], [0.8, 2.1, 0.5]]).T
    angle = np.multiply.outer(t, w) + phase
    waves = [np.sin(angle), np.cos(angle) * w, -np.sin(angle) * w**2]
    return amplitude * waves[derivative]


def turn(axis, angle):
    """Rotation matrices about a coordinate axis, (N, 3, 3) for (N,) angles."""
    i, j = (axis + 1) % 3, (axis + 2) % 3
    out = np.tile(np.eye(3), (*np.shape(angle), 1, 1))
    out[..., i, i] = out[..., j, j] = np.cos(angle)
    out[..., j, i] = np.sin(angle)
    out[..., i, j] = -np.sin(angle)
    return out


def flight_rotation(t):
    yaw, pitch, roll = 0.7 * t, 0.4 * np.sin(1.1 * t), 0.5 * np.sin(1.7 * t + 0.4)
    return turn(2, yaw) @ turn(1, pitch) @ turn(0, roll)


def flight_poses(t):
    poses = np.tile(np.eye(4), (len(t), 1, 1))
    poses[:, :3, :3] = flight_rotation(t)
    poses[:, :3, 3] = flight_position(t)
    return poses


def flight_log(seconds, rate=500):
    """Times, gyroscope and accelerometer with the constant IMU_BIAS and no noise."""
    t = np.arange(round(seconds * rate) + 1) / rate
    h = 1e-4
    body = flight_rotation(t).transpose(0, 2, 1)
    spin = body @ (flight_rotation(t + h) - flight_rotation(t - h)) / (2 * h)
    gyro = np.stack([spin[:, 2, 1], spin[:, 0, 2], spin[:, 1, 0]], axis=1)
    accel = (body @ (flight_position(t, 2) - GRAVITY)[:, :, None])[:, :, 0]
    return t, gyro + IMU_BIAS[:3], accel + IMU_BIAS[3:]


def test_preintegrated_motion_and_its_bias():
    # 0.4 s of a turn about z at 2 rad/s with (3, 0, 0) m/s^2 in the body frame.
    t = np.arange(101) / 100
    gyro, accel = np.tile([0.0, 0, 2], (101, 1)), np.tile([3.0, 0, 0], (101, 1))
    bias = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    arguments = t, gyro + bias[:3], accel + bias[3:], np.array([0.105, 0.505, 1.0])
    first, second = optimize.preintegrate_imu(*arguments, bias=bias)
    assert (first.duration, second.duration) == pytest.approx((0.4, 0.495))
    s, c = np.sin(0.8), np.cos(0.8)
    np.testing.assert_allclose(first.rotation, [[c, -s, 0], [s, c, 0], [0, 0, 1]], atol=1e-12)
    np.testing.assert_allclose(first.velocity, 1.5 * np.array([s, 1 - c, 0]), atol=1e-12)
    np.testing.assert_allclose(first.position, 0.75 * np.array([1 - c, 0.8 - s, 0]), atol=1e-12)
    np.testing.assert_array_equal(first.bias, bias)

    # The same samples with another first estimate, corrected afterwards.
    other = optimize.preintegrate_imu(*arguments)[0]
    assert np.linalg.norm(other.velocity - first.velocity) > 0.1
    again = other.with_bias(bias)
    np.testing.assert_allclose(again.position, first.position, atol=1e-14)
    np.testing.assert_allclose(again.covariance, first.covariance, rtol=1e-9, atol=1e-20)

    # The gyroscope's white noise and the walk of the accelerometer bias.
    noise = optimize.ImuNoise(gyro=1e-3, gyro_walk=1e-9, accel_walk=2e-3)
    covariance = optimize.preintegrate_imu(*arguments, noise=noise)[0].covariance
    np.testing.assert_allclose(covariance, covariance.T, atol=1e-20)
    np.testing.assert_allclose(covariance[2, 2], 1e-6 * 0.4, rtol=1e-6)
    np.testing.assert_allclose(np.diag(covariance)[12:], 4e-6 * 0.4, rtol=1e-9)
    assert np.linalg.eigvalsh(covariance).min() > 0
    np.testing.assert_allclose(other.with_noise(noise).covariance, covariance, rtol=1e-9, atol=1e-20)


def test_flight_from_camera_poses_and_an_imu():
    keyframes = np.arange(11) * 0.25
    t, gyro, accel = flight_log(2.5)
    imu = optimize.preintegrate_imu(t, gyro, accel, keyframes)
    truth, speeds = flight_poses(keyframes), flight_position(keyframes, 1)

    # A camera beside the IMU, in units of 0.4 m and in a world of its own.
    camera = np.eye(4)
    camera[:3, :3] = turn(0, 1.2) @ turn(1, -1.0)
    camera[:3, 3] = 0.05, -0.1, 0.02
    world = np.eye(4)
    world[:3, :3] = turn(2, -0.3) @ turn(1, 0.9)
    world[:3, 3] = 5, 2, -3
    seen = world @ truth @ camera
    seen[:, :3, 3] /= 0.4
    found = optimize.initialize_imu(seen, imu, camera, position_sigma=1e-4)
    assert found.scale == pytest.approx(0.4, rel=1e-3)
    assert 0 < found.scale_sigma < 0.01
    np.testing.assert_allclose(found.gravity, world[:3, :3] @ GRAVITY, atol=0.02)
    np.testing.assert_allclose(found.velocities, speeds @ world[:3, :3].T, atol=5e-3)
    np.testing.assert_allclose(found.bias[:3], IMU_BIAS[:3], atol=1e-4)
    np.testing.assert_allclose(found.poses[:, :3, :3], (world @ truth)[:, :3, :3], atol=1e-3)

    # The factor graph from a start without velocities and biases.
    graph, start = optimize.FactorGraph(), {}
    sigma = np.array([0.01] * 3 + [0.002] * 3)
    graph.add_prior(2, np.zeros(6), np.array([0.1] * 3 + [0.3] * 3))
    for k, pose in enumerate(truth):
        x, v, b = 3 * k, 3 * k + 1, 3 * k + 2
        graph.add_prior(x, pose, sigma)
        start |= {x: pose, v: np.zeros(3), b: np.zeros(6)}
        if k > 0:
            graph.add_imu((x - 3, v - 3, b - 3), (x, v, b), imu[k - 1], GRAVITY)
    solution = graph.optimize(start, "gn")
    np.testing.assert_allclose([solution[3 * k] for k in range(11)], truth, atol=1e-3)
    np.testing.assert_allclose([solution[3 * k + 1] for k in range(11)], speeds, atol=1e-3)
    np.testing.assert_allclose(solution[2], IMU_BIAS, atol=5e-3)

    # One measurement moves the first pose and velocity to the second.
    exact = imu[0].with_bias(IMU_BIAS)
    pose, velocity = exact.predict(truth[0], speeds[0], GRAVITY)
    np.testing.assert_allclose(pose, truth[1], atol=1e-5)
    np.testing.assert_allclose(velocity, speeds[1], atol=1e-4)
    corrected = imu[0].predict(truth[0], speeds[0], GRAVITY, bias=IMU_BIAS)[0]
    np.testing.assert_allclose(corrected, truth[1], atol=1e-3)


def test_poses_in_a_factor_graph():
    step = np.eye(4)
    step[:3, :3] = turn(2, np.pi / 2)
    step[0, 3] = 1.0
    graph = optimize.FactorGraph()
    graph.add_prior(0, np.eye(4), 1e-3)
    graph.add_between(0, 1, step, np.full(6, 0.1))
    graph.add_between(1, 2, step, 0.1)
    solution = graph.optimize({k: np.eye(4) for k in range(3)})
    np.testing.assert_allclose(solution[2], step @ step, atol=1e-6)
    with pytest.raises(ValueError, match="another length"):
        graph.add_prior(1, np.zeros(6), 0.1)
    with pytest.raises(ValueError, match="another length"):
        graph.optimize({0: np.eye(4), 1: np.eye(4), 2: np.zeros(6)})
    with pytest.raises(ValueError, match="sigma"):
        graph.add_prior(0, np.eye(4), np.full(5, 0.1))


def test_imu_arguments():
    t, gyro, accel = flight_log(1.0)
    keyframes = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    preintegrate = optimize.preintegrate_imu
    with pytest.raises(ValueError, match="gyro"):
        preintegrate(t, gyro[1:], accel, keyframes)
    with pytest.raises(ValueError, match="times"):
        preintegrate(t[::-1].copy(), gyro, accel, keyframes)
    with pytest.raises(ValueError, match="keyframes"):
        preintegrate(t, gyro, accel, np.array([0.5]))
    with pytest.raises(ValueError, match="cover"):
        preintegrate(t, gyro, accel, keyframes + 0.1)
    with pytest.raises(ValueError, match="accel"):
        preintegrate(t, gyro, np.full_like(accel, np.nan), keyframes)
    with pytest.raises(ValueError, match="accel_walk"):
        optimize.ImuNoise(accel_walk=0)
    imu = preintegrate(t, gyro, accel, keyframes)
    poses = flight_poses(keyframes)
    with pytest.raises(ValueError, match="keyframes"):
        optimize.initialize_imu(poses[:-1], imu)
    with pytest.raises(ValueError, match="gravity"):
        optimize.initialize_imu(poses, imu, gravity=-9.81)
    graph = optimize.FactorGraph()
    graph.add_prior(1, np.zeros(2), 1.0)
    with pytest.raises(ValueError, match="another length"):
        graph.add_imu((0, 1, 2), (3, 4, 5), imu[0], GRAVITY)
    # The refused factor leaves nothing behind.
    with pytest.raises(ValueError, match="another length"):
        graph.add_between(3, 1, np.zeros(3), 1.0)
    np.testing.assert_allclose(graph.optimize({1: np.ones(2)})[1], 0, atol=1e-6)
