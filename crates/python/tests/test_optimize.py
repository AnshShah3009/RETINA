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
