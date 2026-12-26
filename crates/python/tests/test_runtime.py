"""Device choice, scheduling options and the memory coordinator."""

import os
import subprocess
import sys
import textwrap
import threading
import uuid

import pytest
from cv_native import runtime


@pytest.fixture(autouse=True)
def default_device():
    yield
    runtime.set_device("auto")
    runtime.set_execution_mode("normal")


def test_device_choice_is_validated():
    with pytest.raises(
        ValueError, match="device: expected one of 'auto', 'cpu', 'gpu', got 'cuda'"
    ):
        runtime.set_device("cuda")
    with pytest.raises(TypeError):
        runtime.set_device(0)
    assert runtime.get_device() == "auto"


def test_use_device_nests_and_survives_exceptions():
    runtime.set_device("cpu")
    outer = runtime.use_device("auto")
    with pytest.raises(KeyError), outer:
        assert runtime.get_device() == "auto"
        with runtime.use_device("cpu"), outer:
            assert runtime.get_device() == "auto"
        assert runtime.get_device() == "auto"
        raise KeyError
    assert runtime.get_device() == "cpu"


def test_use_device_only_affects_its_own_thread():
    seen = []
    with runtime.use_device("cpu"):
        thread = threading.Thread(target=lambda: seen.append(runtime.get_device()))
        thread.start()
        thread.join()
    assert seen == ["auto"]


def test_the_cpu_is_always_listed_first():
    first = runtime.devices()[0]
    assert (first.backend, first.name) == ("cpu", "cpu")
    assert repr(first).startswith("Device(id=")


def test_gpu_choice_agrees_with_gpu_available():
    if runtime.gpu_available():
        runtime.set_device("gpu")
        assert runtime.get_device() == "gpu"
        assert any(d.backend != "cpu" for d in runtime.devices())
    else:
        with pytest.raises(RuntimeError, match="no GPU available"):
            runtime.set_device("gpu")
        assert runtime.get_device() == "auto"


@pytest.mark.parametrize("mode", ["strict", "normal", "adaptive_basic", "adaptive_aggressive"])
def test_execution_mode_round_trips(mode):
    runtime.set_execution_mode(mode)
    assert runtime.get_execution_mode() == mode


def test_unknown_execution_mode():
    with pytest.raises(ValueError, match="mode: expected one of 'strict'"):
        runtime.set_execution_mode("Strict")


def test_workload_hints_compare():
    assert runtime.WorkloadHint.Latency == runtime.WorkloadHint.Latency
    assert runtime.WorkloadHint.Latency != runtime.WorkloadHint.Throughput


def test_affinity_group_zero_is_refused():
    with pytest.raises(ValueError, match="group_id: expected a positive number, got 0"):
        runtime.join_affinity_group(0)


@pytest.mark.skipif(sys.platform != "linux", reason="uses POSIX shared memory")
def test_processes_share_the_memory_coordinator():
    """Two processes reserve memory on one mock device and see each other."""
    script = textwrap.dedent(
        """
        import subprocess, sys
        from cv_native import runtime

        def used():
            return [(m.used_mb, m.free_mb) for m in runtime.device_memory() if m.device == 3]

        if sys.argv[1] == "parent":
            runtime.mock_init_device(3, 1000)
            runtime.reserve_device(3, 600)
            child = subprocess.run([sys.executable, "-c", sys.argv[2], "child"])
            assert child.returncode == 0
            assert used() == [(600, 400)], used()
            runtime.release_device(3)
            assert used() == [(0, 1000)], used()
        else:
            assert used() == [(600, 400)], used()
            try:
                runtime.wait_for_gpu(3, 500, timeout_ms=50)
            except RuntimeError:
                pass
            else:
                raise AssertionError("500 MB cannot be free")
            runtime.reserve_device(3, 300)
            assert used() == [(900, 100)], used()
            runtime.release_device(3)
        """
    )
    name = f"cv_native_test_{uuid.uuid4().hex[:12]}"
    try:
        done = subprocess.run(
            [sys.executable, "-c", script, "parent", script],
            env={**os.environ, "CV_RUNTIME_SHM": name},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert done.returncode == 0, done.stderr
    finally:
        for leftover in (f"/dev/shm/{name}", f"/dev/shm/{name}.lock"):
            if os.path.exists(leftover):
                os.unlink(leftover)


@pytest.mark.skipif(sys.platform != "linux", reason="uses POSIX shared memory")
def test_a_process_that_ends_gives_its_memory_back():
    name = f"cv_native_test_{uuid.uuid4().hex[:12]}"
    region = f"/dev/shm/{name}"
    script = (
        "from cv_native import runtime\n"
        "runtime.mock_init_device(3, {total})\n"
        "runtime.reserve_device(3, 900)\n"
        "print(runtime.device_memory()[-1].total_mb)\n"
    )
    try:
        for total in (1000, 2000):
            done = subprocess.run(
                [sys.executable, "-c", script.format(total=total)],
                env={**os.environ, "CV_RUNTIME_SHM": name},
                capture_output=True,
                text=True,
                timeout=120,
            )
            assert done.returncode == 0, done.stderr
            assert done.stdout.split() == [str(total)]
            assert not os.path.exists(region)
    finally:
        if os.path.exists(region):
            os.unlink(region)


@pytest.mark.skipif(sys.platform != "linux", reason="uses POSIX shared memory")
def test_the_reason_for_a_missing_coordinator_is_named():
    script = "from cv_native import runtime; runtime.reserve_device(3, 10)"
    done = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "CV_RUNTIME_SHM": "no/such/dir"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "RuntimeError" in done.stderr
    assert "no/such/dir" in done.stderr
