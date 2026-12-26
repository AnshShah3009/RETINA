"""How the package behaves inside a Python process: fork, threads, signals and memory."""

import os
import subprocess
import sys
import textwrap
import threading
import time
import uuid

import numpy as np
import pytest
from cv_native import features, geometry, imgproc, optimize, signal, slam

CAMERA = np.array([[260.0, 0, 160], [0, 260, 120], [0, 0, 1]])


def python(script, **env):
    """Run a script in an interpreter of its own and return the finished process."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=300,
    )


def assert_passes(script, **env):
    done = python(script, **env)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]


# ── fork ─────────────────────────────────────────────────────────────────────

needs_fork = pytest.mark.skipif(not hasattr(os, "fork"), reason="there is no fork here")


@needs_fork
def test_a_forked_pool_gives_the_results_of_the_parent():
    # The threads of the parent do not exist in a child, which waited for them forever.
    assert_passes("""
        import multiprocessing, sys
        import numpy as np
        from cv_native import geometry, imgproc

        image = np.random.default_rng(0).integers(0, 256, (480, 640), np.uint8)
        points = np.random.default_rng(1).random((5000, 3), np.float32)

        def work(_):
            small = imgproc.resize(image, (320, 240))
            _, distances = geometry.KDTree(points).query(points, 3)
            edges = imgproc.canny(image, 50, 99)
            return int(imgproc.blur(image, (5, 5)).sum()), int(small.sum()), \\
                int(edges.sum()), float(distances.sum())

        expected = work(0)
        pool = multiprocessing.get_context("fork").Pool(2)
        try:
            results = pool.map_async(work, range(4)).get(timeout=60)
        finally:
            pool.terminate()
        assert results == [expected] * 4, (results, expected)
        assert work(0) == expected  # the parent goes on with its own threads
    """)


@needs_fork
def test_every_docstring_example_runs_in_a_forked_child():
    assert_passes("""
        import doctest, os, signal
        import cv_native
        from cv_native import imgproc
        import numpy as np

        imgproc.blur(np.zeros((9, 9), np.uint8), (3, 3))
        child = os.fork()
        if child == 0:
            failed = 1
            try:
                signal.signal(signal.SIGALRM, signal.SIG_DFL)
                signal.alarm(200)
                failed = 0
                runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
                for name in cv_native.__all__:
                    module = getattr(cv_native, name)
                    if name != "__version__":
                        for test in doctest.DocTestFinder().find(module, name):
                            print(test.name, flush=True)
                            runner.run(test)
                failed = int(runner.failures > 0)
            finally:
                os._exit(failed)
        status = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
        assert status == 0, f"the child ended with {status}"
    """)


@needs_fork
def test_a_forked_child_keeps_the_device_and_refuses_the_gpu():
    # A GPU that the parent opened cannot be used in the child: the driver has no threads there.
    assert_passes("""
        import os, signal
        import numpy as np
        from cv_native import imgproc, runtime

        image = np.zeros((9, 9), np.uint8)
        imgproc.blur(image, (3, 3))
        child = os.fork()
        if child == 0:
            code = 1
            try:
                signal.alarm(60)
                with runtime.use_device("cpu"):
                    imgproc.blur(image, (3, 3))
                    assert runtime.get_device() == "cpu"
                assert runtime.get_device() == "auto"
                assert runtime.gpu_available() is False
                try:
                    runtime.set_device("gpu")
                except RuntimeError as error:
                    assert "'spawn'" in str(error), error
                    code = 0
            finally:
                os._exit(code)
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    """)


@needs_fork
def test_a_parent_that_only_counted_its_threads_has_started_them():
    assert_passes("""
        import os, signal
        import numpy as np
        from cv_native import geometry, runtime

        threads = runtime.num_threads()
        child = os.fork()
        if child == 0:
            code = 1
            try:
                signal.alarm(60)
                assert runtime.num_threads() == threads
                points = np.random.default_rng(0).random((5000, 3), np.float32)
                _, distances = geometry.KDTree(points).query(points, 1)
                assert not distances.any()
                code = 0
            finally:
                os._exit(code)
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    """)


@needs_fork
def test_a_tracker_of_the_parent_is_refused_in_a_forked_child():
    # Its loop closer has threads of its own, and an outcome of theirs would never come.
    assert_passes("""
        import os, signal
        import numpy as np
        from cv_native import imgproc, slam

        camera = np.array([[260.0, 0, 160], [0, 260, 120], [0, 0, 1]])
        noise = np.random.default_rng(0).integers(0, 256, (240, 320), np.uint8)
        image = imgproc.gaussian_blur(noise, (5, 5), 1.0)
        depth = np.full((240, 320), 2.0, np.float32)
        tracker = slam.Slam((320, 240), camera)
        tracker.process_frame(image, depth)
        points = tracker.num_map_points
        child = os.fork()
        if child == 0:
            code = 1
            try:
                signal.alarm(60)
                assert tracker.num_map_points == points > 0
                for call in (tracker.finish, tracker.trajectory,
                             lambda: tracker.process_frame(image, depth)):
                    try:
                        call()
                    except RuntimeError as error:
                        assert "fork()" in str(error), error
                    else:
                        raise AssertionError("not refused")
                own = slam.Slam((320, 240), camera)
                own.process_frame(image, depth)
                own.finish()
                assert own.num_map_points == points
                code = 0
            finally:
                os._exit(code)
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
        tracker.finish()
    """)


# ── Threads ──────────────────────────────────────────────────────────────────


def together(*tasks):
    """Run the tasks at the same time and return the exceptions they raised."""
    errors = []

    def guarded(task):
        try:
            task()
        except Exception as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=guarded, args=(task,)) for task in tasks]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return errors


def test_a_viewer_reads_the_counters_while_slam_works():
    rng = np.random.default_rng(0)
    image = imgproc.gaussian_blur(rng.integers(0, 256, (240, 320), np.uint8), (5, 5), 1.0)
    depth = np.full((240, 320), 2.0, np.float32)
    tracker = slam.Slam((320, 240), CAMERA)
    done = threading.Event()
    seen = []

    def track():
        try:
            for _ in range(10):
                tracker.process_frame(image, depth)
        finally:
            done.set()

    def view():
        while not done.is_set():
            seen.append((tracker.num_map_points, tracker.num_keyframes, tracker.num_loops))
            time.sleep(0.0005)

    assert together(track, view) == []
    poses, _ = tracker.trajectory()
    assert len(poses) == 10
    assert tracker.num_map_points > 0 and tracker.num_keyframes > 0
    assert (tracker.num_map_points, tracker.num_keyframes, tracker.num_loops) >= seen[-1]


def test_a_volume_is_read_while_it_is_filled():
    depth = np.full((240, 320), 2.0, np.float32)

    def cloud_after(volume, extract):
        def fill():
            for _ in range(10):
                volume.integrate(depth, CAMERA)

        assert together(fill, extract) == []
        return volume.extract_point_cloud().points

    volume = geometry.TSDFVolume(0.02, 0.08, depth_scale=1.0)
    alone = cloud_after(geometry.TSDFVolume(0.02, 0.08, depth_scale=1.0), lambda: None)

    def extract():
        for _ in range(10):
            volume.extract_point_cloud()

    shared = cloud_after(volume, extract)
    assert len(alone) > 1000
    assert np.array_equal(np.sort(shared, axis=0), np.sort(alone, axis=0))


def test_poses_are_added_while_isam_solves():
    isam = optimize.Isam2()
    isam.add_pose(0, np.zeros(3))
    done = threading.Event()

    def solve():
        while not done.is_set():
            isam.update()

    def grow():
        try:
            for i in range(1, 60):
                isam.add_pose(i, np.array([i + 0.1, 0.0, 0.0]))
                isam.add_factor(i - 1, i, np.array([1.0, 0.0, 0.0]), sigma=0.1)
        finally:
            done.set()

    assert together(solve, grow) == []
    isam.update()
    assert isam.num_nodes == 60 and isam.num_factors == 59


# ── Signals ──────────────────────────────────────────────────────────────────


@pytest.mark.skipif(sys.platform != "linux", reason="uses POSIX shared memory")
def test_waiting_for_a_gpu_ends_with_ctrl_c():
    name = f"cv_native_test_{uuid.uuid4().hex[:12]}"
    try:
        assert_passes(
            """
            import os, signal, threading, time
            from cv_native import runtime

            # A shell starts its background jobs with SIGINT ignored.
            signal.signal(signal.SIGINT, signal.default_int_handler)
            runtime.mock_init_device(0, 1000)
            runtime.reserve_device(0, 1000)
            threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
            start = time.monotonic()
            try:
                runtime.wait_for_gpu(0, 500, timeout_ms=60_000)
            except KeyboardInterrupt:
                assert time.monotonic() - start < 30
            else:
                raise AssertionError("500 MB cannot be free")

            # The limit still holds, and the message names all of it.
            start = time.monotonic()
            try:
                runtime.wait_for_gpu(0, 500, timeout_ms=350)
            except RuntimeError as error:
                assert "0.35 s" in str(error), error
                assert time.monotonic() - start >= 0.35

            # Memory that gets free ends the wait.
            threading.Timer(0.3, lambda: runtime.release_device(0)).start()
            runtime.wait_for_gpu(0, 500, timeout_ms=60_000)

            # What cannot be waited for is reported at once.
            start = time.monotonic()
            try:
                runtime.wait_for_gpu(255, 500, timeout_ms=60_000)
            except RuntimeError as error:
                assert "Invalid device index" in str(error), error
                assert time.monotonic() - start < 30

            # Without any time to wait, the message still gives the reason.
            runtime.reserve_device(0, 1000)
            for device, reason in [(255, "Invalid device index"), (0, "used=1000/1000MB")]:
                try:
                    runtime.wait_for_gpu(device, 500, timeout_ms=0)
                except RuntimeError as error:
                    assert reason in str(error), error
                else:
                    raise AssertionError(f"device {device} cannot have 500 MB free")
            """,
            CV_RUNTIME_SHM=name,
        )
    finally:
        for leftover in (f"/dev/shm/{name}", f"/dev/shm/{name}.lock"):
            if os.path.exists(leftover):
                os.unlink(leftover)


# ── Memory ───────────────────────────────────────────────────────────────────

IMAGE = np.zeros((20, 20), np.uint8)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: imgproc.blur(IMAGE, (10**13 + 1, 3)), "ksize"),
        (lambda: imgproc.blur(IMAGE, (2**31 - 1, 2**31 - 1)), "ksize"),
        (lambda: imgproc.gaussian_blur(IMAGE, (3, 10**13 + 1), 1.0), "ksize"),
        (lambda: imgproc.adaptive_threshold(IMAGE, block_size=2**32 - 1), "block_size"),
        (lambda: imgproc.bilateral_filter(IMAGE, 65535, 1.0, 1.0), "d"),
        (lambda: imgproc.bilateral_filter(IMAGE, 0, 1.0, 1e30), "sigma_space"),
        (lambda: imgproc.corner_subpix(IMAGE, np.ones((1, 2)), (10**7, 10**7)), "window"),
        (lambda: signal.butter_lowpass(10**13, 1.0, 10.0), "order"),
        (lambda: features.sift_detect_and_compute(IMAGE, sigma=1e12), "sigma"),
    ],
)
def test_sizes_without_a_meaning_are_refused(call, message):
    # Those that need more memory than there is ended the interpreter.
    with pytest.raises(ValueError, match=f"^{message}: expected"):
        call()


@pytest.mark.skipif(sys.platform != "linux", reason="limits the memory of a process")
@pytest.mark.parametrize(
    "call",
    [
        "imgproc.resize(image, (65535, 65535))",
        "imgproc.resize(image, (30000, 30000))",
        "imgproc.resize(np.zeros((9, 9, 3), np.uint8), (65535, 65535))",
        "imgproc.warp_affine(image, np.eye(3)[:2], (65535, 65535))",
        "imgproc.warp_perspective(image, np.eye(3), (65535, 65535))",
        "imgproc.structuring_element('rect', (60000, 60000))",
        "imgproc.structuring_element('rect', (15000, 15000))",
        "calib.undistort_maps(K, np.zeros(4), (65535, 65535))",
        "calib.undistort_maps(K, np.zeros(4), (20000, 20000))",
        "dnn.blob_from_images(image, size=(20000, 20000))",
        "objdetect.CharucoBoard((5, 4), 1.0, 0.7, '4x4_50').draw((60000, 60000))",
        "objdetect.draw_marker('4x4_50', 0, 60000)",
        "geometry.create_sphere((0, 0, 0), 1.0, 10**8)",
        "geometry.create_sphere((0, 0, 0), 1.0, 10**13)",
        "geometry.create_sphere((0, 0, 0), 1.0, 2**63 - 1)",
        "geometry.TriangleMesh(np.eye(3, dtype=np.float32), np.array([[0, 1, 2]]))"
        ".sample_points(10**13)",
    ],
)
def test_a_result_that_does_not_fit_raises_memory_error(call):
    # A failed allocation in Rust ends the process, with everything a notebook held.
    assert_passes(
        f"""
        import os, resource
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:1])
        import numpy as np
        from cv_native import calib, dnn, geometry, imgproc, objdetect

        image = np.zeros((20, 20), np.uint8)
        K = np.array([[50.0, 0, 10], [0, 50, 10], [0, 0, 1]])
        imgproc.blur(image, (3, 3))  # starts the threads
        resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
        try:
            {call}
        except MemoryError as error:
            assert "does not fit into memory" in str(error), error
        else:
            raise AssertionError("no exception")
        """,
        RAYON_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MALLOC_ARENA_MAX="1",
    )


# ── Work that grows with the input ───────────────────────────────────────────


def seconds(call, repeat=5):
    """Processor time of this thread, which other programs do not add to; the best of a few."""

    def once():
        start = time.thread_time()
        call()
        return time.thread_time() - start

    return min(once() for _ in range(repeat))


def test_strided_arrays_are_copied_as_fast_as_numpy_copies_them():
    # One element at a time took 90 times as long as the copy for a crop.
    rng = np.random.default_rng(0)
    gray = rng.integers(0, 256, (1080, 1920), np.uint8)
    color = rng.integers(0, 256, (1080, 1920, 3), np.uint8)
    points = rng.random((200_000, 4), np.float32)
    for call, array in [
        (imgproc.histogram, gray[100:900, 200:1700]),
        (imgproc.histogram, color[..., 0]),
        (imgproc.histogram, gray.T),
        (geometry.PointCloud, points[:, :3]),
    ]:

        def copied(call=call, array=array):
            return call(array.copy(order="C"))

        assert seconds(lambda call=call, array=array: call(array)) < 5 * seconds(copied)


def test_a_loop_over_keypoints_takes_the_same_time_for_each():
    few, many = (features.KeyPoints(np.zeros((n, 2))) for n in (4_000, 80_000))
    # An item built an index array as long as the list: 20 times the time here.
    ratio = seconds(lambda: list(many), 3) / 80_000 / (seconds(lambda: list(few)) / 4_000)
    assert ratio < 5
