"""Choose a device, and share GPU memory between two processes.

The second part needs no GPU: it reserves memory of a made-up device with 100 MB.
"""

import os
import pathlib
import subprocess
import sys
import time

DEVICE = 3


def child():
    from cv_native import runtime

    start = time.perf_counter()
    runtime.wait_for_gpu(DEVICE, needed_mb=50, timeout_ms=20_000)
    runtime.reserve_device(DEVICE, 50)
    print(f"  child: got 50 MB after {time.perf_counter() - start:.1f} s", flush=True)
    runtime.release_device(DEVICE)


def main():
    # The name of the shared memory must be set before the first use of the runtime.
    name = f"cv_native_example_{os.getpid()}"
    os.environ["CV_RUNTIME_SHM"] = name
    import numpy as np
    from cv_native import imgproc, runtime

    for device in runtime.devices():
        print(device)
    image = np.random.default_rng(0).integers(0, 256, (480, 640), np.uint8)
    for choice in ("cpu", "gpu") if runtime.gpu_available() else ("cpu",):
        with runtime.use_device(choice):
            print(f"{choice}: mean after a blur {imgproc.blur(image, (5, 5)).mean():.2f}")

    runtime.mock_init_device(DEVICE, total_mb=100)
    runtime.reserve_device(DEVICE, 80)
    print("parent: holds 80 of 100 MB", flush=True)
    process = subprocess.Popen([sys.executable, __file__, "child"])
    time.sleep(1)
    print("parent: releases it", flush=True)
    runtime.release_device(DEVICE)
    assert process.wait() == 0
    for file in pathlib.Path("/dev/shm").glob(f"{name}*"):  # Linux keeps it otherwise
        file.unlink()


if __name__ == "__main__":
    child() if sys.argv[1:] == ["child"] else main()
