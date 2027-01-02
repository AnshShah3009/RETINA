# Python bindings

`cv_native` is a Python package around the RETINA crates. It needs Python 3.10 or
later and NumPy, and takes and returns NumPy arrays.

```bash
pip install maturin
maturin develop --release          # build and install into the active environment
python -c "import cv_native; print(cv_native.__version__)"
```

| Module | Content |
|---|---|
| `imgproc` | filters, edges, morphology, resize and warps, thresholds, histograms, contours, Hough lines and circles |
| `features` | FAST, Harris, Shi-Tomasi, ORB, SIFT, AKAZE, BRIEF, LBD; matching |
| `geometry` | `PointCloud`, `TriangleMesh`, `KDTree`, `TSDFVolume`; normals, registration, RGB-D odometry, segmentation, reconstruction |
| `objdetect` | ArUco and AprilTag markers, ChArUco boards, QR codes, barcodes |
| `calib` | chessboards, camera and fisheye calibration, undistortion, PnP, camera rigs, hand-eye calibration, homography, epipolar geometry, triangulation |
| `stereo` | calibration and rectification of two cameras, disparity maps, points from disparities |
| `slam` | RGB-D, stereo and monocular SLAM, also with an IMU |
| `sfm` | structure from motion: cameras and points from the features of a series of images, or of photos in any order from cameras that nobody calibrated |
| `localization` | the pose of a new image in a map of images |
| `optimize` | factor graphs, iSAM2, IMU preintegration, Nelder-Mead, conjugate gradients |
| `signal` | Fourier transform, Welch, Butterworth, peaks |
| `photo` | panoramas, inpainting, denoising, tone mapping |
| `video` | reading and writing videos (GIF, image sequences and, with the `ffmpeg` program installed, other files); optical flow, image alignment, background subtraction, object trackers, Kalman filter |
| `io` | point clouds, meshes, LAS, Gaussian splats, COLMAP models, TUM, EuRoC and KITTI data |
| `dnn` | ONNX networks |
| `runtime` | device choice and shared GPU memory |

`help(cv_native.imgproc.canny)` shows the arguments and an example of a function.
[python_examples](../python_examples/README.md) has complete scripts.

The package is not on PyPI. `maturin build --release` writes a wheel to
`target/wheels`; one wheel serves every CPython from 3.10 on (`abi3`).

## Layout

| Path | Content |
|---|---|
| `crates/python/src/<domain>.rs` | Rust side of one submodule |
| `crates/python/src/helpers.rs` | the only conversion layer: arrays in, arrays out, GIL, panics |
| `crates/python/src/errors.rs` | the only mapping from RETINA errors to exceptions |
| `crates/python/python/cv_native/<domain>.py` | re-exports `cv_native._native.<domain>` |
| `crates/python/python/cv_native/<domain>.pyi` | type stubs |
| `crates/python/tests/test_<domain>.py` | tests |

`cv_native._native` is the compiled module and is private.

## Conventions

**Names.** Free functions with `snake_case` names and OpenCV's argument order.
A class exists only for something with state, such as a point cloud or a tracker.

**Images** are `(H, W)` or `(H, W, C)`, and the result has the dtype and the number of
dimensions of the input. Sizes such as `ksize` and `dsize` are `(width, height)`, as in
OpenCV. Three-channel images are RGB: OpenCV loads BGR. Filters, morphology, warps, resizes
and `threshold` take uint8, uint16 and float32; the other functions of `imgproc` take uint8.

**Points** are `(N, 3)` float32, or `(N, 2)` in the plane. Pixels that a computation needs
exactly, such as keypoints and corners, are `(N, 2)` float64; `calib` takes either type. Matrices and poses are
float64, `(3, 3)` or `(4, 4)`, laid out as NumPy prints them. Indices are int64. Binary
descriptors are `(N, B)` uint8, float descriptors `(N, D)` float32. No function returns a
Python list of numbers.

**No silent conversion.** A wrong dtype is a `TypeError`, a wrong shape or value a
`ValueError`. The message starts with the argument name and says what was expected and
what was given:

```text
TypeError: image: expected dtype uint8 and shape (H, W), got dtype float64 and shape (4, 4); convert it with .astype(numpy.uint8)
```

Any memory layout is accepted: slices with steps, Fortran order, read-only arrays.

**Copies and threads.** Every input array is copied once, while the GIL is held; then the
GIL is released for the work. Borrowing would be faster by one `memcpy`, but another
Python thread could write to the array while Rust reads it. Results are handed over
without a copy. An input is never modified.

NumPy's OpenBLAS keeps its threads spinning for a while after a matrix product, and they
then compete with RETINA's threads. A short call right after a large product can take
several times as long: `calib.find_chessboard_corners` took 19 ms instead of 3 ms, and
OpenCV's version 4.5 ms instead of 2.5 ms. Where that matters, set
`OPENBLAS_NUM_THREADS=1` before NumPy is imported.

Several threads may call methods of one `Slam` or `TSDFVolume`; they take turns. Changing a
`PointCloud`, `TriangleMesh` or `FactorGraph` while another thread computes on it can raise
`RuntimeError("Already borrowed")`.

**Processes.** After `fork()`, as `multiprocessing` does by default on older Python
versions, the functions work in the child, but on the CPU: `runtime.gpu_available()` is
`False` there if the parent has used the package. A `Slam` made before the fork cannot be
used in the child. Processes started with `spawn` or `forkserver` have no such limits.

**Errors.** Invalid input is a `ValueError`, I/O an `OSError`, an unsupported operation
a `NotImplementedError`, everything else a `RuntimeError`. A panic inside RETINA becomes
`RuntimeError("<function>: internal error: ...")`; please report it.

**Devices.** Importing the package starts no GPU. Functions with a GPU version follow
`runtime.set_device("auto" | "cpu" | "gpu")`, or `with runtime.use_device("cpu"):` for
one block. `runtime.devices()` lists what there is. Where the GPU version of a function
gives another result than the CPU version, the binding uses the CPU and a comment says why:
warps.

**Differences from OpenCV.** The docstring names the OpenCV function that a function
stands for, and says where the two differ. The reference is OpenCV 5; the tests also accept
OpenCV 4, whose warps round positions to 1/32 pixel.

## Adding a binding

1. Write the function in `crates/python/src/<domain>.rs`. It reads, runs and writes:

   ```rust
   /// Smooth an image with a normalised box filter, `cv2.blur`.
   ///
   /// Args:
   ///     image: (H, W) uint8.
   ///     ...
   ///
   /// Example:
   ///     >>> ...
   #[pyfunction]
   fn name<'py>(
       py: Python<'py>,
       image: &Bound<'py, PyAny>,
       radius: f32,
   ) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
       positive("radius", radius)?;
       Gray::read("image", image)?.filter(py, "name", |gray| Ok(cv_crate::name(gray, radius)?))
   }
   ```

   Check every value that would make the Rust function panic or loop, before `run`.
   Anything that takes longer than a few microseconds goes inside `run` (`Gray::filter`
   calls it). For a device choice use `runtime::runner()` inside `run`.
2. Add it to `functions!` in `register` of that file.
3. Add it to `<domain>.pyi`, in `__all__` too.
4. Test it in `test_<domain>.py`: values against `cv2` or `open3d`
   (`pytest.importorskip`) or against stored literals, then a wrong dtype, a wrong shape
   and an empty input.

A new submodule also needs `submodule(...)` in `lib.rs`, `<domain>.py`, and its name in
`__init__.py` and `__init__.pyi`. A new crate error type needs one `From` in `errors.rs`.

## Tests

```bash
pip install pytest mypy              # opencv-python and open3d are optional
maturin develop
pytest
```

`test_package.py` holds the rules for the whole package: the stubs agree with the module
(`mypy.stubtest`), every public function has a docstring that names each argument, every
example in a docstring runs, and importing loads no GPU driver. `test_examples.py` runs the
scripts in `python_examples`. Tests that need a GPU, `cv2`, `open3d`, `scipy` or `PIL` are
skipped when it is missing.

The two Rust test groups run with `cargo`; the second needs a libpython to link to:

```bash
cargo test -p cv-python
CV_PYTHON_LINK_LIB=1 cargo test -p cv-python --features python-link-tests --test binding_contract
```
