# What is missing or weaker today

This document lists what RETINA does not have, or does worse than the library it wants to replace: OpenCV 5.x, Open3D,
SciPy, Shapely, Matplotlib, COLMAP and VSLoc-RS. It was checked on 27 December 2026 by reading the code. Nothing was built
or run for it.

It lists open gaps only. Fixed defects are in [docs/bug-log.md](docs/bug-log.md) and [CHANGELOG.md](CHANGELOG.md), and
earlier versions of this file are in the git history. Measured numeric differences are in
[docs/PARITY.md](docs/PARITY.md).

How to read the tables:

- **High**: many users of that area will meet it, and it gives a worse result or stops the work.
- **Medium**: it matters for some uses, or there is a way around it.
- **Low**: rare, or only a matter of speed, naming or documentation.
- "Not found" means that a search of the function names in `crates/*/src` gave no match. A feature under an unusual name
  could have been missed.
- The statements about the other libraries come from general knowledge of them, not from a comparison run.

## What matters most

1. RGB-D odometry accepts matches at any distance, so occlusions and moving objects disturb the pose.
2. Structure from motion needs one known, fixed camera and images in order, and it gives no dense model.
3. Most image filters take 8-bit images only.
4. The Python package has no trackers, optical flow, background subtraction, odometry, plotting or splat training.
5. Several functions that take a GPU context, or sit in a module named `gpu`, do the work on the CPU.
6. Webcams work only on Linux, only with a build feature, and only in the YUYV format.

## Devices and the hardware layer (`cv-hal`, `cv-runtime`)

| Where | What is missing or different | How you notice | Severity |
|---|---|---|---|
| `crates/features/src/akaze.rs` | AKAZE runs on the CPU for every device. An image on a GPU is downloaded first. The GPU kernels for AKAZE in `cv-hal` have no caller. | A GPU context does not make it faster. | Medium |
| `crates/features/src/sift.rs` | With a GPU context, the scale space, extrema, orientations and descriptors of SIFT are still computed on the CPU. | A GPU context gives little or no speed. | Medium |
| `crates/hal/src/gpu/compute_context_impl.rs` | No GPU operation takes `f64`. Resize, FAST, colour conversion, bilateral filter and threshold take `f32` and half floats. The others take `f32` only. | `NotSupported` for `f64` tensors. | Medium |
| the same file | `detect_objects`, `triangulate_points` and `find_chessboard_corners` do not exist on the GPU. `cv-calib3d` and `cv-sfm` have CPU versions of the last two. | `NotSupported`. | Low |
| `crates/hal/src/gpu_kernels` | Limits of single kernels: Sobel only for `dx = 1`, `dy = 1` and size 3; no nearest-neighbour resize; no grey to RGB; remap, undistort and bilateral filter only for one channel; remap without Lanczos; undistort only nearest or linear; box suppression up to 4096 boxes; nearest neighbours up to `k = 128`. | `NotSupported` or another error from `cv-hal`. | Medium |
| `crates/imgproc/src/geometry.rs`, `resize.rs` | Warps use the GPU only for linear interpolation with a zero border, and resize only for linear interpolation. Other modes run on the CPU without a message. | The result is right, the speed is that of the CPU. | Low |
| `crates/hal/src/cpu/compute_context_impl.rs` | The CPU backend has no `remap`, `undistort` or `stereo_sgm`, although `cv-imgproc` and `cv-calib3d` have CPU versions. Point cloud normals, TSDF integration, Lucas-Kanade, SIFT and ICP steps take `f32` only. | `NotSupported` when you use `ComputeContext` directly. | Medium |
| `ComputeContext::resize_with` | The CPU backend has linear interpolation only, the GPU no nearest neighbour. The `Interpolation` type of `cv-hal` has no area mode. | `NotSupported` for the other modes. `cv_imgproc::resize` has them all. | Low |
| `ComputeContext::detect_objects` on the CPU | It is a sliding window over three contrast measures, not a trained detector. The trait documentation speaks of an ONNX model. No other crate calls it. | Detections have no relation to an object class. | Medium |
| `crates/hal/src/mlx.rs` | The Apple MLX backend is a placeholder. Its work goes to the CPU backend, and sparse products return an error. | Choosing MLX gives CPU speed. | Medium |
| `BackendType::{Cuda, TensorRT, DirectML}`, features in `crates/hal/Cargo.toml` | The names exist, but there is no backend behind them. The features `cuda`, `tensorrt`, `directml` and `webgpu` are empty. | Turning on a feature changes nothing. | Medium |
| `crates/runtime/src/memory.rs`, `pipeline/` | Buffer synchronisation and `Kernel` nodes of a pipeline work only on a GPU device. | `NotSupported` on a machine without a GPU. | Low |

## Compared with OpenCV

### Images, features, photo and video

| Where | What is missing or different | How you notice | Severity |
|---|---|---|---|
| `crates/imgproc` | Most public filters, warps and resizes take 8-bit images only, in Python too. The median filter also takes 16 bits. OpenCV takes 16-bit and float images for most of them. | Medical, thermal, depth and HDR images must be reduced to 8 bits first. | High |
| `crates/imgproc` | Not found: border padding, lookup tables, weighted sums, flips and right-angle rotations, colour range masks, histogram comparison and back projection, a public integral image. | You write these by hand or with the `image` crate. | Medium |
| `crates/imgproc` | Not found: shape matching (the Hu moments exist), convexity defects, minimum enclosing circle, polar warps, Gabor filters, generalised Hough transform, guided filter. | The function is missing. | Low |
| `crates/imgproc/src/grab_cut.rs` | The `Eval` mode learns the colour models again from the mask (documented). OpenCV keeps the models between calls. | A second call can differ from OpenCV. | Low |
| `crates/features` | Not found: BRISK, FREAK, SURF, MSER, AGAST, a blob detector, and a line segment detector. The LBD line descriptor exists, so you must bring your own lines. | The function is missing. | Medium |
| `crates/features/src/orb.rs` | ORB has no `first_level`, `edge_threshold` or `wta_k`. | These OpenCV settings cannot be copied. | Low |
| `crates/video/src/tracking` | The trackers (template, mean shift, KCF, MOSSE) keep the size of the box fixed and use one channel only. Not found: CSRT, CamShift and neural trackers. | The box no longer fits when the object comes closer or moves away. | High |
| `crates/video/src/mog2.rs` | Colour frames and shadow detection run on the CPU. Not found: the KNN background subtractor. | Less speed with colour video on a GPU. | Low |
| `crates/video/src/optical_flow.rs` | Dense flow is Farneback only. TV-L1 exists only as a GPU function in `cv-hal`. Not found: DIS flow, video stabilisation. | Fewer methods to choose from. | Low |
| `crates/photo/src/inpaint.rs` | `inpaint_ns` ignores its `radius` and solves a simplified equation step by step. `cv2.INPAINT_NS` marches inwards and uses the radius. | Changing `radius` has no effect, and the result differs from OpenCV. | Medium |
| `crates/photo` | Not found: seamless cloning, stylisation, pencil sketch, detail enhancement, contrast-preserving decolorisation, alignment of HDR exposures. | HDR photographs taken by hand must be aligned first. | Low |

### Calibration, detection, networks and video files

| Where | What is missing or different | How you notice | Severity |
|---|---|---|---|
| `crates/objdetect/src/haar_cascade` | There is no loader for OpenCV's XML cascades. You must build a `HaarCascade` in code. | The well-known face cascades cannot be used directly. | High |
| `crates/objdetect` | HOG gives a descriptor only, without a classifier or people detector. Not found: face detector, barcodes, micro QR codes. | Only markers and normal QR codes are ready to use. | Medium |
| `crates/calib3d` | No detection of circle grids. Chessboards work, and `cv-objdetect` finds ChArUco boards. | Calibration images with a circle grid cannot be used. | Medium |
| `crates/dnn` | Reads ONNX only. The default engine runs on the CPU. An Nvidia GPU needs the feature `ort` and an installed ONNX Runtime. | Slow inference in a default build. | High |
| `crates/dnn` | `forward` takes a batch of one; `run` takes batches. There are no 16-bit float tensors. There is no decoding of detection or segmentation outputs. | You write the last step for models such as YOLO. | Medium |
| `crates/videoio` (cameras) | Cameras work only on Linux with the feature `v4l2`, only in YUYV, and only at a resolution that the camera offers exactly. | `open_camera` fails on other systems. Many webcams give high resolutions only as MJPEG, which is not read. | High |
| `crates/videoio` (files) | Without the feature `ffmpeg`, formats such as MP4 need the `ffmpeg` and `ffprobe` programs. No hardware decoding was found. | An error if the programs are not installed. | Medium |

## Compared with Open3D

| Where | What is missing or different | How you notice | Severity |
|---|---|---|---|
| `crates/3d/src/odometry`, `crates/hal/src/gpu_kernels/rgbd_odometry.wgsl` | RGB-D odometry has no limit on the distance between matched points, on the CPU or the GPU. A match counts as soon as the projected pixel has a depth and a normal. Open3D has a limit for the depth difference. | Occlusion edges and moving objects pull the pose, and `fitness` counts them as good matches. | High |
| `crates/3d/src/odometry` | The intensity and hybrid methods run on the CPU only. The number of iterations and the pyramid levels cannot be set. | No GPU speed with colour. | Medium |
| `crates/3d/src/gpu` | The module says that it accelerates all major 3D algorithms. Transforms, point-to-plane ICP, Laplacian smoothing, ray casting and depth integration in it run on the CPU, and the normals search their neighbours there. | A GPU context does not make them faster. | Medium |
| `crates/3d/src/gpu` | `match_stereo_ctx` returns an error without a GPU. `voxel_based_normals_simple` ignores the voxel size, and `approximate_normals_simple` ignores `epsilon` (both documented). | `NotSupported`, or a parameter without effect. | Low |
| `crates/3d/src/tsdf`, `crates/3d/src/raycasting` | `TSDFVolume::integrate_ctx` and `cast_rays_mesh_ctx` always run on the CPU, also with a GPU group. | Slower than Open3D on a GPU for large scenes. | Medium |
| `crates/3d/src/mesh/reconstruction/poisson.rs` | Poisson reconstruction uses regular grids and limits `depth` to 8 without a message (documented). Open3D uses an octree and goes deeper. | Fine detail is lost in large scans. | High |
| `crates/3d/src/mesh/reconstruction` | `alpha_shapes` calls ball pivoting; it does not filter a Delaunay tetrahedralisation. The public module `delaunay` is empty. | Alpha shapes differ from Open3D. | Medium |
| `crates/3d` (`compute_obb`) | The oriented box comes from the principal axes only, so it is not the smallest box. | Boxes can be larger than needed. | Low |
| `crates/registration` | Not found: public point-to-point ICP and generalised ICP. ICP needs target normals. On a GPU only plain point-to-plane ICP is available. | You estimate normals first. | Medium |
| `crates/3d`, `crates/pointcloud` | Not found: tetrahedral meshes, line sets, texture atlases, mesh booleans, mesh deformation, Poisson-disk sampling. There is no capture from depth cameras. | The function is missing. | Medium |
| `crates/io` | Mesh readers drop texture coordinates, textures and materials. | A textured model loads without its texture. | Medium |
| `crates/viewer` | It shows point clouds only and has no depth buffer. The point drawn last wins, not the nearest one. | Points at the back show through, and meshes cannot be shown. | High |
| `docs/VIEWER.md` | The document says that `--image` shows nothing. The camera code has changed since; whether the problem remains was not tested. | Possibly an empty window. | Low |

## Compared with the reference for 3D Gaussian Splatting

| Where | What is missing or different | How you notice | Severity |
|---|---|---|---|
| `crates/rendering/src/gaussian_splatting` | Rendering and training run on the CPU only. | Training takes much longer than with a GPU trainer. | High |
| `train.rs` | Training learns one colour per splat, whatever the viewing direction. The renderer itself does support view-dependent colour. | Reflections and shiny surfaces are learned badly. | High |
| `optimize.rs` | `DensificationConfig::{min_opacity, clone_threshold, split_threshold}` are not read (documented). | Changing them has no effect. | Low |
| `scene.rs` | Camera models outside the pinhole, radial, OpenCV and fisheye families are rejected, for example `FOV`. | An error when the scene is loaded. | Low |

## Compared with COLMAP, SLAM systems and VSLoc-RS

The comparison with VSLoc-RS is in [docs/VS_REFERENCE_COMPARISON.md](docs/VS_REFERENCE_COMPARISON.md) and is not repeated
here.

| Where | What is missing or different | How you notice | Severity |
|---|---|---|---|
| `crates/sfm` (`map_views`) | All views share one `CameraIntrinsics`, which is not refined. Lens distortion must be removed from the features first. `cv-optimize` can refine intrinsics, but the mapper does not use it. | You need a calibrated camera. A wrong focal length bends the model. | High |
| `crates/sfm` (`PairSelection`) | Pairs are chosen for ordered images, optionally with a search for similar views. There is no matching of all pairs. | Unordered photo collections may fall apart into several maps. | High |
| `crates/sfm` | Not found: dense multi-view stereo, global mapping, the COLMAP database, focal length from EXIF, alignment to GPS. | The result is a sparse model. Use another tool for a dense one. | Medium |
| `crates/slam` | The tracker uses ORB features only and no IMU. IMU preintegration exists in `cv-optimize`, but it is not connected. | Tracking is lost more easily in fast motion, and the scale stays unknown with a single camera. | High |

## Compared with SciPy and Shapely

| Where | What is missing or different | How you notice | Severity |
|---|---|---|---|
| `crates/math/src/special.rs` | `bessel_k0` has a relative error of up to 1.6e-3 just above `x = 2` (documented). SciPy is accurate to round-off. | The third digit can be wrong. | Medium |
| `crates/math/src/integrate.rs` | `ode_solve` has a fixed step, without error control or a method for stiff problems. `quad` takes finite limits and one dimension only. | You choose the step yourself. | Medium |
| `crates/math` (statistics) | Only the normal distribution, t-tests, linear regression and Pearson correlation. Not found: chi-squared, Kolmogorov-Smirnov and rank tests, other distributions. | The function is missing. | Medium |
| `crates/math` | Not found: matrix exponential, sparse direct solver, scattered-data and radial basis interpolation, fitted B-splines, hierarchical clustering. | The function is missing. | Low |
| `crates/signal_proc` | The public filter designs are Butterworth low-, high- and band-pass, and `firwin`. There is no band-stop, elliptic or public Chebyshev design, and no second-order sections. | High-order narrow filters lose accuracy in the `b, a` form. | Medium |
| `crates/signal_proc` | `find_peaks` knows only height and distance. `welch`, `stft` and `spectrogram` have no choice of window. Discrete wavelets are Haar, Db2 and Db4. | No selection by prominence or width. | Low |
| `crates/optimize` | `curve_fit` takes one independent variable and no bounds. `minimize` has Nelder-Mead, BFGS and L-BFGS-B, without general constraints. Not found: global optimisation, linear programming. | The problem must be rewritten. | Medium |
| `crates/optimize/src/sparse.rs`, `gpu_solver.rs` | Sparse products and conjugate gradients on the GPU compute in `f32`. The default tolerance of `GpuCgSolver` is 1e-10, which `f32` often cannot reach. | The solver may not reach its tolerance. | Medium |
| `crates/optimize/src/factors.rs` | `RangeFactor` panics on a type of variable that it does not support. | The program stops instead of returning an error. | Low |

## Compared with Matplotlib

| Where | What is missing or different | How you notice | Severity |
|---|---|---|---|
| `crates/plot` | Not found: contour, box, violin, pie, polar and arrow plots, 3D lines and surfaces, logarithmic axes, annotations. 3D plots show points only. | The plot type is missing. For a logarithmic axis, take the logarithm of the data yourself. | Medium |
| `crates/plot` | Output is PNG, SVG and HTML. There is no PDF. | Convert the SVG for a paper. | Low |

## Python package and command line

| Where | What is missing or different | How you notice | Severity |
|---|---|---|---|
| `cv_native.video` | It contains `VideoCapture` only. Optical flow, background subtraction, trackers, Kalman filters, image alignment, writing videos and cameras exist in Rust only. | The name does not exist. | High |
| `cv_native` | Not bound: RGB-D odometry, plotting, localization, evaluation, splat rendering and training. | The name does not exist. | High |
| `cv_native.photo`, `cv_native.imgproc` | Not bound: HDR merging, BM3D, Drago and Mantiuk tone mapping, watershed, GrabCut, flood fill, drawing of shapes and text. | The name does not exist. | Medium |
| `cv_native.signal`, `cv_native.optimize` | Signal has six functions (`fft`, `ifft`, `welch`, `butter_lowpass`, `filtfilt`, `find_peaks`). The general optimisers other than Nelder-Mead are not bound. | Use SciPy next to it. | Medium |
| `crates/cli` | The program has only `trajectory`, `model` and `retrieval`, which evaluate results. | There is no command for reconstruction, calibration or localization. | Low |

## Public code that nothing uses

A caller finds these in the documentation, but no other crate uses them, so problems in them can stay unseen.

| Where | What is wrong | Severity |
|---|---|---|
| `spatial_gpu::build_kdtree` in `crates/hal/src/gpu_kernels/mod.rs` | It builds no tree. Its queries compare all points. | Low |
| `simplify_mesh` and `compute_distance_field` in the same file | They run on the CPU although they are in GPU modules (documented). | Low |
| `GpuSparseMatrix` in `crates/hal/src/gpu_sparse.rs` | Only its own tests use it. | Low |
| `KernelFuser` in `crates/runtime/src/pipeline/fusion.rs` | `Pipeline` never calls it, so pipelines are not fused. A custom pattern returns an error. | Low |

## Identifiers of the second review

Comments in some tests name findings of an earlier review in this file. All of these are fixed. The full text is in the
git history.

| Identifier | Finding |
|---|---|
| g-h3 | AKAZE: zero gradients must not count in the contrast histogram. |
| g-h7 | Lucas-Kanade in `cv-hal`: the difference in time was sampled at a whole-pixel offset. |
| g-h9 | Stereo matching: the marker for "no match". |
| g-h10 | Descriptor matching against an empty set. |
| g-i1 | A pipeline must move its data between host and device. |
| g-i2 | Lucas-Kanade in `cv-video`: sub-pixel accuracy. |
| g-i3 to g-i6 | PCD and OBJ readers: compressed data, field counts, packed colours, negative indices. |
| g-i11 | FFmpeg: one packet can hold several frames. |
| g-m1, g-c7 | Essential matrix: RANSAC with samples of five points, needed to start SLAM in forward motion. |
| g-x6 | Voxel downsampling on the GPU: wrong stride. |
| g-x7 | Dot product and scaling of vectors on the GPU: wrong bindings. |
