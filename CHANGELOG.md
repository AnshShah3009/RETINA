# Changelog

All notable changes to RETINA are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (before 1.0, minor versions may break
APIs; breaking changes are marked **Breaking**).

Contributors: add a line under **Unreleased** for user-visible changes. Defects
also get a row in [docs/bug-log.md](docs/bug-log.md).

## [Unreleased]

### Added

- **Breaking** for code that builds a `cv_sfm::mapper::Mapping` itself: its new field
  `others` holds the maps of views that could not be joined to the main one. They used to
  be dropped.
- `cv_sfm::mapper` joins maps that share a view at a fast turn but hardly a landmark in it,
  by a vote of all their landmarks on the scale.
- `cv_native.stereo`: depth from two cameras in Python. Stereo calibration and
  rectification for perspective and fisheye lenses, semi-global matching, and points from
  a disparity map.
- `cv-calib3d`: `stereo_calibrate_lens` for any lens model, with fixed or refined cameras;
  `stereo_rectify` and `stereo_rectify_fisheye`, which fit the view to the lenses as
  `cv2.stereoRectify` does; `reproject_disparity` and `filter_speckles`.
- `cv_native.calib`: calibration in Python. Chessboards, camera and fisheye calibration,
  undistortion, PnP, homography, fundamental and essential matrix, triangulation.
- `cv_native.sfm`: structure from motion in Python. `map_views` takes what the feature
  detectors return and gives cameras, points and observations.
- `cv_slam::Lens::correct` is public.
- `cv_imgproc::hough::hough_circles_with_params` with all parameters of
  `cv2.HoughCircles(HOUGH_GRADIENT)`, and `cv_native.imgproc.hough_circles`.
- `cv_slam::tracking::Tracker::depth_refinement` says what the dense refinement of
  the last RGB-D frame did.
- `cv-io`: binary PLY in both byte orders and PLY meshes with faces; COLMAP binary
  models; `*_with_offset` readers and writers that keep map coordinates precise
  in LAS, PCD, OBJ and PLY.
- `cv-plot`: PNG export, histograms, heatmaps with colour bars, error bars and
  filled bands.
- Open-source project files: the MIT license, third-party notices, `CONTRIBUTING.md`,
  `CODE_OF_CONDUCT.md`, `SECURITY.md`, `GOVERNANCE.md`, issue forms, a pull
  request template, CODEOWNERS, Dependabot, `docs/ARCHITECTURE.md`, a docs index,
  and `scripts/check.sh` to run CI's checks locally. README examples are doctested.
- `cv-features`: OpenCV's `detectMarkers` pipeline in `ArucoDetector`
  (`DetectorParameters`, corner refinement, rejected candidates); AprilTag
  16h5/25h9/36h10/36h11 dictionaries; the four `CharucoParameters` options.
- `cv-imgproc`: `find_contours_with` (all retrieval modes, SIMPLE approximation,
  hierarchy); `cv-calib3d`: `corner_subpix_with` (window, zero zone, criteria).
- `cv-hal`: f16/bf16 GPU paths for threshold, FAST, bilateral, colour conversion
  and resize; GPU morphology; `GaussianPyramidPlan` with CubeCL graph replay.
- `cv-hal` feature `cubecl-cuda` runs the CubeCL kernels natively on CUDA;
  `cubecl_proto::default_device` picks CUDA when usable, otherwise wgpu, and
  returns an error on a machine without a GPU.
- `cubecl_advanced::bilateral_filter_opencv`, a CubeCL bilateral filter with
  OpenCV's disc kernel, reflect-101 border and radius rule. At 1080p on an RTX
  5070 Ti it is 3 to 6 times faster than the WGSL kernel for diameters 5 to 31,
  when calls are batched.
- `cubecl_advanced::gaussian_blur_sigma`, a CubeCL Gaussian blur with any sigma
  and kernel size and a replicated border, as on the CPU and WGSL backends, 1.5
  to 3 times faster than WGSL at 1080p through wgpu when calls are batched.
- `cubecl_advanced::sobel`, CubeCL Sobel gradients with ksize 3 or 5 and a
  replicated border, as on the CPU backend.
- `cubecl_backend::voxel_coordinates`, a CubeCL kernel that returns exact integer
  voxel coordinates.
- Benchmarks: `crates/hal/benches/gpu_ops.rs`, `crates/features/benches/features_cpu.rs`.
- `cubecl_geometry`, CubeCL `cvt_color`, `threshold`, `resize`, `resize_with`,
  `warp`, `warp_with`, `remap`, `undistort`, `morphology`, `pyramid_down` and
  `convolve_2d`, with every filter, border and structuring element, matching
  OpenCV 5.1.
- `cubecl_features`, CubeCL `canny` with its hysteresis on the GPU, `hough_lines`,
  `hough_circles`, `match_template`, `fast_detect`, `extract_keypoints`,
  `orb_orientations`, `orb_descriptors`, `nms`, `nms_boxes` for any number of
  boxes, `match_descriptors`, `match_descriptors_l2`, `sift_extrema`,
  `sift_descriptors` and `stereo_match` (block matching), checked against OpenCV
  5.1 and the CPU backend.
- `cubecl_volume`, CubeCL TSDF integration, raycasting and mesh extraction,
  `radix_sort_u32`, `radix_sort_key_value_u32`, `pointcloud_transform`,
  `pointcloud_normals`, `voxel_downsample` with the mean of each voxel, `spmv`,
  `triangulate_points`, `mog2_update`, pyramidal `optical_flow_lk`, `farneback`
  and `tvl1_optical_flow`, checked against Open3D, OpenCV 5.1 and the CPU backend.
- CI runs on `research/cubecl`, tests CubeCL and f16/bf16 kernels on the macOS
  Metal runner, triggers on shader and fixture changes, and fails on any warning.

- `cv-hal` (`cubecl`): `cubecl_launch::run` launches CubeCL kernels in the same
  short slices; `cubecl_launch::set_slice_budget` changes their length.
- `cv-hal`: `GpuContext::run_kernel` and `kernel_batch` launch compute kernels in
  slices of a few milliseconds, so the desktop stays usable while the GPU works;
  `CV_GPU_SLICE_MS` and `GpuContext::set_slice_budget` change the length. See
  "Sharing the GPU" in `docs/ARCHITECTURE.md`.

- `cv-calib3d`: `HandEyeMethod::Daniilidis`. `estimate_two_view_geometry` tells
  planar and rotation-only image pairs from general ones and returns the relative
  pose; `decompose_homography` matches `cv2.decomposeHomographyMat`.
- `cv-features`: `DescriptorKind` picks Hamming or L2 matching from the descriptor;
  `Vocabulary` clusters SIFT with k-means; `Sift::upsample` and `Sift::n_features`.
- `cv-sfm` and `cv-localization` work with SIFT; `View::from_descriptors`.
- `cv-features`: `sift::to_root_sift` turns SIFT descriptors into RootSIFT, in Python
  `sift_detect_and_compute(..., root=True)`; `Matcher::knn_match` for any descriptor.
- `cv-sfm`: `MapperConfig::for_sift`. With RootSIFT, maps of TUM fr1/room are 3.1 to 4.4 cm off
  instead of 5.7 to 10.8, about as good as COLMAP's. See
  [docs/localization.md](docs/localization.md#mapping-results).
- `cv-localization`: several retrieved views are solved together, and landmarks are
  matched again near their projection (`pooled_views`, `rematch_radius`).
- `cv-slam`: `Slam` closes loops: it recognises a place by its bag of words, checks
  it by PnP, corrects the poses (with scale, for a monocular map) and merges the
  points. `process_stereo_images` tracks a rectified stereo pair.
- `cv-optimize`: `BundleProblem`, a bundle adjustment on the reduced camera system
  with robust losses and shared intrinsics; `SimilarityGraph`; `BlockCholesky`.
- `cv-dnn`: `DnnNet::run` with any number of named inputs and outputs of seven
  types; `blob_from_images`, bit-identical to OpenCV's `blobFromImage`; the optional
  `ort` feature loads ONNX Runtime at run time for CPU, CUDA and AMD NPUs, and
  `DnnNet::report` tells what a network runs on.
- `cv-imgproc`: the conversions of `cv2.cvtColor` for u8 and f32 (HSV, HLS, Lab, Luv,
  YCrCb, YUV, XYZ, 4:2:0 and 4:2:2 video formats, Bayer); `median_blur`;
  `get_affine_transform`, `get_perspective_transform`, `perspective_transform`.
- `cv-imgproc`: filters, morphology, warps and `remap` take RGB, RGBA and any other
  u8 image.
- `cv-video`: `Mog2` marks shadows and takes colour frames, with the masks of
  OpenCV's MOG2.
- `cv-hal`: `gaussian_blur_with_border` and `sobel_with_border` on every backend.

- `cv-objdetect`: QR codes. `QrDetector` finds and reads every version at any angle,
  tilted or mirrored, several per image; `QrEncoder` writes them.
- `cv-objdetect`: the remaining ArUco dictionaries of OpenCV 5.1 (1000-marker sets,
  7x7, `ARUCO_ORIGINAL`, `ARUCO_MIP_36h12`); `ArucoDetector::detect_with_confidence`.
- `cv-core`, `cv-calib3d`: `LensModel` with OpenCV's 14-coefficient lens and the
  fisheye lens, for projection, undistortion, PnP and calibration
  (`calibrate_camera_extended`, `calibrate_camera_fisheye`);
  `get_optimal_new_camera_matrix` and its fisheye counterpart.
- `cv-calib3d`: `UsacOptions` with RANSAC, MSAC, MAGSAC and LMedS scoring for
  homography, fundamental, essential and PnP; robust affine and similarity fits in
  2-D and 3-D.
- `cv-pointcloud`: `segment_shapes` (several planes, spheres or cylinders),
  `region_growing`, `farthest_point_sampling`, `bounding_sphere`, `median_spacing`,
  `orient_normals_to_viewpoint`.
- `cv-3d`: `DepthRegistration` lines a depth image up with a colour camera,
  `warp_frame` moves one to another place; `ball_pivoting_radii`.
- `cv-rendering`: `render_mesh`, `draw_mesh` and `render_mesh_depth` on the CPU.
- `cv-videoio`: colour frames, frame times and exact seeking; `create_video` writes
  H.264, H.265, VP9, AV1, MPEG-4, Motion JPEG and lossless FFV1. Both use the
  installed `ffmpeg` program, nothing is linked. `list_cameras` lists Linux cameras
  without opening them.
- `cv-io`: `read_splat` and `write_splat`.
- `cv-imgproc`: `ColorModel::Oklab`; `alpha_composite` with the 13 Porter-Duff
  operators; `phase_correlate`. `cv-video`: `find_transform_ecc` aligns two images.

- `cv-registration`: `registration_ransac` with `RansacRegistrationOption` (samples,
  confidence, mutual filter, edge length check, seed), and
  `cv_native.geometry.registration_ransac`; `registration_gnc` in Python takes the loss.
- `cv-3d`: `KDTree::nearest_within`.

- `cv-hal`: `cubecl_volume::dense_icp_step`, the CubeCL kernel of dense ICP.
- `cv-slam`: a camera that is lost for a third of a second goes on in a new part of
  the map, which is joined to the old one when it recognises a place
  (`Tracker::restart_after`, `KeyFrame::part`, `LoopClosure::joined`). It used to stay
  lost until it was back.
- `cv-calib3d`: `undistort_features` corrects detected features for the lens, so that the
  image need not be resampled. `cv-slam`: `Tracker::lens` does that for every frame,
  with the lens models of OpenCV including `fisheye`; `dist_coeffs` and `fisheye` of
  `cv_native.slam.Slam`. `cv-io`: `tum::colour_camera`. The benchmarks `tum_sfm` and
  `tum_benchmark` used to ignore the lens of TUM fr1.
- `cv-features`: `Orb::detect_and_describe` and `MatchType::distance` are public.
- `cv-slam`: `Slam::trajectory` returns the pose of every frame, corrected by the
  adjustments and loops that came after it, and the part of the map it is in;
  `Tracker::depth_noise`; the example `tum_slam` runs and scores TUM RGB-D sequences.
- `cv_native.slam.Slam`: `process_stereo`, `trajectory` and `num_loops`.
- `cv-features`: `Orb::with_even_spread` spreads keypoints over the image and the
  pyramid, on the CPU and the GPU; `even_spread` in `features.orb_detect_and_compute`.
- `cv-features`: `Vocabulary::nearest_words`, `BowDatabase::add_vector` and `entries`.
- `cv-core`: `hamming_distance`, eight bytes at a time.

### Changed

- **Breaking:** `cv_calib3d::SgmMatcher` is new. It compares census transforms, gives
  disparities with fractions, and reports NaN where it does not trust a match. On 27
  Middlebury scenes that played no part in choosing its parameters, 4.6 % of its disparities
  are off by more than one pixel (the best mode of `cv2.StereoSGBM`: 6.3 %). It leaves more
  pixels out, 8 % against 5 %, mostly on surfaces with little texture;
  `uniqueness_ratio: 0` fills most of them. On the 2014 training set it went from 49 % wrong
  in 540 ms to 9.5 % in 15 ms. `p1` and `p2` now count differing census bits, and the field
  `paths` is gone: there are always eight.
- **Breaking:** `BlockMatcher` reports NaN instead of -1 for a pixel without a match. With a
  negative range -1 is also a disparity. `disparity_to_depth` and `disparity_to_pointcloud`
  accept every positive disparity, no longer only those from 0.5.
- `stereo_calibrate_planar` and the functions built on it fit both cameras and the pose
  between them to all points at once. `StereoCalibrationResult` has the new field
  `rms_reprojection_error`.

- `cv-slam` closes loops in the background, and no frame waits for it any more. The map is
  corrected a fixed number of frames after a loop was found, so results stay
  reproducible. Call the new `Slam::finish` (`cv_native.slam.Slam.finish`) after the
  last frame, or set `Slam::loops_in_background` to `false` for the old behaviour. See
  [docs/performance.md](docs/performance.md#slam-on-tum-rgb-d).
- `cv-slam` is faster: 14 instead of 21 ms per frame of TUM fr1/room with depth, and 25
  instead of 29 ms without, in spite of the searches that keep the scale.
- `cv-calib3d`: `solve_pnp_ransac` tries its samples on several threads, with the same
  result.
- **Breaking:** the `keypoints`, `descriptors` and `depths` of `cv_slam::KeyFrame` are in an `Arc`.
- `cv-sfm` maps all 120 views of the TUM fr1 benchmark instead of 99, with errors of 1.0,
  2.0 and 5.7 cm instead of 2.3, 9.6 and 10.9 cm. It matches verified pairs again along
  their epipolar lines (`MapperConfig::guided_matching`), registers the best supported
  view first, holds local adjustments by the cameras around them, and drops wrong
  observations. `ba_robust_kernel` is now on by default and means Huber's kernel. See
  [docs/localization.md](docs/localization.md#mapping-results).
- `cv-slam` tracks TUM fr1/desk and fr1/room to the end, where it used to lose a
  quarter and more than half of the frames, and with a smaller error. It uses 1000
  evenly spread keypoints, weights reprojection errors by pyramid level and depth by its
  noise. See [docs/performance.md](docs/performance.md#slam-on-tum-rgb-d).
- `cv-sfm` corrects its map from loops, joins maps grown from different seeds, also by the
  matches between them, and matches existing landmarks again. This can take longer than
  before. The example `tum_sfm` uses SIFT unless `--detector orb` is given. In `MapperConfig`,
  `seed_hypotheses` is now the number of maps that may be grown, `seed_candidates` the
  number of seeds tried for them, and `min_pair_inliers` applies after guided matching.
- `cv-slam`: `LoopCloser::refine_iterations` is 25 by default instead of 40, and local
  bundle adjustment without depth covers twice `Tracker::local_ba_window` keyframes.
- ORB takes about a third of the time per frame on one thread, with the same result.
- **Breaking:** `cv_slam::KeyFrame` has new fields, `depths` and `part`, and `Slam` can no longer
  be written as a struct literal.
- **Breaking:** `GNCOptimizer` loses `geometric_cost_threshold`, takes 100
  `gnc_iterations` by default, and `solve_registration` takes `&self`.
- **Breaking:** `ComputeContext::hough_circles` takes the gray image, not an edge
  map, and finds the edges itself.
- **Breaking:** `ComputeContext::dense_icp_step` takes a `(1, H, W)` depth image or
  the planar `(4, H, W)` output of `tsdf_raycast` as its target; anything else is an
  error. The CPU and the GPU used to expect two other, different layouts.
- `cv_native.slam.Slam` follows the chosen device; it used to run on the CPU only.
- **Breaking:** the Python package `cv_native` is rebuilt around NumPy arrays, with
  one submodule per domain, type stubs, and Python 3.10 or later. The `Py*` classes
  are gone. See [docs/PYTHON.md](docs/PYTHON.md).
- **Breaking:** `ArucoDictionary` and `ColorModel` have new variants, and
  `DetectorParameters` a new field, `valid_bit_id_threshold`.
- `warp_affine` with nearest interpolation rounds exact halves to even, and
  `corner_subpix` gives the bits of OpenCV 5.1; both followed 4.13.
- Camera calibration has analytic derivatives and runs until it converges.
- `BlockMatcher` with its default options runs on the CPU: the GPU kernel has no
  uniqueness test and used to ignore the option.
- **Breaking:** `cv-sfm`: `bundle_adjust` uses `cv_optimize`'s `BundleProblem`
  and returns its report or an error. `BundleAdjustmentConfig` loses `lambda` and
  `use_sparsity`, `MapperConfig` loses `ba_use_sparsity`, and
  `convergence_threshold` is now relative to the cost. `bundle_adjust_ctx` and the
  parameter, residual and Jacobian methods of `SfMState` are gone.
- `cv-plot`: `Plot::save` picks the format from the file extension; it wrote SVG
  into `.png` files.
- **Breaking:** `GpuContext::create_compute_pipeline` returns a `ComputeKernel`
  (it dereferences to `wgpu::ComputePipeline`); launch it with `run_kernel`.
  `cv_hal::batch::BatchExecutor`, which nothing used and which could not be
  paced, gives way to `KernelBatch`.
- `DeviceSelector::Default` picks a discrete GPU if there is one, not the first
  adapter listed, which could be the one that draws the desktop.
- **Breaking:** workspace restructure
  ([decision record](docs/superpowers/specs/2026-11-03-workspace-structure-design.md)):
  - New crate `cv-objdetect` holds ArUco, ChArUco, AprilTag (`markers`), HOG and
    Haar cascades, moved from `cv-features` (OpenCV's `objdetect` module).
    `cv-features` no longer depends on `cv-calib3d`.
  - RANSAC and USAC move from `cv_features::{ransac, usac}` to
    `cv_calib3d::{ransac, usac}`.
  - `corner_subpix`, `corner_subpix_with` and `SubpixCriteria` move to
    `cv-imgproc`; `cv-calib3d` still re-exports them.
  - `TriangleMesh` moves to `cv_core::mesh` (re-exported by `cv_3d::mesh` and
    `cv_io::mesh`); `cv-io` no longer depends on `cv-3d` or wgpu.
  - `cv-scientific` is removed; use `cv-math`, `cv-geometry2d`, `cv-signal` and
    `cv-pointcloud` directly.
- RETINA is licensed under MIT (`license = "MIT"` in every crate). OpenCV- and
  AprilTag-derived content keeps its notices in `THIRD_PARTY_NOTICES.md`.
- One implementation each for statistical outlier removal, voxel downsampling
  and kNN normal estimation (f64 kernels in `cv-pointcloud`; `cv-3d` and the
  `cv-pointcloud` `PointCloud` functions delegate), and for the gray bilateral
  filter (`cv_imgproc::bilateral_filter_gray`; `cv_photo::bilateral_filter`
  delegates, and `cv-photo` now depends on `cv-imgproc`).
- `cv_3d::gpu::voxel_downsample` uses the global voxel grid and returns sorted,
  deterministic output (it anchored the grid at the first point and returned
  hash-map order).
- Every crate shares the workspace version (0.2.0), edition, MSRV 1.95, licence
  and repository through `[workspace.package]`. `tests/crate_layers.rs` enforces
  the crate layer order, and CI runs `cargo deny` (advisories, licences, sources).
- **Breaking:** `approx_poly_dp` returns `Result` and rejects negative, NaN or
  huge epsilon, as OpenCV does.
- **Breaking:** `ArucoDetector`'s tuning fields are replaced by `params:
  DetectorParameters`; `get_marker` returns OpenCV's bit grid (1 = white);
  `markers::ArucoDictionary` is now the `aruco` dictionary enum.
- **Breaking:** `CharucoParameters::min_markers` defaults to 2 (OpenCV's default).
- **Breaking:** multichannel tensors are planar CHW in `resize` (CPU and GPU), and
  GPU dense optical flow returns planar `(u, v)` planes; the CubeCL Lucas-Kanade
  flow returns `[2, h, w]` with OpenCV's sign.
- **Breaking:** single-channel-only operations return `InvalidInput` for
  multichannel input on every backend; resizing an empty source to a non-empty
  size returns `InvalidInput`.
- GPU Farneback and TV-L1 are ports of OpenCV's algorithms (`Tvl1Config` gained
  `num_scales`, `scale_step`, `median_filtering`; defaults are OpenCV's).
- Dependencies: wgpu 30, CubeCL 0.11, egui 0.38, nalgebra 0.35, rand 0.10,
  rstar 0.14, las 0.11, pollster 1.0, criterion 0.8.

- **Breaking:** SIFT returns OpenCV's keypoints, orientations and descriptors. The
  octave of a keypoint is -1 for the doubled image, and descriptors made by earlier
  versions do not match new ones.
- **Breaking:** `MapperConfig::planar_score_margin` is replaced by
  `max_homography_ratio`; `PairModelDiagnostic` gains `motion` and `rotation_inliers`.
- `cv-sfm` verifies and seeds image pairs with the 5-point solver, in parallel.
- `LocalizationResult::inliers` counts each query keypoint once.
- **Breaking:** `ComputeContext` has two new required methods,
  `gaussian_blur_with_border` and `sobel_with_border`.
- **Breaking:** `stereo_match` returns `NotSupported` for semi-global matching, which
  it had answered with block matching.
- `Slam::new` turns loop closure on; map point indices change when a loop closes.
- `Mog2` with `detect_shadows` uses OpenCV's algorithm, so its masks can differ from
  before. One-channel networks get BT.601 luma from `DnnNet::preprocess`.

### Security

- Dependencies updated for RustSec advisories: `serde_json` 1.0.157
  (RUSTSEC-2026-0649, -0650, -0659) and `heapless` 0.9.4 (RUSTSEC-2026-0574 to
  -0582). `geo` 0.34 and `i_overlay` 9 drop the copy of `heapless` 0.8 that had no
  fix. Yanked `serde` 1.0.229 and `pin-project-lite` 0.2.17 are replaced.

### Fixed

- `cv-calib3d`: `find_chessboard_corners` finds boards in photos. It failed as soon as anything
  else in the image looked like a corner of a board, or a lens bent the board: it found none
  in OpenCV's 13 sample photos, and now finds all.
- `cv-core`, `cv-calib3d`: `Ransac`, `LMedS`, `Prosac` and `estimate_usac`, and with them
  `find_essential_mat_ransac` and others, give the same result for the same data. Their
  samples were random in every call.
- `cv-slam` with one camera keeps its scale in fast turns: 10.6 instead of 54 cm
  mean error on TUM fr1/room.
- `cv-slam` no longer follows a few matches that agree by accident when the camera turns
  fast: 1.7 instead of 2.1 cm mean error on TUM fr1/desk and 5.1 instead of 6.2 cm on
  fr1/room.
- `cv-slam` finds more true loops and refuses doubtful ones, corrects maps whose scale has
  shrunk to a few percent, and joins two parts of a map where tracking tore.
- `cv-sfm`: loops and matches between existing landmarks correct the map, landmarks of
  only two views no longer bend it, and a wrong map is not kept because it has all views.
- `cv-calib3d`: `solve_pnp_ransac` returns the least-squares pose of its inliers, and
  `estimate_two_view_geometry` finds the right motion more often over short baselines and
  in forward motion (90 % of the directions within 3.4 instead of 9.2 degrees over short
  baselines).
- `cv_core::Pose::new` always makes a proper rotation. From a rounded matrix it kept a
  quaternion that was not of unit length, and a pose converted back and forth, as in
  bundle adjustment, grew or shrank a little more each time.
- A program no longer crashes when it ends while NVIDIA's Vulkan driver compiles
  kernels in the background, on WGSL and CubeCL.
- `registration_ransac_based_on_feature_matching` finds the alignment as often as
  Open3D. It used the 1000 closest feature matches only, and on clouds of 12000
  points at most 6 of those were right.
- `registration_gnc` aligns clouds that start any distance apart, with every loss. It
  used to return the identity for them.
- `registration_icp` and its variants return the pose the iterations end at, not an
  earlier one with a higher fitness.
- RGB-D tracking on a GPU no longer diverges. Its error is that of the CPU: 0.037 m
  against kilometres on a rendered sequence of 20 frames.
- `hough_circles` returns the circles of `cv2.HoughCircles(HOUGH_GRADIENT)` bit for
  bit on the CPU and the GPU, which used to disagree. On the GPU it takes 2 to 3 ms
  instead of 130 ms at 1080p.
- AprilTags with a few wrong cells are read, with OpenCV 5.1's limits, and
  `AprilTagDetection::hamming` counts them.
- `draw_text` no longer mirrors its characters.
- `orient_normals` spreads the sign along a minimum spanning tree, as Open3D does. It
  left up to 1604 of 2500 normals of a cube on the wrong side.
- `BlockMatcher` on a GPU honours the metric, the full disparity range and even
  block sizes, or leaves the work to the CPU.
- `estimate_two_view_geometry` refines its motion to the minimum of the Sampson
  distance.
- `cv_3d::is_gpu_available` and `gpu_info` no longer create a GPU device per call.
- The linked FFmpeg backend honours the colour matrix and rotation of a video.
- The V4L2 test uses a camera only when `CV_VIDEOIO_V4L2_DEVICE` names one.
- `cv-dnn`: colour models got grey images from `DnnNet::preprocess`.
- `cv-imgproc`: Gaussian blur, Sobel and morphology honour the border on a GPU; they
  replicated the edge. `remap` handles infinite and NaN coordinates.
- `cv-calib3d`: `SgmMatcher` gives semi-global results on machines with a GPU.
- `cv-hal`: `compute_sift_descriptors` returns OpenCV's descriptors on CPU and GPU.
- `cv-optimize`: `PoseGraph` reaches the minimum on loops that do not close.
- `cv-calib3d`: `HandEyeMethod` and `RobotWorldHandEyeMethod` select the solver they
  name; every variant ran the same one. Motions about a single axis return `None`
  instead of an arbitrary transform.
- `cv-features`: SIFT finds the keypoints it missed (3 of 109 on a test image).
- `cv-sfm`: maps of a flat wall no longer have wrong camera poses.
- `cv-io`: the PLY and PCD writers round colours to the nearest byte instead of
  truncating them, 16-bit PLY colours are scaled correctly, and `write_las` no
  longer panics on UTM coordinates.
- `cv-rendering`: Gaussian splats are drawn with spherical-harmonic bands 1 to 3;
  only the constant band was used.
- A long GPU kernel no longer freezes the desktop. On an integrated GPU a
  brute-force search held the graphics queue for seconds, until the driver reset
  the GPU and took the desktop session with it. Every launch is now split, and
  brute-force kernels also split the list of targets.
- The GPU buffer pool keeps at most 512 MiB for reuse; it used to keep up to eight
  buffers of every size ever used.
- `cv-hal` `bilateral_filter` (CPU, and the f32, f16 and bf16 GPU kernels) now
  uses OpenCV's kernel: the disc within the radius instead of the square, a
  reflect-101 border instead of replicate, and `cvRound(1.5 * sigma_space)` with
  a minimum of 1 instead of `ceil` for the radius. Results change for every image.
- `GpuBufferPool` keyed buffers by the `&Device` address, so a device handle
  allocated where a dropped one had been inherited its pooled buffers; on Metal
  the next copy failed wgpu validation ("Source and destination cannot be the
  same buffer") and CI failed intermittently. **Breaking:** `get` and
  `return_buffer` take `&Arc<Device>`; buffers are only handed back to the same
  `Arc`, and entries of dropped devices are released.
- `cv-3d` statistical outlier removal and kNN normal estimation panicked
  ("comparison function does not correctly implement a total order") on a NaN
  point; non-finite points are now left out of neighbourhoods and statistics
  (outlier removal drops them, normals give them (0, 0, 1)).
- `cv_pointcloud::voxel_down_sample` treated an infinite voxel size as valid and
  merged every point into one voxel; it now returns the cloud unchanged, as for
  other invalid sizes.
- TSDF integration (CPU and GPU) no longer drifts after a voxel has been seen 50
  times: the running mean is divided by the true weight and only the stored
  weight is capped.
- TSDF integration (CPU and GPU) skips NaN depth pixels instead of writing NaN
  into the volume.
- rgb_to_gray_simd uses OpenCV's 15-bit fixed-point weights and matches
  cv2.cvtColor for every 8-bit colour; it is also about four times faster.
- A Gaussian blur with a non-positive sigma now derives sigma from the kernel
  size, as OpenCV does, instead of always using 1.
- Non-maximum suppression (CPU and GPU) ignores boxes, rotated boxes and
  polygons whose score is NaN, as OpenCV does.
- CPU TSDF raycasting interpolates the surface crossing on the correct side;
  depths were up to one voxel too large.
- CPU TSDF raycasting returns camera Z, as the GPU and depth-map integration do,
  instead of the distance along the ray.
- GPU remap and undistort now read and write their f32 images as f32 instead of
  as packed bytes, match OpenCV for nearest, linear and cubic interpolation, and
  report Lanczos as not supported instead of running it as linear.
- GPU ray casting, mesh vertex normals, depth normal maps and tiled point-cloud
  normals no longer depend on the unit of the geometry: absolute thresholds made
  them miss, or return a fixed vector, for millimetre-sized triangles and pixel
  spacings. Casting rays at an empty mesh now returns misses instead of
  panicking.
- GPU descriptor matching handles descriptors of any byte length, including the
  61 bytes of AKAZE, and drops ambiguous matches with two candidates at distance
  zero, as the CPU does.
- GPU stereo matching returns -1 for pixels where no disparity can be tested, as
  the CPU does, instead of reporting the minimum disparity as a match.
- GPU TSDF mesh extraction truncates the mesh at max_triangles as the CPU does,
  instead of panicking, and no longer returns a zero triangle at the limit.
- The spatial_gpu radius search returns every point within the radius; it
  silently stopped at the 1024 nearest.
- sobel_ex and scharr_ex now apply scale and delta to the signed gradient before
  saturating, as cv2.Sobel does, use the correct kernels for second and higher
  derivatives, and reject orders OpenCV rejects.
- tonemap_drago normalises by the largest mapped value without first clamping to
  1, so highlights keep their detail and the result matches
  cv2.createTonemapDrago.
- inpaint_ns seeds the hole layer by layer from its rim, so the values of the
  masked pixels no longer influence the result.
- The bilateral filters of `cv-imgproc` and `cv-hal` (CPU and GPU) return a copy
  of the input when either sigma is not positive, as OpenCV 4.13 does, and
  `joint_bilateral_filter` measures guidance colour by the L1 distance like
  OpenCV's 3-channel bilateral filters.
- ORB detection now uses OpenCV's 3x3 non-maximum suppression and Harris
  response (3x3 Sobel, 7x7 window) instead of a 5-pixel exclusion radius and
  central differences; on the reference scene it finds exactly cv2.ORB's
  corners.
- **Breaking:** ORB on the CPU describes each keypoint on the pyramid level it
  was found on, with OpenCV's 7x7 blur and rounded centroid patch. Descriptors
  are bit-identical to `cv2.ORB` for the same keypoints, and correct matches on
  33 warped photo pairs rose from 2730 to 6773 (cv2: 7968). ORB and AKAZE
  descriptors stored by earlier versions, such as those in saved maps, are not
  compatible and must be computed again.
- GPU ORB descriptors are computed from the blurred pyramid level like the CPU
  ones, so features from one device match those from the other (mean difference
  44.5 to 10.1 of 256 bits).
- AKAZE uses Fast Explicit Diffusion steps inside the stability limit and works
  on grey levels scaled to 0..1, so the default threshold no longer fires on
  sensor noise. It also works when a GPU is present, where every call used to
  return an error.
- SIFT detection and description work on machines with a GPU, where they always
  returned an error, and images too small for the requested number of octaves no
  longer panic.
- aruco::estimate_marker_pose works on detected corners: it refines the pose by
  least squares like OpenCV's estimatePoseSingleMarkers, where it used to refuse
  any corners not exact to 1e-6 of the marker size. Markers turned by 180
  degrees now get a correct rotation vector.
- HaarCascade::detect gives the same decision for an object at any scale,
  evaluates an image exactly the size of the window, and rejects a scale_factor
  of 1 or less, which used to loop until memory ran out.
- ArUco and ChArUco detection on float images decide between the 0-to-1 and
  0-to-255 range once per image instead of per pixel, so near-black pixels of a
  0-to-255 image no longer turn white.
- The FLANN matcher's ratio test rejects a query with two identical nearest
  neighbours, as the brute-force matcher does, and LineMatcher no longer matches
  descriptors of different lengths on their shared prefix.
- Hand-eye and robot-world calibration no longer return a wrong transform when
  the relative rotations are large. The two quaternions of each motion pair are
  now compared with matching signs.
- EPnP now solves measurements that carry noise, with errors close to OpenCV's.
  It used to accept only exact projections and reported everything else as
  degenerate. Coplanar points are also solved.
- P3P and PnP RANSAC no longer depend on the length unit of the object points. A
  target a few millimetres wide given in metres used to yield no pose.
- USAC keeps a model when refitting it to its inliers gives a worse score. The
  refit used to replace the model whatever it scored.
- Stereo rectification no longer returns NaN matrices when the two cameras are
  parallel up to roundoff.
- Structure-from-motion bundle adjustment now handles cameras whose rotation is
  almost the identity or exactly a half turn. The first could stop the
  adjustment through NaN parameters, and the second silently changed the
  camera's rotation.
- Semi-global stereo matching no longer reports the largest disparity for pixels
  near the left border whose match would lie outside the right image. Those
  columns are now NaN, as OpenCV marks them invalid.
- BVH ray casting no longer misses triangles when the ray runs exactly along a
  face of a bounding box, as axis-aligned rays on grid-aligned meshes do.
- `compute_normals_hybrid`, and `compute_normals` when a GPU is attached, find
  exact nearest neighbours in sparse regions as the CPU path does. They used to
  return (0, 0, 1) there, so results changed once the GPU had finished starting
  up. NaN and infinite points are ignored on all of these paths.
- `TSDFVolume::extract_point_cloud` returns the interpolated zero crossings with
  gradient normals, as Open3D does. It used to return voxel centres close to the
  surface, which gave no points at all for some flat walls and normals that were
  wrong at block borders.
- TSDF colour fusion rounds the running mean instead of truncating it, so camera
  noise no longer darkens the model frame by frame.
- RGB-D odometry and `gpu::tsdf::integrate_depth` treat NaN and infinite depth
  as missing measurements. One NaN pixel used to make the odometry RMSE NaN and
  leave NaN voxels in the volume for good.
- `gpu::tsdf::integrate_depth` rounds a voxel's projection to the nearest pixel,
  as `TSDFVolume` and the GPU kernel do, instead of truncating it.
- Point-to-plane and colored ICP converge for clouds far from the origin and
  onto flat targets at any angle. The normal equations are now built in double
  precision about the centre of the source and solved with an explicit rank
  test, on the CPU and GPU paths.
- Polygon and rotated-box IoU no longer depend on position and scale: two boxes
  with a true IoU of 0.535 gave 0.328 at a size of 1e-3, and 0.538 for 10-pixel
  boxes near (4000, 3000).
- Polygon area and centroid are now accurate far from the origin: at UTM
  coordinates the centroid of a 1.3 m2 polygon was 138 m off.
- eigsh returns every copy of a repeated eigenvalue, works at any matrix scale
  and reports non-finite input as an error instead of panicking;
  eigs_inverse_power no longer gets stuck on the wrong eigenvalue when the
  all-ones vector is an eigenvector.
- minimize without a gradient no longer reports the starting point as converged
  when a coordinate is very close to zero; it now uses SciPy's 3-point step.
- cv_math KDTree no longer panics or misses neighbours when some of its points
  are NaN; such points are left out of the tree.
- Pipelines that write the same buffer twice no longer give earlier readers the
  later value, and `add_barrier` now separates the nodes on either side of it.
  The execution graph only tracked read-after-write dependencies before.
- Dropping, moving or failing to upload an auto-reserving `UnifiedBuffer` now
  releases only that buffer's VRAM reservation, not everything the process had
  reserved on the device. `release_device_memory` was added to the coordinator
  and the scheduler.
- Resizing an executor, or changing its core affinity, no longer deadlocks with
  a job that submits more work to the same executor.
- PCD files with `COUNT 0`, overflowing `COUNT` values or zero-size compressed
  points, and PLY files with overflowing vertex counts, now return an error
  instead of panicking, hanging or decoding a missing field as zero.
- The ASCII STL reader returns the triangles of every solid in the file. It used
  to stop at the first `endsolid` and drop the rest without an error.
- STL files written from meshes with zero-area triangles now carry a `0 0 0`
  normal for them instead of `NaN NaN NaN`.
- Plot titles, axis labels, series labels and colours are escaped in SVG and
  HTML output, so a title such as `a < b & c` no longer produces an unreadable
  file and a label cannot inject markup.
- Dropping a shared-memory coordinator or stopping its heartbeat no longer
  blocks for up to a full heartbeat interval.
- `match_descriptors` (CPU and GPU) returns an error for descriptor sets of
  different widths, and `pointcloud_transform` for points without a `w`; both
  could read out of bounds on the CPU.
- `cv_3d::raycasting::cast_rays_mesh` reports the triangle and barycentric
  weights of every hit. With a GPU runner it returned triangle 0 and zero
  weights.
- CubeCL elementwise ops, `matmul` and `conv2d` returned shifted values when run
  on CUDA, and read through the padding of non-contiguous input tensors on every
  runtime.
- CubeCL `sum`, `max`, `min` and `mean` of a vector return a one-element tensor;
  the rank-0 result they returned before panicked when read.
- The CubeCL kernels in `cubecl_advanced` (ICP residuals, gradients,
  Lucas-Kanade, depth normals, blur, bilateral, pooling, pyramid plan) returned
  shifted or zero values on CUDA, and on any runtime when given a tensor with
  padded rows.
- CubeCL k-NN, pairwise-distance and other cubecl_optimized outputs were
  scrambled on CUDA, because the kernels wrote packed rows into buffers with
  padded rows.
- CubeCL histogram, argmax and Morton codes gave wrong results for NaN and
  out-of-range input.
- CubeCL point-to-plane ICP: points without a correspondence no longer add NaN
  or stray rows, and large sums no longer lose precision.
- Hundreds of defects (420 `fix` commits since 0.2.0), each with a test that failed before the fix; see
  [docs/bug-log.md](docs/bug-log.md). Highlights: SIFT scale space, ChArUco
  corners one square off, `solve_pnp_dlt` on planar targets, stereo rectification
  with fx != fy, chessboard corner order, FPFH vs Open3D, ball pivoting, polygon
  buffer, Kalman prediction, glTF winding, GPU LBVH race on Metal, GPU Lanczos
  mapping, GPU bilateral NaN at zero sigma, empty-input panics on CPU and GPU.

### Performance

- `cv-imgproc` uses AVX2 when the CPU has it: at opt-level 3 and on one thread, warps
  are 5 to 10 times faster, 5x5 box filters about 16 and grey conversion 11.
- ArUco, AprilTag and ChArUco detection is 3.7 times faster at 640x480.
- The linked FFmpeg backend decodes with several threads, 5.7 times faster at 1080p.
- `cv-sfm`: bundle adjustment of 100 cameras and 10,000 points takes 0.1 s
  instead of 6.6 s, and mapping rendered scenes about half the time.
- GPU brute-force k-NN is 1.3 to 3.4 times faster up to k = 32, and 7 to 36 times at
  k = 128 (RTX 5070 Ti).
- `PoseGraph` is sparse: 400 nodes take 23 ms instead of 36 s.
- `cv-dnn` runs networks on all threads; ResNet-18 is about 3.6 times faster.
- Dilation and erosion with rectangles are 4 to 20 times faster.
- `cv-features`: matching with a cross-check compares only the descriptors that a
  surviving match points at, and the L2 distance is vectorised.
- `cv-hal`: GPU ICP normal equations of a million pairs take 3 ms instead of 7.5 s
  on an RTX 5070 Ti.
- TV-L1 optical flow −47% (fused primal/dual dispatch); ORB detect+compute 4x and
  FAST suppression 7x at 1080p; brute-force matching 3–4x; k-NN matching 3–6x;
  CubeCL conv2d autotuning −25..−44%; GPU uploads −27..−49% (wgpu 30).
- CubeCL tensor uploads and read-backs copy host data once; about 3 to 10 times
  faster.
- CubeCL `sum`, `max`, `min` and `mean` run on the GPU instead of reading the
  tensor back; reducing an empty tensor is now an error.
- The CubeCL k-NN search is 1.2 to 5 times faster than the hand-written WGSL
  shader at 10k to 1M points. It was slower than the shader before.
- CubeCL point-to-plane ICP builds its normal equations on the device; a
  100k-point step takes about 10 ms against 536 ms for the WGSL path.
- CPU Gaussian blur and Sobel are about 1.6 times faster on one thread and 1.3
  to 1.7 times on eight, with bit-identical output.
- The CPU bilateral filter is two to nearly three times faster on images with
  integer values, with bit-identical output.
- CPU TSDF raycasting uses all worker threads and is about seven times faster on
  eight, with identical output.
- GPU TSDF integration, TSDF raycasting, mesh extraction and Hough circles
  compile their shader once instead of on every call, saving about 0.5 to 2 ms
  per call.
- bilateral_filter_gray is about twice as fast and bilateral_filter_rgb about
  1.4 times as fast, with identical output.
- Cubic and Lanczos resizing is 1.6 to 3.3 times faster, with identical output.
- KCF and MOSSE tracker updates are 12 to 15 times faster, with identical
  results.
- Harris and GFTT corner detection are about 2.5 times faster on a 1280x720
  image (114 to 44 ms and 140 to 55 ms on 24 threads), with bit-identical
  results.
- PnP refinement is about 3 to 9 times faster on small and very large point sets
  (little change near 2000 points), and PnP RANSAC is 1.3 to 3 times faster. The
  perturbed poses are built once per step instead of once per point, and a
  RANSAC pose is dropped as soon as it cannot reach the best inlier count.
- USAC with its default sampling is about 3 times faster at 500 points and 9 to
  13 times faster from 2000 to 5000 points, because it no longer sorts every
  pairwise distance to find eight neighbours.
- BVH ray casting visits the nearer child first and skips boxes behind the
  closest hit so far: 3 to 4 times faster on scenes with several surfaces along
  a ray.
- The Gaussian splat renderer is 8 to 14 times faster on a 24-core machine and
  its backward pass 1.6 to 3 times faster at 640x480, with bit-identical
  results.
- TSDF meshing runs in parallel (3 to 5 times faster) and returns its triangles
  in the same order every time; depth integration takes 26 to 36 percent less
  time.
- `gpu::point_cloud::transform` runs on all cores (4 to 7 times faster from
  100000 points up). Its documentation now says that it does not use the GPU,
  because moving the points there takes longer than transforming them.
- Bundle adjustment builds its sparse normal equations about 20 times faster,
  with bit-identical results.
- welch and stft are about 4 to 5 times faster because the FFT is planned once
  per call instead of once per segment; spectrogram shares the change.
- The continuous wavelet transform is 13 to 26 times faster on a 2000-sample
  signal, with bit-identical results.
- Incremental iSAM2 updates are up to 3 times faster on a 1000-pose chain
  because numerical differentiation no longer copies every variable for each
  step.
- `chamfer_distance` searches a k-d tree instead of comparing every pair of
  points. Two 20,000-point clouds take about 20 ms instead of 2.2 s, with
  bit-identical results.

## [0.2.0] - 2026-03-08

### Added

- **Full Type Genericity Integration**: `rust-cv-native` now fully supports parameterizing memory and compute operations over abstract `Float` types.
- Core modules, HAL cpu/gpu backends, image processing, and feature detection natively execute logic under varying precision formats depending on requirements rather than being hardcoded to single precision.
- **Half Precision Hardware Acceleration**: Added `bf16` and `f16` capabilities via parsing of the `half` crate wrapper directly inside `cv_core`. Enabling this is controlled through the `half-precision` feature in `Cargo.toml`.

### Changed

- Converted CPU fallback kernels and GPU shader dispatches to explicitly use `TensorCast` when jumping bounds between image data (`u8`) and representation logic (`Float`).
- `cv-features`, `cv-stereo`, and `cv-calib3d` fully modernized to drop nalgebra bindings from internal definitions, relying on `nalgebra_adapters` wrapper implementation to prevent bound collisions with `f16`/`bf16`.
- Bytemuck `Pod` conversions generalized explicitly across GPU descriptors for 16-bit payload mappings.

### Deprecated

- Using primitive types as algorithm inputs defaults without traits or context generics.

### Removed

- Removed unused and redundant CPU inference tests and unoptimized trait implementations from the `cv-3d` pipeline.

## [0.1.0] - 2026-02-15

- Initial Native Computer Vision library release in rust, implementing HAL bounds, core image formats, and ORB/AKAZE detection systems natively across GPU / CPU.
