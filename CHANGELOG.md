# Changelog

All notable changes to RETINA are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (before 1.0, minor versions may break
APIs; breaking changes are marked **Breaking**).

Contributors: add a line under **Unreleased** for user-visible changes. Defects
also get a row in [docs/bug-log.md](docs/bug-log.md).

## [Unreleased]

### Added

- SLAM with an IMU: `Slam::set_imu`, `Slam::feed_imu` and `Slam::inertial_state`, in Python
  `set_imu`, `feed_imu` and `inertial_state`. The map of a single camera gets the metre as its
  unit after two to four seconds of motion, and the pose is known for up to two seconds without
  a view. On three recordings of EuRoC and two of TUM-VI the trajectory is 0.7 to 2.6 cm from
  the truth, with a scale error of 0.2 to 1.2 %; the images alone give 4.1 to 7.7 cm with the
  scale fitted to the truth. Design and measurements:
  [docs/superpowers/specs/2027-01-02-slam-imu-design.md](docs/superpowers/specs/2027-01-02-slam-imu-design.md).
- `ImuConstraint` and `ImuState` in `cv-optimize`: error and derivatives of two states with an
  IMU between them, for solvers of one's own. `PreintegratedImu::followed_by` joins two
  measurements, `with_noise` gives one another noise (also in Python).
- Example `euroc_slam` of `cv-slam`: scores recordings of EuRoC and TUM-VI.
- `map_photos` in `cv-sfm`, `cv_native.sfm.map_photos` in Python: structure from motion with
  photos in any order, of several cameras, of which nobody has to know the focal length or
  the distortion. 45 shuffled images of the TUM sequence fr3/office gave a focal length of
  535.6 pixels (calibrated: 535.4 and 539.2), and cameras 0.9 cm from the truth, as with the
  calibration. COLMAP 4.2.1 places 42 of these images, 1.1 cm from the truth; of 40 images
  of fr1/desk it places 37 (2.2 cm), `map_photos` all 40 (2.2 cm). COLMAP is three times
  faster.
- `PairSelection::Exhaustive` and `PairSelection::Retrieval` of the mapper compare all views
  with each other, or each with those that look most like it.
- `IntrinsicsRefinement::FocalAndRadial`: `BundleProblem` refines the radial distortion
  (new field `radial`) along with the focal length, for each camera.

### Changed

- **Breaking**: `BundleProblem`, `PairSelection` and `IntrinsicsRefinement` have the new
  field and variants above, which exhaustive matches and struct literals must name.

### Fixed

- Opening the GPU no longer opens OpenGL beside Vulkan, Metal or DirectX 12. With NVIDIA's driver
  on Linux a program sometimes hung there for ever, and opening the GPU now takes 0.26 instead
  of 0.36 s. OpenGL is still used where nothing else has a GPU. `GpuContext::enumerate_adapters`
  therefore lists each GPU once; an index for `DeviceSelector::Index` that counted the
  repetitions may have to change.

## [0.3.0] - 2026-12-27

In short: every area was compared with OpenCV 5, Open3D, SciPy or COLMAP, and more than
250 defects were repaired ([docs/bug-log.md](docs/bug-log.md)). New are barcodes, rigs of several cameras,
an inertial preintegration, panoramas, learned features through ONNX, training and
meshing of Gaussian splats, semi-global matching on the GPU, readers for EuRoC, KITTI
and Kalibr files, and Python bindings for calibration, stereo, SfM, markers and files.
Many functions now return an error for input that used to give a wrong result: look
through the entries marked **Breaking** before an update.

### Added

- `cv-hal` (`cubecl`): `cubecl_stereo_sgm::stereo_sgm`, semi-global stereo matching with
  the bits of the CPU matcher and the WGSL kernels. 1280x720 with 128 disparities takes
  7.3 ms on CUDA, transfers included, against 10.0 ms in WGSL.
- `cv-hal` (`cubecl`): `cubecl_volume::rgbd_odometry`, the solver of the WGSL odometry
  with a CubeCL kernel: 4.1 ms on CUDA against 7.1 ms at 640x480.
- `cv-calib3d` has the features `cubecl` and `cubecl-cuda`, which pass on to `cv-hal`.
- 16-bit and float images: blurs, `convolve`, separable filters, Sobel, Scharr, Laplacian,
  morphology, `threshold`, `resize`, warps, `remap` and the pyramids of `cv-imgproc` take
  `u8`, `u16` and `f32` pixels with any number of channels (trait `Sample`). Derivatives of
  float images keep their sign. The results equal OpenCV 5.1 up to rounding, and are the
  closer ones where the two differ: a 16-bit area resize of a 6000 pixel wide image is off
  by 0.5 units at most, `cv2.resize` by 43. `gaussian_size` tells the size of the kernel
  that `gaussian_blur` takes.
- Python: the same functions of `cv_native.imgproc` take uint8, uint16 and float32 images of
  shape (H, W), (H, W, 1) and (H, W, 3). New is `median_blur`.
- `cv_native.video` in Python: `track_points` (Lucas-Kanade), `dense_flow` (Farnebäck),
  `align_images`, `BackgroundSubtractor`, `ObjectTracker` (KCF, MOSSE), `KalmanFilter`
  and `VideoWriter`. `VideoCapture` reads colour with `color=True`, knows its `size`,
  `frame_rate`, `frame_count`, `position` and `timestamp`, and can `seek`.
- Semi-global stereo matching (`SgmMatcher`) now runs on the GPU when the runner is a
  GPU and the image is large enough. The disparities have the same bits as on the CPU.
  On an RTX 5070 Ti Laptop, matching 1920x1080 with 128 disparities took 56 ms including
  transfers, against 374 ms with four CPU threads. The median and speckle filters still
  run on the CPU in both cases (about 35 ms at that size).
- New `ComputeContext::stereo_sgm` with `StereoSgmParams`: semi-global matching of
  images that are already on the GPU, without the filters. It takes up to 1024
  disparities and returns `NotSupported` on the CPU backend and for images too large for
  one dispatch.
- `sobel_i16` returns signed Sobel derivatives, and `gradient_magnitude` the
  strength of all edges of an image.
- Python: `cv_native.calib` can calibrate a camera on a robot. `calibrate_hand_eye`
  offers the five methods of OpenCV and `calibrate_robot_world_hand_eye` both of its
  methods; poses go in and come out as (4, 4) matrices.
- Python: `cv_native.calib` finds transforms between point lists with outliers:
  `estimate_affine_2d`, `estimate_similarity_2d`, `estimate_affine_3d` and
  `estimate_similarity_3d`. `fit_similarity_3d` fits clean points in one step.
- Python: `cv_native.calib.decompose_homography` returns the motions behind a
  homography, and `two_view_geometry` tells a general scene, a flat scene and a pure
  rotation apart.
- Python: `cv_native.calib` has `epipolar_lines`, `sampson_distances`,
  `correct_matches`, `triangulate_tracks` for any number of views, and
  `decompose_projection`. `correct_matches` finds the smallest correction also for wrong
  matches and close to the epipoles, where OpenCV can raise an error.
- Python: `cv_native.calib` has `refine_pose`, `solve_p3p`, and `rotation_matrix` and
  `rotation_vector`, which convert one rotation or a whole array.
- Rust: `cv-calib3d` has `epipolar_lines`, `sampson_distances`, `correct_matches`,
  `decompose_projection`, `triangulate_tracks` and `visible_homography_motions`.
- PCD: clouds of depth cameras can be read. Points without a measurement (NaN in all
  three coordinates) are left out together with their normals and colours.
- OBJ: vertex colours (`v x y z r g b`) and normals are read and written for point
  clouds and meshes. A damaged colour or normal costs only the colours or normals, not
  the geometry. A comment at the end of a line is accepted.
- cv-io reads the calibration files of the KITTI odometry, object and tracking
  benchmarks and of the raw recordings: intrinsics, stereo baseline, laser scanner and
  IMU transforms, and projection of laser points into an image.
- cv-io reads the GPS/IMU (OXTS) records and timestamps of KITTI and turns them into
  poses in the way of the KITTI development kit.
- cv-io reads the IMU samples, motion-capture trajectories and sensor.yaml files of the
  EuRoC dataset; TUM-VI has the same layout.
- cv-io reads camera chains and IMU noise written by Kalibr, which is how TUM-VI ships
  its calibration, and the variant that OpenVINS uses. Matrices may be written with or
  without brackets.
- cv-io reads image lists with exposure times of the TUM monocular and TUM-VI datasets.
- cv-io reads and writes the rigs and frames of COLMAP 3.12 and newer, in text and
  binary form.
- The new `colmap::Model` reads and writes a whole COLMAP model folder and checks that
  its files fit together. On a model with 14 million observations it read about three
  times faster than pycolmap 4.2.1, using four threads.
- Inertial measurements in `cv_optimize::imu`: on-manifold preintegration of
  gyroscope and accelerometer with bias Jacobians and noise covariance, the combined IMU
  factor, a factor with one shared bias, and the bias random walk.
- `initialize_imu` finds the biases, gravity, velocities and, for a single
  camera, the scale of a camera trajectory, and says how certain the scale is. It starts
  from the bias that the measurements were integrated with.
- `cv_native.optimize` has `preintegrate_imu`, `initialize_imu`, `ImuNoise`,
  `PreintegratedImu` and `FactorGraph.add_imu`. `FactorGraph` also takes 3-D poses as
  (4, 4) arrays and a standard deviation per element.
- ChArUco boards printed with OpenCV before 4.6 can be read and drawn: set
  legacy_pattern on charuco::CharucoBoard, or use with_legacy_pattern on
  markers::CharucoBoard. Without the setting such a board gives no corners instead of
  corners with wrong ids.
- ChArUco boards may carry their own marker ids (marker_ids), and a
  markers::CharucoBoard converts to the board that CharucoDetector takes.
- ArUco detection can read inverted (white on black) markers with
  DetectorParameters::detect_inverted_marker.
- Camera calibration in Rust can start from a known camera and lens
  (CameraCalibrationOptions::initial), and fix_focal_length then keeps the given focal
  length. The option use_intrinsic_guess, which had no effect, is gone.
- Camera calibration can start from a known camera and lens and can keep any of the 14
  distortion coefficients fixed: `ExtendedCalibrationOptions::initial` and
  `fix_coefficients` in Rust; `camera_matrix`, `dist_coeffs`, `fix_focal_length` and
  `fix_coefficients` of `cv_native.calib.calibrate_camera` in Python. With a camera to
  start from, one view is enough.
- Stereo calibration can fit the rational, thin prism and tilted sensor models of both
  cameras, with any coefficient free or fixed: `stereo_calibrate_extended` in Rust;
  `rational`, `thin_prism`, `tilted` and `fix_coefficients` of
  `cv_native.stereo.calibrate_stereo` in Python.
- New `LensModel::folds_within(radius)` and `LensModel::rises_within(radius, slope)`:
  whether a lens model stops being invertible within a distance from the axis, and
  whether it stays clearly invertible.
- Python: new module `cv_native.objdetect`. It draws and finds ArUco markers and
  AprilTags (22 dictionaries), estimates their poses through perspective, rational and
  fisheye lenses, draws and finds ChArUco boards for `calib.calibrate_camera`, and
  writes, finds and reads QR codes. See `python_examples/find_markers.py`.
- `cv-objdetect`: `marker_pose::fit_marker_pose` finds the pose of a square marker
  through perspective, rational and fisheye lenses, tries both poses that a square may
  have, and returns the remaining reprojection error. `aruco::estimate_marker_pose` uses
  it.
- Python: the new module cv_native.io reads and writes point clouds (.ply, .pcd, .obj,
  .las, .laz), triangle meshes (.ply, .obj, .stl, .glb, and .gltf for reading), laser
  scans with their attributes, Gaussian splats (.ply, .splat) and COLMAP models, and
  reads the files of the TUM, KITTI odometry and EuRoC datasets.
- Python: read_point_cloud_with_offset and read_triangle_mesh_with_offset keep all
  digits of map coordinates, as float32 points near the origin and a float64 offset.
- Python: write_tum_trajectory saves a camera path in the TUM trajectory form that tools
  such as evo read.
- Python: cv_native.dnn.Net runs ONNX networks with several named inputs and outputs of
  any shape and the common number types, from a file or from bytes, and shows their
  names, types and shapes. It replaces PyDnnNet.
- Python: dnn.blob_from_images prepares images for a network with the same result as
  OpenCV's blobFromImages, and dnn.blob_to_image brings points and boxes back to the
  image.
- Rendering: gaussian_cloud_to_ply_bytes writes Gaussian splats as binary PLY; so far
  only text could be written.
- IO: datasets::colmap::camera_model_params tells how many parameters a COLMAP camera
  model has.
- cv-calib3d: `calibrate_cameras` calibrates rigs of any number of cameras from views of
  a flat board, like `cv2.calibrateMultiview`. Not every camera has to see every board,
  and perspective and fisheye cameras can be mixed. Known cameras can be kept or
  refined, missing points are allowed, and an optional robust loss limits the harm of
  wrong corners. The result includes the error of every view and the uncertainty of
  every camera.
- Python: `cv_native.stereo.calibrate_cameras` offers the same. `None` marks a view that
  a camera did not see, and a row of NaN marks a point it did not see. The lens model is
  chosen with `rational`, `thin_prism`, `tilted` and `fix_coefficients`, as in
  `calibrate_stereo`.
- cv-calib3d: the `Lens` enum (perspective or fisheye, chosen at run time) now lives in
  cv-calib3d. cv-slav still exports it, so existing code keeps working.
- Added `cv_features::retrieval::Vlad`: one vector per image from ORB, SIFT or network
  descriptors. On TUM RGB-D it finds the right place first for 87 % of the queries with
  ORB and 80 % with SIFT, on a par with visloc-rs (87 % and 81 %).
- Added `Vocabulary::train_tree`, a hierarchical vocabulary after Nister and Stewenius.
  With 32 branches and 3 levels it describes an image about 26 times as fast as 4000
  words in a row; it finds 83 % of the places with SIFT, the same as the flat words, and
  86 % instead of 89 % with ORB.
- Added `BowDatabase::search`, which ranks images by cosine similarity. With 1000 words
  the first image is right for 87 % instead of 82 % of the queries with ORB, and for 75
  % instead of 32 % with SIFT.
- Added `GlobalIndex` for exact cosine search over global descriptors, from VLAD or from
  a network, with the mutual nearest images of two sets, and the functions `mean_pool`,
  `gem_pool` and `cosine_similarity`.
- Added the example `place_recognition` of `cv-localization`, which measures all
  retrieval methods against the ground truth of TUM RGB-D recordings.
- cv_photo::Stitcher joins overlapping colour images into panoramas, like cv::Stitcher:
  it finds which images belong together, estimates the direction and focal length of
  every camera, levels the horizon, evens out the exposure, and hides the seams with
  graph cuts and a multi-band blend.
- Panoramas can be painted on a plane, a cylinder or a sphere, up to a whole sphere, and
  focal lengths can be known, shared by all images or estimated for each image.
- Stitcher::scans() joins scans and other pictures of flat things that were moved,
  turned or scaled.
- Stitcher::align_all sorts a set of images into separate panoramas, and
  Stitcher::compose puts images together with cameras that are already known.
- Panorama::locate says where a pixel of an input image ended up, and Panorama::cropped
  cuts the picture to the largest rectangle without black borders.
- Python has the same as cv_native.photo.Stitcher, StitchAlignment and Panorama.
- cv-dnn: the new module `features` finds keypoints and descriptors with ALIKED, DISK
  and XFeat networks (`FeatureDetector`) and matches them with LightGlue networks
  (`LightGlue`) or by descriptor (`match_mutual_nearest`). The ONNX files of OpenCV's
  own tests work; RETINA ships no networks.
- cv-dnn: other inference engines can run these networks by implementing the trait
  `features::Network`. `TensorSpec::new` is public for that purpose.
- cv-eval: `psnr`, `ssim` and `ms_ssim` compare two images. The SSIM border can follow
  the paper and scikit-image, OpenCV's `QualitySSIM`, or the 3D Gaussian splatting
  papers. `image::ssim_with_gradient` also returns the derivative for training losses.
- cv-rendering: `SplatScene::from_colmap` loads a COLMAP folder with its photographs as
  a scene for Gaussian splatting. It removes lens distortion, can shrink the
  photographs, and splits training and test views.
- cv-rendering: `train_scene` and `SceneTrainer` train splats on many photographs on the
  CPU, and `score_views` reports PSNR and SSIM of views. `GaussianCloud::from_points`
  makes the start cloud from a point cloud.
- cv-rendering: `mesh_from_splats` turns a trained splat scene into a triangle mesh with
  colours and normals, in any unit and at any distance from the origin at which f32
  still resolves the voxels.
- cv-rendering: the example `splat_from_colmap` goes from a COLMAP folder to a splat PLY
  file and, if wanted, a mesh. `--max-depth` keeps a distant background out of the mesh.
- cv-rendering: new `GaussianRasterizer::render_surface_depth`,
  `GaussianRasterizer::footprint_blur`, `DifferentiableRasterizer::backward_image` for
  any image loss, `GaussianOptimizer::with_seed`, `Camera::with_pose` and
  `Camera::center`.
- The `tum_slam` example also saves the poses returned while tracking, as
  `<sequence>.live.txt`.
- cv-calib3d: solve_rig_pnp_usac finds the pose of several cameras that are fixed to
  each other (a list of MountedCamera). No single camera has to see enough points.
  solve_rig_pnp_scale_usac also finds the scale of a map without a metric unit. The
  minimal solvers solve_rig_p3p and solve_rig_p4p_scale are public.
- cv-calib3d: estimate_rig_motion_usac finds how a rig moved between two moments from
  matches alone, including the length of the motion. A rig that stands still gets a
  translation of zero, and matches that do not tell the length are an error.
- cv-calib3d: refine_rig_pose and solve_pnp_refine_prior refine a pose with weights, a
  robust loss and a prior on the pose or the position. They return the information
  matrix, which can serve as the next prior. Map coordinates thousands of kilometres
  from their origin cost no precision.
- cv-calib3d: classify_image_pair tells calibrated, uncalibrated, planar, purely
  rotating and degenerate image pairs apart, as COLMAP does, and gives the median
  triangulation angle.
- cv_native.calib: new functions solve_rig_pnp_ransac, solve_rig_pnp_scale_ransac,
  estimate_rig_motion, refine_pose_with_prior, refine_rig_pose and classify_image_pair,
  for perspective and fisheye lenses.
- Added `cv_objdetect::boards`: the pose of a board of ArUco markers from one camera or
  from several cameras fixed to each other. A ChArUco board, with its own marker ids,
  can be used too. Markers with a wrong id are left out: with 10 % wrong ids the pose
  error stays at 0.003 rad, where cv2.solvePnP is off by 0.72 rad.
- Added `build_marker_map`: measures where all markers of a room are from images that
  show a few of them each. It supports camera rigs, markers in known places and markers
  of different sizes, and reports markers whose pose stays ambiguous.
- Added `boards::marker_pose`: both poses that explain a single marker, with their
  errors and an ambiguity value.
- Added `cv_calib3d::solve_pnp_ippe`: both poses of any flat target with their errors,
  like OpenCV's `solvePnPGeneric` with `SOLVEPNP_IPPE`, for every lens model.
- Added `MountedCamera::single`, a rig of one camera.
- New `cv_objdetect::barcode::BarcodeDetector` finds and reads one-dimensional barcodes
  in a grey image: EAN-13, EAN-8, UPC-A, Code 128 (with GS1) and Code 39. Codes may be
  rotated by any angle, tilted, noisy, unevenly lit and, for EAN and UPC, blurred until
  their bars merge. On 336 test photos of EAN and UPC codes it reads 254 where OpenCV
  5.1 reads 176. On one thread it takes two to five times as long as OpenCV.
- New `cv_objdetect::barcode::BarcodeEncoder` writes the same five kinds of barcode as
  modules or as an image.
- New Python module `cv_native.localization`: `build_map` makes a map from images with
  known poses, `map_from_reconstruction` makes one from the result of `sfm.map_views`,
  and `LandmarkMap.localize` finds the pose of a new image, with its inliers and
  standard deviations, or returns None.
- cv-localization: `Triangulation` makes the landmarks of a map from images with known
  poses, by matching neighbouring views along their epipolar lines.
- New function cv_math::linalg::eigenvalues: the real and complex eigenvalues of a
  general matrix, without the vectors.
- Rust: cv_runtime::Executor starts its threads again in a forked process, and
  Executor::pool gives its rayon pool to libraries that take one.
- `cv_native.geometry.rgbd_odometry`: the motion of a depth camera between two images.
- `cv_native.objdetect`: `read_barcodes` and `draw_barcode` for EAN-13, EAN-8, UPC-A,
  Code 128 and Code 39.
- `cv-3d`: `OdometryOptions` and `compute_rgbd_odometry_with`, with the distance up to
  which two points can be the same.
- `cv-viewer`: near points hide far ones. The window of `run_native_viewer` has a depth
  buffer; an application of your own passes its format to
  `NativeViewer::with_depth_format`. See [docs/VIEWER.md](docs/VIEWER.md).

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

- **Breaking**: `BorderMode` has a type parameter for the value of a constant border. It is
  `u8` unless stated, so `BorderMode::Constant(0u16)` fits a 16-bit image. The pyramids are at
  `cv_imgproc::pyr_down`, no longer also in `cv_imgproc::resize`.
- `cv-calib3d`: `solve_pnp_ransac` and `solve_pnp_ransac_lens` stop once a better pose
  is unlikely. `max_iters` is now an upper limit. `estimate_two_view_geometry` gives up
  unrelated points early.
- `cv-sfm` places the last one or two missing views with wider limits, so that a view
  distorted by a rolling shutter in a fast turn can still be registered.
  `MapperConfig::pnp_ransac_iters` is an upper limit too.
- **Breaking:** `poly_n` of `cv_video::Farneback` is how far the neighbourhood of a
  polynomial reaches in every direction, as in OpenCV and in the GPU version; it was
  the side of that neighbourhood. `poly_sigma` must be at least 0.2. Levels with a side
  below 32 pixels are left out.
- `cv_video::KcfTracker` and `MosseTracker` report a lost object far more reliably, and
  no longer let the box leave the frame.
- **Breaking:** cv_imgproc::scharr_ex and scharr_ex_ctx return Result<GrayImage> instead
  of GrayImage; orders other than (1, 0) and (0, 1) are InvalidInput.
- **Breaking:** create_morph_kernel returns other cells for Ellipse (OpenCV's outline,
  3x3 is a cross) and for Cross with an even side (no cell beyond the size).
  morphological_gradient and Python's structuring_element('ellipse', ...) change with
  it.
- **Breaking:** sobel_magnitude and sobel_magnitude_ctx are deprecated in favour of
  gradient_magnitude; they still work.
- **Breaking:** Pixel values change by 1 level in some places: box_blur on the CPU (even
  sizes at exact ties, large sizes, and boxes much larger than the image, where the old
  result was off by up to 2), resize_rgb with Linear at exact halves, resize_rgb with
  Cubic and Lanczos in very few pixels (19 and 29 of 2.6 million), and warps in a few
  pixels because the matrix is inverted in f64. Nearest resize and nearest warps pick
  another source pixel at some ties.
- **Breaking:** warp_affine and warp_perspective with a singular matrix return source
  pixel (0, 0) or the constant border instead of a picture sampled with the forward
  matrix.
- **Breaking:** find_external_contours returns contours in OpenCV's order (the one the
  scan meets last comes first) and point order (counter-clockwise on screen). It returns
  no hole borders any more, and it now returns components of one or two pixels.
- **Breaking:** watershed always sets the outermost pixel ring of the image to -1,
  resets negative markers to 0, and uses 4 instead of 8 neighbours.
- **Breaking:** grab_cut returns InvalidInput if the mask or rectangle leaves the
  foreground or the background without pixels, if the mask holds a value above 3, or if
  the image has values that are not finite.
- **Breaking:** fit_ellipse, fit_ellipse_direct and fit_ellipse_ams return None for
  fewer than five different points (3 and 4 points gave a circle), for points on a line
  (width below 1e-6 of the length) and for coordinates that are not finite. In Python,
  fit_ellipse raises RuntimeError for points on a line, as its documentation already
  said.
- **Breaking:** fit_ellipse_ams returns the direct fit when its best conic is a parabola
  or hyperbola, as cv2.fitEllipseAMS does; it used to take the next best eigenvector
  that was an ellipse.
- **Breaking:** hough_lines, hough_lines_ctx, hough_lines_gpu and hough_lines_p return
  InvalidInput if the accumulator would have more than 2^28 cells (1 GiB).
  hough_lines_gpu did not check resolutions at all before.
- **Breaking:** local_threshold and clahe give other pixel values in the cases that were
  wrong before.
- **Breaking:** `cv_io::ObjMesh` has two new public fields, `colors` and `normals` (both
  `Option`). Code that builds it with a struct literal must add them.
- **Breaking:** `read_gltf` returns an error for files with damaged accessors or a
  primitive without POSITION, for which it returned wrong or missing geometry before.
- **Breaking:** `read_las` returns class 12 where the file records it; it was read as 1
  before.
- **Breaking:** `write_las` returns an error for return numbers above 15, and uses point
  format 6 or 7 for classes above 31 or more than 7 returns.
- **Breaking:** `read_pcd` returns fewer points than POINTS states when a file contains
  rows that are NaN in all three coordinates; such files were an error before. The WIDTH
  x HEIGHT layout is not kept.
- **Breaking:** `read_obj` fills `colors` and `normals` of the point cloud when the file
  has them for every vertex; both were always `None` before.
- **Breaking:** The triangles of polygonal OBJ and PLY faces come in another order. A
  convex face is now the fan from its first corner, and a corner that only repeats its
  neighbour gets no triangle.
- **Breaking:** `write_glb` refuses non-finite coordinates, and the STL writers return
  an error for a face without its vertex instead of panicking.
- **Breaking:** `colmap::read_cameras_text` now returns an error when a camera of a
  known COLMAP model has the wrong number of parameters. Before, only SIMPLE_PINHOLE and
  PINHOLE were checked.
- **Breaking:** `kitti::read_poses` accepts rotations rounded to six digits (tolerance
  1e-5) and returns the nearest exact rotation. It refused some of these files before;
  no file that was accepted is refused now.
- **Breaking:** Rust and Python iSAM2: `update()` now moves old variables too, so
  estimates after an update differ from before; they are now the solution of the whole
  graph. Signatures are unchanged.
- **Breaking:** Rust: `Isam2Solver::total_error()` is computed over all factors when it
  is called, instead of being stored by `update()`. A caller that reads it after every
  update pays for the whole graph each time.
- **Breaking:** poisson_reconstruction (Python: geometry.poisson): the triangles and
  normals now face the way the normals of the cloud do. They faced the opposite way, so
  code that flipped the mesh must stop doing so.
- **Breaking:** TSDFVolume no longer ignores depths beyond 10 m. with_max_depth(10.0) in
  Rust or max_depth=10.0 in Python brings the limit back. Set it when a sensor marks
  missing depth with a large value.
- **Breaking:** TSDFVolume::integrate returns an error when voxel_size,
  truncation_distance or depth_scale is not a positive number.
- **Breaking:** simplify_edge_collapse removes the vertices that are no longer used, so
  vertex indices from before the call are not valid afterwards. The collapsed edges are
  chosen by quadric error instead of length.
- **Breaking:** TriangleMesh::sample_points returns the same points in every call (seed
  0). Use sample_points_seeded in Rust or seed= in Python for other points.
  create_plane_point_cloud also returns the same points in every call.
- **Breaking:** KDTree and HashGrid leave out points that are not finite, and a
  nearest-neighbour query that is not finite finds nothing.
- **Breaking:** depth_buffer_visibility sizes the footprint of a point by the distance
  to its neighbours instead of one unit of length, no longer cuts off near and far
  points, and returns an error if up is parallel to the viewing direction.
- **Breaking:** async_ops::parallel_map returns the results in the order of the items,
  batch_icp_async and integrate_depth_async return errors for input that does not fit,
  and batch_laplacian_smooth and batch_compute_normals panic on lists of different
  lengths instead of ignoring the surplus.
- **Breaking:** aruco::estimate_marker_pose returns the pose in OpenCV's marker frame (Y
  up, Z towards the camera). The new rotation is the old one times diag(1, -1, -1); the
  translation is unchanged.
- **Breaking:** hog::compute_hog returns different values in a different order
  (OpenCV's: blocks and cells column by column). HogParams has a new public field
  gamma_correction, on by default, so struct literals need it or ..Default::default().
- **Breaking:** haar_cascade: HaarFeature::threshold is now in OpenCV's units (feature
  sum divided by window area times standard deviation), so hand-written thresholds must
  be divided by (w-2)*(h-2). HaarCascade::detect groups hits by min_neighbors, rejects
  windows with a standard deviation of 10 or less, and returns InvalidInput for windows
  below 3x3 or feature rectangles outside the window.
- **Breaking:** HaarCascade::detect places windows at OpenCV's positions and rounds
  their size (half to even), so boxes at scales above 1 can differ by a pixel, and from
  scale 2 on about four times as many windows are evaluated.
- **Breaking:** charuco::CharucoBoard has the new public fields legacy_pattern and
  marker_ids; code that uses CharucoBoard::new is unaffected.
- **Breaking:** aruco::DetectorParameters has the new public field
  detect_inverted_marker.
- **Breaking:** aruco::draw_marker returns an error for sizes below marker_size + 2
  pixels (before: below 6).
- **Breaking:** CharucoDetector::detect returns InvalidInput when the detector's corner
  refinement settings are invalid, even with CornerRefineMethod::None, because it uses
  them.
- **Breaking:** CameraCalibrationOptions::use_intrinsic_guess (never read) is replaced
  by initial: Option<(CameraIntrinsics, Distortion)>. Write initial: None where the flag
  was false.
- **Breaking:** fisheye_undistort_points returns an error for points without an inverse
  (90 degrees or more from the axis, or not finite) and for a zero focal length, instead
  of mirrored or NaN points.
- **Breaking:** BlockMatcher returns NaN for equally good matches, for example on flat
  areas, and applies uniqueness_ratio with the NCC metric too. Matches between two whole
  pixels are kept.
- **Breaking:** check_rectification_quality returns the median vertical error in rows
  instead of a horizontal offset, and infinity if nothing can be compared.
- **Breaking:** find_chessboard_corners returns an error for a board with a corner that
  stays more than 0.15 squares away from where its neighbours put it.
- **Breaking:** init_undistort_rectify_map and fisheye_init_undistort_rectify_map write
  (-1, -1) for rays behind the camera. cv2.initUndistortRectifyMap still mirrors them
  for the pinhole model.
- **Breaking:** The trait `cv_core::LensModel` has a new required method
  `rises_within(&self, radius: f64, slope: f64) -> bool` and a provided method
  `folds_within(&self, radius: f64) -> bool`. Implementations outside the workspace must
  add the first; inside the workspace only cv-core implements the trait.
- **Breaking:** `ExtendedCalibrationOptions` has two new public fields, `initial` and
  `fix_coefficients`. Struct literals without `..Default::default()` no longer compile.
- **Breaking:** Camera, stereo and fisheye calibration no longer return a lens that
  folds back, has a pole, or has a radial slope under about 0.01 between the observed
  points, unless the start had one. On such data the reprojection error can be larger
  than before and than cv2's.
- **Breaking:** Unusable views (too few, different counts, not finite, z not 0) are now
  always refused before the calibration starts, as `Error::InvalidInput`; the wording of
  the messages changed for the extended, fisheye and stereo calibration.
- **Breaking:** `cv_objdetect::aruco::estimate_marker_pose` returns `InvalidInput` for a
  negative `marker_length`. It used to return the pose of the marker turned by half a
  turn. The signature is unchanged.
- **Breaking:** `cv_objdetect::aruco::estimate_marker_pose` may return the other of the
  two poses of a small, noisy marker than before: the one that fits the corners better.
- **Breaking:** Python: cv_native.dnn.PyDnnNet(path, hint).forward(list, width, height)
  is removed. Use dnn.Net(path).run(array) or run({name: array}), which returns a dict
  of NumPy arrays, and dnn.blob_from_images to prepare images. There is no workload hint
  any more; threads=N gives a network its own threads.
- **Breaking:** cv-runtime: RetiredBuffer, MemoryManager::{drop_sender, retire_buffer,
  collect_garbage} and UnifiedBuffer::mark_device_read are removed, and
  MemoryManager::new takes only the device id. Nothing in the workspace used them.
- **Breaking:** cv-runtime: UnifiedBuffer::device_data_valid() is false when the host
  copy is newer; it used to be true as soon as anything had been uploaded.
- **Breaking:** cv-runtime: creating an executor or resource group pinned to a core that
  does not exist is an error. It used to be ignored, or to abort the process for ids
  from 1024 on.
- **Breaking:** cv-hal: every CpuBackend has DeviceId(0). The old test
  test_cpu_device_id_unique asked for different ids and is replaced.
- **Breaking:** cv-distributed: wait_for_device_memory returns OutOfMemory at once when
  the device is smaller than the request, instead of TimedOut after the timeout.
- **Breaking:** cv-distributed: reserve_device, release_device, release_device_memory,
  join_group, leave_group, update_load, send_heartbeat, register and heartbeat of
  ShmCoordinator return an error after cleanup() or after the process has lost its slot.
  They used to write into a slot that was free or belonged to somebody else.
- **Breaking:** cv-distributed: the shared memory layout is version 6. An older program
  and a new one that use the same CV_RUNTIME_SHM name reset each other's region.
- **Breaking:** `UsacOptions::default()` of `cv-calib3d` now uses
  `LocalOptimMethod::InnerAndIterLo` instead of `InnerLo`, so the robust estimators can
  give slightly different results for the same seed.
- **Breaking:** LocalOptimMethod::InnerAndIterLo works differently in the calib3d robust
  estimators: after 100 samples it draws minimal samples from the inliers of each
  promising model, instead of 10 larger subsets for every new best model.
- **Breaking:** recover_pose_from_essential returns InvalidInput for a zero or
  non-finite essential matrix.
- **Breaking:** cv_core::Prosac and cv_core::LMedS draw or score differently, so their
  results can change for the same data. cv_core::Ransac changes only when an early model
  has almost no inliers.
- **Breaking:** GNConfig::tolerance and LMParams::tolerance are no longer the length of
  the step in the caller's units. They are now the length of the step in standard
  deviations, relative to the length of the residual. The defaults are unchanged.
- **Breaking:** newton(): tol is now a tolerance on x, as in brentq, and no longer on
  |f(x)|. A function that only comes close to zero without reaching it, such as exp(x),
  is now an error.
- **Breaking:** FactorGraph::optimize_lm returns Err when the cost of the initial values
  is not finite, or when no step can be computed. Before, it returned the initial values
  as Ok.
- **Breaking:** Factors without analytic Jacobians are now differenced on a set of
  values that holds only the variables named by keys(). A custom factor that reads a
  variable it does not name no longer finds it there.
- **Breaking:** curve_fit returns Err when the residuals at the initial parameters are
  not finite. Before, it returned the initial parameters as Ok with NaN residuals.
- **Breaking:** curve_fit reports an infinite variance for a parameter that has no
  influence on the model.
- **Breaking:** AKAZE descriptors have 61 bytes (binary M-LDB, as in OpenCV) instead of
  64. Stored descriptors must be computed again.
- **Breaking:** AKAZE runs on the CPU for every device. An image on the GPU is
  downloaded.
- **Breaking:** LbdParams::n_layers is removed; nothing ever read it. LBD descriptors
  have other values than before.
- **Breaking:** ORB returns other keypoints: each pyramid level gets a fixed share, and
  positions on coarse levels moved by up to a few pixels. Stored ORB maps should be
  built again.
- **Breaking:** BowDatabase::query returns cosines between 0 and 1 instead of raw inner
  products. Fixed score thresholds must be adapted.
- **Breaking:** Matcher and knn_match return no match for descriptors of different
  length. They used to return one at distance 4294967295.
- **Breaking:** FlannIndex: with_checks counts compared points (256 by default), and the
  first argument of new is the branching factor.
- **Breaking:** hungarian_matching never returns a pair whose cost is infinite or NaN,
  so it may return fewer pairs than the smaller side. It then returns as many pairs as
  possible at the lowest total cost.
- **Breaking:** BRIEF descriptors carry the keypoint they were given instead of its
  whole pixel, and sub-pixel keypoints are rounded instead of cut, so their descriptors
  change.
- **Breaking:** harris_detect and gftt_detect return more corners: those whose response
  ties with a neighbour are no longer dropped.
- **Breaking:** With a vocabulary, `cv_localization::Localizer` and its benchmark rank
  candidate images by `BowDatabase::search` (cosine similarity) instead of
  `BowDatabase::query`, so the order of candidates and single results can differ.
- **Breaking:** cv_photo::Stitcher::stitch takes &self and &[RgbImage] and returns a
  Panorama (image, mask, alignment). It used to take &mut self and &[GrayImage] and
  return a GrayImage.
- **Breaking:** `cv_photo::Stitcher` has new public fields. Images that do not overlap,
  and a single image, are errors; they used to be joined at a guessed shift or returned
  unchanged.
- **Breaking:** `GaussianRasterizer` has a new public field `footprint_blur`. Code that
  builds it as a struct literal must add the field; `GaussianRasterizer::new` works as
  before with 0.
- **Breaking:** cv-rendering now depends on cv-eval, cv-io and cv-math, and through its
  default feature `tsdf` also on cv-3d, cv-hal and cv-runtime. `default-features =
  false` leaves out the mesh part and the GPU stack. The crate moved from layer 1 to
  layer 5, so crates of layer 5 or lower may no longer depend on it (none does).
- **Breaking:** `GaussianOptimizer` draws the positions of split splats from a fixed
  seed, so runs that used to differ are now equal. `with_seed` changes the seed.
- **Breaking:** cv_slam::KeyFrame has a new crate-private field, so code outside the
  crate can no longer build it with a struct literal. KeyFrame::new works as before, and
  nothing in the workspace used a literal.
- **Breaking:** cv_calib3d::pnp::pmul (a polynomial product that was public only for a
  test) is removed, together with that test.
- **Breaking:** solve_pnp, solve_pnp_lens, solve_pnp_dlt, solve_pnp_ransac,
  solve_pnp_ransac_lens, solve_pnp_usac and PnpSolver::estimate_p3p return an error for
  object points on a line. They returned an arbitrary pose before.
- **Breaking:** solve_pnp_ransac, solve_pnp_ransac_lens and solve_pnp_usac return an
  error if fewer than four points agree with the pose.
- **Breaking:** The inlier mask of solve_pnp_ransac and solve_pnp_ransac_lens belongs to
  the refined pose, no longer to the pose of the raw sample.
- **Breaking:** recover_pose_from_essential returns InvalidInput for a matrix that is
  far from every [t]x R, such as one of rank one or a rotation. The error was
  AlgorithmError before.
- **Breaking:** cv_localization::LocalizerConfig has a new public field `min_cells`
  (default 5); struct literals without `..Default::default()` must add it.
- **Breaking:** cv_localization::LocalizationResult has the new public fields
  `inlier_pairs`, `position_std` and `rotation_std_deg`.
- **Breaking:** `Localizer::localize` returns None where it used to return a pose if all
  agreeing matches lie in fewer than 5 cells of an 8 x 6 grid, if fewer than
  `min_matches` matches from the whole image agree (those found by guided matching no
  longer count), or if another pose has two thirds as much support. A pose counts as
  another one if it is turned by 5 degrees or more, or if its camera centre is farther
  away than tan(5 deg) times the median depth of the landmarks.
- **Breaking:** `Localizer::localize` leaves out keypoints and landmarks that are not
  finite and locates with the rest; it used to return None.
- **Breaking:** `cv_localization`: `Database::rank_by_descriptor_matches` counts a match
  of binary descriptors only if it also passes the ratio test at 0.8, so the order of
  the images can differ.
- **Breaking:** `benchmark::BenchmarkConfig`: `tri_reproj` and `match_window` are
  replaced by `triangulation: TriangulationConfig`, and `sift` is new.
  `LocalizationReport` has the new fields `within` and `wrong`.
- **Breaking:** The example `tum_benchmark` of `cv-localization` has no `--match-window`
  any more; `--neighbors`, `--min-parallax` and `--detector orb|sift` are new.
- **Breaking:** FrameConvention::convert_rotation and convert_transform return other
  (now correct) results for most rotations; TypedPose::convert_to now also converts the
  position.
- **Breaking:** cv_core::init_global_thread_pool returns an error when the pool already
  runs with another number of threads than num_threads asks for; before, it returned Ok
  and ignored the number.
- **Breaking:** Undistortion (Distortion::remove_checked and
  ExtendedDistortion::undistort) returns None for a point that only the folded outer
  branch of the lens model reaches; before, some of these got a wrong point.
- **Breaking:** cv_math::linalg::svd and eig return an error for a matrix with a
  non-finite entry, on which a 4x4 matrix did not return before.
- **Breaking:** cv_math::linalg::eig may return the eigenvalues in another order than
  before, and other (independent) vectors for a repeated eigenvalue.
- **Breaking:** cv_math::interpolate::interp2d_linear returns an error for grid axes
  that do not ascend, where it panicked before.
- **Breaking:** cv_core::convert_rgb_to_gray rounds instead of cutting off, so many
  pixels are one grey level brighter.
- **Breaking:** cv_math::special::log_beta is +inf instead of NaN where poles do not
  cancel.
- **Breaking:** cv_registration compute_iss_features returns a Result, with InvalidInput
  for radii that are not positive and finite. ISSDetector has the new fields gamma_21
  and gamma_32, and its default min_eigenvalue is 0 instead of 0.001.
  covariance_eigenvalues are in descending order.
- **Breaking:** registration_fgr_based_on_feature_matching returns InvalidInput for a
  matching distance that is not positive or a feature count that differs from the point
  count. maximum_tuple_count is a random subset of the matches that pass the tuple test,
  no longer the closest features, and values below 3 count as 3.
- **Breaking:** Splats whose centre is nearer than Camera::near (0.01 by default) are no
  longer drawn. near is a length in the unit of the scene: for a very small scene set it
  with Camera::with_depth_range.
- **Breaking:** Cameras of SplatScene::from_colmap have near and far of 0.01 and 100
  times the extent of the scene instead of 0.01 and 100. SceneTrainer returns
  InvalidInput if the near plane of a training camera is not below the extent.
- **Breaking:** GaussianTrainer::train densifies and resets opacities only in the first
  half of the iterations.
- **Breaking:** PlaneEstimator gives the least-squares plane when it gets more than
  three points, and None if these are on a line.
- **Breaking:** `cv_slam`: when the first depth image reaches a map that was begun
  without depth, that part of the map is rescaled to metres. Positions read from it
  before are in the old unit; `Slam::trajectory` returns all its frames in metres.
- **Breaking:** Behaviour: fewer keyframes are made in places the map already shows, so
  code that expects one per movement (num_keyframes) sees smaller numbers.
- **Breaking:** Python: new upper limits raise ValueError: 65535 for the kernel sides of
  the smoothing filters and for adaptive_threshold's block_size, 2001 for d of
  bilateral_filter (sigma_space 666 when d is 0), 1000 for the order of butter_lowpass,
  10000 for sigma of SIFT, and the size of the image for the window of
  imgproc.corner_subpix.
- **Breaking:** Python: FactorGraph, Isam2, minimize_nelder_mead and solve_cg refuse NaN
  and infinite input with ValueError.
- **Breaking:** Python: in a process made with fork() whose parent has used cv_native,
  "auto" means the CPU, gpu_available() is False and set_device("gpu") raises
  RuntimeError.
- **Breaking:** Python: a Slam made before fork() raises RuntimeError in the child for
  every call except its counters. Make a new one in the child.
- **Breaking:** Python: an index into KeyPoints that does not give a one-dimensional
  selection raises IndexError; it was a TypeError.
- **Breaking:** cv-plot: `Plot3D::save_svg` and `save_html` return
  `PlotError::InvalidData` for a size, camera angle or point size that is not usable,
  and for a cloud without any drawable point. These used to be saved as blank or invalid
  files.
- **Breaking:** cv-plot: 2D save functions return `PlotError::InvalidData` when the data
  range overflows a 64-bit float.
- **Breaking:** cv-plot: `PointCloud3D::bounding_box` of an empty cloud is now (0, 1, 0,
  1, 0, 1), the unit cube in the documented order, instead of (0, 0, 0, 1, 1, 1). Points
  without a usable position (NaN, infinite, or beyond the range of f32) are ignored.
- **Breaking:** cv-plot: `PointCloud3D::color` also sets the colour of points added
  later.
- **Breaking:** cv-plot: with `grid(true)`, a 2D plot has one line per tick instead of
  always 6 + 6 lines; code that counts grid lines in the SVG will notice.
- **Breaking:** cv-viewer: `PointCloudRenderer::upload` and `update` return an error for
  a cloud larger than the biggest buffer of the device (about 9.59 million points at the
  wgpu default). `set_camera` reads the matrix as rows, as documented; a caller who
  transposed it to work around the old shader must stop doing so.
- **Breaking:** `cv-viewer`: `NativeViewer::frame_bounds` puts the camera further away,
  so that the whole cloud is visible.
- **Breaking:** cv-bench model: total observations and mean observations are lower than
  before for models with untriangulated features, and an image without any 3D point no
  longer counts as registered.
- **Breaking:** `cv-hal`: `compute_odometry` takes `max_distance`, and its kernel
  returns 30 sums.
- **Breaking:** `cv-hal`: `ComputeContext::resize_with` returns `NotSupported` on the
  CPU for every mode but `Linear`; it used to resize linearly instead.
- **Breaking:** `cv-hal`: `gpu_kernels::tsdf_gpu::extract_surface` is removed. It read
  its sizes in the wrong type and nothing called it; use `TSDFVolume` of `cv-3d`.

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

- `rgb_to_model` with `ColorModel::Oklab` gives 8-bit images the same bytes on macOS as
  on Linux and in OpenCV. The `powf` of macOS rounds one entry of its table the other way.
- Bilinear, cubic and Lanczos resizes, also of tensors on the CPU and the GPU, compute the
  position of a pixel from integers. In `f32` it was off by up to 1/2000 of a pixel at
  column 6000, which is 30 units of a 16-bit image.
- `cv-sfm` notices when a map is folded at a fast turn. If two parts of a map are linked
  only by image pairs that contradict it, it keeps the larger part, builds the rest from
  another seed, and joins the two or returns them as separate maps.
- `cv_video::LucasKanade` and `ComputeContext::optical_flow_lk` (CPU and GPU) lost large
  motions within 40 pixels of the border and every point at the border itself. A point
  that is lost or leaves the frame is now NaN on every device.
  On the GPU, rounding passed for texture: points on a plain edge, whose motion cannot
  be known, were tracked; now they are lost, as on the CPU.
- `cv_video::KcfTracker` did not follow its object: the box stayed up to 88 pixels behind.
- `cv_video::MosseTracker` gave up on objects that it saw well.
- `cv_video::Farneback` was 1.4 pixels off within 20 pixels of the border on frames that
  had moved; now it is 0.5 pixels off, and OpenCV 2.2.
- Nearest-neighbour `resize` picks the same source pixel as OpenCV at ties (for
  example 14 to 2 pixels).
- `create_morph_kernel` and Python's `structuring_element` return the same cells
  as `cv2.getStructuringElement` for ellipses and for crosses with an even side.
- Deprecated: `sobel_magnitude`, because the `u8` derivatives it takes have already lost
  every edge from bright to dark.
- Changed (breaking): `scharr_ex` and `scharr_ex_ctx` return a `Result` and reject
  derivative orders other than (1, 0) and (0, 1).
- `warp_affine` and `warp_perspective` with a matrix that cannot be inverted give
  OpenCV's result instead of an unrelated picture.
- `warp_affine` and `warp_perspective` invert their matrix in `f64`, so a
  homography with very small entries works and affine warps agree with OpenCV in the
  last few pixels.
- A Gaussian blur with an extremely small sigma returns the image instead of
  black.
- The robust `*_usac`, affine and similarity estimators no longer give up after
  one sample when that sample has no inliers.
- `find_homography_usac` refuses points on one line, whatever the number of
  samples.
- `find_external_contours` returns only the outer borders of components, exactly as
  `cv2.findContours` with `RETR_EXTERNAL` and `CHAIN_APPROX_NONE`. It used to return
  hole borders too, and could run almost endlessly on masks with holes.
- `watershed` gives the same markers as `cv2.watershed` for 8-bit images, pixel for
  pixel.
- `grab_cut` is now a real GrabCut with Gaussian mixture colour models and a minimum
  graph cut. It used to return the starting rectangle unchanged in simple cases.
- The Hough line transforms report an error for resolutions that need more than 1 GiB of
  memory; they used to abort the process.
- `fit_ellipse` returns the ellipse through five points; it used to return a circle. It
  also fits very large, very small and very flat ellipses, and returns no ellipse for
  points on a line.
- `clahe` equals OpenCV also when only one side of the image is divisible by the tile
  grid, for example 1241x376 with 8x8 tiles.
- `local_threshold` no longer speckles flat bright regions with the Niblack method, and
  accepts any block size.
- glTF: damaged files (indices or positions that do not fit their buffer, wrong
  component types or strides, huge sparse accessors, wrong GLB lengths) are reported as
  errors. Before, they gave wrong geometry, an empty result or a panic.
- glTF: textures are no longer loaded, so a model can be read when its images are
  missing, in WebP or KTX2 format, or damaged, and reading a textured model does less
  work.
- glTF: `write_glb` refuses NaN and infinite coordinates instead of writing a file that
  no reader accepts.
- LAS/LAZ: the class of a point is returned as the file records it, including class 12
  (overlap), which is also written correctly.
- LAS/LAZ: classes above 31 and up to 15 returns can be written. The file then uses
  point format 6 or 7, which always holds a GPS time (0 if there is none).
- LAS: a small file with false sizes in its header no longer makes the reader allocate
  gigabytes.
- OBJ and PLY: a face with a hole, written with a bridge edge, keeps its hole when it is
  split into triangles.
- STL: writing a mesh whose face refers to a missing vertex is an error instead of a
  panic, and ASCII files with several spaces or tabs between words are read.
- A COLMAP cameras.txt with missing or surplus lens parameters is now an error instead
  of being accepted silently.
- KITTI pose files with six digits are no longer refused as "not a rotation".
- An iSAM2 update now corrects the whole graph. Before, a loop closure moved only
  its two ends and earlier measurements were forgotten.
- A factor that `cv_native.optimize.FactorGraph` refuses no longer leaves
  variables behind that `optimize` then asks for.
- Hidden point removal works for clouds of any size and unit. It could hang or use up
  the memory on clouds of a few centimetres. It now marks the same points as Open3D on
  the clouds compared.
- Mesh simplification by edge collapse keeps the shape: it removes the edges that change
  the surface least, holds borders in place, never turns a triangle over, and averages
  colors. Before, half of a flat grid could disappear.
- Vertex clustering and Loop subdivision carry the vertex colors along and give the same
  mesh in every run.
- Poisson reconstruction faces the way the normals do, gets more accurate instead of
  less with a finer grid, follows uneven point density, smooths noise, and is about 35
  times faster at depth 8.
- TSDFVolume takes depths at any distance and in any unit. The hidden limit of 10 m is
  gone; with_max_depth (Python: max_depth) sets one. Integration is about 1.3 to 3 times
  faster.
- Point-to-plane ICP in cv_3d no longer slides or fails when the surfaces leave some
  directions open, for example on a single plane or a pipe, also far from the origin.
- Depth-buffer visibility gives the same answer in metres and millimetres.
- TriangleMesh.sample_points takes a seed and is repeatable, and surface_area is summed
  in double precision and the same in every call.
- RGB-D odometry on the CPU reads the nearest pixel instead of the one up to a pixel to
  the left and above, and weights green with 0.587 instead of 0.589.
- Radius outlier removal works far from the origin, for example in survey coordinates.
- HashGrid searches with a radius much larger than its cells end quickly, and points
  that are not finite no longer slow it down.
- Asynchronous 3D helpers return results in the order of the input, report errors, and
  no longer hang with a limit of 0.
- ChArUco detection no longer loses correct markers and corners at the border of
  wide-angle images: markers are checked against their neighbours instead of one
  homography of the whole board.
- CharucoDetector refines the chessboard corners with the iteration limit, accuracy and
  window of its ArucoDetector's parameters, and refines markers recovered by
  try_refine_markers when the others are refined.
- estimate_marker_pose uses OpenCV's marker axes: Y points up on the marker and Z out of
  it, towards the camera.
- draw_marker reports an error when the size is smaller than one pixel per cell.
- compute_hog gives the values of OpenCV's HOGDescriptor, in the same order, with
  optional gamma correction, and no longer panics for zero bins or a zero block size.
- HaarCascade::detect merges overlapping hits according to min_neighbors and compares
  features with thresholds in OpenCV's units; group_rectangles (OpenCV's
  groupRectangles) is public.
- HaarCascade::detect places its windows where OpenCV does. Large objects used to get
  about a quarter of OpenCV's hits.
- HaarCascade::detect reports features that leave the detection window instead of
  panicking, and accepts images whose buffer is longer than their pixels.
- Chessboard detection no longer takes image noise next to a corner for the corner
  itself. Each corner is checked against its neighbours, also through fisheye and strong
  barrel lenses, and a board that stays irregular is refused.
- Camera calibration starts from two estimates and keeps the better result, so few views
  through a strong lens no longer end in a wrong camera.
- stereo_rectify works for cropped images and for cameras that are turned far, where it
  used to report an error although OpenCV gives a result.
- Undistortion maps no longer show a mirrored ghost of the scene for directions behind
  the camera.
- fisheye_undistort_points reports an error for points that no flat image can show,
  instead of returning them on the opposite side.
- BlockMatcher tests the uniqueness of a match as OpenCV's StereoBM does: it keeps
  matches between two whole pixels and rejects flat and repeating areas, also with NCC.
- check_rectification_quality measures by how many rows a stereo pair is off; it used to
  report the disparity.
- Calibration no longer returns lenses whose radial function has a pole or a fold
  between the observed points, beyond which images cannot be undistorted.
  `cv2.calibrateCamera` returns such lenses with the rational model on OpenCV's own
  sample photos.
- Calibration with several extra lens models at once now also starts from every smaller
  set of these models, so it does not fit worse than any of them. With all 14
  coefficients this takes longer.
- `cv-objdetect`: `aruco::estimate_marker_pose` rejects a marker length that is not a
  positive number with `InvalidInput`.
- `cv-objdetect`: the bottom-right corner of QR codes is exact in sharp images. It was
  up to a third of a module off.
- A program that ends gives back its GPU memory reservation and its place in the
  shared memory coordinator. Before, coordination stopped for good after 128 short
  programs.
- Reservations of killed processes are freed even if their parent has not waited
  for them or another process has the same process id now, and a new program does not
  have to wait 5 seconds for it.
- A running process in another container could lose its reservation when its
  heartbeat arrived at the wrong moment.
- A forked child process no longer hangs in, or releases memory through, the
  coordinator of its parent, and it gives back the place that it takes itself.
- A coordinator that has lost its place in the shared region returns errors
  instead of changing the reservations of the next owner.
- Waiting for more GPU memory than the device has fails at once instead of after
  the timeout (30 s by default), so the CPU fallback starts immediately. A wait without
  a time limit no longer uses a whole CPU core.
- If CV_RUNTIME_SHM cannot be used, a warning is logged and later errors name the
  reason.
- A panic in a task given to TaskScheduler::submit or ResourceGroup::spawn is
  logged and no longer ends the process.
- Pinning threads to a CPU core that does not exist is an error.
- Among devices with equally many processes of the same affinity group, the one
  with the lowest index is chosen; the choice was random.
- UnifiedBuffer uploads host data that was written after a device write, keeps
  device results when one slice is uploaded or the buffer moves to another device,
  accepts sizes that are not multiples of 4 bytes, and frees its GPU memory when it is
  dropped.
- When a UnifiedBuffer cannot be moved to another device, it keeps its data and
  its memory reservation on the old one.
- Creating a CpuBackend before the first use of the runtime no longer makes the
  first GPU take the place of the CPU.
- find_fundamental_matrix finds the right matrix when most matches lie on one wall or
  floor. With 300 matches, 10% of them off the plane, and 30% outliers it failed in 34
  of 60 scenes before and in none now; OpenCV's USAC fails in 11. With few matches off
  the plane it can still fail, but less often than OpenCV.
- find_fundamental_matrix and find_homography cope with many more outliers. At 75%
  outliers the fundamental matrix was wrong in 69 of 100 scenes before and in none now
  (OpenCV: 1).
- scoring="lmeds" no longer stops after a few samples. With 45% outliers it gave a wrong
  homography in 93 of 100 runs; now all are right. It takes longer than before, because
  it now draws enough samples.
- recover_pose accepts an essential matrix of any scale, for example one from a baseline
  in metres or from OpenCV's USAC methods. It used to fail for baselines outside about
  0.67 to 2.
- One match very far outside the image, such as a missing point marked with the largest
  float, no longer spoils find_homography and find_fundamental_matrix.
- Searches for an essential matrix no longer hang when the products of coordinates
  overflow.
- cv_core::Prosac starts with the best points, as in the paper of Chum and Matas. It
  used to skip them.
- cv_core::Ransac and cv_core::Prosac no longer stop after a first model with almost no
  inliers.
- cv_core::LMedS counts points without a finite error as outliers.
- Factor graphs give the same answer in every unit. Problems in micrometres used to
  return wrong positions without an error.
- A point behind the camera or another measurement that cannot be met no longer keeps
  "lm" from solving the rest of a factor graph.
- curve_fit finds parameters of any size. Fits with parameters below about 1e-10 used to
  stop after one step and return a wrong result as a success.
- curve_fit reports an error when the model is not defined at the initial parameters,
  where it used to return them as the fit.
- The covariance of curve_fit stays right when two parameters only occur as a product,
  and is infinite for a parameter that the model ignores.
- newton takes its tolerance in x, like brentq, so it finds roots of functions with very
  large or very small values.
- minimize_nelder_mead no longer returns NaN or its starting point when the function is
  not defined at a corner of the first simplex, and no longer stops away from a minimum
  for functions of one variable.
- Harris and Shi-Tomasi corner detection find corners that lie exactly between pixels,
  such as those of a checkerboard. They found none before.
- ORB gives every pyramid level its share of the keypoints, as OpenCV does, and matches
  about twice as many points when the scale changes by a factor of two.
- ORB no longer loses keypoints to strong texture at the edge of the image.
- ORB keypoints of coarse pyramid levels lie where the corner is; they were a few pixels
  off.
- AKAZE is rewritten after the paper and OpenCV: it finds blobs of every size, follows
  rotation, and writes OpenCV's 61-byte binary descriptors. It also finds blobs centred
  between pixels, which OpenCV mostly misses.
- FLANN matching uses hierarchical clustering trees, always finds exact copies, and
  finds about 95 % of the true nearest neighbours of ORB descriptors in our tests.
- Linear assignment is exact for costs of any scale and takes cubic instead of quartic
  time. When some pairs are forbidden it returns as many pairs as possible at the lowest
  total cost.
- Bag-of-words image retrieval ranks by cosine similarity, so an image of one repeated
  texture no longer outranks an exact copy.
- Line descriptors (LBD) are the same whichever end of the line comes first, and work
  with a bandwidth of 1.
- BRIEF describes the pixel nearest to a sub-pixel keypoint.
- Descriptors of different length are never matched.
- The localizer ranks images by cosine similarity. On four pairs of TUM recordings it
  localizes 23.5 % instead of 9 % of the queries with SIFT and 57.8 % instead of 55.8 %
  with ORB.
- SLAM: after a loop correction in a map from one camera, `Slam::trajectory` now gives
  the frames between keyframes the change of scale too, so the path no longer jumps at
  each keyframe.
- SLAM: before a bare or repetitive wall the tracker now chooses between candidate poses
  by how well the points agree and, with depth, by the motion so far. On TUM fr1/room
  with depth the mean trajectory error falls from 5.1 to 4.0 cm over 12 start frames,
  and the largest jump near 917.5 s from 27 to 11 cm.
- recover_pose_from_essential and cv_native.calib.recover_pose accept an essential
  matrix of any scale, for example K^T F K. They refused matrices whose norm was not
  close to sqrt(2).
- solve_pnp, solve_pnp_ransac and solve_pnp_usac return the better of the two possible
  tilts of a flat or distant target. solve_pnp_ransac chose the wrong one for 77 of 300
  views of a small board, and for none now.
- The pose refinement runs until it has converged instead of stopping after 20 steps,
  and works as well when the object points are far from their origin.
- solve_pnp_ransac needs at least four points that agree with the pose and reports an
  error otherwise. Three points always fit their own pose.
- The pose solvers refuse object points that all lie on one line, because the turn about
  the line cannot be known.
- PnpSolver::estimate_p3p has a new solver. It finds the pose of symmetric views, such
  as three corners of a square seen from above its centre, and of triangles with a very
  short side.
- calibrate_hand_eye with Tsai's method solves view sets for which it returned None
  although the views turn about two axes.
- Triangulator::refine_pnp no longer ends with points behind the camera.
- The SfM mapper no longer loses a map when it tries to join it to another one and has
  to undo that: the map is returned in `Mapping::others`.
- One blank image, or a second place without a link to the first, no longer makes the
  SfM mapper rebuild a finished map from up to eight seeds. On 20 images of TUM fr1/desk
  with one black frame it needs 2.6 times less CPU time for the same result.
- `map_views` ignores keypoints that are not finite or lie where no camera could see
  them, and features without a counterpart in the shorter of the two lists. Before, they
  could cost a view, hang the mapper or cause a panic.
- `MapperConfig::seed_pair` accepts the two views in either order, and a sequential
  window of `usize::MAX` pairs all views.
- `estimate_two_view_geometry` treats points more than one million focal lengths off the
  axis as outliers, and `decompose_homography` no longer fails for a homography of very
  large or very small scale.
- cv-localization: the localizer refines the pose with robust weights, gives landmarks
  of uncertain depth less say, and returns None when the matches cover only a corner of
  the image or fit another pose nearly as well, for example in a map with two equal
  rooms. Results carry the inlier pairs and the standard deviations of position and
  orientation.
- cv-localization: a keypoint or landmark that is not finite no longer makes the whole
  query fail.
- cv-localization: without a vocabulary, images are ranked by the matches that also pass
  a ratio test, for binary descriptors as for SIFT.
- TUM localization benchmark: recall at 5 cm/5 deg, 10 cm/10 deg and 25 cm/10 deg, the
  number of wrong poses, and SIFT features. On fr1/desk all 60 queries are now located
  with ORB (50 before). With SIFT, 38 of 60 are located on fr1/room (COLMAP 40) and 36
  on fr3/office (COLMAP 40), none of them wrong.
- Normals of point clouds whose neighbours lie almost on a line, such as lidar rings,
  are now right on the CPU: on a tilted ground plane the largest error fell from 86 to
  0.008 degrees (Open3D: 0.009).
- Lens undistortion no longer returns NaN or a point from the folded branch for valid
  pixels near the edge of strongly distorted images; the results agree with OpenCV 5.1
  to about 1e-12, and one point takes about a quarter of the time.
- min_eigenvector_3x3 is accurate also when the two smaller eigenvalues are much smaller
  than the largest one.
- svd, pinv and null_space are now right for every matrix without full rank; about one
  small matrix in a hundred came back with wrong singular values.
- eig returns for every finite matrix: it could run for ever on simple ones such as the
  adjacency matrix of a path, and gave the same eigenvector twice for some repeated
  eigenvalues.
- The 5-point essential matrix solver can no longer hang when its polynomial has a
  repeated root.
- rank, cond, norm, null_space, svd, pinv and eig no longer hang on a matrix that
  contains NaN.
- eig gives correct eigenvalues and eigenvectors for matrices with very small entries.
- expi, bessel_k0, spherical_jn, beta, log_beta, bessel_yn and spherical_yn agree with
  SciPy where they were inaccurate, had the wrong sign or gave NaN.
- Conversions between the OpenCV, OpenGL, COLMAP and other camera frames are now true
  changes of basis: they round-trip, and equal axes leave a pose unchanged.
- The global thread pool can be initialised after a parallel call has already started
  it; a request for another number of threads is now reported instead of ignored.
- cv_core::convert_rgb_to_gray rounds like cv2.cvtColor.
- interp2d_linear reports axes that do not ascend instead of panicking, double_factorial
  no longer overflows the stack, and sparse matrix products keep NaN entries and no
  longer clear a full dense row for each row.
- Fast global registration works on dense clouds. It used to keep only the 1000 matches
  with the closest features, which lie on flat areas, and could return a pose up to 176
  degrees off. Matches must now hold in both directions and keep the distances between
  their points. On eight room scans it is within 0.05 degrees, where Open3D is 0.3 to
  1.4 degrees off.
- segment_plane fits the plane to all its points instead of returning the plane through
  three of them. The error on noisy floors falls from up to 0.9 degrees to below 0.04,
  against 0.08 for Open3D.
- ISS key points are those of Open3D. Before, the detector returned every point that
  survived a spacing filter, even on a plane, and ignored min_eigenvalue.
- bounding_sphere no longer returns a sphere of twice the right radius for thin,
  rod-like clouds.
- Gaussian splat training no longer ends with an opacity reset that left the result
  almost invisible, and equal input gives equal results. GaussianOptimizer::with_seed
  sets the seed.
- Very thin splats, splats of almost no size and splats right beside the camera no
  longer cover the whole image or a tile of it. Camera::near now applies to splats too.
- Camera::with_depth_range sets the near and far planes together with the projection
  matrix. Scenes read from COLMAP get a depth range that follows their size, whatever
  their unit is.
- The inlier RMSE of registrations with millions of pairs is exact; it could be 0.4 %
  off.
- SLAM: a camera that stays in or returns to a mapped place no longer adds keyframes for
  ever, so the time per frame no longer grows with them. On 150 TUM frames played 12
  times to and fro there are 6 keyframes instead of 172 with depth, and 21 instead of
  276 without, at the same accuracy. A frame takes about 60 to 70% of the time.
- SLAM: a map that was begun without depth becomes metric as soon as a depth image tells
  its unit to about 2%. Before, metres were mixed into the arbitrary unit of the map and
  tracking was lost.
- SLAM: single frames without a depth image no longer delete most of the map of an RGB-D
  camera.
- SLAM: when a part of the map in metres is joined to one without a known scale, the
  result is in metres.
- cv_native works in processes made with fork(), such as those of multiprocessing.Pool
  and data loaders, also with a dnn.Net that was loaded with threads=n before the fork.
  They hung before if the parent had already used the package. Such a process uses the
  CPU; start it with the 'spawn' method to use the GPU. A Slam cannot be carried over a
  fork and says so.
- Several Python threads can share one VideoCapture, Slam, TSDFVolume or Isam2; their
  calls take turns. The counters of Slam can be read while it works on a frame.
- Ctrl-C ends runtime.wait_for_gpu at once, and its error message gives the reason.
- Results that do not fit into memory raise MemoryError instead of ending the Python
  interpreter in resize, the warps, structuring_element, undistort_maps, create_sphere,
  sample_points, draw_marker, CharucoBoard.draw and blob_from_images. Kernel sizes,
  filter orders and search windows without a meaning raise ValueError.
- FactorGraph, Isam2, minimize_nelder_mead and solve_cg refuse values that are not
  finite. FactorGraph.optimize used to return the starting values as if they were the
  solution.
- Plotting values that are equal up to rounding (such as 126.92 and 6.68 * 19) no
  longer hangs or writes 512 ticks on one spot; they are drawn as constant data, with
  the axis limits Matplotlib uses.
- Tick labels of large or tiny values can be told apart. One minute of Unix time
  is labelled 0, 20, 40, 60 with +1.7e9 at the end of the axis, instead of 1.7e9 four
  times.
- Grid lines of 2D plots are at the tick marks instead of at fifths of the panel.
- 3D plots fit the view to the data, also for clouds that are tiny against their
  distance from the origin. Clouds away from the origin were drawn outside the SVG and
  behind the camera of the HTML page, and point sizes in the HTML page are now in
  pixels.
- 3D plots leave out points with a NaN or infinite coordinate, also when
  colouring by depth; a single one used to blank the HTML page and make the SVG invalid.
  Plots without a drawable point or with an unusable size are now errors.
- Small 2D figures no longer mirror the data, bars over a heatmap have a positive
  height, long legend labels are moved left so that they stay inside the figure, and
  control characters in text no longer make the SVG unreadable.
- The point cloud viewer uses the right camera matrix, keeps proportions on any
  window shape and shows clouds of any size. Before, most of the demo scene was not
  drawn, everything nearer than about one unit vanished, and spheres looked like
  ellipses.
- The viewer frames a loaded cloud so that all of it is visible from every
  direction, and a drag turns the camera by the same angle whether the cloud is a coin
  or a city.
- In the viewer, dragging the point size slider no longer turns the camera, added
  clouds use the chosen colour mode, and the mouse wheel moves in proportion to the size
  of the cloud.
- `cv-bench model` counts only features with a 3D point as observations, as
  COLMAP defines them, and reports an argument that is not Unicode instead of panicking.
- The examples registration_icp, bundle_adjustment, kalman_filter,
  features_demo and imgproc_demo now solve small problems with a known answer; four of
  them only printed text before, and the ICP example printed the identity.
- `cv-viewer`: `--image` starts in front of the picture instead of at its side.
- `cv-rendering`: `SplatScene::from_colmap` reads models with camera rigs, whose poses
  are in `frames.bin`.
- `cv-hal`, `cv-3d`: RGB-D odometry on the GPU. The kernel cut projected positions
  instead of rounding them, used points behind the camera, reported a fitness and an
  error that were made up, and ran on the full image only, so it lost larger motions. It
  now follows the CPU through the same pyramid.
- `cv-3d`: `TSDFVolume::integrate` returns an error for a depth image in the wrong unit,
  which touches a new block at nearly every pixel. It used to allocate until the memory
  was full.
- `cv-registration`: point-to-plane ICP no longer turns a pipe about its own axis when
  the cloud is hundreds of units away from the origin.
- `cv-geometry2d`: `Polygon::centroid` takes holes into account, as Shapely does.
- `cv-3d`: RGB-D odometry leaves out points that are hidden or moved, instead of pulling
  the pose towards them. On 90 pairs of TUM frames the median error of point-to-plane
  fell from 96 to 1.4 cm (fr1/room), 72 to 1.4 cm (fr1/desk) and 1.7 to 0.8 cm
  (fr3/office), on the CPU and the GPU; Open3D gives 2.7, 1.3 and 0.7 cm.
- `cv-video`: the Kalman filters give the right state for redundant noiseless sensors,
  and no longer ignore every measurement when the variances are below 1e-6, as in
  normalised image coordinates.
- `cv-core`: `TriangleMesh::sample_points` leaves out the faces of a NaN vertex instead
  of returning no points.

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

- `pyr_down` of a 1920x1080 image takes 0.06 ms instead of 1.5 ms and `pyr_up` 0.2 ms instead
  of 2.7 ms, with four threads. A warp with Lanczos interpolation takes 19 ms instead of 66 ms.
- `cv-sfm` needs 1.7 to 3.6 times less processor time for a map, with about the same
  errors on TUM fr1/xyz, fr1/desk and fr3/office. On fr1/room the mean error over 48
  maps fell from 6.5 to 5.6 cm, and 1 of them instead of 8 is worse than 10 cm.
- `cv-features`: brute-force matching of SIFT descriptors is about 7 times faster for
  2000 descriptors and more, with identical distances.
- `cv_video::Farneback` takes 45 ms for 640x480 on four threads instead of 6 seconds;
  OpenCV takes 63 ms.
- `cv_video::LucasKanade` takes 6.5 ms for 4,800 points on 640x480 on four threads
  instead of 66 ms, and 0.6 ms for 200 points; OpenCV takes 6.2 and 0.7 ms.
  `ComputeContext::optical_flow_lk` on the CPU uses the same code.
- The KCF and MOSSE trackers use a fast Fourier transform for boxes of any size.
- `box_blur` (Python `imgproc.blur` with a square kernel) no longer gets slower
  with the size of the box on the CPU and returns the exact rounded mean. A 255x255 box
  on a 1920x1080 image took 31 s and now takes a few milliseconds.
- `resize` on the CPU is much faster for gray and RGB images in linear, cubic,
  Lanczos, area and nearest mode; bilinear RGB resizing rounds halves up, as gray
  resizing and OpenCV do.
- Gaussian blur, Sobel, `filter2d` and the other linear filters are faster on
  the CPU through a quicker inner loop.
- Repeated erosion and dilation by a rectangle run as a single pass when the
  border is constant or replicated.
- `hough_lines` is much faster: about 2 ms for a single line in a Full HD image. The
  lines found are the same.
- `match_template` stays fast for large templates by using Fourier transforms. The
  scores are still computed from exact sums.
- OBJ and PLY: faces with thousands of corners are split in milliseconds; the time grew
  with the cube of the number of corners before.
- `Isam2Solver::optimize_batch` uses a sparse factorisation, so graphs with
  thousands of poses are practical.
- KDTree queries on flat clouds are several times faster and on straight ones 40 times
  and more, and points that are not finite no longer disturb it.
- Ball pivoting is up to 5 times faster with large radii.
- NAPSAC sampling finds its neighbours with a k-d tree, so 100,000 matches no longer
  need 10 billion comparisons.
- Factor graphs are solved with a sparse factorisation: one Gauss-Newton step on 100,000
  linked 3-D points takes about 0.4 s, and 800 points need 2 ms instead of seconds.
- FactorGraph.optimize with "lm" stops as soon as it reaches the minimum. Before, it
  could go on until its iterations ran out, which took up to a hundred times as long as
  needed.
- The ready-made factors (prior, between, range, bearing, projection) have analytic
  Jacobians. A graph of 300 three-dimensional poses is solved about a thousand times
  faster than before, together with the sparse solver.
- Shi-Tomasi corner detection with a minimum distance stays fast for many thousands of
  corners.
- cv-dnn: networks exported from PyTorch with `Tensor.unfold`, such as XFeat, load in
  about 0.1 s instead of more than a minute.
- cv-dnn: bilinear `GridSample` and `Softmax` along an axis other than the last are much
  faster on the processor. ALIKED takes about half the time and LightGlue for DISK about
  a third.
- cv-rendering: the gradient of the splat rasterizer is computed in parallel, and
  training gives the same result on every run and for any number of threads.
- SLAM: local bundle adjustment builds its equations in parallel. It is 1.4 times faster
  on 4 threads (TUM fr1/desk, images only), as fast as before on one thread, and gives
  bit-identical results on any number of threads.
- recover_pose is about 200 times faster on 200000 matches (8 ms, OpenCV about 600 ms).
  triangulate_points is about 9 times faster (45 ms, OpenCV about 170 ms).
- solve_pnp_ransac is up to about twice as fast on small inputs.
- ArUco detection on full HD images takes about 0.55 of the time it took before. On
  noisy test images it takes about 0.6 of the time of cv2.aruco 5.1 with 4 threads and
  0.7 to 1.0 with one thread, and finds the same markers.
- `find_contours` is about twice as fast on noisy images. The new
  `find_contours_of_length` returns only contours with a wanted number of points and is
  about three times as fast.
- Searches for nearest neighbours in flat and thin point clouds visit up to ten times
  fewer nodes, which speeds up the statistical outlier filter, normals and median
  spacing.
- Crops, single channels, flipped channels and transposed arrays are read about as fast
  as NumPy copies them, 8 to 50 times faster than before (1080p).
- Loops over KeyPoints take linear time: 80 000 keypoints in about 10 ms instead of 981
  ms.
- `cv-3d`: RGB-D odometry with the methods Intensity and Hybrid is 5 to 15 times faster
  on the CPU, about 0.2 s for a pair of 640x480 frames.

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
