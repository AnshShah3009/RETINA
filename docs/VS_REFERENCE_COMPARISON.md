# Capability-gap comparison: RETINA vs. visloc-rs

**Purpose.** `GAPS.md` records what this workspace lacks or does worse than its references; `docs/bug-log.md` records
what has been *fixed*. Neither compares the workspace against a real, running
implementation of the same problem in the same language. This document does.

**Checked again on 27 December 2026.** Every row was compared with the code of the workspace
on that day, by reading it; no tests were run for this.

**Reference.** A checkout of `visloc-rs` — "Structure from Motion,
visual-inertial SLAM, 3D Gaussian Splatting and map-based localization — in pure Rust."
COLMAP and GTSAM are present as checkouts next to it and are used only where noted.

**Verdicts used (only these three):**

| Verdict | Meaning |
|---|---|
| **PRESENT and comparable** | the workspace has it and it looks equivalent in scope |
| **ABSENT** | the reference has it, the workspace does not |
| **WEAKER** | the workspace has it but with reduced scope; the row says exactly how |

**Conventions.** `WS:` = a file in this workspace, with the names of the functions or types
in brackets. `REF:` = a `file:line` in visloc-rs, relative to its root. A row
without a workspace pointer is a claim; a row without a reference pointer is a guess.

---

## Scale context (measured, not estimated)

| Measure | RETINA (`crates/`, `src/`) | visloc-rs (`crates/`, `pipelines/`, `src/`) |
|---|---|---|
| Rust source lines | **385,640** in 1,121 `.rs` files | **62,205** in 136 files (`crates/`) + **3,889** in 5 (`src/`) + **254,844** in 163 (`pipelines/`) |
| `#[test]` / `#[tokio::test]` count | **4,582** | **2,244** (512 in `crates/`, 23 in `src/`, 1,709 in `pipelines/`) |
| Test files | 523 (directly in `crates/*/tests/`) | 46 (14 in `crates/`, 32 in `pipelines/`) |

Counted on 27 December 2026 with `find … -name '*.rs' | xargs cat | wc -l` and
`grep -rE '^\s*#\[(tokio::)?test\]'`. The lines include tests and comments. The tests of the
Python package are not counted.

visloc-rs's depth is not in `crates/`; it is in `pipelines/` (254k lines:
`basalt/src/vio/aom.rs` alone is 21,486 lines, `slam/src/incremental_sfm.rs` 18,506,
`slam/src/bundle.rs` 17,047). RETINA covers more areas (image processing, calibration, point
clouds, plotting, video input, signal processing, a GPU layer, a Python package). Its core for
SLAM and SfM is smaller: `cv-slam` has 9,415 lines, `cv-sfm` 9,240 and `cv-optimize` 11,764.
This comparison is therefore area by area, not a verdict on either project.

---
## 1. Place recognition / loop closure

| Capability | Verdict | Workspace pointer | visloc-rs pointer | Notes |
|---|---|---|---|---|
| Bag-of-words vocabulary + TF-IDF + inverted-file retrieval | PRESENT and comparable | WS: `crates/features/src/retrieval/vocabulary.rs` (`Vocabulary`, `train`), `crates/features/src/retrieval/bow.rs` (`BowVector`), `crates/features/src/retrieval/database.rs` (`BowDatabase`, `search`) | REF: `visloc-rs/crates/vision/src/vocab_tree/index.rs:1` (`InvertedFile`/`InvertedIndex`, TF-IDF + burstiness), `visloc-rs/crates/vision/src/vocab_tree/hkm.rs:62` | Both cluster byte descriptors with k-means and search an inverted index with IDF weights. |
| Hierarchical / recursive vocabulary (HKM) | PRESENT and comparable | WS: `crates/features/src/retrieval/vocabulary.rs` (`train_tree`); used in `crates/localization/examples/place_recognition.rs` | REF: `crates/vision/src/vocab_tree/hkm.rs:396` lines, `HierarchicalVocabulary::build` at `hkm.rs:62` | Both cluster recursively (branching factor × depth) with a seeded k-means++ at each node. |
| Hamming-embedding projection for retrieval scoring | ABSENT | WS: no hits for `hamming embedding` in `crates/`. `crates/features/src/retrieval/lsh.rs` (`LshIndex`) is random-projection LSH from a descriptor to its candidates | REF: `crates/vision/src/vocab_tree/index.rs:11-23` (`ComputeHammingEmbedding`, per-word **median** threshold, `kMinEntries = 5`), `index.rs:35` (`HammingWeightLut`, `exp(-h²/σ²)`, σ=16) | Different feature: LSH approximates nearest neighbours; a Hamming embedding re-weights TF-IDF scoring. Not interchangeable. |
| VLAD global descriptor | PRESENT and comparable | WS: `crates/features/src/retrieval/vlad.rs` (`Vlad`, `train`, `describe`), 8 in-file tests | REF: `crates/vision/src/place_recognition/mod.rs:192` (`pub fn vlad`), doc at `place_recognition/mod.rs:14-20` | Takes binary and float descriptors and normalises inside each cell. Only the example `crates/localization/examples/place_recognition.rs` uses it; the `Localizer` retrieves with the bag of words. No Python binding. |
| Mean-pooling global descriptor | PRESENT and comparable | WS: `crates/features/src/retrieval/global.rs` (`mean_pool`, `gem_pool`) | REF: `crates/vision/src/place_recognition/mod.rs:244` | The workspace also has generalised-mean pooling. |
| Cosine-similarity retrieval over global descriptors | PRESENT and comparable | WS: `crates/features/src/retrieval/global.rs` (`GlobalIndex`, `search`, `cosine_similarity`) | REF: `crates/vision/src/place_recognition/mod.rs:275`, `retrieve_mutual` at `:306` | A library type; the `Localizer` does not use it, and it has no Python binding. |
| Mutual-nearest-neighbour retrieval (query↔db) | PRESENT and comparable | WS: `crates/features/src/retrieval/global.rs` (`mutual_nearest`) | REF: `crates/vision/src/place_recognition/mod.rs:306` `pub fn retrieve_mutual` | Tested, but nothing else in the workspace calls it yet. |
| Candidate-pair generation from retrieval (dedup + symmetric) | PRESENT and comparable | WS: `crates/sfm/src/mapper.rs` (`PairSelection`, variant `SequentialWithRetrieval`) | REF: `crates/vision/src/vocab_tree/pair_generator.rs:70` `generate_pairs`, options at `:43` | Both turn top-N retrieval into a deduplicated symmetric pair stream. |
| Retrieval→geometric-verification→pose bridge composition | PRESENT and comparable | WS: `crates/sfm/src/mapper.rs` (`map_views`), `crates/localization/src/localizer.rs` (`Localizer`), `crates/slam/src/loop_closure.rs` (`LoopCloser`) | REF: `crates/vision/src/place_recognition/mod.rs:411` `propose_bridges`, and `:536` `propose_metric_bridges` | |
| LSH / binary-hash descriptor index | PRESENT and comparable | WS: `crates/features/src/retrieval/lsh.rs` (`LshIndex`, `insert`, `query`, `candidate_count`) | REF: `crates/vision/src/features/sift.rs` binary-hamming path — see also `crates/sift-gpu/src/matcher.rs` | visloc-rs's equivalent is a binary hash of SIFT descriptors; the workspace's is a general CPU index over byte descriptors. Different substrate, same role. |

## 2. Feature detection and description

| Capability | Verdict | Workspace pointer | visloc-rs pointer | Notes |
|---|---|---|---|---|
| SIFT detector + descriptor | PRESENT and comparable | WS: `crates/features/src/sift.rs` (`Sift`, `build_scale_space`, `detect_and_compute`, `to_root_sift`), 4 in-file tests; `crates/features/tests/sift_opencv_parity.rs` (5), `crates/features/tests/sift_scale_space.rs` (2) | REF: `crates/vision/src/features/sift.rs:1002` `extract_sift`, `:1759` `describe_sift_keypoints`, `:2985` `extract_sift_features` (4,381 lines) | The workspace follows OpenCV's SIFT and is tested against its output; visloc-rs follows VLFeat and COLMAP and has 46 in-file tests. |
| ORB | PRESENT and comparable | WS: `crates/features/src/orb.rs` (`Orb`, `detect_and_describe`, `orb_detect_and_compute_scale_aware`); GPU kernel `crates/hal/src/gpu_kernels/fast.rs` | REF: no ORB — grep `-i orb` in `crates/vision/src` → 0. The reference's binary fast corner is `crates/vision/src/features/mod.rs:227` `CornerFeatureExtractor` (Harris-family corner + `describe_at` `:286`) | Workspace ahead: ORB is its binary detector and the default of the tracker. |
| AKAZE | PRESENT and comparable | WS: `crates/features/src/akaze.rs` (`Akaze`, `detect_and_compute_ctx`) | REF: no AKAZE — grep `-i akaze` in `crates/` → 0. Nearest reference detector is the SIFT-only path `crates/vision/src/features/sift.rs:2985` | Workspace ahead. |
| BRIEF | PRESENT and comparable | WS: `crates/features/src/brief.rs` (`BriefDescriptor`, `extract_brief`) | REF: no BRIEF — grep `-i brief` in `crates/` → 0. The reference's binary descriptors come from GPU SIFT `crates/sift-gpu/src/extractor.rs` | Workspace ahead. |
| FAST corner | PRESENT and comparable | WS: `crates/features/src/fast.rs` (`fast_detect`, `corner_score`, `non_max_suppression`) | REF: `crates/vision/src/features/mod.rs:227` `CornerFeatureExtractor` (config `:210` `CornerFeatureConfig`) | Both have a fast corner detector; the workspace's also has the ORB descriptor stack built on it. |
| GFTT | PRESENT and comparable | WS: `crates/features/src/gftt.rs` (`gftt_detect`, `gftt_detect_with_params`) | REF: no GFTT — grep `-i gftt` in `crates/` → 0; nearest is the corner extractor `crates/vision/src/features/mod.rs:227` | Workspace ahead (a specific GFTT detector is not in the reference). |
| LBD line descriptor | PRESENT and comparable | WS: `crates/features/src/lbd.rs` (`Lbd`, `compute`), `crates/features/src/line_matcher.rs` (`LineMatcher`) | REF: no line features — grep `-i '\blbd\b\|line descriptor'` in `crates/vision/src` → 0. Reference is keypoint-only (`crates/vision/src/features/mod.rs:26` `FeatureSet`) | Workspace ahead: the reference has no line-feature path at all. |
| Learned features (SuperPoint) | WEAKER | WS: `crates/dnn/src/features/detector.rs` (`FeatureDetector`); `crates/dnn/tests/features.rs`, 14 tests with small generated networks | REF: `crates/vision/src/features/superpoint_onnx.rs:803` lines (8 in-file tests) | **How reduced:** it runs ALIKED, DISK and XFeat, and any ONNX network that returns keypoints, scores and descriptors with one row per keypoint. A SuperPoint export of that form should load, but none was tried. The raw dense SuperPoint outputs, which visloc-rs decodes, are not supported. Nothing in SfM, SLAM or localization calls it, and it has no Python binding. In visloc-rs this code is behind the feature `onnx-inference`, which is off by default. |
| LightGlue matcher | PRESENT and comparable | WS: `crates/dnn/src/features/lightglue.rs` (`LightGlue`, `match_features`); `crates/dnn/tests/features.rs` | REF: `crates/vision/src/features/lightglue_onnx.rs:477` lines (11 in-file tests) + `crates/vision/tests/lightglue_onnx_parity.rs` (7 tests) | Both run an ONNX export that the user provides. The workspace tests it with generated networks, not with the published weights; visloc-rs has a parity test. No SfM or SLAM code uses it in the workspace. |
| Learned global descriptor (ONNX) | WEAKER | WS: `crates/dnn/src/lib.rs` (`DnnNet`), `crates/dnn/src/preprocess.rs` (`blob_from_images`), `crates/features/src/retrieval/global.rs` (`GlobalIndex`) | REF: `crates/vision/src/features/global_descriptor_onnx.rs:301` lines; consumed by `src/global_descriptor_store.rs:440` lines | **How reduced:** the parts exist, but no type joins them. The user runs the network and puts the vectors into the index. |
| GPU SIFT (extractor + matcher) | WEAKER | WS: `crates/hal/src/gpu_kernels/sift.rs` (`sift_extrema`), `crates/hal/src/gpu/compute_context_impl.rs` (`compute_sift_descriptors`), `crates/hal/src/gpu/mod.rs` (`compute_sift_orientations`) | REF: `crates/sift-gpu/src/extractor.rs:757` lines, `crates/sift-gpu/src/matcher.rs:369` lines, `crates/sift-gpu/src/descriptor_matcher.rs`, `crates/sift-gpu/src/lib.rs`; benches in `crates/sift-gpu/examples/` | **How reduced:** cv-hal has WGSL kernels for extrema, orientations and descriptors, but `Sift` in cv-features does not use them: it computes every stage on the CPU, also when it gets a GPU context. visloc-rs has a complete wgpu extractor and matcher. (An earlier version of this row called it CUDA; that was wrong.) |
| HOG-like deep feature adapter | ABSENT | WS: no hits for `HogLike`, `DeepFeatureSet` or `MultiScaleDeep` in `crates/`. `crates/objdetect/src/hog.rs` (`compute_hog`) is the HOG of the people detector | REF: `crates/vision/src/features/deep.rs:190` `HogLikeFeatureExtractor`, `:505` `MultiScaleDeepExtractor`, `:404` `CornerDeepAdapter`, 14 in-file tests | |
| Feature-extractor trait / pluggable backend | WEAKER | WS: `crates/features/src/descriptor.rs` (`DescriptorExtractor`), implemented by `Orb` and `BriefDescriptor` | REF: `crates/vision/src/features/mod.rs:18` `pub trait FeatureExtractor`, plus `FnFeatureExtractor` (`:403`) and `ProvidedFeatureExtractor` (`:383`) | **How reduced:** the trait computes descriptors at given keypoints. No trait covers detection, SIFT and AKAZE do not implement this one, and no pipeline takes an extractor through it. visloc-rs has fewer detectors, but they are behind a trait. |

## 3. Feature matching

| Capability | Verdict | Workspace pointer | visloc-rs pointer | Notes |
|---|---|---|---|---|
| Brute-force descriptor matching | PRESENT and comparable | WS: `crates/features/src/matcher.rs` (`Matcher`, `match_descriptors`, `knn_match`), Hamming and L2 | REF: `crates/vision/src/matching/mod.rs:68` `BruteForceMatcher`, `l2_distance` `:79` | |
| Lowe ratio test | PRESENT and comparable | WS: `crates/features/src/matcher.rs` (`with_ratio_test`, `filter_matches_by_ratio_test`) | REF: `crates/vision/src/matching/mod.rs:99` `match_descriptors_cross_checked` (ratio + cross-check in one) | |
| Mutual / cross-check filtering | WEAKER | WS: `crates/features/src/matcher.rs` (`with_cross_check`), `crates/dnn/src/features/nearest.rs` (`match_mutual_nearest`) | REF: `crates/vision/src/matching/mutual_softmax.rs:362` lines, 8 in-file tests | **How reduced:** both keep mutual nearest neighbours, but visloc-rs also has a softmax stage that gives each match a confidence. |
| Approximate NN index (IVF / FLANN-style) | PRESENT and comparable | WS: `crates/features/src/flann.rs` (`FlannIndex`, `FlannMatcher`), `crates/features/src/retrieval/lsh.rs` (`LshIndex`) | REF: `crates/vision/src/matching/ivf.rs:81` `IvfMatcher`, `IvfConfig` `:56`, `train` `:123`, 5 in-file tests | Both have a trained approximate matcher. The workspace's trees are for binary descriptors only. |
| GPU descriptor matching | WEAKER | WS: `crates/hal/src/gpu_kernels/matching.rs` (`match_descriptors`) | REF: `crates/vision/src/matching/gpu.rs:427` lines + `crates/sift-gpu/src/matcher.rs:369` lines + `crates/sift-gpu/src/descriptor_matcher.rs` | **How reduced:** the kernel measures the Hamming distance for descriptors of any byte length. There is no L2 on the GPU, so it does not fit SIFT, and `Matcher` in cv-features always runs on the CPU. visloc-rs matches SIFT on the GPU through wgpu. |
| Matcher trait (pluggable) | WEAKER | WS: `crates/features/src/matcher.rs` (`Matcher`, `MatchType`) | REF: `crates/vision/src/matching/mod.rs:28` `pub trait Matcher`, `CrossCheckMatcher` `:461` | **How reduced:** `Matcher` is a struct with an enum for the distance, not a trait, so a user cannot plug in another matcher. (An earlier version of this row called it a trait.) |
| Weighted / confidence-aware matching | WEAKER | WS: `crates/core/src/robust.rs` (`Prosac`), `crates/calib3d/src/rig/refine.rs` (`PoseRefineOptions`) | REF: `crates/vision/src/ransac/mod.rs:42` `estimate_with_weights` (PROSAC-style), `crates/vision/src/pnp/generalized.rs` weight path | **How reduced:** a general PROSAC takes data sorted by quality, and the pose refinement takes weights. The RANSAC for essential matrices and PnP takes neither. In visloc-rs the weights also enter RANSAC. |

## 4. Two-view geometry (essential, fundamental, homography)

| Capability | Verdict | Workspace pointer | visloc-rs pointer | Notes |
|---|---|---|---|---|
| Fundamental matrix — 8-point + Hartley normalisation | PRESENT and comparable | WS: `crates/calib3d/src/essential_fundamental.rs` (`find_fundamental_mat`, `estimate_fundamental_8_point`, `sampson_error`) | REF: `crates/vision/src/two_view/fundamental.rs:38` `estimate_fundamental_dlt`, `:91` `fundamental_squared_sampson_error` | |
| Essential matrix — 8-point | PRESENT and comparable | WS: `crates/calib3d/src/essential_fundamental.rs` (`find_essential_mat`, `estimate_essential_8_point`) | REF: `crates/vision/src/two_view/mod.rs:145` `EightPointEssentialMatrixEstimator` | |
| Essential matrix — **Nistér 5-point** (minimal) | PRESENT and comparable | WS: `crates/calib3d/src/essential.rs` (`EssentialSolver`, `estimate_5point`); `crates/calib3d/tests/essential_five_point_ground_truth.rs`, `crates/calib3d/tests/essential_minimal_sample.rs` | REF: `crates/vision/src/two_view/five_point.rs:1257` lines; `FivePointEssentialMatrixEstimator` at `crates/vision/src/two_view/mod.rs:234`; shared root-recovery reused from `pnp/gp3p.rs` (`two_view/five_point.rs:62`, `two_view/mod.rs:199`) | The essential-matrix RANSAC, `estimate_two_view_geometry` and the mapper use it. The RANSAC draws a sixth match to choose between the solutions. |
| Fundamental-matrix RANSAC | PRESENT and comparable | WS: `crates/calib3d/src/essential_fundamental.rs` (`find_fundamental_mat_ransac`), `crates/calib3d/src/usac_models.rs` (`find_fundamental_mat_usac`) | REF: `crates/vision/src/two_view/fundamental.rs:149` `fundamental_ransac`, `FundamentalRansacConfig` `:120`, `FundamentalReport` `:138` | |
| Essential-matrix RANSAC | PRESENT and comparable | WS: `crates/calib3d/src/essential_fundamental.rs` (`find_essential_mat_ransac`), `crates/calib3d/src/usac_models.rs` (`find_essential_mat_usac`) | REF: `crates/vision/src/two_view/mod.rs:326` `EssentialRansac`, `:306` `EssentialRansacConfig`, `:344` `estimate`, `:361` `estimate_with_weights` | |
| Homography DLT | PRESENT and comparable | WS: `crates/calib3d/src/homography.rs` (`HomographySolver`) | REF: `crates/vision/src/two_view/homography.rs:60` `estimate_homography_dlt`, `:33` `homography_squared_error` | |
| Homography RANSAC | PRESENT and comparable | WS: `crates/calib3d/src/usac_models.rs` (`find_homography_usac`), `crates/calib3d/src/ransac.rs` (`estimate_homography`), `crates/imgproc/src/stitching.rs` (`find_homography_ransac`) | REF: `crates/vision/src/two_view/homography.rs:130` `homography_ransac`, config `:104`, report `:122` | |
| **Homography decomposition → multiple (R,t)** | PRESENT and comparable | WS: `crates/calib3d/src/two_view.rs` (`decompose_homography`, `visible_homography_motions`); `crates/calib3d/tests/two_view_geometry.rs` | REF: `crates/vision/src/two_view/homography.rs:270` `decompose_homography_matrix` (547-line module), `:230` `HomographyMotion`, `:504` `pose_from_homography_matrix` | Tested against OpenCV and used by the mapper for flat scenes (`crates/sfm/src/mapper/partners.rs`). |
| **Two-view geometry classifier** (H/E/F + calibrated-vs-uncalibrated + multi-model support counting) | WEAKER | WS: `crates/calib3d/src/image_pair.rs` (`classify_image_pair`), `crates/calib3d/src/two_view.rs` (`estimate_two_view_geometry`); `crates/calib3d/tests/image_pair.rs` | REF: `crates/vision/src/two_view/colmap_verification.rs:45` `ConfigurationType`, `:239` `TwoViewGeometryVerifier::classify`, options `:84` `TwoViewGeometryOptions`, report `:189`; 7 in-file tests | **How reduced:** it counts the inliers of E, F and H as COLMAP does and names the pair calibrated, uncalibrated, planar, pure rotation, planar or rotation, or degenerate. It does not detect watermarks and does not find several models in one pair. The mapper and the SLAM start use the simpler `estimate_two_view_geometry`. |
| Triangulation-angle computation for a two-view pair | PRESENT and comparable | WS: `crates/calib3d/src/image_pair.rs` (field `triangulation_angle` of the result of `classify_image_pair`) | REF: `crates/vision/src/two_view/colmap_verification.rs:611` `two_view_triangulation_angle`, `:623` `two_view_pose_and_triangulation_angle` | The median angle between the rays. |
| **Correspondence graph / view graph with transitive tracks** | WEAKER | WS: `crates/sfm/src/mapper.rs` (`UnionFind`, `build_tracks`), `crates/calib3d/src/tracks.rs` (`triangulate_tracks`) | REF: `crates/vision/src/two_view/correspondence_graph.rs:274` `CorrespondenceGraph` (1,160 lines), `add_two_view_geometry` `:392`, `extract_transitive_correspondences` `:535`, `finalize` `:589`; 14 in-file tests | **How reduced:** the mapper joins verified matches into tracks transitively, but that code is private. There is no public graph that a user can fill and ask for the matches of an image. |
| Relative-pose recovery with cheirality check + scale | PRESENT and comparable | WS: `crates/calib3d/src/triangulation.rs` (`recover_pose_from_essential`, `triangulate_points`) | REF: `crates/vision/src/two_view/mod.rs:504` `CheiralityOptions`, `:555` `RelativePoseRecovery`, `:581` `RelativePoseEstimator`, `:615` `estimate_with_scale`, `:708`/`728` `recover_relative_pose(_with_options)` | visloc-rs additionally reports `chirality_margin` (`:570`) as a diagnostic. |
| Bridge-candidate generation (connected components) | WEAKER | WS: `crates/sfm/src/mapper/parts.rs` (`join`) | REF: `crates/vision/src/two_view/rescue.rs:93` `connected_components`, `:142` `generate_bridge_candidates`, 10 in-file tests | **How reduced:** the mapper joins maps that fell apart, by a shared view or by the votes of many weak pairs. This is private; no function lists the components or proposes the pairs to try. |

## 5. Pose from n points (PnP)

| Capability | Verdict | Workspace pointer | visloc-rs pointer | Notes |
|---|---|---|---|---|
| DLT PnP (linear, 6-point) | PRESENT and comparable | WS: `crates/calib3d/src/pnp.rs` (`solve_pnp_dlt`) | REF: `crates/vision/src/pnp/mod.rs:56` `DltPnP` | |
| EPnP | PRESENT and comparable | WS: `crates/calib3d/src/pnp.rs` (`estimate_epnp`), also `crates/calib3d/src/ippe.rs` (`solve_pnp_ippe`) for flat targets | REF: no `EPnP` symbol anywhere in `crates/` or `pipelines/` (grep `epnp\|EPnP` → only unrelated `repnp_free_*` config keys in `pipelines/slam/src/global_sfm.rs:3138-3217`) | **Workspace ahead on EPnP.** visloc-rs relies on P3P/G3P + GN refinement instead. |
| P3P (Grunert minimal) | PRESENT and comparable | WS: `crates/calib3d/src/pnp.rs` (`estimate_p3p`), `crates/calib3d/src/p3p.rs` (`poses_of_triangle`) | REF: `crates/vision/src/pnp/p3p.rs:35` `P3PGrunert`, 427 lines, 4 in-file tests (`:329`, `:359`, `:389`, `:402`) | |
| PnP + RANSAC | PRESENT and comparable | WS: `crates/calib3d/src/pnp.rs` (`solve_pnp_ransac`, `solve_pnp_ransac_lens`), `crates/calib3d/src/usac_models.rs` (`solve_pnp_usac`) | REF: `crates/vision/src/ransac/mod.rs:82` `PnPRansac<P, R>` generic over estimator + refiner | Both sample three points and solve P3P. visloc-rs is generic over the estimator and the refiner. |
| Gauss-Newton pose refinement | PRESENT and comparable | WS: `crates/calib3d/src/pnp.rs` (`solve_pnp_refine`, `solve_pnp_refine_lens`, `solve_pnp_refine_ctx`) | REF: `crates/vision/src/pnp/mod.rs:211` `GaussNewtonPoseRefiner` behind `trait PoseRefiner` (`:46`) | |
| **Generalized / non-central absolute pose (multi-camera rig)** | PRESENT and comparable | WS: `crates/calib3d/src/rig/minimal.rs` (`solve_rig_p3p`), `crates/calib3d/src/rig/mod.rs` (`MountedCamera`), `crates/calib3d/src/rig/absolute.rs` (`solve_rig_pnp_usac`), `crates/calib3d/src/rig/relative.rs` (`estimate_rig_motion_usac`); `crates/calib3d/tests/rig_pose.rs` (20), `crates/calib3d/tests/rig_minimal.rs` (5) | REF: `crates/vision/src/pnp/generalized.rs:1142` lines: `RigSensor` (`:31`), `GeneralizedCameraRig` (`:39`), `GeneralizedDltPoseEstimator` (`:133`); `crates/vision/src/pnp/gp3p.rs:1396` lines faithful COLMAP/PoseLib gP3P port; `crates/vision/src/pnp/gr6p.rs:2072` + `gr6p_data.rs:977` (g6P); 12 + 5 in-file tests | Pose of a rig with known or unknown scale, and motion between two rigs. For the motion, visloc-rs has a minimal 6-point solver; the workspace takes five matches of one camera and one of another. In Python as well. |
| Pose refinement with pose prior / weights | PRESENT and comparable | WS: `crates/calib3d/src/rig/refine.rs` (`solve_pnp_refine_prior`, `PosePrior`, `PoseRefineOptions`) | REF: `crates/vision/src/ransac/mod.rs:58` `estimate_with_pose_prior_and_weights` | The prior and the weights enter the least squares. visloc-rs can hand them to RANSAC too. |

## 6. Camera calibration and camera models

| Capability | Verdict | Workspace pointer | visloc-rs pointer | Notes |
|---|---|---|---|---|
| Pinhole intrinsics (K) | PRESENT and comparable | WS: `crates/core/src/geometry/camera.rs` (`CameraIntrinsics`, `matrix`, `project`, `unproject`; `CameraIntrinsicsF32`) | REF: `crates/core/src/types/camera.rs:83` `Camera`, `intrinsics()` `:200`, `project` `:269`, `unit_ray_from_pixel` `:343` | |
| **Camera-model enum covering COLMAP's full set** | WEAKER | WS: `crates/core/src/geometry/lens.rs` (`LensModel`, `ExtendedDistortion`), `crates/core/src/geometry/distortion.rs` (`Distortion`, `FisheyeDistortion`), `crates/io/src/datasets/colmap.rs` (`camera_model_params`) | REF: `crates/core/src/types/camera.rs:15` `CameraModel` with **11 variants**: `Pinhole`, `SimplePinhole`, `SimpleRadial`, `Radial`, `OpenCv`, `FullOpenCv`, `OpenCvFisheye`, `SimpleRadialFisheye`, `RadialFisheye`, `Fov`, `DoubleSphere`, `Unknown`; COLMAP name mapping both directions (`:37` / `:55`) | **How reduced:** a trait covers three lens models: five coefficients, OpenCV's fourteen, and the four-coefficient fisheye. The COLMAP reader keeps the name and the parameters of every camera as they are in the file, and only the splatting code turns eleven COLMAP models into a lens. There is no public enum, no `FOV` and no double sphere. |
| Distortion: Brown-Conrady k1..k3 + p1,p2 | PRESENT and comparable | WS: `crates/core/src/geometry/distortion.rs` (`Distortion`, `apply`, `remove_checked`) | REF: `crates/vision/src/distortion.rs:34` `RadialTangential`, `from_euroc_coefficients` `:59`, `distort_normalized` `:82`, `undistort_normalized` `:101` | |
| Distortion: **rational polynomial (k4,k5,k6)** | PRESENT and comparable | WS: `crates/core/src/geometry/lens.rs` (`ExtendedDistortion`); `crates/calib3d/tests/lens_models_opencv.rs` | REF: `crates/core/src/types/camera.rs:21-22` `FullOpenCv` `[fx,fy,cx,cy,k1..k6,p1,p2]` | PnP, undistortion and calibration (`calibrate_camera_extended`) take it. |
| Distortion: thin-prism / division / per-axis tangential | PRESENT and comparable | WS: `crates/core/src/geometry/lens.rs` (`ExtendedDistortion`), with thin prism and sensor tilt | REF: not present; `crates/io/src/colmap/mod.rs:1233` maps `THIN_PRISM_FISHEYE` to `Unknown` | **Workspace ahead.** visloc-rs knows only the name `THIN_PRISM_FISHEYE`. Neither side has the division model. |
| Fisheye / Kannala-Brandt | PRESENT and comparable | WS: `crates/core/src/geometry/distortion.rs` (`FisheyeDistortion`, `apply`, `remove`) | REF: `crates/vision/src/distortion.rs:59` `from_euroc_coefficients`; `crates/core/src/types/camera.rs:24` `OpenCvFisheye` | |
| Fisheye image undistortion + rectify maps | PRESENT and comparable | WS: `crates/calib3d/src/distortion.rs` (`init_undistort_rectify_map`, `fisheye_init_undistort_rectify_map`, `undistort_image_ex`, `fisheye_undistort_image`) | REF: `crates/vision/src/distortion.rs:134` `undistort_pixel` (point-level; visloc-rs's `io` crate is where image IO lives) | |
| Stereo rectification (pinhole + fisheye) | PRESENT and comparable | WS: `crates/calib3d/src/stereo.rs` (`stereo_rectify`, `stereo_rectify_fisheye`), `crates/calib3d/src/stereo_matching/rectification.rs` (`rectify_stereo_pair`) | REF: `crates/io/src/calibration.rs:24` `KittiProjection`, `stereo_baseline_from` `:65`, `to_pinhole_camera` `:76`; no rectification module in `crates/vision` (grep `rectif` in `crates/vision` → doc references only) | **Workspace ahead here.** |
| KITTI projection calibration parsing | PRESENT and comparable | WS: `crates/io/src/datasets/kitti/calibration.rs` (`read_calibration`, `read_raw_calibration`, `read_raw_cameras`); `crates/io/tests/kitti_calibration_and_oxts.rs` | REF: `crates/io/src/calibration.rs:109` `read_kitti_calibration_txt`, `:126` `parse_kitti_calibration_txt`, `:171` `kitti_projection_to_pinhole_camera`, 9 in-file tests | The workspace also reads the calibration of the raw recordings. |
| Zhang / planar calibration from chessboard | PRESENT and comparable | WS: `crates/calib3d/src/calibration.rs` (`calibrate_camera_planar`, `calibrate_camera_extended`, `calibrate_camera_fisheye`), `crates/calib3d/src/multi_camera.rs` (`calibrate_cameras`); `crates/calib3d/tests/calibration_opencv.rs` | REF: visloc-rs has **no calibration-from-observations routine** (no `chessboard`/`zhang`/`calibrate` symbol in `crates/`); it consumes calibrations from datasets | **Workspace ahead.** |
| Chessboard corner detection | PRESENT and comparable | WS: `crates/calib3d/src/chessboard.rs` (`find_chessboard_corners`); markers in `crates/objdetect/src/aruco.rs` (`ArucoDetector`), `crates/objdetect/src/charuco.rs` (`CharucoDetector`), `crates/objdetect/src/markers.rs` (`detect_apriltags`) | REF: no counterpart — the reference's marker-free front-end starts from extracted features (`crates/vision/src/features/mod.rs:18` `FeatureExtractor`); the nearest reference is its query-feature loader `crates/io/src/query_features.rs:21` | Workspace ahead: ArUco, ChArUco and AprilTag detection has no equivalent on the reference side. |
| Calibration refinement (iterative LM) | PRESENT and comparable | WS: `crates/calib3d/src/calibration.rs` (`refine_camera_calibration_iterative`, `refine_camera_calibration_iterative_with_options`) | REF: no counterpart — the reference refines *poses*, not intrinsics (`crates/vision/src/pnp/mod.rs:211` `GaussNewtonPoseRefiner` refines pose only) | Workspace ahead. |
| Point-to-plane triangulation of a multi-view track | PRESENT and comparable | WS: `crates/calib3d/src/triangulation.rs` (`triangulate_points`, `Triangulator`), `crates/calib3d/src/tracks.rs` (`triangulate_tracks`) | REF: `crates/vision/src/stereo.rs:29` `triangulate_stereo_pixel`; multi-view via `pipelines/slam/src/colmap_incremental/incremental_triangulator.rs:1633` lines | |

## 7. Dense stereo / structured light / RGB-D

| Capability | Verdict | Workspace pointer | visloc-rs pointer | Notes |
|---|---|---|---|---|
| Dense rectified-stereo disparity (block matching + LR check + uniqueness) | PRESENT and comparable | WS: `crates/calib3d/src/stereo_matching/block_matching.rs` (`BlockMatcher`, `stereo_block_match`, `with_metric`) | REF: `crates/vision/src/dense_stereo.rs:133` `dense_disparity_map`, config `:20` `DenseStereoConfig` with `uniqueness_ratio` `:35` and `lr_consistency_px` `:38`, 6 in-file tests in `stereo.rs` | Both do SAD block matching on a rectified row with a left-right check. |
| Semi-global (SGM) matching | PRESENT and comparable | WS: `crates/calib3d/src/stereo_matching/sgm.rs` (`SgmMatcher`, `stereo_sgm`), GPU kernel `crates/hal/src/gpu_kernels/stereo_sgm.rs`; in Python `cv_native.stereo.disparity_sgm` | REF: none — grep `sgm\|semi.global` over `crates/` → **0** | **Workspace ahead**: visloc-rs's dense stereo is block-matching only. Against OpenCV 5.1, visible pixels, share of the disparities off by more than 1 px. On 27 scenes of Middlebury 2005 and 2006, not used for choosing parameters: 4.6 %, `MODE_HH4` 6.3 %, `MODE_HH` 6.9 %, `MODE_SGBM_3WAY` 7.3 %, `StereoSGBM` 8.0 %. OpenCV gives a disparity for more pixels, 95 % against 92 %; counting missing ones as wrong, `MODE_HH4` is ahead with 10.6 % against 11.9 %. With `uniqueness_ratio` 0 ours has 94 % of the pixels, 5.6 % wrong, and 10.7 % wrong or missing. On the 2014 training set at quarter size, on which the parameters were chosen: 9.5 % in 15 ms (8 threads), `MODE_HH4` 11.6 % in 16 ms, `MODE_HH` 12.0 % in 49 ms, `MODE_SGBM_3WAY` 12.8 % in 10 ms, `StereoSGBM` 14.0 % in 34 ms. On large images `MODE_SGBM_3WAY` is faster and needs far less memory: full HD with 128 disparities takes 86 ms and 45 MB, ours 157 ms and 594 MB. These times are from the CPU, on both sides. The workspace can also run it on the GPU. |
| Dense stereo → back-projected metric point cloud | PRESENT and comparable | WS: `crates/calib3d/src/stereo_matching/depth.rs` (`disparity_to_pointcloud`, `disparity_to_depth`) | REF: `crates/vision/src/dense_stereo.rs:218` `dense_stereo_points`, `DenseStereoPoint` `:54` | |
| Stereo depth gating / adaptive gate for VO | WEAKER | WS: `crates/slam/src/stereo.rs` (`disparity`, `depth_weight`) | REF: `crates/vision/src/stereo_vo.rs:56` `StereoDepthGate`, `adaptive()` `:66`, config `:79`, diagnostics `:141`, 37 in-file tests | **How reduced:** the tracker refuses a disparity below a fixed minimum and one that is not clearly the best match, and gives far depths less weight. The limits do not adapt to the scene and there are no diagnostics. |
| Sparse stereo triangulation of feature matches | PRESENT and comparable | WS: `crates/slam/src/stereo.rs` (`StereoRig`), `crates/calib3d/src/triangulation.rs` (`triangulate_points`) | REF: `crates/vision/src/stereo.rs:29` `triangulate_stereo_pixel`; `crates/vision/src/stereo_vo.rs:218` `triangulate_stereo_features`, `:315` `triangulate_stereo_feature_matches` | |
| Stereo VO front-end (end-to-end) | WEAKER | WS: `crates/slam/src/lib.rs` (`process_stereo_images`), `crates/slam/src/tracking.rs` (`process_stereo_frame`); `crates/slam/tests/stereo.rs` (3) | REF: `crates/vision/src/stereo_vo.rs:4531` lines, `StereoVoFrontend` `:2004`, config `:1692`; `crates/vision/src/stereo_bootstrap.rs:771` lines `bootstrap_stereo_landmarks` | **How reduced:** it tracks, maps, adjusts and closes loops from stereo pairs, also from Python. It needs rectified pairs, is tested on rendered images only, and no trajectory error on KITTI or EuRoC is documented. visloc-rs has 37 in-file tests and separate start-up code. |
| **TSDF fusion (KinectFusion-style)** | PRESENT and comparable | WS: `crates/3d/src/tsdf/mod.rs` (`TSDFVolume`, `integrate`, `integrate_ctx`, `extract_mesh`, `extract_point_cloud`); GPU `crates/hal/src/gpu_kernels/tsdf.rs`; tests `crates/3d/tests/tsdf_mesh_correctness.rs`, `crates/3d/tests/tsdf_surface_accuracy.rs` | REF: `crates/gsplat-train/src/mesh.rs:47` `Tsdf`, `:76` `new`, `:100` `integrate`, `:198` `extract`, `:346` `keep_supported`, `:378` `remove_small_components` | Both have TSDF. The workspace's additionally has a GPU path; visloc-rs's is CPU inside the gsplat trainer. |
| **RGB-D odometry** | PRESENT and comparable | WS: `crates/3d/src/odometry/mod.rs` (`compute_rgbd_odometry`, `compute_rgbd_odometry_ctx`); `crates/3d/tests/odometry_synthetic_recovery.rs`; as accurate as Open3D on TUM frames, see [performance.md](performance.md#rgb-d-odometry-between-two-frames) | REF: none as a per-frame primitive — visloc-rs's RGB-D path is via `crates/vision/src/stereo_vo.rs:2004` `StereoVoFrontend` | |
| Depth-image → point cloud / unprojection | PRESENT and comparable | WS: `crates/core/src/geometry/camera.rs` (`unproject`), `crates/pointcloud/src/point_cloud.rs` | REF: `crates/core/src/types/camera.rs:343` `unit_ray_from_pixel` + `crates/vision/src/dense_stereo.rs:218` | |
| **Projector-pattern / structured-light phase/shift decoding** | ABSENT (both) | WS: no hits for `structured light`, `gray code` or phase-shift decoding in `crates/` | REF: grep same over `crates/` → **0** | Neither has it. Recorded so it is not mistaken for a gap. |

## 8. Optical flow

| Capability | Verdict | Workspace pointer | visloc-rs pointer | Notes |
|---|---|---|---|---|
| Pyramidal Lucas-Kanade point tracking | PRESENT and comparable | WS: `crates/video/src/optical_flow.rs` (`LucasKanade`, `track_point`, `track_points`, `track_keypoints`, `calc_optical_flow_lk`); `crates/video/tests/lk_pyramid_units.rs` | REF: `crates/vision/src/optical_flow/tracker.rs:126` `OpticalFlowTracker`, `:80` `track_points_between`, `:153` `process`; pyramid `crates/vision/src/optical_flow/pyramid.rs` `build_pyramid` re-exported at `mod.rs:19` | Both are pyramidal LK over a feature set. |
| LK single-pass variant | PRESENT and comparable | WS: `crates/video/src/optical_flow.rs` (`track_point_single_pass`) | REF: `crates/vision/src/optical_flow/tracker.rs:80` `track_points_between` (implicitly pyramidal); `crates/vision/src/optical_flow/fast.rs` for the fast path | |
| Dense flow (Farnebäck) | PRESENT and comparable | WS: `crates/video/src/optical_flow.rs` (`Farneback`, `compute`, `calc_optical_flow_farneback`) | REF: no Farnebäck — grep `-i farneback\|dense_flow` over `crates/` → **0**; the reference is sparse LK + LSSD (`crates/vision/src/optical_flow/lssd.rs`) | **Workspace ahead**: visloc-rs has no dense flow field. |
| LSSD / patch-based tracking | ABSENT | WS: no hits for `lssd` in `crates/` | REF: `crates/vision/src/optical_flow/lssd.rs:13` `LssdPatch`, `:25` `from_image`, `:113` `track_step` | |
| Basalt-config VIO flow front-end (`BasaltOpticalFlowConfig`) | ABSENT | WS: no hits for `basalt` in `crates/` | REF: `crates/vision/src/optical_flow/config.rs`, re-exported `crates/vision/src/optical_flow/mod.rs:14` `BasaltOpticalFlowConfig`, `:15` `BasaltVioConfig`; `pipelines/basalt/` (69k+ lines) | |
| DPVO (deep patch VO) patch/correlation stack | ABSENT | WS: no hits for `dpvo` in `crates/` | REF: `crates/vision/src/dpvo/correlation.rs:753` lines, `softagg.rs:414`, `patchify.rs`, `npz.rs:707`, `onnx_session.rs:558`; `crates/dpvo-cuda-runtime/src/lib.rs:646`; `pipelines/slam/src/dpvo_vo.rs:7276` lines | |
| GPU optical-flow kernels | PRESENT and comparable | WS: `crates/hal/src/gpu_kernels/optical_flow.rs` | REF: `crates/dpvo-cuda-runtime/src/lib.rs` (CUDA correlation volume for DPVO) | Different algorithms, both GPU. |

## 9. Bundle adjustment

| Capability | Verdict | Workspace pointer | visloc-rs pointer | Notes |
|---|---|---|---|---|
| BA problem representation (cameras + landmarks + observations) | PRESENT and comparable | WS: `crates/sfm/src/bundle_adjustment.rs` (`SfMState`, `Landmark`, `bundle_adjust`), `crates/optimize/src/bundle_adjustment.rs` (`BundleProblem`) | REF: `pipelines/slam/src/bundle.rs:1266` `BundleAdjustment`; `pipelines/slam/src/colmap_incremental/bundle_adjustment.rs:151` `BundleAdjustmentConfig`, `:286` `BundleAdjustmentOptions` | |
| Sparse vs dense | WEAKER | WS: `crates/optimize/src/bundle_adjustment.rs` (`BundleProblem`, `ReducedSolver`), `crates/optimize/src/block_cholesky.rs` | REF: **sparse with an explicit Schur complement** — `pipelines/slam/src/bundle.rs:1` "Bundle adjustment with Schur-complement landmark elimination"; `solve_step`'s per-landmark Schur reduction (`bundle.rs:37`); `pipelines/slam/src/block_cholesky.rs:2582` lines block-Cholesky; plus a **matrix-free PCG GPU path** in `crates/ba-gpu/src/solver.rs:552` `optimize` | **How reduced:** both eliminate the points with a Schur complement and factorise the camera system, dense or sparse, by blocks. The workspace has no matrix-free solver and no bundle adjustment on the GPU. `crates/optimize/src/gpu_solver.rs` has a general conjugate-gradient solver, which bundle adjustment does not use. |
| Schur complement / marginalisation path | WEAKER | WS: `crates/optimize/src/bundle_adjustment.rs` (`BundleProblem`) | REF: `pipelines/slam/src/bundle.rs:1` and `:37` (Schur landmark elimination); `pipelines/slam/src/marginalization.rs:194` lines; `pipelines/slam/src/marginalization_sqrt.rs:532` lines (sqrt-marginalisation); `pipelines/slam/src/vi_sqrt_window.rs` | **How reduced:** the Schur complement over the points is there. Marginalisation is not: no window drops old states and keeps their information as a prior. The local bundle adjustments hold the older cameras fixed instead. |
| Robust kernel | PRESENT and comparable | WS: `crates/optimize/src/robust_kernel.rs` (`RobustKernel`: none, Huber, Cauchy, Geman-McClure, Welsch, Tukey, truncated), chosen in `crates/optimize/src/bundle_adjustment.rs` (`BundleOptions`) | REF: `pipelines/slam/src/pose_graph.rs:87` `pub enum RobustKernel { None, Huber{delta}, Cauchy{c} }`, `cost()` `:101`, influence weight `:118`; threaded through to GPU at `crates/ba-gpu/src/solver.rs:558-562`, where `check()` (`:212`) **rejects** anything other than `None`/`Huber` (`:218-221`) | A user of `BundleProblem` chooses the kernel. `bundle_adjust` in cv-sfm uses Huber, removes landmarks that fit badly, and repeats with plain least squares. |
| Robust kernel: GNC-TLS global registration | PRESENT and comparable | WS: `crates/registration/src/registration/gnc.rs` (`GNCOptimizer`, `new_geman_mcclure`, `new_tls`, `new_welsch`, `solve_registration`, `registration_gnc`); `crates/registration/tests/gnc_convergence_and_inlier_gate.rs` | REF: `pipelines/slam/src/gnc.rs` | Comparable. |
| Local BA windowing | PRESENT and comparable | WS: `crates/sfm/src/mapper.rs` (`local_ba_problem`, `refine_local`), `crates/slam/src/local_ba.rs` (`local_bundle_adjust`) | REF: `crates/ba-gpu/src/solver.rs:26` `BaScope::Local` vs `Global`; `pipelines/slam/src/local_submap.rs`, `covisibility_ba.rs:1790` lines, `stereo_vo_ba.rs:2733` lines | Cameras outside the window are held fixed. |
| Covisibility-graph BA | PRESENT and comparable | WS: `crates/sfm/src/mapper.rs` (`local_ba_problem`), `crates/slam/src/local_ba.rs` (`local_bundle_adjust`) | REF: `pipelines/slam/src/covisibility_ba.rs:1790` lines | The mapper chooses the window by the number of shared landmarks. SLAM takes the newest keyframes and holds fixed all others that see their points. |
| BA Jacobian — analytic vs numeric | PRESENT and comparable | WS: `crates/optimize/src/bundle_adjustment.rs` (`linearise`) | REF: analytic Jacobians (e.g. `pipelines/slam/src/finite_difference.rs` is a *verification* module for the analytic path, not the production Jacobian) | Analytic on both sides. |
| BA test coverage | WEAKER | WS: `crates/optimize/tests/bundle_adjustment.rs` (9), `crates/optimize/tests/bundle_gtsam.rs` (1), `crates/sfm/src/bundle_adjustment.rs` (11), `crates/sfm/tests/ba_solver.rs`, `crates/sfm/tests/ba_gauge.rs` and `crates/sfm/tests/ba_near_identity_rotation.rs` (7 together), `crates/slam/src/local_ba.rs` (7) | REF: **58** tests in `pipelines/slam/tests/bundle_adjustment.rs` | About 36 tests against 58. One of them compares the result with GTSAM. |

## 10. Pose-graph / SLAM backends

| Capability | Verdict | Workspace pointer | visloc-rs pointer | Notes |
|---|---|---|---|---|
| Pose-graph optimisation (nodes, edges, information matrix, optimise) | PRESENT and comparable | WS: `crates/optimize/src/pose_graph.rs` (`PoseGraph`), wrapper `crates/slam/src/pose_graph.rs` (`add_pose`, `add_edge`, `optimize`); `crates/optimize/tests/pose_graph_gtsam.rs` | REF: `pipelines/slam/src/pose_graph.rs` (2,638 lines) | |
| Pose-graph robust kernel | PRESENT and comparable | WS: `crates/optimize/src/pose_graph.rs` (`add_robust_edge`), `crates/optimize/src/robust_kernel.rs` (`RobustKernel`) | REF: `pipelines/slam/src/pose_graph.rs:87` `RobustKernel` (None/Huber/Cauchy), applied per edge | Both choose the kernel for each edge. |
| **Incremental pose graph / pose-graph surgery** | PRESENT and comparable | WS: `crates/optimize/src/isam2.rs` (`Isam2Solver`, `update`), `crates/optimize/src/factors.rs` (`BetweenFactor`); `crates/optimize/tests/isam2_smoothing.rs` | REF: `pipelines/slam/src/incremental_pose_graph.rs` | Both keep the factorisation between keyframes and relinearise only what moved. Neither removes poses. visloc-rs has a small type for pose graphs; in the workspace it is the general iSAM2 solver, and cv-slam does not use it. |
| **SIM3 pose graph** (scale-correcting) | PRESENT and comparable | WS: `crates/optimize/src/pose_graph.rs` (`SimilarityGraph`); used in `crates/slam/src/loop_closure.rs` and `crates/sfm/src/mapper/loops.rs`; `crates/optimize/tests/pose_graph_gtsam.rs` | REF: `pipelines/slam/src/sim3_pose_graph.rs`, `pipelines/slam/src/dpvo_sim3_backend.rs:1599` lines | Loop closing corrects the drift of the scale with it. |
| Factor-graph / iSAM2-style incremental smoothing | PRESENT and comparable | WS: `crates/optimize/src/factor_graph.rs`, `crates/optimize/src/isam2.rs` (`Isam2Solver`, `update`, `estimate_pose3`), `crates/optimize/src/isam2/tree.rs`, `crates/optimize/src/factors.rs` | REF: `pipelines/slam/src/sparse_factor_graph.rs`; incremental BA `pipelines/slam/src/online_slam_vi_ba.rs:4052` lines | Comparable for general factors. visloc-rs also has an incremental visual-inertial bundle adjustment. |
| **Ordered view graph** | WEAKER | WS: `crates/sfm/src/mapper.rs` (`PairSelection`) | REF: `pipelines/slam/src/ordered_view_graph.rs` | **How reduced:** in visloc-rs this is a generator of image pairs for a sequence: neighbours in time, fixed larger steps, similar images, and pairs that follow from other pairs, each marked with its source. The workspace has the neighbours and the similar images only, and does not mark them. |
| Loop gating / geometric consistency matrix (PCM) | WEAKER | WS: `crates/slam/src/loop_closure.rs` (`verify`), `crates/sfm/src/mapper/loops.rs` (`same_drift`) | REF: `pipelines/slam/src/pcm.rs`; `pipelines/slam/src/loop_gating.rs`; cross-session `consistent_session_bridges` (see `crates/vision/src/place_recognition/mod.rs:9-10`) | **How reduced:** SLAM asks for enough inliers, spread over the image, and for the same result in both directions. The mapper corrects drift only if a neighbouring view finds the same drift, and undoes a correction that costs observations. Loops are not checked against each other in a consistency matrix. |
| Sim(3) submap / multi-session map merge | WEAKER | WS: `crates/slam/src/types.rs` (`WorldMap`), `crates/slam/src/loop_closure.rs` (`LoopCloser`), `crates/sfm/src/mapper/parts.rs` (`join`) | REF: `pipelines/slam/src/map_atlas.rs:2462` lines, `local_submap.rs`, `submap_alignment.rs`, `submap_overlap.rs`, `submap_partition.rs` | **How reduced:** after a loss, the tracker starts a new part of the map, and a loop joins the parts. The mapper joins maps that share views. Both work within one run: a SLAM map cannot be saved, loaded or merged with that of another session. |
| Online SLAM driver (push frame → track → map → loop) | WEAKER | WS: `crates/slam/src/lib.rs` (`Slam`, `process_image`, `process_image_with_depth`, `process_stereo_images`, `trajectory`, `finish`), `crates/slam/src/tracking.rs` (`Tracker`) | REF: `pipelines/slam/src/online_slam.rs:7707` lines, `OnlineSlam` `:2775`, `process_frame` `:3010`, `scan_appearance_loops` `:2941`, `reset_sequence_state` `:5620`; **134** tests in `pipelines/slam/tests/online_slam.rs` | **How reduced:** it takes images, RGB-D and stereo, adjusts locally, closes loops in the background and starts again after a loss. It takes IMU data, but has no handling of sessions. cv-slam has 9,415 lines in `src` and 117 tests; the reference's driver alone has 7,707 lines and 134 tests. |
| Feature VO | PRESENT and comparable | WS: `crates/slam/src/tracking.rs` (`Tracker`), `crates/slam/src/local_map.rs` | REF: `pipelines/tracking/src/tracker.rs:2595` lines, `pipelines/tracking/src/trajectory.rs:2715` lines; `crates/vision/src/stereo_vo.rs:2004` `StereoVoFrontend` | Measured on TUM RGB-D, see [performance.md](performance.md#slam-on-tum-rgb-d). The two projects have not been run on the same data. |
| Calibration-time triangulation / global SfM | WEAKER | WS: `crates/sfm/src/mapper.rs` (`map_views`), `crates/sfm/examples/tum_sfm.rs`; 103 tests in `crates/sfm` | REF: `pipelines/slam/src/incremental_sfm.rs:18506` lines, `global_sfm.rs:5831` lines, `hierarchical_sfm.rs:2799` lines | **How reduced:** there is one incremental mapper, and all images share one camera. There is no global and no hierarchical SfM. A comparison with COLMAP on the same images is in [localization.md](localization.md#mapping-results). |

## 11. Loop-closure integration

| Capability | Verdict | Workspace pointer | visloc-rs pointer | Notes |
|---|---|---|---|---|
| Loop detection (retrieval → candidate pairs) | PRESENT and comparable | WS: `crates/sfm/src/mapper/loops.rs` (`close_loops`), `crates/slam/src/loop_closure.rs` (`LoopCloser`, `process_keyframe`) | REF: `pipelines/slam/src/loop_closure.rs`, `pipelines/slam/src/vo_loop_closure.rs:1944` lines, `pipelines/slam/src/hierarchical_loop_closure.rs`, `pipelines/slam/src/dpvo_loop_closure.rs` | |
| Loop verification (essential / PnP / hybrid) | PRESENT and comparable | WS: `crates/slam/src/loop_closure.rs` (`verify`, `locate`), `crates/sfm/src/mapper/loops.rs` (`locate`) | REF: `pipelines/slam/src/loop_closure.rs:157` `EssentialMatrixLoopClosureVerifier`, `:314` `PnPLoopClosureVerifier`, `:760` `HybridLoopClosureVerifier`, `:727` `verify_loop_closure_candidates_hybrid` | Both programs of the workspace verify with PnP against the map. visloc-rs also offers the essential matrix and a mixture. |
| Loop closure → constraint → pose-graph edge | PRESENT and comparable | WS: `crates/sfm/src/mapper/loops.rs` (`correct_drift`, `spread_drift`), `crates/slam/src/loop_closure/correction.rs`; `crates/slam/tests/loop_closure.rs` (24) | REF: `pipelines/slam/src/loop_closure.rs:551` `LoopClosureConstraint`, `:594` `to_pairwise_pose_factor`, `:609` `loop_closure_constraints_from_candidates`, `:624` `pairwise_pose_factors_from_loop_closures` | |
| 2D-3D correspondence construction for a loop candidate | PRESENT and comparable | WS: `crates/slam/src/loop_closure.rs` (`locate`), `crates/sfm/src/mapper/loops.rs` (`locate`) | REF: `pipelines/slam/src/loop_closure.rs:471` `correspondences_2d3d_for_loop_candidate`, `:510` `correspondences_for_loop_candidate` | In use in both programs, but private; visloc-rs has public functions. |
| Pairwise all-pairs loop scan | PRESENT and comparable | WS: `crates/sfm/src/mapper/loops.rs` (`close_loops`) | REF: `pipelines/slam/src/loop_closure.rs:883` `scan_pairwise_loop_closures`, config `:848` | The mapper matches each new view with all registered views that are not near it in the sequence. SLAM checks only the views that retrieval returns. |

## 12. IMU / visual-inertial fusion

| Capability | Verdict | Workspace pointer | visloc-rs pointer | Notes |
|---|---|---|---|---|
| IMU preintegration (residuals + Jacobians) | PRESENT and comparable | WS: `crates/optimize/src/imu/mod.rs` (`PreintegratedImu`); `crates/optimize/tests/imu_preintegration.rs` (8), `crates/optimize/tests/imu_gtsam.rs` (3) | REF: `pipelines/basalt/src/imu/preintegration.rs`; `pipelines/basalt/src/imu/factors.rs:208` `preintegration_residual_and_jacobian`, `:1515` `preintegration_residual`, `:235` `preintegration_jacobian_f32` (3,606 lines) | Compared with GTSAM 4.3.0. In Python as `cv_native.optimize`. |
| IMU factor (whitened, 9-DOF) | PRESENT and comparable | WS: `crates/optimize/src/imu/factor.rs` (`ImuFactor` with 9 residuals, `CombinedImuFactor` with 15); `crates/optimize/tests/imu_trajectory.rs` (8) | REF: `pipelines/basalt/src/imu/factors.rs:58` `WhitenedImuFactor`, `:95` `whitened_preintegration_factor`, `:1548` `sqrt_information`, `:154` `ImuFactorError` | The factors work in the batch solver and in iSAM2. |
| IMU bias random-walk factor | PRESENT and comparable | WS: `crates/optimize/src/imu/factor.rs` (`bias_walk_factor`) | REF: `pipelines/basalt/src/imu/factors.rs:73` `BiasRandomWalkNoise`, `:88` `WhitenedBiasWalkFactor`, `:1394` `whitened_bias_random_walk_factor` | |
| IMU bias initialisation / scale-gyro | PRESENT and comparable | WS: `crates/optimize/src/imu/init.rs` (`initialize_imu`) | REF: `pipelines/basalt/src/initialization.rs`; `pipelines/slam/src/vi_initializer.rs` | Finds the gyroscope bias, gravity, the velocities and the scale from given camera poses. |
| VI frontend (visual + inertial, Basalt port) | WEAKER | WS: `crates/slam/src/inertial.rs` (`ImuRig`, `InertialState`), `crates/slam/src/local_ba.rs`; `crates/slam/tests/imu.rs` (3) | REF: `pipelines/basalt/src/vio/aom.rs:21486` lines, `window.rs:14564`, `estimator.rs:7228`; `pipelines/basalt/` totals >50k lines | **How reduced:** the tracker of the map takes the prediction of a filter, and the local adjustment ties the keyframes by the IMU. There is no window with marginalisation, and the time offset and the mounting are not estimated. Scores on EuRoC and TUM-VI are in the [design record](superpowers/specs/2027-01-02-slam-imu-design.md); the two projects have not been run against each other on them. It is visloc-rs's largest subsystem by far. |
| IMU measurement ingestion into the SLAM driver | PRESENT and comparable | WS: `crates/slam/src/lib.rs` (`Slam::set_imu`, `feed_imu`, `inertial_state`) | REF: `pipelines/slam/src/online_slam.rs:2846` `push_imu_measurement`, `:2872` `push_vi_initialization_measurement`, `:2898` `take_pending_imu_factor` | |
| KITTI-OxTS IMU/pose log parsing | PRESENT and comparable | WS: `crates/io/src/datasets/kitti/oxts.rs` (`read_oxts`, `read_timestamps`, `oxts_poses`); `crates/io/tests/kitti_calibration_and_oxts.rs` | REF: `crates/io/src/kitti_imu.rs:99` `read_kitti_oxts_dir`, `:148` `parse_kitti_oxts_sample`, `:214` `parse_kitti_oxts_timestamps_txt`; 10 tests in `crates/io/tests/kitti_imu.rs` | |
| EuRoC IMU CSV + sensor YAML parsing | PRESENT and comparable | WS: `crates/io/src/datasets/euroc.rs` (`read_imu`), `crates/io/src/datasets/euroc/sensor.rs` (`read_camera_sensor`, `read_imu_sensor`); `crates/io/tests/visual_inertial_files.rs` | REF: `crates/io/src/euroc.rs:127` `read_euroc_imu_csv`, `:289` `read_euroc_camera_sensor_yaml`, `:338` `read_euroc_imu_sensor_yaml`, `:381` `read_euroc_dataset_dir` | The workspace also reads Kalibr's files (`crates/io/src/datasets/kalibr.rs`). |
| Kalman filter (single-sensor smoothing) | PRESENT and comparable | WS: `crates/video/src/kalman.rs` (`KalmanFilter`, `ExtendedKalmanFilter`, `DynamicKalmanFilter`); `crates/video/tests/kalman_singular_innovation.rs` | REF: `pipelines/basalt/src/stream.rs` uses a fixed-size state stream, not an EKF surface | Workspace ahead on the general filter. |

## 13. 3D Gaussian splatting

| Capability | Verdict | Workspace pointer | visloc-rs pointer | Notes |
|---|---|---|---|---|
| Gaussian primitives (position, scale, rotation, opacity, SH) | PRESENT and comparable | WS: `crates/rendering/src/gaussian_splatting/types.rs` (`Gaussian`, `SphericalHarmonics`, `GaussianCloud`) | REF: `crates/gsplat-core/src/gaussian.rs`, `crates/gsplat-core/src/splat.rs` (6 in-file tests), `crates/gsplat-core/src/sh.rs` (5 tests) | |
| Forward rasterisation (tiled, tile bounds, alpha blending) | PRESENT and comparable | WS: `crates/rendering/src/gaussian_splatting/rasterize.rs` (`GaussianRasterizer`, `rasterize`); `crates/rendering/tests/tile_cull_matches_alpha_cutoff.rs`, `crates/rendering/tests/render_matches_brute_force.rs` | REF: `crates/gsplat-render/src/renderer.rs:473` `Renderer`, `:871` `render`, `:1109` `render_depth`; `renderer_geo.rs`, `packing.rs`, `uniforms.rs`; 13 in-file tests in `gsplat-render/src/lib.rs` | Both tile-based. |
| CPU forward render | PRESENT and comparable | WS: `crates/rendering/src/gaussian_splatting/rasterize.rs` (`GaussianRasterizer`), the only path | REF: `crates/gsplat-core/src/cpu_render.rs:83` `render`, `:441` `render_f64` | |
| **GPU forward render** | ABSENT | WS: no splat kernel in `crates/hal/src/gpu_kernels`, and nothing in `crates/rendering/src/gaussian_splatting/rasterize.rs` runs on the GPU | REF: `crates/gsplat-render/src/gpu.rs`, `renderer.rs:54` `GpuScene::upload`, `:91` `Renderer::from_gpu_scene`; `crates/gsplat-render/src/sort.rs:79` `RadixSorter` over `wgpu::Device` (`:91`), `renderer_backward.rs:389` lines | **Structural, not a wording issue:** the workspace's splatting is CPU-only; visloc-rs's is a wgpu pipeline with a radix sort and a GPU backward pass. |
| Backward pass / analytic gradients | WEAKER | WS: `crates/rendering/src/gaussian_splatting/rasterize.rs` (`DifferentiableRasterizer`, `backward`, `backward_image`); `crates/rendering/tests/gaussian_backward_fd.rs` | REF: `crates/gsplat-core/src/backward.rs:837` lines, `:561` `render_backward_screen`, `:587` `render_backward`; `crates/gsplat-render/src/renderer_backward.rs:389` lines | **How reduced:** it runs on the CPU only, and the spherical-harmonic bands above 0 have no gradient. visloc-rs has gradients for them and a backward pass on the GPU. |
| Densification | PRESENT and comparable | WS: `crates/rendering/src/gaussian_splatting/optimize.rs` (`DensificationConfig`, `PruningConfig`, `OpacityResetConfig`, `densify`, `prune`, `reset_opacity`) | REF: `crates/gsplat-train/src/densify.rs:23` `DensifyConfig`, `:140` `densify`, `:110` `DensifyReport`, `:219` `reset_opacity`, `:303` `BrushRefineConfig` | |
| Training loop | WEAKER | WS: `crates/rendering/src/gaussian_splatting/optimize.rs` (`GaussianTrainer`, `train_step`, `train`), `crates/rendering/src/gaussian_splatting/train.rs` (`SceneTrainer`, `train_scene`) | REF: `crates/gsplat-train/src/trainer.rs:240` `Trainer`, `:483` `new`, `:796` `step`, `:756` `take_profile`, `:776` `take_densify_report` (1,533 lines) | **How reduced:** it has the usual loss of L1 and SSIM, densification and the opacity reset, but trains on the CPU and learns one colour per splat that does not depend on the view. visloc-rs trains on the GPU with spherical harmonics. |
| PLY I/O for splats | PRESENT and comparable | WS: `crates/rendering/src/gaussian_splatting/io.rs` (`read_ply_gaussian_cloud`, `write_ply_gaussian_cloud`, `parse_ply_gaussian_cloud`, `gaussian_cloud_to_ply_bytes`); `crates/rendering/tests/ply_inria_format.rs` | REF: `crates/gsplat-core/src/ply.rs:335` lines | The workspace also reads and writes `.splat` files (`crates/io/src/splat.rs`). |
| Load a COLMAP reconstruction as a splat scene | PRESENT and comparable | WS: `crates/rendering/src/gaussian_splatting/scene.rs` (`SplatScene`, `from_colmap`); `crates/rendering/tests/splat_from_colmap.rs` (8) | REF: `crates/gsplat-core/src/colmap_scene.rs:55` `load_colmap_scene`, `:69` `scene_from_visual_map`, `:138` `camera_view_from`, `:173` `pinhole_intrinsics`; writer `crates/io/src/colmap/mod.rs:525` `write_colmap_reconstruction_for_3dgs` | Text and binary, eleven camera models. It removes the lens distortion from the images. |
| Train-from-dataset driver (COLMAP / EuRoC / photos) | WEAKER | WS: `crates/rendering/src/gaussian_splatting/train.rs` (`train_scene`), `crates/rendering/examples/splat_from_colmap.rs` | REF: `crates/gsplat-train/src/dataset.rs`, `:euroc.rs:1229` lines, `:photos.rs:594` lines; examples `gsplat_euroc.rs`, `gsplat_photos.rs`, `gsplat_train.rs`, `gsplat_eval.rs` | **How reduced:** it trains from a COLMAP folder. There is no driver for EuRoC and none that starts from a folder of photos. |
| Splat metrics (PSNR/SSIM/LPIPS) | PRESENT and comparable | WS: `crates/eval/src/image.rs` (`psnr`, `ssim`, `ssim_with_gradient`, `ms_ssim`), `crates/rendering/src/gaussian_splatting/train.rs` (`score_views`) | REF: `crates/gsplat-train/src/metrics.rs` | Neither side has LPIPS. |

## 14. Mesh extraction

| Capability | Verdict | Workspace pointer | visloc-rs pointer | Notes |
|---|---|---|---|---|
| TSDF → mesh extraction | PRESENT and comparable | WS: `crates/3d/src/tsdf/mod.rs` (`extract_mesh`, `extract_point_cloud`); GPU `crates/hal/src/gpu_kernels/marching_cubes.rs`, `crates/3d/src/gpu/mesh.rs`; `crates/3d/tests/tsdf_mesh_correctness.rs`, `crates/hal/tests/mesh_gpu_tests.rs` | REF: `crates/gsplat-train/src/mesh.rs:198` `Mesh::extract` | |
| Mesh post-processing (support filter, small-component removal) | PRESENT and comparable | WS: `crates/3d/src/mesh/processing.rs` (`laplacian_smooth`, `taubin_smooth`, `simplify_vertex_clustering`), `crates/core/src/mesh.rs` (`compute_vertex_normals`, `sample_points`); small parts are dropped in `crates/rendering/src/gaussian_splatting/surface.rs` (`mesh_from_splats`) | REF: `crates/gsplat-train/src/mesh.rs:346` `keep_supported`, `:378` `remove_small_components`, `:416` `write_ply` | The workspace smooths and simplifies; it has no filter that keeps only the surface near the points of the map (`keep_supported`). |
| **Poisson surface reconstruction** | PRESENT and comparable | WS: `crates/3d/src/mesh/reconstruction/poisson.rs` (`poisson_reconstruction`) | REF: no Poisson — grep `-i poisson` over `crates/` → **0** | **Workspace ahead.** |
| **Ball-pivoting surface reconstruction** | PRESENT and comparable | WS: `crates/3d/src/mesh/reconstruction/ball_pivoting.rs` (`ball_pivoting`, `ball_pivoting_radii`) | REF: no ball pivoting — grep `-i 'ball_pivot\|pivoting'` over `crates/` → **0** | **Workspace ahead.** |
| Alpha shapes | PRESENT and comparable | WS: `crates/3d/src/mesh/reconstruction/alpha_shapes.rs` (`alpha_shapes`) | REF: no alpha shapes — grep `-i alpha_shape` over `crates/` → **0** | **Workspace ahead.** |
| Mesh extraction from splats (depth render → TSDF → mesh) | PRESENT and comparable | WS: `crates/rendering/src/gaussian_splatting/surface.rs` (`mesh_from_splats`); `crates/rendering/tests/surface_from_splats.rs` (7) | REF: `crates/gsplat-train/src/mesh.rs:494` `extract_from_splat`, `:40` `DepthFrame`, `:455` `MeshOptions`, `:483` `rig_scale` | Both render the depth from the training views, fuse it in a TSDF and take the mesh from it. |
| Mesh file I/O (OBJ/STL/PLY/PCD/glTF) | PRESENT and comparable | WS: `crates/io/src/obj.rs`, `crates/io/src/stl.rs`, `crates/io/src/ply.rs`, `crates/io/src/pcd.rs`, `crates/io/src/gltf_io.rs`, `crates/io/src/mesh.rs` | REF: `crates/gsplat-core/src/ply.rs:335` lines (PLY only, for splats); `crates/gsplat-train/src/mesh.rs:416` `write_ply` | **Workspace ahead** on formats. |

## 15. Global point-cloud registration (workspace-only area)

| Capability | Verdict | Workspace pointer | visloc-rs pointer | Notes |
|---|---|---|---|---|
| FPFH features | PRESENT and comparable | WS: `crates/registration/src/registration/global/fpfh.rs` (`compute_fpfh_features`), 33 bins; `crates/registration/tests/fpfh_matches_open3d.rs`, `crates/registration/tests/fpfh_degenerate.rs` | REF: no FPFH — grep `fpfh\|compute_fpfh_feature\|point_feature_histogram` over `crates/` and `pipelines/` → **0** | **Workspace ahead.** (Recorded here because an earlier audit wrongly reported FPFH absent: it searched for `fn fpfh` instead of `compute_fpfh_features`.) |
| FPFH-based RANSAC global registration | PRESENT and comparable | WS: `crates/registration/src/registration/global/ransac.rs` (`registration_ransac_based_on_feature_matching`, `registration_ransac`); `crates/registration/tests/ransac_level_with_open3d.rs` | REF: 0 | Workspace ahead. |
| Fast global registration (FGR) | PRESENT and comparable | WS: `crates/registration/src/registration/global/ransac.rs` (`registration_fgr_based_on_feature_matching`); `crates/registration/tests/fgr_level_with_open3d.rs` | REF: 0 | Workspace ahead. |
| ICP / multi-scale ICP | PRESENT and comparable | WS: `crates/registration/src/registration/mod.rs` (`registration_icp_point_to_plane`, `registration_multi_scale_icp`, `get_information_matrix_from_point_clouds`, `evaluate_registration`); GPU `crates/hal/src/gpu_kernels/icp.rs` | REF: 0 — visloc-rs is a *pose-estimation* project, not a point-cloud-alignment project | Workspace ahead. |
| Coloured ICP | PRESENT and comparable | WS: `crates/registration/src/registration/colored.rs` (`registration_colored_icp`) | REF: 0 | Workspace ahead. |

## 16. Dataset and file I/O

| Capability | Verdict | Workspace pointer | visloc-rs pointer | Notes |
|---|---|---|---|---|
| **COLMAP sparse model — text** | PRESENT and comparable | WS: `crates/io/src/datasets/colmap.rs` (`read_cameras_text`, `read_images_text`, `read_points3d_text`, and the writers `write_cameras_text`, `write_images_text`, `write_points3d_text`) | REF: `crates/io/src/colmap/mod.rs:148` `read_colmap_text_model`, `:791` `format_cameras_txt`, `:811` `format_images_txt`, `:863` `format_points3d_txt`, `:889`/`:921`/`:942` parsers | |
| **COLMAP sparse model — binary** | PRESENT and comparable | WS: `crates/io/src/datasets/colmap/binary.rs` (`read_cameras_binary`, `read_images_binary`, `read_points3d_binary` and their writers), `crates/io/src/datasets/colmap/model.rs` (`Model`); `crates/io/tests/colmap_binary.rs` (8) | REF: `crates/io/src/colmap/mod.rs:173` `read_colmap_binary_model`, `:1012` `parse_cameras_bin`, `:1050` `parse_images_bin`, `:1107` `parse_points3d_bin`; provider `:75` `from_binary_model_dir`, `:93` `_validated` | The workspace also reads rigs and frames (`crates/io/src/datasets/colmap/rig.rs`). |
| COLMAP 3DGS-export writing (cameras/points for splat training) | WEAKER | WS: `crates/io/src/datasets/colmap/model.rs` (`write_text`, `write_binary`) | REF: `crates/io/src/colmap/mod.rs:231` `write_colmap_text_model_for_3dgs`, `:372` `_binary_model_for_3dgs`, `:525` `write_colmap_reconstruction_for_3dgs`, `:647` `_with_cameras` | **How reduced:** it writes a model folder of the layout that splat trainers read, but nothing turns a reconstruction of cv-sfm into such a model; the user has to fill it. |
| COLMAP map validation for localisation | WEAKER | WS: `crates/io/src/datasets/colmap/model.rs` (`Model`, `check`) | REF: `crates/io/src/colmap/mod.rs:126` `validate_map`, `:130` `validate_for_localization` | **How reduced:** it checks that cameras, images, points, rigs and frames refer to each other correctly, and stops at the first error. visloc-rs returns a report of all errors and also checks the descriptors that localization needs. |
| **KITTI — poses + timestamps** | PRESENT and comparable | WS: `crates/io/src/datasets/kitti.rs` (`read_poses`, `read_times`) | REF: `crates/io/src/kitti.rs:35` `read_kitti_image_sequence_dir`, `:45` `_with_timestamp_file` | |
| KITTI — calibration | PRESENT and comparable | WS: `crates/io/src/datasets/kitti/calibration.rs` (`read_calibration`; see §6) | REF: `crates/io/src/calibration.rs:109`, `:126`, `:171` | |
| KITTI — OXTS / IMU | PRESENT and comparable | WS: `crates/io/src/datasets/kitti/oxts.rs` (`read_oxts`; see §12) | REF: `crates/io/src/kitti_imu.rs:99`, `:148`, `:214` | |
| **EuRoC — ground truth + image index** | PRESENT and comparable | WS: `crates/io/src/datasets/euroc.rs` (`read_groundtruth`, `read_image_index`) | REF: `crates/io/src/euroc.rs:186` `read_euroc_ground_truth_csv`, `:74` `read_euroc_image_manifest`, `:381` `read_euroc_dataset_dir` | |
| EuRoC — IMU + sensor calibration | PRESENT and comparable | WS: `crates/io/src/datasets/euroc.rs` (`read_imu`), `crates/io/src/datasets/euroc/sensor.rs` (`read_camera_sensor`, `read_imu_sensor`; see §12) | REF: `crates/io/src/euroc.rs:127`, `:289`, `:338` | |
| **TUM trajectory format** | PRESENT and comparable | WS: `crates/io/src/datasets/tum.rs` (`read_index`, `read_groundtruth`, `associate`); `crates/io/tests/tum_associate_scaling.rs`, `crates/io/tests/dataset_pose_validation.rs` | REF: parsed in the tracking pipeline, not `io`: `pipelines/tracking/src/trajectory.rs:1054` `from_tum_poses_str` (`:1072`-`:1074` per-field parse), `:74` `to_tum_pose_record`; `crates/io/src/` has no TUM module (grep `-i '\btum\b'` over `crates/` → **0**) | Comparable in scope — a TUM **dataset** reader (image directory + RGB-D + association into the SLAM driver) exists only on the workspace side; the reference parses only the trajectory text. |
| GNSS / GPS sensor log | ABSENT | WS: no hits for `gnss` in `crates/`; only the KITTI OXTS records carry latitude and longitude | REF: `crates/io/src/sensors.rs:20` `read_gnss_measurements_txt`, `:26` `parse_gnss_measurements_txt` | |
| Generic image sequence reading + timestamps | WEAKER | WS: `crates/videoio/src/backends/png_sequence.rs` (`PngSequenceCapture`), `crates/io/src/datasets/tum.rs` (`read_index`), `crates/io/src/datasets/euroc.rs` (`read_image_index`) | REF: `crates/io/src/images.rs:220` `read_common_image_sequence`, `:230` `_with_timestamps`, `:247` `read_timestamp_nanoseconds_txt`, `:308` `_dir`; PGM `:115`, PNG `:194` | **How reduced:** a folder of images opens as a video, in the order of the numbers in the names, but without times. Times come only with the lists of TUM and EuRoC. |
| Descriptor / feature text formats (query features, landmark descriptors, two-view matches) | ABSENT | WS: no reader for these; `crates/features/src/descriptor.rs` is in memory only | REF: `crates/io/src/query_features.rs:21`, `crates/io/src/descriptors.rs:19`, `crates/io/src/two_view_matches.rs:70`/`76` | |
| External deep-feature IO | ABSENT | WS: no reader or writer for features computed by another program | REF: `crates/io/src/external_deep.rs` | |
| PLY / OBJ / STL / PCD / LAS / glTF mesh-cloud IO | PRESENT and comparable | WS: `crates/io/src/ply.rs`, `crates/io/src/obj.rs`, `crates/io/src/stl.rs`, `crates/io/src/pcd.rs`, `crates/io/src/las_io.rs`, `crates/io/src/gltf_io.rs`, `crates/io/src/splat.rs` | REF: not in the `io` crate — `crates/gsplat-core/src/ply.rs:335` only | Workspace ahead on formats. |

---

## Verdict tally

| Verdict | Rows | Before this check |
|---|---|---|
| PRESENT and comparable | **113** | 79 |
| ABSENT | **10** | 62, and 1 in both projects |
| WEAKER | **29** | 11 |
| **Total rows** | **152** | **153** |

One of the 10 ABSENT rows (structured light) is missing in both projects. The
earlier version printed 79 / 57 / 10 = 146, which was a wrong count of its own rows; the last column
is a new count of them. One of them stood twice (splat metrics) and is now one row.

## What visloc-rs has that the workspace lacks

Ordered by how useful it would be to someone who does SLAM, SfM or localization. The first
list has the rows that say ABSENT.

1. **GNSS measurements.** `crates/io/src/sensors.rs` reads a log of them, and
   `pipelines/fusion/` and `pipelines/slam/src/bundle.rs` use them. The workspace has no
   reader and no ready factor for them. `PosePrior` can hold a position, but only for one pose.
2. **Text formats for query features, landmark descriptors and matches**
   (`crates/io/src/query_features.rs`, `descriptors.rs`, `two_view_matches.rs`) and
   **features computed by other programs** (`external_deep.rs`). They let a user bring
   their own features or matches without writing Rust.
3. **Hamming embedding** for retrieval (`vocab_tree/index.rs`), which makes the scores of a
   bag of words sharper.
4. **DPVO**, a learned visual odometry (`crates/vision/src/dpvo/`,
   `crates/dpvo-cuda-runtime/`). It needs a trained network and, for its speed, CUDA.
5. **LSSD patches and the Basalt flow front-end** (`optical_flow/lssd.rs`,
   `optical_flow/config.rs`). Useful mainly for visual-inertial odometry.
6. **Splatting on the GPU** (`crates/gsplat-render/`). It matters for splat training and
   viewing, less for localization.
7. **HOG-like deep feature adapters** (`features/deep.rs`).

The second list has the WEAKER rows that matter most. The tables say what is missing in each.

1. **The SLAM driver**: no saved maps, no sessions. Submaps exist within one run only. With
   an IMU there is no window with marginalisation and no calibration on the way.
2. **Stereo**: tracking from stereo pairs exists but has no measured result on a real
   sequence.
3. **SfM**: one incremental mapper, for one calibrated camera or for several that need no
   calibration. No global or hierarchical mapper.
4. **Bundle adjustment**: no marginalisation, no solver on the GPU.
5. **Loop checks**: no pairwise consistency matrix.
6. **Learned features**: the networks run, but mapper, tracker and localizer do not take
   their output.
7. **Two-view verification**: no watermark check, no pairs with several models, and no
   public correspondence graph.
8. **Camera models**: no public enum, no `FOV`, no double sphere.
9. **SIFT and L2 matching on the GPU**: kernels for a part of it, not connected.
10. **Splat training**: on the CPU, with colours that do not depend on the view.

## Where the workspace is ahead

1. **Camera calibration, end to end.** Planar calibration with three lens models
   (`crates/calib3d/src/calibration.rs`: `calibrate_camera_planar`,
   `calibrate_camera_extended`, `calibrate_camera_fisheye`), several cameras at once
   (`crates/calib3d/src/multi_camera.rs`: `calibrate_cameras`), stereo calibration and
   rectification including fisheye (`crates/calib3d/src/stereo.rs`), hand-eye calibration
   (tests in `crates/calib3d/tests/hand_eye_methods.rs`), chessboards
   (`crates/calib3d/src/chessboard.rs`) and ArUco, ChArUco and AprilTag markers
   (`crates/objdetect/src/`). visloc-rs has **none** of this: `grep -iE
   'zhang|chessboard|calibrate_camera'` over its `crates/` returns 0. It reads calibrations
   from datasets and never computes one.
2. **Point-cloud registration.** FPFH, RANSAC on FPFH, fast global registration,
   point-to-plane, multi-scale and coloured ICP, and graduated non-convexity
   (`crates/registration/src/registration/`), with ICP on the GPU
   (`crates/hal/src/gpu_kernels/icp.rs`). visloc-rs has no FPFH and no ICP.
3. **RGB-D, TSDF and mesh reconstruction.** TSDF with a GPU path
   (`crates/3d/src/tsdf/mod.rs`, `crates/hal/src/gpu_kernels/tsdf.rs`), RGB-D odometry
   (`crates/3d/src/odometry/mod.rs`), RGB-D SLAM (`crates/slam/src/lib.rs`), and Poisson,
   ball pivoting, alpha shapes and marching cubes (`crates/3d/src/mesh/reconstruction/`).
   visloc-rs has one TSDF on the CPU inside its splat trainer, and none of the other
   surface methods.
4. **More detectors.** ORB, AKAZE, BRIEF, GFTT, LBD, FAST, Harris and HOG, against SIFT and
   a corner extractor of the Harris family.
5. **Dense optical flow.** `Farneback` (`crates/video/src/optical_flow.rs`). visloc-rs has
   no dense flow field.
6. **Semi-global stereo matching**, on the CPU and the GPU
   (`crates/calib3d/src/stereo_matching/sgm.rs`). visloc-rs has block matching only.
7. **EPnP and IPPE** (`crates/calib3d/src/pnp.rs`: `estimate_epnp`;
   `crates/calib3d/src/ippe.rs`: `solve_pnp_ippe`). visloc-rs has neither.
8. **Mesh and cloud formats.** PLY, OBJ, STL, PCD, LAS, glTF and `.splat`, against PLY.
9. **A layer over the GPU.** `crates/hal/` with 105 WGSL files, a SIMD fallback on the CPU (`crates/hal/src/cpu/simd.rs`) and a
   runtime that shares devices (`crates/runtime/src/orchestrator.rs`). visloc-rs uses `wgpu`
   directly.
10. **A Python package**, `cv_native` (`crates/python/`), which covers calibration,
    features, stereo, SfM, SLAM, IMU preintegration and more.
11. **Plotting, signal processing and video input** (`crates/plot/`, `crates/signal_proc/`,
    `crates/videoio/`). The reference does not aim at these, so no verdict is meaningful.

**Test density.** The workspace has **4,582** tests and the reference **2,244**. (An earlier
version said 535 for the reference. That left out `pipelines/`, which has 1,709.) In the
areas that both have, the reference is often denser:
`pipelines/slam/tests/bundle_adjustment.rs` has 58 tests against about 36 for bundle
adjustment in the workspace; `pipelines/slam/tests/online_slam.rs` has 134 against 117 in
all of `crates/slam/`; `crates/vision/src/features/sift.rs` has 46 in-file tests against
11 for SIFT in `crates/features/`. Many tests of the workspace are in `crates/hal` (530),
`crates/io` (475) and `crates/imgproc` (415), mostly for things the reference does not have.

## The three most consequential differences

For someone deciding which project to build on, in order of consequence:

**1. The reference has more visual-inertial SLAM.** `cv_slam::Slam` tracks images, RGB-D and
stereo, with or without an IMU, adjusts locally, closes loops with a similarity pose graph and
starts again after a loss. Its results on TUM RGB-D are in
[performance.md](performance.md#slam-on-tum-rgb-d), those with an IMU in the
[design record](superpowers/specs/2027-01-02-slam-imu-design.md). The reference has a port of
Basalt, with a window of frames and marginalisation, and an online driver with sessions. For a
drone that sees no place twice, this can decide.

**2. The reference works on larger and more varied problems.** It has incremental, global and
hierarchical SfM, a map atlas with submaps, marginalisation, and bundle adjustment on the
GPU. The workspace has one incremental mapper with one shared camera, and SLAM maps that live
for one run. The basic numerics are no longer the difference: both eliminate the points with
a Schur complement, factorise by blocks and use analytic derivatives. How far the
workspace's solver scales in comparison has not been measured.

**3. The workspace covers more around the core.** Calibration, markers, point-cloud
registration, RGB-D reconstruction, image processing and a Python package are in one
workspace. A user of visloc-rs needs other tools for these. On the other hand, some newer
parts of the workspace stand alone: learned features, VLAD and global descriptors have tests,
but the mapper, the tracker and the localizer do not use them yet.

The two projects have not been run on the same data. This document compares what the code can
do, not how accurate or fast it is.

## Rows I am unsure about

Flagged rather than presented as fact:

1. **SuperPoint (section 2).** That an export with one row per keypoint loads follows from
   the code of `FeatureDetector`. No SuperPoint network was tried.
2. **Mean pooling, cosine and mutual retrieval (section 1).** They are PRESENT because the
   functions exist, are public and have tests. No application in the workspace uses them,
   except the place-recognition example.
3. **Pose of a camera rig (section 5).** The verdict compares scope. The minimal solvers for
   the motion between two rigs differ, and their success rates were not compared.
4. **Incremental pose graph (section 10).** PRESENT, because the general iSAM2 solver does
   what the reference's special type does. A user has to build the factors.
5. **Bundle adjustment (section 9).** "Reduced scope" is about the architecture. Neither
   accuracy nor speed was compared.
6. **TUM (section 16).** The workspace has a reader for the TUM *dataset*
   (`crates/io/src/datasets/tum.rs`), the reference a parser for the trajectory text in
   another crate (`pipelines/tracking/src/trajectory.rs:1054`). Calling them comparable is
   defensible but arguable.
7. **The reference pointers.** They were not checked again line by line in December 2026.

## How to re-verify a row

Search the workspace for **the concept under several plausible names**: the reference's
symbol, a general English term, and the usual spelling in OpenCV or in papers. One string is
not enough. The FPFH row in section 15 exists because an earlier audit searched for one name
only and reached the wrong conclusion. For a PRESENT row, open the file and read the function;
a name alone does not show that something works. The workspace pointers name functions and
not lines, because line numbers go out of date.
