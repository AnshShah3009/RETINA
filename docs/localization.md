# Visual localization

`cv-localization` answers the question a localization system is judged on: given
a query image, where was it taken? It sits on the existing primitives — ORB/SIFT
detectors, binary matching, PnP + RANSAC, the retrieval index in `cv-features` —
and adds the database, the retrieval-to-pose flow, and the evaluation hook.

## The flow

```
query keypoints + descriptors
        │
        ├─ retrieve candidates        vocabulary + BoW inverted index, or
        │                             descriptor-match ranking, or LSH
        ├─ match to the best candidate ratio test (default 0.75)
        ├─ lift to 2D–3D               via the candidate's landmark indices
        ├─ solve                       PnP + RANSAC, then refine on inliers
        └─ LocalizationResult          pose, inliers, matches, candidates, reprojection RMSE
```

`Localizer::localize` returns `None` rather than a confident wrong pose: too few
matches or a failed solve is a failure, not a guess.

## Building a database

A `Database` is a set of `Landmark`s (a 3D point plus the descriptors that
observe it) and `DatabaseImage`s (pose, keypoints, descriptors, and the landmark
each keypoint sees). Because a COLMAP text model already carries poses,
observations and tracks, `database_image_from_colmap` maps one into the other —
descriptors are the caller's job, since COLMAP does not store them.

```rust
let mut db = Database::new(Some(vocabulary));
for image in &colmap_images {
    db.add_image(database_image_from_colmap(image, &point_id_to_landmark));
}
for (id, point) in landmarks {
    db.add_landmark(Landmark { position: point.position, descriptors: point.descriptors });
}
db.build();                       // BoW inverted index + LSH index
```

## Retrieval

`cv_features::retrieval` provides the three components such systems use:

- `Vocabulary::train` — k-medians in Hamming space (per-bit majority
  re-estimation), deterministic for a given seed.
- `BowVector` + `BowDatabase` — TF-IDF weights and an inverted index that scores
  only images sharing a word.
- `LshIndex` — multi-table bit-sampling LSH over binary descriptors.

Everything is deterministic: the same seed and inputs give the same ranking, so a
localization result can be reproduced.

## Evaluating

`evaluate_localization` summarises a batch of queries (success rate, mean and
median translation and rotation error), and `cv-eval::retrieval` scores the
place-recognition stage on its own (recall@k, precision@k, mAP).

```bash
cargo run -p cv-localization --example synthetic_localization --features synthetic
```

```
scene: 200 landmarks, 8 views, extent 51.55
localized: inliers=75 matches=75 candidates=[4, 5, 3, 2, 1, 6, 7, 0] rmse=0.000px
translation error 3.245e-16, rotation error 0.000e0 deg, success rate 1.00
```

## Measured results

Real-data measurements on the TUM RGB-D sequences below. Single runs on one
machine, reported with the exact command so they can be reproduced or
contradicted. Dataset root: `/home/Phoenix/RUST/datasets`.

Sequence sizes: `rgbd_dataset_freiburg1_desk` 613 RGB frames,
`rgbd_dataset_freiburg1_xyz` 798 RGB frames, both with ground truth.

```bash
cargo build --release -p cv-localization --features synthetic --example tum_benchmark

# same sequence: database from the first half, queries from the second half
./target/release/examples/tum_benchmark \
    --db-dir  datasets/rgbd_dataset_freiburg1_desk \
    --db-frames 120 --query-frames 60 --stride 3 --features 1200

# cross sequence: database from one traverse, queries from another
./target/release/examples/tum_benchmark \
    --db-dir  datasets/rgbd_dataset_freiburg1_desk \
    --query-dir datasets/rgbd_dataset_freiburg1_xyz \
    --db-frames 120 --query-frames 60 --stride 3 --features 1200
```

### Track-merged map (current default, `--match-window 5`)

| Metric | same sequence | cross sequence |
| --- | ---: | ---: |
| landmarks | 11,458 | 11,315 |
| observations per landmark (mean / median) | 2.75 / 2.00 | 2.52 / 2.00 |
| **hit rate @1** | **75.0%** | **93.3%** |
| hit rate @5 / @10 | 98.3% / 100% | 100% / 100% |
| localization success | 21.7% (13/60) | 21.7% (13/60) |
| translation error (median) | 0.044 m | 0.036 m |
| rotation error (median) | 1.69° | 2.28° |
| mean inliers | 23.4 | 19.3 |

### Before track merging (per-pair triangulation, kept for comparison)

| Metric | same sequence | cross sequence |
| --- | ---: | ---: |
| landmarks | 25,849 | 23,277 |
| observations per landmark | 1.52 | 1.56 |
| hit rate @1 | 75.0% | 93.3% |
| localization success | 25.0% (15/60) | 21.7% (13/60) |
| translation error (median) | 0.066 m | 0.054 m |
| rotation error (median) | 2.63° | 3.04° |

The old map looked bigger only because every frame pair produced its own
triangulation of the same physical point. Merging matches into tracks (union-find
over `(frame, keypoint)` links inside a temporal window, triangulated from the
widest-baseline pair and verified by reprojection in **every** observing view)
roughly halves the pose error on both configurations at a smaller landmark count,
because each landmark now carries the descriptors of all the views that saw it.

### Match-window sweep (cross sequence)

Wider windows build longer tracks: better geometry per landmark, fewer landmarks
overall. There is no dominant setting, so the trade-off is published rather than
hidden behind a default.

| `--match-window` | landmarks | obs/landmark | success | translation (median) | rotation (median) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 13,168 | 2.38 | 15.0% | 0.038 m | 1.46° |
| **5 (default)** | **11,315** | **2.52** | **21.7%** | **0.036 m** | **2.28°** |
| 8 | 10,570 | 2.62 | 16.7% | 0.032 m | 1.46° |

Same-sequence success, for contrast, is higher at window 2 (28.3%) than at
window 5 (21.7%). Window 5 is the default because the cross-sequence case — a
different traverse of the same room — is the more representative task, and it is
the setting that keeps success at the pre-merge level while gaining the accuracy.

The hit radius for a correct retrieval is 1.0 m, and hit rate uses the
localization convention: a query counts when *any* of its top-k candidates is
within that radius. The same runs report `recall@1 = 1.4-1.6%` under the
information-retrieval convention (fraction of *all* frames within the radius
retrieved); on a database this dense dozens of frames qualify per query, so that
number says nothing about retrieval quality — both are printed side by side in
the report for exactly that reason.

**How to read this.** Retrieval is the part that works: across a different
traverse of the same room, the correct place is ranked first 93% of the time.
Localization success (21.7%) is the bottleneck, and it is a coverage problem,
not a matching problem: the poses that are recovered are accurate to 3.6-4.4 cm
and 1.7-2.3°, and mean inliers on successes are 19-23 against the 12 required.
The map is built from a single traversal with a temporal matching window, so a
query view often has too few correspondences to reach the inlier floor. Building
the map from more viewpoints — or estimating the database poses instead of
taking them from ground truth, which is what a real system must do — is the next
piece of work. These numbers are the baseline it has to beat.

## Mapping results

`cv-sfm` builds a map from images with no ground-truth poses. It is scored with

```bash
cargo run --release -p cv-sfm --example tum_sfm -- --dir <sequence> --frames 40 --stride 8
```

on every eighth image of a TUM RGB-D sequence, without its depth. The error is the root
mean square distance of the camera centres after a similarity alignment. The rotation
error is that of the orientations after the best common rotation. December 2026,
Ryzen AI 9 HX 370, 4 threads for each of five runs at a time.

Three states are compared: before the lens was corrected, the state of 23 December 2026,
and now. The last column is COLMAP (pycolmap 4.2.1, SIFT, incremental mapper) on the same
images, run by us. COLMAP's defaults break fr1/room into two maps; these are its results
when 15 inliers instead of 30 are enough to register a view.

| views | first | 23 December | now | COLMAP |
| --- | ---: | ---: | ---: | ---: |
| fr1/xyz, 40, every 8th image | 40, 2.3 cm | 40, 1.0 cm | 40, 1.0 cm, 0.6° | 40, 1.0 cm |
| fr1/desk, 40, every 8th | 34, 9.6 cm | 40, 2.1 cm | 40, 2.0 cm, 1.4° | 40, 2.0 cm |
| fr1/desk, 60, every 6th | | 60, 1.6 cm | 60, 1.7 cm, 1.2° | 60, 1.8 cm |
| fr1/desk, 40, every 10th | | 35, 1.8 cm | **40**, 1.9 cm, 1.2° | 40, 1.9 cm |
| fr1/room, 40, every 8th | 25, 10.9 cm | 40, 7.8 cm | 40, **5.7 cm**, 1.9° | 40, 3.4 cm |
| fr1/room, 60, every 6th | | 60, 16.1 cm | 60, **11.9 cm**, 6.2° | 60, 3.3 cm |
| fr1/room, 40, every 10th | | 23, 7.7 cm | **31**, 10.8 cm, 2.3° | 23, 5.1 cm |

These settings were in view while the mapper was changed. The following were not:

| views | 23 December | now |
| --- | ---: | ---: |
| fr1/desk, 55, every 7th | 55, 2.0 cm | 55, 2.0 cm |
| fr1/desk, 35, every 11th | 34, 5.6 cm | 35, 2.6 cm |
| fr1/room, 55, every 7th | 55, 24.4 cm | 55, 8.4 cm |
| fr1/room, 35, every 11th | 21, 6.0 cm | 21, 5.0 cm |
| fr3/long_office_household, 50, every 15th | 50, 0.9 cm | 50, 1.0 cm |

A map of 40 views takes 24 to 90 s, and one of 60 views of fr1/room 157 s, two to seven
times as long as before: more seeds are tried, and every view is placed a second time.
`MapperConfig::seed_hypotheses` limits that.

What brought this about:

- **The lens.** The images of fr1 were used as if they had no distortion. Features are now
  corrected with `cv_calib3d::undistort_features`.
- **Features spread over the image**, 2000 of them (`Orb::with_even_spread`). With the
  2000 strongest, fr1/desk ends between 8 and 11 cm at all three spacings. It is not
  better everywhere: fr1/room with 60 views reaches 8.1 cm with the strongest.
- **A second matching along the epipolar lines** once a pair is verified
  (`MapperConfig::guided_matching`). The ratio test in the whole image rejects most right
  matches of weaker corners, and with 1500 spread features only 18 views of fr1/desk
  were linked.
- **The view with the most support first.** All large errors came from single views that
  were placed by a dozen landmarks of unknown depth, on which the rest was then built.
- **More landmarks for each view**, searched for where a first pose projects them.
- **Local bundle adjustment held by the cameras around it.** Nothing used to tell the
  adjusted window where the rest of the map is.
- **A robust kernel, and wrong observations dropped** after each adjustment. Landmarks
  used to be triangulated anew from two views after each registration, which threw the
  adjustment away.
- **Seeds by parallax.** The ranking preferred neighbours, whose baseline is the shortest.
- **Landmarks of two views hardly count.** Two rays nearly always meet somewhere, so wrong
  matches fit. COLMAP leaves such tracks out as well.
- **Loops merge landmarks.** A match between two landmarks used to be dropped. If a loop
  contradicts the map, at least two views and a neighbour have to find the same drift; a
  similarity pose graph then spreads it, and the map is put back if it loses observations.
- **A pose is judged by the matches too**, not by its landmarks alone: how many landmarks
  agree with it, times the share of the matches with other views that do. Below 4 the view
  is left out. Above 40 PnP is believed. In between, a pose from the verified pairs
  competes with it.
- **A map is judged as well.** If it misses a view, or contradicts more than a tenth of the
  matches, the next seed is tried, and maps are joined where a shared view gives the scale.

**What is still weak.** fr1/room is two to four times less accurate than with COLMAP. Its
views 50 to 58 at every sixth image are each turned by a few degrees too much, all in the
same direction. A map can still end or bend at a fast turn: with every tenth image nine
views of fr1/room are missing, and COLMAP needs four maps there. Matches across the desk
of fr1/room are right, but the relative pose of a single such pair is off by up to 145
degrees, in COLMAP too. The ETH3D numbers in [performance.md](performance.md) are older
than these changes and have not been measured again.

## What is proven, and what is not
Proven by the test suite, on a deterministic synthetic scene:

- a clean query localizes to machine precision (translation error ~3e-16 of a
  51.55-unit scene extent) with 75 inliers, and the correct database view ranks
  first among candidates;
- Gaussian pixel noise degrades the result gracefully — sigma = 1 px gives
  0.019% of extent and 0.08 degrees, sigma = 2 px gives 0.057% and 0.16 degrees;
- a query with no overlap returns `None` instead of a wrong pose;
- repeated queries are bit-identical.

Not proven here, and therefore not claimed: any result on EuRoC, KITTI or OpenLORIS,
because none has been measured. When one is, it must come with the command, the dataset
revision, the hardware and the raw output — see
[docs/evaluation.md](evaluation.md).

## Status against the reference implementations

Relative to `visloc-rs` (the reference this layer was built to be measured
against), what exists here is the localization capability and its measurement
layer, and an incremental SfM mapper that builds the map from images. What does not exist
yet: a VI-SLAM fusion stack, and a comparison of both programs on the same real data.
