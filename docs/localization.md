# Visual localization

`cv-localization` answers the question a localization system is judged on: given
a query image, where was it taken? It sits on the existing primitives — ORB/SIFT
detectors, binary matching, PnP + RANSAC, the retrieval index in `cv-features` —
and adds the database, the retrieval-to-pose flow, and the evaluation hook.

## The flow

```
query keypoints + descriptors
        │
        ├─ retrieve candidates         vocabulary + bag of words, or descriptor matches
        ├─ match with their landmarks  ratio test, several views together
        ├─ solve                       PnP + RANSAC
        ├─ match again around the pose landmarks near their projection
        ├─ refine                      robust weights; a landmark of uncertain depth
        │                              counts less
        └─ LocalizationResult          pose, inlier pairs, standard deviations, candidates
```

`Localizer::localize` returns `None` rather than a doubtful pose. At least 12 matches
found in the whole image have to agree, in at least 5 cells of an 8 x 6 grid over the
image, and no other pose may have two thirds as many.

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

For images with known poses, `Triangulation` makes the landmarks: it matches each view
with its neighbours along their epipolar lines, joins the matches to tracks and
triangulates them robustly. In Python this is `cv_native.localization.build_map`, and
`map_from_reconstruction` takes a map of `cv_native.sfm.map_views`, or of `map_photos` if one
camera took the photos:

```python
from cv_native import localization

found = landmark_map.localize(keypoints, descriptors, (width, height), camera_matrix)
if found is not None:
    print(found.pose, len(found.inliers))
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

On TUM RGB-D, December 2026. The map is 120 images of the first half of a sequence at
their true poses, every third image. The queries are 60 images of the second half.

```bash
cargo run --release -p cv-localization --features synthetic --example tum_benchmark -- \
    --db-dir <sequence> --db-frames 120 --query-frames 60 --stride 3 --features 2000 \
    --even-spread            # for ORB; for SIFT: --detector sift
```

Queries of 60 that get a pose, and in brackets those within 5 cm and 5°, 10 cm and 10°,
and 25 cm and 10°; then the wrong ones, which are farther off than that:

| | fr1/desk | fr1/room | fr3/long_office_household |
| --- | --- | --- | --- |
| ORB | 60 (60, 60, 60), 0 wrong | 38 (32, 34, 37), 1 wrong | 34 (30, 34, 34), 0 wrong |
| SIFT | 60 (60, 60, 60), 0 wrong | 38 (33, 37, 38), 0 wrong | 36 (35, 36, 36), 0 wrong |
| COLMAP, SIFT | 60 (60, 60, 60), 0 wrong | 40 (30, 36, 39), 1 wrong | 40 (38, 39, 39), 1 wrong |
| ORB, before December 2026 | 50 (49, 50, 50), 0 wrong | 37 (32, 35, 37), 0 wrong | 34 (31, 33, 34), 0 wrong |

COLMAP is pycolmap 4.2.1 on the same images and poses, with a limit of 30 inliers, run by
us. SIFT on fr1/desk was measured shortly before the last repairs. The median errors are
1.0 to 2.0 cm and 0.4 to 1.3 degrees. With images of fr3/long_office_household against the
map of fr1/room, none of 60 gets a pose.

**What limits it.** On fr1/room some twenty queries show people, a bare cabinet or
overexposed areas, where neither ORB nor SIFT finds a right match. Retrieval is no limit:
a map image near the query is among the first ten for 97 % of the queries. On
fr3/long_office_household COLMAP places four more queries than we do.

**What is still weak.** A query takes 1.4 to 5 s, as without a vocabulary it is matched
with every image of the map. The limit of 5 cells was chosen on these sequences, and no
other data set was used to check it.

## Mapping results

`cv-sfm` builds a map from images with no ground-truth poses. It is scored with

```bash
cargo run --release -p cv-sfm --example tum_sfm -- --dir <sequence> --frames 40 --stride 8
```

on every eighth image of a TUM RGB-D sequence, without its depth. The error is the root
mean square distance of the camera centres after a similarity alignment. The rotation
error is that of the orientations after the best common rotation. December 2026,
Ryzen AI 9 HX 370, 4 threads for each of five runs at a time.

Two kinds of features are compared: the 2000 ORB features of the mapper's defaults, and
SIFT with square-root descriptors and `MapperConfig::for_sift`, which the example uses
unless `--detector orb` is given. The last column is COLMAP (pycolmap 4.2.1, SIFT,
incremental mapper) on the same images, run by us. COLMAP's defaults break fr1/room into
two maps; these are its results when 15 inliers instead of 30 are enough to register a view.

| views | ORB | SIFT | COLMAP |
| --- | ---: | ---: | ---: |
| fr1/xyz, 40, every 8th image | 40, 1.0 cm | 40, 1.0 cm, 0.7° | 40, 1.0 cm |
| fr1/desk, 40, every 8th | 40, 2.0 cm | 40, 2.0 cm, 1.3° | 40, 2.0 cm |
| fr1/desk, 60, every 6th | 60, 1.7 cm | 60, 1.8 cm, 1.3° | 60, 1.8 cm |
| fr1/desk, 40, every 10th | 40, 1.9 cm | 40, 2.0 cm, 1.5° | 40, 1.9 cm |
| fr1/room, 40, every 8th | 40, 5.7 cm | 39, 4.4 cm, 1.6° | 40, **3.4 cm** |
| fr1/room, 60, every 6th | 60, 10.7 cm | 60, **3.1 cm**, 1.7° | 60, 3.3 cm |
| fr1/room, 40, every 10th | 31, 10.8 cm | **28, 3.4 cm**, 2.1° | 23, 5.1 cm |

Results without a COLMAP column (for fr1/room see the next table):

| views | ORB | SIFT |
| --- | ---: | ---: |
| fr1/desk, 35, every 11th | 35, 2.7 cm | 35, 1.9 cm |
| fr1/room, 55, every 7th | 55, 8.4 cm | 55, 6.9 cm |
| fr1/room, 35, every 11th | 21, 5.0 cm | 28, 4.3 cm |
| fr3/long_office_household, 50, every 15th | 50, 1.0 cm | 50, 0.9 cm |

The ORB results on fr1/room at every 6th, 8th and 10th image and on fr1/desk at every 11th
are of the present mapper, the other ORB results of the one before it. A map takes 12 to
63 s with SIFT and 6 or 8 threads for each of three or four runs at a time, on battery.
COLMAP needs 5 to 25 s with 6 threads.

**Over several random seeds.** A single run can be lucky, and the tables above are of single
runs of an earlier mapper. This is the median error of four seeds with SIFT, and the
processor time of a map, before and after the mapper of 27 December 2026. It samples fewer
poses, stops trying seeds earlier, and cuts maps whose two sides contradict each other:

| views | before | now |
| --- | ---: | ---: |
| fr1/room, every 5th image | 3.1 cm, 179 s | 3.0 cm, 83 s |
| fr1/room, 60, every 6th | 5.1 cm, 195 s | 5.0 cm, 114 s |
| fr1/room, every 7th | 5.8 cm, 181 s | 5.7 cm, 101 s |
| fr1/room, 40, every 8th | 5.1 cm, 194 s | 4.3 cm, 54 s |
| fr1/room, every 9th | 4.3 cm, 170 s | 4.8 cm, 89 s |
| fr1/room, 40, every 10th | 5.5 cm, 133 s | 7.3 cm, 70 s |
| fr1/room, every 11th | 7.4 cm, 101 s | 4.8 cm, 59 s |
| fr1/desk, every 14th | 1.6 cm, 110 s | 1.6 cm, 49 s |
| fr1/desk, every 18th | 2.0 cm, 109 s | 2.3 cm, 35 s |
| fr1/desk, every 22nd | 1.2 cm, 50 s | 1.1 cm, 24 s |
| fr3/long_office_household, every 30th | 1.6 cm, 264 s | 1.6 cm, 91 s |

Of 48 maps of fr1/room (8 seeds for each spacing from 6 to 11), 1 is worse than 10 cm where
8 were. COLMAP is still steadier there: 3.6 cm for 40 views with each of three seeds, in
12.5 s of wall time against 22.4 s, matching included.

**Few images for a long way.** The camera of fr1/room turns by 15 to 30 degrees between
images this far apart, and at some of these turns three images in a row have no feature in
common. No mapper can then tell from them alone how the parts lie to each other. The largest
map, and in brackets all views that are in some map of at least three views:

| fr1/room | RETINA | COLMAP |
| --- | ---: | ---: |
| 55, every 7th | **55**, 6.9 cm (55) | 44, 3.6 cm (55) |
| 44, every 9th | **44**, 4.3 cm (44) | 32, 4.1 cm (43) |
| 40, every 10th | **28**, 3.4 cm (37) | 23, 5.1 cm (**40**) |
| 35, every 11th | **28**, 4.3 cm (28) | 20, 4.3 cm (**34**) |
| 33, every 12th | 15, 2.2 cm (**29**) | 15, 2.0 cm (27) |
| 30, every 13th | **14**, 1.9 cm (**27**) | 9, 1.4 cm (25) |
| 30, every 14th | **13**, 3.3 cm (25) | 9, 5.7 cm (**26**) |
| 28, every 15th | **12**, 2.2 cm (**24**) | 8, 2.0 cm (23) |

COLMAP also accepts maps of three views here, and weaker seeds. The numbers are those of its
first random seed. With another one the map at every 9th image has 3.6 cm, that at every 14th
2.0 cm, and the views in brackets differ by one. The separate maps of RETINA are within 0.8 to
2.5 cm of the truth.

**Why SIFT.** The error on fr1/room comes from drift, and what takes it out are a few pairs
of views that see the desk from opposite sides, 2 m apart and turned by up to 149 degrees.
Without these pairs COLMAP ends at 5.5 cm instead of 3.4 (40 views) and at 5.8 instead of
3.3 (60 views). In such a pair ORB finds one to three right matches among some fifteen,
RootSIFT eight to fifteen among some 25. Better positions of the ORB features would not help:
neither weights by pyramid level nor sub-pixel corners changed the error by more than 2 mm.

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
- **A map is judged as well.** If it misses a view, or contradicts more than 15 % of the
  matches, the next seed is tried. Right maps of eight views and more agree with 87 to 94 %, wrong
  ones with less than 80 %.
- **Maps are joined** where a shared view gives the scale, or where the matches of at least
  two pairs of views between them agree on how they lie to each other. That is how 28 views
  of fr1/room at every tenth image come into one map.
- **Maps that meet at a turn** share a view, but hardly a landmark in it, and only the scale
  is open. All landmarks that views of the one map may see of the other vote on it, and the
  best answers are compared once each has been adjusted. A pair of views has two to five right
  matches there, too few to verify it; all pairs together have 25 to 89, and at least 14 more
  than for any other scale. Of 72 maps that were turned to where nothing fits, none led by more
  than 9. This brings fr1/room at every 11th image from 21 to 28 views.
- **Maps that nothing joins are returned** in `Mapping::others`. They used to be dropped.
- **A view that no verified pair links to the map** needs 30 landmarks. One that was placed by
  15 had bent that map by 74 cm.

**What is still weak.** Three views of fr1/room at fast turns are 7 to 13 cm off, with COLMAP
as well. A map can still end at such a turn: with every tenth image twelve views of fr1/room
are missing from the largest map. Nine of them are in a map of their own, 1.4 cm from the
truth. The two cannot be joined: put where the ground truth says, 19 matches agree, and 30 at
a wrong place. With every eighth image the last view is missing. Its pose is found, but only 30
of 81 matches with the view before agree with it. With ORB, fr1/room stays two to three times less accurate than with COLMAP.
The ETH3D numbers in [performance.md](performance.md) are older
than these changes, were made with ORB, and have not been measured again.

## What is proven, and what is not
Proven by the test suite, on a deterministic synthetic scene:

- a clean query localizes to machine precision (translation error ~3e-16 of a
  51.55-unit scene extent) with 75 inliers, and the correct database view ranks
  first among candidates;
- Gaussian pixel noise degrades the result gracefully — sigma = 1 px gives
  0.019% of extent and 0.08 degrees, sigma = 2 px gives 0.057% and 0.16 degrees;
- a query with no overlap returns `None` instead of a wrong pose;
- repeated queries are bit-identical.

Measured on real images: the three TUM sequences above. Not claimed: any result on EuRoC,
KITTI or OpenLORIS, because none has been measured. When one is, it must come with the command, the dataset
revision, the hardware and the raw output — see
[docs/evaluation.md](evaluation.md).

## Status against the reference implementations

Relative to `visloc-rs` (the reference this layer was built to be measured
against), what exists here is the localization capability and its measurement
layer, and an incremental SfM mapper that builds the map from images. What does not exist
yet: a VI-SLAM fusion stack, and a comparison of both programs on the same real data.
