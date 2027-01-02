# SLAM with an IMU: decision record

Status: accepted (2027-01-02). Maintainer delegated the decision.

## Question

`cv-optimize` can preintegrate an IMU and estimate the scale, gravity, speeds and biases from
given poses. How does `cv-slam` use this, so that a single camera gives a map in metres and a
moment without a view does not end the tracking?

## Decision summary

1. **The IMU is optional and sits beside the camera.** `Slam::set_imu` gives the mounting and
   the noise, `Slam::feed_imu` the readings before each frame. Without these calls nothing
   changes, and the results are the same as before.
2. **The images start the map, the IMU joins later.** The map of a single camera begins with
   an unknown unit. After two seconds of motion (one with depth) `initialize_imu` runs over the
   keyframes, and the map is scaled to metres once the scale is known to 5 %.
3. **The estimate is repeated** after 5, 7, 10, 15 and 20 more seconds. The first one has to
   come early and is rough; without repeats the scale of TUM-VI room3 was 4.6 % off after 35 s,
   with them 0.6 %.
4. **A filter with 15 states from frame to frame** (pose, velocity, two biases). It predicts
   the pose with its uncertainty. The prediction is the prior of the pose from the map, and
   replaces RANSAC when enough matches agree with it. Without a view it goes on for at most
   two seconds.
5. **Consecutive keyframes are tied in the local bundle adjustment** by what was measured
   between them, with the random walk of the biases. Speeds and biases are eliminated along
   their chain before the poses are solved, so that they cost little.
6. **Velocity and gravity are stored with each keyframe, along the axes of its camera.** A loop
   that turns, moves or scales a part of the map leaves them right, and the loop closer needs
   to know nothing of the IMU. It only keeps the scale, by the lengths of the steps between
   keyframes.

## Why not otherwise

- **Starting with the IMU and the images together** would give metres from the first frame, but
  needs motion at once and fails on a camera that lies still at the start. The start from
  images exists, and is tested.
- **A window of frames that is optimized together, with the older ones marginalized** (Basalt,
  VINS-Mono) may be more accurate when nothing is seen twice; this was not measured. It would be a second tracker beside
  the one that the package has. The filter reuses the map, the matching and the loop closer.
- **Adjusting all keyframes after each estimate** made single frames take 7 to 10 seconds. The
  usual window gives the same accuracy.

## Two things that decide the scale

- The positions of the keyframes have noise, and noise looks like motion. If it is assumed too
  small, the map comes out too small. It is taken as 0.2 % of the distance to the scene.
- Two poses of an estimate must be at least 0.2 s apart. When every image became a keyframe,
  the scale was 10 % off.

## Measured

TUM-VI, `room1` and `room3`, camera 1 with its fisheye lens, 512 × 512. Root mean square
distance from the ground truth after a rigid alignment, in which the scale counts. Without the
IMU the scale is unknown, and was fitted to the ground truth. Poses are those after the whole
sequence.

| Images | With the IMU | Scale error | Images alone, scale fitted |
|---|---|---|---|
| room1, all 2,483 | 0.8 cm | 0.4 % | 7.7 cm |
| room3, all 2,564 | 1.6 cm | 0.8 % | 4.1 cm |
| room1, first 1,000, half a second black in every ten | 0.8 cm | 0.6 % | 5.2 cm |
| room3, first 1,000, half a second black in every ten | 1.8 cm | 1.2 % | 3.9 cm |
| room1, every second image, 500 | 0.7 cm | 0.1 % | 5.2 cm |
| room3, every second image, 500 | 1.3 cm | 0.5 % | 3.8 cm |

The unit was the metre 1.6 to 2.3 s after the first pose. The black images were bridged in both
columns: without an IMU the tracker finds its place in the map again. What the IMU adds there
is a pose during the gap.

To repeat: `cargo run --release -p cv-slam --example euroc_slam -- <sequence> --camera 1`, with
`--no-imu`, `--black 190` and `--every 2`.

## Limits

- The time offset between camera and IMU is not estimated. It has to be known, and taken off
  the time stamps.
- The mounting (`body_from_camera`) is not refined.
- Stereo images have to be rectified, as without an IMU.
- A single camera that moves at constant speed, or only turns, does not get the metre: the
  accelerometer then tells nothing about the scale.
