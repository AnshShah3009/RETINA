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
3. **The estimate is repeated until it is sure**, over all motion so far: after 5, 7, 10, 15,
   20, 30, 40, 60 and 80 seconds, until the standard deviation of the scale is below 0.7 %. The
   first one has to come early and is rough. Fast motion is sure after about 15 s, the slow
   flight of EuRoC V1_01 after 60 s.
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

## What decides the scale

- The positions of the keyframes have noise, and noise looks like motion. If it is assumed too
  small, the map comes out too small. It is taken as 0.2 % of the distance to the scene.
- Two poses of an estimate must be at least 0.2 s apart. When every image became a keyframe,
  the scale was 10 % off.
- The estimate takes the IMU as ten times noisier than its data sheet says. A real sensor has
  errors that are not noise, and they count when seconds are added up. Fifteen settings were
  compared with the ground truth at every 2.5 s of five recordings. With the noise of the data
  sheet the scale was wrong by 9 of its own standard deviations, with ten times as much by 2.5,
  and only then can "until it is sure" work. In V1_01 the error before 22 s fell from 5.3 to
  2.3 %; elsewhere little changed.
- How far the accelerometer bias may be from zero made no difference (0.1 to 0.6 m/s²).

Estimating for 20 s and with the noise of the data sheet, as in the first version, left V1_01
with a scale error of 3.8 % and 7.5 cm.

## Measured

Root mean square distance from the ground truth after a rigid alignment, in which the scale
counts. Without the IMU the scale is unknown, and was fitted to the ground truth. Poses are
those after the whole sequence. One camera each: the left one of EuRoC (752 × 480), and camera 1
of TUM-VI with its fisheye lens (512 × 512).

| Images | With the IMU | Scale error | Images alone, scale fitted |
|---|---|---|---|
| EuRoC V1_01, all 2,912 | 2.6 cm | 1.2 % | 5.1 cm |
| EuRoC V1_02, all 1,710 | 1.1 cm | 0.3 % | 6.2 cm |
| EuRoC V1_03, all 2,149 | 2.0 cm | 0.8 % | 6.3 cm |
| TUM-VI room1, all 2,483 | 0.7 cm | 0.2 % | 7.7 cm |
| TUM-VI room3, all 2,564 | 1.5 cm | 0.7 % | 4.1 cm |
| room1, first 1,000, half a second black in every ten | 0.6 cm | 0.3 % | 5.2 cm |
| room3, first 1,000, half a second black in every ten | 1.9 cm | 0.9 % | 3.9 cm |
| room1, every second image, 500 | 0.6 cm | 0.3 % | 5.2 cm |
| room3, every second image, 500 | 1.7 cm | 1.4 % | 3.8 cm |

The constants were chosen on these recordings, so others may come out worse.

V1_01 is scored with the ground truth that OpenVINS publishes, because the orientation in the
original one is wrong ([their notes](https://docs.openvins.com/gs-datasets.html)). With the
original, which the example uses, it is 4.0 cm with the IMU.

The unit was the metre 1.6 to 3.5 s after the first pose. The black images were bridged in both
columns: without an IMU the tracker finds its place in the map again. What the IMU adds there
is a pose during the gap.

To repeat: `cargo run --release -p cv-slam --example euroc_slam -- <sequence>`, for TUM-VI with
`--camera 1`, and with `--no-imu`, `--black 190` and `--every 2`.

## Limits

- The time offset between camera and IMU is not estimated. It has to be known, and taken off
  the time stamps.
- The mounting (`body_from_camera`) is not refined.
- Stereo images have to be rectified, as without an IMU.
- A single camera that moves at constant speed, or only turns, does not get the metre: the
  accelerometer then tells nothing about the scale.
