//! A camera that comes back to where it started has drifted, and maps the
//! place a second time. Closing the loop has to notice that, spread the drift
//! over the keyframes in between, and join the two copies.
//!
//! * Live: rendered frames through [`Slam`], with and without loop closure.
//! * On a map made by hand, whose drift is known exactly, including the drift
//!   in scale that only a monocular map has.

mod common;

use common::{Aabb, H, W, camera_pose, intrinsics, render, tracker};
use cv_core::storage::Storage;
use cv_core::{CpuTensor, Descriptor, Descriptors, KeyPoint, KeyPoints, Pose, TypedPose};
use cv_eval::{Alignment, Trajectory};
use cv_features::retrieval::Vocabulary;
use cv_slam::{KeyFrame, LoopCloser, LoopClosure, MapPoint, Slam, WorldMap};
use nalgebra::{Isometry3, Point3, Similarity3, Translation3, UnitQuaternion, Vector3};
use std::f64::consts::TAU;
use std::sync::{Arc, RwLock};

/// Root mean square error of the camera centres (camera to world poses).
fn error(poses: &[Pose], truth: &[Pose], align: Alignment) -> f64 {
    assert_eq!(poses.len(), truth.len());
    Trajectory::from_poses(poses)
        .ate(&Trajectory::from_poses(truth), align)
        .rmse
}

fn keyframe_poses(map: &WorldMap) -> Vec<Pose> {
    map.keyframes
        .iter()
        .map(|kf| {
            let p = &kf.read().unwrap().pose;
            Pose::new(p.rotation.cast(), p.position.coords.cast())
        })
        .collect()
}

/// Every link between a point and a keyframe exists on both sides, once, and
/// indices are what they say. (An RGB-D map keeps points that lost their only
/// observation to the outlier test of the bundle adjustment.)
fn assert_consistent(map: &WorldMap) {
    let mut links = 0;
    for (i, p) in map.points.iter().enumerate() {
        let p = p.read().unwrap();
        assert_eq!(p.id, i as u64);
        let mut by: Vec<u64> = p.observations.iter().map(|o| o.0).collect();
        by.sort_unstable();
        by.dedup();
        assert_eq!(by.len(), p.observations.len(), "point {i} seen twice");
        for &(kf, feature) in &p.observations {
            let kf = map.keyframes[kf as usize].read().unwrap();
            assert_eq!(kf.map_points[feature], Some(i as u64));
        }
        links += p.observations.len();
    }
    let slots: usize = map
        .keyframes
        .iter()
        .map(|kf| kf.read().unwrap().map_points.iter().flatten().count())
        .sum();
    assert_eq!(links, slots, "a keyframe refers to a point that forgot it");
}

// ---------------------------------------------------------------- live SLAM

struct Sequence {
    frames: Vec<(image::GrayImage, Vec<f32>)>,
    /// Camera to world, the first camera at the origin.
    truth: Vec<Pose>,
}

fn sequence(scene: &[Aabb], path: impl Fn(usize) -> Pose, n: usize) -> Sequence {
    let poses: Vec<Pose> = (0..n).map(path).collect();
    let first = poses[0].inverse();
    let mut frames = Vec::with_capacity(n);
    // Rendering takes longer than tracking.
    for part in poses.chunks(4) {
        std::thread::scope(|s| {
            let running: Vec<_> = part
                .iter()
                .map(|pose| s.spawn(move || render(scene, pose)))
                .collect();
            for r in running {
                let (img, depth) = r.join().unwrap();
                let depth: &CpuTensor<f32> = &depth;
                let (h, w) = img.shape.hw();
                let img = img.storage.as_slice().unwrap().to_vec();
                let img = image::GrayImage::from_raw(w as u32, h as u32, img).unwrap();
                frames.push((img, depth.storage.as_slice().unwrap().to_vec()));
            }
        });
    }
    Sequence {
        frames,
        truth: poses.iter().map(|p| p.compose(&first).inverse()).collect(),
    }
}

struct Run {
    slam: Slam,
    /// The frame each keyframe was made from.
    keyframe_of: Vec<usize>,
    /// The returned poses, camera to world.
    poses: Vec<Option<Pose>>,
    /// The part of the map each frame was in when it was tracked.
    parts_then: Vec<Option<usize>>,
    /// Frame at which each loop was closed.
    closed_at: Vec<usize>,
}

impl Run {
    fn new(seq: &Sequence, with_depth: bool, close_loops: bool) -> Self {
        let mut slam = Slam::new(tracker().group, intrinsics());
        if !close_loops {
            // What `Slam` did before it had a loop closer.
            slam.loop_closer = None;
            slam.tracker.track_local_map = false;
        }
        let mut run = Run {
            slam,
            keyframe_of: Vec::new(),
            poses: Vec::new(),
            parts_then: Vec::new(),
            closed_at: Vec::new(),
        };
        for (i, (img, depth)) in seq.frames.iter().enumerate() {
            let tracked = if with_depth {
                run.slam.process_image_with_depth(img, depth)
            } else {
                run.slam.process_image(img)
            };
            // The monocular reference frame becomes keyframe 0 later on.
            let known = run.keyframe_of.len();
            for k in known..run.slam.map.keyframes.len() {
                let reference = k == 0 && !with_depth;
                run.keyframe_of.push(if reference { 0 } else { i });
            }
            if let Ok((_, points)) = &tracked {
                assert!(points.iter().all(|p| *p < run.slam.map.points.len()));
            }
            let place = run.slam.trajectory().pop().flatten();
            run.parts_then.push(place.map(|p| p.part));
            run.poses.push(tracked.ok().map(|(p, _)| p.inverse()));
            let closed = run.closures().len();
            run.closed_at.resize(closed, i);
        }
        assert_consistent(&run.slam.map);
        run
    }

    fn closures(&self) -> &[LoopClosure] {
        self.slam
            .loop_closer
            .as_ref()
            .map_or(&[], |c| c.closures.as_slice())
    }

    fn keyframe_error(&self, seq: &Sequence, align: Alignment) -> f64 {
        let truth: Vec<Pose> = self.keyframe_of.iter().map(|&i| seq.truth[i]).collect();
        error(&keyframe_poses(&self.slam.map), &truth, align)
    }
}

fn boxes(scene: &[([f64; 3], [f64; 3])]) -> Vec<Aabb> {
    scene
        .iter()
        .zip(1..)
        .map(|((min, max), seed)| Aabb {
            min: Vector3::from(*min),
            max: Vector3::from(*max),
            seed,
        })
        .collect()
}

/// A square room with five boxes near the walls, all of different textures.
fn room() -> Vec<Aabb> {
    boxes(&[
        ([-4.0, -2.0, 4.0], [4.0, 1.5, 4.3]),
        ([-4.0, -2.0, -4.3], [4.0, 1.5, -4.0]),
        ([4.0, -2.0, -4.0], [4.3, 1.5, 4.0]),
        ([-4.3, -2.0, -4.0], [-4.0, 1.5, 4.0]),
        ([-4.0, 1.2, -4.0], [4.0, 1.5, 4.0]),
        ([-1.5, -0.8, 3.0], [-0.5, 0.6, 3.6]),
        ([2.8, -0.5, -1.0], [3.4, 0.9, 0.2]),
        ([0.4, -1.0, -3.5], [1.6, 0.4, -3.0]),
        ([-3.6, -0.6, 0.5], [-3.0, 0.8, 1.7]),
        ([2.0, -1.2, 2.6], [2.8, 0.0, 3.3]),
    ])
}

/// An RGB-D camera walks round the room looking outwards. Its depth is wrong
/// by up to 15% from one side of the image to the other, as after a poor
/// calibration, and that is what makes it drift.
#[test]
fn a_loop_in_a_room_takes_out_the_drift_of_an_rgbd_camera() {
    const LAP: usize = 90;
    let radius = 1.5;
    let on_circle = |i: usize| {
        let a = TAU * i as f64 / LAP as f64;
        let c = Vector3::new(radius * a.sin(), 0.05 * (3.0 * a).sin(), radius * a.cos());
        camera_pose(c, a, 0.0)
    };
    let mut seq = sequence(&room(), on_circle, LAP + 10);
    for (_, depth) in &mut seq.frames {
        for (i, z) in depth.iter_mut().enumerate() {
            *z *= 1.0 + 0.3 * ((i % W) as f32 / W as f32 - 0.5);
        }
    }

    let open = Run::new(&seq, true, false);
    let closed = Run::new(&seq, true, true);
    assert!(closed.poses.iter().all(Option::is_some), "lost");

    // It takes the whole lap to see the first wall again, and that is the only
    // time the camera is somewhere it has been before.
    assert_eq!(closed.closures().len(), 1, "{:?}", closed.closures());
    let found = &closed.closures()[0];
    assert!((LAP - 5..=LAP).contains(&closed.closed_at[0]));
    assert!(found.matched <= 1 && found.merged_points > 50, "{found:?}");
    assert_eq!(found.correction.scaling(), 1.0, "depth is metric");

    // 0.64 m and 0.37 m when this was written, on a lap of 9.4 m. The rest is
    // the bent depth itself, which the loop does not show.
    let before = open.keyframe_error(&seq, Alignment::None);
    let after = closed.keyframe_error(&seq, Alignment::None);
    assert!(before > 0.5, "no drift to correct: {before} m");
    assert!(
        after < 0.65 * before,
        "keyframes {before} m off, after closing {after} m"
    );

    // The frame that closed the loop reports the corrected pose, and the frames
    // after it go on from there. Later the bent depth leads them away again.
    for i in closed.closed_at[0]..LAP + 4 {
        let off = |run: &Run| {
            let p = run.poses[i].expect("tracked").translation;
            (p - seq.truth[i].translation).norm()
        };
        assert!(off(&closed) < 0.25 * off(&open), "frame {i}");
    }

    // The frames from before that were returned with the drift; the trajectory
    // has every one of them corrected along with its keyframe.
    let trajectory = closed.slam.trajectory();
    assert_eq!(trajectory.len(), seq.truth.len());
    let last: Vec<Pose> = trajectory
        .into_iter()
        .map(|p| p.expect("tracked").world_to_camera.inverse())
        .collect();
    let live: Vec<Pose> = closed.poses.iter().map(|p| p.expect("tracked")).collect();
    let returned = error(&live, &seq.truth, Alignment::None);
    let corrected = error(&last, &seq.truth, Alignment::None);
    assert!(
        corrected < 0.75 * returned,
        "{returned} m, corrected {corrected} m"
    );
    assert!(
        (corrected - after).abs() < 0.2 * after,
        "{corrected} m, keyframes {after} m"
    );
}

/// A frame without a pose has its place in the trajectory all the same, and a
/// map that is gone takes its frames along.
#[test]
fn the_trajectory_has_one_entry_per_frame() {
    let still = |i: usize| camera_pose(Vector3::new(0.01 * i as f64, 0.0, 0.0), 0.0, 0.0);
    let seq = sequence(&room(), still, 4);
    let mut slam = Run::new(&seq, true, true).slam;
    let blank = image::GrayImage::new(W as u32, H as u32);
    assert!(slam.process_image(&blank).is_err());
    let poses = slam.trajectory();
    assert_eq!(poses.len(), 5);
    assert!(poses[..4].iter().all(Option::is_some) && poses[4].is_none());
    slam.map = WorldMap::default();
    assert!(slam.trajectory().iter().all(Option::is_none));
}

/// A monocular camera goes round a circle in front of a wall, facing it. The
/// length of its unit drifts, so the loop has to be closed by a similarity.
#[test]
fn a_loop_along_a_wall_takes_out_the_drift_of_a_monocular_camera() {
    const LAP: usize = 180;
    let radius = 2.5;
    let mut scene = vec![([-5.5, -5.5, 2.5], [5.5, 5.5, 2.8])];
    for i in 0..12 {
        let a = TAU * (i as f64 + 0.3) / 12.0;
        let (x, y, front) = (
            radius * a.sin(),
            radius * a.cos(),
            2.2 - 0.1 * (i % 4) as f64,
        );
        scene.push(([x - 0.35, y - 0.3, front], [x + 0.35, y + 0.3, 2.5]));
    }
    let facing = |i: usize| {
        let a = TAU * i as f64 / LAP as f64;
        let c = Vector3::new(radius * a.sin(), radius * a.cos(), 0.1 * (2.0 * a).sin());
        camera_pose(c, 0.05 * a.sin(), 0.0)
    };
    let seq = sequence(&boxes(&scene), facing, LAP + 10);
    let open = Run::new(&seq, false, false);
    let closed = Run::new(&seq, false, true);
    assert_eq!(closed.closures().len(), 1, "{:?}", closed.closures());
    let found = &closed.closures()[0];
    assert!(found.matched <= 5, "{found:?}");
    assert_ne!(found.correction.scaling(), 1.0);

    // In metres, by the similarity that fits the truth best: 0.021 and 0.012
    // when this was written, on a lap of 15.7 m.
    let before = open.keyframe_error(&seq, Alignment::Sim3);
    let after = closed.keyframe_error(&seq, Alignment::Sim3);
    assert!(after < 0.8 * before, "{before} m, after closing {after} m");
    assert!(after < 0.03, "{after} m");
}

/// A camera walks along a wall, sees nothing for a while, finds itself in a part
/// of the scene it does not know, and walks back.
fn interrupted_walk() -> (Sequence, std::ops::Range<usize>) {
    let mut scene = vec![([-2.5, -2.0, 2.5], [7.0, 2.0, 2.8])];
    for i in 0..14 {
        let (x, y) = (0.6 * i as f64 - 1.8, 0.7 * (1.9 * i as f64).sin());
        let front = 2.2 - 0.1 * (i % 4) as f64;
        scene.push(([x - 0.2, y - 0.3, front], [x + 0.2, y + 0.3, 2.5]));
    }
    let dark = 30..42;
    let path = |i: usize| {
        let x = match i {
            0..36 => 0.03 * i as f64,
            _ => 4.5 - 0.05 * (i - 36) as f64,
        };
        camera_pose(Vector3::new(x, 0.1 * (0.1 * i as f64).sin(), 0.0), 0.0, 0.0)
    };
    let mut seq = sequence(&boxes(&scene), path, 130);
    for (image, depth) in &mut seq.frames[dark.clone()] {
        image.fill(0);
        depth.fill(0.0);
    }
    (seq, dark)
}

fn a_second_map_is_joined_to_the_first(with_depth: bool, align: Alignment, tolerance: f64) {
    let (seq, dark) = interrupted_walk();
    // Without another map, the camera is lost until it is back.
    let run = Run::new(&seq, with_depth, true);
    let tracked = |range: std::ops::Range<usize>| {
        let n = range.len();
        (run.poses[range].iter().flatten().count(), n)
    };
    assert_eq!(tracked(dark.clone()).0, 0);
    let (n, of) = tracked(dark.end + 5..seq.frames.len());
    assert_eq!(n, of, "the new map does not follow the camera");
    let places = |at: usize| run.parts_then[at];
    assert_eq!(places(dark.start - 1), Some(0));
    assert_eq!(places(dark.end + 6), Some(1), "not a map of its own");

    // The way back leads into the first map.
    let joined = run
        .closures()
        .iter()
        .find(|c| c.joined)
        .expect("not joined");
    assert!(joined.keyframe > joined.matched);
    let trajectory = run.slam.trajectory();
    assert!(trajectory.iter().flatten().all(|p| p.part == 0));
    let (last, truth): (Vec<Pose>, Vec<Pose>) = trajectory
        .iter()
        .zip(&seq.truth)
        .filter_map(|(p, truth)| Some((p.as_ref()?.world_to_camera.inverse(), *truth)))
        .unzip();
    let off = error(&last, &truth, align);
    assert!(off < tolerance, "{off} m");
}

#[test]
fn a_map_made_after_a_loss_is_joined_to_the_first_one() {
    a_second_map_is_joined_to_the_first(true, Alignment::None, 0.05);
}

/// Here the second map also has a unit of its own. 0.078 m when this was written:
/// the scale comes from the one place where the maps meet.
#[test]
fn a_monocular_map_made_after_a_loss_is_joined_in_scale() {
    a_second_map_is_joined_to_the_first(false, Alignment::Sim3, 0.12);
}

/// A tracker that has to find its way back into the map can be had too.
#[test]
fn no_new_map_is_made_if_that_is_turned_off() {
    let (mut seq, dark) = interrupted_walk();
    seq.frames.truncate(dark.end + 10);
    seq.truth.truncate(dark.end + 10);
    let mut slam = Slam::new(tracker().group, intrinsics());
    slam.tracker.restart_after = None;
    for (image, depth) in &seq.frames {
        let _ = slam.process_image_with_depth(image, depth);
    }
    let tracked: Vec<bool> = slam.trajectory().iter().map(Option::is_some).collect();
    assert!(tracked[..dark.start].iter().all(|t| *t));
    assert!(!tracked[dark.start..].iter().any(|t| *t));
}

// ------------------------------------------------------------- made by hand

/// Pseudo-random numbers in [0, 1).
struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as f64 / (1u64 << 31) as f64
    }

    fn descriptor(&mut self) -> Vec<u8> {
        (0..32).map(|_| (self.next() * 256.0) as u8).collect()
    }
}

struct Ring {
    map: WorldMap,
    truth: Vec<Pose>,
}

/// Keyframes on a circle looking outwards, two more than a full turn, so that
/// the last ones see again what the first ones saw. Each step adds the same
/// error to the pose, and `scale_step` to the length of the unit. A corner
/// seen on the way back is a new map point.
fn ring(scale_step: f64, with_depth: bool, second_look: impl Fn(usize) -> usize) -> Ring {
    const TURN: usize = 36;
    const N: usize = TURN + 2;
    let k = intrinsics();
    let mut random = Random(7);
    let corners: Vec<(Vector3<f64>, Vec<u8>)> = (0..4000)
        .map(|_| {
            let (a, r) = (TAU * random.next(), 4.0 + 2.0 * random.next());
            let y = 2.4 * random.next() - 1.2;
            (
                Vector3::new(r * a.sin(), y, r * a.cos()),
                random.descriptor(),
            )
        })
        .collect();
    let node = |i: usize| {
        let a = TAU * i as f64 / TURN as f64;
        let c2w = camera_pose(Vector3::new(1.5 * a.sin(), 0.0, 1.5 * a.cos()), a, 0.0).inverse();
        Isometry3::from_parts(Translation3::from(c2w.translation), c2w.rotation)
    };
    let slip = Similarity3::from_parts(
        Translation3::new(0.0, -0.003, 0.0),
        UnitQuaternion::from_euler_angles(0.0, 0.004, 0.0),
        scale_step,
    );
    let mut drifted = vec![Similarity3::from_isometry(node(0), 1.0)];
    for i in 1..N {
        let step = node(i - 1).inverse() * node(i);
        drifted.push(drifted[i - 1] * step * slip);
    }

    let mut map = WorldMap::new();
    let mut point_of = std::collections::HashMap::new();
    for (i, estimate) in drifted.iter().enumerate() {
        let mut descriptors = Descriptors::new();
        let mut links = Vec::new();
        for (c, (x, _)) in corners.iter().enumerate() {
            let p = node(i).inverse_transform_point(&Point3::from(*x));
            let (u, v) = (k.fx * p.x / p.z + k.cx, k.fy * p.y / p.z + k.cy);
            if p.z < 0.5 || !(0.0..320.0).contains(&u) || !(0.0..240.0).contains(&v) {
                continue;
            }
            let second = i > TURN / 2;
            let looks = &corners[if second { second_look(c) } else { c }].1;
            let feature = links.len();
            let id = *point_of.entry((c, second)).or_insert_with(|| {
                let id = map.points.len();
                let world = estimate * p;
                let mut point = MapPoint::new(id as u64, world.cast(), looks.clone());
                point.born_kf = i as u64;
                point.depth_m = with_depth.then_some(p.z as f32);
                map.points.push(Arc::new(RwLock::new(point)));
                id
            });
            let mut point = map.points[id].write().unwrap();
            point.observations.push((i as u64, feature));
            links.push(Some(id as u64));
            descriptors.push(Descriptor::new(looks.clone(), KeyPoint::new(u, v)));
        }
        let keypoints = KeyPoints {
            keypoints: descriptors.descriptors.iter().map(|d| d.keypoint).collect(),
        };
        let pose = TypedPose::new(
            Point3::from(estimate.isometry.translation.vector.cast::<f32>()),
            estimate
                .isometry
                .rotation
                .to_rotation_matrix()
                .matrix()
                .cast::<f32>(),
            cv_core::FrameConvention::opencv(),
        );
        let mut kf = KeyFrame::new(i as u64, pose, keypoints, descriptors);
        kf.map_points = links;
        map.keyframes.push(Arc::new(RwLock::new(kf)));
    }
    let truth = (0..N)
        .map(|i| Pose::from_quat_translation(node(i).rotation, node(i).translation.vector))
        .collect();
    assert_consistent(&map);
    Ring { map, truth }
}

/// The error of the keyframes, before and after the loop is closed.
fn close(ring: &mut Ring, closer: &mut LoopCloser, align: Alignment) -> (LoopClosure, f64, f64) {
    let before = error(&keyframe_poses(&ring.map), &ring.truth, align);
    let points = ring.map.points.len();
    let mut tracker = tracker();
    let found = closer
        .process_keyframe(&mut tracker, &mut ring.map)
        .expect("a loop");
    assert_eq!(ring.map.points.len(), points - found.merged_points);
    assert_consistent(&ring.map);
    assert!(
        closer
            .process_keyframe(&mut tracker, &mut ring.map)
            .is_none(),
        "no new keyframe"
    );
    let after = error(&keyframe_poses(&ring.map), &ring.truth, align);
    (found, before, after)
}

#[test]
fn a_metric_map_is_corrected_by_rigid_motions() {
    let mut ring = ring(1.0, true, |c| c);
    let drifted = keyframe_poses(&ring.map);
    let (found, before, after) = close(&mut ring, &mut LoopCloser::new(), Alignment::None);
    assert_eq!((found.keyframe, found.matched), (37, 1));
    assert_eq!(found.correction.scaling(), 1.0);
    // The pose graph cannot tell a drift that turns with the camera from a
    // smaller circle, which is what remains.
    assert!(before > 0.15 && after < 0.07, "{before} {after}");
    // The gap between the two keyframes the loop was measured between.
    let now = keyframe_poses(&ring.map);
    let gap = |p: &[Pose]| {
        let between = |p: &[Pose]| p[1].inverse().compose(&p[37]);
        (between(p).translation - between(&ring.truth).translation).norm()
    };
    let (open, closed) = (gap(&drifted), gap(&now));
    assert!(closed < 0.1 * open, "{open} {closed}");
    // `correct` moves a pose of the newest keyframe with it.
    let moved = found.correct(&drifted[37].inverse()).inverse();
    assert!((moved.translation - now[37].translation).norm() < 1e-6);
    assert!(moved.rotation.angle_to(&now[37].rotation) < 1e-6);
}

#[test]
fn a_monocular_map_is_corrected_in_scale_too() {
    // The unit shrinks by 1% with each keyframe, to 69% at the end.
    let mut drifted = ring(0.99, false, |c| c);
    let mut closer = LoopCloser::new();
    let last = keyframe_poses(&drifted.map).pop().unwrap();
    let (found, before, after) = close(&mut drifted, &mut closer, Alignment::Sim3);
    let expected = 0.99f64.powi(-36);
    let scale = found.correction.scaling();
    assert!((scale / expected - 1.0).abs() < 0.01, "{scale}");
    assert!(before > 0.15 && after < 0.005, "{before} {after}");
    let now = keyframe_poses(&drifted.map);
    let moved = found.correct(&last.inverse()).inverse();
    assert!((moved.translation - now[37].translation).norm() < 1e-6);

    // Without the adjustment afterwards: closed, but less exact.
    let mut drifted = ring(0.99, false, |c| c);
    let mut closer = LoopCloser::new();
    closer.refine_iterations = 0;
    let (_, before, rough) = close(&mut drifted, &mut closer, Alignment::None);
    assert!(after < rough && rough < 0.6 * before, "{before} {rough}");
}

/// The same words in another arrangement: the bag of words sees no difference,
/// and only the geometry can tell that it is another place.
#[test]
fn a_place_that_only_looks_alike_is_not_a_loop() {
    let mut ring = ring(1.0, true, |c| (c * 7 + 3) % 4000);
    let before = keyframe_poses(&ring.map);
    let mut closer = LoopCloser::new();
    closer.max_candidates = usize::MAX;
    let found = closer.process_keyframe(&mut tracker(), &mut ring.map);
    assert!(found.is_none(), "{found:?}");
    assert!(closer.closures.is_empty());
    for (a, b) in before.iter().zip(keyframe_poses(&ring.map)) {
        assert_eq!(a.translation, b.translation);
    }
}

#[test]
fn a_vocabulary_from_elsewhere_finds_the_same_loop() {
    let mut random = Random(99);
    let sample: Vec<Vec<u8>> = (0..512).map(|_| random.descriptor()).collect();
    let mut closer = LoopCloser::with_vocabulary(Vocabulary::train(&sample, 64, 3, 1));
    for _ in 0..2 {
        // The second map replaces the first, and the vocabulary stays.
        let mut ring = ring(1.0, true, |c| c);
        let (found, ..) = close(&mut ring, &mut closer, Alignment::None);
        assert_eq!((found.keyframe, found.matched), (37, 1));
        assert_eq!(closer.closures.len(), 1);
    }
}

#[test]
fn maps_that_are_too_small_have_no_loops() {
    let mut closer = LoopCloser::new();
    let mut tracker = tracker();
    assert!(
        closer
            .process_keyframe(&mut tracker, &mut WorldMap::new())
            .is_none()
    );
    let mut one = ring(1.0, true, |c| c).map;
    one.keyframes.truncate(1);
    for p in &one.points {
        p.write().unwrap().observations.retain(|o| o.0 == 0);
    }
    assert!(closer.process_keyframe(&mut tracker, &mut one).is_none());
}
