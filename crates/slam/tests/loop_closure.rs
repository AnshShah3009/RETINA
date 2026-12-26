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
use std::collections::BTreeSet;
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
        slam.loops_in_background = false;
        Self::with(slam, seq, |_| with_depth, close_loops)
    }

    /// `with_depth` tells for each frame whether the depth image is there.
    fn with(
        mut slam: Slam,
        seq: &Sequence,
        with_depth: impl Fn(usize) -> bool,
        close_loops: bool,
    ) -> Self {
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
            let tracked = if with_depth(i) {
                run.slam.process_image_with_depth(img, depth)
            } else {
                run.slam.process_image(img)
            };
            // The monocular reference frame becomes keyframe 0 later on.
            let known = run.keyframe_of.len();
            for k in known..run.slam.map.keyframes.len() {
                let reference = k == 0 && !with_depth(0);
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
        run.slam.finish();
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

const LAP: usize = 90;

/// An RGB-D camera walks round the room looking outwards. Its depth is wrong
/// by up to 15% from one side of the image to the other, as after a poor
/// calibration, and that is what makes it drift.
fn walk_round_the_room(frames: usize) -> Sequence {
    let radius = 1.5;
    let on_circle = |i: usize| {
        let a = TAU * i as f64 / LAP as f64;
        let c = Vector3::new(radius * a.sin(), 0.05 * (3.0 * a).sin(), radius * a.cos());
        camera_pose(c, a, 0.0)
    };
    let mut seq = sequence(&room(), on_circle, frames);
    for (_, depth) in &mut seq.frames {
        for (i, z) in depth.iter_mut().enumerate() {
            *z *= 1.0 + 0.3 * ((i % W) as f32 / W as f32 - 0.5);
        }
    }
    seq
}

#[test]
fn a_loop_in_a_room_takes_out_the_drift_of_an_rgbd_camera() {
    let seq = walk_round_the_room(LAP + 10);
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

/// The camera goes on while the loop is being closed, and what it adds to the map
/// follows the correction.
#[test]
fn a_loop_closed_in_the_background_corrects_what_came_after_it() {
    let seq = walk_round_the_room(LAP + 25);
    let run = |in_background: bool| {
        let mut slam = Slam::new(tracker().group, intrinsics());
        slam.loops_in_background = in_background;
        Run::with(slam, &seq, |_| true, true)
    };
    let (at_once, later) = (run(false), run(true));
    assert!(later.poses.iter().all(Option::is_some), "lost");
    let found = &later.closures()[0];
    let closed_at = later.closed_at[0];
    assert!(closed_at > at_once.closed_at[0] && closed_at < LAP + 20);
    assert!(found.merged_points > 50, "{found:?}");
    let grown = later.keyframe_of.iter().filter(|&&i| i > closed_at - 5);
    assert!(grown.count() > 0, "no keyframe while the loop was closed");

    // Up to where the loop was found, the two maps should be equally good, and so should
    // the keyframes that were added in the meantime.
    let off = |run: &Run| run.keyframe_error(&seq, Alignment::None);
    let (soon, late) = (off(&at_once), off(&later));
    assert!(late < 1.15 * soon, "{late} m, at once {soon} m");

    // From then on the poses are about as good as if there had been no delay.
    let error = |run: &Run, i: usize| {
        let p = run.poses[i].expect("tracked").translation;
        (p - seq.truth[i].translation).norm()
    };
    let (soon, late) = (error(&at_once, closed_at), error(&later, closed_at));
    let waiting = error(&later, closed_at - 1);
    println!("frame {closed_at}: {late} m, at once {soon} m, one frame before {waiting} m");
    assert!(late < 1.3 * soon && late < 0.8 * waiting);

    // How long the work took makes no difference.
    let again = run(true);
    assert_eq!(again.closed_at, later.closed_at);
    assert_eq!(
        keyframe_poses(&again.slam.map).len(),
        later.keyframe_of.len()
    );
    for (a, b) in again.poses.iter().zip(&later.poses) {
        assert_eq!(a.map(|p| p.matrix()), b.map(|p| p.matrix()));
    }
}

/// A map that was replaced while a loop was being closed in the old one.
#[test]
fn a_correction_of_a_map_that_is_gone_is_dropped() {
    let seq = walk_round_the_room(LAP + 2);
    let mut slam = Slam::new(tracker().group, intrinsics());
    for (image, depth) in &seq.frames {
        slam.process_image_with_depth(image, depth)
            .expect("tracked");
    }
    // The keyframe that came back has been handed over by now, but not the outcome.
    assert!(slam.loop_closer.as_ref().unwrap().closures.is_empty());
    slam.map = WorldMap::default();
    for (image, depth) in &seq.frames[..12] {
        slam.process_image_with_depth(image, depth)
            .expect("tracked");
    }
    slam.finish();
    assert!(slam.loop_closer.as_ref().unwrap().closures.is_empty());
    assert_consistent(&slam.map);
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
    assert!(found.matched <= 10, "{found:?}");
    assert_ne!(found.correction.scaling(), 1.0);

    // In metres, by the similarity that fits the truth best: 0.0082 and 0.0067
    // on a lap of 15.7 m. They were 0.022 and 0.015 while ORB placed the
    // keypoints of its coarse levels a few pixels off.
    let before = open.keyframe_error(&seq, Alignment::Sim3);
    let after = closed.keyframe_error(&seq, Alignment::Sim3);
    assert!(after < 0.9 * before, "{before} m, after closing {after} m");
    assert!(after < 0.01, "{after} m");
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

/// The same with both maps being joined while the camera goes on in one of them.
#[test]
fn two_maps_are_joined_in_the_background() {
    let (seq, _) = interrupted_walk();
    for (with_depth, align, tolerance) in [
        (true, Alignment::None, 0.05),
        (false, Alignment::Sim3, 0.15),
    ] {
        let slam = Slam::new(tracker().group, intrinsics());
        assert!(slam.loops_in_background, "not the default");
        let run = Run::with(slam, &seq, |_| with_depth, true);
        assert!(run.closures().iter().any(|c| c.joined), "not joined");
        let (last, truth): (Vec<Pose>, Vec<Pose>) = run
            .slam
            .trajectory()
            .iter()
            .zip(&seq.truth)
            .filter_map(|(p, truth)| {
                let p = p.as_ref()?;
                assert_eq!(p.part, 0);
                Some((p.world_to_camera.inverse(), *truth))
            })
            .unzip();
        let off = error(&last, &truth, align);
        assert!(off < tolerance, "{off} m, with depth: {with_depth}");
    }
}

/// Here the second map also has a unit of its own. 0.078 m when this was written:
/// the scale comes from the one place where the maps meet.
#[test]
fn a_monocular_map_made_after_a_loss_is_joined_in_scale() {
    a_second_map_is_joined_to_the_first(false, Alignment::Sim3, 0.12);
}

// --------------------------------------- depth for some of the frames only

/// Error in metres of all that [`Slam::trajectory`] knows, seen from the first camera.
/// Nothing is aligned: the unit has to be the metre.
fn error_in_metres(run: &Run, seq: &Sequence) -> f64 {
    error_of_all(run, seq, Alignment::None)
}

fn error_of_all(run: &Run, seq: &Sequence, align: Alignment) -> f64 {
    let places = run.slam.trajectory();
    assert!(places.iter().flatten().all(|p| p.part == 0));
    // The first frame of a map without depth has no pose, but the map starts there.
    let (found, truth): (Vec<Pose>, Vec<Pose>) = places
        .iter()
        .zip(&seq.truth)
        .filter_map(|(p, truth)| Some((p.as_ref()?.world_to_camera.inverse(), *truth)))
        .unzip();
    assert!(found.len() > seq.truth.len() * 4 / 5);
    error(&found, &truth, align)
}

/// The first part of [`interrupted_walk`], 0.87 m along a wall.
fn short_walk() -> Sequence {
    let (mut seq, dark) = interrupted_walk();
    seq.frames.truncate(dark.start);
    seq.truth.truncate(dark.start);
    seq
}

fn with_some_depth(seq: &Sequence, in_background: bool, depth: impl Fn(usize) -> bool) -> Run {
    let mut slam = Slam::new(tracker().group, intrinsics());
    slam.loops_in_background = in_background;
    Run::with(slam, seq, depth, true)
}

/// A map begun without depth has a unit of its own. The first depth image tells how long
/// that is, and everything before it becomes metric too.
#[test]
fn depth_that_comes_later_makes_the_whole_map_metric() {
    let seq = short_walk();
    let run = with_some_depth(&seq, false, |i| i >= 15);
    let without: Vec<usize> = (0..seq.truth.len())
        .filter(|&i| run.poses[i].is_none())
        .collect();
    println!("no pose: {without:?}");
    let off = error_in_metres(&run, &seq);
    // From the first frame with depth on, the returned poses are in metres as well.
    let live = (15..seq.truth.len()).map(|i| {
        let pose = run.poses[i].expect("tracked");
        (pose.translation - seq.truth[i].translation).norm()
    });
    let live = live.fold(0.0, f64::max);
    println!("{off} m, live at most {live} m");
    assert!(off < 0.02 && live < 0.04, "{off} m, live {live} m");
}

/// The next frame is predicted from the motion between the last two, so the one before the
/// map became metric gets its unit too. It was 4.3 m off without.
#[test]
fn the_last_frame_gets_the_unit_of_the_map() {
    let seq = short_walk();
    let mut slam = Slam::new(tracker().group, intrinsics());
    for (image, _) in &seq.frames[..15] {
        // The first ones have no pose.
        let _ = slam.process_image(image);
    }
    let (image, depth) = &seq.frames[15];
    slam.process_image_with_depth(image, depth).expect("lost");
    let last = slam.tracker.last_frame.as_ref().expect("no last frame");
    let off = (last.pose.inverse().translation - seq.truth[14].translation).norm();
    assert!(off < 0.03, "{off} m");
    // The keyframe with the depths is how the map remembers that it is metric.
    let newest = slam.map.keyframes.last().expect("no keyframe");
    assert!(newest.read().unwrap().depths.iter().any(Option::is_some));
}

/// Depth that has nothing to do with the image cannot tell the unit. It is left out, and
/// the camera is tracked as without it.
#[test]
fn depth_that_does_not_fit_the_map_is_left_out() {
    let mut seq = short_walk();
    for (i, (_, depth)) in seq.frames.iter_mut().enumerate() {
        for (at, z) in depth.iter_mut().enumerate() {
            let (x, y) = (at % W / 10, at / W / 10);
            // Squares of 10 pixels between 0.5 and 8 m.
            let any = (x * 7919 + y * 104_729 + i * 31) * 2_654_435_761 % 1_000_003;
            *z = 0.5 * 16f32.powf(any as f32 / 1_000_003.0);
        }
    }
    let run = with_some_depth(&seq, false, |i| i >= 15);
    let without = with_some_depth(&seq, false, |_| false);
    assert_eq!(
        run.slam.map.keyframes.len(),
        without.slam.map.keyframes.len()
    );
    for (a, b) in run.poses.iter().zip(&without.poses) {
        assert_eq!(a.map(|p| p.matrix()), b.map(|p| p.matrix()));
    }
}

/// After a loss, an RGB-D camera begins a new part of the map without its depth. The unit
/// of that part has to be found before it can be joined to the first one.
#[test]
fn a_part_without_depth_is_joined_to_a_metric_one() {
    let (seq, dark) = interrupted_walk();
    let run = with_some_depth(&seq, false, |i| i < dark.end);
    let joined: Vec<_> = run.closures().iter().filter(|c| c.joined).collect();
    assert_eq!(joined.len(), 1, "{:?}", run.closures());
    assert_ne!(joined[0].correction.scaling(), 1.0);
    let off = error_in_metres(&run, &seq);
    println!("{off} m");
    assert!(off < 0.12, "{off} m");
}

/// The other way round: the metres of the new part are kept, and the old one gets them.
#[test]
fn a_metric_part_keeps_its_unit_when_it_is_joined() {
    let (seq, dark) = interrupted_walk();
    let run = with_some_depth(&seq, false, |i| i >= dark.end);
    let joined: Vec<_> = run.closures().iter().filter(|c| c.joined).collect();
    assert_eq!(joined.len(), 1, "{:?}", run.closures());
    assert!((joined[0].correction.scaling() - 1.0).abs() < 1e-9);
    let off = error_in_metres(&run, &seq);
    println!("{off} m");
    assert!(off < 0.12, "{off} m");
}

/// The first depth image arrives while two parts are being joined in the background, in
/// the unit that the map had until then.
#[test]
fn a_correction_in_an_old_unit_is_not_taken_over() {
    let (seq, _) = interrupted_walk();
    let without = with_some_depth(&seq, true, |_| false);
    let joined = without.closures().iter().position(|c| c.joined);
    let taken_over = without.closed_at[joined.expect("not joined")];
    let off = error_of_all(&without, &seq, Alignment::Sim3);
    println!("{off} m without depth");
    for wait in [1, 2] {
        let run = with_some_depth(&seq, true, |i| i >= taken_over - wait);
        assert!(run.closures().iter().any(|c| c.joined), "not joined");
        let off = error_in_metres(&run, &seq);
        println!("{off} m");
        assert!(off < 0.12, "{off} m");
    }
}

/// A camera with depth finds itself in a part of the map that was begun without. The metres
/// of its depth image mean nothing there until the unit of that part is known.
#[test]
fn depth_makes_a_part_metric_that_the_camera_returns_to() {
    let (seq, dark) = interrupted_walk();
    let mut slam = Slam::new(tracker().group, intrinsics());
    slam.loop_closer = None;
    slam.tracker.restart_after = Some(1);
    let blank = &seq.frames[dark.start];
    let mut feed = |frame: &(image::GrayImage, Vec<f32>), with_depth: bool| {
        let (image, depth) = frame;
        let tracked = if with_depth {
            slam.process_image_with_depth(image, depth)
        } else {
            slam.process_image(image)
        };
        let place = slam.trajectory().pop().flatten();
        assert_eq!(place.is_some(), tracked.is_ok());
        place
    };
    for frame in &seq.frames[..dark.start] {
        feed(frame, false);
    }
    feed(blank, true);
    feed(blank, true);
    for frame in &seq.frames[dark.end..dark.end + 5] {
        assert_eq!(feed(frame, true).map(|p| p.part), Some(1));
    }
    feed(blank, true);
    for i in 15..20 {
        let place = feed(&seq.frames[i], true).expect("lost");
        assert_eq!(place.part, 0);
        // The first camera is at the origin and has not moved.
        let off = place.world_to_camera.inverse().translation - seq.truth[i].translation;
        println!("frame {i}: {} m", off.norm());
        assert!(off.norm() < 0.02, "frame {i}: {} m", off.norm());
    }
}

/// The frame before the current one is there to compare the two. It must not be one of
/// another part of the map, where positions mean something else.
#[test]
fn the_last_frame_is_forgotten_when_the_part_of_the_map_changes() {
    let (seq, dark) = interrupted_walk();
    let mut slam = Slam::new(tracker().group, intrinsics());
    slam.loop_closer = None;
    slam.tracker.restart_after = Some(1);
    let mut part = |range: std::ops::Range<usize>| {
        for (image, depth) in &seq.frames[range] {
            // The dark ones have no pose.
            let _ = slam.process_image_with_depth(image, depth);
        }
        let part = slam.trajectory().pop().flatten().map(|p| p.part);
        (part, slam.tracker.last_frame.is_some())
    };
    assert_eq!(part(0..1), (Some(0), false));
    assert_eq!(part(1..3), (Some(0), true));
    part(dark.start..dark.start + 2);
    assert_eq!(part(dark.end..dark.end + 1), (Some(1), false));
    assert_eq!(part(dark.end + 1..dark.end + 3), (Some(1), true));
    part(dark.start..dark.start + 1);
    assert_eq!(part(1..2), (Some(0), false));
    assert_eq!(part(2..3), (Some(0), true));
}

/// A camera that goes to and fro before the same wall. Once it has seen all of it, no more
/// keyframes are needed, and what it returns stays as good.
fn no_more_keyframes_of_a_known_place(with_depth: bool, align: Alignment, tolerance: f64) {
    const PASSES: usize = 10;
    let there = short_walk();
    let n = there.frames.len();
    let mut seq = Sequence {
        frames: Vec::new(),
        truth: Vec::new(),
    };
    for pass in 0..PASSES {
        for i in 0..n {
            let i = if pass % 2 == 0 { i } else { n - 1 - i };
            seq.frames.push(there.frames[i].clone());
            seq.truth.push(there.truth[i]);
        }
    }
    let run = with_some_depth(&seq, false, |_| with_depth);
    // Without depth, the map begins as soon as there is some parallax.
    let begun = run.poses.iter().position(Option::is_some).expect("no map");
    assert!(begun < 10, "{begun}");
    let lost: Vec<usize> = (begun..run.poses.len())
        .filter(|&i| run.poses[i].is_none())
        .collect();
    assert!(lost.is_empty(), "{lost:?}");
    let after = |passes: usize| {
        let made = |&&i: &&usize| i < passes * n;
        run.keyframe_of.iter().filter(made).count()
    };
    let counts: Vec<usize> = (1..=PASSES).map(after).collect();
    let (found, truth): (Vec<Pose>, Vec<Pose>) = (run.slam.trajectory().iter().zip(&seq.truth))
        .filter_map(|(p, truth)| Some((p.as_ref()?.world_to_camera.inverse(), *truth)))
        .unzip();
    let off = error(&found, &truth, align);
    println!("keyframes after each pass: {counts:?}, {off} m");
    assert!(4 * counts[PASSES - 1] <= 5 * counts[1], "{counts:?}");
    assert!(off < tolerance, "{off} m");
}

#[test]
fn an_rgbd_camera_makes_no_more_keyframes_of_a_known_place() {
    no_more_keyframes_of_a_known_place(true, Alignment::None, 0.01);
}

#[test]
fn a_monocular_camera_makes_no_more_keyframes_of_a_known_place() {
    no_more_keyframes_of_a_known_place(false, Alignment::Sim3, 0.02);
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

/// Give the features of the first half of the ring that are not in `known` another look.
fn change_looks(map: &WorldMap, known: impl Fn(usize, usize, &[u8]) -> bool) {
    let mut random = Random(3);
    for (i, kf) in map.keyframes[..=18].iter().enumerate() {
        let mut kf = kf.write().unwrap();
        let features = &mut std::sync::Arc::make_mut(&mut kf.descriptors).descriptors;
        for (f, d) in features.iter_mut().enumerate() {
            if !known(i, f, &d.data) {
                d.data = random.descriptor();
            }
        }
    }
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

/// A ring whose first keyframes have a point for one corner in 35, too few to find a
/// camera by.
fn one_sided_ring() -> Ring {
    let ring = ring(0.99, false, |c| c);
    let kept = |id: u64| id.is_multiple_of(35);
    for (i, p) in ring.map.points.iter().enumerate() {
        let mut p = p.write().unwrap();
        if p.born_kf <= 18 && !kept(i as u64) {
            p.observations.clear();
        }
    }
    for kf in &ring.map.keyframes[..=18] {
        for link in &mut kf.write().unwrap().map_points {
            *link = link.filter(|id| kept(*id));
        }
    }
    assert_consistent(&ring.map);
    ring
}

/// The first keyframes are found themselves, by the points of the newest ones.
#[test]
fn a_place_is_also_found_from_its_other_side() {
    let mut ring = one_sided_ring();
    let (_, before, after) = close(&mut ring, &mut LoopCloser::new(), Alignment::Sim3);
    assert!(after < 0.3 * before, "{before} {after}");
}

/// Nothing confirms a place that is found from one side only.
#[test]
fn a_place_found_from_one_side_needs_more_points() {
    let inliers = |mut ring: Ring, min_inliers: usize| {
        let mut closer = LoopCloser::new();
        closer.min_inliers = min_inliers;
        let found = closer.process_keyframe(&mut tracker(), &mut ring.map);
        found.map(|c| c.inliers)
    };
    let both = || ring(0.99, false, |c| c);
    let n = inliers(both(), 40).unwrap();
    assert!(inliers(both(), n * 4 / 5).is_some());
    let n = inliers(one_sided_ring(), 40).unwrap();
    assert!(inliers(one_sided_ring(), n * 3 / 5).is_some());
    assert_eq!(inliers(one_sided_ring(), n * 4 / 5), None);
}

/// A monocular map that shrinks to two percent on the way round.
#[test]
fn a_map_that_has_shrunk_to_almost_nothing_is_corrected() {
    let mut ring = ring(0.9, false, |c| c);
    let (_, before, after) = close(&mut ring, &mut LoopCloser::new(), Alignment::Sim3);
    assert!(after < 0.3 * before, "{before} {after}");
}

/// The first view into a known place: right corners, but only in a strip at the border
/// of the image. Real ones agree on a wrong pose. A wider view is a loop.
#[test]
fn a_strip_at_the_border_is_not_enough() {
    let found = |width: f64| {
        let mut ring = ring(0.99, false, |c| c);
        let last = ring.map.keyframes.last().unwrap().read().unwrap();
        let common: BTreeSet<Vec<u8>> = last
            .descriptors
            .descriptors
            .iter()
            .filter(|d| d.keypoint.x > W as f64 - width)
            .map(|d| d.data.clone())
            .collect();
        drop(last);
        // Everything else looked different the first time.
        change_looks(&ring.map, |_, _, look| common.contains(look));
        let mut random = Random(4);
        for p in &ring.map.points {
            let mut p = p.write().unwrap();
            if p.born_kf <= 18 && !common.contains(&p.descriptor) {
                p.descriptor = random.descriptor();
            }
        }
        let mut closer = LoopCloser::new();
        closer.max_candidates = usize::MAX;
        let found = closer.process_keyframe(&mut tracker(), &mut ring.map);
        found.map(|c| c.inliers)
    };
    assert_eq!(found(50.0), None);
    assert!(found(160.0).is_some());
}

/// Each of the first keyframes saw a few corners well, too few to be recognised by.
/// Together they saw enough.
#[test]
fn neighbours_help_to_recognise_a_place() {
    let mut ring = ring(0.99, false, |c| c);
    change_looks(&ring.map, |i, f, _| (f + 11 * i) % 35 == 0);
    let mut closer = LoopCloser::new();
    closer.max_candidates = usize::MAX;
    let (_, before, after) = close(&mut ring, &mut closer, Alignment::Sim3);
    assert!(after < 0.3 * before, "{before} {after}");
}

/// The map around the first keyframes is bent: its points agree on a pose of the newest
/// keyframe, but on another one than the points around that keyframe do. One of the two
/// is wrong, and nobody knows which.
#[test]
fn two_places_that_do_not_agree_are_no_loop() {
    let found = |turn: f64| {
        let mut ring = ring(1.0, true, |c| c);
        // Turn the first points about the camera that sees them, but not the cameras.
        let bend = UnitQuaternion::from_euler_angles(0.0, turn, 0.0).cast::<f32>();
        let eye = ring.map.keyframes[1].read().unwrap().pose.position;
        for p in &ring.map.points {
            let mut p = p.write().unwrap();
            if p.born_kf <= 18 {
                p.world_pos = eye + bend * (p.world_pos - eye);
            }
        }
        LoopCloser::new()
            .process_keyframe(&mut tracker(), &mut ring.map)
            .is_some()
    };
    assert!(found(0.02));
    assert!(!found(0.2));
}

/// The camera gets lost after keyframe 18 and goes on in a part of the map of its own,
/// with another origin and a unit of its own. Before that the tracker had lost its hold
/// on the depth: the last points are anywhere between two thirds and one and a half of
/// it.
fn torn(second_look: impl Fn(usize) -> usize) -> WorldMap {
    const KEYFRAMES: usize = 22;
    let mut map = ring(1.0, false, second_look).map;
    map.keyframes.truncate(KEYFRAMES);
    let mut random = Random(5);
    let away = Similarity3::new(Vector3::new(4.0, 1.0, -2.0), Vector3::y() * 0.7, 3.0);
    let last = map.keyframes[18].read().unwrap().pose.position;
    for p in &map.points {
        let mut p = p.write().unwrap();
        p.observations.retain(|o| (o.0 as usize) < KEYFRAMES);
        p.world_pos = if p.born_kf > 18 {
            (away * p.world_pos.cast::<f64>()).cast()
        } else {
            let wrong = (0.8 * random.next() - 0.4).exp() as f32;
            last + (p.world_pos - last) * wrong
        };
    }
    for kf in &map.keyframes[19..] {
        let mut kf = kf.write().unwrap();
        let c2w = away
            * Isometry3::from_parts(
                Translation3::from(kf.pose.position.coords.cast::<f64>()),
                UnitQuaternion::from_matrix(&kf.pose.rotation.cast()),
            );
        kf.pose.position = Point3::from(c2w.isometry.translation.vector.cast());
        kf.pose.rotation = c2w.isometry.rotation.to_rotation_matrix().matrix().cast();
        kf.part = 1;
    }
    assert_consistent(&map);
    map
}

/// Close the gap of a torn map without any candidate from the bag of words: the
/// keyframes before a loss are compared with those after it whatever they look like.
/// Returns the scale, which should be one.
fn mend(mut map: WorldMap) -> f64 {
    let mut closer = LoopCloser::new();
    closer.max_candidates = 0;
    let found = closer.process_keyframe(&mut tracker(), &mut map);
    let found = found.expect("the two ends show the same corners");
    assert!(found.joined && found.matched <= 18, "{found:?}");
    assert!(map.keyframes.iter().all(|k| k.read().unwrap().part == 0));
    3.0 * found.correction.scaling()
}

#[test]
fn a_torn_map_is_mended_where_it_tore() {
    let scale = mend(torn(|c| c));
    assert!(scale.ln().abs() < 0.2, "{scale}");
}

/// The corners that both sides see have points on the later side only. The depth of the
/// view before and after the gap gives the scale, roughly.
#[test]
fn a_torn_map_is_mended_without_a_corner_that_has_two_points() {
    let map = torn(|c| c);
    let looks = |kf: &Arc<RwLock<KeyFrame>>| -> Vec<Vec<u8>> {
        let kf = kf.read().unwrap();
        kf.descriptors
            .descriptors
            .iter()
            .map(|d| d.data.clone())
            .collect()
    };
    let later: BTreeSet<Vec<u8>> = map.keyframes[19..].iter().flat_map(looks).collect();
    let mut gone = BTreeSet::new();
    for (i, p) in map.points.iter().enumerate() {
        let mut p = p.write().unwrap();
        if p.born_kf <= 18 && later.contains(&p.descriptor) {
            p.observations.clear();
            gone.insert(i as u64);
        }
    }
    for kf in &map.keyframes {
        for link in &mut kf.write().unwrap().map_points {
            *link = link.filter(|id| !gone.contains(id));
        }
    }
    assert_consistent(&map);
    let scale = mend(map);
    assert!(scale.ln().abs() < 0.5, "{scale}");
}

/// The camera may as well be somewhere else by then.
#[test]
fn a_torn_map_stays_in_two_parts_if_the_place_is_another() {
    let mut map = torn(|c| (c * 7 + 3) % 4000);
    let mut closer = LoopCloser::new();
    closer.max_candidates = usize::MAX;
    let found = closer.process_keyframe(&mut tracker(), &mut map);
    assert!(found.is_none(), "{found:?}");
    let parts = map.keyframes.iter().map(|k| k.read().unwrap().part);
    assert_eq!(parts.filter(|part| *part == 1).count(), 3);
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

/// The same without depth, where the scale could take up some of the difference.
#[test]
fn a_place_that_only_looks_alike_is_not_a_loop_in_another_scale() {
    let mut ring = ring(0.99, false, |c| (c * 7 + 3) % 4000);
    let mut closer = LoopCloser::new();
    closer.max_candidates = usize::MAX;
    let found = closer.process_keyframe(&mut tracker(), &mut ring.map);
    assert!(found.is_none(), "{found:?}");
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
