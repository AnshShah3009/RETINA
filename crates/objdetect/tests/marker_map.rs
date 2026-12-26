//! Marker maps of synthetic rooms with known truth.

use cv_core::{CameraIntrinsics, Distortion, LensModel, Pose};
use cv_objdetect::aruco::DetectedMarker;
use cv_objdetect::boards::{
    MarkerBoard, MarkerMap, MarkerMapOptions, MountedCamera, build_marker_map,
};
use nalgebra::{Matrix3, Point3, UnitQuaternion, Vector3};
use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

mod marker_scene;
use marker_scene::{Noise, view};

const LENGTH: f64 = 0.16;
type Frames = Vec<Vec<Vec<DetectedMarker>>>;

fn camera() -> MountedCamera<Distortion> {
    MountedCamera::single(
        CameraIntrinsics::new(1000.0, 1000.0, 960.0, 540.0, 1920, 1080),
        Distortion::new(-0.12, 0.03, 0.0005, -0.0004, 0.0),
    )
}

fn turned(angle: f64, axis: Vector3<f64>) -> UnitQuaternion<f64> {
    UnitQuaternion::from_scaled_axis(axis * angle)
}

/// A room of 6 x 6 m, y up, with `per_wall` x 2 markers on each of its walls.
/// They hang a little askew.
fn room(per_wall: usize) -> BTreeMap<usize, Pose> {
    let mut markers = BTreeMap::new();
    for i in 0..8 * per_wall {
        let (wall, row, column) = (i / (2 * per_wall), i / per_wall % 2, i % per_wall);
        // Inwards is the marker's z axis.
        let inwards = turned(FRAC_PI_2 * wall as f64, Vector3::y());
        let along = 6.0 * ((column as f64 + 0.5) / per_wall as f64 - 0.5);
        let place = Vector3::new(along, 1.1 + 0.9 * row as f64, -3.0);
        let askew = turned(0.3 * (i as f64 * 2.4).sin(), Vector3::z());
        markers.insert(
            i,
            Pose::from_quat_translation(inwards * askew, inwards * place),
        );
    }
    markers
}

fn board(markers: &BTreeMap<usize, Pose>, length: f64) -> MarkerBoard {
    MarkerBoard::from_poses(markers.iter().map(|(&id, &pose)| (id, pose, length))).unwrap()
}

/// A camera at `centre` that looks in the horizontal direction `heading` (0 is
/// -z), `pitch` down, with its x axis to the right. Room to camera.
fn looking(centre: Vector3<f64>, heading: f64, pitch: f64) -> Pose {
    // Half a turn about x takes y up, z backwards to y down, z ahead.
    let from_camera =
        turned(-heading, Vector3::y()) * turned(-pitch, Vector3::x()) * turned(PI, Vector3::x());
    Pose::from_quat_translation(from_camera, centre).inverse()
}

/// A walk of `count` frames in a circle in the middle of the room, looking
/// outwards.
fn walk(count: usize) -> Vec<Pose> {
    (0..count)
        .map(|i| {
            let angle = TAU * i as f64 / count as f64;
            let wobble = 5.0 * angle;
            let centre = Vector3::new(angle.sin(), 1.5 + 0.3 * wobble.sin(), -angle.cos());
            looking(centre, angle + 0.35 * wobble.cos(), 0.1 * wobble.sin())
        })
        .collect()
}

fn see(
    markers: &MarkerBoard,
    cameras: &[MountedCamera<Distortion>],
    poses: &[Pose],
    noise: &mut Noise,
) -> Frames {
    (poses.iter())
        .map(|p| {
            (cameras.iter())
                .map(|c| view(markers, c, p, 0.3, noise))
                .collect()
        })
        .collect()
}

/// The one marker that is the origin of the map.
fn origin(map: &MarkerMap) -> usize {
    let mut at_zero = (map.markers.iter()).filter(|(_, m)| m.pose.translation.norm() == 0.0);
    let (&id, _) = at_zero.next().expect("one marker is the origin");
    assert!(at_zero.next().is_none());
    id
}

/// The errors of the poses of the markers relative to that at the origin.
#[derive(Debug)]
struct Errors {
    rms_angle: f64,
    max_angle: f64,
    rms_shift: f64,
}

fn errors(map: &MarkerMap, truth: &BTreeMap<usize, Pose>) -> Errors {
    let origin = origin(map);
    let expected = truth[&origin].inverse();
    let (angles, shifts): (Vec<f64>, Vec<f64>) = (map.markers.iter())
        .filter(|(id, _)| **id != origin)
        .map(|(id, m)| {
            let b = expected.compose(&truth[id]);
            let angle = m.pose.rotation.angle_to(&b.rotation);
            (angle, (m.pose.translation - b.translation).norm())
        })
        .unzip();
    let rms = |v: &[f64]| (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt();
    Errors {
        rms_angle: rms(&angles),
        max_angle: angles.iter().copied().fold(0.0, f64::max),
        rms_shift: rms(&shifts),
    }
}

/// The noise allows standard deviations of 0.0048 rad and 0.0134 m, in the root
/// mean square over the markers, and of 0.011 rad for the worst: the Cramer-Rao
/// bound, from the inverse of the information matrix of this scene in NumPy.
fn assert_room(map: &MarkerMap, truth: &BTreeMap<usize, Pose>) {
    let errors = errors(map, truth);
    assert!(
        errors.rms_angle < 0.007 && errors.max_angle < 0.03 && errors.rms_shift < 0.027,
        "{errors:?}"
    );
}

#[test]
fn a_walk_through_a_room_measures_all_markers() {
    let truth = room(5);
    let poses = walk(120);
    let frames = see(
        &board(&truth, LENGTH),
        &[camera()],
        &poses,
        &mut Noise::new(1),
    );
    let map = build_marker_map(&frames, &[camera()], &MarkerMapOptions::new(LENGTH)).unwrap();

    assert_eq!(map.markers.len(), 40);
    assert!(map.unplaced.is_empty());
    assert!(
        map.markers
            .values()
            .all(|m| !m.ambiguous && m.length == LENGTH)
    );
    // Noise of 0.3 pixels in x and y. Every frame, and every marker except the
    // one at the origin, takes up six of the eight numbers of a sighting.
    let measured: usize = map.markers.values().map(|m| 8 * m.sightings).sum();
    let left = 1.0 - 6.0 * (120.0 + 39.0) / measured as f64;
    let expected = 0.3 * (2.0 * left).sqrt();
    assert!(
        (map.rms_error - expected).abs() < 0.02 * expected,
        "{} instead of {expected}",
        map.rms_error
    );
    assert_room(&map, &truth);
    let origin = origin(&map);

    // The frames are in the same frame as the markers.
    let from_room = truth[&origin].inverse();
    for (found, truth) in map.frames.iter().zip(&poses) {
        let found = found.as_ref().expect("every frame shows markers");
        let centre = found.pose.inverse().translation;
        let expected = from_room.compose(&truth.inverse()).translation;
        assert!((centre - expected).norm() < 0.03);
    }

    // The map localises another image as well as the true places do.
    let elsewhere = looking(Vector3::new(-0.7, 1.4, 0.4), 2.0, 0.05);
    let seen = view(
        &board(&truth, LENGTH),
        &camera(),
        &elsewhere,
        0.3,
        &mut Noise::new(8),
    );
    let found = (map.board().unwrap())
        .estimate_pose(&seen, &camera().intrinsics, &camera().lens, 3.0)
        .unwrap();
    let centre = truth[&origin].compose(&found.pose.inverse()).translation;
    assert!((centre - Vector3::new(-0.7, 1.4, 0.4)).norm() < 0.03);
}

/// Every 25th marker gets the id of another one, as when a dirty marker is
/// misread, and every 40th is moved by 15 pixels.
#[test]
fn wrong_ids_and_corners_are_left_out() {
    let truth = room(5);
    let mut frames = see(
        &board(&truth, LENGTH),
        &[camera()],
        &walk(120),
        &mut Noise::new(2),
    );
    let mut wrong = Vec::new();
    for (i, (t, m)) in (frames.iter_mut().enumerate())
        .flat_map(|(t, f)| f[0].iter_mut().map(move |m| (t, m)))
        .enumerate()
    {
        if i % 25 == 7 {
            m.id = (m.id + 13) % 40;
            wrong.push((t, m.id));
        } else if i % 40 == 3 {
            m.corners = m.corners.map(|(x, y)| (x + 15.0, y - 10.0));
            wrong.push((t, m.id));
        }
    }
    assert!(wrong.len() > 30);
    let map = build_marker_map(&frames, &[camera()], &MarkerMapOptions::new(LENGTH)).unwrap();
    assert_eq!(map.markers.len(), 40);
    assert_room(&map, &truth);
    for (t, id) in wrong {
        let used = &map.frames[t].as_ref().unwrap().used;
        let copies = frames[t][0].iter().filter(|m| m.id == id).count();
        assert!(used.iter().filter(|u| u.1 == id).count() < copies);
    }
}

/// Small markers on a table, seen almost from the front: single views leave the
/// tilt of each open, and only the views together decide it.
#[test]
fn many_views_decide_what_one_leaves_open() {
    let truth: BTreeMap<usize, Pose> = (0..12)
        .map(|i| {
            let tilt = turned(0.25 * ((i % 3) as f64 - 1.0), Vector3::x());
            let place = Vector3::new(0.3 * (i % 4) as f64, 0.3 * (i / 4) as f64, 0.0);
            (i, Pose::from_quat_translation(tilt, place))
        })
        .collect();
    let table = board(&truth, 0.05);
    let mut noise = Noise::new(4);
    let mut open = 0;
    let frames: Frames = (0..60)
        .map(|i| {
            let phase = 0.61 * i as f64;
            let above = Vector3::new(0.45 + 0.6 * phase.sin(), 0.3 + 0.5 * phase.cos(), 1.6);
            let down = Pose::from_quat_translation(
                turned(0.25 * phase.sin(), Vector3::y())
                    * turned(-0.2 * phase.cos(), Vector3::x())
                    * turned(PI, Vector3::x()),
                above,
            );
            let seen = view(&table, &camera(), &down.inverse(), 0.3, &mut noise);
            for m in &seen {
                let corners = m.corners.map(|(x, y)| nalgebra::Point2::new(x, y));
                let k = camera().intrinsics;
                let alone = cv_objdetect::boards::marker_pose(&corners, 0.05, &k, &camera().lens);
                open += usize::from(alone.unwrap().ambiguity() > 0.5);
            }
            // Never more than two markers, so that the map cannot rest on many.
            let pair = [i, i + 1 + i % 5].map(|k| seen[k % seen.len()].clone());
            vec![pair.to_vec()]
        })
        .collect();
    assert!(open > 100, "only {open} markers are ambiguous");
    let map = build_marker_map(&frames, &[camera()], &MarkerMapOptions::new(0.05)).unwrap();
    assert_eq!(map.markers.len(), 12);
    assert!(map.markers.values().all(|m| !m.ambiguous));
    // The Cramer-Rao bound is about 0.03 rad and 0.01 m for each marker. Tilted
    // the wrong way, the pose of a marker is off by some 0.4 rad.
    let errors = errors(&map, &truth);
    assert!(
        errors.rms_angle < 0.045 && errors.max_angle < 0.1 && errors.rms_shift < 0.015,
        "{errors:?}"
    );
}

/// A marker that a single frame shows from the front can be tilted either way.
#[test]
fn a_place_that_stays_open_is_reported() {
    let truth: BTreeMap<usize, Pose> = [
        (1, Pose::identity()),
        (
            2,
            Pose::from_quat_translation(turned(0.1, Vector3::x()), Vector3::new(0.4, 0.0, 0.0)),
        ),
    ]
    .into();
    let above = |x: f64, tilt: f64| {
        let turn = turned(tilt, Vector3::y()) * turned(PI, Vector3::x());
        Pose::from_quat_translation(turn, Vector3::new(x, 0.0, 2.0)).inverse()
    };
    let scene = board(&truth, 0.05);
    let mut noise = Noise::new(5);
    let once = see(&scene, &[camera()], &[above(0.2, 0.0)], &mut noise);
    assert_eq!(once[0][0].len(), 2);
    let map = build_marker_map(&once, &[camera()], &MarkerMapOptions::new(0.05)).unwrap();
    assert!(map.markers[&2].ambiguous && !map.markers[&1].ambiguous);

    let sides: Vec<Pose> = (0..12)
        .map(|i| {
            let x = 0.2 * i as f64 - 1.0;
            above(x, ((x - 0.2) / 2.0).atan())
        })
        .collect();
    let often = see(&scene, &[camera()], &sides, &mut noise);
    let map = build_marker_map(&often, &[camera()], &MarkerMapOptions::new(0.05)).unwrap();
    assert!(map.markers.values().all(|m| !m.ambiguous));
    // Three times the Cramer-Rao bound. The other tilt is 0.2 rad away.
    let errors = errors(&map, &truth);
    assert!(errors.max_angle < 0.082, "{errors:?}");
}

/// Two cameras back to back: together they connect markers on opposite walls.
#[test]
fn a_rig_connects_what_no_camera_sees_together() {
    let all = room(3);
    // Two opposite walls only.
    let truth: BTreeMap<usize, Pose> = (all.into_iter())
        .filter(|(id, _)| id / 6 % 2 == 0)
        .collect();
    let mut back = camera();
    back.cam_from_rig =
        Pose::from_quat_translation(turned(PI, Vector3::y()), Vector3::new(0.1, 0.0, -0.05));
    let rig = [camera(), back];
    let poses: Vec<Pose> = (0..30)
        .map(|i| {
            let phase = 0.5 * i as f64;
            let centre = Vector3::new(0.8 * phase.sin(), 1.5, 0.5 * phase.cos());
            looking(centre, 0.2 * phase.cos(), 0.05 * phase.sin())
        })
        .collect();
    let frames = see(&board(&truth, LENGTH), &rig, &poses, &mut Noise::new(6));
    let map = build_marker_map(&frames, &rig, &MarkerMapOptions::new(LENGTH)).unwrap();
    assert_eq!(map.markers.len(), 12);
    let errors = errors(&map, &truth);
    assert!(
        errors.max_angle < 0.02 && errors.rms_shift < 0.03,
        "{errors:?}"
    );

    // One camera alone maps the wall it begins with.
    let front: Frames = frames.iter().map(|f| vec![f[0].clone()]).collect();
    let map = build_marker_map(&front, &[camera()], &MarkerMapOptions::new(LENGTH)).unwrap();
    assert_eq!(map.markers.len(), 6);
}

/// Surveyed markers stay where they are and define the frame of the map;
/// markers of another size and markers without a connection are handled.
#[test]
fn known_markers_sizes_and_islands() {
    let truth = room(4);
    // Marker 5 is half as wide, and its neighbours are as usual.
    let sizes = |id: usize| if id == 5 { 0.5 * LENGTH } else { LENGTH };
    let scene = MarkerBoard::from_poses(truth.iter().map(|(&id, &p)| (id, p, sizes(id)))).unwrap();
    let mut noise = Noise::new(7);
    let mut frames = see(&scene, &[camera()], &walk(100), &mut noise);
    let island = [50, 51].map(|id| DetectedMarker {
        id,
        corners: [(500., 300.), (560., 300.), (560., 360.), (500., 360.)]
            .map(|(x, y)| (x + 200.0 * (id - 50) as f64, y)),
    });
    frames.push(vec![island.to_vec()]);
    frames.push(vec![Vec::new()]);

    let mut options = MarkerMapOptions::new(LENGTH);
    options.lengths.insert(5, 0.5 * LENGTH);
    options.known = [0, 9, 17].map(|id| (id, truth[&id])).into();
    let map = build_marker_map(&frames, &[camera()], &options).unwrap();
    assert_eq!(map.unplaced, [50, 51]);
    assert!(map.frames[100].is_none() && map.frames[101].is_none());
    assert_eq!(map.markers.len(), 32);
    assert_eq!(map.markers[&5].length, 0.5 * LENGTH);
    for (id, m) in &map.markers {
        let shift = (m.pose.translation - truth[id].translation).norm();
        let angle = m.pose.rotation.angle_to(&truth[id].rotation);
        assert!(
            shift < 0.015 && angle < 0.02,
            "marker {id}: {shift} m, {angle}"
        );
    }
    let kept = map.markers[&9].pose.translation - truth[&9].translation;
    assert!(kept.norm() < 1e-12);
}

/// The map has the least sum of squared pixel distances: along each direction
/// of every pose, the minimum of the parabola through three sums computed here
/// is where the map is, or nearer to it than a hundredth of its uncertainty.
#[test]
fn a_map_has_the_least_squares_poses() {
    let mut rig = [camera(); 2];
    rig[1].cam_from_rig = Pose {
        rotation: turned(0.3, Vector3::y()),
        translation: Vector3::new(-0.2, 0.01, 0.05),
    };
    let scene = board(&room(4), LENGTH);
    let frames = see(&scene, &rig, &walk(24), &mut Noise::new(9));
    let map = build_marker_map(&frames, &rig, &MarkerMapOptions::new(LENGTH)).unwrap();
    let h = LENGTH / 2.0;
    let square = [[-h, h], [h, h], [h, -h], [-h, -h]].map(|[x, y]| Point3::new(x, y, 0.0));

    let sum = |markers: &BTreeMap<usize, Pose>, poses: &[Pose]| -> f64 {
        let mut sum = 0.0;
        for (t, frame) in map.frames.iter().enumerate() {
            for &(c, id) in frame.iter().flat_map(|f| &f.used) {
                let camera = &rig[c];
                let to_camera = (camera.cam_from_rig)
                    .compose(&poses[t])
                    .compose(&markers[&id]);
                let seen = frames[t][c].iter().find(|m| m.id == id).unwrap();
                let object = square.map(|p| to_camera.transform_point(&p));
                let k = &camera.intrinsics;
                for (p, seen) in object.iter().zip(seen.corners) {
                    let (x, y) = camera.lens.distort(p.x / p.z, p.y / p.z);
                    let (dx, dy) = (k.fx * x + k.cx - seen.0, k.fy * y + k.cy - seen.1);
                    sum += dx * dx + dy * dy;
                }
            }
        }
        sum
    };
    let markers: BTreeMap<usize, Pose> = map.markers.iter().map(|(&id, m)| (id, m.pose)).collect();
    let poses: Vec<Pose> = (map.frames.iter())
        .map(|f| f.as_ref().map_or(Pose::identity(), |f| f.pose))
        .collect();
    let least = sum(&markers, &poses);
    let count = map.markers.values().map(|m| m.sightings).sum::<usize>();
    assert!((map.rms_error - (least / (4 * count) as f64).sqrt()).abs() < 1e-9);

    let step = 1e-5;
    let moved = |pose: &Pose, axis: usize, by: f64| {
        let mut pose = *pose;
        let along = Vector3::ith(axis % 3, by);
        if axis < 3 {
            pose.rotation = UnitQuaternion::from_scaled_axis(along) * pose.rotation;
        } else {
            pose.translation += along;
        }
        pose
    };
    let check = |what: &str, sum_at: &dyn Fn(f64) -> f64| {
        let (before, after) = (sum_at(-step), sum_at(step));
        let slope = (after - before) / (2.0 * step);
        let curvature = (after + before - 2.0 * least) / (step * step);
        // In standard deviations, for corners with a noise of 0.3 pixels.
        let off = slope / curvature.sqrt() / 0.3;
        assert!(off.abs() < 0.01, "{what} is off by {off}");
    };
    let origin = origin(&map);
    for axis in 0..6 {
        for &id in markers.keys().filter(|&&id| id != origin) {
            check(&format!("marker {id}, axis {axis}"), &|by| {
                let mut markers = markers.clone();
                markers.insert(id, moved(&markers[&id], axis, by));
                sum(&markers, &poses)
            });
        }
        for t in (0..poses.len()).filter(|&t| map.frames[t].is_some()) {
            check(&format!("frame {t}, axis {axis}"), &|by| {
                let mut poses = poses.clone();
                poses[t] = moved(&poses[t], axis, by);
                sum(&markers, &poses)
            });
        }
    }
}

/// The unit of length does not matter: the map only grows with it.
#[test]
fn the_unit_of_length_does_not_matter() {
    let (scene, cameras) = (board(&room(4), LENGTH), [camera()]);
    let frames = see(&scene, &cameras, &walk(24), &mut Noise::new(8));
    let build = |unit: f64| {
        build_marker_map(&frames, &cameras, &MarkerMapOptions::new(unit * LENGTH)).unwrap()
    };
    let expected = build(1.0);
    for unit in [1e-6, 1e9] {
        let map = build(unit);
        assert_eq!(map.markers.len(), expected.markers.len());
        for (a, b) in map.markers.values().zip(expected.markers.values()) {
            let shift = (a.pose.translation / unit - b.pose.translation).norm();
            let angle = a.pose.rotation.angle_to(&b.pose.rotation);
            assert!(
                shift < 1e-5 && angle < 1e-5,
                "{unit:e}: {shift:e}, {angle:e}"
            );
        }
    }
}

#[test]
fn the_number_of_threads_does_not_matter() {
    let frames = see(
        &board(&room(4), LENGTH),
        &[camera()],
        &walk(60),
        &mut Noise::new(9),
    );
    let with = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        pool.unwrap().install(|| {
            let options = MarkerMapOptions::new(LENGTH);
            build_marker_map(&frames, &[camera()], &options).unwrap()
        })
    };
    let (one, four) = (with(1), with(4));
    assert_eq!(one.rms_error.to_bits(), four.rms_error.to_bits());
    for (a, b) in one.markers.values().zip(four.markers.values()) {
        assert_eq!(a.pose.translation, b.pose.translation);
        assert_eq!(a.pose.rotation, b.pose.rotation);
    }
}

#[test]
fn impossible_input_is_an_error() {
    let frames = see(
        &board(&room(2), LENGTH),
        &[camera()],
        &walk(4),
        &mut Noise::new(9),
    );
    let build =
        |frames: &Frames, cameras: &[MountedCamera<Distortion>], options: &MarkerMapOptions| {
            build_marker_map(frames, cameras, options).is_ok()
        };
    let good = MarkerMapOptions::new(LENGTH);
    assert!(build(&frames, &[camera()], &good));
    assert!(!build(&frames, &[camera(), camera()], &good));
    assert!(!build(&vec![vec![Vec::new()]; 3], &[camera()], &good));
    assert!(!build(&frames, &[camera()], &MarkerMapOptions::new(0.0)));
    let mut options = good.clone();
    options.max_error = f64::NAN;
    assert!(!build(&frames, &[camera()], &options));
    let mut options = good.clone();
    options.known.insert(99, Pose::identity());
    assert!(!build(&frames, &[camera()], &options));
    let mut options = good;
    let nowhere = Pose::new(Matrix3::identity(), Vector3::new(f64::NAN, 0.0, 0.0));
    options.known.insert(0, nowhere);
    assert!(!build(&frames, &[camera()], &options));
}
