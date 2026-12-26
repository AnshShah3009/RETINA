//! COLMAP models with rigs and frames, and whole model folders.
//!
//! `fixtures/colmap_rig` was written by pycolmap 4.2.1 with
//! `fixtures/pycolmap_rig.py`, which also gives the numbers expected here.

use cv_core::{Error, Pose};
use cv_io::datasets::colmap::*;
use nalgebra::{Point3, UnitQuaternion, Vector3};
use std::f64::consts::FRAC_PI_2;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("retina_rig_{}_{n}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const NAMES: [&str; 5] = ["cameras", "images", "points3D", "rigs", "frames"];

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/colmap_rig")
}

/// The files of the fixture with this extension, alone in a folder.
fn copy_of_fixture(extension: &str) -> TempDir {
    let dir = TempDir::new();
    for name in NAMES {
        let file = format!("{name}.{extension}");
        std::fs::copy(fixture().join(&file), dir.0.join(&file)).unwrap();
    }
    dir
}

fn assert_pose(got: &Pose, rotation: UnitQuaternion<f64>, translation: [f64; 3]) {
    let shift = (got.translation - Vector3::from(translation)).norm();
    assert!(shift < 1e-14, "{} is not {translation:?}", got.translation);
    assert!(got.rotation.angle_to(&rotation) < 1e-14);
}

fn about(axis: nalgebra::UnitVector3<f64>, angle: f64) -> UnitQuaternion<f64> {
    UnitQuaternion::from_axis_angle(&axis, angle)
}

#[test]
fn a_model_of_colmap_reads_with_its_rig_and_frames() {
    for extension in ["bin", "txt"] {
        let dir = copy_of_fixture(extension);
        let model = Model::read(&dir.0).unwrap();
        assert_eq!(model.cameras.len(), 2, "{extension}");
        assert_eq!(model.cameras[1].model, "OPENCV_FISHEYE");
        assert_eq!(model.points[2].position, Point3::new(2.0, -2.0, 6.0));
        assert_eq!(model.points[1].track, [(21, 1), (22, 1), (23, 1), (24, 1)]);

        let [rig] = model.rigs.as_slice() else {
            panic!("{} rigs", model.rigs.len());
        };
        assert_eq!(rig.id, 5);
        let sensors: Vec<_> = rig.sensors.iter().map(|s| s.sensor).collect();
        let imu = SensorId {
            kind: SensorKind::Imu,
            id: 9,
        };
        assert_eq!(sensors, [SensorId::camera(1), SensorId::camera(2), imu]);
        let id = UnitQuaternion::identity();
        assert_pose(&rig.sensor_pose(sensors[0]).unwrap(), id, [0.0; 3]);
        // The file has the inverse: +90 degrees and (0, 0, 0.5).
        let turned = about(Vector3::y_axis(), -FRAC_PI_2);
        assert_pose(
            &rig.sensor_pose(sensors[1]).unwrap(),
            turned,
            [0.5, 0.0, 0.0],
        );
        assert!(rig.sensor_pose(imu).is_none());
        assert!(rig.sensor_pose(SensorId::camera(9)).is_none());

        assert_eq!(model.frames.len(), 2);
        let frame = &model.frames[1];
        assert_eq!((frame.id, frame.rig_id), (12, 5));
        // Of rig-from-world, +90 degrees about z and (1, 2, 3).
        let turned = about(Vector3::z_axis(), -FRAC_PI_2);
        assert_pose(&frame.pose, turned, [-2.0, 1.0, -3.0]);
        let data = |camera, data_id| FrameData {
            sensor: SensorId::camera(camera),
            data_id,
        };
        assert_eq!(frame.data, [data(1, 23), data(2, 24)]);
        // Camera 2 is half a metre along x of the rig, which is -y in the world.
        assert_eq!(model.images[3].id, 24);
        let camera_2 = turned * about(Vector3::y_axis(), -FRAC_PI_2);
        assert_pose(&model.images[3].pose, camera_2, [-2.0, 0.5, -3.0]);
        model.check().unwrap();
    }
}

#[test]
fn a_model_writes_back_to_what_colmap_wrote() {
    let model = Model::read(fixture()).unwrap();
    let out = TempDir::new();
    model.write_binary(&out.0).unwrap();
    for name in ["cameras.bin", "points3D.bin"] {
        let read = |dir: &Path| std::fs::read(dir.join(name)).unwrap();
        assert_eq!(read(&out.0), read(&fixture()), "{name}");
    }
    // Poses are inverted twice, so the last bit may differ: compare the length
    // and the numbers.
    let ours = read_rigs_binary(out.0.join("rigs.bin")).unwrap();
    let theirs = read_rigs_binary(fixture().join("rigs.bin")).unwrap();
    for (a, b) in ours[0].sensors.iter().zip(&theirs[0].sensors) {
        assert_eq!((a.sensor, a.pose.is_some()), (b.sensor, b.pose.is_some()));
        if let (Some(a), Some(b)) = (a.pose, b.pose) {
            assert_pose(&a, b.rotation, b.translation.into());
        }
    }
    for name in ["rigs.bin", "frames.bin", "images.bin"] {
        let length = |dir: &Path| std::fs::metadata(dir.join(name)).unwrap().len();
        assert_eq!(length(&out.0), length(&fixture()), "{name}");
    }

    let text = TempDir::new();
    model.write_text(&text.0).unwrap();
    let again = Model::read(&text.0).unwrap();
    assert_eq!(again.points, model.points);
    for (a, b) in again.frames.iter().zip(&model.frames) {
        assert_eq!((a.id, a.rig_id, &a.data), (b.id, b.rig_id, &b.data));
        assert_pose(&a.pose, b.pose.rotation, b.pose.translation.into());
    }
}

/// COLMAP reads such a model as one rig per camera and one frame per image.
#[test]
fn a_model_without_rigs_gets_trivial_ones_when_it_is_written() {
    let mut model = Model::read(fixture()).unwrap();
    model.rigs.clear();
    model.frames.clear();
    // What an earlier model left behind must not survive.
    let out = copy_of_fixture("bin");
    model.write_binary(&out.0).unwrap();
    let again = Model::read(&out.0).unwrap();
    let ids: Vec<_> = again.rigs.iter().map(|r| r.id).collect();
    assert_eq!(ids, [1, 2]);
    let ids: Vec<_> = again.frames.iter().map(|f| (f.id, f.rig_id)).collect();
    assert_eq!(ids, [(21, 1), (22, 2), (23, 1), (24, 2)]);
    for (a, b) in again.images.iter().zip(&model.images) {
        assert_pose(&a.pose, b.pose.rotation, b.pose.translation.into());
    }

    let old = copy_of_fixture("bin");
    for name in ["rigs.bin", "frames.bin"] {
        std::fs::remove_file(old.0.join(name)).unwrap();
    }
    let old = Model::read(&old.0).unwrap();
    assert!(old.rigs.is_empty() && old.frames.is_empty());
    assert_eq!(old.images.len(), 4);
}

/// COLMAP ignores the pose of an image that is in a frame, so a model whose
/// images were moved without their frames must not be written.
#[test]
fn frames_give_the_poses() {
    let mut model = Model::read(fixture()).unwrap();
    let right = model.images[0].pose;
    model.images[0].pose.translation.x += 0.01;
    let out = TempDir::new();
    let error = model.write_binary(&out.0).unwrap_err().to_string();
    assert!(error.contains("image 21"), "{error}");
    assert!(!out.0.join("cameras.bin").exists());

    // The same mismatch in files: the frame wins.
    let dir = copy_of_fixture("bin");
    write_images_binary(dir.0.join("images.bin"), &model.images).unwrap();
    let read = Model::read(&dir.0).unwrap();
    assert_pose(
        &read.images[0].pose,
        right.rotation,
        right.translation.into(),
    );
}

#[test]
fn parts_that_do_not_fit_together_are_errors() {
    type Damage = (&'static str, fn(&mut Model));
    let damages: [Damage; 14] = [
        ("camera 1 occurs twice", |m| m.cameras[1].id = 1),
        ("image 21 occurs twice", |m| m.images[1].id = 21),
        ("point 1 occurs twice", |m| m.points[1].id = 1),
        ("image 22 refers to camera 3", |m| m.images[1].camera_id = 3),
        ("rig 5 refers to camera 7", |m| {
            m.rigs[0].sensors[1].sensor.id = 7
        }),
        ("frame 11 refers to rig 6", |m| m.frames[0].rig_id = 6),
        ("frame 11 refers to camera on its rig 3", |m| {
            m.frames[0].data[0].sensor.id = 3;
        }),
        ("image 21 is in two frames", |m| {
            m.frames[1].data[0].data_id = 21
        }),
        // pycolmap 4.2.1 reads both, but cannot count the observations or write
        // the model: "The reconstruction object is broken".
        ("frame 12 refers to image 24", |m| {
            m.images.pop();
            m.points.clear();
        }),
        ("frame 11 refers to image 4294967317", |m| {
            m.frames[0].data[0].data_id = (1 << 32) + 21;
        }),
        ("no frame has image 22", |m| {
            m.frames[0].data.pop();
        }),
        ("observation 9 of image 21, which does not exist", |m| {
            m.points[0].track[0].1 = 9;
        }),
        ("observation 0 of image 77, which does not exist", |m| {
            m.points[0].track[0].0 = 77;
        }),
        ("observation 1 of image 21, which belongs to point 2", |m| {
            m.points[0].track[0].1 = 1;
        }),
    ];
    for (message, damage) in damages {
        let mut model = Model::read(fixture()).unwrap();
        damage(&mut model);
        let error = model.check().unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)));
        assert!(error.to_string().contains(message), "{error}\n{message}");
    }
    assert!(Model::read(TempDir::new().0.join("nothing")).is_err());
}

#[test]
fn every_truncation_of_rigs_and_frames_is_an_error() {
    let dir = TempDir::new();
    let path = dir.0.join("cut");
    let read = |name: &str| std::fs::read(fixture().join(name)).unwrap();
    let rigs = read("rigs.bin");
    for n in 0..rigs.len() {
        std::fs::write(&path, &rigs[..n]).unwrap();
        assert!(read_rigs_binary(&path).is_err(), "{n} bytes");
    }
    let frames = read("frames.bin");
    for n in 0..frames.len() {
        std::fs::write(&path, &frames[..n]).unwrap();
        assert!(read_frames_binary(&path).is_err(), "{n} bytes");
    }
    // In text, every line that lost a field.
    type Check = fn(&Path) -> bool;
    let checks: [(&str, Check); 2] = [
        ("rigs.txt", |p| read_rigs_text(p).is_err()),
        ("frames.txt", |p| read_frames_text(p).is_err()),
    ];
    for (name, fails) in checks {
        let text = String::from_utf8(read(name)).unwrap();
        let line = text.lines().find(|l| !l.starts_with('#')).unwrap();
        let fields: Vec<_> = line.split(' ').collect();
        for n in 1..fields.len() {
            std::fs::write(&path, fields[..n].join(" ")).unwrap();
            assert!(fails(&path), "{name} with {n} fields");
        }
        std::fs::write(&path, format!("{line} 1")).unwrap();
        assert!(fails(&path), "{name} with a field too many");
    }
}

#[test]
fn hostile_counts_and_flags_are_errors() {
    let dir = TempDir::new();
    let path = dir.0.join("bad.bin");
    let good = std::fs::read(fixture().join("rigs.bin")).unwrap();
    // The counts of rigs and sensors, the sensor type and the flag of the pose.
    for (at, value) in [
        (0, 0xff),
        (7, 0xff),
        (15, 0xff),
        (12, 0x7f),
        (16, 2),
        (32, 2),
    ] {
        let mut bytes = good.clone();
        bytes[at] = value;
        std::fs::write(&path, bytes).unwrap();
        assert!(read_rigs_binary(&path).is_err(), "byte {at}");
    }
    let mut frames = std::fs::read(fixture().join("frames.bin")).unwrap();
    // The number of data ids of the first frame.
    frames[8 + 4 + 4 + 56 + 3] = 0xff;
    std::fs::write(&path, frames).unwrap();
    assert!(read_frames_binary(&path).is_err());
}

#[test]
fn a_reference_sensor_away_from_the_origin_is_an_error() {
    let mut model = Model::read(fixture()).unwrap();
    let dir = TempDir::new();
    let mut moved = Pose::identity();
    moved.translation.x = 1.0;
    for pose in [None, Some(moved)] {
        model.rigs[0].sensors[0].pose = pose;
        assert!(write_rigs_binary(dir.0.join("a"), &model.rigs).is_err());
        assert!(write_rigs_text(dir.0.join("a"), &model.rigs).is_err());
        // Before anything is written, so that no half of a model stays behind.
        assert!(model.write_binary(&dir.0).is_err());
        assert!(!dir.0.join("cameras.bin").exists());
    }
}

/// A line that was cut off lost parameters of its lens, silently until now.
#[test]
fn a_camera_with_missing_parameters_is_an_error() {
    let dir = TempDir::new();
    let path = dir.0.join("cameras.txt");
    for (line, good) in [
        ("1 OPENCV 640 480 500 500 320 240 0.1 0.01 0 0", true),
        ("1 OPENCV 640 480 500 500 320 240 0.1", false),
        ("1 SIMPLE_RADIAL 640 480 500 320 240", false),
        ("1 PINHOLE 640 480 500 500 320 240 0", false),
        ("1 SOMETHING_NEW 640 480 500", true),
    ] {
        std::fs::write(&path, line).unwrap();
        assert_eq!(read_cameras_text(&path).is_ok(), good, "{line}");
    }
}
