//! COLMAP's binary model.
//!
//! The expected files are built here byte by byte in the order COLMAP's
//! `reconstruction_io_binary.cc` writes them, not with this crate's writer, so
//! a mistake shared by reader and writer cannot hide.

use cv_core::Pose;
use cv_io::datasets::colmap::*;
use nalgebra::{Point3, UnitQuaternion, Vector3};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

struct TempFile(PathBuf);

impl TempFile {
    fn new(bytes: &[u8]) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("retina_colmap_{}_{n}.bin", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        Self(path)
    }

    fn bytes(&self) -> Vec<u8> {
        std::fs::read(&self.0).unwrap()
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

macro_rules! le {
    ($($v:expr),* $(,)?) => {{
        let mut out: Vec<u8> = Vec::new();
        $(out.extend($v.to_le_bytes());)*
        out
    }};
}

fn cameras_file() -> Vec<u8> {
    [
        le![2u64],
        le![
            1u32, 1i32, 640u64, 480u64, 500.0f64, 510.0f64, 320.0f64, 240.0f64
        ],
        le![7u32, 4i32, 1920u64, 1080u64],
        le![
            1000.0f64, 1001.0f64, 960.0f64, 540.0f64, 0.1f64, -0.2f64, 0.001f64, 0.002f64
        ],
    ]
    .concat()
}

/// Rotation by 90 degrees about z, world to camera: `(x, y, z) -> (-y, x, z)`.
fn images_file() -> Vec<u8> {
    let h = std::f64::consts::FRAC_1_SQRT_2;
    [
        le![2u64],
        le![3u32, h, 0.0f64, 0.0f64, h, 1.0f64, 2.0f64, 3.0f64, 1u32],
        b"dir/a b.jpg\0".to_vec(),
        le![2u64, 10.5f64, 20.25f64, 42u64, 30.0f64, 40.0f64, u64::MAX],
        le![
            4u32, 1.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 7u32
        ],
        b"b.jpg\0".to_vec(),
        le![0u64],
    ]
    .concat()
}

fn points_file() -> Vec<u8> {
    [
        le![2u64],
        le![42u64, 1.5f64, -2.5f64, 1e-3f64, 255u8, 128u8, 0u8, 0.75f64],
        le![2u64, 3u32, 0u32, 4u32, 9u32],
        le![
            u64::MAX - 1,
            0.0f64,
            0.0f64,
            0.0f64,
            1u8,
            2u8,
            3u8,
            -1.0f64,
            0u64
        ],
    ]
    .concat()
}

#[test]
fn cameras_read_and_write_back_to_the_same_bytes() {
    let file = TempFile::new(&cameras_file());
    let cameras = read_cameras_binary(&file.0).unwrap();
    assert_eq!(cameras.len(), 2);
    assert_eq!((cameras[0].id, cameras[0].model.as_str()), (1, "PINHOLE"));
    let k = cameras[0].intrinsics.unwrap();
    assert_eq!(
        (k.fx, k.fy, k.cx, k.cy, k.width, k.height),
        (500.0, 510.0, 320.0, 240.0, 640, 480)
    );
    assert_eq!((cameras[1].id, cameras[1].model.as_str()), (7, "OPENCV"));
    assert_eq!(
        cameras[1].params,
        [1000.0, 1001.0, 960.0, 540.0, 0.1, -0.2, 0.001, 0.002]
    );
    assert!(cameras[1].intrinsics.is_none());

    let out = TempFile::new(&[]);
    write_cameras_binary(&out.0, &cameras).unwrap();
    assert_eq!(out.bytes(), cameras_file());
}

#[test]
fn image_poses_are_camera_to_world() {
    let file = TempFile::new(&images_file());
    let images = read_images_binary(&file.0).unwrap();
    assert_eq!(images.len(), 2);
    let a = &images[0];
    assert_eq!((a.id, a.camera_id, a.name.as_str()), (3, 1, "dir/a b.jpg"));
    // The camera centre is -R^T t, with R^T the turn by -90 degrees.
    assert!((a.pose.translation - Vector3::new(-2.0, 1.0, -3.0)).norm() < 1e-12);
    assert_eq!(
        a.points2d[0],
        Point2D {
            x: 10.5,
            y: 20.25,
            point3d_id: 42
        }
    );
    assert_eq!(a.points2d[1].point3d_id, -1);
    assert_eq!(images[1].name, "b.jpg");
    assert!(images[1].points2d.is_empty());

    // Inverting twice may move the last bit of the pose, and nothing else.
    let out = TempFile::new(&[]);
    write_images_binary(&out.0, &images).unwrap();
    let (written, original) = (out.bytes(), images_file());
    assert_eq!(written.len(), original.len());
    assert_eq!(written[8..12], original[8..12]);
    assert_eq!(written[68..], original[68..]);
}

#[test]
fn points_read_and_write_back_to_the_same_bytes() {
    let file = TempFile::new(&points_file());
    let points = read_points3d_binary(&file.0).unwrap();
    assert_eq!(
        points[0],
        Point3D {
            id: 42,
            position: Point3::new(1.5, -2.5, 1e-3),
            color: [255, 128, 0],
            error: 0.75,
            track: vec![(3, 0), (4, 9)],
        }
    );
    assert_eq!((points[1].id, points[1].error), (u64::MAX - 1, -1.0));

    let out = TempFile::new(&[]);
    write_points3d_binary(&out.0, &points).unwrap();
    assert_eq!(out.bytes(), points_file());
}

/// Text and binary forms of one model must load to the same values.
#[test]
fn binary_and_text_agree() {
    let pose = Pose::from_quat_translation(
        UnitQuaternion::from_euler_angles(0.1, -0.7, 2.0),
        Vector3::new(0.3, -4.0, 1.25),
    );
    let image = Image {
        id: 1,
        pose,
        camera_id: 2,
        name: "x.png".into(),
        points2d: vec![],
    };
    let (bin, txt) = (TempFile::new(&[]), TempFile::new(&[]));
    write_images_binary(&bin.0, std::slice::from_ref(&image)).unwrap();
    write_images_text(&txt.0, &[image]).unwrap();
    let (a, b) = (
        read_images_binary(&bin.0).unwrap(),
        read_images_text(&txt.0).unwrap(),
    );
    assert_eq!(a[0].pose.translation, b[0].pose.translation);
    assert_eq!(a[0].pose.rotation, b[0].pose.rotation);
}

#[test]
fn an_empty_model_reads_as_empty() {
    let file = TempFile::new(&le![0u64]);
    assert!(read_cameras_binary(&file.0).unwrap().is_empty());
    assert!(read_images_binary(&file.0).unwrap().is_empty());
    assert!(read_points3d_binary(&file.0).unwrap().is_empty());
}

/// A file cut anywhere is an error, never a panic or a shorter model.
#[test]
fn every_truncation_is_an_error() {
    for cut in 0..cameras_file().len() {
        let file = TempFile::new(&cameras_file()[..cut]);
        assert!(
            read_cameras_binary(&file.0).is_err(),
            "cameras cut at {cut}"
        );
    }
    for cut in 0..images_file().len() {
        let file = TempFile::new(&images_file()[..cut]);
        assert!(read_images_binary(&file.0).is_err(), "images cut at {cut}");
    }
    for cut in 0..points_file().len() {
        let file = TempFile::new(&points_file()[..cut]);
        assert!(
            read_points3d_binary(&file.0).is_err(),
            "points cut at {cut}"
        );
    }
    let file = TempFile::new(&[cameras_file(), vec![0]].concat());
    assert!(read_cameras_binary(&file.0).is_err(), "trailing byte");
}

/// Each count sizes an allocation. A hostile one must be refused up front.
#[test]
fn hostile_counts_are_refused_before_allocating() {
    let patched = |mut bytes: Vec<u8>, at: usize, count: u64| {
        bytes[at..at + 8].copy_from_slice(&count.to_le_bytes());
        TempFile::new(&bytes)
    };
    let refused = |result: cv_core::Result<()>| {
        let message = result.unwrap_err().to_string();
        assert!(message.contains("declares"), "{message}");
    };
    // Offset of the observation count of the first image: header, fixed part, name.
    let observations = 8 + 64 + 12;
    let track = 8 + 8 + 24 + 3 + 8;
    for count in [u64::MAX, 1 << 40, 1000] {
        refused(read_cameras_binary(&patched(cameras_file(), 0, count).0).map(drop));
        refused(read_images_binary(&patched(images_file(), 0, count).0).map(drop));
        refused(read_images_binary(&patched(images_file(), observations, count).0).map(drop));
        refused(read_points3d_binary(&patched(points_file(), 0, count).0).map(drop));
        refused(read_points3d_binary(&patched(points_file(), track, count).0).map(drop));
    }
}

#[test]
fn unusable_values_are_errors() {
    let camera = |model: i32, width: u64, fx: f64| {
        TempFile::new(&le![
            1u64, 1u32, model, width, 480u64, fx, 510.0f64, 320.0f64, 240.0f64
        ])
    };
    assert!(read_cameras_binary(&camera(1, 640, 500.0).0).is_ok());
    for (model, width, fx) in [
        (-1, 640, 500.0),
        (18, 640, 500.0),
        (1, 0, 500.0),
        (1, 1 << 33, 500.0),
        (1, 640, f64::NAN),
        (1, 640, -1.0),
    ] {
        assert!(
            read_cameras_binary(&camera(model, width, fx).0).is_err(),
            "model {model} width {width} fx {fx}"
        );
    }

    let mut zero_quaternion = images_file();
    zero_quaternion[12..44].fill(0);
    assert!(read_images_binary(&TempFile::new(&zero_quaternion).0).is_err());

    let out = TempFile::new(&[]);
    let mut camera = read_cameras_binary(&TempFile::new(&cameras_file()).0)
        .unwrap()
        .remove(0);
    camera.params.pop();
    assert!(write_cameras_binary(&out.0, std::slice::from_ref(&camera)).is_err());
    camera.model = "NOT_A_MODEL".into();
    assert!(write_cameras_binary(&out.0, &[camera]).is_err());
    let mut image = read_images_binary(&TempFile::new(&images_file()).0)
        .unwrap()
        .remove(0);
    image.name = "a\0b".into();
    assert!(write_images_binary(&out.0, &[image]).is_err());
}
