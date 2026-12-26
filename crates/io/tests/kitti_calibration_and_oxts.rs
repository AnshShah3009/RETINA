//! KITTI calibration files and GPS/IMU records.
//!
//! The files are written here from known transforms, with the seven digits of
//! KITTI's own. The numbers "of pykitti" are what pykitti 0.3.1 computes from
//! the same text.

use cv_io::datasets::kitti::*;
use nalgebra::{Matrix3, Matrix3x4, Point3, Rotation3, Vector3};
use std::fmt::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("retina_kitti_{}_{n}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let path = self.0.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, text).unwrap();
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn numbers(values: &[f64]) -> String {
    values.iter().fold(String::new(), |mut out, v| {
        write!(out, " {v:.6e}").unwrap();
        out
    })
}

/// The entries row by row.
fn rows<const C: usize>(m: &nalgebra::SMatrix<f64, 3, C>) -> Vec<f64> {
    m.row_iter()
        .flat_map(|r| r.iter().copied().collect::<Vec<_>>())
        .collect()
}

fn rotation(roll: f64, pitch: f64, yaw: f64) -> Matrix3<f64> {
    *Rotation3::from_euler_angles(roll, pitch, yaw).matrix()
}

/// Laser scanner (x forward, z up) to camera (z forward, y down), nearly.
fn velodyne_rotation() -> Matrix3<f64> {
    let axes = Matrix3::new(0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0);
    rotation(0.01, -0.02, 0.015) * axes
}

const VELODYNE_POSITION: [f64; 3] = [-0.004, -0.076, -0.27];
const CAMERA_X: [f64; 4] = [0.0, -0.54, 0.06, -0.47];

fn projection(camera: usize) -> Matrix3x4<f64> {
    let i = camera as f64;
    #[rustfmt::skip]
    let p = Matrix3x4::new(
        720.0, 0.0, 610.0, 720.0 * CAMERA_X[camera],
        0.0, 720.0, 173.0, 0.02 * i,
        0.0, 0.0, 1.0, 0.001 * i,
    );
    p
}

fn camera_file() -> String {
    let mut out = String::from("calib_time: 02-Jan-2020 13:57:47\ncorner_dist: 9.950000e-02\n");
    for (camera, x) in CAMERA_X.into_iter().enumerate() {
        let i = camera as f64;
        let k = [
            980.0 + i,
            0.0,
            690.0 + i,
            0.0,
            975.0 + i,
            245.0 - i,
            0.0,
            0.0,
            1.0,
        ];
        let entries: [(&str, Vec<f64>); 8] = [
            ("S", vec![1392.0, 512.0]),
            ("K", k.to_vec()),
            ("D", vec![-0.37 + 0.01 * i, 0.2, 0.001, -0.002, -0.07]),
            ("R", rows(&rotation(0.001 * i, -0.002 * i, 0.003 * i))),
            ("T", vec![x, 0.001 * i, -0.002 * i]),
            ("S_rect", vec![1242.0, 375.0]),
            ("R_rect", rows(&rotation(0.004, -0.008 + 0.002 * i, 0.01))),
            ("P_rect", rows(&projection(camera))),
        ];
        for (name, values) in entries {
            writeln!(out, "{name}_{camera:02}:{}", numbers(&values)).unwrap();
        }
    }
    out
}

fn rigid_file(r: &Matrix3<f64>, t: [f64; 3]) -> String {
    format!(
        "calib_time: 02-Jan-2020 13:57:47\nR:{}\nT:{}\ndelta_f: 0 0\ndelta_c: 0 0\n",
        numbers(&rows(r)),
        numbers(&t)
    )
}

fn raw_folder() -> TempDir {
    let dir = TempDir::new();
    dir.write("calib_cam_to_cam.txt", &camera_file());
    dir.write(
        "calib_velo_to_cam.txt",
        &rigid_file(&velodyne_rotation(), VELODYNE_POSITION),
    );
    dir.write(
        "calib_imu_to_velo.txt",
        &rigid_file(&rotation(0.015, 0.002, 0.0008), [-0.81, 0.32, -0.8]),
    );
    dir
}

/// A `calib.txt` of the odometry, object or tracking benchmark.
fn benchmark_file(keys: &[(&str, String)]) -> String {
    let mut out = String::new();
    for camera in 0..4 {
        writeln!(out, "P{camera}:{}", numbers(&rows(&projection(camera)))).unwrap();
    }
    for (key, value) in keys {
        writeln!(out, "{key}{value}").unwrap();
    }
    out
}

fn transform(r: &Matrix3<f64>, t: Vector3<f64>) -> String {
    numbers(&rows(&Matrix3x4::from_columns(&[
        r.column(0).into(),
        r.column(1).into(),
        r.column(2).into(),
        t,
    ])))
}

/// A laser point 10 m ahead, and its pixel in camera 2 according to pykitti.
const LASER_POINT: Point3<f64> = Point3::new(10.0, 2.0, -1.0);
const PIXEL: [f64; 2] = [443.19435209323757, 227.17177382928065];

#[test]
fn raw_calibration_projects_laser_points_like_pykitti() {
    let calibration = read_raw_calibration(&raw_folder().0).unwrap();
    let to_camera = calibration.velodyne_to_rectified().unwrap();
    let pixel = calibration
        .project(2, &to_camera.transform_point(&LASER_POINT))
        .unwrap();
    // The entries are rounded to 5e-8 and pykitti does not orthonormalise them.
    assert!(
        (pixel.x - PIXEL[0]).hypot(pixel.y - PIXEL[1]) < 1e-4,
        "{pixel}"
    );

    // The same from the matrices that the files were made of.
    let p = velodyne_rotation() * LASER_POINT + Vector3::from(VELODYNE_POSITION);
    let p = projection(2) * (rotation(0.004, -0.008, 0.01) * p).to_homogeneous();
    assert!((pixel.x - p.x / p.z).hypot(pixel.y - p.y / p.z) < 1e-4);

    let behind = Point3::new(-10.0, 2.0, -1.0);
    assert!(
        calibration
            .project(2, &to_camera.transform_point(&behind))
            .is_none()
    );

    let imu = calibration.imu_to_velodyne.unwrap();
    let p = to_camera.compose(&imu).transform_point(&LASER_POINT);
    // T_cam0_imu of pykitti.
    let expected = Point3::new(-2.6419528320881493, 1.5219531029010855, 8.870707025455562);
    assert!((p - expected).norm() < 2e-6, "{p}");
}

/// The colour cameras of KITTI sit 2.7 mm off the plane of the grey ones, which
/// also moves the first number of the last column of P, by cx times as much.
#[test]
fn baseline_is_the_distance_along_x_between_the_cameras() {
    let k = Matrix3::new(721.5, 0.0, 609.5, 0.0, 721.5, 172.8, 0.0, 0.0, 1.0);
    // Camera 0 seen from each camera.
    let offsets = [
        Vector3::zeros(),
        Vector3::new(-0.54, 0.0, 0.0),
        Vector3::new(0.06, -0.0004, 0.0027),
        Vector3::new(-0.47, 0.002, -0.0051),
    ];
    let mut text = String::new();
    for (camera, t) in offsets.iter().enumerate() {
        let p = k * Matrix3x4::new(1.0, 0.0, 0.0, t.x, 0.0, 1.0, 0.0, t.y, 0.0, 0.0, 1.0, t.z);
        let p: Vec<String> = rows(&p).iter().map(|v| format!("{v:.12e}")).collect();
        writeln!(text, "P{camera}: {}", p.join(" ")).unwrap();
    }
    let dir = TempDir::new();
    let c = read_calibration(dir.write("calib.txt", &text)).unwrap();
    for (left, right, expected) in [(0, 1, 0.54), (0, 2, -0.06), (2, 3, 0.53), (3, 2, -0.53)] {
        let baseline = c.baseline(left, right);
        assert!(
            (baseline - expected).abs() < 1e-12,
            "{left} to {right}: {baseline}"
        );
    }
}

#[test]
fn raw_cameras_have_their_lens_and_place() {
    let cameras = read_raw_cameras(raw_folder().0.join("calib_cam_to_cam.txt")).unwrap();
    assert_eq!(cameras.len(), 4);
    let c = &cameras[3];
    let k = c.intrinsics;
    assert_eq!((k.fx, k.fy, k.cx, k.cy), (983.0, 978.0, 693.0, 242.0));
    assert_eq!((k.width, k.height), (1392, 512));
    assert_eq!(c.rectified_size, (1242, 375));
    let d = c.distortion;
    assert_eq!(
        (d.k1, d.k2, d.p1, d.p2, d.k3),
        (-0.34, 0.2, 0.001, -0.002, -0.07)
    );
    assert_eq!(
        c.from_camera0.translation,
        Vector3::new(-0.47, 0.003, -0.006)
    );
    let error = c.from_camera0.rotation_matrix() - rotation(0.003, -0.006, 0.009);
    assert!(error.amax() < 1e-7, "{error}");
    let error = c.rectification.to_rotation_matrix().matrix() - rotation(0.004, -0.002, 0.01);
    assert!(error.amax() < 1e-7, "{error}");
    assert!((c.projection - projection(3)).amax() < 1e-12);
}

/// The three benchmarks name the same transforms differently. The odometry one
/// has the rectification inside `Tr`.
#[test]
fn every_benchmark_gives_the_same_camera() {
    let dir = TempDir::new();
    let rect = rotation(0.004, -0.008, 0.01);
    let (r, t) = (velodyne_rotation(), Vector3::from(VELODYNE_POSITION));
    let imu = transform(
        &rotation(0.015, 0.002, 0.0008),
        Vector3::new(-0.81, 0.32, -0.8),
    );
    let odometry = benchmark_file(&[("Tr:", transform(&(rect * r), rect * t))]);
    let object = benchmark_file(&[
        ("R0_rect:", numbers(&rows(&rect))),
        ("Tr_velo_to_cam:", transform(&r, t)),
        ("Tr_imu_to_velo:", imu.clone()),
    ]) + "\n";
    let tracking = benchmark_file(&[
        ("R_rect", numbers(&rows(&rect))),
        ("Tr_velo_cam", transform(&r, t)),
        ("Tr_imu_velo", imu),
    ]);
    for (name, text, has_imu) in [
        ("odometry", odometry, false),
        ("object", object, true),
        ("tracking", tracking, true),
    ] {
        let c = read_calibration(dir.write(name, &text)).unwrap();
        let p = c
            .velodyne_to_rectified()
            .unwrap()
            .transform_point(&LASER_POINT);
        let pixel = c.project(2, &p).unwrap();
        assert!(
            (pixel.x - PIXEL[0]).hypot(pixel.y - PIXEL[1]) < 1e-4,
            "{name}: {pixel}"
        );
        assert_eq!(c.imu_to_velodyne.is_some(), has_imu, "{name}");
        let k = c.intrinsics(2, 1242, 375);
        assert_eq!(
            (k.fx, k.fy, k.cx, k.cy, k.width),
            (720.0, 720.0, 610.0, 173.0, 1242)
        );
    }
    // Without a laser scanner it is still a stereo camera.
    let c = read_calibration(dir.write("cameras", &benchmark_file(&[]))).unwrap();
    assert!(c.velodyne_to_rectified().is_none());
}

#[test]
fn damaged_calibration_is_an_error() {
    let dir = TempDir::new();
    let good = benchmark_file(&[("Tr:", transform(&velodyne_rotation(), Vector3::zeros()))]);
    let lines: Vec<&str> = good.lines().collect();
    let refuse = |name: &str, text: String, message: &str| {
        let error = read_calibration(dir.write("calib.txt", &text))
            .expect_err(name)
            .to_string();
        assert!(error.contains(message), "{name}: {error}");
    };
    refuse("no P3", good.replace("P3", "P9"), "no entry \"P3\"");
    refuse("twice", good.replace("P3", "P2"), "second entry \"P2\"");
    refuse(
        "cut",
        good[..good.len() - 20].to_owned(),
        "line 5: Tr: expected 12 numbers, found 11",
    );
    refuse("word", good.replacen("7.2", "x.2", 1), "line 1");
    refuse("nan", good.replacen("7.200000e2", "nan", 1), "line 1");
    refuse("negative", good.replacen("7.2", "-7.2", 1), "fx");
    let scaled = transform(&(velodyne_rotation() * 1.001), Vector3::zeros());
    refuse(
        "scale",
        benchmark_file(&[("Tr:", scaled)]),
        "not a proper rotation",
    );
    refuse("empty", String::new(), "P0");
    // Losing the end of the file at any place is noticed, but for the last
    // digits of the last number and for a whole optional line.
    for cut in 0..lines[..4].join("\n").len() - 10 {
        let path = dir.write("cut.txt", &good[..cut]);
        assert!(read_calibration(path).is_err(), "{cut} bytes");
    }

    let raw = camera_file();
    for key in [
        "S_02",
        "K_02",
        "D_02",
        "R_02",
        "T_02",
        "S_rect_02",
        "R_rect_02",
        "P_rect_02",
    ] {
        let text = raw.replace(&format!("{key}:"), "X_02:");
        assert!(
            read_raw_cameras(dir.write("cam.txt", &text)).is_err(),
            "{key}"
        );
    }
    let text = raw.replacen("1.392000e3", "1.392500e3", 1);
    assert!(read_raw_cameras(dir.write("cam.txt", &text)).is_err());
    assert!(read_raw_cameras(dir.write("cam.txt", "")).is_err());
    // Without camera 2, camera 3 must not be dropped silently.
    let (start, end) = (raw.find("S_02").unwrap(), raw.find("S_03").unwrap());
    let gap = format!("{}{}", &raw[..start], &raw[end..]);
    assert!(read_raw_cameras(dir.write("cam.txt", &gap)).is_err());
    let one = &raw[..raw.find("S_01").unwrap()];
    dir.write("calib_cam_to_cam.txt", one);
    assert!(
        read_raw_calibration(&dir.0)
            .unwrap_err()
            .to_string()
            .contains("found 1")
    );
}

const REST: &str = "3.5 1.5 3.75 0.125 0.25 0.5 -0.25 9.75 0.375 -0.125 9.625 0.01 0.02 0.03 \
                    0.04 0.05 0.06 0.07 0.08 4 10 4.0 5 6";

fn records() -> [String; 3] {
    [
        "49.0 8.4 112.5 0.02 -0.01 1.25",
        "49.001 8.402 113 -0.03 0.015 1.5",
        "48.99 8.39 110 0.4 -0.3 -3",
    ]
    .map(|place| format!("{place} {REST}\n"))
}

fn oxts_folder() -> TempDir {
    let dir = TempDir::new();
    for (i, record) in records().iter().enumerate() {
        dir.write(&format!("data/{i:010}.txt"), record);
    }
    dir.write(
        "timestamps.txt",
        "2011-09-26 13:02:25.594360375\n2011-09-26 13:02:25.694364421\n\
         2011-09-26 13:02:25.794491424\n",
    );
    dir
}

#[test]
fn records_have_every_field_in_its_place() {
    let (times, records) = read_oxts(&oxts_folder().0).unwrap();
    // 1317042145 is `date -u -d "2011-09-26 13:02:25" +%s`.
    let start = 1_317_042_145_594_360_375;
    assert_eq!(times, [start, start + 100_004_046, start + 200_131_049]);
    let r = records[1];
    assert_eq!(
        (r.latitude, r.longitude, r.altitude),
        (49.001, 8.402, 113.0)
    );
    assert_eq!((r.roll, r.pitch, r.yaw), (-0.03, 0.015, 1.5));
    assert_eq!((r.velocity_north, r.velocity_east), (3.5, 1.5));
    assert_eq!(r.velocity, Vector3::new(3.75, 0.125, 0.25));
    assert_eq!(r.acceleration, Vector3::new(0.5, -0.25, 9.75));
    assert_eq!(r.acceleration_level, Vector3::new(0.375, -0.125, 9.625));
    assert_eq!(r.angular_rate, Vector3::new(0.01, 0.02, 0.03));
    assert_eq!(r.angular_rate_level, Vector3::new(0.04, 0.05, 0.06));
    assert_eq!((r.position_accuracy, r.velocity_accuracy), (0.07, 0.08));
    assert_eq!((r.navigation_status, r.satellites), (4, 10));
    assert_eq!(
        (r.position_mode, r.velocity_mode, r.orientation_mode),
        (4, 5, 6)
    );
}

/// `load_oxts_packets_and_poses` of pykitti on the same records.
#[test]
fn poses_are_those_of_pykitti() {
    #[rustfmt::skip]
    let expected = [
        [0.3153065964085328, -0.9488578879754606, 0.015825886642296783, 0.0,
         0.9489371705200274, 0.3150695189169701, -0.015793816982398512, 0.0,
         0.009999833334166664, 0.019997666768331163, 0.9997500170828264, 0.0],
        [0.07072924388172545, -0.9970779732972349, -0.028859820259280897, 146.06431407516357,
         0.9973827705221366, 0.07025658372818509, 0.0170769291276669, 111.32060833554715,
         -0.01499943750632809, -0.029992125771994164, 0.9994375864786008, 0.5],
        [-0.9457759559629629, 0.24390945050547586, 0.21451345197087346, -730.321570375585,
         -0.13481709304529077, -0.8956032428794426, 0.4239329932508715, -1113.0831764810719,
         0.29552020666133955, 0.3720255519422596, 0.879923176281257, -2.5],
    ];
    let dir = TempDir::new();
    // The tracking benchmark has all records in one file.
    let records = read_oxts_file(dir.write("0000.txt", &records().concat())).unwrap();
    let poses = oxts_poses(&records);
    assert_eq!(poses.len(), 3);
    for (pose, expected) in poses.iter().zip(expected) {
        let e = Matrix3x4::from_row_slice(&expected);
        let error = pose.rotation_matrix() - e.fixed_view::<3, 3>(0, 0);
        assert!(error.amax() < 1e-14, "{error}");
        let error = pose.translation - e.column(3);
        // The projection subtracts numbers of 6e6 m.
        assert!(error.amax() < 1e-8, "{error}");
    }
    assert!(oxts_poses(&[]).is_empty());
}

#[test]
fn damaged_records_are_errors() {
    let dir = oxts_folder();
    let first = records()[0].clone();
    for (name, text) in [
        ("29 fields", first.replacen("49.0 ", "", 1)),
        ("31 fields", first.replacen("49.0 ", "49.0 1 ", 1)),
        ("a word", first.replacen("8.4", "east", 1)),
        ("infinity", first.replacen("8.4", "inf", 1)),
        ("the pole", first.replacen("49.0", "90", 1)),
        ("half a satellite", first.replacen(" 10 ", " 10.5 ", 1)),
        ("nothing", String::new()),
        ("two records", first.repeat(2)),
    ] {
        dir.write("data/0000000001.txt", &text);
        assert!(read_oxts(&dir.0).is_err(), "{name}");
    }
    // One file is gone: the last record would get the time of the second.
    std::fs::remove_file(dir.0.join("data/0000000001.txt")).unwrap();
    let error = read_oxts(&dir.0).unwrap_err().to_string();
    assert!(error.contains("2 records but 3 timestamps"), "{error}");
}

/// Expected values: Python's `datetime.fromisoformat(s + "+00:00").timestamp()`.
#[test]
fn timestamps_are_nanoseconds_since_1970() {
    let dir = TempDir::new();
    for (text, seconds) in [
        ("1970-01-01 00:00:00", 0),
        ("2000-03-01 00:00:00", 951_868_800),
        ("2011-09-26 13:02:25", 1_317_042_145),
        ("2012-02-29 23:59:59", 1_330_559_999),
        ("2100-02-28 12:00:00", 4_107_499_200),
    ] {
        for (fraction, nanoseconds) in [("", 0), (".5", 500_000_000), (".000000001", 1)] {
            let path = dir.write("t.txt", &format!("{text}{fraction}\n"));
            let expected = seconds * 1_000_000_000 + nanoseconds;
            assert_eq!(
                read_timestamps(path).unwrap(),
                [expected],
                "{text}{fraction}"
            );
        }
    }
    for text in [
        "2011-09-26",
        "2011-09-26 13:02",
        "2011-13-26 13:02:25",
        "2011-02-29 13:02:25",
        "2100-02-29 13:02:25",
        "2011-09-00 13:02:25",
        "2011-09-26 24:02:25",
        "2011-09-26 13:02:25.",
        "2011-09-26 13:02:25.1234567891",
        "2011-09-26 13:02:25.-5",
        "+2011-09-26 13:02:25",
        "9999999999-09-26 13:02:25",
        "2300-09-26 13:02:25",
        "1317042145.5",
    ] {
        assert!(read_timestamps(dir.write("t.txt", text)).is_err(), "{text}");
    }
}
