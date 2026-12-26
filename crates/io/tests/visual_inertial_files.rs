//! IMU samples, sensor calibration and exposure times of the EuRoC and TUM-VI
//! datasets, from files with made-up numbers in the layout of the real ones.

use cv_core::Pose;
use cv_io::datasets::{euroc, kalibr, tum};
use nalgebra::{Point3, Rotation3, Vector3};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

struct TempFile(PathBuf);

impl TempFile {
    fn new(text: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("retina_vi_{}_{n}", std::process::id()));
        std::fs::write(&path, text).unwrap();
        Self(path)
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Camera to body: 90 degrees about z, then 5, -2 and 1 cm.
const CAMERA: &str = "\
# General sensor definitions.
sensor_type: camera
comment: VI-Sensor cam0 (MT9M034)

# Sensor extrinsics wrt. the body-frame.
T_BS:
  cols: 4
  rows: 4
  data: [0.0, -1.0, 0.0, 0.05,
         1.0, 0.0, 0.0, -0.02,
         0.0, 0.0, 1.0, 0.01,
         0.0, 0.0, 0.0, 1.0]

# Camera specific definitions.
rate_hz: 20
resolution: [752, 480]
camera_model: pinhole
intrinsics: [458.654, 457.296, 367.215, 248.375] #fu, fv, cu, cv
distortion_model: radial-tangential
distortion_coefficients: [-0.28, 0.07, 0.0002, 1.76187114e-05]
";

const IMU: &str = "\
#Default imu sensor yaml file
sensor_type: imu
comment: VI-Sensor IMU (ADIS16448)

# Sensor extrinsics wrt. the body-frame.
T_BS:
  cols: 4
  rows: 4
  data: [1.0, 0.0, 0.0, 0.0,
         0.0, 1.0, 0.0, 0.0,
         0.0, 0.0, 1.0, 0.0,
         0.0, 0.0, 0.0, 1.0]
rate_hz: 200

# inertial sensor noise model parameters (static)
gyroscope_noise_density: 1.6968e-04     # [ rad / s / sqrt(Hz) ]   ( gyro \"white noise\" )
gyroscope_random_walk: 1.9393e-05       # [ rad / s^2 / sqrt(Hz) ] ( gyro bias diffusion )
accelerometer_noise_density: 2.0000e-3  # [ m / s^2 / sqrt(Hz) ]   ( accel \"white noise\" )
accelerometer_random_walk: 3.0000e-3    # [ m / s^3 / sqrt(Hz) ].  ( accel bias diffusion )
";

/// Camera 0 is turned by 180 degrees about x and sits at (0.1, 0.2, 0.3) of the
/// IMU; camera 1 is 0.1 m further along the x axis of camera 0.
const CHAIN: &str = "\
cam0:
  T_cam_imu:
  - [1.0, 0.0, 0.0, -0.1]
  - [0.0, -1.0, 0.0, 0.2]
  - [0.0, 0.0, -1.0, 0.3]
  - [0.0, 0.0, 0.0, 1.0]
  cam_overlaps: [1]
  camera_model: pinhole
  distortion_coeffs: [0.0034, 0.0007, -0.002, 0.0002]
  distortion_model: equidistant
  intrinsics: [190.97, 190.97, 254.93, 256.89]
  resolution: [512, 512]
  rostopic: /cam0/image_raw
  timeshift_cam_imu: -0.0001
cam1:
  T_cn_cnm1:
  - [1.0, 0.0, 0.0, -0.1]
  - [0.0, 1.0, 0.0, 0.0]
  - [0.0, 0.0, 1.0, 0.0]
  - [0.0, 0.0, 0.0, 1.0]
  camera_model: omni
  distortion_coeffs: [0.1, 0.2, 0.3, 0.4]
  distortion_model: radtan
  intrinsics: [1.2, 533.1, 532.4, 253.6, 257.0]
  resolution: [512, 512]
  rostopic: /cam1/image_raw
";

fn assert_maps(pose: &Pose, from: [f64; 3], to: [f64; 3]) {
    let got = pose.transform_point(&Point3::from(from));
    assert!(
        (got - Point3::from(to)).norm() < 1e-15,
        "{got} is not {to:?}"
    );
}

#[test]
fn imu_samples() {
    // With spaces and Windows line ends, which some exports have.
    let file = TempFile::new(
        "#timestamp [ns],w_RS_S_x [rad s^-1],...,a_RS_S_z [m s^-2]\r\n\
         1403636579758555392,-0.1,0.147,0.028,8.18,-0.38,-2.51\r\n\
         1403636579763555585, 1e-3, 0, 0, 0, 0, 9.81\r\n",
    );
    let samples = euroc::read_imu(&file.0).unwrap();
    assert_eq!(samples.len(), 2);
    let sample = euroc::ImuSample {
        timestamp_ns: 1_403_636_579_758_555_392,
        angular_velocity: Vector3::new(-0.1, 0.147, 0.028),
        acceleration: Vector3::new(8.18, -0.38, -2.51),
    };
    assert_eq!(samples[0], sample);
    // An f64 would round this time to a multiple of 256.
    assert_eq!(samples[1].timestamp_ns, 1_403_636_579_763_555_585);
    assert_eq!(samples[1].angular_velocity.x, 1e-3);

    for text in [
        "1,2,3,4,5,6",
        "1,2,3,4,5,6,7,8",
        "1,2,3,4,5,6,x",
        "1.5,2,3,4,5,6,7",
        "7",
    ] {
        assert!(
            euroc::read_imu(TempFile::new(text).0.as_path()).is_err(),
            "{text}"
        );
    }
}

#[test]
fn trajectories_of_motion_capture_and_ground_truth() {
    // 90 degrees about z, w first, not quite of unit length.
    let pose = "1520530308199447626,1,2,3,0.70710,0,0,0.70710";
    for text in [pose.to_owned(), format!("{pose},1,2,3,4,5,6,7,8,9")] {
        let file = TempFile::new(&format!("#timestamp [ns], p_RS_R_x [m], ...\n{text}\n"));
        let [sample] = euroc::read_trajectory(&file.0).unwrap()[..] else {
            panic!("one pose expected");
        };
        assert_eq!(sample.timestamp_ns, 1_520_530_308_199_447_626);
        assert_maps(&sample.pose, [1.0, 0.0, 0.0], [1.0, 3.0, 3.0]);
    }
    for text in ["1,1,2,3,1,0,0", "1,1,2,3,0,0,0,0"] {
        assert!(
            euroc::read_trajectory(&TempFile::new(text).0).is_err(),
            "{text}"
        );
    }
}

#[test]
fn camera_sensor() {
    let camera = euroc::read_camera_sensor(&TempFile::new(CAMERA).0).unwrap();
    assert_maps(&camera.pose, [0.0; 3], [0.05, -0.02, 0.01]);
    assert_maps(&camera.pose, [1.0, 0.0, 0.0], [0.05, 0.98, 0.01]);
    assert_eq!(camera.rate_hz, Some(20.0));
    assert_eq!((camera.width, camera.height), (752, 480));
    let k = camera.intrinsics.unwrap();
    assert_eq!(
        (k.fx, k.fy, k.cx, k.cy),
        (458.654, 457.296, 367.215, 248.375)
    );
    assert_eq!((k.width, k.height), (752, 480));
    let d = camera.brown_conrady().unwrap();
    assert_eq!(
        (d.k1, d.k2, d.p1, d.p2, d.k3),
        (-0.28, 0.07, 0.0002, 1.76187114e-05, 0.0)
    );
    assert!(camera.fisheye().is_none());
}

#[test]
fn imu_sensor() {
    let imu = euroc::read_imu_sensor(&TempFile::new(IMU).0).unwrap();
    assert_maps(&imu.pose, [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]);
    assert_eq!(imu.rate_hz, 200.0);
    assert_eq!(imu.gyroscope_noise_density, 1.6968e-4);
    assert_eq!(imu.gyroscope_random_walk, 1.9393e-5);
    assert_eq!(imu.accelerometer_noise_density, 2e-3);
    assert_eq!(imu.accelerometer_random_walk, 3e-3);
}

#[test]
fn camera_chain_of_kalibr() {
    let cameras = kalibr::read_camera_chain(&TempFile::new(CHAIN).0).unwrap();
    assert_eq!(cameras.len(), 2);
    let c = &cameras[0];
    assert_maps(&c.sensor.pose, [0.0; 3], [0.1, 0.2, 0.3]);
    assert_maps(&c.sensor.pose, [0.0, 0.0, 1.0], [0.1, 0.2, -0.7]);
    assert_eq!(c.time_offset, Some(-0.0001));
    assert_eq!(c.sensor.intrinsics.unwrap().cx, 254.93);
    let d = c.sensor.fisheye().unwrap();
    assert_eq!((d.k1, d.k2, d.k3, d.k4), (0.0034, 0.0007, -0.002, 0.0002));

    // Through camera 0, since the file does not relate camera 1 to the IMU.
    let c = &cameras[1];
    assert_maps(&c.sensor.pose, [0.0; 3], [0.2, 0.2, 0.3]);
    assert_eq!(c.time_offset, None);
    // The first number is the mirror offset, so this is no pinhole camera.
    assert!(c.sensor.intrinsics.is_none());
    assert_eq!(c.sensor.params, [1.2, 533.1, 532.4, 253.6, 257.0]);

    // The files of OpenVINS have the inverse under another name. This rotation
    // is its own inverse, so only the position changes.
    let inverse = CHAIN
        .replace("T_cam_imu", "T_imu_cam")
        .replacen("0.0, -0.1]", "0.0, 0.1]", 1);
    let cameras = kalibr::read_camera_chain(TempFile::new(&inverse).0.as_path()).unwrap();
    assert_maps(&cameras[0].sensor.pose, [0.0; 3], [0.1, 0.2, 0.3]);

    // Calibrated without an IMU: the first camera is the origin.
    let start = CHAIN.find("  T_cam_imu").unwrap();
    let end = CHAIN.find("  cam_overlaps").unwrap();
    let alone = format!("{}{}", &CHAIN[..start], &CHAIN[end..]);
    let cameras = kalibr::read_camera_chain(&TempFile::new(&alone).0).unwrap();
    assert_maps(&cameras[0].sensor.pose, [0.0; 3], [0.0; 3]);
    assert_maps(&cameras[1].sensor.pose, [0.0; 3], [0.1, 0.0, 0.0]);
}

/// The same chain as PyYAML 5.1 and newer writes it by default: no brackets.
#[test]
fn camera_chain_without_brackets() {
    let mut text = String::new();
    for line in CHAIN.lines() {
        let Some((start, row)) = line.strip_suffix(']').and_then(|l| l.split_once('[')) else {
            text += &format!("{line}\n");
            continue;
        };
        // `- [1, 2]` becomes `- - 1` and `  - 2`; `key: [1, 2]` one item a line.
        let (first, other) = match start.strip_suffix("- ") {
            Some(indent) => (format!("{start}- "), format!("{indent}  - ")),
            None => (format!("{}\n  - ", start.trim_end()), "  - ".into()),
        };
        text += &format!("{first}{}\n", row.replace(", ", &format!("\n{other}")));
    }
    assert!(
        text.contains("  T_cam_imu:\n  - - 1.0\n    - 0.0\n    - 0.0\n    - -0.1\n  - - 0.0\n")
    );
    assert!(text.contains("  resolution:\n  - 512\n  - 512\n"));

    let expected = kalibr::read_camera_chain(&TempFile::new(CHAIN).0).unwrap();
    let cameras = kalibr::read_camera_chain(&TempFile::new(&text).0).unwrap();
    assert_eq!(cameras.len(), 2);
    for (got, expected) in cameras.iter().zip(&expected) {
        let (got, expected) = (&got.sensor, &expected.sensor);
        assert_eq!(got.pose.rotation, expected.pose.rotation);
        assert_eq!(got.pose.translation, expected.pose.translation);
        assert_eq!(got.params, expected.params);
        assert_eq!(got.distortion, expected.distortion);
        assert_eq!((got.width, got.height), (512, 512));
    }
}

#[test]
fn imu_noise_of_kalibr() {
    let input = "\
rostopic: /imu0
update_rate: 200.0  # Hz
accelerometer_noise_density: 0.0028
accelerometer_random_walk: 0.00086
gyroscope_noise_density: 0.00016
gyroscope_random_walk: 2.2e-05
";
    let nested = input
        .lines()
        .fold("imu0:\n".to_owned(), |out, l| out + "  " + l + "\n");
    let output = nested
        + "  T_i_b:\n\
        \x20 - [1.0, 0.0, 0.0, 0.5]\n  - [0.0, 1.0, 0.0, 0.0]\n\
        \x20 - [0.0, 0.0, 1.0, 0.0]\n  - [0.0, 0.0, 0.0, 1.0]\n";
    for (text, x) in [(input, 0.0), (output.as_str(), -0.5)] {
        let imu = kalibr::read_imu_config(&TempFile::new(text).0).unwrap();
        assert_eq!((imu.rate_hz, imu.gyroscope_random_walk), (200.0, 2.2e-5));
        assert_eq!(imu.accelerometer_random_walk, 0.00086);
        assert_maps(&imu.pose, [0.0; 3], [x, 0.0, 0.0]);
    }
}

#[test]
fn damaged_calibration_is_an_error() {
    let camera = |from: &str, to: &str| {
        let text = CAMERA.replacen(from, to, 1);
        assert_ne!(text, CAMERA, "{from}");
        let error = euroc::read_camera_sensor(&TempFile::new(&text).0);
        error.expect_err(to).to_string()
    };
    for (from, to, message) in [
        ("resolution: [752, 480]", "", "resolution"),
        ("[752, 480]", "[752]", "resolution"),
        ("[752, 480]", "[752.5, 480]", "size"),
        ("[752, 480]", "[752, 480", "line"),
        ("[458.654, ", "[", "4 numbers"),
        ("458.654", "-458.654", "fx"),
        ("458.654", "nan", "finite"),
        ("1.76187114e-05]", "]", "coefficients"),
        ("[0.0, -1.0,", "[0.0, -2.0,", "rotation"),
        ("0.0, 0.0, 0.0, 1.0]", "0.0, 0.0, 0.0, 2.0]", "last row"),
        ("0.0, 0.0, 0.0, 1.0]", "0.0, 0.0, 1.0]", "16 numbers"),
        ("T_BS", "T_SB", "T_BS"),
    ] {
        let error = camera(from, to);
        assert!(error.contains(message), "{to:?}: {error}");
    }
    // Whatever is cut off the end: an error, except within the last line.
    for cut in 0..CAMERA.find("distortion_coefficients").unwrap() {
        let file = TempFile::new(&CAMERA[..cut]);
        assert!(euroc::read_camera_sensor(&file.0).is_err(), "{cut} bytes");
    }

    let imu = TempFile::new(&IMU.replace("1.6968e-04", "-1.6968e-04"));
    assert!(euroc::read_imu_sensor(&imu.0).is_err());
    for text in [
        CHAIN.replace("cam1:", "cam2:"),
        CHAIN.replace("  T_cn_cnm1:", "  T_other:"),
        CHAIN.replace("cam0:", "camera:").replace("cam1:", "other:"),
        String::new(),
    ] {
        assert!(kalibr::read_camera_chain(&TempFile::new(&text).0).is_err());
    }
}

#[test]
fn exposure_times() {
    let file = TempFile::new(
        "# id timestamp[s] exposure[ms]\n\
         1520530308199447626 1520530308.199447 1.25\n\
         00001 0.5 0\n\
         00002 1.5\n",
    );
    let images = tum::read_exposures(&file.0).unwrap();
    let entry = |id: &str, timestamp, exposure| tum::ExposureEntry {
        id: id.into(),
        timestamp,
        exposure,
    };
    let expected = [
        entry("1520530308199447626", 1520530308.199447, Some(1.25)),
        entry("00001", 0.5, None),
        entry("00002", 1.5, None),
    ];
    assert_eq!(images, expected);
    for text in ["1", "1 2 3 4", "1 x 3", "1 2 -3", "1 2 inf"] {
        assert!(
            tum::read_exposures(&TempFile::new(text).0).is_err(),
            "{text}"
        );
    }
}

/// Six digits, as most tools print them, are a rotation; a scale is not.
#[test]
fn rounded_rotations_are_accepted() {
    let truth = Rotation3::from_euler_angles(0.3, -0.7, 1.9);
    let m = truth.matrix();
    let rows: Vec<String> = (0..3)
        .map(|i| format!("{:.6}, {:.6}, {:.6}, 0", m[(i, 0)], m[(i, 1)], m[(i, 2)]))
        .collect();
    let start = CAMERA.find("[0.0, -1.0").unwrap();
    let end = CAMERA.find("# Camera specific").unwrap();
    let text = format!(
        "{}[{}, 0, 0, 0, 1]\n{}",
        &CAMERA[..start],
        rows.join(", "),
        &CAMERA[end..]
    );
    let camera = euroc::read_camera_sensor(&TempFile::new(&text).0).unwrap();
    let error = camera.pose.rotation_matrix() - m;
    assert!(error.amax() < 1e-6, "{error}");
}
