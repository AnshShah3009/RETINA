//! Calibration written by Kalibr, <https://github.com/ethz-asl/kalibr>.
//!
//! [`read_camera_chain`] reads `camchain.yaml` and `camchain-imucam.yaml`, and
//! [`read_imu_config`] the noise of the IMU. The TUM-VI dataset ships both.
//!
//! ```text
//! cam0:
//!   T_cam_imu:
//!   - [-0.99, ..., 0.04]
//!   - ...
//!   camera_model: pinhole
//!   distortion_coeffs: [0.003, 0.0007, -0.002, 0.0002]
//!   distortion_model: equidistant
//!   intrinsics: [190.9, 190.9, 254.9, 256.8]
//!   resolution: [512, 512]
//!   timeshift_cam_imu: 0.0
//! cam1:
//!   T_cn_cnm1: ...
//! ```

use crate::datasets::euroc::{CameraSensor, ImuSensor, pose_from_matrix};
use crate::datasets::yaml::Map;
use cv_core::{Error, Pose, Result};
use std::path::Path;

/// One camera of a chain.
#[derive(Debug, Clone)]
pub struct KalibrCamera {
    /// The camera. [`CameraSensor::pose`] maps from the camera to the IMU, or to
    /// `cam0` if the cameras were calibrated without an IMU. That is the inverse
    /// of `T_cam_imu` in the file and the same as `T_BS` in EuRoC.
    pub sensor: CameraSensor,
    /// Seconds to add to the time of an image to get the time of the IMU, if
    /// the calibration found it.
    pub time_offset: Option<f64>,
}

/// Read a camera chain, from `cam0` upwards.
///
/// A camera without `T_cam_imu` gets its pose from `T_cn_cnm1`, which is
/// relative to the camera before. The inverse `T_imu_cam`, which OpenVINS writes
/// instead of `T_cam_imu`, is understood too.
///
/// # Errors
/// If a camera is damaged, or if the numbers of the cameras have a gap.
pub fn read_camera_chain<P: AsRef<Path>>(path: P) -> Result<Vec<KalibrCamera>> {
    let map = Map::read(path.as_ref())?;
    let mut cameras: Vec<KalibrCamera> = Vec::new();
    while map.contains(&format!("cam{}", cameras.len())) {
        let camera = map.map(&format!("cam{}", cameras.len()))?;
        let pose = if camera.contains("T_cam_imu") {
            pose_from_matrix(&camera, "T_cam_imu")?.inverse()
        } else if camera.contains("T_imu_cam") {
            pose_from_matrix(&camera, "T_imu_cam")?
        } else if let Some(previous) = cameras.last() {
            let from_previous = pose_from_matrix(&camera, "T_cn_cnm1")?;
            previous.sensor.pose.compose(&from_previous.inverse())
        } else {
            Pose::identity()
        };
        cameras.push(KalibrCamera {
            sensor: CameraSensor::from_map(&camera, pose, "distortion_coeffs")?,
            time_offset: camera.optional_number("timeshift_cam_imu")?,
        });
    }
    let found = (map.entries.iter())
        .filter(|(key, _)| key.starts_with("cam"))
        .count();
    if cameras.is_empty() || found != cameras.len() {
        return Err(Error::ParseError(format!(
            "{}: the cameras are not cam0, cam1 and so on without a gap",
            map.ctx
        )));
    }
    Ok(cameras)
}

/// Read the noise of an IMU: the file that Kalibr takes as input, or the entry
/// `imu0` of the one it writes.
pub fn read_imu_config<P: AsRef<Path>>(path: P) -> Result<ImuSensor> {
    let mut map = Map::read(path.as_ref())?;
    if map.contains("imu0") {
        map = map.map("imu0")?;
    }
    // Only in the output, and the identity for the first IMU.
    let pose = if map.contains("T_i_b") {
        pose_from_matrix(&map, "T_i_b")?.inverse()
    } else {
        Pose::identity()
    };
    ImuSensor::from_map(&map, pose, "update_rate")
}
