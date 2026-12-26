//! `sensor.yaml` of the cameras and the IMU of a sequence.

use crate::datasets::colmap::check_intrinsics_values;
use crate::datasets::rotation_from_rows;
use crate::datasets::yaml::Map;
use cv_core::{CameraIntrinsics, Distortion, Error, FisheyeDistortion, Pose, Result};
use nalgebra::Vector3;
use std::path::Path;

/// Calibration of one camera.
#[derive(Debug, Clone)]
pub struct CameraSensor {
    /// Camera to body, `T_BS` of the file. The translation is where the camera
    /// sits in the body frame, which is the frame of the IMU.
    pub pose: Pose,
    /// Frames per second, if the file names it.
    pub rate_hz: Option<f64>,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Name of the camera model, such as `pinhole`.
    pub model: String,
    /// Parameters of the camera model, in the order of the file.
    pub params: Vec<f64>,
    /// Pinhole intrinsics, for the model `pinhole` only.
    pub intrinsics: Option<CameraIntrinsics>,
    /// Name of the distortion model, such as `radial-tangential`.
    pub distortion_model: String,
    /// Coefficients of the distortion model, in the order of the file.
    pub distortion: Vec<f64>,
}

impl CameraSensor {
    /// The lens as a [`Distortion`]: for the models `radial-tangential` and
    /// `radtan`, and without coefficients for `none`.
    pub fn brown_conrady(&self) -> Option<Distortion> {
        match (self.distortion_model.as_str(), self.distortion.as_slice()) {
            ("radial-tangential" | "radtan", &[k1, k2, p1, p2]) => {
                Some(Distortion::new(k1, k2, p1, p2, 0.0))
            }
            ("radial-tangential" | "radtan", &[k1, k2, p1, p2, k3]) => {
                Some(Distortion::new(k1, k2, p1, p2, k3))
            }
            ("none", _) => Some(Distortion::none()),
            _ => None,
        }
    }

    /// The lens as a [`FisheyeDistortion`], for the model `equidistant`.
    pub fn fisheye(&self) -> Option<FisheyeDistortion> {
        match (self.distortion_model.as_str(), self.distortion.as_slice()) {
            ("equidistant", &[k1, k2, k3, k4]) => Some(FisheyeDistortion::new(k1, k2, k3, k4)),
            _ => None,
        }
    }

    /// Read the entries that EuRoC and Kalibr share.
    pub(in crate::datasets) fn from_map(
        map: &Map,
        pose: Pose,
        distortion_key: &str,
    ) -> Result<Self> {
        let error = |what: String| Error::ParseError(format!("{}: {what}", map.ctx));
        let size = map.numbers("resolution")?;
        let &[width, height] = size.as_slice() else {
            return Err(error(format!("resolution needs 2 numbers, found {size:?}")));
        };
        if [width, height]
            .iter()
            .any(|v| v.fract() != 0.0 || *v < 1.0 || *v > f64::from(u32::MAX))
        {
            return Err(error(format!("{width}x{height} is not an image size")));
        }
        let (width, height) = (width as u32, height as u32);

        let model = map.text("camera_model")?.to_owned();
        let params = map.numbers("intrinsics")?;
        let intrinsics = if model == "pinhole" {
            let &[fx, fy, cx, cy] = params.as_slice() else {
                return Err(error(format!(
                    "intrinsics of a pinhole camera are 4 numbers, found {}",
                    params.len()
                )));
            };
            check_intrinsics_values(&map.ctx, &[(fx, "fx"), (fy, "fy")])?;
            Some(CameraIntrinsics::new(fx, fy, cx, cy, width, height))
        } else {
            None
        };

        let distortion_model = map.text("distortion_model")?.to_owned();
        let distortion = if map.contains(distortion_key) {
            map.numbers(distortion_key)?
        } else if distortion_model == "none" {
            Vec::new()
        } else {
            return Err(error(format!("no entry {distortion_key:?}")));
        };
        let known: &[usize] = match distortion_model.as_str() {
            "radial-tangential" | "radtan" => &[4, 5],
            "equidistant" => &[4],
            _ => &[],
        };
        if !known.is_empty() && !known.contains(&distortion.len()) {
            return Err(error(format!(
                "{distortion_model} needs {known:?} coefficients, found {}",
                distortion.len()
            )));
        }
        Ok(Self {
            pose,
            rate_hz: map.optional_number("rate_hz")?,
            width,
            height,
            model,
            params,
            intrinsics,
            distortion_model,
            distortion,
        })
    }
}

/// Calibration of the IMU, with the noise that a filter or a preintegration
/// needs.
#[derive(Debug, Clone, Copy)]
pub struct ImuSensor {
    /// IMU to body, `T_BS` of the file. The identity in EuRoC, where the IMU is
    /// the body.
    pub pose: Pose,
    /// Samples per second.
    pub rate_hz: f64,
    /// White noise of the gyroscope in rad/s/sqrt(Hz).
    pub gyroscope_noise_density: f64,
    /// Random walk of the gyroscope bias in rad/s^2/sqrt(Hz).
    pub gyroscope_random_walk: f64,
    /// White noise of the accelerometer in m/s^2/sqrt(Hz).
    pub accelerometer_noise_density: f64,
    /// Random walk of the accelerometer bias in m/s^3/sqrt(Hz).
    pub accelerometer_random_walk: f64,
}

impl ImuSensor {
    /// Read the entries that EuRoC and Kalibr share.
    pub(in crate::datasets) fn from_map(map: &Map, pose: Pose, rate_key: &str) -> Result<Self> {
        let not_negative = |key: &str| match map.number(key)? {
            v if v >= 0.0 => Ok(v),
            v => Err(Error::ParseError(format!(
                "{}: {key} is negative: {v}",
                map.ctx
            ))),
        };
        Ok(Self {
            pose,
            rate_hz: not_negative(rate_key)?,
            gyroscope_noise_density: not_negative("gyroscope_noise_density")?,
            gyroscope_random_walk: not_negative("gyroscope_random_walk")?,
            accelerometer_noise_density: not_negative("accelerometer_noise_density")?,
            accelerometer_random_walk: not_negative("accelerometer_random_walk")?,
        })
    }
}

/// Read the `sensor.yaml` of a camera, such as `mav0/cam0/sensor.yaml`.
///
/// # Example
/// ```
/// use cv_io::datasets::euroc::read_camera_sensor;
///
/// # fn main() -> cv_core::Result<()> {
/// let path = std::env::temp_dir().join(format!("sensor_doc_{}.yaml", std::process::id()));
/// std::fs::write(&path, "\
/// T_BS:
///   cols: 4
///   rows: 4
///   data: [0.0, -1.0, 0.0, 0.05,
///          1.0,  0.0, 0.0, 0.00,
///          0.0,  0.0, 1.0, 0.01,
///          0.0,  0.0, 0.0, 1.0]
/// rate_hz: 20
/// resolution: [752, 480]
/// camera_model: pinhole
/// intrinsics: [458.0, 457.0, 367.0, 248.0] # fu, fv, cu, cv
/// distortion_model: radial-tangential
/// distortion_coefficients: [-0.28, 0.07, 0.0002, 0.00002]
/// ")?;
/// let camera = read_camera_sensor(&path)?;
/// assert_eq!(camera.pose.translation.x, 0.05);
/// assert_eq!(camera.intrinsics.unwrap().fx, 458.0);
/// assert_eq!(camera.brown_conrady().unwrap().k1, -0.28);
/// # std::fs::remove_file(&path).ok();
/// # Ok(())
/// # }
/// ```
pub fn read_camera_sensor<P: AsRef<Path>>(path: P) -> Result<CameraSensor> {
    let map = Map::read(path.as_ref())?;
    let pose = pose_from_matrix(&map.map("T_BS")?, "data")?;
    CameraSensor::from_map(&map, pose, "distortion_coefficients")
}

/// Read the `sensor.yaml` of the IMU, `mav0/imu0/sensor.yaml`.
pub fn read_imu_sensor<P: AsRef<Path>>(path: P) -> Result<ImuSensor> {
    let map = Map::read(path.as_ref())?;
    let pose = pose_from_matrix(&map.map("T_BS")?, "data")?;
    ImuSensor::from_map(&map, pose, "rate_hz")
}

/// A pose from 16 numbers, the rows of a 4x4 matrix.
pub(in crate::datasets) fn pose_from_matrix(map: &Map, key: &str) -> Result<Pose> {
    let ctx = format!("{}: {key}", map.ctx);
    let values = map.numbers(key)?;
    let Ok([a, b, c, x, d, e, f, y, g, h, i, z, bottom @ ..]) = <[f64; 16]>::try_from(values)
    else {
        return Err(Error::ParseError(format!(
            "{ctx}: a 4x4 matrix needs 16 numbers"
        )));
    };
    if bottom != [0.0, 0.0, 0.0, 1.0] {
        return Err(Error::ParseError(format!(
            "{ctx}: the last row is {bottom:?}, not [0, 0, 0, 1]"
        )));
    }
    let rotation = rotation_from_rows([a, b, c, d, e, f, g, h, i], &ctx)?;
    Ok(Pose::from_quat_translation(rotation, Vector3::new(x, y, z)))
}
