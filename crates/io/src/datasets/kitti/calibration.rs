//! Calibration files of the KITTI benchmarks and of the raw recordings.
//!
//! Every file is a list of `key: numbers`. The keys are those of the readme of
//! each development kit:
//!
//! ```text
//! odometry   P0..P3, Tr
//! object     P0..P3, R0_rect, Tr_velo_to_cam, Tr_imu_to_velo
//! tracking   P0..P3, R_rect, Tr_velo_cam, Tr_imu_velo   (some without the colon)
//! raw        calib_cam_to_cam.txt with S, K, D, R, T, S_rect, R_rect and P_rect
//!            per camera, calib_velo_to_cam.txt and calib_imu_to_velo.txt with
//!            R and T
//! ```

use super::pose_from_rows;
use crate::datasets::colmap::check_intrinsics_values;
use crate::datasets::{data_lines, parse_array, rotation_from_rows};
use cv_core::{CameraIntrinsics, Distortion, Error, Pose, Result};
use nalgebra::{Matrix3x4, Point2, Point3, UnitQuaternion, Vector3};
use std::fs;
use std::path::Path;

/// The calibration of a KITTI benchmark: four rectified cameras (0 and 1 grey,
/// 2 and 3 colour), the laser scanner and the IMU.
///
/// The cameras share one orientation and image plane and differ only by an
/// offset, which is in their projection matrices.
#[derive(Debug, Clone)]
pub struct Calibration {
    /// Projection matrices of the rectified cameras. They map a point in the
    /// rectified frame of camera 0 to the pixels of their camera.
    pub projections: [Matrix3x4<f64>; 4],
    /// Rotation from camera 0 to its rectified frame. The identity for the
    /// odometry benchmark, whose `Tr` contains it already.
    pub rectification: UnitQuaternion<f64>,
    /// Laser scanner to camera 0, before the rectification.
    pub velodyne_to_camera: Option<Pose>,
    /// IMU to laser scanner.
    pub imu_to_velodyne: Option<Pose>,
}

impl Calibration {
    /// Pinhole intrinsics of a rectified camera. The files of the benchmarks do
    /// not contain the image size.
    ///
    /// # Panics
    /// If `camera` is not 0 to 3.
    pub fn intrinsics(&self, camera: usize, width: u32, height: u32) -> CameraIntrinsics {
        let p = &self.projections[camera];
        CameraIntrinsics::new(p[(0, 0)], p[(1, 1)], p[(0, 2)], p[(1, 2)], width, height)
    }

    /// How far camera `right` is to the right of camera `left`, in metres. This
    /// is the baseline of the stereo pair.
    ///
    /// The colour cameras are also about 3 mm further back than the grey ones,
    /// which is taken into account. The common formula `-P[0][3] / P[0][0]`
    /// leaves it out and is 2 mm off for a pair of a grey and a colour camera.
    ///
    /// # Panics
    /// If `left` or `right` is not 0 to 3.
    pub fn baseline(&self, left: usize, right: usize) -> f64 {
        let x = |camera: usize| {
            // P is K [I | t], so its first row ends with fx * tx + cx * tz.
            let p = &self.projections[camera];
            (p[(0, 2)] * p[(2, 3)] - p[(0, 3)]) / p[(0, 0)]
        };
        x(right) - x(left)
    }

    /// Laser scanner to the rectified frame of camera 0, the frame of the
    /// projection matrices and of the ground-truth poses.
    pub fn velodyne_to_rectified(&self) -> Option<Pose> {
        let velodyne = self.velodyne_to_camera?;
        Some(Pose::from_quat_translation(self.rectification, Vector3::zeros()).compose(&velodyne))
    }

    /// Pixel of a camera for a point in the rectified frame of camera 0, or
    /// `None` when the point is not in front of the camera.
    ///
    /// # Panics
    /// If `camera` is not 0 to 3.
    pub fn project(&self, camera: usize, point: &Point3<f64>) -> Option<Point2<f64>> {
        let p = self.projections[camera] * point.to_homogeneous();
        (p.z > 0.0).then(|| Point2::new(p.x / p.z, p.y / p.z))
    }
}

/// One camera of a raw recording, from `calib_cam_to_cam.txt`.
#[derive(Debug, Clone)]
pub struct RawCamera {
    /// Intrinsics and size of the images before rectification.
    pub intrinsics: CameraIntrinsics,
    /// Lens distortion of the images before rectification.
    pub distortion: Distortion,
    /// Camera 0 to this camera, before rectification.
    pub from_camera0: Pose,
    /// Rotation from this camera to its rectified frame.
    pub rectification: UnitQuaternion<f64>,
    /// Projection from the rectified frame of camera 0 to rectified pixels.
    pub projection: Matrix3x4<f64>,
    /// Width and height of the rectified images.
    pub rectified_size: (u32, u32),
}

/// Read the calibration of the odometry, object or tracking benchmark:
/// `calib.txt` of an odometry sequence or `calib/000000.txt` of the others.
///
/// # Errors
/// If one of `P0` to `P3` is missing or has no positive focal length, or if a
/// transform is not a rotation and a translation.
///
/// # Example
/// ```
/// use cv_io::datasets::kitti::read_calibration;
///
/// # fn main() -> cv_core::Result<()> {
/// let path = std::env::temp_dir().join(format!("kitti_doc_{}.txt", std::process::id()));
/// # std::fs::write(&path, "P0: 700 0 600 0 0 700 180 0 0 0 1 0\n\
/// #     P1: 700 0 600 -378 0 700 180 0 0 0 1 0\n\
/// #     P2: 700 0 600 0 0 700 180 0 0 0 1 0\n\
/// #     P3: 700 0 600 0 0 700 180 0 0 0 1 0\n")?;
/// let calibration = read_calibration(&path)?;
/// assert!((calibration.baseline(0, 1) - 0.54).abs() < 1e-12);
/// assert_eq!(calibration.intrinsics(0, 1241, 376).fx, 700.0);
/// # std::fs::remove_file(&path).ok();
/// # Ok(())
/// # }
/// ```
pub fn read_calibration<P: AsRef<Path>>(path: P) -> Result<Calibration> {
    let path = path.as_ref();
    let text = fs::read_to_string(path)?;
    let entries = Entries::parse(&text, path)?;
    let transform = |names: &[&str]| {
        (entries.optional(names)?)
            .map(|(m, ctx)| pose_from_rows(m, &ctx))
            .transpose()
    };
    Ok(Calibration {
        projections: [
            entries.projection("P0")?,
            entries.projection("P1")?,
            entries.projection("P2")?,
            entries.projection("P3")?,
        ],
        rectification: match entries.optional(&["R0_rect", "R_rect"])? {
            Some((m, ctx)) => rotation_from_rows(m, &ctx)?,
            None => UnitQuaternion::identity(),
        },
        velodyne_to_camera: transform(&["Tr", "Tr_velo_to_cam", "Tr_velo_cam"])?,
        imu_to_velodyne: transform(&["Tr_imu_to_velo", "Tr_imu_velo"])?,
    })
}

/// Read the calibration of a raw recording from the folder of its date.
///
/// Combines `calib_cam_to_cam.txt`, `calib_velo_to_cam.txt` and
/// `calib_imu_to_velo.txt`, of which only the first must exist.
///
/// # Errors
/// If a file is damaged or describes fewer than four cameras.
pub fn read_raw_calibration<P: AsRef<Path>>(dir: P) -> Result<Calibration> {
    let dir = dir.as_ref();
    let path = dir.join("calib_cam_to_cam.txt");
    let cameras = read_raw_cameras(&path)?;
    let [c0, c1, c2, c3] = cameras.as_slice() else {
        return Err(Error::ParseError(format!(
            "{}: expected 4 cameras, found {}",
            path.display(),
            cameras.len()
        )));
    };
    let transform = |name: &str| {
        let path = dir.join(name);
        path.exists()
            .then(|| read_rigid_transform(&path))
            .transpose()
    };
    Ok(Calibration {
        projections: [c0.projection, c1.projection, c2.projection, c3.projection],
        rectification: c0.rectification,
        velodyne_to_camera: transform("calib_velo_to_cam.txt")?,
        imu_to_velodyne: transform("calib_imu_to_velo.txt")?,
    })
}

/// Read the cameras of `calib_cam_to_cam.txt`, from camera `00` upwards.
///
/// # Errors
/// If a camera lacks one of its entries or has values that make no camera, or if
/// the numbers of the cameras have a gap.
pub fn read_raw_cameras<P: AsRef<Path>>(path: P) -> Result<Vec<RawCamera>> {
    let path = path.as_ref();
    let text = fs::read_to_string(path)?;
    let entries = Entries::parse(&text, path)?;
    let mut cameras = Vec::new();
    while entries.has_camera(cameras.len()) || cameras.is_empty() {
        cameras.push(entries.raw_camera(cameras.len())?);
    }
    if let Some(later) = (cameras.len()..100).find(|&i| entries.has_camera(i)) {
        return Err(Error::ParseError(format!(
            "{}: has camera {later:02} but not camera {:02}",
            path.display(),
            cameras.len()
        )));
    }
    Ok(cameras)
}

/// Read a file with the entries `R` and `T`: `calib_velo_to_cam.txt` (laser
/// scanner to camera 0) or `calib_imu_to_velo.txt` (IMU to laser scanner).
pub fn read_rigid_transform<P: AsRef<Path>>(path: P) -> Result<Pose> {
    let path = path.as_ref();
    let text = fs::read_to_string(path)?;
    Entries::parse(&text, path)?.rigid("R", "T")
}

/// The `key: value` lines of a file.
struct Entries<'a> {
    path: &'a Path,
    lines: Vec<Entry<'a>>,
}

struct Entry<'a> {
    key: &'a str,
    value: &'a str,
    ctx: String,
}

impl<'a> Entries<'a> {
    fn parse(text: &'a str, path: &'a Path) -> Result<Self> {
        let mut lines: Vec<Entry> = Vec::new();
        for (ctx, line) in data_lines(text, path) {
            // The tracking benchmark leaves out some of the colons.
            let split = line
                .find(|c: char| c == ':' || c.is_whitespace())
                .unwrap_or(line.len());
            let (key, rest) = line.split_at(split);
            if lines.iter().any(|entry| entry.key == key) {
                return Err(Error::ParseError(format!("{ctx}: second entry {key:?}")));
            }
            let value = rest.trim_start_matches(':');
            lines.push(Entry { key, value, ctx });
        }
        Ok(Self { path, lines })
    }

    /// The numbers of the first of these keys that the file has, with a
    /// location for error messages.
    fn optional<const N: usize>(&self, keys: &[&str]) -> Result<Option<([f64; N], String)>> {
        let Some(entry) = self.lines.iter().find(|entry| keys.contains(&entry.key)) else {
            return Ok(None);
        };
        let ctx = format!("{}: {}", entry.ctx, entry.key);
        let numbers = parse_array(entry.value.split_whitespace(), &ctx)?;
        Ok(Some((numbers, ctx)))
    }

    fn numbers<const N: usize>(&self, key: &str) -> Result<([f64; N], String)> {
        self.optional(&[key])?
            .ok_or_else(|| Error::ParseError(format!("{}: no entry {key:?}", self.path.display())))
    }

    fn projection(&self, key: &str) -> Result<Matrix3x4<f64>> {
        let (m, ctx) = self.numbers::<12>(key)?;
        check_intrinsics_values(&ctx, &[(m[0], "fx"), (m[5], "fy")])?;
        Ok(Matrix3x4::from_row_slice(&m))
    }

    fn rotation(&self, key: &str) -> Result<UnitQuaternion<f64>> {
        let (m, ctx) = self.numbers(key)?;
        rotation_from_rows(m, &ctx)
    }

    fn rigid(&self, rotation: &str, translation: &str) -> Result<Pose> {
        Ok(Pose::from_quat_translation(
            self.rotation(rotation)?,
            self.numbers(translation)?.0.into(),
        ))
    }

    /// An image size, which the files store as two floating-point numbers.
    fn size(&self, key: &str) -> Result<(u32, u32)> {
        let (size, ctx) = self.numbers::<2>(key)?;
        if size
            .iter()
            .any(|v| v.fract() != 0.0 || *v < 1.0 || *v > f64::from(u32::MAX))
        {
            return Err(Error::ParseError(format!(
                "{ctx}: {size:?} is not an image size"
            )));
        }
        Ok((size[0] as u32, size[1] as u32))
    }

    /// Whether the file has any entry of this camera.
    fn has_camera(&self, camera: usize) -> bool {
        let suffix = format!("_{camera:02}");
        self.lines.iter().any(|entry| entry.key.ends_with(&suffix))
    }

    fn raw_camera(&self, camera: usize) -> Result<RawCamera> {
        let key = |name: &str| format!("{name}_{camera:02}");
        let (width, height) = self.size(&key("S"))?;
        let (k, ctx) = self.numbers::<9>(&key("K"))?;
        check_intrinsics_values(&ctx, &[(k[0], "fx"), (k[4], "fy")])?;
        let ([k1, k2, p1, p2, k3], _) = self.numbers(&key("D"))?;
        Ok(RawCamera {
            intrinsics: CameraIntrinsics::new(k[0], k[4], k[2], k[5], width, height),
            distortion: Distortion::new(k1, k2, p1, p2, k3),
            from_camera0: self.rigid(&key("R"), &key("T"))?,
            rectification: self.rotation(&key("R_rect"))?,
            projection: self.projection(&key("P_rect"))?,
            rectified_size: self.size(&key("S_rect"))?,
        })
    }
}
