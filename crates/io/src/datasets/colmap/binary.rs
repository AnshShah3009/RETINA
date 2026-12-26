//! COLMAP binary model: `cameras.bin`, `images.bin` and `points3D.bin`.
//!
//! This is what COLMAP writes unless asked for text, and what most published
//! reconstructions ship. The layout follows `reconstruction_io_binary.cc` and
//! the camera model table in `sensor/models` of COLMAP (BSD-3-Clause). All
//! numbers are little-endian and nothing is padded.
//!
//! ```text
//! cameras.bin   u64 count, then per camera:
//!               u32 id, i32 model, u64 width, u64 height, f64 params[]
//! images.bin    u64 count, then per image:
//!               u32 id, f64 qw qx qy qz tx ty tz, u32 camera id,
//!               name bytes and a zero byte,
//!               u64 count, then per observation: f64 x, f64 y, u64 point id
//! points3D.bin  u64 count, then per point:
//!               u64 id, f64 x y z, u8 r g b, f64 error,
//!               u64 count, then per track element: u32 image id, u32 index
//! ```
//!
//! Counts come from the file and size the output, so each is checked against
//! the bytes that are left before anything is allocated.

use super::rig::pose_to_file;
use super::{Camera, Image, Point2D, Point3D, pinhole_intrinsics};
use crate::datasets::unit_quaternion_from_wxyz;
use cv_core::{Error, Pose, Result};
use nalgebra::{Point3, Vector3};
use std::fs;
use std::path::Path;

/// COLMAP camera models as `(name, number of parameters)`; the index is the
/// model id in the file.
const CAMERA_MODELS: [(&str, usize); 18] = [
    ("SIMPLE_PINHOLE", 3),
    ("PINHOLE", 4),
    ("SIMPLE_RADIAL", 4),
    ("RADIAL", 5),
    ("OPENCV", 8),
    ("OPENCV_FISHEYE", 8),
    ("FULL_OPENCV", 12),
    ("FOV", 5),
    ("SIMPLE_RADIAL_FISHEYE", 4),
    ("RADIAL_FISHEYE", 5),
    ("THIN_PRISM_FISHEYE", 12),
    ("RAD_TAN_THIN_PRISM_FISHEYE", 16),
    ("SIMPLE_DIVISION", 4),
    ("DIVISION", 5),
    ("SIMPLE_FISHEYE", 3),
    ("FISHEYE", 4),
    ("EUCM", 6),
    ("EQUIRECTANGULAR", 2),
];

/// How many parameters a camera model has, if COLMAP knows the model.
pub(super) fn model_params(model: &str) -> Option<usize> {
    CAMERA_MODELS
        .iter()
        .find(|(name, _)| *name == model)
        .map(|&(_, n)| n)
}

/// The id COLMAP stores for an observation without a 3-D point.
const NO_POINT3D: u64 = u64::MAX;

/// A bounds-checked cursor over a whole file.
pub(super) struct Reader<'a> {
    rest: &'a [u8],
    pub path: &'a Path,
}

impl<'a> Reader<'a> {
    pub fn new(rest: &'a [u8], path: &'a Path) -> Self {
        Self { rest, path }
    }

    pub fn error(&self, message: std::fmt::Arguments) -> Error {
        Error::ParseError(format!("{}: {message}", self.path.display()))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (head, tail) = self.rest.split_at_checked(n).ok_or_else(|| {
            self.error(format_args!(
                "unexpected end of file: need {n} more bytes, {} left",
                self.rest.len()
            ))
        })?;
        self.rest = tail;
        Ok(head)
    }

    pub fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut out = [0; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    pub fn u32(&mut self) -> Result<u32> {
        self.array().map(u32::from_le_bytes)
    }

    pub fn u64(&mut self) -> Result<u64> {
        self.array().map(u64::from_le_bytes)
    }

    /// Finite numbers only, like the text reader.
    pub fn f64(&mut self) -> Result<f64> {
        let v = self.array().map(f64::from_le_bytes)?;
        if v.is_finite() {
            Ok(v)
        } else {
            Err(self.error(format_args!("{v} is not a finite number")))
        }
    }

    /// Read a record count, rejecting one the rest of the file cannot hold.
    pub fn count(&mut self, min_record_bytes: usize, what: &str) -> Result<usize> {
        let count = self.u64()?;
        let limit = self.rest.len() / min_record_bytes;
        match usize::try_from(count) {
            Ok(n) if n <= limit => Ok(n),
            _ => Err(self.error(format_args!(
                "header declares {count} {what}, but the remaining {} bytes hold at most {limit}",
                self.rest.len()
            ))),
        }
    }

    pub fn finish(self) -> Result<()> {
        if self.rest.is_empty() {
            Ok(())
        } else {
            Err(self.error(format_args!(
                "{} unexpected bytes after the last record",
                self.rest.len()
            )))
        }
    }
}

/// Read `cameras.bin`.
///
/// Gives the same [`Camera`]s as [`read_cameras_text`](super::read_cameras_text)
/// on the text form of the model, with the same checks: the size must be
/// positive and pinhole parameters must be usable. An unknown model id is an
/// error, because the number of parameters that follow depends on it.
pub fn read_cameras_binary<P: AsRef<Path>>(path: P) -> Result<Vec<Camera>> {
    let path = path.as_ref();
    let bytes = fs::read(path)?;
    let mut r = Reader::new(&bytes, path);

    let count = r.count(4 + 4 + 8 + 8, "cameras")?;
    let mut cameras = Vec::with_capacity(count);
    for _ in 0..count {
        let id = r.u32()?;
        let model_id = r.u32()? as i32;
        let &(model, num_params) = usize::try_from(model_id)
            .ok()
            .and_then(|i| CAMERA_MODELS.get(i))
            .ok_or_else(|| r.error(format_args!("camera {id} has unknown model id {model_id}")))?;
        let (w, h) = (r.u64()?, r.u64()?);
        let (Ok(width), Ok(height)) = (u32::try_from(w), u32::try_from(h)) else {
            return Err(r.error(format_args!("camera {id} has implausible size {w}x{h}")));
        };
        if width == 0 || height == 0 {
            return Err(Error::InvalidInput(format!(
                "{}: camera {id}: dimensions must be positive, got {width}x{height}",
                path.display()
            )));
        }
        let params = (0..num_params)
            .map(|_| r.f64())
            .collect::<Result<Vec<_>>>()?;
        let ctx = format!("{}: camera {id}", path.display());
        cameras.push(Camera {
            id,
            intrinsics: pinhole_intrinsics(model, &params, width, height, &ctx)?,
            model: model.to_owned(),
            width,
            height,
            params,
        });
    }
    r.finish()?;
    Ok(cameras)
}

/// Read `images.bin`.
///
/// [`Image::pose`] is camera-to-world, the inverse of what the file stores, as
/// with [`read_images_text`](super::read_images_text). An observation without a
/// 3-D point has [`Point2D::point3d_id`] `-1`.
pub fn read_images_binary<P: AsRef<Path>>(path: P) -> Result<Vec<Image>> {
    let path = path.as_ref();
    let bytes = fs::read(path)?;
    let mut r = Reader::new(&bytes, path);

    let count = r.count(4 + 7 * 8 + 4 + 1 + 8, "images")?;
    let mut images = Vec::with_capacity(count);
    for _ in 0..count {
        let id = r.u32()?;
        let mut v = [0.0; 7];
        for slot in &mut v {
            *slot = r.f64()?;
        }
        let [qw, qx, qy, qz, tx, ty, tz] = v;
        let camera_id = r.u32()?;

        let Some(end) = r.rest.iter().position(|&b| b == 0) else {
            return Err(r.error(format_args!("the name of image {id} is not terminated")));
        };
        let name = std::str::from_utf8(r.take(end)?)
            .map_err(|e| r.error(format_args!("the name of image {id} is not UTF-8: {e}")))?
            .to_owned();
        r.take(1)?;
        if name.is_empty() {
            return Err(Error::InvalidInput(format!(
                "{}: image {id} has an empty name",
                path.display()
            )));
        }

        let ctx = format!("{}: image {id}", path.display());
        let rotation = unit_quaternion_from_wxyz(qw, qx, qy, qz, &ctx)?;
        let pose = Pose::from_quat_translation(rotation, Vector3::new(tx, ty, tz)).inverse();

        let num_points = r.count(8 + 8 + 8, "observations")?;
        let mut points2d = Vec::with_capacity(num_points);
        for _ in 0..num_points {
            let (x, y, point) = (r.f64()?, r.f64()?, r.u64()?);
            let point3d_id = match i64::try_from(point) {
                Ok(id) => id,
                Err(_) if point == NO_POINT3D => -1,
                Err(_) => {
                    return Err(r.error(format_args!(
                        "image {id} refers to 3-D point {point}, which does not fit in an i64"
                    )));
                }
            };
            points2d.push(Point2D { x, y, point3d_id });
        }

        images.push(Image {
            id,
            pose,
            camera_id,
            name,
            points2d,
        });
    }
    r.finish()?;
    Ok(images)
}

/// Read `points3D.bin`.
pub fn read_points3d_binary<P: AsRef<Path>>(path: P) -> Result<Vec<Point3D>> {
    let path = path.as_ref();
    let bytes = fs::read(path)?;
    let mut r = Reader::new(&bytes, path);

    let count = r.count(8 + 3 * 8 + 3 + 8 + 8, "points")?;
    let mut points = Vec::with_capacity(count);
    for _ in 0..count {
        let id = r.u64()?;
        let position = Point3::new(r.f64()?, r.f64()?, r.f64()?);
        let color = r.array()?;
        let error = r.f64()?;
        let track_length = r.count(4 + 4, "track elements")?;
        let track = (0..track_length)
            .map(|_| Ok((r.u32()?, r.u32()?)))
            .collect::<Result<Vec<_>>>()?;
        points.push(Point3D {
            id,
            position,
            color,
            error,
            track,
        });
    }
    r.finish()?;
    Ok(points)
}

/// Append little-endian doubles.
pub(super) fn put_f64s(out: &mut Vec<u8>, values: &[f64]) {
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// Write `cameras.bin`.
///
/// # Errors
///
/// [`Error::InvalidInput`] if [`Camera::model`] is not a COLMAP model or
/// [`Camera::params`] does not have the length that model needs: the file does
/// not store the length, so every later record would be misread. An I/O error if
/// `path` cannot be written.
pub fn write_cameras_binary<P: AsRef<Path>>(path: P, cameras: &[Camera]) -> Result<()> {
    let mut out = (cameras.len() as u64).to_le_bytes().to_vec();
    for camera in cameras {
        let id = camera.id;
        let model_id = CAMERA_MODELS
            .iter()
            .position(|(name, _)| *name == camera.model)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "camera {id}: {:?} is not a COLMAP camera model",
                    camera.model
                ))
            })?;
        let needed = CAMERA_MODELS[model_id].1;
        if camera.params.len() != needed {
            return Err(Error::InvalidInput(format!(
                "camera {id}: {} has {needed} parameters, got {}",
                camera.model,
                camera.params.len()
            )));
        }
        out.extend(id.to_le_bytes());
        out.extend((model_id as i32).to_le_bytes());
        out.extend(u64::from(camera.width).to_le_bytes());
        out.extend(u64::from(camera.height).to_le_bytes());
        put_f64s(&mut out, &camera.params);
    }
    fs::write(path, out)?;
    Ok(())
}

/// Write `images.bin`.
///
/// [`Image::pose`] is camera-to-world and is inverted on the way out. A
/// negative [`Point2D::point3d_id`] is stored as COLMAP's "no point" id.
///
/// # Errors
///
/// [`Error::InvalidInput`] if an image name is empty or contains a zero byte,
/// which would end it early. An I/O error if `path` cannot be written.
pub fn write_images_binary<P: AsRef<Path>>(path: P, images: &[Image]) -> Result<()> {
    let size = |image: &Image| 72 + image.name.len() + 24 * image.points2d.len();
    let mut out = Vec::with_capacity(8 + images.iter().map(size).sum::<usize>());
    out.extend((images.len() as u64).to_le_bytes());
    for image in images {
        if image.name.is_empty() || image.name.contains('\0') {
            return Err(Error::InvalidInput(format!(
                "image {}: {:?} cannot be stored as a name",
                image.id, image.name
            )));
        }
        out.extend(image.id.to_le_bytes());
        put_f64s(&mut out, &pose_to_file(&image.pose));
        out.extend(image.camera_id.to_le_bytes());
        out.extend(image.name.as_bytes());
        out.push(0);
        out.extend((image.points2d.len() as u64).to_le_bytes());
        for point in &image.points2d {
            put_f64s(&mut out, &[point.x, point.y]);
            let id = u64::try_from(point.point3d_id).unwrap_or(NO_POINT3D);
            out.extend(id.to_le_bytes());
        }
    }
    fs::write(path, out)?;
    Ok(())
}

/// Write `points3D.bin`.
///
/// # Errors
///
/// An I/O error if `path` cannot be written.
pub fn write_points3d_binary<P: AsRef<Path>>(path: P, points: &[Point3D]) -> Result<()> {
    let size = |point: &Point3D| 51 + 8 * point.track.len();
    let mut out = Vec::with_capacity(8 + points.iter().map(size).sum::<usize>());
    out.extend((points.len() as u64).to_le_bytes());
    for point in points {
        out.extend(point.id.to_le_bytes());
        put_f64s(&mut out, point.position.coords.as_slice());
        out.extend(point.color);
        out.extend(point.error.to_le_bytes());
        out.extend((point.track.len() as u64).to_le_bytes());
        for (image_id, point2d_idx) in &point.track {
            out.extend(image_id.to_le_bytes());
            out.extend(point2d_idx.to_le_bytes());
        }
    }
    fs::write(path, out)?;
    Ok(())
}
