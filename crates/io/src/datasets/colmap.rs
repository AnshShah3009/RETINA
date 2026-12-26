//! COLMAP dataset loader, for the text and the binary model.
//!
//! [`Model`] reads and writes a whole folder and checks that its files fit
//! together, rigs and frames included. The functions below do single files.
//!
//! Both forms use the same [`Camera`], [`Image`] and [`Point3D`]. The binary
//! functions ([`read_cameras_binary`] and so on) document their layout in
//! `colmap/binary.rs`; the rest of this page is about the text form.
//!
//! ```
//! use cv_io::datasets::colmap::{Point3D, read_points3d_binary, write_points3d_binary};
//!
//! # fn main() -> cv_core::Result<()> {
//! let path = std::env::temp_dir().join(format!("points3D_doc_{}.bin", std::process::id()));
//! let point = Point3D {
//!     id: 7,
//!     position: nalgebra::Point3::new(1.0, 2.0, 3.0),
//!     color: [255, 128, 0],
//!     error: 0.4,
//!     track: vec![(1, 12), (2, 9)],
//! };
//! write_points3d_binary(&path, std::slice::from_ref(&point))?;
//! assert_eq!(read_points3d_binary(&path)?, [point]);
//! # std::fs::remove_file(&path).ok();
//! # Ok(())
//! # }
//! ```
//!
//! Source of the formats below: the **COLMAP** documentation, "Output Format —
//! Text", <https://colmap.github.io/format.html>. Headers/comments begin with
//! `#` and are skipped.
//!
//! ## `read_cameras_text` — `cameras.txt`
//!
//! ```text
//! CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]
//! ```
//!
//! `MODEL` is one of the COLMAP camera models (`SIMPLE_PINHOLE`, `PINHOLE`,
//! `SIMPLE_RADIAL`, `OPENCV`, `RADIAL`, `OPENCV_FISHEYE`, `FULL_OPENCV`, `FOV`,
//! ...). `SIMPLE_PINHOLE` (`f, cx, cy`) and `PINHOLE` (`fx, fy, cx, cy`) are
//! mapped to [`cv_core::CameraIntrinsics`]; for every other model the raw model
//! name and parameter vector are preserved and `intrinsics` is `None`.
//!
//! ```text
//! 1 PINHOLE 640 480 500.0 500.0 320.0 240.0
//! ```
//!
//! ## `read_images_text` — `images.txt`
//!
//! Two lines per image. The first holds the registered pose and camera/name
//! metadata; the second holds the 2-D observations as `X Y POINT3D_ID` triples
//! where `POINT3D_ID == -1` means "no triangulated 3-D point". The second line
//! is present even when it is empty, and a missing one is an error.
//!
//! On disk the pose is world-to-camera: COLMAP projects `x = R * X + t`.
//! [`Image::pose`] is camera-to-world, the same convention as the TUM, KITTI,
//! and EuRoC loaders (`translation` is the camera center). [`read_images_text`]
//! inverts on load and [`write_images_text`] inverts again so the file stays
//! in COLMAP's world-to-camera layout.
//!
//! ```text
//! IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
//! X Y POINT3D_ID [X Y POINT3D_ID ...]
//! ```
//!
//! ## `read_points3d_text` — `points3D.txt`
//!
//! ```text
//! POINT3D_ID X Y Z R G B ERROR TRACK[]
//! ```
//!
//! `TRACK[]` is a list of `IMAGE_ID POINT2D_IDX` pairs (possibly empty).

use crate::datasets::{parse_f64, unit_quaternion_from_wxyz};
use cv_core::{CameraIntrinsics, Error, Pose, Result};
use nalgebra::{Point3, Vector3};
use std::fs;
use std::path::Path;

mod binary;
mod model;
mod rig;
pub use binary::{
    read_cameras_binary, read_images_binary, read_points3d_binary, write_cameras_binary,
    write_images_binary, write_points3d_binary,
};
pub use model::Model;
pub use rig::{
    Frame, FrameData, Rig, RigSensor, SensorId, SensorKind, read_frames_binary, read_frames_text,
    read_rigs_binary, read_rigs_text, write_frames_binary, write_frames_text, write_rigs_binary,
    write_rigs_text,
};

/// A camera from `cameras.txt` or `cameras.bin`.
#[derive(Debug, Clone)]
pub struct Camera {
    /// Camera id.
    pub id: u32,
    /// Raw COLMAP model name (e.g. `PINHOLE`, `OPENCV`).
    pub model: String,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Raw model parameters, in the order defined by the COLMAP model.
    pub params: Vec<f64>,
    /// Pinhole intrinsics, populated for `SIMPLE_PINHOLE` and `PINHOLE` only.
    pub intrinsics: Option<CameraIntrinsics>,
}

/// A 2-D observation stored on an image's `POINTS2D[]` line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point2D {
    /// Pixel x coordinate.
    pub x: f64,
    /// Pixel y coordinate.
    pub y: f64,
    /// Triangulated 3-D point id, or `-1` when the feature is not triangulated.
    pub point3d_id: i64,
}

/// An image from `images.txt` or `images.bin`.
#[derive(Debug, Clone)]
pub struct Image {
    /// Image id.
    pub id: u32,
    /// Registered pose, camera-to-world. `translation` is the camera center.
    ///
    /// COLMAP's `images.txt` stores the inverse (world-to-camera,
    /// `X_cam = R * X_world + t`). The reader converts on load; the writer
    /// converts back.
    pub pose: Pose,
    /// Id of the camera this image was taken with.
    pub camera_id: u32,
    /// Image name (usually the file name).
    pub name: String,
    /// 2-D observations on this image.
    pub points2d: Vec<Point2D>,
}

/// A 3-D point from `points3D.txt` or `points3D.bin`.
#[derive(Debug, Clone, PartialEq)]
pub struct Point3D {
    /// Point id.
    pub id: u64,
    /// 3-D position in the world frame.
    pub position: Point3<f64>,
    /// RGB colour.
    pub color: [u8; 3],
    /// Mean reprojection error.
    pub error: f64,
    /// Observations as `(image_id, point2d_idx)` pairs.
    pub track: Vec<(u32, u32)>,
}

/// Read `cameras.txt` from a COLMAP text model.
///
/// Each non-comment line must contain at least `CAMERA_ID MODEL WIDTH HEIGHT`;
/// a COLMAP model with another number of parameters than it needs is an error.
/// `WIDTH`/`HEIGHT` must be positive, and for the two pinhole models
/// the parameters are value-checked as well as counted: focal lengths must be
/// finite and strictly positive and the principal point must be finite (see
/// [`check_intrinsics_values`]). Models other than those two are stored raw and
/// are not value-checked here.
pub fn read_cameras_text<P: AsRef<Path>>(path: P) -> Result<Vec<Camera>> {
    let path = path.as_ref();
    let text = fs::read_to_string(path)?;

    let mut cameras = Vec::new();

    for (idx, raw) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let ctx = format!("{}: line {}", path.display(), line_no);
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 4 {
            return Err(Error::ParseError(format!(
                "{}: expected at least 4 fields (CAMERA_ID MODEL WIDTH HEIGHT), found {}",
                ctx,
                fields.len()
            )));
        }

        let id = fields[0].parse::<u32>().map_err(|e| {
            Error::ParseError(format!("{ctx}: invalid camera id {:?}: {e}", fields[0]))
        })?;
        let model = fields[1].to_owned();
        let width = fields[2].parse::<u32>().map_err(|e| {
            Error::ParseError(format!("{ctx}: invalid camera width {:?}: {e}", fields[2]))
        })?;
        let height = fields[3].parse::<u32>().map_err(|e| {
            Error::ParseError(format!("{ctx}: invalid camera height {:?}: {e}", fields[3]))
        })?;
        if width == 0 || height == 0 {
            return Err(Error::InvalidInput(format!(
                "{ctx}: camera dimensions must be positive, got {width}x{height}"
            )));
        }

        let mut params = Vec::with_capacity(fields.len().saturating_sub(4));
        for field in &fields[4..] {
            params.push(parse_f64(field, &ctx)?);
        }

        if let Some(needed) = binary::model_params(&model).filter(|&n| n != params.len()) {
            return Err(Error::ParseError(format!(
                "{ctx}: {model} has {needed} parameters, found {}",
                params.len()
            )));
        }
        let intrinsics = pinhole_intrinsics(&model, &params, width, height, &ctx)?;

        cameras.push(Camera {
            id,
            model,
            width,
            height,
            params,
            intrinsics,
        });
    }

    Ok(cameras)
}

/// Intrinsics for the two pinhole models; `None` for every other model.
fn pinhole_intrinsics(
    model: &str,
    params: &[f64],
    width: u32,
    height: u32,
    ctx: &str,
) -> Result<Option<CameraIntrinsics>> {
    Ok(match model {
        "SIMPLE_PINHOLE" => {
            if params.len() < 3 {
                return Err(Error::ParseError(format!(
                    "{ctx}: SIMPLE_PINHOLE needs 3 params (f, cx, cy), found {}",
                    params.len()
                )));
            }
            check_intrinsics_values(
                ctx,
                &[(params[0], "f"), (params[1], "cx"), (params[2], "cy")],
            )?;
            Some(CameraIntrinsics::new(
                params[0], params[0], params[1], params[2], width, height,
            ))
        }
        "PINHOLE" => {
            if params.len() < 4 {
                return Err(Error::ParseError(format!(
                    "{ctx}: PINHOLE needs 4 params (fx, fy, cx, cy), found {}",
                    params.len()
                )));
            }
            check_intrinsics_values(
                ctx,
                &[
                    (params[0], "fx"),
                    (params[1], "fy"),
                    (params[2], "cx"),
                    (params[3], "cy"),
                ],
            )?;
            Some(CameraIntrinsics::new(
                params[0], params[1], params[2], params[3], width, height,
            ))
        }
        _ => None,
    })
}

/// Parse a token as an integer; `what` names it in the error.
fn parse_int<T: std::str::FromStr<Err = std::num::ParseIntError>>(
    field: &str,
    what: &str,
    ctx: &str,
) -> Result<T> {
    field
        .parse()
        .map_err(|e| Error::ParseError(format!("{ctx}: invalid {what} {field:?}: {e}")))
}

/// The number of parameters of a COLMAP camera model, or `None` if COLMAP has
/// no model of that name.
///
/// ```
/// use cv_io::datasets::colmap::camera_model_params;
///
/// assert_eq!(camera_model_params("OPENCV"), Some(8)); // fx fy cx cy k1 k2 p1 p2
/// assert_eq!(camera_model_params("opencv"), None);
/// ```
pub fn camera_model_params(model: &str) -> Option<usize> {
    binary::model_params(model)
}

/// Value-check the intrinsic parameters of a pinhole camera model.
///
/// `entries` is the model's parameters paired with their COLMAP names.
///
/// Two things are enforced, and the difference between them is deliberate:
///
/// * **Focal lengths must be finite and strictly positive.** The intrinsic
///   matrix is `diag(fx, fy, 1)`; a negative or zero `fx` is singular or has no
///   usable inverse, and `CameraIntrinsics::inverse_matrix` answers such a
///   matrix with the *identity* rather than failing. The consequence is silent:
///   every point is used as its own pixel coordinate and `solve_pnp_dlt` returns
///   a confident pose for a camera that has no focal length at all.
/// * **The principal point must be finite.** It is an offset and has no
///   inverse to protect, but a non-finite one puts NaN into every projected
///   pixel coordinate.
///
/// The principal point is deliberately **not** required to lie inside the
/// image. Calibration legitimately puts it outside the frame - a cropped or
/// rescaled sensor, a partially masked camera - and the resulting intrinsic
/// matrix is still perfectly invertible, so rejecting it would refuse files that
/// are mathematically sound. Finiteness is the line; the range is a decision the
/// caller can make for itself.
pub(super) fn check_intrinsics_values(ctx: &str, entries: &[(f64, &str)]) -> Result<()> {
    for (value, name) in entries {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "{ctx}: {name} = {value} is not a finite number"
            )));
        }
    }
    for (value, name) in entries.iter().filter(|(_, name)| name.starts_with('f')) {
        if *value <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "{ctx}: {name} = {value} must be strictly positive \
                 (a zero or negative focal length makes the intrinsic matrix \
                  singular and gives every point its own pixel coordinate)"
            )));
        }
    }
    Ok(())
}

/// Read `images.txt` from a COLMAP text model.
///
/// The file alternates between an image header line
/// (`IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME`) and a `POINTS2D[]` line of
/// `X Y POINT3D_ID` triples (possibly empty). A header without a following
/// points line is an error, as is a points line whose token count is not a
/// multiple of three.
///
/// The header's quaternion and translation are world-to-camera. The returned
/// [`Image::pose`] is camera-to-world: `translation` is the camera center.
pub fn read_images_text<P: AsRef<Path>>(path: P) -> Result<Vec<Image>> {
    let path = path.as_ref();
    let text = fs::read_to_string(path)?;
    let lines: Vec<&str> = text.lines().collect();

    let mut images = Vec::new();
    let mut i = 0;

    while i < lines.len() {
        let line = lines[i].trim();
        if line.is_empty() || line.starts_with('#') {
            i += 1;
            continue;
        }

        let line_no = i + 1;
        let ctx = format!("{}: line {}", path.display(), line_no);
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 9 {
            return Err(Error::ParseError(format!(
                "{}: expected at least 9 fields \
                 (IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME), found {}",
                ctx,
                fields.len()
            )));
        }

        let id = fields[0].parse::<u32>().map_err(|e| {
            Error::ParseError(format!("{ctx}: invalid image id {:?}: {e}", fields[0]))
        })?;
        let qw = parse_f64(fields[1], &ctx)?;
        let qx = parse_f64(fields[2], &ctx)?;
        let qy = parse_f64(fields[3], &ctx)?;
        let qz = parse_f64(fields[4], &ctx)?;
        let tx = parse_f64(fields[5], &ctx)?;
        let ty = parse_f64(fields[6], &ctx)?;
        let tz = parse_f64(fields[7], &ctx)?;
        let camera_id = fields[8].parse::<u32>().map_err(|e| {
            Error::ParseError(format!("{ctx}: invalid camera id {:?}: {e}", fields[8]))
        })?;
        let name = fields[9..].join(" ");
        if name.is_empty() {
            return Err(Error::InvalidInput(format!("{ctx}: empty image name")));
        }

        let rotation = unit_quaternion_from_wxyz(qw, qx, qy, qz, &ctx)?;
        // File stores world-to-camera. Pose is camera-to-world: the camera
        // center is `-R^T * t`, and `transform_point` maps camera-frame points
        // into the world, matching the other dataset readers.
        let pose = Pose::from_quat_translation(rotation, Vector3::new(tx, ty, tz)).inverse();

        // The very next physical line is the POINTS2D[] line (possibly empty).
        if i + 1 >= lines.len() {
            return Err(Error::ParseError(format!(
                "{}: image {} (line {}) is missing its POINTS2D[] line",
                path.display(),
                id,
                line_no
            )));
        }
        let points_line = lines[i + 1];
        let points2d = parse_points2d(points_line, path, i + 2)?;

        images.push(Image {
            id,
            pose,
            camera_id,
            name,
            points2d,
        });

        i += 2;
    }

    Ok(images)
}

/// Parse one `POINTS2D[]` line into observations.
fn parse_points2d(line: &str, path: &Path, line_no: usize) -> Result<Vec<Point2D>> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    if !tokens.len().is_multiple_of(3) {
        return Err(Error::ParseError(format!(
            "{}: line {}: POINTS2D[] must be triples (X Y POINT3D_ID), found {} tokens",
            path.display(),
            line_no,
            tokens.len()
        )));
    }

    let ctx = format!("{}: line {}", path.display(), line_no);
    let mut points = Vec::with_capacity(tokens.len() / 3);
    for triple in tokens.as_chunks::<3>().0 {
        let x = parse_f64(triple[0], &ctx)?;
        let y = parse_f64(triple[1], &ctx)?;
        let point3d_id = triple[2].parse::<i64>().map_err(|e| {
            Error::ParseError(format!("{ctx}: invalid POINT3D_ID {:?}: {e}", triple[2]))
        })?;
        points.push(Point2D { x, y, point3d_id });
    }
    Ok(points)
}

/// Read `points3D.txt` from a COLMAP text model.
///
/// Each non-comment line must contain at least
/// `POINT3D_ID X Y Z R G B ERROR`, optionally followed by an even number of
/// `IMAGE_ID POINT2D_IDX` track entries. `R`, `G`, `B` must be in `0..=255`.
pub fn read_points3d_text<P: AsRef<Path>>(path: P) -> Result<Vec<Point3D>> {
    let path = path.as_ref();
    let text = fs::read_to_string(path)?;

    let mut points = Vec::new();

    for (idx, raw) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let ctx = format!("{}: line {}", path.display(), line_no);
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 8 {
            return Err(Error::ParseError(format!(
                "{}: expected at least 8 fields \
                 (POINT3D_ID X Y Z R G B ERROR), found {}",
                ctx,
                fields.len()
            )));
        }

        let id = fields[0].parse::<u64>().map_err(|e| {
            Error::ParseError(format!("{ctx}: invalid POINT3D_ID {:?}: {e}", fields[0]))
        })?;
        let x = parse_f64(fields[1], &ctx)?;
        let y = parse_f64(fields[2], &ctx)?;
        let z = parse_f64(fields[3], &ctx)?;
        let mut color = [0u8; 3];
        for (slot, field) in color.iter_mut().zip(fields[4..7].iter()) {
            *slot = field.parse::<u8>().map_err(|e| {
                Error::ParseError(format!("{ctx}: invalid colour channel {field:?}: {e}"))
            })?;
        }
        let error = parse_f64(fields[7], &ctx)?;

        let track_fields = &fields[8..];
        if !track_fields.len().is_multiple_of(2) {
            return Err(Error::ParseError(format!(
                "{}: TRACK[] must be IMAGE_ID POINT2D_IDX pairs, found {} trailing tokens",
                ctx,
                track_fields.len()
            )));
        }
        let mut track = Vec::with_capacity(track_fields.len() / 2);
        for pair in track_fields.as_chunks::<2>().0 {
            let image_id = pair[0].parse::<u32>().map_err(|e| {
                Error::ParseError(format!("{ctx}: invalid track image id {:?}: {e}", pair[0]))
            })?;
            let point2d_idx = pair[1].parse::<u32>().map_err(|e| {
                Error::ParseError(format!(
                    "{ctx}: invalid track point2D idx {:?}: {e}",
                    pair[1]
                ))
            })?;
            track.push((image_id, point2d_idx));
        }

        points.push(Point3D {
            id,
            position: Point3::new(x, y, z),
            color,
            error,
            track,
        });
    }

    Ok(points)
}

/// Write a COLMAP text-model `cameras.txt`.
///
/// Emits the same comment header COLMAP writes, followed by one line per camera
/// in `CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]` order. [`Camera::model`] and
/// [`Camera::params`] are written verbatim; the derived [`Camera::intrinsics`]
/// field is not stored (it is reconstructed by [`read_cameras_text`]). Scalars
/// use the round-trip-exact `{:?}` representation. The file ends with a trailing
/// newline.
///
/// # Errors
///
/// Returns [`cv_core::Error::IoError`] if `path` cannot be written.
pub fn write_cameras_text<P: AsRef<Path>>(path: P, cameras: &[Camera]) -> Result<()> {
    let mut out = String::new();
    out.push_str("# Camera list with one line of data per camera:\n");
    out.push_str("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n");
    for camera in cameras {
        let (id, model, width, height) = (
            camera.id,
            camera.model.as_str(),
            camera.width,
            camera.height,
        );
        out.push_str(&format!("{id} {model} {width} {height}"));
        for param in &camera.params {
            out.push_str(&format!(" {param:?}"));
        }
        out.push('\n');
    }
    fs::write(path, out)?;
    Ok(())
}

/// Write a COLMAP text-model `images.txt`.
///
/// Emits the same comment header COLMAP writes, then two lines per image: the
/// pose/metadata header (`IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME`) and the
/// alternating `POINTS2D[]` line of `X Y POINT3D_ID` triples. An image with no
/// observations produces an empty (blank) `POINTS2D[]` line, matching COLMAP.
///
/// [`Image::pose`] is camera-to-world. The header is COLMAP's world-to-camera
/// transform, so the quaternion and translation written here are
/// [`Pose::inverse`] of the stored pose. Quaternion components are written in
/// COLMAP's `(QW, QX, QY, QZ)` order. The file ends with a trailing newline.
///
/// # Errors
///
/// Returns [`cv_core::Error::IoError`] if `path` cannot be written.
pub fn write_images_text<P: AsRef<Path>>(path: P, images: &[Image]) -> Result<()> {
    let mut out = String::new();
    out.push_str("# Image list with two lines of data per image:\n");
    out.push_str("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n");
    out.push_str("#   POINTS2D[] as (X, Y, POINT3D_ID)\n");
    for image in images {
        // Stored pose is camera-to-world; the file wants world-to-camera.
        // `Pose::inverse` negates zeros, and `Debug` prints those as `-0.0`.
        // COLMAP's identity pose is positive zeros, so collapse them on write.
        let w2c = image.pose.inverse();
        let rotation = &w2c.rotation;
        let translation = &w2c.translation;
        let (id, camera_id, name) = (image.id, image.camera_id, image.name.as_str());
        let (qw, qx, qy, qz) = (
            colmap_component(rotation.w),
            colmap_component(rotation.i),
            colmap_component(rotation.j),
            colmap_component(rotation.k),
        );
        let (tx, ty, tz) = (
            colmap_component(translation.x),
            colmap_component(translation.y),
            colmap_component(translation.z),
        );
        out.push_str(&format!(
            "{id} {qw:?} {qx:?} {qy:?} {qz:?} {tx:?} {ty:?} {tz:?} {camera_id} {name}\n"
        ));
        for (idx, point) in image.points2d.iter().enumerate() {
            if idx > 0 {
                out.push(' ');
            }
            let (x, y, point3d_id) = (point.x, point.y, point.point3d_id);
            out.push_str(&format!("{x:?} {y:?} {point3d_id}"));
        }
        out.push('\n');
    }
    fs::write(path, out)?;
    Ok(())
}

/// A pose component for a COLMAP text line. `-0.0` compares equal to `0.0`
/// but formats differently; the file uses a plain zero.
fn colmap_component(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

/// Write a COLMAP text-model `points3D.txt`.
///
/// Emits the same comment header COLMAP writes, followed by one line per point:
/// `POINT3D_ID X Y Z R G B ERROR TRACK[]`, where `R G B` are integers in
/// `0..=255` and `TRACK[]` is the `IMAGE_ID POINT2D_IDX` pair list (empty when
/// [`Point3D::track`] is empty). The file ends with a trailing newline.
///
/// # Errors
///
/// Returns [`cv_core::Error::IoError`] if `path` cannot be written.
pub fn write_points3d_text<P: AsRef<Path>>(path: P, points: &[Point3D]) -> Result<()> {
    let mut out = String::new();
    out.push_str("# 3D point list with one line of data per point:\n");
    out.push_str("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n");
    for point in points {
        let id = point.id;
        let (x, y, z) = (point.position.x, point.position.y, point.position.z);
        let [r, g, b] = point.color;
        let error = point.error;
        out.push_str(&format!("{id} {x:?} {y:?} {z:?} {r} {g} {b} {error:?}"));
        for (image_id, point2d_idx) in &point.track {
            out.push_str(&format!(" {image_id} {point2d_idx}"));
        }
        out.push('\n');
    }
    fs::write(path, out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datasets::test_util::TempDir;
    use crate::datasets::unit_quaternion_from_wxyz;

    #[test]
    fn colmap_read_cameras_maps_pinhole_models() {
        let dir = TempDir::new("colmap_cameras");
        let path = dir.write(
            "cameras.txt",
            concat!(
                "# Camera list with one line of data per camera:\n",
                "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n",
                "1 SIMPLE_PINHOLE 640 480 500.0 320.0 240.0\n",
                "2 PINHOLE 1280 720 800.0 810.0 640.0 360.0\n",
            ),
        );

        let cameras = read_cameras_text(&path).expect("parse cameras");
        assert_eq!(cameras.len(), 2);

        let simple = &cameras[0];
        assert_eq!(simple.id, 1);
        assert_eq!(simple.model, "SIMPLE_PINHOLE");
        assert_eq!(simple.width, 640);
        assert_eq!(simple.height, 480);
        assert_eq!(simple.params, vec![500.0, 320.0, 240.0]);
        let intr = simple.intrinsics.expect("simple pinhole intrinsics");
        assert_eq!(
            (intr.fx, intr.fy, intr.cx, intr.cy),
            (500.0, 500.0, 320.0, 240.0)
        );
        assert_eq!((intr.width, intr.height), (640, 480));

        let pinhole = &cameras[1];
        let intr = pinhole.intrinsics.expect("pinhole intrinsics");
        assert_eq!(
            (intr.fx, intr.fy, intr.cx, intr.cy),
            (800.0, 810.0, 640.0, 360.0)
        );
    }

    #[test]
    fn colmap_read_cameras_keeps_raw_model_for_others() {
        let dir = TempDir::new("colmap_cameras_raw");
        let path = dir.write(
            "cameras.txt",
            "3 OPENCV 640 480 500.0 500.0 320.0 240.0 0.1 -0.2 0.001 0.002\n",
        );

        let cameras = read_cameras_text(&path).expect("parse cameras");
        assert_eq!(cameras.len(), 1);
        assert_eq!(cameras[0].model, "OPENCV");
        assert_eq!(cameras[0].params.len(), 8);
        assert!(cameras[0].intrinsics.is_none());
    }

    #[test]
    fn colmap_read_cameras_rejects_too_few_fields() {
        let dir = TempDir::new("colmap_cameras_short");
        let path = dir.write("cameras.txt", "1 PINHOLE 640\n");
        let err = read_cameras_text(&path).expect_err("short line must fail");
        assert!(matches!(err, Error::ParseError(_)));
    }

    #[test]
    fn colmap_read_cameras_rejects_wrong_param_count() {
        let dir = TempDir::new("colmap_cameras_params");
        // PINHOLE with only 3 params.
        let path = dir.write("cameras.txt", "1 PINHOLE 640 480 500.0 320.0 240.0\n");
        assert!(read_cameras_text(&path).is_err());
    }

    #[test]
    fn colmap_read_images_parses_pose_and_points() {
        let dir = TempDir::new("colmap_images");
        let path = dir.write(
            "images.txt",
            concat!(
                "# Image list with two lines of data per image:\n",
                "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n",
                "#   POINTS2D[] as (X, Y, POINT3D_ID)\n",
                "1 1 0 0 0 0 0 0 1 image1.jpg\n",
                "10.0 20.0 1 30.0 40.0 2 -1.0 -1.0 -1\n",
                "2 1 0 0 0 1 2 3 1 image2.jpg\n",
                "\n",
            ),
        );

        let images = read_images_text(&path).expect("parse images");
        assert_eq!(images.len(), 2);

        assert_eq!(images[0].id, 1);
        assert_eq!(images[0].camera_id, 1);
        assert_eq!(images[0].name, "image1.jpg");
        assert_eq!(images[0].points2d.len(), 3);
        assert_eq!(
            images[0].points2d[0],
            Point2D {
                x: 10.0,
                y: 20.0,
                point3d_id: 1
            }
        );
        assert_eq!(images[0].points2d[2].point3d_id, -1);

        assert_eq!(images[1].name, "image2.jpg");
        // The file's `1 2 3` is COLMAP world-to-camera `t` with identity
        // rotation. The stored pose is camera-to-world, so the camera center
        // is the negation.
        assert_eq!(
            images[1].pose.translation,
            Vector3::new(-1.0, -2.0, -3.0),
            "camera-to-world translation is the camera center"
        );
        assert!(images[1].points2d.is_empty());
    }

    #[test]
    fn colmap_read_images_rejects_missing_points_line() {
        let dir = TempDir::new("colmap_images_missing");
        // The second image has no POINTS2D[] line before EOF.
        let path = dir.write(
            "images.txt",
            concat!(
                "1 1 0 0 0 0 0 0 1 image1.jpg\n",
                "10.0 20.0 1\n",
                "2 1 0 0 0 1 2 3 1 image2.jpg\n",
            ),
        );
        let err = read_images_text(&path).expect_err("missing points line must fail");
        assert!(matches!(err, Error::ParseError(_)));
    }

    #[test]
    fn colmap_read_images_rejects_non_multiple_of_three() {
        let dir = TempDir::new("colmap_images_triples");
        let path = dir.write(
            "images.txt",
            concat!("1 1 0 0 0 0 0 0 1 image1.jpg\n", "10.0 20.0 1 30.0 40.0\n",),
        );
        assert!(read_images_text(&path).is_err());
    }

    #[test]
    fn colmap_read_images_missing_file_is_err() {
        let dir = TempDir::new("colmap_images_missing_file");
        assert!(read_images_text(dir.missing("images.txt")).is_err());
    }

    #[test]
    fn colmap_read_points3d_parses_track() {
        let dir = TempDir::new("colmap_points3d");
        let path = dir.write(
            "points3D.txt",
            concat!(
                "# 3D point list with one line of data per point:\n",
                "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n",
                "1 0.5 -1.5 2.5 255 128 0 0.5 1 0 2 3\n",
                "2 -1.0 0.0 1.0 0 255 0 1.25\n",
            ),
        );

        let points = read_points3d_text(&path).expect("parse points3D");
        assert_eq!(points.len(), 2);

        let p = &points[0];
        assert_eq!(p.id, 1);
        assert_eq!(p.position, Point3::new(0.5, -1.5, 2.5));
        assert_eq!(p.color, [255, 128, 0]);
        assert_eq!(p.error, 0.5);
        assert_eq!(p.track, vec![(1, 0), (2, 3)]);

        assert_eq!(points[1].color, [0, 255, 0]);
        assert!(points[1].track.is_empty());
    }

    #[test]
    fn colmap_read_points3d_rejects_odd_track() {
        let dir = TempDir::new("colmap_points3d_odd");
        let path = dir.write("points3D.txt", "1 0 0 0 255 255 255 1.0 1 0 2\n");
        let err = read_points3d_text(&path).expect_err("odd track must fail");
        assert!(matches!(err, Error::ParseError(_)));
    }

    #[test]
    fn colmap_read_points3d_rejects_bad_colour() {
        let dir = TempDir::new("colmap_points3d_colour");
        let path = dir.write("points3D.txt", "1 0 0 0 999 255 255 1.0\n");
        assert!(read_points3d_text(&path).is_err());
    }

    #[test]
    fn colmap_read_points3d_missing_file_is_err() {
        let dir = TempDir::new("colmap_points3d_missing");
        assert!(read_points3d_text(dir.missing("points3D.txt")).is_err());
    }

    /// A `SIMPLE_PINHOLE` plus a `PINHOLE` camera, with the `intrinsics` values
    /// the reader derives for them, so a round trip can assert full equality.
    fn sample_cameras() -> Vec<Camera> {
        vec![
            Camera {
                id: 1,
                model: "SIMPLE_PINHOLE".to_owned(),
                width: 640,
                height: 480,
                params: vec![500.0, 320.0, 240.0],
                intrinsics: Some(CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480)),
            },
            Camera {
                id: 2,
                model: "PINHOLE".to_owned(),
                width: 1280,
                height: 720,
                params: vec![800.0, 810.0, 640.0, 360.0],
                intrinsics: Some(CameraIntrinsics::new(800.0, 810.0, 640.0, 360.0, 1280, 720)),
            },
        ]
    }

    #[test]
    fn colmap_write_cameras_text_round_trips() {
        let dir = TempDir::new("colmap_write_cameras");
        let path = dir.missing("cameras.txt");
        let original = sample_cameras();

        write_cameras_text(&path, &original).expect("write cameras");

        let text = fs::read_to_string(&path).expect("read raw cameras");
        assert!(text.starts_with(
            "# Camera list with one line of data per camera:\n\
             #   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        ));
        assert!(
            text.ends_with('\n'),
            "file must end with a trailing newline"
        );

        let parsed = read_cameras_text(&path).expect("parse cameras");
        assert_eq!(parsed.len(), original.len());
        for (got, want) in parsed.iter().zip(original.iter()) {
            assert_eq!(got.id, want.id);
            assert_eq!(got.model, want.model);
            assert_eq!(got.width, want.width);
            assert_eq!(got.height, want.height);
            assert_eq!(got.params, want.params);
            match (got.intrinsics, want.intrinsics) {
                (Some(g), Some(w)) => assert_eq!(
                    (g.fx, g.fy, g.cx, g.cy, g.width, g.height),
                    (w.fx, w.fy, w.cx, w.cy, w.width, w.height)
                ),
                (None, None) => {}
                _ => panic!("intrinsics presence mismatch after round trip"),
            }
        }
    }

    /// One image with several observations (including a `-1` point id) and one
    /// image with zero observations (so its `POINTS2D[]` line must be blank).
    fn sample_images() -> Vec<Image> {
        vec![
            Image {
                id: 1,
                pose: Pose::from_quat_translation(
                    unit_quaternion_from_wxyz(0.5, 0.5, 0.5, 0.5, "test").unwrap(),
                    Vector3::new(1.0, 2.0, 3.0),
                ),
                camera_id: 1,
                name: "image.jpg".to_owned(),
                points2d: vec![
                    Point2D {
                        x: 100.0,
                        y: 200.0,
                        point3d_id: 1,
                    },
                    Point2D {
                        x: 300.0,
                        y: 400.0,
                        point3d_id: -1,
                    },
                    Point2D {
                        x: 12.5,
                        y: -7.25,
                        point3d_id: 42,
                    },
                ],
            },
            Image {
                id: 2,
                pose: Pose::from_quat_translation(
                    unit_quaternion_from_wxyz(1.0, 0.0, 0.0, 0.0, "test").unwrap(),
                    Vector3::new(0.0, 0.0, 0.0),
                ),
                camera_id: 1,
                name: "empty.png".to_owned(),
                points2d: vec![],
            },
        ]
    }

    #[test]
    fn colmap_write_images_text_round_trips() {
        let dir = TempDir::new("colmap_write_images");
        let path = dir.missing("images.txt");
        let original = sample_images();

        write_images_text(&path, &original).expect("write images");

        let text = fs::read_to_string(&path).expect("read raw images");
        assert!(text.starts_with(
            "# Image list with two lines of data per image:\n\
             #   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n\
             #   POINTS2D[] as (X, Y, POINT3D_ID)\n"
        ));
        assert!(
            text.ends_with('\n'),
            "file must end with a trailing newline"
        );

        // 3 comment lines + 2 lines per image; the last image has no
        // observations, so its POINTS2D[] line is blank.
        //
        // The Pose on `Image` is camera-to-world. The header line is COLMAP's
        // world-to-camera encoding of that pose, i.e. its inverse.
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3 + 2 * original.len());
        let w2c = original[0].pose.inverse();
        let (qw, qx, qy, qz) = (
            colmap_component(w2c.rotation.w),
            colmap_component(w2c.rotation.i),
            colmap_component(w2c.rotation.j),
            colmap_component(w2c.rotation.k),
        );
        let (tx, ty, tz) = (
            colmap_component(w2c.translation.x),
            colmap_component(w2c.translation.y),
            colmap_component(w2c.translation.z),
        );
        assert_eq!(
            lines[3],
            format!("1 {qw:?} {qx:?} {qy:?} {qz:?} {tx:?} {ty:?} {tz:?} 1 image.jpg"),
            "images.txt stores world-to-camera; Image::pose is camera-to-world"
        );
        assert_eq!(lines[4], "100.0 200.0 1 300.0 400.0 -1 12.5 -7.25 42");
        // Identity camera-to-world inverts to identity world-to-camera.
        assert_eq!(lines[5], "2 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 empty.png");
        assert_eq!(
            lines[6], "",
            "an image with no observations gets a blank line"
        );

        let parsed = read_images_text(&path).expect("parse images");
        assert_eq!(parsed.len(), original.len());
        for (got, want) in parsed.iter().zip(original.iter()) {
            assert_eq!(got.id, want.id);
            assert_eq!(got.camera_id, want.camera_id);
            assert_eq!(got.name, want.name);
            assert_eq!(got.points2d, want.points2d);
            let got_q = (
                got.pose.rotation.w,
                got.pose.rotation.i,
                got.pose.rotation.j,
                got.pose.rotation.k,
            );
            let want_q = (
                want.pose.rotation.w,
                want.pose.rotation.i,
                want.pose.rotation.j,
                want.pose.rotation.k,
            );
            assert_eq!(got_q, want_q);
            // Reading restores the camera-to-world pose that was stored.
            assert_eq!(got.pose.translation, want.pose.translation);
        }
    }

    /// A camera at world `(1, 0, 0)` with identity rotation. COLMAP writes
    /// that as world-to-camera `t = (-1, 0, 0)`. The stored pose is
    /// camera-to-world: the translation is the camera center, and
    /// `transform_point` of the camera-frame origin is that center.
    #[test]
    fn colmap_read_images_stores_camera_to_world() {
        let dir = TempDir::new("colmap_camera_to_world");
        let path = dir.write("images.txt", concat!("1 1 0 0 0 -1 0 0 1 cam.jpg\n", "\n"));

        let images = read_images_text(&path).expect("parse images");
        let pose = images[0].pose;
        assert_eq!(
            pose.translation,
            Vector3::new(1.0, 0.0, 0.0),
            "camera-to-world translation is the camera center"
        );
        assert_eq!(
            pose.transform_point(&Point3::origin()),
            Point3::new(1.0, 0.0, 0.0),
            "camera-to-world maps the camera-frame origin to the camera center"
        );
        assert_eq!(
            pose.transform_point(&Point3::new(0.0, 0.0, 1.0)),
            Point3::new(1.0, 0.0, 1.0)
        );
    }

    #[test]
    fn colmap_write_points3d_text_round_trips() {
        let dir = TempDir::new("colmap_write_points3d");
        let path = dir.missing("points3D.txt");
        let original = vec![
            Point3D {
                id: 1,
                position: Point3::new(1.0, 2.0, 3.0),
                color: [255, 128, 0],
                error: 0.5,
                track: vec![(1, 0), (2, 4), (3, 2)],
            },
            Point3D {
                id: 2,
                position: Point3::new(-1.25, 0.0, 4.5),
                color: [0, 0, 255],
                error: 1.75,
                track: vec![],
            },
        ];

        write_points3d_text(&path, &original).expect("write points3D");

        let text = fs::read_to_string(&path).expect("read raw points3D");
        assert!(text.starts_with(
            "# 3D point list with one line of data per point:\n\
             #   POINT3D_ID, X, Y, Z, R, G, B, ERROR, \
             TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
        ));
        assert!(
            text.ends_with('\n'),
            "file must end with a trailing newline"
        );

        let parsed = read_points3d_text(&path).expect("parse points3D");
        assert_eq!(parsed, original);
    }

    #[test]
    fn colmap_write_unwritable_path_is_err() {
        let dir = TempDir::new("colmap_write_err");
        // The parent directory does not exist, so the write must fail cleanly.
        let unwritable = dir.path().join("no_such_dir").join("model.txt");

        assert!(matches!(
            write_cameras_text(&unwritable, &sample_cameras()),
            Err(Error::IoError(_))
        ));
        assert!(matches!(
            write_images_text(&unwritable, &sample_images()),
            Err(Error::IoError(_))
        ));
        assert!(matches!(
            write_points3d_text(
                &unwritable,
                &[Point3D {
                    id: 1,
                    position: Point3::new(0.0, 0.0, 0.0),
                    color: [0, 0, 0],
                    error: 0.0,
                    track: vec![],
                }]
            ),
            Err(Error::IoError(_))
        ));
    }
}
