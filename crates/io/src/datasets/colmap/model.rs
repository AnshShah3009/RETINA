//! A whole model: the files of one folder, checked against each other.

use super::rig::check_rig;
use super::{
    Camera, Frame, FrameData, Image, Point3D, Rig, RigSensor, SensorId, SensorKind,
    read_cameras_binary, read_cameras_text, read_frames_binary, read_frames_text,
    read_images_binary, read_images_text, read_points3d_binary, read_points3d_text,
    read_rigs_binary, read_rigs_text, write_cameras_binary, write_cameras_text,
    write_frames_binary, write_frames_text, write_images_binary, write_images_text,
    write_points3d_binary, write_points3d_text, write_rigs_binary, write_rigs_text,
};
use cv_core::{Error, Pose, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::Hash;
use std::path::Path;

/// A COLMAP reconstruction.
///
/// # Example
/// ```
/// use cv_core::Pose;
/// use cv_io::datasets::colmap::{Camera, Image, Model, Point2D, Point3D};
///
/// # fn main() -> cv_core::Result<()> {
/// let model = Model {
///     cameras: vec![Camera {
///         id: 1,
///         model: "SIMPLE_PINHOLE".into(),
///         width: 640,
///         height: 480,
///         params: vec![500.0, 320.0, 240.0],
///         intrinsics: None,
///     }],
///     images: vec![Image {
///         id: 1,
///         pose: Pose::identity(),
///         camera_id: 1,
///         name: "a.png".into(),
///         points2d: vec![Point2D { x: 320.0, y: 240.0, point3d_id: 1 }],
///     }],
///     points: vec![Point3D {
///         id: 1,
///         position: nalgebra::Point3::new(0.0, 0.0, 2.0),
///         color: [255, 0, 0],
///         error: 0.0,
///         track: vec![(1, 0)],
///     }],
///     ..Model::default()
/// };
/// let dir = std::env::temp_dir().join(format!("colmap_doc_{}", std::process::id()));
/// # std::fs::create_dir_all(&dir)?;
/// model.write_binary(&dir)?;
/// let read = Model::read(&dir)?;
/// assert_eq!(read.points, model.points);
/// // COLMAP takes each camera of such a model for a rig, and each image for a frame.
/// assert_eq!((read.rigs.len(), read.frames.len()), (1, 1));
/// # std::fs::remove_dir_all(&dir).ok();
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Default)]
pub struct Model {
    /// Cameras.
    pub cameras: Vec<Camera>,
    /// Images with their observations.
    pub images: Vec<Image>,
    /// 3-D points.
    pub points: Vec<Point3D>,
    /// Rigs. Empty, like `frames`, in a model from before COLMAP 3.12.
    pub rigs: Vec<Rig>,
    /// Frames.
    pub frames: Vec<Frame>,
}

impl Model {
    /// Read the model in a folder, usually `sparse/0`: the binary form if it is
    /// there and the text form otherwise, like COLMAP.
    ///
    /// Where frames give the pose of an image, it is taken from them and not
    /// from the image, also like COLMAP.
    ///
    /// # Errors
    /// If a file is missing or damaged, or if the files do not fit together, as
    /// [`check`](Self::check) describes. Only the rigs and frames may be missing.
    pub fn read<P: AsRef<Path>>(dir: P) -> Result<Self> {
        let dir = dir.as_ref();
        let complete = |extension: &str| {
            ["cameras", "images", "points3D"]
                .iter()
                .all(|name| dir.join(format!("{name}.{extension}")).is_file())
        };
        let mut model = if complete("bin") {
            let (images, points) = rayon::join(
                || read_images_binary(dir.join("images.bin")),
                || read_points3d_binary(dir.join("points3D.bin")),
            );
            Self {
                cameras: read_cameras_binary(dir.join("cameras.bin"))?,
                images: images?,
                points: points?,
                rigs: read_if_present(&dir.join("rigs.bin"), read_rigs_binary)?,
                frames: read_if_present(&dir.join("frames.bin"), read_frames_binary)?,
            }
        } else if complete("txt") {
            let (images, points) = rayon::join(
                || read_images_text(dir.join("images.txt")),
                || read_points3d_text(dir.join("points3D.txt")),
            );
            Self {
                cameras: read_cameras_text(dir.join("cameras.txt"))?,
                images: images?,
                points: points?,
                rigs: read_if_present(&dir.join("rigs.txt"), read_rigs_text)?,
                frames: read_if_present(&dir.join("frames.txt"), read_frames_text)?,
            }
        } else {
            return Err(Error::InvalidInput(format!(
                "{}: no COLMAP model: it needs cameras, images and points3D, all .bin or all .txt",
                dir.display()
            )));
        };
        let in_dir = |e: Error| Error::InvalidInput(format!("{}: {e}", dir.display()));
        model.check_references().map_err(in_dir)?;
        let poses = model.poses_from_frames();
        for image in &mut model.images {
            if let Some(pose) = poses.get(&image.id) {
                image.pose = *pose;
            }
        }
        Ok(model)
    }

    /// Write the binary form into a folder, which must exist.
    ///
    /// Always writes all five files: a model without rigs and frames gets one
    /// rig per camera and one frame per image. COLMAP before 3.12 ignores them.
    ///
    /// # Errors
    /// If [`check`](Self::check) fails or a file cannot be written.
    pub fn write_binary<P: AsRef<Path>>(&self, dir: P) -> Result<()> {
        let dir = dir.as_ref();
        let (rigs, frames) = self.checked_rigs_and_frames()?;
        write_cameras_binary(dir.join("cameras.bin"), &self.cameras)?;
        let (images, points) = rayon::join(
            || write_images_binary(dir.join("images.bin"), &self.images),
            || write_points3d_binary(dir.join("points3D.bin"), &self.points),
        );
        images.and(points)?;
        write_rigs_binary(dir.join("rigs.bin"), &rigs)?;
        write_frames_binary(dir.join("frames.bin"), &frames)
    }

    /// Write the text form into a folder, like [`write_binary`](Self::write_binary).
    ///
    /// [`read`](Self::read) and COLMAP prefer a binary model in the same folder.
    ///
    /// # Errors
    /// If [`check`](Self::check) fails or a file cannot be written.
    pub fn write_text<P: AsRef<Path>>(&self, dir: P) -> Result<()> {
        let dir = dir.as_ref();
        let (rigs, frames) = self.checked_rigs_and_frames()?;
        write_cameras_text(dir.join("cameras.txt"), &self.cameras)?;
        let (images, points) = rayon::join(
            || write_images_text(dir.join("images.txt"), &self.images),
            || write_points3d_text(dir.join("points3D.txt"), &self.points),
        );
        images.and(points)?;
        write_rigs_text(dir.join("rigs.txt"), &rigs)?;
        write_frames_text(dir.join("frames.txt"), &frames)
    }

    /// Check that the parts of the model fit together, so that COLMAP accepts it.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] if
    /// - an id occurs twice, or something refers to a camera, image, rig or
    ///   camera of a rig that does not exist,
    /// - a track names an observation that does not exist or belongs to another
    ///   point,
    /// - the model has rigs or frames but an image is not in exactly one frame,
    /// - an image has another pose than its frame. COLMAP would silently use the
    ///   one of the frame, so whoever moves the images must move the frames too,
    /// - the first sensor of a rig, its reference, has another pose than the
    ///   identity.
    ///
    /// An observation that names a point which does not exist, or whose track
    /// lacks it, is no error: tools that drop points leave such observations
    /// behind, and COLMAP reads and writes them as they are.
    pub fn check(&self) -> Result<()> {
        self.check_references()?;
        self.rigs.iter().try_for_each(check_rig)?;
        let poses = self.poses_from_frames();
        for image in &self.images {
            let Some(pose) = poses.get(&image.id) else {
                continue;
            };
            let angle = image.pose.rotation.angle_to(&pose.rotation);
            let distance = (image.pose.translation - pose.translation).norm();
            // Far above rounding, far below what matters.
            if angle > 1e-6 || distance > 1e-6 * (1.0 + pose.translation.norm()) {
                return Err(Error::InvalidInput(format!(
                    "image {} is {distance:.3e} and {angle:.3e} rad away from the pose \
                     that its frame gives it",
                    image.id
                )));
            }
        }
        Ok(())
    }

    fn check_references(&self) -> Result<()> {
        let cameras = by_id(&self.cameras, "camera", |c| c.id)?;
        let images = by_id(&self.images, "image", |i| i.id)?;
        by_id(&self.points, "point", |p| p.id)?;
        let rigs = by_id(&self.rigs, "rig", |r| r.id)?;
        by_id(&self.frames, "frame", |f| f.id)?;

        for image in &self.images {
            if !cameras.contains_key(&image.camera_id) {
                return Err(missing("image", image.id, "camera", image.camera_id));
            }
        }
        for rig in &self.rigs {
            by_id(&rig.sensors, "sensor of a rig", |s| s.sensor)?;
            for RigSensor { sensor, .. } in &rig.sensors {
                if sensor.kind == SensorKind::Camera && !cameras.contains_key(&sensor.id) {
                    return Err(missing("rig", rig.id, "camera", sensor.id));
                }
            }
        }
        // Most of the work: every observation is somewhere else in memory. The
        // error is that of the first point, whatever the number of threads.
        let wrong = (self.points.par_iter()).find_map_first(|p| check_track(p, &images).err());
        if let Some(error) = wrong {
            return Err(error);
        }

        let mut camera_of_image: HashMap<u64, u32> = HashMap::new();
        for frame in &self.frames {
            let Some(rig) = rigs.get(&frame.rig_id) else {
                return Err(missing("frame", frame.id, "rig", frame.rig_id));
            };
            for d in &frame.data {
                if d.sensor.kind != SensorKind::Camera {
                    continue;
                }
                if !rig.sensors.iter().any(|s| s.sensor == d.sensor) {
                    return Err(missing("frame", frame.id, "camera on its rig", d.sensor.id));
                }
                if !u32::try_from(d.data_id).is_ok_and(|id| images.contains_key(&id)) {
                    return Err(missing("frame", frame.id, "image", d.data_id));
                }
                if camera_of_image.insert(d.data_id, d.sensor.id).is_some() {
                    return Err(Error::InvalidInput(format!(
                        "image {} is in two frames",
                        d.data_id
                    )));
                }
            }
        }
        if self.rigs.is_empty() && self.frames.is_empty() {
            return Ok(());
        }
        for image in &self.images {
            if camera_of_image.get(&u64::from(image.id)) != Some(&image.camera_id) {
                return Err(Error::InvalidInput(format!(
                    "no frame has image {} of camera {}",
                    image.id, image.camera_id
                )));
            }
        }
        Ok(())
    }

    /// Camera to world for every image whose frame and sensor pose are known.
    fn poses_from_frames(&self) -> HashMap<u32, Pose> {
        let rigs: HashMap<u32, &Rig> = self.rigs.iter().map(|r| (r.id, r)).collect();
        let mut poses = HashMap::with_capacity(self.images.len());
        for frame in &self.frames {
            for d in &frame.data {
                let sensor = rigs
                    .get(&frame.rig_id)
                    .and_then(|r| r.sensor_pose(d.sensor));
                if let (SensorKind::Camera, Ok(id), Some(sensor)) =
                    (d.sensor.kind, u32::try_from(d.data_id), sensor)
                {
                    poses.insert(id, frame.pose.compose(&sensor));
                }
            }
        }
        poses
    }

    fn checked_rigs_and_frames(&self) -> Result<(Vec<Rig>, Vec<Frame>)> {
        self.check()?;
        if !(self.rigs.is_empty() && self.frames.is_empty()) {
            return Ok((self.rigs.clone(), self.frames.clone()));
        }
        let rig = |camera: &Camera| Rig {
            id: camera.id,
            sensors: vec![RigSensor {
                sensor: SensorId::camera(camera.id),
                pose: Some(Pose::identity()),
            }],
        };
        let frame = |image: &Image| Frame {
            id: image.id,
            rig_id: image.camera_id,
            pose: image.pose,
            data: vec![FrameData {
                sensor: SensorId::camera(image.camera_id),
                data_id: u64::from(image.id),
            }],
        };
        Ok((
            self.cameras.iter().map(rig).collect(),
            self.images.iter().map(frame).collect(),
        ))
    }
}

fn read_if_present<'a, T>(
    path: &'a Path,
    read: impl Fn(&'a Path) -> Result<Vec<T>>,
) -> Result<Vec<T>> {
    if path.is_file() {
        read(path)
    } else {
        Ok(Vec::new())
    }
}

fn missing(what: &str, id: u32, target: &str, target_id: impl std::fmt::Display) -> Error {
    Error::InvalidInput(format!(
        "{what} {id} refers to {target} {target_id}, which does not exist"
    ))
}

/// Index by id; an id that occurs twice is an error.
fn by_id<'a, T, K: Hash + Eq + Copy + std::fmt::Debug>(
    items: &'a [T],
    what: &str,
    id: impl Fn(&T) -> K,
) -> Result<HashMap<K, &'a T>> {
    let mut map = HashMap::with_capacity(items.len());
    for item in items {
        let id = id(item);
        if map.insert(id, item).is_some() {
            return Err(Error::InvalidInput(format!("{what} {id:?} occurs twice")));
        }
    }
    Ok(map)
}

/// Every element of a track must name an observation that is not of another
/// point.
fn check_track(point: &Point3D, images: &HashMap<u32, &Image>) -> Result<()> {
    for &(image_id, index) in &point.track {
        let seen = (images.get(&image_id)).and_then(|image| image.points2d.get(index as usize));
        let why = match seen {
            None => "which does not exist".to_owned(),
            Some(p) if p.point3d_id >= 0 && p.point3d_id as u64 != point.id => {
                format!("which belongs to point {}", p.point3d_id)
            }
            Some(_) => continue,
        };
        return Err(Error::InvalidInput(format!(
            "the track of point {} names observation {index} of image {image_id}, {why}",
            point.id
        )));
    }
    Ok(())
}
