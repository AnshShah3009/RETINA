//! Rigs and frames, which COLMAP has since version 3.12.
//!
//! A rig is a set of sensors that are fixed to each other, and a frame is one
//! moment at which the sensors of a rig recorded something. Models of older
//! versions have neither; COLMAP then takes every camera for a rig and every
//! image for a frame.
//!
//! ```text
//! rigs.txt    RIG_ID NUM_SENSORS REF_SENSOR_TYPE REF_SENSOR_ID,
//!             then per further sensor: TYPE ID HAS_POSE [QW QX QY QZ TX TY TZ]
//! frames.txt  FRAME_ID RIG_ID QW QX QY QZ TX TY TZ NUM_DATA_IDS,
//!             then per data id: SENSOR_TYPE SENSOR_ID DATA_ID
//! rigs.bin    u64 count, then per rig: u32 id, u32 sensors, i32 type, u32 id,
//!             then per further sensor: i32 type, u32 id, u8 has pose, [f64; 7]
//! frames.bin  u64 count, then per frame: u32 id, u32 rig id, [f64; 7],
//!             u32 count, then per data id: i32 type, u32 sensor id, u64 data id
//! ```
//!
//! On disk the poses are sensor-from-rig and rig-from-world. Like
//! [`Image::pose`](super::Image::pose) they are inverted on load and again on
//! writing, so that a pose here always maps into the larger frame.

use super::binary::{Reader, put_f64s};
use super::{colmap_component, parse_int};
use crate::datasets::{data_lines, parse_array, unit_quaternion_from_wxyz};
use cv_core::{Error, Pose, Result};
use nalgebra::Vector3;
use std::fmt::Write;
use std::fs;
use std::path::Path;

/// The kinds of sensors that COLMAP knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SensorKind {
    /// A camera; its id is a [`Camera::id`](super::Camera::id).
    Camera,
    /// An inertial sensor.
    Imu,
}

impl SensorKind {
    /// The number in the binary files.
    fn code(self) -> i32 {
        self as i32
    }

    /// The name in the text files.
    fn name(self) -> &'static str {
        match self {
            Self::Camera => "CAMERA",
            Self::Imu => "IMU",
        }
    }
}

/// A sensor: its kind, and its number among the sensors of that kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SensorId {
    /// Kind of the sensor.
    pub kind: SensorKind,
    /// Number of the sensor.
    pub id: u32,
}

impl SensorId {
    /// The sensor of a camera.
    pub fn camera(id: u32) -> Self {
        let kind = SensorKind::Camera;
        Self { kind, id }
    }
}

/// A sensor on a rig.
#[derive(Debug, Clone, Copy)]
pub struct RigSensor {
    /// Which sensor it is.
    pub sensor: SensorId,
    /// Sensor to rig, or `None` when it is not known.
    pub pose: Option<Pose>,
}

/// A set of sensors that are fixed to each other.
#[derive(Debug, Clone)]
pub struct Rig {
    /// Rig id.
    pub id: u32,
    /// The sensors. The first one is the reference sensor: it is the origin of
    /// the rig, so its pose is always the identity.
    pub sensors: Vec<RigSensor>,
}

impl Rig {
    /// Sensor to rig, if the rig has this sensor and its pose is known.
    pub fn sensor_pose(&self, sensor: SensorId) -> Option<Pose> {
        self.sensors.iter().find(|s| s.sensor == sensor)?.pose
    }
}

/// What one sensor recorded in a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrameData {
    /// The sensor, which is one of the rig.
    pub sensor: SensorId,
    /// For a camera, an [`Image::id`](super::Image::id).
    pub data_id: u64,
}

/// One moment at which the sensors of a rig recorded something.
#[derive(Debug, Clone)]
pub struct Frame {
    /// Frame id.
    pub id: u32,
    /// The [`Rig::id`] of the rig.
    pub rig_id: u32,
    /// Rig to world. The translation is where the rig was.
    pub pose: Pose,
    /// What the sensors recorded.
    pub data: Vec<FrameData>,
}

/// The seven numbers of the file for a pose, which is inverted: `qw qx qy qz tx
/// ty tz`.
pub(super) fn pose_to_file(pose: &Pose) -> [f64; 7] {
    let inverse = pose.inverse();
    let (q, t) = (&inverse.rotation, &inverse.translation);
    [q.w, q.i, q.j, q.k, t.x, t.y, t.z].map(colmap_component)
}

fn pose_from_file([w, x, y, z, tx, ty, tz]: [f64; 7], ctx: &str) -> Result<Pose> {
    let rotation = unit_quaternion_from_wxyz(w, x, y, z, ctx)?;
    Ok(Pose::from_quat_translation(rotation, Vector3::new(tx, ty, tz)).inverse())
}

/// What the format asks of a rig: a reference sensor at the origin.
pub(super) fn check_rig(rig: &Rig) -> Result<()> {
    let at_origin = |s: &RigSensor| {
        s.pose
            .is_some_and(|p| p.translation.norm() == 0.0 && p.rotation.angle() == 0.0)
    };
    if rig.sensors.first().is_some_and(at_origin) {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "rig {}: the first sensor is the reference and must have the identity as its pose",
            rig.id
        )))
    }
}

/// The whitespace-separated fields of one line.
struct Fields<'a> {
    rest: std::str::SplitWhitespace<'a>,
    ctx: String,
}

impl<'a> Fields<'a> {
    fn next(&mut self, what: &str) -> Result<&'a str> {
        self.rest
            .next()
            .ok_or_else(|| Error::ParseError(format!("{}: the line ends before {what}", self.ctx)))
    }

    fn int<T: std::str::FromStr<Err = std::num::ParseIntError>>(
        &mut self,
        what: &str,
    ) -> Result<T> {
        parse_int(self.next(what)?, what, &self.ctx)
    }

    fn sensor(&mut self) -> Result<SensorId> {
        let kind = match self.next("a sensor type")? {
            "CAMERA" => SensorKind::Camera,
            "IMU" => SensorKind::Imu,
            other => {
                return Err(Error::ParseError(format!(
                    "{}: unknown sensor type {other:?}",
                    self.ctx
                )));
            }
        };
        let id = self.int("sensor id")?;
        Ok(SensorId { kind, id })
    }

    fn pose(&mut self) -> Result<Pose> {
        pose_from_file(
            parse_array(self.rest.by_ref().take(7), &self.ctx)?,
            &self.ctx,
        )
    }

    fn finish(mut self) -> Result<()> {
        match self.rest.next() {
            None => Ok(()),
            Some(extra) => Err(Error::ParseError(format!(
                "{}: unexpected {extra:?} at the end of the line",
                self.ctx
            ))),
        }
    }
}

/// Parse every data line of a file with `record`.
fn read_lines<T>(path: &Path, record: impl Fn(&mut Fields) -> Result<T>) -> Result<Vec<T>> {
    let text = fs::read_to_string(path)?;
    data_lines(&text, path)
        .map(|(ctx, line)| {
            let mut fields = Fields {
                rest: line.split_whitespace(),
                ctx,
            };
            let value = record(&mut fields)?;
            fields.finish()?;
            Ok(value)
        })
        .collect()
}

/// The sensors of a rig, from two functions that read a sensor and its pose.
fn collect_sensors<S>(
    source: &mut S,
    count: u32,
    sensor: impl Fn(&mut S) -> Result<SensorId>,
    pose: impl Fn(&mut S) -> Result<Option<Pose>>,
) -> Result<Vec<RigSensor>> {
    // The count is not used to allocate, since it may be damaged.
    let mut sensors = Vec::new();
    for i in 0..count {
        sensors.push(RigSensor {
            sensor: sensor(source)?,
            pose: match i {
                0 => Some(Pose::identity()),
                _ => pose(source)?,
            },
        });
    }
    Ok(sensors)
}

/// Read `rigs.txt`.
pub fn read_rigs_text<P: AsRef<Path>>(path: P) -> Result<Vec<Rig>> {
    read_lines(path.as_ref(), |fields| {
        let id = fields.int("rig id")?;
        let count = fields.int("number of sensors")?;
        let sensors = collect_sensors(fields, count, Fields::sensor, |fields| {
            match fields.next("whether the pose is known")? {
                "0" => Ok(None),
                "1" => fields.pose().map(Some),
                other => Err(Error::ParseError(format!(
                    "{}: HAS_POSE must be 0 or 1, not {other:?}",
                    fields.ctx
                ))),
            }
        })?;
        Ok(Rig { id, sensors })
    })
}

/// Read `rigs.bin`.
pub fn read_rigs_binary<P: AsRef<Path>>(path: P) -> Result<Vec<Rig>> {
    let path = path.as_ref();
    let bytes = fs::read(path)?;
    let mut r = Reader::new(&bytes, path);
    let count = r.count(4 + 4, "rigs")?;
    let mut rigs = Vec::with_capacity(count);
    for _ in 0..count {
        let (id, count) = (r.u32()?, r.u32()?);
        let sensors = collect_sensors(&mut r, count, read_sensor, |r| match r.array::<1>()? {
            [0] => Ok(None),
            [1] => read_pose(r, &format!("rig {id}")).map(Some),
            [other] => Err(r.error(format_args!("rig {id} has the pose flag {other}"))),
        })?;
        rigs.push(Rig { id, sensors });
    }
    r.finish()?;
    Ok(rigs)
}

/// Read `frames.txt`.
pub fn read_frames_text<P: AsRef<Path>>(path: P) -> Result<Vec<Frame>> {
    read_lines(path.as_ref(), |fields| {
        let id = fields.int("frame id")?;
        let rig_id = fields.int("rig id")?;
        let pose = fields.pose()?;
        let count: u32 = fields.int("number of data ids")?;
        let mut data = Vec::new();
        for _ in 0..count {
            data.push(FrameData {
                sensor: fields.sensor()?,
                data_id: fields.int("data id")?,
            });
        }
        Ok(Frame {
            id,
            rig_id,
            pose,
            data,
        })
    })
}

/// Read `frames.bin`.
pub fn read_frames_binary<P: AsRef<Path>>(path: P) -> Result<Vec<Frame>> {
    let path = path.as_ref();
    let bytes = fs::read(path)?;
    let mut r = Reader::new(&bytes, path);
    let count = r.count(4 + 4 + 7 * 8 + 4, "frames")?;
    let mut frames = Vec::with_capacity(count);
    for _ in 0..count {
        let (id, rig_id) = (r.u32()?, r.u32()?);
        let pose = read_pose(&mut r, &format!("frame {id}"))?;
        let count = r.u32()?;
        let mut data = Vec::new();
        for _ in 0..count {
            data.push(FrameData {
                sensor: read_sensor(&mut r)?,
                data_id: r.u64()?,
            });
        }
        frames.push(Frame {
            id,
            rig_id,
            pose,
            data,
        });
    }
    r.finish()?;
    Ok(frames)
}

fn read_sensor(r: &mut Reader) -> Result<SensorId> {
    let kind = match r.u32()? {
        0 => SensorKind::Camera,
        1 => SensorKind::Imu,
        other => return Err(r.error(format_args!("unknown sensor type {}", other as i32))),
    };
    let id = r.u32()?;
    Ok(SensorId { kind, id })
}

fn read_pose(r: &mut Reader, what: &str) -> Result<Pose> {
    let mut v = [0.0; 7];
    for slot in &mut v {
        *slot = r.f64()?;
    }
    pose_from_file(v, &format!("{}: {what}", r.path.display()))
}

/// Write `rigs.txt`.
///
/// # Errors
/// If the first sensor of a rig is not at its origin, or if `path` cannot be
/// written.
pub fn write_rigs_text<P: AsRef<Path>>(path: P, rigs: &[Rig]) -> Result<()> {
    let mut out = String::from(concat!(
        "# Rig calib list with one line of data per calib:\n",
        "#   RIG_ID, NUM_SENSORS, REF_SENSOR_TYPE, REF_SENSOR_ID, ",
        "SENSORS[] as (SENSOR_TYPE, SENSOR_ID, HAS_POSE, [QW, QX, QY, QZ, TX, TY, TZ])\n",
    ));
    for rig in rigs {
        check_rig(rig)?;
        // Writing to a string cannot fail.
        let _ = write!(out, "{} {}", rig.id, rig.sensors.len());
        for (i, s) in rig.sensors.iter().enumerate() {
            let _ = write!(out, " {} {}", s.sensor.kind.name(), s.sensor.id);
            if i > 0 {
                let _ = write!(out, " {}", u8::from(s.pose.is_some()));
                push_pose(&mut out, s.pose.as_ref());
            }
        }
        out.push('\n');
    }
    fs::write(path, out)?;
    Ok(())
}

/// Write `frames.txt`.
///
/// # Errors
/// If `path` cannot be written.
pub fn write_frames_text<P: AsRef<Path>>(path: P, frames: &[Frame]) -> Result<()> {
    let mut out = String::from(concat!(
        "# Frame list with one line of data per frame:\n",
        "#   FRAME_ID, RIG_ID, RIG_FROM_WORLD[QW, QX, QY, QZ, TX, TY, TZ], ",
        "NUM_DATA_IDS, DATA_IDS[] as (SENSOR_TYPE, SENSOR_ID, DATA_ID)\n",
    ));
    for frame in frames {
        let _ = write!(out, "{} {}", frame.id, frame.rig_id);
        push_pose(&mut out, Some(&frame.pose));
        let _ = write!(out, " {}", frame.data.len());
        for d in &frame.data {
            let _ = write!(
                out,
                " {} {} {}",
                d.sensor.kind.name(),
                d.sensor.id,
                d.data_id
            );
        }
        out.push('\n');
    }
    fs::write(path, out)?;
    Ok(())
}

fn push_pose(out: &mut String, pose: Option<&Pose>) {
    for v in pose.iter().flat_map(|p| pose_to_file(p)) {
        let _ = write!(out, " {v:?}");
    }
}

/// Write `rigs.bin`.
///
/// # Errors
/// If the first sensor of a rig is not at its origin, or if `path` cannot be
/// written.
pub fn write_rigs_binary<P: AsRef<Path>>(path: P, rigs: &[Rig]) -> Result<()> {
    let mut out = (rigs.len() as u64).to_le_bytes().to_vec();
    for rig in rigs {
        check_rig(rig)?;
        out.extend(rig.id.to_le_bytes());
        out.extend((rig.sensors.len() as u32).to_le_bytes());
        for (i, s) in rig.sensors.iter().enumerate() {
            put_sensor(&mut out, s.sensor);
            if i > 0 {
                out.push(u8::from(s.pose.is_some()));
                if let Some(pose) = &s.pose {
                    put_f64s(&mut out, &pose_to_file(pose));
                }
            }
        }
    }
    fs::write(path, out)?;
    Ok(())
}

/// Write `frames.bin`.
///
/// # Errors
/// If `path` cannot be written.
pub fn write_frames_binary<P: AsRef<Path>>(path: P, frames: &[Frame]) -> Result<()> {
    let mut out = (frames.len() as u64).to_le_bytes().to_vec();
    for frame in frames {
        out.extend(frame.id.to_le_bytes());
        out.extend(frame.rig_id.to_le_bytes());
        put_f64s(&mut out, &pose_to_file(&frame.pose));
        out.extend((frame.data.len() as u32).to_le_bytes());
        for d in &frame.data {
            put_sensor(&mut out, d.sensor);
            out.extend(d.data_id.to_le_bytes());
        }
    }
    fs::write(path, out)?;
    Ok(())
}

fn put_sensor(out: &mut Vec<u8>, sensor: SensorId) {
    out.extend(sensor.kind.code().to_le_bytes());
    out.extend(sensor.id.to_le_bytes());
}
