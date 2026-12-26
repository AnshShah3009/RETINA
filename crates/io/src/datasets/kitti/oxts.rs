//! GPS/IMU records (OXTS RT3003) of the KITTI raw recordings.
//!
//! `oxts/data/0000000000.txt` holds one record of 30 numbers for each image, in
//! the order of `dataformat.txt` next to it, and `oxts/timestamps.txt` one time
//! per record. The tracking benchmark has the records of a whole sequence in
//! one file, a line each.

use crate::datasets::{data_lines, parse_array};
use cv_core::{Error, Pose, Result};
use nalgebra::{UnitQuaternion, Vector3};
use std::fs;
use std::path::Path;

/// One GPS/IMU record. The body axes are x forward, y left, z up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OxtsRecord {
    /// Latitude in degrees.
    pub latitude: f64,
    /// Longitude in degrees.
    pub longitude: f64,
    /// Altitude in metres.
    pub altitude: f64,
    /// Roll angle in radians, 0 when level, positive with the left side up.
    pub roll: f64,
    /// Pitch angle in radians, 0 when level, positive with the front down.
    pub pitch: f64,
    /// Heading in radians, 0 to the east, counter-clockwise.
    pub yaw: f64,
    /// Velocity towards the north in m/s.
    pub velocity_north: f64,
    /// Velocity towards the east in m/s.
    pub velocity_east: f64,
    /// Velocity forward, left and up, parallel to the earth's surface, in m/s.
    pub velocity: Vector3<f64>,
    /// Acceleration along the body axes in m/s^2, gravity included.
    pub acceleration: Vector3<f64>,
    /// Acceleration forward, left and up, parallel to the earth's surface.
    pub acceleration_level: Vector3<f64>,
    /// Angular rate around the body axes in rad/s.
    pub angular_rate: Vector3<f64>,
    /// Angular rate around forward, left and up, parallel to the earth's surface.
    pub angular_rate_level: Vector3<f64>,
    /// Accuracy of the position in metres.
    pub position_accuracy: f64,
    /// Accuracy of the velocity in m/s.
    pub velocity_accuracy: f64,
    /// Navigation status of the receiver.
    pub navigation_status: i32,
    /// Number of satellites in use.
    pub satellites: i32,
    /// Position mode of the receiver.
    pub position_mode: i32,
    /// Velocity mode of the receiver.
    pub velocity_mode: i32,
    /// Orientation mode of the receiver.
    pub orientation_mode: i32,
}

impl OxtsRecord {
    fn parse(line: &str, ctx: &str) -> Result<Self> {
        let v: [f64; 30] = parse_array(line.split_whitespace(), ctx)?;
        // At a pole the Mercator projection of the poses has no value.
        if v[0].abs() >= 90.0 || v[1].abs() > 360.0 {
            return Err(Error::ParseError(format!(
                "{ctx}: latitude {} and longitude {} are not a place on earth",
                v[0], v[1]
            )));
        }
        let mut flags = [0; 5];
        for (flag, &value) in flags.iter_mut().zip(&v[25..]) {
            if value.fract() != 0.0 || value.abs() > f64::from(i32::MAX) {
                return Err(Error::ParseError(format!(
                    "{ctx}: {value} is not a whole number, as fields 26 to 30 must be"
                )));
            }
            *flag = value as i32;
        }
        let vector = |i: usize| Vector3::new(v[i], v[i + 1], v[i + 2]);
        Ok(Self {
            latitude: v[0],
            longitude: v[1],
            altitude: v[2],
            roll: v[3],
            pitch: v[4],
            yaw: v[5],
            velocity_north: v[6],
            velocity_east: v[7],
            velocity: vector(8),
            acceleration: vector(11),
            acceleration_level: vector(14),
            angular_rate: vector(17),
            angular_rate_level: vector(20),
            position_accuracy: v[23],
            velocity_accuracy: v[24],
            navigation_status: flags[0],
            satellites: flags[1],
            position_mode: flags[2],
            velocity_mode: flags[3],
            orientation_mode: flags[4],
        })
    }

    /// Orientation of the body: turns body axes into east, north and up.
    pub fn orientation(&self) -> UnitQuaternion<f64> {
        UnitQuaternion::from_euler_angles(self.roll, self.pitch, self.yaw)
    }
}

/// Read the records of one file, a line each.
pub fn read_oxts_file<P: AsRef<Path>>(path: P) -> Result<Vec<OxtsRecord>> {
    let path = path.as_ref();
    let text = fs::read_to_string(path)?;
    data_lines(&text, path)
        .map(|(ctx, line)| OxtsRecord::parse(line, &ctx))
        .collect()
}

/// Read the `oxts` folder of a raw recording: its `timestamps.txt` and the files
/// in `data`, in the order of their names. Record `i` belongs to time `i`.
///
/// # Errors
/// If a file is damaged or does not hold exactly one record, or if the numbers
/// of records and times differ, since every later record would then have the
/// time of another one.
pub fn read_oxts<P: AsRef<Path>>(dir: P) -> Result<(Vec<i64>, Vec<OxtsRecord>)> {
    let dir = dir.as_ref();
    let timestamps = read_timestamps(dir.join("timestamps.txt"))?;

    let mut paths = Vec::new();
    for entry in fs::read_dir(dir.join("data"))? {
        let path = entry?.path();
        if path.extension().is_some_and(|e| e == "txt") {
            paths.push(path);
        }
    }
    paths.sort();
    if paths.len() != timestamps.len() {
        return Err(Error::InvalidInput(format!(
            "{}: {} records but {} timestamps",
            dir.display(),
            paths.len(),
            timestamps.len()
        )));
    }

    let mut records = Vec::with_capacity(paths.len());
    for path in &paths {
        let found = read_oxts_file(path)?;
        let &[record] = found.as_slice() else {
            return Err(Error::ParseError(format!(
                "{}: expected one record, found {}",
                path.display(),
                found.len()
            )));
        };
        records.push(record);
    }
    Ok((timestamps, records))
}

/// Read a `timestamps.txt` of a raw recording, in nanoseconds since 1970.
///
/// The lines are `2011-09-26 13:02:25.964389445`. They do not name a time zone
/// and are taken as UTC, so differences are exact but the absolute time may be
/// off by the zone.
pub fn read_timestamps<P: AsRef<Path>>(path: P) -> Result<Vec<i64>> {
    let path = path.as_ref();
    let text = fs::read_to_string(path)?;
    data_lines(&text, path)
        .map(|(ctx, line)| {
            parse_timestamp(line).ok_or_else(|| {
                Error::ParseError(format!(
                    "{ctx}: {line:?} is not a time of the form YYYY-MM-DD hh:mm:ss.nnnnnnnnn"
                ))
            })
        })
        .collect()
}

/// `YYYY-MM-DD hh:mm:ss[.fraction]` in nanoseconds since 1970.
fn parse_timestamp(line: &str) -> Option<i64> {
    let (date, time) = line.split_once(' ')?;
    let (time, fraction) = time.trim_start().split_once('.').unwrap_or((time, "0"));
    let [year, month, day] = integers(date, '-')?;
    let [hour, minute, second] = integers(time.trim_start(), ':')?;

    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let days_in_month = match month {
        2 => 28 + i64::from(leap),
        4 | 6 | 9 | 11 => 30,
        1..=12 => 31,
        _ => return None,
    };
    // Nanoseconds in an i64 end in 2262.
    let valid = (1970..2262).contains(&year)
        && (1..=days_in_month).contains(&day)
        && hour < 24
        && minute < 60
        && second < 60
        && (1..=9).contains(&fraction.len())
        && fraction.bytes().all(|b| b.is_ascii_digit());
    if !valid {
        return None;
    }
    let nanoseconds = fraction.parse::<i64>().ok()? * 10_i64.pow(9 - fraction.len() as u32);

    // Days since 1970, counting years from March so that a leap day comes last.
    let (y, m) = if month > 2 {
        (year, month - 3)
    } else {
        (year - 1, month + 9)
    };
    let days = 365 * y + y / 4 - y / 100 + y / 400 + (153 * m + 2) / 5 + day - 1 - 719_468;
    let seconds = ((days * 24 + hour) * 60 + minute) * 60 + second;
    Some(seconds * 1_000_000_000 + nanoseconds)
}

/// Exactly three unsigned integers.
fn integers(text: &str, separator: char) -> Option<[i64; 3]> {
    let mut parts = text.split(separator).map(|part| {
        (part.len() <= 4 && part.bytes().all(|b| b.is_ascii_digit()))
            .then(|| part.parse().ok())
            .flatten()
    });
    let out = [parts.next()??, parts.next()??, parts.next()??];
    parts.next().is_none().then_some(out)
}

/// Poses of the IMU in a frame with x east, y north and z up, whose origin is
/// the position of the first record.
///
/// This is the method of the KITTI development kit and of pykitti: a Mercator
/// projection with the scale of the first latitude. It is true to scale near the
/// start only: 10 km further north, distances come out about 0.2% too long at
/// the latitude of Karlsruhe.
///
/// The development kit then expresses the poses relative to the first one, which
/// is `poses[0].inverse().compose(&pose)`.
pub fn oxts_poses(records: &[OxtsRecord]) -> Vec<Pose> {
    const EARTH_RADIUS: f64 = 6_378_137.0;
    let Some(first) = records.first() else {
        return Vec::new();
    };
    let scale = first.latitude.to_radians().cos() * EARTH_RADIUS;
    let position = |r: &OxtsRecord| {
        let north = ((90.0 + r.latitude).to_radians() / 2.0).tan().ln();
        Vector3::new(scale * r.longitude.to_radians(), scale * north, r.altitude)
    };
    let origin = position(first);
    records
        .iter()
        .map(|r| Pose::from_quat_translation(r.orientation(), position(r) - origin))
        .collect()
}
