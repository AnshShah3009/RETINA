//! `.splat` I/O: scenes of 3D Gaussians as web viewers load them.
//!
//! The file has no header. Every Gaussian is a record of 32 bytes, little
//! endian:
//!
//! | bytes | content |
//! | --- | --- |
//! | 0..12 | position `x y z`, `f32` |
//! | 12..24 | standard deviation along the three axes, `f32` |
//! | 24..28 | red, green, blue, opacity, 0 to 255 |
//! | 28..32 | rotation `w x y z`, each `round(128 q + 128)` |
//!
//! All values are ready to draw. A trained scene in PLY format stores the
//! logarithm of the deviation, the logit of the opacity and spherical harmonics
//! instead; the colour here is the one without view dependence.
//!
//! The layout is that of OpenCV 5.1 (`ptcloud/src/splat.hpp`, `splat.cpp` and
//! `io_splat.cpp`), which reads such files and does not write them.

use crate::{Error, Result};
use nalgebra::{Point3, Quaternion, Vector3};
use std::io::{Read, Write};

const RECORD: usize = 32;

/// One Gaussian of a `.splat` file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Splat {
    pub position: Point3<f32>,
    /// Standard deviation along the axes of the Gaussian, in scene units.
    pub scale: Vector3<f32>,
    /// Red, green and blue from 0 to 1.
    pub color: [f32; 3],
    /// 0 is invisible, 1 opaque.
    pub opacity: f32,
    /// Turns the axes of the Gaussian into those of the scene. As read, it has
    /// the length 1 only up to the rounding to bytes. One of length 0 stands
    /// for no rotation.
    pub rotation: Quaternion<f32>,
}

/// Read a `.splat` file.
///
/// The values are returned as stored; a damaged file may hold numbers that are
/// not finite.
///
/// # Errors
///
/// [`Error::ParseError`] when the length is 0 or no multiple of 32 bytes, as
/// in OpenCV, and [`Error::IoError`] when reading fails.
///
/// # Examples
///
/// ```
/// use cv_io::{Splat, read_splat, write_splat};
/// use nalgebra::{Point3, Quaternion, Vector3};
///
/// let ball = Splat {
///     position: Point3::new(0.0, 1.0, 5.0),
///     scale: Vector3::new(0.1, 0.1, 0.1),
///     color: [1.0, 0.0, 0.0],
///     opacity: 1.0,
///     rotation: Quaternion::identity(),
/// };
/// let mut file = Vec::new();
/// write_splat(&mut file, &[ball])?;
/// let scene = read_splat(&file[..])?;
/// assert_eq!(scene[0].position, ball.position);
/// # Ok::<(), cv_io::Error>(())
/// ```
pub fn read_splat<R: Read>(mut reader: R) -> Result<Vec<Splat>> {
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    let (records, rest) = bytes.as_chunks::<RECORD>();
    if records.is_empty() || !rest.is_empty() {
        return Err(Error::ParseError(format!(
            "Not a .splat file: {} bytes is no positive multiple of {RECORD}",
            bytes.len()
        )));
    }
    Ok(records.iter().map(decode).collect())
}

fn decode(record: &[u8; RECORD]) -> Splat {
    let float = |at: usize| {
        f32::from_le_bytes([record[at], record[at + 1], record[at + 2], record[at + 3]])
    };
    let unit = |at: usize| f32::from(record[at]) / 255.0;
    let signed = |at: usize| (f32::from(record[at]) - 128.0) / 128.0;
    Splat {
        position: Point3::new(float(0), float(4), float(8)),
        scale: Vector3::new(float(12), float(16), float(20)),
        color: [unit(24), unit(25), unit(26)],
        opacity: unit(27),
        rotation: Quaternion::new(signed(28), signed(29), signed(30), signed(31)),
    }
}

/// Write a `.splat` file, in the order of `splats`.
///
/// Colour, opacity and rotation are rounded to bytes, and colour and opacity
/// are limited to 0 to 1 first. A viewer that draws while it loads shows the
/// first records first, so put large opaque Gaussians in front.
///
/// # Errors
///
/// [`Error::InvalidInput`], before anything is written, when `splats` is empty,
/// for which the format has no valid file, or when one has a value that is not
/// finite or a negative scale. [`Error::IoError`] when writing fails.
///
/// See [`read_splat`] for an example.
pub fn write_splat<W: Write>(writer: &mut W, splats: &[Splat]) -> Result<()> {
    if splats.is_empty() {
        return Err(Error::InvalidInput(
            "A .splat file needs at least one Gaussian".to_string(),
        ));
    }
    for (i, s) in splats.iter().enumerate() {
        let finite = s.position.iter().chain(&s.color).chain(&s.rotation.coords);
        if !finite.chain([&s.opacity]).all(|v| v.is_finite())
            || !s.scale.iter().all(|v| v.is_finite() && *v >= 0.0)
        {
            return Err(Error::InvalidInput(format!(
                "Gaussian {i} has a value that is not finite or a negative scale"
            )));
        }
    }
    let mut buffer = Vec::with_capacity(RECORD * splats.len().min(2048));
    for chunk in splats.chunks(2048) {
        buffer.clear();
        for splat in chunk {
            buffer.extend_from_slice(&encode(splat));
        }
        writer.write_all(&buffer)?;
    }
    writer.flush()?;
    Ok(())
}

fn encode(splat: &Splat) -> [u8; RECORD] {
    let mut record = [0; RECORD];
    let floats = splat.position.iter().chain(splat.scale.iter());
    for (out, v) in record.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
        *out = v.to_le_bytes();
    }
    let [r, g, b] = splat.color.map(crate::color_to_u8);
    record[24..28].copy_from_slice(&[r, g, b, crate::color_to_u8(splat.opacity)]);

    // Rounding, or cutting off as some writers do, changes the length by up to
    // 1/64. Such a quaternion is kept as it is, so that a file that is read
    // and written again does not drift.
    let q = splat.rotation;
    let largest = q.coords.amax();
    let q = if largest == 0.0 {
        Quaternion::identity()
    } else if (q.norm() - 1.0).abs() <= 1.0 / 64.0 {
        q
    } else {
        // By the largest part first: the squares may underflow or overflow.
        let q = q / largest;
        q / q.norm()
    };
    let byte = |v: f32| (v * 128.0 + 128.0).round() as u8;
    record[28..].copy_from_slice(&[byte(q.w), byte(q.i), byte(q.j), byte(q.k)]);
    record
}
