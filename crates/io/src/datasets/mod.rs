//! Standard dataset loaders for visual odometry / SLAM benchmarking.
//!
//! This module parses the on-disk formats of the datasets that visual
//! localization, structure-from-motion and SLAM systems are most commonly
//! evaluated on. Each submodule documents the exact layout it consumes and
//! cites the upstream source of that layout:
//!
//! * [`euroc`] — EuRoC MAV / ETH ASL `data.csv`, ground-truth state, camera
//!   image index, IMU samples and `sensor.yaml`. The export of the TUM-VI
//!   dataset has the same layout.
//! * [`kalibr`] — camera chains and IMU noise written by Kalibr, which is how
//!   TUM-VI ships its calibration.
//! * [`tum`] — TUM RGB-D benchmark `rgb.txt` / `depth.txt` / `groundtruth.txt`
//!   plus the standard greedy timestamp association, and the exposure times of
//!   the photometric TUM datasets.
//! * [`kitti`] — KITTI odometry `poses.txt` (row-major 3x4 `[R|t]`) and
//!   `times.txt`, the calibration of every KITTI benchmark, and the GPS/IMU
//!   records of the raw recordings.
//! * [`colmap`] — COLMAP model, text and binary: cameras, images, points, and
//!   the rigs and frames of COLMAP 3.12 and newer.
//!
//! Every loader validates the structure and numerics of its input and reports a
//! descriptive [`cv_core::Error`] on malformed data. None of them panic on bad
//! input: truncated lines, non-numeric fields, wrong column/field counts and
//! degenerate quaternions all produce an error, and an unreadable path surfaces
//! as [`cv_core::Error::IoError`].
//!
//! The dataset image and point-cloud binaries themselves are out of scope.

pub mod colmap;
pub mod euroc;
pub mod kalibr;
pub mod kitti;
pub mod tum;
mod yaml;

use crate::Result;

/// Parse a single (already whitespace-split) token as `f64`.
///
/// `ctx` is a pre-formatted location string such as `"file.txt: line 3"` used
/// only to build a descriptive error message; the token itself is trimmed
/// before parsing.
pub(crate) fn parse_f64(field: &str, ctx: &str) -> Result<f64> {
    let value: f64 = field.trim().parse().map_err(|e| {
        cv_core::Error::ParseError(format!("{ctx}: cannot parse {field:?} as f64: {e}"))
    })?;
    // `f64::from_str` accepts "inf", "infinity", "NaN" and their signed forms -
    // they are valid IEEE-754 spellings, not syntax errors. Every dataset reader
    // routes through here, so a single malformed column carrying one of them
    // produced a pose or a timestamp of `inf` and it propagated all the way into
    // the trajectory, where it silently poisons every metric computed from it.
    //
    // A dataset that legitimately contains a non-finite value has no use for it:
    // there is no finite result to derive from one.
    if !value.is_finite() {
        return Err(cv_core::Error::ParseError(format!(
            "{ctx}: {field:?} is not a finite number (NaN and infinity are rejected)"
        )));
    }
    Ok(value)
}

/// Parse a single (already whitespace-split) token as `i64`.
pub(crate) fn parse_i64(field: &str, ctx: &str) -> Result<i64> {
    field.trim().parse::<i64>().map_err(|e| {
        cv_core::Error::ParseError(format!("{ctx}: cannot parse {field:?} as i64: {e}"))
    })
}

/// Build a *normalised* unit quaternion from raw `(w, x, y, z)` components.
///
/// Dataset files frequently store quaternions with a norm that differs from one
/// by a few ULPs, so the components are rescaled to unit length instead of being
/// trusted as-is. Degenerate inputs (zero-length or non-finite) are rejected
/// with an error rather than silently producing NaNs.
pub(crate) fn unit_quaternion_from_wxyz(
    w: f64,
    x: f64,
    y: f64,
    z: f64,
    ctx: &str,
) -> Result<nalgebra::UnitQuaternion<f64>> {
    let norm = (w * w + x * x + y * y + z * z).sqrt();
    if !norm.is_finite() || norm < 1e-12 {
        return Err(cv_core::Error::ParseError(format!(
            "{ctx}: degenerate quaternion ({w}, {x}, {y}, {z}) (norm = {norm})"
        )));
    }
    Ok(nalgebra::UnitQuaternion::from_quaternion(
        nalgebra::Quaternion::new(w / norm, x / norm, y / norm, z / norm),
    ))
}

/// The rotation closest to a row-major 3x3 block read from a file.
///
/// Files round the entries, many to six digits, so the block is a rotation only
/// up to about 2e-6. Up to 1e-5 is taken as rounding and removed; scale, shear
/// and reflection are errors.
pub(crate) fn rotation_from_rows(m: [f64; 9], ctx: &str) -> Result<nalgebra::UnitQuaternion<f64>> {
    const TOLERANCE: f64 = 1e-5;
    let r = nalgebra::Matrix3::from_row_slice(&m);
    let det = r.determinant();
    if !det.is_finite() || det.abs() < 1e-12 {
        return Err(cv_core::Error::ParseError(format!(
            "{ctx}: the 3x3 block is singular (determinant {det}), so it is not a rotation"
        )));
    }
    let deviation = (r * r.transpose() - nalgebra::Matrix3::identity()).amax();
    if (det - 1.0).abs() > TOLERANCE || deviation > TOLERANCE {
        return Err(cv_core::Error::ParseError(format!(
            "{ctx}: the 3x3 block is not a proper rotation: determinant {det}, \
             rows off orthonormal by {deviation:.1e}"
        )));
    }
    // One Newton step towards the orthogonal polar factor. The error is squared,
    // so 1e-5 becomes 1e-10, and a second step takes that below rounding.
    let step = |r: nalgebra::Matrix3<f64>| 1.5 * r - 0.5 * r * r.transpose() * r;
    let r = nalgebra::Rotation3::from_matrix_unchecked(step(step(r)));
    Ok(nalgebra::UnitQuaternion::new_normalize(
        nalgebra::UnitQuaternion::from_rotation_matrix(&r).into_inner(),
    ))
}

/// Parse exactly `N` tokens as finite numbers.
pub(crate) fn parse_array<'a, const N: usize>(
    fields: impl IntoIterator<Item = &'a str>,
    ctx: &str,
) -> Result<[f64; N]> {
    let values = fields
        .into_iter()
        .map(|field| parse_f64(field, ctx))
        .collect::<Result<Vec<_>>>()?;
    <[f64; N]>::try_from(values).map_err(|v| {
        cv_core::Error::ParseError(format!("{ctx}: expected {N} numbers, found {}", v.len()))
    })
}

/// The lines of a text file that hold data, with a location for error messages.
/// Blank lines and comments with `#` are left out.
pub(crate) fn data_lines<'a>(
    text: &'a str,
    path: &'a std::path::Path,
) -> impl Iterator<Item = (String, &'a str)> {
    text.lines()
        .enumerate()
        .map(|(i, line)| (i + 1, line.trim()))
        .filter(|(_, line)| !line.is_empty() && !line.starts_with('#'))
        .map(move |(n, line)| (format!("{}: line {n}", path.display()), line))
}

/// Test-only helpers shared by the per-format unit tests.
///
/// Creates a unique directory under [`std::env::temp_dir`] that is removed when
/// the guard is dropped, so the tests are hermetic and leave nothing behind.
/// Only `std` is used (the crate intentionally has no `tempfile` dependency).
#[cfg(test)]
pub(crate) mod test_util {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    /// A unique temporary directory that deletes itself on drop.
    pub struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        /// Create a fresh unique temporary directory tagged with `tag`.
        pub fn new(tag: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!(
                "cv_io_datasets_{tag}_{}_{seq}_{nanos}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        /// Directory path.
        pub fn path(&self) -> &Path {
            &self.path
        }

        /// Write `contents` to `name` inside the directory and return its path.
        pub fn write(&self, name: &str, contents: &str) -> PathBuf {
            let p = self.path.join(name);
            std::fs::write(&p, contents).expect("write temp file");
            p
        }

        /// Path for a file that does **not** exist (for missing-file tests).
        pub fn missing(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}
