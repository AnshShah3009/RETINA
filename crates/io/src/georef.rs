//! Keeping georeferenced coordinates usable in `f32`.
//!
//! RETINA point clouds are `f32`. Map coordinates are large: at a UTM northing
//! of 5,000,000 m neighbouring `f32` values are 0.5 m apart, so a survey loaded
//! directly loses everything finer than that. The `*_with_offset` readers
//! subtract one shared `f64` offset before the conversion and return it, so
//! `offset + point` is the original coordinate.

use nalgebra::{Point3, Vector3};

/// The coordinate frame a reader stores its points in.
///
/// The offset is the first point rounded to whole units. That needs neither a
/// second pass nor an `f64` copy of the cloud, and a point is then at most one
/// cloud diameter from the local origin.
pub(crate) enum Frame {
    /// Points keep the coordinates of the file.
    World,
    /// Points are relative to the offset; `None` until the first point.
    Local(Option<Vector3<f64>>),
}

impl Frame {
    /// Convert one file coordinate. The result is not finite if the input was
    /// not, or if the coordinate does not fit in `f32`; callers reject that.
    #[inline]
    pub(crate) fn point(&mut self, x: f64, y: f64, z: f64) -> Point3<f32> {
        match self {
            Frame::World => Point3::new(x as f32, y as f32, z as f32),
            Frame::Local(offset) => {
                let o = offset.get_or_insert_with(|| Vector3::new(x.round(), y.round(), z.round()));
                Point3::new((x - o.x) as f32, (y - o.y) as f32, (z - o.z) as f32)
            }
        }
    }

    /// Parse a text coordinate at the precision this frame keeps.
    ///
    /// `World` parses as `f32` directly: going through `f64` rounds twice, and
    /// for a few long decimals that gives the other neighbour.
    #[inline]
    pub(crate) fn parse(&self, token: &str) -> Option<f64> {
        match self {
            Frame::World => token.parse::<f32>().ok().map(f64::from),
            Frame::Local(_) => token.parse().ok(),
        }
    }

    /// The offset to return: zero for a cloud without points.
    pub(crate) fn offset(&self) -> Vector3<f64> {
        match self {
            Frame::Local(Some(offset)) => *offset,
            _ => Vector3::zeros(),
        }
    }
}
