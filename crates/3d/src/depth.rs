//! Moving depth images from one camera to another.
//!
//! [`DepthRegistration`] lines a depth image up with a colour camera next to
//! the depth sensor. [`warp_frame`] shows a depth image and its colours as the
//! same camera would see them from another place.
//!
//! The pixel rules are those of OpenCV 5's `depth_registration.cpp` and
//! `odometry.cpp` in `modules/ptcloud/src` (Apache-2.0).

use cv_core::{Distortion, Error, Result};
use nalgebra::{Matrix4, RowVector4};
use rayon::prelude::*;

use crate::CameraIntrinsics;

mod sealed {
    pub trait Sealed {}
    impl Sealed for u16 {}
    impl Sealed for f32 {}
}

/// A depth sample: `u16` in millimetres, where 0 means no measurement, or
/// `f32` in metres, where NaN, infinity, 0 and negative values do.
///
/// Results use 0 and NaN for "no measurement".
pub trait DepthSample: sealed::Sealed + Copy + Default + PartialOrd + Send + Sync {
    /// The value of a pixel without a measurement in a result.
    const MISSING: Self;
    /// Units of this type in a metre.
    const PER_METRE: f64;
    /// The depth in units of this type, if there is a measurement.
    fn measured(self) -> Option<f64>;
    /// The nearest sample to `depth`, if it can be represented.
    fn from_units(depth: f64) -> Option<Self>;
}

impl DepthSample for u16 {
    const MISSING: Self = 0;
    const PER_METRE: f64 = 1000.0;

    fn measured(self) -> Option<f64> {
        (self != 0).then_some(self as f64)
    }

    fn from_units(depth: f64) -> Option<Self> {
        let rounded = nearest(depth);
        (1.0..=u16::MAX as f64)
            .contains(&rounded)
            .then_some(rounded as u16)
    }
}

impl DepthSample for f32 {
    const MISSING: Self = f32::NAN;
    const PER_METRE: f64 = 1.0;

    fn measured(self) -> Option<f64> {
        (self > 0.0 && self.is_finite()).then_some(self as f64)
    }

    fn from_units(depth: f64) -> Option<Self> {
        depth.is_finite().then_some(depth as f32)
    }
}

/// Moves depth images from a depth camera into a colour camera, so that depth
/// and colour of one pixel belong together (OpenCV's `registerDepth`).
#[derive(Debug, Clone)]
pub struct DepthRegistration {
    pub depth_camera: CameraIntrinsics,
    pub color_camera: CameraIntrinsics,
    /// Lens distortion of the colour camera. The depth image must be free of
    /// distortion.
    pub color_distortion: Distortion,
    /// Takes a point from the depth camera's coordinates to the colour
    /// camera's, in metres.
    pub depth_to_color: Matrix4<f32>,
    /// Also write each sample to the pixels to the left, above, and above left.
    /// This closes the gaps that open when the colour image is finer than the
    /// depth image, and hides background seen through them.
    pub dilate: bool,
}

impl DepthRegistration {
    /// Registers one depth image of the depth camera's size, row by row.
    ///
    /// The result has the size of the colour camera. Each sample goes to the
    /// pixel nearest to its projection, and the smallest depth wins. A pixel
    /// that no sample reaches holds [`DepthSample::MISSING`]; so do samples
    /// that end up behind the camera.
    ///
    /// # Errors
    ///
    /// [`Error::DimensionMismatch`] if `depth` does not have the size of the
    /// depth camera, [`Error::InvalidInput`] if a focal length is not positive
    /// or the transform is not finite.
    ///
    /// # Example
    ///
    /// The colour camera sits 10 cm to the right of the depth camera, so a
    /// point 1 m away moves 10 pixels to the left at a focal length of 100:
    ///
    /// ```
    /// use cv_3d::{CameraIntrinsics, depth::DepthRegistration};
    /// use cv_core::Distortion;
    /// use nalgebra::{Matrix4, Vector3};
    ///
    /// let camera = CameraIntrinsics::new(100.0, 100.0, 16.0, 12.0, 32, 24);
    /// let registration = DepthRegistration {
    ///     depth_camera: camera,
    ///     color_camera: camera,
    ///     color_distortion: Distortion::none(),
    ///     depth_to_color: Matrix4::new_translation(&Vector3::new(-0.1, 0.0, 0.0)),
    ///     dilate: false,
    /// };
    /// let mut depth = vec![0u16; 32 * 24];
    /// depth[5 * 32 + 20] = 1000;
    /// let registered = registration.register(&depth)?;
    /// assert_eq!(registered[5 * 32 + 10], 1000);
    /// assert_eq!(registered.iter().filter(|&&d| d != 0).count(), 1);
    /// # Ok::<(), cv_core::Error>(())
    /// ```
    pub fn register<D: DepthSample>(&self, depth: &[D]) -> Result<Vec<D>> {
        check_camera(&self.depth_camera)?;
        check_camera(&self.color_camera)?;
        check_length("depth", depth.len(), &self.depth_camera)?;
        let [rx, ry, rz] = motion_rows::<D>(&self.depth_to_color)?;
        let from = Pinhole::from(&self.depth_camera);
        let to = Pinhole::from(&self.color_camera);
        let lens = self.color_distortion;
        let [k1, k2, p1, p2, k3] = [lens.k1, lens.k2, lens.p1, lens.p2, lens.k3];
        let straight = [k1, k2, p1, p2, k3] == [0.0; 5];

        let (width, height) = (
            self.color_camera.width as usize,
            self.color_camera.height as usize,
        );
        let (per_fx, per_fy) = (1.0 / from.fx, 1.0 / from.fy);
        let hits = project(depth, self.depth_camera.width as usize, |x, y, z| {
            let p = [(x - from.cx) * z * per_fx, (y - from.cy) * z * per_fy, z];
            let at = |r: &RowVector4<f64>| r.x * p[0] + r.y * p[1] + r.z * p[2] + r.w;
            let depth = at(&rz);
            if depth <= 0.0 {
                return None;
            }
            let (mut u, mut v) = (at(&rx) / depth, at(&ry) / depth);
            if !straight {
                (u, v) = lens.apply(u, v);
            }
            let u = nearest(u * to.fx + to.cx);
            let v = nearest(v * to.fy + to.cy);
            Some((pixel(u, v, width, height)?, D::from_units(depth)?))
        });

        let mut registered = vec![D::MISSING; width * height];
        let mut put = |at: usize, z: D| {
            let old = &mut registered[at];
            if old.measured().is_none() || z < *old {
                *old = z;
            }
        };
        for (at, z) in hits {
            if at == NOWHERE {
                continue;
            }
            let at = at as usize;
            put(at, z);
            if self.dilate {
                let (left, up) = (!at.is_multiple_of(width), at >= width);
                if left {
                    put(at - 1, z);
                }
                if up {
                    put(at - width, z);
                }
                if left && up {
                    put(at - width - 1, z);
                }
            }
        }
        Ok(registered)
    }
}

/// A frame seen from another place; see [`warp_frame`].
#[derive(Debug, Clone, PartialEq)]
pub struct WarpedFrame<D, P> {
    /// Depth from the new place, [`DepthSample::MISSING`] where nothing is
    /// known.
    pub depth: Vec<D>,
    /// The colour of the point seen, `P::default()` where nothing is known.
    pub image: Vec<P>,
    /// Which pixels are known.
    pub mask: Vec<bool>,
}

/// Show a depth image and its colours from another place (OpenCV's
/// `warpFrame`).
///
/// Every pixel with a measurement is moved into space, transformed by `motion`
/// (which takes a point from the old camera's coordinates to the new one's, in
/// metres) and drawn at its new pixel; the nearest point wins. The usual use is
/// to check an odometry result: warp the first frame by the estimated motion
/// and compare it with the second one.
///
/// `image` may hold any pixel type, such as `u8` or `[u8; 3]`. Without colours,
/// pass `&vec![(); depth.len()]`. Pixels that are false in `mask` are left out.
///
/// As in OpenCV, a point is drawn at its projected position rounded *down*,
/// which leaves an unmoved frame unchanged but shifts moved ones by half a
/// pixel on average. Unlike OpenCV, `u16` depth always counts as millimetres
/// and the motion as metres, and 65535 is an ordinary depth.
///
/// # Errors
///
/// [`Error::DimensionMismatch`] if an input does not have the size of the
/// camera, [`Error::InvalidInput`] if a focal length is not positive or the
/// motion is not finite.
///
/// # Example
///
/// ```
/// use cv_3d::{CameraIntrinsics, depth::warp_frame};
/// use nalgebra::{Matrix4, Vector3};
///
/// let camera = CameraIntrinsics::new(4.0, 4.0, 1.5, 0.5, 4, 2);
/// let depth = [1.0f32; 8];
/// let image = [10u8, 11, 12, 13, 20, 21, 22, 23];
/// // A quarter metre to the side is one pixel at this distance.
/// let motion = Matrix4::new_translation(&Vector3::new(0.25, 0.0, 0.0));
/// let warped = warp_frame(&depth, &image, None, &camera, &motion)?;
/// assert_eq!(warped.image, [0, 10, 11, 12, 0, 20, 21, 22]);
/// assert_eq!(warped.mask[..2], [false, true]);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn warp_frame<D: DepthSample, P: Copy + Default>(
    depth: &[D],
    image: &[P],
    mask: Option<&[bool]>,
    camera: &CameraIntrinsics,
    motion: &Matrix4<f32>,
) -> Result<WarpedFrame<D, P>> {
    check_camera(camera)?;
    check_length("depth", depth.len(), camera)?;
    check_length("image", image.len(), camera)?;
    if let Some(mask) = mask {
        check_length("mask", mask.len(), camera)?;
    }
    let (width, height) = (camera.width as usize, camera.height as usize);
    let Pinhole { fx, fy, cx, cy } = Pinhole::from(camera);
    let [rx, ry, rz] = motion_rows::<D>(motion)?;

    // K R K^-1 and K t, multiplied out so that no rotation gives exactly the
    // identity: rounding down would turn 6.9999 into 6.
    let row = |r: RowVector4<f64>, f: f64, c: f64| {
        let a = (f * r.x + c * rz.x) / fx;
        let b = (f * r.y + c * rz.y) / fy;
        (a, b, f * r.w + c * rz.w)
    };
    let (_, ub, ut) = row(rx, fx, cx);
    let (va, _, vt) = row(ry, fy, cy);
    let ua = rx.x + cx * rz.x / fx;
    let vb = ry.y + cy * rz.y / fy;
    let uc = cx * (rz.z - rx.x) - cx * cx * rz.x / fx - cy * ub + fx * rx.z;
    let vc = cy * (rz.z - ry.y) - cy * cy * rz.y / fy - cx * va + fy * ry.z;
    let (wa, wb) = (rz.x / fx, rz.y / fy);
    let wc = rz.z - cx * wa - cy * wb;

    let hits = project(depth, width, |x, y, z| {
        let from = y as usize * width + x as usize;
        if mask.is_some_and(|m| !m[from]) {
            return None;
        }
        let w = (wa * x + wb * y + wc) * z + rz.w;
        if w <= 0.0 {
            return None;
        }
        let u = ((ua * x + ub * y + uc) * z + ut) / w;
        let v = ((va * x + vb * y + vc) * z + vt) / w;
        let to = pixel(u, v, width, height)?;
        D::from_units(w)?;
        Some((to, w as f32))
    });

    let mut nearest = vec![f32::INFINITY; depth.len()];
    let mut warped = vec![P::default(); depth.len()];
    for (&(to, w), &color) in hits.iter().zip(image) {
        if to != NOWHERE && w < nearest[to as usize] {
            nearest[to as usize] = w;
            warped[to as usize] = color;
        }
    }
    // Below this a second thread costs more than it saves.
    let seen = || nearest.par_iter().with_min_len(16 * 1024);
    let sample = |&w: &f32| D::from_units(w as f64).unwrap_or(D::MISSING);
    Ok(WarpedFrame {
        depth: seen().map(sample).collect(),
        image: warped,
        mask: seen().map(|w| w.is_finite()).collect(),
    })
}

/// The camera in `f64`.
struct Pinhole {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
}

impl From<&CameraIntrinsics> for Pinhole {
    fn from(c: &CameraIntrinsics) -> Self {
        Self {
            fx: c.fx as f64,
            fy: c.fy as f64,
            cx: c.cx as f64,
            cy: c.cy as f64,
        }
    }
}

fn check_camera(c: &CameraIntrinsics) -> Result<()> {
    let positive = |f: f32| f > 0.0 && f.is_finite();
    if positive(c.fx) && positive(c.fy) && c.cx.is_finite() && c.cy.is_finite() {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!("unusable camera {c:?}")))
    }
}

fn check_length(what: &str, length: usize, c: &CameraIntrinsics) -> Result<()> {
    if length == c.width as usize * c.height as usize {
        Ok(())
    } else {
        Err(Error::DimensionMismatch(format!(
            "{length} {what} pixels for a camera of {} x {}",
            c.width, c.height
        )))
    }
}

/// The three rows of a rigid motion, with the translation in units of `D`.
fn motion_rows<D: DepthSample>(motion: &Matrix4<f32>) -> Result<[RowVector4<f64>; 3]> {
    if !motion.iter().all(|v| v.is_finite()) {
        return Err(Error::InvalidInput("the motion is not finite".into()));
    }
    Ok([0, 1, 2].map(|i| {
        let mut row = motion.row(i).map(|v| v as f64);
        row.w *= D::PER_METRE;
        row
    }))
}

/// The nearest whole number, of two the even one, for `x >= -0.5`; below that,
/// something negative. (`round_ties_even` is a function call on x86-64 without
/// SSE 4.1, and takes longer than the rest of the projection.)
#[inline(always)]
fn nearest(x: f64) -> f64 {
    if x < -0.5 {
        return -1.0;
    }
    let up = (x + 0.5) as i64;
    let tie_to_odd = up as f64 - x == 0.5 && up & 1 == 1;
    (up - tie_to_odd as i64) as f64
}

/// Index of the pixel that holds the position `(u, v)`, rounded down, if it is in
/// the image.
#[inline(always)]
fn pixel(u: f64, v: f64, width: usize, height: usize) -> Option<u32> {
    let inside = u >= 0.0 && v >= 0.0 && u < width as f64 && v < height as f64;
    inside.then(|| (v as usize * width + u as usize) as u32)
}

/// Marks a sample that is not drawn.
const NOWHERE: u32 = u32::MAX;

/// Calls `target(x, y, depth)` for every measurement, on all threads. One entry
/// for every pixel in image order, so that drawing them does not depend on the
/// number of threads; the others point [`NOWHERE`].
fn project<D: DepthSample, T: Copy + Default + Send>(
    depth: &[D],
    width: usize,
    target: impl Fn(f64, f64, f64) -> Option<(u32, T)> + Sync,
) -> Vec<(u32, T)> {
    let mut hits = vec![(NOWHERE, T::default()); depth.len()];
    let width = width.max(1);
    hits.par_chunks_mut(width)
        .zip(depth.par_chunks(width))
        .enumerate()
        // Below this a second thread costs more than it saves.
        .with_min_len((16 * 1024 / width).max(1))
        .for_each(|(y, (hits, row))| {
            for (x, (hit, d)) in hits.iter_mut().zip(row).enumerate() {
                if let Some(z) = d.measured()
                    && let Some(to) = target(x as f64, y as f64, z)
                {
                    *hit = to;
                }
            }
        });
    hits
}

#[cfg(test)]
mod tests {
    use super::nearest;

    #[test]
    fn nearest_is_round_ties_even() {
        for i in -8..4000 {
            let x = i as f64 * 0.0625;
            for x in [x.next_down(), x, x.next_up()] {
                let want = x.round_ties_even();
                if want >= 0.0 {
                    assert_eq!(nearest(x), want, "{x}");
                } else {
                    assert!(nearest(x) < 0.0, "{x}");
                }
            }
        }
    }
}
