//! From image pixels to the surface of the panorama and back.

use image::RgbImage;
use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;
use std::f64::consts::{FRAC_PI_2, PI};

use super::Projection;

/// A rectangle of panorama pixels. `x` and `y` can be negative.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Rect {
    pub x: i64,
    pub y: i64,
    pub w: usize,
    pub h: usize,
}

impl Rect {
    fn from_corners(x0: i64, y0: i64, x1: i64, y1: i64) -> Self {
        Self {
            x: x0,
            y: y0,
            w: (x1 - x0).max(0) as usize,
            h: (y1 - y0).max(0) as usize,
        }
    }

    pub fn right(&self) -> i64 {
        self.x + self.w as i64
    }

    pub fn bottom(&self) -> i64 {
        self.y + self.h as i64
    }

    pub fn is_empty(&self) -> bool {
        self.w == 0 || self.h == 0
    }

    pub fn union(&self, other: &Self) -> Self {
        Self::from_corners(
            self.x.min(other.x),
            self.y.min(other.y),
            self.right().max(other.right()),
            self.bottom().max(other.bottom()),
        )
    }

    pub fn intersection(&self, other: &Self) -> Self {
        Self::from_corners(
            self.x.max(other.x),
            self.y.max(other.y),
            self.right().min(other.right()),
            self.bottom().min(other.bottom()),
        )
    }
}

/// The surface that the images are painted on: `scale` pixels per radian, or
/// per unit of length for the plane.
#[derive(Debug, Clone, Copy)]
pub(super) struct Surface {
    pub projection: Projection,
    pub scale: f64,
}

impl Surface {
    /// The pixel of the panorama that shows the direction `ray`.
    pub fn project(&self, ray: &Vector3<f64>) -> Option<[f64; 2]> {
        let flat = ray.x.hypot(ray.z);
        let (u, v) = match self.projection {
            Projection::Plane if ray.z > 0.0 => (ray.x / ray.z, ray.y / ray.z),
            Projection::Plane => return None,
            Projection::Cylindrical => (ray.x.atan2(ray.z), ray.y / flat),
            Projection::Spherical => (ray.x.atan2(ray.z), ray.y.atan2(flat)),
        };
        let at = [u * self.scale, v * self.scale];
        (at[0].is_finite() && at[1].is_finite()).then_some(at)
    }

    /// The direction at pixel (u, v) is `(x * a, b, z * a)` with `(x, z)` from
    /// here and `(a, b)` from [`Surface::row`].
    fn column(&self, u: f64) -> (f64, f64) {
        let u = u / self.scale;
        match self.projection {
            Projection::Plane => (u, 1.0),
            Projection::Cylindrical | Projection::Spherical => u.sin_cos(),
        }
    }

    fn row(&self, v: f64) -> (f64, f64) {
        let v = v / self.scale;
        match self.projection {
            Projection::Plane | Projection::Cylindrical => (1.0, v),
            Projection::Spherical => (v.cos(), v.sin()),
        }
    }
}

/// An image on the surface: both matrices work on homogeneous pixels, whose
/// origin is the centre of the first pixel.
#[derive(Debug, Clone)]
pub(super) struct Placement {
    pub to_world: Matrix3<f64>,
    pub to_image: Matrix3<f64>,
    pub size: (u32, u32),
}

impl Placement {
    /// `None` for a matrix that has no inverse or is not finite.
    pub fn new(to_world: Matrix3<f64>, size: (u32, u32)) -> Option<Self> {
        let to_image = to_world.try_inverse()?;
        let finite = to_world.iter().chain(&to_image).all(|v| v.is_finite());
        finite.then_some(Self {
            to_world,
            to_image,
            size,
        })
    }

    /// The same view of the image after it was resized.
    pub fn resized(&self, size: (u32, u32)) -> Self {
        let x = f64::from(size.0) / f64::from(self.size.0);
        let y = f64::from(size.1) / f64::from(self.size.1);
        let to_small = scaling(x, y);
        let to_large = scaling(1.0 / x, 1.0 / y);
        Self {
            to_world: self.to_world * to_large,
            to_image: to_small * self.to_image,
            size,
        }
    }

    /// Whether the image shows this direction.
    fn sees(&self, ray: Vector3<f64>) -> bool {
        let p = self.to_image * ray;
        let inside = |v: f64, size: u32| (-0.5..=f64::from(size) - 0.5).contains(&v);
        p.z > 0.0 && inside(p.x / p.z, self.size.0) && inside(p.y / p.z, self.size.1)
    }

    /// The pixels of the panorama that the image covers, or `None` if some of
    /// it has no place on the surface.
    pub fn bounds(&self, surface: &Surface) -> Option<Rect> {
        let (w, h) = (f64::from(self.size.0), f64::from(self.size.1));
        let mut low = [f64::INFINITY; 2];
        let mut high = [f64::NEG_INFINITY; 2];
        let mut add = |at: [f64; 2]| {
            for k in 0..2 {
                low[k] = low[k].min(at[k]);
                high[k] = high[k].max(at[k]);
            }
        };
        let mut border = |x: f64, y: f64| -> Option<()> {
            let ray = self.to_world * Vector3::new(x - 0.5, y - 0.5, 1.0);
            add(surface.project(&ray)?);
            Some(())
        };
        for x in 0..=self.size.0 {
            border(f64::from(x), 0.0)?;
            border(f64::from(x), h)?;
        }
        for y in 0..=self.size.1 {
            border(0.0, f64::from(y))?;
            border(w, f64::from(y))?;
        }
        // The border of an image that contains a pole goes all around it.
        for pole in [-1.0, 1.0] {
            if surface.projection != Projection::Plane && self.sees(Vector3::new(0.0, pole, 0.0)) {
                if surface.projection == Projection::Cylindrical {
                    return None;
                }
                add([-PI * surface.scale, pole * FRAC_PI_2 * surface.scale]);
                add([PI * surface.scale, pole * FRAC_PI_2 * surface.scale]);
            }
        }
        // An image across the line opposite to the view reaches it from both
        // sides, but the steps along its border can jump over the last pixel.
        let half_turn = PI * surface.scale;
        if surface.projection != Projection::Plane && high[0] - low[0] > 1.9 * half_turn {
            (low[0], high[0]) = (-half_turn, half_turn);
        }
        // Far beyond any image, and well within the range of an i64.
        let sane = |v: f64| v.abs() < 1e9;
        if !low.iter().chain(&high).all(|&v| sane(v)) {
            return None;
        }
        Some(Rect::from_corners(
            low[0].ceil() as i64,
            low[1].ceil() as i64,
            high[0].floor() as i64 + 1,
            high[1].floor() as i64 + 1,
        ))
    }

    /// Calls `visit(index, x, y)` for the pixels of `rect` in row `y` that the
    /// image covers with their place in the image, and for the others with a
    /// place outside of it.
    fn trace_row(
        &self,
        surface: &Surface,
        columns: &[(f64, f64)],
        y: i64,
        mut visit: impl FnMut(usize, f64, f64),
    ) {
        let (a, b) = surface.row(y as f64);
        let m = &self.to_image;
        let base = m.column(1) * b;
        let (left, right) = (m.column(0) * a, m.column(2) * a);
        for (i, &(sin, cos)) in columns.iter().enumerate() {
            let p = base + left * sin + right * cos;
            if p.z > 0.0 {
                visit(i, p.x / p.z, p.y / p.z);
            } else {
                visit(i, f64::NEG_INFINITY, f64::NEG_INFINITY);
            }
        }
    }

    fn columns(surface: &Surface, rect: &Rect) -> Vec<(f64, f64)> {
        (0..rect.w)
            .map(|i| surface.column((rect.x + i as i64) as f64))
            .collect()
    }

    /// For each pixel of `rect` how far inside of the image it lies: 0 outside,
    /// just above 0 at its border, 1 in its middle.
    pub fn interior(&self, surface: &Surface, rect: &Rect) -> Vec<f32> {
        let mut out = vec![0.0; rect.w * rect.h];
        if rect.is_empty() {
            return out;
        }
        let columns = Self::columns(surface, rect);
        let interior = self.interior_function();
        out.par_chunks_mut(rect.w).enumerate().for_each(|(j, row)| {
            self.trace_row(surface, &columns, rect.y + j as i64, |i, x, y| {
                row[i] = interior(x, y);
            });
        });
        out
    }

    fn interior_function(&self) -> impl Fn(f64, f64) -> f32 + Sync + use<> {
        let (w, h) = (f64::from(self.size.0), f64::from(self.size.1));
        move |x, y| {
            let dx = (x + 0.5).min(w - 0.5 - x) * 2.0 / w;
            let dy = (y + 0.5).min(h - 0.5 - y) * 2.0 / h;
            let inside = dx.min(dy) as f32;
            // Rounding must not decide about pixels right on the border.
            if inside > 1e-6 { inside } else { 0.0 }
        }
    }

    /// The image as the pixels of `rect` see it, and [`Placement::interior`].
    /// Outside of the image its border is repeated.
    pub fn warp(&self, image: &RgbImage, surface: &Surface, rect: &Rect) -> Warped {
        let mut rgb = vec![0.0f32; 3 * rect.w * rect.h];
        let mut inside = vec![0.0f32; rect.w * rect.h];
        if !rect.is_empty() {
            let columns = Self::columns(surface, rect);
            let interior = self.interior_function();
            rgb.par_chunks_mut(3 * rect.w)
                .zip(inside.par_chunks_mut(rect.w))
                .enumerate()
                .for_each(|(j, (rgb, inside))| {
                    let rgb = rgb.as_chunks_mut::<3>().0;
                    self.trace_row(surface, &columns, rect.y + j as i64, |i, x, y| {
                        rgb[i] = sample_cubic(image, x, y);
                        inside[i] = interior(x, y);
                    });
                });
        }
        Warped {
            rect: *rect,
            rgb,
            inside,
        }
    }
}

/// An image on the surface.
#[derive(Debug, Clone)]
pub(super) struct Warped {
    pub rect: Rect,
    /// Three values per pixel, from 0 to 255.
    pub rgb: Vec<f32>,
    /// [`Placement::interior`].
    pub inside: Vec<f32>,
}

/// Maps pixels of an image to those of the image resized by `x` and `y`.
fn scaling(x: f64, y: f64) -> Matrix3<f64> {
    let shift = |s: f64| 0.5 * s - 0.5;
    Matrix3::new(x, 0.0, shift(x), 0.0, y, shift(y), 0.0, 0.0, 1.0)
}

/// Weights of the four neighbours at `t` between the middle two: the cubic of
/// Catmull and Rom, which keeps straight lines straight.
fn cubic(t: f32) -> [f32; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [
        -0.5 * t3 + t2 - 0.5 * t,
        1.5 * t3 - 2.5 * t2 + 1.0,
        -1.5 * t3 + 2.0 * t2 + 0.5 * t,
        0.5 * t3 - 0.5 * t2,
    ]
}

/// The colour at a place in a non-empty image, with its border repeated.
fn sample_cubic(image: &RgbImage, x: f64, y: f64) -> [f32; 3] {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let x = x.clamp(0.0, (w - 1) as f64) as f32;
    let y = y.clamp(0.0, (h - 1) as f64) as f32;
    let (x0, y0) = (x as usize, y as usize);
    let (wx, wy) = (cubic(x - x0 as f32), cubic(y - y0 as f32));
    let data = image.as_raw();
    let mut out = [0.0f32; 3];
    let inner = x0 >= 1 && x0 + 2 < w;
    for (j, wy) in wy.iter().enumerate() {
        let row = (y0 + j).saturating_sub(1).min(h - 1) * w;
        let mut line = [0.0f32; 3];
        if inner {
            let pixels = &data[3 * (row + x0 - 1)..][..12];
            for (pixel, wx) in pixels.as_chunks::<3>().0.iter().zip(&wx) {
                for c in 0..3 {
                    line[c] += f32::from(pixel[c]) * wx;
                }
            }
        } else {
            for (i, wx) in wx.iter().enumerate() {
                let at = 3 * (row + (x0 + i).saturating_sub(1).min(w - 1));
                for c in 0..3 {
                    line[c] += f32::from(data[at + c]) * wx;
                }
            }
        }
        for c in 0..3 {
            out[c] += line[c] * wy;
        }
    }
    out.map(|v| v.clamp(0.0, 255.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;
    use nalgebra::Rotation3;

    fn placement(rotation: Rotation3<f64>, focal: f64, size: (u32, u32)) -> Placement {
        let center = [
            (f64::from(size.0) - 1.0) / 2.0,
            (f64::from(size.1) - 1.0) / 2.0,
        ];
        let k = Matrix3::new(focal, 0.0, center[0], 0.0, focal, center[1], 0.0, 0.0, 1.0);
        Placement::new(rotation.matrix() * k.try_inverse().unwrap(), size).unwrap()
    }

    const ALL: [Projection; 3] = [
        Projection::Plane,
        Projection::Cylindrical,
        Projection::Spherical,
    ];

    #[test]
    fn every_surface_undoes_its_projection() {
        for projection in ALL {
            let surface = Surface {
                projection,
                scale: 321.0,
            };
            for ray in [[0.3, -0.4, 0.8], [-0.9, 0.2, 0.3], [0.0, 0.0, 2.0]].map(Vector3::from) {
                let [u, v] = surface.project(&ray).unwrap();
                let ((x, z), (a, b)) = (surface.column(u), surface.row(v));
                let back = Vector3::new(x * a, b, z * a);
                assert!((back.normalize() - ray.normalize()).norm() < 1e-12);
            }
        }
    }

    #[test]
    fn known_places_on_the_surfaces() {
        // 45 degrees to the right, and 45 degrees down (y points down).
        let ray = Vector3::new(1.0, 2f64.sqrt(), 1.0);
        let at = |projection| {
            let scale = 100.0;
            Surface { projection, scale }.project(&ray).unwrap()
        };
        let quarter = PI / 4.0 * 100.0;
        for (projection, want) in [
            (Projection::Plane, [100.0, 100.0 * 2f64.sqrt()]),
            (Projection::Cylindrical, [quarter, 100.0]),
            (Projection::Spherical, [quarter, quarter]),
        ] {
            let got = at(projection);
            assert!((got[0] - want[0]).abs() < 1e-9 && (got[1] - want[1]).abs() < 1e-9);
        }
    }

    #[test]
    fn bounds_hold_every_visible_pixel_and_are_tight() {
        let views = [
            Rotation3::identity(),
            Rotation3::from_euler_angles(0.3, 0.5, 0.2),
            // Across the line where the longitude jumps from +180 to -180.
            Rotation3::from_euler_angles(0.0, PI, 0.0),
            // With the pole inside.
            Rotation3::from_euler_angles(1.5, 0.0, 0.0),
        ];
        for (n, rotation) in views.into_iter().enumerate() {
            let view = placement(rotation, 60.0, (64, 48));
            for projection in ALL {
                let scale = 60.0;
                let surface = Surface { projection, scale };
                let Some(bounds) = view.bounds(&surface) else {
                    assert!(n >= 2 && projection != Projection::Spherical);
                    continue;
                };
                let edge = 4;
                let rect = Rect {
                    x: bounds.x - edge,
                    y: bounds.y - edge,
                    w: bounds.w + 2 * edge as usize,
                    h: bounds.h + 2 * edge as usize,
                };
                let half_turn = PI * scale;
                let mut seen = [i64::MAX, i64::MAX, i64::MIN, i64::MIN];
                for (i, &v) in view.interior(&surface, &rect).iter().enumerate() {
                    let (x, y) = (rect.x + (i % rect.w) as i64, rect.y + (i / rect.w) as i64);
                    let on_surface = projection == Projection::Plane
                        || x.unsigned_abs() as f64 <= half_turn
                            && (projection == Projection::Cylindrical
                                || y.unsigned_abs() as f64 <= half_turn / 2.0);
                    if v > 0.0 && on_surface {
                        seen = [
                            seen[0].min(x),
                            seen[1].min(y),
                            seen[2].max(x + 1),
                            seen[3].max(y + 1),
                        ];
                    }
                }
                let found = Rect::from_corners(seen[0], seen[1], seen[2], seen[3]);
                assert_eq!(found.union(&bounds), bounds, "view {n} {projection:?}");
                assert!(bounds.w <= found.w + 2 && bounds.h <= found.h + 2);
            }
        }
    }

    #[test]
    fn bounds_hold_every_pixel_close_to_a_pole() {
        // The upper border passes a pole at a pixel or less. Where it crosses the
        // line opposite to the view, the longitude changes a lot in one step.
        let surface = Surface {
            projection: Projection::Spherical,
            scale: 60.0,
        };
        let whole = Rect::from_corners(-188, -94, 189, 95);
        for n in 0..63 {
            for pitch in [-1.19f64, -1.17, 1.18, 1.187, 1.19] {
                let turn = Rotation3::from_axis_angle(&Vector3::y_axis(), 0.1 * f64::from(n))
                    * Rotation3::from_axis_angle(&Vector3::x_axis(), pitch);
                let view = placement(turn, 60.0, (64, 48));
                let bounds = view.bounds(&surface).unwrap();
                for (i, &v) in view.interior(&surface, &whole).iter().enumerate() {
                    let (x, y) = ((i % whole.w) as i64 - 188, (i / whole.w) as i64 - 94);
                    let held = (bounds.x..bounds.right()).contains(&x)
                        && (bounds.y..bounds.bottom()).contains(&y);
                    assert!(held || v == 0.0, "{n} {pitch}: {x}, {y} not in {bounds:?}");
                }
            }
        }
    }

    #[test]
    fn a_plane_facing_the_camera_shows_the_image_itself() {
        let image = RgbImage::from_fn(21, 11, |x, y| Rgb([x as u8 * 12, y as u8 * 20, 7]));
        let view = placement(Rotation3::identity(), 50.0, (21, 11));
        let surface = Surface {
            projection: Projection::Plane,
            scale: 50.0,
        };
        let unit = Surface {
            projection: Projection::Plane,
            scale: 1.0,
        };
        let same = Placement::new(Matrix3::identity(), (21, 11)).unwrap();
        let rect = same.bounds(&unit).unwrap();
        assert_eq!((rect.x, rect.y, rect.w, rect.h), (0, 0, 21, 11));
        let warped = same.warp(&image, &unit, &rect);
        for (got, want) in warped.rgb.iter().zip(image.as_raw()) {
            assert!((got - f32::from(*want)).abs() < 1e-4);
        }
        assert!(warped.inside.iter().all(|&v| v > 0.0));
        // The origin of the surface is the middle of the image.
        assert_eq!(
            view.bounds(&surface),
            Some(Rect {
                x: -10,
                y: -5,
                ..rect
            })
        );
        // A linear ramp survives the cubic between the pixels too.
        let larger = Surface {
            scale: 60.0,
            ..surface
        };
        let rect = Rect {
            x: 3,
            y: 0,
            w: 1,
            h: 1,
        };
        let warped = view.warp(&image, &larger, &rect);
        assert!((warped.rgb[0] - 12.0 * 12.5).abs() < 1e-3);
    }

    #[test]
    fn a_resized_image_covers_the_same_place() {
        let view = placement(Rotation3::from_euler_angles(0.1, 0.2, 0.3), 80.0, (100, 60));
        let small = view.resized((50, 20));
        // The upper left corner of both, half a pixel before the first centre.
        let corner = Vector3::new(-0.5, -0.5, 1.0);
        assert!((view.to_world * corner - small.to_world * corner).norm() < 1e-12);
        let (large, less) = (Vector3::new(99.5, 59.5, 1.0), Vector3::new(49.5, 19.5, 1.0));
        assert!((view.to_world * large - small.to_world * less).norm() < 1e-12);
    }
}
