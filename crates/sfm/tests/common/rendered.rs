//! A small ray-cast scene with known camera poses.
//!
//! The mapper's other tests hand it perfect keypoints whose descriptors encode
//! the point id, so they say nothing about what a real detector and descriptor
//! deliver. Here the images are rendered: textured rectangles, 3x3 supersampled,
//! seen through a pinhole camera. Everything downstream of the pixels is then
//! the library's own work, and the poses are known exactly.
//!
//! World axes follow the camera convention: x right, y down, z forward.

#![allow(dead_code)]

use cv_core::{CameraIntrinsics, Distortion, PinholeModel, Pose};
use image::GrayImage;
use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;

/// A textured rectangle: `origin + a * u + b * v` for `a, b` in `[0, 1]`.
pub struct Rect {
    pub origin: Vector3<f64>,
    pub u: Vector3<f64>,
    pub v: Vector3<f64>,
    pub seed: u32,
}

fn hash(x: i64, y: i64, seed: u32) -> f64 {
    let mut h = (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
        ^ u64::from(seed).wrapping_mul(0x1656_67b1_9e37_79f9);
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^= h >> 33;
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// Piecewise-constant random cells at three sizes, in metres on the surface.
/// No two places look alike, and every scale has corners.
fn texture(s: f64, t: f64, seed: u32) -> f64 {
    let cell = |size: f64, salt: u32| {
        hash(
            (s / size).floor() as i64,
            (t / size).floor() as i64,
            seed ^ salt,
        )
    };
    0.45 * cell(0.41, 0x11) + 0.35 * cell(0.137, 0x22) + 0.20 * cell(0.053, 0x33)
}

/// A scene and a camera, prepared for casting rays.
pub struct Caster<'a> {
    /// Per rectangle: normal, and u and v scaled so a dot product gives metres.
    prepared: Vec<(&'a Rect, Vector3<f64>, Vector3<f64>, Vector3<f64>)>,
    r_wc: Matrix3<f64>,
    centre: Vector3<f64>,
    k: CameraIntrinsics,
}

impl<'a> Caster<'a> {
    pub fn new(rects: &'a [Rect], pose_cw: &Pose, k: &CameraIntrinsics) -> Self {
        Self {
            prepared: rects
                .iter()
                .map(|r| (r, r.u.cross(&r.v), r.u.normalize(), r.v.normalize()))
                .collect(),
            r_wc: pose_cw.rotation_matrix().transpose(),
            centre: pose_cw.inverse().translation,
            k: *k,
        }
    }

    /// The world point seen at pixel `(px, py)` and its brightness in `[0, 1]`.
    pub fn cast(&self, px: f64, py: f64) -> Option<(Vector3<f64>, f64)> {
        let k = &self.k;
        let ray = self.r_wc * Vector3::new((px - k.cx) / k.fx, (py - k.cy) / k.fy, 1.0);
        let mut nearest = f64::INFINITY;
        let mut found = None;
        for (rect, normal, u, v) in &self.prepared {
            let denominator = normal.dot(&ray);
            if denominator.abs() < 1e-12 {
                continue;
            }
            let t = normal.dot(&(rect.origin - self.centre)) / denominator;
            if t <= 1e-6 || t >= nearest {
                continue;
            }
            let point = self.centre + ray * t;
            let hit = point - rect.origin;
            let (a, b) = (hit.dot(u), hit.dot(v));
            if a < 0.0 || b < 0.0 || a > rect.u.norm() || b > rect.v.norm() {
                continue;
            }
            nearest = t;
            found = Some((point, texture(a, b, rect.seed)));
        }
        found
    }
}

/// Render `rects` from a world-to-camera pose. Rays that hit nothing are black.
pub fn render(rects: &[Rect], pose_cw: &Pose, k: &CameraIntrinsics) -> GrayImage {
    render_through(rects, pose_cw, &PinholeModel::new(*k, Distortion::none()))
}

/// Like [`render`], seen through a lens.
pub fn render_through(rects: &[Rect], pose_cw: &Pose, camera: &PinholeModel) -> GrayImage {
    let k = &camera.intrinsics;
    let (w, h) = (k.width as usize, k.height as usize);
    let caster = Caster::new(rects, pose_cw, k);
    let mut pixels = vec![0u8; w * h];
    pixels.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, pixel) in row.iter_mut().enumerate() {
            let mut sum = 0.0;
            for sy in 0..3 {
                for sx in 0..3 {
                    // Pixel centres are at integer coordinates.
                    let px = x as f64 + (sx as f64 - 1.0) / 3.0;
                    let py = y as f64 + (sy as f64 - 1.0) / 3.0;
                    let (x, y) = camera
                        .distortion
                        .remove_checked((px - k.cx) / k.fx, (py - k.cy) / k.fy)
                        .expect("a lens without a fold");
                    let hit = caster.cast(x * k.fx + k.cx, y * k.fy + k.cy);
                    sum += hit.map_or(0.0, |(_, value)| value);
                }
            }
            *pixel = (sum / 9.0 * 255.0).round() as u8;
        }
    });
    GrayImage::from_raw(w as u32, h as u32, pixels).expect("w * h pixels")
}

fn rect(origin: [f64; 3], u: [f64; 3], v: [f64; 3], seed: u32) -> Rect {
    Rect {
        origin: Vector3::from(origin),
        u: Vector3::from(u),
        v: Vector3::from(v),
        seed,
    }
}

/// The three faces of an axis-aligned box that cameras in front of it can see,
/// plus its far sides, so an orbit never looks through it.
fn push_box(out: &mut Vec<Rect>, min: [f64; 3], size: [f64; 3], seed: u32) {
    let [x, y, z] = min;
    let [w, h, d] = size;
    out.push(rect([x, y, z], [w, 0.0, 0.0], [0.0, h, 0.0], seed));
    out.push(rect([x, y, z + d], [w, 0.0, 0.0], [0.0, h, 0.0], seed + 1));
    out.push(rect([x, y, z], [0.0, 0.0, d], [0.0, h, 0.0], seed + 2));
    out.push(rect([x + w, y, z], [0.0, 0.0, d], [0.0, h, 0.0], seed + 3));
    out.push(rect([x, y, z], [w, 0.0, 0.0], [0.0, 0.0, d], seed + 4));
}

/// A room with a back wall, side walls, a floor and three boxes on it.
pub fn room() -> Vec<Rect> {
    let mut out = vec![
        rect([-5.0, -3.0, 6.0], [10.0, 0.0, 0.0], [0.0, 4.5, 0.0], 100),
        rect([-5.0, -3.0, -4.0], [0.0, 0.0, 10.0], [0.0, 4.5, 0.0], 101),
        rect([5.0, -3.0, -4.0], [0.0, 0.0, 10.0], [0.0, 4.5, 0.0], 102),
        rect([-5.0, 1.5, -4.0], [10.0, 0.0, 0.0], [0.0, 0.0, 10.0], 103),
    ];
    push_box(&mut out, [-1.6, 0.3, 2.6], [1.0, 1.2, 0.8], 200);
    push_box(&mut out, [0.4, -0.1, 3.4], [0.9, 1.6, 0.9], 210);
    push_box(&mut out, [-0.4, 0.8, 1.9], [0.7, 0.7, 0.6], 220);
    out
}

/// One wall and nothing else: every correspondence lies on a plane.
pub fn wall() -> Vec<Rect> {
    vec![rect(
        [-8.0, -5.0, 4.0],
        [16.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        300,
    )]
}

/// World-to-camera pose of a camera at `eye` looking at `target`.
pub fn look_at(eye: [f64; 3], target: [f64; 3]) -> Pose {
    let eye = Vector3::from(eye);
    let z = (Vector3::from(target) - eye).normalize();
    let x = Vector3::new(0.0, 1.0, 0.0).cross(&z).normalize();
    let y = z.cross(&x);
    let r = Matrix3::from_rows(&[x.transpose(), y.transpose(), z.transpose()]);
    Pose::new(r, -(r * eye))
}

/// The camera every scene here is rendered with.
pub fn camera() -> CameraIntrinsics {
    CameraIntrinsics::new(420.0, 420.0, 239.5, 179.5, 480, 360)
}

/// `n` cameras on an arc around the boxes, `step_deg` apart, at varying height
/// and distance.
pub fn orbit(n: usize, step_deg: f64) -> Vec<Pose> {
    (0..n)
        .map(|i| {
            let offset = i as f64 - 0.5 * (n as f64 - 1.0);
            let angle = (offset * step_deg).to_radians();
            let radius = 4.2 + 0.35 * (1.7 * i as f64).sin();
            look_at(
                [
                    radius * angle.sin(),
                    -0.4 + 0.25 * (1.1 * i as f64).cos(),
                    3.2 - radius * angle.cos(),
                ],
                [0.0, 0.4, 3.2],
            )
        })
        .collect()
}

/// `n` cameras sliding along the wall, turning a little as they go.
pub fn wall_scan(n: usize) -> Vec<Pose> {
    (0..n)
        .map(|i| {
            let x = -1.4 + 2.8 * i as f64 / (n as f64 - 1.0).max(1.0);
            look_at(
                [
                    x,
                    0.3 * (0.9 * i as f64).sin(),
                    0.35 * (0.7 * i as f64).cos(),
                ],
                [x + 0.9 * (0.6 * i as f64).sin(), 0.0, 4.0],
            )
        })
        .collect()
}

/// `pan` cameras turning on the spot, then `rest` cameras of an orbit that
/// starts from the same place.
pub fn pan_then_move(pan: usize, rest: usize) -> Vec<Pose> {
    let eye = [-1.2, -0.2, -0.8];
    let mut out: Vec<Pose> = (0..pan)
        .map(|i| {
            let x = -2.0 + 0.9 * i as f64;
            look_at(eye, [x, 0.4, 3.2])
        })
        .collect();
    out.extend((1..=rest).map(|i| {
        let s = i as f64;
        look_at(
            [-1.2 + 0.35 * s, -0.2 - 0.05 * s, -0.8 + 0.05 * s],
            [0.0, 0.4, 3.2],
        )
    }));
    out
}

/// Rotation angle between two rotations, in degrees.
pub fn angle_deg(a: &Matrix3<f64>, b: &Matrix3<f64>) -> f64 {
    (((a.transpose() * b).trace() - 1.0) / 2.0)
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees()
}

/// Pose errors of a reconstruction against the true world-to-camera poses.
#[derive(Debug, Clone, Copy)]
pub struct PoseError {
    /// Camera-centre RMSE after a similarity alignment, in metres.
    pub centre_rmse: f64,
    /// Largest error of a relative rotation between any two registered
    /// cameras, in degrees. Needs no alignment.
    pub worst_rotation_deg: f64,
}

/// Compare `(view, world-to-camera)` estimates with `truth`.
pub fn pose_error(cameras: &[(usize, Pose)], truth: &[Pose]) -> PoseError {
    let mut worst = 0.0f64;
    for (i, (va, a)) in cameras.iter().enumerate() {
        for (vb, b) in &cameras[i + 1..] {
            let estimated = b.rotation_matrix() * a.rotation_matrix().transpose();
            let expected = truth[*vb].rotation_matrix() * truth[*va].rotation_matrix().transpose();
            worst = worst.max(angle_deg(&estimated, &expected));
        }
    }
    let unit = vec![nalgebra::UnitQuaternion::identity(); cameras.len()];
    let centres: Vec<_> = cameras
        .iter()
        .map(|(_, p)| p.inverse().translation)
        .collect();
    let expected: Vec<_> = cameras
        .iter()
        .map(|&(v, _)| truth[v].inverse().translation)
        .collect();
    let rmse = cv_eval::Trajectory::from_positions_and_quaternions(&centres, &unit)
        .ate(
            &cv_eval::Trajectory::from_positions_and_quaternions(&expected, &unit),
            cv_eval::Alignment::Sim3,
        )
        .rmse;
    PoseError {
        centre_rmse: rmse,
        worst_rotation_deg: worst,
    }
}
