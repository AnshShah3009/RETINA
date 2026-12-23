//! A textured synthetic scene of axis-aligned boxes, rendered by ray casting.
#![allow(dead_code)] // each test file uses a part of this

use cv_core::{CameraIntrinsics, CpuTensor, Distortion, LensModel, Pose, Tensor, TensorShape};
use cv_slam::tracking::Tracker;
use nalgebra::{Rotation3, UnitQuaternion, Vector3};

pub const W: usize = 320;
pub const H: usize = 240;
pub const F: f64 = 300.0;

pub fn intrinsics() -> CameraIntrinsics {
    CameraIntrinsics::new(F, F, W as f64 / 2.0, H as f64 / 2.0, W as u32, H as u32)
}

pub struct Aabb {
    pub min: Vector3<f64>,
    pub max: Vector3<f64>,
    pub seed: u32,
}

fn hash(a: i64, b: i64, seed: u32) -> f64 {
    let mut h = (a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (b as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
        ^ (seed as u64).wrapping_mul(0x1656_67b1_9e37_79f9);
    h ^= h >> 31;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 29;
    (h & 0xff) as f64
}

/// Two octaves of random-intensity cells: plenty of corners, and the
/// neighbourhood of each one is distinctive enough for ORB to match.
fn texture(a: f64, b: f64, seed: u32) -> f64 {
    let coarse = hash((a / 0.13).floor() as i64, (b / 0.13).floor() as i64, seed);
    let fine = hash(
        (a / 0.047).floor() as i64,
        (b / 0.047).floor() as i64,
        seed + 100,
    );
    0.65 * coarse + 0.35 * fine
}

/// Nearest hit of a world ray: (distance along `dir`, intensity).
fn cast(origin: &Vector3<f64>, dir: &Vector3<f64>, scene: &[Aabb]) -> Option<(f64, f64)> {
    let mut best: Option<(f64, f64)> = None;
    for b in scene {
        let mut t_near = f64::NEG_INFINITY;
        let mut t_far = f64::INFINITY;
        let mut axis = 0;
        for k in 0..3 {
            if dir[k].abs() < 1e-12 {
                if origin[k] < b.min[k] || origin[k] > b.max[k] {
                    t_near = f64::INFINITY;
                }
                continue;
            }
            let t1 = (b.min[k] - origin[k]) / dir[k];
            let t2 = (b.max[k] - origin[k]) / dir[k];
            let (lo, hi) = if t1 < t2 { (t1, t2) } else { (t2, t1) };
            if lo > t_near {
                t_near = lo;
                axis = k;
            }
            t_far = t_far.min(hi);
        }
        if t_near > t_far || t_near <= 1e-6 {
            continue;
        }
        if best.is_none_or(|(d, _)| t_near < d) {
            let p = origin + dir * t_near;
            let (u, v) = match axis {
                0 => (p.y, p.z),
                1 => (p.x, p.z),
                _ => (p.x, p.y),
            };
            best = Some((t_near, texture(u, v, b.seed)));
        }
    }
    best
}

/// A world -> camera pose for a camera centred at `c` with yaw/pitch `ypr`.
pub fn camera_pose(c: Vector3<f64>, yaw: f64, pitch: f64) -> Pose {
    // Camera-to-world rotation.
    let r_wc = Rotation3::from_euler_angles(pitch, yaw, 0.0);
    let r_cw = r_wc.inverse();
    Pose::from_quat_translation(UnitQuaternion::from_rotation_matrix(&r_cw), -(r_cw * c))
}

/// Render the intensity image and the metric depth (camera z) for `pose`.
pub fn render(scene: &[Aabb], pose: &Pose) -> (CpuTensor<u8>, CpuTensor<f32>) {
    render_with(scene, pose, 3)
}

/// [`render`] with `ss * ss` rays per pixel. An edge is placed to `1 / ss` of a
/// pixel, which limits what a comparison of two images can find out.
pub fn render_with(scene: &[Aabb], pose: &Pose, ss: usize) -> (CpuTensor<u8>, CpuTensor<f32>) {
    render_through(scene, pose, ss, &Distortion::none())
}

/// [`render_with`] through a lens.
pub fn render_through(
    scene: &[Aabb],
    pose: &Pose,
    ss: usize,
    lens: &impl LensModel,
) -> (CpuTensor<u8>, CpuTensor<f32>) {
    let inv = pose.inverse(); // camera -> world
    let origin = inv.translation;
    let r_wc = inv.rotation;
    let (cx, cy) = (W as f64 / 2.0, H as f64 / 2.0);
    // The direction a pixel looks in, with z = 1.
    let ray = |u: f64, v: f64| {
        let (x, y) = lens.undistort((u - cx) / F, (v - cy) / F).unwrap();
        Vector3::new(x, y, 1.0)
    };
    let mut img = vec![0u8; W * H];
    let mut depth = vec![0f32; W * H];
    for y in 0..H {
        for x in 0..W {
            let mut acc = 0.0;
            let mut n = 0.0;
            for sy in 0..ss {
                for sx in 0..ss {
                    let u = x as f64 + (sx as f64 + 0.5) / ss as f64 - 0.5;
                    let v = y as f64 + (sy as f64 + 0.5) / ss as f64 - 0.5;
                    let d_cam = ray(u, v);
                    if let Some((_, i)) = cast(&origin, &(r_wc * d_cam), scene) {
                        acc += i;
                        n += 1.0;
                    }
                }
            }
            img[y * W + x] = if n > 0.0 { (acc / n).round() as u8 } else { 0 };
            // Pixel-centre ray; its camera z is 1, so the ray parameter is depth.
            let d_cam = ray(x as f64, y as f64);
            depth[y * W + x] = cast(&origin, &(r_wc * d_cam), scene)
                .map(|(t, _)| t as f32)
                .unwrap_or(0.0);
        }
    }
    (
        Tensor::from_vec(img, TensorShape::new(1, H, W)).unwrap(),
        Tensor::from_vec(depth, TensorShape::new(1, H, W)).unwrap(),
    )
}

pub fn tracker() -> Tracker {
    let group = std::sync::Arc::new(
        cv_runtime::orchestrator::ResourceGroup::new(
            "slam-bootstrap",
            cv_hal::backend::DeviceId(0),
            1,
            None,
            cv_runtime::orchestrator::GroupPolicy::default(),
        )
        .expect("resource group"),
    );
    Tracker::new(group, intrinsics())
}

pub fn rotation_error_deg(a: &Pose, b: &Pose) -> f64 {
    (a.rotation.inverse() * b.rotation).angle().to_degrees()
}
