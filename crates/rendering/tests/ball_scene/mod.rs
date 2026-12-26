//! A synthetic scene with exact photographs: a ball on a floor, both with a
//! smooth pattern, ray traced without any splat. World y points down, as in the
//! cameras.

use cv_core::{CameraIntrinsics, Pose};
use cv_io::datasets::colmap;
use nalgebra::{Matrix3, Point3, Vector3};
use std::path::Path;

pub const RADIUS: f64 = 0.5;
/// Height of the floor, which touches the ball.
const FLOOR: f64 = 0.5;
const FLOOR_SIDE: f64 = 1.5;

/// The nearest surface along `origin + t * direction`: `t` and the colour.
pub fn trace(origin: Point3<f64>, direction: Vector3<f64>) -> Option<(f64, Vector3<f64>)> {
    let o = origin.coords;
    let (a, b) = (direction.norm_squared(), o.dot(&direction));
    let discriminant = b * b - a * (o.norm_squared() - RADIUS * RADIUS);
    let ball = (discriminant > 0.0).then(|| (-b - discriminant.sqrt()) / a);
    if let Some(t) = ball.filter(|&t| t > 0.0) {
        return Some((t, ball_color(o + direction * t)));
    }
    let t = (FLOOR - o.y) / direction.y;
    let p = o + direction * t;
    (t > 0.0 && p.x.abs().max(p.z.abs()) < FLOOR_SIDE).then(|| (t, floor_color(p)))
}

fn ball_color(p: Vector3<f64>) -> Vector3<f64> {
    (p * 6.0 + Vector3::new(0.0, 1.0, 2.0)).map(|v| 0.55 + 0.35 * v.sin())
}

fn floor_color(p: Vector3<f64>) -> Vector3<f64> {
    let wave = 0.2 * (5.0 * p.x).sin() * (5.0 * p.z).cos();
    Vector3::new(0.35, 0.45, 0.6) + Vector3::new(wave, -wave, 0.5 * wave)
}

/// `count` cameras around the ball at two heights, all looking at its centre.
/// Camera-to-world, x right, y down, z forward.
pub fn poses(count: usize) -> Vec<Pose> {
    (0..count)
        .map(|i| {
            let angle = std::f64::consts::TAU * i as f64 / count as f64;
            let height = if i % 2 == 0 { -0.8 } else { -1.5 };
            let center = Vector3::new(2.2 * angle.cos(), height, 2.2 * angle.sin());
            let forward = -center.normalize();
            let right = Vector3::y().cross(&forward).normalize();
            let down = forward.cross(&right);
            Pose::new(Matrix3::from_columns(&[right, down, forward]), center)
        })
        .collect()
}

/// The photograph of a camera whose pixel `(u, v)`, counted from the corner of
/// the image, looks along `ray(u, v)` in camera coordinates. Each pixel is the
/// mean of 3 x 3 rays.
pub fn photograph(
    pose: &Pose,
    [width, height]: [u32; 2],
    ray: impl Fn(f64, f64) -> Vector3<f64>,
) -> image::RgbImage {
    image::RgbImage::from_fn(width, height, |x, y| {
        let mut sum = Vector3::zeros();
        for i in 0..9 {
            let u = f64::from(x) + f64::from(i % 3 * 2 + 1) / 6.0;
            let v = f64::from(y) + f64::from(i / 3 * 2 + 1) / 6.0;
            let direction = pose.rotation * ray(u, v);
            if let Some((_, color)) = trace(Point3::from(pose.translation), direction) {
                sum += color / 9.0;
            }
        }
        image::Rgb((sum * 255.0).map(|v| v.round() as u8).into())
    })
}

pub fn pinhole_ray(k: [f64; 4]) -> impl Fn(f64, f64) -> Vector3<f64> {
    move |u, v| Vector3::new((u - k[2]) / k[0], (v - k[3]) / k[1], 1.0)
}

/// Points on the ball and the floor, as a reconstruction would find them.
pub fn surface_points(count: usize) -> Vec<colmap::Point3D> {
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    (0..count)
        .map(|i| {
            let s = (i as f64 + 0.5) / count as f64;
            let angle = golden * i as f64;
            let (position, color) = if i % 2 == 0 {
                let y = 1.0 - 2.0 * s;
                let r = (1.0 - y * y).sqrt();
                let p = Vector3::new(r * angle.cos(), y, r * angle.sin()) * RADIUS;
                (p, ball_color(p))
            } else {
                let r = FLOOR_SIDE * s.sqrt();
                let p = Vector3::new(r * angle.cos(), FLOOR, r * angle.sin());
                (p, floor_color(p))
            };
            colmap::Point3D {
                id: i as u64 + 1,
                position: Point3::from(position),
                color: (color * 255.0).map(|v| v.round() as u8).into(),
                error: 0.0,
                track: Vec::new(),
            }
        })
        .collect()
}

pub fn camera(model: &str, [width, height]: [u32; 2], params: &[f64]) -> colmap::Camera {
    colmap::Camera {
        id: 1,
        model: model.into(),
        width,
        height,
        params: params.to_vec(),
        intrinsics: None::<CameraIntrinsics>,
    }
}

pub fn image_name(i: usize) -> String {
    format!("view_{i:02}.png")
}

pub fn colmap_images(poses: &[Pose]) -> Vec<colmap::Image> {
    let images = poses.iter().enumerate().map(|(i, &pose)| colmap::Image {
        id: i as u32 + 1,
        pose,
        camera_id: 1,
        name: image_name(i),
        points2d: Vec::new(),
    });
    images.collect()
}

/// Write `dir/images` and `dir/sparse/0` in the text form for a pinhole camera.
pub fn write_folder(dir: &Path, size: [u32; 2], k: [f64; 4], views: usize, points: usize) {
    let poses = poses(views);
    let sparse = dir.join("sparse/0");
    std::fs::create_dir_all(&sparse).unwrap();
    std::fs::create_dir_all(dir.join("images")).unwrap();
    colmap::write_cameras_text(sparse.join("cameras.txt"), &[camera("PINHOLE", size, &k)]).unwrap();
    colmap::write_images_text(sparse.join("images.txt"), &colmap_images(&poses)).unwrap();
    colmap::write_points3d_text(sparse.join("points3D.txt"), &surface_points(points)).unwrap();
    for (i, pose) in poses.iter().enumerate() {
        photograph(pose, size, pinhole_ray(k))
            .save(dir.join("images").join(image_name(i)))
            .unwrap();
    }
}
