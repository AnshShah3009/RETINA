//! The renderer bins splats into tiles, rejects most of them per pixel before
//! evaluating the exponential, and splits the image over threads. None of that
//! may change a single bit against compositing every splat at every pixel.

use cv_rendering::gaussian_splatting::{Camera, Gaussian, GaussianCloud, GaussianRasterizer};
use nalgebra::{Point3, Vector3, Vector4};

const ALPHA_CUTOFF: f32 = 1e-4;

/// 300 splats of mixed size, shape and opacity, some below the alpha cutoff.
fn cloud() -> GaussianCloud {
    let mut seed = 1u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    let mut cloud = GaussianCloud::new();
    for i in 0..300 {
        let z = 2.0 + 3.0 * random();
        let mut gaussian = Gaussian::new(
            Point3::new((random() - 0.5) * 1.3 * z, (random() - 0.5) * z, z),
            Vector3::from_fn(|_, _| 0.005 + 0.1 * random()),
            Vector4::new(random(), random(), random(), 1.0),
            Vector3::from_fn(|_, _| random()),
        );
        gaussian.opacity = if i % 10 == 0 { 3e-4 } else { 1.0 } * random();
        cloud.push(gaussian);
    }
    cloud
}

#[test]
fn every_pixel_is_bit_identical_to_compositing_all_splats() {
    // Large enough to be split over threads, and not a multiple of the tile.
    let (width, height) = (211u32, 157u32);
    let camera = Camera::new(
        Point3::origin(),
        Vector4::new(0.0, 0.0, 0.0, 1.0),
        180.0,
        width,
        height,
    );
    let rasterizer = GaussianRasterizer::new(camera, 16, 16);
    let cloud = cloud();
    let background = Vector3::new(0.1, 0.2, 0.3);
    let image = rasterizer.rasterize_over(&cloud, background);

    let mut splats: Vec<_> = rasterizer
        .project_gaussians(&cloud)
        .into_iter()
        .filter(|s| s.is_valid())
        .filter_map(|s| s.inv_cov_2d().map(|inv| (s, inv)))
        .collect();
    splats.sort_by(|a, b| a.0.depth.total_cmp(&b.0.depth));

    let mut drawn = 0;
    for py in 0..height {
        for px in 0..width {
            let (mut color, mut alpha, mut depth) = (Vector3::zeros(), 0.0f32, f32::MAX);
            let mut t = 1.0f32;
            for (s, inv) in &splats {
                if t < 0.001 {
                    break;
                }
                let (dx, dy) = (px as f32 - s.center.x, py as f32 - s.center.y);
                let (a, b, c) = (inv[(0, 0)], inv[(0, 1)], inv[(1, 1)]);
                let mahalanobis = a * dx * dx + 2.0 * b * dx * dy + c * dy * dy;
                let splat_alpha = ((-0.5 * mahalanobis).exp() * s.opacity).min(0.99);
                if splat_alpha < ALPHA_CUTOFF {
                    continue;
                }
                let w = splat_alpha * t;
                color += s.color * w;
                alpha += w;
                depth = depth.min(s.depth);
                t *= 1.0 - splat_alpha;
                drawn += 1;
            }
            color += background * t;
            let i = (py * width + px) as usize;
            assert_eq!(image.color[i], color, "colour at ({px}, {py})");
            assert_eq!(image.alpha[i], alpha, "alpha at ({px}, {py})");
            assert_eq!(image.depth[i], depth, "depth at ({px}, {py})");
        }
    }
    assert!(drawn > 50_000, "only {drawn} contributions");
}
