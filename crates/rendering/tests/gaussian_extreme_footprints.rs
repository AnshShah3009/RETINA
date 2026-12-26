//! Splats whose footprint f32 cannot hold: needles and splats beside the camera.

use cv_rendering::gaussian_splatting::{
    Camera, DifferentiableRasterizer, Gaussian, GaussianCloud, GaussianRasterizer,
};
use nalgebra::{Point3, Vector3, Vector4};

fn camera() -> Camera {
    let upright = Vector4::new(0.0, 0.0, 0.0, 1.0);
    Camera::new(Point3::origin(), upright, 500.0, 256, 256)
}

fn splat(position: Point3<f32>, scale: Vector3<f32>, rotation: Vector4<f32>) -> GaussianCloud {
    let mut splat = Gaussian::new(position, scale, rotation, Vector3::repeat(0.5));
    // Past the lower limit of the constructor, as a file may have it.
    splat.scale = scale;
    GaussianCloud::from_gaussians(vec![splat.with_opacity(0.5)])
}

/// A needle of 150 by 0.01 pixels at every whole degree. The determinant of its
/// covariance is smaller than the rounding of the products in it; negative ones
/// gave alpha 0.99 in every pixel.
#[test]
fn a_needle_stays_on_its_line() {
    for degrees in 0..180 {
        let half = (degrees as f32).to_radians() / 2.0;
        let cloud = splat(
            Point3::new(0.0, 0.0, 1.0),
            Vector3::new(0.3, 2e-5, 2e-5),
            Vector4::new(0.0, 0.0, half.sin(), half.cos()),
        );
        let image = GaussianRasterizer::new(camera(), 16, 16).rasterize(&cloud);
        let (sin, cos) = (2.0 * half).sin_cos();
        let mut drawn = 0;
        for (i, &alpha) in image.alpha.iter().enumerate() {
            let (x, y) = ((i % 256) as f32 - 128.0, (i / 256) as f32 - 128.0);
            let off_line = (y * cos - x * sin).abs();
            assert!(alpha <= 0.5, "{degrees} degrees: alpha {alpha}");
            assert!(
                off_line <= 3.0 || alpha == 0.0,
                "{degrees} degrees: alpha {alpha} {off_line} pixels off"
            );
            drawn += usize::from(alpha > 0.1);
        }
        assert!(drawn > 100, "{degrees} degrees: only {drawn} pixels");
    }
}

/// A splat of 1e-20 pixels, whose variance is among the last numbers of f32. Its
/// inverse was infinite, and infinity times an offset of 0 painted the row and
/// the column of the centre, and more for a tilted one, with alpha 0.99.
#[test]
fn a_splat_of_almost_no_size_is_one_pixel_at_most() {
    for size in [1e-12, 1e-17, 1e-19, 1e-20, 3e-21, 1e-21] {
        for flat in [1.0, 0.3] {
            let cloud = splat(
                Point3::new(0.0, 0.0, 100.0),
                Vector3::new(size, flat * size, size),
                Vector4::new(0.0, 0.0, 0.3, 0.95),
            );
            let image = GaussianRasterizer::new(camera(), 16, 16).rasterize(&cloud);
            let drawn: Vec<usize> = (0..256 * 256).filter(|&i| image.alpha[i] != 0.0).collect();
            assert_eq!(drawn, [128 * 256 + 128], "size {size}, {flat}");
            assert!((image.alpha[drawn[0]] - 0.5).abs() < 1e-6);
        }
    }
}

/// The centre is projected 50000 pixels to the right, but the linearised
/// footprint is larger still: alpha was 0.497 in every pixel.
#[test]
fn a_splat_nearer_than_the_near_plane_is_not_drawn() {
    let upright = Vector4::new(0.0, 0.0, 0.0, 1.0);
    let beside = splat(Point3::new(0.5, 0.0, 0.005), Vector3::repeat(0.05), upright);
    let image = GaussianRasterizer::new(camera(), 16, 16).rasterize(&beside);
    assert!(image.alpha.iter().all(|&a| a == 0.0));

    // `near` is what decides, in the gradient too.
    let ahead = splat(Point3::new(0.0, 0.0, 0.5), Vector3::repeat(0.01), upright);
    for (near, drawn) in [(0.499, true), (0.501, false)] {
        let camera = Camera { near, ..camera() };
        let rasterizer = DifferentiableRasterizer::new(camera, Vector3::zeros());
        let image = rasterizer.render(&ahead);
        assert_eq!(image.alpha.iter().any(|&a| a > 0.0), drawn);
        let target = vec![Vector3::repeat(1.0); image.color.len()];
        let gradient = &rasterizer.backward(&ahead, &image, &target)[0];
        assert_eq!(gradient.visible, drawn);
        assert_eq!(gradient.norm_squared() > 0.0, drawn);
    }
}
