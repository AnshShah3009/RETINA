//! Density control must leave the training steps to recover, and must not draw
//! from an unseeded generator.

use cv_rendering::gaussian_splatting::rasterize::GaussianGradient;
use cv_rendering::gaussian_splatting::{
    Camera, DifferentiableRasterizer, Gaussian, GaussianCloud, GaussianOptimizer, GaussianTrainer,
    TrainingConfig,
};
use nalgebra::{Point3, Vector2, Vector3, Vector4};

fn splat(scale: f32, opacity: f32) -> GaussianCloud {
    GaussianCloud::from_gaussians(vec![
        Gaussian::new(
            Point3::new(0.0, 0.0, 3.0),
            Vector3::repeat(scale),
            Vector4::new(0.0, 0.0, 0.0, 1.0),
            Vector3::new(0.9, 0.2, 0.1),
        )
        .with_opacity(opacity),
    ])
}

/// 600 iterations with a reset every 200: like the defaults (30000 and 3000), a
/// reset is due in the very last step. It left the opacity at 0.01.
#[test]
fn a_trained_cloud_is_not_left_at_the_reset_opacity() {
    let upright = Vector4::new(0.0, 0.0, 0.0, 1.0);
    let camera = Camera::new(Point3::origin(), upright, 200.0, 48, 48);
    let rasterizer = DifferentiableRasterizer::new(camera.clone(), Vector3::zeros());
    let target = rasterizer.render(&splat(0.08, 0.85)).color;

    let mut config = TrainingConfig::default();
    config.iterations = 600;
    config.densification.densification_interval = 200;
    config.densification.grad_threshold = f32::INFINITY;
    config.opacity_reset.interval = 200;
    let mut trainer = GaussianTrainer::new(
        DifferentiableRasterizer::new(camera, Vector3::zeros()),
        config,
    );
    let mut cloud = splat(0.08, 0.5);
    let losses = trainer.train(&mut cloud, &target);

    // The reset at step 200 did happen.
    assert!(losses[200] > 100.0 * losses[199]);
    let opacity = cloud.gaussians[0].opacity;
    // Not quite 0.85: a brighter colour makes up for the rest.
    assert!((0.6..0.95).contains(&opacity), "opacity {opacity}");
    // What is returned is what the report describes.
    let returned = rasterizer.compute_loss(&rasterizer.render(&cloud), &target);
    assert!(returned < 1.5 * losses[599], "{returned}");
    // The caller's settings are as they were.
    assert!(trainer.optimizer.config.opacity_reset.enabled);
    assert!(trainer.optimizer.config.densification.enabled);
}

fn split_positions(seed: Option<u64>) -> Vec<Point3<f32>> {
    // Larger than the size threshold of 0.01, so it is split and not cloned.
    let mut cloud = splat(0.1, 0.5);
    let mut optimizer = GaussianOptimizer::new(TrainingConfig::default());
    if let Some(seed) = seed {
        optimizer = optimizer.with_seed(seed);
    }
    optimizer.accumulate_densification_stats(&[GaussianGradient {
        idx: 0,
        position_grad: Vector3::zeros(),
        scale_grad: Vector3::zeros(),
        rotation_grad: Vector4::zeros(),
        opacity_grad: 0.0,
        color_grad: Vector3::zeros(),
        mean2d_grad: Vector2::zeros(),
        mean2d_grad_ndc: Vector2::new(1.0, 0.0),
        visible: true,
    }]);
    optimizer.densify(&mut cloud);
    cloud.gaussians.iter().map(|g| g.position).collect()
}

#[test]
fn splitting_depends_only_on_the_input_and_the_seed() {
    let first = split_positions(None);
    assert_eq!(first.len(), 2);
    assert_ne!(first[0], first[1]);
    assert_eq!(first, split_positions(None));
    assert_ne!(first, split_positions(Some(1)));
}

/// It panicked on the first missing pixel; `backward` left such pixels out.
#[test]
fn a_target_that_is_too_short_counts_for_the_pixels_it_has() {
    let upright = Vector4::new(0.0, 0.0, 0.0, 1.0);
    let camera = Camera::new(Point3::origin(), upright, 200.0, 8, 8);
    let rasterizer = DifferentiableRasterizer::new(camera, Vector3::zeros());
    let image = rasterizer.render(&GaussianCloud::new());
    let loss = rasterizer.compute_loss(&image, &[Vector3::repeat(0.5); 10]);
    assert!((loss - 0.75).abs() < 1e-6, "{loss}");
}
