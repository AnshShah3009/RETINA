//! Training a splat scene on many photographs.
//!
//! [`train_scene`] is the loop of Kerbl et al., *3D Gaussian Splatting for
//! Real-Time Radiance Field Rendering* (2023), §5 and §7: one photograph per
//! step in random order, the loss `(1 - l) L1 + l (1 - SSIM)`, a position rate
//! that decays exponentially, densification for the first half of the run and
//! regular opacity resets. The colour does not depend on the viewing direction;
//! see [`DifferentiableRasterizer::backward`].
//!
//! It runs on the CPU, and equal inputs give equal results on any number of
//! threads.
//!
//! # Example
//! ```no_run
//! use cv_rendering::gaussian_splatting::{
//!     ColmapSceneOptions, SceneTrainingConfig, SplatScene, train_scene,
//!     write_ply_gaussian_cloud,
//! };
//!
//! let scene = SplatScene::from_colmap("garden", &ColmapSceneOptions::default())?;
//! let result = train_scene(&scene, &SceneTrainingConfig::for_iterations(3000))?;
//! for view in &result.test {
//!     println!("{}: {:.2} dB, SSIM {:.3}", view.name, view.psnr, view.ssim);
//! }
//! write_ply_gaussian_cloud(&result.cloud, "garden.ply")?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use cv_core::{Error, Result};
use cv_eval::image::{SsimBorder, SsimOptions, psnr, ssim, ssim_with_gradient};
use nalgebra::Vector3;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rayon::prelude::*;

use super::optimize::{GaussianOptimizer, TrainingConfig};
use super::rasterize::{Camera, DifferentiableRasterizer, RasterizationResult, TILE};
use super::scene::{SplatScene, View};
use super::types::GaussianCloud;

/// Settings of [`SceneTrainer`].
#[derive(Clone, Debug)]
pub struct SceneTrainingConfig {
    /// Number of steps, learning rates and density control. Two of its values
    /// are lengths and are taken relative to [`SplatScene::extent`] here:
    /// `learning_rate_position` and `densification.size_threshold`.
    pub optimizer: TrainingConfig,
    /// The position rate at the last step as a fraction of that at the first.
    pub position_rate_decay: f32,
    /// First step that may densify, so that the statistics mean something.
    pub densify_from: usize,
    /// No densification and no opacity reset from this step on.
    pub densify_until: usize,
    /// Weight of `1 - SSIM` against the mean absolute error, 0 to 1.
    pub ssim_weight: f32,
    /// Colour behind the splats.
    pub background: Vector3<f32>,
    /// See [`GaussianRasterizer::footprint_blur`](super::GaussianRasterizer::footprint_blur).
    pub footprint_blur: f32,
    /// Seed for the order of the photographs and the positions of split splats.
    pub seed: u64,
}

impl Default for SceneTrainingConfig {
    /// The 30,000 steps of the 3DGS reference.
    fn default() -> Self {
        Self {
            optimizer: TrainingConfig::default(),
            position_rate_decay: 0.01,
            densify_from: 500,
            densify_until: 15_000,
            ssim_weight: 0.2,
            background: Vector3::zeros(),
            footprint_blur: 0.3,
            seed: 0,
        }
    }
}

impl SceneTrainingConfig {
    /// The default schedule compressed to `iterations` steps: density control
    /// starts and ends at the same fractions of the run.
    ///
    /// Opacity resets need a few hundred steps each to recover from, so a run
    /// of fewer than 7,000 steps has none.
    pub fn for_iterations(iterations: usize) -> Self {
        let full = Self::default();
        let full_run = full.optimizer.iterations;
        let scaled = |steps: usize| steps * iterations / full_run;
        let mut config = Self {
            densify_from: scaled(full.densify_from).max(1),
            densify_until: scaled(full.densify_until),
            ..full
        };
        let density = &mut config.optimizer.densification;
        density.densification_interval = scaled(density.densification_interval).max(50);
        let reset = &mut config.optimizer.opacity_reset;
        reset.enabled = iterations >= 7000;
        reset.interval = scaled(reset.interval).max(1);
        config.optimizer.iterations = iterations;
        config
    }

    fn check(&self) -> Result<()> {
        let c = &self.optimizer;
        let problem = if !(0.0..=1.0).contains(&self.ssim_weight) {
            "ssim_weight must be between 0 and 1"
        } else if !(self.position_rate_decay > 0.0 && self.position_rate_decay.is_finite()) {
            "position_rate_decay must be positive"
        } else if !(self.footprint_blur >= 0.0 && self.footprint_blur.is_finite()) {
            "footprint_blur must not be negative"
        } else if c.densification.densification_interval == 0 || c.opacity_reset.interval == 0 {
            "the densification and opacity reset intervals must be at least 1"
        } else {
            return Ok(());
        };
        Err(Error::InvalidInput(problem.into()))
    }
}

/// How well a rendered view agrees with its photograph.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewScore {
    pub name: String,
    /// Decibels, over the valid pixels.
    pub psnr: f64,
    /// SSIM with black beyond the border, as 3DGS papers report it. Pixels that
    /// are not valid count as equal, so a view with many of them scores higher.
    pub ssim: f64,
}

/// The result of [`train_scene`].
pub struct SceneTrainingReport {
    pub cloud: GaussianCloud,
    /// Loss of every step, on the photograph of that step and before the update.
    pub losses: Vec<f32>,
    /// Scores of the final cloud on the views it was trained on.
    pub train: Vec<ViewScore>,
    /// Scores of the final cloud on the views it has never seen.
    pub test: Vec<ViewScore>,
}

/// Trains a cloud on a scene step by step. [`train_scene`] runs all of it.
pub struct SceneTrainer<'a> {
    scene: &'a SplatScene,
    config: SceneTrainingConfig,
    extent: f32,
    optimizer: GaussianOptimizer,
    cloud: GaussianCloud,
    rng: StdRng,
    /// Training views still to come in this round, last first.
    queue: Vec<usize>,
}

impl<'a> SceneTrainer<'a> {
    /// Start from the points of the scene.
    ///
    /// # Errors
    /// If the scene has no training view or too few points, a view does not fit
    /// its camera or has its near plane beyond the extent of the scene, or a
    /// setting is out of range.
    pub fn new(scene: &'a SplatScene, config: SceneTrainingConfig) -> Result<Self> {
        let cloud = GaussianCloud::from_points(&scene.points)?;
        Self::from_cloud(scene, cloud, config)
    }

    /// Start from another cloud, for example one trained before.
    ///
    /// # Errors
    /// The same as [`new`](Self::new).
    pub fn from_cloud(
        scene: &'a SplatScene,
        cloud: GaussianCloud,
        config: SceneTrainingConfig,
    ) -> Result<Self> {
        config.check()?;
        if scene.train.is_empty() {
            return Err(Error::InvalidInput("the scene has no training view".into()));
        }
        scene
            .train
            .iter()
            .chain(&scene.test)
            .try_for_each(View::check)?;
        let extent = scene.extent();
        // Nothing would be drawn, and nothing learned.
        if let Some(view) = scene.train.iter().find(|view| view.camera.near >= extent) {
            return Err(Error::InvalidInput(format!(
                "view '{}' draws nothing nearer than {}, but the extent of the scene is {extent}",
                view.name, view.camera.near
            )));
        }
        let mut optimizer = config.optimizer.clone();
        optimizer.densification.size_threshold *= extent;
        Ok(Self {
            scene,
            extent,
            optimizer: GaussianOptimizer::new(optimizer).with_seed(config.seed),
            cloud,
            rng: StdRng::seed_from_u64(config.seed),
            queue: Vec::new(),
            config,
        })
    }

    /// The cloud as trained so far.
    pub fn cloud(&self) -> &GaussianCloud {
        &self.cloud
    }

    /// End the training.
    pub fn into_cloud(self) -> GaussianCloud {
        self.cloud
    }

    /// Train on the next photograph and return the loss before the update.
    ///
    /// # Errors
    /// If the loss is not finite or no splat is left.
    pub fn step(&mut self) -> Result<f32> {
        let view = self.next_view();
        self.set_schedule();
        let rasterizer = rasterizer(
            &view.camera,
            self.config.background,
            self.config.footprint_blur,
        );
        let (loss, gradients) = rasterizer.loss_and_gradient(&self.cloud, |rendered| {
            photometric_loss(rendered, view, self.config.ssim_weight)
        })?;
        if !loss.is_finite() {
            return Err(Error::AlgorithmError(format!(
                "the loss of view '{}' is {loss} at step {}",
                view.name,
                self.optimizer.get_iteration()
            )));
        }
        self.optimizer.step(&mut self.cloud, &gradients);
        if self.cloud.gaussians.is_empty() {
            return Err(Error::AlgorithmError(format!(
                "every splat was pruned by step {}",
                self.optimizer.get_iteration()
            )));
        }
        Ok(loss)
    }

    /// Every training view once per round, in an order drawn for each round.
    fn next_view(&mut self) -> &'a View {
        if self.queue.is_empty() {
            self.queue = (0..self.scene.train.len()).collect();
            self.queue.shuffle(&mut self.rng);
        }
        &self.scene.train[self.queue.pop().unwrap_or(0)]
    }

    /// The learning rate and density control of the coming step.
    fn set_schedule(&mut self) {
        let step = self.optimizer.get_iteration() + 1;
        let wanted = &self.config.optimizer;
        let progress = step as f32 / wanted.iterations.max(1) as f32;
        let config = &mut self.optimizer.config;
        config.learning_rate_position = wanted.learning_rate_position
            * self.extent
            * self.config.position_rate_decay.powf(progress.min(1.0));
        let growing = step < self.config.densify_until;
        config.densification.enabled =
            wanted.densification.enabled && growing && step >= self.config.densify_from;
        config.opacity_reset.enabled = wanted.opacity_reset.enabled && growing;
    }
}

/// Train splats on the training views of `scene`, starting from its points, and
/// score the result on the training and the test views.
///
/// # Errors
/// As for [`SceneTrainer::new`] and [`SceneTrainer::step`].
pub fn train_scene(
    scene: &SplatScene,
    config: &SceneTrainingConfig,
) -> Result<SceneTrainingReport> {
    let mut trainer = SceneTrainer::new(scene, config.clone())?;
    let losses = (0..config.optimizer.iterations)
        .map(|_| trainer.step())
        .collect::<Result<Vec<f32>>>()?;
    let cloud = trainer.into_cloud();
    let score =
        |views: &[View]| score_views(&cloud, views, config.background, config.footprint_blur);
    Ok(SceneTrainingReport {
        train: score(&scene.train)?,
        test: score(&scene.test)?,
        losses,
        cloud,
    })
}

/// Render `cloud` for every view and compare with the photographs.
///
/// `background` and `footprint_blur` should be those of the training. Rendered
/// colours are limited to 0 to 1, as a stored image would be.
///
/// # Errors
/// If a view does not fit its camera or has no valid pixel.
pub fn score_views(
    cloud: &GaussianCloud,
    views: &[View],
    background: Vector3<f32>,
    footprint_blur: f32,
) -> Result<Vec<ViewScore>> {
    views
        .par_iter()
        .map(|view| {
            view.check()?;
            let rendered = rasterizer(&view.camera, background, footprint_blur).render(cloud);
            let (rendered, photo) = compared(&rendered, view, true);
            let is_valid = |i: usize| view.valid.as_ref().is_none_or(|valid| valid[i / 3]);
            let valid_samples = |image: &[f32]| -> Vec<f32> {
                let samples = image.iter().enumerate();
                samples
                    .filter(|(i, _)| is_valid(*i))
                    .map(|(_, &v)| v)
                    .collect()
            };
            Ok(ViewScore {
                name: view.name.clone(),
                psnr: psnr(&valid_samples(&rendered), &valid_samples(&photo), 1.0)?,
                ssim: ssim(&rendered, &photo, shape(&view.camera), &ssim_options())?,
            })
        })
        .collect()
}

fn rasterizer(camera: &Camera, background: Vector3<f32>, blur: f32) -> DifferentiableRasterizer {
    let mut rasterizer = DifferentiableRasterizer::new(camera.clone(), background);
    rasterizer.rasterizer.footprint_blur = blur;
    rasterizer.rasterizer.tile_width = TILE;
    rasterizer.rasterizer.tile_height = TILE;
    rasterizer
}

fn ssim_options() -> SsimOptions {
    SsimOptions::new(1.0).with_border(SsimBorder::Zero)
}

fn shape(camera: &Camera) -> [usize; 3] {
    [camera.height as usize, camera.width as usize, 3]
}

/// Both images as interleaved samples from 0 to 1. Where the view is not valid
/// the photograph is filled with the rendering, so it agrees there.
fn compared(rendered: &RasterizationResult, view: &View, clamp: bool) -> (Vec<f32>, Vec<f32>) {
    let limit = |v: f32| if clamp { v.clamp(0.0, 1.0) } else { v };
    let rendered: Vec<f32> = rendered
        .color
        .iter()
        .flat_map(|c| [limit(c.x), limit(c.y), limit(c.z)])
        .collect();
    let mut photo: Vec<f32> = view
        .pixels
        .iter()
        .flat_map(|p| p.map(|c| f32::from(c) / 255.0))
        .collect();
    if let Some(valid) = &view.valid {
        for (i, _) in valid.iter().enumerate().filter(|(_, valid)| !**valid) {
            photo[3 * i..3 * i + 3].copy_from_slice(&rendered[3 * i..3 * i + 3]);
        }
    }
    (rendered, photo)
}

/// `(1 - w) L1 + w (1 - SSIM)` and its derivative with respect to each pixel,
/// which is 0 where the view is not valid: there the photograph follows the
/// rendering.
fn photometric_loss(
    rendered: &RasterizationResult,
    view: &View,
    ssim_weight: f32,
) -> Result<(f32, Vec<Vector3<f32>>)> {
    let (rendered, photo) = compared(rendered, view, false);
    let l1_weight = (1.0 - ssim_weight) / rendered.len() as f32;
    let mut loss = 0.0f64;
    let mut gradient: Vec<f32> = rendered
        .iter()
        .zip(&photo)
        .map(|(r, p)| {
            loss += f64::from(l1_weight * (r - p).abs());
            if r == p {
                0.0
            } else {
                l1_weight * (r - p).signum()
            }
        })
        .collect();
    if ssim_weight > 0.0 {
        let (score, by_sample) =
            ssim_with_gradient(&rendered, &photo, shape(&view.camera), &ssim_options())?;
        loss += f64::from(ssim_weight) * (1.0 - score);
        for (g, s) in gradient.iter_mut().zip(&by_sample) {
            *g -= ssim_weight * *s as f32;
        }
    }
    let is_valid = |i: usize| view.valid.as_ref().is_none_or(|valid| valid[i]);
    let pixels = gradient.as_chunks::<3>().0.iter().enumerate();
    let gradient = pixels
        .map(|(i, &g)| {
            if is_valid(i) {
                Vector3::from(g)
            } else {
                Vector3::zeros()
            }
        })
        .collect();
    Ok((loss as f32, gradient))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Point3, Vector4};

    #[test]
    fn loss_gradient_matches_finite_differences_beside_invalid_pixels() {
        let (width, height) = (14, 12);
        let camera = Camera::new(
            Point3::origin(),
            Vector4::new(0.0, 0.0, 0.0, 1.0),
            10.0,
            width,
            height,
        );
        let n = (width * height) as usize;
        let wave = |i: usize, f: f32| 0.5 + 0.4 * (i as f32 * f).sin();
        let pixels = (0..n).map(|i| [0.31, 0.47, 0.83].map(|f| (255.0 * wave(i, f)) as u8));
        let mut view = View::new("view", camera, pixels.collect()).unwrap();
        view.valid = Some((0..n).map(|i| i % 5 != 0).collect());
        let mut image = RasterizationResult {
            color: (0..n)
                .map(|i| Vector3::new(wave(i, 0.3), wave(i, 0.5), 0.2))
                .collect(),
            alpha: vec![1.0; n],
            depth: vec![1.0; n],
            width,
            height,
        };

        let (_, gradient) = photometric_loss(&image, &view, 0.2).unwrap();
        for i in 0..n {
            if i % 5 == 0 {
                assert_eq!(gradient[i], Vector3::zeros());
                continue;
            }
            for c in 0..3 {
                let original = image.color[i][c];
                let step = 4e-3;
                if (original - f32::from(view.pixels[i][c]) / 255.0).abs() <= step {
                    continue; // Across the kink of the absolute value.
                }
                let mut at = |v: f32| {
                    image.color[i][c] = v;
                    f64::from(photometric_loss(&image, &view, 0.2).unwrap().0)
                };
                let numeric = (at(original + step) - at(original - step)) / f64::from(2.0 * step);
                at(original);
                let analytic = f64::from(gradient[i][c]);
                assert!(
                    (analytic - numeric).abs() < 5e-5,
                    "{analytic} against {numeric}"
                );
            }
        }
    }

    #[test]
    fn schedule_follows_the_reference() {
        let config = SceneTrainingConfig::default();
        let same = SceneTrainingConfig::for_iterations(30_000);
        assert_eq!(same.densify_from, config.densify_from);
        assert_eq!(same.densify_until, config.densify_until);
        assert_eq!(same.optimizer.opacity_reset.interval, 3000);
        assert!(same.optimizer.opacity_reset.enabled);
        assert!(
            !SceneTrainingConfig::for_iterations(3000)
                .optimizer
                .opacity_reset
                .enabled
        );
    }
}
