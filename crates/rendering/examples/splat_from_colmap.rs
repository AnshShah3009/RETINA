//! Train a splat scene from a COLMAP reconstruction, on the CPU.
//!
//! ```text
//! cargo run --release -p cv-rendering --example splat_from_colmap -- \
//!     <COLMAP folder> <output.ply> [--iterations 3000] [--downscale 1]
//!     [--test-every 8] [--images <folder>] [--mesh <mesh.ply> --voxel <size>
//!     --max-depth <distance>]
//! ```
//!
//! Prints the PSNR and SSIM of the views that were kept out of the training.

use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;

use cv_core::{Error, Result};
use cv_io::ply::{PlyOptions, write_ply_mesh};
use cv_rendering::gaussian_splatting::{
    ColmapSceneOptions, SceneTrainer, SceneTrainingConfig, SplatMeshOptions, SplatScene, ViewScore,
    mesh_from_splats, score_views, write_ply_gaussian_cloud,
};

const USAGE: &str = "splat_from_colmap <COLMAP folder> <output.ply> [--iterations N] \
     [--downscale N] [--test-every N] [--images FOLDER] [--mesh FILE --voxel SIZE --max-depth DISTANCE]";

struct Arguments {
    folder: PathBuf,
    output: PathBuf,
    iterations: usize,
    options: ColmapSceneOptions,
    mesh: Option<PathBuf>,
    voxel: Option<f32>,
    max_depth: Option<f32>,
}

fn parse<T: FromStr>(name: &str, value: &str) -> Result<T> {
    let error = |_| Error::InvalidInput(format!("{name}: '{value}' is not usable\n{USAGE}"));
    value.parse().map_err(error)
}

fn arguments() -> Result<Arguments> {
    let mut files = Vec::new();
    let mut iterations = 3000;
    let mut options = ColmapSceneOptions::default();
    let (mut mesh, mut voxel, mut max_depth) = (None, None, None);
    let mut rest = std::env::args().skip(1);
    while let Some(argument) = rest.next() {
        if !argument.starts_with("--") {
            files.push(PathBuf::from(argument));
            continue;
        }
        let value = rest
            .next()
            .ok_or_else(|| Error::InvalidInput(format!("{argument} needs a value\n{USAGE}")))?;
        match argument.as_str() {
            "--iterations" => iterations = parse(&argument, &value)?,
            "--downscale" => options.downscale = parse(&argument, &value)?,
            "--test-every" => options.test_every = parse(&argument, &value)?,
            "--images" => options.images = Some(value.into()),
            "--mesh" => mesh = Some(value.into()),
            "--voxel" => voxel = Some(parse(&argument, &value)?),
            "--max-depth" => max_depth = Some(parse(&argument, &value)?),
            _ => return Err(Error::InvalidInput(format!("unknown {argument}\n{USAGE}"))),
        }
    }
    let [folder, output] = <[PathBuf; 2]>::try_from(files)
        .map_err(|_| Error::InvalidInput(format!("two paths are needed\n{USAGE}")))?;
    Ok(Arguments {
        folder,
        output,
        iterations,
        options,
        mesh,
        voxel,
        max_depth,
    })
}

fn print_scores(what: &str, scores: &[ViewScore]) {
    if scores.is_empty() {
        return;
    }
    let mean =
        |value: fn(&ViewScore) -> f64| scores.iter().map(value).sum::<f64>() / scores.len() as f64;
    println!(
        "{what}: {} views, mean PSNR {:.2} dB, mean SSIM {:.4}",
        scores.len(),
        mean(|s| s.psnr),
        mean(|s| s.ssim)
    );
}

fn run() -> Result<()> {
    let arguments = arguments()?;
    let scene = SplatScene::from_colmap(&arguments.folder, &arguments.options)?;
    println!(
        "{} training views, {} test views, {} points, extent {:.3}",
        scene.train.len(),
        scene.test.len(),
        scene.points.points.len(),
        scene.extent()
    );

    let config = SceneTrainingConfig::for_iterations(arguments.iterations);
    let score = |views, trainer: &SceneTrainer| {
        score_views(
            trainer.cloud(),
            views,
            config.background,
            config.footprint_blur,
        )
    };
    let mut trainer = SceneTrainer::new(&scene, config.clone())?;
    print_scores("start, test", &score(&scene.test, &trainer)?);
    let every = (arguments.iterations / 10).max(1);
    let mut sum = 0.0;
    for step in 1..=arguments.iterations {
        sum += trainer.step()?;
        if step.is_multiple_of(every) {
            let splats = trainer.cloud().num_gaussians();
            println!(
                "step {step}: loss {:.5}, {splats} splats",
                sum / every as f32
            );
            sum = 0.0;
        }
    }
    print_scores("training", &score(&scene.train, &trainer)?);
    print_scores("test", &score(&scene.test, &trainer)?);
    write_ply_gaussian_cloud(trainer.cloud(), &arguments.output).map_err(Error::IoError)?;

    if let Some(path) = &arguments.mesh {
        let voxel = arguments.voxel.unwrap_or(scene.extent() / 200.0);
        let mut options = SplatMeshOptions::new(voxel);
        options.max_depth = arguments.max_depth.unwrap_or(options.max_depth);
        let cameras: Vec<_> = scene.train.iter().map(|view| view.camera.clone()).collect();
        let mesh = mesh_from_splats(trainer.cloud(), &cameras, &options)?;
        println!(
            "mesh: {} vertices, {} faces",
            mesh.num_vertices(),
            mesh.num_faces()
        );
        let mut file = BufWriter::new(File::create(path)?);
        write_ply_mesh(&mut file, &mesh, &PlyOptions::default())?;
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
