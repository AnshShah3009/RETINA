//! Runs [`cv_slam::Slam`] with one camera and the IMU over EuRoC and TUM-VI recordings and
//! scores the trajectory.
//!
//! ```text
//! cargo run --release -p cv-slam --example euroc_slam -- \
//!     /data/euroc/V1_01_easy [more sequences] [options]
//! ```
//!
//! A sequence is the folder that holds `mav0`, and for TUM-VI also the calibration in `dso`.
//! One line per sequence:
//!
//! * **tracked**: images that got a pose, of all images. If the map ended up in parts that
//!   could not be joined, the scores are those of the largest;
//! * **ATE**: root mean square distance from the ground truth after a rigid alignment, in
//!   which the scale counts as an error, and after a similarity, in which it does not. Each
//!   image is placed by its keyframe once the sequence is over;
//! * **scale**: metres of the truth for one of the map, less one;
//! * **metric after**: seconds from the first pose until the IMU had told the scale;
//! * keyframes, map points, loops closed, and time per image without decoding.
//!
//! Poses are those of the IMU, as in the ground truth.

use cv_core::{CameraIntrinsics, FisheyeDistortion, Pose};
use cv_eval::{Alignment, Trajectory};
use cv_io::datasets::{euroc, kalibr, tum};
use cv_optimize::imu::{ImuNoise, ImuReading};
use cv_runtime::orchestrator::{GroupPolicy, ResourceGroup};
use cv_slam::{ImuRig, Lens, Slam};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const USAGE: &str = "\
USAGE: euroc_slam <sequence folder>... [options]

    --no-imu             use the images alone
    --camera <n>         0 (default) or 1
    --features <n>       ORB features per image (default: the tracker's own)
    --frames <n>         stop after n images
    --skip <n>           leave out the first n images
    --every <n>          use every n-th image only
    --black <n>          make 10 images black after every n, half a second without a view
    --noise <percent>    multiply the noise of the calibration (default: 100)
    --no-loops           turn loop closure off
    --save <folder>      write the trajectories in the TUM format
    --verbose            report every lost image
";

struct Options {
    imu: bool,
    camera: usize,
    features: Option<usize>,
    frames: usize,
    skip: usize,
    every: usize,
    black: Option<usize>,
    noise: usize,
    loops: bool,
    save: Option<PathBuf>,
    verbose: bool,
}

fn main() {
    let mut options = Options {
        imu: true,
        camera: 0,
        features: None,
        frames: usize::MAX,
        skip: 0,
        every: 1,
        black: None,
        noise: 100,
        loops: true,
        save: None,
        verbose: false,
    };
    let mut sequences = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut number = || {
            args.next()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or_else(|| fail(&format!("{arg} needs a number")))
        };
        match arg.as_str() {
            "--no-imu" => options.imu = false,
            "--camera" => options.camera = number(),
            "--features" => options.features = Some(number()),
            "--frames" => options.frames = number(),
            "--skip" => options.skip = number(),
            "--every" => options.every = number().max(1),
            "--black" => options.black = Some(number()),
            "--noise" => options.noise = number(),
            "--no-loops" => options.loops = false,
            "--verbose" => options.verbose = true,
            "--save" => match args.next() {
                Some(folder) => options.save = Some(folder.into()),
                None => fail("--save needs a folder"),
            },
            _ if arg.starts_with('-') => fail(&format!("unknown option {arg}")),
            _ => sequences.push(PathBuf::from(arg)),
        }
    }
    if sequences.is_empty() {
        fail("no sequence given");
    }
    let mut failed = false;
    for sequence in &sequences {
        if let Err(e) = run(sequence, &options) {
            eprintln!("{}: {e}", sequence.display());
            failed = true;
        }
    }
    std::process::exit(failed as i32);
}

fn fail(message: &str) -> ! {
    eprintln!("{message}\n\n{USAGE}");
    std::process::exit(2);
}

/// Camera and IMU of a recording.
struct Sensors {
    k: CameraIntrinsics,
    lens: Lens,
    body_from_camera: Pose,
    noise: ImuNoise,
}

fn sensors(dir: &Path, camera: usize) -> Result<Sensors, String> {
    let text = |e: cv_core::Error| e.to_string();
    let (chain, mav) = (dir.join("dso/camchain.yaml"), dir.join("mav0"));
    let (camera, imu) = if chain.exists() {
        let cameras = kalibr::read_camera_chain(chain).map_err(text)?;
        let camera = cameras.into_iter().nth(camera).ok_or("no such camera")?;
        let imu = kalibr::read_imu_config(dir.join("dso/imu_config.yaml"));
        (camera.sensor, imu.map_err(text)?)
    } else {
        let camera = euroc::read_camera_sensor(mav.join(format!("cam{camera}/sensor.yaml")));
        let imu = euroc::read_imu_sensor(mav.join("imu0/sensor.yaml"));
        (camera.map_err(text)?, imu.map_err(text)?)
    };
    let fisheye = camera.fisheye().map(|l: FisheyeDistortion| Lens::from(l));
    Ok(Sensors {
        k: camera.intrinsics.ok_or("the camera is not a pinhole")?,
        lens: fisheye
            .or_else(|| camera.brown_conrady().map(Lens::from))
            .ok_or("unknown lens")?,
        body_from_camera: camera.pose,
        noise: ImuNoise {
            gyro: imu.gyroscope_noise_density,
            accel: imu.accelerometer_noise_density,
            gyro_walk: imu.gyroscope_random_walk,
            accel_walk: imu.accelerometer_random_walk,
            ..ImuNoise::default()
        },
    })
}

fn seconds(ns: i64) -> f64 {
    ns as f64 * 1e-9
}

fn run(dir: &Path, options: &Options) -> Result<(), String> {
    let text = |e: &dyn std::fmt::Display| e.to_string();
    let name = dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mav = dir.join("mav0");
    let images_at = mav.join(format!("cam{}", options.camera));
    let Sensors {
        k,
        lens,
        body_from_camera,
        mut noise,
    } = sensors(dir, options.camera)?;
    let factor = options.noise as f64 / 100.0;
    for sigma in [
        &mut noise.gyro,
        &mut noise.accel,
        &mut noise.gyro_walk,
        &mut noise.accel_walk,
    ] {
        *sigma *= factor;
    }
    let truth = ["state_groundtruth_estimate0", "mocap0"]
        .map(|folder| mav.join(folder).join("data.csv"))
        .into_iter()
        .find(|path| path.exists())
        .ok_or("there is no ground truth")?;
    let truth = euroc::read_trajectory(truth).map_err(|e| text(&e))?;
    let images = euroc::read_image_index(images_at.join("data.csv")).map_err(|e| text(&e))?;
    // Nanoseconds since 1970 have more digits than a number has.
    let start = images.first().ok_or("there are no images")?.timestamp_ns;
    let log: Vec<ImuReading> = euroc::read_imu(mav.join("imu0/data.csv"))
        .map_err(|e| text(&e))?
        .iter()
        .map(|s| ImuReading {
            time: seconds(s.timestamp_ns - start),
            gyro: s.angular_velocity,
            accel: s.acceleration,
        })
        .collect();
    let frames: Vec<(f64, PathBuf)> = images
        .iter()
        .skip(options.skip)
        .step_by(options.every)
        .take(options.frames)
        .map(|i| {
            let path = images_at.join("data").join(&i.filename);
            (seconds(i.timestamp_ns - start), path)
        })
        .collect();

    let registry = cv_runtime::registry().map_err(|e| text(&e))?;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let cpu = registry.default_cpu().id();
    let group = ResourceGroup::new("euroc_slam", cpu, threads, None, GroupPolicy::default())
        .map_err(|e| text(&e))?;
    let mut slam = Slam::new(Arc::new(group), k);
    slam.tracker.lens = Some(lens);
    if let Some(n) = options.features {
        slam.tracker.detector = cv_features::Orb::default()
            .with_n_features(n)
            .with_even_spread(7);
    }
    if options.imu {
        slam.set_imu(ImuRig::new(body_from_camera, noise));
    }
    if !options.loops {
        slam.loop_closer = None;
    }

    let mut milliseconds = Vec::with_capacity(frames.len());
    let (mut first_pose, mut metric_since) = (None, None);
    std::thread::scope(|scope| -> Result<(), String> {
        // Reading and decoding the files is not part of the camera's time.
        let (send, decoded) = std::sync::mpsc::sync_channel(8);
        let frames = &frames;
        scope.spawn(move || {
            for (_, path) in frames {
                let image = image::open(path).map(|i| i.to_luma8());
                if send.send(image).is_err() {
                    return;
                }
            }
        });
        for (i, ((time, _), image)) in frames.iter().zip(decoded).enumerate() {
            let mut image = image.map_err(|e| text(&e))?;
            if options.black.is_some_and(|n| i % (n + 10) >= n) {
                image.fill(0);
            }
            let begin = Instant::now();
            if options.imu {
                let from = log.partition_point(|r| r.time < time - 1.0);
                let to = log.partition_point(|r| r.time <= *time);
                slam.feed_imu(&log[from..(to + 1).min(log.len())], *time)?;
            }
            let tracked = slam.process_image(&image);
            milliseconds.push(begin.elapsed().as_secs_f64() * 1e3);
            match tracked {
                Ok(_) => _ = first_pose.get_or_insert(*time),
                Err(e) if options.verbose => println!("  image {i} at {time:.3}: {e}"),
                Err(_) => {}
            }
            if slam.inertial_state().is_some() {
                metric_since.get_or_insert(*time);
            }
        }
        Ok(())
    })?;
    slam.finish();

    let places = slam.trajectory();
    let tracked: Vec<(f64, usize, Pose)> = frames
        .iter()
        .zip(&places)
        .filter_map(|((time, _), place)| {
            let place = place.as_ref()?;
            let body = body_from_camera.compose(&place.world_to_camera).inverse();
            Some((*time, place.part, body))
        })
        .collect();
    let mut sizes = std::collections::BTreeMap::new();
    for (_, part, _) in &tracked {
        *sizes.entry(*part).or_insert(0) += 1;
    }
    let all = tracked.len();
    let largest = sizes.iter().max_by_key(|(_, n)| **n).map(|(part, _)| *part);
    let tracked: Vec<_> = (tracked.into_iter())
        .filter(|(_, part, _)| Some(*part) == largest)
        .collect();

    // Each tracked image with the true pose nearest in time.
    let at_time = |timestamp| tum::IndexEntry {
        timestamp,
        filename: String::new(),
    };
    let times: Vec<_> = tracked.iter().map(|t| at_time(t.0)).collect();
    let truth_times: Vec<_> = truth
        .iter()
        .map(|p| at_time(seconds(p.timestamp_ns - start)))
        .collect();
    let pairs = tum::associate(&times, &truth_times, 0.01);
    let stamps = || pairs.iter().map(|&(i, _)| tracked[i].0).collect::<Vec<_>>();
    let ours = Trajectory::new(pairs.iter().map(|&(i, _)| tracked[i].2).collect(), stamps());
    let truth = Trajectory::new(
        pairs.iter().map(|&(_, j)| truth[j].pose).collect(),
        stamps(),
    );
    let rigid = ours.ate(&truth, Alignment::Se3);
    let similar = ours.ate(&truth, Alignment::Sim3);

    milliseconds.sort_by(f64::total_cmp);
    let at = |q: f64| milliseconds[((milliseconds.len() - 1) as f64 * q) as usize];
    let mean = milliseconds.iter().sum::<f64>() / milliseconds.len().max(1) as f64;
    let in_parts = match sizes.len() {
        0 | 1 => String::new(),
        n => format!(" in {n} parts, {} in the largest", tracked.len()),
    };
    let metric = match (first_pose, metric_since) {
        (Some(first), Some(since)) => format!("metric after {:.1} s", since - first),
        _ => "not metric".to_string(),
    };
    println!(
        "{name:24} tracked {all}/{}{in_parts}  ATE rigid {:.4} similar {:.4} m  scale {:+.2} %  \
         {metric}  path {:.0} m  keyframes {} points {} loops {}  ms mean {mean:.1} median {:.1} \
         p95 {:.1} max {:.0}",
        frames.len(),
        rigid.rmse,
        similar.rmse,
        (similar.scale - 1.0) * 100.0,
        truth.path_length(),
        slam.map.keyframes.len(),
        slam.map.points.len(),
        slam.loop_closer.as_ref().map_or(0, |c| c.closures.len()),
        at(0.5),
        at(0.95),
        at(1.0),
    );

    if let Some(folder) = &options.save {
        std::fs::create_dir_all(folder).map_err(|e| text(&e))?;
        let line = |(time, _, pose): &(f64, usize, Pose)| {
            let (p, q) = (pose.translation, pose.rotation);
            format!(
                "{time:.6} {} {} {} {} {} {} {}\n",
                p.x, p.y, p.z, q.i, q.j, q.k, q.w
            )
        };
        let lines: String = tracked.iter().map(line).collect();
        std::fs::write(folder.join(format!("{name}.txt")), lines).map_err(|e| text(&e))?;
    }
    Ok(())
}
