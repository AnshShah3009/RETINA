//! Runs [`cv_slam::Slam`] over TUM RGB-D sequences and scores the trajectory.
//!
//! ```text
//! cargo run --release -p cv-slam --example tum_slam -- \
//!     /data/tum/rgbd_dataset_freiburg1_desk [more sequences] [options]
//! ```
//!
//! One line per sequence:
//!
//! * **tracked**: frames that got a pose, of all frames. If the map ended up in
//!   parts that could not be joined, the scores are those of the largest;
//! * **ATE**: root mean square distance of the camera from the ground truth
//!   after a rigid alignment (a similarity for `--mono`), as the tools of the
//!   benchmark compute it. `final` places each frame by its keyframe once the
//!   sequence is over, as ORB-SLAM's trajectory files do; `live` is the pose
//!   that was returned at the time;
//! * **RPE**: root mean square drift over one second;
//! * keyframes, map points, loops closed, and time per frame without decoding.
//!   Without `--live` the frames follow each other at once, and the work in the background
//!   has less time than it would have with a camera.
//!
//! The ground truth is only used for the score. The first camera series was
//! recorded with a lens that distorts, which the tracker corrects.

use cv_core::{CameraIntrinsics, Distortion, Pose};
use cv_eval::{Alignment, Trajectory};
use cv_io::datasets::tum;
use cv_runtime::orchestrator::{GroupPolicy, ResourceGroup};
use cv_slam::Slam;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

const USAGE: &str = "\
USAGE: tum_slam <sequence folder>... [options]

    --mono               use the images alone
    --gpu                run on the default GPU instead of the CPU
    --features <n>       ORB features per frame (default: the tracker's own)
    --frames <n>         stop after n frames
    --skip <n>           leave out the first n frames
    --cut <n>            leave out 100 frames after every n, as if the camera had
                         been covered for three seconds
    --no-loops           turn loop closure off
    --wait-for-loops     let each frame wait until its loop is closed, instead of closing
                         it in the background
    --live               hand each image over when the camera would, and say how long it
                         then took until its pose was known
    --undistort-images   resample the images without the distortion of the lens
                         instead of telling the tracker about it
    --ignore-lens        do neither
    --save <folder>      write the trajectories in the TUM format: <sequence>.txt as it is
                         in the end, <sequence>.live.txt as returned at the time
    --verbose            report every lost frame
";

/// What is done about the distortion of the lens.
#[derive(Clone, Copy, PartialEq)]
enum LensUse {
    Features,
    Images,
    Ignore,
}

struct Options {
    mono: bool,
    gpu: bool,
    features: Option<usize>,
    frames: usize,
    skip: usize,
    cut: Option<usize>,
    loops: bool,
    wait_for_loops: bool,
    live: bool,
    lens: LensUse,
    save: Option<PathBuf>,
    verbose: bool,
}

fn main() {
    let mut options = Options {
        mono: false,
        gpu: false,
        features: None,
        frames: usize::MAX,
        skip: 0,
        cut: None,
        loops: true,
        wait_for_loops: false,
        live: false,
        lens: LensUse::Features,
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
            "--mono" => options.mono = true,
            "--gpu" => options.gpu = true,
            "--cut" => options.cut = Some(number()),
            "--features" => options.features = Some(number()),
            "--frames" => options.frames = number(),
            "--skip" => options.skip = number(),
            "--no-loops" => options.loops = false,
            "--wait-for-loops" => options.wait_for_loops = true,
            "--live" => options.live = true,
            "--undistort-images" => options.lens = LensUse::Images,
            "--ignore-lens" => options.lens = LensUse::Ignore,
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

/// Where each pixel of the undistorted image lies in the recorded one.
struct Undistort {
    width: u32,
    height: u32,
    at: Vec<(f32, f32)>,
}

impl Undistort {
    fn new(k: &CameraIntrinsics, lens: &Distortion) -> Self {
        let at = (0..k.height)
            .flat_map(|v| (0..k.width).map(move |u| (u, v)))
            .map(|(u, v)| {
                let (x, y) = lens.apply((u as f64 - k.cx) / k.fx, (v as f64 - k.cy) / k.fy);
                ((x * k.fx + k.cx) as f32, (y * k.fy + k.cy) as f32)
            })
            .collect();
        Self {
            width: k.width,
            height: k.height,
            at,
        }
    }

    fn image(&self, src: &image::GrayImage) -> image::GrayImage {
        let pixel = |x: i64, y: i64| {
            let inside = x >= 0 && y >= 0 && x < src.width() as i64 && y < src.height() as i64;
            inside.then(|| src.get_pixel(x as u32, y as u32)[0] as f32)
        };
        let data = self.at.iter().map(|&(x, y)| {
            let (x0, y0) = (x.floor(), y.floor());
            let (fx, fy) = (x - x0, y - y0);
            let (xi, yi) = (x0 as i64, y0 as i64);
            let corners = (
                pixel(xi, yi),
                pixel(xi + 1, yi),
                pixel(xi, yi + 1),
                pixel(xi + 1, yi + 1),
            );
            let (Some(a), Some(b), Some(c), Some(d)) = corners else {
                return 0;
            };
            let top = a + (b - a) * fx;
            let bottom = c + (d - c) * fx;
            (top + (bottom - top) * fy).round() as u8
        });
        image::GrayImage::from_raw(self.width, self.height, data.collect()).expect("same size")
    }

    /// The nearest depth: a mean across an edge is on neither surface.
    fn depth(&self, src: &[f32]) -> Vec<f32> {
        let (w, h) = (self.width as i64, self.height as i64);
        self.at
            .iter()
            .map(|&(x, y)| {
                let (x, y) = (x.round() as i64, y.round() as i64);
                if x < 0 || y < 0 || x >= w || y >= h {
                    0.0
                } else {
                    src[(y * w + x) as usize]
                }
            })
            .collect()
    }
}

/// A tracked frame. Poses are camera to world.
struct Tracked {
    time: f64,
    /// As returned at the time.
    live: Pose,
    /// As the map has it in the end.
    last: Pose,
    /// The part of the map it is in. Only poses of one part can be compared.
    part: usize,
}

fn run(dir: &Path, options: &Options) -> Result<(), String> {
    let text = |e: &dyn std::fmt::Display| e.to_string();
    let name = dir
        .file_name()
        .map(|n| n.to_string_lossy().replace("rgbd_dataset_", ""))
        .unwrap_or_default();
    let colour = tum::read_index(dir.join("rgb.txt")).map_err(|e| text(&e))?;
    let truth = tum::read_groundtruth(dir.join("groundtruth.txt")).map_err(|e| text(&e))?;
    // (image, its depth)
    let frames: Vec<(f64, PathBuf, Option<PathBuf>)> = if options.mono {
        colour
            .iter()
            .map(|c| (c.timestamp, dir.join(&c.filename), None))
            .collect()
    } else {
        let depth = tum::read_index(dir.join("depth.txt")).map_err(|e| text(&e))?;
        tum::associate(&colour, &depth, 0.02)
            .into_iter()
            .map(|(c, d)| {
                let image = dir.join(&colour[c].filename);
                (
                    colour[c].timestamp,
                    image,
                    Some(dir.join(&depth[d].filename)),
                )
            })
            .collect()
    };
    let frames: Vec<_> = frames
        .into_iter()
        .skip(options.skip)
        .take(options.frames)
        .enumerate()
        .filter(|(i, _)| options.cut.is_none_or(|n| i % (n + 100) < n))
        .map(|(_, frame)| frame)
        .collect();

    let (k, lens) = tum::colour_camera(&name);
    let undistort = lens
        .filter(|_| options.lens == LensUse::Images)
        .map(|lens| Undistort::new(&k, &lens));

    let registry = cv_runtime::registry().map_err(|e| text(&e))?;
    let device = if options.gpu {
        registry.default_gpu().ok_or("there is no GPU")?.id()
    } else {
        registry.default_cpu().id()
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let group = ResourceGroup::new("tum_slam", device, threads, None, GroupPolicy::default())
        .map_err(|e| text(&e))?;
    let mut slam = Slam::new(Arc::new(group), k);
    if let Some(n) = options.features {
        slam.tracker.detector = cv_features::Orb::default()
            .with_n_features(n)
            .with_even_spread(7);
    }
    slam.tracker.lens = lens
        .filter(|_| options.lens == LensUse::Features)
        .map(Into::into);
    if !options.loops {
        slam.loop_closer = None;
    }
    slam.loops_in_background = !options.wait_for_loops;

    let mut tracked: Vec<Tracked> = Vec::new();
    let mut milliseconds = Vec::with_capacity(frames.len());
    let load = |(_, image, depth): &(f64, PathBuf, Option<PathBuf>)| -> Result<_, String> {
        let mut grey = image::open(image).map_err(|e| text(&e))?.to_luma8();
        let mut metres: Option<Vec<f32>> = match depth {
            Some(path) => {
                let raw = image::open(path).map_err(|e| text(&e))?.to_luma16();
                Some(raw.iter().map(|&d| d as f32 / 5000.0).collect())
            }
            None => None,
        };
        if let Some(undistort) = &undistort {
            grey = undistort.image(&grey);
            metres = metres.map(|d| undistort.depth(&d));
        }
        Ok((grey, metres))
    };
    // How long after it was taken the pose of each image was known.
    let mut delays = Vec::new();
    std::thread::scope(|scope| -> Result<(), String> {
        // Reading and decoding the files is not part of the camera's time.
        let (send, images) = std::sync::mpsc::sync_channel(8);
        let (frames, load) = (&frames, &load);
        scope.spawn(move || {
            for frame in frames {
                if send.send(load(frame)).is_err() {
                    return;
                }
            }
        });
        let mut first = None;
        for (i, ((time, ..), image)) in frames.iter().zip(images).enumerate() {
            let (grey, metres) = image?;
            let (began, first_time) = *first.get_or_insert_with(|| (Instant::now(), *time));
            let taken = began + Duration::from_secs_f64((time - first_time).max(0.0));
            if options.live {
                std::thread::sleep(taken.saturating_duration_since(Instant::now()));
            }
            let start = Instant::now();
            let result = match &metres {
                Some(depth) => slam.process_image_with_depth(&grey, depth),
                None => slam.process_image(&grey),
            };
            milliseconds.push(start.elapsed().as_secs_f64() * 1e3);
            match result {
                Ok((pose, _)) => {
                    let live = pose.inverse();
                    tracked.push(Tracked {
                        time: *time,
                        live,
                        last: live,
                        part: 0,
                    });
                }
                Err(e) if options.verbose => println!("  frame {i} at {time:.3}: {e}"),
                Err(_) => {}
            }
            if options.live {
                delays.push(taken.elapsed().as_secs_f64() * 1e3);
            }
        }
        Ok(())
    })?;
    slam.finish();
    for (t, last) in tracked.iter_mut().zip(slam.trajectory().iter().flatten()) {
        t.last = last.world_to_camera.inverse();
        t.part = last.part;
    }
    let mut sizes = std::collections::BTreeMap::new();
    for t in &tracked {
        *sizes.entry(t.part).or_insert(0) += 1;
    }
    let all = tracked.len();
    let largest = sizes.iter().max_by_key(|(_, n)| **n).map(|(part, _)| *part);
    tracked.retain(|t| Some(t.part) == largest);

    // Each tracked frame with the true pose nearest in time.
    let at_time = |timestamp| tum::IndexEntry {
        timestamp,
        filename: String::new(),
    };
    let frame_times: Vec<_> = tracked.iter().map(|t| at_time(t.time)).collect();
    let truth_times: Vec<_> = truth.iter().map(|p| at_time(p.timestamp)).collect();
    let pairs = tum::associate(&frame_times, &truth_times, 0.02);
    let of = |pose: &dyn Fn(&Tracked) -> Pose| {
        let poses = pairs.iter().map(|&(i, _)| pose(&tracked[i])).collect();
        Trajectory::new(poses, pairs.iter().map(|&(i, _)| tracked[i].time).collect())
    };
    let live = of(&|t| t.live);
    let last = of(&|t| t.last);
    let truth = Trajectory::new(
        pairs.iter().map(|&(_, j)| truth[j].pose).collect(),
        pairs.iter().map(|&(_, j)| truth[j].timestamp).collect(),
    );
    let align = if options.mono {
        Alignment::Sim3
    } else {
        Alignment::Se3
    };
    let (live, last_ate) = (live.ate(&truth, align), last.ate(&truth, align));
    // The scale of a monocular map is arbitrary, so its drift has no unit.
    let rpe = (!options.mono).then(|| last.rpe(&truth, 30));

    milliseconds.sort_by(f64::total_cmp);
    let at = |q: f64| milliseconds[((milliseconds.len() - 1) as f64 * q) as usize];
    let mean = milliseconds.iter().sum::<f64>() / milliseconds.len().max(1) as f64;
    let closures = slam.loop_closer.as_ref().map_or(0, |c| c.closures.len());
    println!(
        "{name:32} tracked {all}/{}{}  ATE final {:.4} live {:.4} max {:.3} m{}  keyframes {} \
         points {} loops {closures}  ms mean {mean:.1} median {:.1} p95 {:.1} max {:.0}",
        frames.len(),
        if sizes.len() > 1 {
            format!(
                " in {} parts, {} in the largest",
                sizes.len(),
                tracked.len()
            )
        } else {
            String::new()
        },
        last_ate.rmse,
        live.rmse,
        last_ate.max,
        rpe.map_or(String::new(), |r| format!(
            "  RPE {:.4} m {:.2} deg",
            r.translation.rmse,
            r.rotation.rmse.to_degrees()
        )),
        slam.map.keyframes.len(),
        slam.map.points.len(),
        at(0.5),
        at(0.95),
        at(1.0),
    );

    if options.live {
        delays.sort_by(f64::total_cmp);
        let at = |q: f64| delays[((delays.len() - 1) as f64 * q) as usize];
        println!(
            "{:32} pose known after ms median {:.1} p95 {:.1} max {:.0}",
            "",
            at(0.5),
            at(0.95),
            at(1.0)
        );
    }

    if let Some(folder) = &options.save {
        std::fs::create_dir_all(folder).map_err(|e| text(&e))?;
        let write = |file: String, pose: &dyn Fn(&Tracked) -> Pose| {
            let line = |t: &Tracked| {
                let Pose {
                    rotation: q,
                    translation: p,
                } = pose(t);
                format!(
                    "{:.6} {} {} {} {} {} {} {}\n",
                    t.time, p.x, p.y, p.z, q.i, q.j, q.k, q.w
                )
            };
            let lines: String = tracked.iter().map(line).collect();
            std::fs::write(folder.join(file), lines).map_err(|e| text(&e))
        };
        write(format!("{name}.txt"), &|t| t.last)?;
        write(format!("{name}.live.txt"), &|t| t.live)?;
    }
    Ok(())
}
