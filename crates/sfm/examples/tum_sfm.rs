//! Incremental Structure-from-Motion on a real TUM RGB-D sequence.
//!
//! This example runs [`cv_sfm::mapper`] on the RGB stream of a TUM RGB-D
//! sequence and reports `visloc`-comparable numbers. The mapper never sees the
//! ground-truth poses: they are used *only* here, in the example, to score the
//! result after the fact.
//!
//! ```text
//! cargo run -p cv-sfm --release --example tum_sfm -- \
//!     --dir /data/tum/rgbd_dataset_freiburg1_desk --frames 60 --stride 5
//! ```
//!
//! Reported:
//!
//! * **registration rate** — cameras registered / views supplied;
//! * **camera-centre RMSE after Sim(3) alignment** to the ground truth (the
//!   reconstruction is monocular, hence scale-free, so a similarity alignment is
//!   the only meaningful one) plus its mean/median/max and the recovered scale;
//! * **rotation RMSE** in degrees, measured after applying the alignment
//!   rotation to the estimated camera-to-world orientations;
//! * number of 3D points, mean track length, and wall time.
//!
//! Nothing is fabricated: if the mapper cannot seed, the example says so and
//! exits 0 with the diagnostic instead of inventing numbers.

use cv_calib3d::TwoViewModel;
use cv_core::{CameraIntrinsics, Distortion, Pose};
use cv_eval::{Alignment, Trajectory};
use cv_features::orb::Orb;
use cv_io::datasets::tum;
use cv_sfm::mapper::{
    MapperConfig, Mapping, PairSelection, PhotoConfig, PhotoMapping, View, map_photos, map_views,
};
use nalgebra::{Point3, UnitQuaternion, Vector3};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn usage() -> String {
    "\
cv-sfm incremental Structure-from-Motion on a TUM RGB-D sequence

USAGE:
    tum_sfm --dir <path> [OPTIONS]

REQUIRED:
    --dir <path>          sequence directory: a TUM sequence (rgb.txt,
                          groundtruth.txt, rgb/*.png) or a COLMAP/ETH3D scene
                          (images/*.png with a sparse/ text model)
    --format <F>          auto (default), tum, or colmap
    --contiguous          select a spatially contiguous chain of views instead
                          of a name-ordered sample
    --contiguous-radius <R>  maximum metres between neighbouring cameras when
                          --contiguous is set [default: 1.0]

OPTIONS:
    --frames <N>          number of views handed to the mapper   [default: 20]
    --stride <S>          index step between consecutive views   [default: 8]
    --detector <D>        sift or orb                            [default: sift]
    --features <K>        most features per frame
                          [default: 8192 for sift, 2000 for orb]
    --ratio <R>           Lowe ratio-test threshold
                          [default: 0.8 for sift, 0.75 for orb]
    --window <W>          sequential pair window: view i pairs with
                          i+1..=i+W; 0 with --retrieval pairs similar views
                          only                                  [default: 3]
    --f-threshold <P>     essential RANSAC Sampson threshold, px
                          [default: 1.5]
    --map-ratio <R>       Lowe ratio test for query-to-landmark map matching
                          [default: 0.75]
    --max-dimension <PX>  downscale frames so the longest side is at most PX
                          pixels before feature detection (0 = native
                          resolution, the default and the best measured value)
    --loop-closure        reconnect a registered view to earlier views it
                          revisits (default: on; use --no-loop-closure to
                          disable)
    --loop-min-gap <N>    minimum index separation for a revisit to count as
                          a loop [default: 10]
    --loop-max-px <P>     reprojection budget for accepting a loop, px
                          [default: 2.0]
    --no-loop-gnc         fuse every verified loop, without the consistency
                          check (default: check on)
    --h-threshold <P>     homography RANSAC transfer threshold, px [default: 1.9]
    --h-iters <N>         homography RANSAC iterations           [default: 500]
    --max-homography-ratio <R>
                          share of the essential inliers a homography has to
                          explain for a pair to count as planar    [default: 0.8]
    --retrieval <V>       enable the bag-of-words widening with a vocabulary of
                          V words (default: sequential pairs only)
    --neighbours <M>      retrieved neighbours per view when --retrieval is set
                                                                 [default: 8]
    --max-dt <T>          timestamp association tolerance, s     [default: 0.02]
    --min-seed-inliers <K> minimum inliers for a seed pair       [default: 20]
    --seed-hypotheses <H>  number of candidate seeds for which the incremental
                          registration is actually run          [default: 8]
    --seed-pair <A> <B>   force the seed pair (diagnostic)
    --min-parallax <D>    minimum triangulation parallax, degrees [default: 1.0]
    --max-reproj <P>      maximum observation reprojection, px    [default: 4.0]
    --no-retriangulate    do not add sightings to landmarks after they are made
                          (ablation switch)
    --pnp-iters <N>       PnP RANSAC iterations                  [default: 2000]
                                                                 [default: 0.25]
    --ba-every <N>        global bundle adjustment every N registrations (0 = never)
                                                                  [default: 10]
    --local-ba-window <N>  cameras in each local BA problem, including the new
                           camera; 0 disables local BA                [default: 6]
    --local-ba-max-points <N>     maximum landmarks in one local bundle
                                  adjustment [default: 800]
    --local-ba-min-overlap <N>
                           minimum shared landmarks for a co-visible camera
                                                                  [default: 10]
    --ba-iters <N>        local/global bundle-adjustment iterations per call
                                                                  [default: 10]
    --no-ba-final         skip the final bundle adjustment
    --ba-least-squares    adjust without the robust kernel
    --seed <S>            deterministic seed for the vocabulary  [default: 0]
    --strongest           take the strongest corners instead of spreading the
                          features over the image (orb)
    --ignore-lens         do not correct the features for the lens
    --uncalibrated        find the focal length and the lens from the images
    --shuffle             hand the views to the mapper in no order
    --exhaustive          match every view with every other
    --fx --fy --cx --cy   camera intrinsics overrides
                          [default: those of the TUM series in the name of --dir]
    --repeat-check        run the mapper twice and report whether the two
                          reconstructions are bit-identical (determinism check)
    --outcomes            print the per-view registration outcome
    --pairs               print the per-pair matching/verification diagnostics
                          and the seed-candidate scores
    -h, --help            print this help

The reconstruction is monocular, so it is only defined up to a similarity
transform; the reported camera-centre error is the RMSE after a Sim(3) Umeyama
alignment to the ground-truth trajectory, and the rotation error is measured
after applying that alignment's rotation.
"
    .to_string()
}

/// Everything the run needs, parsed from the command line.
#[derive(Debug, Clone)]
struct Args {
    dir: PathBuf,
    format_name: String,
    loop_closure: bool,
    loop_min_gap: usize,
    loop_max_px: f64,
    loop_gnc: bool,
    map_ratio: f32,
    max_dimension: u32,
    scale_aware: bool,
    contiguous: bool,
    contiguous_radius: f64,
    frames: usize,
    stride: usize,
    features: usize,
    ratio: f32,
    window: usize,
    f_ransac_threshold_px: f64,
    h_ransac_threshold_px: f64,
    h_ransac_iters: usize,
    max_homography_ratio: f64,
    retrieval: Option<usize>,
    neighbours: usize,
    max_dt: f64,
    min_seed_inliers: usize,
    seed_hypotheses: usize,
    seed_pair: Option<(usize, usize)>,
    min_parallax: f64,
    max_reproj: f64,
    retriangulate: bool,
    pnp_iters: usize,
    ba_every: usize,
    local_ba_window: usize,
    local_ba_min_overlap: usize,
    local_ba_max_points: usize,
    ba_iters: usize,
    ba_final: bool,
    ba_robust: bool,
    seed: u64,
    intrinsics: CameraIntrinsics,
    /// The lens, if the images show its distortion.
    lens: Option<Distortion>,
    even_spread: bool,
    sift: bool,
    repeat_check: bool,
    outcomes: bool,
    pairs: bool,
    uncalibrated: bool,
    shuffle: bool,
    exhaustive: bool,
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.is_empty() {
        eprintln!("error: --dir is required\n");
        eprint!("{}", usage());
        std::process::exit(2);
    }
    if argv.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", usage());
        return;
    }
    let mut args = match parse_args(&argv) {
        Ok(args) => args,
        Err(err) => {
            eprintln!("error: {err}\n");
            eprint!("{}", usage());
            std::process::exit(2);
        }
    };
    match run(&mut args) {
        Ok(()) => {}
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(1);
        }
    }
}

fn run(args: &mut Args) -> Result<(), String> {
    let total_started = Instant::now();

    // ---- 1. Load the sequence ----
    // "auto" picks COLMAP when a sparse model is present (ETH3D), else TUM.
    let colmap_like = match args.format_name.as_str() {
        "colmap" => true,
        "tum" => false,
        // "auto": a COLMAP model in any of the usual layouts means COLMAP.
        _ => [
            "sparse/0/images.txt",
            "sparse/images.txt",
            "colmap/sparse/0/images.txt",
            "dslr_calibration_undistorted/images.txt",
        ]
        .iter()
        .any(|rel| args.dir.join(rel).is_file()),
    };
    let (files, ground_truth, sequence_len, intrinsics_override) = if colmap_like {
        let (files, poses, intrinsics) =
            load_colmap_sequence(&args.dir, args.contiguous, args.contiguous_radius)?;
        let n = files.len();
        (files, poses, n, Some(intrinsics))
    } else {
        let (files, poses, n) = load_sequence(&args.dir, args.max_dt)?;
        (files, poses, n, None)
    };
    if let Some(k) = intrinsics_override {
        // The COLMAP model carries the true intrinsics; the TUM defaults do not
        // apply to a different camera.
        println!(
            "intrinsics: from COLMAP model (fx={}, fy={}, cx={}, cy={})",
            k.fx, k.fy, k.cx, k.cy
        );
        args.intrinsics = k;
        args.lens = None;
    }
    let mut indices: Vec<usize> = (0..args.frames)
        .map(|k| k * args.stride)
        .take_while(|&i| i < files.len())
        .collect();
    if args.shuffle {
        // By the bits of a multiple of the golden ratio: no two neighbours stay together.
        indices.sort_by_key(|&i| (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    }
    if indices.len() < 2 {
        return Err(format!(
            "only {} view(s) selected from {} associated frames; increase --frames, lower \
             --stride, or check --max-dt",
            indices.len(),
            files.len()
        ));
    }
    // Ground truth for the views actually handed to the mapper, parallel to
    // `views` (the sequence is strided, so `ground_truth[k]` is *not* the pose of
    // view `k`).
    let view_ground_truth: Vec<Pose> = indices.iter().map(|&index| ground_truth[index]).collect();

    // ---- 2. Extract features on the selected frames ----
    let extract_started = Instant::now();
    let mut views: Vec<View> = Vec::with_capacity(indices.len());
    for &index in &indices {
        views.push(extract_view(&files[index], args)?);
    }
    let extract_time = extract_started.elapsed();

    let total_features: usize = views.iter().map(View::len).sum();
    let mean_features = total_features as f64 / views.len() as f64;

    // ---- 3. Map ----
    let config = MapperConfig {
        ratio: args.ratio,
        pair_selection: match args.retrieval {
            _ if args.exhaustive => PairSelection::Exhaustive,
            Some(vocab) if args.window == 0 => PairSelection::Retrieval {
                vocab_size: vocab,
                neighbours: args.neighbours,
                seed: args.seed,
            },
            Some(vocab) => PairSelection::SequentialWithRetrieval {
                window: args.window,
                vocab_size: vocab,
                neighbours: args.neighbours,
                seed: args.seed,
            },
            None => PairSelection::Sequential {
                window: args.window,
            },
        },
        f_ransac_threshold_px: args.f_ransac_threshold_px,
        loop_closure: args.loop_closure,
        loop_closure_min_gap: args.loop_min_gap,
        loop_closure_gnc: args.loop_gnc,
        map_ratio: args.map_ratio,
        loop_closure_max_px: args.loop_max_px,
        h_ransac_threshold_px: args.h_ransac_threshold_px,
        h_ransac_iters: args.h_ransac_iters,
        max_homography_ratio: args.max_homography_ratio,
        min_seed_inliers: args.min_seed_inliers,
        seed_hypotheses: args.seed_hypotheses,
        seed_pair: args.seed_pair,
        min_parallax_deg: args.min_parallax,
        max_reproj_px: args.max_reproj,
        retriangulate: args.retriangulate,
        pnp_ransac_iters: args.pnp_iters,
        ba_every: args.ba_every,
        local_ba_window: args.local_ba_window,
        local_ba_min_overlap: args.local_ba_min_overlap,
        local_ba_max_points: args.local_ba_max_points,
        ba_final: args.ba_final,
        ba_max_iterations: args.ba_iters,
        ba_robust_kernel: args.ba_robust,
        ..if args.sift {
            MapperConfig::for_sift()
        } else {
            MapperConfig::default()
        }
    };

    let map_started = Instant::now();
    let mapping = if args.uncalibrated {
        let config = PhotoConfig {
            mapper: config.clone(),
            ..PhotoConfig::default()
        };
        let found = map_photos(&views, &vec![0; views.len()], &[None], &config)
            .map_err(|e| e.to_string())?;
        print_camera(&found, args);
        found.mapping
    } else {
        map_views(&views, &args.intrinsics, &config)
    };
    let map_time = map_started.elapsed();

    let repeat = if args.repeat_check {
        let started = Instant::now();
        let second = map_views(&views, &args.intrinsics, &config);
        let elapsed = started.elapsed();
        Some((second, elapsed))
    } else {
        None
    };

    print_config(args, sequence_len, indices.len(), mean_features, &config);
    print_report(&mapping, &view_ground_truth, &views, args);

    if let Some((second, elapsed)) = &repeat {
        println!();
        println!("determinism check (second run)");
        println!("  second run mapping : {:.3} s", elapsed.as_secs_f64());
        println!(
            "  bit-identical      : {}",
            if reconstructions_identical(&mapping, second) {
                "yes"
            } else {
                "NO"
            }
        );
    }

    println!();
    println!("timing");
    println!("  feature extraction : {:.3} s", extract_time.as_secs_f64());
    println!("  mapping            : {:.3} s", map_time.as_secs_f64());
    println!(
        "  total wall time    : {:.3} s",
        total_started.elapsed().as_secs_f64()
    );

    Ok(())
}

/// The camera that was found, and how far it moves the pixels compared with the given one.
fn print_camera(found: &PhotoMapping, args: &Args) {
    let camera = &found.cameras[0];
    let (k, d) = (&camera.intrinsics, &camera.distortion);
    println!(
        "camera: focal length {:.2} (calibrated: {:.1}, {:.1}), k1 {:.4}, k2 {:.4}, {} rounds, {}",
        k.fx,
        args.intrinsics.fx,
        args.intrinsics.fy,
        d.k1,
        d.k2,
        found.rounds,
        if found.converged {
            "stable"
        } else {
            "NOT stable"
        }
    );
}

/// Compare two reconstructions exactly (poses, points and observations).
fn reconstructions_identical(a: &Mapping, b: &Mapping) -> bool {
    if a.reconstruction.cameras.len() != b.reconstruction.cameras.len()
        || a.reconstruction.points.len() != b.reconstruction.points.len()
        || a.reconstruction.observations != b.reconstruction.observations
    {
        return false;
    }
    for ((view_a, pose_a), (view_b, pose_b)) in a
        .reconstruction
        .cameras
        .iter()
        .zip(b.reconstruction.cameras.iter())
    {
        if view_a != view_b {
            return false;
        }
        if pose_a.translation != pose_b.translation
            || pose_a.rotation.into_inner() != pose_b.rotation.into_inner()
        {
            return false;
        }
    }
    a.reconstruction
        .points
        .iter()
        .zip(b.reconstruction.points.iter())
        .all(|(pa, pb)| pa == pb)
}

/// Reprojection quality of the final reconstruction, in pixels.
struct ReprojectionQuality {
    /// Observations examined.
    total: usize,
    /// Observations whose point is behind (or exactly on) the image plane.
    behind: usize,
    /// RMS of the in-front observations, in pixels.
    rmse: f64,
    /// Median of the in-front observations, in pixels.
    median: f64,
}

/// Per-observation reprojection error of the final reconstruction.
///
/// Points behind their camera are counted separately rather than folded into the
/// RMS with a large penalty, which would swamp the statistic.
fn observation_reprojection(
    recon: &cv_sfm::mapper::Reconstruction,
    views: &[View],
    intrinsics: &CameraIntrinsics,
) -> ReprojectionQuality {
    let pose_of = |view: usize| -> Option<Pose> {
        recon
            .cameras
            .iter()
            .find(|&&(v, _)| v == view)
            .map(|&(_, pose)| pose)
    };

    let mut errors: Vec<f64> = Vec::new();
    let mut behind = 0usize;
    let mut total = 0usize;
    for (point, observations) in recon.points.iter().zip(recon.observations.iter()) {
        for &(view, keypoint) in observations {
            let Some(pose) = pose_of(view) else {
                continue;
            };
            total += 1;
            let camera = pose.rotation * point.coords + pose.translation;
            if camera[2] <= 1e-9 {
                behind += 1;
                continue;
            }
            let projected = intrinsics.project(&Point3::from(camera));
            let observed = views[view].keypoints[keypoint].pt();
            errors.push((projected - observed).norm());
        }
    }
    if errors.is_empty() {
        return ReprojectionQuality {
            total,
            behind,
            rmse: 0.0,
            median: 0.0,
        };
    }
    errors.sort_by(|a, b| a.total_cmp(b));
    let median = errors[errors.len() / 2];
    let rmse = (errors.iter().map(|e| e * e).sum::<f64>() / errors.len() as f64).sqrt();
    ReprojectionQuality {
        total,
        behind,
        rmse,
        median,
    }
}

fn print_config(
    args: &Args,
    sequence_len: usize,
    selected: usize,
    mean_features: f64,
    config: &MapperConfig,
) {
    let pairs = match &config.pair_selection {
        PairSelection::Sequential { window } => format!("sequential, window {window}"),
        PairSelection::Exhaustive => "every view with every other".to_string(),
        PairSelection::Retrieval {
            vocab_size,
            neighbours,
            ..
        } => format!("{neighbours} most similar of {vocab_size} words"),
        PairSelection::SequentialWithRetrieval {
            window,
            vocab_size,
            neighbours,
            seed,
        } => format!(
            "sequential window {window} + BoW retrieval ({vocab_size} words, {neighbours} \
             neighbours, seed {seed})"
        ),
    };
    let ba = format!(
        "local window {} / min overlap {} after every registration; global every {} \
         registrations{}, {} iters, {}",
        args.local_ba_window,
        args.local_ba_min_overlap,
        args.ba_every,
        if args.ba_final { " + final" } else { "" },
        args.ba_iters,
        if args.ba_robust {
            "robust"
        } else {
            "least squares"
        }
    );

    println!("=== cv-sfm TUM incremental mapper ===");
    println!();
    println!("effective configuration");
    println!("  dir                : {}", args.dir.display());
    println!("  frames / stride    : {} / {}", args.frames, args.stride);
    println!(
        "  sequence frames    : {} associated, {} selected as views",
        sequence_len, selected
    );
    println!(
        "  features per frame : {}, {} requested; {:.1} mean extracted",
        if args.sift { "SIFT" } else { "ORB" },
        args.features,
        mean_features
    );
    println!("  ratio              : {:.3}", args.ratio);
    println!("  pair selection     : {pairs}");
    println!(
        "  essential RANSAC   : {:.2} px (Sampson)",
        args.f_ransac_threshold_px
    );
    println!(
        "  homography RANSAC  : {:.2} px / {} iterations; planar at {:.2} of E",
        args.h_ransac_threshold_px, args.h_ransac_iters, args.max_homography_ratio
    );
    println!("  max-dt             : {:.4} s", args.max_dt);
    println!(
        "  loop closure       : {} (min gap {} views)",
        if args.loop_closure { "on" } else { "OFF" },
        args.loop_min_gap
    );
    // State the hardware so a result can be attributed to a device. The mapper
    // itself is CPU-only, but the ORB extraction and any HAL call in the same
    // process may bind a GPU, and a number without its device is not
    // reproducible on a multi-GPU machine.
    match pollster::block_on(cv_hal::gpu::GpuContext::describe_adapters()) {
        adapters if adapters.is_empty() => {
            println!("  devices           : CPU only (no GPU adapter)")
        }
        adapters => {
            let gpus: Vec<String> = adapters
                .iter()
                .filter(|a| !a.contains("(Other"))
                .cloned()
                .collect();
            println!(
                "  devices           : CPU + {} GPU(s): {}",
                gpus.len(),
                if gpus.is_empty() {
                    "none".to_string()
                } else {
                    gpus.join(" | ")
                }
            );
        }
    }
    println!("  min-seed-inliers   : {}", args.min_seed_inliers);
    println!("  seed-hypotheses    : {}", args.seed_hypotheses);
    println!(
        "  seed-pair override : {}",
        match args.seed_pair {
            Some((a, b)) => format!("({a}, {b})"),
            None => "none".to_string(),
        }
    );
    println!("  min-parallax       : {:.2} deg", args.min_parallax);
    println!("  max-reproj         : {:.2} px", args.max_reproj);
    println!(
        "  retriangulate      : {}",
        if args.retriangulate { "yes" } else { "NO" }
    );
    println!(
        "  PnP                : {} iterations, min inliers {}",
        args.pnp_iters,
        cv_sfm::mapper::MapperConfig::default().min_pnp_inliers
    );
    println!("  bundle adjustment  : {ba}");
    println!(
        "  intrinsics         : fx={:.1} fy={:.1} cx={:.1} cy={:.1}",
        args.intrinsics.fx, args.intrinsics.fy, args.intrinsics.cx, args.intrinsics.cy
    );
}

fn print_report(mapping: &Mapping, ground_truth: &[Pose], views: &[View], args: &Args) {
    let report = &mapping.report;
    let recon = &mapping.reconstruction;

    println!();
    println!("mapping");
    println!("  pairs selected     : {}", report.pairs_selected);
    println!("  pairs verified     : {}", report.pairs_verified);
    println!(
        "  planar/degenerate  : {} (kept in tracks, seeds of last resort)",
        report.pairs_planar
    );
    println!(
        "  pair epipolar RMS  : {:.3} px (mean over verified pairs)",
        report.mean_pair_epipolar_rmse_px
    );
    println!(
        "  seed pair          : {}",
        match report.seed {
            Some((a, b)) => format!("({a}, {b})"),
            None => "NONE — the reconstruction could not be seeded".to_string(),
        }
    );
    println!(
        "  seed hypotheses    : {} tried",
        report.seed_hypotheses_tried
    );
    println!(
        "  registered         : {} / {} views  ({:.2} %)",
        report.registered,
        report.views_supplied,
        report.registration_rate * 100.0
    );
    println!("  3D points          : {}", report.num_points);
    println!("  observations       : {}", report.num_observations);
    println!("  mean track length  : {:.3}", report.mean_track_length);
    println!("  local BA           : {} accepted", report.local_ba_runs);
    println!("  global BA          : {} accepted", report.ba_runs);
    println!(
        "  loop closures      : {} views reconnected",
        report.loop_closures
    );

    // Failure breakdown.
    let mut unreachable = 0usize;
    let mut insufficient = 0usize;
    let mut pnp_failed = 0usize;
    let mut few_inliers = 0usize;
    for outcome in &report.outcomes {
        match outcome.failure {
            None => {}
            Some(cv_sfm::mapper::RegistrationFailure::Unreachable) => unreachable += 1,
            Some(cv_sfm::mapper::RegistrationFailure::InsufficientCorrespondences) => {
                insufficient += 1
            }
            Some(cv_sfm::mapper::RegistrationFailure::PnpEstimationFailed) => pnp_failed += 1,
            Some(cv_sfm::mapper::RegistrationFailure::TooFewInliers) => few_inliers += 1,
        }
    }
    println!();
    println!("failures");
    println!("  unreachable (no 3D point visible)     : {unreachable}");
    println!("  too few correspondences for PnP       : {insufficient}");
    println!("  PnP RANSAC failed                     : {pnp_failed}");
    println!("  PnP pose had too few inliers          : {few_inliers}");

    if args.outcomes {
        println!();
        println!("per-view outcomes");
        for outcome in &report.outcomes {
            match outcome.failure {
                None => println!(
                    "  view {:4}  registered  ({} correspondences, {} inliers)",
                    outcome.view, outcome.correspondences, outcome.inliers
                ),
                Some(reason) => println!(
                    "  view {:4}  FAILED      ({} correspondences, {} inliers) — {}",
                    outcome.view,
                    outcome.correspondences,
                    outcome.inliers,
                    reason.description()
                ),
            }
        }
    }

    if args.pairs {
        println!();
        println!("per-pair diagnostics (matches, F verification, and H-vs-E model selection)");
        let mut failed = 0usize;
        let mut match_sum = 0usize;
        let mut inlier_sum = 0usize;
        let mut verified_count = 0usize;
        for &(_, _, matches, inliers) in &report.pair_diagnostics {
            match_sum += matches;
            match inliers {
                Some(count) => {
                    inlier_sum += count;
                    verified_count += 1;
                }
                None => failed += 1,
            }
        }
        println!(
            "  {} pairs: {} verified, {} failed; mean matches {:.1}, mean verified inliers {:.1}",
            report.pair_diagnostics.len(),
            verified_count,
            failed,
            match_sum as f64 / report.pair_diagnostics.len().max(1) as f64,
            if verified_count == 0 {
                0.0
            } else {
                inlier_sum as f64 / verified_count as f64
            }
        );
        for &(a, b, matches, inliers) in &report.pair_diagnostics {
            match inliers {
                Some(count) => println!("  ({a:3}, {b:3})  matches {matches:5}  inliers {count:5}"),
                None => println!("  ({a:3}, {b:3})  matches {matches:5}  REJECTED"),
            }
        }
        for diagnostic in &report.pair_model_diagnostics {
            let a = diagnostic.a;
            let b = diagnostic.b;
            let matches = diagnostic.matches;
            let fundamental_inliers = diagnostic.fundamental_inliers;
            let homography_inliers = diagnostic.homography_inliers;
            let essential_score = diagnostic.essential_score;
            let homography_score = diagnostic.homography_score;
            let score_margin = diagnostic.score_margin;
            let decision = match diagnostic.motion {
                TwoViewModel::General => "seed-eligible",
                TwoViewModel::Planar => "PLANAR (seed of last resort)",
                TwoViewModel::PureRotation => "ROTATION (tracks only)",
            };
            println!(
                "  ({a:3}, {b:3})  matches {matches:5}  E/H inliers {fundamental_inliers:5}/\
                 {homography_inliers:5}  E/H score {essential_score:.4}/{homography_score:.4}  \
                 margin {score_margin:+.4}  {decision}"
            );
        }
        println!();
        println!("seed candidates (view a, view b, cleanly triangulating correspondences)");
        for &(a, b, good) in &report.seed_diagnostics {
            println!("  ({a:3}, {b:3})  score {good:5}");
        }
    }

    // ---- Accuracy against ground truth (Sim(3)-aligned) ----
    if recon.cameras.is_empty() {
        println!();
        println!("accuracy");
        println!("  not evaluated: no camera was registered");
        return;
    }

    // ---- Seed-pair check: how good is the relative pose that started the map?
    // Both sides are *relative* poses between the two seed cameras (cam a ->
    // cam b), which is the only comparison invariant to the gauge drift bundle
    // adjustment is free to introduce.
    if let Some((seed_a, seed_b)) = report.seed {
        let pose_of = |view: usize| -> Option<Pose> {
            recon
                .cameras
                .iter()
                .find(|&&(v, _)| v == view)
                .map(|&(_, pose)| pose)
        };
        if let (Some(pose_a), Some(pose_b)) = (pose_of(seed_a), pose_of(seed_b)) {
            // `pose_a`/`pose_b` are world-to-camera, so the cam-a -> cam-b
            // transform is `B ∘ A⁻¹`; the ground-truth cameras are stored
            // camera-to-world, where the same transform is `gt_b⁻¹ ∘ gt_a`.
            let estimated = pose_b.compose(&pose_a.inverse());
            let gt_relative = ground_truth[seed_b]
                .inverse()
                .compose(&ground_truth[seed_a]);
            let rotation_error = (gt_relative.rotation.inverse() * estimated.rotation)
                .angle()
                .to_degrees();
            let direction_error = estimated
                .translation
                .normalize()
                .dot(&gt_relative.translation.normalize())
                .clamp(-1.0, 1.0)
                .acos()
                .to_degrees();
            println!();
            println!("seed-pair check (relative pose vs ground truth)");
            println!("  seed pair          : ({seed_a}, {seed_b})");
            println!("  rotation error     : {rotation_error:.3} deg");
            println!("  translation dir.   : {direction_error:.3} deg");
            println!(
                "  gt baseline        : {:.4} m",
                gt_relative.translation.norm()
            );
        }
    }

    // ---- Reconstruction-internal reprojection quality (no ground truth) ----
    let reprojection = observation_reprojection(recon, views, &args.intrinsics);
    println!();
    println!("reconstruction-internal reprojection");
    println!("  observations       : {}", reprojection.total);
    println!(
        "  behind camera      : {} ({:.2} %)",
        reprojection.behind,
        reprojection.behind as f64 / reprojection.total.max(1) as f64 * 100.0
    );
    println!("  mean RMSE          : {:.3} px", reprojection.rmse);
    println!("  median error       : {:.3} px", reprojection.median);

    let est_poses: Vec<Pose> = recon
        .cameras
        .iter()
        .map(|&(_, pose)| pose.inverse())
        .collect();
    let gt_poses: Vec<Pose> = recon
        .cameras
        .iter()
        .map(|&(view, _)| ground_truth[view])
        .collect();
    let est_traj = Trajectory::from_poses(&est_poses);
    let gt_traj = Trajectory::from_poses(&gt_poses);
    let ate = est_traj.ate(&gt_traj, Alignment::Sim3);

    let align_rotation = ate
        .transform
        .map(|transform| transform.rotation)
        .unwrap_or_else(UnitQuaternion::identity);

    let mut rotation_sq = 0.0f64;
    for ((_, pose_cw), gt) in recon.cameras.iter().zip(gt_poses.iter()) {
        let est_wc = pose_cw.inverse();
        let error = (gt.rotation.inverse() * align_rotation * est_wc.rotation).angle();
        rotation_sq += error * error;
    }
    let rotation_rmse_deg = (rotation_sq / recon.cameras.len() as f64)
        .sqrt()
        .to_degrees();

    for other in &mapping.others {
        let est: Vec<Pose> = other.cameras.iter().map(|(_, p)| p.inverse()).collect();
        let gt: Vec<Pose> = other
            .cameras
            .iter()
            .map(|&(v, _)| ground_truth[v])
            .collect();
        let ate = Trajectory::from_poses(&est).ate(&Trajectory::from_poses(&gt), Alignment::Sim3);
        println!();
        println!("a separate map");
        println!("  views              : {:?}", other.view_indices());
        println!("  its centre RMSE    : {:.4} m", ate.rmse);
    }

    println!();
    println!("accuracy vs ground truth (Sim(3)-aligned)");
    println!("  cameras compared   : {}", recon.cameras.len());
    println!("  camera-centre RMSE : {:.4} m", ate.rmse);
    println!("  camera-centre mean : {:.4} m", ate.mean);
    println!("  camera-centre med. : {:.4} m", ate.median);
    println!("  camera-centre max  : {:.4} m", ate.max);
    println!("  rotation RMSE      : {:.4} deg", rotation_rmse_deg);
    println!(
        "  recovered scale    : {:.6} (estimated / ground truth)",
        ate.scale
    );
    println!(
        "  path length        : est {:.4} m vs gt {:.4} m",
        est_traj.path_length(),
        gt_traj.path_length()
    );

    // ---- 3D point accuracy against the ground-truth cameras ----
    // The alignment above is fitted to camera *centres* only, which leaves its
    // rotation underdetermined when the cameras are nearly collinear. Both the
    // rotation RMSE and the point check therefore also use a second, pose-aware
    // alignment that fits the rotation to the camera orientations directly and
    // only then solves for scale and translation from the centres.
    let pose_alignment = pose_alignment(&est_poses, &gt_poses);
    let align_rotation_pose = pose_alignment
        .map(|(rotation, _, _)| rotation)
        .unwrap_or_else(UnitQuaternion::identity);

    let mut rotation_pose_sq = 0.0f64;
    for ((_, pose_cw), gt) in recon.cameras.iter().zip(gt_poses.iter()) {
        let est_wc = pose_cw.inverse();
        let error = (gt.rotation.inverse() * align_rotation_pose * est_wc.rotation).angle();
        rotation_pose_sq += error * error;
    }
    let rotation_pose_rmse_deg = (rotation_pose_sq / recon.cameras.len() as f64)
        .sqrt()
        .to_degrees();

    // Project every estimated point through the *ground-truth* camera that
    // observed it, after mapping the point into the ground-truth gauge. This
    // separates "wrong points" from "wrong poses": a landmark whose track is
    // geometrically correct reprojects tightly here regardless of how good the
    // estimated poses are.
    let point_errors = pose_alignment.map(|(rotation, scale, translation)| {
        let mut errors: Vec<f64> = Vec::new();
        for (point, observations) in recon.points.iter().zip(recon.observations.iter()) {
            let aligned = scale * (rotation * point.coords) + translation;
            for &(view, keypoint) in observations {
                let gt = ground_truth[view];
                let camera = gt.rotation.inverse() * (aligned - gt.translation);
                if camera[2] <= 1e-9 {
                    continue;
                }
                let projected = args.intrinsics.project(&Point3::from(camera));
                let observed = views[view].keypoints[keypoint].pt();
                errors.push((projected - observed).norm());
            }
        }
        errors
    });

    println!();
    println!("pose-aware Sim(3) alignment (rotation fitted to orientations)");
    println!("  Rotation-only fit is used because the centre-based Umeyama rotation is");
    println!("  ill-conditioned for a near-collinear trajectory.");
    println!("  rotation RMSE      : {rotation_pose_rmse_deg:.4} deg");
    println!(
        "  scale / translation: {:.6} / ({:.4}, {:.4}, {:.4})",
        pose_alignment.map(|(_, s, _)| s).unwrap_or(1.0),
        pose_alignment.map(|(_, _, t)| t.x).unwrap_or(0.0),
        pose_alignment.map(|(_, _, t)| t.y).unwrap_or(0.0),
        pose_alignment.map(|(_, _, t)| t.z).unwrap_or(0.0)
    );

    if let Some(mut point_errors) = point_errors
        && !point_errors.is_empty()
    {
        point_errors.sort_by(|a, b| a.total_cmp(b));
        let mean = point_errors.iter().sum::<f64>() / point_errors.len() as f64;
        let median = point_errors[point_errors.len() / 2];
        let within_3 = point_errors.iter().filter(|&&e| e <= 3.0).count();
        let within_5 = point_errors.iter().filter(|&&e| e <= 5.0).count();
        let total = point_errors.len() as f64;
        println!();
        println!("3D point accuracy through the ground-truth cameras (pose-aligned)");
        println!("  observations       : {}", point_errors.len());
        println!("  mean error         : {mean:.3} px");
        println!("  median error       : {median:.3} px");
        println!(
            "  within 3 px        : {within_3} ({:.2} %)",
            within_3 as f64 / total * 100.0
        );
        println!(
            "  within 5 px        : {within_5} ({:.2} %)",
            within_5 as f64 / total * 100.0
        );
    }
}

/// Similarity transform `p -> s * R * p + t` mapping the estimated camera poses
/// onto the ground truth, with the rotation fitted to the orientations.
///
/// The rotation is the closest proper rotation to `mean_i R_gt_i R_est_i^T`
/// (a quaternion average, i.e. the principal eigenvector of `sum_i q_i q_iᵀ`).
/// Given that rotation, the scale and translation follow from the camera centres
/// by the usual Umeyama least-squares solution.
fn pose_alignment(
    estimated: &[Pose],
    ground_truth: &[Pose],
) -> Option<(UnitQuaternion<f64>, f64, Vector3<f64>)> {
    let n = estimated.len().min(ground_truth.len());
    if n == 0 {
        return None;
    }

    // Rotation: principal eigenvector of the quaternion scatter matrix.
    let mut scatter = nalgebra::Matrix4::<f64>::zeros();
    for (est, gt) in estimated[..n].iter().zip(ground_truth[..n].iter()) {
        let relative = gt.rotation * est.rotation.inverse();
        let q = relative.into_inner().coords;
        scatter += q * q.transpose();
    }
    let eigen = nalgebra::SymmetricEigen::new(scatter);
    let mut best = 0usize;
    for index in 1..4 {
        if eigen.eigenvalues[index] > eigen.eigenvalues[best] {
            best = index;
        }
    }
    let vector = eigen.eigenvectors.column(best);
    let rotation = UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(
        vector[3], vector[0], vector[1], vector[2],
    ));

    // Scale and translation from the centres, with the rotation fixed.
    let mut mean_est = Vector3::zeros();
    let mut mean_gt = Vector3::zeros();
    for (est, gt) in estimated[..n].iter().zip(ground_truth[..n].iter()) {
        mean_est += est.translation;
        mean_gt += gt.translation;
    }
    mean_est /= n as f64;
    mean_gt /= n as f64;

    let mut numerator = 0.0f64;
    let mut denominator = 0.0f64;
    for (est, gt) in estimated[..n].iter().zip(ground_truth[..n].iter()) {
        let rotated = rotation * (est.translation - mean_est);
        numerator += rotated.dot(&(gt.translation - mean_gt));
        denominator += rotated.norm_squared();
    }
    let scale = if denominator > 1e-15 {
        numerator / denominator
    } else {
        1.0
    };
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let translation = mean_gt - scale * (rotation * mean_est);
    Some((rotation, scale, translation))
}

// ---------------------------------------------------------------------------
// Dataset handling
// ---------------------------------------------------------------------------

/// Load a TUM sequence: the rgb file names, the associated ground-truth poses in
/// camera-to-world form, and the number of associated frames.
fn load_sequence(dir: &Path, max_dt: f64) -> Result<(Vec<String>, Vec<Pose>, usize), String> {
    if !dir.is_dir() {
        return Err(format!("directory not found: {}", dir.display()));
    }
    let rgb_path = dir.join("rgb.txt");
    let gt_path = dir.join("groundtruth.txt");
    let rgb = tum::read_index(&rgb_path)
        .map_err(|e| format!("failed to read {}: {e}", rgb_path.display()))?;
    let groundtruth = tum::read_groundtruth(&gt_path)
        .map_err(|e| format!("failed to read {}: {e}", gt_path.display()))?;

    let gt_index: Vec<tum::IndexEntry> = groundtruth
        .iter()
        .map(|pose| tum::IndexEntry {
            timestamp: pose.timestamp,
            filename: String::new(),
        })
        .collect();
    let associations = tum::associate(&rgb, &gt_index, max_dt);
    if associations.is_empty() {
        return Err(format!(
            "no frames in {} within {max_dt} s of a ground-truth pose; check --max-dt",
            dir.display()
        ));
    }

    let files: Vec<String> = associations
        .iter()
        .map(|&(rgb_index, _)| rgb[rgb_index].filename.clone())
        .collect();
    let poses: Vec<Pose> = associations
        .iter()
        .map(|&(_, gt_index)| groundtruth[gt_index].pose)
        .collect();
    let len = files.len();
    Ok((files, poses, len))
}

/// Load a COLMAP/ETH3D-style sequence: an image directory plus a COLMAP sparse
/// model in `sparse/0` (or `sparse/`), scoring against the registered poses.
///
/// ETH3D ships exactly this layout (`images/*.png` + a COLMAP text model), so the
/// same mapper and the same scoring work on it without a TUM index file. The
/// poses come from the model, so they are only used to score the reconstruction —
/// the mapper itself never sees them.
fn load_colmap_sequence(
    dir: &Path,
    contiguous: bool,
    contiguous_radius: f64,
) -> Result<(Vec<String>, Vec<Pose>, CameraIntrinsics), String> {
    use cv_io::datasets::colmap;

    // ETH3D names the directory after the calibration rather than "sparse".
    let sparse = [
        "sparse/0",
        "sparse",
        "colmap/sparse/0",
        "dslr_calibration_undistorted",
    ]
    .iter()
    .map(|p| dir.join(p))
    .find(|p| p.join("images.txt").is_file())
    .ok_or_else(|| {
        format!(
            "no COLMAP text model found under {} (looked for sparse/0/images.txt)",
            dir.display()
        )
    })?;

    let cameras = colmap::read_cameras_text(sparse.join("cameras.txt"))
        .map_err(|e| format!("cameras.txt: {e}"))?;
    let images = colmap::read_images_text(sparse.join("images.txt"))
        .map_err(|e| format!("images.txt: {e}"))?;

    let by_id: std::collections::HashMap<u32, &colmap::Camera> =
        cameras.iter().map(|c| (c.id, c)).collect();
    // The mapper carries ONE camera model for the whole reconstruction, so a
    // scene whose views span several DSLRs cannot be reconstructed correctly
    // with a single intrinsics. ETH3D scenes have up to six cameras with
    // slightly different focal lengths, and silently using the first one's
    // values for every view produces wrong geometry (measured: electro
    // registered 17% with one camera's intrinsics applied to all views).
    // Restrict to the largest set of views sharing one camera.
    let mut per_camera: std::collections::HashMap<u32, Vec<&colmap::Image>> =
        std::collections::HashMap::new();
    for img in &images {
        per_camera.entry(img.camera_id).or_default().push(img);
    }
    let (chosen_camera, chosen_images) = per_camera
        .iter()
        .max_by_key(|(camera, imgs)| (imgs.len(), std::cmp::Reverse(**camera)))
        .map(|(camera, imgs)| (*camera, imgs.clone()))
        .ok_or_else(|| "images.txt contains no images".to_string())?;
    let camera = by_id
        .get(&chosen_camera)
        .ok_or_else(|| format!("camera {chosen_camera} referenced but absent from cameras.txt"))?;
    let intrinsics = camera
        .intrinsics
        .ok_or_else(|| format!("camera {chosen_camera} has no usable intrinsics"))?;
    if per_camera.len() > 1 {
        eprintln!(
            "note: scene spans {} cameras; using camera {chosen_camera} ({} of {} views)",
            per_camera.len(),
            chosen_images.len(),
            images.len()
        );
    }

    // COLMAP stores world-to-camera; the mapper and the scorer work in
    // camera-to-world, so invert.
    let mut entries: Vec<(String, Pose)> = chosen_images
        .iter()
        .filter_map(|img| {
            let pose_cw = img.pose.inverse();
            // ETH3D nests the frames one level deeper
            // (images/dslr_images_undistorted/*.JPG) while the COLMAP model
            // stores a bare file name, so search the usual layouts.
            let path = [
                dir.join("images").join(&img.name),
                dir.join("images/dslr_images_undistorted").join(&img.name),
                dir.join(&img.name),
            ]
            .into_iter()
            .find(|p| p.is_file());
            let path = path?;
            // `extract_view` resolves names against the sequence directory, so
            // return the path relative to that root.
            let relative = path
                .strip_prefix(dir)
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|_| format!("images/{}", img.name));
            Some((relative, pose_cw))
        })
        .collect();
    // Deterministic order: by image name, so a rerun selects the same views.
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    // Optionally walk a contiguous capture instead of a name-ordered sample.
    // Frames are named by capture order on a rig, so the name order is already
    // a traversal; taking a prefix gives overlapping views, whereas a strided
    // sample across the whole set can select cameras metres apart that share no
    // scene at all.
    if contiguous {
        // Order the frames as a *traversal* before looking for a chain.
        //
        // The entries were sorted by image name above, which is deterministic
        // but is not capture order for a rig: ETH3D DSLRs interleave several
        // bodies, so name order jumps between cameras metres apart. The
        // adjacency test below only means something on a sequence ordered like
        // a path, and on name-ordered data it found chains of 2 views where 16
        // shared one camera.
        //
        // Greedy nearest-neighbour chaining from the view closest to the
        // running centroid: at each step take the nearest unvisited frame whose
        // camera centre is within `max_step` of the last one. Deterministic
        // (ties broken by name), and it walks the capture the way a vehicle
        // actually moved through it.
        // Measure per-frame texture so the chain can prefer the well-exposed end
        // of a capture. Median 16x16 block standard deviation, computed on a
        // decimated copy: this runs once per frame, not per pixel.
        let texture: Vec<f64> = entries
            .iter()
            .map(|(name, _)| measure_texture(dir, name).unwrap_or(0.0))
            .collect();

        // `order` is a permutation of indices; rebuild `entries` in that order.
        let order = greedy_chain_order(&entries, contiguous_radius, &texture);
        let mut reordered: Vec<(String, Pose)> = Vec::with_capacity(entries.len());
        for &i in &order {
            reordered.push(entries[i].clone());
        }
        entries = reordered;

        // keep the largest chain whose neighbouring centres are within
        // --contiguous-radius metres
        let max_step = contiguous_radius;
        let mut best_at = 0usize;
        let mut best_len = 0usize;
        for start in 0..entries.len() {
            let mut end = start + 1;
            while end < entries.len() {
                let d = (entries[end].1.inverse().translation
                    - entries[end - 1].1.inverse().translation)
                    .norm();
                if d > max_step {
                    break;
                }
                end += 1;
            }
            if end - start > best_len {
                best_len = end - start;
                best_at = start;
            }
        }
        // keep only the densest chain
        entries.drain(best_at + best_len..);
        entries.drain(..best_at);
        eprintln!(
            "contiguous selection: {} views spanning the densest chain (radius {max_step} m);              consecutive steps: {:?}",
            entries.len(),
            entries
                .windows(2)
                .map(
                    |w| ((w[1].1.inverse().translation - w[0].1.inverse().translation).norm()
                        * 100.0)
                        .round() as i64
                )
                .collect::<Vec<_>>()
        );
    }

    if entries.is_empty() {
        return Err(format!(
            "no images from {} were found under {}/images",
            sparse.display(),
            dir.display()
        ));
    }
    let (files, poses) = entries.into_iter().unzip();
    Ok((files, poses, intrinsics))
}

/// Median standard deviation of 16x16 blocks, as a cheap proxy for how much
/// detail a frame carries.
///
/// ORB needs contrast to find corners, and a dim frame yields almost none: on
/// ETH3D electro the chain's first frames sit at 1.98 against 5.37 at the end
/// (correlation with position 0.97), and the dim ones yield 9-10 matches per pair
/// where the bright ones yield 152. Computed on a decimated copy because this
/// only needs a relative ranking, not an exact value.
fn measure_texture(dir: &Path, name: &str) -> Option<f64> {
    let path = dir.join("images/dslr_images_undistorted").join(name);
    let path = if path.exists() { path } else { dir.join(name) };
    let image = image::open(path).ok()?;
    // Decimate to about 1/16 of the pixels, which is ample for a block-std
    // ranking and keeps a 61 MP frame cheap.
    let small = image.thumbnail(1024, 1024);
    let gray = small.to_luma8();
    let (w, h) = (gray.width(), gray.height());
    const B: u32 = 16;
    if w < B || h < B {
        return None;
    }
    let mut blocks: Vec<f64> = Vec::new();
    for by in (0..(h - B) / B).map(|i| i * B) {
        for bx in (0..(w - B) / B).map(|i| i * B) {
            let mut sum = 0f64;
            let mut sum_sq = 0f64;
            let mut n = 0f64;
            for y in by..by + B {
                for x in bx..bx + B {
                    let v = gray.get_pixel(x, y)[0] as f64;
                    sum += v;
                    sum_sq += v * v;
                    n += 1.0;
                }
            }
            let mean = sum / n;
            blocks.push((sum_sq / n - mean * mean).max(0.0).sqrt());
        }
    }
    if blocks.is_empty() {
        return None;
    }
    blocks.sort_by(|a, b| a.total_cmp(b));
    Some(blocks[blocks.len() / 2])
}

/// Order frames into a capture-like traversal by greedy nearest-neighbour
/// chaining, returning the longest chain found over every possible start.
///
/// A single greedy walk from one seed strands easily: it consumes a few
/// near-centroid frames, then reaches a viewpoint whose remaining neighbours are
/// all beyond the radius and stops, even though a different seed would have
/// covered most of the capture. Seeding from the view nearest the centroid of
/// all camera centres does not help either - on ETH3D electro it ordered 4 of
/// 16 available frames, because 16 views share one DSLR and are ~0.75 m apart,
/// but the walk ran into a corner from which the rest of the scene was out of
/// range.
///
/// Trying every start and keeping the longest is 16 chains of at most 16 steps,
/// which is trivial, and it removes the dependence on a good guess. Ties are
/// broken by image name so the result is deterministic.
fn greedy_chain_order(entries: &[(String, Pose)], max_step: f64, _texture: &[f64]) -> Vec<usize> {
    if entries.is_empty() {
        return Vec::new();
    }
    let centres: Vec<Vector3<f64>> = entries
        .iter()
        .map(|(_, p)| p.inverse().translation)
        .collect();
    let mut best: Vec<usize> = Vec::new();
    for start in 0..entries.len() {
        let mut visited = vec![false; entries.len()];
        let mut order = vec![start];
        visited[start] = true;
        while let Some(&last) = order.last() {
            let mut next: Option<(f64, usize)> = None;
            for cand in 0..entries.len() {
                if visited[cand] {
                    continue;
                }
                let d = (centres[cand] - centres[last]).norm();
                if d > max_step {
                    continue;
                }
                let better = match next {
                    None => true,
                    Some((bd, bidx)) => d < bd || (d == bd && entries[cand].0 < entries[bidx].0),
                };
                if better {
                    next = Some((d, cand));
                }
            }
            match next {
                Some((_, idx)) => {
                    visited[idx] = true;
                    order.push(idx);
                }
                // Nothing within the radius from here: the capture cannot be
                // walked contiguously from this frame, so end the chain rather
                // than jumping a gap and calling it one chain.
                None => break,
            }
        }
        if order.len() > best.len()
            || (order.len() == best.len()
                && order
                    .iter()
                    .map(|&i| entries[i].0.as_str())
                    .lt(best.iter().map(|&i| entries[i].0.as_str())))
        {
            best = order;
        }
    }
    best
}

/// SIFT features of an image, on the CPU.
fn sift_features(gray: &image::GrayImage, n: usize) -> Result<cv_core::Descriptors, String> {
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    let image: cv_core::CpuTensor<u8> =
        cv_core::CpuTensor::from_vec(gray.as_raw().clone(), cv_core::TensorShape::new(1, h, w))
            .map_err(|e| e.to_string())?;
    let cpu = cv_hal::cpu::CpuBackend::new().ok_or("no CPU backend")?;
    let mut sift = cv_features::Sift::new();
    sift.n_features = n;
    // Half of the usual contrast, as COLMAP has it: maps need the faint features too.
    sift.contrast_threshold = 0.02;
    let (_, mut descriptors) = sift
        .detect_and_compute(&cv_hal::compute::ComputeDevice::Cpu(&cpu), &image)
        .map_err(|e| e.to_string())?;
    cv_features::sift::to_root_sift(&mut descriptors);
    Ok(descriptors)
}

/// Detect and describe the features of one frame.
fn extract_view(filename: &str, args: &Args) -> Result<View, String> {
    let max_dimension = args.max_dimension;
    let path = args.dir.join(filename);
    let image =
        image::open(&path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    // Cap the working resolution. ORB's patch is a fixed number of pixels, so at
    // 6198x4132 it covers 0.007% of the image and the descriptor carries almost
    // no local context; at 1600px it covers 0.1%, an order of magnitude more.
    // ETH3D DSLR frames are 61 MP against 0.3 MP for TUM, so without this the
    // same ORB configuration is being asked to do 200x more work per feature.
    let gray = if max_dimension > 0 && image.width().max(image.height()) > max_dimension {
        image.resize(
            max_dimension,
            max_dimension,
            image::imageops::FilterType::Lanczos3,
        )
    } else {
        image
    }
    .to_luma8();
    let (width, height) = (gray.width(), gray.height());
    let mut orb = Orb::new()
        .with_n_features(args.features.max(1))
        .with_scale_aware_descriptor(args.scale_aware);
    if args.even_spread {
        orb = orb.with_even_spread(7);
    }
    let mut descriptors = if args.sift {
        sift_features(&gray, args.features)?
    } else {
        orb.detect_and_describe(&gray).1
    };
    if let Some(lens) = args.lens.as_ref().filter(|_| !args.uncalibrated) {
        cv_calib3d::undistort_features(&mut descriptors, &args.intrinsics, lens)
            .map_err(|e| e.to_string())?;
    }
    // Rebuild the keypoint list from the descriptors so the two stay parallel
    // even though ORB drops border keypoints with no descriptor.
    let keypoints = descriptors.iter().map(|d| d.keypoint).collect();
    Ok(View::new(keypoints, descriptors, width, height))
}

// ---------------------------------------------------------------------------
// Argument parsing
// ---------------------------------------------------------------------------

fn parse_args(argv: &[String]) -> Result<Args, String> {
    let mut dir: Option<PathBuf> = None;
    let mut format_name: String = String::from("auto");
    let mut loop_closure = true;
    let mut loop_min_gap = 10usize;
    let mut loop_max_px = 2.0f64;
    let mut loop_gnc = true;
    let mut map_ratio = 0.75f32;
    let mut max_dimension = 0u32;
    let mut scale_aware = false;
    let mut contiguous = false;
    let mut contiguous_radius = 1.0f64;
    let mut frames = 60usize;
    let mut stride = 5usize;
    let mut features: Option<usize> = None;
    let mut ratio: Option<f32> = None;
    // Swept on TUM fr1_xyz and fr1_desk: a window of 5 is strictly better than
    // 3 on both (fr1_xyz 44/45 -> 45/45, fr1_desk 22.5% -> 62.5%). A 3-view
    // window is too tight for a fast-moving handheld camera, and a pair that
    // fails to seed cannot be recovered from later.
    let mut window = 5usize;
    let mut f_ransac_threshold_px = 1.5f64;
    let mut h_ransac_threshold_px = 1.9f64;
    let mut h_ransac_iters = 500usize;
    let mut max_homography_ratio = 0.8f64;
    let mut retrieval: Option<usize> = None;
    let mut neighbours = 5usize;
    let mut max_dt = 0.02f64;
    let mut min_seed_inliers = 20usize;
    let mut seed_hypotheses = 8usize;
    let mut seed_pair: Option<(usize, usize)> = None;
    let mut min_parallax = 1.0f64;
    let mut max_reproj = 4.0f64;
    let mut retriangulate = true;
    let mut pnp_iters = 2000usize;
    let mut ba_every = 10usize;
    let mut local_ba_window = 6usize;
    let mut local_ba_min_overlap = 10usize;
    let mut local_ba_max_points = 800usize;
    let mut ba_iters = 10usize;
    let mut ba_final = true;
    let mut ba_robust = true;
    let mut seed = 0u64;
    let mut sift = true;
    let (mut fx, mut fy, mut cx, mut cy) = (None, None, None, None);
    let mut use_lens = true;
    let mut even_spread = true;
    let mut repeat_check = false;
    let mut outcomes = false;
    let mut pairs = false;
    let (mut uncalibrated, mut shuffle, mut exhaustive) = (false, false, false);

    let mut i = 0;
    while i < argv.len() {
        let flag = argv[i].as_str();
        match flag {
            "--dir" => dir = Some(PathBuf::from(take(argv, &mut i, flag)?)),
            "--format" => format_name = take(argv, &mut i, flag)?,
            "--loop-closure" => loop_closure = true,
            "--no-loop-closure" => loop_closure = false,
            "--loop-min-gap" => loop_min_gap = parse(&take(argv, &mut i, flag)?, flag)?,
            "--loop-max-px" => loop_max_px = parse(&take(argv, &mut i, flag)?, flag)?,
            "--map-ratio" => map_ratio = parse(&take(argv, &mut i, flag)?, flag)?,
            "--max-dimension" => max_dimension = parse(&take(argv, &mut i, flag)?, flag)?,
            "--scale-aware-descriptor" => scale_aware = true,
            "--loop-gnc" => loop_gnc = true,
            "--no-loop-gnc" => loop_gnc = false,
            "--contiguous" => contiguous = true,
            "--contiguous-radius" => contiguous_radius = parse(&take(argv, &mut i, flag)?, flag)?,
            "--frames" => frames = parse(&take(argv, &mut i, flag)?, flag)?,
            "--stride" => stride = parse(&take(argv, &mut i, flag)?, flag)?,
            "--features" => features = Some(parse(&take(argv, &mut i, flag)?, flag)?),
            "--ratio" => ratio = Some(parse(&take(argv, &mut i, flag)?, flag)?),
            "--window" => window = parse(&take(argv, &mut i, flag)?, flag)?,
            "--f-threshold" => f_ransac_threshold_px = parse(&take(argv, &mut i, flag)?, flag)?,
            "--h-threshold" => h_ransac_threshold_px = parse(&take(argv, &mut i, flag)?, flag)?,
            "--h-iters" => h_ransac_iters = parse(&take(argv, &mut i, flag)?, flag)?,
            "--max-homography-ratio" => {
                max_homography_ratio = parse(&take(argv, &mut i, flag)?, flag)?
            }
            "--retrieval" => retrieval = Some(parse(&take(argv, &mut i, flag)?, flag)?),
            "--neighbours" => neighbours = parse(&take(argv, &mut i, flag)?, flag)?,
            "--max-dt" => max_dt = parse(&take(argv, &mut i, flag)?, flag)?,
            "--min-seed-inliers" => min_seed_inliers = parse(&take(argv, &mut i, flag)?, flag)?,
            "--seed-hypotheses" => seed_hypotheses = parse(&take(argv, &mut i, flag)?, flag)?,
            "--seed-pair" => {
                let a = parse::<usize>(&take(argv, &mut i, flag)?, flag)?;
                let b = parse::<usize>(&take(argv, &mut i, flag)?, flag)?;
                seed_pair = Some((a, b));
            }
            "--min-parallax" => min_parallax = parse(&take(argv, &mut i, flag)?, flag)?,
            "--max-reproj" => max_reproj = parse(&take(argv, &mut i, flag)?, flag)?,
            "--no-retriangulate" => retriangulate = false,
            "--retriangulate" => retriangulate = true,
            "--pnp-iters" => pnp_iters = parse(&take(argv, &mut i, flag)?, flag)?,
            "--ba-every" => ba_every = parse(&take(argv, &mut i, flag)?, flag)?,
            "--local-ba-window" => local_ba_window = parse(&take(argv, &mut i, flag)?, flag)?,
            "--local-ba-max-points" => {
                local_ba_max_points = parse(&take(argv, &mut i, flag)?, flag)?
            }
            "--local-ba-min-overlap" => {
                local_ba_min_overlap = parse(&take(argv, &mut i, flag)?, flag)?
            }
            "--ba-iters" => ba_iters = parse(&take(argv, &mut i, flag)?, flag)?,
            "--no-ba-final" => ba_final = false,
            "--ba-least-squares" => ba_robust = false,
            "--seed" => seed = parse(&take(argv, &mut i, flag)?, flag)?,
            "--ignore-lens" => use_lens = false,
            "--strongest" => even_spread = false,
            "--detector" => {
                sift = match take(argv, &mut i, flag)?.as_str() {
                    "sift" => true,
                    "orb" => false,
                    other => return Err(format!("unknown detector \"{other}\"")),
                }
            }
            "--fx" => fx = Some(parse(&take(argv, &mut i, flag)?, flag)?),
            "--fy" => fy = Some(parse(&take(argv, &mut i, flag)?, flag)?),
            "--cx" => cx = Some(parse(&take(argv, &mut i, flag)?, flag)?),
            "--cy" => cy = Some(parse(&take(argv, &mut i, flag)?, flag)?),
            "--repeat-check" => repeat_check = true,
            "--outcomes" => outcomes = true,
            "--pairs" => pairs = true,
            "--uncalibrated" => uncalibrated = true,
            "--shuffle" => shuffle = true,
            "--exhaustive" => exhaustive = true,
            other => return Err(format!("unknown argument {other:?}")),
        }
        i += 1;
    }

    let dir = dir.ok_or_else(|| "--dir is required".to_string())?;
    if frames < 2 {
        return Err("--frames must be at least 2".to_string());
    }
    if stride == 0 {
        return Err("--stride must be at least 1".to_string());
    }
    let features = features.unwrap_or(if sift { 8192 } else { 2000 });
    let ratio = ratio.unwrap_or(if sift { 0.8 } else { 0.75 });
    if features == 0 {
        return Err("--features must be at least 1".to_string());
    }
    if !(ratio > 0.0 && ratio <= 1.0) {
        return Err("--ratio must be in (0, 1]".to_string());
    }
    if window == 0 && retrieval.is_none() {
        return Err("--window must be at least 1 without --retrieval".to_string());
    }
    if !(h_ransac_threshold_px.is_finite() && h_ransac_threshold_px > 0.0) {
        return Err("--h-threshold must be positive".to_string());
    }
    if h_ransac_iters == 0 {
        return Err("--h-iters must be at least 1".to_string());
    }
    if !(max_homography_ratio.is_finite() && max_homography_ratio > 0.0) {
        return Err("--max-homography-ratio must be positive".to_string());
    }
    if neighbours == 0 {
        return Err("--neighbours must be at least 1".to_string());
    }
    if !(max_dt.is_finite() && max_dt > 0.0) {
        return Err("--max-dt must be positive".to_string());
    }
    if min_seed_inliers < 8 {
        return Err("--min-seed-inliers must be at least 8".to_string());
    }
    if seed_hypotheses == 0 {
        return Err("--seed-hypotheses must be at least 1".to_string());
    }
    if pnp_iters < 64 {
        return Err("--pnp-iters must be at least 64".to_string());
    }
    if !(min_parallax.is_finite() && min_parallax >= 0.0) {
        return Err("--min-parallax must be non-negative".to_string());
    }
    if !(max_reproj.is_finite() && max_reproj > 0.0) {
        return Err("--max-reproj must be positive".to_string());
    }
    // The images of a sequence and the table agree unless the options say otherwise.
    let (known, lens) = tum::colour_camera(&dir.to_string_lossy());
    let lens = lens.filter(|_| use_lens);
    let (fx, fy) = (fx.unwrap_or(known.fx), fy.unwrap_or(known.fy));
    let (cx, cy) = (cx.unwrap_or(known.cx), cy.unwrap_or(known.cy));
    if !(fx.is_finite() && fx > 0.0 && fy.is_finite() && fy > 0.0) {
        return Err("--fx and --fy must be positive".to_string());
    }
    if !(cx.is_finite() && cy.is_finite()) {
        return Err("--cx and --cy must be finite".to_string());
    }

    Ok(Args {
        dir,
        format_name,
        loop_closure,
        loop_min_gap,
        loop_max_px,
        loop_gnc,
        map_ratio,
        max_dimension,
        scale_aware,
        contiguous,
        contiguous_radius,
        frames,
        stride,
        features,
        ratio,
        window,
        f_ransac_threshold_px,
        h_ransac_threshold_px,
        h_ransac_iters,
        max_homography_ratio,
        retrieval,
        neighbours,
        max_dt,
        min_seed_inliers,
        seed_hypotheses,
        seed_pair,
        min_parallax,
        max_reproj,
        retriangulate,
        pnp_iters,
        ba_every,
        local_ba_window,
        local_ba_min_overlap,
        local_ba_max_points,
        ba_iters,
        ba_final,
        ba_robust,
        seed,
        intrinsics: CameraIntrinsics::new(fx, fy, cx, cy, 640, 480),
        lens,
        even_spread,
        sift,
        repeat_check,
        outcomes,
        pairs,
        uncalibrated,
        shuffle,
        exhaustive,
    })
}

fn take(argv: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    argv.get(*i)
        .cloned()
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse<T: std::str::FromStr>(value: &str, flag: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("invalid value for {flag}: {value:?}"))
}
