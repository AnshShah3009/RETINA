#![forbid(unsafe_code)]
//! End-to-end tests for the `cv-bench` binary.
//!
//! Each test writes small input files into a self-cleaning temporary directory,
//! runs the compiled binary with [`std::process::Command`] and asserts on a few
//! key output lines (never the whole transcript) plus the exit code.

use nalgebra::{UnitQuaternion, Vector3};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// A unique temporary directory that removes itself on drop (std-only, so the
/// crate takes on no extra dependency).
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("cv_cli_{tag}_{}_{seq}_{nanos}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn write(&self, name: &str, contents: &str) -> PathBuf {
        let path = self.path.join(name);
        std::fs::write(&path, contents).expect("write temp file");
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_cv-bench"))
        .args(args)
        .output()
        .expect("run cv-bench")
}

fn stdout_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Extract the numeric value printed on the line that starts with `label`.
fn value_after(output: &str, label: &str) -> f64 {
    for line in output.lines() {
        let line = line.trim_start();
        if let Some(rest) = line.strip_prefix(label) {
            let rest = rest.trim_start_matches(|c: char| c == ':' || c.is_whitespace());
            if let Some(token) = rest.split_whitespace().next()
                && let Ok(value) = token.parse::<f64>()
            {
                return value;
            }
        }
    }
    panic!("no '{label}' value found in output:\n{output}");
}

fn path_str(path: &Path) -> &str {
    path.to_str().expect("utf-8 path")
}

#[test]
fn trajectory_se3_transformed_tum_reports_near_zero_ate() {
    let dir = TempDir::new("traj");

    let ground_truth_points = [
        (0.0_f64, 0.0_f64, 0.0_f64),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
    ];
    // A known rigid SE(3) transform the estimate is generated with.
    let rotation = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), 0.7);
    let translation = Vector3::new(1.0, -2.0, 3.0);

    let mut ground_truth = String::from("# timestamp tx ty tz qx qy qz qw\n");
    let mut estimate = String::from("# timestamp tx ty tz qx qy qz qw\n");
    for (index, (x, y, z)) in ground_truth_points.iter().enumerate() {
        let timestamp = 1.0 + index as f64 * 0.1;
        ground_truth.push_str(&format!("{timestamp:.6} {x:.6} {y:.6} {z:.6} 0 0 0 1\n"));

        let point = rotation * Vector3::new(*x, *y, *z) + translation;
        estimate.push_str(&format!(
            "{timestamp:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6}\n",
            point.x, point.y, point.z, rotation.i, rotation.j, rotation.k, rotation.w
        ));
    }

    let ground_truth_path = dir.write("groundtruth.txt", &ground_truth);
    let estimate_path = dir.write("estimate.txt", &estimate);

    let output = run(&[
        "trajectory",
        "--estimate",
        path_str(&estimate_path),
        "--ground-truth",
        path_str(&ground_truth_path),
        "--format",
        "tum",
        "--align",
        "se3",
    ]);

    assert!(output.status.success(), "stderr: {}", stderr_of(&output));
    let stdout = stdout_of(&output);
    assert!(
        value_after(&stdout, "ATE rmse") < 1e-6,
        "SE(3)-aligned ATE should be ~0:\n{stdout}"
    );
    assert!(value_after(&stdout, "ATE max") < 1e-6, "{stdout}");
    assert_eq!(value_after(&stdout, "paired poses"), 5.0, "{stdout}");
}

#[test]
fn trajectory_default_alignment_matches_explicit_se3() {
    let dir = TempDir::new("traj_default");
    let ground_truth = "0.0 0.0 0.0 0.0 0 0 0 1\n0.1 1.0 0.0 0.0 0 0 0 1\n";
    let estimate = "0.0 5.0 6.0 -7.0 0 0 0 1\n0.1 6.0 6.0 -7.0 0 0 0 1\n";
    let ground_truth_path = dir.write("gt.txt", ground_truth);
    let estimate_path = dir.write("est.txt", estimate);

    let output = run(&[
        "trajectory",
        "--estimate",
        path_str(&estimate_path),
        "--ground-truth",
        path_str(&ground_truth_path),
        "--format",
        "tum",
    ]);

    assert!(output.status.success(), "stderr: {}", stderr_of(&output));
    let stdout = stdout_of(&output);
    // Default alignment is SE(3); a pure translation between the two is removed.
    assert!(value_after(&stdout, "ATE rmse") < 1e-6, "{stdout}");
    assert!(
        stdout.contains("alignment:          se3"),
        "default alignment should be se3:\n{stdout}"
    );
}

#[test]
fn model_reports_known_registration_rate_and_points() {
    let dir = TempDir::new("model");
    let cameras = dir.write(
        "cameras.txt",
        concat!(
            "# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n",
            "1 PINHOLE 640 480 500.0 500.0 320.0 240.0\n",
        ),
    );
    // Three images: 1 sees both points and 3 sees one, 2 is not registered. The
    // second feature of image 3 has no 3D point, so it is not an observation.
    let images = dir.write(
        "images.txt",
        concat!(
            "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n",
            "1 1 0 0 0 0 0 0 1 image1.jpg\n",
            "10.0 20.0 1 30.0 40.0 2\n",
            "2 1 0 0 0 1 0 0 1 image2.jpg\n",
            "\n",
            "3 1 0 0 0 2 0 0 1 image3.jpg\n",
            "50.0 60.0 1 70.0 80.0 -1\n",
        ),
    );
    // Two points: track lengths 2 and 0, errors 0.5 and 1.25.
    let points = dir.write(
        "points3D.txt",
        concat!(
            "# POINT3D_ID X Y Z R G B ERROR TRACK[]\n",
            "1 0.5 -1.5 2.5 255 128 0 0.5 1 0 2 3\n",
            "2 -1.0 0.0 1.0 0 255 0 1.25\n",
        ),
    );

    let output = run(&[
        "model",
        "--images",
        path_str(&images),
        "--points3d",
        path_str(&points),
        "--cameras",
        path_str(&cameras),
    ]);

    assert!(output.status.success(), "stderr: {}", stderr_of(&output));
    let stdout = stdout_of(&output);

    assert_eq!(value_after(&stdout, "cameras"), 1.0, "{stdout}");
    assert_eq!(value_after(&stdout, "images"), 3.0, "{stdout}");
    assert_eq!(value_after(&stdout, "registered images"), 2.0, "{stdout}");
    assert!(
        (value_after(&stdout, "registration rate") - 2.0 / 3.0).abs() < 1e-6,
        "{stdout}"
    );
    assert_eq!(value_after(&stdout, "total observations"), 3.0, "{stdout}");
    assert!(
        (value_after(&stdout, "mean observations per registered image") - 1.5).abs() < 1e-9,
        "{stdout}"
    );
    assert_eq!(value_after(&stdout, "points3D"), 2.0, "{stdout}");
    assert!(
        (value_after(&stdout, "mean track length") - 1.0).abs() < 1e-9,
        "{stdout}"
    );
    assert!(
        (value_after(&stdout, "mean reprojection error") - 0.875).abs() < 1e-9,
        "{stdout}"
    );
}

/// COLMAP counts a feature as an observation only if it has a 3D point, so the
/// observations equal the points times their mean track length. Most features
/// of a real model have none, and an image with only such features is not
/// registered.
#[test]
fn model_counts_only_features_with_a_point() {
    let dir = TempDir::new("model_untriangulated");
    let images = dir.write(
        "images.txt",
        concat!(
            "1 1 0 0 0 0 0 0 1 a.jpg\n",
            "1 1 1 2 2 -1 3 3 -1 4 4 -1\n",
            "2 1 0 0 0 0 0 0 1 b.jpg\n",
            "1 1 1 2 2 -1\n",
            "3 1 0 0 0 0 0 0 1 c.jpg\n",
            "1 1 -1 2 2 -1\n",
        ),
    );
    let points = dir.write("points3D.txt", "1 0 0 5 255 255 255 0.5 1 0 2 0\n");
    let output = run(&[
        "model",
        "--images",
        path_str(&images),
        "--points3d",
        path_str(&points),
    ]);
    assert!(output.status.success(), "stderr: {}", stderr_of(&output));
    let stdout = stdout_of(&output);
    let value = |name| value_after(&stdout, name);
    assert_eq!(value("registered images"), 2.0, "{stdout}");
    assert_eq!(value("total observations"), 2.0, "{stdout}");
    assert_eq!(value("mean observations per registered image"), 1.0);
    assert_eq!(value("points3D") * value("mean track length"), 2.0);
}

/// Every bad argument is an error message; one that is not Unicode panicked.
#[cfg(unix)]
#[test]
fn an_argument_that_is_not_unicode_is_an_error() {
    use std::os::unix::ffi::OsStrExt;
    let output = Command::new(env!("CARGO_BIN_EXE_cv-bench"))
        .args(["model", "--images"])
        .arg(std::ffi::OsStr::from_bytes(b"im\xffages.txt"))
        .output()
        .expect("run cv-bench");
    assert_eq!(output.status.code(), Some(1));
    let stderr = stderr_of(&output);
    assert!(stderr.contains("not valid Unicode"), "{stderr}");
    assert!(!stderr.contains("panicked"), "{stderr}");
}

#[test]
fn model_without_optional_files_still_reports() {
    let dir = TempDir::new("model_min");
    let images = dir.write(
        "images.txt",
        concat!("1 1 0 0 0 0 0 0 1 image1.jpg\n", "10.0 20.0 1\n",),
    );

    let output = run(&["model", "--images", path_str(&images)]);
    assert!(output.status.success(), "stderr: {}", stderr_of(&output));
    let stdout = stdout_of(&output);
    assert_eq!(value_after(&stdout, "registration rate"), 1.0, "{stdout}");
    assert!(
        !stdout.contains("points3D"),
        "no points3D line expected:\n{stdout}"
    );
}

#[test]
fn retrieval_matches_hand_computed_metrics() {
    let dir = TempDir::new("retrieval");
    let predictions = dir.write("predictions.txt", "0,1,2\n3,4,5\n6,7,8\n");
    let ground_truth = dir.write("ground_truth.txt", "0,1\n4\n\n");

    let output = run(&[
        "retrieval",
        "--predictions",
        path_str(&predictions),
        "--ground-truth",
        path_str(&ground_truth),
        "--k",
        "2",
    ]);

    assert!(output.status.success(), "stderr: {}", stderr_of(&output));
    let stdout = stdout_of(&output);
    assert!(
        (value_after(&stdout, "recall@2") - 1.0).abs() < 1e-9,
        "{stdout}"
    );
    assert!(
        (value_after(&stdout, "precision@2") - 0.5).abs() < 1e-9,
        "{stdout}"
    );
    assert!(
        (value_after(&stdout, "mAP") - 0.75).abs() < 1e-9,
        "{stdout}"
    );
}

#[test]
fn missing_input_file_exits_nonzero_with_clear_message() {
    let output = run(&[
        "trajectory",
        "--estimate",
        "/definitely/not/here/estimate.txt",
        "--ground-truth",
        "/definitely/not/here/groundtruth.txt",
        "--format",
        "tum",
    ]);

    assert!(!output.status.success(), "expected failure");
    assert!(output.stdout.is_empty(), "no report on failure");
    let stderr = stderr_of(&output);
    assert!(stderr.contains("error"), "stderr: {stderr}");
}

/// A zero RPE gap is not a measurement, so it is refused rather than reported.
///
/// `cv_eval::Trajectory::rpe` documents `delta_frames == 0` as "no measurement"
/// (every pose compared with itself), so the report contained
/// `RPE translation rmse (delta=0): NaN m` and the process still exited 0 - a
/// metric-shaped hole in an otherwise successful report, produced by one
/// keystroke of difference from `--rpe-delta 1`.
#[test]
fn a_zero_rpe_delta_is_refused_and_a_one_is_still_accepted() {
    let dir = TempDir::new("rpe_zero");
    let estimate = dir.write(
        "est.txt",
        "0.0 5.0 6.0 -7.0 0 0 0 1\n0.1 6.0 6.0 -7.0 0 0 0 1\n0.2 7.0 6.0 -7.0 0 0 0 1\n",
    );
    let ground_truth = dir.write(
        "gt.txt",
        "0.0 0.0 0.0 0.0 0 0 0 1\n0.1 1.0 0.0 0.0 0 0 0 1\n0.2 2.0 0.0 0.0 0 0 0 1\n",
    );
    let base = |delta: &str| {
        run(&[
            "trajectory",
            "--estimate",
            path_str(&estimate),
            "--ground-truth",
            path_str(&ground_truth),
            "--format",
            "tum",
            "--rpe-delta",
            delta,
        ])
    };

    let output = base("0");
    assert!(
        !output.status.success(),
        "a zero frame gap measures nothing and must not exit 0:\n{}",
        stdout_of(&output)
    );
    assert!(stdout_of(&output).is_empty(), "no report on failure");
    let stderr = stderr_of(&output);
    assert!(stderr.contains("--rpe-delta"), "stderr: {stderr}");

    // Control: the well-formed neighbouring value still produces a report, and
    // the report's RPE is the number for the gap that was asked for.
    let output = base("1");
    assert!(output.status.success(), "stderr: {}", stderr_of(&output));
    let stdout = stdout_of(&output);
    assert!(stdout.contains("delta=1"), "{stdout}");
    assert!(
        !stdout.contains("NaN"),
        "RPE of a valid gap is not NaN:\n{stdout}"
    );
}

/// A negative association tolerance is refused by name.
///
/// `tum::associate` rejects a negative `max_dt` outright and returns no match,
/// so the run used to fail with "no TUM poses could be associated within
/// --max-dt = -1 s (estimate has 3 poses, ground truth has 3)" - a message about
/// the *data*, for a flag value that could never have matched anything.
#[test]
fn a_negative_max_dt_is_refused_by_name() {
    let dir = TempDir::new("neg_max_dt");
    let trajectory = "0.0 0.0 0.0 0.0 0 0 0 1\n0.1 1.0 0.0 0.0 0 0 0 1\n";
    let estimate = dir.write("est.txt", trajectory);
    let ground_truth = dir.write("gt.txt", trajectory);

    let output = run(&[
        "trajectory",
        "--estimate",
        path_str(&estimate),
        "--ground-truth",
        path_str(&ground_truth),
        "--format",
        "tum",
        "--max-dt",
        "-1",
    ]);
    assert!(!output.status.success(), "a negative tolerance must fail");
    let stderr = stderr_of(&output);
    assert!(
        stderr.contains("--max-dt") && stderr.contains("negative"),
        "the failure must name the flag and the reason, not the data: {stderr}"
    );

    // Control: the same file with a positive tolerance succeeds.
    let output = run(&[
        "trajectory",
        "--estimate",
        path_str(&estimate),
        "--ground-truth",
        path_str(&ground_truth),
        "--format",
        "tum",
        "--max-dt",
        "0.05",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr_of(&output));
}

#[test]
fn unknown_flag_exits_nonzero_with_clear_message() {
    let output = run(&[
        "retrieval",
        "--predictions",
        "p",
        "--ground-truth",
        "g",
        "--bogus",
        "x",
    ]);

    assert!(!output.status.success(), "expected failure");
    let stderr = stderr_of(&output);
    assert!(stderr.contains("--bogus"), "stderr: {stderr}");
}

#[test]
fn unknown_subcommand_exits_nonzero() {
    let output = run(&["frobnicate"]);
    assert!(!output.status.success());
    assert!(stderr_of(&output).contains("unknown subcommand"));
}

#[test]
fn help_and_no_arguments_print_usage() {
    for argv in [Vec::<&str>::new(), vec!["help"]] {
        let output = run(&argv);
        assert!(output.status.success(), "stderr: {}", stderr_of(&output));
        let stdout = stdout_of(&output);
        for expected in ["trajectory", "model", "retrieval", "--max-dt", "--k"] {
            assert!(
                stdout.contains(expected),
                "usage should mention '{expected}':\n{stdout}"
            );
        }
    }
}

/// An RPE gap that leaves no pair to compare is refused, not reported as NaN.
///
/// `Trajectory::rpe` needs one pair of poses `delta` apart, so a run whose
/// associated trajectory is no longer than the gap has nothing to measure and
/// every RPE statistic is `NaN`. That is the same "metric-shaped hole in a
/// successful report" that `--rpe-delta 0` was refused for, and it is reachable
/// with the *default* flags from a two-line input: a single pose on each side
/// pairs fine (so the run gets past association), ATE is computed, and the
/// report printed `RPE translation rmse (delta=1): NaN m` while exiting 0.
/// A truncation to one associated pose, or a `--rpe-delta` larger than the
/// sequence, reproduces it too.
#[test]
fn an_rpe_gap_with_no_pair_to_compare_is_refused() {
    let dir = TempDir::new("rpe_no_pair");
    let one = dir.write("one.txt", "1.0 0.0 0.0 0.0 0 0 0 1\n");
    let one_copy = dir.write("one_gt.txt", "1.0 0.0 0.0 0.0 0 0 0 1\n");

    // Default `--rpe-delta 1` against a single associated pose: no pair exists.
    let output = run(&[
        "trajectory",
        "--estimate",
        path_str(&one),
        "--ground-truth",
        path_str(&one_copy),
        "--format",
        "tum",
    ]);
    assert!(
        !output.status.success(),
        "a gap with no pair to compare must not exit 0:\n{}",
        stdout_of(&output)
    );
    assert!(stdout_of(&output).is_empty(), "no report on failure");
    let stderr = stderr_of(&output);
    assert!(
        stderr.contains("--rpe-delta"),
        "the failure must name the flag that was out of range: {stderr}"
    );

    // A gap larger than the sequence is the same defect by a different route.
    let three = dir.write(
        "three.txt",
        "0.0 0.0 0.0 0.0 0 0 0 1\n0.1 1.0 0.0 0.0 0 0 0 1\n0.2 2.0 0.0 0.0 0 0 0 1\n",
    );
    let three_copy = dir.write(
        "three_gt.txt",
        "0.0 0.0 0.0 0.0 0 0 0 1\n0.1 1.0 0.0 0.0 0 0 0 1\n0.2 2.0 0.0 0.0 0 0 0 1\n",
    );
    let output = run(&[
        "trajectory",
        "--estimate",
        path_str(&three),
        "--ground-truth",
        path_str(&three_copy),
        "--format",
        "tum",
        "--rpe-delta",
        "3",
    ]);
    assert!(
        !output.status.success(),
        "a gap past the last pose must not exit 0:\n{}",
        stdout_of(&output)
    );
    assert!(stderr_of(&output).contains("--rpe-delta"), "{:?}", output);

    // Control: a gap that does leave a pair reports a real number, not NaN.
    let output = run(&[
        "trajectory",
        "--estimate",
        path_str(&three),
        "--ground-truth",
        path_str(&three_copy),
        "--format",
        "tum",
        "--rpe-delta",
        "2",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr_of(&output));
    let stdout = stdout_of(&output);
    assert!(stdout.contains("delta=2"), "{stdout}");
    assert!(
        !stdout.contains("NaN"),
        "RPE with a pair is real:\n{stdout}"
    );
}

/// EuRoC poses are associated by timestamp, not by index. Ground truth is
/// 200 Hz and estimates are usually 20 Hz; index pairing compared estimate
/// pose k with the ground truth 5 ms * k later, so two identical x = t
/// trajectories reported ATE 0.5 m.
#[test]
fn euroc_pairs_by_timestamp_across_sampling_rates() {
    let dir = TempDir::new("euroc");
    let row = |t_ns: i64| {
        let x = t_ns as f64 * 1e-9;
        format!("{t_ns},{x:.9},0,0,1,0,0,0,0,0,0,0,0,0,0,0,0\n")
    };
    let header =
        "#timestamp,p_x,p_y,p_z,q_w,q_x,q_y,q_z,v_x,v_y,v_z,b_w_x,b_w_y,b_w_z,b_a_x,b_a_y,b_a_z\n";
    let mut gt = String::from(header);
    for k in 0..200 {
        gt.push_str(&row(k * 5_000_000)); // 200 Hz over 1 s
    }
    let mut est = String::from(header);
    for k in 0..20 {
        est.push_str(&row(k * 50_000_000)); // 20 Hz
    }
    let gt_path = dir.write("gt.csv", &gt);
    let est_path = dir.write("est.csv", &est);

    let output = run(&[
        "trajectory",
        "--estimate",
        path_str(&est_path),
        "--ground-truth",
        path_str(&gt_path),
        "--format",
        "euroc",
        "--align",
        "none",
    ]);
    let out = stdout_of(&output);
    assert!(output.status.success(), "{}\n{}", out, stderr_of(&output));
    let ate = value_after(&out, "ATE rmse");
    assert!(ate < 1e-6, "ATE {ate} for identical trajectories\n{out}");
}
