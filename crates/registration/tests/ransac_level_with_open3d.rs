//! RANSAC on feature matches against Open3D 0.20, over seven seeds on the same
//! scenes. See `fixtures/generate_open3d_references.py`.

mod scenes;

use cv_core::{Error, PointCloud};
use cv_registration::{
    FPFHFeature, GlobalRegistrationResult, RansacRegistrationOption, compute_fpfh_features,
    registration::evaluate_registration, registration_ransac,
};
use nalgebra::Matrix4;
use scenes::{distance, errors, references, scene};

const REFERENCES: &str = include_str!("fixtures/ransac_open3d.txt");
const SEEDS: std::ops::Range<u64> = 0..7;

struct Problem {
    source: PointCloud,
    target: PointCloud,
    features: [Vec<FPFHFeature>; 2],
    truth: Matrix4<f64>,
    option: RansacRegistrationOption,
}

impl Problem {
    fn new(name: &str, count: usize) -> Self {
        let (source, target, truth) = scene(name, count);
        let gap = distance(count);
        Self {
            features: [&source, &target].map(|c| compute_fpfh_features(c, gap / 0.3).unwrap()),
            source,
            target,
            truth,
            option: RansacRegistrationOption {
                max_correspondence_distance: gap,
                ..Default::default()
            },
        }
    }

    fn run(&self, seed: u64) -> cv_core::Result<GlobalRegistrationResult> {
        self.run_with(&RansacRegistrationOption {
            seed,
            ..self.option.clone()
        })
    }

    fn run_with(
        &self,
        option: &RansacRegistrationOption,
    ) -> cv_core::Result<GlobalRegistrationResult> {
        let [from, to] = &self.features;
        registration_ransac(&self.source, &self.target, from, to, option)
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Open3D's row for a scene: medians of the fitness, the RMSE, degrees and
/// metres from the true motion, and the lowest fitness.
fn open3d(name: &str, count: usize) -> [f64; 5] {
    let count = count.to_string();
    let row = references(REFERENCES)
        .find(|row| row[0] == name && row[1] == count)
        .unwrap();
    std::array::from_fn(|i| row[2 + i].parse().unwrap())
}

fn level_with_open3d(count: usize) {
    for name in ["full", "partial", "noise", "outliers", "flat", "turned"] {
        let want = open3d(name, count);
        let problem = Problem::new(name, count);
        let mut rows: [Vec<f64>; 4] = Default::default();
        for seed in SEEDS {
            let found = problem.run(seed).unwrap();
            let distance = problem.option.max_correspondence_distance;
            let measured = evaluate_registration(
                &problem.source,
                &problem.target,
                &found.transformation,
                distance,
            );
            assert_eq!(found.fitness, measured.0, "{name} seed {seed}");
            assert!((found.inlier_rmse - measured.1).abs() < 1e-6 * distance);

            let (degrees, metres) = errors(&found.transformation, &problem.truth);
            let row = [
                found.fitness.into(),
                found.inlier_rmse.into(),
                degrees,
                metres,
            ];
            for (column, value) in rows.iter_mut().zip(row) {
                column.push(value);
            }
        }
        let lowest = rows[0].iter().copied().fold(f64::INFINITY, f64::min);
        let [fitness, rmse, degrees, metres] = rows.map(median);
        // Open3D's poses are a little off, and can then have a few pairs more
        // than the true motion: 0.6215 for "partial" at 3000 points.
        assert!(fitness >= want[0] - 0.015, "{name}: fitness {fitness}");
        assert!(rmse <= want[1], "{name}: RMSE {rmse}");
        assert!(degrees <= want[2], "{name}: {degrees} degrees");
        assert!(metres <= want[3], "{name}: {metres} m");
        // No unlucky seeds.
        assert!(lowest >= want[4], "{name}: lowest fitness {lowest}");
    }
}

#[test]
fn as_good_as_open3d_with_3000_points() {
    level_with_open3d(3000);
}

/// Only the 1000 matches with the closest features used to be tried. Most of
/// them lie on the planes, and at this size 1 to 6 of them were right.
#[test]
fn as_good_as_open3d_with_12000_points() {
    level_with_open3d(12000);
}

#[test]
fn clouds_that_share_nothing_are_no_success() {
    for count in [3000, 12000] {
        let different = Problem::new("none", count);
        let halves = Problem::new("halves", count);
        for seed in SEEDS {
            match different.run(seed) {
                Err(Error::RuntimeError(_)) => {}
                other => panic!("two different objects gave {other:?}"),
            }
            // The floors fit each other wherever they lie, in Open3D too, so
            // some of the points find a neighbour.
            let fitness = f64::from(halves.run(seed).unwrap().fitness);
            assert!(fitness < open3d("halves", count)[0] + 0.1, "{fitness}");
        }
    }
}

#[test]
fn a_seed_decides_the_result_and_the_threads_do_not() {
    // Nothing is right here, so the seeds end at different poses.
    let problem = Problem::new("halves", 3000);
    let with = |threads: usize, seed| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        let found = pool.build().unwrap().install(|| problem.run(seed).unwrap());
        (
            found.transformation.map(f32::to_bits),
            found.fitness.to_bits(),
            found.inlier_rmse.to_bits(),
            found.correspondences,
        )
    };
    let mut poses = Vec::new();
    for seed in SEEDS {
        let one = with(1, seed);
        assert_eq!(one, with(1, seed));
        assert_eq!(one, with(3, seed));
        assert_eq!(one, with(16, seed));
        if !poses.contains(&one.0) {
            poses.push(one.0);
        }
    }
    assert!(poses.len() > 1, "the seed changes nothing");
}

#[test]
fn every_option_counts() {
    let problem = Problem::new("full", 1000);
    let run = |change: fn(&mut RansacRegistrationOption)| {
        let mut option = problem.option.clone();
        change(&mut option);
        problem.run_with(&option)
    };
    let right = |found: cv_core::Result<GlobalRegistrationResult>| {
        let found = found.unwrap();
        let (degrees, _) = errors(&found.transformation, &problem.truth);
        assert!(found.fitness > 0.95 && degrees < 5.0, "{found:?}");
        found
    };
    let default = right(run(|_| ()));
    let all = right(run(|o| o.mutual_filter = false));
    assert!(all.correspondences.len() > default.correspondences.len());
    // Without an early stop and without the length check.
    right(run(|o| (o.confidence, o.max_iterations) = (1.0, 3000)));
    right(run(|o| o.edge_length_similarity = 0.0));
    right(run(|o| o.sample_size = 4));
    // No hypothesis, and none that keeps all lengths exactly.
    for found in [
        run(|o| o.max_iterations = 0),
        run(|o| o.edge_length_similarity = 1.0),
    ] {
        assert!(matches!(found, Err(Error::RuntimeError(_))), "{found:?}");
    }
}

#[test]
fn bad_input_is_an_error() {
    let problem = Problem::new("full", 1000);
    for change in [
        (|o| o.max_correspondence_distance = 0.0) as fn(&mut RansacRegistrationOption),
        |o| o.max_correspondence_distance = f32::NAN,
        |o| o.confidence = 1.5,
        |o| o.confidence = f64::NAN,
        |o| o.edge_length_similarity = -0.1,
    ] {
        let mut option = problem.option.clone();
        change(&mut option);
        let found = problem.run_with(&option);
        assert!(matches!(found, Err(Error::InvalidInput(_))), "{option:?}");
    }
    let [from, to] = &problem.features;
    let run =
        |source, target, from, to| registration_ransac(source, target, from, to, &problem.option);
    let (source, target) = (&problem.source, &problem.target);
    let found = run(source, target, &from[1..], to);
    assert!(matches!(found, Err(Error::InvalidInput(_))));
    let empty = PointCloud::new(Vec::new());
    for found in [run(&empty, target, &[], to), run(source, &empty, from, &[])] {
        assert!(matches!(found, Err(Error::RuntimeError(_))));
    }
}

/// Points and features that are not finite match nothing.
#[test]
fn points_that_are_not_finite_are_left_out() {
    let mut problem = Problem::new("full", 1000);
    for i in (0..problem.source.points.len()).step_by(20) {
        problem.source.points[i].x = f32::NAN;
        problem.target.points[i].y = f32::INFINITY;
        problem.features[0][i + 1].histogram[3] = f32::NAN;
    }
    let found = problem.run(0).unwrap();
    let (degrees, _) = errors(&found.transformation, &problem.truth);
    assert!(found.fitness > 0.9 && degrees < 5.0, "{found:?}");
    assert!(
        found
            .correspondences
            .iter()
            .all(|(s, t)| s % 20 != 0 && t % 20 != 0)
    );
}
