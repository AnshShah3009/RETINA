//! Fast global registration against Open3D 0.20 on the same scenes. See
//! `fixtures/generate_open3d_references.py`.

mod scenes;

use cv_core::{Error, PointCloud};
use cv_registration::{
    FPFHFeature, FastGlobalRegistrationOption, GlobalRegistrationResult, compute_fpfh_features,
    registration::evaluate_registration, registration_fgr_based_on_feature_matching,
};
use nalgebra::Matrix4;
use scenes::{distance, errors, references, scene};

const REFERENCES: &str = include_str!("fixtures/fgr_open3d.txt");

struct Problem {
    source: PointCloud,
    target: PointCloud,
    features: [Vec<FPFHFeature>; 2],
    truth: Matrix4<f64>,
    option: FastGlobalRegistrationOption,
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
            option: FastGlobalRegistrationOption {
                maximum_correspondence_distance: f64::from(gap),
                ..Default::default()
            },
        }
    }

    fn run(&self) -> cv_core::Result<GlobalRegistrationResult> {
        let [from, to] = &self.features;
        let option = self.option.clone();
        registration_fgr_based_on_feature_matching(&self.source, &self.target, from, to, option)
    }
}

/// Only the 1000 matches with the closest features used to be taken, without a
/// check of their distances. Of dense clouds these lie on the planes.
#[test]
fn as_good_as_open3d() {
    for row in references(REFERENCES) {
        let (name, count) = (row[0], row[1].parse().unwrap());
        let problem = Problem::new(name, count);
        let found = problem.run().unwrap();
        // The turn is as uncertain as the features: 0.2 to 1.3 degrees here, 0.2 to
        // 4.6 for the best of Open3D's seven runs.
        let (degrees, metres) = errors(&found.transformation, &problem.truth);
        assert!(degrees < 1.5, "{name} {count}: {degrees} degrees");
        let open3d: f64 = row[3].parse().unwrap();
        assert!(metres <= open3d, "{name} {count}: {metres} m");
        // The reported numbers are those of the clouds.
        let gap = distance(count);
        let (fitness, rmse) =
            evaluate_registration(&problem.source, &problem.target, &found.transformation, gap);
        assert_eq!((found.fitness, found.inlier_rmse), (fitness, rmse));
        for &(s, t) in &found.correspondences {
            let moved = found
                .transformation
                .transform_point(&problem.source.points[s]);
            assert!((moved - problem.target.points[t]).norm() < gap);
        }
    }
}

#[test]
fn a_smaller_limit_and_the_threads_do_not_matter() {
    let mut problem = Problem::new("full", 3000);
    let with = |problem: &Problem, threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        let found = pool.build().unwrap().install(|| problem.run().unwrap());
        found.transformation.map(f32::to_bits)
    };
    assert_eq!(with(&problem, 1), with(&problem, 7));
    problem.option.maximum_tuple_count = 100;
    let found = problem.run().unwrap();
    let (degrees, _) = errors(&found.transformation, &problem.truth);
    assert!(degrees < 2.0 && found.fitness > 0.95, "{degrees} degrees");
}

#[test]
fn input_out_of_range_is_an_error() {
    let mut problem = Problem::new("full", 300);
    let invalid = |problem: &Problem| matches!(problem.run(), Err(Error::InvalidInput(_)));
    for distance in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        problem.option.maximum_correspondence_distance = distance;
        assert!(invalid(&problem), "distance {distance}");
    }
    problem.option.maximum_correspondence_distance = 0.1;
    problem.features[1].pop();
    assert!(invalid(&problem));
}
