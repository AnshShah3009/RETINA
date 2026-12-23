//! Graduated non-convexity on matched points at any distance and with many
//! wrong pairs, next to Open3D 0.20's fast global registration on the same
//! pairs. See `fixtures/generate_open3d_references.py`.
//!
//! The scale of the loss used to start at 10 times the maximum distance (100
//! times for the squared scales), whatever the residuals were. From further
//! away every weight was 0, no step was taken, and the identity came back.

mod scenes;

use cv_registration::registration::{GNCOptimizer, RobustLossType, registration_gnc};
use nalgebra::{Matrix4, Point3};
use scenes::{errors_at, matched, references};

const REFERENCES: &str = include_str!("fixtures/pairs_open3d.txt");
const DISTANCE: f32 = 0.05;
const LOSSES: [RobustLossType; 3] = [
    RobustLossType::GemanMcClure,
    RobustLossType::TruncatedLeastSquares,
    RobustLossType::Welsch,
];

fn identity_pairs(count: usize) -> Vec<(usize, usize)> {
    (0..count).map(|i| (i, i)).collect()
}

fn off(pose: &Matrix4<f32>, truth: &Matrix4<f64>) -> (f64, f64) {
    errors_at(pose, truth, Point3::new(1.0, 1.0, 1.0))
}

/// The search is for the pose of the pairs; a better one given at the start is
/// kept, and a worse one does no harm.
#[test]
fn the_start_can_only_help() {
    let (source, target, truth) = matched(0.5, 50.0);
    let pairs = identity_pairs(source.len());
    let optimizer = GNCOptimizer::new_tls(DISTANCE);
    let solve = |start| {
        let found = optimizer.solve_registration(&source, &target, &pairs, &start);
        off(&found.unwrap().transformation, &truth)
    };
    for start in [
        truth.cast(),
        Matrix4::identity(),
        Matrix4::from_element(f32::NAN),
    ] {
        let (degrees, metres) = solve(start);
        assert!(degrees < 0.1 && metres < 0.002, "{degrees} {metres}");
    }
}

#[test]
fn pairs_that_determine_nothing_give_none() {
    let line: Vec<_> = (0..9)
        .map(|i| Point3::new(i as f32, 0.5 * i as f32, 1.0))
        .collect();
    let same = vec![Point3::new(1.0, 2.0, 3.0); 9];
    for loss in LOSSES {
        let solve = |points: &[Point3<f32>], pairs: &[(usize, usize)]| {
            registration_gnc(points, points, pairs, DISTANCE, loss)
        };
        assert!(solve(&line, &identity_pairs(9)).is_none(), "on a line");
        assert!(solve(&same, &identity_pairs(9)).is_none(), "one point");
        assert!(solve(&line, &identity_pairs(2)).is_none(), "two pairs");
        assert!(solve(&line, &[]).is_none(), "no pairs");
        assert!(
            solve(&line, &[(0, 0), (1, 1), (9, 2)]).is_none(),
            "no such point"
        );
    }
}

#[test]
fn as_good_as_open3d_at_any_distance() {
    for row in references(REFERENCES) {
        let [wrong, far, degrees, metres] = std::array::from_fn(|i| row[i].parse::<f64>().unwrap());
        let (source, target, truth) = matched(wrong, far);
        let pairs = identity_pairs(source.len());
        for loss in LOSSES {
            let found = registration_gnc(&source, &target, &pairs, DISTANCE, loss).unwrap();
            let got = off(&found.transformation, &truth);
            let what = format!("{wrong} wrong, {far} m, {loss:?}: {got:.4?}");
            // With few wrong pairs both are at the noise of the points, where
            // either can be ahead: 0.06 degrees and 1 mm.
            assert!(got.0 <= degrees.max(0.06), "{what}, Open3D {degrees}");
            assert!(got.1 <= metres.max(0.001), "{what}, Open3D {metres}");
            assert!(
                (f64::from(found.fitness) - (1.0 - wrong)).abs() < 0.03,
                "{what}"
            );
        }
    }
}
