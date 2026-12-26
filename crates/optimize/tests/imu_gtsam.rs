//! Preintegration and the combined IMU factor against GTSAM 4.3.0
//! (`fixtures/imu_gtsam.py`).

#[path = "support/inertial.rs"]
mod inertial;

use cv_optimize::factor_graph::{FactorGraph, GNConfig, Key, NoiseModel, Values, Variable};
use cv_optimize::factors::PriorFactor;
use cv_optimize::imu::{CombinedImuFactor, ImuBias, ImuNoise, ImuReading, PreintegratedImu};
use inertial::{gravity, pose, reading, velocity};
use nalgebra::{DVector, Isometry3, SMatrix, Vector3};

const RATE: f64 = 200.0;
const STEP: f64 = 0.25;
const KEYFRAMES: usize = 10;

/// The numbers after `name` in the file from GTSAM.
fn gtsam(name: &str) -> Vec<f64> {
    include_str!("fixtures/imu_gtsam.txt")
        .lines()
        .find_map(|line| line.strip_prefix(name)?.strip_prefix(' '))
        .unwrap_or_else(|| panic!("no line {name}"))
        .split(' ')
        .map(|v| v.parse().unwrap())
        .collect()
}

fn vector(v: &[f64]) -> Vector3<f64> {
    Vector3::from_column_slice(&v[..3])
}

fn bias() -> ImuBias {
    ImuBias::new(
        Vector3::new(0.02, -0.03, 0.01),
        Vector3::new(0.1, -0.05, 0.2),
    )
}

/// The readings of the script, with its disturbances times `noise`.
fn log(noise: f64) -> Vec<ImuReading> {
    (0..=450u32)
        .map(|k| {
            let mut r = reading(f64::from(k) / RATE, &bias());
            let wave = |i: i32| noise * (1.3 * f64::from(k) + 0.7 * f64::from(i)).sin();
            r.gyro += Vector3::new(wave(1), wave(2), wave(3)) * 2e-3;
            r.accel += Vector3::new(wave(4), wave(5), wave(6)) * 0.03;
            r
        })
        .collect()
}

fn preintegrate(noise: f64, start: f64, end: f64) -> PreintegratedImu {
    PreintegratedImu::between(ImuNoise::default(), bias(), &log(noise), start, end).unwrap()
}

/// Both integrate the same averaged readings. The error is the distance to the
/// true motion of the flight after one second: 0.03 mm/s and 0.02 mm here, 12 mm/s
/// and 8 mm with each of GTSAM's four methods, which hold the direction of the
/// acceleration in the world for a sample.
#[test]
fn motion_is_more_accurate_than_gtsam() {
    let truth = pose(0.0).inverse() * pose(1.0);
    let back = pose(0.0).rotation.inverse();
    let dv = back * (velocity(1.0) - velocity(0.0) - gravity());
    let moved = pose(1.0).translation.vector - pose(0.0).translation.vector;
    let dp = back * (moved - velocity(0.0) - gravity() * 0.5);
    let errors = |r: &nalgebra::UnitQuaternion<f64>, v: Vector3<f64>, p: Vector3<f64>| {
        [
            r.angle_to(&truth.rotation),
            (v - dv).norm(),
            (p - dp).norm(),
        ]
    };
    let imu = preintegrate(0.0, 0.0, 1.0);
    let d = imu.delta();
    let ours = errors(&d.rotation, d.velocity, d.position);
    assert!(
        ours[0] < 5e-6 && ours[1] < 5e-5 && ours[2] < 5e-5,
        "{ours:?}"
    );
    for name in ["default", "tangent", "manifold", "liegroup"] {
        let g = gtsam(&format!("delta {name}"));
        let turn = nalgebra::UnitQuaternion::from_scaled_axis(vector(&g));
        let theirs = errors(&turn, vector(&g[3..]), vector(&g[6..]));
        assert!(theirs[0] > 0.9 * ours[0], "{name}: {theirs:?}");
        for k in 1..3 {
            assert!(theirs[k] > 100.0 * ours[k], "{name}: {theirs:?} {ours:?}");
        }
    }
}

/// GTSAM's covariance, with velocity and position turned into the first frame.
#[test]
fn covariance_matches_gtsam() {
    let imu = preintegrate(0.0, 0.0, 1.0);
    let turn = imu.delta().rotation.inverse().to_rotation_matrix();
    let mut to_second = SMatrix::<f64, 15, 15>::identity();
    for k in [3, 6] {
        to_second
            .fixed_view_mut::<3, 3>(k, k)
            .copy_from(turn.matrix());
    }
    let covariance = to_second * imu.covariance() * to_second.transpose();
    let sigma = |k: usize| covariance[(k, k)].sqrt();
    for (k, want) in gtsam("sigma").into_iter().enumerate() {
        let ratio = sigma(k) / want;
        assert!((ratio - 1.0).abs() < 5e-4, "sigma {k}: ratio {ratio}");
    }
    for (i, j) in [(3, 6), (0, 9), (4, 13), (6, 14)] {
        let want = gtsam(&format!("correlation {i} {j}"))[0];
        let got = covariance[(i, j)] / sigma(i) / sigma(j);
        assert!((got - want).abs() < 1e-3, "{i} {j}: {got} {want}");
    }
}

/// Ten keyframes with disturbed poses and readings: the same minimum. What is left
/// of the difference in velocity, 0.12 mm/s, is GTSAM's integration error with
/// samples of 50 µs, a hundredth of its 12 mm/s with samples of 5 ms.
#[test]
fn graph_reaches_the_minimum_of_gtsam() {
    let keys = |k: usize| ['x', 'v', 'b'].map(|c| Key::symbol(c, k as u64));
    let (mut graph, mut values) = (FactorGraph::new(), Values::new());
    let diagonal = |a: f64, b: f64| NoiseModel::Diagonal(DVector::from_vec(vec![a, a, a, b, b, b]));
    let zero = ImuBias::default().to_variable();
    graph.add(PriorFactor::new(
        keys(0)[2],
        zero.clone(),
        diagonal(0.1, 0.3),
    ));
    for k in 0..KEYFRAMES {
        let t = k as f64 * STEP;
        let wave = |i: u32| (2.1 * k as f64 + 0.9 * f64::from(i)).sin();
        let seen = pose(t)
            * Isometry3::new(
                Vector3::new(wave(1), wave(2), wave(3)) * 5e-3,
                Vector3::new(wave(4), wave(5), wave(6)) * 1e-3,
            );
        let seen = Variable::Pose3(seen);
        graph.add(PriorFactor::new(
            keys(k)[0],
            seen.clone(),
            diagonal(0.01, 0.0017),
        ));
        values.insert(keys(k)[0], seen);
        values.insert(keys(k)[1], Variable::Point3(velocity(t).into()));
        values.insert(keys(k)[2], zero.clone());
        if k > 0 {
            let imu = preintegrate(1.0, t - STEP, t);
            graph.add(CombinedImuFactor::new(keys(k - 1), keys(k), imu, gravity()).unwrap());
        }
    }
    let solution = graph.optimize_gn(&values, &GNConfig::default()).unwrap();
    let (cost, want) = (graph.total_error(&solution), gtsam("cost")[0]);
    assert!((cost / want - 1.0).abs() < 1e-3, "cost {cost} {want}");
    for k in [0, 4, 9] {
        let want = gtsam(&format!("state {k}"));
        let got = solution.at_pose3(&keys(k)[0]).unwrap();
        let bias = ImuBias::from_variable(solution.get(&keys(k)[2]).unwrap()).unwrap();
        let velocity = solution.at_point3(&keys(k)[1]).unwrap().coords;
        let parts = [
            (got.rotation.scaled_axis(), 1e-6),
            (got.translation.vector, 5e-5),
            (velocity, 2e-4),
            (bias.gyro, 1e-6),
            (bias.accel, 1e-4),
        ];
        for (i, (got, tolerance)) in parts.into_iter().enumerate() {
            let error = (got - vector(&want[3 * i..])).norm();
            assert!(error < tolerance, "keyframe {k}, part {i}: {error:e}");
        }
    }
}
