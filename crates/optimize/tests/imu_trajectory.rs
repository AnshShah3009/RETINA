//! A flight recovered from IMU readings with noise and drifting biases: with the
//! factor graph, with iSAM2, and its first estimate from a camera trajectory.

#[path = "support/inertial.rs"]
mod inertial;

use cv_optimize::factor_graph::{Factor, FactorGraph, GNConfig, Key, NoiseModel, Values, Variable};
use cv_optimize::factors::PriorFactor;
use cv_optimize::imu::{
    CombinedImuFactor, ImuBias, ImuFactor, ImuInitConfig, ImuNoise, PreintegratedImu,
    bias_walk_factor, initialize_imu,
};
use cv_optimize::isam2::{Isam2Config, Isam2Solver};
use inertial::{Gauss, gravity, log, pose, velocity};
use nalgebra::{DVector, Isometry3, Vector3};

/// Seconds between two keyframes.
const STEP: f64 = 0.25;

fn key(kind: char, k: usize) -> Key {
    Key::symbol(kind, k as u64)
}

fn keys(k: usize) -> [Key; 3] {
    ['x', 'v', 'b'].map(|c| key(c, k))
}

fn start_bias() -> ImuBias {
    ImuBias::new(
        Vector3::new(0.02, -0.03, 0.015),
        Vector3::new(0.08, -0.05, 0.06),
    )
}

/// Measurements between the keyframes, integrated with a bias of zero, and the
/// true biases at the keyframes.
fn measurements(
    keyframes: usize,
    rate: f64,
    random: Option<&mut Gauss>,
) -> (Vec<PreintegratedImu>, Vec<ImuBias>) {
    let (noise, zero) = (ImuNoise::default(), ImuBias::default());
    let seconds = (keyframes - 1) as f64 * STEP;
    let (readings, biases) = log(seconds, rate, start_bias(), &noise, random);
    let end = readings[readings.len() - 1].time;
    let imu = (0..keyframes - 1)
        .map(|k| k as f64 * STEP)
        .map(|t| PreintegratedImu::between(noise, zero, &readings, t, (t + STEP).min(end)))
        .collect::<Result<_, _>>()
        .unwrap();
    let every = (STEP * rate).round() as usize;
    (imu, biases.into_iter().step_by(every).collect())
}

/// A pose as a camera or a GPS sees it, 0.1 degree and 1 cm wrong.
fn sensed(t: f64, random: &mut Gauss) -> Isometry3<f64> {
    pose(t) * Isometry3::new(random.vector(0.01), random.vector(0.0017))
}

fn pose_prior(k: usize, measured: Isometry3<f64>) -> PriorFactor {
    let sigmas = vec![0.01, 0.01, 0.01, 0.0017, 0.0017, 0.0017];
    let noise = NoiseModel::Diagonal(DVector::from_vec(sigmas));
    PriorFactor::new(key('x', k), Variable::Pose3(measured), noise)
}

fn bias_prior(k: usize) -> PriorFactor {
    let sigmas = vec![0.1, 0.1, 0.1, 0.3, 0.3, 0.3];
    let noise = NoiseModel::Diagonal(DVector::from_vec(sigmas));
    PriorFactor::new(key('b', k), ImuBias::default().to_variable(), noise)
}

fn velocity_at(values: &Values, k: usize) -> Vector3<f64> {
    values.at_point3(&key('v', k)).unwrap().coords
}

fn bias_at(values: &Values, k: usize) -> ImuBias {
    ImuBias::from_variable(values.get(&key('b', k)).unwrap()).unwrap()
}

/// Root mean square of the error norms of velocity, position and rotation.
fn state_errors(values: &Values, keyframes: usize) -> [f64; 3] {
    let mut sum = [0.0; 3];
    for k in 0..keyframes {
        let t = k as f64 * STEP;
        let got = values.at_pose3(&key('x', k)).unwrap();
        let want = pose(t);
        sum[0] += (velocity_at(values, k) - velocity(t)).norm_squared();
        sum[1] += (got.translation.vector - want.translation.vector).norm_squared();
        sum[2] += got.rotation.angle_to(&want.rotation).powi(2);
    }
    sum.map(|s| (s / keyframes as f64).sqrt())
}

/// Without noise the solution is the flight itself, up to the 1 kHz integration and
/// the bias correction of first order over 0.25 s.
#[test]
fn flight_without_noise_is_recovered() {
    let n = 9;
    let (imu, _) = measurements(n, 1000.0, None);
    // One bias for all keyframes, one for each with its random walk beside the
    // measurement, and one for each inside the combined factor.
    let [mut shared, mut separate, mut combined] = [(); 3].map(|()| FactorGraph::new());
    let mut values = Values::new();
    for k in 0..n {
        let t = k as f64 * STEP;
        for graph in [&mut shared, &mut separate, &mut combined] {
            graph.add(pose_prior(k, pose(t)));
        }
        // A start without velocities, and with poses that are wrong by 20 cm and 5 degrees.
        let shift = Isometry3::new(
            Vector3::new(0.1, -0.1, 0.15),
            Vector3::new(0.05, 0.05, -0.05),
        );
        values.insert(key('x', k), Variable::Pose3(pose(t) * shift));
        values.insert(key('v', k), Variable::Point3([0.0; 3].into()));
    }
    for (k, imu) in imu.into_iter().enumerate() {
        let ends = [k, k + 1].map(|k| [key('x', k), key('v', k)]);
        let [b0, bi, bj] = [0, k, k + 1].map(|k| key('b', k));
        let walk = bias_walk_factor(bi, bj, &ImuNoise::default(), imu.duration()).unwrap();
        let one = |bias| ImuFactor::new(ends[0], ends[1], bias, imu.clone(), gravity()).unwrap();
        shared.add(one(b0));
        separate.add(one(bi));
        separate.add(walk);
        combined.add(CombinedImuFactor::new(keys(k), keys(k + 1), imu, gravity()).unwrap());
    }
    let zero = ImuBias::default().to_variable();
    values.insert(key('b', 0), zero.clone());
    let mut all = values.clone();
    for k in 1..n {
        all.insert(key('b', k), zero.clone());
    }
    let graphs = [
        ("shared", shared, values),
        ("separate", separate, all.clone()),
        ("combined", combined, all),
    ];
    for (name, graph, values) in graphs {
        let solution = graph.optimize_gn(&values, &GNConfig::default()).unwrap();
        let [v, p, r] = state_errors(&solution, n);
        assert!(v < 2e-4 && p < 2e-4 && r < 2e-5, "{name}: {v} {p} {r}");
        let bias = bias_at(&solution, 0);
        let gyro = (bias.gyro - start_bias().gyro).norm();
        let accel = (bias.accel - start_bias().accel).norm();
        assert!(gyro < 2e-5 && accel < 2e-3, "{name}: {gyro} {accel}");
    }
}

/// What a keyframe adds to the problem: its factors and first values.
struct Update {
    priors: Vec<PriorFactor>,
    imu: Option<CombinedImuFactor>,
    values: Values,
}

impl Update {
    fn factors(&mut self) -> Vec<Box<dyn Factor>> {
        let priors = self.priors.drain(..);
        let mut out: Vec<Box<dyn Factor>> = Vec::new();
        out.extend(priors.map(|p| Box::new(p) as Box<dyn Factor>));
        out.extend(self.imu.take().map(|f| Box::new(f) as Box<dyn Factor>));
        out
    }
}

/// The flight as it would arrive, with first values from the noisy poses and the IMU,
/// and the true biases at the keyframes.
fn noisy_updates(n: usize, seed: u64) -> (Vec<Update>, Vec<ImuBias>) {
    let mut random = Gauss(seed);
    let (imu, biases) = measurements(n, 200.0, Some(&mut random));
    let zero = ImuBias::default();
    let mut last = (pose(0.0), Vector3::zeros());
    let updates = (0..n).map(|k| {
        let seen = sensed(k as f64 * STEP, &mut random);
        let mut priors = vec![pose_prior(k, seen)];
        let mut factor = None;
        if k == 0 {
            priors.push(bias_prior(0));
        } else {
            let imu = imu[k - 1].clone();
            last.1 = imu.predict(&last.0, &last.1, &zero, &gravity()).1;
            factor = Some(CombinedImuFactor::new(keys(k - 1), keys(k), imu, gravity()).unwrap());
        }
        last.0 = seen;
        let mut values = Values::new();
        values.insert(key('x', k), Variable::Pose3(seen));
        values.insert(key('v', k), Variable::Point3(last.1.into()));
        values.insert(key('b', k), zero.to_variable());
        Update {
            priors,
            imu: factor,
            values,
        }
    });
    (updates.collect(), biases)
}

fn graph_of(updates: Vec<Update>) -> (FactorGraph, Values) {
    let (mut graph, mut values) = (FactorGraph::new(), Values::new());
    for update in updates {
        for prior in update.priors {
            graph.add(prior);
        }
        if let Some(imu) = update.imu {
            graph.add(imu);
        }
        values.values.extend(update.values.values);
    }
    (graph, values)
}

/// Eight flights of 6 s with poses that are 1 cm and 0.1 degree wrong. The estimate
/// must be better than the poses, and its cost must be what the noise models promise:
/// chi-squared with as many degrees of freedom as there are more equations than
/// unknowns, so the mean over the flights has a standard error of 4 %.
#[test]
fn noisy_flight_is_recovered_with_the_expected_cost() {
    let (n, flights) = (25, 8);
    let freedom = (6 * n + 6 + 15 * (n - 1) - 15 * n) as f64;
    let (mut cost, mut bias) = (0.0, [0.0; 2]);
    for seed in 0..flights {
        let (updates, biases) = noisy_updates(n, seed);
        let (graph, values) = graph_of(updates);
        let solution = graph.optimize_gn(&values, &GNConfig::default()).unwrap();
        let [v, p, r] = state_errors(&solution, n);
        assert!(
            v < 0.015 && p < 0.01 && r < 0.0015,
            "seed {seed}: {v} m/s, {p} m, {r} rad"
        );
        cost += graph.total_error(&solution) / freedom / flights as f64;
        let (got, want) = (bias_at(&solution, n - 1), biases[n - 1]);
        bias[0] += (got.gyro - want.gyro).norm_squared() / flights as f64;
        bias[1] += (got.accel - want.accel).norm_squared() / flights as f64;
    }
    assert!((cost - 1.0).abs() < 0.12, "{cost}");
    let [gyro, accel] = bias.map(f64::sqrt);
    assert!(gyro < 1e-3 && accel < 0.03, "{gyro} rad/s, {accel} m/s²");
}

/// Keyframe by keyframe, the newest velocity and the whole flight are as good as with a
/// new solution of the whole problem each time.
#[test]
fn noisy_flight_with_isam2() {
    let n = 25;
    let mut solver = Isam2Solver::new(Isam2Config::default());
    let mut batch = Isam2Solver::new(Isam2Config::default());
    let (updates, biases) = noisy_updates(n, 3);
    for (k, mut update) in updates.into_iter().enumerate() {
        solver.update(update.factors(), update.values).unwrap();
        let mut again = noisy_updates(n, 3).0.swap_remove(k);
        batch.update(again.factors(), again.values).unwrap();
        batch.optimize_batch().unwrap();
        let [got, want] = [&solver, &batch].map(|s| s.estimate_point3(&key('v', k)).unwrap());
        assert!((got - want).norm() < 1e-3, "keyframe {k}: {got} {want}");
    }
    let mut values = Values::new();
    for key in (0..n).flat_map(keys) {
        values.insert(key, solver.estimate(&key).unwrap().clone());
    }
    let [v, p, r] = state_errors(&values, n);
    assert!(
        v < 0.015 && p < 0.01 && r < 0.0015,
        "{v} m/s, {p} m, {r} rad"
    );
    let bias = bias_at(&values, n - 1);
    assert!((bias.gyro - biases[n - 1].gyro).norm() < 1e-3);
    assert!((bias.accel - biases[n - 1].accel).norm() < 0.03);
    let (cost, best) = (solver.total_error(), batch.total_error());
    assert!(cost < 1.001 * best, "{cost} {best}");
}

/// How a camera sees the flight: positions wrong by `noise` metres and in units of
/// `scale` metres, in axes and with a mounting that have nothing to do with the IMU.
struct Camera {
    noise: f64,
    scale: f64,
}

impl Camera {
    fn mounting(&self) -> Isometry3<f64> {
        Isometry3::new(Vector3::new(0.05, -0.1, 0.02), Vector3::new(1.2, -1.0, 0.5))
    }

    fn world(&self) -> Isometry3<f64> {
        Isometry3::new(Vector3::new(5.0, 2.0, -3.0), Vector3::new(0.4, 0.9, -0.3))
    }

    fn poses(&self, n: usize, random: &mut Gauss) -> Vec<Isometry3<f64>> {
        (0..n)
            .map(|k| {
                let camera = self.world() * pose(k as f64 * STEP) * self.mounting();
                let error = Isometry3::new(random.vector(self.noise), random.vector(1e-3));
                let mut seen = camera * error;
                seen.translation.vector /= self.scale;
                seen
            })
            .collect()
    }
}

/// Errors of scale (relative), gravity (radians), velocity (root mean square), gyroscope
/// and accelerometer bias, and last the error of the scale in units of `scale_sigma`.
fn initialization_errors(seed: u64, n: usize, camera: &Camera, config: ImuInitConfig) -> [f64; 6] {
    let mut random = Gauss(seed);
    let (imu, biases) = measurements(n, 200.0, Some(&mut random));
    let config = ImuInitConfig {
        body_from_camera: camera.mounting(),
        ..config
    };
    let found = initialize_imu(&camera.poses(n, &mut random), &imu, &config).unwrap();
    let world = camera.world();
    let velocities = found.velocities.iter().enumerate();
    let squares = velocities
        .map(|(k, v)| (v - world.rotation * velocity(k as f64 * STEP)).norm_squared())
        .sum::<f64>();
    let (bias, scale) = (biases[n / 2], found.scale / camera.scale - 1.0);
    [
        scale,
        found.gravity.angle(&(world.rotation * gravity())),
        (squares / n as f64).sqrt(),
        (found.bias.gyro - bias.gyro).norm(),
        (found.bias.accel - bias.accel).norm(),
        scale / found.scale_sigma,
    ]
}

/// Root mean squares of [`initialization_errors`] over 20 seeds.
fn typical_errors(n: usize, camera: &Camera, config: &ImuInitConfig) -> [f64; 6] {
    let mut sum = [0.0; 6];
    for seed in 0..20 {
        let errors = initialization_errors(seed, n, camera, config.clone());
        for (sum, e) in sum.iter_mut().zip(errors) {
            *sum += e * e / 20.0;
        }
    }
    sum.map(f64::sqrt)
}

/// Ten keyframes in 2.25 s, with a camera that is 5 mm and 0.06 degrees wrong.
#[test]
fn initialization_finds_scale_gravity_velocities_and_biases() {
    let camera = Camera {
        noise: 0.005,
        scale: 0.37,
    };
    let config = ImuInitConfig {
        position_sigma: Some(camera.noise / camera.scale),
        ..ImuInitConfig::default()
    };
    let errors = typical_errors(10, &camera, &config);
    let limits = [0.015, 0.012, 0.04, 0.0015, 0.1];
    for (error, limit) in errors.iter().zip(limits) {
        assert!(error < &limit, "{errors:.4?}");
    }
    // The error of the scale is as large as `scale_sigma` says. The root mean square of
    // 20 normal numbers has a standard error of 16 %.
    assert!((0.6..1.5).contains(&errors[5]), "{errors:.4?}");

    // The rule for a missing `position_sigma` is good enough.
    let rule = typical_errors(10, &camera, &ImuInitConfig::default());
    assert!(rule[0] < 0.015 && rule[2] < 0.04, "{rule:.4?}");

    // Poses taken as exact, as in the inertial-only estimate, cost a factor of five.
    let exact = ImuInitConfig {
        position_sigma: Some(1e-6),
        rotation_sigma: 1e-6,
        ..ImuInitConfig::default()
    };
    let exact = typical_errors(10, &camera, &exact);
    assert!(
        exact[0] > 4.0 * errors[0] && exact[2] > 4.0 * errors[2],
        "{exact:.4?} {errors:.4?}"
    );
}

/// A stereo camera knows its unit, and three keyframes are enough for it.
#[test]
fn initialization_with_known_scale() {
    let camera = Camera {
        noise: 0.002,
        scale: 1.0,
    };
    let config = ImuInitConfig {
        estimate_scale: false,
        position_sigma: Some(camera.noise),
        ..ImuInitConfig::default()
    };
    let mut random = Gauss(1);
    let (imu, _) = measurements(3, 200.0, Some(&mut random));
    let cameras = camera.poses(3, &mut random);
    let config = ImuInitConfig {
        body_from_camera: camera.mounting(),
        ..config
    };
    let found = initialize_imu(&cameras, &imu, &config).unwrap();
    assert_eq!((found.scale, found.scale_sigma), (1.0, 0.0));
    let tilt = found.gravity.angle(&(camera.world().rotation * gravity()));
    assert!(tilt < 0.03, "{tilt}");
    assert!((found.gravity.norm() - 9.81).abs() < 0.01);
    for (k, v) in found.velocities.iter().enumerate() {
        let error = (v - camera.world().rotation * velocity(k as f64 * STEP)).norm();
        assert!(error < 0.08, "keyframe {k}: {error}");
    }
}

/// The bias that the measurements were integrated with is the first estimate of the
/// initialisation: a large one that is known is not pulled towards zero, and measurements
/// integrated with different ones give the same result as with one.
#[test]
fn initialization_starts_from_the_bias_of_the_measurements() {
    let n = 10;
    let camera = Camera {
        noise: 0.0,
        scale: 0.37,
    };
    let known = ImuBias::new(Vector3::new(0.4, -0.3, 0.5), Vector3::new(0.9, -0.7, 0.8));
    let (readings, _) = log(3.0, 1000.0, known, &ImuNoise::default(), None);
    let with = |bias: &dyn Fn(usize) -> ImuBias| -> Vec<PreintegratedImu> {
        (0..n - 1)
            .map(|k| (k, k as f64 * STEP))
            .map(|(k, t)| {
                let noise = ImuNoise::default();
                PreintegratedImu::between(noise, bias(k), &readings, t, t + STEP).unwrap()
            })
            .collect()
    };
    let config = ImuInitConfig {
        body_from_camera: camera.mounting(),
        ..ImuInitConfig::default()
    };
    let cameras = camera.poses(n, &mut Gauss(0));
    let same = initialize_imu(&cameras, &with(&|_| known), &config).unwrap();
    assert!((same.scale / camera.scale - 1.0).abs() < 1e-3, "{same:?}");
    assert!((same.bias.gyro - known.gyro).norm() < 1e-3, "{same:?}");
    assert!((same.bias.accel - known.accel).norm() < 0.02, "{same:?}");

    let mixed = |k| match k % 3 {
        0 => known,
        1 => ImuBias::default(),
        _ => ImuBias::new(known.gyro * 1.5, known.accel * -1.0),
    };
    let other = initialize_imu(&cameras, &with(&mixed), &config).unwrap();
    assert!((other.scale / same.scale - 1.0).abs() < 1e-6, "{other:?}");
    assert!((other.bias.gyro - same.bias.gyro).norm() < 1e-6);
    assert!((other.bias.accel - same.bias.accel).norm() < 1e-6);
}

/// The unit of the camera positions may be very small or very large.
#[test]
fn initialization_does_not_depend_on_the_unit() {
    let (imu, _) = measurements(10, 200.0, Some(&mut Gauss(5)));
    let found = [1.0, 1e-6, 1e6].map(|scale| {
        let camera = Camera {
            noise: 0.005,
            scale,
        };
        let config = ImuInitConfig {
            body_from_camera: camera.mounting(),
            ..ImuInitConfig::default()
        };
        let cameras = camera.poses(10, &mut Gauss(6));
        let found = initialize_imu(&cameras, &imu, &config).unwrap();
        (found.scale / scale, found.scale_sigma, found.velocities[4])
    });
    for other in &found[1..] {
        assert!((other.0 - found[0].0).abs() < 1e-6, "{found:?}");
        assert!((other.1 - found[0].1).abs() < 1e-6, "{found:?}");
        assert!((other.2 - found[0].2).norm() < 1e-6, "{found:?}");
    }
}

#[test]
fn initialization_reports_bad_input_and_motion_without_scale() {
    let (imu, _) = measurements(6, 200.0, None);
    let camera = Camera {
        noise: 0.0,
        scale: 1.0,
    };
    let cameras = camera.poses(6, &mut Gauss(0));
    let good = ImuInitConfig {
        body_from_camera: camera.mounting(),
        ..ImuInitConfig::default()
    };
    assert!(initialize_imu(&cameras, &imu, &good).is_ok());
    assert!(initialize_imu(&cameras[..5], &imu, &good).is_err());
    assert!(initialize_imu(&cameras[..3], &imu[..2], &good).is_err());
    let nan = ImuInitConfig {
        gravity: f64::NAN,
        ..good.clone()
    };
    assert!(initialize_imu(&cameras, &imu, &nan).is_err());
    let mut broken = cameras.clone();
    broken[2].translation.x = f64::INFINITY;
    assert!(initialize_imu(&broken, &imu, &good).is_err());
    // A camera that stands still has no unit to find.
    let still = vec![cameras[0]; 6];
    assert!(initialize_imu(&still, &imu, &good).is_err());

    // At a constant velocity any scale fits: an error, or an honest `scale_sigma`.
    let mut straight = Vec::new();
    for _ in 0..5 {
        let mut imu = PreintegratedImu::new(ImuNoise::default(), ImuBias::default()).unwrap();
        for _ in 0..50 {
            imu.integrate(Vector3::zeros(), -gravity(), 0.005).unwrap();
        }
        straight.push(imu);
    }
    let cameras: Vec<_> = (0..6)
        .map(|k| Isometry3::translation(f64::from(k), 0.0, 0.0))
        .collect();
    match initialize_imu(&cameras, &straight, &ImuInitConfig::default()) {
        Err(_) => {}
        Ok(found) => assert!(found.scale_sigma > 0.2, "{found:?}"),
    }
}
