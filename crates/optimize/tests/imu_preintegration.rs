//! Preintegrated IMU measurements: accuracy on a known flight, the derivatives
//! against differences, and the covariance against simulated noise.

#[path = "support/inertial.rs"]
mod inertial;

use cv_optimize::factor_graph::{Factor, Key, Values, Variable, numerical_jacobians};
use cv_optimize::imu::{
    CombinedImuFactor, ImuBias, ImuFactor, ImuNoise, ImuReading, PreintegratedImu,
};
use inertial::{Gauss, gravity, log, pose, velocity};
use nalgebra::{Isometry3, SMatrix, SVector, Translation3, Vector3};

type Vector15 = SVector<f64, 15>;

fn some_bias() -> ImuBias {
    ImuBias::new(
        Vector3::new(0.02, -0.03, 0.01),
        Vector3::new(0.1, -0.05, 0.2),
    )
}

fn flight(rate: f64, bias: ImuBias, start: f64, end: f64) -> PreintegratedImu {
    let noise = ImuNoise::default();
    let (readings, _) = log(5.0, rate, bias, &noise, None);
    PreintegratedImu::between(noise, bias, &readings, start, end).unwrap()
}

/// Errors of rotation, velocity and position after `start..end` of the flight.
fn errors(rate: f64, start: f64, end: f64) -> [f64; 3] {
    let imu = flight(rate, some_bias(), start, end);
    let (got, v) = imu.predict(&pose(start), &velocity(start), &some_bias(), &gravity());
    let want = pose(end);
    [
        got.rotation.angle_to(&want.rotation),
        (v - velocity(end)).norm(),
        (got.translation.vector - want.translation.vector).norm(),
    ]
}

/// The error falls with the square of the sample period, also when the interval
/// begins and ends between two readings.
#[test]
fn flight_is_integrated_to_second_order() {
    for (start, end) in [(0.0, 4.0), (0.3337, 4.7119)] {
        let (coarse, fine) = (errors(100.0, start, end), errors(200.0, start, end));
        for (coarse, fine) in coarse.into_iter().zip(fine) {
            assert!(fine < 4e-4, "{fine:e}");
            let ratio = coarse / fine;
            assert!(
                (3.6..4.4).contains(&ratio),
                "{coarse:e} / {fine:e} = {ratio}"
            );
        }
    }
}

/// Measurements that are constant in the body frame: the closed form of the motion
/// is a turn about z at 2 rad/s with the acceleration (3, 0, 0), so
/// `v = 3/w (sin wt, 1 - cos wt)` and `p = 3/w² (1 - cos wt, wt - sin wt)`.
#[test]
fn constant_measurements_are_integrated_exactly() {
    let (w, a, t) = (2.0, 3.0, 1.2);
    for count in [1, 7] {
        let bias = some_bias();
        let mut imu = PreintegratedImu::new(ImuNoise::default(), bias).unwrap();
        for _ in 0..count {
            let gyro = Vector3::new(0.0, 0.0, w) + bias.gyro;
            let accel = Vector3::new(a, 0.0, 0.0) + bias.accel;
            imu.integrate(gyro, accel, t / f64::from(count)).unwrap();
        }
        let d = imu.delta();
        let (s, c) = (w * t).sin_cos();
        let velocity = Vector3::new(s, 1.0 - c, 0.0) * (a / w);
        let position = Vector3::new(1.0 - c, w * t - s, 0.0) * (a / (w * w));
        assert!((d.rotation.scaled_axis() - Vector3::new(0.0, 0.0, w * t)).norm() < 1e-12);
        assert!(
            (d.velocity - velocity).norm() < 1e-12,
            "{count}: {}",
            d.velocity
        );
        assert!(
            (d.position - position).norm() < 1e-12,
            "{count}: {}",
            d.position
        );
        assert!((imu.duration() - t).abs() < 1e-12);
        assert_eq!(imu.len(), count as usize);
    }
}

/// The bias correction is the derivative of integrating again, so its error falls
/// with the square of the change of the bias.
#[test]
fn bias_correction_is_the_derivative() {
    let imu = flight(100.0, some_bias(), 0.0, 1.0);
    let error = |size: f64| {
        let direction = ImuBias::new(Vector3::new(1.0, 2.0, -1.0), Vector3::new(-3.0, 1.0, 5.0));
        let mut bias = some_bias();
        bias.gyro += direction.gyro * size;
        bias.accel += direction.accel * size;
        let (first_order, exact) = (imu.corrected(&bias), *imu.with_bias(bias).delta());
        first_order.rotation.angle_to(&exact.rotation)
            + (first_order.velocity - exact.velocity).norm()
            + (first_order.position - exact.position).norm()
    };
    assert!(error(0.0) < 1e-15);
    let (large, small) = (error(1e-2), error(1e-3));
    assert!(large < 5e-3, "{large:e}");
    assert!(
        (80.0..120.0).contains(&(large / small)),
        "{large:e} {small:e}"
    );
}

fn keys(k: u64) -> [Key; 3] {
    ['x', 'v', 'b'].map(|c| Key::symbol(c, k))
}

/// Values far from what the IMU measured, so every term of the derivative counts.
fn scattered_values() -> Values {
    let mut values = Values::new();
    let first = Isometry3::new(Vector3::new(4.0, 1.0, -2.0), Vector3::new(0.5, -0.4, 1.0));
    let second = Isometry3::new(Vector3::new(4.5, 0.7, -1.0), Vector3::new(0.9, -1.2, 1.4));
    values.insert(keys(0)[0], Variable::Pose3(first));
    values.insert(keys(1)[0], Variable::Pose3(second));
    values.insert(keys(0)[1], Variable::Point3([1.0, -2.0, 0.5].into()));
    values.insert(keys(1)[1], Variable::Point3([0.3, 0.8, -1.5].into()));
    values.insert(keys(0)[2], some_bias().to_variable());
    values.insert(keys(1)[2], ImuBias::default().to_variable());
    values
}

#[test]
fn factor_jacobians_match_differences() {
    // Linearised at zero, evaluated at another bias.
    let (readings, _) = log(2.0, 100.0, some_bias(), &ImuNoise::default(), None);
    let (noise, bias) = (ImuNoise::default(), ImuBias::default());
    let imu = PreintegratedImu::between(noise, bias, &readings, 0.2, 1.1).unwrap();
    let ([xi, vi, bi], [xj, vj, bj]) = (keys(0), keys(1));
    let plain = ImuFactor::new([xi, vi], [xj, vj], bi, imu.clone(), gravity()).unwrap();
    let combined = CombinedImuFactor::new([xi, vi, bi], [xj, vj, bj], imu, gravity()).unwrap();
    let values = scattered_values();
    for factor in [&plain as &dyn Factor, &combined] {
        let got = factor.jacobians(&values).unwrap();
        let want = numerical_jacobians(factor, &values);
        assert_eq!(got.len(), factor.keys().len());
        for ((got, want), key) in got.iter().zip(&want).zip(factor.keys()) {
            let error = (got - want).amax();
            assert!(error < 1e-7, "{key}: {error:e}\n{got}\n{want}");
        }
    }
}

/// Simulates the noise 20000 times. After whitening with the covariance of the
/// factor, the residuals must have the identity as their covariance. Its entries
/// have a standard error of 0.7 % beside and 1 % on the diagonal.
#[test]
fn covariance_matches_simulated_noise() {
    // Walks this strong make every block of the covariance count.
    let noise = ImuNoise {
        gyro: 1e-2,
        accel: 5e-2,
        gyro_walk: 2e-2,
        accel_walk: 1e-1,
        integration: 1e-9,
    };
    let (dt, count, runs) = (0.05, 20, 20_000);
    let readings: Vec<ImuReading> = (0..count)
        .map(|k| inertial::reading(f64::from(k) * dt, &ImuBias::default()))
        .collect();
    let mut truth = PreintegratedImu::new(noise, ImuBias::default()).unwrap();
    for r in &readings {
        truth.integrate(r.gyro, r.accel, dt).unwrap();
    }
    let whiten = truth.covariance().cholesky().unwrap().l();
    let whiten = whiten.try_inverse().unwrap();

    let mut random = Gauss(7);
    let mut sum = SMatrix::<f64, 15, 15>::zeros();
    let mut mean = Vector15::zeros();
    for _ in 0..runs {
        let mut bias = ImuBias::default();
        let mut imu = PreintegratedImu::new(noise, bias).unwrap();
        for r in &readings {
            let gyro = r.gyro + bias.gyro + random.vector(noise.gyro / dt.sqrt());
            let accel = r.accel + bias.accel + random.vector(noise.accel / dt.sqrt());
            imu.integrate(gyro, accel, dt).unwrap();
            bias.gyro += random.vector(noise.gyro_walk * dt.sqrt());
            bias.accel += random.vector(noise.accel_walk * dt.sqrt());
        }
        let (d, w) = (imu.delta(), truth.delta());
        let mut r = Vector15::zeros();
        let rotation = (d.rotation.inverse() * w.rotation).scaled_axis();
        for (k, part) in [
            rotation,
            w.velocity - d.velocity,
            w.position - d.position,
            bias.gyro,
            bias.accel,
        ]
        .iter()
        .enumerate()
        {
            r.fixed_rows_mut::<3>(3 * k).copy_from(part);
        }
        let r = whiten * r;
        mean += r / f64::from(runs);
        sum += r * r.transpose() / f64::from(runs);
    }
    let error = (sum - SMatrix::<f64, 15, 15>::identity()).amax();
    assert!(error < 0.04, "{error}\n{sum:.3}");
    assert!(mean.amax() < 0.03, "{mean}");
}

/// The residual that the covariance belongs to is the one of the factor.
#[test]
fn factor_error_is_the_simulated_residual() {
    let bias = some_bias();
    let imu = flight(100.0, bias, 0.5, 1.5);
    let ([xi, vi, bi], [xj, vj, bj]) = (keys(0), keys(1));
    let mut values = Values::new();
    let (next, v) = imu.predict(&pose(0.5), &velocity(0.5), &bias, &gravity());
    let (dr, dv) = (Vector3::new(0.01, 0.02, -0.03), Vector3::new(0.1, 0.0, 0.2));
    let dp = Vector3::new(-0.3, 0.1, 0.05);
    let turned = next.rotation * nalgebra::UnitQuaternion::from_scaled_axis(dr);
    let start = pose(0.5).rotation;
    let moved = next.translation.vector + start * dp;
    values.insert(xi, Variable::Pose3(pose(0.5)));
    values.insert(vi, Variable::Point3(velocity(0.5).into()));
    values.insert(bi, bias.to_variable());
    let moved = Isometry3::from_parts(Translation3::from(moved), turned);
    values.insert(xj, Variable::Pose3(moved));
    values.insert(vj, Variable::Point3((v + start * dv).into()));
    let mut later = bias;
    later.accel.x += 0.5;
    values.insert(bj, later.to_variable());
    let factor = CombinedImuFactor::new([xi, vi, bi], [xj, vj, bj], imu, gravity()).unwrap();
    let want = [
        0.01, 0.02, -0.03, 0.1, 0.0, 0.2, -0.3, 0.1, 0.05, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0,
    ];
    for (got, want) in factor.error(&values).iter().zip(want) {
        assert!((got - want).abs() < 1e-12, "{got} {want}");
    }
}

#[test]
fn bad_input_is_an_error() {
    let (noise, zero) = (ImuNoise::default(), ImuBias::default());
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            PreintegratedImu::new(
                ImuNoise {
                    accel_walk: bad,
                    ..noise
                },
                zero
            )
            .is_err()
        );
        let mut imu = PreintegratedImu::new(noise, zero).unwrap();
        assert!(
            imu.integrate(Vector3::zeros(), Vector3::zeros(), bad)
                .is_err()
        );
        assert!(imu.is_empty());
    }
    let mut imu = PreintegratedImu::new(noise, zero).unwrap();
    let nan = Vector3::new(0.0, f64::NAN, 0.0);
    assert!(imu.integrate(nan, Vector3::zeros(), 0.1).is_err());
    assert!(CombinedImuFactor::new(keys(0), keys(1), imu, gravity()).is_err());

    let readings: Vec<_> = (0..5)
        .map(|k| inertial::reading(f64::from(k), &zero))
        .collect();
    let between = |r: &[ImuReading], a, b| PreintegratedImu::between(noise, zero, r, a, b);
    assert!(between(&readings, 0.0, 4.0).is_ok());
    for (a, b) in [
        (-0.1, 1.0),
        (3.0, 4.1),
        (2.0, 2.0),
        (2.0, 1.0),
        (f64::NAN, 1.0),
    ] {
        assert!(between(&readings, a, b).is_err(), "{a} {b}");
    }
    assert!(between(&readings[..1], 0.0, 0.0).is_err());
    assert!(between(&[], 0.0, 1.0).is_err());
    let mut twice = readings;
    twice[2].time = twice[1].time;
    assert!(between(&twice, 0.0, 4.0).is_err());
}

/// One sample is enough for a factor.
#[test]
fn one_sample_has_a_usable_covariance() {
    let mut imu = PreintegratedImu::new(ImuNoise::default(), ImuBias::default()).unwrap();
    imu.integrate(Vector3::x(), Vector3::z(), 0.005).unwrap();
    let factor = CombinedImuFactor::new(keys(0), keys(1), imu.clone(), gravity());
    let weights = factor.map(|f| f.noise_model().sqrt_information());
    // The angle after one sample is `gyro √dt` uncertain.
    let product = weights.unwrap();
    let covariance = (product.transpose() * &product).try_inverse().unwrap();
    let want = 1.6968e-4_f64.powi(2) * 0.005;
    assert!(
        (covariance[(0, 0)] / want - 1.0).abs() < 1e-6,
        "{}",
        covariance[(0, 0)]
    );
}

/// Another noise changes the covariance and nothing else.
#[test]
fn another_noise_is_as_if_it_had_been_there_from_the_start() {
    let mut noise = ImuNoise::default();
    let (readings, _) = log(5.0, 200.0, some_bias(), &noise, None);
    let between = |noise| PreintegratedImu::between(noise, some_bias(), &readings, 0.3, 1.1);
    let imu = between(noise).unwrap();
    (noise.gyro, noise.accel_walk) = (10.0 * noise.gyro, 3.0 * noise.accel_walk);
    let changed = imu.with_noise(noise).unwrap();
    assert_eq!(changed.covariance(), between(noise).unwrap().covariance());
    assert_ne!(changed.covariance(), imu.covariance());
    assert_eq!(changed.delta().position, imu.delta().position);
    noise.accel = 0.0;
    assert!(imu.with_noise(noise).is_err());
}
