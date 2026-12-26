"""GTSAM results for `tests/imu_gtsam.rs`. Written with gtsam 4.3.0 (PyPI wheel).

    uv venv env && VIRTUAL_ENV=env uv pip install gtsam numpy
    env/bin/python imu_gtsam.py > imu_gtsam.txt

The flight and its IMU readings are those of `support/inertial.rs`, at 200 Hz,
and every two neighbouring readings are averaged as `PreintegratedImu::between`
does. The disturbances are sines, so the Rust test writes the same graph.

- "delta <name>": rotation vector, velocity and position change over the first
  second, for GTSAM's default, "tangent", "manifold" and "liegroup" preintegration,
  without disturbances.
- "sigma": square roots of the diagonal of the 15x15 covariance of the residual, in
  the order of RETINA (rotation, velocity, position, gyroscope, accelerometer).
  GTSAM has velocity and position in the frame of the second keyframe.
- "correlation i j": entries of the correlation matrix, in the same order.
- "state k": rotation vector, position, velocity, gyroscope and accelerometer bias
  of keyframe k at the minimum of a graph with 10 keyframes. Here every sample is
  integrated in 100 parts, which takes away GTSAM's integration error; without
  that its velocities are off by 1 cm/s and the accelerometer bias by 5 mm/s^2.
"""

import gtsam
import numpy as np
from gtsam import Rot3
from gtsam.symbol_shorthand import B, V, X

RATE, STEP, N = 200, 0.25, 10
G = np.array([0, 0, -9.81])
WAVES = np.array([[3.0, 0.9, 0.2], [2.0, 1.3, 1.1], [0.8, 2.1, 0.5]])
AMP, FREQ, PHASE = WAVES.T
GYRO_BIAS = np.array([0.02, -0.03, 0.01])
ACCEL_BIAS = np.array([0.1, -0.05, 0.2])
# RETINA's `ImuNoise::default()`.
GYRO, ACCEL, GYRO_WALK, ACCEL_WALK, INTEGRATION = 1.6968e-4, 2e-3, 1.9393e-5, 3e-3, 1e-5


def position(t):
    return AMP * np.sin(FREQ * t + PHASE)


def velocity(t):
    return AMP * FREQ * np.cos(FREQ * t + PHASE)


def rotation(t):
    yaw, pitch, roll = 0.7 * t, 0.4 * np.sin(1.1 * t), 0.5 * np.sin(1.7 * t + 0.4)
    return Rot3.Rz(yaw) * Rot3.Ry(pitch) * Rot3.Rx(roll)


def reading(k, noise):
    t = k / RATE
    pitch, roll = 0.4 * np.sin(1.1 * t), 0.5 * np.sin(1.7 * t + 0.4)
    yawed = np.array([0, 0.44 * np.cos(1.1 * t), 0]) + Rot3.Ry(-pitch).rotate([0, 0, 0.7])
    gyro = np.array([0.85 * np.cos(1.7 * t + 0.4), 0, 0]) + Rot3.Rx(-roll).rotate(yawed)
    accel = rotation(t).unrotate(-AMP * FREQ**2 * np.sin(FREQ * t + PHASE) - G)
    e = noise * np.sin(1.3 * k + 0.7 * np.arange(1, 7))
    return gyro + GYRO_BIAS + 2e-3 * e[:3], accel + ACCEL_BIAS + 0.03 * e[3:]


def parameters():
    p = gtsam.PreintegrationCombinedParams.MakeSharedU(9.81)
    p.setGyroscopeCovariance(np.eye(3) * GYRO**2)
    p.setAccelerometerCovariance(np.eye(3) * ACCEL**2)
    p.setIntegrationCovariance(np.eye(3) * INTEGRATION**2)
    p.setBiasOmegaCovariance(np.eye(3) * GYRO_WALK**2)
    p.setBiasAccCovariance(np.eye(3) * ACCEL_WALK**2)
    return p


def preintegrate(kind, first, last, bias, noise, parts=1):
    pim = kind(parameters(), gtsam.imuBias.ConstantBias(bias[3:], bias[:3]))
    for k in range(first, last):
        (g0, a0), (g1, a1) = reading(k, noise), reading(k + 1, noise)
        for _ in range(parts):
            pim.integrateMeasurement((a0 + a1) / 2, (g0 + g1) / 2, 1 / RATE / parts)
    return pim


def show(name, *parts):
    print(name, *(f"{v:.12g}" for v in np.concatenate(parts)))


def main():
    exact = np.concatenate([GYRO_BIAS, ACCEL_BIAS])
    kinds = {"default": gtsam.PreintegratedCombinedMeasurements}
    for name in ("Tangent", "Manifold", "LieGroup"):
        kinds[name.lower()] = getattr(gtsam, "PreintegratedImuMeasurements" + name)
    for name, kind in kinds.items():
        pim = preintegrate(kind, 0, RATE, exact, 0)
        show(f"delta {name}", Rot3.Logmap(pim.deltaRij()), pim.deltaVij(), pim.deltaPij())

    # GTSAM: rotation, position, velocity, accelerometer, gyroscope.
    order = [0, 1, 2, 6, 7, 8, 3, 4, 5, 12, 13, 14, 9, 10, 11]
    pim = preintegrate(kinds["default"], 0, RATE, exact, 0)
    cov = np.array(pim.residualCovariance())[np.ix_(order, order)]
    sigma = np.sqrt(np.diag(cov))
    show("sigma", sigma)
    for i, j in ((3, 6), (0, 9), (4, 13), (6, 14)):
        show(f"correlation {i} {j}", [cov[i, j] / sigma[i] / sigma[j]])

    graph, start = gtsam.NonlinearFactorGraph(), gtsam.Values()
    pose_noise = gtsam.noiseModel.Diagonal.Sigmas(np.repeat([0.0017, 0.01], 3))
    bias_noise = gtsam.noiseModel.Diagonal.Sigmas(np.repeat([0.3, 0.1], 3))
    zero = gtsam.imuBias.ConstantBias()
    graph.add(gtsam.PriorFactorConstantBias(B(0), zero, bias_noise))
    for k in range(N):
        e = np.sin(2.1 * k + 0.9 * np.arange(1, 7))
        seen = gtsam.Pose3(rotation(k * STEP), position(k * STEP)).compose(
            gtsam.Pose3(Rot3.Expmap(1e-3 * e[3:]), 5e-3 * e[:3])
        )
        graph.add(gtsam.PriorFactorPose3(X(k), seen, pose_noise))
        start.insert(X(k), seen)
        start.insert(V(k), velocity(k * STEP))
        start.insert(B(k), zero)
        if k:
            step = round(STEP * RATE)
            pim = preintegrate(kinds["default"], (k - 1) * step, k * step, exact, 1, 100)
            graph.add(gtsam.CombinedImuFactor(X(k - 1), V(k - 1), X(k), V(k), B(k - 1), B(k), pim))
    params = gtsam.LevenbergMarquardtParams()
    params.setRelativeErrorTol(1e-14)
    params.setAbsoluteErrorTol(1e-14)
    solution = gtsam.LevenbergMarquardtOptimizer(graph, start, params).optimize()
    print("cost", 2 * graph.error(solution))
    for k in (0, 4, 9):
        pose, bias = solution.atPose3(X(k)), solution.atConstantBias(B(k))
        turn = Rot3.Logmap(pose.rotation())
        at = pose.translation(), solution.atVector(V(k)), bias.gyroscope(), bias.accelerometer()
        show(f"state {k}", turn, *at)


main()
