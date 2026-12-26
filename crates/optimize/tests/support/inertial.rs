//! A flight with known position, velocity, rotation and IMU readings at any time.

#![allow(dead_code)] // Every test file uses another part.

use cv_optimize::imu::{ImuBias, ImuNoise, ImuReading};
use nalgebra::{Isometry3, Translation3, UnitQuaternion, Vector3};

pub fn gravity() -> Vector3<f64> {
    Vector3::new(0.0, 0.0, -9.81)
}

/// Amplitude, angular frequency and phase of the position along each axis.
const WAVES: [[f64; 3]; 3] = [[3.0, 0.9, 0.2], [2.0, 1.3, 1.1], [0.8, 2.1, 0.5]];

fn waves(f: impl Fn(f64, f64, f64) -> f64) -> Vector3<f64> {
    Vector3::from(WAVES.map(|[a, w, c]| f(a, w, c)))
}

pub fn position(t: f64) -> Vector3<f64> {
    waves(|a, w, c| a * (w * t + c).sin())
}

pub fn velocity(t: f64) -> Vector3<f64> {
    waves(|a, w, c| a * w * (w * t + c).cos())
}

fn acceleration(t: f64) -> Vector3<f64> {
    waves(|a, w, c| -a * w * w * (w * t + c).sin())
}

pub fn rotation(t: f64) -> UnitQuaternion<f64> {
    let turn = |axis, angle| UnitQuaternion::from_axis_angle(&axis, angle);
    turn(Vector3::z_axis(), 0.7 * t)
        * turn(Vector3::y_axis(), 0.4 * (1.1 * t).sin())
        * turn(Vector3::x_axis(), 0.5 * (1.7 * t + 0.4).sin())
}

/// Angular velocity in the body frame: the rates of the three turns, each seen
/// through the turns after it.
fn angular_velocity(t: f64) -> Vector3<f64> {
    let (pitch, roll) = (0.4 * (1.1 * t).sin(), 0.5 * (1.7 * t + 0.4).sin());
    let (pitch_rate, roll_rate) = (0.44 * (1.1 * t).cos(), 0.85 * (1.7 * t + 0.4).cos());
    let undo_roll = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), -roll);
    let undo_pitch = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), -pitch);
    Vector3::x() * roll_rate
        + undo_roll * (Vector3::y() * pitch_rate + undo_pitch * (Vector3::z() * 0.7))
}

pub fn pose(t: f64) -> Isometry3<f64> {
    Isometry3::from_parts(Translation3::from(position(t)), rotation(t))
}

/// A reading without noise.
pub fn reading(time: f64, bias: &ImuBias) -> ImuReading {
    ImuReading {
        time,
        gyro: angular_velocity(time) + bias.gyro,
        accel: rotation(time).inverse() * (acceleration(time) - gravity()) + bias.accel,
    }
}

/// `seconds` of readings at `rate` hertz with white noise and drifting biases, and
/// the bias at each reading. No noise without a generator.
pub fn log(
    seconds: f64,
    rate: f64,
    start: ImuBias,
    noise: &ImuNoise,
    mut random: Option<&mut Gauss>,
) -> (Vec<ImuReading>, Vec<ImuBias>) {
    let dt = 1.0 / rate;
    let mut bias = start;
    let count = (seconds * rate).round() as u32 + 1;
    (0..count)
        .map(|k| {
            let mut r = reading(f64::from(k) * dt, &bias);
            let now = bias;
            if let Some(g) = random.as_deref_mut() {
                r.gyro += g.vector(noise.gyro / dt.sqrt());
                r.accel += g.vector(noise.accel / dt.sqrt());
                bias.gyro += g.vector(noise.gyro_walk * dt.sqrt());
                bias.accel += g.vector(noise.accel_walk * dt.sqrt());
            }
            (r, now)
        })
        .unzip()
}

/// Normally distributed numbers from a fixed seed (splitmix64 and Box-Muller).
pub struct Gauss(pub u64);

impl Gauss {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn number(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.uniform()).cos()
    }

    pub fn vector(&mut self, sigma: f64) -> Vector3<f64> {
        Vector3::new(self.number(), self.number(), self.number()) * sigma
    }
}
