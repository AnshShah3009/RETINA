#![forbid(unsafe_code)]
//! Example: Kalman Filter
//!
//! Follows a point that moves at a constant velocity, from noisy positions.
//!
//! Run with: cargo run --example kalman_filter

use cv_video::KalmanFilterState;
use cv_video::kalman::utils::constant_velocity_2d;
use nalgebra::{SMatrix, SVector, Vector2};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Velocity of the point, in units per frame.
pub const VELOCITY: [f64; 2] = [1.5, -0.5];

/// The largest error of a measured coordinate.
const NOISE: f64 = 2.0;

pub struct Track {
    /// Estimated velocity after the last frame.
    pub velocity: Vector2<f64>,
    /// Root mean square distance to the true position over the second half of
    /// the frames, measured and filtered.
    pub measured_error: f64,
    pub filtered_error: f64,
}

/// Filter `frames` noisy positions of the moving point.
pub fn track(frames: usize) -> Track {
    let mut rng = StdRng::seed_from_u64(7);
    // The variance of a uniform error in -NOISE..NOISE is NOISE^2 / 3.
    let filter = constant_velocity_2d(1.0, 1e-5, NOISE * NOISE / 3.0);
    // Nothing is known at first: a large variance for position and velocity.
    let mut state = KalmanFilterState::new(SVector::zeros(), SMatrix::identity() * 100.0);

    let (mut measured, mut filtered) = (0.0, 0.0);
    for frame in 0..frames {
        let truth = Vector2::from(VELOCITY) * frame as f64;
        let error = Vector2::from_fn(|_, _| rng.random_range(-NOISE..NOISE));
        let position = truth + error;
        if frame > 0 {
            filter.predict(&mut state, &SVector::zeros());
        }
        filter.update(&mut state, &position);
        if frame >= frames / 2 {
            measured += error.norm_squared();
            filtered += (Vector2::new(state.x[0], state.x[1]) - truth).norm_squared();
        }
    }
    let count = (frames - frames / 2).max(1) as f64;
    Track {
        velocity: Vector2::new(state.x[2], state.x[3]),
        measured_error: (measured / count).sqrt(),
        filtered_error: (filtered / count).sqrt(),
    }
}

fn main() {
    println!("=== cv-video Kalman Filter Example ===\n");

    let result = track(200);
    println!("True velocity:      {VELOCITY:?}");
    println!(
        "Estimated velocity: [{:.3}, {:.3}]",
        result.velocity.x, result.velocity.y
    );
    println!(
        "Error of the measured positions: {:.3}",
        result.measured_error
    );
    println!(
        "Error of the filtered positions: {:.3}",
        result.filtered_error
    );

    println!("\n=== Example Complete ===");
}
