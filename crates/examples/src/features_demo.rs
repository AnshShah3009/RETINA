#![forbid(unsafe_code)]
//! Example: Feature Detection and Matching
//!
//! Finds ORB features in an image and in a copy moved by a few pixels, matches
//! them and reads the motion from the matches.
//!
//! Run with: cargo run --example features_demo

use cv_features::{MatchType, Matcher, orb_detect_and_compute};
use image::{GrayImage, Luma};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// How far the second image is moved, in pixels.
pub const SHIFT: (u32, u32) = (12, 7);

/// Rectangles of random size and brightness.
fn scene(width: u32, height: u32) -> GrayImage {
    let mut rng = StdRng::seed_from_u64(1);
    let mut image = GrayImage::from_pixel(width, height, Luma([30]));
    for _ in 0..120 {
        let (x, y) = (rng.random_range(0..width), rng.random_range(0..height));
        let (w, h) = (rng.random_range(8..40), rng.random_range(8..40));
        let gray = Luma([rng.random_range(40..=255u8)]);
        for v in y..(y + h).min(height) {
            for u in x..(x + w).min(width) {
                image.put_pixel(u, v, gray);
            }
        }
    }
    image
}

pub struct Motion {
    pub features: (usize, usize),
    pub matches: usize,
    /// Median motion of the matches, in pixels.
    pub shift: (f32, f32),
}

fn median(mut values: Vec<f32>) -> f32 {
    values.sort_by(f32::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(f32::NAN)
}

/// Match the features of two views of the scene that are [`SHIFT`] apart.
pub fn estimate_motion() -> Motion {
    let large = scene(400, 320);
    let crop = |x, y| image::imageops::crop_imm(&large, x, y, 360, 280).to_image();
    // What is at (x, y) in the first view is at (x, y) + SHIFT in the second.
    let (first, second) = (crop(SHIFT.0, SHIFT.1), crop(0, 0));

    let (points_a, descriptors_a) = orb_detect_and_compute(&first, 500);
    let (points_b, descriptors_b) = orb_detect_and_compute(&second, 500);
    let matches = Matcher::new(MatchType::BruteForceHamming)
        .with_cross_check()
        .match_descriptors(&descriptors_a, &descriptors_b)
        .matches;

    let (dx, dy) = matches
        .iter()
        .map(|m| {
            let a = &points_a.keypoints[m.query_idx as usize];
            let b = &points_b.keypoints[m.train_idx as usize];
            ((b.x - a.x) as f32, (b.y - a.y) as f32)
        })
        .unzip();
    Motion {
        features: (points_a.keypoints.len(), points_b.keypoints.len()),
        matches: matches.len(),
        shift: (median(dx), median(dy)),
    }
}

fn main() {
    println!("=== cv-features Example ===\n");

    let motion = estimate_motion();
    println!(
        "ORB features: {} and {}",
        motion.features.0, motion.features.1
    );
    println!("Matches:      {}", motion.matches);
    println!("True motion:  {SHIFT:?}");
    println!(
        "Estimated:    ({:.1}, {:.1})",
        motion.shift.0, motion.shift.1
    );

    println!("\n=== Example Complete ===");
}
