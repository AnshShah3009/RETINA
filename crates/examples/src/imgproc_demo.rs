#![forbid(unsafe_code)]
//! Example: Image Processing
//!
//! Counts and measures discs in a noisy image: blur, threshold after Otsu, and
//! connected components.
//!
//! Run with: cargo run --example imgproc_demo

use cv_imgproc::{
    ConnectedComponentStats, ThresholdType, connected_components_with_stats, gaussian_blur,
    threshold_otsu,
};
use image::{GrayImage, Luma};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Centre and radius of the discs in the image.
pub const DISCS: [(f64, f64, f64); 3] =
    [(50.0, 40.0, 20.0), (150.0, 60.0, 30.0), (90.0, 120.0, 25.0)];

/// Bright discs on a dark ground, with noise.
fn scene() -> GrayImage {
    let mut rng = StdRng::seed_from_u64(5);
    GrayImage::from_fn(200, 160, |x, y| {
        let inside = |&(cx, cy, r): &(f64, f64, f64)| (x as f64 - cx).hypot(y as f64 - cy) <= r;
        let level = if DISCS.iter().any(inside) { 180 } else { 60 };
        Luma([(level + rng.random_range(-30..=30)) as u8])
    })
}

/// The threshold that separates discs and ground, and the discs it finds, in the
/// order of their labels.
pub fn find_discs() -> (u8, Vec<ConnectedComponentStats>) {
    let smooth = gaussian_blur(&scene(), 1.5);
    let (threshold, binary) = threshold_otsu(&smooth, 255, ThresholdType::Binary);
    let (_, _, stats) = connected_components_with_stats(&binary, 8);
    (threshold, stats)
}

fn main() {
    println!("=== cv-imgproc Example ===\n");

    let (threshold, discs) = find_discs();
    println!("Otsu threshold: {threshold}");
    println!("Discs found:    {}", discs.len());
    for disc in &discs {
        println!("  {disc:?}");
    }

    println!("\n=== Example Complete ===");
}
