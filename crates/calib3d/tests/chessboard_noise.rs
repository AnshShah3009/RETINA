//! Boards in images with strong noise, whose corners come from the geometry of the drawing.

use cv_calib3d::find_chessboard_corners;
use image::{GrayImage, Luma};
use nalgebra::Point2;

const COLS: usize = 9;
const ROWS: usize = 6;
const SIDE: f64 = 36.0;

/// Integer noise from -amplitude to amplitude, the same on every machine.
fn noise(x: u32, y: u32, seed: u32, amplitude: u32) -> i32 {
    let mut h =
        x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663) ^ seed.wrapping_mul(83_492_791);
    h ^= h >> 13;
    h = h.wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h % (2 * amplitude + 1)) as i32 - amplitude as i32
}

/// A board turned by `degrees`, and its inner corners.
fn board(amplitude: u32, seed: u32, degrees: f64) -> (GrayImage, Vec<Point2<f64>>) {
    let (x0, y0) = (190.0, if degrees < 0.0 { 150.0 } else { 120.0 });
    let (s, c) = degrees.to_radians().sin_cos();
    let square = |x: f64, y: f64| {
        let (x, y) = (x - x0, y - y0);
        let u = ((c * x + s * y) / SIDE).floor() + 1.0;
        let v = ((-s * x + c * y) / SIDE).floor() + 1.0;
        let inside = (0.0..=COLS as f64).contains(&u) && (0.0..=ROWS as f64).contains(&v);
        if inside && (u + v) % 2.0 == 0.0 {
            30.0
        } else {
            220.0
        }
    };
    let image = GrayImage::from_fn(640, 480, |x, y| {
        let at = |v: u32, i: u32| f64::from(v) + (f64::from(i) + 0.5) / 4.0 - 0.5;
        let mean = (0..16)
            .map(|i| square(at(x, i % 4), at(y, i / 4)))
            .sum::<f64>()
            / 16.0;
        let value = (mean + 0.5).floor() as i32 + noise(x, y, seed, amplitude);
        Luma([value.clamp(0, 255) as u8])
    });
    let corners = (0..ROWS * COLS).map(|i| {
        let (a, b) = ((i % COLS) as f64, (i / COLS) as f64);
        Point2::new(x0 + SIDE * (c * a - s * b), y0 + SIDE * (s * a + c * b))
    });
    (image, corners.collect())
}

/// The largest error; a board looks the same after half a turn.
fn worst(found: &[Point2<f64>], truth: &[Point2<f64>]) -> f64 {
    let largest = |found: &mut dyn Iterator<Item = &Point2<f64>>| {
        found
            .zip(truth)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f64::max)
    };
    largest(&mut found.iter()).min(largest(&mut found.iter().rev()))
}

/// Saddle points of the noise lie close to one corner of each board. They used to be taken for
/// it, 7 to 14 pixels off. `cv2.findChessboardCorners` (5.1) is within 0.44 px at these corners.
#[test]
fn noise_beside_a_corner_does_not_replace_it() {
    for (amplitude, seed, degrees) in [
        (12, 17, 14.0),
        (12, 29, 8.0),
        (12, 30, -15.0),
        (24, 11, 2.0),
        (32, 0, -15.0),
        (32, 28, 1.0),
    ] {
        let (image, truth) = board(amplitude, seed, degrees);
        let found = find_chessboard_corners(&image, (COLS, ROWS)).unwrap();
        let error = worst(&found, &truth);
        assert!(error < 1.0, "noise {amplitude}, seed {seed}: {error} px");
    }
}
