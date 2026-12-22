//! The SIFT descriptor of one keypoint, after `calcSIFTDescriptor` in OpenCV's
//! `sift.simd.hpp` (Apache-2.0). `shaders/sift_descriptor.wgsl` is the same.

use std::ops::RangeInclusive;

/// Spatial cells along each axis.
const CELLS: usize = 4;
/// Orientation bins per cell.
const BINS: usize = 8;

/// Radius in pixels of the window around a keypoint of blur `sigma`: the
/// diagonal of the turned grid of cells, at most that of the `w x h` image.
pub(crate) fn window_radius(sigma: f32, w: usize, h: usize) -> i32 {
    let diagonal = ((w * w + h * h) as f32).sqrt();
    (3.0 * sigma * std::f32::consts::SQRT_2 * (CELLS as f32 + 1.0) * 0.5)
        .round_ties_even()
        .min(diagonal) as i32
}

/// Positions within `radius` of `centre` that have both neighbours in `0..len`.
fn inner_range(centre: i32, radius: i32, len: usize) -> RangeInclusive<usize> {
    let first = centre.saturating_sub(radius).max(1) as usize;
    let last = centre.saturating_add(radius).max(0) as usize;
    first..=last.min(len.saturating_sub(2))
}

/// The descriptor at (`x`, `y`) of the `w x h` image `src`, for a keypoint of
/// blur `sigma` pointing along `angle` degrees, measured from x towards y.
///
/// Gradients are turned into the keypoint's frame, weighted by a Gaussian of
/// half the grid's width and shared between the eight nearest histogram bins.
/// The histogram is normalised, clamped at 0.2, normalised again and scaled by
/// 512. It is zero if there is no gradient to read.
pub(crate) fn describe(
    src: &[f32],
    (w, h): (usize, usize),
    (x, y): (f32, f32),
    sigma: f32,
    angle: f32,
) -> Vec<u8> {
    // OpenCV measures angles from x towards -y. Following it keeps the order of
    // the 128 values.
    let direction = (360.0 - angle).rem_euclid(360.0);
    let cell = 3.0 * sigma;
    let (sin, cos) = direction.to_radians().sin_cos();
    let (sin, cos) = (sin / cell, cos / cell);
    let centre = CELLS as f32 / 2.0 - 0.5;
    let inside = |bin: f32| bin > -1.0 && bin < CELLS as f32;
    let radius = window_radius(sigma, w, h);
    let (col, row) = (x.round_ties_even() as i32, y.round_ties_even() as i32);

    // One more cell on each side takes the shares that fall outside.
    let mut hist = [[[0.0f32; BINS]; CELLS + 2]; CELLS + 2];
    for y in inner_range(row, radius, h) {
        let i = (y as i32 - row) as f32;
        for x in inner_range(col, radius, w) {
            let j = (x as i32 - col) as f32;
            let c_rot = j * cos - i * sin;
            let r_rot = j * sin + i * cos;
            let (rbin, cbin) = (r_rot + centre, c_rot + centre);
            if !(inside(rbin) && inside(cbin)) {
                continue;
            }
            let gx = src[y * w + x + 1] - src[y * w + x - 1];
            let gy = src[(y - 1) * w + x] - src[(y + 1) * w + x];
            let weight = (-0.125 * (c_rot * c_rot + r_rot * r_rot)).exp();
            let magnitude = (gx * gx + gy * gy).sqrt() * weight;
            let obin = (gy.atan2(gx).to_degrees() - direction) * (BINS as f32 / 360.0);

            let (r0, c0, o0) = (rbin.floor(), cbin.floor(), obin.floor());
            let (fr, fc, fo) = (rbin - r0, cbin - c0, obin - o0);
            let (r, c) = ((r0 as i32 + 1) as usize, (c0 as i32 + 1) as usize);
            let o = (o0 as i32).rem_euclid(BINS as i32) as usize;
            for (dr, wr) in [(0, 1.0 - fr), (1, fr)] {
                for (dc, wc) in [(0, 1.0 - fc), (1, fc)] {
                    let share = magnitude * wr * wc;
                    let cell = &mut hist[r + dr][c + dc];
                    cell[o] += share * (1.0 - fo);
                    cell[(o + 1) % BINS] += share * fo;
                }
            }
        }
    }

    let mut values: Vec<f32> = hist[1..=CELLS]
        .iter()
        .flat_map(|row| row[1..=CELLS].as_flattened())
        .copied()
        .collect();
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let limit = 0.2 * norm(&values);
    for v in &mut values {
        *v = v.min(limit);
    }
    let scale = 512.0 / norm(&values).max(f32::EPSILON);
    values
        .iter()
        .map(|v| (v * scale).round_ties_even() as u8)
        .collect()
}
