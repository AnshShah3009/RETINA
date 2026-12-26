//! Orientation and description of a feature on its level.

use super::Level;
use cv_core::KeyPoint;

/// Bytes of a descriptor: 486 bits.
pub(super) const DESCRIPTOR_BYTES: usize = 61;

/// The pixel of `level` that `kp` lies on, not rounded, and the unit of length
/// of its description there.
fn on_level(level: &Level, kp: &KeyPoint) -> (f32, f32, f32) {
    let ratio = (1u64 << level.octave) as f64;
    let unit = (0.5 * kp.size / ratio).round_ties_even();
    ((kp.x / ratio) as f32, (kp.y / ratio) as f32, unit as f32)
}

/// The main direction of the gradients around a feature, in degrees from 0 to
/// 360: that of the longest sum of the gradients in any sector of 60 degrees,
/// as in SURF.
pub(super) fn orientation(level: &Level, kp: &KeyPoint) -> f64 {
    const SLICES: usize = 42;
    const SECTOR: usize = 7;
    /// Of the Gaussian weights, in samples.
    const SIGMA: f32 = 2.5;

    let (x, y, unit) = on_level(level, kp);
    let (x, y) = (x.round_ties_even() as i64, y.round_ties_even() as i64);
    let (width, height) = (level.lx.width as i64, level.lx.height as i64);
    let mut slices = [(0.0f32, 0.0f32); SLICES];
    for i in -6i64..=6 {
        for j in -6i64..=6 {
            let square = i * i + j * j;
            let (px, py) = (x + j * unit as i64, y + i * unit as i64);
            if square >= 36 || px < 0 || py < 0 || px >= width || py >= height {
                continue;
            }
            let weight = (-(square as f32) / (2.0 * SIGMA * SIGMA)).exp();
            let at = (py * width + px) as usize;
            let (gx, gy) = (weight * level.lx.data[at], weight * level.ly.data[at]);
            let turn = gy.atan2(gx) / std::f32::consts::TAU;
            let slice = (turn.rem_euclid(1.0) * SLICES as f32) as usize;
            let sum = &mut slices[slice.min(SLICES - 1)];
            sum.0 += gx;
            sum.1 += gy;
        }
    }

    let mut longest = (0.0f32, 0.0f32, 0.0f32);
    for start in 0..SLICES {
        let (mut sx, mut sy) = (0.0, 0.0);
        for slice in start..start + SECTOR {
            let (gx, gy) = slices[slice % SLICES];
            sx += gx;
            sy += gy;
        }
        let square = sx * sx + sy * sy;
        if square > longest.0 {
            longest = (square, sx, sy);
        }
    }
    let angle = f64::from(longest.2).atan2(f64::from(longest.1));
    angle.to_degrees().rem_euclid(360.0)
}

/// The M-LDB descriptor: the area around the feature, turned with it, is cut
/// into 2x2, 3x3 and 4x4 cells. Each cell has a mean grey value and two mean
/// derivatives, and each bit says which of two cells of a grid has the larger
/// one.
pub(super) fn describe(level: &Level, kp: &KeyPoint) -> Vec<u8> {
    /// Samples run from `-REACH` to `REACH` in both directions.
    const REACH: usize = 10;
    const SIDE: usize = 2 * REACH + 1;

    let (x, y, unit) = on_level(level, kp);
    let (sin, cos) = (kp.angle.to_radians() as f32).sin_cos();
    let (width, height) = (level.image.width as i32, level.image.height as i32);
    // Grey value and derivatives across and along the feature's direction.
    // A sample outside the image does not count.
    let mut samples = [None; SIDE * SIDE];
    for (i, sample) in samples.iter_mut().enumerate() {
        let k = (i / SIDE) as f32 - REACH as f32;
        let l = (i % SIDE) as f32 - REACH as f32;
        let px = (x + (k * cos - l * sin) * unit).round_ties_even() as i32;
        let py = (y + (l * cos + k * sin) * unit).round_ties_even() as i32;
        if px >= 0 && py >= 0 && px < width && py < height {
            let at = py as usize * width as usize + px as usize;
            let (rx, ry) = (level.lx.data[at], level.ly.data[at]);
            *sample = Some([
                level.image.data[at],
                ry * cos - rx * sin,
                rx * cos + ry * sin,
            ]);
        }
    }

    let mut descriptor = vec![0u8; DESCRIPTOR_BYTES];
    let mut bit = 0;
    for cells in 2usize..=4 {
        let step = (2 * REACH).div_ceil(cells);
        let mut means = [[0.0f32; 3]; 16];
        for (i, mean) in means[..cells * cells].iter_mut().enumerate() {
            let (row, column) = (i / cells * step, i % cells * step);
            let mut count = 0.0f32;
            for line in samples.as_chunks::<SIDE>().0.iter().skip(row).take(step) {
                for value in line[column..column + step].iter().flatten() {
                    for (m, v) in mean.iter_mut().zip(value) {
                        *m += v;
                    }
                    count += 1.0;
                }
            }
            mean.iter_mut().for_each(|m| *m /= count.max(1.0));
        }
        for channel in 0..3 {
            for a in 0..cells * cells {
                for b in a + 1..cells * cells {
                    let larger = means[a][channel] > means[b][channel];
                    descriptor[bit / 8] |= u8::from(larger) << (bit % 8);
                    bit += 1;
                }
            }
        }
    }
    descriptor
}
