//! Gains that make overlapping images equally bright.

use std::collections::BTreeMap;

use super::ExposureCompensation;
use super::projection::{Rect, Surface, Warped};

/// Side of the blocks of [`ExposureCompensation::Blocks`], in pixels of the
/// small images that seams are found in.
const BLOCK: usize = 32;

/// How strongly gains stay near 1, relative to an equal difference between two
/// images. Only the overlaps say how gains differ; this says how large they are.
const KEEP: f64 = 1e-3;

/// How much neighbouring blocks are alike, in units of overlapping pixels. A
/// block without an overlap follows those around it.
const SMOOTH: f64 = 300.0;

/// Values of clipped pixels say nothing about the exposure.
const CLIPPED: std::ops::RangeInclusive<f32> = 4.0..=250.0;

/// The gains of one image: a grid of blocks over its rectangle.
#[derive(Debug, Clone)]
pub(super) struct Gains {
    rect: Rect,
    /// Pixels per radian of the surface that `rect` is on.
    scale: f64,
    cols: usize,
    rows: usize,
    values: Vec<[f32; 3]>,
}

impl Gains {
    /// Multiplies the pixels of `rect` on a surface by the gains.
    pub fn apply(&self, surface: &Surface, rect: &Rect, rgb: &mut [f32]) {
        if self.values.iter().all(|gain| *gain == [1.0; 3]) || rect.is_empty() {
            return;
        }
        // From a pixel on the surface to the two nearest blocks.
        let ratio = self.scale / surface.scale;
        let place = |at: i64, start: i64, length: usize, blocks: usize| {
            let here = at as f64 * ratio - start as f64 + 0.5;
            let block = here * blocks as f64 / length as f64 - 0.5;
            let block = block.clamp(0.0, (blocks - 1) as f64);
            let low = (block as usize).min(blocks.saturating_sub(2));
            (low, (low + 1).min(blocks - 1), (block - low as f64) as f32)
        };
        let mix = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
            std::array::from_fn(|c| a[c] + (b[c] - a[c]) * t)
        };
        let columns: Vec<_> = (0..rect.w)
            .map(|x| place(rect.x + x as i64, self.rect.x, self.rect.w, self.cols))
            .collect();
        use rayon::prelude::*;
        rgb.par_chunks_mut(3 * rect.w)
            .enumerate()
            .for_each(|(y, row)| {
                let (top, bottom, t) =
                    place(rect.y + y as i64, self.rect.y, self.rect.h, self.rows);
                let line: Vec<[f32; 3]> = (0..self.cols)
                    .map(|c| {
                        let value = |row: usize| self.values[row * self.cols + c];
                        mix(value(top), value(bottom), t)
                    })
                    .collect();
                for (pixel, &(left, right, t)) in
                    row.as_chunks_mut::<3>().0.iter_mut().zip(&columns)
                {
                    let gain = mix(line[left], line[right], t);
                    for c in 0..3 {
                        pixel[c] *= gain[c];
                    }
                }
            });
    }
}

/// How bright two blocks are where they overlap.
#[derive(Debug, Default, Clone, Copy)]
struct Overlap {
    count: f64,
    first: [f64; 3],
    second: [f64; 3],
}

/// Finds gains for images on a surface with `scale` pixels per radian.
///
/// The gains make the mean values of overlapping blocks as equal as possible
/// (Brown and Lowe, 2007), with one block per image or many. They do so for the
/// logarithm of the values: darker images always have smaller differences, so
/// that a sum of differences as in OpenCV prefers gains below 1. And where
/// OpenCV gives blocks without an overlap the gain 1, so that the correction
/// fades towards the middle of an image, they follow their neighbours here.
pub(super) fn find_gains(images: &[Warped], scale: f64, kind: ExposureCompensation) -> Vec<Gains> {
    let (blocks, separate) = match kind {
        ExposureCompensation::None | ExposureCompensation::Gain => (false, false),
        ExposureCompensation::Channels => (false, true),
        ExposureCompensation::Blocks => (true, false),
        ExposureCompensation::ChannelBlocks => (true, true),
    };
    let mut start = 0;
    let mut first_block = Vec::new();
    let mut gains: Vec<Gains> = images
        .iter()
        .map(|image| {
            let count = |n: usize| if blocks { n.div_ceil(BLOCK).max(1) } else { 1 };
            let (cols, rows) = (count(image.rect.w), count(image.rect.h));
            first_block.push(start);
            start += cols * rows;
            Gains {
                rect: image.rect,
                scale,
                cols,
                rows,
                values: vec![[1.0; 3]; cols * rows],
            }
        })
        .collect();
    if kind == ExposureCompensation::None {
        return gains;
    }

    let overlaps = measure(images, &gains, &first_block);
    let mut joints = Vec::new();
    for (gain, &start) in gains.iter().zip(&first_block) {
        for block in 0..gain.values.len() {
            if (block + 1) % gain.cols != 0 {
                joints.push((start + block, start + block + 1));
            }
            if block + gain.cols < gain.values.len() {
                joints.push((start + block, start + block + gain.cols));
            }
        }
    }
    let solve = |level: &dyn Fn(&[f64; 3]) -> f64| {
        let pairs: Vec<Pair> = overlaps
            .iter()
            .map(|(&blocks, o)| {
                let (a, b) = (level(&o.first) / o.count, level(&o.second) / o.count);
                Pair {
                    blocks,
                    // Dark pixels are noisy, and there an error does not show.
                    weight: o.count * a * b / 1e4,
                    ratio: (b / a).ln(),
                }
            })
            .collect();
        minimize(start, &pairs, &joints)
    };
    let channels: [Vec<f64>; 3] = if separate {
        std::array::from_fn(|c| solve(&|sum| sum[c]))
    } else {
        let gray = solve(&|sum| sum.iter().sum::<f64>() / 3.0);
        [gray.clone(), gray.clone(), gray]
    };
    for (gain, &start) in gains.iter_mut().zip(&first_block) {
        for (block, value) in gain.values.iter_mut().enumerate() {
            *value = std::array::from_fn(|c| channels[c][start + block] as f32);
        }
    }
    gains
}

/// Sums the pixels that pairs of blocks share.
fn measure(
    images: &[Warped],
    gains: &[Gains],
    first_block: &[usize],
) -> BTreeMap<[usize; 2], Overlap> {
    let block_at = |i: usize, x: i64, y: i64| {
        let gain = &gains[i];
        let col = (x - gain.rect.x) as usize * gain.cols / gain.rect.w;
        let row = (y - gain.rect.y) as usize * gain.rows / gain.rect.h;
        first_block[i] + row * gain.cols + col
    };
    let usable = |image: &Warped, x: i64, y: i64| {
        let at = (y - image.rect.y) as usize * image.rect.w + (x - image.rect.x) as usize;
        let rgb = [0, 1, 2].map(|c| image.rgb[3 * at + c]);
        let good = image.inside[at] > 0.0 && rgb.iter().all(|v| CLIPPED.contains(v));
        good.then_some(rgb)
    };
    let mut overlaps: BTreeMap<[usize; 2], Overlap> = BTreeMap::new();
    for (i, a) in images.iter().enumerate() {
        for (j, b) in images.iter().enumerate().skip(i + 1) {
            let shared = a.rect.intersection(&b.rect);
            for y in shared.y..shared.bottom() {
                // Pixels in a row mostly have the same blocks as the one before.
                let mut run = ([usize::MAX; 2], Overlap::default());
                let mut flush = |run: &([usize; 2], Overlap)| {
                    if run.1.count > 0.0 {
                        let sum = overlaps.entry(run.0).or_default();
                        sum.count += run.1.count;
                        for c in 0..3 {
                            sum.first[c] += run.1.first[c];
                            sum.second[c] += run.1.second[c];
                        }
                    }
                };
                for x in shared.x..shared.right() {
                    let (Some(p), Some(q)) = (usable(a, x, y), usable(b, x, y)) else {
                        continue;
                    };
                    let blocks = [block_at(i, x, y), block_at(j, x, y)];
                    if run.0 != blocks {
                        flush(&run);
                        run = (blocks, Overlap::default());
                    }
                    run.1.count += 1.0;
                    for c in 0..3 {
                        run.1.first[c] += f64::from(p[c]);
                        run.1.second[c] += f64::from(q[c]);
                    }
                }
                flush(&run);
            }
        }
    }
    overlaps
}

/// Two blocks that overlap: the logarithm of the first gain should be larger
/// than that of the second one by `ratio`.
struct Pair {
    blocks: [usize; 2],
    weight: f64,
    ratio: f64,
}

/// Finds the gains whose logarithms `x` minimise
/// `sum w (x_i - x_j - ratio)^2 + sum SMOOTH (x_i - x_j)^2 + sum keep x_i^2` over
/// the pairs, the joints and the blocks, with conjugate gradients.
fn minimize(count: usize, pairs: &[Pair], joints: &[(usize, usize)]) -> Vec<f64> {
    let total: f64 = pairs.iter().map(|p| p.weight).sum();
    let keep = KEEP * (1.0 + total / count as f64);
    let mut residual = vec![0.0; count];
    for pair in pairs {
        let [i, j] = pair.blocks;
        residual[i] += pair.weight * pair.ratio;
        residual[j] -= pair.weight * pair.ratio;
    }
    let joints = joints.iter().map(|&(i, j)| ([i, j], SMOOTH));
    let edges: Vec<([usize; 2], f64)> = pairs
        .iter()
        .map(|p| (p.blocks, p.weight))
        .chain(joints)
        .collect();
    let multiply = |x: &[f64]| -> Vec<f64> {
        let mut out: Vec<f64> = x.iter().map(|x| x * keep).collect();
        for &([i, j], weight) in &edges {
            let error = weight * (x[i] - x[j]);
            out[i] += error;
            out[j] -= error;
        }
        out
    };
    let mut diagonal = vec![keep; count];
    for &([i, j], weight) in &edges {
        diagonal[i] += weight;
        diagonal[j] += weight;
    }

    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
    let scaled = |r: &[f64]| -> Vec<f64> { r.iter().zip(&diagonal).map(|(r, d)| r / d).collect() };
    let mut x = vec![0.0; count];
    let mut direction = scaled(&residual);
    let mut size = dot(&residual, &direction);
    let goal = size * 1e-14;
    for _ in 0..2000 {
        if size <= goal {
            break;
        }
        let image = multiply(&direction);
        let step = size / dot(&direction, &image);
        for i in 0..count {
            x[i] += step * direction[i];
            residual[i] -= step * image[i];
        }
        let next_direction = scaled(&residual);
        let next = dot(&residual, &next_direction);
        for i in 0..count {
            direction[i] = next_direction[i] + next / size * direction[i];
        }
        size = next;
    }
    x.iter().map(|x| x.exp()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stitcher::Projection;

    /// Three images in a row that overlap by a third, each with a brightness
    /// of its own that `light` can change from pixel to pixel.
    fn row(light: impl Fn(usize, i64, i64) -> [f32; 3]) -> Vec<Warped> {
        (0..3)
            .map(|i| {
                let rect = Rect {
                    x: 128 * i as i64 - 50,
                    y: 7,
                    w: 192,
                    h: 128,
                };
                let mut rgb = Vec::new();
                for y in rect.y..rect.bottom() {
                    for x in rect.x..rect.right() {
                        let texture = 90.0 + 20.0 * ((x * 7 + y * 3) as f32 * 0.1).sin();
                        rgb.extend(light(i, x - rect.x, y - rect.y).map(|l| l * texture));
                    }
                }
                Warped {
                    rect,
                    rgb,
                    inside: vec![1.0; rect.w * rect.h],
                }
            })
            .collect()
    }

    fn surface() -> Surface {
        Surface {
            projection: Projection::Plane,
            scale: 100.0,
        }
    }

    #[test]
    fn gains_undo_a_different_exposure() {
        let light = [[1.2, 1.0, 0.9], [0.8, 0.9, 1.0], [1.0, 1.1, 1.3]];
        let images = row(|i, _, _| light[i]);
        for kind in [
            ExposureCompensation::Channels,
            ExposureCompensation::ChannelBlocks,
        ] {
            let gains = find_gains(&images, 100.0, kind);
            for c in 0..3 {
                let after: Vec<f32> = (0..3)
                    .map(|i| gains[i].values[0][c] * light[i][c])
                    .collect();
                assert!((after[1] / after[0] - 1.0).abs() < 0.005, "{after:?}");
                assert!((after[2] / after[0] - 1.0).abs() < 0.005, "{after:?}");
                // Brighter and darker by the same factor on the whole.
                let product: f32 = gains.iter().map(|g| g.values[0][c]).product();
                assert!((product - 1.0).abs() < 0.02, "{product}");
            }
        }
        let gains = find_gains(&images, 100.0, ExposureCompensation::Gain);
        assert!(gains.iter().all(|g| g.values[0][0] == g.values[0][2]));
        let gains = find_gains(&images, 100.0, ExposureCompensation::None);
        assert!(gains.iter().all(|g| g.values == [[1.0; 3]]));
    }

    #[test]
    fn blocks_follow_a_light_that_falls_off() {
        // Darker to the right within each image.
        let fall = |x: i64| 1.0 - 0.3 * x as f32 / 192.0;
        let images = row(|_, x, _| [fall(x); 3]);
        let step = |kind| {
            let gains = find_gains(&images, 100.0, kind);
            let mut fixed = images.clone();
            for (image, gains) in fixed.iter_mut().zip(&gains) {
                gains.apply(&surface(), &image.rect, &mut image.rgb);
            }
            // The mean difference in the overlap of the first two.
            let mut sum = 0.0;
            for y in 0..128 {
                for x in 0..64 {
                    let at = |x: usize| 3 * (y * 192 + x);
                    sum += (fixed[0].rgb[at(128 + x)] - fixed[1].rgb[at(x)]).abs();
                }
            }
            sum / (128.0 * 64.0)
        };
        let (one, many) = (
            step(ExposureCompensation::Gain),
            step(ExposureCompensation::Blocks),
        );
        assert!(many < 0.35 * step(ExposureCompensation::None), "{many}");
        assert!(many < one, "{many} {one}");
    }

    #[test]
    fn gains_scale_with_the_surface() {
        let images = row(|i, x, _| [[1.2, 0.8, 1.0][i] - 0.001 * x as f32; 3]);
        let gains = find_gains(&images, 100.0, ExposureCompensation::Blocks);
        let value = |scale: f64, x: i64| {
            let surface = Surface {
                scale: 100.0 * scale,
                ..surface()
            };
            let rect = Rect {
                x: (x as f64 * scale) as i64,
                y: (60.0 * scale) as i64,
                w: 1,
                h: 1,
            };
            let mut rgb = [1.0; 3];
            gains[1].apply(&surface, &rect, &mut rgb);
            rgb[0]
        };
        for x in [90, 120, 200, 250] {
            assert!((value(1.0, x) - value(4.0, x)).abs() < 1e-3);
        }
    }
}
