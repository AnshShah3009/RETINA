//! Pasting images into the panorama without visible seams.

use image::RgbImage;
use rayon::prelude::*;

use super::projection::Rect;

/// Values with `C` channels, row by row.
#[derive(Debug, Clone)]
struct Layer<const C: usize> {
    w: usize,
    h: usize,
    data: Vec<f32>,
}

impl<const C: usize> Layer<C> {
    fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![0.0; C * w * h],
        }
    }

    /// Half as large after a blur with `[1, 4, 6, 4, 1] / 16`. Both sides must
    /// be even.
    fn halved(&self) -> Self {
        let mut out = Self::new(self.w / 2, self.h / 2);
        let (w, h) = (self.w, self.h);
        out.data
            .par_chunks_mut(C * out.w)
            .enumerate()
            .for_each_init(
                || vec![0.0f32; C * w],
                |line, (y, row)| {
                    let source = |d: usize| {
                        let y = (2 * y + d).saturating_sub(2).min(h - 1);
                        &self.data[C * w * y..][..C * w]
                    };
                    let rows = [source(0), source(1), source(2), source(3), source(4)];
                    for (i, v) in line.iter_mut().enumerate() {
                        *v = 0.0625 * (rows[0][i] + rows[4][i])
                            + 0.25 * (rows[1][i] + rows[3][i])
                            + 0.375 * rows[2][i];
                    }
                    let blur = |x: usize| -> [f32; C] {
                        let at = |d: usize| C * (2 * x + d).saturating_sub(2).min(w - 1);
                        let at = [at(0), at(1), at(2), at(3), at(4)];
                        std::array::from_fn(|c| {
                            0.0625 * (line[at[0] + c] + line[at[4] + c])
                                + 0.25 * (line[at[1] + c] + line[at[3] + c])
                                + 0.375 * line[at[2] + c]
                        })
                    };
                    let pixels = row.as_chunks_mut::<C>().0;
                    let last = pixels.len() - 1;
                    pixels[0] = blur(0);
                    pixels[last] = blur(last);
                    // The same without the checks for the border.
                    let near = line.as_chunks::<C>().0;
                    for (pixel, near) in pixels[1.min(last)..last]
                        .iter_mut()
                        .zip(near.windows(5).step_by(2))
                    {
                        for c in 0..C {
                            pixel[c] = 0.0625 * (near[0][c] + near[4][c])
                                + 0.25 * (near[1][c] + near[3][c])
                                + 0.375 * near[2][c];
                        }
                    }
                },
            );
        out
    }

    /// Adds `sign` times `small`, enlarged to twice its size.
    fn add_doubled(&mut self, small: &Self, sign: f32) {
        let (w, h) = (small.w, small.h);
        self.data
            .par_chunks_mut(C * self.w)
            .enumerate()
            .for_each_init(
                || vec![0.0f32; C * w],
                |line, (y, row)| {
                    let source = |y: usize| &small.data[C * w * y.min(h - 1)..][..C * w];
                    let (middle, below) = (source(y / 2), source(y / 2 + 1));
                    if y % 2 == 0 {
                        let above = source((y / 2).saturating_sub(1));
                        for (i, v) in line.iter_mut().enumerate() {
                            *v = sign * (0.125 * (above[i] + below[i]) + 0.75 * middle[i]);
                        }
                    } else {
                        for (i, v) in line.iter_mut().enumerate() {
                            *v = sign * 0.5 * (middle[i] + below[i]);
                        }
                    }
                    let near = line.as_chunks::<C>().0;
                    for (x, pair) in row.chunks_exact_mut(2 * C).enumerate() {
                        let before = &near[x.saturating_sub(1)];
                        let here = &near[x];
                        let after = &near[(x + 1).min(w - 1)];
                        let (even, odd) = pair.split_at_mut(C);
                        for c in 0..C {
                            even[c] += 0.125 * (before[c] + after[c]) + 0.75 * here[c];
                            odd[c] += 0.5 * (here[c] + after[c]);
                        }
                    }
                },
            );
    }
}

/// A weighted mean of images, separately for coarse and for fine detail
/// (Burt and Adelson, "A multiresolution spline with application to image
/// mosaics", 1983). Without bands it is a plain weighted mean.
pub(super) struct Blend {
    rect: Rect,
    bands: u32,
    sums: Vec<Layer<3>>,
    weights: Vec<Layer<1>>,
}

impl Blend {
    /// A panorama that fills `rect`.
    pub fn new(rect: Rect, bands: u32) -> Self {
        // More bands than halvings of the panorama do nothing.
        let bands = bands.min(rect.w.max(rect.h).ilog2());
        let round = |n: usize| n.next_multiple_of(1 << bands);
        let (w, h) = (round(rect.w), round(rect.h));
        Self {
            rect,
            bands,
            sums: (0..=bands).map(|l| Layer::new(w >> l, h >> l)).collect(),
            weights: (0..=bands).map(|l| Layer::new(w >> l, h >> l)).collect(),
        }
    }

    /// The pixels that [`Blend::add`] needs of an image with weights in `rect`.
    pub fn needed(&self, rect: &Rect) -> Rect {
        let block = 1i64 << self.bands;
        // The filters of all levels together reach three blocks far.
        let reach = if self.bands == 0 { 0 } else { 3 * block };
        let side = |start: i64, end: i64, origin: i64, length: usize| {
            let low = (start - origin - reach).div_euclid(block) * block;
            let high = (end - origin + reach + block - 1).div_euclid(block) * block;
            (low.max(0), high.min(length as i64))
        };
        let full = &self.sums[0];
        let (x0, x1) = side(rect.x, rect.right(), self.rect.x, full.w);
        let (y0, y1) = side(rect.y, rect.bottom(), self.rect.y, full.h);
        Rect {
            x: x0 + self.rect.x,
            y: y0 + self.rect.y,
            w: (x1 - x0) as usize,
            h: (y1 - y0) as usize,
        }
    }

    /// Adds an image, three values per pixel, with one weight per pixel.
    /// `rect` comes from [`Blend::needed`].
    pub fn add(&mut self, rect: &Rect, rgb: Vec<f32>, weights: Vec<f32>) {
        let (w, h) = (rect.w, rect.h);
        let mut image = Layer::<3> { w, h, data: rgb };
        let mut weight = Layer::<1> {
            w,
            h,
            data: weights,
        };
        let x = (rect.x - self.rect.x) as usize;
        let y = (rect.y - self.rect.y) as usize;
        for level in 0..=self.bands {
            let next = (level < self.bands).then(|| (image.halved(), weight.halved()));
            if let Some((coarse, _)) = &next {
                image.add_doubled(coarse, -1.0);
            }
            let sums = &mut self.sums[level as usize];
            let totals = &mut self.weights[level as usize];
            let (x, y, wide) = (x >> level, y >> level, sums.w);
            let band = y * wide..(y + image.h) * wide;
            sums.data[3 * band.start..3 * band.end]
                .par_chunks_mut(3 * wide)
                .zip(totals.data[band].par_chunks_mut(wide))
                .zip(
                    image
                        .data
                        .par_chunks(3 * image.w)
                        .zip(weight.data.par_chunks(image.w)),
                )
                .for_each(|((sums, totals), (rgb, weights))| {
                    let sums = sums[3 * x..].as_chunks_mut::<3>().0;
                    let rgb = rgb.as_chunks::<3>().0;
                    for (i, (sum, total)) in sums.iter_mut().zip(&mut totals[x..]).enumerate() {
                        let Some(&weight) = weights.get(i) else { break };
                        *total += weight;
                        for c in 0..3 {
                            sum[c] += weight * rgb[i][c];
                        }
                    }
                });
            if let Some((coarse, coarse_weight)) = next {
                (image, weight) = (coarse, coarse_weight);
            }
        }
    }

    /// The panorama, black where `covered` is false.
    pub fn finish(mut self, covered: impl Fn(usize) -> bool + Sync) -> RgbImage {
        for (sums, weights) in self.sums.iter_mut().zip(&self.weights) {
            sums.data
                .par_chunks_mut(3 * 1024)
                .zip(weights.data.par_chunks(1024))
                .for_each(|(sums, weights)| {
                    for (sum, weight) in sums.as_chunks_mut::<3>().0.iter_mut().zip(weights) {
                        let scale = if *weight > 1e-6 { 1.0 / weight } else { 0.0 };
                        sum.iter_mut().for_each(|v| *v *= scale);
                    }
                });
        }
        self.weights.clear();
        while self.sums.len() > 1 {
            let coarse = self.sums.pop();
            if let (Some(coarse), Some(fine)) = (coarse, self.sums.last_mut()) {
                fine.add_doubled(&coarse, 1.0);
            }
        }
        let Rect { w, h, .. } = self.rect;
        let full = &self.sums[0];
        let mut out = vec![0u8; 3 * w * h];
        out.par_chunks_mut(3 * w).enumerate().for_each(|(y, row)| {
            let from = &full.data[3 * full.w * y..][..3 * w];
            for (x, pixel) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                if covered(y * w + x) {
                    *pixel = std::array::from_fn(|c| (from[3 * x + c] + 0.5) as u8);
                }
            }
        });
        RgbImage::from_raw(w as u32, h as u32, out).unwrap_or_default()
    }
}

/// Averages every pixel with those up to `radius` away in both directions,
/// twice, which gives a smooth slope.
pub(super) fn soften(values: &mut Vec<f32>, w: usize, h: usize, radius: usize) {
    if radius == 0 || w == 0 || h == 0 {
        return;
    }
    let blur = |from: &[f32], length: usize| -> Vec<f32> {
        let mut out = vec![0.0; from.len()];
        out.par_chunks_mut(length)
            .zip(from.par_chunks(length))
            .for_each(|(out, line)| {
                let at = |i: i64| line[i.clamp(0, length as i64 - 1) as usize];
                let r = radius as i64;
                // Whole numbers of 1/4096, so that nothing adds up.
                let units = |v: f32| (v * 4096.0).round() as i64;
                let mut sum: i64 = (-r..=r).map(|i| units(at(i))).sum();
                for (i, out) in out.iter_mut().enumerate() {
                    *out = sum as f32 / (4096 * (2 * r + 1)) as f32;
                    sum += units(at(i as i64 + r + 1)) - units(at(i as i64 - r));
                }
            });
        out
    };
    let flipped = |from: &[f32], w: usize| -> Vec<f32> {
        let h = from.len() / w;
        let mut out = vec![0.0; from.len()];
        out.par_chunks_mut(h).enumerate().for_each(|(x, column)| {
            for (y, v) in column.iter_mut().enumerate() {
                *v = from[y * w + x];
            }
        });
        out
    };
    for _ in 0..2 {
        let rows = flipped(&blur(values, w), w);
        *values = flipped(&blur(&rows, h), h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RECT: Rect = Rect {
        x: -7,
        y: 3,
        w: 150,
        h: 90,
    };

    /// A picture with coarse and fine detail.
    fn color(x: i64, y: i64) -> [f32; 3] {
        let (x, y) = (x as f32, y as f32);
        let coarse = 40.0 * (x / 30.0).sin() + 30.0 * (y / 17.0).cos();
        [
            120.0 + coarse,
            120.0 - coarse,
            120.0 + 25.0 * ((x * 1.3).sin() * (y * 0.9).sin()),
        ]
    }

    fn paste(blend: &mut Blend, columns: std::ops::Range<i64>, offset: f32) {
        let own = Rect {
            x: columns.start,
            w: (columns.end - columns.start) as usize,
            ..RECT
        };
        let rect = blend.needed(&own);
        let (mut rgb, mut weights) = (Vec::new(), Vec::new());
        for y in rect.y..rect.bottom() {
            for x in rect.x..rect.right() {
                rgb.extend(color(x, y).map(|v| v + offset));
                weights.push(f32::from(u8::from(
                    columns.contains(&x) && y < RECT.bottom(),
                )));
            }
        }
        blend.add(&rect, rgb, weights);
    }

    #[test]
    fn images_that_agree_come_back_unchanged() {
        for bands in [0, 1, 5, 30] {
            let mut blend = Blend::new(RECT, bands);
            paste(&mut blend, -7..60, 0.0);
            paste(&mut blend, 60..143, 0.0);
            let out = blend.finish(|_| true);
            for (x, y, pixel) in out.enumerate_pixels() {
                let want = color(i64::from(x) + RECT.x, i64::from(y) + RECT.y);
                for c in 0..3 {
                    let error = (f32::from(pixel[c]) - want[c]).abs();
                    assert!(error < 0.51, "{bands} bands at {x}, {y}: {error}");
                }
            }
        }
    }

    #[test]
    fn a_step_in_brightness_becomes_a_slope_and_detail_stays() {
        let mut blend = Blend::new(RECT, 5);
        paste(&mut blend, -7..68, 0.0);
        paste(&mut blend, 68..143, 24.0);
        let out = blend.finish(|_| true);
        let added = |x: u32| -> f32 {
            let sum = (0..RECT.h as u32).map(|y| {
                let want = color(i64::from(x) + RECT.x, i64::from(y) + RECT.y);
                f32::from(out.get_pixel(x, y)[0]) - want[0]
            });
            sum.sum::<f32>() / RECT.h as f32
        };
        let slope: Vec<f32> = (0..149).map(|x| added(x + 1) - added(x)).collect();
        // The seam is at column 75. A hard one would be a step of 24.
        let steepest = slope.iter().copied().fold(0.0, f32::max);
        assert!(steepest < 1.5, "{steepest}");
        assert!(added(3) < 3.0 && added(146) > 21.0);
        assert!((added(74) + added(75) - 24.0).abs() < 1.5);
    }

    #[test]
    fn uncovered_pixels_are_black() {
        let mut blend = Blend::new(RECT, 3);
        paste(&mut blend, -7..143, 0.0);
        let out = blend.finish(|i| i % 2 == 0);
        assert!(
            out.pixels()
                .enumerate()
                .all(|(i, p)| (p.0 == [0; 3]) == (i % 2 == 1))
        );
    }

    #[test]
    fn softening_keeps_the_sum_and_spreads_an_edge() {
        let (w, h) = (40, 30);
        let mut values: Vec<f32> = (0..w * h)
            .map(|i| f32::from(u8::from(i % w >= 20)))
            .collect();
        soften(&mut values, w, h, 4);
        let row = &values[10 * w..11 * w];
        assert!(row[11].abs() < 1e-3 && (row[28] - 1.0).abs() < 1e-3);
        assert!((row[19] + row[20] - 1.0).abs() < 1e-3);
        assert!(row.windows(2).all(|p| p[1] >= p[0]));
    }
}
