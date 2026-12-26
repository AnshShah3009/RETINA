//! From XFeat's three coarse maps to keypoints.
//!
//! The network works on cells of 8x8 pixels. For every cell it gives 65 logits
//! (one per pixel, and one for "no keypoint here"), a reliability, and one
//! descriptor. Keypoints are the local maxima of the pixel probabilities;
//! descriptors and reliabilities are interpolated between the cells, as in the
//! authors' code (Potje et al., "XFeat", CVPR 2024) and in OpenCV's `cv::XFeat`.

use super::{Candidate, normalize, wrong_output};
use crate::tensor::NamedTensor;
use cv_core::{Error, Result};
use rayon::prelude::*;

/// Side of a cell in pixels.
const CELL: usize = 8;
const PIXELS: usize = CELL * CELL;
/// A keypoint is the largest probability within this many pixels.
const RADIUS: usize = 2;

/// A `[1, channels, height, width]` map, or the same with the channels last.
struct Map<'a> {
    values: &'a [f32],
    channels: usize,
    height: usize,
    width: usize,
    channels_last: bool,
}

impl<'a> Map<'a> {
    /// `cells` is the height and width that the map must have. It tells the two
    /// layouts apart; `prefer_last` decides when it cannot.
    fn new(t: &'a NamedTensor, cells: (usize, usize), prefer_last: bool) -> Result<Self> {
        let &[1, a, b, c] = t.shape() else {
            return Err(wrong_output(t));
        };
        let (channels, channels_last) = match ((b, c) == cells, (a, b) == cells) {
            (true, true) => (a, prefer_last),
            (true, false) => (a, false),
            (false, true) => (c, true),
            (false, false) => return Err(wrong_output(t)),
        };
        if t.data().is_empty() {
            return Err(wrong_output(t));
        }
        Ok(Self {
            values: t.as_slice::<f32>().ok_or_else(|| wrong_output(t))?,
            channels,
            height: cells.0,
            width: cells.1,
            channels_last,
        })
    }

    /// Where the values of one cell start, and the distance between them.
    fn cell(&self, y: usize, x: usize) -> (usize, usize) {
        let cell = y * self.width + x;
        if self.channels_last {
            (cell * self.channels, 1)
        } else {
            (cell, self.height * self.width)
        }
    }

    fn channel_values(&self, y: usize, x: usize) -> impl Iterator<Item = f32> + '_ {
        let (start, step) = self.cell(y, x);
        let values = self.values[start..].iter().step_by(step);
        values.take(self.channels).copied()
    }

    /// One over the length of every cell's vector.
    fn inverse_norms(&self) -> Vec<f32> {
        let norm = |cell| {
            let squares = self.channel_values(cell / self.width, cell % self.width);
            1.0 / squares.map(|v| v * v).sum::<f32>().sqrt().max(1e-12)
        };
        let cells = 0..self.height * self.width;
        cells.into_par_iter().map(norm).collect()
    }
}

/// The three maps of a run on an input of `height` x `width` pixels.
pub(super) struct DenseMaps<'a> {
    logits: Map<'a>,
    reliability: Map<'a>,
    descriptors: Map<'a>,
}

impl<'a> DenseMaps<'a> {
    /// Tell the maps apart by their channels: 65, 1, and the descriptor length.
    pub fn new(outputs: &'a [NamedTensor], (height, width): (usize, usize)) -> Result<Self> {
        let cells = (height / CELL, width / CELL);
        let maps = |prefer_last| -> Result<Vec<Map<'a>>> {
            outputs
                .iter()
                .map(|t| Map::new(t, cells, prefer_last))
                .collect()
        };
        let is_logits = |m: &Map| m.channels == PIXELS + 1;
        // With as many cells in a row as a descriptor has values, only the
        // layout of the logits tells the layout of the descriptors.
        let last = maps(false)?.iter().any(|m| is_logits(m) && m.channels_last);
        let (mut logits, mut reliability, mut descriptors) = (None, None, None);
        for map in maps(last)? {
            let role = match map.channels {
                _ if is_logits(&map) => &mut logits,
                1 => &mut reliability,
                _ => &mut descriptors,
            };
            *role = Some(map);
        }
        match (logits, reliability, descriptors) {
            (Some(logits), Some(reliability), Some(descriptors)) => Ok(Self {
                logits,
                reliability,
                descriptors,
            }),
            _ => Err(Error::RuntimeError(format!(
                "expected maps with 65 channels, with 1 channel, and with a descriptor, got {:?}",
                outputs.iter().map(NamedTensor::shape).collect::<Vec<_>>()
            ))),
        }
    }

    /// Length of a descriptor.
    pub fn descriptor_len(&self) -> usize {
        self.descriptors.channels
    }

    /// The pixels that are more likely to be a keypoint than `threshold` and
    /// than all their neighbours, row by row.
    pub fn candidates(&self, threshold: f32) -> Vec<Candidate> {
        let heat = self.probabilities();
        let (height, width) = (self.logits.height * CELL, self.logits.width * CELL);
        let is_peak = |y: usize, x: usize, value: f32| {
            let columns = x.saturating_sub(RADIUS)..(x + RADIUS + 1).min(width);
            let mut rows = y.saturating_sub(RADIUS)..(y + RADIUS + 1).min(height);
            rows.all(|y| {
                heat[y * width..][columns.clone()]
                    .iter()
                    .all(|&v| v <= value)
            })
        };
        // The reference reads the probability at a slightly wrong place, which
        // is outside the image for the last row and column: no keypoints there.
        let rows = (0..height.saturating_sub(1)).into_par_iter();
        let found = rows.flat_map_iter(|y| {
            let is_peak = &is_peak;
            let row = heat[y * width..][..width - 1].iter().enumerate();
            row.filter(move |&(x, &value)| value > threshold && is_peak(y, x, value))
                .map(move |(x, &value)| {
                    let (x, y) = (x as f32, y as f32);
                    let score = value * self.reliability_at(x, y);
                    Candidate {
                        x,
                        y,
                        score,
                        row: 0,
                    }
                })
        });
        found.filter(|c| c.score > 0.0).collect()
    }

    /// The probability of a keypoint at every pixel: a softmax per cell, spread
    /// over its 8x8 pixels.
    fn probabilities(&self) -> Vec<f32> {
        let width = self.logits.width * CELL;
        let mut heat = vec![0.0; self.logits.height * CELL * width];
        let rows_of_cells = heat.par_chunks_mut(CELL * width).enumerate();
        rows_of_cells.for_each(|(cell_y, rows)| {
            for cell_x in 0..self.logits.width {
                let mut cell = [0.0f32; PIXELS + 1];
                for (to, v) in cell
                    .iter_mut()
                    .zip(self.logits.channel_values(cell_y, cell_x))
                {
                    *to = v;
                }
                let max = cell.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                cell.iter_mut().for_each(|v| *v = (*v - max).exp());
                let sum: f32 = cell.iter().sum();
                for (i, p) in cell[..PIXELS].iter().enumerate() {
                    rows[i / CELL * width + cell_x * CELL + i % CELL] = p / sum;
                }
            }
        });
        heat
    }

    /// Where a pixel lies between the cells. This is `grid_sample` without
    /// `align_corners` at a position normalised by `size - 1`, the combination
    /// that XFeat was trained with.
    fn cell_position(&self, x: f32, y: f32) -> (f32, f32) {
        let along =
            |position: f32, cells: usize| position * cells as f32 / (cells * CELL - 1) as f32 - 0.5;
        (along(x, self.logits.width), along(y, self.logits.height))
    }

    fn reliability_at(&self, x: f32, y: f32) -> f32 {
        let (x, y) = self.cell_position(x, y);
        let linear = |t: f32| [1.0 - t, t];
        let cells = self.cells_around(x, y, 0, linear);
        cells
            .map(|(cy, cx, weight)| {
                weight * self.reliability.values[cy * self.reliability.width + cx]
            })
            .sum()
    }

    /// The `N` x `N` cells around a position that lie inside the map, as row,
    /// column and weight. `before` is how many come before the one that holds
    /// the position.
    fn cells_around<const N: usize>(
        &self,
        x: f32,
        y: f32,
        before: isize,
        weights: fn(f32) -> [f32; N],
    ) -> impl Iterator<Item = (usize, usize, f32)> {
        let axis = |position: f32, size: usize| {
            let first = position.floor() as isize - before;
            let weights = weights(position - position.floor());
            (0..N).filter_map(move |i| {
                let cell = usize::try_from(first + i as isize).ok()?;
                (cell < size).then_some((cell, weights[i]))
            })
        };
        let columns = axis(x, self.logits.width);
        axis(y, self.logits.height)
            .flat_map(move |(cy, wy)| columns.clone().map(move |(cx, wx)| (cy, cx, wy * wx)))
    }

    /// The unit descriptors at the candidates, one row each, interpolated from
    /// the cells' unit descriptors with bicubic weights.
    pub fn descriptors(&self, points: &[Candidate]) -> Vec<f32> {
        let map = &self.descriptors;
        let inverse_norms = map.inverse_norms();
        let mut out = vec![0.0; points.len() * map.channels];
        let rows = out.par_chunks_mut(map.channels).zip(points);
        rows.for_each(|(row, point)| {
            let (x, y) = self.cell_position(point.x, point.y);
            for (cy, cx, weight) in self.cells_around(x, y, 1, cubic_weights) {
                let weight = weight * inverse_norms[cy * map.width + cx];
                for (to, v) in row.iter_mut().zip(map.channel_values(cy, cx)) {
                    *to += weight * v;
                }
            }
            normalize(row);
        });
        out
    }
}

/// Weights of the four samples around a position `t` past the second one, with
/// the constant -0.75 of PyTorch and OpenCV.
fn cubic_weights(t: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let near = |d: f32| ((A + 2.0) * d - (A + 3.0)) * d * d + 1.0;
    let far = |d: f32| ((A * d - 5.0 * A) * d + 8.0 * A) * d - 4.0 * A;
    [far(1.0 + t), near(t), near(1.0 - t), far(2.0 - t)]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(shape: [usize; 4], values: Vec<f32>) -> NamedTensor {
        NamedTensor::new("map", shape, values).unwrap()
    }

    /// Maps of 2x3 cells whose logits are `high` at the given pixels, whose
    /// reliability is 0.5, and whose descriptor is `[1 + column, 1 + row]`.
    fn maps(peaks: &[(usize, usize)], high: f32, last: bool) -> Vec<NamedTensor> {
        let (h, w) = (2, 3);
        let place = |channels: usize, c: usize, y: usize, x: usize| {
            if last {
                (y * w + x) * channels + c
            } else {
                (c * h + y) * w + x
            }
        };
        let shape = |c| if last { [1, h, w, c] } else { [1, c, h, w] };
        let mut logits = vec![0.0; 65 * h * w];
        for &(x, y) in peaks {
            logits[place(65, y % 8 * 8 + x % 8, y / 8, x / 8)] = high;
        }
        let mut descriptors = vec![0.0; 2 * h * w];
        for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
            descriptors[place(2, 0, y, x)] = 1.0 + x as f32;
            descriptors[place(2, 1, y, x)] = 1.0 + y as f32;
        }
        vec![
            tensor(shape(2), descriptors),
            tensor(shape(65), logits),
            tensor([1, 1, h, w], vec![0.5; h * w]),
        ]
    }

    #[test]
    fn peaks_have_the_softmax_probability_times_the_reliability() {
        for last in [false, true] {
            let outputs = maps(&[(11, 5), (3, 12)], 5.0, last);
            let maps = DenseMaps::new(&outputs, (16, 24)).unwrap();
            let found = maps.candidates(0.05);
            let positions: Vec<_> = found.iter().map(|c| (c.x, c.y)).collect();
            assert_eq!(positions, [(11.0, 5.0), (3.0, 12.0)]);
            // One logit of 5 and 64 of 0.
            let probability = 5.0f32.exp() / (5.0f32.exp() + 64.0);
            // The second peak is at column 3 * 3 / 23 - 0.5 = -0.109 and row
            // 12 * 2 / 15 - 0.5 = 1.1 of the cells. Outside the map is zero.
            let inside = (1.0 - 0.108_695_65) * 0.9;
            let expected = [0.5 * probability, 0.5 * probability * inside];
            for (c, expected) in found.iter().zip(expected) {
                assert!((c.score - expected).abs() < 1e-6, "{} {expected}", c.score);
            }
        }
    }

    #[test]
    fn the_weaker_of_two_close_peaks_and_the_last_row_and_column_are_dropped() {
        let mut outputs = maps(&[(9, 4), (16, 4), (23, 9), (12, 15)], 5.0, false);
        // Two pixels right of the first peak, and a little lower.
        let mut logits = outputs[1].as_slice::<f32>().unwrap().to_vec();
        logits[(4 * 8 + 3) * 6 + 1] = 4.9;
        outputs[1] = tensor([1, 65, 2, 3], logits);
        let maps = DenseMaps::new(&outputs, (16, 24)).unwrap();
        let positions: Vec<_> = maps.candidates(0.05).iter().map(|c| (c.x, c.y)).collect();
        assert_eq!(positions, [(9.0, 4.0), (16.0, 4.0)]);
    }

    /// Expected values from PyTorch's definition, worked out by hand in f64.
    #[test]
    fn descriptors_are_bicubic_between_unit_vectors() {
        for last in [false, true] {
            let outputs = maps(&[], 0.0, last);
            let maps = DenseMaps::new(&outputs, (16, 24)).unwrap();
            let point = Candidate {
                x: 11.0,
                y: 5.0,
                score: 1.0,
                row: 0,
            };
            let got = maps.descriptors(&[point]);

            let cubic = |d: f64| match d.abs() {
                d if d < 1.0 => 1.25 * d.powi(3) - 2.25 * d.powi(2) + 1.0,
                d if d < 2.0 => -0.75 * d.powi(3) + 3.75 * d.powi(2) - 6.0 * d + 3.0,
                _ => 0.0,
            };
            let (px, py) = (11.0 * 3.0 / 23.0 - 0.5, 5.0 * 2.0 / 15.0 - 0.5);
            let mut sum = [0.0f64; 2];
            for (y, x) in (0..2).flat_map(|y| (0..3).map(move |x| (y as f64, x as f64))) {
                let weight = cubic(px - x) * cubic(py - y) / (1.0 + x).hypot(1.0 + y);
                sum[0] += weight * (1.0 + x);
                sum[1] += weight * (1.0 + y);
            }
            let length = sum[0].hypot(sum[1]);
            for (got, sum) in got.iter().zip(sum) {
                let expected = sum / length;
                assert!(
                    (f64::from(*got) - expected).abs() < 1e-6,
                    "{got} {expected}"
                );
            }
        }
    }

    #[test]
    fn a_square_of_as_many_cells_as_descriptor_values_is_read_right() {
        // 8x8 cells with descriptors of 8 values: only the logits tell that the
        // channels come last. Cell (row 0, column 1) has the first unit vector.
        let mut descriptors = vec![0.0; 8 * 8 * 8];
        for cell in 0..64 {
            descriptors[cell * 8 + cell % 8] = 1.0;
        }
        let outputs = [
            tensor([1, 8, 8, 8], descriptors),
            tensor([1, 8, 8, 65], vec![0.0; 65 * 64]),
            tensor([1, 1, 8, 8], vec![1.0; 64]),
        ];
        let maps = DenseMaps::new(&outputs, (64, 64)).unwrap();
        assert_eq!(maps.descriptor_len(), 8);
        let second_cell: Vec<f32> = maps.descriptors.channel_values(3, 1).collect();
        assert_eq!(second_cell, [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn maps_of_another_network_are_an_error() {
        let mut outputs = maps(&[], 0.0, false);
        assert!(DenseMaps::new(&outputs, (32, 24)).is_err());
        outputs.pop();
        assert!(DenseMaps::new(&outputs, (16, 24)).is_err());

        // No channels, and an input that is narrower than one cell.
        for (cells, channels) in [([2, 3], 0), ([2, 0], 2)] {
            let empty = |c: usize| {
                let shape = [1, c, cells[0], cells[1]];
                tensor(shape, vec![0.0; shape.iter().product()])
            };
            let outputs = [empty(channels), empty(65), empty(1)];
            let size = (cells[0] * 8 + 4, cells[1] * 8 + 4);
            assert!(DenseMaps::new(&outputs, size).is_err(), "{cells:?}");
        }
    }
}
