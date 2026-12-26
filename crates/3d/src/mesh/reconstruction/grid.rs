//! Regular grids over the unit cube, for the Poisson reconstruction.

use rayon::prelude::*;

/// A grid over the unit cube. Along the `staggered` axis the values are on the
/// `cells + 1` borders of the cells, along the others in their centres.
pub(super) struct Grid {
    pub(super) cells: usize,
    staggered: Option<usize>,
    pub(super) size: [usize; 3],
    pub(super) values: Vec<f32>,
}

/// The first of the three nodes that a quadratic B-spline around `t` reaches,
/// and its weights.
fn spline(t: f32) -> (isize, [f32; 3]) {
    let nearest = (t + 0.5).floor();
    let f = t - nearest;
    let weights = [
        0.5 * (0.5 - f) * (0.5 - f),
        0.75 - f * f,
        0.5 * (0.5 + f) * (0.5 + f),
    ];
    (nearest as isize - 1, weights)
}

impl Grid {
    /// Values in the centres of the cells.
    pub(super) fn from_values(cells: usize, values: Vec<f32>) -> Self {
        Self {
            cells,
            staggered: None,
            size: [cells; 3],
            values,
        }
    }

    pub(super) fn new(cells: usize, staggered: Option<usize>) -> Self {
        let size = std::array::from_fn(|axis| cells + usize::from(staggered == Some(axis)));
        Self {
            cells,
            staggered,
            size,
            values: vec![0.0; size.iter().product()],
        }
    }

    /// The nodes around a position, per axis.
    fn stencil(&self, position: &[f32; 3]) -> [(isize, [f32; 3]); 3] {
        std::array::from_fn(|axis| {
            let offset = if self.staggered == Some(axis) {
                0.0
            } else {
                0.5
            };
            spline(position[axis] * self.cells as f32 - offset)
        })
    }

    /// Add the `value` of each sample `0..positions.len()`, spread by a quadratic
    /// B-spline. The positions must be in the order of their last coordinate.
    ///
    /// In parallel over layers, each of which looks up the samples that reach
    /// it. They come in the same order for any division into layers, so the
    /// result does not depend on the number of threads.
    pub(super) fn splat(&mut self, positions: &[[f32; 3]], value: impl Fn(usize) -> f32 + Sync) {
        let layers: Vec<isize> = positions
            .par_iter()
            .map(|position| self.stencil(position)[2].0)
            .collect();
        let [nx, ny, _] = self.size;
        let mut values = std::mem::take(&mut self.values);
        values
            .par_chunks_mut(nx * ny)
            .enumerate()
            .for_each(|(iz, plane)| {
                let iz = iz as isize;
                let from = layers.partition_point(|&l| l < iz - 2);
                let to = layers.partition_point(|&l| l <= iz);
                for i in from..to {
                    let v = value(i);
                    if v == 0.0 {
                        continue;
                    }
                    let [(x0, wx), (y0, wy), (z0, wz)] = self.stencil(&positions[i]);
                    let v = v * wz[(iz - z0) as usize];
                    for (iy, wy) in (y0..).zip(wy) {
                        if iy < 0 || iy >= ny as isize {
                            continue;
                        }
                        for (ix, wx) in (x0..).zip(wx) {
                            if ix >= 0 && ix < nx as isize {
                                plane[iy as usize * nx + ix as usize] += v * wy * wx;
                            }
                        }
                    }
                }
            });
        self.values = values;
    }

    /// The values around a position, weighted by a quadratic B-spline. Outside
    /// the grid the nearest value counts.
    pub(super) fn read(&self, position: &[f32; 3]) -> f32 {
        let [nx, ny, nz] = self.size;
        let [(x0, wx), (y0, wy), (z0, wz)] = self.stencil(position);
        let inside = |i: isize, n: usize| i.clamp(0, n as isize - 1) as usize;
        let mut sum = 0.0;
        for (iz, wz) in (z0..).zip(wz) {
            for (iy, wy) in (y0..).zip(wy) {
                let row = (inside(iz, nz) * ny + inside(iy, ny)) * nx;
                for (ix, wx) in (x0..).zip(wx) {
                    sum += self.values[row + inside(ix, nx)] * wx * wy * wz;
                }
            }
        }
        sum
    }

    /// Add the values of a grid with half as many cells per side, interpolated.
    pub(super) fn add_upsampled(&mut self, coarse: &Self) {
        // The two coarse nodes next to each fine one, per axis.
        let tables: [Vec<[(usize, f32); 2]>; 3] = std::array::from_fn(|axis| {
            let last = coarse.size[axis] - 1;
            (0..self.size[axis])
                .map(|i| {
                    if self.staggered == Some(axis) {
                        [(i / 2, 0.5), (i.div_ceil(2), 0.5)]
                    } else {
                        let other = if i % 2 == 0 {
                            (i / 2).saturating_sub(1)
                        } else {
                            (i / 2 + 1).min(last)
                        };
                        [(i / 2, 0.75), (other, 0.25)]
                    }
                })
                .collect()
        });
        let [nx, ny, _] = self.size;
        let [cx, cy, _] = coarse.size;
        let [table_x, table_y, table_z] = &tables;
        self.values
            .par_chunks_mut(nx * ny)
            .zip(table_z)
            .for_each(|(plane, z)| {
                let mut row = vec![0.0; cx];
                for (fine, y) in plane.chunks_mut(nx).zip(table_y) {
                    row.fill(0.0);
                    for &(iz, wz) in z {
                        for &(iy, wy) in y {
                            let start = (iz * cy + iy) * cx;
                            let w = wz * wy;
                            for (sum, v) in row.iter_mut().zip(&coarse.values[start..]) {
                                *sum += w * v;
                            }
                        }
                    }
                    for (v, &[(a, wa), (b, wb)]) in fine.iter_mut().zip(table_x) {
                        *v += wa * row[a] + wb * row[b];
                    }
                }
            });
    }

    /// Linear interpolation between the centres of the cells.
    pub(super) fn interpolate(&self, position: &[f32; 3]) -> f32 {
        let last = self.cells - 1;
        let [x, y, z] = position.map(|p| {
            let t = (p * self.cells as f32 - 0.5).clamp(0.0, last as f32);
            let low = (t as usize).min(last.saturating_sub(1));
            [
                (low, 1.0 - (t - low as f32)),
                ((low + 1).min(last), t - low as f32),
            ]
        });
        let mut sum = 0.0;
        for (iz, wz) in z {
            for (iy, wy) in y {
                for (ix, wx) in x {
                    let i = (iz * self.cells + iy) * self.cells + ix;
                    sum += self.values[i] * wx * wy * wz;
                }
            }
        }
        sum
    }
}
