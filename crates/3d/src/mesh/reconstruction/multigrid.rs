//! Multigrid solver for the Poisson equation on a cube of cells.

use super::grid::Grid;
use rayon::prelude::*;

/// Cycles on each grid. One reduces the error about tenfold, and the solution
/// of the coarser grid is a start that is already close.
const CYCLES: usize = 3;

/// Sweeps of the smoother before and after each correction.
const SWEEPS: usize = 2;

/// Solve `sum over the neighbours j of i (x[j] - x[i]) = b[i]`: the Poisson
/// equation with the right-hand side times the square of the cell size, where
/// nothing flows through the walls.
///
/// `b` has `cells^3` values, `cells` a power of 2, that must add up to 0. The
/// solution is determined up to a constant. Full multigrid: solved on the
/// coarsest grid first, each solution being the start on the next finer one.
pub(super) fn solve_poisson(b: Vec<f32>, cells: usize) -> Grid {
    let mut b = Grid::from_values(cells, b);
    let mean = b.values.iter().map(|&v| f64::from(v)).sum::<f64>() / b.values.len() as f64;
    b.values.iter_mut().for_each(|v| *v -= mean as f32);
    solve(&b)
}

fn solve(b: &Grid) -> Grid {
    let mut x = Grid::new(b.cells, None);
    if b.cells <= 4 {
        (0..50).for_each(|_| smooth(&mut x, b));
        return x;
    }
    x.add_upsampled(&solve(&restrict(b)));
    (0..CYCLES).for_each(|_| cycle(&mut x, b));
    x
}

/// One V-cycle.
fn cycle(x: &mut Grid, b: &Grid) {
    if b.cells <= 4 {
        (0..20).for_each(|_| smooth(x, b));
        return;
    }
    (0..SWEEPS).for_each(|_| smooth(x, b));
    let coarse_b = restrict(&residual(x, b));
    let mut correction = Grid::new(coarse_b.cells, None);
    cycle(&mut correction, &coarse_b);
    x.add_upsampled(&correction);
    (0..SWEEPS).for_each(|_| smooth(x, b));
}

/// The right-hand side for a grid with half as many cells per side: the mean of
/// eight cells, times four for the larger cell size.
fn restrict(b: &Grid) -> Grid {
    let (n, half) = (b.cells, b.cells / 2);
    let mut coarse = Grid::new(half, None);
    coarse
        .values
        .par_chunks_mut(half * half)
        .enumerate()
        .for_each(|(z, plane)| {
            for (y, row) in plane.chunks_mut(half).enumerate() {
                for (dz, dy) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let start = ((2 * z + dz) * n + 2 * y + dy) * n;
                    let pairs = b.values[start..start + n].as_chunks::<2>().0;
                    for (sum, pair) in row.iter_mut().zip(pairs) {
                        *sum += 0.5 * (pair[0] + pair[1]);
                    }
                }
            }
        });
    coarse
}

/// The rows of a plane next to row `y`, or zeros beyond the walls, and how many
/// there are.
struct Around<'a> {
    rows: [&'a [f32]; 4],
    count: f32,
}

impl<'a> Around<'a> {
    fn new(rows: [Option<&'a [f32]>; 4], zeros: &'a [f32]) -> Self {
        Self {
            rows: rows.map(|row| row.unwrap_or(zeros)),
            count: rows.iter().flatten().count() as f32,
        }
    }

    fn sum(&self, x: usize) -> f32 {
        let [a, b, c, d] = self.rows;
        a[x] + b[x] + c[x] + d[x]
    }
}

/// `b` minus the left-hand side.
fn residual(x: &Grid, b: &Grid) -> Grid {
    let n = x.cells;
    let mut out = Grid::new(n, None);
    let zeros = vec![0.0; n];
    out.values
        .par_chunks_mut(n)
        .enumerate()
        .for_each(|(i, out)| {
            let row = |i: usize| &x.values[i * n..(i + 1) * n];
            let (z, y) = (i / n, i % n);
            let around = Around::new(
                [
                    (z > 0).then(|| row(i - n)),
                    (z + 1 < n).then(|| row(i + n)),
                    (y > 0).then(|| row(i - 1)),
                    (y + 1 < n).then(|| row(i + 1)),
                ],
                &zeros,
            );
            let own = row(i);
            for (k, (out, b)) in out.iter_mut().zip(&b.values[i * n..]).enumerate() {
                let mut sum = around.sum(k) - around.count * own[k];
                if k > 0 {
                    sum += own[k - 1] - own[k];
                }
                if k + 1 < n {
                    sum += own[k + 1] - own[k];
                }
                *out = b - sum;
            }
        });
    out
}

/// One Gauss-Seidel sweep: the even layers in parallel, then the odd ones, and
/// within a layer first one and then the other colour of a chessboard.
fn smooth(x: &mut Grid, b: &Grid) {
    let n = x.cells;
    let zeros = vec![0.0; n];
    let (mut even, mut odd) = (Vec::new(), Vec::new());
    for (z, plane) in x.values.chunks_mut(n * n).enumerate() {
        if z % 2 == 0 {
            even.push(plane);
        } else {
            odd.push(plane);
        }
    }
    even.par_iter_mut().enumerate().for_each(|(k, plane)| {
        let below = k.checked_sub(1).and_then(|k| odd.get(k));
        let b = &b.values[2 * k * n * n..];
        smooth_layer(
            plane,
            below.map(|p| &**p),
            odd.get(k).map(|p| &**p),
            b,
            &zeros,
        );
    });
    odd.par_iter_mut().enumerate().for_each(|(k, plane)| {
        let b = &b.values[(2 * k + 1) * n * n..];
        let above = even.get(k + 1).map(|p| &**p);
        smooth_layer(plane, Some(&*even[k]), above, b, &zeros);
    });
}

fn smooth_layer(
    plane: &mut [f32],
    below: Option<&[f32]>,
    above: Option<&[f32]>,
    b: &[f32],
    zeros: &[f32],
) {
    let n = zeros.len();
    for color in 0..2 {
        for y in 0..n {
            let (before, rest) = plane.split_at_mut(y * n);
            let (row, after) = rest.split_at_mut(n);
            let around = Around::new(
                [
                    below.map(|p| &p[y * n..(y + 1) * n]),
                    above.map(|p| &p[y * n..(y + 1) * n]),
                    (y > 0).then(|| &before[(y - 1) * n..]),
                    (y + 1 < n).then(|| &after[..n]),
                ],
                zeros,
            );
            let b = &b[y * n..(y + 1) * n];
            let (inner, at_wall) = (1.0 / (around.count + 2.0), 1.0 / (around.count + 1.0));
            for k in ((y + color) % 2..n).step_by(2) {
                let sum = around.sum(k) - b[k];
                row[k] = if k == 0 {
                    (sum + row[1]) * at_wall
                } else if k + 1 == n {
                    (sum + row[k - 1]) * at_wall
                } else {
                    (sum + row[k - 1] + row[k + 1]) * inner
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `cos(pi k (i + 1/2) / n)` along each axis is an eigenvector of the left
    /// side with the eigenvalue `sum (2 cos(pi k / n) - 2)`.
    #[test]
    fn cosine_waves_are_solved() {
        for (n, waves) in [(8, [1, 0, 0]), (32, [1, 2, 3]), (64, [0, 1, 20])] {
            let angle = |k: usize| std::f64::consts::PI * k as f64 / n as f64;
            let value: f64 = waves.iter().map(|&k| 2.0 * angle(k).cos() - 2.0).sum();
            let want: Vec<f64> = (0..n * n * n)
                .map(|i| {
                    let at = [i % n, i / n % n, i / (n * n)];
                    (0..3)
                        .map(|a| (angle(waves[a]) * (at[a] as f64 + 0.5)).cos())
                        .product()
                })
                .collect();
            let b = want.iter().map(|v| (v * value) as f32).collect();
            let got = solve_poisson(b, n);
            let mean = got.values.iter().map(|&v| f64::from(v)).sum::<f64>() / want.len() as f64;
            let worst = got
                .values
                .iter()
                .zip(&want)
                .map(|(&g, w)| (f64::from(g) - mean - w).abs())
                .fold(0.0, f64::max);
            assert!(worst < 1e-3, "{n} cells, waves {waves:?}: off by {worst}");
        }
    }
}
