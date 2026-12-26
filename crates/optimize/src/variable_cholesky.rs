//! Sparse Cholesky factorisation for variables of different sizes.
//!
//! The normal equations of a factor graph have one block row per variable, and a block
//! where two variables share a factor. [`BlockCholesky`](crate::block_cholesky) needs all
//! blocks to be of one size; this is the same left-looking factorisation on its
//! elimination [`Structure`] for blocks of any size.

use crate::block_cholesky::Structure;
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

/// Scalar multiply-adds below which a parallel section is not worth its cost.
const PARALLEL_OPS: usize = 1 << 16;

/// Smallest part of a diagonal entry that elimination may leave as a pivot. Less is the
/// rounding error of a variable that the others determine already.
pub(crate) const MIN_PIVOT: f64 = 1e-14;

/// A symmetric matrix and its Cholesky factor `L`, stored by columns of blocks.
///
/// Both use the pattern of `L`. Block column `j` belongs to the variable eliminated
/// `j`-th and is a dense matrix in column order whose rows are those of all its blocks.
pub(crate) struct VariableCholesky {
    structure: Structure,
    /// Size of the variable eliminated `j`-th, and its first row in the reordered matrix.
    dims: Vec<usize>,
    starts: Vec<usize>,
    /// Its first row in the order of the caller.
    first: Vec<usize>,
    /// First row of each block in its column, and the number of rows at the end.
    rows: Vec<Vec<usize>>,
    matrix: Vec<Vec<f64>>,
    factor: Vec<Vec<f64>>,
}

impl VariableCholesky {
    /// A zero matrix. `cliques` are the sets of variables that depend on each other.
    pub fn new<'a>(dims: &[usize], cliques: impl Iterator<Item = &'a [usize]>) -> Self {
        let mut neighbours = vec![Vec::new(); dims.len()];
        for clique in cliques {
            for &i in clique {
                neighbours[i].extend(clique.iter().copied().filter(|&j| j != i));
            }
        }
        for list in &mut neighbours {
            list.sort_unstable();
            list.dedup();
        }
        let structure = Structure::new(&neighbours);
        let sums = |dims: &mut dyn Iterator<Item = usize>| {
            let mut out = vec![0];
            for d in dims {
                out.push(out[out.len() - 1] + d);
            }
            out
        };
        let first = sums(&mut dims.iter().copied());
        let first = structure.order.iter().map(|&v| first[v]).collect();
        let dims: Vec<usize> = structure.order.iter().map(|&v| dims[v]).collect();
        let starts = sums(&mut dims.iter().copied());
        let rows: Vec<Vec<usize>> = structure
            .rows
            .iter()
            .map(|r| sums(&mut r.iter().map(|&i| dims[i])))
            .collect();
        let matrix = rows
            .iter()
            .zip(&dims)
            .map(|(r, d)| vec![0.0; r[r.len() - 1] * d])
            .collect();
        Self {
            structure,
            dims,
            starts,
            first,
            rows,
            matrix,
            factor: Vec::new(),
        }
    }

    /// Whether the factor is so full that a dense factorisation of all `n` rows, which
    /// makes better use of the processor, is faster.
    pub fn is_dense(&self) -> bool {
        let n = self.starts[self.dims.len()];
        let stored: usize = self.matrix.iter().map(Vec::len).sum();
        n > 100 && stored * 3 > n * n
    }

    pub fn set_zero(&mut self) {
        for column in &mut self.matrix {
            column.fill(0.0);
        }
    }

    /// Adds a symmetric matrix over `variables`, which must be part of one of the cliques.
    /// A variable may occur twice.
    pub fn add(&mut self, variables: &[usize], h: &DMatrix<f64>) {
        let mut column = 0;
        for &a in variables {
            let j = self.structure.position[a];
            let mut row = 0;
            for &b in variables {
                let i = self.structure.position[b];
                let size = self.dims[i];
                if i >= j {
                    let block = self.structure.rows[j].binary_search(&i);
                    let start = self.rows[j][block.expect("the pattern covers all cliques")];
                    let stride = self.rows[j][self.structure.rows[j].len()];
                    for c in 0..self.dims[j] {
                        let target = &mut self.matrix[j][c * stride + start..][..size];
                        for (r, out) in target.iter_mut().enumerate() {
                            *out += h[(row + r, column + c)];
                        }
                    }
                }
                row += size;
            }
            column += self.dims[j];
        }
    }

    /// Factors the matrix with `damping` added to its diagonal. `false` when it is not
    /// positive definite.
    pub fn factor(&mut self, damping: &DVector<f64>) -> bool {
        let mut factor: Vec<Vec<f64>> = vec![Vec::new(); self.dims.len()];
        for level in &self.structure.levels {
            let total: usize = level.iter().map(|&j| self.operations(j)).sum();
            let column = |&j: &usize| self.column(j, &factor, damping);
            let done: Option<Vec<Vec<f64>>> = if total < PARALLEL_OPS {
                level.iter().map(column).collect()
            } else {
                let grain = level.len() * PARALLEL_OPS / (4 * total);
                level
                    .par_iter()
                    .with_min_len(grain.max(1))
                    .map(column)
                    .collect()
            };
            let Some(done) = done else {
                self.factor.clear();
                return false;
            };
            for (&j, column) in level.iter().zip(done) {
                factor[j] = column;
            }
        }
        self.factor = factor;
        true
    }

    /// Multiply-adds to compute column `j`.
    fn operations(&self, j: usize) -> usize {
        let update = |&(k, p): &(usize, usize)| {
            let rows = &self.rows[k];
            (rows[rows.len() - 1] - rows[p]) * self.dims[k]
        };
        let updates: usize = self.structure.updates[j].iter().map(update).sum();
        (updates + self.matrix[j].len()) * self.dims[j]
    }

    fn column(&self, j: usize, factor: &[Vec<f64>], damping: &DVector<f64>) -> Option<Vec<f64>> {
        let dim = self.dims[j];
        let blocks = &self.structure.rows[j];
        let stride = self.rows[j][blocks.len()];
        let mut out = self.matrix[j].clone();
        let mut least = vec![0.0; dim];
        for c in 0..dim {
            let d = &mut out[c * stride + c];
            *d += damping[self.first[j] + c];
            least[c] = MIN_PIVOT * *d;
        }
        for &(k, p) in &self.structure.updates[j] {
            let (source, start) = (&factor[k], &self.rows[k]);
            let source_stride = start[start.len() - 1];
            let mut at = 0;
            // Neighbouring blocks in both columns are updated as one.
            let below = &self.structure.rows[k];
            let mut q = p;
            while q < below.len() {
                while blocks[at] != below[q] {
                    at += 1;
                }
                let (first, first_at) = (q, at);
                while q < below.len() && at < blocks.len() && blocks[at] == below[q] {
                    q += 1;
                    at += 1;
                }
                let (from, len) = (start[first], start[q] - start[first]);
                for c in 0..dim {
                    let target = &mut out[c * stride + self.rows[j][first_at]..][..len];
                    for s in 0..self.dims[k] {
                        let column = &source[s * source_stride..][..source_stride];
                        let factor = column[start[p] + c];
                        for (t, l) in target.iter_mut().zip(&column[from..][..len]) {
                            *t -= factor * l;
                        }
                    }
                }
            }
        }
        for c in 0..dim {
            let (done, rest) = out.split_at_mut(c * stride);
            let current = &mut rest[..stride];
            for k in 0..c {
                let earlier = &done[k * stride..][..stride];
                let factor = earlier[c];
                for (t, l) in current[c..].iter_mut().zip(&earlier[c..]) {
                    *t -= factor * l;
                }
            }
            let pivot = current[c];
            // Also false for NaN.
            if !(pivot > least[c] && pivot.is_finite()) {
                return None;
            }
            let root = pivot.sqrt();
            current[c..].iter_mut().for_each(|v| *v /= root);
        }
        Some(out)
    }

    /// The solution `x` of `A x = b` for the last matrix that was factored, where `b`
    /// has the rows of the variables in their own order.
    pub fn solve(&self, b: &DVector<f64>) -> DVector<f64> {
        let mut x = Vec::with_capacity(b.len());
        for (&first, &dim) in self.first.iter().zip(&self.dims) {
            x.extend_from_slice(&b.as_slice()[first..][..dim]);
        }
        for (j, l) in self.factor.iter().enumerate() {
            let (dim, stride) = (self.dims[j], l.len() / self.dims[j].max(1));
            for c in 0..dim {
                let column = &l[c * stride..][..stride];
                let at = self.starts[j];
                x[at + c] /= column[c];
                let y = x[at + c];
                self.for_rows(j, |row, i| {
                    if row > c {
                        x[i] -= column[row] * y;
                    }
                });
            }
        }
        for (j, l) in self.factor.iter().enumerate().rev() {
            let (dim, stride) = (self.dims[j], l.len() / self.dims[j].max(1));
            for c in (0..dim).rev() {
                let column = &l[c * stride..][..stride];
                let mut y = x[self.starts[j] + c];
                self.for_rows(j, |row, i| {
                    if row > c {
                        y -= column[row] * x[i];
                    }
                });
                x[self.starts[j] + c] = y / column[c];
            }
        }
        let mut out = DVector::zeros(b.len());
        for (j, &first) in self.first.iter().enumerate() {
            let part = &x[self.starts[j]..][..self.dims[j]];
            out.as_mut_slice()[first..][..self.dims[j]].copy_from_slice(part);
        }
        out
    }

    /// Calls `f` for each row of block column `j` and its row in the reordered matrix.
    fn for_rows(&self, j: usize, mut f: impl FnMut(usize, usize)) {
        let blocks = &self.structure.rows[j];
        for (&i, &row) in blocks.iter().zip(&self.rows[j]) {
            for r in 0..self.dims[i] {
                f(row + r, self.starts[i] + r);
            }
        }
    }
}
