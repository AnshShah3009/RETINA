//! Cholesky factorisation of sparse symmetric positive-definite matrices made
//! of `N x N` blocks.
//!
//! Bundle adjustment and pose graphs both end in a system of this shape: one
//! block per pose, with an off-diagonal block for each pair of poses that share
//! a measurement. [`BlockSymmetric`] holds such a matrix and [`BlockCholesky`]
//! factors it after a minimum-degree reordering. [`dense_cholesky_solve`] is
//! the counterpart for a system that is full anyway.
//!
//! The ordering is the approximate minimum degree of Amestoy, Davis and Duff
//! ("An Approximate Minimum Degree Ordering Algorithm", 1996) on the block
//! graph, without its supervariable step. The elimination tree and the
//! left-looking numeric factorisation follow Davis, "Direct Methods for Sparse
//! Linear Systems" (2006). Results do not depend on the number of threads.

use nalgebra::{DMatrix, SMatrix, SVector};
use rayon::prelude::*;

type Columns<const N: usize> = [[f64; N]; N];

/// Block multiply-adds below which a parallel section is not worth its cost.
const PARALLEL_BLOCK_OPS: usize = 1024;

/// A symmetric matrix of `N x N` blocks, stored as the lower triangle by rows.
///
/// ```
/// use cv_optimize::block_cholesky::{BlockCholesky, BlockSymmetric};
/// use nalgebra::{Matrix2, Vector2};
///
/// // [ 4I  I  ] x = b
/// // [  I  4I ]
/// let mut a = BlockSymmetric::<2>::from_pattern(2, [(1, 0)]).unwrap();
/// a.add(0, 0, &(Matrix2::identity() * 4.0));
/// a.add(1, 1, &(Matrix2::identity() * 4.0));
/// a.add(1, 0, &Matrix2::identity());
///
/// let mut cholesky = BlockCholesky::analyze(&a);
/// assert!(cholesky.factor(&a));
/// let mut x = vec![Vector2::new(5.0, 6.0), Vector2::new(5.0, 9.0)];
/// cholesky.solve_in_place(&mut x);
/// assert!((x[0] - Vector2::new(1.0, 1.0)).norm() < 1e-12);
/// assert!((x[1] - Vector2::new(1.0, 2.0)).norm() < 1e-12);
/// ```
#[derive(Debug, Clone)]
pub struct BlockSymmetric<const N: usize> {
    /// Row `i` is `cols[row_ptr[i]..row_ptr[i + 1]]`: ascending, the diagonal last.
    row_ptr: Vec<usize>,
    cols: Vec<usize>,
    blocks: Vec<SMatrix<f64, N, N>>,
}

impl<const N: usize> BlockSymmetric<N> {
    /// A zero matrix of `n` block rows that can hold the given off-diagonal
    /// pairs. The order within a pair does not matter, duplicates are allowed,
    /// and the diagonal is always present. `None` if an index is not below `n`.
    pub fn from_pattern(n: usize, pairs: impl IntoIterator<Item = (usize, usize)>) -> Option<Self> {
        let mut rows: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
        for (a, b) in pairs {
            if a >= n || b >= n {
                return None;
            }
            if a != b {
                rows[a.max(b)].push(a.min(b));
            }
        }
        let mut row_ptr = Vec::with_capacity(n + 1);
        row_ptr.push(0);
        let mut cols = Vec::new();
        for mut row in rows {
            row.sort_unstable();
            row.dedup();
            cols.extend_from_slice(&row);
            row_ptr.push(cols.len());
        }
        let blocks = vec![SMatrix::zeros(); cols.len()];
        Some(Self {
            row_ptr,
            cols,
            blocks,
        })
    }

    /// Number of block rows.
    pub fn len(&self) -> usize {
        self.row_ptr.len() - 1
    }

    /// Whether the matrix has no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Stored blocks (lower triangle and diagonal).
    pub fn stored_blocks(&self) -> usize {
        self.cols.len()
    }

    /// Set every block to zero, keeping the pattern.
    pub fn set_zero(&mut self) {
        self.blocks.fill(SMatrix::zeros());
    }

    /// Add `block` to the entry at `(row, col)`. For `row < col` the transpose
    /// is added at `(col, row)`. Returns `false`, and changes nothing, when the
    /// pattern has no such entry.
    pub fn add(&mut self, row: usize, col: usize, block: &SMatrix<f64, N, N>) -> bool {
        let (i, j) = (row.max(col), row.min(col));
        if i >= self.len() {
            return false;
        }
        let start = self.row_ptr[i];
        let Ok(at) = self.cols[start..self.row_ptr[i + 1]].binary_search(&j) else {
            return false;
        };
        if row >= col {
            self.blocks[start + at] += block;
        } else {
            self.blocks[start + at] += block.transpose();
        }
        true
    }

    /// Each row as `(columns, blocks)`, so rows can be filled in parallel.
    pub(crate) fn rows_mut(&mut self) -> Vec<(&[usize], &mut [SMatrix<f64, N, N>])> {
        let mut rest = self.blocks.as_mut_slice();
        let mut out = Vec::with_capacity(self.row_ptr.len() - 1);
        for w in self.row_ptr.windows(2) {
            let (row, tail) = rest.split_at_mut(w[1] - w[0]);
            out.push((&self.cols[w[0]..w[1]], row));
            rest = tail;
        }
        out
    }

    /// The matrix with its lower triangle filled in. The upper one stays zero.
    pub(crate) fn to_dense_lower(&self) -> DMatrix<f64> {
        let mut out = DMatrix::zeros(N * self.len(), N * self.len());
        for i in 0..self.len() {
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                out.fixed_view_mut::<N, N>(N * i, N * self.cols[k])
                    .copy_from(&self.blocks[k]);
            }
        }
        out
    }
}

/// Order of elimination and pattern of the factor of a symmetric block matrix.
#[derive(Debug, Clone)]
pub(crate) struct Structure {
    /// `order[k]` is the input row eliminated `k`-th, and `position` its inverse.
    pub order: Vec<usize>,
    pub position: Vec<usize>,
    /// Block rows of each column of `L`: ascending, the diagonal first.
    pub rows: Vec<Vec<usize>>,
    /// Earlier columns that update column `j`: `(k, position of j in rows[k])`.
    pub updates: Vec<Vec<(usize, usize)>>,
    /// Columns that can be computed together once the previous group is done.
    pub levels: Vec<Vec<usize>>,
}

impl Structure {
    /// `neighbours[i]` are the rows other than `i` that share a block with row `i`.
    pub fn new(neighbours: &[Vec<usize>]) -> Self {
        let n = neighbours.len();
        let order = minimum_degree(neighbours);
        let mut position = vec![0; n];
        for (k, &v) in order.iter().enumerate() {
            position[v] = k;
        }

        // Column j of L: the entries of A below the diagonal, and everything
        // in the columns whose first off-diagonal row is j.
        let mut rows: Vec<Vec<usize>> = Vec::with_capacity(n);
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut mark = vec![usize::MAX; n];
        let mut height = vec![0usize; n];
        for j in 0..n {
            mark[j] = j;
            let mut col = Vec::new();
            for &v in &neighbours[order[j]] {
                let i = position[v];
                if i > j && mark[i] != j {
                    mark[i] = j;
                    col.push(i);
                }
            }
            for &c in &children[j] {
                height[j] = height[j].max(height[c] + 1);
                for &i in &rows[c][2..] {
                    if mark[i] != j {
                        mark[i] = j;
                        col.push(i);
                    }
                }
            }
            col.push(j);
            col.sort_unstable();
            if let Some(&parent) = col.get(1) {
                children[parent].push(j);
            }
            rows.push(col);
        }

        let mut updates: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
        for (k, col) in rows.iter().enumerate() {
            for (p, &j) in col.iter().enumerate().skip(1) {
                updates[j].push((k, p));
            }
        }
        let mut levels = vec![Vec::new(); height.iter().max().map_or(0, |h| h + 1)];
        for (j, &h) in height.iter().enumerate() {
            levels[h].push(j);
        }
        Self {
            order,
            position,
            rows,
            updates,
            levels,
        }
    }
}

/// Where an input block goes in the factor.
#[derive(Debug, Clone, Copy)]
struct Scatter {
    source: usize,
    row: usize,
    transpose: bool,
}

/// Sparse block Cholesky factorisation `P A P' = L L'`.
///
/// [`BlockCholesky::analyze`] depends only on the pattern, so one analysis
/// serves every [`BlockCholesky::factor`] of a matrix whose values change.
#[derive(Debug, Clone)]
pub struct BlockCholesky<const N: usize> {
    /// `order[k]` is the input row eliminated `k`-th.
    order: Vec<usize>,
    /// Block rows of each column of `L`: ascending, the diagonal first.
    rows: Vec<Vec<usize>>,
    /// Earlier columns that update column `j`: `(k, position of j in rows[k])`.
    updates: Vec<Vec<(usize, usize)>>,
    /// Columns that can be computed together once the previous group is done.
    levels: Vec<Vec<usize>>,
    scatter: Vec<Vec<Scatter>>,
    columns: Vec<Vec<Columns<N>>>,
    input_blocks: usize,
    block_ops: usize,
}

impl<const N: usize> BlockCholesky<N> {
    /// Choose the elimination order and the pattern of the factor.
    pub fn analyze(a: &BlockSymmetric<N>) -> Self {
        let n = a.len();
        let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); n];
        for i in 0..n {
            for &j in &a.cols[a.row_ptr[i]..a.row_ptr[i + 1] - 1] {
                neighbours[i].push(j);
                neighbours[j].push(i);
            }
        }
        let Structure {
            order,
            position,
            rows,
            updates,
            levels,
        } = Structure::new(&neighbours);
        let block_ops = updates
            .iter()
            .flatten()
            .map(|&(k, p)| rows[k].len() - p)
            .sum::<usize>()
            + rows.iter().map(Vec::len).sum::<usize>();

        let mut scatter: Vec<Vec<Scatter>> = vec![Vec::new(); n];
        for i in 0..n {
            for source in a.row_ptr[i]..a.row_ptr[i + 1] {
                let (pi, pj) = (position[i], position[a.cols[source]]);
                let (col, row) = (pi.min(pj), pi.max(pj));
                let row = rows[col].binary_search(&row).expect("factor covers A");
                scatter[col].push(Scatter {
                    source,
                    row,
                    transpose: pi < pj,
                });
            }
        }
        Self {
            order,
            rows,
            updates,
            levels,
            scatter,
            columns: Vec::new(),
            input_blocks: a.stored_blocks(),
            block_ops,
        }
    }

    /// Blocks in the factor, including the fill-in.
    pub fn factor_blocks(&self) -> usize {
        self.rows.iter().map(Vec::len).sum()
    }

    /// Block multiply-adds one [`Self::factor`] performs.
    pub fn block_operations(&self) -> usize {
        self.block_ops
    }

    /// Factor `a`, which must have the pattern that was analysed. Returns
    /// `false`, leaving no usable factor, when `a` is not positive definite,
    /// contains NaN, or has another pattern size.
    pub fn factor(&mut self, a: &BlockSymmetric<N>) -> bool {
        let n = self.rows.len();
        let mut columns: Vec<Vec<Columns<N>>> = vec![Vec::new(); n];
        self.columns.clear();
        if a.len() != n || a.stored_blocks() != self.input_blocks {
            return false;
        }
        for level in &self.levels {
            let cost = |j: usize| -> usize {
                self.updates[j]
                    .iter()
                    .map(|&(k, p)| self.rows[k].len() - p)
                    .sum::<usize>()
                    + self.rows[j].len()
            };
            let total: usize = level.iter().map(|&j| cost(j)).sum();
            let done: Option<Vec<Vec<Columns<N>>>> = if total < PARALLEL_BLOCK_OPS {
                level
                    .iter()
                    .map(|&j| self.compute_column(j, a, &columns, false))
                    .collect()
            } else {
                level
                    .par_iter()
                    .with_min_len(1.max(level.len() * PARALLEL_BLOCK_OPS / (4 * total)))
                    .map(|&j| self.compute_column(j, a, &columns, cost(j) >= PARALLEL_BLOCK_OPS))
                    .collect()
            };
            let Some(done) = done else {
                return false;
            };
            for (&j, col) in level.iter().zip(done) {
                columns[j] = col;
            }
        }
        self.columns = columns;
        true
    }

    fn compute_column(
        &self,
        j: usize,
        a: &BlockSymmetric<N>,
        columns: &[Vec<Columns<N>>],
        parallel: bool,
    ) -> Option<Vec<Columns<N>>> {
        let rows = &self.rows[j];
        let mut col = vec![[[0.0; N]; N]; rows.len()];
        for s in &self.scatter[j] {
            let block = &a.blocks[s.source];
            col[s.row] = if s.transpose {
                block.transpose().data.0
            } else {
                block.data.0
            };
        }
        let update = |rows: &[usize], target: &mut [Columns<N>]| {
            let Some(&first) = rows.first() else { return };
            let last = rows[rows.len() - 1];
            for &(k, p) in &self.updates[j] {
                let below = &self.rows[k][p..];
                let source = &columns[k][p..];
                let l_jk = &source[0];
                let start = below.partition_point(|&i| i < first);
                // Both row lists ascend and `below` is a subset of the column.
                let mut at = 0;
                for (&i, l_ik) in below[start..].iter().zip(&source[start..]) {
                    if i > last {
                        break;
                    }
                    while rows[at] != i {
                        at += 1;
                    }
                    sub_mul_transpose(&mut target[at], l_ik, l_jk);
                }
            }
        };
        if parallel {
            let chunk = rows.len().div_ceil(4 * rayon::current_num_threads()).max(4);
            col.par_chunks_mut(chunk)
                .zip(rows.par_chunks(chunk))
                .for_each(|(target, rows)| update(rows, target));
        } else {
            update(rows, &mut col);
        }
        let (diagonal, below) = col.split_first_mut()?;
        if !factor_block(diagonal) {
            return None;
        }
        for block in below {
            solve_block_right(block, diagonal);
        }
        Some(col)
    }

    /// Replace `b` with the solution of `A x = b`.
    ///
    /// # Panics
    /// If the last [`Self::factor`] did not return `true`, or `b` does not have
    /// one entry per block row.
    pub fn solve_in_place(&self, b: &mut [SVector<f64, N>]) {
        assert_eq!(self.columns.len(), self.rows.len(), "no valid factor");
        assert_eq!(b.len(), self.rows.len(), "right-hand side length");
        let mut x: Vec<SVector<f64, N>> = self.order.iter().map(|&v| b[v]).collect();
        for (j, col) in self.columns.iter().enumerate() {
            let l = &col[0];
            let mut y = x[j];
            for c in 0..N {
                y[c] /= l[c][c];
                for r in c + 1..N {
                    y[r] -= l[c][r] * y[c];
                }
            }
            x[j] = y;
            for (&i, block) in self.rows[j].iter().zip(col).skip(1) {
                for c in 0..N {
                    for r in 0..N {
                        x[i][r] -= block[c][r] * y[c];
                    }
                }
            }
        }
        for (j, col) in self.columns.iter().enumerate().rev() {
            let mut y = x[j];
            for (&i, block) in self.rows[j].iter().zip(col).skip(1) {
                for c in 0..N {
                    for r in 0..N {
                        y[c] -= block[c][r] * x[i][r];
                    }
                }
            }
            let l = &col[0];
            for c in (0..N).rev() {
                for r in c + 1..N {
                    y[c] -= l[c][r] * y[r];
                }
                y[c] /= l[c][c];
            }
            x[j] = y;
        }
        for (x, &v) in x.into_iter().zip(&self.order) {
            b[v] = x;
        }
    }
}

/// `target -= left * right'`.
#[inline]
fn sub_mul_transpose<const N: usize>(
    target: &mut Columns<N>,
    left: &Columns<N>,
    right: &Columns<N>,
) {
    for (c, out) in target.iter_mut().enumerate() {
        for k in 0..N {
            let s = right[k][c];
            for r in 0..N {
                out[r] -= left[k][r] * s;
            }
        }
    }
}

/// Cholesky of one block in its lower triangle. `false` if not positive definite.
fn factor_block<const N: usize>(a: &mut Columns<N>) -> bool {
    for c in 0..N {
        let pivot = a[c][c];
        // Also false for NaN.
        if !(pivot > 0.0 && pivot.is_finite()) {
            return false;
        }
        let d = pivot.sqrt();
        a[c][c] = d;
        for r in c + 1..N {
            a[c][r] /= d;
        }
        for k in c + 1..N {
            let s = a[c][k];
            for r in k..N {
                a[k][r] -= a[c][r] * s;
            }
        }
    }
    true
}

/// `block = block * inv(l')` for a lower-triangular `l`.
fn solve_block_right<const N: usize>(block: &mut Columns<N>, l: &Columns<N>) {
    for c in 0..N {
        for k in 0..c {
            let s = l[k][c];
            for r in 0..N {
                block[c][r] -= block[k][r] * s;
            }
        }
        for r in 0..N {
            block[c][r] /= l[c][c];
        }
    }
}

/// Approximate minimum degree ordering of an undirected graph.
///
/// Eliminated vertices become elements of a quotient graph, so the storage
/// never exceeds that of the input. Ties go to the lowest index.
fn minimum_degree(neighbours: &[Vec<usize>]) -> Vec<usize> {
    let n = neighbours.len();
    let mut variables: Vec<Vec<usize>> = neighbours.to_vec();
    let mut elements: Vec<Vec<usize>> = vec![Vec::new(); n];
    // Vertices of each element, once its vertex has been eliminated.
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut degree: Vec<usize> = neighbours.iter().map(Vec::len).collect();
    let mut queue: std::collections::BTreeSet<(usize, usize)> =
        degree.iter().copied().zip(0..n).collect();
    let mut order = Vec::with_capacity(n);
    let mut mark = vec![usize::MAX; n];
    // |members[e] \ members[p]|, valid for the elements stamped with p.
    let mut outside = vec![0usize; n];
    let mut stamp = vec![usize::MAX; n];

    while let Some((d, p)) = queue.pop_first() {
        // What is left is a clique: every order gives the same factor.
        if d >= queue.len() {
            order.push(p);
            order.extend(queue.iter().map(|&(_, v)| v));
            break;
        }
        order.push(p);
        mark[p] = p;
        let mut front = Vec::new();
        for v in std::mem::take(&mut variables[p]) {
            if mark[v] != p {
                mark[v] = p;
                front.push(v);
            }
        }
        let absorbed = std::mem::take(&mut elements[p]);
        for &e in &absorbed {
            for v in std::mem::take(&mut members[e]) {
                if mark[v] != p {
                    mark[v] = p;
                    front.push(v);
                }
            }
        }
        for &i in &front {
            // An absorbed element has no members left; `p` replaces it.
            elements[i].retain(|&e| !members[e].is_empty());
            for &e in &elements[i] {
                if stamp[e] != p {
                    stamp[e] = p;
                    outside[e] = members[e].len();
                }
                outside[e] -= 1;
            }
        }
        for &i in &front {
            // Edges inside the new element are represented by it.
            variables[i].retain(|&v| mark[v] != p);
            let mut d = variables[i].len() + front.len() - 1;
            for &e in &elements[i] {
                d += outside[e];
            }
            elements[i].push(p);
            let d = d.min(n - order.len() - 1);
            if d != degree[i] {
                queue.remove(&(degree[i], i));
                degree[i] = d;
                queue.insert((d, i));
            }
        }
        // An element's members must not include eliminated vertices.
        members[p] = front;
    }
    order
}

/// Solve `A X = B` in place for a dense symmetric positive-definite `A`, of
/// which only the lower triangle is read. `B` is replaced by `X` and `a` by its
/// factor. Returns `false` when `A` is not positive definite, contains NaN, or
/// the sizes disagree; `a` and `b` are then meaningless.
///
/// This is a blocked factorisation whose updates run in parallel. On matrices
/// of more than a few hundred rows it is several times faster than
/// `nalgebra::Cholesky`, which is unblocked.
///
/// ```
/// use cv_optimize::block_cholesky::dense_cholesky_solve;
/// use nalgebra::{dmatrix, DMatrix};
///
/// let mut a = dmatrix![4.0, 0.0; 2.0, 3.0]; // the upper triangle is ignored
/// let mut b = DMatrix::from_column_slice(2, 1, &[8.0, 8.0]);
/// assert!(dense_cholesky_solve(&mut a, &mut b));
/// assert!((b[0] - 1.0).abs() < 1e-12 && (b[1] - 2.0).abs() < 1e-12);
/// ```
pub fn dense_cholesky_solve(a: &mut DMatrix<f64>, b: &mut DMatrix<f64>) -> bool {
    const PANEL: usize = 48;
    let n = a.nrows();
    if a.ncols() != n || b.nrows() != n {
        return false;
    }
    let mut start = 0;
    while start < n {
        let width = PANEL.min(n - start);
        let below = n - start - width;
        let Some(factor) = a
            .view((start, start), (width, width))
            .into_owned()
            .cholesky()
            .map(|c| c.unpack())
            .filter(|l| l.diagonal().iter().all(|d| d.is_finite()))
        else {
            return false;
        };
        a.view_mut((start, start), (width, width))
            .copy_from(&factor);
        if below > 0 {
            // L21 = A21 inv(L11'), through the explicit inverse of the small L11.
            let mut inverse = DMatrix::identity(width, width);
            factor.solve_lower_triangular_mut(&mut inverse);
            let panel = a.view((start + width, start), (below, width)) * inverse.transpose();
            a.view_mut((start + width, start), (below, width))
                .copy_from(&panel);
            let trailing = &mut a.as_mut_slice()[(start + width) * n..];
            let update = |(j, columns): (usize, &mut [f64])| {
                let cols = columns.len() / n;
                let first = j * PANEL;
                let rows = below - first;
                let mut target = nalgebra::DMatrixViewMut::from_slice(columns, n, cols);
                target
                    .view_mut((start + width + first, 0), (rows, cols))
                    .gemm(
                        -1.0,
                        &panel.rows(first, rows),
                        &panel.rows(first, cols).transpose(),
                        1.0,
                    );
            };
            if below > 2 * PANEL {
                trailing
                    .par_chunks_mut(PANEL * n)
                    .enumerate()
                    .for_each(update);
            } else {
                trailing.chunks_mut(PANEL * n).enumerate().for_each(update);
            }
        }
        start += width;
    }
    a.solve_lower_triangular_mut(b) && a.tr_solve_lower_triangular_mut(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DVector;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as f64 / (1u64 << 31) as f64 * 2.0 - 1.0
        }
        fn index(&mut self, n: usize) -> usize {
            ((self.next() + 1.0) * 0.5 * n as f64) as usize % n
        }
    }

    /// A diagonally dominant matrix with the given pattern, and its dense copy.
    fn random_spd<const N: usize>(
        n: usize,
        pairs: &[(usize, usize)],
        rng: &mut Lcg,
    ) -> (BlockSymmetric<N>, DMatrix<f64>) {
        let mut a = BlockSymmetric::<N>::from_pattern(n, pairs.iter().copied()).unwrap();
        for &(i, j) in pairs {
            // Alternate between the two triangles, which must be equivalent.
            let block = SMatrix::from_fn(|_, _| rng.next());
            assert!(a.add(i, j, &block));
        }
        let lower = a.to_dense_lower();
        let mut dense = &lower + lower.transpose();
        for i in 0..n {
            let g = SMatrix::<f64, N, N>::from_fn(|_, _| rng.next());
            let row_sum: f64 = dense.rows(N * i, N).iter().map(|v| v.abs()).sum();
            let d = g * g.transpose() + SMatrix::<f64, N, N>::identity() * (1.0 + row_sum);
            // Self pairs were added to the diagonal block, once in each triangle.
            let previous = lower.fixed_view::<N, N>(N * i, N * i).into_owned();
            a.add(i, i, &(d - previous));
            dense.fixed_view_mut::<N, N>(N * i, N * i).copy_from(&d);
        }
        (a, dense)
    }

    fn check<const N: usize>(n: usize, pairs: &[(usize, usize)], seed: u64) {
        let mut rng = Lcg(seed);
        let (a, dense) = random_spd::<N>(n, pairs, &mut rng);
        let truth = DVector::from_fn(N * n, |_, _| rng.next());
        let rhs = &dense * &truth;
        let mut x: Vec<SVector<f64, N>> = (0..n)
            .map(|i| rhs.fixed_rows::<N>(N * i).into_owned())
            .collect();
        let mut cholesky = BlockCholesky::analyze(&a);
        assert!(cholesky.factor(&a), "n={n}");
        cholesky.solve_in_place(&mut x);
        for i in 0..n {
            let e = (x[i] - truth.fixed_rows::<N>(N * i)).norm();
            assert!(e < 1e-9, "n={n} block {i}: error {e:.2e}");
        }

        let mut b = DMatrix::from_column_slice(N * n, 1, rhs.as_slice());
        assert!(dense_cholesky_solve(&mut dense.clone(), &mut b));
        assert!((b.column(0) - &truth).norm() < 1e-9, "dense n={n}");
    }

    #[test]
    fn solves_random_patterns_at_both_block_sizes() {
        for (n, extra) in [(1, 0), (2, 1), (7, 9), (40, 60), (90, 400), (150, 150)] {
            let mut rng = Lcg(n as u64);
            let mut pairs: Vec<(usize, usize)> = (1..n).map(|i| (i - 1, i)).collect();
            pairs.extend((0..extra).map(|_| (rng.index(n), rng.index(n))));
            check::<6>(n, &pairs, 11);
            check::<7>(n, &pairs, 12);
        }
    }

    /// Unconnected rows, a star (minimum degree must not eliminate the hub
    /// first), and a full matrix.
    #[test]
    fn solves_degenerate_patterns() {
        check::<6>(9, &[], 1);
        let star: Vec<(usize, usize)> = (1..60).map(|i| (0, i)).collect();
        check::<6>(60, &star, 2);
        let full: Vec<(usize, usize)> = (0..70).flat_map(|i| (0..i).map(move |j| (i, j))).collect();
        check::<6>(70, &full, 3);

        let a = BlockSymmetric::<6>::from_pattern(60, star).unwrap();
        assert_eq!(
            BlockCholesky::analyze(&a).factor_blocks(),
            119,
            "a star has no fill when the hub goes last"
        );
    }

    #[test]
    fn empty_matrix_has_the_empty_solution() {
        let a = BlockSymmetric::<6>::from_pattern(0, []).unwrap();
        let mut cholesky = BlockCholesky::analyze(&a);
        assert!(cholesky.factor(&a));
        cholesky.solve_in_place(&mut []);
        assert!(dense_cholesky_solve(
            &mut DMatrix::zeros(0, 0),
            &mut DMatrix::zeros(0, 1)
        ));
    }

    #[test]
    fn rejects_indefinite_nan_and_out_of_range() {
        assert!(BlockSymmetric::<6>::from_pattern(2, [(0, 2)]).is_none());
        for bad in [-1.0, 0.0, f64::NAN] {
            let mut a = BlockSymmetric::<2>::from_pattern(2, [(0, 1)]).unwrap();
            a.add(0, 0, &SMatrix::identity());
            a.add(1, 1, &(SMatrix::identity() * bad));
            assert!(!a.add(0, 2, &SMatrix::identity()));
            assert!(!BlockCholesky::analyze(&a).factor(&a), "{bad}");
            let mut dense = a.to_dense_lower();
            assert!(
                !dense_cholesky_solve(&mut dense, &mut DMatrix::zeros(4, 1)),
                "{bad}"
            );
        }
    }

    /// The result must not depend on how rayon splits the work.
    #[test]
    fn result_is_identical_on_one_thread_and_many() {
        let mut rng = Lcg(5);
        let n = 120;
        let pairs: Vec<(usize, usize)> = (0..2500).map(|_| (rng.index(n), rng.index(n))).collect();
        let (a, _) = random_spd::<6>(n, &pairs, &mut rng);
        let solve = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let mut c = BlockCholesky::analyze(&a);
                    assert!(c.factor(&a));
                    let mut x = vec![SVector::<f64, 6>::repeat(1.0); n];
                    c.solve_in_place(&mut x);
                    x
                })
        };
        assert_eq!(solve(1), solve(7));
    }

    /// How much longer the sparse code takes per block operation than the
    /// dense one, on full matrices, where both do the same work.
    #[test]
    #[ignore = "timing"]
    fn sparse_dense_crossover_timing() {
        for n in [10, 20, 50, 100, 200, 400] {
            let mut rng = Lcg(n as u64);
            let full: Vec<(usize, usize)> =
                (0..n).flat_map(|i| (0..i).map(move |j| (i, j))).collect();
            let (a, _) = random_spd::<6>(n, &full, &mut rng);
            let mut cholesky = BlockCholesky::analyze(&a);
            let median = |f: &mut dyn FnMut()| {
                let mut t: Vec<f64> = (0..15)
                    .map(|_| {
                        let start = std::time::Instant::now();
                        f();
                        start.elapsed().as_secs_f64() * 1e3
                    })
                    .collect();
                t.sort_by(f64::total_cmp);
                t[7]
            };
            let sparse = median(&mut || {
                assert!(cholesky.factor(&a));
                cholesky.solve_in_place(&mut vec![SVector::<f64, 6>::repeat(1.0); n]);
            });
            let dense = median(&mut || {
                assert!(dense_cholesky_solve(
                    &mut a.to_dense_lower(),
                    &mut DMatrix::repeat(6 * n, 1, 1.0)
                ));
            });
            let nalgebra = median(&mut || {
                let c = a.to_dense_lower().cholesky().unwrap();
                std::hint::black_box(c.solve(&DVector::repeat(6 * n, 1.0)));
            });
            println!(
                "{n} blocks: sparse {sparse:.3} ms, dense {dense:.3} ms (ratio {:.1}), \
                 nalgebra {nalgebra:.3} ms",
                sparse / dense
            );
        }
    }
}
