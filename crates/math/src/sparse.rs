//! Sparse matrix utilities and eigensolvers.
//!
//! Provides a feature-rich CSR (Compressed Sparse Row) matrix, iterative
//! eigensolvers (power iteration, inverse power iteration, Lanczos), and
//! iterative linear solvers (Conjugate Gradient, GMRES).
//!
//! # Example
//!
//! ```rust
//! use cv_math::sparse::{CsrMatrix, eigsh, EigWhich};
//!
//! // 3x3 diagonal matrix with eigenvalues 1, 2, 3
//! let triplets = vec![(0, 0, 1.0), (1, 1, 2.0), (2, 2, 3.0)];
//! let a = CsrMatrix::from_triplets(3, 3, &triplets);
//!
//! // Find the 2 largest eigenvalues
//! let (vals, _vecs) = eigsh(&a, 2, EigWhich::Largest, 100, 1e-10).unwrap();
//! assert!((vals[0] - 3.0).abs() < 1e-6);
//! assert!((vals[1] - 2.0).abs() < 1e-6);
//! ```

use nalgebra::{DMatrix, DVector};

// ---------------------------------------------------------------------------
// CSR Matrix
// ---------------------------------------------------------------------------

/// Compressed Sparse Row (CSR) matrix.
///
/// This is a more full-featured implementation than the one in [`crate::linalg`],
/// adding `from_dense`, `spmm`, `diagonal`, `scale`, `add_identity`, `nnz`,
/// and `density`.
#[derive(Debug, Clone)]
pub struct CsrMatrix {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// Row pointer array (length `nrows + 1`).
    pub row_ptr: Vec<usize>,
    /// Column index for each non-zero entry.
    pub col_idx: Vec<usize>,
    /// Values of non-zero entries.
    pub values: Vec<f64>,
}

impl CsrMatrix {
    /// Build a CSR matrix from `(row, col, value)` triplets.
    ///
    /// Duplicate entries at the same position are summed.
    pub fn from_triplets(nrows: usize, ncols: usize, triplets: &[(usize, usize, f64)]) -> Self {
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nrows];
        for &(r, c, v) in triplets {
            assert!(r < nrows, "row index {} out of bounds (nrows={})", r, nrows);
            assert!(c < ncols, "col index {} out of bounds (ncols={})", c, ncols);
            rows[r].push((c, v));
        }

        let mut row_ptr = Vec::with_capacity(nrows + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();

        row_ptr.push(0);
        for row in &mut rows {
            row.sort_by_key(|&(c, _)| c);
            let mut prev_col: Option<usize> = None;
            for &(c, v) in row.iter() {
                if prev_col == Some(c) {
                    *values.last_mut().unwrap() += v;
                } else {
                    col_idx.push(c);
                    values.push(v);
                    prev_col = Some(c);
                }
            }
            row_ptr.push(col_idx.len());
        }

        Self {
            nrows,
            ncols,
            row_ptr,
            col_idx,
            values,
        }
    }

    /// Build a CSR matrix from a dense `DMatrix`, dropping entries with
    /// absolute value below `tol`.
    pub fn from_dense(mat: &DMatrix<f64>, tol: f64) -> Self {
        let (nrows, ncols) = mat.shape();
        let mut row_ptr = Vec::with_capacity(nrows + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();

        row_ptr.push(0);
        for r in 0..nrows {
            for c in 0..ncols {
                let v = mat[(r, c)];
                if v.abs() > tol {
                    col_idx.push(c);
                    values.push(v);
                }
            }
            row_ptr.push(col_idx.len());
        }

        Self {
            nrows,
            ncols,
            row_ptr,
            col_idx,
            values,
        }
    }

    /// Convert to a dense nalgebra matrix.
    pub fn to_dense(&self) -> DMatrix<f64> {
        let mut m = DMatrix::zeros(self.nrows, self.ncols);
        for r in 0..self.nrows {
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                m[(r, self.col_idx[idx])] += self.values[idx];
            }
        }
        m
    }

    /// Number of stored (non-zero) entries.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Fraction of non-zero entries.
    pub fn density(&self) -> f64 {
        let total = self.nrows * self.ncols;
        if total == 0 {
            return 0.0;
        }
        self.nnz() as f64 / total as f64
    }

    /// Sparse matrix-vector multiply: `y = A * x`.
    pub fn spmv(&self, x: &DVector<f64>) -> DVector<f64> {
        assert_eq!(
            x.nrows(),
            self.ncols,
            "Vector length {} does not match ncols {}",
            x.nrows(),
            self.ncols
        );

        let mut y = DVector::zeros(self.nrows);
        for r in 0..self.nrows {
            let mut sum = 0.0;
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                sum += self.values[idx] * x[self.col_idx[idx]];
            }
            y[r] = sum;
        }
        y
    }

    /// Sparse matrix-matrix multiply: `C = self * other` (both CSR).
    pub fn spmm(&self, other: &CsrMatrix) -> CsrMatrix {
        assert_eq!(
            self.ncols, other.nrows,
            "Dimension mismatch: {}x{} * {}x{}",
            self.nrows, self.ncols, other.nrows, other.ncols
        );

        let mut triplets = Vec::new();
        // One dense accumulator for all rows; only the touched entries are
        // reset, so a row costs as much as its products and not `ncols`.
        let mut acc = vec![0.0f64; other.ncols];
        for r in 0..self.nrows {
            // Accumulate row r of C
            let mut touched = Vec::new();
            for idx_a in self.row_ptr[r]..self.row_ptr[r + 1] {
                let k = self.col_idx[idx_a];
                let a_val = self.values[idx_a];
                for idx_b in other.row_ptr[k]..other.row_ptr[k + 1] {
                    let c = other.col_idx[idx_b];
                    if acc[c] == 0.0 {
                        touched.push(c);
                    }
                    acc[c] += a_val * other.values[idx_b];
                }
            }
            for &c in &touched {
                // Also true for NaN, which must not vanish.
                if acc[c] != 0.0 {
                    triplets.push((r, c, acc[c]));
                }
                acc[c] = 0.0; // reset for next row
            }
        }

        CsrMatrix::from_triplets(self.nrows, other.ncols, &triplets)
    }

    /// Transpose the matrix (returns a new CSR matrix).
    pub fn transpose(&self) -> CsrMatrix {
        let mut triplets = Vec::with_capacity(self.values.len());
        for r in 0..self.nrows {
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                triplets.push((self.col_idx[idx], r, self.values[idx]));
            }
        }
        CsrMatrix::from_triplets(self.ncols, self.nrows, &triplets)
    }

    /// Extract the diagonal as a vector.
    ///
    /// Returns a vector of length `min(nrows, ncols)`.
    #[allow(clippy::needless_range_loop)]
    pub fn diagonal(&self) -> DVector<f64> {
        let n = self.nrows.min(self.ncols);
        let mut diag = DVector::zeros(n);
        for r in 0..n {
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                if self.col_idx[idx] == r {
                    diag[r] = self.values[idx];
                    break;
                }
            }
        }
        diag
    }

    /// Scale all entries: `A = alpha * A`.
    pub fn scale(&mut self, alpha: f64) {
        for v in &mut self.values {
            *v *= alpha;
        }
    }

    /// Add a scaled identity: `A = A + sigma * I`.
    ///
    /// Only modifies the diagonal. If a diagonal entry does not already exist
    /// in the sparsity pattern, the matrix is rebuilt with that entry added.
    #[allow(clippy::needless_range_loop)]
    pub fn add_identity(&mut self, sigma: f64) {
        let n = self.nrows.min(self.ncols);
        // Try to modify existing diagonal entries first
        let mut found = vec![false; n];
        for r in 0..n {
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                if self.col_idx[idx] == r {
                    self.values[idx] += sigma;
                    found[r] = true;
                    break;
                }
            }
        }
        // If any diagonal entries were missing, rebuild
        if found.iter().any(|&f| !f) {
            let mut triplets = Vec::with_capacity(self.values.len() + n);
            for r in 0..self.nrows {
                for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                    triplets.push((r, self.col_idx[idx], self.values[idx]));
                }
            }
            for r in 0..n {
                if !found[r] {
                    triplets.push((r, r, sigma));
                }
            }
            let rebuilt = CsrMatrix::from_triplets(self.nrows, self.ncols, &triplets);
            self.row_ptr = rebuilt.row_ptr;
            self.col_idx = rebuilt.col_idx;
            self.values = rebuilt.values;
        }
    }
}

// ---------------------------------------------------------------------------
// Eigensolvers
// ---------------------------------------------------------------------------

/// Deterministic pseudo-random start vector for the iterative eigensolvers.
///
/// The previous start vector was `(1, 1, ..., 1)/sqrt(n)`. That vector is an
/// EXACT eigenvector for the structured SPD matrices these solvers exist to
/// attack (1D/2D discrete Laplacians, Poisson stencils with Dirichlet
/// boundaries), so the iteration was a fixed point from the first step and the
/// routine reported success on whichever eigenvalue it happened to sit on
/// (eigenvalue 1 instead of 3 for [[2,-1],[-1,2]]). A fixed LCG stream keeps
/// the routine reproducible while making the degenerate case unreachable in
/// practice.
fn deterministic_start(n: usize, seed: u64) -> DVector<f64> {
    let mut s = seed;
    let mut v = DVector::zeros(n);
    for i in 0..n {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        // Top 53 bits -> [0, 1) -> (-1, 1)
        let u = ((s >> 11) as f64) * (2.0 / ((1u64 << 53) as f64)) - 1.0;
        // Never seed a component of exactly 0.
        v[i] = if u == 0.0 { 0.5 } else { u };
    }
    let norm = v.norm();
    if norm > 0.0 {
        v /= norm;
    }
    v
}

/// Which eigenvalues to compute.
#[derive(Debug, Clone, Copy)]
pub enum EigWhich {
    /// The algebraically largest eigenvalues, as SciPy's `which="LA"`: of -10,
    /// 1 and 2 that is 2.
    Largest,
    /// The algebraically smallest eigenvalues, as SciPy's `which="SA"`: of -10,
    /// 1 and 2 that is -10. For the smallest magnitude use `NearSigma(0.0)`.
    Smallest,
    /// Eigenvalues closest to a given shift.
    NearSigma(f64),
}

/// Power iteration for finding the largest eigenvalue/eigenvector of a
/// symmetric matrix.
///
/// Returns `(eigenvalue, eigenvector)`. The returned pair is accepted only
/// when the residual `||A v - lambda v|| / (||A|| * ||v||)` is within `tol`;
/// otherwise an `Err` is returned rather than an unconverged result reported as
/// success.
pub fn eigs_power(
    a: &CsrMatrix,
    max_iters: usize,
    tol: f64,
) -> Result<(f64, DVector<f64>), String> {
    assert_eq!(a.nrows, a.ncols, "Matrix must be square");
    let n = a.nrows;
    if n == 0 {
        return Err("Matrix must be non-empty".into());
    }

    // Randomised (but deterministic) start vector: an all-ones start is an
    // eigenvector for structured SPD matrices, which froze the iteration.
    let mut v = deterministic_start(n, 0x2545_f491_4f6c_dd1d);
    let anorm = matrix_inf_norm(a).max(1e-300);
    // `tol` is the caller's absolute tolerance on the eigenvalue; the residual
    // gets a floor at 1e-8 relative, which is well below the accuracy the
    // recurrence can deliver for any realistic n yet far above the roundoff of
    // a converged Ritz pair.
    let res_tol = (tol / anorm).max(1e-8);
    let mut eigenvalue = 0.0;

    for _ in 0..max_iters {
        let w = a.spmv(&v);
        let norm = w.norm();
        if norm < 1e-300 {
            return Err("Power iteration: zero vector encountered".into());
        }
        v = w / norm;
        // Re-evaluate the Rayleigh quotient at the NEW iterate, so the
        // returned lambda and v are always the same pair.
        let av = a.spmv(&v);
        let new_eigenvalue = v.dot(&av);
        // The residual is the only real convergence proof: a vanishing
        // eigenvalue change is also satisfied by ANY eigenvector of the matrix
        // (the all-ones start is exactly one for the discrete Laplacian), and
        // reporting that as success returned the smallest eigenvalue.
        if residual_ok(a, new_eigenvalue, &v, res_tol) && (new_eigenvalue - eigenvalue).abs() < tol
        {
            return Ok((new_eigenvalue, v));
        }
        eigenvalue = new_eigenvalue;
    }

    if !residual_ok(a, eigenvalue, &v, res_tol) {
        return Err(format!(
            "Power iteration failed to converge: residual test not satisfied \
             (lambda = {eigenvalue}, tol = {tol})"
        ));
    }

    Ok((eigenvalue, v))
}

/// Scale bound `||A||_inf` used to normalise the eigenpair residual.
fn matrix_inf_norm(a: &CsrMatrix) -> f64 {
    let mut best = 0.0_f64;
    for r in 0..a.nrows {
        let mut s = 0.0_f64;
        for idx in a.row_ptr[r]..a.row_ptr[r + 1] {
            s += a.values[idx].abs();
        }
        if s > best {
            best = s;
        }
    }
    best
}

/// True when `||A v - lambda v|| <= tol * ||A|| * ||v||`.
///
/// The Rayleigh quotient used by the iterative solvers can be a stationary
/// point of a completely wrong (non-dominant) eigenpair, so convergence has to
/// be confirmed against the residual rather than assumed.
fn residual_ok(a: &CsrMatrix, lambda: f64, v: &DVector<f64>, tol: f64) -> bool {
    let av = a.spmv(v);
    let r = (&av - v * lambda).norm();
    let vnorm = v.norm();
    let scale = matrix_inf_norm(a) * vnorm;
    if !r.is_finite() {
        return false;
    }
    r <= tol.max(f64::EPSILON) * scale
}

/// Removes from `w` its components along the orthonormal `basis`, and returns
/// the norm of what is left.
///
/// One Gram-Schmidt pass leaves an error of the order of the rounding of the
/// *original* `w`. When most of `w` cancels, that error is no longer small
/// against the rest, so a second pass is made (Kahan's "twice is enough").
fn orthogonalize(w: &mut DVector<f64>, basis: &[DVector<f64>]) -> f64 {
    let mut before = w.norm();
    for _ in 0..2 {
        for qi in basis {
            let proj = qi.dot(w);
            w.axpy(-proj, qi, 1.0);
        }
        let after = w.norm();
        if after > 0.7 * before {
            return after;
        }
        before = after;
    }
    before
}

/// A deterministic unit vector orthogonal to the whole orthonormal `basis`, or
/// `None` when the basis leaves no room for one.
fn direction_outside(basis: &[DVector<f64>], n: usize) -> Option<DVector<f64>> {
    // The start vector is a unit vector, so for a basis of fewer than n vectors
    // what remains is tiny only by accident; other seeds then succeed.
    for attempt in 0..4 {
        let seed = 0xd1b5_4a32_d192_ed03_u64
            .wrapping_add((basis.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .wrapping_add(attempt);
        let mut w = deterministic_start(n, seed);
        let norm = orthogonalize(&mut w, basis);
        if norm > 1e-6 {
            return Some(w / norm);
        }
    }
    None
}

/// Inverse power iteration for finding the eigenvalue closest to `sigma`.
///
/// Internally solves `(A - sigma*I) * v = v_old` using GMRES at each step.
/// Returns `(eigenvalue, eigenvector)` only when the residual is small. Ending
/// the iteration budget without that residual is `Err`: `diag(4, 9)` with
/// `max_iters = 0` used to return `λ = 0`, and `max_iters = 1` about `4.825`,
/// neither of which is an eigenvalue (they are 4 and 9).
pub fn eigs_inverse_power(
    a: &CsrMatrix,
    sigma: f64,
    max_iters: usize,
    tol: f64,
) -> Result<(f64, DVector<f64>), String> {
    assert_eq!(a.nrows, a.ncols, "Matrix must be square");
    let n = a.nrows;
    if n == 0 {
        return Err("Matrix must be non-empty".into());
    }

    // Build shifted matrix: B = A - sigma * I
    let mut b = a.clone();
    b.add_identity(-sigma);

    // Not the all-ones vector, for the reason given at `deterministic_start`:
    // it is an eigenvector of [[2,-1],[-1,2]], so a shift of 2.9 returned 1
    // instead of 3.
    let mut v = deterministic_start(n, 0x2545_f491_4f6c_dd1d);
    let mut eigenvalue = 0.0;
    let anorm = matrix_inf_norm(a).max(1e-300);
    let res_tol = (tol / anorm).max(1e-8);

    for _ in 0..max_iters {
        // Solve B * w = v using CG (or GMRES for non-SPD)
        // Inverse iteration only needs the direction of B⁻¹v and tolerates an
        // inexact solve - B is nearly singular by design when sigma is a good
        // shift - so the GMRES iterate is used even short of 1e-12.
        let (w, _rel_residual) = gmres_iterate(&b, &v, 30, 200, 1e-12);
        let norm = w.norm();
        if !(norm > 0.0) || !norm.is_finite() {
            return Err("Inverse power iteration: zero vector encountered".into());
        }
        v = &w / norm;
        // Rayleigh quotient with original matrix
        let av = a.spmv(&v);
        let new_eigenvalue = v.dot(&av);
        if (new_eigenvalue - eigenvalue).abs() < tol && residual_ok(a, new_eigenvalue, &v, res_tol)
        {
            return Ok((new_eigenvalue, v));
        }
        eigenvalue = new_eigenvalue;
    }

    if !residual_ok(a, eigenvalue, &v, res_tol) {
        return Err(format!(
            "Inverse power iteration failed to converge: residual test not satisfied \
             (lambda = {eigenvalue}, tol = {tol})"
        ));
    }

    Ok((eigenvalue, v))
}

/// Lanczos algorithm for computing `k` eigenvalues (and eigenvectors) of a
/// symmetric sparse matrix.
///
/// Returns `(eigenvalues, eigenvectors)` where eigenvalues is a vector of
/// length `k` and eigenvectors is an `n x k` matrix. Eigenvalues are sorted
/// by the criterion specified in `which` (descending for `Largest`, ascending
/// for `Smallest`). An eigenvalue that repeats is returned as many times as it
/// occurs, given a `max_iters` that lets the iteration reach the copies.
///
/// `Err` when the matrix holds a non-finite entry, or when a returned pair would
/// not satisfy `||A v - lambda v|| <= tol * ||A|| * ||v||`.
pub fn eigsh(
    a: &CsrMatrix,
    k: usize,
    which: EigWhich,
    max_iters: usize,
    tol: f64,
) -> Result<(DVector<f64>, DMatrix<f64>), String> {
    assert_eq!(a.nrows, a.ncols, "Matrix must be square");
    let n = a.nrows;
    if k == 0 || k > n {
        return Err(format!("k={} must be in [1, n={}]", k, n));
    }

    let anorm = matrix_inf_norm(a);
    if !anorm.is_finite() || !a.values.iter().all(|v| v.is_finite()) {
        return Err("Matrix holds a non-finite entry, or its norm overflows".into());
    }

    // Number of Lanczos vectors to compute (use more than k for better convergence)
    let m = max_iters.max(k + 1).min(n);

    // An off-diagonal this small is rounding: the Krylov space is invariant.
    // It is measured against the matrix, so the scale of A does not matter.
    let breakdown = 16.0 * f64::EPSILON * anorm;

    // Lanczos vectors (stored as columns)
    let mut q_vecs: Vec<DVector<f64>> = Vec::with_capacity(m + 1);
    // Tridiagonal entries
    let mut alpha = Vec::with_capacity(m); // diagonal
    let mut beta = Vec::with_capacity(m); // sub-diagonal

    // Start with a randomised (deterministic) vector. An all-ones start makes
    // A*q0 proportional to q0 for structured SPD matrices (Laplacian,
    // Poisson), so b_0 = 0, the loop broke at j = 0 and the routine returned a
    // single Ritz value while reporting success — even for k > 1.
    let q0 = deterministic_start(n, 0x2545_f491_4f6c_dd1d);
    q_vecs.push(q0);

    let mut w;
    for j in 0..m {
        w = a.spmv(&q_vecs[j]);
        let a_j = q_vecs[j].dot(&w);
        alpha.push(a_j);

        // w = w - alpha_j * q_j
        w -= &q_vecs[j] * a_j;
        if j > 0 {
            // w = w - beta_{j-1} * q_{j-1}
            w -= &q_vecs[j - 1] * beta[j - 1];
        }

        if j + 1 == m {
            break;
        }

        // Re-orthogonalize (full, for numerical stability)
        let b_j = orthogonalize(&mut w, &q_vecs);
        if !b_j.is_finite() {
            return Err("Lanczos overflowed".into());
        }
        if b_j > breakdown {
            beta.push(b_j);
            q_vecs.push(w / b_j);
            continue;
        }

        // An invariant subspace was reached. A Krylov space holds only one
        // vector per distinct eigenvalue, so stopping here would drop the other
        // copies of a repeated one (diag(3,3,1) gave 3, 1). Go on in the
        // orthogonal complement. A maps the subspace into itself, so the new
        // block is not coupled to it: the off-diagonal is exactly 0.
        match direction_outside(&q_vecs, n) {
            Some(q) => {
                beta.push(0.0);
                q_vecs.push(q);
            }
            None => break,
        }
    }

    let m_actual = alpha.len();
    if m_actual == 0 {
        return Err("Lanczos produced no vectors".into());
    }

    // Build tridiagonal matrix T and solve dense eigenproblem
    let mut t = DMatrix::zeros(m_actual, m_actual);
    for i in 0..m_actual {
        t[(i, i)] = alpha[i];
        if i + 1 < m_actual && i < beta.len() {
            t[(i, i + 1)] = beta[i];
            t[(i + 1, i)] = beta[i];
        }
    }

    let eigen = t.clone().symmetric_eigen();
    let vals = eigen.eigenvalues;
    let vecs_t = eigen.eigenvectors;

    // Sort eigenvalues according to `which`
    let mut indices: Vec<usize> = (0..vals.len()).collect();
    match which {
        EigWhich::Largest => {
            indices.sort_by(|&i, &j| vals[j].total_cmp(&vals[i]));
        }
        EigWhich::Smallest => {
            indices.sort_by(|&i, &j| vals[i].total_cmp(&vals[j]));
        }
        EigWhich::NearSigma(sigma) => {
            indices.sort_by(|&i, &j| {
                let di = (vals[i] - sigma).abs();
                let dj = (vals[j] - sigma).abs();
                di.total_cmp(&dj)
            });
        }
    }

    let k_actual = k.min(m_actual);
    if k_actual < k {
        // Never hand back a short result as success: the caller asked for k
        // eigenvalues and the Krylov space only yielded k_actual distinct ones.
        return Err(format!(
            "Lanczos produced only {k_actual} of the requested {k} eigenvalues"
        ));
    }
    let mut result_vals = DVector::zeros(k_actual);
    let mut result_vecs = DMatrix::zeros(n, k_actual);

    // Map Ritz vectors back to original space: v_i = Q * z_i
    let q_count = q_vecs.len();
    for (out_col, &idx) in indices.iter().take(k_actual).enumerate() {
        result_vals[out_col] = vals[idx];
        for j in 0..m_actual.min(q_count) {
            let coeff = vecs_t[(j, idx)];
            result_vecs.column_mut(out_col).axpy(coeff, &q_vecs[j], 1.0);
        }
        // Normalize
        let norm = result_vecs.column(out_col).norm();
        if norm > 1e-15 {
            result_vecs.column_mut(out_col).scale_mut(1.0 / norm);
        }
    }

    // Verify the returned pairs really are eigenpairs of the ORIGINAL matrix
    // before reporting success.
    let scale = anorm;
    for c in 0..k_actual {
        let v = result_vecs.column(c).clone_owned();
        let av = a.spmv(&v);
        let r = (&av - &v * result_vals[c]).norm();
        if !(r <= tol.max(f64::EPSILON) * scale * v.norm()) {
            return Err(format!(
                "Lanczos residual check failed for Ritz pair {c}: \
                 ||Av - lambda v|| = {r} exceeds tol * ||A|| * ||v||"
            ));
        }
    }

    Ok((result_vals, result_vecs))
}

// ---------------------------------------------------------------------------
// Iterative linear solvers
// ---------------------------------------------------------------------------

/// Conjugate Gradient solver for symmetric positive-definite systems `A x = b`.
///
/// Stops when the relative residual `‖b − A x‖ / ‖b‖ < tol`. Returns `Err`
/// (with the achieved relative residual) if that does not happen within
/// `max_iters` iterations, and if a search direction has non-positive
/// curvature `pᵀ A p ≤ 0` - the matrix is not positive definite. A zero `b`
/// gives the zero solution.
///
/// No threshold here is absolute: the old `1e-15` / `1e-30` cut-offs turned a
/// system scaled by `1e-16` into `Ok([0, 0, 0])`, and the iteration cap
/// returned `Ok` at any residual (one step on `[[4, 1], [1, 3]]`: 0.71).
pub fn cg_solve(
    a: &CsrMatrix,
    b: &DVector<f64>,
    max_iters: usize,
    tol: f64,
) -> Result<DVector<f64>, String> {
    assert_eq!(a.nrows, a.ncols, "Matrix must be square for CG");
    assert_eq!(a.nrows, b.nrows(), "Dimension mismatch");

    let n = a.nrows;
    let mut x = DVector::zeros(n);
    let b_norm = b.norm();
    if b_norm == 0.0 {
        return Ok(x);
    }
    let mut r = b.clone(); // r = b - A*x, but x=0 so r=b
    let mut p = r.clone();
    let mut rs_old = r.dot(&r);

    for it in 0..max_iters {
        let ap = a.spmv(&p);
        let p_ap = p.dot(&ap);
        if !(p_ap > 0.0) {
            return Err(format!(
                "CG breakdown at iteration {it}: pᵀAp = {p_ap:e} <= 0, the matrix is \
                 not positive definite (relative residual {:e})",
                rs_old.sqrt() / b_norm
            ));
        }
        let alpha = rs_old / p_ap;
        x += &p * alpha;
        r -= &ap * alpha;
        let rs_new = r.dot(&r);
        if rs_new.sqrt() / b_norm < tol {
            return Ok(x);
        }
        let beta = rs_new / rs_old;
        p = &r + &p * beta;
        rs_old = rs_new;
    }

    let res = (b - a.spmv(&x)).norm() / b_norm;
    if res < tol {
        return Ok(x);
    }
    Err(format!(
        "CG did not converge in {max_iters} iterations: relative residual {res:e} \
         (tol {tol:e})"
    ))
}

/// Restarted GMRES, returning the iterate and its relative residual whether or
/// not `tol` was reached. `max_iters` counts Arnoldi steps over all cycles.
pub(crate) fn gmres_iterate(
    a: &CsrMatrix,
    b: &DVector<f64>,
    restart: usize,
    max_iters: usize,
    tol: f64,
) -> (DVector<f64>, f64) {
    let n = a.nrows;
    let mut x = DVector::zeros(n);
    let b_norm = b.norm();
    if b_norm == 0.0 {
        return (x, 0.0);
    }
    let m = restart.max(1).min(n.max(1));
    let mut used = 0usize;

    loop {
        let r = b - &a.spmv(&x);
        let r_norm = r.norm();
        if r_norm / b_norm < tol || used >= max_iters || r_norm == 0.0 {
            return (x, r_norm / b_norm);
        }

        // Arnoldi basis vectors
        let mut v: Vec<DVector<f64>> = Vec::with_capacity(m + 1);
        v.push(&r / r_norm);

        // Upper Hessenberg matrix H (stored as (m+1) x m), reduced in place
        // to upper triangular by Givens rotations.
        let mut h = DMatrix::zeros(m + 1, m);
        // Transformed RHS for least squares
        let mut g = DVector::zeros(m + 1);
        g[0] = r_norm;

        let mut cs: Vec<f64> = Vec::with_capacity(m);
        let mut sn: Vec<f64> = Vec::with_capacity(m);

        let mut j = 0;
        while j < m && used < max_iters {
            used += 1;
            let mut wj = a.spmv(&v[j]);
            let w_norm = wj.norm();

            // Arnoldi: modified Gram-Schmidt against previous basis vectors
            for i in 0..=j {
                h[(i, j)] = v[i].dot(&wj);
                wj -= &v[i] * h[(i, j)];
            }
            let h_next = wj.norm();
            h[(j + 1, j)] = h_next;
            // Lucky breakdown: A v_j lies in the current Krylov space, judged
            // relative to |A v_j| (not against an absolute 1e-15, which
            // fired on any matrix scaled by 1e-16).
            let breakdown = h_next <= (n as f64) * f64::EPSILON * w_norm;
            if !breakdown {
                v.push(wj / h_next);
            }

            // Apply previous Givens rotations to column j of H. This must
            // happen before leaving on a breakdown too: skipping it left the
            // triangular solve with an unrotated column.
            for i in 0..j {
                let temp = cs[i] * h[(i, j)] + sn[i] * h[(i + 1, j)];
                h[(i + 1, j)] = -sn[i] * h[(i, j)] + cs[i] * h[(i + 1, j)];
                h[(i, j)] = temp;
            }

            // New rotation zeroing H[j+1, j]
            let a_jj = h[(j, j)];
            let a_j1j = h[(j + 1, j)];
            let denom = a_jj.hypot(a_j1j);
            if denom == 0.0 {
                cs.push(1.0);
                sn.push(0.0);
            } else {
                cs.push(a_jj / denom);
                sn.push(a_j1j / denom);
            }
            h[(j, j)] = cs[j] * a_jj + sn[j] * a_j1j;
            h[(j + 1, j)] = 0.0;

            let temp = cs[j] * g[j] + sn[j] * g[j + 1];
            g[j + 1] = -sn[j] * g[j] + cs[j] * g[j + 1];
            g[j] = temp;

            j += 1;
            if breakdown || g[j].abs() / b_norm < tol {
                break;
            }
        }

        // Back-substitute H(0..j, 0..j) y = g(0..j). A zero pivot means the
        // Krylov space is singular for A; that direction is dropped.
        let mut y = DVector::zeros(j);
        for i in (0..j).rev() {
            let mut s = g[i];
            for k in (i + 1)..j {
                s -= h[(i, k)] * y[k];
            }
            y[i] = if h[(i, i)] == 0.0 { 0.0 } else { s / h[(i, i)] };
        }
        for i in 0..j {
            x += &v[i] * y[i];
        }
    }
}

/// GMRES(restart) solver for general sparse systems `A x = b`.
///
/// Uses the restarted Generalized Minimal Residual method. The `restart`
/// parameter controls how many Arnoldi vectors are kept before restarting
/// (typical value: 30); `max_iters` caps the total number of Arnoldi steps.
///
/// Returns `Ok(x)` only if `‖b − A x‖ / ‖b‖ < tol`, else `Err` with the
/// achieved relative residual. Breakdown and pivot tests are relative. A zero
/// `b` gives the zero solution.
///
/// Before: a lucky breakdown left the loop before the earlier Givens rotations
/// were applied to the last column (`diag(1, 2)`, `b = [1, 1]`, one cycle of 2:
/// relative residual 0.107 instead of exact), absolute `1e-15` thresholds
/// returned `Ok([0, 0, 0])` for `1e-16 · diag(1, 2, 3)`, and the iteration cap
/// returned `Ok` at any residual.
pub fn gmres_solve(
    a: &CsrMatrix,
    b: &DVector<f64>,
    restart: usize,
    max_iters: usize,
    tol: f64,
) -> Result<DVector<f64>, String> {
    assert_eq!(a.nrows, a.ncols, "Matrix must be square for GMRES");
    assert_eq!(a.nrows, b.nrows(), "Dimension mismatch");
    let (x, res) = gmres_iterate(a, b, restart, max_iters, tol);
    if res < tol || b.norm() == 0.0 {
        Ok(x)
    } else {
        Err(format!(
            "GMRES({restart}) did not converge in {max_iters} iterations: relative \
             residual {res:e} (tol {tol:e})"
        ))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{DMatrix, DVector};

    fn approx_eq(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() < eps
    }

    #[test]
    fn test_csr_from_triplets_to_dense_roundtrip() {
        let triplets = vec![
            (0, 0, 1.0),
            (0, 2, 2.0),
            (1, 1, 3.0),
            (2, 0, 4.0),
            (2, 2, 5.0),
        ];
        let csr = CsrMatrix::from_triplets(3, 3, &triplets);
        let dense = csr.to_dense();
        let expected =
            DMatrix::from_row_slice(3, 3, &[1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0]);
        assert_eq!(dense, expected);
    }

    #[test]
    fn test_csr_from_dense_roundtrip() {
        let mat = DMatrix::from_row_slice(3, 3, &[1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0]);
        let csr = CsrMatrix::from_dense(&mat, 1e-15);
        let back = csr.to_dense();
        assert_eq!(mat, back);
        assert_eq!(csr.nnz(), 5); // 5 non-zero entries
    }

    #[test]
    fn test_spmv_known_result() {
        // A = [[2, 0, 1], [0, 3, 0], [1, 0, 4]]
        let triplets = vec![
            (0, 0, 2.0),
            (0, 2, 1.0),
            (1, 1, 3.0),
            (2, 0, 1.0),
            (2, 2, 4.0),
        ];
        let a = CsrMatrix::from_triplets(3, 3, &triplets);
        let x = DVector::from_column_slice(&[1.0, 2.0, 3.0]);
        let y = a.spmv(&x);
        // [2*1+0*2+1*3, 0*1+3*2+0*3, 1*1+0*2+4*3] = [5, 6, 13]
        assert!(approx_eq(y[0], 5.0, 1e-12));
        assert!(approx_eq(y[1], 6.0, 1e-12));
        assert!(approx_eq(y[2], 13.0, 1e-12));
    }

    #[test]
    fn test_spmm() {
        // A = [[1, 2], [3, 4]], B = [[5, 6], [7, 8]]
        // C = A * B = [[19, 22], [43, 50]]
        let a =
            CsrMatrix::from_triplets(2, 2, &[(0, 0, 1.0), (0, 1, 2.0), (1, 0, 3.0), (1, 1, 4.0)]);
        let b =
            CsrMatrix::from_triplets(2, 2, &[(0, 0, 5.0), (0, 1, 6.0), (1, 0, 7.0), (1, 1, 8.0)]);
        let c = a.spmm(&b);
        let dense_c = c.to_dense();
        let expected = DMatrix::from_row_slice(2, 2, &[19.0, 22.0, 43.0, 50.0]);
        assert_eq!(dense_c, expected);
    }

    #[test]
    fn test_diagonal_and_density() {
        let triplets = vec![(0, 0, 10.0), (0, 1, 1.0), (1, 1, 20.0), (2, 2, 30.0)];
        let csr = CsrMatrix::from_triplets(3, 3, &triplets);
        let diag = csr.diagonal();
        assert!(approx_eq(diag[0], 10.0, 1e-15));
        assert!(approx_eq(diag[1], 20.0, 1e-15));
        assert!(approx_eq(diag[2], 30.0, 1e-15));
        // 4 nnz out of 9
        assert!(approx_eq(csr.density(), 4.0 / 9.0, 1e-12));
    }

    #[test]
    fn test_scale_and_add_identity() {
        let triplets = vec![(0, 0, 2.0), (1, 1, 3.0)];
        let mut csr = CsrMatrix::from_triplets(2, 2, &triplets);
        csr.scale(2.0);
        let d = csr.to_dense();
        assert!(approx_eq(d[(0, 0)], 4.0, 1e-15));
        assert!(approx_eq(d[(1, 1)], 6.0, 1e-15));

        csr.add_identity(1.0);
        let d2 = csr.to_dense();
        assert!(approx_eq(d2[(0, 0)], 5.0, 1e-15));
        assert!(approx_eq(d2[(1, 1)], 7.0, 1e-15));
    }

    #[test]
    fn test_transpose() {
        let triplets = vec![(0, 1, 5.0), (1, 0, 3.0), (2, 2, 7.0)];
        let a = CsrMatrix::from_triplets(3, 3, &triplets);
        let at = a.transpose();
        let dense_at = at.to_dense();
        assert!(approx_eq(dense_at[(1, 0)], 5.0, 1e-15));
        assert!(approx_eq(dense_at[(0, 1)], 3.0, 1e-15));
        assert!(approx_eq(dense_at[(2, 2)], 7.0, 1e-15));
    }

    #[test]
    fn test_power_iteration_dominant_eigenvalue() {
        // Diagonal matrix with eigenvalues 1, 2, 5 => dominant = 5
        let triplets = vec![(0, 0, 1.0), (1, 1, 2.0), (2, 2, 5.0)];
        let a = CsrMatrix::from_triplets(3, 3, &triplets);
        let (val, vec) = eigs_power(&a, 1000, 1e-10).unwrap();
        assert!(approx_eq(val, 5.0, 1e-6));
        // Eigenvector should be aligned with e3
        assert!(vec[2].abs() > 0.99);
    }

    #[test]
    fn test_eigsh_largest_eigenvalues() {
        // Diagonal matrix with eigenvalues 1, 2, 3, 4, 5
        let triplets: Vec<_> = (0..5).map(|i| (i, i, (i + 1) as f64)).collect();
        let a = CsrMatrix::from_triplets(5, 5, &triplets);
        let (vals, vecs) = eigsh(&a, 3, EigWhich::Largest, 100, 1e-10).unwrap();
        assert_eq!(vals.len(), 3);
        // Should be 5, 4, 3 (descending)
        assert!(approx_eq(vals[0], 5.0, 1e-6));
        assert!(approx_eq(vals[1], 4.0, 1e-6));
        assert!(approx_eq(vals[2], 3.0, 1e-6));
        // Each eigenvector column should have unit norm
        for c in 0..3 {
            assert!(approx_eq(vecs.column(c).norm(), 1.0, 1e-10));
        }
    }

    #[test]
    fn test_eigsh_smallest_eigenvalues() {
        let triplets: Vec<_> = (0..5).map(|i| (i, i, (i + 1) as f64)).collect();
        let a = CsrMatrix::from_triplets(5, 5, &triplets);
        let (vals, _) = eigsh(&a, 2, EigWhich::Smallest, 100, 1e-10).unwrap();
        assert!(approx_eq(vals[0], 1.0, 1e-6));
        assert!(approx_eq(vals[1], 2.0, 1e-6));
    }

    #[test]
    fn test_cg_solve_spd_system() {
        // SPD matrix: A = [[4, 1], [1, 3]], b = [1, 2]
        // Solution: x = [1/11, 7/11]
        let triplets = vec![(0, 0, 4.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 3.0)];
        let a = CsrMatrix::from_triplets(2, 2, &triplets);
        let b = DVector::from_column_slice(&[1.0, 2.0]);
        let x = cg_solve(&a, &b, 100, 1e-10).unwrap();
        assert!(approx_eq(x[0], 1.0 / 11.0, 1e-8));
        assert!(approx_eq(x[1], 7.0 / 11.0, 1e-8));
    }

    #[test]
    fn test_gmres_solve_general_system() {
        // Non-symmetric system: A = [[2, 1], [0, 3]], b = [5, 9]
        // Solution: x = [1, 3]
        let triplets = vec![(0, 0, 2.0), (0, 1, 1.0), (1, 1, 3.0)];
        let a = CsrMatrix::from_triplets(2, 2, &triplets);
        let b = DVector::from_column_slice(&[5.0, 9.0]);
        let x = gmres_solve(&a, &b, 10, 100, 1e-10).unwrap();
        assert!(approx_eq(x[0], 1.0, 1e-8));
        assert!(approx_eq(x[1], 3.0, 1e-8));
    }

    #[test]
    fn test_inverse_power_iteration() {
        // Diagonal matrix with eigenvalues 1, 5, 10
        // Shift sigma=0.5 should find eigenvalue closest to 0.5 => 1.0
        let triplets = vec![(0, 0, 1.0), (1, 1, 5.0), (2, 2, 10.0)];
        let a = CsrMatrix::from_triplets(3, 3, &triplets);
        let (val, _) = eigs_inverse_power(&a, 0.5, 200, 1e-8).unwrap();
        assert!(approx_eq(val, 1.0, 1e-4));
    }

    #[test]
    fn test_eigsh_near_sigma() {
        // Eigenvalues 1, 3, 5, 7, 9 — find 2 nearest to 6.0 => 5 and 7
        let triplets: Vec<_> = (0..5).map(|i| (i, i, (2 * i + 1) as f64)).collect();
        let a = CsrMatrix::from_triplets(5, 5, &triplets);
        let (vals, _) = eigsh(&a, 2, EigWhich::NearSigma(6.0), 100, 1e-10).unwrap();
        let mut sorted: Vec<f64> = vals.iter().copied().collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(approx_eq(sorted[0], 5.0, 1e-6));
        assert!(approx_eq(sorted[1], 7.0, 1e-6));
    }
}
