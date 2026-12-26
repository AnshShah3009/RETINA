//! General-purpose linear algebra module.
//!
//! Provides a unified, friendly interface over nalgebra's decompositions
//! plus additional utilities like pseudo-inverse, null space, condition number,
//! and a basic compressed sparse row (CSR) matrix type.
//!
//! # Example
//!
//! ```rust
//! use nalgebra::{DMatrix, DVector};
//! use cv_math::linalg;
//!
//! let a = DMatrix::from_row_slice(2, 2, &[2.0, 1.0, 5.0, 3.0]);
//! let b = DVector::from_column_slice(&[4.0, 7.0]);
//! let x = linalg::solve(&a, &b).unwrap();
//! assert!((x[0] - 5.0).abs() < 1e-10);
//! assert!((x[1] + 6.0).abs() < 1e-10);
//! ```

use nalgebra::{DMatrix, DVector, Matrix3, SMatrix, SVector, Vector3};
use num_traits::Float;

// ---------------------------------------------------------------------------
// Matrix decompositions
// ---------------------------------------------------------------------------

/// LU decomposition with partial pivoting.
///
/// Returns `(L, U, pivot_indices)` where `P * A = L * U`.
/// `pivot_indices[i]` is the row that row `i` was swapped with during
/// factorization.
#[allow(clippy::type_complexity)]
pub fn lu_decompose(a: &DMatrix<f64>) -> Result<(DMatrix<f64>, DMatrix<f64>, Vec<usize>), String> {
    let (m, n) = a.shape();
    if m == 0 || n == 0 {
        return Err("Matrix must be non-empty".into());
    }

    let lu = a.clone().lu();

    // Extract L and U via the LU struct.
    // nalgebra LU gives us P*A = L*U, with the permutation available from `lu.p()`.
    let l = lu.l();
    let u = lu.u();

    // Recover the permutation from nalgebra's own pivot sequence rather than
    // matching rows of L*U against A: the previous row-matching used a fixed
    // 1e-10 tolerance, so for large-magnitude matrices no row matched and every
    // pivot silently stayed 0.
    let perm = lu.p();
    let mut perm_mat = DMatrix::<f64>::identity(m, m);
    perm.permute_rows(&mut perm_mat);

    // Row i of P*A equals row `pivots[i]` of A, i.e. the single 1 in row i of
    // the permutation matrix sits in column `pivots[i]`.
    let mut pivots = vec![0usize; m];
    for i in 0..m {
        for j in 0..m {
            if perm_mat[(i, j)] != 0.0 {
                pivots[i] = j;
                break;
            }
        }
    }

    Ok((l, u, pivots))
}

/// Solve `A x = b` using LU decomposition.
pub fn lu_solve(a: &DMatrix<f64>, b: &DVector<f64>) -> Result<DVector<f64>, String> {
    let (m, n) = a.shape();
    if m != n {
        return Err(format!("Matrix must be square, got {}x{}", m, n));
    }
    if m != b.nrows() {
        return Err("Dimension mismatch between A and b".into());
    }

    let lu = a.clone().lu();
    lu.solve(b)
        .ok_or_else(|| "LU solve failed (singular matrix)".into())
}

/// QR decomposition via Householder reflections.
///
/// Returns `(Q, R)` where `A = Q * R`, Q is orthogonal and R is upper
/// triangular.
pub fn qr_decompose(a: &DMatrix<f64>) -> Result<(DMatrix<f64>, DMatrix<f64>), String> {
    let (m, n) = a.shape();
    if m == 0 || n == 0 {
        return Err("Matrix must be non-empty".into());
    }

    let qr = a.clone().qr();
    let q = qr.q();
    let r = qr.r();
    Ok((q, r))
}

/// Solve the least-squares problem min ||Ax - b||^2 via QR decomposition.
pub fn qr_solve(a: &DMatrix<f64>, b: &DVector<f64>) -> Result<DVector<f64>, String> {
    if a.nrows() != b.nrows() {
        return Err("Dimension mismatch between A and b".into());
    }

    let (q, r) = qr_decompose(a)?;
    let qt_b = q.transpose() * b;

    // Back-substitute: R x = Q^T b (use only the first n rows)
    let n = a.ncols();
    if a.nrows() < n {
        return Err(format!(
            "under-determined system ({}x{}): QR least-squares path requires m >= n",
            a.nrows(),
            n
        ));
    }
    let r_top = r.rows(0, n).clone_owned();
    let qt_b_top = qt_b.rows(0, n).clone_owned();

    // A pivot is numerically zero when it is tiny next to its own column, not
    // next to the largest pivot. Comparing every diagonal entry to
    // `eps * |R[0,0]|` rejected `diag(1e16, 1)` (solution `(1, 3)`) because
    // `eps * 1e16 ≈ 2.22` and the second pivot is 1. Column scaling still
    // accepts a well-conditioned system that has been scaled down: the pivot
    // and the column norm shrink together. An exactly zero pivot has column
    // norm 0, and `0 <= eps * 0`, so it is still rejected.
    for i in 0..n {
        let mut col_norm = 0.0;
        for k in 0..=i {
            col_norm = col_norm.hypot(r_top[(k, i)]);
        }
        let pivot = r_top[(i, i)];
        if !pivot.is_finite() || pivot.abs() <= f64::EPSILON * col_norm {
            return Err("QR solve failed: rank-deficient matrix".into());
        }
    }

    // Back-substitution
    let mut x = DVector::zeros(n);
    for i in (0..n).rev() {
        let mut s = qt_b_top[i];
        for j in (i + 1)..n {
            s -= r_top[(i, j)] * x[j];
        }
        x[i] = s / r_top[(i, i)];
    }

    Ok(x)
}

/// Whether every entry of a matrix is finite.
///
/// The question to ask before an SVD or a Schur decomposition: nalgebra's
/// iterations decide convergence by *comparison*, and every comparison against
/// NaN is false. So one NaN makes the iteration unable to terminate - the call
/// does not return, and nothing reports it. nalgebra 0.33 and 0.35 alike return
/// for a 3x3 with one NaN (with NaN singular values), but not for a 4x4.
///
/// A hang is worse than a wrong answer, so this must be checked before the call
/// rather than after. The functions of this module do so themselves.
pub fn is_finite(a: &DMatrix<f64>) -> bool {
    a.iter().all(|v| v.is_finite())
}

/// Guarded singular value decomposition: another name for [`svd`], which has
/// the same guard.
pub fn try_svd(a: &DMatrix<f64>) -> Result<(DMatrix<f64>, DVector<f64>, DMatrix<f64>), String> {
    svd(a)
}

/// Singular Value Decomposition.
///
/// Returns `(U, sigma, Vt)` where `A = U * diag(sigma) * Vt`, or an error if
/// the input is empty or holds any non-finite entry (see [`is_finite`]).
#[allow(clippy::type_complexity)]
pub fn svd(a: &DMatrix<f64>) -> Result<(DMatrix<f64>, DVector<f64>, DMatrix<f64>), String> {
    let (m, n) = a.shape();
    if m == 0 || n == 0 {
        return Err("Matrix must be non-empty".into());
    }
    if !is_finite(a) {
        return Err("SVD input holds a non-finite entry".into());
    }

    // Work on a matrix whose largest entry is 1, so that no square overflows.
    let largest = a.amax();
    if largest == 0.0 {
        let k = m.min(n);
        return Ok((
            DMatrix::identity(m, k),
            DVector::zeros(k),
            DMatrix::identity(k, n),
        ));
    }
    let a = a.unscale(largest);

    // nalgebra 0.35 gives wrong singular values with the vectors of some
    // matrices that lack full rank, up to half of the largest one off: its
    // `compute_2x2_uptrig_svd` divides rounding errors by a tiny value. Its
    // rotations are right, so putting the product together shows it.
    let decomp = a.clone().svd(true, true);
    let (mut u, mut sigma, mut vt) = (
        decomp.u.ok_or("SVD failed to compute U")?,
        decomp.singular_values,
        decomp.v_t.ok_or("SVD failed to compute V^T")?,
    );
    let mut product = u.clone();
    for (mut column, s) in product.column_iter_mut().zip(sigma.iter()) {
        column *= *s;
    }
    let error = (product * &vt - &a).norm();
    if !(error <= 20.0 * m.max(n) as f64 * f64::EPSILON * a.norm()) {
        (u, sigma, vt) = if m >= n {
            jacobi_svd(a)
        } else {
            let (v, sigma, ut) = jacobi_svd(a.transpose());
            (ut.transpose(), sigma, v.transpose())
        };
    }
    Ok((u, sigma * largest, vt))
}

/// The thin decomposition of a matrix with at least as many rows as columns by
/// one-sided Jacobi rotations: slower than the usual method, but simple and
/// accurate for every singular value.
fn jacobi_svd(a: DMatrix<f64>) -> (DMatrix<f64>, DVector<f64>, DMatrix<f64>) {
    let (m, n) = a.shape();
    // Turns the columns of `a` until they are orthogonal: `a v = u sigma`.
    let mut u = a;
    let mut v = DMatrix::<f64>::identity(n, n);
    let noise = f64::EPSILON * f64::EPSILON * u.norm_squared();
    // About log2(n) + 5 sweeps are needed.
    for _ in 0..60 {
        let mut turned = false;
        for p in 0..n {
            for q in p + 1..n {
                let (pp, qq) = (u.column(p).norm_squared(), u.column(q).norm_squared());
                let pq = u.column(p).dot(&u.column(q));
                // Columns that are nothing but rounding errors stay as they are.
                if pq.abs() <= f64::EPSILON * (pp * qq).sqrt() || pp.min(qq) <= noise {
                    continue;
                }
                turned = true;
                let cot = (qq - pp) / (2.0 * pq);
                let t = 1f64.copysign(cot) / (cot.abs() + cot.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = c * t;
                for matrix in [&mut u, &mut v] {
                    for i in 0..matrix.nrows() {
                        let (x, y) = (matrix[(i, p)], matrix[(i, q)]);
                        matrix[(i, p)] = c * x - s * y;
                        matrix[(i, q)] = s * x + c * y;
                    }
                }
            }
        }
        if !turned {
            break;
        }
    }

    let norms: Vec<f64> = u.column_iter().map(|c| c.norm()).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]));
    let sigma = DVector::from_fn(n, |k, _| norms[order[k]]);
    let v = v.select_columns(&order);
    let mut u = u.select_columns(&order);
    // The columns of U for singular values at rounding level carry no
    // direction of their own: any that complete the basis will do.
    let small = f64::EPSILON * m as f64 * sigma[0];
    for k in 0..n {
        let mut column = u.column(k) / sigma[k];
        if sigma[k] <= small {
            let mut best = 0.0;
            for i in 0..m {
                let mut e = DVector::from_fn(m, |row, _| f64::from(u8::from(row == i)));
                for _ in 0..2 {
                    for j in 0..k {
                        let along = u.column(j).dot(&e);
                        e.axpy(-along, &u.column(j), 1.0);
                    }
                }
                let norm = e.norm();
                if norm > best {
                    best = norm;
                    column = e / norm;
                }
                // Some axis is at least this far from the k others.
                if best * best >= (m - k) as f64 / m as f64 {
                    break;
                }
            }
        }
        u.set_column(k, &column);
    }
    (u, sigma, v.transpose())
}

/// The singular values: none for an empty matrix, all NaN for one with a
/// non-finite entry, on which nalgebra's iteration does not end. Without the
/// vectors, nalgebra does not have the error that [`svd`] corrects.
fn singular_values(a: &DMatrix<f64>) -> DVector<f64> {
    let count = a.nrows().min(a.ncols());
    if count == 0 || !is_finite(a) {
        return DVector::from_element(count, f64::NAN);
    }
    a.clone().svd(false, false).singular_values
}

/// Eigendecomposition for symmetric matrices.
///
/// Returns `(eigenvalues, eigenvectors)` sorted by ascending eigenvalue.
/// Each column of the eigenvector matrix is an eigenvector.
pub fn eigh(a: &DMatrix<f64>) -> Result<(DVector<f64>, DMatrix<f64>), String> {
    let (m, n) = a.shape();
    if m != n {
        return Err(format!("Matrix must be square, got {}x{}", m, n));
    }

    let eigen = a.clone().symmetric_eigen();
    let vals = eigen.eigenvalues;
    let vecs = eigen.eigenvectors;

    // Sort by ascending eigenvalue
    let mut indices: Vec<usize> = (0..vals.len()).collect();
    indices.sort_by(|&i, &j| vals[i].total_cmp(&vals[j]));

    let sorted_vals = DVector::from_fn(vals.len(), |i, _| vals[indices[i]]);
    let sorted_vecs = DMatrix::from_fn(m, n, |r, c| vecs[(r, indices[c])]);

    Ok((sorted_vals, sorted_vecs))
}

/// Eigenvector of the smallest eigenvalue of a symmetric 3x3 matrix, in closed
/// form.
///
/// The eigenvalues come from the trigonometric (Cardano) method. Only the one
/// that is well separated from the other two is used: its eigenvector is a
/// cross product of rows of `M - lambda I`. If that is the largest eigenvalue,
/// the answer is found in the plane across its eigenvector, where the problem
/// is 2x2 and can be solved without loss. This is the structure of Geometric
/// Tools' `NISymmetricEigensolver3x3`.
///
/// Going straight for the smallest eigenvalue, as this did before, fails when
/// the two smaller ones are close next to the largest, as for a scan line or a
/// thin strip of points: `acos` loses half of the digits there, both look
/// equal, and any direction across the line came back.
///
/// Generic over the scalar type. In `f32` the *input* already limits the
/// result: the error is about `1e-7` times the largest eigenvalue over the gap
/// between the two smallest, so a covariance is better summed in `f64`.
///
/// Degenerate inputs (zero or isotropic matrices) return the unit vector
/// `(0, 0, 1)`.
///
/// ```
/// use cv_math::linalg::min_eigenvector_3x3;
/// use nalgebra::{Matrix3, Vector3};
///
/// // Points spread over 1 m along x and 0.1 mm along y.
/// let covariance = Matrix3::from_diagonal(&Vector3::new(1.0_f64, 1e-8, 0.0));
/// assert_eq!(min_eigenvector_3x3(&covariance).z.abs(), 1.0);
/// ```
pub fn min_eigenvector_3x3<T>(m: &Matrix3<T>) -> Vector3<T>
where
    T: nalgebra::Scalar + Float,
{
    let constant = |v: f64| T::from(v).unwrap();
    let (two, three, six) = (constant(2.0), constant(3.0), constant(6.0));
    let fallback = || Vector3::new(T::zero(), T::zero(), T::one());

    // Normalize to prevent numerical overflow.
    let mut max_c = T::zero();
    for v in m.iter() {
        if v.abs() > max_c {
            max_c = v.abs();
        }
    }
    if max_c < constant(1e-30) {
        return fallback();
    }
    let s = T::one() / max_c;
    let a00 = m[(0, 0)] * s;
    let a01 = m[(0, 1)] * s;
    let a02 = m[(0, 2)] * s;
    let a11 = m[(1, 1)] * s;
    let a12 = m[(1, 2)] * s;
    let a22 = m[(2, 2)] * s;

    let norm = a01 * a01 + a02 * a02 + a12 * a12;
    let q = (a00 + a11 + a22) / three;
    let (d0, d1, d2) = (a00 - q, a11 - q, a22 - q);
    let p = ((d0 * d0 + d1 * d1 + d2 * d2 + two * norm) / six).sqrt();
    if p < constant(1e-10) {
        return fallback();
    }

    // B = (A - q I) / p has the eigenvalues 2 cos(angle + 2 pi i / 3).
    let s = T::one() / p;
    let (b01, b02, b12) = (a01 * s, a02 * s, a12 * s);
    let b = [[d0 * s, b01, b02], [b01, d1 * s, b12], [b02, b12, d2 * s]];
    let half_det = dot3(b[0], cross3(b[1], b[2])) / two;
    let half_det = if half_det > T::one() {
        T::one()
    } else if half_det < -T::one() {
        -T::one()
    } else {
        half_det
    };
    let angle = half_det.acos() / three;

    if half_det < T::zero() {
        // The smallest eigenvalue is the isolated one.
        let smallest = two * (angle + constant(2.0 * std::f64::consts::FRAC_PI_3)).cos();
        return Vector3::from(null_vector_3x3(b, smallest));
    }

    // The largest one is. The answer is a combination of u and v, which span
    // the plane across its eigenvector.
    let axis = null_vector_3x3(b, two * angle.cos());
    let u = if axis[0].abs() > axis[1].abs() {
        [-axis[2], T::zero(), axis[0]]
    } else {
        [T::zero(), axis[2], -axis[1]]
    };
    let u = normalize3(u);
    let v = cross3(axis, u);
    let bu = [dot3(b[0], u), dot3(b[1], u), dot3(b[2], u)];
    let bv = [dot3(b[0], v), dot3(b[1], v), dot3(b[2], v)];
    // [[uBu, uBv], [uBv, vBv]] with eigenvalues mean -+ radius.
    let off = dot3(u, bv);
    let half_diff = (dot3(u, bu) - dot3(v, bv)) / two;
    let radius = (half_diff * half_diff + off * off).sqrt();
    let (cu, cv) = if radius == T::zero() {
        (T::one(), T::zero())
    } else if half_diff >= T::zero() {
        (off, -(half_diff + radius))
    } else {
        (radius - half_diff, -off)
    };
    let n = normalize3([
        cu * u[0] + cv * v[0],
        cu * u[1] + cv * v[1],
        cu * u[2] + cv * v[2],
    ]);

    // The sign of the cross product that `null_vector_3x3` would have chosen.
    let [x, y, z] = [n[0].abs(), n[1].abs(), n[2].abs()];
    let flip = if z >= y && z >= x {
        n[2] < T::zero()
    } else if y >= x {
        n[1] > T::zero()
    } else {
        n[0] < T::zero()
    };
    let sign = if flip { -T::one() } else { T::one() };
    Vector3::new(sign * n[0], sign * n[1], sign * n[2])
}

fn cross3<T: Float>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3<T: Float>(a: [T; 3], b: [T; 3]) -> T {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize3<T: Float>(a: [T; 3]) -> [T; 3] {
    let s = T::one() / dot3(a, a).sqrt();
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Unit eigenvector of the symmetric `m` for an eigenvalue that is well
/// separated from the other two: the longest cross product of two rows of
/// `m - eigenvalue I`.
fn null_vector_3x3<T: Float>(m: [[T; 3]; 3], eigenvalue: T) -> [T; 3] {
    let [mut r0, mut r1, mut r2] = m;
    r0[0] = r0[0] - eigenvalue;
    r1[1] = r1[1] - eigenvalue;
    r2[2] = r2[2] - eigenvalue;
    let (c01, c02, c12) = (cross3(r0, r1), cross3(r0, r2), cross3(r1, r2));
    let (l01, l02, l12) = (dot3(c01, c01), dot3(c02, c02), dot3(c12, c12));
    normalize3(if l01 >= l02 && l01 >= l12 {
        c01
    } else if l02 >= l12 {
        c02
    } else {
        c12
    })
}

/// The eigenvalues `(real, imaginary)` of a square matrix, in the order in
/// which the QR iteration leaves them on the diagonal. The two of a complex pair
/// are neighbours, the one with the positive imaginary part first.
///
/// Use this and not nalgebra's `complex_eigenvalues`, `eigenvalues` or `schur`,
/// which never return for some harmless matrices, like the one below, and for
/// many with a repeated eigenvalue: their QR iteration has no exceptional
/// shifts, and stands still where the usual shift reproduces the matrix.
///
/// # Errors
/// For a matrix that is not square or has a non-finite entry, and if the
/// iteration does not converge.
///
/// ```
/// use nalgebra::Matrix3;
///
/// // The path of three nodes: -sqrt(2), 0 and sqrt(2).
/// let path = Matrix3::new(0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0);
/// let path = nalgebra::DMatrix::from_column_slice(3, 3, path.as_slice());
/// let mut values = cv_math::linalg::eigenvalues(&path).unwrap();
/// values.sort_by(|a, b| a.0.total_cmp(&b.0));
/// assert!((values[2].0 - 2f64.sqrt()).abs() < 1e-14 && values[2].1 == 0.0);
/// ```
pub fn eigenvalues(a: &DMatrix<f64>) -> Result<Vec<(f64, f64)>, String> {
    let (m, n) = a.shape();
    if m != n {
        return Err(format!("Matrix must be square, got {m}x{n}"));
    }
    if !is_finite(a) {
        return Err("eigenvalues: the matrix holds a non-finite entry".into());
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    hessenberg_eigenvalues(a.clone().hessenberg().unpack_h())
        .ok_or_else(|| "eigenvalues: the QR iteration did not converge".into())
}

/// Eigenvalues of an upper Hessenberg matrix by the double-shift QR iteration
/// of Francis, as in EISPACK's `hqr`; `None` if it does not converge.
fn hessenberg_eigenvalues(mut h: DMatrix<f64>) -> Option<Vec<(f64, f64)>> {
    let n = h.nrows();
    let norm = h.norm();
    let mut values = vec![(0.0, 0.0); n];
    // What the exceptional shifts have taken off the diagonal.
    let mut shift = 0.0;
    let mut steps = 0;
    // The rows from `size` on are done.
    let mut size = n;
    while size > 0 {
        let end = size - 1;
        // The part that is left, `start..=end`, begins below a negligible entry.
        // One that is small next to its neighbours has always been neglected;
        // after some steps, small next to the matrix will do.
        let start = (1..=end)
            .rev()
            .find(|&i| {
                let local = h[(i - 1, i - 1)].abs() + h[(i, i)].abs();
                let size = if local == 0.0 || steps > 10 {
                    norm
                } else {
                    local
                };
                h[(i, i - 1)].abs() <= f64::EPSILON * size
            })
            .unwrap_or(0);
        if start > 0 {
            // For good: the rows above are not updated from here on.
            h[(start, start - 1)] = 0.0;
        }

        let x = h[(end, end)];
        if start == end {
            values[end] = (x + shift, 0.0);
            (size, steps) = (end, 0);
            continue;
        }
        let y = h[(end - 1, end - 1)];
        let w = h[(end, end - 1)] * h[(end - 1, end)];
        if start + 1 == end {
            (values[end - 1], values[end]) = eigenvalue_pair(y + shift, x + shift, w);
            (size, steps) = (end - 1, 0);
            continue;
        }

        if steps == 60 {
            return None;
        }
        steps += 1;
        // The shifts are the eigenvalues of the last 2x2 block, by their sum
        // and product. Some regular matrices are reproduced by that, so that
        // every tenth step takes another one.
        let (sum, product) = if steps % 10 == 0 {
            for i in 0..=end {
                h[(i, i)] -= x;
            }
            shift += x;
            let s = h[(end, end - 1)].abs() + h[(end - 1, end - 2)].abs();
            (1.5 * s, s * s)
        } else {
            (x + y, x * y - w)
        };
        double_shift_step(&mut h, start, end, sum, product);
    }
    Some(values)
}

/// The eigenvalues of `[[a, b], [c, d]]` with `bc = b * c`.
fn eigenvalue_pair(a: f64, d: f64, bc: f64) -> ((f64, f64), (f64, f64)) {
    let half_diff = (a - d) / 2.0;
    let disc = half_diff * half_diff + bc;
    let root = disc.abs().sqrt();
    if disc < 0.0 {
        let mean = (a + d) / 2.0;
        return ((mean, root), (mean, -root));
    }
    // The two are d + z and d - bc / z, where nothing cancels in z.
    let z = half_diff + root.copysign(half_diff);
    let other = if z == 0.0 { d } else { d - bc / z };
    ((d + z, 0.0), (other, 0.0))
}

/// One implicit QR step on the rows and columns `start..=end` of `h`, at least
/// three, with two shifts of this sum and product.
fn double_shift_step(h: &mut DMatrix<f64>, start: usize, end: usize, sum: f64, product: f64) {
    for k in start..end {
        let rows = if k + 1 < end { 3 } else { 2 };
        // The column to turn onto its first entry: of (H^2 - sum H + product)
        // at first, then the bulge that this has left below the subdiagonal.
        let column = if k == start {
            let (h00, h10) = (h[(k, k)], h[(k + 1, k)]);
            Vector3::new(
                h00 * (h00 - sum) + product + h[(k, k + 1)] * h10,
                h10 * (h00 + h[(k + 1, k + 1)] - sum),
                h10 * h[(k + 2, k + 1)],
            )
        } else {
            let last = if rows == 3 { h[(k + 2, k - 1)] } else { 0.0 };
            Vector3::new(h[(k, k - 1)], h[(k + 1, k - 1)], last)
        };
        let largest = column.amax();
        if largest == 0.0 {
            continue;
        }
        // I - v v^T / v[0] mirrors `column` onto -alpha e_0.
        let mut v = column / largest;
        let alpha = v.norm().copysign(v[0]);
        v /= alpha;
        v[0] += 1.0;
        if k > start {
            h[(k, k - 1)] = -alpha * largest;
            for i in 1..rows {
                h[(k + i, k - 1)] = 0.0;
            }
        }
        // Only this block is needed, as no eigenvectors are taken from `h`.
        for j in k..=end {
            let dot: f64 = (0..rows).map(|i| v[i] * h[(k + i, j)]).sum();
            for i in 0..rows {
                h[(k + i, j)] -= dot * v[i] / v[0];
            }
        }
        for i in start..=end.min(k + 3) {
            let dot: f64 = (0..rows).map(|j| v[j] * h[(i, k + j)]).sum();
            for j in 0..rows {
                h[(i, k + j)] -= dot * v[j] / v[0];
            }
        }
    }
}

/// General eigendecomposition (eigenvalues may be complex).
///
/// Returns `(eigenvalue_pairs, eigenvector_matrix)` where each eigenvalue pair
/// is `(real_part, imaginary_part)`, from [`eigenvalues`]; column `j` of the matrix is a unit eigenvector for
/// eigenvalue `j`, packed like LAPACK's `dgeev`: for a complex-conjugate pair
/// at `j, j+1` the eigenvector of `λ_j` is `V[:, j] + i·V[:, j+1]` (and its
/// conjugate belongs to `λ_{j+1}`).
///
/// The eigenvectors used to be the Schur vectors `Q` themselves. Those are
/// eigenvectors only for normal matrices: for `[[1, 1], [0, 2]]` the column
/// returned for `λ = 2` was `[0, 1]`, with `‖Av − λv‖ = 1`. Each eigenvector is
/// now the null vector of `A − λI` (its smallest right singular vector); a
/// repeated eigenvalue takes different vectors of the null space, so a
/// non-defective repeated eigenvalue gets independent vectors.
///
/// Every tolerance is relative to the size of `A`: `eig(s A)` has the
/// eigenvalues of `A` times `s` and the same eigenvectors.
///
/// # Errors
/// For a matrix that is not square, has a non-finite entry, or is defective
/// (has no full set of eigenvectors), like `[[1, 1], [0, 1]]`.
#[allow(clippy::type_complexity)]
pub fn eig(a: &DMatrix<f64>) -> Result<(Vec<(f64, f64)>, DMatrix<f64>), String> {
    let (m, n) = a.shape();
    if m != n {
        return Err(format!("Matrix must be square, got {}x{}", m, n));
    }

    if !is_finite(a) {
        return Err("eig: the matrix holds a non-finite entry".into());
    }
    // Work on a matrix whose largest entry is 1, so that every tolerance
    // below is relative.
    let largest = a.amax();
    if largest == 0.0 {
        return Ok((vec![(0.0, 0.0); n], DMatrix::identity(n, n)));
    }
    let a = a.unscale(largest);
    let mut eigenvalues = eigenvalues(&a)?;
    // Rounding splits a repeated real eigenvalue into a complex pair at times,
    // which would have one eigenvector instead of two.
    let rounding = n as f64 * f64::EPSILON * a.norm();
    for (_, im) in &mut eigenvalues {
        if im.abs() <= rounding {
            *im = 0.0;
        }
    }
    // A defective matrix (the Jordan block [[1, 1], [0, 1]]) has only one
    // eigenvector for two equal eigenvalues.
    let vectors = eigenvectors_from_eigenvalues(&a, &eigenvalues)
        .ok_or("eig: the matrix is defective: a repeated eigenvalue lacks eigenvectors")?;
    let residual = eigen_residual(&a, &eigenvalues, &vectors) / a.norm();
    if !(residual.is_finite() && residual <= 1e-10) {
        return Err(format!(
            "eig: eigenvector residual {residual} * ||A|| is too large"
        ));
    }
    for (re, im) in &mut eigenvalues {
        *re *= largest;
        *im *= largest;
    }
    Ok((eigenvalues, vectors))
}

/// Largest `||A v − λ v||` over the packed eigenbasis.
fn eigen_residual(a: &DMatrix<f64>, eigenvalues: &[(f64, f64)], vectors: &DMatrix<f64>) -> f64 {
    use nalgebra::Complex;
    let n = a.nrows();
    let ac: DMatrix<Complex<f64>> = a.map(|x| Complex::new(x, 0.0));
    let mut worst = 0.0_f64;
    let mut j = 0;
    while j < eigenvalues.len() && j < n {
        let (re, im) = eigenvalues[j];
        let paired = im != 0.0 && j + 1 < n;
        let v = if paired {
            DVector::from_fn(n, |k, _| Complex::new(vectors[(k, j)], vectors[(k, j + 1)]))
        } else {
            DVector::from_fn(n, |k, _| Complex::new(vectors[(k, j)], 0.0))
        };
        let r = (&ac * &v - &v * Complex::new(re, im)).norm();
        if r > worst {
            worst = r;
        }
        j += if paired { 2 } else { 1 };
    }
    worst
}

/// Unit null vectors of `A − λI` for each eigenvalue, packed `dgeev`-style
/// (see [`eig`]); `None` if a repeated eigenvalue has fewer null vectors than
/// it is repeated.
fn eigenvectors_from_eigenvalues(
    a: &DMatrix<f64>,
    eigenvalues: &[(f64, f64)],
) -> Option<DMatrix<f64>> {
    use nalgebra::Complex;
    type Vector = DVector<Complex<f64>>;
    let n = a.nrows();
    let norm = a.norm();
    // Rounding in the QR iteration moves an eigenvalue by a few of these.
    let rounding = 100.0 * n as f64 * f64::EPSILON * norm;
    let mut done: Vec<(Complex<f64>, Vector)> = Vec::with_capacity(n);
    let mut out = DMatrix::<f64>::zeros(n, n);
    let mut j = 0;
    while j < n {
        let (re, im) = eigenvalues[j];
        let lambda = Complex::new(re, im);
        let (sigma, vt) = if im == 0.0 {
            let (_, sigma, vt) = svd(&(a - DMatrix::identity(n, n) * re)).ok()?;
            (sigma, vt.map(Complex::from))
        } else {
            let shifted = a.map(Complex::from) - DMatrix::identity(n, n) * lambda;
            let vt = shifted.clone().svd(false, true).v_t?;
            // Not the values from the decomposition, for the reason given in
            // `svd`: its vectors are right.
            let images = shifted * vt.adjoint();
            (DVector::from_fn(n, |i, _| images.column(i).norm()), vt)
        };

        // Singular values are sorted descending: the null space is at the end.
        // For an eigenvalue that is not alone it is the space of all vectors
        // that serve as eigenvectors, and the one farthest from the vectors
        // already found is taken, so that a repeated eigenvalue gets
        // independent ones.
        let near = |tol: f64| done.iter().filter(move |(l, _)| (l - lambda).norm() <= tol);
        let earlier: Vec<&Vector> = near(1e-8 * norm).map(|(_, v)| v).collect();
        let v = if earlier.is_empty() {
            vt.row(n - 1).adjoint()
        } else {
            let null = |s: &&f64| **s <= rounding.max(1e-11 * norm);
            let dimension = sigma.iter().rev().take_while(null).count().max(1);
            if near(rounding).count() >= dimension {
                return None;
            }
            let basis = vt.rows(n - dimension, dimension).adjoint();
            let overlaps = DMatrix::from_columns(&earlier.into_iter().cloned().collect::<Vec<_>>())
                .adjoint()
                * &basis;
            let eigen = (overlaps.adjoint() * &overlaps).symmetric_eigen();
            basis * eigen.eigenvectors.column(eigen.eigenvalues.imin())
        };

        // Fix the arbitrary complex phase: make the largest component real
        // and positive, which also makes real eigenvectors exactly real.
        let largest = v[v.map(|c| c.norm()).imax()];
        let v = v * (largest.conj() / largest.norm());
        out.set_column(j, &v.map(|c| c.re));
        if im != 0.0 && j + 1 < n {
            out.set_column(j + 1, &v.map(|c| c.im));
            j += 1;
        }
        j += 1;
        done.push((lambda, v));
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Matrix operations
// ---------------------------------------------------------------------------

/// Matrix determinant.
pub fn det(a: &DMatrix<f64>) -> f64 {
    a.clone().determinant()
}

/// Matrix inverse.
pub fn inv(a: &DMatrix<f64>) -> Result<DMatrix<f64>, String> {
    let (m, n) = a.shape();
    if m != n {
        return Err(format!("Matrix must be square, got {}x{}", m, n));
    }

    a.clone()
        .try_inverse()
        .ok_or_else(|| "Matrix is singular".into())
}

/// Matrix rank via SVD.
///
/// Singular values smaller than `tol` are treated as zero. A matrix with a
/// non-finite entry has no singular values above it: its rank is 0.
pub fn rank(a: &DMatrix<f64>, tol: f64) -> usize {
    singular_values(a).iter().filter(|&&s| s > tol).count()
}

/// Condition number (ratio of largest to smallest singular value).
///
/// Returns `f64::INFINITY` for singular matrices, and NaN for an empty one or
/// one with a non-finite entry.
pub fn cond(a: &DMatrix<f64>) -> f64 {
    let sv = singular_values(a);
    if sv.iter().all(|s| s.is_nan()) {
        return f64::NAN;
    }
    let max_sv = sv.iter().cloned().fold(0.0_f64, f64::max);
    let min_sv = sv.iter().cloned().fold(f64::INFINITY, f64::min);
    // The singularity cutoff must be RELATIVE to the largest singular value.
    // Singular values scale with A, so the previous ABSOLUTE test
    // `min_sv.abs() < 1e-15` reported INFINITY for diag(1, 1e-16), whose true
    // condition number is 1e16 - a value f64 represents exactly. The relative
    // rule below declares singular only when `min_sv <= max_sv * MIN_POSITIVE`,
    // i.e. exactly when the ratio `max_sv/min_sv` is not representable as a
    // finite f64 (it overflows past 1/MIN_POSITIVE ~ 4.5e307). An exactly
    // rank-deficient matrix comes out of the SVD with min_sv == 0 and is still
    // reported as INFINITY.
    if max_sv == 0.0 || min_sv <= max_sv * f64::MIN_POSITIVE {
        f64::INFINITY
    } else {
        max_sv / min_sv
    }
}

/// Which matrix norm to compute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixNorm {
    /// Frobenius norm: sqrt(sum of squared elements).
    Frobenius,
    /// Maximum absolute column sum.
    One,
    /// Maximum absolute row sum.
    Inf,
    /// Spectral norm: largest singular value.
    Spectral,
}

/// Compute a matrix norm.
pub fn norm(a: &DMatrix<f64>, norm_type: MatrixNorm) -> f64 {
    let (m, n) = a.shape();
    match norm_type {
        MatrixNorm::Frobenius => {
            let mut s = 0.0;
            for i in 0..m {
                for j in 0..n {
                    s += a[(i, j)] * a[(i, j)];
                }
            }
            s.sqrt()
        }
        MatrixNorm::One => {
            let mut max_col = 0.0_f64;
            for j in 0..n {
                let mut col_sum = 0.0;
                for i in 0..m {
                    col_sum += a[(i, j)].abs();
                }
                max_col = max_col.max(col_sum);
            }
            max_col
        }
        MatrixNorm::Inf => {
            let mut max_row = 0.0_f64;
            for i in 0..m {
                let mut row_sum = 0.0;
                for j in 0..n {
                    row_sum += a[(i, j)].abs();
                }
                max_row = max_row.max(row_sum);
            }
            max_row
        }
        MatrixNorm::Spectral => {
            // `f64::max` alone would skip the NaN of a non-finite matrix.
            let sv = singular_values(a);
            if sv.iter().any(|s| s.is_nan()) {
                return f64::NAN;
            }
            sv.iter().cloned().fold(0.0_f64, f64::max)
        }
    }
}

/// Moore-Penrose pseudo-inverse via SVD.
///
/// Singular values smaller than `tol` are treated as zero.
pub fn pinv(a: &DMatrix<f64>, tol: f64) -> Result<DMatrix<f64>, String> {
    let (u, sigma, vt) = svd(a)?;
    let n_sv = sigma.len();

    // pinv(A) = V * Sigma_pinv * U^T
    // For A (m x n): U is (m x m), Vt is (n x n).
    // V = Vt^T is (n x n), U^T is (m x m).
    // Sigma_pinv must be (n x m) so product is (n x n) * (n x m) * (m x m) = (n x m).
    let v = vt.transpose();
    let ut = u.transpose();
    let rows_sp = v.ncols(); // n (to match V columns)
    let cols_sp = ut.nrows(); // m (to match U^T rows)
    let mut sigma_pinv = DMatrix::zeros(rows_sp, cols_sp);
    for i in 0..n_sv {
        if sigma[i] > tol {
            sigma_pinv[(i, i)] = 1.0 / sigma[i];
        }
    }

    Ok(v * sigma_pinv * ut)
}

/// Null space basis vectors.
///
/// Returns a matrix whose columns form an orthonormal basis for the null
/// space of `a`. Singular values <= `tol` are treated as zero. A matrix with a
/// non-finite entry has no known null vector: the result has no columns.
pub fn null_space(a: &DMatrix<f64>, tol: f64) -> DMatrix<f64> {
    if a.ncols() == 0 || !is_finite(a) {
        return DMatrix::zeros(a.ncols(), 0);
    }
    // nalgebra's SVD is thin: for a wide `m x n` matrix `v_t` has only
    // `min(m, n)` rows, so the `n - m` directions with no singular value at
    // all were never available and `null_space([[1, 0, 0]])` came back 3x0.
    // Padding with zero rows to `n x n` adds zero singular values whose right
    // singular vectors are exactly those missing directions.
    let a = if a.nrows() < a.ncols() {
        let mut padded = DMatrix::zeros(a.ncols(), a.ncols());
        padded.rows_mut(0, a.nrows()).copy_from(a);
        padded
    } else {
        a.clone()
    };
    let Ok((_, sv, vt)) = svd(&a) else {
        return DMatrix::zeros(a.ncols(), 0);
    };

    let mut null_cols = Vec::new();
    for i in 0..sv.len() {
        if sv[i] <= tol {
            null_cols.push(vt.row(i).transpose());
        }
    }
    // Also include rows of Vt beyond the number of singular values
    // (for wide matrices where n > m)
    for i in sv.len()..vt.nrows() {
        null_cols.push(vt.row(i).transpose());
    }

    if null_cols.is_empty() {
        DMatrix::zeros(a.ncols(), 0)
    } else {
        let n = a.ncols();
        let k = null_cols.len();
        let mut result = DMatrix::zeros(n, k);
        for (c, col) in null_cols.iter().enumerate() {
            for r in 0..n {
                result[(r, c)] = col[r];
            }
        }
        result
    }
}

/// Solve `A x = b` using the most appropriate method.
///
/// - Square matrix: LU decomposition
/// - Rectangular (over-determined): QR least squares
pub fn solve(a: &DMatrix<f64>, b: &DVector<f64>) -> Result<DVector<f64>, String> {
    let (m, n) = a.shape();
    if m != b.nrows() {
        return Err("Dimension mismatch between A and b".into());
    }
    if m == n {
        lu_solve(a, b)
    } else {
        qr_solve(a, b)
    }
}

/// Solve a small, compile-time-sized square system `A x = b` via LU with
/// partial pivoting.
///
/// This is the workspace-wide replacement for the ad-hoc fixed-size Gaussian
/// elimination / Gauss-Jordan routines that were previously written next to the
/// call sites. It works on `nalgebra::SMatrix`/`SVector`, so it stays on the
/// stack (no heap allocation) and is therefore usable inside per-pixel loops.
///
/// Returns `None` when `A` is singular.
pub fn solve_square<T: nalgebra::RealField, const N: usize>(
    a: &SMatrix<T, N, N>,
    b: &SVector<T, N>,
) -> Option<SVector<T, N>>
where
    nalgebra::Const<N>: nalgebra::DimMin<nalgebra::Const<N>, Output = nalgebra::Const<N>>,
{
    a.clone().lu().solve(b)
}

/// Invert a small, compile-time-sized square matrix (`None` when singular).
///
/// Stack-allocated counterpart of [`inv`], used by the fixed-size call sites
/// that previously hand-rolled Gauss-Jordan elimination.
pub fn invert_square<T: nalgebra::RealField, const N: usize>(
    a: &SMatrix<T, N, N>,
) -> Option<SMatrix<T, N, N>>
where
    nalgebra::Const<N>: nalgebra::DimMin<nalgebra::Const<N>, Output = nalgebra::Const<N>>,
{
    a.clone().try_inverse()
}

/// Solve `A X = B` (multiple right-hand sides).
pub fn solve_multi(a: &DMatrix<f64>, b: &DMatrix<f64>) -> Result<DMatrix<f64>, String> {
    let (m, _n) = a.shape();
    if m != b.nrows() {
        return Err("Dimension mismatch between A and B".into());
    }

    let ncols_b = b.ncols();
    let mut result = DMatrix::zeros(a.ncols(), ncols_b);
    for j in 0..ncols_b {
        let col = b.column(j).clone_owned();
        let x = solve(a, &col)?;
        result.set_column(j, &x);
    }

    Ok(result)
}

/// Cholesky decomposition for positive-definite matrices.
///
/// Returns the lower-triangular factor `L` such that `A = L L^T`.
pub fn cholesky(a: &DMatrix<f64>) -> Result<DMatrix<f64>, String> {
    let (m, n) = a.shape();
    if m != n {
        return Err(format!("Matrix must be square, got {}x{}", m, n));
    }

    let chol = nalgebra::linalg::Cholesky::new(a.clone())
        .ok_or("Cholesky failed (matrix not positive definite)")?;
    Ok(chol.l())
}

/// Solve `A x = b` using Cholesky decomposition (A must be positive-definite).
pub fn cholesky_solve(a: &DMatrix<f64>, b: &DVector<f64>) -> Result<DVector<f64>, String> {
    let (m, n) = a.shape();
    if m != n {
        return Err(format!("Matrix must be square, got {}x{}", m, n));
    }
    if m != b.nrows() {
        return Err("Dimension mismatch between A and b".into());
    }

    let chol = nalgebra::linalg::Cholesky::new(a.clone())
        .ok_or("Cholesky failed (matrix not positive definite)")?;
    Ok(chol.solve(b))
}

// ---------------------------------------------------------------------------
// Sparse matrix support
// ---------------------------------------------------------------------------

/// Compressed Sparse Row (CSR) matrix.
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
        // Group by row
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
            // Sort by column, then merge duplicates
            row.sort_by_key(|&(c, _)| c);

            let mut prev_col: Option<usize> = None;
            for &(c, v) in row.iter() {
                if prev_col == Some(c) {
                    // Sum duplicate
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

    fn mat_approx_eq(a: &DMatrix<f64>, b: &DMatrix<f64>, eps: f64) -> bool {
        assert_eq!(a.shape(), b.shape());
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                if !approx_eq(a[(i, j)], b[(i, j)], eps) {
                    return false;
                }
            }
        }
        true
    }

    #[test]
    fn test_lu_decompose_and_solve() {
        // 3x3 system: A = [[2,1,1],[4,3,3],[8,7,9]], b = [1,1,1]
        let a = DMatrix::from_row_slice(3, 3, &[2.0, 1.0, 1.0, 4.0, 3.0, 3.0, 8.0, 7.0, 9.0]);
        let b = DVector::from_column_slice(&[1.0, 1.0, 1.0]);

        // Decompose
        let (l, u, pivots) = lu_decompose(&a).unwrap();
        assert_eq!(pivots.len(), 3);

        // L should be lower triangular (with ones on diagonal)
        for i in 0..3 {
            for j in (i + 1)..3 {
                assert!(
                    l[(i, j)].abs() < 1e-12,
                    "L[{},{}] = {} not zero",
                    i,
                    j,
                    l[(i, j)]
                );
            }
        }
        // U should be upper triangular
        for i in 0..3 {
            for j in 0..i {
                assert!(
                    u[(i, j)].abs() < 1e-12,
                    "U[{},{}] = {} not zero",
                    i,
                    j,
                    u[(i, j)]
                );
            }
        }

        // Solve
        let x = lu_solve(&a, &b).unwrap();
        let residual = &a * &x - &b;
        for i in 0..3 {
            assert!(
                residual[i].abs() < 1e-10,
                "residual[{}] = {}",
                i,
                residual[i]
            );
        }
    }

    #[test]
    fn test_lu_decompose_large_magnitude_pivots() {
        // Regression: the pivot rows were recovered by matching rows of L*U
        // against A with a fixed 1e-10 tolerance, so for a large-magnitude
        // matrix no row matched and every pivot silently stayed 0.
        let a = DMatrix::from_row_slice(
            3,
            3,
            &[
                2.0e8, 1.0e8, 1.0e8, //
                8.0e8, 3.0e8, 3.0e8, //
                2.0e8, 7.0e8, 9.0e8,
            ],
        );
        let (l, u, pivots) = lu_decompose(&a).unwrap();

        // pivots must be a genuine permutation of 0..3.
        let mut sorted = pivots.clone();
        sorted.sort_unstable();
        assert_eq!(
            sorted,
            vec![0, 1, 2],
            "pivots not a permutation: {pivots:?}"
        );

        // Verify P*A = L*U with a relative tolerance.
        let lu = &l * &u;
        let mut max_rel = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                let pa = a[(pivots[i], j)];
                max_rel = max_rel.max((pa - lu[(i, j)]).abs() / pa.abs().max(1.0));
            }
        }
        assert!(max_rel < 1e-10, "P*A != L*U, max relative error {max_rel}");
    }

    #[test]
    fn test_qr_decompose() {
        let a = DMatrix::from_row_slice(3, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let (q, r) = qr_decompose(&a).unwrap();

        // Q^T Q should be identity (orthogonality)
        let qtq = q.transpose() * &q;
        let id = DMatrix::identity(q.ncols(), q.ncols());
        assert!(mat_approx_eq(&qtq, &id, 1e-10), "Q is not orthogonal");

        // R should be upper triangular
        for i in 0..r.nrows() {
            for j in 0..i.min(r.ncols()) {
                assert!(
                    r[(i, j)].abs() < 1e-12,
                    "R[{},{}] = {} not zero",
                    i,
                    j,
                    r[(i, j)]
                );
            }
        }

        // Q * R should reconstruct A
        let qr = &q * &r;
        assert!(mat_approx_eq(&qr, &a, 1e-10), "QR != A");
    }

    #[test]
    fn test_qr_solve_least_squares() {
        // Over-determined system: 3 equations, 2 unknowns
        let a = DMatrix::from_row_slice(3, 2, &[1.0, 1.0, 1.0, 2.0, 1.0, 3.0]);
        let b = DVector::from_column_slice(&[1.0, 2.0, 2.0]);
        let x = qr_solve(&a, &b).unwrap();

        // Check normal equations: A^T A x = A^T b
        let ata = a.transpose() * &a;
        let atb = a.transpose() * &b;
        let residual = &ata * &x - &atb;
        for i in 0..2 {
            assert!(
                residual[i].abs() < 1e-10,
                "Normal eq residual[{}] = {}",
                i,
                residual[i]
            );
        }
    }

    #[test]
    fn test_svd_reconstruction() {
        let a = DMatrix::from_row_slice(3, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let (u, sigma, vt) = svd(&a).unwrap();

        // Reconstruct: A = U * diag(sigma) * Vt
        let min_dim = sigma.len();
        let mut sigma_mat = DMatrix::zeros(u.ncols(), vt.nrows());
        for i in 0..min_dim {
            sigma_mat[(i, i)] = sigma[i];
        }
        let reconstructed = &u * sigma_mat * &vt;
        assert!(
            mat_approx_eq(&reconstructed, &a, 1e-10),
            "SVD reconstruction failed"
        );
    }

    #[test]
    fn test_eigh_symmetric() {
        // Symmetric matrix with known eigenvalues: [[2, 1], [1, 2]]
        // eigenvalues: 1, 3
        let a = DMatrix::from_row_slice(2, 2, &[2.0, 1.0, 1.0, 2.0]);
        let (vals, vecs) = eigh(&a).unwrap();

        assert!(approx_eq(vals[0], 1.0, 1e-10), "eigenvalue 0 = {}", vals[0]);
        assert!(approx_eq(vals[1], 3.0, 1e-10), "eigenvalue 1 = {}", vals[1]);

        // Verify A * v = lambda * v for each eigenpair
        for i in 0..2 {
            let v = vecs.column(i).clone_owned();
            let av = &a * &v;
            let lv = &v * vals[i];
            for r in 0..2 {
                assert!(
                    approx_eq(av[r], lv[r], 1e-10),
                    "Eigenvector {} check failed",
                    i
                );
            }
        }
    }

    #[test]
    fn test_eigh_nan_does_not_panic() {
        // Regression: the eigenvalue sort used partial_cmp(..).unwrap(), which
        // panicked as soon as an eigenvalue was NaN.
        let a = DMatrix::from_row_slice(2, 2, &[f64::NAN, 0.0, 0.0, 1.0]);
        let result = eigh(&a);
        assert!(result.is_ok());
    }

    #[test]
    fn test_det_inv_rank() {
        let a = DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]);

        // det = 1*4 - 2*3 = -2
        assert!(approx_eq(det(&a), -2.0, 1e-10));

        // inv
        let a_inv = inv(&a).unwrap();
        let prod = &a * &a_inv;
        let id = DMatrix::identity(2, 2);
        assert!(mat_approx_eq(&prod, &id, 1e-10), "A * A^-1 != I");

        // rank = 2
        assert_eq!(rank(&a, 1e-10), 2);

        // Rank-deficient matrix
        let b = DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 2.0, 4.0]);
        assert_eq!(rank(&b, 1e-10), 1);
    }

    #[test]
    fn test_cond_and_norms() {
        let a = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 2.0]);

        // cond = 2/1 = 2
        assert!(approx_eq(cond(&a), 2.0, 1e-10));

        // Frobenius = sqrt(1+4) = sqrt(5)
        assert!(approx_eq(
            norm(&a, MatrixNorm::Frobenius),
            5.0_f64.sqrt(),
            1e-10
        ));

        // 1-norm = max col sum = 2
        assert!(approx_eq(norm(&a, MatrixNorm::One), 2.0, 1e-10));

        // inf-norm = max row sum = 2
        assert!(approx_eq(norm(&a, MatrixNorm::Inf), 2.0, 1e-10));

        // spectral = largest singular value = 2
        assert!(approx_eq(norm(&a, MatrixNorm::Spectral), 2.0, 1e-10));
    }

    #[test]
    fn test_pinv_rectangular() {
        // 3x2 matrix
        let a = DMatrix::from_row_slice(3, 2, &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let a_pinv = pinv(&a, 1e-10).unwrap();

        // A * pinv(A) * A should equal A
        let apa = &a * &a_pinv * &a;
        assert!(
            mat_approx_eq(&apa, &a, 1e-10),
            "pinv property A*pinv(A)*A = A failed"
        );

        // pinv(A) * A * pinv(A) should equal pinv(A)
        let pap = &a_pinv * &a * &a_pinv;
        assert!(
            mat_approx_eq(&pap, &a_pinv, 1e-10),
            "pinv property pinv(A)*A*pinv(A) = pinv(A) failed"
        );
    }

    #[test]
    fn test_cholesky_decompose_and_solve() {
        // Positive definite: [[4, 2], [2, 3]]
        let a = DMatrix::from_row_slice(2, 2, &[4.0, 2.0, 2.0, 3.0]);
        let l = cholesky(&a).unwrap();

        // L should be lower triangular
        assert!(l[(0, 1)].abs() < 1e-12);

        // L * L^T should equal A
        let llt = &l * l.transpose();
        assert!(mat_approx_eq(&llt, &a, 1e-10), "L * L^T != A");

        // Solve
        let b = DVector::from_column_slice(&[1.0, 2.0]);
        let x = cholesky_solve(&a, &b).unwrap();
        let residual = &a * &x - &b;
        for i in 0..2 {
            assert!(
                residual[i].abs() < 1e-10,
                "Cholesky solve residual[{}] = {}",
                i,
                residual[i]
            );
        }
    }

    #[test]
    fn test_csr_matrix() {
        // Build a 3x3 sparse matrix: [[1,0,2],[0,3,0],[4,0,5]]
        let triplets = vec![
            (0, 0, 1.0),
            (0, 2, 2.0),
            (1, 1, 3.0),
            (2, 0, 4.0),
            (2, 2, 5.0),
        ];
        let csr = CsrMatrix::from_triplets(3, 3, &triplets);

        // to_dense round-trip
        let dense = csr.to_dense();
        let expected =
            DMatrix::from_row_slice(3, 3, &[1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0]);
        assert!(mat_approx_eq(&dense, &expected, 1e-15));

        // spmv
        let x = DVector::from_column_slice(&[1.0, 2.0, 3.0]);
        let y = csr.spmv(&x);
        // [1*1+0*2+2*3, 0*1+3*2+0*3, 4*1+0*2+5*3] = [7, 6, 19]
        assert!(approx_eq(y[0], 7.0, 1e-15));
        assert!(approx_eq(y[1], 6.0, 1e-15));
        assert!(approx_eq(y[2], 19.0, 1e-15));

        // transpose
        let csrt = csr.transpose();
        let dense_t = csrt.to_dense();
        assert!(mat_approx_eq(&dense_t, &expected.transpose(), 1e-15));
    }

    #[test]
    fn test_csr_duplicate_entries() {
        // Duplicate entries should be summed
        let triplets = vec![(0, 0, 1.0), (0, 0, 2.0), (1, 1, 3.0)];
        let csr = CsrMatrix::from_triplets(2, 2, &triplets);
        let dense = csr.to_dense();
        let expected = DMatrix::from_row_slice(2, 2, &[3.0, 0.0, 0.0, 3.0]);
        assert!(mat_approx_eq(&dense, &expected, 1e-15));
    }

    #[test]
    fn test_null_space() {
        // Rank-1 matrix: [[1,2],[2,4]] has 1D null space
        let a = DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 2.0, 4.0]);
        let ns = null_space(&a, 1e-10);
        assert_eq!(ns.ncols(), 1, "Expected 1D null space");

        // A * null_vector should be zero
        let nv = ns.column(0).clone_owned();
        let zero = &a * &nv;
        for i in 0..2 {
            assert!(zero[i].abs() < 1e-10, "A * null_vec != 0 at {}", i);
        }
    }

    #[test]
    fn test_solve_dispatch() {
        // Square: uses LU
        let a = DMatrix::from_row_slice(2, 2, &[2.0, 1.0, 5.0, 3.0]);
        let b = DVector::from_column_slice(&[4.0, 7.0]);
        let x = solve(&a, &b).unwrap();
        assert!(approx_eq(x[0], 5.0, 1e-10));
        assert!(approx_eq(x[1], -6.0, 1e-10));

        // Rectangular: uses QR
        let a2 = DMatrix::from_row_slice(3, 2, &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        let b2 = DVector::from_column_slice(&[1.0, 1.0, 2.0]);
        let x2 = solve(&a2, &b2).unwrap();
        // Check normal equations hold
        let residual = a2.transpose() * (&a2 * &x2 - &b2);
        for i in 0..2 {
            assert!(residual[i].abs() < 1e-10);
        }
    }

    #[test]
    fn test_solve_square_and_invert_square() {
        // 3x3 with a known solution.
        let a = SMatrix::<f64, 3, 3>::new(2.0, 1.0, 1.0, 4.0, 3.0, 3.0, 8.0, 7.0, 9.0);
        let b = SVector::<f64, 3>::new(1.0, 1.0, 1.0);
        let x = solve_square(&a, &b).unwrap();
        assert!((a * x - b).norm() < 1e-10);

        // f32 6x6: the shape cv-video solves once per pixel. Build a symmetric
        // positive-definite matrix from rank-1 updates so it is invertible.
        let rows = [
            [1.0f32, 0.5, 0.25, 0.125, 0.0, 1.0],
            [0.0, 1.0, 0.5, 0.0, 0.25, 0.5],
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ];
        let mut a6 = SMatrix::<f32, 6, 6>::zeros();
        for r in rows.iter() {
            let rv = SVector::<f32, 6>::from(*r);
            a6 += rv * rv.transpose();
        }
        // Make it well conditioned (the normal-equations matrix of a per-pixel
        // polynomial fit is diagonally dominant in the same way).
        a6 += SMatrix::<f32, 6, 6>::identity() * 20.0;
        let b6 = SVector::<f32, 6>::from([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let x6 = solve_square(&a6, &b6).unwrap();
        assert!((a6 * x6 - b6).norm() < 1e-3, "6x6 f32 residual too large");

        let inv6 = invert_square(&a6).unwrap();
        let id6 = a6 * inv6;
        for i in 0..6 {
            for j in 0..6 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (id6[(i, j)] - expected).abs() < 1e-3,
                    "A * A^-1 != I at ({i}, {j})"
                );
            }
        }

        // Singular systems report failure instead of returning garbage.
        let sing = SMatrix::<f64, 2, 2>::new(1.0, 2.0, 2.0, 4.0);
        assert!(invert_square(&sing).is_none());
        assert!(solve_square(&sing, &SVector::<f64, 2>::new(1.0, 2.0)).is_none());
    }

    #[test]
    fn test_eig_general() {
        // Real eigenvalues case: [[2, 1], [0, 3]] has eigenvalues 2 and 3
        let a = DMatrix::from_row_slice(2, 2, &[2.0, 1.0, 0.0, 3.0]);
        let (eigenvalues, _q) = eig(&a).unwrap();
        assert_eq!(eigenvalues.len(), 2);

        let mut reals: Vec<f64> = eigenvalues.iter().map(|e| e.0).collect();
        reals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(approx_eq(reals[0], 2.0, 1e-10));
        assert!(approx_eq(reals[1], 3.0, 1e-10));

        // All imaginary parts should be zero
        for (_, imag) in &eigenvalues {
            assert!(imag.abs() < 1e-10, "Unexpected imaginary part: {}", imag);
        }
    }

    /// Copy of the first `min_eigenvector_3x3` (the Open3D / Geometric Tools
    /// algorithm which lived in `cv-3d` and `cv-pointcloud`), used to pin the
    /// shared helper's behaviour on well-separated eigenvalues. Only the
    /// constant differs: it had 8 digits, an error of 4e-9 in the result.
    fn min_eigenvector_3x3_reference(m: &Matrix3<f64>) -> Vector3<f64> {
        let max_c = m.abs().max();
        if max_c < 1e-30 {
            return Vector3::z();
        }
        let s = 1.0 / max_c;
        let (a00, a01, a02) = (m[(0, 0)] * s, m[(0, 1)] * s, m[(0, 2)] * s);
        let (a11, a12, a22) = (m[(1, 1)] * s, m[(1, 2)] * s, m[(2, 2)] * s);

        let norm = a01 * a01 + a02 * a02 + a12 * a12;
        let q = (a00 + a11 + a22) / 3.0;
        let b00 = a00 - q;
        let b11 = a11 - q;
        let b22 = a22 - q;
        let p = ((b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * norm) / 6.0).sqrt();
        if p < 1e-10 {
            return Vector3::z();
        }

        let c00 = b11 * b22 - a12 * a12;
        let c01 = a01 * b22 - a12 * a02;
        let c02 = a01 * a12 - b11 * a02;
        let det = (b00 * c00 - a01 * c01 + a02 * c02) / (p * p * p);
        let half_det = (det * 0.5).clamp(-1.0, 1.0);
        let angle = half_det.acos() / 3.0;

        const TWO_THIRDS_PI: f64 = 2.0 * std::f64::consts::FRAC_PI_3;
        let eval_min = q + p * (angle + TWO_THIRDS_PI).cos() * 2.0;

        let r0 = Vector3::new(a00 - eval_min, a01, a02);
        let r1 = Vector3::new(a01, a11 - eval_min, a12);
        let r2 = Vector3::new(a02, a12, a22 - eval_min);

        let r0xr1 = r0.cross(&r1);
        let r0xr2 = r0.cross(&r2);
        let r1xr2 = r1.cross(&r2);
        let d0 = r0xr1.norm_squared();
        let d1 = r0xr2.norm_squared();
        let d2 = r1xr2.norm_squared();
        let best = if d0 >= d1 && d0 >= d2 {
            r0xr1
        } else if d1 >= d2 {
            r0xr2
        } else {
            r1xr2
        };
        let len = best.norm();
        if len < 1e-10 {
            return Vector3::z();
        }
        best / len
    }

    #[test]
    fn test_min_eigenvector_3x3_matches_previous_implementation() {
        // Hand-built symmetric matrices: general SPD, a plane covariance,
        // a diagonal with a zero eigenvalue, the isotropic (p == 0) case and
        // the all-zero degenerate matrix.
        let cases = [
            Matrix3::new(4.0, 1.0, 2.0, 1.0, 3.0, 0.5, 2.0, 0.5, 5.0),
            Matrix3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
            Matrix3::from_diagonal(&Vector3::new(2.0, 1.0, 0.0)),
            Matrix3::identity() * 3.0,
            Matrix3::zeros(),
        ];

        for (i, m) in cases.iter().enumerate() {
            let shared = min_eigenvector_3x3(m);
            let reference = min_eigenvector_3x3_reference(m);
            // Same direction (same sign convention): a close 1:1 match, or a
            // sign flip on the degenerate/isotropic cases where any direction
            // is an eigenvector.
            let direct = (shared - reference).norm();
            let flipped = (shared + reference).norm();
            assert!(
                direct < 1e-9 || flipped < 1e-9,
                "case {i}: shared {:?} vs reference {:?}",
                shared,
                reference
            );
            assert!(
                (shared.norm() - 1.0).abs() < 1e-9,
                "case {i}: not unit length: {:?}",
                shared
            );
        }

        // Degenerate zero matrix must fall back to the unit +Z vector,
        // exactly as every previous copy did.
        let zero = min_eigenvector_3x3(&Matrix3::<f64>::zeros());
        assert!((zero - Vector3::new(0.0, 0.0, 1.0)).norm() < 1e-12);
    }

    #[test]
    fn test_min_eigenvector_3x3_f32() {
        // The f32 call sites (GPU / point-cloud) must agree with the f64 path.
        let m32 = Matrix3::new(1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0);
        let n = min_eigenvector_3x3(&m32);
        assert!(n.z.abs() > 0.99, "expected z-eigenvector, got {:?}", n);
        let degenerate: Vector3<f32> = min_eigenvector_3x3(&Matrix3::<f32>::zeros());
        assert!((degenerate - Vector3::new(0.0f32, 0.0, 1.0)).norm() < 1e-12);
    }
}
