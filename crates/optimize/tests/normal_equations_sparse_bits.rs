//! `normal_equations_sparse` against its definition: every product
//! `J[r, a] * J[r, b]` as a triplet, summed by `from_triplets`. The two have to
//! agree to the bit, because bundle adjustment takes its steps from the result.

use cv_optimize::sparse::{SparseMatrix, Triplet};
use nalgebra::DVector;

fn reference(j: &SparseMatrix, r: &DVector<f64>) -> (SparseMatrix, DVector<f64>) {
    let mut triplets = Vec::new();
    let mut jtr = DVector::zeros(j.cols);
    for row in 0..j.rows {
        let span = j.row_ptr[row] as usize..j.row_ptr[row + 1] as usize;
        for a in span.clone() {
            let ca = j.col_indices[a] as usize;
            jtr[ca] += j.values[a] * r[row];
            for b in span.clone() {
                let cb = j.col_indices[b] as usize;
                triplets.push(Triplet::new(ca, cb, j.values[a] * j.values[b]));
            }
        }
    }
    (SparseMatrix::from_triplets(j.cols, j.cols, &triplets), jtr)
}

/// A bundle-adjustment Jacobian: two rows per observation, each with the 6
/// parameters of one camera and the 3 of one landmark.
fn ba_jacobian(cameras: usize, landmarks: usize, views: usize) -> (SparseMatrix, DVector<f64>) {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    let mut triplets = Vec::new();
    let mut row = 0;
    for l in 0..landmarks {
        for v in 0..views {
            let c = (l * 7 + v) % cameras;
            for _ in 0..2 {
                for k in 0..6 {
                    triplets.push(Triplet::new(row, 6 * c + k, 500.0 * next()));
                }
                for k in 0..3 {
                    triplets.push(Triplet::new(row, 6 * cameras + 3 * l + k, 80.0 * next()));
                }
                row += 1;
            }
        }
    }
    let r = DVector::from_fn(row, |_, _| next());
    let cols = 6 * cameras + 3 * landmarks;
    (SparseMatrix::from_triplets(row, cols, &triplets), r)
}

fn assert_same_bits(j: &SparseMatrix, r: &DVector<f64>) {
    let (h, g) = j.normal_equations_sparse(r);
    let (h_ref, g_ref) = reference(j, r);
    assert_eq!((h.rows, h.cols), (h_ref.rows, h_ref.cols));
    assert_eq!(h.row_ptr, h_ref.row_ptr);
    assert_eq!(h.col_indices, h_ref.col_indices);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&h.values), bits(&h_ref.values));
    assert_eq!(bits(g.as_slice()), bits(g_ref.as_slice()));
}

#[test]
fn matches_the_sum_of_all_products_to_the_bit() {
    let (j, r) = ba_jacobian(9, 200, 5);
    assert_same_bits(&j, &r);

    // Empty rows and columns, a stored zero, a repeated and an unsorted column.
    let j = SparseMatrix {
        rows: 4,
        cols: 5,
        row_ptr: vec![0, 3, 3, 6, 7],
        col_indices: vec![3, 0, 3, 1, 0, 3, 1],
        values: vec![1.5, -2.0, 0.1, 0.0, 0.3, -0.7, 1e-300],
    };
    assert_same_bits(&j, &DVector::from_vec(vec![1.0, 2.0, -0.0, 3.0]));

    let empty = SparseMatrix::from_triplets(3, 2, &[]);
    assert_same_bits(&empty, &DVector::zeros(3));
}
