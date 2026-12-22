//! A box whose score is NaN is never selected and suppresses nothing.
//!
//! `cv2.dnn.NMSBoxes` keeps candidates with `score > score_threshold`, which
//! NaN fails. On the CPU backend a NaN compared `Equal` to every other score,
//! so the box could end up first and suppress a real detection; an order that
//! is not total also lets `sort_by` panic.
//!
//! Reference, OpenCV 4.13 with `score_threshold = 0`, `nms_threshold = 0.5`:
//!
//! ```text
//! boxes  = [[0, 0, 10, 10], [1, 1, 10, 10], [0, 0, 10, 10]]   (x, y, w, h)
//! scores = [nan, 0.9, 0.95]
//! cv2.dnn.NMSBoxes(...)        -> [2]
//! cv2.dnn.NMSBoxesRotated(...) -> [2]
//! ```

use cv_core::storage::CpuStorage;
use cv_core::{Polygon, Tensor, TensorShape};
use cv_hal::context::ComputeContext;
use cv_hal::cpu::CpuBackend;

const NAN: f32 = f32::NAN;

fn rows(data: Vec<f32>, cols: usize) -> Tensor<f32, CpuStorage<f32>> {
    let n = data.len() / cols;
    Tensor::from_vec(data, TensorShape::new(1, n, cols)).unwrap()
}

#[test]
fn a_nan_box_does_not_suppress_a_real_one() {
    let cpu = CpuBackend::new().unwrap();
    #[rustfmt::skip]
    let boxes = rows(vec![
        0.0, 0.0, 10.0, 10.0, NAN,
        1.0, 1.0, 11.0, 11.0, 0.9,
        0.0, 0.0, 10.0, 10.0, 0.95,
    ], 5);
    assert_eq!(cpu.nms_boxes(&boxes, 0.5).unwrap(), [2]);

    #[rustfmt::skip]
    let rotated = rows(vec![
        5.0, 5.0, 10.0, 10.0, 0.0, NAN,
        6.0, 6.0, 10.0, 10.0, 0.0, 0.9,
        5.0, 5.0, 10.0, 10.0, 0.0, 0.95,
    ], 6);
    assert_eq!(cpu.nms_rotated_boxes(&rotated, 0.5).unwrap(), [2]);

    let square = |o: f32| {
        Polygon::new(vec![
            [o, o],
            [o + 10.0, o],
            [o + 10.0, o + 10.0],
            [o, o + 10.0],
        ])
    };
    let polygons = [square(0.0), square(1.0), square(0.0)];
    assert_eq!(
        cpu.nms_polygons(&polygons, &[NAN, 0.9, 0.95], 0.5).unwrap(),
        [2]
    );
}

/// Disjoint boxes, one in four with a NaN score: every other box is kept,
/// strongest first. The NaN boxes used to be returned as kept.
#[test]
fn the_order_stays_strongest_first_among_nan_scores() {
    let n = 200;
    let score = |i: usize| {
        if i % 4 == 1 {
            NAN
        } else {
            (i * 73 % 211) as f32
        }
    };
    let boxes = rows(
        (0..n)
            .flat_map(|i| {
                let x = 20.0 * i as f32;
                [x, 0.0, x + 10.0, 10.0, score(i)]
            })
            .collect(),
        5,
    );
    let mut want: Vec<usize> = (0..n).filter(|&i| i % 4 != 1).collect();
    want.sort_by_key(|&i| std::cmp::Reverse(i * 73 % 211));
    assert_eq!(
        CpuBackend::new().unwrap().nms_boxes(&boxes, 0.5).unwrap(),
        want
    );
}

/// Control: without NaN, equal scores keep their input order.
#[test]
fn ties_keep_the_input_order() {
    #[rustfmt::skip]
    let boxes = rows(vec![
        0.0, 0.0, 10.0, 10.0, 0.5,
        40.0, 0.0, 50.0, 10.0, 0.5,
        20.0, 0.0, 30.0, 10.0, 0.9,
    ], 5);
    assert_eq!(
        CpuBackend::new().unwrap().nms_boxes(&boxes, 0.5).unwrap(),
        [2, 0, 1]
    );
}
