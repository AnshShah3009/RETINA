//! `rotated_iou` / `polygon_iou` must depend on the shapes only, not on where
//! in the image they sit or whether the coordinates are pixels or normalised
//! to `[0, 1]`. HAL's rotated and polygon NMS decide suppression with them.

use cv_core::{Polygon, RotatedRect, intersection_area_polygons, polygon_iou, rotated_iou};

/// shapely 2.1.2 for `s x 0.6 s` boxes at 30 and 50 degrees whose centres
/// differ by `(0.2 s, 0.1 s)`; `cv2.rotatedRectangleIntersection` 4.13 gives
/// 0.534707.
const IOU: f32 = 0.534_707_4;

fn pair(cx: f32, cy: f32, s: f32) -> (RotatedRect, RotatedRect) {
    (
        RotatedRect::new(cx, cy, s, 0.6 * s, 30.0),
        RotatedRect::new(cx + 0.2 * s, cy + 0.1 * s, s, 0.6 * s, 50.0),
    )
}

#[test]
fn iou_of_small_normalised_boxes_matches_shapely() {
    // Before: 0.3277 at s = 1e-3 and 0.3571 at 5e-4. The edge crossing's
    // determinant is a length^2, and an absolute 1e-6 cut-off called every
    // pair of edges parallel at that size.
    for s in [1e-2f32, 1e-3, 5e-4] {
        let (a, b) = pair(0.0, 0.0, s);
        let iou = rotated_iou(&a, &b);
        assert!((iou - IOU).abs() < 1e-5, "s = {s}: {iou}, want {IOU}");
        let (a, b) = pair(0.5, 0.5, s);
        let iou = rotated_iou(&a, &b);
        // The f32 corners themselves are only good to 6e-8 / s here.
        let tol = 1e-5 + 6e-7 / s;
        assert!((iou - IOU).abs() < tol, "s = {s} at 0.5: {iou}, want {IOU}");
    }
}

#[test]
fn iou_far_from_the_origin_matches_shapely() {
    // Before: 0.538462 for a 10 px box at (4000, 3000). The shoelace sum was
    // taken over absolute f32 coordinates, where each product is ~1.2e7 and
    // only good to +-1 px^2.
    for (cx, cy, s) in [(4000.0, 3000.0, 10.0f32), (4000.0, 3000.0, 30.0)] {
        let (a, b) = pair(cx, cy, s);
        let iou = rotated_iou(&a, &b);
        assert!((iou - IOU).abs() < 2e-4, "({cx}, {cy}, {s}): {iou}");
    }

    // Exactly representable corners: two 2x2 squares overlapping by half.
    let square =
        |x: f32, y: f32| Polygon::new(vec![[x, y], [x + 2.0, y], [x + 2.0, y + 2.0], [x, y + 2.0]]);
    let (a, b) = (square(65535.0, 65533.0), square(65536.0, 65533.0));
    assert_eq!(a.area(), 4.0);
    assert_eq!(intersection_area_polygons(&a, &b), 2.0);
    assert_eq!(polygon_iou(&a, &b), 2.0f32 / 6.0);
}

#[test]
fn iou_keeps_its_ordinary_behaviour() {
    let (a, b) = pair(0.0, 0.0, 10.0);
    assert!((rotated_iou(&a, &b) - IOU).abs() < 1e-5);
    assert_eq!(rotated_iou(&a, &a), 1.0);
    // Disjoint, touching along an edge, and degenerate.
    let far = RotatedRect::new(100.0, 0.0, 10.0, 6.0, 0.0);
    assert_eq!(rotated_iou(&a, &far), 0.0);
    let l = RotatedRect::new(0.0, 0.0, 2.0, 2.0, 0.0);
    let r = RotatedRect::new(2.0, 0.0, 2.0, 2.0, 0.0);
    assert_eq!(rotated_iou(&l, &r), 0.0);
    let flat = RotatedRect::new(0.0, 0.0, 0.0, 5.0, 10.0);
    assert_eq!(rotated_iou(&flat, &flat), 0.0);
    // Winding does not matter.
    let cw = Polygon::new(a.points().iter().rev().copied().collect());
    let ccw = Polygon::new(b.points().to_vec());
    assert!((polygon_iou(&cw, &ccw) - IOU).abs() < 1e-5);
}
