use super::*;
use image::Luma;

fn cascade(size: u32, rects: Vec<(Rect, f32)>, threshold: f32) -> HaarCascade {
    HaarCascade {
        stages: vec![CascadeStage {
            threshold: 0.5,
            features: vec![HaarFeature {
                rects,
                threshold,
                left_val: 0.0,
                right_val: 1.0,
            }],
        }],
        size: (size, size),
    }
}

/// The right half of a 20x20 window minus the left half. A perfect edge from
/// black to white scores `200 * 255 / (324 * 127.5) = 1.235`.
fn edge_cascade(threshold: f32) -> HaarCascade {
    let rects = vec![
        (Rect::new(0.0, 0.0, 20.0, 20.0), -1.0),
        (Rect::new(10.0, 0.0, 10.0, 20.0), 2.0),
    ];
    cascade(20, rects, threshold)
}

/// Four times the central 10x10 square of a 20x20 window minus the window. A
/// white square on black scores `(4 - 1) * 100 * 255 / (324 * 117.8) = 2.004`.
fn square_cascade(threshold: f32) -> HaarCascade {
    let rects = vec![
        (Rect::new(0.0, 0.0, 20.0, 20.0), -1.0),
        (Rect::new(5.0, 5.0, 10.0, 10.0), 4.0),
    ];
    cascade(20, rects, threshold)
}

/// A black image with white squares given as `(x, y, side)`.
fn squares(width: u32, height: u32, squares: &[(u32, u32, u32)]) -> GrayImage {
    GrayImage::from_fn(width, height, |x, y| {
        let inside = |&(x0, y0, side): &(u32, u32, u32)| {
            (x0..x0 + side).contains(&x) && (y0..y0 + side).contains(&y)
        };
        Luma([if squares.iter().any(inside) { 255 } else { 0 }])
    })
}

fn boxes(rects: &[Rect]) -> Vec<[f32; 4]> {
    rects.iter().map(|r| [r.x, r.y, r.w, r.h]).collect()
}

#[test]
fn integral_image_sums() {
    let img = GrayImage::from_fn(8, 6, |x, _| Luma([if x < 4 { 100 } else { 200 }]));
    let sums = IntegralImage::new(&img, u64::from);
    assert_eq!((sums.width, sums.data.len()), (9, 9 * 7));
    assert_eq!(sums.rect_sum(0, 0, 4, 6), 4 * 6 * 100);
    assert_eq!(sums.rect_sum(4, 0, 4, 6), 4 * 6 * 200);
    assert_eq!(sums.rect_sum(3, 1, 2, 2), 600);
    let squares = IntegralImage::new(&img, |v| u64::from(v) * u64::from(v));
    assert_eq!(squares.rect_sum(3, 1, 2, 2), 2 * 10_000 + 2 * 40_000);
}

/// `response = sum / (area * std)` over the 22x22 pixels inside the window:
/// `150 * 12 * 24 / (22 * 22 * 75) = 1.19008` for this edge.
/// `cv2.CascadeClassifier` (5.1) with this cascade finds the window for a
/// threshold of 1.189 and not for 1.191.
#[test]
fn thresholds_are_opencvs() {
    let rects = || {
        vec![
            (Rect::new(0.0, 0.0, 24.0, 24.0), -1.0),
            (Rect::new(0.0, 0.0, 12.0, 24.0), 2.0),
        ]
    };
    let edge = GrayImage::from_fn(24, 24, |x, _| Luma([if x < 12 { 200 } else { 50 }]));
    for (threshold, hits) in [(1.18, 1), (1.189, 1), (1.191, 0), (1.2, 0)] {
        let found = cascade(24, rects(), threshold)
            .detect(&edge, 1.1, 0)
            .unwrap();
        assert_eq!(found.len(), hits, "threshold {threshold}");
    }
}

/// cv2 finds one box for the edge, `[11 10 26 26]`, and nothing in the noise.
/// All several hundred windows of the first used to be returned, and half of
/// those of the second.
#[test]
fn hits_are_grouped_and_noise_is_rejected() {
    let rects = vec![
        (Rect::new(0.0, 0.0, 24.0, 24.0), -1.0),
        (Rect::new(0.0, 0.0, 12.0, 24.0), 2.0),
    ];
    let cascade = cascade(24, rects, 0.9);
    let edge = GrayImage::from_fn(48, 48, |x, _| Luma([if x < 24 { 200 } else { 50 }]));
    let single = cascade.detect(&edge, 1.1, 0).unwrap();
    assert!(single.len() > 50, "{} hits", single.len());
    // Scales up to 1.21, as the reference.
    let cropped = image::imageops::crop_imm(&edge, 9, 9, 30, 30).to_image();
    let found = cascade.detect(&cropped, 1.1, 3).unwrap();
    assert_eq!(found.len(), 1, "{:?}", boxes(&found));
    let r = &found[0];
    assert!((r.x + r.w / 2.0 - 15.0).abs() <= 1.0, "{r:?}");
    assert!((24.0..=30.0).contains(&r.w), "{r:?}");
    assert_eq!(cascade.detect(&edge, 1.1, 3).unwrap().len(), 1);

    let mut state = 1u32;
    let noise = GrayImage::from_fn(48, 48, |_, _| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        Luma([100 + (state >> 16) as u8 % 40])
    });
    assert!(cascade.detect(&noise, 1.1, 0).unwrap().is_empty());
}

/// Values of `cv2.groupRectangles(rects, threshold, 0.2)`, OpenCV 5.1.
#[test]
fn groups_are_opencvs() {
    let rects = [
        [10, 10, 20, 20],
        [12, 11, 20, 20],
        [11, 9, 21, 21],
        [9, 10, 22, 22],
        [60, 60, 40, 40],
        [61, 62, 40, 40],
        [59, 61, 41, 41],
        [60, 59, 39, 39],
        [63, 60, 44, 44],
        // Inside the group above, with fewer members: dropped.
        [70, 70, 20, 20],
        [71, 70, 20, 20],
        [70, 71, 20, 20],
        // Alone.
        [100, 5, 24, 24],
        [13, 14, 24, 24],
        [16, 17, 24, 24],
    ]
    .map(|r| r.map(|v| v as f32))
    .map(|[x, y, w, h]| Rect::new(x, y, w, h));
    let group = |threshold| -> Vec<([f32; 4], usize)> {
        group_rectangles(&rects, threshold, 0.2)
            .iter()
            .map(|&(r, n)| ([r.x, r.y, r.w, r.h], n))
            .collect()
    };
    let small = ([10.0, 10.0, 21.0, 21.0], 4);
    let large = ([61.0, 60.0, 41.0, 41.0], 5);
    assert_eq!(group(1), [small, large, ([14.0, 16.0, 24.0, 24.0], 2)]);
    assert_eq!(group(2), [small, large]);
    assert_eq!(group(3), [small, large]);
    assert_eq!(group(5), []);
    assert_eq!(group(0).len(), rects.len());
    assert_eq!(group_rectangles(&[], 3, 0.2).len(), 0);
}

/// Squares of 10 and 20 pixels are found once each, with boxes of twice their
/// size around them.
#[test]
fn objects_of_different_sizes_are_found() {
    let img = squares(200, 200, &[(55, 50, 10), (120, 130, 20)]);
    let mut found = boxes(&square_cascade(1.5).detect(&img, 1.1, 3).unwrap());
    found.sort_by(|a, b| a[2].total_cmp(&b[2]));
    assert_eq!(found.len(), 2, "{found:?}");
    for (got, want) in found.iter().zip([[50.0, 45.0, 20.0], [110.0, 120.0, 40.0]]) {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 0.1 * want[2], "{got:?} against {want:?}");
        }
    }
}

/// The closed form of `square_cascade`: accepted below 2.004, not above.
#[test]
fn only_the_matching_window_scores_full() {
    let img = squares(60, 60, &[(25, 27, 10)]);
    let found = square_cascade(2.0).detect(&img, 5.0, 0).unwrap();
    assert_eq!(boxes(&found), [[20.0, 22.0, 20.0, 20.0]]);
    assert!(
        square_cascade(2.01)
            .detect(&img, 5.0, 0)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn an_image_smaller_than_the_window_has_no_objects() {
    let img = GrayImage::from_fn(10, 10, |x, _| Luma([if x < 5 { 0 } else { 255 }]));
    assert!(edge_cascade(0.1).detect(&img, 1.1, 0).unwrap().is_empty());
    let empty = GrayImage::new(0, 0);
    assert!(edge_cascade(0.1).detect(&empty, 1.1, 0).unwrap().is_empty());
}

/// The sliding-window scan must evaluate the window whose right and bottom
/// edges are flush with the image edges.
///
/// The loop bound `0..img - win` stops one window short in each dimension, so
/// the last valid position (`img - win`, where the window covers the final
/// pixel of the image) is never tested. An object that ends exactly at the
/// image border is therefore invisible. This test's only crossing window is
/// the one at (40, 20) in a 60x40 frame.
#[test]
fn window_flush_with_the_bottom_right_edge_is_detected() {
    let img = squares(60, 40, &[(45, 25, 10)]);
    let found = square_cascade(2.0).detect(&img, 5.0, 0).unwrap();
    assert_eq!(boxes(&found), [[40.0, 20.0, 20.0, 20.0]]);
}

/// An image enlarged twice looks the same to the doubled window as the
/// original does to the original window, so the detections are the same. The
/// scaled rectangle sums were compared with the thresholds of the unscaled
/// window: four times too large at scale 2, so weaker edges passed there.
///
/// The doubled window is also placed between the positions of the original one
/// (see [`the_scan_is_opencvs`]); those are left out.
#[test]
fn detections_do_not_depend_on_the_size_of_the_object() {
    let mut state = 7u32;
    let small = GrayImage::from_fn(60, 60, |x, y| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let blob = 60.0 * ((x as f32 * 0.21).sin() + (y as f32 * 0.13).cos());
        Luma([(128.0 + blob) as u8 / 2 + (state >> 25) as u8])
    });
    let big = GrayImage::from_fn(120, 120, |x, y| *small.get_pixel(x / 2, y / 2));

    let cascade = edge_cascade(100.0 / 324.0);
    let at = |img: &GrayImage, side: f32| -> Vec<(f32, f32)> {
        let k = side / 20.0;
        cascade
            .detect(img, 2.0, 0)
            .unwrap()
            .iter()
            .filter(|r| r.w == side)
            .map(|r| (r.x / k, r.y / k))
            .filter(|(x, y)| x % 2.0 == 0.0 && y % 2.0 == 0.0)
            .collect()
    };
    let expected = at(&small, 20.0);
    let windows = 21 * 21;
    assert!(expected.len() > windows / 10 && expected.len() < windows / 2);
    assert_eq!(at(&big, 40.0), expected);
}

/// At a scale of 1.35 the right half of the window is 13 pixels wide and the
/// window 27, so the two rectangles no longer cancel by themselves and a flat
/// image had a response.
#[test]
fn a_flat_image_has_no_response_at_any_scale() {
    let img = GrayImage::from_pixel(64, 64, Luma([200]));
    let sums = IntegralImage::new(&img, u64::from);
    let cascade = edge_cascade(0.0);
    for scale in [1.0, 1.35, 1.35 * 1.35, 2.7] {
        let window = ScaledWindow::new(&cascade, scale);
        let sum = feature_sum(&window.rects, &sums, 3, 5);
        assert!(sum.abs() < 1e-6, "scale {scale}: {sum}");
    }
}

/// OpenCV evaluates a window only when its standard deviation is above 10
/// grey levels: with cv2 5.1 a step of 21 levels is found, one of 20 is not.
#[test]
fn windows_without_contrast_are_rejected() {
    for (step, hits) in [(20, 0), (21, 1)] {
        let img = GrayImage::from_fn(20, 20, |x, _| Luma([100 + if x < 10 { 0 } else { step }]));
        let found = edge_cascade(0.9).detect(&img, 1.1, 0).unwrap();
        assert_eq!(found.len(), hits, "step {step}");
    }
}

/// OpenCV asserts `scaleFactor > 1`. A factor of 1 or less never left the
/// first scale: `detect` appended the same detections until memory ran out.
#[test]
fn a_scale_factor_that_does_not_grow_is_an_error() {
    let img = GrayImage::new(40, 40);
    for factor in [1.0, 0.5, 0.0, -2.0, f32::NAN] {
        assert!(
            edge_cascade(0.3).detect(&img, factor, 0).is_err(),
            "{factor}"
        );
    }
}

/// OpenCV refuses features that leave the window when it loads them. Here they
/// used to read past the end of the integral image.
#[test]
fn a_feature_outside_the_window_is_an_error() {
    let img = GrayImage::from_fn(40, 40, |x, _| Luma([if x < 20 { 0 } else { 255 }]));
    for rect in [
        Rect::new(10.0, 0.0, 11.0, 20.0),
        Rect::new(0.0, 15.0, 20.0, 6.0),
        Rect::new(-1.0, 0.0, 5.0, 5.0),
        Rect::new(0.0, 0.0, f32::NAN, 5.0),
    ] {
        let found = cascade(20, vec![(rect, 1.0)], 0.0).detect(&img, 1.1, 0);
        assert!(found.is_err(), "{rect:?}");
    }
    assert!(
        cascade(2, vec![], 0.0).detect(&img, 1.1, 0).is_err(),
        "a 2x2 window has no inside"
    );
}

/// An image exactly the size of the window holds one window.
#[test]
fn an_image_of_the_window_size_is_evaluated() {
    let img = GrayImage::from_fn(20, 20, |x, _| Luma([if x < 10 { 0 } else { 255 }]));
    let found = edge_cascade(300.0 / 324.0).detect(&img, 1.1, 0).unwrap();
    assert_eq!(boxes(&found), [[0.0, 0.0, 20.0, 20.0]]);
}

/// Every window with contrast passes this cascade, so its hits are the scan
/// itself. The window sizes and columns are those that
/// `cv2.CascadeClassifier.detectMultiScale(image, 1.3, 0)` (5.1) returns for
/// this image and a feature that always passes, apart from those it clips at
/// the border. The step used to be twice as large from scale 2 on, which left
/// a large object a quarter of the hits that `min_neighbors` counts.
#[test]
fn the_scan_is_opencvs() {
    let img = GrayImage::from_fn(100, 100, |x, y| {
        Luma([if (x / 5 + y / 7) % 2 == 1 { 255 } else { 0 }])
    });
    let rect = Rect::new(0.0, 0.0, 24.0, 24.0);
    let hits = cascade(24, vec![(rect, 1.0)], -1000.0)
        .detect(&img, 1.3, 0)
        .unwrap();
    let opencv: [(f32, Vec<u32>); 6] = [
        (24.0, (0..=38).map(|k| 2 * k).collect()),
        (
            31.0,
            vec![
                0, 3, 5, 8, 10, 13, 16, 18, 21, 23, 26, 29, 31, 34, 36, 39, 42, 44, 47, 49, 52, 55,
                57, 60, 62, 65, 68,
            ],
        ),
        (
            41.0,
            vec![
                0, 3, 7, 10, 14, 17, 20, 24, 27, 30, 34, 37, 41, 44, 47, 51, 54, 57,
            ],
        ),
        (
            53.0,
            vec![
                0, 2, 4, 7, 9, 11, 13, 15, 18, 20, 22, 24, 26, 29, 31, 33, 35, 37, 40, 42, 44, 46,
            ],
        ),
        (69.0, vec![0, 3, 6, 9, 11, 14, 17, 20, 23, 26, 29, 31]),
        (89.0, vec![0, 4, 7, 11]),
    ];
    for (side, columns) in &opencv {
        let of = |edge: fn(&Rect) -> f32| -> Vec<u32> {
            let mut found: Vec<u32> = hits
                .iter()
                .filter(|r| r.w == *side && r.h == *side)
                .map(|r| edge(r) as u32)
                .collect();
            found.sort_unstable();
            found.dedup();
            found
        };
        assert_eq!(&of(|r| r.x), columns, "side {side}");
        assert_eq!(&of(|r| r.y), columns, "side {side}");
    }
    let windows: usize = opencv.iter().map(|(_, c)| c.len() * c.len()).sum();
    assert_eq!(hits.len(), windows);
}

/// Positions half way between two pixels go to the even one, as `cvRound` does:
/// the columns of the 30-pixel windows of cv2 5.1 for a scale factor of 1.25.
#[test]
fn half_positions_are_rounded_as_opencv_does() {
    let columns = [
        0, 2, 5, 8, 10, 12, 15, 18, 20, 22, 25, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50, 52, 55, 58,
        60, 62, 65, 68, 70,
    ];
    assert_eq!(window_positions(100, 30, 1.25), columns);
    assert_eq!(ScaledWindow::new(&edge_cascade(0.0), 1.125).size, (22, 22));
}

/// `GrayImage::from_raw` takes a buffer that is longer than the image.
#[test]
fn a_buffer_longer_than_the_image_is_accepted() {
    let edge = GrayImage::from_fn(20, 20, |x, _| Luma([if x < 10 { 0 } else { 255 }]));
    let mut raw = edge.into_raw();
    raw.extend([7; 45]);
    let img = GrayImage::from_raw(20, 20, raw).unwrap();
    assert_eq!(edge_cascade(0.9).detect(&img, 1.1, 0).unwrap().len(), 1);
}
