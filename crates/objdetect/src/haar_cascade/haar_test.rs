#[allow(unused_imports)]
use super::*;
#[allow(unused_imports)]
use image::Luma;

#[test]
fn test_haar_integral_image() {
    let mut img = GrayImage::new(4, 4);
    for y in 0..4 {
        for x in 0..4 {
            img.put_pixel(x, y, Luma([1]));
        }
    }

    let integral = compute_integral_image(&img).expect("Failed to compute integral image");
    // 4x4 image -> 5x5 integral image
    assert_eq!(integral.width, 5);
    assert_eq!(integral.data.len() / integral.width, 5);

    // Sum of 2x2 area at (1, 1)
    let sum = get_rect_sum(&integral, 1, 1, 2, 2).expect("Failed to get rect sum");
    assert_eq!(sum, 4);
}

#[test]
fn test_haar_detection_simple() {
    // Create a 100x100 black image with a 20x20 white square at (40, 40)
    let mut img = GrayImage::new(100, 100);
    for y in 40..60 {
        for x in 40..60 {
            img.put_pixel(x, y, Luma([255]));
        }
    }

    // Create a simple cascade that detects a 20x20 white square
    // A single stage with one feature: a 20x20 rectangle with weight 1.0
    let feature = HaarFeature {
        rects: vec![(Rect::new(0.0, 0.0, 20.0, 20.0), 1.0)],
        threshold: 100.0, // Should be much higher for a white square
        left_val: -1.0,
        right_val: 1.0,
    };

    let stage = CascadeStage {
        threshold: 0.5,
        features: vec![feature],
    };

    let cascade = HaarCascade {
        stages: vec![stage],
        size: (20, 20),
    };

    let detections = cascade.detect(&img, 1.1, 0).expect("Detection failed");
    assert!(!detections.is_empty());
    // Check if at least one detection is near (40, 40)
    let found = detections
        .iter()
        .any(|r| (r.x - 40.0).abs() < 5.0 && (r.y - 40.0).abs() < 5.0);
    assert!(found);
}

#[test]
fn test_haar_empty_image() {
    let mut img = GrayImage::new(50, 50);
    // Black (empty) image
    for pixel in img.iter_mut() {
        *pixel = 0;
    }

    let feature = HaarFeature {
        rects: vec![(Rect::new(0.0, 0.0, 20.0, 20.0), 1.0)],
        threshold: 100.0,
        left_val: -1.0,
        right_val: 1.0,
    };

    let stage = CascadeStage {
        threshold: 0.5,
        features: vec![feature],
    };

    let cascade = HaarCascade {
        stages: vec![stage],
        size: (20, 20),
    };

    let detections = cascade.detect(&img, 1.1, 0).expect("Detection failed");
    // Empty image should have no detections
    assert!(detections.is_empty());
}

#[test]
fn test_haar_small_image() {
    // Image smaller than cascade size
    let img = GrayImage::new(10, 10);

    let feature = HaarFeature {
        rects: vec![(Rect::new(0.0, 0.0, 20.0, 20.0), 1.0)],
        threshold: 100.0,
        left_val: -1.0,
        right_val: 1.0,
    };

    let stage = CascadeStage {
        threshold: 0.5,
        features: vec![feature],
    };

    let cascade = HaarCascade {
        stages: vec![stage],
        size: (20, 20),
    };

    let detections = cascade.detect(&img, 1.1, 0).expect("Detection failed");
    // Image is smaller than cascade window
    assert!(detections.is_empty());
}

#[test]
fn test_haar_multiple_scales() {
    let mut img = GrayImage::new(200, 200);

    // Create white squares at different scales
    // Small square at (50, 50)
    for y in 50..70 {
        for x in 50..70 {
            img.put_pixel(x, y, Luma([255]));
        }
    }
    // Larger square at (120, 120)
    for y in 120..160 {
        for x in 120..160 {
            img.put_pixel(x, y, Luma([255]));
        }
    }

    let feature = HaarFeature {
        rects: vec![(Rect::new(0.0, 0.0, 20.0, 20.0), 1.0)],
        threshold: 100.0,
        left_val: -1.0,
        right_val: 1.0,
    };

    let stage = CascadeStage {
        threshold: 0.5,
        features: vec![feature],
    };

    let cascade = HaarCascade {
        stages: vec![stage],
        size: (20, 20),
    };

    let detections = cascade.detect(&img, 1.1, 0).expect("Detection failed");

    // Should find detections at multiple scales
    assert!(!detections.is_empty());
}

#[test]
fn test_haar_scale_factor_impact() {
    let mut img = GrayImage::new(100, 100);
    // Create white region
    for y in 30..70 {
        for x in 30..70 {
            img.put_pixel(x, y, Luma([255]));
        }
    }

    let feature = HaarFeature {
        rects: vec![(Rect::new(0.0, 0.0, 20.0, 20.0), 1.0)],
        threshold: 100.0,
        left_val: -1.0,
        right_val: 1.0,
    };

    let stage = CascadeStage {
        threshold: 0.5,
        features: vec![feature],
    };

    let cascade = HaarCascade {
        stages: vec![stage],
        size: (20, 20),
    };

    // Test with different scale factors
    let detections_fast = cascade.detect(&img, 1.5, 0).expect("Detection failed"); // Larger scale factor
    let detections_slow = cascade.detect(&img, 1.05, 0).expect("Detection failed"); // Smaller scale factor

    // Smaller scale factor should check more scales, potentially finding more
    assert!(!detections_fast.is_empty());
    assert!(!detections_slow.is_empty());
}

#[test]
fn test_haar_integral_image_bounds() {
    // Test integral image computation doesn't overflow for large images
    let mut img = GrayImage::new(256, 256);

    // Create a high-value image
    for pixel in img.iter_mut() {
        *pixel = 200;
    }

    let integral = compute_integral_image(&img).expect("Failed to compute integral image");

    // Integral image should be 257x257 (width + 1, height + 1)
    assert_eq!(integral.width, 257);
    assert_eq!(integral.data.len() / integral.width, 257);

    // Final value should be sum of all pixels
    let data = &integral.data;
    let total = data[data.len() - 1];
    assert_eq!(total, 256 * 256 * 200);
}

#[test]
fn test_haar_rect_sum_correctness() {
    let mut img = GrayImage::new(8, 8);

    // Create a pattern: half white, half black
    for y in 0..8 {
        for x in 0..8 {
            let val = if x < 4 { 100u8 } else { 200u8 };
            img.put_pixel(x, y, Luma([val]));
        }
    }

    let integral = compute_integral_image(&img).expect("Failed to compute integral image");

    // Sum of left half (4x8, value 100) should be 4 * 8 * 100 = 3200
    let left_sum = get_rect_sum(&integral, 0, 0, 4, 8).expect("Failed to get rect sum");
    assert_eq!(left_sum, 3200);

    // Sum of right half (4x8, value 200) should be 4 * 8 * 200 = 6400
    let right_sum = get_rect_sum(&integral, 4, 0, 4, 8).expect("Failed to get rect sum");
    assert_eq!(right_sum, 6400);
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
    // A 20x20 white block whose bottom-right corner is the image's
    // bottom-right corner, so the only fully-white in-frame 20x20 window is
    // the one at (40, 20).
    let mut img = GrayImage::new(60, 40);
    for y in 20..40 {
        for x in 40..60 {
            img.put_pixel(x, y, Luma([255]));
        }
    }

    // Only a *fully* white window passes: 20*20*255 = 102000. A window that
    // includes any black background scores below that, and its non-zero
    // variance divides the response down further.
    let feature = HaarFeature {
        rects: vec![(Rect::new(0.0, 0.0, 20.0, 20.0), 1.0)],
        threshold: 100_000.0,
        left_val: -1.0,
        right_val: 1.0,
    };
    let stage = CascadeStage {
        threshold: 0.5,
        features: vec![feature],
    };
    let cascade = HaarCascade {
        stages: vec![stage],
        size: (20, 20),
    };

    let detections = cascade.detect(&img, 1.1, 0).expect("Detection failed");
    assert!(
        detections.iter().any(|r| r.x == 40.0 && r.y == 20.0),
        "the window flush with the bottom-right edge was never evaluated; \
         detections were {:?}",
        detections
            .iter()
            .map(|r| (r.x, r.y, r.w, r.h))
            .collect::<Vec<_>>()
    );
}

#[test]
fn test_haar_detection_no_false_positives() {
    // Create image with no features
    let img = GrayImage::new(100, 100);

    // Create a cascade that should never trigger
    let feature = HaarFeature {
        rects: vec![(Rect::new(0.0, 0.0, 20.0, 20.0), 1.0)],
        threshold: 5000.0, // Very high threshold
        left_val: -1.0,
        right_val: 1.0,
    };

    let stage = CascadeStage {
        threshold: 1000.0, // Very high stage threshold
        features: vec![feature],
    };

    let cascade = HaarCascade {
        stages: vec![stage],
        size: (20, 20),
    };

    let detections = cascade.detect(&img, 1.1, 0).expect("Detection failed");
    // With high thresholds on empty image, should have no detections
    assert!(detections.is_empty());
}

#[test]
fn test_haar_cascade_size_validation() {
    let mut img = GrayImage::new(100, 100);
    // Create white region matching cascade size
    for y in 0..40 {
        for x in 0..40 {
            img.put_pixel(x, y, Luma([255]));
        }
    }

    let feature = HaarFeature {
        rects: vec![(Rect::new(0.0, 0.0, 40.0, 40.0), 1.0)],
        threshold: 100.0,
        left_val: -1.0,
        right_val: 1.0,
    };

    let stage = CascadeStage {
        threshold: 0.5,
        features: vec![feature],
    };

    let cascade = HaarCascade {
        stages: vec![stage],
        size: (40, 40),
    };

    let detections = cascade.detect(&img, 1.1, 0).expect("Detection failed");
    // Should detect the matching region
    assert!(!detections.is_empty());
}

/// A cascade with one feature: the right half of a 20x20 window minus the
/// left half, in units of the window's standard deviation. A perfect edge
/// scores 400.
fn edge_cascade(threshold: f32) -> HaarCascade {
    let feature = HaarFeature {
        rects: vec![
            (Rect::new(0.0, 0.0, 20.0, 20.0), -1.0),
            (Rect::new(10.0, 0.0, 10.0, 20.0), 2.0),
        ],
        threshold,
        left_val: -1.0,
        right_val: 1.0,
    };
    HaarCascade {
        stages: vec![CascadeStage {
            threshold: 0.5,
            features: vec![feature],
        }],
        size: (20, 20),
    }
}

/// An image enlarged twice looks the same to the doubled window as the
/// original does to the original window, so the detections are the same. The
/// scaled rectangle sums were compared with the thresholds of the unscaled
/// window: four times too large at scale 2, so weaker edges passed there.
#[test]
fn detections_do_not_depend_on_the_size_of_the_object() {
    let mut state = 7u32;
    let small = GrayImage::from_fn(60, 60, |x, y| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let blob = 60.0 * ((x as f32 * 0.21).sin() + (y as f32 * 0.13).cos());
        Luma([(128.0 + blob) as u8 / 2 + (state >> 25) as u8])
    });
    let big = GrayImage::from_fn(120, 120, |x, y| *small.get_pixel(x / 2, y / 2));

    let cascade = edge_cascade(100.0);
    let at = |img: &GrayImage, side: f32| -> Vec<(f32, f32)> {
        let k = side / 20.0;
        cascade
            .detect(img, 2.0, 0)
            .unwrap()
            .iter()
            .filter(|r| r.w == side)
            .map(|r| (r.x / k, r.y / k))
            .collect()
    };
    let expected = at(&small, 20.0);
    let windows = 21 * 21;
    assert!(expected.len() > windows / 10 && expected.len() < windows / 2);
    assert_eq!(at(&big, 40.0), expected);
}

/// At a scale of 1.35 the 10-pixel half is cut to 13 pixels and the 20-pixel
/// window to 27, so the two rectangles no longer cancel and a flat image had a
/// response.
#[test]
fn a_flat_image_has_no_response_at_any_scale() {
    let img = GrayImage::from_pixel(64, 64, Luma([200]));
    for threshold in [0.5, -0.5] {
        let found = edge_cascade(threshold).detect(&img, 1.35, 0).unwrap();
        // Response 0: below 0.5 everywhere, above -0.5 everywhere.
        assert_eq!(found.is_empty(), threshold > 0.0, "threshold {threshold}");
        if threshold < 0.0 {
            assert!(found.iter().any(|r| r.w == 20.0) && found.iter().any(|r| r.w == 27.0));
            let at_second_scale = found.iter().filter(|r| r.w == 27.0).count();
            assert_eq!(at_second_scale, 19 * 19);
        }
    }
}

/// OpenCV asserts `scaleFactor > 1`. A factor of 1 or less never left the
/// first scale: `detect` appended the same detections until memory ran out.
#[test]
fn a_scale_factor_that_does_not_grow_is_an_error() {
    let img = GrayImage::new(40, 40);
    for factor in [1.0, 0.5, 0.0, -2.0, f32::NAN] {
        assert!(
            edge_cascade(100.0).detect(&img, factor, 0).is_err(),
            "{factor}"
        );
    }
}

/// An image exactly the size of the window holds one window.
#[test]
fn an_image_of_the_window_size_is_evaluated() {
    let img = GrayImage::from_fn(20, 20, |x, _| Luma([if x < 10 { 0 } else { 255 }]));
    let found = edge_cascade(300.0).detect(&img, 1.1, 0).unwrap();
    let found: Vec<_> = found.iter().map(|r| (r.x, r.y, r.w, r.h)).collect();
    assert_eq!(found, [(0.0, 0.0, 20.0, 20.0)]);
}
