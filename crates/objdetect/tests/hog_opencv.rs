//! `compute_hog` against `cv2.HOGDescriptor.compute` (OpenCV 5.1).
//!
//! Each pixel used to vote for one orientation bin of one cell, so a gradient
//! turned by half a degree across a bin's edge gave an unrelated descriptor.

use cv_objdetect::hog::{HogParams, compute_hog};
use image::{GrayImage, Luma};

/// The image of `fixtures/hog/generate.py`.
fn test_image(width: u32, height: u32) -> GrayImage {
    GrayImage::from_fn(width, height, |x, y| {
        let pattern = (x * x + 2 * y * y + 3 * x * y) / 16 + ((x / 6 + y / 9) % 2) * 60;
        Luma([(pattern % 256) as u8])
    })
}

/// `fixtures/hog/descriptors.txt` holds OpenCV's descriptors for several cell,
/// block and bin counts, with and without gamma correction. The angles there
/// come from the polynomial `fastAtan2`, which is up to 0.01 degrees off.
#[test]
fn descriptors_match_opencv() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/hog/descriptors.txt"
    );
    let text = std::fs::read_to_string(path).unwrap();
    assert_eq!(text.lines().count(), 6);
    for line in text.lines() {
        let mut fields = line.split(' ');
        let mut size = || fields.next().unwrap().parse::<usize>().unwrap();
        let (width, height) = (size() as u32, size() as u32);
        let params = HogParams {
            cell_size: size(),
            block_size: size(),
            n_bins: size(),
            gamma_correction: size() == 1,
        };
        let opencv: Vec<f32> = fields.map(|v| v.parse().unwrap()).collect();
        let got = compute_hog(&test_image(width, height), &params);
        assert_eq!(got.len(), opencv.len());
        for (i, (g, o)) in got.iter().zip(&opencv).enumerate() {
            assert!(
                (g - o).abs() < 3e-4,
                "{width}x{height}, value {i}: {g}, OpenCV {o}"
            );
        }
    }
}

/// Ramps at 19.98 and 20.56 degrees, on both sides of the edge between the
/// first two bins: `cv2.HOGDescriptor((16, 16), (16, 16), (8, 8), (8, 8), 9)`
/// gives descriptors 0.00052 apart that start with 0.353, 0.353, 0.
#[test]
fn a_small_turn_changes_the_descriptor_a_little() {
    let ramp = |p: u32, q: u32| GrayImage::from_fn(16, 16, |x, y| Luma([(p * x + q * y) as u8]));
    let a = compute_hog(&ramp(11, 4), &HogParams::default());
    let b = compute_hog(&ramp(8, 3), &HogParams::default());
    let distance = a
        .iter()
        .zip(&b)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f32>()
        .sqrt();
    assert!(distance < 0.002, "distance {distance}");
    for (value, opencv) in a.iter().zip([0.353, 0.353, 0.0]) {
        assert!((value - opencv).abs() < 1e-3, "{:?}", &a[..9]);
    }
}

/// Zero sizes used to panic with "chunk_size must not be zero".
#[test]
fn zero_sizes_give_an_empty_descriptor() {
    let image = GrayImage::new(64, 128);
    for zeroed in 0..3 {
        let mut params = HogParams::default();
        match zeroed {
            0 => params.cell_size = 0,
            1 => params.block_size = 0,
            _ => params.n_bins = 0,
        }
        assert!(compute_hog(&image, &params).is_empty());
    }
    assert!(compute_hog(&GrayImage::new(0, 0), &HogParams::default()).is_empty());
}
