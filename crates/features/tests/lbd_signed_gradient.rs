//! What the line descriptor may and may not depend on.
//!
//! LBD compares gradient magnitudes `|gx| + |gy|` on either side of a line.
//! A magnitude does not change when the image is inverted (`255 - I` negates
//! the gradient), so neither may the descriptor.
//!
//! The extractor took its gradients from `cv_imgproc::sobel`, which returns
//! `u8` images: every negative derivative saturates to 0 before the `abs()`.
//! A bright-to-dark edge therefore had no gradient at all and described as
//! all-zero bytes, while the same edge dark-to-bright set the bits.

use cv_features::{Lbd, LbdParams};
use cv_imgproc::hough::LineSegment;
use image::GrayImage;

fn step(left: u8, right: u8) -> GrayImage {
    GrayImage::from_fn(40, 40, |x, _| {
        image::Luma([if x < 20 { left } else { right }])
    })
}

#[test]
fn descriptor_is_invariant_to_intensity_inversion() {
    // A vertical segment two pixels left of the step, so the band straddles
    // the edge asymmetrically and the comparisons are not all ties.
    let seg = LineSegment {
        x1: 18.0,
        y1: 5.0,
        x2: 18.0,
        y2: 35.0,
    };
    let lbd = Lbd::new(LbdParams::default());
    let rising = &lbd.compute(&step(50, 200), &[seg])[0].data;
    let falling = &lbd.compute(&step(200, 50), &[seg])[0].data;
    assert!(
        rising.iter().any(|&b| b != 0),
        "dark-to-bright edge produced an empty descriptor"
    );
    assert_eq!(
        rising, falling,
        "inverting the image changed the descriptor (bright-to-dark edge lost its gradient)"
    );
}

/// Smooth noise: neighbouring pixels are alike, as in a photo.
fn texture() -> GrayImage {
    let mut state = 11u32;
    let noise = GrayImage::from_fn(120, 120, |_, _| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        image::Luma([(state >> 24) as u8])
    });
    image::imageops::blur(&noise, 2.0)
}

fn differing_bits(a: &[u8], b: &[u8]) -> u32 {
    a.iter().zip(b).map(|(a, b)| (a ^ b).count_ones()).sum()
}

/// The bytes of one used to be those of the other in reverse, 84 of 256 bits
/// apart, which is as far as unrelated lines.
#[test]
fn the_order_of_the_endpoints_does_not_matter() {
    let ends = [
        (10.0, 20.0, 80.0, 60.0),
        (30.0, 100.0, 95.0, 25.0),
        (50.0, 20.0, 50.0, 90.0),
        (20.0, 40.0, 100.0, 40.0),
        (50.0, 20.0, 50.000_01, 90.0),
    ];
    let segments: Vec<LineSegment> = ends
        .iter()
        .flat_map(|&(x1, y1, x2, y2)| [(x1, y1, x2, y2), (x2, y2, x1, y1)])
        .map(|(x1, y1, x2, y2)| LineSegment { x1, y1, x2, y2 })
        .collect();
    let lines = Lbd::new(LbdParams::default()).compute(&texture(), &segments);
    for pair in lines.chunks(2) {
        assert_eq!(pair[0].data, pair[1].data, "{:?}", pair[0].segment);
    }
    // Another line is another descriptor.
    assert!(differing_bits(&lines[0].data, &lines[2].data) > 50);
}

/// Every requested sample is a test of its own. The offsets used to be
/// symmetric about the line: bits b and n-1-b were each other's complement, and
/// the middle one of an odd number, the only one of a single sample, compared a
/// pixel with itself and was always 0.
#[test]
fn every_bit_of_a_band_carries_information() {
    let image = texture();
    let segments: Vec<LineSegment> = (15..105)
        .map(|y| LineSegment {
            x1: 15.0,
            y1: y as f32,
            x2: 105.0,
            y2: 120.0 - y as f32,
        })
        .collect();
    for n_bandwidth in 1..=8 {
        let lines = Lbd::new(LbdParams { n_bandwidth }).compute(&image, &segments);
        let bytes: Vec<u8> = lines.iter().flat_map(|l| l.data.clone()).collect();
        let share = |f: &dyn Fn(u8) -> bool| {
            bytes.iter().filter(|b| f(**b)).count() as f64 / bytes.len() as f64
        };
        for a in 0..n_bandwidth {
            let set = share(&|v| v >> a & 1 == 1);
            assert!((0.3..0.7).contains(&set), "bit {a} of {n_bandwidth}: {set}");
            for b in 0..a {
                let equal = share(&|v| (v >> a ^ v >> b) & 1 == 0);
                assert!(
                    (0.1..0.9).contains(&equal),
                    "bits {a} and {b} of {n_bandwidth} agree in {equal}"
                );
            }
        }
        assert!(bytes.iter().all(|&v| u32::from(v) < 1 << n_bandwidth));
    }
}
