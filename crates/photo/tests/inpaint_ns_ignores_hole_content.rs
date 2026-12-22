//! `inpaint_ns` must never read the pixels it was asked to replace.
//!
//! Only masked pixels with a known 4-neighbour were seeded from the image;
//! every deeper one started from the damaged value it already held. That value
//! then diffused outwards, and a deep pixel on the image edge (which the
//! diffusion loop does not visit) kept it for good. `cv2.inpaint` gives the
//! same answer whatever the hole contains.

use cv_core::{CpuTensor, TensorShape};
use cv_photo::inpaint_ns;

const N: usize = 16;

/// Inpaint a horizontal ramp (`x / 15`) whose masked pixels hold `hole`.
fn run(masked: impl Fn(usize, usize) -> bool, hole: f32, iterations: u32) -> Vec<f32> {
    let mut img = vec![0.0f32; N * N];
    let mut mask = vec![0u8; N * N];
    for y in 0..N {
        for x in 0..N {
            let m = masked(x, y);
            mask[y * N + x] = m as u8;
            img[y * N + x] = if m { hole } else { x as f32 / 15.0 };
        }
    }
    let shape = TensorShape::new(1, N, N);
    let img = CpuTensor::<f32>::from_vec(img, shape).unwrap();
    let mask = CpuTensor::<u8>::from_vec(mask, shape).unwrap();
    let out = inpaint_ns(&img, &mask, 3.0, iterations).unwrap();
    out.as_slice().unwrap().to_vec()
}

fn check(name: &str, masked: impl Fn(usize, usize) -> bool + Copy, iterations: u32) {
    let black = run(masked, 0.0, iterations);
    let white = run(masked, 1.0, iterations);
    let nan = run(masked, f32::NAN, iterations);
    for y in 0..N {
        for x in 0..N {
            let i = y * N + x;
            assert_eq!(
                black[i], white[i],
                "{name}: ({x}, {y}) depends on what the hole held"
            );
            assert_eq!(black[i], nan[i], "{name}: ({x}, {y}) read a NaN hole");
            // The surroundings are a ramp from 0 to 1; the fill has to stay
            // between the values on either side of the hole.
            assert!(
                (black[i] - x as f32 / 15.0).abs() < 0.25,
                "{name}: ({x}, {y}) = {} against a ramp value of {}",
                black[i],
                x as f32 / 15.0
            );
        }
    }
}

#[test]
fn interior_hole() {
    check(
        "interior",
        |x, y| (5..11).contains(&x) && (5..11).contains(&y),
        20,
    );
}

#[test]
fn hole_touching_the_image_edge() {
    check("top edge", |x, y| (5..11).contains(&x) && y < 6, 200);
    check("corner", |x, y| x < 4 && y < 4, 200);
}
