//! AKAZE against `cv2.xfeatures2d.AKAZE_create()`, OpenCV 5.1.
//!
//! The fixture folder holds the image, OpenCV's keypoints and descriptors, and
//! the script that wrote them.
//!
//! The comparison is on one octave. From the second on RETINA differs on
//! purpose: the diffusion time of a level is an area in pixels of the input
//! image, and a pixel of a halved image covers four of them. OpenCV does not
//! divide, so its coarse levels are blurred more than their keypoints' size
//! says and hold fewer keypoints. With OpenCV's times all 3726 keypoints of a
//! 1282x1110 photo were the same in all octaves; with the right ones copies of
//! it at 0.95, 0.6 and 0.4 times the size had 949, 250 and 107 correct matches
//! instead of 838, 200 and 64.

use cv_core::{CpuTensor, Descriptor, TensorShape};
use cv_features::{Akaze, AkazeParams, DescriptorKind, Matcher};
use cv_hal::compute::ComputeDevice;
use cv_hal::cpu::CpuBackend;
use image::GrayImage;

const SCENE: &[u8] = include_bytes!("fixtures/akaze/scene.png");
const EXPECTED: &str = include_str!("fixtures/akaze/scene_cv2_5_1.txt");

fn scene() -> GrayImage {
    image::load_from_memory(SCENE).unwrap().to_luma8()
}

fn detect(image: GrayImage, params: AkazeParams) -> cv_core::Descriptors {
    let (w, h) = image.dimensions();
    let shape = TensorShape::new(1, h as usize, w as usize);
    let image = CpuTensor::<u8>::from_vec(image.into_raw(), shape).unwrap();
    let cpu = CpuBackend::new().unwrap();
    let (keypoints, descriptors) = Akaze::new(params)
        .detect_and_compute_ctx(&ComputeDevice::Cpu(&cpu), &image)
        .unwrap();
    assert_eq!(keypoints.len(), descriptors.len());
    for (k, d) in keypoints.iter().zip(descriptors.iter()) {
        assert_eq!(
            (k.x, k.y, k.angle),
            (d.keypoint.x, d.keypoint.y, d.keypoint.angle)
        );
    }
    descriptors
}

fn differing_bits(d: &Descriptor, hex: &str) -> u32 {
    assert_eq!(hex.len(), 2 * d.data.len());
    let byte = |i: usize| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap();
    let bits = d.data.iter().enumerate();
    bits.map(|(i, b)| (b ^ byte(i)).count_ones()).sum()
}

#[test]
fn keypoints_and_descriptors_match_opencv() {
    let one_octave = AkazeParams {
        n_octaves: 1,
        ..AkazeParams::default()
    };
    let found = detect(scene(), one_octave);
    assert_eq!(found.len(), EXPECTED.lines().count());
    let (mut bits, mut turned) = (Vec::new(), 0);
    for (d, line) in found.iter().zip(EXPECTED.lines()) {
        let k = &d.keypoint;
        let fields: Vec<&str> = line.split(' ').collect();
        let number = |i: usize| fields[i].parse::<f64>().unwrap();
        assert!((k.x - number(0)).abs() < 0.01, "{line}");
        assert!((k.y - number(1)).abs() < 0.01, "{line}");
        assert!((k.size - number(2)).abs() < 1e-3, "{line}");
        assert!((k.response - number(4)).abs() < 1e-5, "{line}");
        assert_eq!(k.class_id.to_string(), fields[5]);
        // OpenCV's arctangent is up to 0.3 degrees off, which now and then puts
        // a gradient into another sector.
        let turn = (k.angle - number(3) + 180.0).rem_euclid(360.0) - 180.0;
        if turn.abs() < 0.5 {
            bits.push(differing_bits(d, fields[6]));
        } else {
            turned += 1;
        }
    }
    assert!(
        turned <= 4,
        "{turned} of {} have another angle",
        found.len()
    );
    bits.sort_unstable();
    // Of 486; unrelated descriptors differ in about 200.
    let (median, worst) = (bits[bits.len() / 2], bits[bits.len() - 1]);
    println!(
        "{} keypoints, bits {median} median, {worst} worst",
        bits.len()
    );
    assert!(median <= 2 && worst <= 30, "median {median}, worst {worst}");
}

/// Matches between the scene and a copy of it, and how many of them lead to
/// within 3 pixels of where `to_copy` says.
fn matches(copy: GrayImage, to_copy: impl Fn(f64, f64) -> (f64, f64)) -> (usize, usize) {
    let first = detect(scene(), AkazeParams::default());
    let second = detect(copy, AkazeParams::default());
    let kind = DescriptorKind::of(&first);
    assert_eq!(kind, DescriptorKind::Binary);
    let found = Matcher::new(kind.match_type())
        .with_ratio_test(0.8)
        .match_descriptors(&first, &second)
        .matches;
    let right = found.iter().filter(|m| {
        let a = &first.descriptors[m.query_idx as usize].keypoint;
        let b = &second.descriptors[m.train_idx as usize].keypoint;
        let (x, y) = to_copy(a.x, a.y);
        (x - b.x).hypot(y - b.y) < 3.0
    });
    (found.len(), right.count())
}

/// The descriptor before this one had no direction: not one match of a turned
/// image was right. OpenCV has 180 of 181.
#[test]
fn descriptors_turn_with_the_image() {
    let copy = image::imageops::rotate90(&scene());
    let (all, right) = matches(copy, |x, y| (239.0 - y, x));
    println!("{right} of {all}");
    assert!(right >= 175 && right * 20 >= all * 19, "{right} of {all}");
}

/// Half the size is one octave: its features are on the levels of the halved
/// image. OpenCV has 52 of 71 here; many shapes of the scene look alike.
#[test]
fn descriptors_match_at_half_the_size() {
    let scene = scene();
    let copy = GrayImage::from_fn(160, 120, |x, y| {
        let sum: u32 = [(0, 0), (1, 0), (0, 1), (1, 1)]
            .iter()
            .map(|(i, j)| u32::from(scene.get_pixel(2 * x + i, 2 * y + j)[0]))
            .sum();
        image::Luma([((sum + 2) / 4) as u8])
    });
    let (all, right) = matches(copy, |x, y| (x / 2.0 - 0.25, y / 2.0 - 0.25));
    println!("{right} of {all}");
    assert!(right >= 52 && right * 10 >= all * 7, "{right} of {all}");
}
