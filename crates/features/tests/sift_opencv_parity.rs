//! SIFT against `cv2.SIFT_create(enable_precise_upscale=True)`, OpenCV 4.13.
//!
//! The fixture folder holds the image, OpenCV's keypoints and descriptors, and
//! the script that wrote them. RETINA found 3 keypoints where OpenCV finds 109,
//! none of them the same: it compared `|DoG|` with the whole contrast threshold
//! where OpenCV uses a sixth of it to pick candidates, never looked at the
//! doubled image, where more than half of the keypoints are, and described
//! every keypoint on the least blurred layer of its octave with a histogram
//! that had neither interpolation nor a spatial weight.

use cv_core::{CpuTensor, Descriptor, TensorShape};
use cv_features::Sift;
use cv_hal::compute::ComputeDevice;
use cv_hal::cpu::CpuBackend;

const SCENE: &[u8] = include_bytes!("fixtures/sift/scene.png");
const EXPECTED: &str = include_str!("fixtures/sift/scene_cv2_4_13.txt");

struct Reference {
    x: f64,
    y: f64,
    size: f64,
    angle: f64,
    response: f64,
    octave: i32,
    data: Vec<u8>,
}

fn reference() -> Vec<Reference> {
    EXPECTED
        .lines()
        .map(|line| {
            let f: Vec<&str> = line.split(' ').collect();
            let n = |i: usize| f[i].parse::<f64>().unwrap();
            Reference {
                x: n(0),
                y: n(1),
                size: n(2),
                angle: n(3),
                response: n(4),
                octave: f[5].parse().unwrap(),
                data: (0..128)
                    .map(|i| u8::from_str_radix(&f[7][2 * i..2 * i + 2], 16).unwrap())
                    .collect(),
            }
        })
        .collect()
}

fn image() -> CpuTensor<u8> {
    let gray = image::load_from_memory(SCENE).unwrap().to_luma8();
    let (w, h) = gray.dimensions();
    CpuTensor::from_vec(gray.into_raw(), TensorShape::new(1, h as usize, w as usize)).unwrap()
}

fn detect(sift: &Sift) -> Vec<Descriptor> {
    let cpu = CpuBackend::new().unwrap();
    let (keypoints, descriptors) = sift
        .detect_and_compute(&ComputeDevice::Cpu(&cpu), &image())
        .unwrap();
    assert_eq!(keypoints.len(), descriptors.len());
    descriptors.descriptors
}

fn turn(a: f64, b: f64) -> f64 {
    ((a - b + 180.0).rem_euclid(360.0) - 180.0).abs()
}

#[test]
fn keypoints_and_descriptors_match_opencv() {
    let expected = reference();
    assert_eq!(expected.len(), 109);
    let found = detect(&Sift::default());

    let mut paired = 0;
    let mut worst_descriptor = 0.0f64;
    for r in &expected {
        // Same place, scale and orientation. OpenCV's size is a diameter,
        // twice the sigma RETINA reports.
        let Some(d) = found.iter().find(|d| {
            let k = &d.keypoint;
            (k.x - r.x).hypot(k.y - r.y) < 0.05
                && (2.0 * k.size / r.size - 1.0).abs() < 0.02
                && turn(k.angle, r.angle) < 1.0
        }) else {
            continue;
        };
        paired += 1;
        assert_eq!(d.keypoint.octave, r.octave);
        assert!((d.keypoint.response - r.response).abs() < 1e-3);
        let l2 = d
            .data
            .iter()
            .zip(&r.data)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum::<f64>()
            .sqrt();
        worst_descriptor = worst_descriptor.max(l2);
    }
    println!(
        "{} found, {} in OpenCV, {paired} the same, worst descriptor distance {worst_descriptor:.1}",
        found.len(),
        expected.len()
    );
    assert_eq!(paired, expected.len());
    assert_eq!(found.len(), expected.len());
    // Descriptors have length 512 and unrelated ones are 300 to 600 apart.
    // OpenCV's approximate arctangent (up to 0.3 degrees off) and exponential
    // account for what is left.
    assert!(worst_descriptor < 10.0, "{worst_descriptor}");
}

#[test]
fn unusable_parameters_are_an_error() {
    let cpu = CpuBackend::new().unwrap();
    let device = ComputeDevice::Cpu(&cpu);
    let bad = [
        Sift {
            n_layers: 0,
            ..Sift::default()
        },
        Sift {
            sigma: 0.0,
            ..Sift::default()
        },
        Sift {
            sigma: f32::NAN,
            ..Sift::default()
        },
    ];
    for sift in bad {
        assert!(sift.detect_and_compute(&device, &image()).is_err());
    }
}

#[test]
fn the_strongest_keypoints_are_kept() {
    let all = detect(&Sift::default());
    let few = detect(&Sift {
        n_features: 20,
        ..Sift::default()
    });
    assert_eq!(few.len(), 20);
    let weakest = few
        .iter()
        .map(|d| d.keypoint.response)
        .fold(f64::INFINITY, f64::min);
    let stronger = all.iter().filter(|d| d.keypoint.response > weakest).count();
    assert!(stronger < 20, "{stronger} keypoints beat the weakest kept");
}

#[test]
fn without_upsampling_no_keypoint_comes_from_the_doubled_image() {
    let plain = detect(&Sift {
        upsample: false,
        ..Sift::default()
    });
    assert!(plain.len() > 30, "{}", plain.len());
    assert!(plain.iter().all(|d| d.keypoint.octave >= 0));
}

/// Not a check: prints the time for the fixture tiled to 448 x 320. Run with
/// `--ignored --nocapture`.
#[test]
#[ignore = "timing"]
fn time_a_448x320_image() {
    let gray = image::load_from_memory(SCENE).unwrap().to_luma8();
    let (w, h) = gray.dimensions();
    let tiled: Vec<u8> = (0..4 * h)
        .flat_map(|y| (0..4 * w).map(move |x| (x, y)))
        .map(|(x, y)| gray.get_pixel(x % w, y % h)[0])
        .collect();
    let shape = TensorShape::new(1, 4 * h as usize, 4 * w as usize);
    let tensor: CpuTensor<u8> = CpuTensor::from_vec(tiled, shape).unwrap();
    let cpu = CpuBackend::new().unwrap();
    let mut times = Vec::new();
    let mut n = 0;
    for _ in 0..15 {
        let start = std::time::Instant::now();
        let (keypoints, _) = Sift::default()
            .detect_and_compute(&ComputeDevice::Cpu(&cpu), &tensor)
            .unwrap();
        times.push(start.elapsed());
        n = keypoints.len();
    }
    times.sort();
    println!("{n} keypoints, median {:?}", times[7]);
}
