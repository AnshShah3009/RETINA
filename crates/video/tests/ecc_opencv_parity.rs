//! `find_transform_ecc` against the true transform of a drawn scene and
//! against `cv2.findTransformECCMultiScale`.
//!
//! The scene is a sum of sines, drawn at the sample's place through the
//! inverse transform with less contrast and more light. The transforms and
//! correlations of cv2 come from OpenCV 5.1 through
//! `fixtures/generate_ecc.py`.

use cv_video::{EccMotion, EccParams, Error, find_transform_ecc};
use image::{GrayImage, Luma};
use nalgebra::{Matrix3, Vector3};

fn scene(x: f64, y: f64) -> f64 {
    128.0
        + 40.0 * (x / 7.0 + y / 13.0).sin()
        + 35.0 * (x / 11.0 - y / 9.0 + 1.0).sin()
        + 25.0 * ((x + 2.0 * y) / 17.0 + 2.0).sin()
        + 20.0 * (x * y / 900.0).sin()
}

/// The scene where `transform` moves it to.
fn render(w: u32, h: u32, transform: &Matrix3<f64>, gain: f64, offset: f64) -> GrayImage {
    let back = transform.try_inverse().unwrap();
    GrayImage::from_fn(w, h, |x, y| {
        let p = back * Vector3::new(f64::from(x), f64::from(y), 1.0);
        let v = scene(p.x / p.z, p.y / p.z) * gain + offset;
        Luma([v.round_ties_even().clamp(0.0, 255.0) as u8])
    })
}

/// How far two transforms put a corner of the image apart.
fn apart(a: &Matrix3<f64>, b: &Matrix3<f64>, w: u32, h: u32) -> f64 {
    let (w, h) = (f64::from(w), f64::from(h));
    [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)]
        .iter()
        .map(|&(x, y)| {
            let p = Vector3::new(x, y, 1.0);
            let (p, q) = (a * p, b * p);
            (p.xy() / p.z - q.xy() / q.z).amax()
        })
        .fold(0.0, f64::max)
}

type Case = (EccMotion, u32, u32, [f64; 9], [f64; 9], f64);

/// Motion, width, height, true transform, that of cv2 and its correlation.
#[rustfmt::skip]
const CASES: [Case; 4] = [
    (EccMotion::Translation, 160, 120, [1.0, 0.0, 7.3, 0.0, 1.0, -4.6, 0.0, 0.0, 1.0], [1.0, 0.0, 7.30625004444166, 0.0, 1.0, -4.607476214697348, 0.0, 0.0, 1.0], 0.9999381724317971),
    (EccMotion::Euclidean, 151, 121, [0.9950041652780258, -0.09983341664682815, 9.5, 0.09983341664682815, 0.9950041652780258, -6.25, 0.0, 0.0, 1.0], [0.9949892889407994, -0.09998157276759731, 9.515443702303026, 0.09998157276759731, 0.9949892889407994, -6.261703828416705, 0.0, 0.0, 1.0], 0.9999224330070354),
    (EccMotion::Affine, 200, 150, [1.03, 0.04, -5.5, -0.05, 0.97, 8.75, 0.0, 0.0, 1.0], [1.0299859685595387, 0.040009412612455504, -5.499865065550436, -0.05006185462049973, 0.9696873323047857, 8.780364561200209, 0.0, 0.0, 1.0], 0.9999494931729209),
    (EccMotion::Homography, 260, 210, [1.02, 0.03, -4.0, -0.04, 0.98, 9.0, 0.0001, -5e-05, 1.0], [1.019765291620759, 0.02990225734313968, -3.9822985010095975, -0.040058436502640155, 0.979528781999462, 9.04211734886968, 9.971400588194095e-05, -5.115638952973484e-05, 1.0], 0.9999469840686143),
];

fn params(motion: EccMotion) -> EccParams {
    EccParams {
        motion,
        ..Default::default()
    }
}

#[test]
fn transforms_are_the_true_ones_and_those_of_opencv() {
    for (motion, w, h, truth, opencv, correlation) in CASES {
        let truth = Matrix3::from_row_slice(&truth);
        let opencv = Matrix3::from_row_slice(&opencv);
        let reference = render(w, h, &Matrix3::identity(), 1.0, 0.0);
        let sample = render(w, h, &truth, 0.7, 20.0);
        let found = find_transform_ecc(&reference, &sample, None, None, None, &params(motion));
        let found = found.unwrap();
        let map = found.transform;
        assert!(apart(&map, &truth, w, h) < 0.05, "{motion:?}: {map}");
        assert!(apart(&map, &opencv, w, h) < 0.005, "{motion:?}: {map}");
        assert!((found.correlation - correlation).abs() < 1e-6, "{found:?}");
        assert_eq!(map[(2, 2)], 1.0);
    }
}

/// What a mask covers may be anything, in either image.
#[test]
fn masked_pixels_do_not_count() {
    let truth = Matrix3::new(1.0, 0.0, 3.25, 0.0, 1.0, -2.5, 0.0, 0.0, 1.0);
    let (w, h) = (160, 120);
    let mut reference = render(w, h, &Matrix3::identity(), 1.0, 0.0);
    let mut sample = render(w, h, &truth, 1.0, 0.0);
    let mut masks = [
        GrayImage::from_pixel(w, h, Luma([255])),
        GrayImage::from_pixel(w, h, Luma([1])),
    ];
    for y in 30..80 {
        for x in 20..70 {
            reference.put_pixel(x, y, Luma([255 * ((x / 5 + y / 5) % 2) as u8]));
            masks[0].put_pixel(x, y, Luma([0]));
            sample.put_pixel(x + 60, y, Luma([255]));
            masks[1].put_pixel(x + 60, y, Luma([0]));
        }
    }
    let params = params(EccMotion::Translation);
    let [a, b] = &masks;
    let found = find_transform_ecc(&reference, &sample, Some(a), Some(b), None, &params).unwrap();
    // Smoothing carries a little of the covered part two pixels further.
    assert!(apart(&found.transform, &truth, w, h) < 0.2, "{found:?}");
    let without = find_transform_ecc(&reference, &sample, None, None, None, &params);
    assert!(without.map_or(true, |f| f.correlation < 0.8));
    assert!(found.correlation > 0.95, "{found:?}");
}

/// A start near the solution finds rotations a pyramid alone does not, beyond
/// a quarter turn, too, and between images of different sizes.
#[test]
fn starts_from_the_initial_transform() {
    let turned = |degrees: f64, x: f64, y: f64| {
        let (sin, cos) = degrees.to_radians().sin_cos();
        Matrix3::new(cos, -sin, x, sin, cos, y, 0.0, 0.0, 1.0)
    };
    let truth = turned(120.0, 170.0, 40.0);
    let reference = render(140, 110, &Matrix3::identity(), 1.0, 0.0);
    let sample = render(180, 190, &truth, 1.0, 0.0);
    // Eight parameters on so few pixels are less exact: cv2 5.1 is 0.115 px off.
    for (motion, limit) in [(EccMotion::Euclidean, 0.05), (EccMotion::Homography, 0.12)] {
        let start = turned(118.0, 171.0, 41.0) * 2.0;
        let params = EccParams {
            levels: 2,
            ..params(motion)
        };
        let found = find_transform_ecc(&reference, &sample, None, None, Some(&start), &params);
        let found = found.unwrap();
        let off = apart(&found.transform, &truth, 140, 110);
        assert!(off < limit, "{motion:?}: {off} px, {found:?}");
    }
}

#[test]
fn unusable_input_is_an_error() {
    let params = params(EccMotion::Affine);
    let image = render(64, 48, &Matrix3::identity(), 1.0, 0.0);
    let run = |a: &GrayImage, b: &GrayImage, initial: Option<&Matrix3<f64>>, params: &EccParams| {
        find_transform_ecc(a, b, None, None, initial, params)
    };
    let invalid = |r: cv_video::Result<_>| matches!(r, Err(Error::InvalidInput(_)));
    assert!(invalid(run(&GrayImage::new(0, 0), &image, None, &params)));
    assert!(invalid(run(&image, &GrayImage::new(1, 1), None, &params)));
    assert!(invalid(run(&image, &GrayImage::new(8, 8), None, &params)));
    // The last of six levels has 2x2 pixels, enough to see that nothing moved.
    let deep = EccParams {
        levels: 6,
        motion: EccMotion::Translation,
        ..params
    };
    assert!(run(&image, &image, None, &deep).is_ok());
    for levels in [0, 7, usize::MAX] {
        assert!(invalid(run(
            &image,
            &image,
            None,
            &EccParams { levels, ..params }
        )));
    }
    let nan = Matrix3::from_element(f64::NAN);
    assert!(invalid(run(&image, &image, Some(&nan), &params)));
    assert!(invalid(run(
        &image,
        &image,
        Some(&Matrix3::zeros()),
        &params
    )));
    let mut tilted = Matrix3::identity();
    tilted[(2, 0)] = 1e-3;
    assert!(invalid(run(&image, &image, Some(&tilted), &params)));

    // Nothing to see, and nothing in common.
    let flat = GrayImage::from_pixel(64, 48, Luma([90]));
    let failed = |r: cv_video::Result<_>| matches!(r, Err(Error::AlgorithmError(_)));
    assert!(failed(run(&image, &flat, None, &params)));
    assert!(failed(run(&flat, &flat, None, &params)));
    let mut far = Matrix3::identity();
    far[(0, 2)] = 1e6;
    assert!(failed(run(&image, &image, Some(&far), &params)));
    let empty = GrayImage::new(64, 48);
    let masked = find_transform_ecc(&image, &image, Some(&empty), None, None, &params);
    assert!(failed(masked));
    let small = GrayImage::new(63, 48);
    let mismatch = find_transform_ecc(&image, &image, None, Some(&small), None, &params);
    assert!(matches!(mismatch, Err(Error::DimensionMismatch(_))));
}

/// Median time for a small motion. Run with `cargo test -p cv-video --test
/// ecc_opencv_parity -- --ignored --nocapture`.
#[test]
#[ignore = "timing"]
fn time_alignment() {
    let truth = Matrix3::new(1.01, 0.02, -5.5, -0.015, 0.99, 8.75, 0.0, 0.0, 1.0);
    for (w, h) in [(640, 480), (1920, 1080)] {
        // Three times as large as in the other tests, or the last sine is too
        // fast for the pixels at the far corner.
        let large = Matrix3::new(3.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0);
        let reference = render(w, h, &large, 1.0, 0.0);
        let sample = render(w, h, &(truth * large), 0.7, 20.0);
        for threads in [1, 8] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
            pool.unwrap().install(|| {
                for motion in [
                    EccMotion::Translation,
                    EccMotion::Affine,
                    EccMotion::Homography,
                ] {
                    // As many steps as cv2 is given, whatever the images.
                    let params = EccParams {
                        max_iterations: 5,
                        epsilon: 0.0,
                        ..params(motion)
                    };
                    let mut times: Vec<f64> = (0..7)
                        .map(|_| {
                            let start = std::time::Instant::now();
                            find_transform_ecc(&reference, &sample, None, None, None, &params)
                                .unwrap();
                            start.elapsed().as_secs_f64() * 1e3
                        })
                        .collect();
                    times.sort_by(f64::total_cmp);
                    println!(
                        "{threads}T {w}x{h} {motion:?}: {:.1} ms, best {:.1}",
                        times[3], times[0]
                    );
                }
            });
        }
    }
}
