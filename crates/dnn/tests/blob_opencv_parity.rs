//! `blob_from_images` against `cv2.dnn.blobFromImage`, bit for bit.
//! The reference comes from `fixtures/generate_blobs.py`.

use cv_dnn::{BlobParams, PlaneOrder, ResizeMode, blob_from_images};
use image::{DynamicImage, Rgb, RgbImage};

/// The image of `generate_blobs.py`.
fn image(w: u32, h: u32) -> DynamicImage {
    RgbImage::from_fn(w, h, |x, y| {
        Rgb([0, 1, 2].map(|c| ((x * x * 3 + y * 37 + c * 85 + x * y * 11) % 251) as u8))
    })
    .into()
}

fn values(img: DynamicImage, params: &BlobParams) -> Vec<f32> {
    let blob = blob_from_images(&[img], params).expect("blob");
    blob.as_slice::<f32>().expect("f32").to_vec()
}

#[test]
fn every_mode_order_and_size_matches_opencv() {
    let reference = include_str!("fixtures/blobs_cv2.txt");
    let mut cases = 0;
    for line in reference.lines() {
        let f: Vec<&str> = line.split(' ').collect();
        let size = |i: usize| f[i].parse::<u32>().expect("size");
        let (order, fill) = match f[2] {
            "rgb" => (PlaneOrder::Rgb, [114, 7, 201]),
            "bgr" => (PlaneOrder::Bgr, [114, 7, 201]),
            _ => (PlaneOrder::Gray, [114, 0, 0]),
        };
        let resize = match f[1] {
            "stretch" => ResizeMode::Stretch,
            "crop" => ResizeMode::CenterCrop,
            _ => ResizeMode::Letterbox { fill },
        };
        let mut params = BlobParams {
            order,
            resize,
            ..BlobParams::new(size(5), size(6))
        };
        let expected: Vec<u8> = (0..f[7].len() / 2)
            .map(|i| u8::from_str_radix(&f[7][2 * i..2 * i + 2], 16).expect("hex"))
            .collect();
        let expected: Vec<f32> = if f[0] == "u8" {
            expected.iter().map(|&v| f32::from(v)).collect()
        } else {
            params = BlobParams {
                resize,
                ..BlobParams::imagenet(size(5), size(6))
            };
            let (words, _) = expected.as_chunks::<4>();
            words.iter().map(|b| f32::from_le_bytes(*b)).collect()
        };
        assert_eq!(
            values(image(size(3), size(4)), &params),
            expected,
            "{}",
            f[..7].join(" ")
        );
        cases += 1;
    }
    assert!(cases >= 15, "{cases} cases");
}

#[test]
fn a_batch_is_its_images_one_after_the_other() {
    let params = BlobParams::imagenet(8, 8);
    let images = [image(20, 11), image(8, 8), image(3, 30)];
    let batch = blob_from_images(&images, &params).unwrap();
    assert_eq!(batch.shape(), [3, 3, 8, 8]);
    let single: Vec<f32> = images
        .into_iter()
        .flat_map(|i| values(i, &params))
        .collect();
    assert_eq!(batch.as_slice::<f32>().unwrap(), single);
}

/// Bands of rows are resampled independently; their seams must not show.
#[test]
fn a_large_image_does_not_depend_on_the_thread_count() {
    let params = BlobParams {
        resize: ResizeMode::Letterbox { fill: [114; 3] },
        ..BlobParams::new(640, 640)
    };
    let img = image(1283, 719);
    let on = |threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        pool.unwrap().install(|| values(img.clone(), &params))
    };
    assert_eq!(on(1), on(7));
}

#[test]
fn placement_undoes_the_resize() {
    let at = |params: BlobParams, x, y| params.placement(200, 100).unwrap().to_image(x, y);
    let base = BlobParams::new(50, 50);
    assert_eq!(at(base, 50.0, 25.0), (200.0, 50.0));
    let crop = BlobParams {
        resize: ResizeMode::CenterCrop,
        ..base
    };
    assert_eq!(at(crop, 0.0, 0.0), (50.0, 0.0));
    let letterbox = BlobParams {
        resize: ResizeMode::Letterbox { fill: [0; 3] },
        ..base
    };
    assert_eq!(at(letterbox, 50.0, 37.0), (200.0, 100.0));
}

/// OpenCV raises `inv_scale_y > 0` here.
#[test]
fn a_letterbox_keeps_at_least_one_row_of_a_very_thin_image() {
    let params = BlobParams {
        resize: ResizeMode::Letterbox { fill: [114; 3] },
        ..BlobParams::new(4, 3)
    };
    let img = RgbImage::from_pixel(300, 1, Rgb([9, 9, 9])).into();
    let got = values(img, &params);
    assert_eq!(got[..4], [114.0; 4]);
    assert_eq!(got[4..8], [9.0; 4]);
    assert_eq!(got[8..12], [114.0; 4]);
}

#[test]
fn bad_input_is_an_error() {
    let ok = BlobParams::new(4, 4);
    let img = || image(5, 5);
    let empty: DynamicImage = RgbImage::new(0, 5).into();
    let keep_size = BlobParams::default();
    let rejected = |images: &[DynamicImage], params: BlobParams, what: &str| {
        let error = blob_from_images(images, &params)
            .expect_err(what)
            .to_string();
        assert!(error.contains(what), "{what:?} is not in {error:?}");
    };
    rejected(&[], ok, "at least one image");
    rejected(&[empty], ok, "0x5");
    rejected(&[img()], BlobParams::new(4, 0), "4x0");
    rejected(&[img(), image(5, 6)], keep_size, "image 1 is 5x6");
    rejected(
        &[img()],
        BlobParams {
            std: [1.0, 0.0, 1.0],
            ..ok
        },
        "plane 1",
    );
    rejected(
        &[img()],
        BlobParams {
            scale: f64::NAN,
            ..ok
        },
        "plane 0",
    );
    rejected(
        &[img()],
        BlobParams {
            mean: [f64::INFINITY; 3],
            ..ok
        },
        "plane 0",
    );
}

/// `cargo test -p cv-dnn --test blob_opencv_parity -- --ignored --nocapture`
#[test]
#[ignore = "timing"]
fn time_a_full_hd_letterbox() {
    let params = BlobParams {
        scale: 1.0 / 255.0,
        resize: ResizeMode::Letterbox { fill: [114; 3] },
        ..BlobParams::new(640, 640)
    };
    let img = [image(1920, 1080)];
    for threads in [1, 24] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut ms: Vec<f64> = (0..200)
            .map(|_| {
                let start = std::time::Instant::now();
                pool.install(|| std::hint::black_box(blob_from_images(&img, &params).unwrap()));
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        ms.sort_by(f64::total_cmp);
        println!(
            "{threads} threads: median {:.2} ms, best {:.2} ms",
            ms[100], ms[0]
        );
    }
}
