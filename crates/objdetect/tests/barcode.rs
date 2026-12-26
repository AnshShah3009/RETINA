//! Barcodes against zxing-cpp's encoder and OpenCV 5.1's `BarcodeDetector`
//! (`tests/fixtures/barcode/generate.py`), and on images drawn here.

use cv_core::{CpuTensor, TensorShape};
use cv_objdetect::barcode::*;

fn kind(name: &str) -> Symbology {
    match name {
        "EAN13" => Symbology::Ean13,
        "EAN8" => Symbology::Ean8,
        "UPCA" => Symbology::UpcA,
        "Code128" => Symbology::Code128,
        "Code39" => Symbology::Code39,
        _ => panic!("unknown kind {name}"),
    }
}

fn read(image: &CpuTensor<u8>) -> Vec<BarcodeDetection> {
    BarcodeDetector::new().detect_and_decode(image).unwrap()
}

/// The same modules as zxing-cpp, for every digit, parity and letter. A wide
/// run of Code 39 may be two to three modules: zxing-cpp draws two, this three.
#[test]
fn encoder_writes_the_modules_of_zxing() {
    for line in include_str!("fixtures/barcode/symbols.txt").lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let symbology = kind(f[0]);
        // zxing writes an UPC-A as the EAN-13 it is.
        let text = match symbology {
            Symbology::UpcA => &f[1][f[1].len() - 12..],
            _ => f[1],
        };
        let symbol = BarcodeEncoder::new(symbology).encode(text).unwrap();
        let mut modules: String = symbol
            .modules()
            .iter()
            .map(|&m| if m { '1' } else { '0' })
            .collect();
        if symbology == Symbology::Code39 {
            modules = modules.replace("111", "11").replace("000", "00");
        }
        assert_eq!(modules, f[2], "{line}");
    }
}

/// Turned, tilted, blurred, noisy and unevenly lit codes. OpenCV 5.1 reads
/// four of the eight EAN and UPC; it does not know the other two kinds.
#[test]
fn reads_views_that_opencv_does_not() {
    let mut opencv_read = 0;
    for line in include_str!("fixtures/barcode/views.txt").lines() {
        let f: Vec<&str> = line.split(' ').collect();
        let path = format!(
            "{}/tests/fixtures/barcode/{}",
            env!("CARGO_MANIFEST_DIR"),
            f[0]
        );
        let img = image::open(&path).unwrap().into_luma8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let tensor = CpuTensor::from_vec(img.into_raw(), TensorShape::new(1, h, w)).unwrap();
        let found = read(&tensor);
        assert_eq!(found.len(), 1, "{}", f[0]);
        let text = f[2].replace('_', " ");
        assert_eq!(found[0].barcode.text, text, "{}", f[0]);
        assert_eq!(found[0].barcode.symbology, kind(f[1]), "{}", f[0]);
        for (i, corner) in found[0].corners.iter().enumerate() {
            let truth = [3, 4].map(|k| f[2 * i + k].parse::<f64>().unwrap());
            let off = (corner.0 - truth[0]).hypot(corner.1 - truth[1]);
            assert!(off < 2.0, "{}: corner {i} is {off} px off", f[0]);
        }
        opencv_read += usize::from(f[11] == text);
    }
    assert_eq!(opencv_read, 4);
}

/// One thread and many give the same detections to the last bit.
#[test]
fn threads_do_not_matter() {
    let mut canvas = vec![200u8; 640 * 300];
    for (i, text) in ["ONE", "TWO", "THREE", "FOUR"].into_iter().enumerate() {
        let symbol = BarcodeEncoder::new(Symbology::Code128)
            .encode(text)
            .unwrap();
        let image = symbol.draw(2, 60, 10).unwrap();
        paste(
            &mut canvas,
            640,
            &image,
            20 + 310 * (i % 2),
            20 + 140 * (i / 2),
        );
    }
    let image = CpuTensor::from_vec(canvas, TensorShape::new(1, 300, 640)).unwrap();
    let with = |threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        pool.unwrap().install(|| read(&image))
    };
    let found = with(1);
    assert_eq!(found.len(), 4);
    assert_eq!(found, with(6));
}

/// Puts an image into a larger one with its first pixel at `(x, y)`.
fn paste(canvas: &mut [u8], width: usize, image: &CpuTensor<u8>, x: usize, y: usize) {
    let w = image.shape.width;
    for (row, line) in image.as_slice().unwrap().chunks(w).enumerate() {
        canvas[(y + row) * width + x..][..w].copy_from_slice(line);
    }
}

#[test]
fn finds_all_codes_of_an_image_from_top_to_bottom() {
    let codes = [
        (Symbology::Ean13, "4006381333931", 20, 15),
        (Symbology::Code128, "Lot 42/b", 330, 40),
        (Symbology::Ean8, "96385074", 60, 170),
        (Symbology::Code39, "SN-0815", 260, 180),
        (Symbology::UpcA, "036000291452", 40, 330),
    ];
    let (width, height) = (640, 480);
    let mut canvas = vec![200u8; width * height];
    for (symbology, text, x, y) in codes {
        let symbol = BarcodeEncoder::new(symbology).encode(text).unwrap();
        paste(&mut canvas, width, &symbol.draw(2, 60, 10).unwrap(), x, y);
    }
    let image = CpuTensor::from_vec(canvas, TensorShape::new(1, height, width)).unwrap();
    let found = read(&image);
    let texts: Vec<&str> = found.iter().map(|f| f.barcode.text.as_str()).collect();
    assert_eq!(texts, codes.map(|c| c.1));
    for (found, code) in found.iter().zip(codes) {
        assert_eq!(found.barcode.symbology, code.0);
        // The quiet zone is 20 pixels wide, the bars are 60 high.
        let (x, y) = (code.2 as f64 + 19.5, code.3 as f64 + 19.5);
        let (a, d) = (found.corners[0], found.corners[3]);
        assert!((a.0 - x).abs() < 0.5 && (a.1 - y).abs() < 1.5, "{a:?}");
        assert!(
            (d.0 - x).abs() < 0.5 && (d.1 - y - 60.0).abs() < 1.5,
            "{d:?}"
        );
    }
}

/// The code turned about the middle of a square image, by exact geometry and
/// 4 x 4 samples per pixel, and the true corners of its bars.
fn turned(
    symbol: &BarcodeSymbol,
    module: f64,
    high: f64,
    angle: f64,
) -> (CpuTensor<u8>, [[f64; 2]; 4]) {
    let modules = symbol.modules();
    let (half_width, half_height) = (modules.len() as f64 * module / 2.0, high / 2.0);
    let size = 2 * (half_width.hypot(half_height) + 12.0 * module) as usize;
    let middle = (size as f64 - 1.0) / 2.0;
    let (sin, cos) = angle.to_radians().sin_cos();
    let light = |x: f64, y: f64| {
        let (x, y) = (x - middle, y - middle);
        let (u, v) = (x * cos + y * sin, y * cos - x * sin);
        let at = ((u + half_width) / module).floor();
        let is_dark = v.abs() < half_height
            && at >= 0.0
            && modules.get(at as usize).copied().unwrap_or(false);
        if is_dark { 30.0 } else { 220.0 }
    };
    let part = |i: usize| (i as f64 - 1.5) / 4.0;
    let pixels = (0..size * size)
        .map(|i| {
            let (x, y) = ((i % size) as f64, (i / size) as f64);
            let samples = (0..16).map(|k| light(x + part(k % 4), y + part(k / 4)));
            (samples.sum::<f64>() / 16.0).round() as u8
        })
        .collect();
    let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(a, b)| {
        let (u, v) = (a * half_width, b * half_height);
        [middle + u * cos - v * sin, middle + u * sin + v * cos]
    });
    let image = CpuTensor::from_vec(pixels, TensorShape::new(1, size, size)).unwrap();
    (image, corners)
}

/// At every angle, also where the first or last profile reaches beyond the
/// ends of the bars.
#[test]
fn corners_of_turned_codes() {
    for (symbology, text) in [
        (Symbology::Ean13, "5897182588731"),
        (Symbology::Code39, "SN-0815"),
    ] {
        let symbol = BarcodeEncoder::new(symbology).encode(text).unwrap();
        for step in 0..24 {
            let angle = 15.0 * f64::from(step) + 4.0;
            let (image, truth) = turned(&symbol, 2.3, 80.0 + f64::from(step), angle);
            let found = read(&image);
            assert_eq!(found.len(), 1, "{text} at {angle}");
            assert_eq!(&found[0].barcode, symbol.barcode(), "at {angle}");
            for (found, truth) in found[0].corners.iter().zip(truth) {
                let off = (found.0 - truth[0]).hypot(found.1 - truth[1]);
                assert!(off < 1.0, "{text} at {angle}: {off} px off");
            }
        }
    }
}

/// A grey label on lighter ground: the quiet zone is a step between the ground
/// and the first bar, not a maximum.
#[test]
fn reads_a_label_darker_than_the_ground_around_it() {
    for (symbology, text) in [
        (Symbology::Ean13, "4006381333931"),
        (Symbology::Ean8, "96385074"),
        (Symbology::Code128, "RETINA-128"),
        (Symbology::Code39, "SN-0815"),
    ] {
        let symbol = BarcodeEncoder::new(symbology).encode(text).unwrap();
        let label = symbol.draw(2, 60, 10).unwrap();
        let (w, h) = (label.shape.width, label.shape.height);
        let grey: Vec<u8> = label
            .as_slice()
            .unwrap()
            .iter()
            .map(|v| 90 + v / 6)
            .collect();
        let label = CpuTensor::from_vec(grey, TensorShape::new(1, h, w)).unwrap();
        for ground in [100, 170, 250] {
            let (width, height) = (w + 80, h + 80);
            let mut canvas = vec![ground; width * height];
            paste(&mut canvas, width, &label, 40, 40);
            let image = CpuTensor::from_vec(canvas, TensorShape::new(1, height, width)).unwrap();
            let found = read(&image);
            assert_eq!(found.len(), 1, "{text} on {ground}");
            assert_eq!(&found[0].barcode, symbol.barcode());
            let (x, _) = found[0].corners[0];
            assert!((x - 59.5).abs() < 0.5, "{text} on {ground}: {x}");
        }
    }
}

/// Nothing outside a long strip helps to find its wide bars: no level of the
/// pyramid may be left out because the strip is low.
#[test]
fn reads_a_low_strip_with_wide_bars() {
    for (symbology, text) in [
        (Symbology::Ean13, "4006381333931"),
        (Symbology::Code128, "RETINA-128"),
    ] {
        let symbol = BarcodeEncoder::new(symbology).encode(text).unwrap();
        for (module, height) in [(3, 24), (6, 60), (12, 90), (20, 90)] {
            let row: Vec<u8> = std::iter::repeat_n(false, 10)
                .chain(symbol.modules().iter().copied())
                .chain(std::iter::repeat_n(false, 10))
                .flat_map(|dark| std::iter::repeat_n(if dark { 20 } else { 230 }, module))
                .collect();
            let shape = TensorShape::new(1, height, row.len());
            let image = CpuTensor::from_vec(row.repeat(height), shape).unwrap();
            let found = read(&image);
            assert_eq!(found.len(), 1, "{text}, {module} pixels per module");
            assert_eq!(&found[0].barcode, symbol.barcode());
        }
    }
}

/// A row of pixels after a Gaussian blur.
fn blurred(row: &[f64], sigma: f64) -> Vec<u8> {
    let weight = |d: f64| (-0.5 * (d / sigma).powi(2)).exp();
    (0..row.len())
        .map(|x| {
            let near = x.saturating_sub(12)..(x + 13).min(row.len());
            let (sum, all) = near.fold((0.0, 0.0), |(sum, all), i| {
                let w = weight(i as f64 - x as f64);
                (sum + w * row[i], all + w)
            });
            (sum / all).round() as u8
        })
        .collect()
}

/// A number with a wrong check digit is damaged or no EAN: the reader must
/// not make up another number that would be right.
#[test]
fn does_not_repair_a_wrong_check_digit() {
    let modules = |text: String| {
        let symbol = BarcodeEncoder::new(Symbology::Ean13).encode(&text).unwrap();
        symbol.modules().to_vec()
    };
    let left = modules("400638133393".into());
    for k in 0..24 {
        // The right half belongs to a number whose seventh digit is not 1
        // but `other`, so its check digit is wrong behind this left half.
        let other = [0, 2, 3, 4, 5, 6, 7, 8, 9][k % 9];
        let right = modules(format!("400638{other}{:05}", k * 48271 % 100_000));
        let row = [&left[..50], &right[50..]].concat();
        let module = 1 + k % 3;
        let quiet = 12 * module;
        let line: Vec<f64> = (0..row.len() * module + 2 * quiet)
            .map(|x| x.checked_sub(quiet).and_then(|x| row.get(x / module)))
            .map(|dark| if dark == Some(&true) { 20.0 } else { 230.0 })
            .collect();
        // Sharp, and blurred by 0.6 modules.
        for sigma in [1e-3, 0.6 * module as f64] {
            let line = blurred(&line, sigma);
            let shape = TensorShape::new(1, 80, line.len());
            let image = CpuTensor::from_vec(line.repeat(80), shape).unwrap();
            assert_eq!(read(&image), [], "{k}, blur {sigma}");
        }
    }
}

#[test]
fn reads_only_the_kinds_asked_for() {
    let draw = |symbology, text| {
        let symbol = BarcodeEncoder::new(symbology).encode(text).unwrap();
        symbol.draw(2, 50, 10).unwrap()
    };
    let mut detector = BarcodeDetector::new();
    detector.symbologies = vec![Symbology::Ean13];
    let upc = detector
        .detect_and_decode(&draw(Symbology::UpcA, "036000291452"))
        .unwrap();
    assert_eq!(upc[0].barcode.symbology, Symbology::Ean13);
    assert_eq!(upc[0].barcode.text, "0036000291452");
    let other = draw(Symbology::Code39, "RETINA");
    assert!(detector.detect_and_decode(&other).unwrap().is_empty());
}

#[test]
fn gs1_is_reported() {
    let mut encoder = BarcodeEncoder::new(Symbology::Code128);
    encoder.gs1 = true;
    let symbol = encoder.encode("10ABC\u{1d}2112").unwrap();
    let found = read(&symbol.draw(2, 50, 10).unwrap());
    assert_eq!(&found[0].barcode, symbol.barcode());
    assert!(found[0].barcode.gs1);
}

/// Nothing is read from noise, text-like dots, plain and hatched areas.
#[test]
fn reads_nothing_where_nothing_is() {
    let (width, height) = (320, 240);
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 56) as u8
    };
    let noise: Vec<u8> = (0..width * height).map(|_| random()).collect();
    // Bars of random width, over the whole image: more than a code has.
    let mut bars = Vec::new();
    for light in [30u8, 220].into_iter().cycle() {
        bars.extend(std::iter::repeat_n(light, 2 + usize::from(random() % 4)));
        if bars.len() >= width {
            break;
        }
    }
    let bars: Vec<u8> = (0..height).flat_map(|_| bars[..width].to_vec()).collect();
    let hatched = (0..width * height)
        .map(|i| {
            if (i % width + i / width) / 3 % 2 == 0 {
                40
            } else {
                210
            }
        })
        .collect();
    for pixels in [noise, bars, hatched, vec![128; width * height]] {
        let image = CpuTensor::from_vec(pixels, TensorShape::new(1, height, width)).unwrap();
        assert_eq!(read(&image), []);
    }
}

#[test]
fn small_and_wrong_images() {
    for (w, h) in [(1, 1), (3, 200), (200, 2), (47, 47)] {
        let image = CpuTensor::from_vec(vec![9u8; w * h], TensorShape::new(1, h, w)).unwrap();
        assert!(read(&image).is_empty());
    }
    let color = CpuTensor::from_vec(vec![0u8; 300], TensorShape::new(3, 10, 10)).unwrap();
    assert!(BarcodeDetector::new().detect_and_decode(&color).is_err());
}

#[test]
fn encoder_rejects_what_a_code_cannot_hold() {
    let fails = |symbology, text| BarcodeEncoder::new(symbology).encode(text).is_err();
    // The last digit should be 1.
    assert!(fails(Symbology::Ean13, "4006381333932"));
    assert!(fails(Symbology::Ean13, "40063813339"));
    assert!(fails(Symbology::Ean8, "9638507a"));
    assert!(fails(Symbology::UpcA, "４006381333"));
    assert!(fails(Symbology::Code39, "lower"));
    assert!(fails(Symbology::Code39, ""));
    assert!(fails(Symbology::Code128, "ü"));
    let symbol = BarcodeEncoder::new(Symbology::Ean8)
        .encode("9638507")
        .unwrap();
    assert_eq!(symbol.barcode().text, "96385074");
    assert!(symbol.draw(0, 10, 7).is_err());
    assert!(symbol.draw(2, 0, 7).is_err());
    assert!(symbol.draw(1 << 20, 10, 7).is_err());
    assert!(symbol.draw(1, 10, usize::MAX).is_err());
}
