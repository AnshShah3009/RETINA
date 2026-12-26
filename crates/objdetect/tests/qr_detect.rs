//! `QrDetector` on views of QR codes: OpenCV-rendered fixtures with the
//! answers of OpenCV 5.1's `QRCodeDetector`
//! (`tests/fixtures/qr/generate_views.py`), and views rendered here.

use cv_core::{CpuTensor, TensorShape};
use cv_objdetect::qr::*;
use nalgebra::{Matrix3, Rotation3, Vector3};

type Corners = [(f64, f64); 4];

fn tensor(pixels: Vec<u8>, width: usize, height: usize) -> CpuTensor<u8> {
    CpuTensor::from_vec(pixels, TensorShape::new(1, height, width)).unwrap()
}

/// Largest distance between corresponding corners.
fn corner_error(a: &Corners, b: &Corners) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a.0 - b.0).hypot(a.1 - b.1))
        .fold(0.0, f64::max)
}

/// Eight views, versions 1 to 21, tilted up to 55 degrees. OpenCV 5.1 reads
/// five of them, with corners up to 2.1 px off.
#[test]
fn reads_views_better_than_opencv() {
    let mut opencv_read = 0;
    for line in include_str!("fixtures/qr/views.txt").lines() {
        let f: Vec<&str> = line.split(' ').collect();
        let path = format!("{}/tests/fixtures/qr/{}", env!("CARGO_MANIFEST_DIR"), f[0]);
        let img = image::open(&path).unwrap().into_luma8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let found = QrDetector::new()
            .detect_and_decode(&tensor(img.into_raw(), w, h))
            .unwrap();
        assert_eq!(found.len(), 1, "{}", f[0]);
        assert_eq!(found[0].code.text().as_deref(), Some(f[1]), "{}", f[0]);

        let corners = |from: usize| -> Option<Corners> {
            let v: Option<Vec<f64>> = f[from..from + 8].iter().map(|v| v.parse().ok()).collect();
            v.map(|v| [0, 2, 4, 6].map(|i| (v[i], v[i + 1])))
        };
        let truth = corners(2).unwrap();
        let ours = corner_error(&found[0].corners, &truth);
        assert!(ours < 0.25, "{}: corners {ours} px off", f[0]);
        if let Some(theirs) = corners(10) {
            opencv_read += 1;
            assert!(ours < corner_error(&theirs, &truth), "{}", f[0]);
        }
    }
    assert_eq!(opencv_read, 5);
}

/// A canvas on which symbols are drawn as a camera sees them.
struct Canvas {
    width: usize,
    height: usize,
    pixels: Vec<f64>,
}

impl Canvas {
    fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            pixels: vec![225.0; width * height],
        }
    }

    /// Draws `symbol` (with its quiet zone) with `module` pixels per module
    /// at `center`, turned by `turn` and tilted by `tilt` degrees about an
    /// axis at 30 degrees. Returns the true corners.
    fn draw(
        &mut self,
        symbol: &QrSymbol,
        module: f64,
        center: (f64, f64),
        turn: f64,
        tilt: f64,
        mirrored: bool,
    ) -> Corners {
        let n = symbol.side() as f64;
        let f = 2.5 * n * module;
        let axis = nalgebra::Unit::new_normalize(Vector3::new(0.866, 0.5, 0.0));
        let r = Rotation3::from_axis_angle(&axis, tilt.to_radians())
            * Rotation3::from_axis_angle(&Vector3::z_axis(), turn.to_radians());
        let m = r.matrix();
        // Plane coordinates in pixels at the symbol's distance, `f`.
        let flip = if mirrored { -1.0 } else { 1.0 };
        #[rustfmt::skip]
        let to_image = Matrix3::new(
            f, 0.0, center.0,
            0.0, f, center.1,
            0.0, 0.0, 1.0,
        ) * Matrix3::new(
            m[(0, 0)], m[(0, 1)], 0.0,
            m[(1, 0)], m[(1, 1)], 0.0,
            m[(2, 0)], m[(2, 1)], f,
        ) * Matrix3::new(
            flip * module, 0.0, -flip * module * n / 2.0,
            0.0, module, -module * n / 2.0,
            0.0, 0.0, 1.0,
        );
        let project = |x: f64, y: f64| {
            let q = to_image * Vector3::new(x, y, 1.0);
            (q.x / q.z, q.y / q.z)
        };
        let from_image = to_image.try_inverse().unwrap();
        let quiet = [
            (-4.0, -4.0),
            (n + 4.0, -4.0),
            (n + 4.0, n + 4.0),
            (-4.0, n + 4.0),
        ]
        .map(|(x, y)| project(x, y));
        let bound = |v: f64, most: usize| v.clamp(0.0, most as f64) as usize;
        let low = |k: fn(&(f64, f64)) -> f64| quiet.iter().map(k).fold(f64::MAX, f64::min);
        let high = |k: fn(&(f64, f64)) -> f64| quiet.iter().map(k).fold(f64::MIN, f64::max);
        const SAMPLES: usize = 3;
        for y in bound(low(|p| p.1), self.height)..bound(high(|p| p.1) + 2.0, self.height) {
            for x in bound(low(|p| p.0), self.width)..bound(high(|p| p.0) + 2.0, self.width) {
                let old = self.pixels[y * self.width + x];
                let mut sum = 0.0;
                for s in 0..SAMPLES * SAMPLES {
                    let at = |i: usize| (i as f64 + 0.5) / SAMPLES as f64 - 0.5;
                    let (dx, dy) = (at(s % SAMPLES), at(s / SAMPLES));
                    let q = from_image * Vector3::new(x as f64 + dx, y as f64 + dy, 1.0);
                    let (u, v) = ((q.x / q.z).floor(), (q.y / q.z).floor());
                    sum += if u >= 0.0 && v >= 0.0 && u < n && v < n {
                        let dark = symbol.modules()[v as usize * symbol.side() + u as usize];
                        if dark { 25.0 } else { 235.0 }
                    } else if u >= -4.0 && v >= -4.0 && u < n + 4.0 && v < n + 4.0 {
                        235.0
                    } else {
                        old
                    };
                }
                self.pixels[y * self.width + x] = sum / (SAMPLES * SAMPLES) as f64;
            }
        }
        [(0.0, 0.0), (n, 0.0), (n, n), (0.0, n)].map(|(x, y)| project(x, y))
    }

    /// Averages each pixel with its neighbours, a blur of 0.7 pixels.
    fn blur(&mut self) {
        let width = self.width;
        for step in [1, width] {
            let old = self.pixels.clone();
            for i in width..old.len() - width {
                self.pixels[i] = (old[i - step] + 2.0 * old[i] + old[i + step]) / 4.0;
            }
        }
    }

    /// The image, with noise of up to `noise` grey levels either way.
    fn image(&self, noise: f64) -> CpuTensor<u8> {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let pixels = self
            .pixels
            .iter()
            .map(|v| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let uniform = (seed >> 11) as f64 / (1u64 << 52) as f64 - 1.0;
                (v + noise * uniform).round().clamp(0.0, 255.0) as u8
            })
            .collect();
        tensor(pixels, self.width, self.height)
    }
}

/// `length` letters.
fn letters(length: usize, seed: usize) -> Vec<u8> {
    (0..length)
        .map(|i| b'a' + ((i * i * 7 + i * 31 + seed * 5) % 26) as u8)
        .collect()
}

fn encoder(version: usize) -> QrEncoder {
    QrEncoder {
        error_correction: [
            QrErrorCorrection::L,
            QrErrorCorrection::M,
            QrErrorCorrection::Q,
            QrErrorCorrection::H,
        ][version % 4],
        version: Some(version as u8),
        mask: None,
    }
}

/// Every version, each at another turn and tilt, some mirrored: read, with
/// all corners within half a module.
#[test]
fn reads_every_version_at_any_angle() {
    for version in 1..=40 {
        let data = letters(5 + 6 * version, version);
        let symbol = encoder(version).encode(&data).unwrap();
        let module = [3.0, 3.6, 4.3][version % 3];
        let size = ((symbol.side() + 8) as f64 * module * 1.5) as usize + 20;
        let mut canvas = Canvas::new(size, size + 13);
        let (turn, tilt) = ((version * 47 % 360) as f64, (version * 11 % 45) as f64);
        let mirrored = version % 5 == 0;
        let center = (size as f64 / 2.0 + 0.3, size as f64 / 2.0 + 5.2);
        let truth = canvas.draw(&symbol, module, center, turn, tilt, mirrored);
        let image = canvas.image(6.0);
        let found = QrDetector::new().detect_and_decode(&image).unwrap();
        assert_eq!(found.len(), 1, "version {version}");
        assert_eq!(found[0].code.bytes(), data, "version {version}");
        assert_eq!(usize::from(found[0].code.version), version);
        let error = corner_error(&found[0].corners, &truth) / module;
        assert!(
            error < 0.5,
            "version {version}: corners {error} modules off"
        );

        // `detect` finds the same corners, mirrored or not.
        let corners = QrDetector::new().detect(&image).unwrap();
        assert_eq!(corners, [found[0].corners], "version {version}");
    }
}

/// Sharp images, where many places fit an alignment pattern equally well: the
/// corners are where the symbol was drawn. The far one was 1.5 px off.
#[test]
fn corners_of_sharp_codes_are_exact() {
    for version in [1, 2, 3, 7, 14, 25] {
        for module in [3, 4, 5, 8] {
            let symbol = encoder(version).encode(b"sharp").unwrap();
            let image = symbol.draw(module, 4).unwrap();
            let found = QrDetector::new().detect_and_decode(&image).unwrap();
            let low = (4 * module) as f64 - 0.5;
            let high = low + (symbol.side() * module) as f64;
            let truth = [(low, low), (high, low), (high, high), (low, high)];
            let error = corner_error(&found[0].corners, &truth);
            assert!(error < 0.1, "version {version}, {module} px: {error}");
        }
    }
}

/// Dirt or a reflection on the dark centre of the alignment pattern leaves
/// nothing that the light ring stands out from. The rest of the pattern still
/// says where the far corner is, to a tenth of a module.
#[test]
fn a_light_alignment_centre_does_not_move_the_corners() {
    const MODULE: usize = 6;
    for version in [2, 5, 10] {
        let symbol = encoder(version).encode(b"reflection").unwrap();
        let drawn = symbol.draw(MODULE, 4).unwrap();
        let size = drawn.shape.width;
        // The last alignment pattern has its centre 7 modules before the edge.
        let spot = (4 + symbol.side() - 7) * MODULE;
        for centre in [175.0, 195.0, 215.0, 225.0, 235.0, 245.0, 255.0] {
            let mut canvas = Canvas::new(size, size);
            for (pixel, &v) in canvas.pixels.iter_mut().zip(drawn.as_slice().unwrap()) {
                *pixel = if v == 0 { 25.0 } else { 235.0 };
            }
            for row in canvas.pixels.chunks_mut(size).skip(spot).take(MODULE) {
                row[spot..spot + MODULE].fill(centre);
            }
            let found = QrDetector::new()
                .detect_and_decode(&canvas.image(3.0))
                .unwrap();
            assert_eq!(found.len(), 1, "version {version}, centre {centre}");
            let low = (4 * MODULE) as f64 - 0.5;
            let high = low + (symbol.side() * MODULE) as f64;
            let truth = [(low, low), (high, low), (high, high), (low, high)];
            let error = corner_error(&found[0].corners, &truth);
            assert!(
                error < 0.1 * MODULE as f64,
                "version {version}, centre {centre}: {error}"
            );
        }
    }
}

/// Blur leaves little contrast between the light ring and the dark centre of an
/// alignment pattern, which still says best where the far corner is.
#[test]
fn corners_of_blurred_codes_are_exact() {
    for (module, passes) in [(4.0, 3), (3.0, 2)] {
        let mut errors = Vec::new();
        for i in 0..40 {
            let symbol = encoder([2, 5, 9][i % 3]).encode(b"blurred").unwrap();
            let size = (symbol.side() as f64 * module * 1.8) as usize;
            let middle = size as f64 / 2.0;
            let center = (middle + 0.13 * (i % 7) as f64, middle);
            let mut canvas = Canvas::new(size, size);
            let truth = canvas.draw(&symbol, module, center, 9.0 * i as f64, 20.0, false);
            for _ in 0..passes {
                canvas.blur();
            }
            let found = QrDetector::new().detect(&canvas.image(5.0)).unwrap();
            assert_eq!(found.len(), 1, "{module} px, view {i}");
            errors.push(corner_error(&found[0], &truth));
        }
        errors.sort_by(f64::total_cmp);
        // Nine in ten.
        assert!(errors[35] < 0.15, "{module} px: {}", errors[35]);
    }
}

/// Codes tilted by 70 degrees.
#[test]
fn reads_steep_views() {
    for turn in (0..360).step_by(24) {
        let data = letters(24, turn);
        let symbol = encoder(3).encode(&data).unwrap();
        let mut canvas = Canvas::new(480, 400);
        canvas.draw(
            &symbol,
            9.0,
            (240.0, 200.0),
            f64::from(turn as u32),
            70.0,
            false,
        );
        let found = QrDetector::new()
            .detect_and_decode(&canvas.image(4.0))
            .unwrap();
        assert_eq!(found.len(), 1, "turn {turn}");
        assert_eq!(found[0].code.bytes(), data, "turn {turn}");
    }
}

/// Six codes of different sizes in one image, two of them side by side.
#[test]
fn reads_all_codes_of_an_image() {
    let mut canvas = Canvas::new(900, 620);
    let mut want = Vec::new();
    for (i, (version, module, center, turn, tilt)) in [
        (1, 4.0, (90.0, 90.0), 0.0, 0.0),
        (1, 4.0, (210.0, 90.0), 0.0, 0.0),
        (4, 5.0, (450.0, 160.0), 30.0, 20.0),
        (2, 6.0, (750.0, 180.0), 190.0, 40.0),
        (10, 4.0, (200.0, 400.0), 75.0, 10.0),
        (6, 5.0, (620.0, 440.0), 275.0, 30.0),
    ]
    .into_iter()
    .enumerate()
    {
        let data = letters(5 + 6 * version, 100 + i);
        let symbol = encoder(version).encode(&data).unwrap();
        canvas.draw(&symbol, module, center, turn, tilt, false);
        want.push(data);
    }
    let image = canvas.image(6.0);
    let found = QrDetector::new().detect_and_decode(&image).unwrap();
    let mut got: Vec<Vec<u8>> = found.iter().map(|d| d.code.bytes()).collect();
    got.sort();
    want.sort();
    assert_eq!(got, want);
    assert_eq!(QrDetector::new().detect(&image).unwrap().len(), 6);
}

/// A sheet of 48 codes: among the patterns of neighbours there are many other
/// squares.
#[test]
fn reads_a_sheet_of_codes() {
    let mut canvas = Canvas::new(1000, 750);
    let mut want = Vec::new();
    for i in 0..48 {
        let data = format!("label {i:02}").into_bytes();
        let symbol = encoder(1).encode(&data).unwrap();
        let center = (65.0 + 124.0 * (i % 8) as f64, 65.0 + 124.0 * (i / 8) as f64);
        canvas.draw(&symbol, 4.0, center, 0.0, 0.0, false);
        want.push(data);
    }
    let found = QrDetector::new()
        .detect_and_decode(&canvas.image(6.0))
        .unwrap();
    let mut got: Vec<Vec<u8>> = found.iter().map(|d| d.code.bytes()).collect();
    got.sort();
    assert_eq!(got, want);
}

/// Uneven light, low contrast, a blot over the data.
#[test]
fn reads_codes_in_poor_images() {
    let data = letters(40, 9);
    let symbol = QrEncoder {
        error_correction: QrErrorCorrection::H,
        ..Default::default()
    }
    .encode(&data)
    .unwrap();
    let draw = || {
        let mut canvas = Canvas::new(400, 360);
        canvas.draw(&symbol, 5.0, (200.0, 180.0), 20.0, 25.0, false);
        canvas
    };
    let mut shaded = draw();
    for (i, v) in shaded.pixels.iter_mut().enumerate() {
        *v *= 1.0 - 0.85 * (i % 400) as f64 / 400.0;
    }
    let mut faint = draw();
    faint.pixels.iter_mut().for_each(|v| *v = 100.0 + *v / 8.0);
    let mut blotted = draw();
    for y in 160..200 {
        blotted.pixels[y * 400 + 185..y * 400 + 230].fill(60.0);
    }
    for (name, canvas, noise) in [
        ("shaded", shaded, 2.0),
        ("faint", faint, 2.0),
        ("blotted", blotted, 5.0),
        ("noisy", draw(), 60.0),
    ] {
        let found = QrDetector::new()
            .detect_and_decode(&canvas.image(noise))
            .unwrap();
        assert_eq!(found.len(), 1, "{name}");
        assert_eq!(found[0].code.bytes(), data, "{name}");
        assert_eq!(found[0].code.corrected > 0, name == "blotted", "{name}");
    }

    // Damaged beyond repair it is still detected.
    let mut ruined = draw();
    for y in 130..225 {
        ruined.pixels[y * 400 + 165..y * 400 + 255].fill(60.0);
    }
    let image = ruined.image(5.0);
    assert!(
        QrDetector::new()
            .detect_and_decode(&image)
            .unwrap()
            .is_empty()
    );
    assert_eq!(QrDetector::new().detect(&image).unwrap().len(), 1);
}

/// Images without a code, however small, give nothing; wrong shapes an error.
#[test]
fn finds_nothing_where_there_is_nothing() {
    let detector = QrDetector::new();
    for (w, h) in [(1, 1), (1, 50), (50, 1), (3, 2), (33, 17), (640, 480)] {
        for value in [0, 128, 255] {
            let flat = tensor(vec![value; w * h], w, h);
            assert!(detector.detect_and_decode(&flat).unwrap().is_empty());
        }
        let mut canvas = Canvas::new(w, h);
        canvas.pixels.fill(128.0);
        let noise = canvas.image(128.0);
        assert!(detector.detect(&noise).unwrap().is_empty(), "{w}x{h}");
    }
    // Finder patterns alone are not a code.
    let symbol = encoder(3).encode(b"x").unwrap();
    let side = symbol.side();
    let image = symbol.draw(6, 4).unwrap();
    let size = image.shape.width;
    let mut pixels = image.as_slice().unwrap().to_vec();
    for y in 0..side {
        for x in 0..side {
            let near = |v: usize| v < 7;
            let far = |v: usize| v >= side - 7;
            if (near(x) && (near(y) || far(y))) || (far(x) && near(y)) {
                continue;
            }
            for i in 0..36 {
                pixels[((y + 4) * 6 + i / 6) * size + (x + 4) * 6 + i % 6] = 255;
            }
        }
    }
    let image = tensor(pixels, size, size);
    assert!(detector.detect(&image).unwrap().is_empty());

    let colour = CpuTensor::from_vec(vec![0u8; 300], TensorShape::new(3, 10, 10)).unwrap();
    assert!(detector.detect(&colour).is_err());
    assert!(detector.detect_and_decode(&colour).is_err());
}

/// Scribbled, cropped and random pictures: no panic, and never a wrong text.
#[test]
fn spoilt_pictures_are_not_misread() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut below = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 16) as usize % n
    };
    let detector = QrDetector::new();
    for line in include_str!("fixtures/qr/views.txt").lines().take(5) {
        let f: Vec<&str> = line.split(' ').collect();
        let path = format!("{}/tests/fixtures/qr/{}", env!("CARGO_MANIFEST_DIR"), f[0]);
        let img = image::open(&path).unwrap().into_luma8();
        for _ in 0..40 {
            let mut img = img.clone();
            for _ in 0..below(6) {
                let (x0, y0) = (below(img.width() as usize), below(img.height() as usize));
                let (w, h, v) = (1 + below(60), 1 + below(60), below(256) as u8);
                for y in y0..(y0 + h).min(img.height() as usize) {
                    for x in x0..(x0 + w).min(img.width() as usize) {
                        img.put_pixel(x as u32, y as u32, image::Luma([v]));
                    }
                }
            }
            let (w, h) = (
                1 + below(img.width() as usize) as u32,
                1 + below(img.height() as usize) as u32,
            );
            let whole = below(2) == 0;
            let img = if whole {
                img
            } else {
                image::imageops::crop_imm(&img, 0, 0, w, h).to_image()
            };
            let (w, h) = (img.width() as usize, img.height() as usize);
            let found = detector
                .detect_and_decode(&tensor(img.into_raw(), w, h))
                .unwrap();
            for code in found {
                assert_eq!(code.code.text().as_deref(), Some(f[1]), "{}", f[0]);
            }
        }
    }
    for side in [1, 2, 7, 20, 21, 64, 200] {
        let noise = (0..side * side).map(|_| below(256) as u8).collect();
        let found = detector.detect_and_decode(&tensor(noise, side, side));
        assert!(found.unwrap().is_empty());
    }
}
