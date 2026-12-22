//! `cv_objdetect::qr` against symbols written by OpenCV 5.1 and libqrencode
//! 4.1.1 (`tests/fixtures/qr/generate.py`).

use cv_objdetect::qr::*;
use image::GrayImage;

fn fixture(name: &str) -> GrayImage {
    let path = format!("{}/tests/fixtures/qr/{name}", env!("CARGO_MANIFEST_DIR"));
    image::open(&path)
        .unwrap_or_else(|e| panic!("{path}: {e}"))
        .into_luma8()
}

/// `payload` of `generate.py`.
fn payload(mode: &str, version: usize, characters: usize) -> Vec<u8> {
    const ALPHANUMERIC: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:";
    (0..characters)
        .map(|i| i * i * 7 + i * 31 + version * 17)
        .flat_map(|v| match mode {
            "numeric" => vec![48 + (v % 10) as u8],
            "alphanumeric" => vec![ALPHANUMERIC[v % 45]],
            "kanji" => vec![0x89 + (v % 22) as u8, 0x9f + (v % 90) as u8],
            _ => vec![33 + (v % 94) as u8],
        })
        .collect()
}

struct Symbol {
    /// The line of `symbols.txt`.
    name: String,
    writer: String,
    version: usize,
    level: QrErrorCorrection,
    mode: String,
    data: Vec<u8>,
    modules: Vec<bool>,
}

fn symbols() -> Vec<Symbol> {
    let atlas = fixture("symbols.png");
    include_str!("fixtures/qr/symbols.txt")
        .lines()
        .map(|line| {
            let f: Vec<&str> = line.split(' ').collect();
            let number = |i: usize| f[i].parse::<usize>().unwrap();
            let (x, y, version) = (number(1), number(2), number(3));
            let side = 17 + 4 * version;
            Symbol {
                name: line.to_string(),
                writer: f[0].to_string(),
                version,
                level: level(f[4]),
                mode: f[5].to_string(),
                data: payload(f[5], version, number(6)),
                modules: (0..side * side)
                    .map(|i| atlas.get_pixel((x + i % side) as u32, (y + i / side) as u32)[0] == 0)
                    .collect(),
            }
        })
        .collect()
}

fn level(name: &str) -> QrErrorCorrection {
    match name {
        "L" => QrErrorCorrection::L,
        "M" => QrErrorCorrection::M,
        "Q" => QrErrorCorrection::Q,
        _ => QrErrorCorrection::H,
    }
}

/// Every version, level and mode is read, without a single correction.
#[test]
fn reads_symbols_of_other_writers() {
    let symbols = symbols();
    for version in 1..=40 {
        assert!(symbols.iter().any(|s| s.version == version));
    }
    for s in &symbols {
        let code = decode_qr_modules(&s.modules).unwrap_or_else(|e| panic!("{}: {e}", s.name));
        assert_eq!(usize::from(code.version), s.version, "{}", s.name);
        assert_eq!(code.error_correction, s.level, "{}", s.name);
        assert_eq!(code.corrected, 0, "{}", s.name);
        assert_eq!(code.bytes(), s.data, "{}", s.name);
        assert_eq!(code.structured_append, None);
        let (mode, eci) = match s.mode.as_str() {
            "numeric" => (QrMode::Numeric, None),
            "alphanumeric" => (QrMode::Alphanumeric, None),
            "kanji" => (QrMode::Kanji, None),
            "utf8" => (QrMode::Byte, Some(26)),
            _ => (QrMode::Byte, None),
        };
        // qrencode packs runs of digits and letters inside bytes.
        if s.writer == "opencv" || s.mode != "byte" {
            assert_eq!((code.segments[0].mode, code.segments[0].eci), (mode, eci));
        }
        let text = (s.mode != "kanji").then(|| String::from_utf8(s.data.clone()).unwrap());
        assert_eq!(code.text(), text, "{}", s.name);
    }
}

/// The same data in the same version and mask give the same modules as
/// OpenCV and libqrencode, for every symbol. (The choice of the mask is not
/// compared: writers read the standard's penalty rules differently, and any
/// mask is valid.)
#[test]
fn writes_the_symbols_of_other_writers() {
    let symbols = symbols();
    for s in &symbols {
        let code = decode_qr_modules(&s.modules).unwrap();
        let mut encoder = QrEncoder {
            error_correction: s.level,
            version: Some(s.version as u8),
            mask: Some(code.mask),
        };
        let written = encoder.encode_segments(&code.segments).unwrap();
        let side = written.side();
        for (i, (ours, theirs)) in written.modules().iter().zip(&s.modules).enumerate() {
            // The up to 7 modules after the last codeword, in the two columns
            // on the left, are 0 bits masked like the others in the standard
            // and in libqrencode; OpenCV fills them differently.
            let remainder = s.writer == "opencv" && i % side < 2 && s.version < 7;
            assert!(
                ours == theirs || remainder,
                "{}: module ({}, {}) {ours}",
                s.name,
                i % side,
                i / side
            );
        }
        encoder.mask = None;
        let written = encoder.encode_segments(&code.segments).unwrap();
        if written.mask() != code.mask {
            println!("OUT {} {} {}", s.name, written.mask(), code.mask);
        }
        assert_eq!(
            decode_qr_modules(written.modules()).unwrap().bytes(),
            s.data
        );

        // Split for the shortest message, the data never need more room.
        if s.mode != "kanji" {
            encoder.version = None;
            let written = encoder.encode(&s.data).unwrap();
            assert!(usize::from(written.version()) <= s.version, "{}", s.name);
            assert_eq!(
                decode_qr_modules(written.modules()).unwrap().bytes(),
                s.data
            );
        }
    }
}

/// The most characters a symbol holds, and one more.
#[test]
fn fills_symbols_to_the_last_bit() {
    use QrErrorCorrection::{H, L};
    for (level, version, character, most) in [
        (L, 1, b'7', 41),
        (H, 1, b'A', 10),
        (L, 9, b'a', 230),
        (L, 10, b'a', 271),
        (H, 26, b'7', 1425),
        (L, 40, b'7', 7089),
        (L, 40, b'A', 4296),
        (L, 40, b'a', 2953),
        (H, 40, b'a', 1273),
    ] {
        let mut encoder = QrEncoder {
            error_correction: level,
            ..Default::default()
        };
        let full = encoder.encode(&vec![character; most]).unwrap();
        assert_eq!(full.version(), version);
        let code = decode_qr_modules(full.modules()).unwrap();
        assert_eq!(code.bytes(), vec![character; most]);
        encoder.version = Some(version);
        assert_eq!(encoder.encode(&vec![character; most]).unwrap(), full);
        assert!(encoder.encode(&vec![character; most + 1]).is_err());
    }
}

#[test]
fn writes_empty_and_split_messages() {
    let encoder = QrEncoder::default();
    let empty = encoder.encode(b"").unwrap();
    assert_eq!(empty.version(), 1);
    assert_eq!(decode_qr_modules(empty.modules()).unwrap().bytes(), b"");

    let data = b"0123456789 split over several symbols";
    let parts = encoder.encode_structured_append(data, 5).unwrap();
    let mut joined = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        let code = decode_qr_modules(part.modules()).unwrap();
        let place = code.structured_append.unwrap();
        assert_eq!((usize::from(place.index), place.count), (i, 5));
        assert_eq!(place.parity, data.iter().fold(0, |p, b| p ^ b));
        joined.extend(code.bytes());
    }
    assert_eq!(joined, data);
    assert!(encoder.encode_structured_append(data, 1).is_err());
    assert!(encoder.encode_structured_append(data, 17).is_err());
    assert!(encoder.encode_structured_append(b"a", 2).is_err());
}

#[test]
fn refuses_bad_encoder_settings() {
    let with = |version, mask| QrEncoder {
        version,
        mask,
        ..Default::default()
    };
    for encoder in [
        with(Some(0), None),
        with(Some(41), None),
        with(None, Some(8)),
    ] {
        assert!(encoder.encode(b"a").is_err());
    }
    assert!(with(None, None).encode(&[b'a'; 10_000]).is_err());
    let symbol = with(Some(1), Some(3)).encode(b"a").unwrap();
    assert_eq!((symbol.version(), symbol.mask()), (1, 3));
    assert!(symbol.draw(0, 4).is_err());
    assert!(symbol.draw(usize::MAX, 4).is_err());
    assert!(symbol.draw(1, usize::MAX).is_err());
    let image = symbol.draw(3, 2).unwrap();
    let pixels = image.as_slice().unwrap();
    assert_eq!((image.shape.width, image.shape.height), (75, 75));
    for y in 0..75 {
        for x in 0..75 {
            let inside = (6..69).contains(&x) && (6..69).contains(&y);
            let dark = inside && symbol.modules()[(y / 3 - 2) * 21 + x / 3 - 2];
            assert_eq!(pixels[y * 75 + x], if dark { 0 } else { 255 });
        }
    }
}

/// Damaged symbols: a square of inverted modules is corrected while the
/// error correction allows, and never read as something else.
#[test]
fn corrects_damaged_symbols() {
    for s in symbols()
        .iter()
        .filter(|s| s.version >= 5 && s.version <= 20)
    {
        let side = 17 + 4 * s.version;
        let mut most = 0;
        for size in 1..side / 2 {
            let mut damaged = s.modules.clone();
            let from = side / 2 - size / 2;
            for y in from..from + size {
                for x in from..from + size {
                    damaged[y * side + x] ^= true;
                }
            }
            match decode_qr_modules(&damaged) {
                Ok(code) => {
                    assert_eq!(code.bytes(), s.data, "{}: {size}", s.name);
                    assert!(size > 7 || code.corrected > 0 || s.version >= 7);
                    most = size;
                }
                Err(_) => break,
            }
        }
        // The share of the symbol's area the level is meant to restore,
        // halved for the blocks' uneven shares.
        let share = most * most * 100 / (side * side);
        let least = match s.level {
            QrErrorCorrection::L => 1,
            QrErrorCorrection::M => 5,
            QrErrorCorrection::Q => 8,
            QrErrorCorrection::H => 12,
        };
        assert!(share >= least, "{}: only {share} %", s.name);
    }
}

#[test]
fn refuses_what_is_not_a_symbol() {
    assert!(decode_qr_modules(&[]).is_err());
    assert!(decode_qr_modules(&[true]).is_err());
    assert!(decode_qr_modules(&[true; 22 * 22]).is_err());
    assert!(decode_qr_modules(&[true; 21 * 21 + 1]).is_err());
    for dark in [false, true] {
        assert!(decode_qr_modules(&[dark; 21 * 21]).is_err());
        assert!(decode_qr_modules(&[dark; 177 * 177]).is_err());
    }
}

fn code(segments: Vec<QrSegment>) -> QrCode {
    QrCode {
        version: 1,
        error_correction: QrErrorCorrection::L,
        mask: 0,
        corrected: 0,
        segments,
        structured_append: None,
        gs1: false,
    }
}

/// Character sets: UTF-8 when valid, else ISO 8859-1; a declared set is
/// taken at its word; no guess where there is no table.
#[test]
fn converts_text() {
    let bytes = |data: &[u8], eci| QrSegment {
        mode: QrMode::Byte,
        data: data.to_vec(),
        eci,
    };
    let digits = QrSegment {
        mode: QrMode::Numeric,
        data: b"42".to_vec(),
        eci: None,
    };
    let cases = [
        (vec![], Some("")),
        (vec![bytes("né ".as_bytes(), None), digits], Some("né 42")),
        (vec![bytes(b"n\xe9", None)], Some("né")),
        (vec![bytes("né".as_bytes(), Some(3))], Some("nÃ©")),
        // A character split over two segments.
        (
            vec![bytes(b"n\xc3", None), bytes(b"\xa9", None)],
            Some("né"),
        ),
        (vec![bytes(b"n\xe9", Some(26))], None),
        (vec![bytes(b"a", Some(20))], None),
    ];
    for (segments, want) in cases {
        let code = code(segments);
        assert_eq!(code.text().as_deref(), want, "{code:?}");
    }
}
