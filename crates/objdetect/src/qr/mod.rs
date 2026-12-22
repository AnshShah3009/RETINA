//! QR codes (ISO/IEC 18004, model 2, versions 1 to 40).
//!
//! [`QrDetector`] finds the codes of an image and reads them.
//! [`decode_qr_modules`] reads the modules of a symbol: format information,
//! Reed-Solomon correction and the data. [`QrEncoder`] writes symbols.

use cv_core::{Error, Result};

mod data;
mod detect;
mod encode;
mod finder;
mod reed_solomon;
mod symbol;

pub use detect::{QrDetection, QrDetector};
pub use encode::{QrEncoder, QrSymbol};

/// Error-correction level of a QR code: the share of damaged codewords it
/// can restore.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QrErrorCorrection {
    /// About 7 %.
    #[default]
    L,
    /// About 15 %.
    M,
    /// About 25 %.
    Q,
    /// About 30 %.
    H,
}

impl QrErrorCorrection {
    pub(crate) const ALL: [Self; 4] = [Self::L, Self::M, Self::Q, Self::H];
}

/// How a segment's characters are packed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QrMode {
    /// Digits, 10 bits for three.
    Numeric,
    /// Digits, capital letters and ` $%*+-./:`, 11 bits for two.
    Alphanumeric,
    /// Any bytes.
    Byte,
    /// Two-byte Shift JIS characters, 13 bits each.
    Kanji,
}

/// A run of characters in one [`QrMode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QrSegment {
    /// How the characters are packed in the symbol.
    pub mode: QrMode,
    /// The characters: ASCII for numeric and alphanumeric segments, Shift JIS
    /// for kanji, as stored for bytes.
    pub data: Vec<u8>,
    /// Extended channel interpretation in force for the segment: the number
    /// of its character set (3 is ISO 8859-1, 20 Shift JIS, 26 UTF-8).
    pub eci: Option<u32>,
}

/// Place of a symbol in a message split over several.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QrStructuredAppend {
    /// Position of this symbol, from 0.
    pub index: u8,
    /// Symbols in the message.
    pub count: u8,
    /// Exclusive or of all bytes of the message, the same in each symbol.
    pub parity: u8,
}

/// The contents of a QR code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QrCode {
    /// Version, 1 to 40: the symbol has `17 + 4 * version` modules per side.
    pub version: u8,
    /// Error-correction level.
    pub error_correction: QrErrorCorrection,
    /// Data mask pattern, 0 to 7.
    pub mask: u8,
    /// Codewords that were wrong and have been corrected.
    pub corrected: usize,
    /// The data.
    pub segments: Vec<QrSegment>,
    /// Set when the symbol is part of a longer message.
    pub structured_append: Option<QrStructuredAppend>,
    /// Whether the data follow a GS1 or other industry format (FNC1).
    pub gs1: bool,
}

impl QrCode {
    /// The data of all segments, one after the other, without conversion.
    pub fn bytes(&self) -> Vec<u8> {
        self.segments
            .iter()
            .flat_map(|s| &s.data)
            .copied()
            .collect()
    }

    /// The data as text.
    ///
    /// Bytes without a declared character set are taken as UTF-8 if they are
    /// valid UTF-8, else as ISO 8859-1, like OpenCV's `QRCodeDetector` does.
    /// `None` when a segment is in a character set this crate has no table
    /// for (kanji, and all but US-ASCII, ISO 8859-1 and UTF-8), or invalid in
    /// the declared one; [`QrCode::bytes`] still has the data.
    pub fn text(&self) -> Option<String> {
        let mut text = String::new();
        let mut rest = self.segments.as_slice();
        while let Some(first) = rest.first() {
            if matches!(first.mode, QrMode::Numeric | QrMode::Alphanumeric) {
                text.extend(first.data.iter().map(|&b| char::from(b)));
                rest = &rest[1..];
                continue;
            }
            // A character may be split over neighbouring segments.
            let run = rest
                .iter()
                .take_while(|s| (s.mode, s.eci) == (first.mode, first.eci))
                .count();
            let bytes: Vec<u8> = rest[..run].iter().flat_map(|s| &s.data).copied().collect();
            rest = &rest[run..];
            let latin1 = |bytes: &[u8]| bytes.iter().map(|&b| char::from(b)).collect::<String>();
            text += &match (first.mode, first.eci) {
                (QrMode::Kanji, _) => return None,
                (_, None) => String::from_utf8(bytes).unwrap_or_else(|e| latin1(e.as_bytes())),
                (_, Some(1 | 3)) => latin1(&bytes),
                (_, Some(26)) => String::from_utf8(bytes).ok()?,
                (_, Some(27 | 170)) if bytes.is_ascii() => latin1(&bytes),
                _ => return None,
            };
        }
        Some(text)
    }
}

/// Reads a QR code from its modules, row-major without the quiet zone,
/// `true` for dark.
///
/// Fails when the size is not that of a version (21, 25, ... 177 modules per
/// side) or the symbol is damaged beyond its error correction.
///
/// ```
/// use cv_objdetect::qr::decode_qr_modules;
///
/// assert!(decode_qr_modules(&[false; 21 * 21]).is_err());
/// ```
pub fn decode_qr_modules(modules: &[bool]) -> Result<QrCode> {
    let side = modules.len().isqrt();
    let version = symbol::version_of_side(side)
        .filter(|_| side * side == modules.len())
        .ok_or_else(|| {
            Error::InvalidInput(format!("{} modules are not a QR code", modules.len()))
        })?;
    read_symbol(modules, version)
        .ok_or_else(|| Error::AlgorithmError("QR code damaged beyond correction".into()))
}

/// Reads the symbol in `modules`, which has the size of `version`.
fn read_symbol(modules: &[bool], version: usize) -> Option<QrCode> {
    let side = symbol::side(version);
    let mut formats: Vec<_> = [0, 1]
        .map(|copy| format_of(modules, side, copy))
        .into_iter()
        .filter(|f| f.2 <= 3)
        .collect();
    formats.sort_by_key(|f| f.2);
    if formats.len() == 2 && (formats[0].0, formats[0].1) == (formats[1].0, formats[1].1) {
        formats.pop();
    }
    if formats.is_empty() {
        return None;
    }

    let places = symbol::data_modules(version);
    formats.into_iter().find_map(|(level, mask, _)| {
        let codewords: Vec<u8> = places
            .chunks(8)
            .filter(|byte| byte.len() == 8)
            .map(|byte| {
                byte.iter().fold(0, |value, &(x, y)| {
                    let dark = modules[y * side + x] != symbol::masked(mask, x, y);
                    value << 1 | u8::from(dark)
                })
            })
            .collect();
        let (data, corrected) =
            correct_blocks(&codewords, symbol::BlockLayout::new(version, level))?;
        let message = data::read_message(&data, version)?;
        Some(QrCode {
            version: version as u8,
            error_correction: level,
            mask,
            corrected,
            segments: message.segments,
            structured_append: message.structured_append,
            gs1: message.gs1,
        })
    })
}

/// Level, mask and wrong bits of one of the two copies of the format
/// information.
fn format_of(modules: &[bool], side: usize, copy: usize) -> (QrErrorCorrection, u8, u32) {
    let bits = (0..15).fold(0u32, |bits, i| {
        let (x, y) = symbol::format_modules(side, i)[copy];
        bits | u32::from(modules[y * side + x]) << i
    });
    symbol::read_format(bits)
}

/// Undoes the interleaving and corrects each block: the data codewords and
/// the number of corrected codewords.
fn correct_blocks(codewords: &[u8], layout: symbol::BlockLayout) -> Option<(Vec<u8>, usize)> {
    let check_start = layout.data_codewords();
    let long_row = layout.short_data * layout.blocks;
    let first_long = layout.blocks - layout.long_blocks;
    let mut data = Vec::with_capacity(check_start);
    let mut corrected = 0;
    for b in 0..layout.blocks {
        let mut block: Vec<u8> = (0..layout.short_data)
            .map(|i| codewords[i * layout.blocks + b])
            .collect();
        if b >= first_long {
            block.push(codewords[long_row + b - first_long]);
        }
        block.extend((0..layout.check).map(|i| codewords[check_start + i * layout.blocks + b]));
        corrected += reed_solomon::correct(&mut block, layout.check)?;
        data.extend(&block[..layout.data_len(b)]);
    }
    Some((data, corrected))
}
