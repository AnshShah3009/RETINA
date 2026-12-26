//! Writing barcodes.

use super::code128;
use super::symbol::*;
use super::{Barcode, Symbology};
use cv_core::{CpuTensor, Error, Result, TensorShape};

/// Writes barcodes.
///
/// ```
/// use cv_objdetect::barcode::{BarcodeDetector, BarcodeEncoder, Symbology};
///
/// let symbol = BarcodeEncoder::new(Symbology::Ean13).encode("400638133393").unwrap();
/// assert_eq!(symbol.barcode().text, "4006381333931");
/// let image = symbol.draw(2, 60, 11).unwrap();
/// let found = BarcodeDetector::new().detect_and_decode(&image).unwrap();
/// assert_eq!(&found[0].barcode, symbol.barcode());
/// ```
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct BarcodeEncoder {
    /// Kind of code to write.
    pub symbology: Symbology,
    /// Code 128 only: mark the text as GS1 application identifiers. A
    /// `'\u{1d}'` in it becomes an FNC1.
    pub gs1: bool,
}

/// A barcode as [`BarcodeEncoder`] writes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BarcodeSymbol {
    barcode: Barcode,
    modules: Vec<bool>,
}

impl BarcodeEncoder {
    /// A writer of codes of one kind.
    pub fn new(symbology: Symbology) -> Self {
        Self {
            symbology,
            gs1: false,
        }
    }

    /// The symbol for `text`.
    ///
    /// EAN and UPC take the number with its check digit, which must be right,
    /// or without it. Fails when the kind of code cannot hold the text.
    pub fn encode(&self, text: &str) -> Result<BarcodeSymbol> {
        let digits = |count| with_check_digit(text, count);
        let string = |digits: &[u8]| digits.iter().map(|&d| char::from(b'0' + d)).collect();
        let (text, runs) = match self.symbology {
            Symbology::Ean13 => {
                let d = digits(13)?;
                (string(&d), ean13_runs(&d))
            }
            Symbology::UpcA => {
                let d = digits(12)?;
                (string(&d), ean13_runs(&[&[0], d.as_slice()].concat()))
            }
            Symbology::Ean8 => {
                let d = digits(8)?;
                (string(&d), ean_runs(&d[..4], |_| false, &d[4..]))
            }
            Symbology::Code128 => (text.to_string(), code128_runs(text, self.gs1)?),
            Symbology::Code39 => (text.to_string(), code39_runs(text)?),
        };
        let modules = runs
            .iter()
            .enumerate()
            .flat_map(|(i, &run)| std::iter::repeat_n(i % 2 == 0, usize::from(run)))
            .collect();
        Ok(BarcodeSymbol {
            barcode: Barcode {
                symbology: self.symbology,
                text,
                gs1: self.gs1 && self.symbology == Symbology::Code128,
            },
            modules,
        })
    }
}

impl BarcodeSymbol {
    /// What the symbol says.
    pub fn barcode(&self) -> &Barcode {
        &self.barcode
    }

    /// The modules from left to right without the quiet zone, `true` for
    /// dark.
    pub fn modules(&self) -> &[bool] {
        &self.modules
    }

    /// The symbol as a `(1, H, W)` image, 0 for dark and 255 for light: bars
    /// `height` pixels high and `module` pixels per module, inside a white
    /// frame `quiet_zone` modules wide. The standards ask for a quiet zone of
    /// 7 (EAN-8), 9 (UPC-A), 10 (Code 128, Code 39) and 11 (EAN-13).
    pub fn draw(&self, module: usize, height: usize, quiet_zone: usize) -> Result<CpuTensor<u8>> {
        let limit = 1 << 15;
        let too_large =
            || Error::InvalidInput("barcode image: sides must be 1 to 32768 pixels".into());
        let frame = quiet_zone
            .checked_mul(module)
            .filter(|&f| f <= limit)
            .ok_or_else(too_large)?;
        let width = (self.modules.len())
            .checked_mul(module)
            .filter(|&w| w > 0 && w + 2 * frame <= limit)
            .ok_or_else(too_large)?
            + 2 * frame;
        if height == 0 || height > limit - 2 * frame {
            return Err(too_large());
        }
        let mut row = vec![255u8; width];
        for (i, _) in self.modules.iter().enumerate().filter(|(_, dark)| **dark) {
            row[frame + i * module..frame + (i + 1) * module].fill(0);
        }
        let mut image = vec![255u8; width * (height + 2 * frame)];
        for line in image.chunks_mut(width).skip(frame).take(height) {
            line.copy_from_slice(&row);
        }
        CpuTensor::from_vec(image, TensorShape::new(1, height + 2 * frame, width))
    }
}

/// The `count` digits of `text`, the last one computed if it is missing.
fn with_check_digit(text: &str, count: usize) -> Result<Vec<u8>> {
    let mut digits: Vec<u8> = text.bytes().map(|b| b.wrapping_sub(b'0')).collect();
    if digits.iter().any(|&d| d > 9) || !(count - 1..=count).contains(&digits.len()) {
        return Err(Error::InvalidInput(format!(
            "{text:?} is not a number of {count} digits"
        )));
    }
    let check = ean_check_digit(&digits[..count - 1]);
    if digits.len() < count {
        digits.push(check);
    }
    if digits[count - 1] != check {
        return Err(Error::InvalidInput(format!(
            "the check digit of {text} should be {check}"
        )));
    }
    Ok(digits)
}

fn ean13_runs(digits: &[u8]) -> Vec<u8> {
    let first = usize::from(digits[0]);
    ean_runs(&digits[1..7], |k| in_set_g(first, k), &digits[7..])
}

/// Guard, left digits, middle guard, right digits, guard.
fn ean_runs(left: &[u8], set_g: impl Fn(usize) -> bool, right: &[u8]) -> Vec<u8> {
    let mut runs = vec![1; 3];
    for (k, &d) in left.iter().enumerate() {
        let mut digit = EAN_DIGITS[usize::from(d)];
        if set_g(k) {
            digit.reverse();
        }
        runs.extend(digit);
    }
    runs.extend([1; 5]);
    for &d in right {
        runs.extend(EAN_DIGITS[usize::from(d)]);
    }
    runs.extend([1; 3]);
    runs
}

fn code128_runs(text: &str, gs1: bool) -> Result<Vec<u8>> {
    let values = code128::values_of(text, gs1)?;
    let mut runs: Vec<u8> = values
        .iter()
        .flat_map(|&v| CODE128[usize::from(v)])
        .collect();
    runs.extend(CODE128_STOP);
    Ok(runs)
}

/// Wide runs are three modules, the gaps between characters one.
fn code39_runs(text: &str) -> Result<Vec<u8>> {
    let characters: Option<Vec<usize>> = text
        .bytes()
        .map(|b| CODE39_CHARS[..CODE39_STAR].iter().position(|&c| c == b))
        .collect();
    let characters = characters.filter(|c| !c.is_empty()).ok_or_else(|| {
        Error::InvalidInput("Code 39 holds digits, capital letters and \"-. $/+%\"".into())
    })?;
    let mut runs = Vec::new();
    for c in [&[CODE39_STAR], characters.as_slice(), &[CODE39_STAR]].concat() {
        runs.extend((0..9).map(|i| if code39_wide(c, i) { 3 } else { 1 }));
        runs.push(1);
    }
    runs.pop();
    Ok(runs)
}
