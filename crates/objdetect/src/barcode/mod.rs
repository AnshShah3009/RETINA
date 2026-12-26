//! One-dimensional barcodes: EAN-13, EAN-8, UPC-A, Code 128 and Code 39.
//!
//! [`BarcodeDetector`] finds the barcodes of an image and reads them, like
//! OpenCV's `barcode::BarcodeDetector`, which knows the first three.
//! [`BarcodeEncoder`] writes them.
//!
//! Reading goes in three steps:
//!
//! 1. Areas whose gradients all point the same way are candidates. They come
//!    from a coarse grid on every level of an image pyramid, so that the size
//!    and the direction of a code do not matter.
//! 2. The candidate is averaged along its bars, which meet at a point far off
//!    when the code is tilted, into a dozen brightness profiles. The widths
//!    of the light and dark runs of each are compared with the characters,
//!    and the profiles vote.
//! 3. When blur has merged the bars of an EAN or UPC, the profile is compared
//!    with blurred pictures of the digits instead, and the most likely number
//!    with a valid check digit is taken if no other comes close.

mod code128;
mod decode;
mod detect;
mod encode;
mod locate;
mod profile;
mod runs;
mod symbol;
mod template;

pub use detect::{BarcodeDetection, BarcodeDetector};
pub use encode::{BarcodeEncoder, BarcodeSymbol};

/// Kind of a barcode. More may follow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Symbology {
    /// 13 digits, the last one a check digit: retail goods and books.
    Ean13,
    /// 8 digits, the last one a check digit: small goods.
    Ean8,
    /// 12 digits, the last one a check digit. The bars are those of the
    /// EAN-13 with a zero in front.
    UpcA,
    /// Any ASCII text, with a check character: logistics.
    Code128,
    /// Digits, capital letters and `-. $/+%`, without a check character:
    /// industry.
    Code39,
}

impl Symbology {
    /// Every kind this module reads.
    pub const ALL: &[Self] = &[
        Self::Ean13,
        Self::Ean8,
        Self::UpcA,
        Self::Code128,
        Self::Code39,
    ];
}

/// The contents of a barcode.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Barcode {
    /// Its kind.
    pub symbology: Symbology,
    /// The text, with the check digit of EAN and UPC and without the check
    /// character of Code 128 and the asterisks around Code 39.
    pub text: String,
    /// Whether the text is a list of GS1 application identifiers (Code 128
    /// that begins with FNC1). A `'\u{1d}'` ends a field of variable length.
    pub gs1: bool,
}

impl Barcode {
    /// The text of a Code 39 in "full ASCII" mode, where `$`, `%`, `/` and
    /// `+` change the meaning of the next letter: `+A` is `a`.
    ///
    /// Nothing in the code says whether it was written in that mode. `None`
    /// for other kinds and when a pair has no meaning.
    ///
    /// ```
    /// use cv_objdetect::barcode::{Barcode, Symbology};
    ///
    /// let code = Barcode {
    ///     symbology: Symbology::Code39,
    ///     text: "H+E+L+L+O/A".into(),
    ///     gs1: false,
    /// };
    /// assert_eq!(code.code39_full_ascii().unwrap(), "Hello!");
    /// ```
    pub fn code39_full_ascii(&self) -> Option<String> {
        if self.symbology != Symbology::Code39 {
            return None;
        }
        let mut out = String::new();
        let mut chars = self.text.bytes();
        while let Some(c) = chars.next() {
            let shift = match c {
                b'$' | b'%' | b'/' | b'+' => c,
                _ => {
                    out.push(char::from(c));
                    continue;
                }
            };
            let next = chars.next()?;
            out.push(char::from(match (shift, next) {
                (b'$', b'A'..=b'Z') => next - 64,
                (b'+', b'A'..=b'Z') => next + 32,
                (b'/', b'A'..=b'O') => next - 32,
                (b'/', b'Z') => b':',
                (b'%', b'A'..=b'E') => next - 38,
                (b'%', b'F'..=b'J') => next - 11,
                (b'%', b'K'..=b'O') => next + 16,
                (b'%', b'P'..=b'T') => next + 43,
                (b'%', b'U') => 0,
                (b'%', b'V') => b'@',
                (b'%', b'W') => b'`',
                (b'%', b'X'..=b'Z') => 127,
                _ => return None,
            }));
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pairs and single characters of "full ASCII" are made to write each
    /// of the 128 characters.
    #[test]
    fn code39_pairs_reach_all_of_ascii() {
        let read = |text: String| {
            let code = Barcode {
                symbology: Symbology::Code39,
                text,
                gs1: false,
            };
            code.code39_full_ascii()
        };
        let mut seen = std::collections::BTreeSet::new();
        for next in "ABCDEFGHIJKLMNOPQRSTUVWXYZ".chars() {
            for shift in "$%/+".chars() {
                seen.extend(read(format!("{shift}{next}")).unwrap_or_default().bytes());
            }
            seen.extend(read(next.into()).unwrap().bytes());
        }
        seen.extend(read("0123456789-. ".into()).unwrap().bytes());
        assert!(seen.into_iter().eq(0..128));
        for (pairs, text) in [
            ("%A%F%K%P", "\u{1b};[{"),
            ("/A/Z%V", "!:@"),
            ("$M+Z", "\rz"),
        ] {
            assert_eq!(read(pairs.into()).unwrap(), text);
        }
        // A pair without meaning, and half of one.
        assert_eq!(read("/P".into()), None);
        assert_eq!(read("A+".into()), None);
    }
}
