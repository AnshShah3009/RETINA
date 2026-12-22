//! The data bit stream of a QR symbol: segments of digits, letters, bytes and
//! kanji with their headers (ISO/IEC 18004, "Data encodation").

use super::{QrMode, QrSegment, QrStructuredAppend};

/// The characters of alphanumeric mode, by value.
const ALPHANUMERIC: &[u8; 45] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:";

/// Mode indicators that are not segments of characters.
const TERMINATOR: u32 = 0;
const STRUCTURED_APPEND: u32 = 3;
const FNC1_FIRST: u32 = 5;
const ECI: u32 = 7;
const FNC1_SECOND: u32 = 9;

impl QrMode {
    fn indicator(self) -> u32 {
        match self {
            Self::Numeric => 1,
            Self::Alphanumeric => 2,
            Self::Byte => 4,
            Self::Kanji => 8,
        }
    }

    /// Bits of the character count in a symbol of this version.
    fn count_bits(self, version: usize) -> usize {
        let bits = match self {
            Self::Numeric => [10, 12, 14],
            Self::Alphanumeric => [9, 11, 13],
            Self::Byte => [8, 16, 16],
            Self::Kanji => [8, 10, 12],
        };
        bits[match version {
            0..=9 => 0,
            10..=26 => 1,
            _ => 2,
        }]
    }
}

/// What the data codewords of a symbol say.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct Message {
    pub(super) segments: Vec<QrSegment>,
    pub(super) structured_append: Option<QrStructuredAppend>,
    pub(super) gs1: bool,
}

/// Reads bits, most significant first.
struct BitReader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl BitReader<'_> {
    fn left(&self) -> usize {
        self.bytes.len() * 8 - self.at
    }

    /// The next `n <= 24` bits.
    fn read(&mut self, n: usize) -> Option<u32> {
        if n > self.left() {
            return None;
        }
        let mut value = 0;
        for _ in 0..n {
            let byte = self.bytes[self.at / 8];
            value = value << 1 | u32::from(byte >> (7 - self.at % 8) & 1);
            self.at += 1;
        }
        Some(value)
    }
}

/// The message in the data codewords, `None` when they are not a valid
/// stream.
pub(super) fn read_message(codewords: &[u8], version: usize) -> Option<Message> {
    let mut bits = BitReader {
        bytes: codewords,
        at: 0,
    };
    let mut message = Message::default();
    let mut eci = None;
    // Fewer than four bits left stand for the terminator.
    while bits.left() >= 4 {
        let mode = match bits.read(4)? {
            TERMINATOR => break,
            1 => QrMode::Numeric,
            2 => QrMode::Alphanumeric,
            4 => QrMode::Byte,
            8 => QrMode::Kanji,
            STRUCTURED_APPEND => {
                message.structured_append = Some(QrStructuredAppend {
                    index: bits.read(4)? as u8,
                    count: bits.read(4)? as u8 + 1,
                    parity: bits.read(8)? as u8,
                });
                continue;
            }
            FNC1_FIRST => {
                message.gs1 = true;
                continue;
            }
            FNC1_SECOND => {
                message.gs1 = true;
                bits.read(8)?;
                continue;
            }
            ECI => {
                eci = Some(read_eci(&mut bits)?);
                continue;
            }
            _ => return None,
        };
        let count = bits.read(mode.count_bits(version))? as usize;
        let data = match mode {
            QrMode::Numeric => read_digits(&mut bits, count)?,
            QrMode::Alphanumeric => {
                let text = read_alphanumeric(&mut bits, count)?;
                if message.gs1 {
                    unescape_gs1(&text)
                } else {
                    text
                }
            }
            QrMode::Byte => {
                if count * 8 > bits.left() {
                    return None;
                }
                (0..count)
                    .map(|_| Some(bits.read(8)? as u8))
                    .collect::<Option<_>>()?
            }
            QrMode::Kanji => read_kanji(&mut bits, count)?,
        };
        message.segments.push(QrSegment { mode, data, eci });
    }
    Some(message)
}

/// An ECI assignment number: 7, 14 or 21 bits after 0, 10 or 110.
fn read_eci(bits: &mut BitReader) -> Option<u32> {
    let first = bits.read(8)?;
    match (first as u8).leading_ones() {
        0 => Some(first),
        1 => Some((first & 0x3f) << 8 | bits.read(8)?),
        2 => Some((first & 0x1f) << 16 | bits.read(16)?),
        _ => None,
    }
}

/// Three digits in 10 bits; the last two in 7 or one in 4.
fn read_digits(bits: &mut BitReader, count: usize) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut left = count;
    while left > 0 {
        let (digits, width) = match left {
            1 => (1, 4),
            2 => (2, 7),
            _ => (3, 10),
        };
        let value = bits.read(width)?;
        if value >= 10u32.pow(digits) {
            return None;
        }
        for d in (0..digits).rev() {
            out.push(b'0' + (value / 10u32.pow(d) % 10) as u8);
        }
        left -= digits as usize;
    }
    Some(out)
}

/// Two characters in 11 bits, a last one in 6.
fn read_alphanumeric(bits: &mut BitReader, count: usize) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    for _ in 0..count / 2 {
        let value = bits.read(11)? as usize;
        out.push(*ALPHANUMERIC.get(value / 45)?);
        out.push(ALPHANUMERIC[value % 45]);
    }
    if count % 2 == 1 {
        out.push(*ALPHANUMERIC.get(bits.read(6)? as usize)?);
    }
    Some(out)
}

/// In GS1 symbols `%` stands for the group separator and `%%` for `%`.
fn unescape_gs1(text: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        if text[i] != b'%' {
            out.push(text[i]);
        } else if text.get(i + 1) == Some(&b'%') {
            out.push(b'%');
            i += 1;
        } else {
            out.push(0x1d);
        }
        i += 1;
    }
    out
}

/// Shift JIS characters of two bytes in 13 bits.
fn read_kanji(bits: &mut BitReader, count: usize) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    for _ in 0..count {
        let value = bits.read(13)?;
        let packed = value / 0xc0 << 8 | value % 0xc0;
        let code = packed + if packed < 0x1f00 { 0x8140 } else { 0xc140 };
        out.extend([(code >> 8) as u8, code as u8]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Packs a string of 0 and 1 (other characters are ignored) into bytes.
    fn pack(bits: &str) -> Vec<u8> {
        let bits: Vec<u8> = bits.bytes().filter(|b| b"01".contains(b)).collect();
        bits.chunks(8)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0, |byte, (i, b)| byte | (b - b'0') << (7 - i))
            })
            .collect()
    }

    fn segment(mode: QrMode, data: &[u8], eci: Option<u32>) -> QrSegment {
        QrSegment {
            mode,
            data: data.to_vec(),
            eci,
        }
    }

    /// The worked examples of the standard's data encodation chapter.
    #[test]
    fn reads_the_examples_of_the_standard() {
        let digits = pack("0001 0000001000 0000001100 0101011001 1000011 0000");
        let message = read_message(&digits, 1).unwrap();
        assert_eq!(
            message.segments,
            [segment(QrMode::Numeric, b"01234567", None)]
        );
        let letters = pack("0010 000000101 00111001110 11100111001 000010 0000");
        let message = read_message(&letters, 1).unwrap();
        assert_eq!(
            message.segments,
            [segment(QrMode::Alphanumeric, b"AC-42", None)]
        );
        // Shift JIS 935F and E4AA.
        let kanji = pack("1000 00000010 0110110011111 1101010101010 0000");
        let message = read_message(&kanji, 1).unwrap();
        assert_eq!(
            message.segments,
            [segment(QrMode::Kanji, &[0x93, 0x5f, 0xe4, 0xaa], None)]
        );
        // ECI 9 (ISO 8859-7), bytes A1 to A5.
        let greek =
            pack("0111 00001001 0100 00000101 10100001 10100010 10100011 10100100 10100101 0000");
        let message = read_message(&greek, 1).unwrap();
        assert_eq!(
            message.segments,
            [segment(
                QrMode::Byte,
                &[0xa1, 0xa2, 0xa3, 0xa4, 0xa5],
                Some(9)
            )]
        );
    }

    #[test]
    fn reads_headers_and_long_numbers() {
        // Structured append 4 of 7, parity 0x5a, then the digit 8.
        let part = pack("0011 0011 0110 01011010 0001 0000000001 1000 0000");
        let message = read_message(&part, 1).unwrap();
        assert_eq!(
            message.structured_append,
            Some(QrStructuredAppend {
                index: 3,
                count: 7,
                parity: 0x5a
            })
        );
        assert_eq!(message.segments, [segment(QrMode::Numeric, b"8", None)]);

        // ECI numbers of two and three bytes.
        for (bits, eci) in [
            ("10000011 11100111", 999),
            ("11001111 01000010 00111111", 999_999),
        ] {
            let stream = pack(&format!("0111 {bits} 0100 00000001 01000001 0000"));
            let message = read_message(&stream, 1).unwrap();
            assert_eq!(message.segments, [segment(QrMode::Byte, b"A", Some(eci))]);
        }

        // GS1: "%" is the group separator, "%%" a percent sign. A percent is
        // 38, "1" is 1: pairs 1% = 83, %% = 1748, 1 alone = 1.
        let gs1 = pack("0101 0010 000000101 00001010011 11011010100 000001 0000");
        let message = read_message(&gs1, 1).unwrap();
        assert!(message.gs1);
        // The second character starts "%%", the fourth "%1".
        assert_eq!(message.segments[0].data, b"1%\x1d1");
    }

    #[test]
    fn refuses_broken_streams() {
        assert_eq!(read_message(&[], 1), Some(Message::default()));
        assert_eq!(read_message(&[0], 1), Some(Message::default()));
        // More bytes announced than there are.
        assert_eq!(read_message(&pack("0100 11111111 0100"), 1), None);
        // 1000 is not three digits; 45 * 45 is not two letters; mode 6.
        assert_eq!(read_message(&pack("0001 0000000011 1111101000"), 1), None);
        assert_eq!(read_message(&pack("0010 000000010 11111101001"), 1), None);
        assert_eq!(read_message(&pack("0110 0000"), 1), None);
        // An ECI number that starts with 111.
        assert_eq!(read_message(&pack("0111 11100000 0000"), 1), None);
    }
}
