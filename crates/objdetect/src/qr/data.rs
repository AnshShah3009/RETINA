//! The data bit stream of a QR symbol: segments of digits, letters, bytes and
//! kanji with their headers (ISO/IEC 18004, "Data encodation").

use super::{QrMode, QrSegment, QrStructuredAppend};
use cv_core::{Error, Result};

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
        let packed = ((value / 0xc0) << 8) | (value % 0xc0);
        let code = packed + if packed < 0x1f00 { 0x8140 } else { 0xc140 };
        out.extend([(code >> 8) as u8, code as u8]);
    }
    Some(out)
}

/// Bits collected into bytes, most significant first.
#[derive(Debug, Clone, Default)]
pub(super) struct BitWriter {
    pub(super) bytes: Vec<u8>,
    len: usize,
}

impl BitWriter {
    /// Appends the `n` low bits of `value`.
    fn write(&mut self, value: u32, n: usize) {
        for i in (0..n).rev() {
            if self.len.is_multiple_of(8) {
                self.bytes.push(0);
            }
            if value >> i & 1 != 0 {
                self.bytes[self.len / 8] |= 0x80 >> (self.len % 8);
            }
            self.len += 1;
        }
    }

    /// Ends the message and fills it up to `codewords`: terminator, zero bits
    /// to the next byte, then the standard's alternating pad codewords.
    /// `false` when the message is longer than that.
    pub(super) fn finish(&mut self, codewords: usize) -> bool {
        if self.len > codewords * 8 {
            return false;
        }
        self.write(TERMINATOR, 4.min(codewords * 8 - self.len));
        let pads = [0xec, 0x11].into_iter().cycle();
        self.bytes.extend(pads.take(codewords - self.bytes.len()));
        self.len = codewords * 8;
        true
    }
}

/// The data stream of a message in a symbol of `version`, without terminator.
///
/// `Ok(None)` when a segment is too long for its count field. Fails when a
/// segment holds characters its mode cannot carry.
pub(super) fn write_message(
    segments: &[QrSegment],
    structured_append: Option<QrStructuredAppend>,
    version: usize,
) -> Result<Option<BitWriter>> {
    let mut out = BitWriter::default();
    if let Some(part) = structured_append {
        out.write(STRUCTURED_APPEND, 4);
        out.write(u32::from(part.index), 4);
        out.write(u32::from(part.count) - 1, 4);
        out.write(u32::from(part.parity), 8);
    }
    let bad = |what: &str| Err(Error::InvalidInput(format!("QR code segment: {what}")));
    let mut eci = None;
    for s in segments {
        if s.eci != eci {
            let Some(number) = s.eci else {
                return bad("without a character set after one that declares it");
            };
            out.write(ECI, 4);
            match number {
                0..=127 => out.write(number, 8),
                128..=16_383 => out.write(0x8000 | number, 16),
                16_384..=999_999 => out.write(0xc0_0000 | number, 24),
                _ => return bad("character set number above 999999"),
            }
            eci = s.eci;
        }
        let characters = match s.mode {
            QrMode::Kanji => s.data.len() / 2,
            _ => s.data.len(),
        };
        let count_bits = s.mode.count_bits(version);
        if characters >> count_bits != 0 {
            return Ok(None);
        }
        out.write(s.mode.indicator(), 4);
        out.write(characters as u32, count_bits);
        match s.mode {
            QrMode::Numeric => {
                if !s.data.iter().all(u8::is_ascii_digit) {
                    return bad("numeric mode holds digits only");
                }
                for digits in s.data.chunks(3) {
                    let value = digits.iter().fold(0, |v, d| v * 10 + u32::from(d - b'0'));
                    out.write(value, [4, 7, 10][digits.len() - 1]);
                }
            }
            QrMode::Alphanumeric => {
                for pair in s.data.chunks(2) {
                    let mut value = 0;
                    for &c in pair {
                        let Some(v) = alphanumeric_value(c) else {
                            return bad("character outside the alphanumeric set");
                        };
                        value = value * 45 + v;
                    }
                    out.write(value, [6, 11][pair.len() - 1]);
                }
            }
            QrMode::Byte => s.data.iter().for_each(|&b| out.write(u32::from(b), 8)),
            QrMode::Kanji => {
                if s.data.len() % 2 != 0 {
                    return bad("kanji mode holds two-byte characters");
                }
                for pair in s.data.chunks(2) {
                    let code = u32::from(pair[0]) << 8 | u32::from(pair[1]);
                    let packed = match code {
                        0x8140..=0x9ffc => code - 0x8140,
                        0xe040..=0xebbf => code - 0xc140,
                        _ => return bad("character outside the kanji set"),
                    };
                    if !matches!(pair[1], 0x40..=0x7e | 0x80..=0xfc) {
                        return bad("character outside the kanji set");
                    }
                    out.write((packed >> 8) * 0xc0 + (packed & 0xff), 13);
                }
            }
        }
    }
    Ok(Some(out))
}

fn alphanumeric_value(c: u8) -> Option<u32> {
    ALPHANUMERIC.iter().position(|&a| a == c).map(|p| p as u32)
}

/// Splits `data` into digit, letter and byte segments so that the message is
/// as short as possible in a symbol of `version`.
pub(super) fn best_segments(data: &[u8], version: usize) -> Vec<QrSegment> {
    const MODES: [QrMode; 3] = [QrMode::Byte, QrMode::Alphanumeric, QrMode::Numeric];
    // `cost[m]`: the fewest sixths of a bit for the characters so far when the
    // last one is in mode `m`; `from[i][m]` the mode of the one before it.
    let header = MODES.map(|m| 6 * (4 + m.count_bits(version)));
    let mut cost = header;
    let mut from: Vec<[u8; 3]> = Vec::with_capacity(data.len());
    for (i, &c) in data.iter().enumerate() {
        let per_character = [
            Some(48),
            alphanumeric_value(c).map(|_| 33),
            c.is_ascii_digit().then_some(20),
        ];
        let mut next = [usize::MAX; 3];
        let mut origin = [0u8; 3];
        for to in 0..3 {
            let Some(price) = per_character[to] else {
                continue;
            };
            for (before, &so_far) in cost.iter().enumerate() {
                if so_far == usize::MAX || (i == 0 && before != to) {
                    continue;
                }
                // A new segment starts on a whole bit.
                let total = if before == to {
                    so_far + price
                } else {
                    so_far.div_ceil(6) * 6 + header[to] + price
                };
                if total < next[to] {
                    next[to] = total;
                    origin[to] = before as u8;
                }
            }
        }
        cost = next;
        from.push(origin);
    }

    let mut modes = vec![0usize; data.len()];
    let mut mode = (0..3).min_by_key(|&m| cost[m].div_ceil(6)).unwrap_or(0);
    for i in (0..data.len()).rev() {
        modes[i] = mode;
        mode = usize::from(from[i][mode]);
    }
    let mut segments: Vec<QrSegment> = Vec::new();
    for (&c, &m) in data.iter().zip(&modes) {
        match segments.last_mut() {
            Some(s) if s.mode == MODES[m] => s.data.push(c),
            _ => segments.push(QrSegment {
                mode: MODES[m],
                data: vec![c],
                eci: None,
            }),
        }
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A symbol with a valid error correction can hold any bits.
    #[test]
    fn random_bits_are_a_message_or_nothing() {
        let mut seed = 1u64;
        for i in 0..20_000 {
            let bytes: Vec<u8> = (0..i % 60)
                .map(|_| {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    (seed >> 56) as u8
                })
                .collect();
            for version in [1, 10, 40] {
                if let Some(message) = read_message(&bytes, version) {
                    let read: usize = message.segments.iter().map(|s| s.data.len()).sum();
                    // Digits are the densest: three in ten bits.
                    assert!(read * 10 <= bytes.len() * 8 * 3 + 10);
                }
            }
        }
    }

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

    /// The best split is at least as short as any single mode, and holds the
    /// data in order.
    #[test]
    fn best_split_is_no_longer_than_one_segment() {
        let length = |segments: &[QrSegment], version| {
            write_message(segments, None, version).unwrap().unwrap().len
        };
        for (text, modes) in [
            ("", vec![]),
            ("7", vec![QrMode::Numeric]),
            ("A7", vec![QrMode::Alphanumeric]),
            ("https://a.b/c", vec![QrMode::Byte]),
            // Seven digits after bytes are worth a segment, two are not.
            ("serial 1234567890", vec![QrMode::Byte, QrMode::Numeric]),
            ("serial 12", vec![QrMode::Byte]),
        ] {
            for version in [1, 10, 27] {
                let best = best_segments(text.as_bytes(), version);
                let data: Vec<u8> = best.iter().flat_map(|s| s.data.clone()).collect();
                assert_eq!(data, text.as_bytes());
                if version == 1 {
                    let got: Vec<QrMode> = best.iter().map(|s| s.mode).collect();
                    assert_eq!(got, modes, "{text}");
                }
                let bytes = [segment(QrMode::Byte, text.as_bytes(), None)];
                assert!(length(&best, version) <= length(&bytes, version));
            }
        }
        // Against every split of short strings over {1, A, a}.
        for n in 0..3usize.pow(6) {
            let text: Vec<u8> = (0..6).map(|i| b"1Aa"[n / 3usize.pow(i) % 3]).collect();
            let text = [text.clone(), text, b"11111".to_vec()].concat();
            let best = length(&best_segments(&text, 1), 1);
            for cut in 0..text.len() {
                let split: usize = [&text[..cut], &text[cut..]]
                    .iter()
                    .map(|part| {
                        [QrMode::Numeric, QrMode::Alphanumeric, QrMode::Byte]
                            .iter()
                            .filter_map(|&m| {
                                let s = [segment(m, part, None)];
                                let stream = write_message(&s, None, 1).ok()??;
                                Some(if part.is_empty() { 0 } else { stream.len })
                            })
                            .min()
                            .unwrap()
                    })
                    .sum();
                assert!(best <= split, "{text:?} at {cut}");
            }
        }
    }

    #[test]
    fn refuses_characters_a_mode_cannot_carry() {
        for (mode, data) in [
            (QrMode::Numeric, &b"12a"[..]),
            (QrMode::Alphanumeric, b"abc"),
            (QrMode::Kanji, b"\x93"),
            (QrMode::Kanji, b"\x93\x7f"),
            (QrMode::Kanji, b"AB"),
        ] {
            assert!(write_message(&[segment(mode, data, None)], None, 1).is_err());
        }
        let far = [segment(QrMode::Byte, b"a", Some(1_000_000))];
        assert!(write_message(&far, None, 1).is_err());
        let mixed = [
            segment(QrMode::Byte, b"a", Some(26)),
            segment(QrMode::Byte, b"b", None),
        ];
        assert!(write_message(&mixed, None, 1).is_err());
        // 256 bytes do not fit the 8-bit count of version 9, but do the
        // 16-bit count of version 10.
        let long = [segment(QrMode::Byte, &[b'a'; 256], None)];
        assert!(write_message(&long, None, 9).unwrap().is_none());
        assert!(write_message(&long, None, 10).unwrap().is_some());
    }
}
