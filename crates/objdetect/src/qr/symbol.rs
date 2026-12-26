//! The fixed structure of a QR symbol (ISO/IEC 18004): sizes, block layout,
//! function patterns, masks, and format and version information.

use super::QrErrorCorrection;

/// Error-correction codewords per block, by level (L, M, Q, H) and version.
#[rustfmt::skip]
const CHECK_PER_BLOCK: [[u8; 40]; 4] = [
    [7, 10, 15, 20, 26, 18, 20, 24, 30, 18, 20, 24, 26, 30, 22, 24, 28, 30, 28, 28,
     28, 28, 30, 30, 26, 28, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
    [10, 16, 26, 18, 24, 16, 18, 22, 22, 26, 30, 22, 22, 24, 24, 28, 28, 26, 26, 26,
     26, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28],
    [13, 22, 18, 26, 18, 24, 18, 22, 20, 24, 28, 26, 24, 20, 30, 24, 28, 28, 26, 30,
     28, 30, 30, 30, 30, 28, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
    [17, 28, 22, 16, 22, 28, 26, 26, 24, 28, 24, 28, 22, 24, 24, 30, 28, 28, 26, 28,
     30, 24, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
];

/// Blocks, by level (L, M, Q, H) and version.
#[rustfmt::skip]
const BLOCKS: [[u8; 40]; 4] = [
    [1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 4, 6, 6, 6, 6, 7, 8,
     8, 9, 9, 10, 12, 12, 12, 13, 14, 15, 16, 17, 18, 19, 19, 20, 21, 22, 24, 25],
    [1, 1, 1, 2, 2, 4, 4, 4, 5, 5, 5, 8, 9, 9, 10, 10, 11, 13, 14, 16,
     17, 17, 18, 20, 21, 23, 25, 26, 28, 29, 31, 33, 35, 37, 38, 40, 43, 45, 47, 49],
    [1, 1, 2, 2, 4, 4, 6, 6, 8, 8, 8, 10, 12, 16, 12, 17, 16, 18, 21, 20,
     23, 23, 25, 27, 29, 34, 34, 35, 38, 40, 43, 45, 48, 51, 53, 56, 59, 62, 65, 68],
    [1, 1, 2, 4, 4, 4, 5, 6, 8, 8, 11, 11, 16, 16, 18, 16, 19, 21, 25, 25,
     25, 34, 30, 32, 35, 37, 40, 42, 45, 48, 51, 54, 57, 60, 63, 66, 70, 74, 77, 81],
];

/// How a symbol's codewords are cut into Reed-Solomon blocks. The first
/// `blocks - long_blocks` blocks hold `short_data` data codewords, the others
/// one more; all hold `check` error-correction codewords.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BlockLayout {
    pub(super) blocks: usize,
    pub(super) long_blocks: usize,
    pub(super) short_data: usize,
    pub(super) check: usize,
}

impl BlockLayout {
    pub(super) fn new(version: usize, level: QrErrorCorrection) -> Self {
        let blocks = usize::from(BLOCKS[level as usize][version - 1]);
        let check = usize::from(CHECK_PER_BLOCK[level as usize][version - 1]);
        let codewords = codeword_count(version);
        Self {
            blocks,
            long_blocks: codewords % blocks,
            short_data: codewords / blocks - check,
            check,
        }
    }

    /// Data codewords of block `b`.
    pub(super) fn data_len(&self, b: usize) -> usize {
        self.short_data + usize::from(b >= self.blocks - self.long_blocks)
    }

    /// Data codewords of the symbol.
    pub(super) fn data_codewords(&self) -> usize {
        self.short_data * self.blocks + self.long_blocks
    }
}

/// Modules per side of a version (1 to 40).
pub(super) fn side(version: usize) -> usize {
    17 + 4 * version
}

/// The version with `side` modules per side.
pub(super) fn version_of_side(side: usize) -> Option<usize> {
    (21..=177)
        .contains(&side)
        .then(|| side - 17)
        .filter(|s| s.is_multiple_of(4))
        .map(|s| s / 4)
}

/// Codewords of a version, data and error correction.
pub(super) fn codeword_count(version: usize) -> usize {
    let n = alignment_count(version);
    // Everything outside the finder patterns (8x8 with separator), timing
    // patterns and format information, minus the alignment patterns (two rows
    // of them share 5 modules each with the timing patterns) and version
    // information.
    let mut modules = (16 * version + 128) * version + 64;
    if n > 0 {
        modules -= (25 * n - 10) * n - 55;
    }
    if version >= 7 {
        modules -= 36;
    }
    modules / 8
}

/// Alignment patterns along one side, those that would cover a finder pattern
/// included.
fn alignment_count(version: usize) -> usize {
    if version == 1 { 0 } else { version / 7 + 2 }
}

/// Rows (and columns) of the alignment pattern centres.
pub(super) fn alignment_positions(version: usize) -> Vec<usize> {
    let n = alignment_count(version);
    if n == 0 {
        return Vec::new();
    }
    // Evenly spaced from the last one back, by an even step; what is left
    // over goes between the first two.
    let step = (version * 8 + n * 3 + 5) / (n * 4 - 4) * 2;
    let last = side(version) - 7;
    let mut positions = vec![6];
    positions.extend((0..n - 1).rev().map(|i| last - i * step));
    positions
}

/// Centres `(x, y)` of the alignment patterns.
pub(super) fn alignment_centers(version: usize) -> Vec<(usize, usize)> {
    let p = alignment_positions(version);
    let last = side(version).saturating_sub(7);
    p.iter()
        .flat_map(|&y| p.iter().map(move |&x| (x, y)))
        .filter(|&c| c != (6, 6) && c != (6, last) && c != (last, 6))
        .collect()
}

/// Which modules are not data: finder, timing and alignment patterns, format
/// and version information. Row-major.
pub(super) fn function_modules(version: usize) -> Vec<bool> {
    let n = side(version);
    let mut f = vec![false; n * n];
    let mut fill = |x0: usize, y0: usize, w: usize, h: usize| {
        for y in y0..y0 + h {
            f[y * n + x0..y * n + x0 + w].fill(true);
        }
    };
    fill(0, 0, 9, 9);
    fill(n - 8, 0, 8, 9);
    fill(0, n - 8, 9, 8);
    fill(6, 0, 1, n);
    fill(0, 6, n, 1);
    for (x, y) in alignment_centers(version) {
        fill(x - 2, y - 2, 5, 5);
    }
    if version >= 7 {
        fill(n - 11, 0, 3, 6);
        fill(0, n - 11, 6, 3);
    }
    f
}

/// Data modules `(x, y)` in the order codeword bits are placed: two-module
/// columns from the right, alternately upwards and downwards.
pub(super) fn data_modules(version: usize) -> Vec<(usize, usize)> {
    let n = side(version);
    let function = function_modules(version);
    let mut out = Vec::with_capacity(codeword_count(version) * 8 + 7);
    let mut upwards = true;
    let mut right = n - 1;
    loop {
        for i in 0..n {
            let y = if upwards { n - 1 - i } else { i };
            for x in [right, right - 1] {
                if !function[y * n + x] {
                    out.push((x, y));
                }
            }
        }
        upwards = !upwards;
        // The vertical timing pattern (column 6) is skipped.
        right = match right {
            8 => 5,
            1 => break,
            r => r - 2,
        };
    }
    out
}

/// Whether data mask `mask` inverts module `(x, y)`.
pub(super) fn masked(mask: u8, x: usize, y: usize) -> bool {
    let value = match mask {
        0 => (x + y) % 2,
        1 => y % 2,
        2 => x % 3,
        3 => (x + y) % 3,
        4 => (x / 3 + y / 2) % 2,
        5 => x * y % 2 + x * y % 3,
        6 => (x * y % 2 + x * y % 3) % 2,
        _ => ((x + y) % 2 + x * y % 3) % 2,
    };
    value == 0
}

/// `value` followed by the remainder of its division by the binary
/// polynomial `generator` of degree `degree`.
const fn with_remainder(value: u32, generator: u32, degree: u32) -> u32 {
    let mut r = value << degree;
    let mut bit = 31;
    while bit >= degree {
        if r >> bit & 1 != 0 {
            r ^= generator << (bit - degree);
        }
        bit -= 1;
    }
    value << degree | r
}

/// Level bits of the format information.
fn level_bits(level: QrErrorCorrection) -> u32 {
    match level {
        QrErrorCorrection::L => 1,
        QrErrorCorrection::M => 0,
        QrErrorCorrection::Q => 3,
        QrErrorCorrection::H => 2,
    }
}

/// The 15 format information bits.
pub(super) fn format_bits(level: QrErrorCorrection, mask: u8) -> u32 {
    with_remainder(level_bits(level) << 3 | u32::from(mask), 0x537, 10) ^ 0x5412
}

/// The 18 version information bits of versions 7 to 40.
pub(super) fn version_bits(version: usize) -> u32 {
    with_remainder(version as u32, 0x1f25, 12)
}

/// The level and mask whose format information is closest to `bits`, and the
/// number of wrong bits. The code corrects 3.
pub(super) fn read_format(bits: u32) -> (QrErrorCorrection, u8, u32) {
    let mut best = (QrErrorCorrection::L, 0, u32::MAX);
    for level in QrErrorCorrection::ALL {
        for mask in 0..8 {
            let wrong = (format_bits(level, mask) ^ bits).count_ones();
            if wrong < best.2 {
                best = (level, mask, wrong);
            }
        }
    }
    best
}

/// The version whose version information is within 3 wrong bits of `bits`.
pub(super) fn read_version(bits: u32) -> Option<usize> {
    (7..=40).find(|&v| (version_bits(v) ^ bits).count_ones() <= 3)
}

/// Module `(x, y)` of format information bit `i` (0 = least significant) in
/// its copies around the top-left finder pattern, and next to the other two.
pub(super) fn format_modules(side: usize, i: usize) -> [(usize, usize); 2] {
    let near = match i {
        0..=5 => (8, i),
        6 => (8, 7),
        7 => (8, 8),
        8 => (7, 8),
        _ => (14 - i, 8),
    };
    let far = if i < 8 {
        (side - 1 - i, 8)
    } else {
        (8, side - 15 + i)
    };
    [near, far]
}

/// Module `(x, y)` of version information bit `i` (0 = least significant) in
/// its copies next to the top-right and bottom-left finder patterns.
pub(super) fn version_modules(side: usize, i: usize) -> [(usize, usize); 2] {
    let (a, b) = (side - 11 + i % 3, i / 3);
    [(a, b), (b, a)]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Codeword counts and alignment positions printed in the standard
    /// (tables 1 and E.1).
    #[test]
    fn sizes_of_the_standard() {
        for (version, codewords) in [
            (1, 26),
            (2, 44),
            (6, 172),
            (7, 196),
            (14, 581),
            (21, 1156),
            (32, 2465),
            (40, 3706),
        ] {
            assert_eq!(codeword_count(version), codewords, "version {version}");
        }
        assert!(alignment_positions(1).is_empty());
        assert_eq!(alignment_positions(2), [6, 18]);
        assert_eq!(alignment_positions(7), [6, 22, 38]);
        // OpenCV 5.1's table (qrcode_encoder_table.inl.hpp) ends in 92 here.
        assert_eq!(alignment_positions(21), [6, 28, 50, 72, 94]);
        assert_eq!(alignment_positions(32), [6, 34, 60, 86, 112, 138]);
        assert_eq!(alignment_positions(39), [6, 26, 54, 82, 110, 138, 166]);
        assert_eq!(version_of_side(20), None);
        assert_eq!(version_of_side(23), None);
        assert_eq!(version_of_side(181), None);
    }

    /// The data modules hold the codewords and at most 7 remainder bits, each
    /// module once, in every version; the blocks hold all codewords.
    #[test]
    fn codewords_fill_the_data_modules() {
        for version in 1..=40 {
            assert_eq!(version_of_side(side(version)), Some(version));
            let modules = data_modules(version);
            let n = side(version);
            let mut seen = function_modules(version);
            for &(x, y) in &modules {
                assert!(!seen[y * n + x]);
                seen[y * n + x] = true;
            }
            assert!(seen.iter().all(|&s| s));
            assert_eq!(modules.len() / 8, codeword_count(version));
            for level in QrErrorCorrection::ALL {
                let layout = BlockLayout::new(version, level);
                let total: usize = (0..layout.blocks)
                    .map(|b| layout.data_len(b) + layout.check)
                    .sum();
                assert_eq!(total, codeword_count(version));
            }
        }
        let layout = BlockLayout::new(40, QrErrorCorrection::H);
        assert_eq!(layout.data_codewords(), 1276);
    }

    /// The standard's examples: level M with mask 5 (annex C), version 7
    /// (annex D); all codes are 5 (format 7) or more bits apart.
    #[test]
    fn format_and_version_information() {
        assert_eq!(format_bits(QrErrorCorrection::M, 5), 0b100_0000_1100_1110);
        assert_eq!(version_bits(7), 0b00_0111_1100_1001_0100);
        for level in QrErrorCorrection::ALL {
            for mask in 0..8 {
                let bits = format_bits(level, mask) ^ 0b010_0000_1000_0001;
                assert_eq!(read_format(bits), (level, mask, 3));
            }
        }
        for version in 7..=40 {
            let bits = version_bits(version) ^ 0b10_0000_0100_0000_0001;
            assert_eq!(read_version(bits), Some(version));
        }
        assert_eq!(read_version(0), None);
    }
}
