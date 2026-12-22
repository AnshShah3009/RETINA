//! Writing QR codes.

use super::data::{BitWriter, best_segments, write_message};
use super::symbol::{self, BlockLayout};
use super::{QrErrorCorrection, QrSegment, QrStructuredAppend, reed_solomon};
use cv_core::{CpuTensor, Error, Result, TensorShape};

/// Writes QR codes, like OpenCV's `QRCodeEncoder`.
///
/// ```
/// use cv_objdetect::qr::{QrEncoder, QrErrorCorrection, decode_qr_modules};
///
/// let encoder = QrEncoder {
///     error_correction: QrErrorCorrection::M,
///     ..Default::default()
/// };
/// let symbol = encoder.encode(b"https://example.org").unwrap();
/// assert_eq!((symbol.version(), symbol.side()), (2, 25));
/// let code = decode_qr_modules(symbol.modules()).unwrap();
/// assert_eq!(code.text().unwrap(), "https://example.org");
///
/// // For printing: 8 pixels per module, a quiet zone of 4 modules.
/// let image = symbol.draw(8, 4).unwrap();
/// assert_eq!(image.shape.width, (25 + 2 * 4) * 8);
/// ```
#[derive(Debug, Clone, Default)]
pub struct QrEncoder {
    /// Error-correction level, [`QrErrorCorrection::L`] by default.
    pub error_correction: QrErrorCorrection,
    /// Version to use, 1 to 40; `None` for the smallest one that fits.
    pub version: Option<u8>,
    /// Data mask pattern, 0 to 7; `None` for the one the standard's penalty
    /// rules prefer.
    pub mask: Option<u8>,
}

/// A QR code as modules, without quiet zone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QrSymbol {
    version: usize,
    mask: u8,
    modules: Vec<bool>,
}

impl QrSymbol {
    /// Version, 1 to 40.
    pub fn version(&self) -> u8 {
        self.version as u8
    }

    /// Data mask pattern, 0 to 7.
    pub fn mask(&self) -> u8 {
        self.mask
    }

    /// Modules per side.
    pub fn side(&self) -> usize {
        symbol::side(self.version)
    }

    /// The modules, row-major, `true` for dark.
    pub fn modules(&self) -> &[bool] {
        &self.modules
    }

    /// The symbol as a `(1, H, W)` image, 0 for dark and 255 for light:
    /// `module` pixels per module inside a white frame of `quiet_zone`
    /// modules. The standard asks for a quiet zone of 4.
    pub fn draw(&self, module: usize, quiet_zone: usize) -> Result<CpuTensor<u8>> {
        let side = self.side();
        let size = quiet_zone
            .checked_mul(2)
            .and_then(|q| q.checked_add(side))
            .and_then(|cells| cells.checked_mul(module))
            .filter(|&size| size > 0 && size <= 1 << 15)
            .ok_or_else(|| {
                Error::InvalidInput("QR code image: size must be 1 to 32768 pixels".into())
            })?;
        let mut image = vec![255u8; size * size];
        for (y, row) in self.modules.chunks(side).enumerate() {
            let top = (y + quiet_zone) * module;
            let line = &mut image[top * size..(top + 1) * size];
            for (x, _) in row.iter().enumerate().filter(|(_, dark)| **dark) {
                let left = (x + quiet_zone) * module;
                line[left..left + module].fill(0);
            }
            for copy in 1..module {
                image.copy_within(top * size..(top + 1) * size, (top + copy) * size);
            }
        }
        CpuTensor::from_vec(image, TensorShape::new(1, size, size))
    }
}

impl QrEncoder {
    /// Writes `data`, split into numeric, alphanumeric and byte segments so
    /// that the message is shortest.
    ///
    /// Non-ASCII text goes in as its UTF-8 bytes, without a declaration of
    /// the character set, as OpenCV's automatic mode does. Fails when the
    /// data do not fit.
    pub fn encode(&self, data: &[u8]) -> Result<QrSymbol> {
        self.encode_part(data, None)
    }

    /// Writes the given segments as they are, for a mode or character set of
    /// the caller's choice.
    ///
    /// ```
    /// use cv_objdetect::qr::{QrEncoder, QrMode, QrSegment};
    ///
    /// let utf8 = QrSegment {
    ///     mode: QrMode::Byte,
    ///     data: "naïve".into(),
    ///     eci: Some(26),
    /// };
    /// assert_eq!(QrEncoder::default().encode_segments(&[utf8]).unwrap().version(), 1);
    /// ```
    pub fn encode_segments(&self, segments: &[QrSegment]) -> Result<QrSymbol> {
        self.write(None, |_| segments.to_vec())
    }

    /// Splits `data` over `symbols` QR codes (2 to 16) that readers put
    /// together again: OpenCV's `encodeStructuredAppend`.
    pub fn encode_structured_append(&self, data: &[u8], symbols: usize) -> Result<Vec<QrSymbol>> {
        if !(2..=16).contains(&symbols) || data.len() < symbols {
            return Err(Error::InvalidInput(
                "structured append needs 2 to 16 symbols and a byte for each".into(),
            ));
        }
        let parity = data.iter().fold(0, |p, b| p ^ b);
        (0..symbols)
            .map(|i| {
                let part = &data[data.len() * i / symbols..data.len() * (i + 1) / symbols];
                let place = QrStructuredAppend {
                    index: i as u8,
                    count: symbols as u8,
                    parity,
                };
                self.encode_part(part, Some(place))
            })
            .collect()
    }

    fn encode_part(&self, data: &[u8], place: Option<QrStructuredAppend>) -> Result<QrSymbol> {
        // Longer than any symbol holds (7089 digits); spares the search.
        if data.len() > 7089 {
            return Err(self.too_long());
        }
        self.write(place, |version| best_segments(data, version))
    }

    fn too_long(&self) -> Error {
        let size = match self.version {
            Some(v) => format!("version {v}"),
            None => "a QR code".into(),
        };
        Error::InvalidInput(format!(
            "data do not fit {size} at level {:?}",
            self.error_correction
        ))
    }

    /// Writes the segments, which may depend on the version, into the
    /// smallest version that holds them.
    fn write(
        &self,
        place: Option<QrStructuredAppend>,
        segments: impl Fn(usize) -> Vec<QrSegment>,
    ) -> Result<QrSymbol> {
        if self.version.is_some_and(|v| !(1..=40).contains(&v)) {
            return Err(Error::InvalidInput("QR code versions are 1 to 40".into()));
        }
        if self.mask.is_some_and(|m| m > 7) {
            return Err(Error::InvalidInput("QR code masks are 0 to 7".into()));
        }
        // The stream only changes where the count fields grow.
        for group in [1..=9, 10..=26, 27..=40] {
            let versions: Vec<usize> = group
                .filter(|&v| self.version.is_none_or(|only| usize::from(only) == v))
                .collect();
            let Some(&first) = versions.first() else {
                continue;
            };
            let Some(stream) = write_message(&segments(first), place, first)? else {
                continue;
            };
            for version in versions {
                let layout = BlockLayout::new(version, self.error_correction);
                let mut stream = stream.clone();
                if stream.finish(layout.data_codewords()) {
                    return Ok(self.lay_out(version, layout, stream));
                }
            }
        }
        Err(self.too_long())
    }

    /// The symbol of a complete data stream.
    fn lay_out(&self, version: usize, layout: BlockLayout, stream: BitWriter) -> QrSymbol {
        let codewords = interleave(&stream.bytes, layout);
        let side = symbol::side(version);
        let mut modules = function_patterns(version);
        let places = symbol::data_modules(version);
        for (i, &(x, y)) in places.iter().enumerate() {
            // Remainder bits after the last codeword are 0.
            modules[y * side + x] = codewords
                .get(i / 8)
                .is_some_and(|byte| byte >> (7 - i % 8) & 1 != 0);
        }
        let with_mask = |mask: u8| {
            let mut modules = modules.clone();
            for &(x, y) in &places {
                modules[y * side + x] ^= symbol::masked(mask, x, y);
            }
            let bits = symbol::format_bits(self.error_correction, mask);
            for i in 0..15 {
                for (x, y) in symbol::format_modules(side, i) {
                    modules[y * side + x] = bits >> i & 1 != 0;
                }
            }
            QrSymbol {
                version,
                mask,
                modules,
            }
        };
        match self.mask {
            Some(mask) => with_mask(mask),
            None => (1..8).map(with_mask).fold(with_mask(0), |best, next| {
                if penalty(&next.modules, side) < penalty(&best.modules, side) {
                    next
                } else {
                    best
                }
            }),
        }
    }
}

/// Data and error-correction codewords in the order they are placed.
fn interleave(data: &[u8], layout: BlockLayout) -> Vec<u8> {
    let mut blocks = Vec::with_capacity(layout.blocks);
    let mut rest = data;
    for b in 0..layout.blocks {
        let (block, tail) = rest.split_at(layout.data_len(b));
        blocks.push((block, reed_solomon::check_codewords(block, layout.check)));
        rest = tail;
    }
    let data = (0..=layout.short_data).flat_map(|i| blocks.iter().filter_map(move |b| b.0.get(i)));
    let check = (0..layout.check).flat_map(|i| blocks.iter().map(move |b| &b.1[i]));
    data.chain(check).copied().collect()
}

/// Finder, timing and alignment patterns and version information; every other
/// module light, but for the one next to the format information that is always
/// dark.
fn function_patterns(version: usize) -> Vec<bool> {
    let side = symbol::side(version);
    let mut modules = vec![false; side * side];
    for i in (8..side - 8).step_by(2) {
        modules[6 * side + i] = true;
        modules[i * side + 6] = true;
    }
    // Dark at every odd or centre distance `ring` from a pattern's centre
    // (largest of the x and y distances).
    let mut pattern = |cx: usize, cy: usize, radius: usize, dark: fn(usize) -> bool| {
        for y in cy - radius..=cy + radius {
            for x in cx - radius..=cx + radius {
                modules[y * side + x] = dark(x.abs_diff(cx).max(y.abs_diff(cy)));
            }
        }
    };
    for (x, y) in [(3, 3), (side - 4, 3), (3, side - 4)] {
        pattern(x, y, 3, |ring| ring != 2);
    }
    for (x, y) in symbol::alignment_centers(version) {
        pattern(x, y, 2, |ring| ring != 1);
    }
    modules[(side - 8) * side + 8] = true;
    if version >= 7 {
        let bits = symbol::version_bits(version);
        for i in 0..18 {
            for (x, y) in symbol::version_modules(side, i) {
                modules[y * side + x] = bits >> i & 1 != 0;
            }
        }
    }
    modules
}

/// The standard's penalty of a masked symbol: runs of one colour, 2x2 blocks
/// of one colour, patterns like a finder's, and an uneven share of dark.
fn penalty(modules: &[bool], side: usize) -> usize {
    const FINDER_LIKE: [u32; 2] = [0b101_1101_0000, 0b000_0101_1101];
    let mut total = 0;
    for line in 0..2 * side {
        let at = |i: usize| match line.checked_sub(side) {
            None => modules[line * side + i],
            Some(column) => modules[i * side + column],
        };
        let mut run = 0;
        let mut colour = false;
        let mut last11 = 0u32;
        for i in 0..side {
            let dark = at(i);
            if i > 0 && dark == colour {
                run += 1;
            } else {
                run = 1;
                colour = dark;
            }
            total += match run {
                5 => 3,
                6.. => 1,
                _ => 0,
            };
            last11 = (last11 << 1 | u32::from(dark)) & 0x7ff;
            if i >= 10 && FINDER_LIKE.contains(&last11) {
                total += 40;
            }
        }
    }
    for rows in modules.chunks(side).collect::<Vec<_>>().windows(2) {
        for (above, below) in rows[0].windows(2).zip(rows[1].windows(2)) {
            if above[0] == above[1] && above[0] == below[0] && above[0] == below[1] {
                total += 3;
            }
        }
    }
    let dark = modules.iter().filter(|m| **m).count();
    // Steps of 5 % away from one half.
    total + 10 * ((20 * dark).abs_diff(10 * side * side) / (side * side))
}
