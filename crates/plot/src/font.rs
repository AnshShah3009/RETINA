//! Glyph outlines for raster output.
//!
//! A PNG has to carry its text as pixels, and a library cannot count on fonts
//! being installed. This embeds the outlines of a few hundred characters of
//! DejaVu Sans, the font Matplotlib draws with. `font/generate.py` writes the
//! tables and documents their layout; `font/LICENSE` is the font's licence.

/// Font units per em.
const EM: f64 = 2048.0;

/// Bytes of one table entry: code point, advance, offset.
const ENTRY: usize = 10;

/// An embedded font.
pub(crate) struct Font(&'static [u8]);

pub(crate) static REGULAR: Font = Font(include_bytes!("font/regular.bin"));
pub(crate) static BOLD: Font = Font(include_bytes!("font/bold.bin"));

impl Font {
    fn u16(&self, at: usize) -> u16 {
        u16::from_le_bytes([self.0[at], self.0[at + 1]])
    }

    fn u32(&self, at: usize) -> u32 {
        u32::from(self.u16(at)) | u32::from(self.u16(at + 2)) << 16
    }

    /// Table entry of `c`, or of the replacement character.
    fn entry(&self, c: char) -> usize {
        let find = |code: u32| {
            let (mut lo, mut hi) = (0, self.u16(0) as usize);
            while lo < hi {
                let mid = (lo + hi) / 2;
                match self.u32(2 + mid * ENTRY).cmp(&code) {
                    std::cmp::Ordering::Equal => return Some(2 + mid * ENTRY),
                    std::cmp::Ordering::Less => lo = mid + 1,
                    std::cmp::Ordering::Greater => hi = mid,
                }
            }
            None
        };
        // The generator puts the replacement character last.
        let last = 2 + (self.u16(0) as usize - 1) * ENTRY;
        find(c as u32).unwrap_or(last)
    }

    /// Width of `text` at `size` pixels per em.
    pub(crate) fn width(&self, text: &str, size: f64) -> f64 {
        let units: f64 = text
            .chars()
            .map(|c| f64::from(self.u16(self.entry(c) + 4)))
            .sum();
        units * size / EM
    }

    /// Closed outlines of `text`, starting at the origin of the baseline. `y`
    /// grows downwards, as in an image.
    pub(crate) fn outlines(&self, text: &str, size: f64) -> Vec<Vec<(f64, f64)>> {
        let mut contours = Vec::new();
        let mut pen = 0.0;
        for c in text.chars() {
            let entry = self.entry(c);
            let mut at = 2 + self.u16(0) as usize * ENTRY + self.u32(entry + 6) as usize;
            let count = self.0[at];
            at += 1;
            for _ in 0..count {
                let n = self.u16(at) as usize;
                at += 2;
                let points: Vec<(f64, f64, bool)> = (0..n)
                    .map(|i| {
                        let p = at + i * 5;
                        let x = f64::from(self.u16(p) as i16);
                        let y = f64::from(self.u16(p + 2) as i16);
                        (pen + x * size / EM, -y * size / EM, self.0[p + 4] != 0)
                    })
                    .collect();
                at += n * 5;
                contours.push(flatten(&points, size));
            }
            pen += f64::from(self.u16(entry + 4)) * size / EM;
        }
        contours
    }
}

/// Turn a TrueType contour into a polygon. Off-curve points control quadratic
/// curves, and two of them in a row have an on-curve point halfway between.
fn flatten(points: &[(f64, f64, bool)], size: f64) -> Vec<(f64, f64)> {
    let steps = (size / 6.0).sqrt().ceil().max(2.0) as usize;
    let halfway = |a: (f64, f64), b: (f64, f64)| ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
    let n = points.len();
    let mut out = Vec::with_capacity(n * steps);
    for i in 0..n {
        let (x, y, on) = points[i];
        if on {
            out.push((x, y));
            continue;
        }
        let neighbour = |j: usize| {
            let (nx, ny, on) = points[j % n];
            if on {
                (nx, ny)
            } else {
                halfway((x, y), (nx, ny))
            }
        };
        let (from, to) = (neighbour(i + n - 1), neighbour(i + 1));
        // An on-curve start is already in the list, and the end is added by the
        // next point or curve.
        for step in 0..steps {
            let t = step as f64 / steps as f64;
            if step == 0 && points[(i + n - 1) % n].2 {
                continue;
            }
            let (a, b, c) = ((1.0 - t) * (1.0 - t), 2.0 * t * (1.0 - t), t * t);
            out.push((a * from.0 + b * x + c * to.0, a * from.1 + b * y + c * to.1));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Advances and extents from fontTools for DejaVu Sans 2.35.
    #[test]
    fn metrics_match_the_font() {
        assert_eq!(REGULAR.width("A", EM), 1401.0);
        assert_eq!(REGULAR.width("0", EM), 1303.0);
        assert_eq!(BOLD.width("A", EM), 1585.0);
        assert_eq!(REGULAR.width("", 12.0), 0.0);
        // 'l' is a rectangle from y = 0 to 1556.
        let l = REGULAR.outlines("l", EM);
        assert_eq!(l.len(), 1);
        let ys: Vec<f64> = l[0].iter().map(|p| p.1).collect();
        assert_eq!(ys.iter().cloned().fold(f64::MAX, f64::min), -1556.0);
        assert_eq!(ys.iter().cloned().fold(f64::MIN, f64::max), 0.0);
    }

    #[test]
    fn every_embedded_glyph_decodes() {
        for font in [&REGULAR, &BOLD] {
            for i in 0..font.u16(0) as usize {
                let c = char::from_u32(font.u32(2 + i * ENTRY)).unwrap();
                assert_eq!(font.entry(c), 2 + i * ENTRY);
                let contours = font.outlines(&c.to_string(), 100.0);
                assert_eq!(contours.is_empty(), c.is_whitespace(), "{c:?}");
                for contour in contours {
                    let inside = |v: f64| v.abs() < 300.0;
                    assert!(contour.iter().all(|p| inside(p.0) && inside(p.1)), "{c:?}");
                }
            }
        }
        // A character that is not in the table draws the replacement glyph.
        assert_eq!(
            REGULAR.outlines("漢", 20.0),
            REGULAR.outlines("\u{fffd}", 20.0)
        );
    }
}
