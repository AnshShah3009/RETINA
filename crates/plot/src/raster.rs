//! Draws a [`Scene`](crate::scene::Scene) into pixels and encodes them as PNG.

use crate::PlotError;
use crate::colormap::Pixels;
use crate::font::{BOLD, REGULAR};
use crate::scene::{Anchor, Paint, Rect, Scene, Shape, Stroke};

type Point = (f64, f64);

/// Largest image side and pixel count, so that a mistyped size is an error and
/// not an attempt to allocate it.
const MAX_SIDE: f64 = 32_768.0;
const MAX_PIXELS: f64 = 268_435_456.0;

/// Render `scene` on white at `scale` pixels per figure unit, as PNG bytes.
pub(crate) fn png(scene: &Scene, scale: f64) -> Result<Vec<u8>, PlotError> {
    let (w, h) = (
        (scene.width * scale).round(),
        (scene.height * scale).round(),
    );
    let fits = w >= 1.0 && h >= 1.0 && w <= MAX_SIDE && h <= MAX_SIDE && w * h <= MAX_PIXELS;
    if !fits {
        return Err(PlotError::InvalidData(format!(
            "a {}x{} figure at scale {scale} is not a usable image size",
            scene.width, scene.height
        )));
    }
    let mut canvas = Canvas::new(w as usize, h as usize, scale);
    for shape in &scene.shapes {
        canvas.draw(shape)?;
    }
    encode(
        canvas.width,
        canvas.height,
        png::ColorType::Rgb,
        &canvas.rgb,
    )
}

/// Encode 8-bit pixels as PNG.
pub(crate) fn encode(
    width: usize,
    height: usize,
    color: png::ColorType,
    data: &[u8],
) -> Result<Vec<u8>, PlotError> {
    let failed = |e: png::EncodingError| PlotError::Export(format!("PNG encoding failed: {e}"));
    let side = |n: usize| {
        u32::try_from(n)
            .map_err(|_| PlotError::InvalidData(format!("{n} pixels do not fit in a PNG side")))
    };
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, side(width)?, side(height)?);
    encoder.set_color(color);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(failed)?;
    writer.write_image_data(data).map_err(failed)?;
    writer.finish().map_err(failed)?;
    Ok(out)
}

/// The RGB value of a CSS colour: `#rgb`, `#rrggbb`, `rgb(r, g, b)` or one of
/// the common names.
fn parse_color(text: &str) -> Result<[u8; 3], PlotError> {
    const NAMES: [(&str, u32); 30] = [
        ("black", 0x000000),
        ("white", 0xffffff),
        ("red", 0xff0000),
        ("green", 0x008000),
        ("blue", 0x0000ff),
        ("cyan", 0x00ffff),
        ("aqua", 0x00ffff),
        ("magenta", 0xff00ff),
        ("fuchsia", 0xff00ff),
        ("yellow", 0xffff00),
        ("gray", 0x808080),
        ("grey", 0x808080),
        ("lightgray", 0xd3d3d3),
        ("darkgray", 0xa9a9a9),
        ("silver", 0xc0c0c0),
        ("orange", 0xffa500),
        ("darkorange", 0xff8c00),
        ("purple", 0x800080),
        ("violet", 0xee82ee),
        ("pink", 0xffc0cb),
        ("brown", 0xa52a2a),
        ("maroon", 0x800000),
        ("crimson", 0xdc143c),
        ("navy", 0x000080),
        ("steelblue", 0x4682b4),
        ("skyblue", 0x87ceeb),
        ("teal", 0x008080),
        ("olive", 0x808000),
        ("lime", 0x00ff00),
        ("gold", 0xffd700),
    ];
    let color = text.trim().to_ascii_lowercase();
    let split = |v: u32| [(v >> 16) as u8, (v >> 8) as u8, v as u8];
    let parsed = if let Some(hex) = color.strip_prefix('#') {
        let digits = hex.bytes().all(|b| b.is_ascii_hexdigit());
        match (u32::from_str_radix(hex, 16), hex.len()) {
            (Ok(v), 6) if digits => Some(split(v)),
            (Ok(v), 3) if digits => {
                Some([v >> 8, (v >> 4) & 15, v & 15].map(|nibble| nibble as u8 * 17))
            }
            _ => None,
        }
    } else if let Some(list) = color.strip_prefix("rgb(").and_then(|c| c.strip_suffix(')')) {
        let channels: Option<Vec<u8>> = list.split(',').map(|v| v.trim().parse().ok()).collect();
        channels.and_then(|c| c.try_into().ok())
    } else {
        NAMES
            .iter()
            .find(|(name, _)| *name == color)
            .map(|&(_, v)| split(v))
    };
    parsed.ok_or_else(|| {
        PlotError::InvalidData(format!(
            "colour {text:?} cannot be drawn in a PNG; use #rrggbb, rgb(r, g, b) or a common name"
        ))
    })
}

struct Canvas {
    width: usize,
    height: usize,
    scale: f64,
    rgb: Vec<u8>,
    /// Scratch space of [`Canvas::fill`].
    coverage: Vec<f32>,
}

impl Canvas {
    fn new(width: usize, height: usize, scale: f64) -> Self {
        Self {
            width,
            height,
            scale,
            rgb: vec![255; width * height * 3],
            coverage: Vec::new(),
        }
    }

    fn draw(&mut self, shape: &Shape) -> Result<(), PlotError> {
        match shape {
            Shape::Line { from, to, stroke } => {
                let (color, width, opacity) = match stroke {
                    Stroke::Class(class) => (class.color, class.width, 1.0),
                    Stroke::Paint(paint, width) => (
                        parse_color(&paint.color)?,
                        width.unwrap_or(1.0),
                        paint.opacity,
                    ),
                };
                self.line(*from, *to, width, color, opacity);
            }
            Shape::Polyline {
                points,
                paint,
                width,
            } => {
                let points = thin_out(points, self.scale);
                let outline = stroke_outline(&points, width / 2.0 * self.scale, self.scale);
                self.fill(&outline, parse_color(&paint.color)?, paint.opacity);
            }
            Shape::Polygon { points, paint } => {
                let points = points.iter().map(|p| self.to_pixels(*p)).collect();
                self.fill(&[points], parse_color(&paint.color)?, paint.opacity);
            }
            Shape::Rect { rect, paint } => self.rect(rect, paint)?,
            Shape::Circle {
                center,
                radius,
                paint,
            } => {
                let outline = circle(self.to_pixels(*center), radius * self.scale);
                self.fill(&[outline], parse_color(&paint.color)?, paint.opacity);
            }
            Shape::Text {
                at,
                style,
                anchor,
                rotated,
                text,
            } => {
                let font = if style.bold { &BOLD } else { &REGULAR };
                let shift = match anchor {
                    Anchor::Start => 0.0,
                    Anchor::Middle => 0.5,
                    Anchor::End => 1.0,
                } * font.width(text, style.size);
                let mut contours = font.outlines(text, style.size * self.scale);
                let origin = self.to_pixels(*at);
                for (x, y) in contours.iter_mut().flatten() {
                    let (dx, dy) = (*x - shift * self.scale, *y);
                    // A quarter turn counter-clockwise about the anchor.
                    let (dx, dy) = if *rotated { (dy, -dx) } else { (dx, dy) };
                    (*x, *y) = (origin.0 + dx, origin.1 + dy);
                }
                self.fill(&contours, style.color, 1.0);
            }
            Shape::Image { rect, pixels } => self.image(rect, pixels),
        }
        Ok(())
    }

    fn to_pixels(&self, (x, y): Point) -> Point {
        (x * self.scale, y * self.scale)
    }

    /// A filled rectangle with its sides on whole pixels, so that bars that
    /// touch leave no seam. One that is too thin for that keeps its exact area.
    fn rect(&mut self, r: &Rect, paint: &Paint) -> Result<(), PlotError> {
        let snap = |from: f64, to: f64| {
            let (a, b) = (from.round(), to.round());
            if a == b { (from, to) } else { (a, b) }
        };
        let (left, right) = snap(r.x * self.scale, r.right() * self.scale);
        let (top, bottom) = snap(r.y * self.scale, r.bottom() * self.scale);
        let outline = vec![(left, top), (right, top), (right, bottom), (left, bottom)];
        self.fill(&[outline], parse_color(&paint.color)?, paint.opacity);
        Ok(())
    }

    /// A straight line. Horizontal and vertical ones are moved to whole pixels,
    /// because axes and grid lines would otherwise smear over two.
    fn line(&mut self, from: Point, to: Point, width: f64, color: [u8; 3], opacity: f64) {
        let (mut a, mut b) = (self.to_pixels(from), self.to_pixels(to));
        let mut width = width * self.scale;
        let mut opacity = opacity;
        if a.0 == b.0 || a.1 == b.1 {
            if width < 1.0 {
                opacity *= width;
            }
            width = width.round().max(1.0);
            let snap = |c: f64| (c - width / 2.0).round() + width / 2.0;
            if a.0 == b.0 {
                (a.0, b.0) = (snap(a.0), snap(b.0));
            } else {
                (a.1, b.1) = (snap(a.1), snap(b.1));
            }
        }
        let outline = stroke_outline(&[a, b], width / 2.0, 1.0);
        self.fill(&outline, color, opacity);
    }

    /// Fill closed outlines, given in pixels, with anti-aliasing.
    ///
    /// Each edge adds its signed area to the pixels it crosses, and a running
    /// sum along the row turns that into exact coverage. Overlapping outlines
    /// of the same orientation add up and are clamped, so they count once;
    /// opposite orientations cancel, which is how glyphs have holes.
    fn fill(&mut self, outlines: &[Vec<Point>], color: [u8; 3], opacity: f64) {
        let mut lo = (f64::INFINITY, f64::INFINITY);
        let mut hi = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &(x, y) in outlines.iter().flatten() {
            if !x.is_finite() || !y.is_finite() {
                return;
            }
            lo = (lo.0.min(x), lo.1.min(y));
            hi = (hi.0.max(x), hi.1.max(y));
        }
        // The part of the canvas that is touched. The casts saturate.
        let (x0, y0) = (
            lo.0.floor().max(0.0) as usize,
            lo.1.floor().max(0.0) as usize,
        );
        let x1 = (hi.0.ceil().max(0.0) as usize).min(self.width);
        let y1 = (hi.1.ceil().max(0.0) as usize).min(self.height);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let (w, h) = (x1 - x0, y1 - y0);
        // An edge writes up to one pixel past its last one.
        let stride = w + 2;
        self.coverage.clear();
        self.coverage.resize(stride * h, 0.0);
        for outline in outlines {
            for (i, &b) in outline.iter().enumerate() {
                let a = outline[(i + outline.len() - 1) % outline.len()];
                let local = |p: Point| (p.0 - x0 as f64, p.1 - y0 as f64);
                add_edge(&mut self.coverage, stride, h, local(a), local(b));
            }
        }

        let opacity = opacity.clamp(0.0, 1.0) as f32;
        let color = color.map(f32::from);
        for (row, coverage) in self.coverage.chunks_exact(stride).enumerate() {
            let start = ((y0 + row) * self.width + x0) * 3;
            let mut sum = 0.0f32;
            for (pixel, &c) in self.rgb[start..start + w * 3]
                .chunks_exact_mut(3)
                .zip(coverage)
            {
                sum += c;
                let alpha = sum.abs().min(1.0) * opacity;
                // Rounding noise of the running sum, or nothing at all.
                if alpha < 1e-4 {
                    continue;
                }
                for (dst, src) in pixel.iter_mut().zip(color) {
                    *dst = (f32::from(*dst) + (src - f32::from(*dst)) * alpha).round() as u8;
                }
            }
        }
    }

    /// Draw an image over `rect`: single cells when enlarging, the mean of the
    /// covered cells when shrinking.
    fn image(&mut self, rect: &Rect, image: &Pixels) {
        let (left, top) = self.to_pixels((rect.x, rect.y));
        let (w, h) = self.to_pixels((rect.w, rect.h));
        if !(w > 0.0 && h > 0.0) {
            return;
        }
        let span = |pixel: usize, start: f64, size: f64, cells: usize| {
            let cell = |p: f64| ((p - start) / size * cells as f64).max(0.0) as usize;
            let first = cell(pixel as f64 + 0.5);
            if size >= cells as f64 {
                (first.min(cells - 1), first.min(cells - 1) + 1)
            } else {
                let a = cell(pixel as f64).min(cells - 1);
                (a, cell(pixel as f64 + 1.0).clamp(a + 1, cells))
            }
        };
        let pixels = |start: f64, size: f64, limit: usize| {
            let first = start.round().max(0.0) as usize;
            first..((start + size).round().max(0.0) as usize).min(limit)
        };
        for y in pixels(top, h, self.height) {
            let (r0, r1) = span(y, top, h, image.height);
            for x in pixels(left, w, self.width) {
                let (c0, c1) = span(x, left, w, image.width);
                let mut sum = [0u64; 4];
                for row in r0..r1 {
                    let cells = &image.rgba[(row * image.width + c0) * 4..][..(c1 - c0) * 4];
                    for cell in cells.chunks_exact(4) {
                        let alpha = u64::from(cell[3]);
                        for (s, &v) in sum.iter_mut().zip(&cell[..3]) {
                            *s += u64::from(v) * alpha;
                        }
                        sum[3] += alpha;
                    }
                }
                if sum[3] == 0 {
                    continue;
                }
                let alpha = sum[3] as f64 / (255 * (r1 - r0) * (c1 - c0)) as f64;
                let at = (y * self.width + x) * 3;
                for (dst, s) in self.rgb[at..at + 3].iter_mut().zip(sum) {
                    let src = s as f64 / sum[3] as f64;
                    *dst = (f64::from(*dst) * (1.0 - alpha) + src * alpha).round() as u8;
                }
            }
        }
    }
}

/// Add the signed area to the right of one edge. `y` grows downwards, and each
/// row of `coverage` holds the change from one pixel to the next.
fn add_edge(coverage: &mut [f32], stride: usize, height: usize, a: Point, b: Point) {
    if a.1 == b.1 {
        return;
    }
    let (sign, top, bottom) = if a.1 < b.1 { (1.0, a, b) } else { (-1.0, b, a) };
    let slope = (bottom.0 - top.0) / (bottom.1 - top.1);
    let first = top.1.max(0.0);
    let last = bottom.1.min(height as f64);
    if first >= last {
        return;
    }
    let right = (stride - 2) as f64;
    for row in first as usize..(last.ceil() as usize).min(height) {
        let y0 = first.max(row as f64);
        let y1 = last.min(row as f64 + 1.0);
        let dy = (y1 - y0) * sign;
        let at = |y: f64| (top.0 + (y - top.1) * slope).clamp(0.0, right);
        let (xa, xb) = (at(y0), at(y1));
        let (xl, xr) = (xa.min(xb), xa.max(xb));
        let line = &mut coverage[row * stride..(row + 1) * stride];
        let start = xl as usize;
        if xr <= start as f64 + 1.0 {
            // Within one pixel: a trapezoid.
            let uncovered = (xl + xr) / 2.0 - start as f64;
            line[start] += (dy * (1.0 - uncovered)) as f32;
            line[start + 1] += (dy * uncovered) as f32;
        } else {
            // Across several: `area(x)` is the covered area left of `x` for an
            // edge of unit height, so its differences are per pixel.
            let area = |x: f64| {
                if x <= xl {
                    0.0
                } else if x < xr {
                    (x - xl) * (x - xl) / (2.0 * (xr - xl))
                } else {
                    x - (xl + xr) / 2.0
                }
            };
            let mut before = 0.0;
            for (i, cell) in line.iter_mut().enumerate().skip(start) {
                let covered = area(i as f64 + 1.0) - area(i as f64);
                *cell += (dy * (covered - before)) as f32;
                before = covered;
                if i as f64 >= xr {
                    break;
                }
            }
        }
    }
}

/// A circle as a polygon, fine enough for its size, with the orientation of
/// [`stroke_outline`]'s segments.
fn circle((x, y): Point, radius: f64) -> Vec<Point> {
    let n = ((radius.max(0.0).sqrt() * 16.0).ceil() as usize).clamp(8, 512);
    (0..n)
        .map(|i| {
            let (sin, cos) = (i as f64 / n as f64 * std::f64::consts::TAU).sin_cos();
            (x + radius * cos, y + radius * sin)
        })
        .collect()
}

/// Drop points that cannot change the picture: of consecutive points in the same
/// half pixel column only the first, lowest, highest and last matter. This is
/// the M4 aggregation of Jugel et al., "M4: A Visualization-Oriented Time Series
/// Data Aggregation", VLDB 2014.
fn thin_out(points: &[Point], scale: f64) -> Vec<Point> {
    let column = |p: &Point| (p.0 * scale * 2.0).floor();
    let mut out = Vec::with_capacity(points.len().min(1 << 14));
    for run in points.chunk_by(|a, b| column(a) == column(b)) {
        if run.len() <= 4 {
            out.extend_from_slice(run);
            continue;
        }
        let (mut low, mut high) = (0, 0);
        for (i, p) in run.iter().enumerate() {
            if p.1 < run[low].1 {
                low = i;
            }
            if p.1 > run[high].1 {
                high = i;
            }
        }
        let keep = [0, low.min(high), low.max(high), run.len() - 1];
        out.extend(keep.map(|i| run[i]));
    }
    out
}

/// The outline of a line through `points * scale`: one rectangle per segment
/// and a filled gap at every joint, all with the same orientation.
///
/// Joints are round. A slight bend gets the triangle that is missing instead of
/// a disc, because overlaps add up along the edges and would thicken a curve
/// made of many short segments.
fn stroke_outline(points: &[Point], half_width: f64, scale: f64) -> Vec<Vec<Point>> {
    let mut outline = Vec::with_capacity(points.len() * 2);
    let mut points = points.iter().map(|p| (p.0 * scale, p.1 * scale));
    let Some(mut a) = points.next() else {
        return outline;
    };
    // Offset from the centre line to the edge in the last segment.
    let mut last: Option<Point> = None;
    for b in points {
        let length = (b.0 - a.0).hypot(b.1 - a.1);
        if !(length > 0.0) {
            continue;
        }
        let n = (
            (b.1 - a.1) / length * half_width,
            -(b.0 - a.0) / length * half_width,
        );
        if let Some(m) = last {
            let (dot, cross) = (m.0 * n.0 + m.1 * n.1, m.0 * n.1 - m.1 * n.0);
            if dot < 0.9 * half_width * half_width {
                outline.push(circle(a, half_width));
            } else if cross > 0.0 {
                outline.push(vec![a, (a.0 + m.0, a.1 + m.1), (a.0 + n.0, a.1 + n.1)]);
            } else {
                outline.push(vec![a, (a.0 - n.0, a.1 - n.1), (a.0 - m.0, a.1 - m.1)]);
            }
        }
        outline.push(vec![
            (a.0 + n.0, a.1 + n.1),
            (b.0 + n.0, b.1 + n.1),
            (b.0 - n.0, b.1 - n.1),
            (a.0 - n.0, a.1 - n.1),
        ]);
        (a, last) = (b, Some(n));
    }
    outline
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Darkness of a canvas filled with black, which is the covered area.
    fn area(canvas: &Canvas) -> f64 {
        canvas
            .rgb
            .chunks_exact(3)
            .map(|p| f64::from(255 - p[0]) / 255.0)
            .sum()
    }

    fn filled(outlines: &[Vec<Point>]) -> Canvas {
        let mut canvas = Canvas::new(40, 30, 1.0);
        canvas.fill(outlines, [0; 3], 1.0);
        canvas
    }

    #[test]
    fn coverage_is_the_exact_area() {
        let triangle: Vec<Point> = vec![(3.25, 2.5), (30.75, 9.125), (11.0, 27.6)];
        let exact = {
            let [a, b, c] = [triangle[0], triangle[1], triangle[2]];
            ((b.0 - a.0) * (c.1 - a.1) - (c.0 - a.0) * (b.1 - a.1)).abs() / 2.0
        };
        let reversed: Vec<Point> = triangle.iter().rev().copied().collect();
        // Rounding to bytes leaves at most half a step per edge pixel.
        assert!((area(&filled(&[triangle])) - exact).abs() < 0.2);
        assert!((area(&filled(&[reversed])) - exact).abs() < 0.2);
        let disc = filled(&[circle((20.0, 15.0), 10.0)]);
        assert!((area(&disc) - std::f64::consts::PI * 100.0).abs() < 1.0);
    }

    #[test]
    fn a_line_of_many_points_is_as_thick_as_one_of_two() {
        let ends = [(5.0, 6.3), (35.0, 21.7)];
        let whole = area(&filled(&stroke_outline(&ends, 1.0, 1.0)));
        assert!((whole - 2.0 * 30f64.hypot(15.4)).abs() < 0.3, "{whole}");
        let at = |i: usize| {
            let t = i as f64 / 300.0;
            // Every point is there twice, and the line bends a little.
            (5.0 + 30.0 * t, 6.3 + 15.4 * t + 0.2 * (t * 40.0).sin())
        };
        let points: Vec<Point> = (0..=300).flat_map(|i| [at(i), at(i)]).collect();
        let split = area(&filled(&stroke_outline(&points, 1.0, 1.0)));
        let length: f64 = points
            .windows(2)
            .map(|p| (p[1].0 - p[0].0).hypot(p[1].1 - p[0].1))
            .sum();
        assert!(
            (split / (2.0 * length) - 1.0).abs() < 0.03,
            "{split} for length {length}"
        );
        // A sharp corner is rounded: two arms plus three quarters of a disc.
        let corner = [(5.0, 25.0), (25.0, 25.0), (25.0, 5.0)];
        let area = area(&filled(&stroke_outline(&corner, 3.0, 1.0)));
        assert!(
            (area - (231.0 + 9.0 * std::f64::consts::PI / 4.0)).abs() < 0.3,
            "{area}"
        );
    }

    #[test]
    fn thinning_keeps_the_ends_and_extremes_of_each_column() {
        let points: Vec<Point> = (0..1000)
            .map(|i| (f64::from(i) * 1e-3, f64::from(i * 7919 % 1000)))
            .collect();
        let thin = thin_out(&points, 1.0);
        assert_eq!(thin.len(), 8);
        assert_eq!((thin[0], thin[7]), (points[0], points[999]));
        for (half, kept) in points.chunks(500).zip(thin.chunks(4)) {
            let range = |p: &[Point]| {
                p.iter()
                    .fold((f64::MAX, f64::MIN), |r, p| (r.0.min(p.1), r.1.max(p.1)))
            };
            assert_eq!(range(half), range(kept));
        }
        // Points that are apart all stay.
        assert_eq!(thin_out(&points, 1e4), points);
        assert!(thin_out(&[], 1.0).is_empty());
    }

    #[test]
    fn overlaps_count_once_and_holes_stay_open() {
        let square = |lo: f64, hi: f64| vec![(lo, lo), (hi, lo), (hi, hi), (lo, hi)];
        assert_eq!(
            area(&filled(&[square(5.0, 15.0), square(10.0, 20.0)])),
            175.0
        );
        let mut hole = square(8.0, 12.0);
        hole.reverse();
        assert_eq!(area(&filled(&[square(5.0, 15.0), hole])), 84.0);
    }

    #[test]
    fn shapes_past_the_canvas_are_clipped() {
        let all = vec![(-1e6, -1e6), (1e6, -1e6), (1e6, 1e6), (-1e6, 1e6)];
        assert_eq!(area(&filled(&[all])), 1200.0);
        let left = vec![(-5.0, 3.0), (2.0, 3.0), (2.0, 5.0), (-5.0, 5.0)];
        assert_eq!(area(&filled(&[left])), 4.0);
        assert_eq!(
            area(&filled(&[vec![(50.0, 5.0), (60.0, 5.0), (60.0, 9.0)]])),
            0.0
        );
        assert_eq!(
            area(&filled(&[vec![(f64::NAN, 5.0), (6.0, 5.0), (6.0, 9.0)]])),
            0.0
        );
        assert_eq!(area(&filled(&[])), 0.0);
    }

    #[test]
    fn colours_parse_as_in_css() {
        for (text, rgb) in [
            ("#1f77b4", [31, 119, 180]),
            ("#FA3", [255, 170, 51]),
            ("rgb(1, 2,3)", [1, 2, 3]),
            (" Orange ", [255, 165, 0]),
        ] {
            assert_eq!(parse_color(text).unwrap(), rgb, "{text}");
        }
        for text in [
            "",
            "#12",
            "#+12345",
            "#éa",
            "rgb(1,2)",
            "rgb(1,2,300)",
            "nope",
            "url(x)",
        ] {
            assert!(parse_color(text).is_err(), "{text}");
        }
    }
}
