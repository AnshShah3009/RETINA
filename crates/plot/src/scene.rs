//! The shapes of a finished figure, and how they are written as SVG.
//!
//! `export` lays a figure out once into a [`Scene`]. This module writes it as
//! SVG and `raster` draws it into pixels, so both outputs show the same plot.

use crate::colormap::Pixels;
use std::borrow::Cow;
use std::fmt::Write;

/// A screen-space rectangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Rect {
    pub fn right(&self) -> f64 {
        self.x + self.w
    }

    pub fn bottom(&self) -> f64 {
        self.y + self.h
    }

    pub fn center_x(&self) -> f64 {
        self.x + self.w / 2.0
    }

    pub fn center_y(&self) -> f64 {
        self.y + self.h / 2.0
    }
}

/// A CSS colour, as the caller wrote it, and its opacity.
#[derive(Debug, Clone)]
pub(crate) struct Paint {
    pub color: String,
    pub opacity: f64,
}

/// A line style of the figure itself, which SVG gets through its style sheet.
#[derive(Debug)]
pub(crate) struct LineClass {
    pub class: &'static str,
    pub color: [u8; 3],
    pub width: f64,
}

pub(crate) static GRID: LineClass = LineClass {
    class: "grid",
    color: [0xe0; 3],
    width: 0.5,
};
pub(crate) static TICK_X: LineClass = LineClass {
    class: "tick tick-x",
    color: [0x33; 3],
    width: 1.0,
};
pub(crate) static TICK_Y: LineClass = LineClass {
    class: "tick tick-y",
    color: [0x33; 3],
    width: 1.0,
};

#[derive(Debug, Clone)]
pub(crate) enum Stroke {
    Class(&'static LineClass),
    /// A colour and a width; SVG's default width is 1.
    Paint(Paint, Option<f64>),
}

/// A text style, which SVG gets through its style sheet.
#[derive(Debug)]
pub(crate) struct TextClass {
    pub class: &'static str,
    pub size: f64,
    pub bold: bool,
    pub color: [u8; 3],
}

const fn text_class(class: &'static str, size: f64, bold: bool, gray: u8) -> TextClass {
    TextClass {
        class,
        size,
        bold,
        color: [gray; 3],
    }
}

pub(crate) static AXIS: TextClass = text_class("axis", 12.0, false, 0x33);
pub(crate) static TITLE: TextClass = text_class("title", 16.0, true, 0x33);
pub(crate) static PANEL_TITLE: TextClass = text_class("panel-title", 13.0, true, 0x33);
pub(crate) static LABEL: TextClass = text_class("label", 12.0, false, 0x66);
pub(crate) static LEGEND: TextClass = text_class("legend", 11.0, false, 0x33);
pub(crate) static TICK_X_LABEL: TextClass = text_class("tick tick-x", 11.0, false, 0x33);
pub(crate) static TICK_Y_LABEL: TextClass = text_class("tick tick-y", 11.0, false, 0x33);

/// The part all tick labels of an axis share, written once at its end.
pub(crate) static OFFSET_X: TextClass = text_class("offset offset-x", 11.0, false, 0x33);
pub(crate) static OFFSET_Y: TextClass = text_class("offset offset-y", 11.0, false, 0x33);

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Anchor {
    Start,
    Middle,
    End,
}

#[derive(Debug, Clone)]
pub(crate) enum Shape {
    Line {
        from: (f64, f64),
        to: (f64, f64),
        stroke: Stroke,
    },
    Polyline {
        points: Vec<(f64, f64)>,
        paint: Paint,
        width: f64,
    },
    Polygon {
        points: Vec<(f64, f64)>,
        paint: Paint,
    },
    Rect {
        rect: Rect,
        paint: Paint,
    },
    Circle {
        center: (f64, f64),
        radius: f64,
        paint: Paint,
    },
    /// `rotated` text runs upwards, turned about its anchor.
    Text {
        at: (f64, f64),
        style: &'static TextClass,
        anchor: Anchor,
        rotated: bool,
        text: String,
    },
    Image {
        rect: Rect,
        pixels: Pixels,
    },
}

/// Everything a figure draws, in drawing order.
#[derive(Debug)]
pub(crate) struct Scene {
    pub width: f64,
    pub height: f64,
    pub shapes: Vec<Shape>,
}

/// `text` with the characters that mean something to XML and HTML replaced, so
/// that it can be written as element text or inside a double-quoted attribute.
///
/// Every string that comes from the caller has to go through this: a title such
/// as `a < b & c` otherwise makes the file unreadable, and one holding a tag
/// adds it to the document. Characters that XML 1.0 does not allow at all, such
/// as the escape of a terminal colour, become the replacement character.
pub(crate) fn escape_markup(text: &str) -> Cow<'_, str> {
    let forbidden = |c: char| {
        (c < ' ' && !matches!(c, '\t' | '\n' | '\r')) || matches!(c, '\u{fffe}' | '\u{ffff}')
    };
    if !text.contains(|c: char| matches!(c, '&' | '<' | '>' | '"') || forbidden(c)) {
        return text.into();
    }
    text.replace(forbidden, "\u{fffd}")
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .into()
}

fn hex([r, g, b]: [u8; 3]) -> String {
    format!("#{r:02x}{g:02x}{b:02x}")
}

/// `fill="..."` or `stroke="..."`, with an opacity attribute only below full
/// opacity, so the common case stays the bare element.
///
/// The colour is escaped, because it is a free-form string that ends up in an
/// attribute.
fn paint_attrs(property: &str, paint: &Paint) -> String {
    let mut out = format!(r#"{property}="{}""#, escape_markup(&paint.color));
    if paint.opacity < 1.0 {
        let _ = write!(out, r#" opacity="{}""#, paint.opacity.max(0.0));
    }
    out
}

fn points_attr(points: &[(f64, f64)], decimals: usize) -> String {
    let points: Vec<String> = points
        .iter()
        .map(|(x, y)| format!("{x:.decimals$},{y:.decimals$}"))
        .collect();
    points.join(" ")
}

impl Scene {
    pub fn to_svg(&self) -> String {
        let mut svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}">
  <style>
"#,
            self.width, self.height
        );
        // The classes of the two axes share their style, so one rule covers both.
        for style in [
            &AXIS,
            &TITLE,
            &PANEL_TITLE,
            &LABEL,
            &LEGEND,
            &TICK_X_LABEL,
            &OFFSET_X,
        ] {
            let class = style.class.split(' ').next().unwrap_or("");
            let weight = if style.bold {
                " font-weight: bold;"
            } else {
                ""
            };
            let _ = writeln!(
                svg,
                "    text.{class} {{ font-family: Arial, sans-serif; font-size: {}px;{weight} fill: {}; }}",
                style.size,
                hex(style.color)
            );
        }
        for line in [&GRID, &TICK_X] {
            let class = line.class.split(' ').next().unwrap_or("");
            let _ = writeln!(
                svg,
                "    line.{class} {{ stroke: {}; stroke-width: {}; }}",
                hex(line.color),
                line.width
            );
        }
        svg.push_str("  </style>\n");
        for shape in &self.shapes {
            svg.push_str("  ");
            // Writing to a `String` cannot fail.
            let _ = write_shape(&mut svg, shape);
            svg.push('\n');
        }
        svg.push_str("</svg>");
        svg
    }
}

fn write_shape(svg: &mut String, shape: &Shape) -> std::fmt::Result {
    match shape {
        Shape::Line { from, to, stroke } => {
            write!(
                svg,
                r#"<line x1="{}" y1="{}" x2="{}" y2="{}" "#,
                from.0, from.1, to.0, to.1
            )?;
            match stroke {
                Stroke::Class(line) => write!(svg, r#"class="{}"/>"#, line.class),
                Stroke::Paint(paint, None) => write!(svg, "{}/>", paint_attrs("stroke", paint)),
                Stroke::Paint(paint, Some(width)) => {
                    write!(
                        svg,
                        r#"{} stroke-width="{width}"/>"#,
                        paint_attrs("stroke", paint)
                    )
                }
            }
        }
        Shape::Polyline {
            points,
            paint,
            width,
        } => write!(
            svg,
            r#"<polyline points="{}" fill="none" {} stroke-width="{width}"/>"#,
            points_attr(points, 1),
            paint_attrs("stroke", paint)
        ),
        Shape::Polygon { points, paint } => {
            write!(
                svg,
                r#"<polygon points="{}" {}/>"#,
                points_attr(points, 2),
                paint_attrs("fill", paint)
            )
        }
        Shape::Rect { rect, paint } => write!(
            svg,
            r#"<rect x="{}" y="{}" width="{}" height="{}" {}/>"#,
            rect.x,
            rect.y,
            rect.w,
            rect.h,
            paint_attrs("fill", paint)
        ),
        Shape::Circle {
            center,
            radius,
            paint,
        } => write!(
            svg,
            r#"<circle cx="{}" cy="{}" r="{radius}" {}/>"#,
            center.0,
            center.1,
            paint_attrs("fill", paint)
        ),
        Shape::Text {
            at: (x, y),
            style,
            anchor,
            rotated,
            text,
        } => {
            write!(svg, r#"<text x="{x}" y="{y}" class="{}""#, style.class)?;
            match anchor {
                Anchor::Start => {}
                Anchor::Middle => svg.push_str(r#" text-anchor="middle""#),
                Anchor::End => svg.push_str(r#" text-anchor="end""#),
            }
            if *rotated {
                write!(svg, r#" transform="rotate(-90, {x}, {y})""#)?;
            }
            write!(svg, ">{}</text>", escape_markup(text))
        }
        Shape::Image { rect, pixels } => {
            let encoded = crate::raster::encode(
                pixels.width,
                pixels.height,
                png::ColorType::Rgba,
                &pixels.rgba,
            );
            // Only a side beyond 32 bits can fail, and then nothing is drawn.
            let Ok(png) = encoded else { return Ok(()) };
            write!(
                svg,
                r#"<image x="{}" y="{}" width="{}" height="{}" preserveAspectRatio="none" style="image-rendering: pixelated" href="data:image/png;base64,{}"/>"#,
                rect.x,
                rect.y,
                rect.w,
                rect.h,
                base64(&png)
            )
        }
    }
}

/// Standard base64 with padding.
fn base64(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let group =
            chunk.iter().fold(0u32, |n, &b| n << 8 | u32::from(b)) << (8 * (3 - chunk.len()));
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(DIGITS[(group >> (18 - 6 * i)) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The test vectors of RFC 4648.
    #[test]
    fn base64_matches_the_rfc() {
        for (text, encoded) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(base64(text.as_bytes()), encoded);
        }
        assert_eq!(base64(&[0xff, 0xfe, 0x00]), "//4A");
    }
}
