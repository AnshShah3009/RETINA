//! Export plots to various formats
//!
//! The renderer draws *panels*: one subplot fills the figure, and a figure
//! whose `Figure::subplot` grid holds several subplots lays them out in that
//! grid, each with its own data range, grid, axis box and labels. Every panel
//! is scaled to its own data, so a panel holding values in `0..1` next to one
//! holding `0..2000` fills its own cell in both cases.

use crate::chart::{Figure, PlotType, Series, SubPlot};
use crate::colormap::Heatmap;
use crate::scene::{
    AXIS, Anchor, GRID, LABEL, LEGEND, LineClass, OFFSET_X, OFFSET_Y, PANEL_TITLE, Paint, Rect,
    Scene, Shape, Stroke, TICK_X, TICK_X_LABEL, TICK_Y, TICK_Y_LABEL, TITLE, TextClass,
};
use crate::style::COLORS;
use std::fs::File;
use std::io::Write;

pub(crate) use crate::scene::escape_markup;

/// Outer margin of the figure, in pixels.
const MARGIN_LEFT: f64 = 60.0;
const MARGIN_RIGHT: f64 = 30.0;
const MARGIN_TOP: f64 = 50.0;
const MARGIN_BOTTOM: f64 = 50.0;

/// Insets inside one cell of a multi-panel grid, leaving room for that panel's
/// own title and axis labels.
const CELL_LEFT: f64 = 45.0;
const CELL_RIGHT: f64 = 20.0;
const CELL_TOP: f64 = 28.0;
const CELL_BOTTOM: f64 = 38.0;

/// Share of a heatmap's panel that its colorbar takes, and the width of the bar
/// and of the gap before it within the panel. The rest holds the labels.
const COLORBAR_SHARE: f64 = 0.15;
const COLORBAR_WIDTH: f64 = 0.04;
const COLORBAR_GAP: f64 = 0.03;

/// Half the length of an error bar's end cap, in pixels.
const CAP: f64 = 3.0;

/// Matplotlib's default `bar` width, in data units.
const BAR_WIDTH: f64 = 0.8;

/// Ticks an axis aims for.
const TICKS: usize = 5;

/// The longest tick label that fits left of the y axis.
const MAX_LABEL: usize = 8;

/// Whether a range of length `span`, whose largest magnitude is `largest`, is
/// one value as far as an axis is concerned: its ends are equal up to rounding,
/// or both next to the smallest numbers there are. The limits are those of
/// Matplotlib's `nonsingular`.
pub(crate) fn is_singular(span: f64, largest: f64) -> bool {
    span <= 1e-15 * largest || is_negligible(largest)
}

/// Whether a value of this magnitude is too small to divide an axis at.
fn is_negligible(magnitude: f64) -> bool {
    magnitude < 1e21 * f64::MIN_POSITIVE
}

/// Padded data range of one panel.
#[derive(Debug, Clone, Copy)]
struct Bounds {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl Bounds {
    /// Data range of `subplot`, padded the way Matplotlib's default
    /// `margins.x = margins.y = 0.05` pads it: **5% of the span per side**,
    /// relative, with no absolute floor (the previous 10% of `max(span, 1)`
    /// framed every plot differently and gave a 1e-5 span a 0.1 absolute pad -
    /// five orders of magnitude off). For a *singular* axis Matplotlib first
    /// replaces the interval with `v ± 5%` of the value's scale (`1.0` at
    /// `v = 0`) and then applies the margin to that, which measures as
    /// `±0.055·|v|` (`±0.055` at v = 0): pinned against matplotlib 3.11.2.
    ///
    /// `None` when the panel holds no finite `(x, y)` pair at all, which is the
    /// only case where there is no honest answer to "what range is this axis".
    /// Non-finite pairs are skipped rather than folded in: `f64::min`/`f64::max`
    /// return the non-NaN operand, so a NaN mid-series does not poison the
    /// range, but it would still be mapped to a `NaN` screen coordinate.
    ///
    /// A panel with a heatmap shows whole cells and counts rows downwards, so
    /// there `min_y` is the larger one.
    fn of(subplot: &SubPlot) -> Option<Self> {
        let mut min_x = f64::MAX;
        let mut max_x = f64::MIN;
        let mut min_y = f64::MAX;
        let mut max_y = f64::MIN;
        let mut any = false;
        let mut has_bars = false;
        // Right and lower edge of the largest heatmap.
        let mut image: Option<(f64, f64)> = None;

        for series in &subplot.series {
            if let PlotType::Image(heatmap) = &series.plot_type {
                let (rows, cols) = heatmap.shape();
                let (right, bottom) = (cols as f64 - 0.5, rows as f64 - 0.5);
                let largest = image.unwrap_or((right, bottom));
                image = Some((largest.0.max(right), largest.1.max(bottom)));
                any = true;
                (min_x, min_y) = (min_x.min(-0.5), min_y.min(-0.5));
                (max_x, max_y) = (max_x.max(right), max_y.max(bottom));
                continue;
            }
            for (i, (x, y)) in series.x.iter().zip(series.y.iter()).enumerate() {
                if !x.is_finite() || !y.is_finite() {
                    continue;
                }
                // Data limits of this point: its extent, where it has one.
                let [x0, x1, y0, y1] = match &series.plot_type {
                    PlotType::Bar => {
                        // A bar is the rectangle [x ± width/2] x [0, y]: its
                        // extent, not its centre point, is the data limit
                        // (Matplotlib's `bar`).
                        has_bars = true;
                        [
                            x - BAR_WIDTH / 2.0,
                            x + BAR_WIDTH / 2.0,
                            y.min(0.0),
                            y.max(0.0),
                        ]
                    }
                    PlotType::Bins(edges) => {
                        let Some(&[left, right]) = edges.get(i..i + 2) else {
                            continue;
                        };
                        if !left.is_finite() || !right.is_finite() {
                            continue;
                        }
                        has_bars = true;
                        [left, right, y.min(0.0), y.max(0.0)]
                    }
                    PlotType::ErrorBar(errors) => {
                        let [left, right, below, above] = errors.at(i);
                        [x - left, x + right, y - below, y + above]
                    }
                    PlotType::FillBetween(other) => {
                        let Some(other) = other.get(i).filter(|v| v.is_finite()) else {
                            continue;
                        };
                        [*x, *x, y.min(*other), y.max(*other)]
                    }
                    _ => [*x, *x, *y, *y],
                };
                any = true;
                min_x = min_x.min(x0);
                max_x = max_x.max(x1);
                min_y = min_y.min(y0);
                max_y = max_y.max(y1);
            }
        }
        if !any {
            return None;
        }

        // Matplotlib-compatible margins (see the doc above): 5% of the span
        // per side, and for a singular axis the measured ±0.055·scale rule.
        let pad = |lo: f64, hi: f64| {
            let largest = lo.abs().max(hi.abs());
            if !is_singular(hi - lo, largest) {
                (hi - lo) * 0.05
            } else if is_negligible(largest) {
                0.055
            } else {
                largest * 0.055
            }
        };
        let x_pad = pad(min_x, max_x);
        let y_pad = pad(min_y, max_y);
        if let Some((right, bottom)) = image {
            // The edges of an image are sticky as well: no margin, unless
            // another series reaches past them (matplotlib 3.11).
            let limit =
                |value: f64, edge: f64, pad: f64| if value == edge { edge } else { value + pad };
            return Some(Self {
                min_x: limit(min_x, -0.5, -x_pad),
                max_x: limit(max_x, right, x_pad),
                min_y: limit(max_y, bottom, y_pad),
                max_y: limit(min_y, -0.5, -y_pad),
            });
        }
        // Bars make y = 0 a *sticky edge*: when the data limit is exactly 0
        // the margin is not applied past it, so bars stand on the axis
        // (measured, matplotlib 3.x: bar([0,1,2],[10,11,12]) -> ylim (0, 12.6)).
        //
        // The stickiness only holds when the range has width. An all-zero bar
        // series has *both* limits at 0, so honouring both edges collapsed the
        // range to `[0, 0]` and `project` divided by zero, emitting `NaN` for
        // every bar's y and height. Matplotlib pads that case symmetrically to
        // `(-0.055, 0.055)`, which is what a normal (non-sticky) pad gives.
        let bars_span = has_bars && min_y < max_y;
        let lo_y = if bars_span && min_y == 0.0 {
            0.0
        } else {
            min_y - y_pad
        };
        let hi_y = if bars_span && max_y == 0.0 {
            0.0
        } else {
            max_y + y_pad
        };
        Some(Self {
            min_x: min_x - x_pad,
            max_x: max_x + x_pad,
            min_y: lo_y,
            max_y: hi_y,
        })
    }

    /// Map a data point onto the panel.
    fn project(&self, rect: &Rect, x: f64, y: f64) -> (f64, f64) {
        let px = rect.x + (x - self.min_x) / (self.max_x - self.min_x) * rect.w;
        let py = rect.y + rect.h - (y - self.min_y) / (self.max_y - self.min_y) * rect.h;
        (px, py)
    }
}

/// Screen-space rectangle of every panel, in `figure.subplots` order.
///
/// A single-subplot figure keeps the original full-figure axes geometry, which
/// is what every hand-checked geometry test in `tests/` is written against. A
/// multi-subplot figure is split into the grid shape `subplot()` recorded (or a
/// single row when the panels were pushed by hand), and each panel is inset
/// inside its cell.
///
/// The margins take at most 85% of the figure, so that no size gives a panel
/// without area, which would draw the data mirrored.
fn panel_rects(figure: &Figure) -> Vec<Rect> {
    let n = figure.subplots.len().max(1);
    let shrink = |margins: f64, size: f64| (0.85 * size / margins).min(1.0);
    let across = shrink(MARGIN_LEFT + MARGIN_RIGHT, figure.width);
    let down = shrink(MARGIN_TOP + MARGIN_BOTTOM, figure.height);
    let interior = Rect {
        x: across * MARGIN_LEFT,
        y: down * MARGIN_TOP,
        w: figure.width - across * (MARGIN_LEFT + MARGIN_RIGHT),
        h: figure.height - down * (MARGIN_TOP + MARGIN_BOTTOM),
    };
    if n == 1 {
        return vec![interior];
    }

    let (rows, cols) = match figure.subplot_grid {
        Some((r, c)) if r >= 1 && c >= 1 && r.saturating_mul(c) >= n => (r, c),
        _ => (1, n),
    };
    let cell_w = interior.w / cols as f64;
    let cell_h = interior.h / rows as f64;

    // The insets are capped at a fraction of the cell so that a figure too
    // small for its own grid (a 123 px tall figure with two panels, say) cannot
    // produce a negative - i.e. vertically mirrored - panel. The caps do not
    // bind for a normally sized cell.
    let inset_l = CELL_LEFT.min(cell_w * 0.25);
    let inset_r = CELL_RIGHT.min(cell_w * 0.10);
    let inset_t = CELL_TOP.min(cell_h * 0.20);
    let inset_b = CELL_BOTTOM.min(cell_h * 0.25);

    (0..n)
        .map(|i| {
            let (row, col) = (i / cols, i % cols);
            Rect {
                x: interior.x + col as f64 * cell_w + inset_l,
                y: interior.y + row as f64 * cell_h + inset_t,
                w: cell_w - inset_l - inset_r,
                h: cell_h - inset_t - inset_b,
            }
        })
        .collect()
}

/// How a series is painted: its own style, or the next palette entry.
///
/// The legend walks the same function, so a swatch can never disagree with the
/// series it names.
fn series_paint(series: &Series, panel: usize, index: usize, per_panel: usize) -> Paint {
    let color = if series.style.color.is_empty() {
        COLORS[(panel * per_panel + index) % COLORS.len()].to_string()
    } else {
        series.style.color.clone()
    };
    Paint {
        color,
        opacity: series.style.fill_alpha,
    }
}

/// Maximal runs of finite `(x, y)` pairs in a series.
///
/// A gap is a genuine gap: the line renderer breaks the polyline there instead
/// of joining two points across a missing value, and nothing is ever mapped to
/// a `NaN` screen coordinate.
fn finite_runs(series: &Series) -> Vec<Vec<(f64, f64)>> {
    let mut runs: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut run: Vec<(f64, f64)> = Vec::new();
    for (x, y) in series.x.iter().zip(series.y.iter()) {
        if x.is_finite() && y.is_finite() {
            run.push((*x, *y));
        } else if !run.is_empty() {
            runs.push(std::mem::take(&mut run));
        }
    }
    if !run.is_empty() {
        runs.push(run);
    }
    runs
}

/// One marker of a scatter series.
///
/// `Style::marker` selects the shape: `o` (the default) draws a circle, `s` a
/// square, `^`/`v` a triangle, `+`/`x` a cross. Any other value falls back to
/// the circle, which is the documented default.
fn push_marker(
    shapes: &mut Vec<Shape>,
    marker: &str,
    (px, py): (f64, f64),
    size: f64,
    paint: &Paint,
) {
    let half = size / 2.0;
    let paint = paint.clone();
    let mut line = |from: (f64, f64), to: (f64, f64)| {
        shapes.push(Shape::Line {
            from: (px + from.0, py + from.1),
            to: (px + to.0, py + to.1),
            stroke: Stroke::Paint(paint.clone(), None),
        })
    };
    let shape = match marker {
        "s" => Shape::Rect {
            rect: Rect {
                x: px - half,
                y: py - half,
                w: size,
                h: size,
            },
            paint,
        },
        "^" => Shape::Polygon {
            points: vec![
                (px, py - half),
                (px - half, py + half),
                (px + half, py + half),
            ],
            paint,
        },
        "v" => Shape::Polygon {
            points: vec![
                (px - half, py - half),
                (px + half, py - half),
                (px, py + half),
            ],
            paint,
        },
        "+" => {
            line((-half, 0.0), (half, 0.0));
            return line((0.0, -half), (0.0, half));
        }
        "x" => {
            line((-half, -half), (half, half));
            return line((-half, half), (half, -half));
        }
        _ => Shape::Circle {
            center: (px, py),
            radius: half,
            paint,
        },
    };
    shapes.push(shape);
}

/// Tick positions on `[lo, hi]`, on a 1/2/5 x 10^k "nice" grid.
///
/// This is the algorithm behind Matplotlib's default `MaxNLocator`, and it is the
/// reference for tick placement in this crate - an axis with no numbers on it is not
/// a plotting axis.
///
/// The two details that are easy to get wrong:
///
/// - The step is a **nice** number, not the raw `span / count`. For a span of 100
///   and 5 ticks the raw step is 20 (fine), but for a span of 1 it is 0.2, which is
///   *not* of the form `m x 10^k` and would print as `0.2000000000000001` at some
///   widths. Snapping to `m in {1, 2, 5, 10}` avoids it, and keeps every tick
///   exactly representable - which is why `2.5` is left out of the step set.
/// - Ticks are **snapped outward from `lo`**, so the first is `lo` rounded down to
///   the grid and the last is `hi` rounded up. A tick outside `[lo, hi]` is a label
///   pointing at nothing, and the caller expands the axis to cover the grid.
///
/// A degenerate range (`hi == lo`, or one point) cannot be divided, so it is
/// widened by `1.0` first. That mirrors the `max(span, 1.0)` padding the axis
/// bounds already use.
fn nice_ticks(lo: f64, hi: f64, count: usize) -> Vec<f64> {
    // Matplotlib's default step set. `2.5` matters: for a raw step of 12 over a
    // 60-wide range, `[1,2,5,10]` snaps to 20 where Matplotlib picks 15.
    const STEPS: [f64; 5] = [1.0, 2.0, 2.5, 5.0, 10.0];
    let count = count.max(2);
    if !lo.is_finite() || !hi.is_finite() {
        return Vec::new();
    }
    let (mut lo, mut hi) = (lo, hi);
    if hi < lo {
        std::mem::swap(&mut lo, &mut hi);
    }
    let span = hi - lo;
    if !(span > 0.0) {
        // One point, or a constant series: widen so the axis is still readable.
        lo -= 0.5;
        hi += 0.5;
    }
    let span = hi - lo;
    // Matplotlib's `MaxNLocator` divides the span by the **bin** count, not by
    // `count - 1`. My first version used `count - 1`, which for a 120-wide range asks
    // for a step of 30 and yields three ticks where Matplotlib yields seven.
    let raw = span / count as f64;
    if !(raw > 0.0) || !raw.is_finite() {
        return Vec::new();
    }
    let exp = raw.log10().floor();
    let base = 10f64.powf(exp);
    // The **ceil** of `raw` over the nice set, not the floor. Verified against
    // `MaxNLocator(nbins=5)` for four ranges:
    //
    //   [-10, 110] raw 24  -> 25    [0, 100] raw 20 -> 20
    //   [ -5,  55] raw 12  -> 15    [0, 1]   raw 0.2 -> 0.2
    //
    // Taking the floor instead gives 20, 20, 10, 0.2 - wrong on two of the four.
    let step = STEPS
        .iter()
        .map(|s| s * base)
        .find(|s| *s >= raw - 1e-12 * raw)
        .unwrap_or(10.0 * base);

    if !(step > 0.0) {
        return Vec::new();
    }

    // Every tick is a whole multiple of the step, computed from its index:
    // adding up the step gathers errors, and never moves on where the step is
    // below the resolution of `lo`. At most `count` steps fit in the range.
    let first = (lo / step).floor();
    let mut out: Vec<f64> = (0..=count + 2)
        .map(|i| (first + i as f64) * step)
        .filter(|v| (lo - step * 1e-9..=hi + step * 1e-9).contains(v))
        .collect();
    out.dedup();
    out
}

/// Spacing of a tick grid (0 for fewer than two ticks).
///
/// The difference of two ticks far from zero has only a few correct digits. The
/// steps of [`nice_ticks`] have two, so rounding to three gives the step back.
fn tick_step(ticks: &[f64]) -> f64 {
    match ticks {
        [a, b, ..] => format!("{:.2e}", b - a).parse().unwrap_or(b - a),
        _ => 0.0,
    }
}

/// The labels of `ticks`, and the value to add to all of them if there is one.
///
/// An axis far from zero against its length, such as one minute of Unix time,
/// needs long labels to tell its ticks apart. Where those do not fit, the part
/// the ticks share is taken out and shown once, as Matplotlib does.
fn tick_labels(ticks: &[f64]) -> (Vec<String>, Option<String>) {
    let step = tick_step(ticks);
    let write = |offset: f64| -> Vec<String> {
        let label = |v: &f64| {
            let v = if offset == 0.0 {
                *v
            } else {
                // Back on the grid, without the rounding errors of `v`.
                ((v - offset) / step).round() * step
            };
            format_tick_value(v, step)
        };
        ticks.iter().map(label).collect()
    };
    let longest = |labels: &[String]| labels.iter().map(String::len).max().unwrap_or(0);

    let plain = write(0.0);
    let (Some(first), Some(last)) = (ticks.first(), ticks.last()) else {
        return (plain, None);
    };
    if longest(&plain) <= MAX_LABEL || first * last <= 0.0 {
        return (plain, None);
    }
    // The smallest power of ten above the range is a multiple of the step.
    let unit = 10f64.powf((last - first).log10().floor() + 1.0);
    let nearest = first.abs().min(last.abs());
    let offset = ((nearest + step / 2.0) / unit).floor() * unit * first.signum();
    let short = write(offset);
    if offset == 0.0 || longest(&short) >= longest(&plain) {
        return (plain, None);
    }
    let sign = if offset > 0.0 { "+" } else { "" };
    let offset = format!("{sign}{}", format_tick_value(offset, unit));
    (short, Some(offset))
}

/// Coordinates to two decimals, so tick positions stay readable in the SVG.
fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// The ticks between `first` and `last` and their pixels, on an axis that maps
/// the two to the pixels `from` and `to`.
fn tick_positions((first, last): (f64, f64), (from, to): (f64, f64)) -> Vec<(f64, f64)> {
    nice_ticks(first, last, TICKS)
        .into_iter()
        .map(|v| (v, from + (v - first) / (last - first) * (to - from)))
        .filter(|(_, p)| (from.min(to) - 1.0..=from.max(to) + 1.0).contains(p))
        .map(|(v, p)| (v, round2(p)))
        .collect()
}

fn x_ticks(rect: &Rect, bounds: &Bounds) -> Vec<(f64, f64)> {
    tick_positions((bounds.min_x, bounds.max_x), (rect.x, rect.right()))
}

fn y_ticks(rect: &Rect, limits: (f64, f64)) -> Vec<(f64, f64)> {
    tick_positions(limits, (rect.bottom(), rect.y))
}

/// Render the grid of a panel, whose lines are at the ticks.
fn render_grid(shapes: &mut Vec<Shape>, rect: &Rect, bounds: &Bounds) {
    for (_, x) in x_ticks(rect, bounds) {
        shapes.push(class_line((x, rect.y), (x, rect.bottom()), &GRID));
    }
    for (_, y) in y_ticks(rect, (bounds.min_y, bounds.max_y)) {
        shapes.push(class_line((rect.x, y), (rect.right(), y), &GRID));
    }
}

/// Render the tick labels and marks of a panel.
fn render_ticks(shapes: &mut Vec<Shape>, rect: &Rect, bounds: &Bounds) {
    // x axis, along the bottom
    let (values, pixels): (Vec<f64>, Vec<f64>) = x_ticks(rect, bounds).into_iter().unzip();
    let (labels, offset) = tick_labels(&values);
    for (px, text) in pixels.into_iter().zip(labels) {
        shapes.push(class_line(
            (px, rect.bottom()),
            (px, rect.bottom() + 5.0),
            &TICK_X,
        ));
        shapes.push(Shape::Text {
            at: (px, rect.bottom() + 17.0),
            style: &TICK_X_LABEL,
            anchor: Anchor::Middle,
            rotated: false,
            text,
        });
    }
    if let Some(text) = offset {
        shapes.push(Shape::Text {
            at: (rect.right(), rect.bottom() + 30.0),
            style: &OFFSET_X,
            anchor: Anchor::End,
            rotated: false,
            text,
        });
    }
    // y axis, up the left side
    render_y_ticks(shapes, rect, (bounds.min_y, bounds.max_y), rect.x, -1.0);
}

/// Render the ticks of a vertical axis at `x`, on its left (`side` = -1) or
/// right (`side` = 1).
fn render_y_ticks(shapes: &mut Vec<Shape>, rect: &Rect, limits: (f64, f64), x: f64, side: f64) {
    let (values, pixels): (Vec<f64>, Vec<f64>) = y_ticks(rect, limits).into_iter().unzip();
    let (labels, offset) = tick_labels(&values);
    for (py, text) in pixels.into_iter().zip(labels) {
        let (outer, inner) = (x + side * 5.0, x);
        shapes.push(class_line((outer, py), (inner, py), &TICK_Y));
        shapes.push(Shape::Text {
            // Digits are about 8 pixels high: this centres them on the mark.
            at: (x + side * 8.0, round2(py + 4.0)),
            style: &TICK_Y_LABEL,
            anchor: if side < 0.0 {
                Anchor::End
            } else {
                Anchor::Start
            },
            rotated: false,
            text,
        });
    }
    if let Some(text) = offset {
        shapes.push(Shape::Text {
            at: (x, rect.y - 6.0),
            style: &OFFSET_Y,
            anchor: Anchor::Start,
            rotated: false,
            text,
        });
    }
}

fn class_line(from: (f64, f64), to: (f64, f64), class: &'static LineClass) -> Shape {
    Shape::Line {
        from,
        to,
        stroke: Stroke::Class(class),
    }
}

fn centered(at: (f64, f64), style: &'static TextClass, text: &str) -> Shape {
    Shape::Text {
        at,
        style,
        anchor: Anchor::Middle,
        rotated: false,
        text: text.to_string(),
    }
}

/// Format a tick compactly, the way Matplotlib's `ScalarFormatter` does.
///
/// The default `{:.6}` would print `0.2000000000000001` for a value that is exactly
/// 0.2 in the grid, which is both ugly and a symptom of the step not being a nice
/// number in the first place.
///
/// The number of decimals comes from the tick **step**, not from each value:
/// choosing per value labelled ticks 1.0, 1.25, 1.5, ... as `1, 1.2, 1.5, 1.8, 2`
/// (rounding 1.25 and 1.75 away), and ticks over `0..0.001` as
/// `0, 0, 0.001, 0.001, 0.001`. A step's decimals are the fewest that write it
/// exactly (`0.25` -> 2, `0.2` -> 1, `5` -> 0), so every tick on its grid is
/// exact and distinct. In scientific notation they are counted from the decade
/// of the value.
///
/// A value without a step (0) is written with six significant digits.
fn format_tick_value(v: f64, step: f64) -> String {
    let a = v.abs();
    if a == 0.0 {
        return "0".to_string();
    }
    let digits = format!("{a:e}");
    let decade = digits.split_once('e').and_then(|(_, e)| e.parse().ok());
    let decade: i32 = decade.unwrap_or(0);
    let step = if step > 0.0 {
        step
    } else {
        10f64.powi(decade - 5)
    };
    if a >= 1e5 || a < 1e-4 {
        let decimals = step_decimals(step / 10f64.powi(decade));
        let s = format!("{v:.decimals$e}");
        // Trim the mantissa, never the exponent: `1.000e10` must become
        // `1e10`, not `1.000e1`. Trimming the whole string ate zeros off the
        // exponent, so a tick around ten billion was labelled `10`.
        let (mantissa, exponent) = s.split_once('e').unwrap_or((s.as_str(), ""));
        let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
        return format!("{mantissa}e{exponent}");
    }
    let decimals = step_decimals(step);
    let s = format!("{:.*}", decimals, v);
    // **Trim the decimal point, never the digits.** My first version did
    // `trim_end_matches('0').trim_end_matches('.')`, which turned `100.0` into
    // `"1"` - so the largest x tick was labelled `1` instead of `100`. The
    // rounding to `decimals` places already produces the minimal representation, so
    // only a trailing `.` (and a bare `.0`) needs removing.
    let s = if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s.as_str()
    };
    if s.is_empty() || s == "-" {
        "0".to_string()
    } else {
        s.to_string()
    }
}

/// Fewest decimals that write `step` exactly (to 1e-9 relative), capped at 17.
fn step_decimals(step: f64) -> usize {
    let step = step.abs();
    if !step.is_finite() || step == 0.0 {
        return 0;
    }
    (0..=17)
        .find(|&d| {
            let scaled = step * 10f64.powi(d as i32);
            (scaled - scaled.round()).abs() <= 1e-9 * scaled
        })
        .unwrap_or(17)
}

/// Place the axes of a panel, and its colorbar if it shows a heatmap with one.
///
/// The colorbar takes a share of the panel's width, and cells that must be
/// square shrink the axes around their centre.
fn axes_layout(panel: Rect, subplot: &SubPlot, bounds: Option<&Bounds>) -> (Rect, Option<Rect>) {
    let heatmaps = || {
        subplot.series.iter().filter_map(|s| match &s.plot_type {
            PlotType::Image(heatmap) => Some(heatmap),
            _ => None,
        })
    };
    let mut axes = panel;
    let has_bar = heatmaps().any(|h| h.colorbar);
    if has_bar {
        axes.w *= 1.0 - COLORBAR_SHARE;
    }
    if let Some(b) = bounds
        && heatmaps().any(|h| h.equal_aspect)
    {
        let (columns, rows) = ((b.max_x - b.min_x).abs(), (b.max_y - b.min_y).abs());
        let cell = (axes.w / columns).min(axes.h / rows);
        let (w, h) = (cell * columns, cell * rows);
        axes = Rect {
            x: axes.x + (axes.w - w) / 2.0,
            y: axes.y + (axes.h - h) / 2.0,
            w,
            h,
        };
    }
    let bar = Rect {
        x: axes.right() + panel.w * COLORBAR_GAP,
        w: panel.w * COLORBAR_WIDTH,
        ..axes
    };
    (axes, has_bar.then_some(bar))
}

/// Draw one series into its panel. `false` if its data cannot be drawn.
fn render_series(
    shapes: &mut Vec<Shape>,
    series: &Series,
    paint: &Paint,
    rect: &Rect,
    bounds: &Bounds,
) -> bool {
    let project = |x: f64, y: f64| bounds.project(rect, x, y);
    let points = || {
        let finite = |&(_, (x, y)): &(usize, (&f64, &f64))| x.is_finite() && y.is_finite();
        series
            .x
            .iter()
            .zip(&series.y)
            .enumerate()
            .filter(finite)
            .map(|(i, (x, y))| (i, *x, *y))
    };
    // The rectangle between two corners given in data coordinates.
    let bar = |x0: f64, x1: f64, y: f64| {
        let (left, a) = project(x0, y);
        let (right, b) = project(x1, 0.0);
        // Over an image `y` runs downwards, and then zero is the upper end.
        let rect = Rect {
            x: left,
            y: a.min(b),
            w: right - left,
            h: (a - b).abs(),
        };
        Shape::Rect {
            rect,
            paint: paint.clone(),
        }
    };
    match &series.plot_type {
        PlotType::Histogram | PlotType::Heatmap => return false,
        PlotType::Line => push_lines(shapes, series, paint, project),
        PlotType::Scatter => {
            for (_, x, y) in points() {
                let style = &series.style;
                push_marker(
                    shapes,
                    &style.marker,
                    project(x, y),
                    style.marker_size,
                    paint,
                );
            }
        }
        // Matplotlib's bar: width 0.8 in *data* units, drawn from y = 0 to the
        // value. Bars used to be sized in pixels (`rect.w / n * 0.8`) and grown
        // up from the padded axis minimum, so [10, 11, 12] drew heights in
        // ratio 1:11:21 and negative values grew upward.
        PlotType::Bar => shapes
            .extend(points().map(|(_, x, y)| bar(x - BAR_WIDTH / 2.0, x + BAR_WIDTH / 2.0, y))),
        PlotType::Bins(edges) => {
            for (i, _, y) in points() {
                if let Some(&[left, right]) = edges.get(i..i + 2)
                    && left.is_finite()
                    && right.is_finite()
                    && y != 0.0
                {
                    shapes.push(bar(left, right, y));
                }
            }
        }
        PlotType::ErrorBar(errors) => {
            push_lines(shapes, series, paint, project);
            for (i, x, y) in points() {
                let [left, right, below, above] = errors.at(i);
                let mut line = |from: (f64, f64), to: (f64, f64)| {
                    let stroke = Stroke::Paint(paint.clone(), Some(series.style.line_width));
                    shapes.push(Shape::Line { from, to, stroke });
                };
                if below > 0.0 || above > 0.0 {
                    let (a, b) = (project(x, y - below), project(x, y + above));
                    line(a, b);
                    for end in [a, b] {
                        line((end.0 - CAP, end.1), (end.0 + CAP, end.1));
                    }
                }
                if left > 0.0 || right > 0.0 {
                    let (a, b) = (project(x - left, y), project(x + right, y));
                    line(a, b);
                    for end in [a, b] {
                        line((end.0, end.1 - CAP), (end.0, end.1 + CAP));
                    }
                }
            }
        }
        PlotType::FillBetween(other) => {
            // One closed band per run of points where both curves are finite.
            let mut run: Vec<(f64, f64, f64)> = Vec::new();
            let mut close = |run: &mut Vec<(f64, f64, f64)>| {
                if run.len() > 1 {
                    let upper = run.iter().map(|&(x, a, _)| project(x, a));
                    let lower = run.iter().rev().map(|&(x, _, b)| project(x, b));
                    let points = upper.chain(lower).collect();
                    shapes.push(Shape::Polygon {
                        points,
                        paint: paint.clone(),
                    });
                }
                run.clear();
            };
            for ((&x, &a), &b) in series.x.iter().zip(&series.y).zip(other) {
                if x.is_finite() && a.is_finite() && b.is_finite() {
                    run.push((x, a, b));
                } else {
                    close(&mut run);
                }
            }
            close(&mut run);
        }
        PlotType::Image(heatmap) => {
            if heatmap.problem().is_some() {
                return false;
            }
            let (rows, cols) = heatmap.shape();
            let (left, top) = project(-0.5, -0.5);
            let (right, bottom) = project(cols as f64 - 0.5, rows as f64 - 0.5);
            let rect = Rect {
                x: left,
                y: top,
                w: right - left,
                h: bottom - top,
            };
            shapes.push(Shape::Image {
                rect,
                pixels: heatmap.pixels(),
            });
        }
    }
    true
}

/// The polylines of a series, broken where a value is missing.
fn push_lines(
    shapes: &mut Vec<Shape>,
    series: &Series,
    paint: &Paint,
    project: impl Fn(f64, f64) -> (f64, f64),
) {
    for run in finite_runs(series) {
        // A single point cannot describe a segment.
        if run.len() < 2 {
            continue;
        }
        let points = run.iter().map(|&(x, y)| project(x, y)).collect();
        let width = series.style.line_width;
        shapes.push(Shape::Polyline {
            points,
            paint: paint.clone(),
            width,
        });
    }
}

/// Draw the colour scale of `heatmap` into `rect`.
fn render_colorbar(shapes: &mut Vec<Shape>, rect: Rect, heatmap: &Heatmap) {
    let Some((lo, hi)) = heatmap.limits() else {
        return;
    };
    shapes.push(Shape::Image {
        rect,
        pixels: heatmap.colorbar_pixels(),
    });
    if !is_singular(hi - lo, lo.abs().max(hi.abs())) {
        render_y_ticks(shapes, &rect, (lo, hi), rect.right(), 1.0);
    } else {
        // One value has no scale: label the bar with it.
        shapes.push(Shape::Text {
            at: (rect.right() + 8.0, rect.center_y() + 4.0),
            style: &TICK_Y_LABEL,
            anchor: Anchor::Start,
            rotated: false,
            text: format_tick_value(lo, 0.0),
        });
    }
}

/// Convert plot to SVG string
pub fn to_svg(figure: &Figure) -> String {
    layout(figure).to_svg()
}

/// Lay the figure out into the shapes it consists of.
fn layout(figure: &Figure) -> Scene {
    let mut shapes = Vec::new();

    let rects = panel_rects(figure);
    let grid_layout = figure.subplots.len() > 1;

    // Title. A single-panel figure has no room for a separate panel title, so
    // the panel's own title is used when the figure has none; with several
    // panels the figure title goes over the grid and every panel draws its own.
    let heading: &str = if !figure.title.is_empty() {
        &figure.title
    } else if !grid_layout {
        figure
            .subplots
            .first()
            .map(|s| s.title.as_str())
            .unwrap_or("")
    } else {
        ""
    };
    if !heading.is_empty() {
        shapes.push(centered(
            (figure.width / 2.0, MARGIN_TOP / 2.0 + 8.0),
            &TITLE,
            heading,
        ));
    }

    let max_series = figure
        .subplots
        .iter()
        .map(|s| s.series.len())
        .max()
        .unwrap_or(1)
        .max(1);

    for (panel_idx, subplot) in figure.subplots.iter().enumerate() {
        // Every series is scaled against this panel's own range.
        let bounds = Bounds::of(subplot);
        let (rect, colorbar) = axes_layout(rects[panel_idx], subplot, bounds.as_ref());

        if grid_layout && !subplot.title.is_empty() {
            let at = (rect.center_x(), rect.y - 10.0);
            shapes.push(centered(at, &PANEL_TITLE, &subplot.title));
        }

        if figure.grid
            && let Some(bounds) = &bounds
        {
            render_grid(&mut shapes, &rect, bounds);
        }

        // Axes
        let corner = (rect.x, rect.bottom());
        for (from, to) in [
            ((rect.x, rect.y), corner),
            (corner, (rect.right(), rect.bottom())),
        ] {
            let black = Paint {
                color: "black".to_string(),
                opacity: 1.0,
            };
            shapes.push(Shape::Line {
                from,
                to,
                stroke: Stroke::Paint(black, Some(1.0)),
            });
        }

        // Plot each series of this panel.
        let mut unsupported = 0usize;
        for (series_idx, series) in subplot.series.iter().enumerate() {
            let paint = series_paint(series, panel_idx, series_idx, max_series);
            let drawn = match &bounds {
                Some(bounds) => render_series(&mut shapes, series, &paint, &rect, bounds),
                None => !matches!(series.plot_type, PlotType::Histogram | PlotType::Heatmap),
            };
            if !drawn {
                // Silently emitting an empty plot area looks like a plot whose
                // data is all zero. Say so in the output instead; the `save_*`
                // functions turn this into an error.
                let at = (rect.center_x(), rect.y + 20.0 + unsupported as f64 * 16.0);
                let kind = match series.plot_type {
                    PlotType::Image(_) => "this heatmap".to_string(),
                    _ => format!("{:?}", series.plot_type),
                };
                shapes.push(centered(
                    at,
                    &AXIS,
                    &format!("{}: {kind} is not rendered", series.label),
                ));
                unsupported += 1;
            }
        }
        if let Some(bar) = colorbar {
            let mut heatmaps = subplot.series.iter().filter_map(|s| match &s.plot_type {
                PlotType::Image(heatmap) if heatmap.colorbar => Some(heatmap),
                _ => None,
            });
            if let Some(heatmap) = heatmaps.next() {
                render_colorbar(&mut shapes, bar, heatmap);
            }
        }

        // Tick labels and marks, before the axis titles so a label can never
        // overlap one.
        if let Some(b) = bounds.as_ref() {
            render_ticks(&mut shapes, &rect, b);
        }

        // Axis labels
        let (x_at, y_at) = if grid_layout {
            (
                (rect.center_x(), rect.bottom() + 32.0),
                (rect.x - 30.0, rect.center_y()),
            )
        } else {
            (
                (figure.width / 2.0, figure.height - 10.0),
                (15.0, figure.height / 2.0),
            )
        };
        shapes.push(centered(x_at, &LABEL, &subplot.x_label));
        shapes.push(Shape::Text {
            at: y_at,
            style: &LABEL,
            anchor: Anchor::Middle,
            rotated: true,
            text: subplot.y_label.clone(),
        });
    }

    // Legend
    if figure.legend {
        // Room for the longest label, which starts 18 to the right.
        let widest = figure
            .subplots
            .iter()
            .flat_map(|subplot| &subplot.series)
            .filter(|series| !matches!(series.plot_type, PlotType::Image(_)))
            .map(|series| crate::font::REGULAR.width(&series.label, LEGEND.size))
            .fold(0.0, f64::max);
        let legend_x = (figure.width - MARGIN_RIGHT - 100.0)
            .min(figure.width - 5.0 - widest - 18.0)
            .max(0.0);
        let mut legend_y = MARGIN_TOP + 10.0;

        for (subplot_idx, subplot) in figure.subplots.iter().enumerate() {
            for (series_idx, series) in subplot.series.iter().enumerate() {
                // A heatmap has a colorbar instead of one colour.
                if matches!(series.plot_type, PlotType::Image(_)) {
                    continue;
                }
                let paint = series_paint(series, subplot_idx, series_idx, max_series);
                shapes.push(Shape::Rect {
                    rect: Rect {
                        x: legend_x,
                        y: legend_y,
                        w: 12.0,
                        h: 12.0,
                    },
                    paint: Paint {
                        opacity: 1.0,
                        ..paint
                    },
                });
                shapes.push(Shape::Text {
                    at: (legend_x + 18.0, legend_y + 10.0),
                    style: &LEGEND,
                    anchor: Anchor::Start,
                    rotated: false,
                    text: series.label.clone(),
                });
                legend_y += 15.0;
            }
        }
    }

    Scene {
        width: figure.width,
        height: figure.height,
        shapes,
    }
}

/// Convert plot to interactive HTML (plotly-like)
pub fn to_html(figure: &Figure) -> String {
    let svg = to_svg(figure);

    format!(
        r#"<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>{title}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 20px; }}
    .plot-container {{ max-width: {width}px; margin: auto; }}
  </style>
</head>
<body>
  <div class="plot-container">
    {svg}
  </div>
</body>
</html>"#,
        title = escape_markup(&figure.title),
        width = figure.width as i32,
        svg = svg,
    )
}

/// Reject a figure that cannot be drawn, before any file is created.
///
/// `to_svg` returns a plain `String`, so the renderer cannot report anything
/// itself: it renders what it can and leaves the rest out. Each `save_*`
/// function therefore runs this first, and a figure that would have produced a
/// plausible-looking but wrong or empty file is reported as
/// `PlotError::InvalidData` instead. The cases:
///
/// - **No plottable point.** A figure with no data leaves the axis bounds at
///   their sentinels and `f64::MIN - f64::MAX` overflows to something the axis
///   code then treats as 1.0, so the output is valid, empty, and silently so.
/// - **A size that cannot be drawn.** `size(0.0, 0.0)` emits `width="0"`, which
///   the SVG spec defines as "do not render"; a negative or NaN size emits an
///   invalid header. Both used to save successfully.
/// - **A range that overflows**, whose positions would all be `NaN`.
/// - **Data the renderer cannot draw.** `x` and `y` of different lengths are
///   silently truncated to the shorter one by the zip in every drawing arm, as
///   is extra data such as bin edges, and `Histogram`/`Heatmap` series are drawn
///   by no arm at all - a figure holding only those saved a file with an empty
///   plot area.
fn ensure_plottable(figure: &Figure) -> Result<(), crate::PlotError> {
    if !figure.width.is_finite()
        || !figure.height.is_finite()
        || figure.width <= 0.0
        || figure.height <= 0.0
    {
        return Err(crate::PlotError::InvalidData(format!(
            "figure size {}x{} is not a usable canvas: width and height must be finite and positive",
            figure.width, figure.height
        )));
    }

    for subplot in &figure.subplots {
        for series in &subplot.series {
            if series.x.len() != series.y.len() {
                return Err(crate::PlotError::InvalidData(format!(
                    "series `{}` has {} x values but {} y values; only pairwise data can be drawn",
                    series.label,
                    series.x.len(),
                    series.y.len()
                )));
            }
            let invalid = |problem: &str| {
                Err(crate::PlotError::InvalidData(format!(
                    "series `{}`: {problem}",
                    series.label
                )))
            };
            match &series.plot_type {
                PlotType::Line | PlotType::Scatter | PlotType::Bar => {}
                PlotType::Bins(edges) => {
                    if edges.len() != series.x.len() + 1 {
                        return invalid(&format!(
                            "{} bins need {} edges, got {}",
                            series.x.len(),
                            series.x.len() + 1,
                            edges.len()
                        ));
                    }
                    if !edges.iter().all(|e| e.is_finite()) || !edges.is_sorted() {
                        return invalid("bin edges must be finite and ascending");
                    }
                }
                PlotType::ErrorBar(e) => {
                    for list in [&e.x_below, &e.x_above, &e.y_below, &e.y_above] {
                        if !list.is_empty() && list.len() != series.x.len() {
                            return invalid(&format!(
                                "{} errors for {} points",
                                list.len(),
                                series.x.len()
                            ));
                        }
                        if list.iter().any(|&e| e < 0.0) {
                            return invalid("an error bar cannot have a negative length");
                        }
                    }
                }
                PlotType::FillBetween(other) => {
                    if other.len() != series.x.len() {
                        return invalid(&format!(
                            "the second curve has {} values for {} points",
                            other.len(),
                            series.x.len()
                        ));
                    }
                }
                PlotType::Image(heatmap) => {
                    if let Some(problem) = heatmap.problem() {
                        return invalid(&format!("the heatmap {problem}"));
                    }
                }
                PlotType::Histogram | PlotType::Heatmap => {
                    return Err(crate::PlotError::InvalidData(format!(
                        "series `{}` is a {:?}, which this renderer does not draw; \
                         no output can be produced for it",
                        series.label, series.plot_type
                    )));
                }
            }
        }
    }

    let mut any = false;
    for bounds in figure.subplots.iter().filter_map(Bounds::of) {
        any = true;
        if !(bounds.max_x - bounds.min_x).is_finite() || !(bounds.max_y - bounds.min_y).is_finite()
        {
            return Err(crate::PlotError::InvalidData(
                "the data spans more than a 64-bit float can hold".to_string(),
            ));
        }
    }
    if !any {
        return Err(crate::PlotError::InvalidData(
            "figure contains no plottable points".to_string(),
        ));
    }
    Ok(())
}

/// Save figure to SVG file
pub fn save_svg(figure: &Figure, path: &str) -> Result<(), crate::PlotError> {
    ensure_plottable(figure)?;
    let svg = to_svg(figure);
    let mut file = File::create(path)?;
    file.write_all(svg.as_bytes())?;
    Ok(())
}

/// Save figure to HTML file
pub fn save_html(figure: &Figure, path: &str) -> Result<(), crate::PlotError> {
    // Same guard as `save_svg`: without it the same unusable figure produced an
    // error here and a silently written, empty HTML file.
    ensure_plottable(figure)?;
    let html = to_html(figure);
    let mut file = File::create(path)?;
    file.write_all(html.as_bytes())?;
    Ok(())
}

/// Save figure to PNG, one pixel per figure unit: `Figure::size(800.0, 600.0)`
/// gives an 800x600 image. [`to_png`] renders at other resolutions.
///
/// Text is drawn with an embedded DejaVu Sans, which covers Latin, Greek and
/// common symbols; other characters appear as a replacement glyph. Colours must
/// be `#rrggbb`, `#rgb`, `rgb(r, g, b)` or a common CSS name.
///
/// ```
/// let mut fig = cv_plot::Figure::new("y = x²");
/// fig.add_series(&[1.0, 2.0, 3.0], &[1.0, 4.0, 9.0], "squares");
/// let path = std::env::temp_dir().join(format!("cv_plot_doc_{}.png", std::process::id()));
/// cv_plot::save_png(&fig, path.to_str().unwrap())?;
/// # std::fs::remove_file(&path).ok();
/// # Ok::<(), cv_plot::PlotError>(())
/// ```
pub fn save_png(figure: &Figure, path: &str) -> Result<(), crate::PlotError> {
    // Rendered first, so an unusable figure leaves no file behind.
    let png = to_png(figure, 1.0)?;
    std::fs::write(path, png)?;
    Ok(())
}

/// Render the figure as PNG bytes, with `scale` pixels per figure unit.
///
/// A scale of 2 doubles the resolution of everything, text and line widths
/// included, which suits print and high-density screens.
pub fn to_png(figure: &Figure, scale: f64) -> Result<Vec<u8>, crate::PlotError> {
    ensure_plottable(figure)?;
    crate::raster::png(&layout(figure), scale)
}

#[cfg(test)]
mod margin_tests {
    use super::*;

    fn bounds_of(x: &[f64], y: &[f64]) -> Bounds {
        let mut fig = Figure::new("t");
        fig.scatter(x, y, "s");
        Bounds::of(&fig.subplots[0]).expect("finite data")
    }

    /// Matplotlib's default `margins.x = margins.y = 0.05`, measured against
    /// matplotlib 3.11.2. A different pad frames every figure differently, so
    /// this is a contract, not a preference.
    #[test]
    fn margins_match_matplotlib_default() {
        let b = bounds_of(&[0.0, 1.0], &[0.0, 1.0]);
        assert!((b.min_x + 0.05).abs() < 1e-12 && (b.max_x - 1.05).abs() < 1e-12);
        // Purely relative: a 1e-5 span gets a 5e-7 pad, with no absolute floor
        // (the old `max(span, 1) * 0.1` gave 0.1 here - five orders off).
        let b = bounds_of(&[0.0, 1e-5], &[0.0, 1.0]);
        assert!((b.min_x + 5e-7).abs() < 1e-15 && (b.max_x - 1.05e-5).abs() < 1e-15);
    }

    /// A singular axis follows matplotlib's measured rule: it substitutes
    /// `v ± 5%` of the value's scale and pads that, which comes out as
    /// `±0.055 * |v|` (`±0.055` at v = 0).
    #[test]
    fn singular_axes_follow_the_measured_matplotlib_rule() {
        for (v, pad) in [
            (5.0, 0.275),
            (1.0, 0.055),
            (0.5, 0.0275),
            (0.0, 0.055),
            (-3.0, 0.165),
        ] {
            let b = bounds_of(&[0.0, 1.0], &[v, v]);
            assert!(
                (b.min_y - (v - pad)).abs() < 1e-12 && (b.max_y - (v + pad)).abs() < 1e-12,
                "singular y at {v}: got [{}, {}]",
                b.min_y,
                b.max_y
            );
        }
    }
}

#[cfg(test)]
mod tick_label_tests {
    use super::*;

    fn labels(lo: f64, hi: f64) -> Vec<String> {
        let ticks = nice_ticks(lo, hi, 5);
        let step = tick_step(&ticks);
        ticks.iter().map(|&v| format_tick_value(v, step)).collect()
    }

    /// Labels on one grid are distinct and exact. Per-value decimals used to
    /// print `1, 1.2, 1.5, 1.8, 2` for ticks at quarter steps and
    /// `0, 0, 0.001, 0.001, 0.001` for ticks over `0..0.001`.
    #[test]
    fn tick_labels_follow_the_step() {
        for (lo, hi) in [
            (1.0, 2.0),
            (0.0, 0.001),
            (0.0, 100.0),
            (-3.0, 7.0),
            (0.0, 0.25),
        ] {
            let l = labels(lo, hi);
            let mut uniq = l.clone();
            uniq.dedup();
            assert_eq!(uniq.len(), l.len(), "duplicate labels {l:?} for {lo}..{hi}");
            for (v, s) in nice_ticks(lo, hi, 5).iter().zip(&l) {
                let back: f64 = s.parse().unwrap();
                assert!((back - v).abs() <= 1e-9 * v.abs().max(1.0), "{s} for {v}");
            }
        }
        assert_eq!(step_decimals(0.25), 2);
        assert_eq!(step_decimals(0.2), 1);
        assert_eq!(step_decimals(5.0), 0);
    }
}

#[cfg(test)]
mod limits_tests {
    use super::Bounds;
    use crate::chart::{ErrorBars, Figure, Series};
    use crate::colormap::Heatmap;

    fn assert_limits(figure: &Figure, x: (f64, f64), y: (f64, f64)) {
        let b = Bounds::of(&figure.subplots[0]).expect("something to draw");
        for (got, want) in [
            (b.min_x, x.0),
            (b.max_x, x.1),
            (b.min_y, y.0),
            (b.max_y, y.1),
        ] {
            assert!((got - want).abs() < 1e-12, "{b:?} vs x {x:?}, y {y:?}");
        }
    }

    /// `ax.get_xlim()` and `ax.get_ylim()` of matplotlib 3.11 for the same data.
    #[test]
    fn axis_limits_match_matplotlib() {
        let mut fig = Figure::new("");
        let steps: Vec<f64> = (0..31).map(|i| 0.1 * f64::from(i)).collect();
        fig.hist(&steps, 10, "").unwrap();
        assert_limits(&fig, (-0.15, 3.15), (0.0, 4.2));

        let mut fig = Figure::new("");
        fig.hist(&[1.0, f64::NAN, 2.0, 3.0], 3, "").unwrap();
        assert_limits(&fig, (0.9, 3.1), (0.0, 1.05));

        let (x, y) = ([0.0, 1.0, 2.0], [1.0, 2.0, 3.0]);
        let mut fig = Figure::new("");
        fig.errorbar(&x, &y, &[0.5, 1.0, 0.25], "");
        assert_limits(&fig, (-0.1, 2.1), (0.3625, 3.3875));

        let errors = ErrorBars {
            x_below: vec![0.5, 1.0, 0.25],
            x_above: vec![0.0, 0.0, 2.0],
            ..Default::default()
        };
        let mut fig = Figure::new("");
        fig.add(Series::errorbar(x.to_vec(), y.to_vec(), errors, ""));
        assert_limits(&fig, (-0.725, 4.225), (0.9, 3.1));

        let mut fig = Figure::new("");
        fig.fill_between(&x, &y, &[0.0, -1.0, 5.0], "");
        assert_limits(&fig, (-0.1, 2.1), (-1.3, 5.3));

        let cells: Vec<f64> = (0..12).map(f64::from).collect();
        let mut fig = Figure::new("");
        fig.imshow(Heatmap::new(&cells, 3, 4).unwrap());
        assert_limits(&fig, (-0.5, 3.5), (2.5, -0.5));
        fig.scatter(&[1.0], &[2.0], "inside");
        assert_limits(&fig, (-0.5, 3.5), (2.5, -0.5));
        fig.add_series(&[0.0, 6.0], &[1.0, 1.0], "past the right edge");
        assert_limits(&fig, (-0.5, 6.325), (2.5, -0.5));
    }
}
