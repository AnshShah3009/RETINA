//! What a reader takes from the axes: the ticks exist, their labels tell them
//! apart, and the grid lines are where the labels are.

use cv_plot::Heatmap;
use cv_plot::chart::Figure;
use cv_plot::export::{save_svg, to_png, to_svg};
use std::sync::mpsc;
use std::time::Duration;

/// Attribute `name` of an element, as text.
fn attr<'a>(tag: &'a str, name: &str) -> &'a str {
    let needle = format!(" {name}=\"");
    let start = tag.find(&needle).expect("attribute") + needle.len();
    let end = tag[start..].find('"').expect("closing quote");
    &tag[start..start + end]
}

fn num(tag: &str, name: &str) -> f64 {
    attr(tag, name).parse().expect("a number")
}

/// Lines of the SVG that hold a `tag` of exactly this class.
fn elements<'a>(svg: &'a str, tag: &str, class: &str) -> Vec<&'a str> {
    let class = format!("class=\"{class}\"");
    svg.lines()
        .map(str::trim_start)
        .filter(|l| l.starts_with(&format!("<{tag} ")) && l.contains(&class))
        .collect()
}

fn content(tag: &str) -> &str {
    let tail = &tag[tag.find('>').expect("end of the start tag") + 1..];
    &tail[..tail.find('<').expect("end tag")]
}

/// Tick labels of one axis with its offset, if it shows one, added.
fn readings(svg: &str, axis: char) -> Vec<f64> {
    let parse = |t: &&str| content(t).parse::<f64>().expect("a numeric label");
    let offset: f64 = elements(svg, "text", &format!("offset offset-{axis}"))
        .iter()
        .map(parse)
        .sum();
    elements(svg, "text", &format!("tick tick-{axis}"))
        .iter()
        .map(|t| parse(t) + offset)
        .collect()
}

/// Run `f` in its own thread, and fail instead of hanging if it never returns.
fn within_deadline<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || tx.send(f()));
    rx.recv_timeout(Duration::from_secs(20))
        .expect("the plot was not finished within 20 s")
}

/// A constant computed in two ways differs in the last bit. The tick loop then
/// never ended, or wrote 512 ticks on one spot. Matplotlib treats an interval
/// below 1e-15 of its magnitude as a single value.
#[test]
fn values_equal_up_to_rounding_are_drawn_as_a_constant() {
    for y in [
        [6.68 * 19.0, 126.92],
        [1.0, 1.0000000000000002],
        [11.2 * 11.0, 123.2],
        [7.35 * 17.0, 124.95],
        [0.1 + 0.2, 0.3],
        [-0.3, -(0.1 + 0.2)],
    ] {
        assert!(y[0] != y[1], "{y:?} must differ in the last bits");
        let svg = within_deadline(move || {
            let mut fig = Figure::new("c");
            fig.scatter(&[0.0, 1.0], &y, "s");
            to_svg(&fig)
        });
        let ticks = readings(&svg, 'y');
        assert!((2..=10).contains(&ticks.len()), "{y:?}: {ticks:?}");
        assert!(ticks.is_sorted_by(|a, b| a < b), "{y:?}: {ticks:?}");
        // The axis covers v -+ 0.055 |v|, so both points are halfway up.
        for circle in svg.lines().filter(|l| l.contains("<circle")) {
            assert!((num(circle, "cy") - 300.0).abs() < 1e-6, "{y:?}: {circle}");
        }
    }
}

/// Subnormal data must neither hang nor write `NaN` coordinates. Matplotlib
/// shows it as a constant zero.
#[test]
fn a_subnormal_range_is_drawn_as_zero() {
    let svg = within_deadline(|| {
        let mut fig = Figure::new("c");
        fig.scatter(&[0.0, 1.0], &[0.0, 5e-324], "s");
        to_svg(&fig)
    });
    assert!(!svg.contains("NaN") && !svg.contains("inf"), "{svg}");
    assert!(readings(&svg, 'y').len() >= 2);
}

/// A range that overflows has no usable axis: every position would be `NaN`.
#[test]
fn an_overflowing_range_is_an_error() {
    let mut fig = Figure::new("c");
    fig.scatter(&[0.0, 1.0], &[-1.5e308, 1.5e308], "s");
    assert!(to_png(&fig, 1.0).is_err());
}

#[test]
fn the_colorbar_of_an_almost_constant_heatmap_shows_one_value() {
    let svg = within_deadline(|| {
        let mut fig = Figure::new("c");
        fig.imshow(Heatmap::new(&[6.68 * 19.0, 126.92], 1, 2).unwrap());
        to_svg(&fig)
    });
    // The left ticks end at the axes, those of the colorbar start at the bar.
    let bar: Vec<&str> = elements(&svg, "text", "tick tick-y")
        .into_iter()
        .filter(|t| !t.contains("text-anchor"))
        .map(content)
        .collect();
    assert_eq!(bar, ["126.92"], "{svg}");
}

/// Labels must tell the ticks of an axis apart and read as their values, also
/// where the values are large against the range they span: Unix times were all
/// labelled `1.7e9`.
#[test]
fn labels_resolve_a_range_far_from_zero() {
    for (lo, hi, ticks) in [
        (1.7e9, 1.7e9 + 60.0, vec![0.0, 20.0, 40.0, 60.0]),
        (1e6, 1e6 + 100.0, vec![0.0, 25.0, 50.0, 75.0, 100.0]),
        (123456.0, 123460.0, vec![0.0, 1.0, 2.0, 3.0, 4.0]),
        (-1.7e9 - 60.0, -1.7e9, vec![0.0, 20.0, 40.0, 60.0]),
        (200000.0, 200050.0, vec![0.0, 20.0, 40.0]),
        (5e-5, 5.0001e-5, vec![0.0, 2.5e-10, 5e-10, 7.5e-10, 1e-9]),
        (0.5, 0.5 + 4e-12, vec![0.0, 1e-12, 2e-12, 3e-12, 4e-12]),
    ] {
        let mut fig = Figure::new("t");
        fig.add_series(&[lo, hi], &[lo, hi], "t");
        let svg = to_svg(&fig);
        let step = ticks[1] - ticks[0];
        for axis in ['x', 'y'] {
            let labels = readings(&svg, axis);
            assert_eq!(labels.len(), ticks.len(), "{axis} {lo}: {labels:?}");
            for (label, tick) in labels.iter().zip(&ticks) {
                let error = (label - lo - tick).abs();
                assert!(error < 1e-3 * step, "{axis} {lo}: {labels:?}");
            }
            // 52 px are left of the y axis, 8 digits of the label font.
            for text in elements(&svg, "text", &format!("tick tick-{axis}")) {
                assert!(content(text).len() <= 8, "too long: {text}");
            }
        }
    }
}

/// The same for 4000 ranges, from 1e-12 to 1e12 and down to 1e-12 of the value.
/// The mark says where a label belongs, so the label must read as the value
/// there, to a pixel or to the resolution of the numbers.
#[test]
fn every_label_reads_as_the_value_at_its_mark() {
    let mut seed = 1u64;
    let mut random = |lo: f64, hi: f64| {
        // xorshift64
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        lo + (hi - lo) * (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..4000 {
        let size = 10f64.powf(random(-12.0, 12.0));
        let lo = random(-1.0, 1.0) * size;
        let hi = lo + size * 10f64.powf(random(-12.0, 1.0));
        let mut fig = Figure::new("t");
        fig.scatter(&[lo, hi], &[0.0, 1.0], "t");
        let svg = to_svg(&fig);
        let labels = readings(&svg, 'x');
        let marks = elements(&svg, "line", "tick tick-x");
        assert_eq!(labels.len(), marks.len());
        assert!((2..=8).contains(&labels.len()), "{lo}..{hi}: {labels:?}");
        assert!(labels.is_sorted_by(|a, b| a < b), "{lo}..{hi}: {labels:?}");
        for (label, mark) in labels.iter().zip(marks) {
            // 710 px show the range with 5% on each side, from x = 60.
            let value = lo + (hi - lo) * ((num(mark, "x1") - 60.0) / 710.0 * 1.1 - 0.05);
            let error = (label - value).abs();
            let most = (hi - lo) * 1.1 / 710.0 + 4.0 * f64::EPSILON * lo.abs().max(hi.abs());
            assert!(error < most, "{lo}..{hi}: {labels:?} at {mark}");
        }
    }
}

/// An axis whose labels fit needs no offset.
#[test]
fn ordinary_axes_have_no_offset() {
    let mut fig = Figure::new("t");
    fig.add_series(&[2000.0, 2026.0], &[0.0, 1e10], "t");
    let svg = to_svg(&fig);
    assert!(!svg.contains("class=\"offset"), "{svg}");
}

/// Grid lines were drawn at fifths of the panel, so following one to the
/// nearest label gave a wrong value. Matplotlib draws them at the major ticks.
#[test]
fn grid_lines_are_at_the_ticks() {
    let mut fig = Figure::new("g").size(800.0, 600.0).grid(true);
    fig.scatter(&[0.0, 10.0], &[0.0, 1.0], "s");
    let svg = to_svg(&fig);
    let grid = elements(&svg, "line", "grid");
    let xs: Vec<f64> = grid
        .iter()
        .filter(|l| attr(l, "x1") == attr(l, "x2"))
        .map(|l| num(l, "x1"))
        .collect();
    // 710 px show -0.5 .. 10.5 from x = 60; the ticks are 0, 2.5, 5, 7.5, 10.
    let want = [92.27, 253.64, 415.0, 576.36, 737.73];
    assert_eq!(xs.len(), want.len(), "{xs:?}");
    for (x, want) in xs.iter().zip(want) {
        assert!((x - want).abs() < 0.01, "{xs:?}");
    }
    for (axis, coordinate) in [('x', "x1"), ('y', "y1")] {
        let end = if axis == 'x' { "x2" } else { "y2" };
        let marks: Vec<f64> = elements(&svg, "line", &format!("tick tick-{axis}"))
            .iter()
            .map(|l| num(l, coordinate))
            .collect();
        let lines: Vec<f64> = grid
            .iter()
            .filter(|l| attr(l, coordinate) == attr(l, end))
            .map(|l| num(l, coordinate))
            .collect();
        assert_eq!(lines, marks, "{axis}");
    }
}

/// The margins of 90 x 100 units left a panel of negative size in a small
/// figure, which mirrored the data and wrote invalid rectangles.
#[test]
fn a_small_figure_keeps_its_orientation() {
    let mut fig = Figure::new("").size(80.0, 80.0).legend(false);
    fig.bar(&[0.0, 1.0], &[1.0, 2.0], "b");
    let svg = to_svg(&fig);
    let bars: Vec<&str> = svg.lines().filter(|l| l.contains("<rect")).collect();
    assert_eq!(bars.len(), 2);
    assert!(num(bars[0], "x") < num(bars[1], "x"), "{bars:?}");
    let heights = [num(bars[0], "height"), num(bars[1], "height")];
    assert!(heights[0] > 0.0, "{bars:?}");
    assert!((heights[1] / heights[0] - 2.0).abs() < 1e-9, "{bars:?}");
    for bar in bars {
        assert!(num(bar, "width") > 0.0 && num(bar, "x") > 0.0, "{bar}");
        assert!(num(bar, "x") + num(bar, "width") < 80.0, "{bar}");
    }
}

/// `y` runs downwards over an image, so a bar from 0 to 2 has its end below its
/// start there. A negative height is an error in SVG and draws nothing.
#[test]
fn bars_over_a_heatmap_have_a_positive_height() {
    let mut fig = Figure::new("").size(400.0, 300.0).legend(false);
    let map = Heatmap::new(&[0.0; 9], 3, 3).unwrap();
    fig.imshow(map.colorbar(false).equal_aspect(false));
    fig.bar(&[1.0], &[2.0], "b");
    let svg = to_svg(&fig);
    let bar = svg.lines().find(|l| l.contains("<rect")).expect("the bar");
    // 200 px show 3 rows from -0.5 on, and the panel starts at y = 50.
    let row = 200.0 / 3.0;
    assert!((num(bar, "y") - (50.0 + 0.5 * row)).abs() < 1e-9, "{bar}");
    assert!((num(bar, "height") - 2.0 * row).abs() < 1e-9, "{bar}");
}

/// The legend starts 130 units from the right edge, which cut off long labels.
#[test]
fn a_long_legend_label_stays_inside_the_figure() {
    let label = "reprojection error after bundle adjustment";
    let mut fig = Figure::new("").size(800.0, 600.0);
    fig.scatter(&[0.0, 1.0], &[0.0, 1.0], label);
    let svg = to_svg(&fig);
    let text = elements(&svg, "text", "legend")[0];
    // 42 characters of DejaVu Sans at 11 px are 230 to 260 px wide.
    let x = num(text, "x");
    assert!((520.0..=570.0).contains(&x), "{text}");

    // Short labels stay where they were.
    let mut fig = Figure::new("").size(800.0, 600.0);
    fig.scatter(&[0.0, 1.0], &[0.0, 1.0], "s");
    let svg = to_svg(&fig);
    assert_eq!(num(elements(&svg, "text", "legend")[0], "x"), 688.0);
}

/// XML 1.0 allows no control characters except tab and line ends, not even as
/// a reference: one in a title made the whole file unreadable.
#[test]
fn control_characters_do_not_break_the_file() {
    let mut fig = Figure::new("a\u{1b}[31mb\0c\u{ffff}");
    fig.scatter(&[0.0, 1.0], &[0.0, 1.0], "tab\tstays");
    let path = std::env::temp_dir().join(format!("cv_plot_control_{}.svg", std::process::id()));
    save_svg(&fig, path.to_str().unwrap()).unwrap();
    let svg = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(
        svg.contains(">a\u{fffd}[31mb\u{fffd}c\u{fffd}</text>"),
        "{svg}"
    );
    assert!(svg.contains(">tab\tstays</text>"), "{svg}");
}
