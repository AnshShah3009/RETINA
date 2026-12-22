//! Titles, labels and colours are text, not markup.
//!
//! Matplotlib's SVG backend writes the title `a < b & c` as
//! `a &lt; b &amp; c`. The renderers here pasted the raw string in, so the
//! file did not parse as XML, and a label could add elements to the page.

use cv_plot::three_d::{Plot3D, PointCloud3D};
use cv_plot::{Figure, PlotType, Series, Style, SubPlot, to_html, to_svg};

/// What each piece of user text looks like once escaped, given its raw form
/// `<NAME & co>`.
fn escaped(name: &str) -> String {
    format!("&lt;{name} &amp; co&gt;")
}

fn raw(name: &str) -> String {
    format!("<{name} & co>")
}

fn assert_escaped(markup: &str, names: &[&str]) {
    for name in names {
        assert!(
            markup.contains(&escaped(name)),
            "{name} is missing or not escaped"
        );
        assert!(!markup.contains(&raw(name)), "{name} appears unescaped");
    }
}

fn panel(tag: &str, colour: &str) -> SubPlot {
    let mut series = Series::new(vec![0.0, 1.0], vec![0.0, 1.0], &raw(&format!("line{tag}")));
    series.style = Style::new(colour);
    let mut marks = Series::scatter(vec![0.0, 1.0], vec![0.0, 1.0], &raw(&format!("mark{tag}")));
    marks.style = Style::new(colour);
    let mut histogram = Series::new(vec![0.0], vec![0.0], &raw(&format!("hist{tag}")));
    histogram.plot_type = PlotType::Histogram;
    SubPlot {
        title: raw(&format!("panel{tag}")),
        x_label: raw(&format!("x{tag}")),
        y_label: raw(&format!("y{tag}")),
        series: vec![series, marks, histogram],
    }
}

#[test]
fn user_text_is_escaped_in_svg_and_html() {
    let colour = r#"red"/><script>alert(1)</script>"#;
    let mut figure = Figure::new(&raw("figure")).legend(true);
    figure.subplots = vec![panel("1", colour)];
    let one = ["figure", "x1", "y1", "line1", "mark1", "hist1"];
    assert_escaped(&to_svg(&figure), &one);
    assert_escaped(&to_html(&figure), &one);
    assert!(!to_html(&figure).contains("<script>"));

    // Panels in a grid take other branches for their titles and labels.
    figure.subplots.push(panel("2", colour));
    assert_escaped(
        &to_svg(&figure),
        &[
            "figure", "panel1", "x1", "y1", "line1", "panel2", "x2", "y2", "line2",
        ],
    );
    assert!(!to_svg(&figure).contains("<script>"));
}

#[test]
fn the_3d_title_is_escaped_in_svg_and_html() {
    let mut cloud = PointCloud3D::new("cloud");
    cloud.add_point(0.0, 0.0, 0.0);
    let plot = Plot3D::new().add_point_cloud(cloud).title(&raw("title"));
    assert_escaped(&plot.to_svg(), &["title"]);
    assert_escaped(&plot.to_html(), &["title"]);
}

#[test]
fn text_without_markup_characters_is_unchanged() {
    let mut figure = Figure::new("Erreur, σ = 1.5 'px'").legend(true);
    figure.add_series(&[0.0, 1.0], &[0.0, 1.0], "a-b");
    let svg = to_svg(&figure);
    assert!(svg.contains(">Erreur, σ = 1.5 'px'</text>"));
    assert!(svg.contains(">a-b</text>"));
}
