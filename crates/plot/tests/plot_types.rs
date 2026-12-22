//! Histograms, heatmaps, error bars and filled bands: what is drawn, where, and
//! which input is refused. Reference values are from NumPy 2 and Matplotlib 3.11.

use cv_plot::{
    Colormap, ErrorBars, Figure, Heatmap, PlotError, PlotType, Series, Style, histogram, save_svg,
    to_png, to_svg,
};

/// `numpy.round(numpy.random.default_rng(3).normal(0, 1, 40), 2)`
const SAMPLES: [f64; 40] = [
    2.04, -2.56, 0.42, -0.57, -0.45, -0.22, -2.02, -0.23, -0.87, 3.32, 0.23, -0.35, -0.28, -0.67,
    -1.06, -0.39, 0.48, -0.24, 0.96, -0.2, 0.02, 1.55, 0.55, -0.51, -0.18, 0.54, 1.94, -0.27,
    -0.24, 1.0, -0.89, -0.29, 0.88, 0.58, 0.09, 0.67, -2.83, 1.02, -0.96, -1.67,
];

fn plain() -> Figure {
    Figure::new("").size(400.0, 300.0).grid(false).legend(false)
}

/// The numbers in attribute `name` of every tag that contains `marker`.
fn attr(svg: &str, marker: &str, name: &str) -> Vec<f64> {
    let key = format!(" {name}=\"");
    svg.split('<')
        .filter(|tag| tag.contains(marker) && tag.contains(&key))
        .map(|tag| {
            tag.split(&key)
                .nth(1)
                .unwrap()
                .split('"')
                .next()
                .unwrap()
                .parse()
                .unwrap()
        })
        .collect()
}

fn assert_close(got: &[f64], want: &[f64], tolerance: f64) {
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    assert!(
        got.iter()
            .zip(want)
            .all(|(a, b)| (a - b).abs() <= tolerance),
        "{got:?} vs {want:?}"
    );
}

#[test]
fn histogram_matches_numpy() {
    let (edges, counts) = histogram(&SAMPLES, 7).unwrap();
    assert_eq!(counts, [3.0, 1.0, 18.0, 10.0, 5.0, 2.0, 1.0]);
    let expected = [
        -2.83,
        -1.9514285714285715,
        -1.0728571428571427,
        -0.19428571428571395,
        0.6842857142857146,
        1.5628571428571432,
        2.441428571428572,
        3.32,
    ];
    assert_close(&edges, &expected, 1e-14);

    // Values that sit on rounded edges, where a plain division puts some of
    // them one bin off.
    let steps: Vec<f64> = (0..31).map(|i| 0.1 * f64::from(i)).collect();
    assert_eq!(histogram(&steps, 3).unwrap().1, [10.0, 10.0, 11.0]);
    let tenth = [3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 4.0];
    assert_eq!(histogram(&steps, 10).unwrap().1, tenth);

    // Equal values, one value, and values that are not numbers.
    let (edges, counts) = histogram(&[2.0; 3], 4).unwrap();
    assert_eq!(
        (edges[0], edges[4], counts),
        (1.5, 2.5, vec![0.0, 0.0, 3.0, 0.0])
    );
    let (edges, counts) = histogram(&[5.0], 3).unwrap();
    assert_eq!(
        (edges[0], edges[3], counts),
        (4.5, 5.5, vec![0.0, 1.0, 0.0])
    );
    assert_eq!(
        histogram(&[1.0, f64::NAN, 2.0, 3.0], 3).unwrap().1,
        [1.0; 3]
    );
}

#[test]
fn histogram_refuses_what_it_cannot_count() {
    let bad: [(&[f64], usize); 6] = [
        (&[], 3),
        (&[f64::NAN], 3),
        (&[1.0, f64::INFINITY], 3),
        (&[f64::MIN, f64::MAX], 3),
        (&[1.0], 0),
        (&[1.0], usize::MAX),
    ];
    for (data, bins) in bad {
        assert!(
            matches!(histogram(data, bins), Err(PlotError::InvalidData(_))),
            "{data:?} {bins}"
        );
    }
    let mut figure = plain();
    assert!(figure.hist(&[], 3, "empty").is_err());
    assert!(
        figure.subplots.iter().all(|s| s.series.is_empty()),
        "a failed hist adds nothing"
    );
}

#[test]
fn hist_draws_touching_bars_from_zero() {
    let mut figure = plain();
    // Counts 2, 0, 1; the empty bin draws nothing.
    figure.hist(&[0.0, 0.5, 3.0], 3, "h").unwrap();
    figure.subplots[0].series[0].style = Style::new("#123456");
    let svg = to_svg(&figure);
    let (x, w) = (attr(&svg, "#123456", "x"), attr(&svg, "#123456", "width"));
    let (y, h) = (attr(&svg, "#123456", "y"), attr(&svg, "#123456", "height"));
    // The axes run over 60..370 and 50..250; the data limits are 0..3 plus 5%.
    let unit = 310.0 / 3.3;
    assert_close(&x, &[60.0 + 0.15 * unit, 60.0 + 2.15 * unit], 0.06);
    assert_close(&w, &[unit, unit], 0.06);
    assert_close(&h, &[200.0 / 1.05, 100.0 / 1.05], 0.06);
    assert_close(&[y[0] + h[0], y[1] + h[1]], &[250.0, 250.0], 0.06);
}

#[test]
fn error_bars_reach_the_right_values() {
    let mut figure = plain();
    let errors = ErrorBars {
        y_below: vec![1.0, 0.0, f64::NAN],
        y_above: vec![2.0, 0.0, 1.0],
        x_above: vec![0.0, 1.0, 0.0],
        ..Default::default()
    };
    let series = Series::errorbar(vec![0.0, 1.0, 2.0], vec![5.0, 6.0, 7.0], errors, "e");
    figure.add(series.style(Style::new("#123456")));
    let svg = to_svg(&figure);
    // Data limits: x 0..2, y 4..8, each with 5% margins.
    let px = |x: f64| 60.0 + (x + 0.1) / 2.2 * 310.0;
    let py = |y: f64| 250.0 - (y - 3.8) / 4.4 * 200.0;
    // Each bar and its two caps: (x1, y1, x2, y2).
    let vertical = |x: f64, lo: f64, hi: f64| {
        let (x, lo, hi) = (px(x), py(lo), py(hi));
        [
            [x, lo, x, hi],
            [x - 3.0, lo, x + 3.0, lo],
            [x - 3.0, hi, x + 3.0, hi],
        ]
    };
    let (a, b, y) = (px(1.0), px(2.0), py(6.0));
    let horizontal = [
        [a, y, b, y],
        [a, y - 3.0, a, y + 3.0],
        [b, y - 3.0, b, y + 3.0],
    ];
    let expected: Vec<[f64; 4]> = [vertical(0.0, 4.0, 7.0), horizontal, vertical(2.0, 7.0, 8.0)]
        .into_iter()
        .flatten()
        .collect();
    for (i, name) in ["x1", "y1", "x2", "y2"].into_iter().enumerate() {
        let want: Vec<f64> = expected.iter().map(|line| line[i]).collect();
        assert_close(&attr(&svg, "#123456", name), &want, 0.06);
    }
    // The line through the points is there as well.
    assert_eq!(svg.matches("<polyline").count(), 1);
}

#[test]
fn fill_between_closes_one_band_per_run() {
    let nan = f64::NAN;
    let mut figure = plain();
    figure.fill_between(
        &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        &[0.0, 0.0, nan, 0.0, 0.0, 0.0],
        &[1.0, 2.0, 1.0, 1.0, 2.0, nan],
        "band",
    );
    let svg = to_svg(&figure);
    let bands: Vec<usize> = svg
        .split("<polygon points=\"")
        .skip(1)
        .map(|tag| tag.split('"').next().unwrap().split(' ').count())
        .collect();
    assert_eq!(bands, [4, 4], "{svg}");
}

#[test]
fn imshow_places_square_cells_and_a_colorbar() {
    let cells: Vec<f64> = (0..12).map(f64::from).collect();
    let mut figure = plain();
    figure.imshow(Heatmap::new(&cells, 3, 4).unwrap());
    let svg = to_svg(&figure);
    let (w, h) = (
        attr(&svg, "image ", "width"),
        attr(&svg, "image ", "height"),
    );
    assert_eq!(w.len(), 2, "the matrix and its colorbar: {svg}");
    assert!(
        (w[0] / 4.0 - h[0] / 3.0).abs() < 0.06,
        "cells are {w:?} by {h:?}"
    );
    assert!(
        (h[0] - h[1]).abs() < 0.06 && w[1] < 20.0,
        "bar {w:?} by {h:?}"
    );

    figure.subplots[0].series.clear();
    let wide = Heatmap::new(&cells, 3, 4)
        .unwrap()
        .colorbar(false)
        .equal_aspect(false);
    figure.imshow(wide);
    let svg = to_svg(&figure);
    assert_close(&attr(&svg, "image ", "width"), &[310.0], 0.06);
    assert_close(&attr(&svg, "image ", "height"), &[200.0], 0.06);
}

/// Every cell of the PNG has the colour Matplotlib gives it, blanks included.
#[test]
fn imshow_pixels_have_the_colormap_colours() {
    let cells = [0.0, 1.0, 2.0, f64::NAN, 4.0, 5.0];
    let mut figure = plain();
    let map = Heatmap::new(&cells, 2, 3)
        .unwrap()
        .colormap(Colormap::Plasma);
    figure.imshow(map.range(0.0, 5.0).colorbar(false).equal_aspect(false));
    let bytes = to_png(&figure, 1.0).unwrap();
    let mut reader = png::Decoder::new(std::io::Cursor::new(bytes))
        .read_info()
        .unwrap();
    let mut rgb = vec![0; reader.output_buffer_size().unwrap()];
    reader.next_frame(&mut rgb).unwrap();
    for (i, &value) in cells.iter().enumerate() {
        let (x, y) = (60 + (i % 3) * 103 + 51, 50 + (i / 3) * 100 + 50);
        let at = (y * 400 + x) * 3;
        let expected = Colormap::Plasma.rgb(value / 5.0).unwrap_or([255; 3]);
        assert_eq!(rgb[at..at + 3], expected, "cell {i}");
    }
}

#[test]
fn bad_input_is_an_error_and_not_a_wrong_picture() {
    let (x, y) = (vec![0.0, 1.0], vec![1.0, 2.0]);
    let with = |plot_type: PlotType| {
        let mut figure = plain();
        figure.add(Series {
            plot_type,
            ..Series::new(x.clone(), y.clone(), "bad one")
        });
        figure
    };
    let short = ErrorBars::symmetric(&[1.0]);
    let negative = ErrorBars::symmetric(&[1.0, -1.0]);
    let image = |map: Heatmap| PlotType::Image(Box::new(map));
    let blank = Heatmap::new(&[f64::NAN; 4], 2, 2).unwrap();
    let reversed = Heatmap::new(&[1.0; 4], 2, 2).unwrap().range(2.0, 1.0);
    for plot_type in [
        PlotType::Bins(vec![0.0, 1.0]),
        PlotType::Bins(vec![0.0, 2.0, 1.0]),
        PlotType::Bins(vec![0.0, f64::NAN, 1.0]),
        PlotType::ErrorBar(short),
        PlotType::ErrorBar(negative),
        PlotType::FillBetween(vec![0.0]),
        image(blank),
        image(reversed),
        PlotType::Histogram,
        PlotType::Heatmap,
    ] {
        let name = format!("{plot_type:?}");
        let figure = with(plot_type);
        let error = to_png(&figure, 1.0).expect_err(&name);
        assert!(
            matches!(&error, PlotError::InvalidData(m) if m.contains("bad one")),
            "{error}"
        );
        assert!(save_svg(&figure, "/nonexistent/never-written.svg").is_err());
        // The preview still renders something for each of them.
        assert!(to_svg(&figure).contains("</svg>"), "{name}");
    }
    for (values, rows, cols) in [(4, 0, 4), (4, 2, 3), (4, usize::MAX, 2)] {
        assert!(
            Heatmap::new(&vec![0.0; values], rows, cols).is_err(),
            "{rows}x{cols}"
        );
    }
}

#[test]
fn all_new_types_share_a_figure_and_export_everywhere() {
    let mut figure = Figure::new("all").size(900.0, 700.0);
    figure
        .subplot(2, 2, 0)
        .hist(&SAMPLES, 9, "samples")
        .unwrap();
    figure
        .subplot(2, 2, 1)
        .imshow(Heatmap::new(&SAMPLES, 5, 8).unwrap());
    figure
        .subplot(2, 2, 2)
        .errorbar(&[0.0, 1.0, 2.0], &[1.0, 3.0, 2.0], &[0.5, 0.2, 0.4], "ATE");
    figure
        .subplot(2, 2, 3)
        .fill_between(&[0.0, 1.0], &[0.0, 1.0], &[1.0, 3.0], "band");
    let svg = to_svg(&figure);
    assert!(!svg.contains("is not rendered") && !svg.contains("NaN") && !svg.contains("inf"));
    assert_eq!(
        svg.matches("class=\"legend\"").count(),
        3,
        "a heatmap has no legend entry"
    );
    assert!(cv_plot::to_html(&figure).contains("<svg"));
    let one = to_png(&figure, 1.0).unwrap();
    assert!(one.len() > 10_000);
    if let Ok(dir) = std::env::var("CV_PLOT_PREVIEW") {
        std::fs::write(format!("{dir}/all.png"), to_png(&figure, 2.0).unwrap()).unwrap();
    }
}
